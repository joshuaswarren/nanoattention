// Fast vectorized INT4 group_size=32 kernels, tight MoE grid, fused
// down-reduce + RMSNorm, and vec4 BF16 router for --fast-decode.
// Weights are guaranteed 8-byte aligned across shards (uint2 / ushort4 loads),
// while activation scratch buffers allocated via MTLBuffer are 16-byte aligned (float4).

inline float fast_g32_bf16(ushort bits) {
    return as_type<float>(uint(bits) << 16);
}

inline float fast_g32_dot4(uint half_word, float4 v) {
    return v.x * float(half_word & 0x000fu) +
           v.y * float(half_word & 0x00f0u) +
           v.z * float(half_word & 0x0f00u) +
           v.w * float(half_word & 0xf000u);
}

inline float fast_g32_dot16(uint2 codes, float4 v0, float4 v1, float4 v2, float4 v3) {
    return fast_g32_dot4(codes.x, v0) +
           fast_g32_dot4(codes.x >> 16, v1) +
           fast_g32_dot4(codes.y, v2) +
           fast_g32_dot4(codes.y >> 16, v3);
}

inline void fast_g32_prescale16(float4 f0, float4 f1, float4 f2, float4 f3,
                                thread float &input_sum,
                                thread float4 &v0, thread float4 &v1,
                                thread float4 &v2, thread float4 &v3) {
    input_sum = (f0.x + f0.y + f0.z + f0.w) + (f1.x + f1.y + f1.z + f1.w) +
                (f2.x + f2.y + f2.z + f2.w) + (f3.x + f3.y + f3.z + f3.w);
    v0 = float4(f0.x, f0.y * (1.0f / 16.0f), f0.z * (1.0f / 256.0f), f0.w * (1.0f / 4096.0f));
    v1 = float4(f1.x, f1.y * (1.0f / 16.0f), f1.z * (1.0f / 256.0f), f1.w * (1.0f / 4096.0f));
    v2 = float4(f2.x, f2.y * (1.0f / 16.0f), f2.z * (1.0f / 256.0f), f2.w * (1.0f / 4096.0f));
    v3 = float4(f3.x, f3.y * (1.0f / 16.0f), f3.z * (1.0f / 256.0f), f3.w * (1.0f / 4096.0f));
}

template<uint Rows>
inline void matrix_dot_rows_g32_fast(Matrix m, device const float *x,
                                     uint first, uint lane, thread float *sums) {
    static_assert(Rows == RESIDENT_ROW_TILE_1 || Rows == RESIDENT_ROW_TILE_2 ||
                  Rows == RESIDENT_ROW_TILE_4 || Rows == RESIDENT_ROW_TILE_8,
                  "Uncertified row tile");
    if (m.reserved != 1 || m.group_size != 32u || (m.cols % 32u) != 0 ||
        m.scale_dtype != 2 || m.bias_dtype != 2 ||
        (reinterpret_cast<uintptr_t>(m.w) & 7u) != 0 ||
        (reinterpret_cast<uintptr_t>(x) & 15u) != 0) {
        matrix_dot_rows_affine<Rows>(m, x, first, lane, sums);
        return;
    }

    device const uint2 *packed = (device const uint2 *)m.w;
    device const ushort *scales_u16 = (device const ushort *)m.scales;
    device const ushort *biases_u16 = (device const ushort *)m.biases;
    device const float4 *xv = (device const float4 *)x;

    if (m.cols == 512u) {
        float input_sum;
        float4 v0, v1, v2, v3;
        fast_g32_prescale16(xv[lane * 4u + 0u], xv[lane * 4u + 1u],
                            xv[lane * 4u + 2u], xv[lane * 4u + 3u],
                            input_sum, v0, v1, v2, v3);
        const uint g_off = lane >> 1;
        #pragma unroll
        for (uint r = 0; r < Rows; ++r) {
            uint row = first + r;
            if (row >= m.rows) { sums[r] = 0.0f; continue; }
            uint2 codes = packed[ulong(row) * 32u + lane];
            uint group = row * 16u + g_off;
            float scale = fast_g32_bf16(scales_u16[group]);
            float bias = fast_g32_bf16(biases_u16[group]);
            sums[r] = scale * fast_g32_dot16(codes, v0, v1, v2, v3) + input_sum * bias;
        }
        return;
    }

    #pragma unroll
    for (uint r = 0; r < Rows; ++r) sums[r] = 0.0f;
    const uint row_uint2s = m.cols >> 4;
    const uint row_groups = m.cols >> 5;

    if ((m.cols % 1024u) == 0) {
        for (uint g = lane; g < row_groups; g += 32u) {
            float dots[Rows];
            float input_sum0, input_sum1;
            {
                float4 v0, v1, v2, v3;
                fast_g32_prescale16(xv[g * 8u + 0u], xv[g * 8u + 1u],
                                    xv[g * 8u + 2u], xv[g * 8u + 3u],
                                    input_sum0, v0, v1, v2, v3);
                #pragma unroll
                for (uint r = 0; r < Rows; ++r) {
                    uint row = first + r;
                    if (row >= m.rows) { dots[r] = 0.0f; continue; }
                    uint2 codes = packed[ulong(row) * row_uint2s + g * 2u];
                    dots[r] = fast_g32_dot16(codes, v0, v1, v2, v3);
                }
            }
            {
                float4 v0, v1, v2, v3;
                fast_g32_prescale16(xv[g * 8u + 4u], xv[g * 8u + 5u],
                                    xv[g * 8u + 6u], xv[g * 8u + 7u],
                                    input_sum1, v0, v1, v2, v3);
                float input_sum = input_sum0 + input_sum1;
                #pragma unroll
                for (uint r = 0; r < Rows; ++r) {
                    uint row = first + r;
                    if (row >= m.rows) continue;
                    uint2 codes = packed[ulong(row) * row_uint2s + g * 2u + 1u];
                    float dot = dots[r] + fast_g32_dot16(codes, v0, v1, v2, v3);
                    uint group = row * row_groups + g;
                    float scale = fast_g32_bf16(scales_u16[group]);
                    float bias = fast_g32_bf16(biases_u16[group]);
                    sums[r] += scale * dot + input_sum * bias;
                }
            }
        }
        return;
    }

    for (uint segment = lane; segment < row_uint2s; segment += 32u) {
        float input_sum;
        float4 v0, v1, v2, v3;
        fast_g32_prescale16(xv[segment * 4u + 0u], xv[segment * 4u + 1u],
                            xv[segment * 4u + 2u], xv[segment * 4u + 3u],
                            input_sum, v0, v1, v2, v3);
        const uint g_off = segment >> 1;
        #pragma unroll
        for (uint r = 0; r < Rows; ++r) {
            uint row = first + r;
            if (row >= m.rows) continue;
            uint2 codes = packed[ulong(row) * row_uint2s + segment];
            uint group = row * row_groups + g_off;
            float scale = fast_g32_bf16(scales_u16[group]);
            float bias = fast_g32_bf16(biases_u16[group]);
            sums[r] += scale * fast_g32_dot16(codes, v0, v1, v2, v3) + input_sum * bias;
        }
    }
}

template<uint Rows>
inline void matrix_gate_up_rows_g32_fast(Matrix gate, Matrix up, device const float *x,
                                         uint first, uint lane,
                                         thread float *gates, thread float *ups) {
    static_assert(Rows == RESIDENT_ROW_TILE_1 || Rows == RESIDENT_ROW_TILE_2 ||
                  Rows == RESIDENT_ROW_TILE_4 || Rows == RESIDENT_ROW_TILE_8,
                  "Uncertified row tile");
    if (gate.reserved != 1 || up.reserved != 1 ||
        gate.group_size != 32u || up.group_size != 32u ||
        (gate.cols % 32u) != 0 || gate.cols != up.cols || gate.rows != up.rows ||
        gate.scale_dtype != 2 || gate.bias_dtype != 2 ||
        up.scale_dtype != 2 || up.bias_dtype != 2 ||
        (reinterpret_cast<uintptr_t>(gate.w) & 7u) != 0 ||
        (reinterpret_cast<uintptr_t>(up.w) & 7u) != 0 ||
        (reinterpret_cast<uintptr_t>(x) & 15u) != 0) {
        matrix_gate_up_rows_affine<Rows>(gate, up, x, first, lane, gates, ups);
        return;
    }

    #pragma unroll
    for (uint r = 0; r < Rows; ++r) { gates[r] = 0.0f; ups[r] = 0.0f; }

    device const uint2 *gw = (device const uint2 *)gate.w;
    device const uint2 *uw = (device const uint2 *)up.w;
    device const ushort *gs = (device const ushort *)gate.scales;
    device const ushort *gb = (device const ushort *)gate.biases;
    device const ushort *us = (device const ushort *)up.scales;
    device const ushort *ub = (device const ushort *)up.biases;
    device const float4 *xv = (device const float4 *)x;

    const uint row_uint2s = gate.cols >> 4;
    const uint row_groups = gate.cols >> 5;

    if ((gate.cols % 1024u) == 0) {
        for (uint g = lane; g < row_groups; g += 32u) {
            float gd[Rows], ud[Rows];
            float input_sum0, input_sum1;
            {
                float4 v0, v1, v2, v3;
                fast_g32_prescale16(xv[g * 8u + 0u], xv[g * 8u + 1u],
                                    xv[g * 8u + 2u], xv[g * 8u + 3u],
                                    input_sum0, v0, v1, v2, v3);
                #pragma unroll
                for (uint r = 0; r < Rows; ++r) {
                    uint row = first + r;
                    if (row >= gate.rows) { gd[r] = 0.0f; ud[r] = 0.0f; continue; }
                    ulong idx = ulong(row) * row_uint2s + g * 2u;
                    gd[r] = fast_g32_dot16(gw[idx], v0, v1, v2, v3);
                    ud[r] = fast_g32_dot16(uw[idx], v0, v1, v2, v3);
                }
            }
            {
                float4 v0, v1, v2, v3;
                fast_g32_prescale16(xv[g * 8u + 4u], xv[g * 8u + 5u],
                                    xv[g * 8u + 6u], xv[g * 8u + 7u],
                                    input_sum1, v0, v1, v2, v3);
                float input_sum = input_sum0 + input_sum1;
                #pragma unroll
                for (uint r = 0; r < Rows; ++r) {
                    uint row = first + r;
                    if (row >= gate.rows) continue;
                    ulong idx = ulong(row) * row_uint2s + g * 2u + 1u;
                    float g_dot = gd[r] + fast_g32_dot16(gw[idx], v0, v1, v2, v3);
                    float u_dot = ud[r] + fast_g32_dot16(uw[idx], v0, v1, v2, v3);
                    uint group = row * row_groups + g;
                    gates[r] += fast_g32_bf16(gs[group]) * g_dot + input_sum * fast_g32_bf16(gb[group]);
                    ups[r] += fast_g32_bf16(us[group]) * u_dot + input_sum * fast_g32_bf16(ub[group]);
                }
            }
        }
        return;
    }

    for (uint segment = lane; segment < row_uint2s; segment += 32u) {
        float input_sum;
        float4 v0, v1, v2, v3;
        fast_g32_prescale16(xv[segment * 4u + 0u], xv[segment * 4u + 1u],
                            xv[segment * 4u + 2u], xv[segment * 4u + 3u],
                            input_sum, v0, v1, v2, v3);
        const uint g_off = segment >> 1;
        #pragma unroll
        for (uint r = 0; r < Rows; ++r) {
            uint row = first + r;
            if (row >= gate.rows) continue;
            ulong idx = ulong(row) * row_uint2s + segment;
            uint group = row * row_groups + g_off;
            gates[r] += fast_g32_bf16(gs[group]) * fast_g32_dot16(gw[idx], v0, v1, v2, v3) + input_sum * fast_g32_bf16(gb[group]);
            ups[r] += fast_g32_bf16(us[group]) * fast_g32_dot16(uw[idx], v0, v1, v2, v3) + input_sum * fast_g32_bf16(ub[group]);
        }
    }
}

template<uint Rows>
inline void staged_qmatvec_g32(device const uchar *w, device const uchar *scales,
                               device const uchar *biases, device const float *x,
                               device float *out, constant P &p, uint i, uint lane) {
    uint first = (i / 32) * Rows;
    if (first >= p.m) return;
    uint group_size = fast_int4_group(p.k) ? p.k : 64u;
    Matrix m = { w + p.offset, scales + p.scale_offset, biases + p.bias_offset,
                 p.m, p.n, p.dtype, 4, group_size, p.scale_dtype, p.bias_dtype, 1 };
    float sums[Rows];
    matrix_dot_rows_g32_fast<Rows>(m, x, first, lane, sums);
    #pragma unroll
    for (uint r = 0; r < Rows; ++r) {
        float sum = simd_sum(sums[r]);
        if (lane == 0 && first + r < p.m) out[first + r] = sum;
    }
}

template<uint Rows>
inline void staged_qkv_g32(device const Matrix *matrices, device const float *x,
                           device float *q, device float *k, device float *v,
                           uint i, uint lane) {
    uint qt = (matrices[0].rows + Rows - 1) / Rows;
    uint kt = (matrices[1].rows + Rows - 1) / Rows;
    uint tile = i / 32;
    uint projection = staged_qkv_projection(tile, qt, kt);
    uint first = staged_qkv_local_tile(tile, qt, kt) * Rows;
    device const Matrix &m = matrices[projection];
    if (first >= m.rows) return;
    float sums[Rows];
    matrix_dot_rows_g32_fast<Rows>(m, x, first, lane, sums);
    device float *out = projection == 0 ? q : (projection == 1 ? k : v);
    #pragma unroll
    for (uint r = 0; r < Rows; ++r) {
        float sum = simd_sum(sums[r]);
        if (lane == 0 && first + r < m.rows) out[first + r] = sum;
    }
}

// Tight MoE gate+up grid: p.n routed experts of p.heads rows followed by
// shared expert (p.m) of p.kv_heads rows; p.k is activation stride.
template<uint Rows>
inline void staged_gate_up_g32(device const MLP *experts, device const float *x,
                               device const uint *ids, device float *activation,
                               constant P &p, uint i, uint lane) {
    uint r_rows = p.heads != 0 ? p.heads : p.k;
    uint s_rows = p.kv_heads != 0 ? p.kv_heads : p.k;
    uint r_tiles = p.n != 0 ? (r_rows + Rows - 1) / Rows : 0;
    uint s_tiles = (s_rows + Rows - 1) / Rows;
    uint tile = i / 32;
    uint total_routed_tiles = p.n * r_tiles;
    uint route, first, expert;
    if (tile < total_routed_tiles) {
        route = tile / r_tiles;
        first = (tile % r_tiles) * Rows;
        expert = ids[route];
    } else if (tile < total_routed_tiles + s_tiles) {
        route = p.n;
        first = (tile - total_routed_tiles) * Rows;
        expert = p.m;
    } else {
        return;
    }
    device const MLP &mlp = experts[expert];
    if (first >= mlp.gate.rows) return;
    float gates[Rows], ups[Rows];
    matrix_gate_up_rows_g32_fast<Rows>(mlp.gate, mlp.up, x, first, lane, gates, ups);
    #pragma unroll
    for (uint r = 0; r < Rows; ++r) {
        float gate = simd_sum(gates[r]);
        float up = simd_sum(ups[r]);
        if (lane == 0 && first + r < mlp.gate.rows)
            activation[route * p.k + first + r] = swiglu_product(gate, up);
    }
}

template<uint Rows>
inline void staged_down_parallel_g32(device const MLP *experts, device const float *activation,
                                     device const uint *ids, device float *temporary,
                                     constant P &p, uint i, uint lane) {
    if (p.dim == 0) return;
    uint tiles_per_route = (p.dim + Rows - 1) / Rows;
    uint tile = i / 32, route = tile / tiles_per_route;
    if (route > p.n) return;
    uint first = (tile % tiles_per_route) * Rows;
    if (first >= p.dim) return;
    uint expert = route < p.n ? ids[route] : p.m;
    float sums[Rows];
    matrix_dot_rows_g32_fast<Rows>(experts[expert].down, activation + route * p.k, first, lane, sums);
    #pragma unroll
    for (uint r = 0; r < Rows; ++r) {
        float sum = simd_sum(sums[r]);
        if (lane == 0 && first + r < p.dim)
            temporary[route * p.dim + first + r] = sum;
    }
}

#define STAGED_FAST_G32_ENTRY(Rows) \
kernel void staged_qmatvec_g32_t##Rows(device const uchar *w [[buffer(0)]], device const uchar *scales [[buffer(1)]], \
    device const uchar *biases [[buffer(2)]], device const float *x [[buffer(3)]], device float *out [[buffer(4)]], \
    constant P &p [[buffer(8)]], uint i [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) { \
    staged_qmatvec_g32<Rows>(w, scales, biases, x, out, p, i, lane); \
} \
kernel void staged_qkv_g32_t##Rows(device const Matrix *matrices [[buffer(0)]], device const float *x [[buffer(1)]], \
    device float *q [[buffer(2)]], device float *k [[buffer(3)]], device float *v [[buffer(4)]], \
    uint i [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) { \
    staged_qkv_g32<Rows>(matrices, x, q, k, v, i, lane); \
} \
kernel void staged_gate_up_g32_t##Rows(device const MLP *experts [[buffer(0)]], device const float *x [[buffer(1)]], \
    device const uint *ids [[buffer(2)]], device float *activation [[buffer(3)]], constant P &p [[buffer(8)]], \
    uint i [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) { \
    staged_gate_up_g32<Rows>(experts, x, ids, activation, p, i, lane); \
} \
kernel void staged_down_parallel_g32_t##Rows(device const MLP *experts [[buffer(0)]], \
    device const float *activation [[buffer(1)]], device const uint *ids [[buffer(2)]], \
    device const float *weights [[buffer(3)]], device float *temporary [[buffer(4)]], \
    constant P &p [[buffer(8)]], uint i [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) { \
    staged_down_parallel_g32<Rows>(experts, activation, ids, temporary, p, i, lane); \
}
STAGED_FAST_G32_ENTRY(1)
STAGED_FAST_G32_ENTRY(2)
STAGED_FAST_G32_ENTRY(4)
STAGED_FAST_G32_ENTRY(8)
#undef STAGED_FAST_G32_ENTRY

// Fuses expert-down mixture reduction, residual addition, and next-layer RMSNorm
// (or final_norm after the last layer). Dispatch 512 threads (dim == 2048).
kernel void staged_down_merge_rmsnorm(device const float *temporary [[buffer(0)]],
                                      device const float *weights [[buffer(1)]],
                                      device float *residual [[buffer(2)]],
                                      device const uchar *next_norm_w [[buffer(3)]],
                                      device float *next_norm_out [[buffer(4)]],
                                      constant P &p [[buffer(8)]],
                                      uint tid [[thread_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]],
                                      uint simd [[simdgroup_index_in_threadgroup]],
                                      uint3 group [[threads_per_threadgroup]]) {
    if (p.dim != aligned_norm_hidden || group.x != aligned_norm_threads || group.y != 1 || group.z != 1) return;
    threadgroup float partial[32], inverse;
    float4 r = ((device const float4 *)residual)[tid];
#if defined(FLINT_MLX_MATH) && FLINT_MLX_MATH
    float4 acc = float4(0.0f);
    for (uint route = 0; route <= p.n; ++route) {
        float4 t = ((device const float4 *)(temporary + route * aligned_norm_hidden))[tid];
        float w = route < p.n ? weights[route] : 1.0f;
        acc.x += mixture_product(t.x, w);
        acc.y += mixture_product(t.y, w);
        acc.z += mixture_product(t.z, w);
        acc.w += mixture_product(t.w, w);
    }
    float4 updated = r + acc;
#else
    float4 updated = r;
    for (uint route = 0; route <= p.n; ++route) {
        float4 t = ((device const float4 *)(temporary + route * aligned_norm_hidden))[tid];
        float w = route < p.n ? weights[route] : 1.0f;
        updated.x += mixture_product(t.x, w);
        updated.y += mixture_product(t.y, w);
        updated.z += mixture_product(t.z, w);
        updated.w += mixture_product(t.w, w);
    }
#endif
    ((device float4 *)residual)[tid] = updated;
    float sum = updated.x * updated.x + updated.y * updated.y + updated.z * updated.z + updated.w * updated.w;
    float inv = aligned_norm_inverse(sum, partial, inverse, tid, lane, simd, p.eps);
    uint col = aligned_norm_reads * tid;
    float4 nw = float4(weight(next_norm_w, p.offset, p.dtype, col),
                       weight(next_norm_w, p.offset, p.dtype, col + 1u),
                       weight(next_norm_w, p.offset, p.dtype, col + 2u),
                       weight(next_norm_w, p.offset, p.dtype, col + 3u));
    ((device float4 *)next_norm_out)[tid] = updated * inv * nw;
}

// Vectorized residual + RMSNorm (512 threads, dim == 2048).
kernel void residual_norm_aligned_fast(device const uchar *w [[buffer(0)]],
                                       device float *residual [[buffer(1)]],
                                       device const float *projection [[buffer(2)]],
                                       device float *out [[buffer(3)]],
                                       constant P &p [[buffer(8)]],
                                       uint tid [[thread_index_in_threadgroup]],
                                       uint lane [[thread_index_in_simdgroup]],
                                       uint simd [[simdgroup_index_in_threadgroup]],
                                       uint3 group [[threads_per_threadgroup]]) {
    if (p.n != aligned_norm_hidden || group.x != aligned_norm_threads || group.y != 1 || group.z != 1) return;
    threadgroup float partial[32], inverse;
    float4 a = ((device const float4 *)residual)[tid] + ((device const float4 *)projection)[tid];
    ((device float4 *)residual)[tid] = a;
    float sum = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
    float inv = aligned_norm_inverse(sum, partial, inverse, tid, lane, simd, p.eps);
    uint col = aligned_norm_reads * tid;
    float4 nw = float4(weight(w, p.offset, p.dtype, col),
                       weight(w, p.offset, p.dtype, col + 1u),
                       weight(w, p.offset, p.dtype, col + 2u),
                       weight(w, p.offset, p.dtype, col + 3u));
    ((device float4 *)out)[tid] = a * inv * nw;
}

// Vectorized BF16 router: ushort4 weight loads + float4 activation loads,
// keeping the exact same FP32 reduction order as dense_matvec_router_bf16.
kernel void dense_matvec_router_bf16_vec4(device const uchar *w [[buffer(0)]],
                                          device const float *x [[buffer(1)]],
                                          device float *out [[buffer(2)]],
                                          constant P &p [[buffer(8)]],
                                          uint i [[thread_position_in_grid]],
                                          uint lane [[thread_index_in_simdgroup]]) {
    uint row = i / 32;
    if (p.m != 256 || p.n != 2048 || row >= p.m) return;
    if ((reinterpret_cast<uintptr_t>(w + p.offset) & 7u) != 0 ||
        (reinterpret_cast<uintptr_t>(x) & 15u) != 0) {
        device const ushort *weights = (device const ushort *)(w + p.offset) + ulong(row) * p.n;
        float sum = 0.0f;
        for (uint block = 0; block < 16; ++block) {
            uint col = block * 128 + lane * 4;
            for (uint j = 0; j < 4; ++j)
                sum += dense_matvec_value(weights[col + j]) * x[col + j];
        }
        sum += simd_shuffle_down(sum, 16);
        sum += simd_shuffle_down(sum, 8);
        sum += simd_shuffle_down(sum, 4);
        sum += simd_shuffle_down(sum, 2);
        sum += simd_shuffle_down(sum, 1);
        if (lane == 0) out[row] = sum;
        return;
    }
    device const ushort4 *weights = (device const ushort4 *)(w + p.offset) + ulong(row) * 512u;
    device const float4 *xv = (device const float4 *)x;
    float sum = 0.0f;
    for (uint block = 0; block < 16; ++block) {
        uint vec = block * 32u + lane;
        ushort4 wv = weights[vec];
        float4 f = xv[vec];
        sum += as_type<float>(uint(wv.x) << 16) * f.x;
        sum += as_type<float>(uint(wv.y) << 16) * f.y;
        sum += as_type<float>(uint(wv.z) << 16) * f.z;
        sum += as_type<float>(uint(wv.w) << 16) * f.w;
    }
    sum += simd_shuffle_down(sum, 16);
    sum += simd_shuffle_down(sum, 8);
    sum += simd_shuffle_down(sum, 4);
    sum += simd_shuffle_down(sum, 2);
    sum += simd_shuffle_down(sum, 1);
    if (lane == 0) out[row] = sum;
}

// Vectorized float4 RMS load for QK norm + RoPE + KV cache write (dispatch group = 128).
kernel void qk_rope_cache_aligned_fast(device float *q [[buffer(0)]],
                                       device float *k [[buffer(1)]],
                                       device const float *v [[buffer(2)]],
                                       device const uchar *qw [[buffer(3)]],
                                       device const uchar *kw [[buffer(4)]],
                                       device float *keys [[buffer(5)]],
                                       device float *values [[buffer(6)]],
                                       constant P &p [[buffer(8)]],
                                       uint i [[thread_position_in_grid]],
                                       uint lane [[thread_index_in_simdgroup]]) {
    uint head = i / 32;
    if (p.dim != aligned_norm_head || head >= p.heads + p.kv_heads) return;
    bool query = head < p.heads;
    uint local_head = query ? head : head - p.heads;
    uint base = local_head * p.dim;
    device float *x = query ? q : k;
    device const uchar *w = query ? qw : kw;
    ulong offset = query ? p.offset : p.scale_offset;
    uint dtype = query ? p.dtype : p.scale_dtype;
    float4 a4 = ((device const float4 *)(x + base))[lane];
    float sum = a4.x * a4.x + a4.y * a4.y + a4.z * a4.z + a4.w * a4.w;
    float inv = precise::rsqrt(simd_sum(sum) / float(p.dim) + p.eps);
    uint half_dim = p.dim / 2;
    for (uint j = lane; j < half_dim; j += 32) {
        float a = x[base + j] * inv * weight(w, offset, dtype, j);
        float b = x[base + j + half_dim] * inv * weight(w, offset, dtype, j + half_dim);
        if (p.bits) {
            float fraction = float(j) / float(half_dim);
            float frequency = exp2(-fraction * p.theta);
            float angle = float(p.pos) * frequency;
            float c = fast::cos(angle), s = fast::sin(angle);
            float rotated_a = a * c - b * s;
            b = a * s + b * c;
            a = rotated_a;
        }
        x[base + j] = a;
        x[base + j + half_dim] = b;
        if (!query) {
            uint slot = (p.pos % p.capacity) * p.kv_heads * p.dim + base;
            keys[slot + j] = a;
            keys[slot + j + half_dim] = b;
            values[slot + j] = v[base + j];
            values[slot + j + half_dim] = v[base + j + half_dim];
        }
    }
}

// 256-thread (8 SIMD) router top-k for 256 experts (1 expert per thread).
// Preserves route_topk_cached selection, tie-break, NaN error flagging,
// and total normalization order. Dispatch threads = 256, group = 256.
kernel void route_topk_fast(device const float *logits [[buffer(0)]],
                            device const float *bias [[buffer(1)]],
                            device uint *ids [[buffer(2)]],
                            device float *weights [[buffer(3)]],
                            device atomic_uint *error [[buffer(4)]],
                            constant P &p [[buffer(8)]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint simd [[simdgroup_index_in_threadgroup]],
                            uint3 group [[threads_per_threadgroup]]) {
    if (p.m != 256u || p.n == 0u || p.n > p.m || group.x != 256u || group.y != 1u || group.z != 1u) {
        if (tid == 0u) atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
        return;
    }
    float logit = logits[tid], adjustment = bias[tid];
    float probability = 0.0f;
    float choice = -INFINITY;
    if (!isfinite(logit) || !isfinite(adjustment)) {
        atomic_fetch_or_explicit(error, 1u, memory_order_relaxed);
    } else {
        probability = router_sigmoid(logit);
        choice = probability + adjustment;
    }
    threadgroup float tg_top[8];
    threadgroup uint tg_winner[8];
    threadgroup uint tg_global_winner[2];
    threadgroup float tg_round_prob[2];
    float total = 0.0f;
    for (uint k = 0u; k < p.n; ++k) {
        float s_top = simd_max(choice);
        uint s_win = simd_min(choice == s_top ? tid : p.m);
        if (lane == 0u) {
            tg_top[simd] = s_top;
            tg_winner[simd] = s_win;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd == 0u) {
            if (lane == 0u && k > 0u) {
                float prev = tg_round_prob[(k - 1u) & 1u];
                weights[k - 1u] = prev;
                total += prev;
            }
            float v = lane < 8u ? tg_top[lane] : -INFINITY;
            uint vid = lane < 8u ? tg_winner[lane] : p.m;
            float g_top = simd_max(v);
            uint winner = simd_min(v == g_top ? vid : p.m);
            if (winner >= p.m) winner = 0u;
            if (lane == 0u) {
                tg_global_winner[k & 1u] = winner;
                ids[k] = winner;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == tg_global_winner[k & 1u]) {
            choice = -INFINITY;
            tg_round_prob[k & 1u] = probability;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float last_p = tg_round_prob[(p.n - 1u) & 1u];
        weights[p.n - 1u] = last_p;
        total += last_p;
        for (uint k = 0u; k < p.n; ++k) weights[k] /= total + 1e-20f;
    }
}
