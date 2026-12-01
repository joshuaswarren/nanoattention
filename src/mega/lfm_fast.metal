// Tier 2 LFM speed kernels: opt-in behind decode_q4_fast, decode_attention=4,
// lfm_kv_bf16, and mlx_bf16_qmm.
//
// 1. Low-VGPR Split-K Q4 decode GEMVs, fused conv & 2-barrier norm:
//    - mk_lfm_norm_add_norm_512[_out16] (512 threads = 16 SIMDs x 4 words, 2 barriers, optional BF16 out)
//    - mk_lfm_conv_inproj_2048      (128 threads = 4 SIMDs x 1 row, parallel-tap fused conv, hoisted Q4 loads)
//    - mk_lfm_q4_splitk_2048        (128 threads = 4 SIMDs x 1 row, seg = lid, 0 loop)
//    - mk_lfm_q4_splitk_7680        (480 threads = 15 SIMDs x 2 rows, seg = lid, 0 loop)
//    - mk_lfm_multi_q4_splitk_2048  (128 threads = 4 SIMDs x 1 row, multi-matrix MKX)
//    - mk_lfm_glu_q4_splitk_2048    (128 threads = 4 SIMDs x 2 rows, gate+up hoisted)
// 2. BF16 KV store helper + GQA-shared (G=4) Flash-Decode attention:
//    - mk_lfm_store_kv_bf16
//    - mk_dec_flash_single_{f32,f32_linear,bf16,bf16_linear} (512 threads/TG, 16 SIMDs, 2x unrolled, 0 merge)
//    - mk_dec_flash_part_{f32,f32_linear,bf16,bf16_linear}   (128 threads/TG, 4 SIMDs, 2x unrolled)
//    - mk_dec_flash_merge (128 threads/TG = 4 SIMDs/TG, up to P=64 partitions)
// 3. Double-buffered Ws + reg-A BF16 MMA (simdgroup_bfloat8x8) Q4 prefill (group=64, BF16 s/b):
//    - mk_lfm_qmm_bf16_g64[_x16]             (BM=64, BN=16, BK=64, 64 threads, packed_ushort4)
//    - mk_lfm_multi_bf16_g64[_x16]           (BM=64, BN=16, BK=64, 64 threads, packed_ushort4)
//    - mk_lfm_glu_bf16_g64[_x16][_out16]     (BM=128, BN=16, BK=64, 128 threads, LDW=72, 4-M swizzle)
// 4. TGEMM-staged BF16 MMA prefill Flash-Attention (D=128, BQ=32, BK=32, 128 threads):
//    - mk_lfm_attention_bf16[_gated][_out16]

// ---- 1. Low-VGPR Split-K Q4 decode GEMVs, fused conv & 2-barrier norm ----

template <bool OUT16>
inline void mk_lfm_norm_add_norm_512_impl(device const uchar *w, device float *arena, constant MK &p,
                                          uint tgid, uint lid, uint simd, uint lane,
                                          threadgroup float *partial1, threadgroup float *partial2) {
    if (tgid >= p.rows) return;
    uint row = p.row0 + tgid;
    uint base = lid * 4u;
    ulong yoff = ulong(p.x) + ulong(row) * p.xs;
    ulong roff = ulong(p.y) + ulong(row) * p.ys;
    ulong ooff = ulong(p.z) + ulong(row) * p.zs;
    device const float *y = arena + yoff;
    device float *res = arena + roff;
    device float *out = arena + ooff;

    float4 y4 = ((yoff & 3u) == 0u) ? *(device const float4 *)(y + base)
                                     : float4(y[base], y[base + 1u], y[base + 2u], y[base + 3u]);
    float4 r4 = ((roff & 3u) == 0u) ? *(device const float4 *)(res + base)
                                     : float4(res[base], res[base + 1u], res[base + 2u], res[base + 3u]);
    float4 w0_4, w1_4;
    if (p.dtype == 2u && (p.w & 1u) == 0u) {
        ushort4 wh = ushort4(*(device const packed_ushort4 *)(w + p.w + ulong(base) * 2ul));
        w0_4 = float4(as_type<float>(uint(wh.x) << 16), as_type<float>(uint(wh.y) << 16),
                      as_type<float>(uint(wh.z) << 16), as_type<float>(uint(wh.w) << 16));
    } else {
        w0_4 = float4(mk_load(w, p.w, p.dtype, base), mk_load(w, p.w, p.dtype, base + 1u),
                      mk_load(w, p.w, p.dtype, base + 2u), mk_load(w, p.w, p.dtype, base + 3u));
    }
    if (p.sdtype == 2u && (p.s & 1u) == 0u) {
        ushort4 wh = ushort4(*(device const packed_ushort4 *)(w + p.s + ulong(base) * 2ul));
        w1_4 = float4(as_type<float>(uint(wh.x) << 16), as_type<float>(uint(wh.y) << 16),
                      as_type<float>(uint(wh.z) << 16), as_type<float>(uint(wh.w) << 16));
    } else {
        w1_4 = float4(mk_load(w, p.s, p.sdtype, base), mk_load(w, p.s, p.sdtype, base + 1u),
                      mk_load(w, p.s, p.sdtype, base + 2u), mk_load(w, p.s, p.sdtype, base + 3u));
    }

    float acc1 = simd_sum(dot(y4, y4));
    if (lane == 0u) partial1[simd] = acc1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s1 = simd_sum(lane < 16u ? partial1[lane] : 0.0f);
    float inv1 = metal::fast::rsqrt(s1 / 2048.0f + p.eps);

    float4 t4 = w0_4 * (y4 * inv1);
    float4 nr = (p.kind == 0u) ? (r4 + t4) : (t4 + r4);
    float acc2 = simd_sum(dot(nr, nr));
    if (lane == 0u) partial2[simd] = acc2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s2 = simd_sum(lane < 16u ? partial2[lane] : 0.0f);
    float inv2 = metal::fast::rsqrt(s2 / 2048.0f + p.eps);

    if ((roff & 3u) == 0u) {
        *(device float4 *)(res + base) = nr;
    } else {
        res[base] = nr.x; res[base + 1u] = nr.y;
        res[base + 2u] = nr.z; res[base + 3u] = nr.w;
    }
    float4 o4 = w1_4 * (nr * inv2);
    if (OUT16) {
        device bfloat *out16 = (device bfloat *)(arena + p.z) + ulong(row) * p.zs;
        *(device bfloat4 *)(out16 + base) = bfloat4(o4);
    } else if ((ooff & 3u) == 0u) {
        *(device float4 *)(out + base) = o4;
    } else {
        out[base] = o4.x; out[base + 1u] = o4.y;
        out[base + 2u] = o4.z; out[base + 3u] = o4.w;
    }
}

[[kernel, max_total_threads_per_threadgroup(512)]]
void mk_lfm_norm_add_norm_512(device const uchar *w [[buffer(0)]], device float *arena [[buffer(1)]],
                              constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                              uint lid [[thread_position_in_threadgroup]],
                              uint simd [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial1[16], partial2[16];
    mk_lfm_norm_add_norm_512_impl<false>(w, arena, p, tgid, lid, simd, lane, partial1, partial2);
}

[[kernel, max_total_threads_per_threadgroup(512)]]
void mk_lfm_norm_add_norm_512_out16(device const uchar *w [[buffer(0)]], device float *arena [[buffer(1)]],
                                    constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                    uint lid [[thread_position_in_threadgroup]],
                                    uint simd [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial1[16], partial2[16];
    mk_lfm_norm_add_norm_512_impl<true>(w, arena, p, tgid, lid, simd, lane, partial1, partial2);
}

kernel void mk_lfm_conv_inproj_2048(device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
                                    device const uchar *bb [[buffer(2)]], device const uchar *cw [[buffer(3)]],
                                    device float *ring [[buffer(4)]], device float *arena [[buffer(5)]],
                                    constant MKX &x [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                    uint lid [[thread_position_in_threadgroup]],
                                    uint simd [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[3][4];
    uint c = tgid;
    if (c >= 2048u) return;
    ulong xoff = ulong(x.p.x);
    bool even_s = (x.p.s & 1ul) == 0ul, even_b = (x.p.b & 1ul) == 0ul;
    uint seg = lid;
    float xv[16];
    device const float *xp = (device const float *)arena + xoff + ulong(seg) * 16ul;
    float xsum = ((xoff & 3u) == 0u) ? mk_q4_load_aligned(xp, xv) : mk_q4_load(xp, xv);
    float acc[3];
    MK_UNROLL
    for (uint k = 0u; k < 3u; ++k) {
        uint row = c + k * 2048u;
        ushort4 hw = mk_q4_hwords(wb, x.p.w, ulong(row) * 1024ul + ulong(seg) * 8ul);
        ulong group = ulong(row) * 32ul + (seg >> 2);
        float scale = mk_bf16_load(sb, x.p.s, even_s, group);
        float bias = mk_bf16_load(bb, x.p.b, even_b, group);
        acc[k] = scale * mk_q4_dot4(xv, hw) + xsum * bias;
    }
    MK_UNROLL
    for (uint k = 0u; k < 3u; ++k) {
        float psum = simd_sum(acc[k]);
        if (lane == 0u) part[k][simd] = psum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u) {
        float ch = (lane < 3u) ? ((part[lane][0] + part[lane][1]) + (part[lane][2] + part[lane][3])) : 0.0f;
        float b_val = simd_shuffle(ch, 0u), c_val = simd_shuffle(ch, 1u), x_val = simd_shuffle(ch, 2u);
        float u = b_val * x_val;
        uint pos = x.p.pos, cap = x.p.capacity, taps = x.p.taps;
        if (lane == 0u) ring[ulong(pos % cap) * 2048ul + c] = u;
        bool bf16_w = (x.mat[0].sdtype == 2u);
        bool even_w = (x.mat[0].w & 1ul) == 0ul;
        ulong wbase = ulong(c) * ulong(taps);
        if (taps <= 32u) {
            float prod = 0.0f;
            if (lane < taps) {
                uint skip = (pos + 1u >= taps) ? 0u : (taps - 1u - pos);
                float uv = 0.0f;
                if (lane >= skip) {
                    uint tok_pos = (pos + 1u + lane) - taps;
                    uv = (lane + 1u == taps) ? u : ring[ulong(tok_pos % cap) * 2048ul + c];
                }
                float wk = bf16_w ? mk_bf16_load(cw, x.mat[0].w, even_w, wbase + lane)
                                  : mk_load(cw, x.mat[0].w, x.mat[0].sdtype, wbase + lane);
                prod = wk * uv;
            }
            float acc_c = simd_sum(prod);
            if (lane == 0u) arena[ulong(x.p.y) + c] = c_val * acc_c;
        } else if (lane == 0u) {
            uint skip = (pos + 1u >= taps) ? 0u : (taps - 1u - pos);
            uint slot = (skip == 0u) ? ((pos + 1u - taps) % cap) : 0u;
            float acc_c = 0.0f;
            for (uint k = 0u; k < taps; ++k) {
                float uv = 0.0f;
                if (k >= skip) {
                    uv = (k + 1u == taps) ? u : ring[ulong(slot) * 2048ul + c];
                    slot = (slot + 1u == cap) ? 0u : (slot + 1u);
                }
                float wk = bf16_w ? mk_bf16_load(cw, x.mat[0].w, even_w, wbase + k)
                                  : mk_load(cw, x.mat[0].w, x.mat[0].sdtype, wbase + k);
                acc_c += wk * uv;
            }
            arena[ulong(x.p.y) + c] = c_val * acc_c;
        }
    }
}

kernel void mk_lfm_q4_splitk_2048(device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
                                  device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
                                  constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                  uint lid [[thread_position_in_threadgroup]],
                                  uint simd [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[4];
    uint row = tgid;
    if (row >= p.m) return;
    ulong xoff = ulong(p.x) + ulong(p.row0) * p.xs;
    bool even_s = (p.s & 1ul) == 0ul, even_b = (p.b & 1ul) == 0ul;
    uint seg = lid;
    float xv[16];
    device const float *xp = (device const float *)arena + xoff + ulong(seg) * 16ul;
    float xsum = ((xoff & 3u) == 0u) ? mk_q4_load_aligned(xp, xv) : mk_q4_load(xp, xv);
    ushort4 hw = mk_q4_hwords(wb, p.w, ulong(row) * 1024ul + ulong(seg) * 8ul);
    ulong group = ulong(row) * 32ul + (seg >> 2);
    float scale = mk_bf16_load(sb, p.s, even_s, group);
    float bias = mk_bf16_load(bb, p.b, even_b, group);
    float psum = simd_sum(scale * mk_q4_dot4(xv, hw) + xsum * bias);
    if (lane == 0u) part[simd] = psum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0u) {
        arena[ulong(p.y) + ulong(p.row0) * p.ys + row] = (part[0] + part[1]) + (part[2] + part[3]);
    }
}

[[kernel, max_total_threads_per_threadgroup(480)]]
void mk_lfm_q4_splitk_7680(device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
                           device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
                           constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                           uint lid [[thread_position_in_threadgroup]],
                           uint simd [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[2][15];
    uint first = tgid * 2u;
    if (first >= p.m) return;
    ulong xoff = ulong(p.x) + ulong(p.row0) * p.xs;
    bool aligned_x = (xoff & 3u) == 0u;
    bool even_s = (p.s & 1ul) == 0ul, even_b = (p.b & 1ul) == 0ul;
    uint seg = lid;
    float xv[16];
    device const float *xp = (device const float *)arena + xoff + ulong(seg) * 16ul;
    float xsum = aligned_x ? mk_q4_load_aligned(xp, xv) : mk_q4_load(xp, xv);
    MK_UNROLL
    for (uint r = 0u; r < 2u; ++r) {
        uint row = first + r;
        float psum = 0.0f;
        if (row < p.m) {
            ushort4 hw = mk_q4_hwords(wb, p.w, ulong(row) * 3840ul + ulong(seg) * 8ul);
            ulong group = ulong(row) * 120ul + (seg >> 2);
            float scale = mk_bf16_load(sb, p.s, even_s, group);
            float bias = mk_bf16_load(bb, p.b, even_b, group);
            psum = simd_sum(scale * mk_q4_dot4(xv, hw) + xsum * bias);
        }
        if (lane == 0u) part[r][simd] = psum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u) {
        float v0 = simd_sum(lane < 15u ? part[0][lane] : 0.0f);
        float v1 = simd_sum(lane < 15u ? part[1][lane] : 0.0f);
        if (lane == 0u) {
            device float *yp = arena + ulong(p.y) + ulong(p.row0) * p.ys;
            yp[first] = v0;
            if (first + 1u < p.m) yp[first + 1u] = v1;
        }
    }
}

kernel void mk_lfm_multi_q4_splitk_2048(device const uchar *wb [[buffer(0)]], device float *arena [[buffer(1)]],
                                        constant MKX &x [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                        uint lid [[thread_position_in_threadgroup]],
                                        uint simd [[simdgroup_index_in_threadgroup]],
                                        uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[4];
    uint which = 0u, local = tgid;
    for (; which < x.count; ++which) {
        uint tiles = x.mat[which].m;
        if (local < tiles) break;
        local -= tiles;
    }
    if (which >= x.count) return;
    constant MK &p = x.p;
    constant MKMat &mat = x.mat[which];
    uint row = local;
    ulong xoff = ulong(p.x) + ulong(p.row0) * p.xs;
    bool even_s = (mat.s & 1ul) == 0ul, even_b = (mat.b & 1ul) == 0ul;
    uint seg = lid;
    float xv[16];
    device const float *xp = (device const float *)arena + xoff + ulong(seg) * 16ul;
    float xsum = ((xoff & 3u) == 0u) ? mk_q4_load_aligned(xp, xv) : mk_q4_load(xp, xv);
    ushort4 hw = mk_q4_hwords(wb, mat.w, ulong(row) * 1024ul + ulong(seg) * 8ul);
    ulong group = ulong(row) * 32ul + (seg >> 2);
    float scale = mk_bf16_load(wb, mat.s, even_s, group);
    float bias = mk_bf16_load(wb, mat.b, even_b, group);
    float psum = simd_sum(scale * mk_q4_dot4(xv, hw) + xsum * bias);
    if (lane == 0u) part[simd] = psum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0u) {
        arena[ulong(mat.y) + ulong(p.row0) * mat.ys + row] = (part[0] + part[1]) + (part[2] + part[3]);
    }
}

kernel void mk_lfm_glu_q4_splitk_2048(device const uchar *wb [[buffer(0)]], device float *arena [[buffer(1)]],
                                      constant MKX &x [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                      uint lid [[thread_position_in_threadgroup]],
                                      uint simd [[simdgroup_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float part0[2][4], part1[2][4];
    constant MK &p = x.p;
    constant MKMat &m0 = x.mat[0];
    constant MKMat &m1 = x.mat[1];
    uint first = tgid * 2u;
    if (first >= m0.m) return;
    ulong xoff = ulong(p.x) + ulong(p.row0) * p.xs;
    bool even_s0 = (m0.s & 1ul) == 0ul, even_b0 = (m0.b & 1ul) == 0ul;
    bool even_s1 = (m1.s & 1ul) == 0ul, even_b1 = (m1.b & 1ul) == 0ul;
    uint seg = lid;
    float xv[16];
    device const float *xp = (device const float *)arena + xoff + ulong(seg) * 16ul;
    float xsum = ((xoff & 3u) == 0u) ? mk_q4_load_aligned(xp, xv) : mk_q4_load(xp, xv);
    for (uint r = 0u; r < 2u; ++r) {
        uint row = first + r;
        if (row >= m0.m) continue;
        ulong seg_off = ulong(row) * 1024ul + ulong(seg) * 8ul;
        ushort4 hg = mk_q4_hwords(wb, m0.w, seg_off);
        ushort4 hu = mk_q4_hwords(wb, m1.w, seg_off);
        ulong group = ulong(row) * 32ul + (seg >> 2);
        float s0 = mk_bf16_load(wb, m0.s, even_s0, group);
        float b0 = mk_bf16_load(wb, m0.b, even_b0, group);
        float s1 = mk_bf16_load(wb, m1.s, even_s1, group);
        float b1 = mk_bf16_load(wb, m1.b, even_b1, group);
        float pg = simd_sum(s0 * mk_q4_dot4(xv, hg) + xsum * b0);
        float pu = simd_sum(s1 * mk_q4_dot4(xv, hu) + xsum * b1);
        if (lane == 0u) {
            part0[r][simd] = pg;
            part1[r][simd] = pu;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u && lane < 2u && first + lane < m0.m) {
        float g = (part0[lane][0] + part0[lane][1]) + (part0[lane][2] + part0[lane][3]);
        float u = (part1[lane][0] + part1[lane][1]) + (part1[lane][2] + part1[lane][3]);
        float a = mk_act(g, x.act_a);
        float b = mk_act(u, x.act_b);
        arena[ulong(p.y) + ulong(p.row0) * p.ys + first + lane] = (x.kind == 0u) ? (a + b) : (a * b);
    }
}

// ---- 2. BF16 KV store helper + GQA-shared Flash-Decode attention ----------------

kernel void mk_lfm_store_kv_bf16(device const float *arena [[buffer(0)]], device float *dst [[buffer(1)]],
                                 device bfloat *dst16 [[buffer(2)]], constant MK &p [[buffer(8)]],
                                 uint i [[thread_position_in_grid]]) {
    uint r = i / p.n, c = i % p.n;
    if (r >= p.rows) return;
    uint row = p.row0 + r;
    uint slot = (p.pos + row) % p.capacity;
    float v = arena[ulong(p.x) + ulong(row) * p.xs + c];
    ulong idx = ulong(slot) * p.n + c;
    dst[idx] = v;
    dst16[idx] = bfloat(v);
}

// Single-pass 16-SIMD (512-thread) 1-TG-per-Q-head 2-way unrolled Flash-Decode (span <= 512, 0 merge launch).
template <typename KV_T, typename KV4_T, bool LINEAR>
inline void mk_dec_flash_single_impl(device float *arena, device const KV_T *K, device const KV_T *V,
                                     constant MK &p, uint h, uint simd, uint lane,
                                     threadgroup float *sm, threadgroup float *sl,
                                     threadgroup float4 (*so)[32]) {
    if (h >= p.heads) return;
    uint kvh = h / (p.heads / p.kv_heads);
    uint position = p.pos + p.row0;
    uint start = (!LINEAR && p.window != 0u && position + 1u > p.window) ? (position + 1u - p.window) : 0u;
    float q_scale = p.scale * M_LOG2E_F;
    ulong qbase = ulong(p.x) + ulong(p.row0) * p.xs + ulong(h) * 128u;
    device const float *qp = arena + qbase;
    float4 q = (((qbase & 3u) == 0u) ? ((device const float4 *)qp)[lane]
                                     : float4(qp[lane * 4u], qp[lane * 4u + 1u], qp[lane * 4u + 2u], qp[lane * 4u + 3u])) * q_scale;
    float4 o(0.0f);
    float m = -FLT_MAX, l = 0.0f;
    uint slot_stride = p.kv_heads * 128u;
    uint d_off = kvh * 128u + lane * 4u;
    auto step_tok = [&](ulong base) {
        float4 k4 = float4(*(device const KV4_T *)(K + base));
        float4 v4 = float4(*(device const KV4_T *)(V + base));
        float d = simd_sum(dot(q, k4));
        float nm = max(m, d);
        float f = (l == 0.0f) ? 0.0f : metal::fast::exp2(m - nm);
        float es = metal::fast::exp2(d - nm);
        m = nm;
        l = l * f + es;
        o = o * f + es * v4;
    };
    auto step_pair = [&](ulong b0, ulong b1) {
        float4 k0 = float4(*(device const KV4_T *)(K + b0));
        float4 k1 = float4(*(device const KV4_T *)(K + b1));
        float d0 = simd_sum(dot(q, k0));
        float d1 = simd_sum(dot(q, k1));
        float4 v0 = float4(*(device const KV4_T *)(V + b0));
        float4 v1 = float4(*(device const KV4_T *)(V + b1));
        float nm = max(m, max(d0, d1));
        float f = (l == 0.0f) ? 0.0f : metal::fast::exp2(m - nm);
        float e0 = metal::fast::exp2(d0 - nm);
        float e1 = metal::fast::exp2(d1 - nm);
        m = nm;
        l = l * f + e0 + e1;
        o = o * f + e0 * v0 + e1 * v1;
    };
    uint t = start + simd;
    if (LINEAR) {
        for (; t + 16u <= position; t += 32u) {
            ulong b0 = ulong(t) * slot_stride + d_off;
            step_pair(b0, b0 + 16ul * slot_stride);
        }
        if (t <= position) step_tok(ulong(t) * slot_stride + d_off);
    } else if (p.capacity >= 32u) {
        uint slot = t <= position ? (t % p.capacity) : 0u;
        for (; t + 16u <= position; t += 32u) {
            uint slot1 = slot + 16u;
            if (slot1 >= p.capacity) slot1 -= p.capacity;
            step_pair(ulong(slot) * slot_stride + d_off, ulong(slot1) * slot_stride + d_off);
            slot += 32u;
            if (slot >= p.capacity) slot -= p.capacity;
        }
        if (t <= position) step_tok(ulong(slot) * slot_stride + d_off);
    } else {
        for (; t + 16u <= position; t += 32u)
            step_pair(ulong(t % p.capacity) * slot_stride + d_off, ulong((t + 16u) % p.capacity) * slot_stride + d_off);
        if (t <= position) step_tok(ulong(t % p.capacity) * slot_stride + d_off);
    }
    if (lane == 0u) {
        sm[simd] = m;
        sl[simd] = l;
    }
    so[simd][lane] = o;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd != 0u) return;
    float M = simd_max(lane < 16u ? sm[lane] : -FLT_MAX);
    float4 acc(0.0f);
    float L = 0.0f;
    for (uint s = 0u; s < 16u; ++s) {
        float ls = sl[s];
        if (ls > 0.0f) {
            float f = metal::fast::exp2(sm[s] - M);
            L += ls * f;
            acc += so[s][lane] * f;
        }
    }
    float4 res = L > 0.0f ? (acc / L) : float4(0.0f);
    if (p.flags & MK_DEC_GATED) {
        res *= mk_act(arena[ulong(p.z) + ulong(p.row0) * p.zs + h], p.act_b);
    }
    ulong out_off = ulong(p.y) + ulong(p.row0) * p.ys + ulong(h) * 128u;
    if ((out_off & 3u) == 0u) {
        ((device float4 *)(arena + out_off))[lane] = res;
    } else {
        device float *out = arena + out_off;
        out[lane * 4u] = res.x; out[lane * 4u + 1u] = res.y;
        out[lane * 4u + 2u] = res.z; out[lane * 4u + 3u] = res.w;
    }
}

#define MK_DEC_FLASH_SINGLE_KERNEL(NAME, KV_T, KV4_T, LINEAR) \
[[kernel, max_total_threads_per_threadgroup(512)]] \
void NAME(device float *arena [[buffer(0)]], device const KV_T *K [[buffer(1)]], \
          device const KV_T *V [[buffer(2)]], constant MK &p [[buffer(8)]], \
          uint tgid [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]], \
          uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup float sm[16], sl[16]; \
    threadgroup float4 so[16][32]; \
    mk_dec_flash_single_impl<KV_T, KV4_T, LINEAR>(arena, K, V, p, tgid, simd, lane, sm, sl, so); \
}
MK_DEC_FLASH_SINGLE_KERNEL(mk_dec_flash_single_f32, float, float4, false)
MK_DEC_FLASH_SINGLE_KERNEL(mk_dec_flash_single_f32_linear, float, float4, true)
MK_DEC_FLASH_SINGLE_KERNEL(mk_dec_flash_single_bf16, bfloat, bfloat4, false)
MK_DEC_FLASH_SINGLE_KERNEL(mk_dec_flash_single_bf16_linear, bfloat, bfloat4, true)

// Partitioned 4-SIMD 2-way unrolled GQA-shared Flash-Decode (span > 512, P partitions/KV head -> mk_dec_flash_merge).
template <typename KV_T, typename KV4_T, bool LINEAR>
inline void mk_dec_flash_part_impl(device float *arena, device const KV_T *K, device const KV_T *V,
                                   device float *parts, constant MK &p,
                                   uint tgid, uint simd, uint lane,
                                   threadgroup float (*sm)[4], threadgroup float (*sl)[4],
                                   threadgroup float4 (*so)[4][32]) {
    uint P = p.m;
    uint kvh = tgid / P, part = tgid % P;
    if (kvh >= p.kv_heads) return;
    uint position = p.pos + p.row0;
    uint start = (!LINEAR && p.window != 0u && position + 1u > p.window) ? (position + 1u - p.window) : 0u;
    uint t_lo = start + part * p.taps;
    uint t_hi = min(position + 1u, t_lo + p.taps);

    float q_scale = p.scale * M_LOG2E_F;
    ulong qbase = ulong(p.x) + ulong(p.row0) * p.xs + ulong(kvh) * 4u * 128u;
    bool aligned_q = (qbase & 3u) == 0u;
    float4 q[4], o[4];
    float m[4], l[4];
    for (uint g = 0u; g < 4u; ++g) {
        device const float *qp = arena + qbase + ulong(g) * 128u;
        q[g] = (aligned_q ? ((device const float4 *)qp)[lane]
                          : float4(qp[lane * 4u], qp[lane * 4u + 1u], qp[lane * 4u + 2u], qp[lane * 4u + 3u])) * q_scale;
        o[g] = float4(0.0f);
        m[g] = -FLT_MAX;
        l[g] = 0.0f;
    }

    uint slot_stride = p.kv_heads * 128u;
    uint d_off = kvh * 128u + lane * 4u;
    auto step_tok = [&](ulong base) {
        float4 k4 = float4(*(device const KV4_T *)(K + base));
        float4 v4 = float4(*(device const KV4_T *)(V + base));
        float ds[4] = {
            simd_sum(dot(q[0], k4)), simd_sum(dot(q[1], k4)),
            simd_sum(dot(q[2], k4)), simd_sum(dot(q[3], k4))
        };
        for (uint g = 0u; g < 4u; ++g) {
            float dot_g = ds[g];
            float nm = max(m[g], dot_g);
            float f = (l[g] == 0.0f) ? 0.0f : metal::fast::exp2(m[g] - nm);
            float es = metal::fast::exp2(dot_g - nm);
            m[g] = nm;
            l[g] = l[g] * f + es;
            o[g] = o[g] * f + es * v4;
        }
    };
    auto step_pair = [&](ulong b0, ulong b1) {
        float4 k0 = float4(*(device const KV4_T *)(K + b0));
        float4 k1 = float4(*(device const KV4_T *)(K + b1));
        float d0[4] = {
            simd_sum(dot(q[0], k0)), simd_sum(dot(q[1], k0)),
            simd_sum(dot(q[2], k0)), simd_sum(dot(q[3], k0))
        };
        float d1[4] = {
            simd_sum(dot(q[0], k1)), simd_sum(dot(q[1], k1)),
            simd_sum(dot(q[2], k1)), simd_sum(dot(q[3], k1))
        };
        float4 v0 = float4(*(device const KV4_T *)(V + b0));
        float4 v1 = float4(*(device const KV4_T *)(V + b1));
        for (uint g = 0u; g < 4u; ++g) {
            float nm = max(m[g], max(d0[g], d1[g]));
            float f = (l[g] == 0.0f) ? 0.0f : metal::fast::exp2(m[g] - nm);
            float e0 = metal::fast::exp2(d0[g] - nm);
            float e1 = metal::fast::exp2(d1[g] - nm);
            m[g] = nm;
            l[g] = l[g] * f + e0 + e1;
            o[g] = o[g] * f + e0 * v0 + e1 * v1;
        }
    };
    uint t = t_lo + simd;
    if (LINEAR) {
        for (; t + 4u < t_hi; t += 8u) {
            ulong b0 = ulong(t) * slot_stride + d_off;
            step_pair(b0, b0 + 4ul * slot_stride);
        }
        if (t < t_hi) step_tok(ulong(t) * slot_stride + d_off);
    } else if (p.capacity >= 8u) {
        uint slot = t < t_hi ? (t % p.capacity) : 0u;
        for (; t + 4u < t_hi; t += 8u) {
            uint slot1 = slot + 4u;
            if (slot1 >= p.capacity) slot1 -= p.capacity;
            step_pair(ulong(slot) * slot_stride + d_off, ulong(slot1) * slot_stride + d_off);
            slot += 8u;
            if (slot >= p.capacity) slot -= p.capacity;
        }
        if (t < t_hi) step_tok(ulong(slot) * slot_stride + d_off);
    } else {
        for (; t + 4u < t_hi; t += 8u)
            step_pair(ulong(t % p.capacity) * slot_stride + d_off, ulong((t + 4u) % p.capacity) * slot_stride + d_off);
        if (t < t_hi) step_tok(ulong(t % p.capacity) * slot_stride + d_off);
    }

    for (uint g = 0u; g < 4u; ++g) {
        if (lane == 0u) {
            sm[g][simd] = m[g];
            sl[g][simd] = l[g];
        }
        so[g][simd][lane] = o[g];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint h = kvh * 4u + simd;
    float m0 = sm[simd][0], m1 = sm[simd][1], m2 = sm[simd][2], m3 = sm[simd][3];
    float M = max(max(m0, m1), max(m2, m3));
    float4 acc(0.0f);
    float L = 0.0f;
    for (uint s = 0u; s < 4u; ++s) {
        float ls = sl[simd][s];
        if (ls > 0.0f) {
            float f = metal::fast::exp2(sm[simd][s] - M);
            L += ls * f;
            acc += so[simd][s][lane] * f;
        }
    }
    if (P == 1u) {
        float4 res = L > 0.0f ? (acc / L) : float4(0.0f);
        if (p.flags & MK_DEC_GATED) {
            float gate_v = mk_act(arena[ulong(p.z) + ulong(p.row0) * p.zs + h], p.act_b);
            res *= gate_v;
        }
        ulong out_off = ulong(p.y) + ulong(p.row0) * p.ys + ulong(h) * 128u;
        if ((out_off & 3u) == 0u) {
            ((device float4 *)(arena + out_off))[lane] = res;
        } else {
            device float *out = arena + out_off;
            out[lane * 4u] = res.x; out[lane * 4u + 1u] = res.y;
            out[lane * 4u + 2u] = res.z; out[lane * 4u + 3u] = res.w;
        }
    } else {
        device float *dst = parts + ulong(h * P + part) * 132ul;
        if (lane == 0u) { dst[0] = M; dst[1] = L; }
        *(device float4 *)(dst + 4u + lane * 4u) = acc;
    }
}

#define MK_DEC_FLASH_KERNEL(NAME, KV_T, KV4_T, LINEAR) \
kernel void NAME(device float *arena [[buffer(0)]], device const KV_T *K [[buffer(1)]], \
                 device const KV_T *V [[buffer(2)]], device float *parts [[buffer(3)]], \
                 constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]], \
                 uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup float sm[4][4], sl[4][4]; \
    threadgroup float4 so[4][4][32]; \
    mk_dec_flash_part_impl<KV_T, KV4_T, LINEAR>(arena, K, V, parts, p, tgid, simd, lane, sm, sl, so); \
}
MK_DEC_FLASH_KERNEL(mk_dec_flash_part_f32, float, float4, false)
MK_DEC_FLASH_KERNEL(mk_dec_flash_part_f32_linear, float, float4, true)
MK_DEC_FLASH_KERNEL(mk_dec_flash_part_bf16, bfloat, bfloat4, false)
MK_DEC_FLASH_KERNEL(mk_dec_flash_part_bf16_linear, bfloat, bfloat4, true)

// 4-SIMD parallel merge (128 threads/TG, grid = heads * 4 * 128).
kernel void mk_dec_flash_merge(device float *arena [[buffer(0)]], device const float *parts [[buffer(1)]],
                               constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                               uint simd [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tmp[4][32];
    uint P = p.m;
    uint h = tgid / 4u;
    if (h >= p.heads) return;
    uint d = (tgid % 4u) * 32u + lane;
    float m0 = -FLT_MAX, l0 = 0.0f;
    if (lane < P) {
        device const float *src = parts + ulong(h * P + lane) * 132ul;
        m0 = src[0];
        l0 = src[1];
    }
    float m1 = -FLT_MAX, l1 = 0.0f;
    if (P > 32u && lane + 32u < P) {
        device const float *src = parts + ulong(h * P + lane + 32u) * 132ul;
        m1 = src[0];
        l1 = src[1];
    }
    float M = simd_max(max(m0, m1));
    float w0 = (lane < P && l0 > 0.0f) ? metal::fast::exp2(m0 - M) : 0.0f;
    float w1 = (P > 32u && lane + 32u < P && l1 > 0.0f) ? metal::fast::exp2(m1 - M) : 0.0f;
    float total_L = simd_sum(l0 * w0 + l1 * w1);
    float acc = 0.0f;
    device const float *base = parts + ulong(h * P) * 132ul + 4u + d;
    for (uint j = simd; j < P; j += 4u) {
        float wj = (j < 32u) ? simd_shuffle(w0, j) : simd_shuffle(w1, j - 32u);
        acc += wj * base[ulong(j) * 132ul];
    }
    tmp[simd][lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u) {
        float tot = (tmp[0][lane] + tmp[1][lane]) + (tmp[2][lane] + tmp[3][lane]);
        float out_v = total_L > 0.0f ? (tot / total_L) : 0.0f;
        if (p.flags & MK_DEC_GATED) {
            out_v *= mk_act(arena[ulong(p.z) + ulong(p.row0) * p.zs + h], p.act_b);
        }
        arena[ulong(p.y) + ulong(p.row0) * p.ys + ulong(h) * 128u + d] = out_v;
    }
}

// ---- 3. Double-buffered register-A BF16 MMA Q4 prefill kernels (group=64, BF16 s/b) ----

inline float mk_lfm_load_bf16(device const uchar *base, ulong byte_off) {
    ushort h = *(device const ushort *)(base + byte_off);
    return as_type<float>(uint(h) << 16);
}

inline void mk_lfm_swizzle_4m(uint t, uint m_tiles, uint n_tiles, uint BM, uint BN,
                              thread uint &y_row, thread uint &y_col) {
    uint group_size = 4u * n_tiles;
    uint group_id = t / group_size;
    uint first_m = group_id * 4u;
    uint group_m = min(m_tiles - first_m, 4u);
    uint rem = t % group_size;
    y_row = (first_m + rem % group_m) * BM;
    y_col = (rem / group_m) * BN;
}

// BM=64, BN=16, BK=64, 64 threads (2 SIMDs: 8*simd + 16*i rows x 16 cols), double-buffered Ws, packed_ushort4 fetch.
template <bool X16>
inline void mk_lfm_mm_bf16_impl(device const uchar *wb, device const uchar *sb, device const uchar *bb,
                                device float *arena, ulong w_off, ulong s_off, ulong b_off,
                                uint M, uint K, uint N, uint x_base, uint row0, uint xs, ulong y_off, uint ys,
                                uint y_row, uint y_col, uint lid, uint simd, uint lane,
                                threadgroup bfloat *Ws) {
    constexpr uint BN = 16u, BK = 64u, LDW = 72u;
    uint qid = lane / 4u;
    uint sm = (qid & 4u) + (lane / 2u) % 4u;
    uint sn = (qid & 2u) * 2u + (lane % 2u) * 2u;

    simdgroup_float8x8 C[4][2];
    MK_UNROLL
    for (uint i = 0u; i < 4u; ++i) MK_UNROLL for (uint j = 0u; j < 2u; ++j)
        C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    device const float *xr32 = arena + ulong(x_base) + ulong(row0) * xs;
    device const bfloat *xr16 = (device const bfloat *)(arena + x_base) + ulong(row0) * xs;
    device const float *xa32[4];
    device const bfloat *xa16[4];
    MK_UNROLL
    for (uint i = 0u; i < 4u; ++i) {
        ulong row_off = ulong(min(y_row + 8u * simd + 16u * i + sm, M - 1u)) * xs + sn;
        xa32[i] = xr32 + row_off;
        xa16[i] = xr16 + row_off;
    }

    uint row = lid / 4u;
    uint col = (lid % 4u) * 16u;
    uint o = min(y_col + row, N - 1u);
    device const uchar *wp = wb + w_off + ulong(o) * (K / 2u) + (col / 2u);
    ulong so_r = s_off + ulong(o) * (K / 64u) * 2ul;
    ulong bo_r = b_off + ulong(o) * (K / 64u) * 2ul;

    ushort4 cw;
    float sv, bv;
    auto fetch = [&](uint k0) {
        uint g = k0 / 64u;
        cw = ushort4(*(device const packed_ushort4 *)(wp + k0 / 2u));
        sv = mk_lfm_load_bf16(sb, so_r + g * 2ul);
        bv = mk_lfm_load_bf16(bb, bo_r + g * 2ul);
    };
    auto store = [&](threadgroup bfloat *wt) {
        threadgroup bfloat4 *wd = (threadgroup bfloat4 *)(wt + row * LDW + col);
        MK_UNROLL
        for (uint q = 0u; q < 4u; ++q) {
            uint u = cw[q];
            float4 nib = float4(float(u & 0xfu), float((u >> 4) & 0xfu), float((u >> 8) & 0xfu), float(u >> 12));
            wd[q] = bfloat4(fma(nib, sv, bv));
        }
    };

    fetch(0u);
    store(Ws);
    if (BK < K) fetch(BK);
    uint buf = 0u;
    for (uint k0 = 0u; k0 < K; k0 += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const bfloat *wt = Ws + buf * (BN * LDW);
        MK_UNROLL
        for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_bfloat8x8 A[4], B[2];
            MK_UNROLL
            for (uint i = 0u; i < 4u; ++i) {
                if (X16) {
                    bfloat2 v = *(device const bfloat2 *)(xa16[i] + k0 + kk);
                    A[i].thread_elements()[0] = v.x;
                    A[i].thread_elements()[1] = v.y;
                } else {
                    float2 v = *(device const float2 *)(xa32[i] + k0 + kk);
                    A[i].thread_elements()[0] = bfloat(v.x);
                    A[i].thread_elements()[1] = bfloat(v.y);
                }
            }
            MK_UNROLL
            for (uint j = 0u; j < 2u; ++j)
                simdgroup_load(B[j], wt + (j * 8u) * LDW + kk, LDW, ulong2(0), true);
            MK_UNROLL
            for (uint i = 0u; i < 4u; ++i) MK_UNROLL for (uint j = 0u; j < 2u; ++j)
                simdgroup_multiply_accumulate(C[i][j], A[i], B[j], C[i][j]);
        }
        if (k0 + BK < K) {
            store(Ws + (1u - buf) * (BN * LDW));
            if (k0 + 2u * BK < K) fetch(k0 + 2u * BK);
        }
        buf = 1u - buf;
    }

    device float *yp = arena + y_off;
    MK_UNROLL
    for (uint i = 0u; i < 4u; ++i) {
        uint row_m = y_row + 8u * simd + 16u * i + sm;
        if (row_m >= M) continue;
        device float *out = yp + ulong(row_m) * ys;
        MK_UNROLL
        for (uint j = 0u; j < 2u; ++j) {
            uint col_n = y_col + j * 8u + sn;
            if (col_n < N) out[col_n] = C[i][j].thread_elements()[0];
            if (col_n + 1u < N) out[col_n + 1u] = C[i][j].thread_elements()[1];
        }
    }
}

#define MK_LFM_QMM_BF16(NAME, X16) \
[[kernel, max_total_threads_per_threadgroup(64)]] \
void NAME(device const uchar *w [[buffer(0)]], device const uchar *s [[buffer(1)]], \
          device const uchar *b [[buffer(2)]], device float *arena [[buffer(3)]], \
          constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]], \
          uint lid [[thread_position_in_threadgroup]], \
          uint simd [[simdgroup_index_in_threadgroup]], \
          uint lane [[thread_index_in_simdgroup]]) { \
    alignas(16) threadgroup bfloat Ws[2u * 16u * 72u]; \
    uint n_tiles = (p.m + 15u) / 16u; \
    uint y_col = (tgid % n_tiles) * 16u; \
    uint y_row = (tgid / n_tiles) * 64u; \
    mk_lfm_mm_bf16_impl<X16>(w, s, b, arena, p.w, p.s, p.b, p.rows, p.n, p.m, \
                             p.x, p.row0, p.xs, ulong(p.y) + ulong(p.row0) * p.ys, p.ys, \
                             y_row, y_col, lid, simd, lane, Ws); \
}
MK_LFM_QMM_BF16(mk_lfm_qmm_bf16_g64, false)
MK_LFM_QMM_BF16(mk_lfm_qmm_bf16_g64_x16, true)

#define MK_LFM_MULTI_BF16(NAME, X16) \
[[kernel, max_total_threads_per_threadgroup(64)]] \
void NAME(device const uchar *w [[buffer(0)]], device float *arena [[buffer(1)]], \
          constant MKX &x [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]], \
          uint lid [[thread_position_in_threadgroup]], \
          uint simd [[simdgroup_index_in_threadgroup]], \
          uint lane [[thread_index_in_simdgroup]]) { \
    alignas(16) threadgroup bfloat Ws[2u * 16u * 72u]; \
    uint m_tiles = (x.p.rows + 63u) / 64u; \
    uint t = tgid, k = 0u; \
    for (; k + 1u < x.count; ++k) { \
        uint nt = ((x.mat[k].m + 15u) / 16u) * m_tiles; \
        if (t < nt) break; \
        t -= nt; \
    } \
    if (k >= x.count) return; \
    uint N = x.mat[k].m, n_tiles = (N + 15u) / 16u; \
    uint y_col = (t % n_tiles) * 16u, y_row = (t / n_tiles) * 64u; \
    mk_lfm_mm_bf16_impl<X16>(w, w, w, arena, x.mat[k].w, x.mat[k].s, x.mat[k].b, \
                             x.p.rows, x.p.n, N, x.p.x, x.p.row0, x.p.xs, \
                             ulong(x.mat[k].y) + ulong(x.p.row0) * x.mat[k].ys, x.mat[k].ys, \
                             y_row, y_col, lid, simd, lane, Ws); \
}
MK_LFM_MULTI_BF16(mk_lfm_multi_bf16_g64, false)
MK_LFM_MULTI_BF16(mk_lfm_multi_bf16_g64_x16, true)

// BM=128, BN=16, BK=64, 128 threads (4 SIMDs: 4x1 x 32x16), double-buffered Ws[2][2][16*72], packed_ushort4.
template <bool X16, bool OUT16>
inline void mk_lfm_glu_bf16_impl(device const uchar *wb, device float *arena, constant MKX &x,
                                 uint tgid, uint lid, uint simd, uint lane, threadgroup bfloat *Ws) {
    constexpr uint BM = 128u, BN = 16u, BK = 64u, LDW = 72u;
    constexpr uint WTILE = BN * LDW;

    constant MK &p = x.p;
    constant MKMat &m0 = x.mat[0];
    constant MKMat &m1 = x.mat[1];
    uint M = p.rows, K = p.n, N = m0.m;
    uint m_tiles = (M + BM - 1u) / BM;
    uint n_tiles = (N + BN - 1u) / BN;
    if (tgid >= m_tiles * n_tiles) return;
    uint y_row = 0u, y_col = 0u;
    mk_lfm_swizzle_4m(tgid, m_tiles, n_tiles, BM, BN, y_row, y_col);

    uint qid = lane / 4u;
    uint sm = (qid & 4u) + (lane / 2u) % 4u;
    uint sn = (qid & 2u) * 2u + (lane % 2u) * 2u;

    simdgroup_float8x8 Cg[4][2], Cu[4][2];
    MK_UNROLL
    for (uint i = 0u; i < 4u; ++i) MK_UNROLL for (uint j = 0u; j < 2u; ++j) {
        Cg[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        Cu[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    device const float *xr32 = arena + ulong(p.x) + ulong(p.row0) * p.xs;
    device const bfloat *xr16 = (device const bfloat *)(arena + p.x) + ulong(p.row0) * p.xs;
    device const float *xa32[4];
    device const bfloat *xa16[4];
    MK_UNROLL
    for (uint i = 0u; i < 4u; ++i) {
        ulong row_off = ulong(min(y_row + simd * 32u + i * 8u + sm, M - 1u)) * p.xs + sn;
        xa32[i] = xr32 + row_off;
        xa16[i] = xr16 + row_off;
    }

    uint w_mat = lid / 64u;
    uint row = (lid & 63u) / 4u;
    uint col = (lid & 3u) * 16u;
    uint o = min(y_col + row, N - 1u);
    ulong mw = (w_mat == 0u) ? m0.w : m1.w;
    ulong ms = (w_mat == 0u) ? m0.s : m1.s;
    ulong mb = (w_mat == 0u) ? m0.b : m1.b;
    uint k_bytes = K / 2u, g_stride = K / 64u;
    device const uchar *wp = wb + mw + ulong(o) * k_bytes + (col / 2u);
    ulong so_r = ms + ulong(o) * g_stride * 2ul;
    ulong bo_r = mb + ulong(o) * g_stride * 2ul;

    ushort4 cw;
    float sv, bv;
    auto fetch = [&](uint k0) {
        uint g = k0 / 64u;
        cw = ushort4(*(device const packed_ushort4 *)(wp + k0 / 2u));
        sv = mk_lfm_load_bf16(wb, so_r + g * 2ul);
        bv = mk_lfm_load_bf16(wb, bo_r + g * 2ul);
    };
    auto store = [&](threadgroup bfloat *wt) {
        threadgroup bfloat4 *wd = (threadgroup bfloat4 *)(wt + w_mat * WTILE + row * LDW + col);
        MK_UNROLL
        for (uint q = 0u; q < 4u; ++q) {
            uint u = cw[q];
            float4 nib = float4(float(u & 0xfu), float((u >> 4) & 0xfu), float((u >> 8) & 0xfu), float(u >> 12));
            wd[q] = bfloat4(fma(nib, sv, bv));
        }
    };

    fetch(0u);
    store(Ws);
    if (BK < K) fetch(BK);
    uint buf = 0u;
    for (uint k0 = 0u; k0 < K; k0 += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const bfloat *wt = Ws + buf * (2u * WTILE);
        MK_UNROLL
        for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_bfloat8x8 A[4], Bg[2], Bu[2];
            MK_UNROLL
            for (uint i = 0u; i < 4u; ++i) {
                if (X16) {
                    bfloat2 v = *(device const bfloat2 *)(xa16[i] + k0 + kk);
                    A[i].thread_elements()[0] = v.x;
                    A[i].thread_elements()[1] = v.y;
                } else {
                    float2 v = *(device const float2 *)(xa32[i] + k0 + kk);
                    A[i].thread_elements()[0] = bfloat(v.x);
                    A[i].thread_elements()[1] = bfloat(v.y);
                }
            }
            MK_UNROLL
            for (uint j = 0u; j < 2u; ++j) {
                simdgroup_load(Bg[j], wt + (j * 8u) * LDW + kk, LDW, ulong2(0), true);
                simdgroup_load(Bu[j], wt + WTILE + (j * 8u) * LDW + kk, LDW, ulong2(0), true);
            }
            MK_UNROLL
            for (uint i = 0u; i < 4u; ++i) MK_UNROLL for (uint j = 0u; j < 2u; ++j) {
                simdgroup_multiply_accumulate(Cg[i][j], A[i], Bg[j], Cg[i][j]);
                simdgroup_multiply_accumulate(Cu[i][j], A[i], Bu[j], Cu[i][j]);
            }
        }
        if (k0 + BK < K) {
            store(Ws + (1u - buf) * (2u * WTILE));
            if (k0 + 2u * BK < K) fetch(k0 + 2u * BK);
        }
        buf = 1u - buf;
    }

    ulong yp_off = ulong(p.y) + ulong(p.row0) * p.ys;
    device float *yp = arena + yp_off;
    device bfloat *yp16 = (device bfloat *)(arena + p.y) + ulong(p.row0) * p.ys;
    MK_UNROLL
    for (uint i = 0u; i < 4u; ++i) {
        uint row_m = y_row + simd * 32u + i * 8u + sm;
        if (row_m >= M) continue;
        ulong row_off = ulong(row_m) * p.ys;
        device float *out = yp + row_off;
        device bfloat *out16 = yp16 + row_off;
        bool even_y = ((yp_off + row_off) & 1ul) == 0ul;
        MK_UNROLL
        for (uint j = 0u; j < 2u; ++j) {
            uint col_n = y_col + j * 8u + sn;
            if (OUT16) {
                float a0 = mk_act(Cg[i][j].thread_elements()[0], x.act_a);
                float b0 = mk_act(Cu[i][j].thread_elements()[0], x.act_b);
                float r0 = (x.kind == 0u) ? (a0 + b0) : (a0 * b0);
                if (col_n + 1u < N) {
                    float a1 = mk_act(Cg[i][j].thread_elements()[1], x.act_a);
                    float b1 = mk_act(Cu[i][j].thread_elements()[1], x.act_b);
                    float r1 = (x.kind == 0u) ? (a1 + b1) : (a1 * b1);
                    *(device bfloat2 *)(out16 + col_n) = bfloat2(float2(r0, r1));
                } else if (col_n < N) {
                    out16[col_n] = bfloat(r0);
                }
            } else {
                float a0 = mk_act(Cg[i][j].thread_elements()[0], x.act_a);
                float b0 = mk_act(Cu[i][j].thread_elements()[0], x.act_b);
                float r0 = (x.kind == 0u) ? (a0 + b0) : (a0 * b0);
                if (even_y && col_n + 1u < N) {
                    float a1 = mk_act(Cg[i][j].thread_elements()[1], x.act_a);
                    float b1 = mk_act(Cu[i][j].thread_elements()[1], x.act_b);
                    float r1 = (x.kind == 0u) ? (a1 + b1) : (a1 * b1);
                    *(device float2 *)(out + col_n) = float2(r0, r1);
                } else {
                    if (col_n < N) out[col_n] = r0;
                    if (col_n + 1u < N) {
                        float a1 = mk_act(Cg[i][j].thread_elements()[1], x.act_a);
                        float b1 = mk_act(Cu[i][j].thread_elements()[1], x.act_b);
                        out[col_n + 1u] = (x.kind == 0u) ? (a1 + b1) : (a1 * b1);
                    }
                }
            }
        }
    }
}

#define MK_LFM_GLU_BF16(NAME, X16, OUT16) \
[[kernel, max_total_threads_per_threadgroup(128)]] \
void NAME(device const uchar *wb [[buffer(0)]], device float *arena [[buffer(1)]], \
          constant MKX &x [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]], \
          uint lid [[thread_position_in_threadgroup]], \
          uint simd [[simdgroup_index_in_threadgroup]], \
          uint lane [[thread_index_in_simdgroup]]) { \
    alignas(16) threadgroup bfloat Ws[2u * 2u * 16u * 72u]; \
    mk_lfm_glu_bf16_impl<X16, OUT16>(wb, arena, x, tgid, lid, simd, lane, Ws); \
}
MK_LFM_GLU_BF16(mk_lfm_glu_bf16_g64, false, false)
MK_LFM_GLU_BF16(mk_lfm_glu_bf16_g64_out16, false, true)
MK_LFM_GLU_BF16(mk_lfm_glu_bf16_g64_x16, true, false)
MK_LFM_GLU_BF16(mk_lfm_glu_bf16_g64_x16_out16, true, true)

// ---- 4. TGEMM-staged BF16 MMA prefill Flash-Attention (D=128, BQ=32, BK=16/32) ----

template <bool GATED, bool OUT16, uint BK>
inline void mk_lfm_attention_bf16_tile(device float *arena, device const bfloat *Kc, device const bfloat *Vc,
                                       constant MK &p, uint tgid, uint lid, uint simd, uint lane,
                                       threadgroup bfloat *Ks, threadgroup bfloat *Vs) {
    constexpr uint LD = 136u;
    constexpr uint NKS = BK / 8u;
    constexpr uint LOAD_ITERS = BK / 16u;
    uint NQ = (p.rows + 31u) / 32u;
    uint q0 = (NQ - 1u - tgid / p.heads) * 32u;
    uint h = tgid % p.heads;
    uint kvh = h / (p.heads / p.kv_heads);

    uint first = p.pos + p.row0;
    uint kL = first + p.rows;
    uint origin = (p.window != 0u && first + 1u > p.window) ? (first + 1u - p.window) : 0u;
    uint qpos0 = first + q0;
    uint qlast = first + min(q0 + 32u, p.rows) - 1u;
    ulong slot_words = ulong(p.kv_heads) * 128ul;

    uint qid = lane / 4u;
    uint sm = (qid & 4u) + (lane / 2u) % 4u;
    uint sn = (qid & 2u) * 2u + (lane % 2u) * 2u;
    uint r = q0 + 8u * simd + sm;
    bool row_ok = (r < p.rows);
    uint row = p.row0 + (row_ok ? r : 0u);
    uint row_pos = p.pos + row;

    simdgroup_bfloat8x8 Q[16];
    simdgroup_float8x8 O[16];
    {
        device const float *qp = arena + ulong(p.x) + ulong(row) * p.xs + ulong(h) * 128ul + sn;
        MK_UNROLL
        for (uint dd = 0u; dd < 16u; ++dd) {
            float2 v = row_ok ? *(device const float2 *)(qp + 8u * dd) : float2(0.0f);
            Q[dd].thread_elements()[0] = bfloat(v.x);
            Q[dd].thread_elements()[1] = bfloat(v.y);
            O[dd] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    uint kb_first = 0u;
    if (p.window != 0u && qpos0 + 1u > p.window) {
        kb_first = (qpos0 + 1u - p.window - origin) / BK;
    }
    uint kb_end = min((kL - origin + BK - 1u) / BK, (qlast + 1u - origin + BK - 1u) / BK);
    const float scale = p.scale * M_LOG2E_F;
    float max_score = -FLT_MAX;
    float sum_score = 0.0f;

    uint lj0 = lid / 8u, ld0 = (lid % 8u) * 16u;

    for (uint kb = kb_first; kb < kb_end; ++kb) {
        if (kb > kb_first) threadgroup_barrier(mem_flags::mem_threadgroup);
        uint c0 = origin + kb * BK;
        MK_UNROLL
        for (uint it = 0u; it < LOAD_ITERS; ++it) {
            uint lj = it * 16u + lj0;
            threadgroup bfloat4 *kd = (threadgroup bfloat4 *)(Ks + lj * LD + ld0);
            threadgroup bfloat4 *vd = (threadgroup bfloat4 *)(Vs + lj * LD + ld0);
            uint key = c0 + lj;
            if (key < kL) {
                ulong slot = ulong(key < p.capacity ? key : key % p.capacity) * slot_words + ulong(kvh) * 128ul + ld0;
                device const bfloat4 *ks = (device const bfloat4 *)(Kc + slot);
                device const bfloat4 *vs = (device const bfloat4 *)(Vc + slot);
                MK_UNROLL
                for (uint e = 0u; e < 4u; ++e) {
                    kd[e] = ks[e];
                    vd[e] = vs[e];
                }
            } else {
                MK_UNROLL
                for (uint e = 0u; e < 4u; ++e) {
                    kd[e] = bfloat4(float4(0.0f));
                    vd[e] = bfloat4(float4(0.0f));
                }
            }
        }
        simdgroup_float8x8 S[NKS];
        MK_UNROLL
        for (uint j = 0u; j < NKS; ++j) S[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        MK_UNROLL
        for (uint dd = 0u; dd < 16u; ++dd) {
            MK_UNROLL
            for (uint j = 0u; j < NKS; ++j) {
                simdgroup_bfloat8x8 Kf;
                simdgroup_load(Kf, Ks + (j * 8u) * LD + dd * 8u, LD, ulong2(0), true);
                simdgroup_multiply_accumulate(S[j], Q[dd], Kf, S[j]);
            }
        }

        bool all_visible = (c0 + (BK - 1u) < kL) && (c0 + (BK - 1u) <= qpos0) && (p.window == 0u || qlast < c0 + p.window);
        uint orig_vis_mask = 0u;
        float tile_max = -FLT_MAX;
        MK_UNROLL
        for (uint j = 0u; j < NKS; ++j) {
            MK_UNROLL
            for (uint jj = 0u; jj < 2u; ++jj) {
                float sc = S[j].thread_elements()[jj] * scale;
                uint col = c0 + j * 8u + sn + jj;
                bool visible = row_ok && (all_visible || (col < kL && col <= row_pos && (p.window == 0u || row_pos < col + p.window)));
                if (visible) {
                    orig_vis_mask |= (1u << (j * 2u + jj));
                    tile_max = max(tile_max, sc);
                }
                S[j].thread_elements()[jj] = visible ? sc : -FLT_MAX;
            }
        }

        uint row_vis_mask = orig_vis_mask;
        row_vis_mask |= simd_shuffle_xor(row_vis_mask, ushort(1));
        row_vis_mask |= simd_shuffle_xor(row_vis_mask, ushort(8));
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, ushort(1)));
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, ushort(8)));

        bool tile_has = (row_vis_mask != 0u);
        float new_max = tile_has ? ((sum_score > 0.0f) ? max(max_score, tile_max) : tile_max) : max_score;
        float factor = tile_has ? ((sum_score > 0.0f) ? metal::fast::exp2(max_score - new_max) : 0.0f) : 1.0f;

        simdgroup_bfloat8x8 P[NKS];
        float tile_sum = 0.0f;
        MK_UNROLL
        for (uint j = 0u; j < NKS; ++j) {
            MK_UNROLL
            for (uint jj = 0u; jj < 2u; ++jj) {
                float pr = ((orig_vis_mask >> (j * 2u + jj)) & 1u)
                    ? metal::fast::exp2(S[j].thread_elements()[jj] - new_max)
                    : 0.0f;
                P[j].thread_elements()[jj] = bfloat(pr);
                tile_sum += pr;
            }
        }
        tile_sum += simd_shuffle_xor(tile_sum, ushort(1));
        tile_sum += simd_shuffle_xor(tile_sum, ushort(8));
        sum_score = sum_score * factor + tile_sum;
        max_score = new_max;

        MK_UNROLL
        for (uint id = 0u; id < 16u; ++id) {
            O[id].thread_elements()[0] *= factor;
            O[id].thread_elements()[1] *= factor;
            MK_UNROLL
            for (uint j = 0u; j < NKS; ++j) {
                simdgroup_bfloat8x8 Vf;
                simdgroup_load(Vf, Vs + (j * 8u) * LD + id * 8u, LD);
                simdgroup_multiply_accumulate(O[id], P[j], Vf, O[id]);
            }
        }
    }

    if (!row_ok) return;
    float inv_sum = (sum_score > 0.0f) ? (1.0f / sum_score) : 0.0f;
    float out_scale = GATED ? (inv_sum * mk_act(arena[ulong(p.z) + ulong(row) * p.zs + h], p.act_b)) : inv_sum;
    if (OUT16) {
        device bfloat *out16 = (device bfloat *)(arena + p.y) + ulong(row) * p.ys + ulong(h) * 128ul;
        MK_UNROLL
        for (uint id = 0u; id < 16u; ++id) {
            *(device bfloat2 *)(out16 + id * 8u + sn) = bfloat2(float2(O[id].thread_elements()[0] * out_scale,
                                                                       O[id].thread_elements()[1] * out_scale));
        }
    } else {
        device float *out = arena + ulong(p.y) + ulong(row) * p.ys + ulong(h) * 128ul;
        MK_UNROLL
        for (uint id = 0u; id < 16u; ++id) {
            out[id * 8u + sn] = O[id].thread_elements()[0] * out_scale;
            out[id * 8u + sn + 1u] = O[id].thread_elements()[1] * out_scale;
        }
    }
}

#define MK_LFM_ATT_BF16(NAME, GATED, OUT16, BK) \
[[kernel, max_total_threads_per_threadgroup(128)]] \
void NAME(device float *arena [[buffer(0)]], device const bfloat *K [[buffer(1)]], \
          device const bfloat *V [[buffer(2)]], constant MK &p [[buffer(8)]], \
          uint tgid [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]], \
          uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
    alignas(16) threadgroup bfloat Ks[(BK) * 136u], Vs[(BK) * 136u]; \
    mk_lfm_attention_bf16_tile<GATED, OUT16, BK>(arena, K, V, p, tgid, lid, simd, lane, Ks, Vs); \
}
MK_LFM_ATT_BF16(mk_lfm_attention_bf16, false, false, 32u)
MK_LFM_ATT_BF16(mk_lfm_attention_bf16_gated, true, false, 32u)
MK_LFM_ATT_BF16(mk_lfm_attention_bf16_out16, false, true, 32u)
MK_LFM_ATT_BF16(mk_lfm_attention_bf16_gated_out16, true, true, 32u)
