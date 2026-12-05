// Single-KV-read GQA-8 and GQA-4 FP32 split attention kernels + lightweight
// 128-thread merge kernel supporting arbitrary power-of-two stripe counts B <= 1024.
// Avoids 8x redundant sliding/global KV reads and eliminates % p.capacity
// integer modulo when the active KV prefix is contiguous from slot 0.

inline bool attention_gqa_fast_valid_blocks(uint blocks) {
    return blocks >= 1u && blocks <= 1024u && (blocks & (blocks - 1u)) == 0u;
}

template<uint HeadsPerSimd>
inline void attention_gqa_split_impl(device const float *queries,
                                     device const float *keys,
                                     device const float *values,
                                     device const uchar *sink,
                                     device float *states,
                                     constant P &p,
                                     uint kv_head, uint block,
                                     uint q_base_head, uint lane) {
    const uint start = attention_mlx_start(p);
    const uint n = attention_mlx_length(p);

    float4 q[HeadsPerSimd];
    float4 o[HeadsPerSimd];
    float maximum[HeadsPerSimd];
    float denom[HeadsPerSimd];

    #pragma unroll
    for (uint h = 0; h < HeadsPerSimd; ++h) {
        q[h] = p.scale * ((device const float4 *)(queries + ulong(q_base_head + h) * 128u))[lane];
        o[h] = float4(0.0f);
        if (block == 0u) {
            maximum[h] = weight(sink, p.offset, p.dtype, q_base_head + h);
            denom[h] = 1.0f;
        } else {
            maximum[h] = -3.4028234663852886e38f;
            denom[h] = 0.0f;
        }
    }

    if (start == 0u && n <= p.capacity) {
        const ulong row_stride = ulong(p.kv_heads) * 128u;
        const ulong kv_off = ulong(kv_head) * 128u + lane * 4u;
        const ulong step1 = ulong(p.k) * row_stride;
        uint i = block;
        ulong base = kv_off + ulong(i) * row_stride;
        for (; i + p.k < n; i += 2u * p.k) {
            float4 k0 = *((device const float4 *)(keys + base));
            float4 k1 = *((device const float4 *)(keys + base + step1));
            float4 v0 = *((device const float4 *)(values + base));
            float4 v1 = *((device const float4 *)(values + base + step1));
            float s0[HeadsPerSimd], s1[HeadsPerSimd];
            #pragma unroll
            for (uint h = 0; h < HeadsPerSimd; ++h) {
                float4 qh = q[h];
                s0[h] = simd_sum(qh.x * k0.x + qh.y * k0.y + qh.z * k0.z + qh.w * k0.w);
                s1[h] = simd_sum(qh.x * k1.x + qh.y * k1.y + qh.z * k1.z + qh.w * k1.w);
            }
            #pragma unroll
            for (uint h = 0; h < HeadsPerSimd; ++h) {
                float next0 = max(maximum[h], s0[h]);
                float f0 = fast::exp(maximum[h] - next0);
                float p0 = fast::exp(s0[h] - next0);
                float d0 = denom[h] * f0 + p0;
                float4 o0 = o[h] * f0 + p0 * v0;

                float next1 = max(next0, s1[h]);
                float f1 = fast::exp(next0 - next1);
                float p1 = fast::exp(s1[h] - next1);
                denom[h] = d0 * f1 + p1;
                o[h] = o0 * f1 + p1 * v1;
                maximum[h] = next1;
            }
            base += 2u * step1;
        }
        for (; i < n; i += p.k) {
            float4 k0 = *((device const float4 *)(keys + base));
            float4 v0 = *((device const float4 *)(values + base));
            float s0[HeadsPerSimd];
            #pragma unroll
            for (uint h = 0; h < HeadsPerSimd; ++h) {
                float4 qh = q[h];
                s0[h] = simd_sum(qh.x * k0.x + qh.y * k0.y + qh.z * k0.z + qh.w * k0.w);
            }
            #pragma unroll
            for (uint h = 0; h < HeadsPerSimd; ++h) {
                float next0 = max(maximum[h], s0[h]);
                float f0 = fast::exp(maximum[h] - next0);
                float p0 = fast::exp(s0[h] - next0);
                denom[h] = denom[h] * f0 + p0;
                o[h] = o[h] * f0 + p0 * v0;
                maximum[h] = next0;
            }
            base += step1;
        }
    } else {
        for (uint i = block; i < n; i += p.k) {
            const ulong base = attention_mlx_base(p, start + i, kv_head, lane);
            float4 k0 = *((device const float4 *)(keys + base));
            float4 v0 = *((device const float4 *)(values + base));
            float s0[HeadsPerSimd];
            #pragma unroll
            for (uint h = 0; h < HeadsPerSimd; ++h) {
                float4 qh = q[h];
                s0[h] = simd_sum(qh.x * k0.x + qh.y * k0.y + qh.z * k0.z + qh.w * k0.w);
            }
            #pragma unroll
            for (uint h = 0; h < HeadsPerSimd; ++h) {
                float next0 = max(maximum[h], s0[h]);
                float f0 = fast::exp(maximum[h] - next0);
                float p0 = fast::exp(s0[h] - next0);
                denom[h] = denom[h] * f0 + p0;
                o[h] = o[h] * f0 + p0 * v0;
                maximum[h] = next0;
            }
        }
    }

    #pragma unroll
    for (uint h = 0; h < HeadsPerSimd; ++h) {
        const ulong state = (ulong(q_base_head + h) * p.k + block) * 130u;
        if (lane == 0u) {
            states[state + 128u] = maximum[h];
            states[state + 129u] = denom[h];
        }
        states[state + lane * 4u + 0u] = o[h].x;
        states[state + lane * 4u + 1u] = o[h].y;
        states[state + lane * 4u + 2u] = o[h].z;
        states[state + lane * 4u + 3u] = o[h].w;
    }
}

// 1 SIMD (32 threads) processes all 8 query heads sharing one kv_head.
// Grid: kv_heads * p.k * 32, threadgroup: 32.
kernel void attention_gqa8_split_fp32(device const float *queries [[buffer(0)]],
                                      device const float *keys [[buffer(1)]],
                                      device const float *values [[buffer(2)]],
                                      device const uchar *sink [[buffer(3)]],
                                      device float *states [[buffer(4)]],
                                      constant P &p [[buffer(8)]],
                                      uint3 grid [[threadgroup_position_in_grid]],
                                      uint3 tptg [[threads_per_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]]) {
    if (!attention_mlx_valid(p) || !attention_gqa_fast_valid_blocks(p.k)) return;
    if (p.heads != p.kv_heads * 8u || tptg.x * tptg.y * tptg.z != 32u) return;
    const uint kv_head = grid.x / p.k;
    const uint block = grid.x % p.k;
    if (kv_head >= p.kv_heads) return;
    attention_gqa_split_impl<8>(queries, keys, values, sink, states, p,
                                kv_head, block, kv_head * 8u, lane);
}

// 2 SIMDs (64 threads) for GQA8 (4 heads per SIMD) or 1 SIMD (32 threads) for GQA4.
// Grid: kv_heads * p.k * (32 * gqa/4), threadgroup: 32 * gqa/4.
kernel void attention_gqa4_split_fp32(device const float *queries [[buffer(0)]],
                                      device const float *keys [[buffer(1)]],
                                      device const float *values [[buffer(2)]],
                                      device const uchar *sink [[buffer(3)]],
                                      device float *states [[buffer(4)]],
                                      constant P &p [[buffer(8)]],
                                      uint3 grid [[threadgroup_position_in_grid]],
                                      uint3 tptg [[threads_per_threadgroup]],
                                      uint sg [[simdgroup_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]]) {
    if (!attention_mlx_valid(p) || !attention_gqa_fast_valid_blocks(p.k)) return;
    const uint gqa = p.heads / p.kv_heads;
    if (gqa != 4u && gqa != 8u) return;
    const uint simds = gqa / 4u;
    if (tptg.x * tptg.y * tptg.z != 32u * simds) return;
    const uint kv_head = grid.x / p.k;
    const uint block = grid.x % p.k;
    if (kv_head >= p.kv_heads) return;
    attention_gqa_split_impl<4>(queries, keys, values, sink, states, p,
                                kv_head, block, kv_head * gqa + sg * 4u, lane);
}

// 4 SIMDs (128 threads) for GQA8 (2 heads per SIMD), 2 SIMDs for GQA4, 1 SIMD for GQA2.
// Grid: kv_heads * p.k * (32 * gqa/2), threadgroup: 32 * gqa/2.
kernel void attention_gqa2_split_fp32(device const float *queries [[buffer(0)]],
                                      device const float *keys [[buffer(1)]],
                                      device const float *values [[buffer(2)]],
                                      device const uchar *sink [[buffer(3)]],
                                      device float *states [[buffer(4)]],
                                      constant P &p [[buffer(8)]],
                                      uint3 grid [[threadgroup_position_in_grid]],
                                      uint3 tptg [[threads_per_threadgroup]],
                                      uint sg [[simdgroup_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]]) {
    if (!attention_mlx_valid(p) || !attention_gqa_fast_valid_blocks(p.k)) return;
    const uint gqa = p.heads / p.kv_heads;
    if (gqa != 2u && gqa != 4u && gqa != 8u) return;
    const uint simds = gqa / 2u;
    if (tptg.x * tptg.y * tptg.z != 32u * simds) return;
    const uint kv_head = grid.x / p.k;
    const uint block = grid.x % p.k;
    if (kv_head >= p.kv_heads) return;
    attention_gqa_split_impl<2>(queries, keys, values, sink, states, p,
                                kv_head, block, kv_head * gqa + sg * 2u, lane);
}

// 128-thread (4-SIMD) merge across arbitrary power-of-two p.k <= 1024 blocks.
// Grid: heads * 128, threadgroup: 128.
kernel void attention_gqa_merge_fast(device const float *states [[buffer(0)]],
                                     device float *out [[buffer(1)]],
                                     constant P &p [[buffer(8)]],
                                     uint3 grid [[threadgroup_position_in_grid]],
                                     uint3 tptg [[threads_per_threadgroup]],
                                     uint sg [[simdgroup_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]]) {
    const uint head = grid.x;
    if (!attention_mlx_valid(p) || head >= p.heads ||
        !attention_gqa_fast_valid_blocks(p.k) || tptg.x * tptg.y * tptg.z != 128u) return;
    const uint tid = sg * 32u + lane;
    const ulong first = ulong(head) * p.k * 130u;

    if (p.k <= 128u) {
        threadgroup float tg_factors[128], tg_inv_denom;
        if (sg == 0u) {
            float local_max = -3.4028234663852886e38f;
            for (uint b = lane; b < p.k; b += 32u) {
                local_max = max(local_max, states[first + ulong(b) * 130u + 128u]);
            }
            const float global_max = simd_max(local_max);
            float local_den = 0.0f;
            for (uint b = lane; b < p.k; b += 32u) {
                const ulong st = first + ulong(b) * 130u;
                float factor = fast::exp(states[st + 128u] - global_max);
                tg_factors[b] = factor;
                local_den += factor * states[st + 129u];
            }
            const float global_denom = simd_sum(local_den);
            if (lane == 0u) {
                tg_inv_denom = global_denom != 0.0f ? (1.0f / global_denom) : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_denom = tg_inv_denom;
        float acc = 0.0f;
        const ulong col_first = first + tid;
        for (uint b = 0u; b < p.k; ++b) {
            acc += tg_factors[b] * states[col_first + ulong(b) * 130u];
        }
        out[ulong(head) * 128u + tid] = acc * inv_denom;
        return;
    }

    threadgroup float tg_max[4], tg_den[4], tg_o[4 * 128];

    float local_max = -3.4028234663852886e38f;
    for (uint b = tid; b < p.k; b += 128u) {
        const ulong st = first + ulong(b) * 130u;
        local_max = max(local_max, states[st + 128u]);
    }
    local_max = simd_max(local_max);
    if (lane == 0u) tg_max[sg] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float gm = simd_max(lane < 4u ? tg_max[lane] : -3.4028234663852886e38f);
        if (lane == 0u) tg_max[0] = gm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float global_max = tg_max[0];

    float local_den = 0.0f;
    for (uint b = tid; b < p.k; b += 128u) {
        const ulong st = first + ulong(b) * 130u;
        float factor = fast::exp(states[st + 128u] - global_max);
        local_den += factor * states[st + 129u];
    }
    local_den = simd_sum(local_den);
    if (lane == 0u) tg_den[sg] = local_den;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float gd = simd_sum(lane < 4u ? tg_den[lane] : 0.0f);
        if (lane == 0u) tg_den[0] = gd;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float global_denom = tg_den[0];

    float4 acc = float4(0.0f);
    for (uint b = sg; b < p.k; b += 4u) {
        const ulong st = first + ulong(b) * 130u;
        float factor = fast::exp(states[st + 128u] - global_max);
        const ulong base = st + lane * 4u;
        acc.x += factor * states[base + 0u];
        acc.y += factor * states[base + 1u];
        acc.z += factor * states[base + 2u];
        acc.w += factor * states[base + 3u];
    }
    const uint sg_off = sg * 128u + lane * 4u;
    tg_o[sg_off + 0u] = acc.x;
    tg_o[sg_off + 1u] = acc.y;
    tg_o[sg_off + 2u] = acc.z;
    tg_o[sg_off + 3u] = acc.w;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        const uint col = lane * 4u;
        float4 total = float4(tg_o[col + 0u], tg_o[col + 1u], tg_o[col + 2u], tg_o[col + 3u]) +
                       float4(tg_o[128u + col + 0u], tg_o[128u + col + 1u], tg_o[128u + col + 2u], tg_o[128u + col + 3u]) +
                       float4(tg_o[256u + col + 0u], tg_o[256u + col + 1u], tg_o[256u + col + 2u], tg_o[256u + col + 3u]) +
                       float4(tg_o[384u + col + 0u], tg_o[384u + col + 1u], tg_o[384u + col + 2u], tg_o[384u + col + 3u]);
        if (global_denom != 0.0f) total /= global_denom;
        ((device float4 *)out)[ulong(head) * 32u + lane] = total;
    }
}
