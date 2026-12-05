// DFlash 2 block-diffusion draft kernels (companion kernels for DFlash2DraftModel).
// Shared types (MK, mk_bf16, mk_load, MK_ROUND_BF16, MK_ROUND_OUT) come from kernels.metal.
#include <metal_simdgroup_matrix>

// Fast hardware MMA BF16 linear projection (N=64, K=32, 128 threads = 4 SIMDgroups per 64 output cols).
// Caller guarantees w_rows >= ceil(p.m / 64) * 64, p.n >= 32, p.n % 32 == 0, and 8-byte weight alignment.
template <uint M>
inline void df_bf16_matrix_tile(device const float *src, device const uchar *weights,
                                device float *dst, constant MK &p,
                                uint group, uint tid, uint simd, uint lane,
                                threadgroup bfloat *a) {
    constexpr uint K = 32u, L = K + 8u, N = 64u;
    const uint tiles_n = (p.m + N - 1u) / N;
    const uint r0 = (group / tiles_n) * M;
    const uint c0 = (group % tiles_n) * N;
    const uint fr = ((lane / 4u) & 4u) + (lane / 2u) % 4u;
    const uint fc = (((lane / 4u) & 2u) + lane % 2u) * 2u;
    device const bfloat *w = reinterpret_cast<device const bfloat *>(weights + p.w) + ulong(c0 + simd * 16u) * p.n;
    simdgroup_float8x8 acc[M / 8u][2];
    #pragma unroll
    for (uint i = 0u; i < M / 8u; ++i)
        for (uint j = 0u; j < 2u; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const uint rr = tid / (K / 4u), ac = tid % (K / 4u);
    const bool lo = r0 + rr < p.rows, hi = r0 + rr + 16u < p.rows;
    const device float4 *xlo = reinterpret_cast<const device float4 *>(src + p.x + ulong(p.row0 + (lo ? r0 + rr : 0u)) * p.xs);
    const device float4 *xhi = reinterpret_cast<const device float4 *>(src + p.x + ulong(p.row0 + (hi ? r0 + rr + 16u : 0u)) * p.xs);
    for (uint k = 0u; k < p.n; k += K) {
        if (rr < M) {
            reinterpret_cast<threadgroup bfloat4 *>(a + rr * L)[ac] = bfloat4(lo ? xlo[k / 4u + ac] : float4(0.0f));
        }
        if constexpr (M > 16u) {
            reinterpret_cast<threadgroup bfloat4 *>(a + (rr + 16u) * L)[ac] = bfloat4(hi ? xhi[k / 4u + ac] : float4(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kf = 0u; kf < K; kf += 8u) {
            simdgroup_bfloat8x8 af[M / 8u], bf[2];
            #pragma unroll
            for (uint i = 0u; i < M / 8u; ++i) simdgroup_load(af[i], a + i * 8u * L + kf, L);
            #pragma unroll
            for (uint i = 0u; i < 2u; ++i) simdgroup_load(bf[i], w + ulong(i * 8u) * p.n + k + kf, p.n, ulong2(0), true);
            #pragma unroll
            for (uint i = 0u; i < M / 8u; ++i)
                for (uint j = 0u; j < 2u; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint cbase = c0 + simd * 16u + fc;
    #pragma unroll
    for (uint i = 0u; i < M / 8u; ++i) {
        const uint row = r0 + i * 8u + fr;
        if (row >= p.rows) continue;
        device float *out = dst + p.y + ulong(p.row0 + row) * p.ys + cbase;
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j)
            for (uint e = 0u; e < 2u; ++e) {
                const uint col = cbase + j * 8u + e;
                if (col < p.m) {
                    const float value = acc[i][j].thread_elements()[e];
                    out[j * 8u + e] = (p.flags & MK_ROUND_OUT) ? mk_bf16(value) : value;
                }
            }
    }
}

kernel void df_bf16_matrix8(device const float *src [[buffer(0)]], device const uchar *weights [[buffer(1)]],
                            device float *dst [[buffer(2)]], constant MK &p [[buffer(8)]],
                            uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                            uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    alignas(8) threadgroup bfloat a[8u * 40u];
    df_bf16_matrix_tile<8u>(src, weights, dst, p, group, tid, simd, lane, a);
}

kernel void df_bf16_matrix32(device const float *src [[buffer(0)]], device const uchar *weights [[buffer(1)]],
                             device float *dst [[buffer(2)]], constant MK &p [[buffer(8)]],
                             uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                             uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    alignas(8) threadgroup bfloat a[32u * 40u];
    df_bf16_matrix_tile<32u>(src, weights, dst, p, group, tid, simd, lane, a);
}

// Coalesced 2-output-row-per-SIMD BF16 linear core for DFlash 2 (rows = 1..8, arbitrary p.m).
template <bool Wide>
inline void df_bf16_2xR_core(device const float *src, device const uchar *weights, device float *dst,
                             constant MK &p, uint row, uint lane) {
    float acc0[8] = {};
    float acc1[8] = {};
    const uint rows = min(p.rows, 8u);
    const bool has1 = (row + 1u) < p.m;
    const bool round_in = (p.flags & MK_ROUND_BF16) != 0u;
    const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;
    const uint xs4 = p.xs / 4u;
    device const float4 *xbase = (device const float4 *)(src + p.x + ulong(p.row0) * p.xs);
    if constexpr (Wide) {
        const uint wstride = p.n / 8u;
        device const uint4 *w8 = (device const uint4 *)(weights + p.w) + ulong(row) * wstride;
        for (uint k = lane; k < wstride; k += 32u) {
            const uint4 raw0 = w8[k];
            const ushort4 u00(ushort(raw0.x), ushort(raw0.x >> 16), ushort(raw0.y), ushort(raw0.y >> 16));
            const ushort4 u01(ushort(raw0.z), ushort(raw0.z >> 16), ushort(raw0.w), ushort(raw0.w >> 16));
            const float4 b00 = as_type<float4>(uint4(u00) << 16);
            const float4 b01 = as_type<float4>(uint4(u01) << 16);
            float4 b10 = float4(0.0f), b11 = float4(0.0f);
            if (has1) {
                const uint4 raw1 = w8[wstride + k];
                const ushort4 u10(ushort(raw1.x), ushort(raw1.x >> 16), ushort(raw1.y), ushort(raw1.y >> 16));
                const ushort4 u11(ushort(raw1.z), ushort(raw1.z >> 16), ushort(raw1.w), ushort(raw1.w >> 16));
                b10 = as_type<float4>(uint4(u10) << 16);
                b11 = as_type<float4>(uint4(u11) << 16);
            }
            #pragma unroll
            for (uint r = 0u; r < 8u; ++r) {
                if (r < rows) {
                    float4 a0 = xbase[ulong(r) * xs4 + 2u * k];
                    float4 a1 = xbase[ulong(r) * xs4 + 2u * k + 1u];
                    if (round_in) {
                        a0 = float4(mk_bf16(a0.x), mk_bf16(a0.y), mk_bf16(a0.z), mk_bf16(a0.w));
                        a1 = float4(mk_bf16(a1.x), mk_bf16(a1.y), mk_bf16(a1.z), mk_bf16(a1.w));
                    }
                    acc0[r] = fma(a0.x, b00.x, fma(a0.y, b00.y, fma(a0.z, b00.z, fma(a0.w, b00.w, acc0[r]))));
                    acc0[r] = fma(a1.x, b01.x, fma(a1.y, b01.y, fma(a1.z, b01.z, fma(a1.w, b01.w, acc0[r]))));
                    if (has1) {
                        acc1[r] = fma(a0.x, b10.x, fma(a0.y, b10.y, fma(a0.z, b10.z, fma(a0.w, b10.w, acc1[r]))));
                        acc1[r] = fma(a1.x, b11.x, fma(a1.y, b11.y, fma(a1.z, b11.z, fma(a1.w, b11.w, acc1[r]))));
                    }
                }
            }
        }
    } else {
        const uint stride = p.n / 4u;
        device const ushort4 *w4 = (device const ushort4 *)(weights + p.w) + ulong(row) * stride;
        for (uint k = lane; k < stride; k += 32u) {
            const float4 b0 = as_type<float4>(uint4(w4[k]) << 16);
            const float4 b1 = has1 ? as_type<float4>(uint4(w4[stride + k]) << 16) : float4(0.0f);
            #pragma unroll
            for (uint r = 0u; r < 8u; ++r) {
                if (r < rows) {
                    float4 a = xbase[ulong(r) * xs4 + k];
                    if (round_in) a = float4(mk_bf16(a.x), mk_bf16(a.y), mk_bf16(a.z), mk_bf16(a.w));
                    #pragma unroll
                    for (uint i = 0u; i < 4u; ++i) {
                        acc0[r] = fma(a[i], b0[i], acc0[r]);
                        if (has1) acc1[r] = fma(a[i], b1[i], acc1[r]);
                    }
                }
            }
        }
    }
    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
        if (r < rows) {
            const float s0 = simd_sum(acc0[r]);
            const float s1 = has1 ? simd_sum(acc1[r]) : 0.0f;
            if (lane == 0u) {
                device float *out = dst + p.y + ulong(p.row0 + r) * p.ys + row;
                out[0] = round_out ? mk_bf16(s0) : s0;
                if (has1) out[1] = round_out ? mk_bf16(s1) : s1;
            }
        }
    }
}

kernel void df_bf16_linear_2xR_vec(device const float *src [[buffer(0)]], device const uchar *weights [[buffer(1)]],
                                   device float *dst [[buffer(2)]], constant MK &p [[buffer(8)]],
                                   uint gid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint row = (gid / 32u) * 2u;
    if (row >= p.m) return;
    df_bf16_2xR_core<false>(src, weights, dst, p, row, lane);
}

kernel void df_bf16_linear_2xR_vec8(device const float *src [[buffer(0)]], device const uchar *weights [[buffer(1)]],
                                    device float *dst [[buffer(2)]], constant MK &p [[buffer(8)]],
                                    uint gid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint row = (gid / 32u) * 2u;
    if (row >= p.m) return;
    df_bf16_2xR_core<true>(src, weights, dst, p, row, lane);
}

// Multi-row Split-K small-M BF16 linear for DFlash 2 (8 SIMDs = 256 threads per output row, rows <= 8).
kernel void df_bf16_linear_splitk_rows(device const float *src [[buffer(0)]], device const uchar *weights [[buffer(1)]],
                                       device float *dst [[buffer(2)]], constant MK &p [[buffer(8)]],
                                       uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                       uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    if (row >= p.m) return;
    const uint rows = min(p.rows, 8u);
    const bool round_in = (p.flags & MK_ROUND_BF16) != 0u;
    const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;
    const uint stride = p.n / 4u;
    const uint xs4 = p.xs / 4u;
    device const ushort4 *w4 = (device const ushort4 *)(weights + p.w) + ulong(row) * stride;
    device const float4 *xbase = (device const float4 *)(src + p.x + ulong(p.row0) * p.xs);
    float acc[8] = {};
    for (uint k = tid; k < stride; k += 256u) {
        const float4 b = as_type<float4>(uint4(w4[k]) << 16);
        #pragma unroll
        for (uint r = 0u; r < 8u; ++r) {
            if (r < rows) {
                float4 a = xbase[ulong(r) * xs4 + k];
                if (round_in) a = float4(mk_bf16(a.x), mk_bf16(a.y), mk_bf16(a.z), mk_bf16(a.w));
                acc[r] = fma(a.w, b.w, fma(a.z, b.z, fma(a.y, b.y, fma(a.x, b.x, acc[r]))));
            }
        }
    }
    threadgroup float partials[8][8];
    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
        if (r < rows) {
            const float s = simd_sum(acc[r]);
            if (lane == 0u) partials[r][simd] = s;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u) {
        #pragma unroll
        for (uint r = 0u; r < 8u; ++r) {
            if (r < rows) {
                const float total = simd_sum(lane < 8u ? partials[r][lane] : 0.0f);
                if (lane == 0u) dst[ulong(p.y) + ulong(p.row0 + r) * p.ys + row] = round_out ? mk_bf16(total) : total;
            }
        }
    }
}

// Fast small-batch hardware MMA BF16 linear projection (M<=8, N=16, K=64, 64 threads = 2 SIMDs, 3.4 KB TG).
// Raw coalesced uint4 weight loads -> threadgroup bfloat4 -> simdgroup_bfloat8x8 MMA.
// Safe for arbitrary p.m (including unpadded vocab 200058). Requires p.rows <= 8, p.n % 64 == 0, p.w % 16 == 0.
kernel void df_bf16_mma_m8n16(device const float *src [[buffer(0)]], device const uchar *weights [[buffer(1)]],
                              device float *dst [[buffer(2)]], constant MK &p [[buffer(8)]],
                              uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                              uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint K = 64u, L = 72u;
    alignas(16) threadgroup bfloat a[8u * L];
    alignas(16) threadgroup bfloat b[16u * L];
    const uint c0 = group * 16u;
    const uint rows = min(p.rows, 8u);
    const uint ar = tid / 8u, ac = (tid % 8u) * 8u;
    const uint wc = tid / 4u, wk = (tid % 4u) * 16u;
    const bool a_ok = ar < rows;
    const bool w_ok = (c0 + wc) < p.m;
    const device float4 *xp = reinterpret_cast<const device float4 *>(src + p.x + ulong(p.row0 + (a_ok ? ar : 0u)) * p.xs);
    const uint wstride8 = p.n / 8u;
    const device uint4 *wp = reinterpret_cast<const device uint4 *>(weights + p.w) + ulong(w_ok ? (c0 + wc) : 0u) * wstride8;
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint k = 0u; k < p.n; k += K) {
        const float4 v0 = a_ok ? xp[(k + ac) / 4u] : float4(0.0f);
        const float4 v1 = a_ok ? xp[(k + ac) / 4u + 1u] : float4(0.0f);
        reinterpret_cast<threadgroup bfloat4 *>(a + ar * L + ac)[0] = bfloat4(v0);
        reinterpret_cast<threadgroup bfloat4 *>(a + ar * L + ac)[1] = bfloat4(v1);
        threadgroup uint4 *bd = reinterpret_cast<threadgroup uint4 *>(b + wc * L + wk);
        bd[0] = w_ok ? wp[(k + wk) / 8u] : uint4(0u);
        bd[1] = w_ok ? wp[(k + wk) / 8u + 1u] : uint4(0u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kf = 0u; kf < K; kf += 8u) {
            simdgroup_bfloat8x8 af, bf;
            simdgroup_load(af, a + kf, L);
            simdgroup_load(bf, b + simd * 8u * L + kf, L, ulong2(0), true);
            simdgroup_multiply_accumulate(acc, af, bf, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint fr = ((lane / 4u) & 4u) + (lane / 2u) % 4u;
    const uint fc = (((lane / 4u) & 2u) + lane % 2u) * 2u;
    if (fr < rows) {
        const uint col = c0 + simd * 8u + fc;
        const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;
        device float *out = dst + p.y + ulong(p.row0 + fr) * p.ys + col;
        if (col < p.m) {
            const float v0 = acc.thread_elements()[0];
            out[0] = round_out ? mk_bf16(v0) : v0;
        }
        if (col + 1u < p.m) {
            const float v1 = acc.thread_elements()[1];
            out[1] = round_out ? mk_bf16(v1) : v1;
        }
    }
}

// Split-K Direct-read hardware MMA BF16 linear projection (M<=8, N=16, K=64, 64 threads = 2 SIMDs, 1.15 KB TG).
// Loads weight 8x8 fragments straight from L1/L2 via simdgroup_load without TG staging, and shards K across
// `p.taps` splits (`splits == 1` writes directly to dst; `splits > 1` writes FP32 partials to `dst`).
// Requires p.rows <= 8, (p.m % 16 == 0 or w_rows >= ceil(p.m/16)*16 for splits==1), p.n % 64 == 0, p.w % 16 == 0, p.x % 4 == 0, p.xs % 4 == 0.
kernel void df_bf16_mma_m8n16_direct(device const float *src [[buffer(0)]], device const uchar *weights [[buffer(1)]],
                                     device float *dst [[buffer(2)]], constant MK &p [[buffer(8)]],
                                     uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                     uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint K = 64u, L = 72u;
    alignas(16) threadgroup bfloat a[8u * L];
    const uint n_tiles = (p.m + 15u) / 16u;
    const uint splits = max(p.taps, 1u);
    const uint split = group / n_tiles;
    if (split >= splits) return;
    const uint c0 = (group % n_tiles) * 16u;
    if (c0 >= p.m) return;
    const uint rows = min(p.rows, 8u);
    const uint k_blocks = p.n / 64u;
    const uint kb0 = (k_blocks * split) / splits;
    const uint kb1 = (k_blocks * (split + 1u)) / splits;
    const uint ar = tid / 8u, ac = (tid % 8u) * 8u;
    const bool a_ok = ar < rows;
    const device float4 *xp = reinterpret_cast<const device float4 *>(src + p.x + ulong(p.row0 + (a_ok ? ar : 0u)) * p.xs);
    const device bfloat *w_base = reinterpret_cast<const device bfloat *>(weights + p.w) + ulong(c0 + simd * 8u) * p.n;
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint kb = kb0; kb < kb1; ++kb) {
        const uint k = kb * 64u;
        const float4 v0 = a_ok ? xp[(k + ac) / 4u] : float4(0.0f);
        const float4 v1 = a_ok ? xp[(k + ac) / 4u + 1u] : float4(0.0f);
        reinterpret_cast<threadgroup bfloat4 *>(a + ar * L + ac)[0] = bfloat4(v0);
        reinterpret_cast<threadgroup bfloat4 *>(a + ar * L + ac)[1] = bfloat4(v1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kf = 0u; kf < K; kf += 8u) {
            simdgroup_bfloat8x8 af, bf;
            simdgroup_load(af, a + kf, L);
            simdgroup_load(bf, w_base + k + kf, p.n, ulong2(0), true);
            simdgroup_multiply_accumulate(acc, af, bf, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint fr = ((lane / 4u) & 4u) + (lane / 2u) % 4u;
    const uint fc = (((lane / 4u) & 2u) + lane % 2u) * 2u;
    if (fr < rows) {
        const uint col = c0 + simd * 8u + fc;
        const float v0 = acc.thread_elements()[0];
        const float v1 = acc.thread_elements()[1];
        if (splits == 1u) {
            const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;
            device float *out = dst + p.y + ulong(p.row0 + fr) * p.ys + col;
            if (col < p.m) out[0] = round_out ? mk_bf16(v0) : v0;
            if (col + 1u < p.m) out[1] = round_out ? mk_bf16(v1) : v1;
        } else {
            device float *out = dst + (ulong(split) * rows + fr) * p.m + col;
            out[0] = v0;
            out[1] = v1;
        }
    }
}

// Single-dispatch in-threadgroup Split-K Direct-read hardware MMA BF16 linear (M<=8, N=8, K=64).
// Splits K across `SIMDS` independent simdgroups (`SIMDS * 32` threads/TG), using private a_tg[SIMDS]
// and simdgroup_barrier inside the K loop so simdgroups never cross-synchronize until the final reduction.
// Eliminates intermediate split-K DRAM round-trips and df_bf16_splitk_reduce barriers.
// Requires p.rows <= 8, p.m % 8 == 0, p.n >= 256, p.n % 64 == 0, p.w % 16 == 0, p.x % 4 == 0, p.xs % 4 == 0.
// Shared 128B-coalesced in-threadgroup Split-K BF16 hardware MMA core (M<=8, N=8, K=64).
// Caller guarantees a_tg/b_tg are [SIMDS][8 * 72] and red is [SIMDS][64].
template <uint SIMDS>
inline void mk_bf16_mma_m8n8_intg_splitk_core(
    device const float *src, uint x_off, uint xs, uint row0, uint rows, bool round_out,
    device const uchar *weights, ulong w_off,
    device float *dst, uint y_off, uint ys,
    uint n, uint m, uint c0, uint simd, uint lane,
    threadgroup bfloat (*a_tg)[8u * 72u], threadgroup bfloat (*b_tg)[8u * 72u],
    threadgroup float (*red)[64u]) {
    constexpr uint K = 64u, L = 72u;
    if (c0 >= m || simd >= SIMDS) return;
    const uint k_blocks = n / 64u;
    const uint kb0 = (k_blocks * simd) / SIMDS;
    const uint kb1 = (k_blocks * (simd + 1u)) / SIMDS;
    const uint ar = lane / 4u;
    const uint ac = (lane % 4u) * 16u;
    const bool a_ok = ar < rows;
    const device float4 *xp = reinterpret_cast<const device float4 *>(src + x_off + ulong(row0 + (a_ok ? ar : 0u)) * xs);
    const device uchar *w_row = weights + w_off + ulong(min(c0 + ar, m - 1u)) * ulong(n) * 2ul;
    threadgroup bfloat *my_a = a_tg[simd];
    threadgroup bfloat *my_b = b_tg[simd];

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint kb = kb0; kb < kb1; ++kb) {
        const uint k = kb * 64u;
        const uint xk4 = (k + ac) / 4u;
        const float4 v0 = a_ok ? xp[xk4] : float4(0.0f);
        const float4 v1 = a_ok ? xp[xk4 + 1u] : float4(0.0f);
        const float4 v2 = a_ok ? xp[xk4 + 2u] : float4(0.0f);
        const float4 v3 = a_ok ? xp[xk4 + 3u] : float4(0.0f);
        threadgroup bfloat4 *ad = reinterpret_cast<threadgroup bfloat4 *>(my_a + ar * L + ac);
        ad[0] = bfloat4(v0);
        ad[1] = bfloat4(v1);
        ad[2] = bfloat4(v2);
        ad[3] = bfloat4(v3);
        const device uint4 *wp = reinterpret_cast<const device uint4 *>(w_row + ulong(k + ac) * 2ul);
        threadgroup uint4 *bd = reinterpret_cast<threadgroup uint4 *>(my_b + ar * L + ac);
        bd[0] = wp[0];
        bd[1] = wp[1];
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kf = 0u; kf < K; kf += 8u) {
            simdgroup_bfloat8x8 af, bf;
            simdgroup_load(af, my_a + kf, L);
            simdgroup_load(bf, my_b + kf, L, ulong2(0), true);
            simdgroup_multiply_accumulate(acc, af, bf, acc);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint fr = ((lane / 4u) & 4u) + (lane / 2u) % 4u;
    const uint fc = (((lane / 4u) & 2u) + lane % 2u) * 2u;
    red[simd][fr * 8u + fc] = acc.thread_elements()[0];
    red[simd][fr * 8u + fc + 1u] = acc.thread_elements()[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd == 0u && fr < rows) {
        const uint i0 = fr * 8u + fc;
        const uint i1 = i0 + 1u;
        float v0, v1;
        if constexpr (SIMDS == 4u) {
            v0 = (red[0][i0] + red[1][i0]) + (red[2][i0] + red[3][i0]);
            v1 = (red[0][i1] + red[1][i1]) + (red[2][i1] + red[3][i1]);
        } else {
            v0 = red[0][i0] + red[1][i0];
            v1 = red[0][i1] + red[1][i1];
        }
        const uint col = c0 + fc;
        device float *out = dst + y_off + ulong(row0 + fr) * ys + col;
        if (col < m) out[0] = round_out ? mk_bf16(v0) : v0;
        if (col + 1u < m) out[1] = round_out ? mk_bf16(v1) : v1;
    }
}

kernel void mk_bf16_mma_m8n8_intg_splitk(device const float *src [[buffer(0)]], device const uchar *weights [[buffer(1)]],
                                         device float *dst [[buffer(2)]], constant MK &p [[buffer(8)]],
                                         uint group [[threadgroup_position_in_grid]],
                                         uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup bfloat a_tg[4][8u * 72u];
    alignas(16) threadgroup bfloat b_tg[4][8u * 72u];
    alignas(16) threadgroup float red[4][64u];
    const uint rows = min(p.rows, 8u);
    const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;
    mk_bf16_mma_m8n8_intg_splitk_core<4u>(
        src, p.x, p.xs, p.row0, rows, round_out,
        weights, p.w, dst, p.y, p.ys,
        p.n, p.m, group * 8u, simd, lane, a_tg, b_tg, red);
}

// Direct-read hardware MMA BF16 linear projection (M<=8, N=32, K=64, 128 threads = 4 SIMDs).
// Caller guarantees w_rows >= ((p.m + 31) / 32) * 32, p.n % 64 == 0, p.w % 16 == 0, p.x % 4 == 0, p.xs % 4 == 0.
kernel void df_bf16_mma_m8n32_direct(device const float *src [[buffer(0)]], device const uchar *weights [[buffer(1)]],
                                     device float *dst [[buffer(2)]], constant MK &p [[buffer(8)]],
                                     uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                     uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint K = 64u, L = 72u;
    alignas(16) threadgroup bfloat a[8u * L];
    const uint c0 = group * 32u;
    if (c0 >= p.m) return;
    const uint rows = min(p.rows, 8u);
    const uint ar = tid / 16u, ac = (tid % 16u) * 4u;
    const bool a_ok = ar < rows;
    const device float4 *xp = reinterpret_cast<const device float4 *>(src + p.x + ulong(p.row0 + (a_ok ? ar : 0u)) * p.xs);
    const device bfloat *w_base = reinterpret_cast<const device bfloat *>(weights + p.w) + ulong(c0 + simd * 8u) * p.n;
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint k = 0u; k < p.n; k += K) {
        const float4 v = a_ok ? xp[(k + ac) / 4u] : float4(0.0f);
        reinterpret_cast<threadgroup bfloat4 *>(a + ar * L + ac)[0] = bfloat4(v);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kf = 0u; kf < K; kf += 8u) {
            simdgroup_bfloat8x8 af, bf;
            simdgroup_load(af, a + kf, L);
            simdgroup_load(bf, w_base + k + kf, p.n, ulong2(0), true);
            simdgroup_multiply_accumulate(acc, af, bf, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint fr = ((lane / 4u) & 4u) + (lane / 2u) % 4u;
    const uint fc = (((lane / 4u) & 2u) + lane % 2u) * 2u;
    if (fr < rows) {
        const uint col = c0 + simd * 8u + fc;
        const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;
        device float *out = dst + p.y + ulong(p.row0 + fr) * p.ys + col;
        if (col < p.m) {
            const float v0 = acc.thread_elements()[0];
            out[0] = round_out ? mk_bf16(v0) : v0;
        }
        if (col + 1u < p.m) {
            const float v1 = acc.thread_elements()[1];
            out[1] = round_out ? mk_bf16(v1) : v1;
        }
    }
}

// Direct-read FP32 hardware MMA MLX affine 4-bit group-64 projection (M<=8, N=32, K=64, 128 threads = 4 SIMDs).
// Reads Q4 codes, scales, and biases directly via mk_word/mk_load (arbitrary byte alignment safe).
// Fast 1-SIMD (32-thread) BM=8, BN=16, BK=32 FP32 hardware MMA MLX Q4 g64 linear (rows<=8).
// 2.3 KB TG memory, lockstep simdgroup_barrier, L1-cached direct arena float2 reads.
// Grid: ((p.m + 15) / 16) * 32, group 32. Buffers: 0=src, 1=wb, 2=sb, 3=bb, 4=dst.
kernel void df_mlx_q4_g64_s1_m8n16(device const float *src [[buffer(0)]], device const uchar *wb [[buffer(1)]],
                                   device const uchar *sb [[buffer(2)]], device const uchar *bb [[buffer(3)]],
                                   device float *dst [[buffer(4)]], constant MK &p [[buffer(8)]],
                                   uint tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint LDW = 36u;
    alignas(16) threadgroup float Ws[16u * LDW];
    const uint y_col = tgid * 16u;
    if (y_col >= p.m) return;
    const uint rows = min(p.rows, 8u);
    const uint row_words = p.n / 8u;
    const uint row_groups = p.n / 64u;
    const bool round_in = (p.flags & MK_ROUND_BF16) != 0u;
    const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;

    const uint qid = lane / 4u;
    const uint sm = (qid & 4u) + (lane / 2u) % 4u;
    const uint sn = (qid & 2u) * 2u + (lane % 2u) * 2u;
    const device float *xa = src + p.x + ulong(p.row0 + min(sm, rows - 1u)) * p.xs + sn;
    const uint row_l = lane / 2u;
    const uint half_k = lane & 1u;
    const uint col_l = y_col + row_l;

    simdgroup_float8x8 C0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0u; k0 < p.n; k0 += 32u) {
        threadgroup float4 *wd = reinterpret_cast<threadgroup float4 *>(Ws + row_l * LDW + half_k * 16u);
        if (col_l < p.m) {
            const uint seg = (k0 / 16u) + half_k;
            const uint g = seg / 4u;
            const ulong gr = ulong(col_l) * row_groups + g;
            const float sc = mk_load_sb_any(sb, p.s, p.sdtype, gr);
            const float bi = mk_load_sb_any(bb, p.b, p.bdtype, gr);
            const ulong wbase = ulong(col_l) * row_words + seg * 2u;
            const uint2 cw = mk_load_u2_any(wb, p.w + wbase * 4ul);
            const uint c0 = cw.x;
            const uint c1 = cw.y;
            wd[0] = float4(float(c0 & 0xfu), float((c0 >> 4) & 0xfu), float((c0 >> 8) & 0xfu), float((c0 >> 12) & 0xfu)) * sc + bi;
            wd[1] = float4(float((c0 >> 16) & 0xfu), float((c0 >> 20) & 0xfu), float((c0 >> 24) & 0xfu), float((c0 >> 28) & 0xfu)) * sc + bi;
            wd[2] = float4(float(c1 & 0xfu), float((c1 >> 4) & 0xfu), float((c1 >> 8) & 0xfu), float((c1 >> 12) & 0xfu)) * sc + bi;
            wd[3] = float4(float((c1 >> 16) & 0xfu), float((c1 >> 20) & 0xfu), float((c1 >> 24) & 0xfu), float((c1 >> 28) & 0xfu)) * sc + bi;
        } else {
            wd[0] = float4(0.0f); wd[1] = float4(0.0f); wd[2] = float4(0.0f); wd[3] = float4(0.0f);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_float8x8 A, B0, B1;
            const float2 av = *reinterpret_cast<const device float2 *>(xa + k0 + kk);
            A.thread_elements()[0] = round_in ? mk_bf16(av.x) : av.x;
            A.thread_elements()[1] = round_in ? mk_bf16(av.y) : av.y;
            threadgroup const float *p0 = Ws + ulong(sn) * LDW + kk + sm;
            B0.thread_elements()[0] = p0[0];
            B0.thread_elements()[1] = p0[LDW];
            threadgroup const float *p1 = Ws + ulong(8u + sn) * LDW + kk + sm;
            B1.thread_elements()[0] = p1[0];
            B1.thread_elements()[1] = p1[LDW];
            simdgroup_multiply_accumulate(C0, A, B0, C0);
            simdgroup_multiply_accumulate(C1, A, B1, C1);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sm < rows) {
        device float *out = dst + p.y + ulong(p.row0 + sm) * p.ys;
        const uint o0 = y_col + sn;
        const uint o1 = y_col + 8u + sn;
        for (uint e = 0u; e < 2u; ++e) {
            if (o0 + e < p.m) {
                const float v = C0.thread_elements()[e];
                out[o0 + e] = round_out ? mk_bf16(v) : v;
            }
            if (o1 + e < p.m) {
                const float v = C1.thread_elements()[e];
                out[o1 + e] = round_out ? mk_bf16(v) : v;
            }
        }
    }
}

// Fused multi-matrix direct-read MMA BF16 projection (M<=8, N=16, 64 threads = 2 SIMDs per tile).
// Used for Q+K+V (propose) and K+V (commitContext) sharing the same input and weight buffer.
kernel void df_multi_bf16_mma_m8n16_direct(device const float *src [[buffer(0)]], device const uchar *weights [[buffer(1)]],
                                           device float *dst [[buffer(2)]], constant MKX &x [[buffer(8)]],
                                           uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                           uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constant MK &p = x.p;
    uint which = 0u;
    uint local_tile = group;
    for (; which < x.count; ++which) {
        const uint n_tiles = (x.mat[which].m + 15u) / 16u;
        if (local_tile < n_tiles) break;
        local_tile -= n_tiles;
    }
    if (which >= x.count) return;

    constexpr uint K = 64u, L = 72u;
    alignas(16) threadgroup bfloat a[8u * L];
    const uint c0 = local_tile * 16u;
    const uint m_mat = x.mat[which].m;
    const uint rows = min(p.rows, 8u);
    const uint ar = tid / 8u, ac = (tid % 8u) * 8u;
    const bool a_ok = ar < rows;
    const device float4 *xp = reinterpret_cast<const device float4 *>(src + p.x + ulong(p.row0 + (a_ok ? ar : 0u)) * p.xs);
    const device bfloat *w_base = reinterpret_cast<const device bfloat *>(weights + x.mat[which].w) + ulong(c0 + simd * 8u) * p.n;
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint k = 0u; k < p.n; k += K) {
        const float4 v0 = a_ok ? xp[(k + ac) / 4u] : float4(0.0f);
        const float4 v1 = a_ok ? xp[(k + ac) / 4u + 1u] : float4(0.0f);
        reinterpret_cast<threadgroup bfloat4 *>(a + ar * L + ac)[0] = bfloat4(v0);
        reinterpret_cast<threadgroup bfloat4 *>(a + ar * L + ac)[1] = bfloat4(v1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kf = 0u; kf < K; kf += 8u) {
            simdgroup_bfloat8x8 af, bf;
            simdgroup_load(af, a + kf, L);
            simdgroup_load(bf, w_base + k + kf, p.n, ulong2(0), true);
            simdgroup_multiply_accumulate(acc, af, bf, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint fr = ((lane / 4u) & 4u) + (lane / 2u) % 4u;
    const uint fc = (((lane / 4u) & 2u) + lane % 2u) * 2u;
    if (fr < rows) {
        const uint col = c0 + simd * 8u + fc;
        const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;
        device float *out = dst + x.mat[which].y + ulong(p.row0 + fr) * x.mat[which].ys + col;
        if (col < m_mat) {
            const float v0 = acc.thread_elements()[0];
            out[0] = round_out ? mk_bf16(v0) : v0;
        }
        if (col + 1u < m_mat) {
            const float v1 = acc.thread_elements()[1];
            out[1] = round_out ? mk_bf16(v1) : v1;
        }
    }
}

// Fused multi-matrix 128B-coalesced 4-SIMD in-TG split-K BF16 hardware MMA (M<=8, N=8, K=64).
// Grid: sum((mat[k].m + 7) / 8) * 128, group 128. Buffers: 0=src, 1=weights, 2=dst.
kernel void df_multi_bf16_mma_m8n8_coal_sk4(
    device const float *src [[buffer(0)]], device const uchar *weights [[buffer(1)]],
    device float *dst [[buffer(2)]], constant MKX &x [[buffer(8)]],
    uint group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constant MK &p = x.p;
    uint which = 0u;
    uint local_tile = group;
    for (; which < x.count; ++which) {
        const uint n_tiles = (x.mat[which].m + 7u) / 8u;
        if (local_tile < n_tiles) break;
        local_tile -= n_tiles;
    }
    if (which >= x.count) return;
    alignas(16) threadgroup bfloat a_tg[4][8u * 72u];
    alignas(16) threadgroup bfloat b_tg[4][8u * 72u];
    alignas(16) threadgroup float red[4][64u];
    const uint rows = min(p.rows, 8u);
    const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;
    constant MKMat &mt = x.mat[which];
    mk_bf16_mma_m8n8_intg_splitk_core<4u>(
        src, p.x, p.xs, p.row0, rows, round_out,
        weights, mt.w, dst, mt.y, mt.ys,
        p.n, mt.m, local_tile * 8u, simd, lane, a_tg, b_tg, red);
}

// Fused gate + up MMA BF16 projection + inline SwiGLU (SiLU(gate) * up) for M <= 8.
// Shares threadgroup activation tile `a[8 * 72]` across gate (p.w) and up (p.s) weights.
kernel void df_bf16_gate_up_swiglu_mma(device const float *src [[buffer(0)]], device const uchar *weights [[buffer(1)]],
                                       device float *dst [[buffer(2)]], constant MK &p [[buffer(8)]],
                                       uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                       uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint K = 64u, L = 72u;
    alignas(16) threadgroup bfloat a[8u * L];
    const uint c0 = group * 16u;
    if (c0 >= p.m) return;
    const uint rows = min(p.rows, 8u);
    const uint ar = tid / 8u, ac = (tid % 8u) * 8u;
    const bool a_ok = ar < rows;
    const device float4 *xp = reinterpret_cast<const device float4 *>(src + p.x + ulong(p.row0 + (a_ok ? ar : 0u)) * p.xs);
    const ulong col_off = ulong(c0 + simd * 8u) * p.n;
    const device bfloat *wg_base = reinterpret_cast<const device bfloat *>(weights + p.w) + col_off;
    const device bfloat *wu_base = reinterpret_cast<const device bfloat *>(weights + p.s) + col_off;
    simdgroup_float8x8 acc_g = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc_u = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint k = 0u; k < p.n; k += K) {
        const float4 v0 = a_ok ? xp[(k + ac) / 4u] : float4(0.0f);
        const float4 v1 = a_ok ? xp[(k + ac) / 4u + 1u] : float4(0.0f);
        reinterpret_cast<threadgroup bfloat4 *>(a + ar * L + ac)[0] = bfloat4(v0);
        reinterpret_cast<threadgroup bfloat4 *>(a + ar * L + ac)[1] = bfloat4(v1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kf = 0u; kf < K; kf += 8u) {
            simdgroup_bfloat8x8 af, bg, bu;
            simdgroup_load(af, a + kf, L);
            simdgroup_load(bg, wg_base + k + kf, p.n, ulong2(0), true);
            simdgroup_load(bu, wu_base + k + kf, p.n, ulong2(0), true);
            simdgroup_multiply_accumulate(acc_g, af, bg, acc_g);
            simdgroup_multiply_accumulate(acc_u, af, bu, acc_u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint fr = ((lane / 4u) & 4u) + (lane / 2u) % 4u;
    const uint fc = (((lane / 4u) & 2u) + lane % 2u) * 2u;
    if (fr < rows) {
        const uint col = c0 + simd * 8u + fc;
        const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;
        device float *out = dst + p.y + ulong(p.row0 + fr) * p.ys + col;
        if (col < p.m) {
            const float g0 = acc_g.thread_elements()[0];
            const float u0 = acc_u.thread_elements()[0];
            const float res0 = (g0 * mk_sigmoid(g0)) * u0;
            out[0] = round_out ? mk_bf16(res0) : res0;
        }
        if (col + 1u < p.m) {
            const float g1 = acc_g.thread_elements()[1];
            const float u1 = acc_u.thread_elements()[1];
            const float res1 = (g1 * mk_sigmoid(g1)) * u1;
            out[1] = round_out ? mk_bf16(res1) : res1;
        }
    }
}

// Wide uint4 (8 bf16) Multi-row Split-K small-M BF16 linear for DFlash 2 (rows <= 8, n % 256 == 0, w % 16 == 0).
kernel void df_bf16_linear_splitk_rows_vec8(device const float *src [[buffer(0)]], device const uchar *weights [[buffer(1)]],
                                            device float *dst [[buffer(2)]], constant MK &p [[buffer(8)]],
                                            uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                            uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    if (row >= p.m) return;
    const uint rows = min(p.rows, 8u);
    const bool round_in = (p.flags & MK_ROUND_BF16) != 0u;
    const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;
    const uint wstride = p.n / 8u;
    const uint xs4 = p.xs / 4u;
    device const uint4 *w8 = (device const uint4 *)(weights + p.w) + ulong(row) * wstride;
    device const float4 *xbase = (device const float4 *)(src + p.x + ulong(p.row0) * p.xs);
    float acc[8] = {};
    for (uint k = tid; k < wstride; k += 256u) {
        const uint4 raw = w8[k];
        const ushort4 u0(ushort(raw.x), ushort(raw.x >> 16), ushort(raw.y), ushort(raw.y >> 16));
        const ushort4 u1(ushort(raw.z), ushort(raw.z >> 16), ushort(raw.w), ushort(raw.w >> 16));
        const float4 b0 = as_type<float4>(uint4(u0) << 16);
        const float4 b1 = as_type<float4>(uint4(u1) << 16);
        #pragma unroll
        for (uint r = 0u; r < 8u; ++r) {
            if (r < rows) {
                float4 a0 = xbase[ulong(r) * xs4 + 2u * k];
                float4 a1 = xbase[ulong(r) * xs4 + 2u * k + 1u];
                if (round_in) {
                    a0 = float4(mk_bf16(a0.x), mk_bf16(a0.y), mk_bf16(a0.z), mk_bf16(a0.w));
                    a1 = float4(mk_bf16(a1.x), mk_bf16(a1.y), mk_bf16(a1.z), mk_bf16(a1.w));
                }
                acc[r] = fma(a0.w, b0.w, fma(a0.z, b0.z, fma(a0.y, b0.y, fma(a0.x, b0.x, acc[r]))));
                acc[r] = fma(a1.w, b1.w, fma(a1.z, b1.z, fma(a1.y, b1.y, fma(a1.x, b1.x, acc[r]))));
            }
        }
    }
    threadgroup float partials[8][8];
    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
        if (r < rows) {
            const float s = simd_sum(acc[r]);
            if (lane == 0u) partials[r][simd] = s;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd < rows) {
        const uint r = simd;
        const float total = simd_sum(lane < 8u ? partials[r][lane] : 0.0f);
        if (lane == 0u) dst[ulong(p.y) + ulong(p.row0 + r) * p.ys + row] = round_out ? mk_bf16(total) : total;
    }
}

kernel void df_bf16_splitk_reduce(device const float *partials [[buffer(0)]], device float *dst [[buffer(1)]],
                                  constant MK &p [[buffer(8)]], uint gid [[thread_position_in_grid]]) {
    const uint cols4 = p.m / 4u;
    const uint rows = min(p.rows, 8u);
    const uint r = gid / cols4, c4 = gid % cols4;
    if (r >= rows) return;
    const uint splits = max(p.taps, 1u);
    device const float4 *p4 = reinterpret_cast<const device float4 *>(partials);
    float4 sum = 0.0f;
    for (uint s = 0u; s < splits; ++s) sum += p4[(ulong(s) * rows + r) * cols4 + c4];
    if ((p.flags & MK_ROUND_OUT) != 0u) sum = float4(mk_bf16(sum.x), mk_bf16(sum.y), mk_bf16(sum.z), mk_bf16(sum.w));
    reinterpret_cast<device float4 *>(dst + p.y + ulong(p.row0 + r) * p.ys)[c4] = sum;
}

inline float4 df_load_bf16_4(device const uchar *base, ulong addr) {
    if ((addr & 7ul) == 0ul) {
        ushort4 h = *(device const ushort4 *)(base + addr);
        return float4(as_type<float>(uint(h.x) << 16),
                      as_type<float>(uint(h.y) << 16),
                      as_type<float>(uint(h.z) << 16),
                      as_type<float>(uint(h.w) << 16));
    }
    if ((addr & 1ul) == 0ul) {
        device const ushort *hp = (device const ushort *)(base + addr);
        return float4(as_type<float>(uint(hp[0]) << 16),
                      as_type<float>(uint(hp[1]) << 16),
                      as_type<float>(uint(hp[2]) << 16),
                      as_type<float>(uint(hp[3]) << 16));
    }
    device const uchar *q = base + addr;
    uint h0 = uint(q[0]) | (uint(q[1]) << 8);
    uint h1 = uint(q[2]) | (uint(q[3]) << 8);
    uint h2 = uint(q[4]) | (uint(q[5]) << 8);
    uint h3 = uint(q[6]) | (uint(q[7]) << 8);
    return float4(as_type<float>(h0 << 16), as_type<float>(h1 << 16),
                  as_type<float>(h2 << 16), as_type<float>(h3 << 16));
}

inline ushort df_to_bf16_bits(float v) {
    uint bits = as_type<uint>(v);
    if ((bits & 0x7f800000u) == 0x7f800000u) return ushort(bits >> 16);
    bits = bits + 0x7fffu + ((bits >> 16) & 1u);
    return ushort(bits >> 16);
}

// Fast multi-row BF16 linear projection for small batches (p.rows <= 8, p.n % 4 == 0).
// Grid: ceil(m / 4) * 32 threads (1 SIMDgroup of 32 lanes per 4 output rows), group = 128.
// Buffers: 0 = x (float), 1 = w (bf16), 2 = y (float).
kernel void df_bf16_linear(
    device const float *src [[buffer(0)]],
    device const uchar *w_base [[buffer(1)]],
    device float *dst [[buffer(2)]],
    constant MK &p [[buffer(8)]],
    uint simd_id [[threadgroup_position_in_grid]],
    uint sidx [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    // 4 SIMDgroups per threadgroup -> reconstruct global SIMDgroup index cleanly.
    uint sg = simd_id * 4u + sidx;
    uint o0 = sg * 4u;
    if (o0 >= p.m) return;
    uint rows = min(p.rows, 8u);
    bool round_in = (p.flags & MK_ROUND_BF16) != 0u;
    bool round_out = (p.flags & MK_ROUND_OUT) != 0u;

    float acc[8][4];
    for (uint r = 0; r < rows; ++r)
        for (uint j = 0; j < 4u; ++j)
            acc[r][j] = 0.0f;

    ulong row_stride_b = ulong(p.n) * 2ul;
    ulong w0 = p.w + ulong(o0) * row_stride_b;

    for (uint k = lane * 4u; k < p.n; k += 128u) {
        float4 xv[8];
        for (uint r = 0; r < rows; ++r) {
            device const float *xp = src + ulong(p.x) + ulong(p.row0 + r) * p.xs + k;
            float4 v = float4(xp[0], xp[1], xp[2], xp[3]);
            if (round_in) v = float4(mk_bf16(v.x), mk_bf16(v.y), mk_bf16(v.z), mk_bf16(v.w));
            xv[r] = v;
        }
        ulong k_off = ulong(k) * 2ul;
        for (uint j = 0; j < 4u; ++j) {
            if (o0 + j >= p.m) break;
            float4 wv = df_load_bf16_4(w_base, w0 + ulong(j) * row_stride_b + k_off);
            for (uint r = 0; r < rows; ++r) {
                acc[r][j] += dot(xv[r], wv);
            }
        }
    }

    for (uint r = 0; r < rows; ++r) {
        for (uint j = 0; j < 4u; ++j) {
            if (o0 + j >= p.m) continue;
            float s = simd_sum(acc[r][j]);
            if (lane == 0u) {
                dst[ulong(p.y) + ulong(p.row0 + r) * p.ys + o0 + j] = round_out ? mk_bf16(s) : s;
            }
        }
    }
}

// 32x32 tiled simdgroup_float8x8 BF16 matmul for larger batches (p.rows > 8, e.g. prefill context).
// Dispatch grid: ceil(p.m / 32) * ceil(p.rows / 32) * 128 threads, group = 128 (or 2D grid -> use 1D TG).
// Using 1D threadgroups of 128 threads: tg_id decomposes into tile_m = tg_id % tiles_m, tile_r = tg_id / tiles_m.
kernel void df_bf16_linear_tile(
    device const float *src [[buffer(0)]],
    device const uchar *w_base [[buffer(1)]],
    device float *dst [[buffer(2)]],
    constant MK &p [[buffer(8)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sidx [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float xs[32][32];
    threadgroup float ws[32][32];
    threadgroup float cs[32][32];

    uint tiles_m = (p.m + 31u) / 32u;
    uint tm = tg_id % tiles_m;
    uint tr = tg_id / tiles_m;
    uint r_base = tr * 32u;
    uint m_base = tm * 32u;
    if (r_base >= p.rows || m_base >= p.m) return;

    bool round_in = (p.flags & MK_ROUND_BF16) != 0u;
    bool round_out = (p.flags & MK_ROUND_OUT) != 0u;

    uint sr = (sidx >> 1) * 16u;
    uint sm = (sidx & 1u) * 16u;

    simdgroup_float8x8 acc00 = simdgroup_float8x8(0.0f);
    simdgroup_float8x8 acc01 = simdgroup_float8x8(0.0f);
    simdgroup_float8x8 acc10 = simdgroup_float8x8(0.0f);
    simdgroup_float8x8 acc11 = simdgroup_float8x8(0.0f);

    ulong row_stride_b = ulong(p.n) * 2ul;

    // 128 threads load 32x32 = 1024 elements -> 8 elements per thread (two float4 / 4-elem chunks).
    uint lr = tid >> 3;        // 0..15
    uint lk = (tid & 7u) * 4u; // 0,4,8,...,28

    for (uint k0 = 0; k0 < p.n; k0 += 32u) {
        // Load two rows of xs and two rows of ws per thread.
        for (uint pass = 0; pass < 2u; ++pass) {
            uint tr_i = lr + pass * 16u;
            uint gr = r_base + tr_i;
            float4 xv = float4(0.0f);
            if (gr < p.rows && k0 + lk < p.n) {
                device const float *xp = src + ulong(p.x) + ulong(p.row0 + gr) * p.xs + k0 + lk;
                xv = float4(xp[0], xp[1], xp[2], xp[3]);
                if (round_in) xv = float4(mk_bf16(xv.x), mk_bf16(xv.y), mk_bf16(xv.z), mk_bf16(xv.w));
            }
            xs[tr_i][lk + 0u] = xv.x;
            xs[tr_i][lk + 1u] = xv.y;
            xs[tr_i][lk + 2u] = xv.z;
            xs[tr_i][lk + 3u] = xv.w;

            uint gm = m_base + tr_i;
            float4 wv = float4(0.0f);
            if (gm < p.m && k0 + lk < p.n) {
                wv = df_load_bf16_4(w_base, p.w + ulong(gm) * row_stride_b + ulong(k0 + lk) * 2ul);
            }
            // Store transposed into ws[k][m] so B in simdgroup_multiply_accumulate is KxN contiguous.
            ws[lk + 0u][tr_i] = wv.x;
            ws[lk + 1u][tr_i] = wv.y;
            ws[lk + 2u][tr_i] = wv.z;
            ws[lk + 3u][tr_i] = wv.w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ks = 0; ks < 32u; ks += 8u) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, &xs[sr + 0u][ks], 32);
            simdgroup_load(a1, &xs[sr + 8u][ks], 32);
            simdgroup_load(b0, &ws[ks][sm + 0u], 32);
            simdgroup_load(b1, &ws[ks][sm + 8u], 32);
            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc00, &cs[sr + 0u][sm + 0u], 32);
    simdgroup_store(acc01, &cs[sr + 0u][sm + 8u], 32);
    simdgroup_store(acc10, &cs[sr + 8u][sm + 0u], 32);
    simdgroup_store(acc11, &cs[sr + 8u][sm + 8u], 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pass = 0; pass < 2u; ++pass) {
        uint tr_i = lr + pass * 16u;
        uint gr = r_base + tr_i;
        if (gr >= p.rows) continue;
        for (uint j = 0; j < 4u; ++j) {
            uint gm = m_base + lk + j;
            if (gm < p.m) {
                float v = cs[tr_i][lk + j];
                dst[ulong(p.y) + ulong(p.row0 + gr) * p.ys + gm] = round_out ? mk_bf16(v) : v;
            }
        }
    }
}

// Grouped 2-tap intra-block causal dynamic convolution (DFlash 2).
// p.kind = stage (0 = prepare, 1 = finish + residual); p.heads = groups; p.dim = group_size; p.taps = kernel_size.
// Buffers: 0 = arena, 1 = base_kernel (bf16 [2, taps, n]).
kernel void df_grouped_dyn_conv(
    device float *arena [[buffer(0)]],
    device const uchar *base_w [[buffer(1)]],
    constant MK &p [[buffer(8)]],
    uint gid [[thread_position_in_grid]]) {
    uint r = gid / p.n;
    uint c = gid % p.n;
    if (r >= p.rows) return;
    uint stage = p.kind;
    uint g = c / p.dim;
    float acc = 0.0f;
    for (uint off = 0; off < p.taps; ++off) {
        if (r >= off) {
            float v = arena[ulong(p.x) + ulong(p.row0 + r - off) * p.xs + c];
            float bw = mk_load(base_w, p.w, p.dtype, (ulong(stage) * p.taps + off) * p.n + c);
            uint dyn_idx = (stage * p.taps + off) * p.heads + g;
            float dw = arena[ulong(p.z) + ulong(p.row0 + r) * p.zs + dyn_idx];
            acc += bw * v;
            acc += dw * v;
        }
    }
    if (stage == 1u) {
        acc += arena[ulong(p.pad_r) + ulong(p.row0 + r) * p.pad_k + c];
    }
    arena[ulong(p.y) + ulong(p.row0 + r) * p.ys + c] = acc;
}

// Vectorized 4-channel grouped 2-tap dynamic convolution (p.n % 4 == 0, p.dim % 4 == 0, 4-aligned arena & aligned base_w).
kernel void df_grouped_dyn_conv_vec4(
    device float *arena [[buffer(0)]],
    device const uchar *base_w [[buffer(1)]],
    constant MK &p [[buffer(8)]],
    uint gid [[thread_position_in_grid]]) {
    const uint n4 = p.n / 4u;
    const uint r = gid / n4;
    const uint c4 = gid % n4;
    if (r >= p.rows) return;
    const uint stage = p.kind;
    const uint g = (c4 * 4u) / p.dim;
    const uint xs4 = p.xs / 4u;
    const uint ys4 = p.ys / 4u;
    float4 acc = float4(0.0f);
    for (uint off = 0u; off < p.taps; ++off) {
        if (r >= off) {
            const float4 v = reinterpret_cast<device const float4 *>(arena + ulong(p.x) + ulong(p.row0 + r - off) * p.xs)[c4];
            const uint base_idx4 = ((stage * p.taps + off) * p.n) / 4u + c4;
            const float4 bw = mk_fast_load4(base_w, p.w, p.dtype, base_idx4);
            const uint dyn_idx = (stage * p.taps + off) * p.heads + g;
            const float dw = arena[ulong(p.z) + ulong(p.row0 + r) * p.zs + dyn_idx];
            acc += bw * v;
            acc += dw * v;
        }
    }
    if (stage == 1u) {
        acc += reinterpret_cast<device const float4 *>(arena + ulong(p.pad_r) + ulong(p.row0 + r) * p.pad_k)[c4];
    }
    reinterpret_cast<device float4 *>(arena + ulong(p.y) + ulong(p.row0 + r) * p.ys)[c4] = acc;
    (void)xs4; (void)ys4;
}

// SiLU(gate) * up -> out inside arena.
kernel void df_swiglu_mul(
    device float *arena [[buffer(0)]],
    constant MK &p [[buffer(8)]],
    uint gid [[thread_position_in_grid]]) {
    uint r = gid / p.n;
    uint c = gid % p.n;
    if (r >= p.rows) return;
    uint row = p.row0 + r;
    float g = arena[ulong(p.x) + ulong(row) * p.xs + c];
    float u = arena[ulong(p.y) + ulong(row) * p.ys + c];
    arena[ulong(p.z) + ulong(row) * p.zs + c] = (g * mk_sigmoid(g)) * u;
}

// Store S context rows of [n] floats into BF16 ring buffer at (pos + r) % capacity.
kernel void df_kv_ring_store(
    device const float *arena [[buffer(0)]],
    device ushort *ring [[buffer(1)]],
    constant MK &p [[buffer(8)]],
    uint gid [[thread_position_in_grid]]) {
    uint r = gid / p.n;
    uint c = gid % p.n;
    if (r >= p.rows) return;
    uint slot = (p.pos + r) % p.capacity;
    float v = arena[ulong(p.x) + ulong(p.row0 + r) * p.xs + c];
    ring[ulong(slot) * p.n + c] = df_to_bf16_bits(v);
}

// Vectorized 4-word BF16 ring store (requires p.n % 4 == 0, p.x % 4 == 0, p.xs % 4 == 0).
kernel void df_kv_ring_store_vec4(
    device const float *arena [[buffer(0)]],
    device ushort *ring [[buffer(1)]],
    constant MK &p [[buffer(8)]],
    uint gid [[thread_position_in_grid]]) {
    const uint n4 = p.n / 4u;
    const uint r = gid / n4;
    const uint c4 = gid % n4;
    if (r >= p.rows) return;
    const uint slot = (p.pos + r) % p.capacity;
    const float4 v = reinterpret_cast<device const float4 *>(arena + ulong(p.x) + ulong(p.row0 + r) * p.xs)[c4];
    reinterpret_cast<device ushort4 *>(ring + ulong(slot) * p.n)[c4] = ushort4(
        df_to_bf16_bits(v.x), df_to_bf16_bits(v.y), df_to_bf16_bits(v.z), df_to_bf16_bits(v.w));
}

#if DFLASH_HEAD_DIM != 128u || DFLASH_GQA4_RATIO != 4u
#error dflash2 geometry mismatch with verified inkling_plan.metal
#endif
// Fused per-head RMSNorm + RoPE in-place for head_dim == 128, rot == 128 (zero TG barriers).
// 1 SIMDgroup (32 lanes) per (row, head), 4 SIMDgroups per threadgroup (128 threads).
// Single-thread GPU verification & next-block token preparation for single-sync pipelining.
// Reads target argmax (`target_arena`), compares against `prev_out_tokens[1..verify_size-1]`, writes
// `pipe_state[0..3] = { next_ctx_pos, safe_bonus, acc, kept }`, and stages `[safe_bonus, mask, ...]`.
kernel void df_accept_and_prepare(
    device const uint *target_arena [[buffer(0)]],
    device const uint *prev_out_tokens [[buffer(1)]],
    device uint *draft_arena [[buffer(2)]],
    device uint *pipe_state [[buffer(3)]],
    constant MK &p [[buffer(8)]],
    uint tid [[thread_position_in_grid]]) {
    if (tid != 0u) return;
    uint acc = 0u;
    while (acc + 1u < p.rows) {
        const uint expected = target_arena[ulong(p.x) + ulong(acc) * p.xs];
        if (prev_out_tokens[1u + acc] != expected) break;
        ++acc;
    }
    const uint kept = acc + 1u;
    const uint bonus = target_arena[ulong(p.x) + ulong(acc) * p.xs];
    const uint safe_bonus = (bonus < p.m) ? bonus : 0u;
    pipe_state[0] = p.pos + kept;
    pipe_state[1] = safe_bonus;
    pipe_state[2] = acc;
    pipe_state[3] = kept;
    draft_arena[p.y] = safe_bonus;
    for (uint i = 1u; i < p.n; ++i) {
        draft_arena[p.y + i] = p.pad_k;
    }
}

inline void df_rmsnorm_rope_impl(
    device const uchar *w,
    device float *arena,
    device const float *tables,
    constant MK &p,
    uint ctx_pos_in,
    uint tgid,
    uint simd,
    uint lane) {
    const uint head_idx = tgid * 4u + simd;
    if (head_idx >= p.rows * p.heads) return;
    const uint r = head_idx / p.heads;
    const uint h = head_idx % p.heads;
    const uint row = p.row0 + r;
    device float4 *xp = reinterpret_cast<device float4 *>(arena + ulong(p.x) + ulong(row) * p.xs + ulong(h) * 128u);
    const float4 xv = xp[lane];
    const float tot = simd_sum(dot(xv, xv));
    const float inv = metal::precise::rsqrt(tot / 128.0f + p.eps);
    const float4 nv = mk_fast_load4(w, p.w, p.dtype, lane) * (xv * inv);

    const float4 peer = float4(
        simd_shuffle_xor(nv.x, 16u),
        simd_shuffle_xor(nv.y, 16u),
        simd_shuffle_xor(nv.z, 16u),
        simd_shuffle_xor(nv.w, 16u));
    const bool lo = lane < 16u;
    const float4 a = lo ? nv : peer;
    const float4 b = lo ? peer : nv;
    const float4 th = float(ctx_pos_in + row) * reinterpret_cast<device const float4 *>(tables + p.z)[lane & 15u];
    const float4 c = (p.flags & MK_FAST_TRIG)
        ? float4(metal::fast::cos(th.x), metal::fast::cos(th.y), metal::fast::cos(th.z), metal::fast::cos(th.w))
        : float4(metal::precise::cos(th.x), metal::precise::cos(th.y), metal::precise::cos(th.z), metal::precise::cos(th.w));
    const float4 s = (p.flags & MK_FAST_TRIG)
        ? float4(metal::fast::sin(th.x), metal::fast::sin(th.y), metal::fast::sin(th.z), metal::fast::sin(th.w))
        : float4(metal::precise::sin(th.x), metal::precise::sin(th.y), metal::precise::sin(th.z), metal::precise::sin(th.w));
    xp[lane] = lo ? (a * c - b * s) : (a * s + b * c);
}

kernel void df_rmsnorm_rope(
    device const uchar *w [[buffer(0)]],
    device float *arena [[buffer(1)]],
    device const float *tables [[buffer(2)]],
    constant MK &p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    df_rmsnorm_rope_impl(w, arena, tables, p, p.pos, tgid, simd, lane);
}

kernel void df_rmsnorm_rope_dyn(
    device const uchar *w [[buffer(0)]],
    device float *arena [[buffer(1)]],
    device const float *tables [[buffer(2)]],
    device const uint *pipe_state [[buffer(3)]],
    constant MK &p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    df_rmsnorm_rope_impl(w, arena, tables, p, pipe_state[0], tgid, simd, lane);
}

// Fused per-head RMSNorm + RoPE + BF16 ring store for K in commitContext (head_dim == 128, rot == 128).
kernel void df_rmsnorm_rope_ring_store(
    device const uchar *w [[buffer(0)]],
    device const float *arena [[buffer(1)]],
    device const float *tables [[buffer(2)]],
    device ushort *ring [[buffer(3)]],
    constant MK &p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint head_idx = tgid * 4u + simd;
    if (head_idx >= p.rows * p.heads) return;
    const uint r = head_idx / p.heads;
    const uint h = head_idx % p.heads;
    const uint row = p.row0 + r;
    const device float4 *xp = reinterpret_cast<const device float4 *>(arena + ulong(p.x) + ulong(row) * p.xs + ulong(h) * 128u);
    const float4 xv = xp[lane];
    const float tot = simd_sum(dot(xv, xv));
    const float inv = metal::precise::rsqrt(tot / 128.0f + p.eps);
    const float4 nv = mk_fast_load4(w, p.w, p.dtype, lane) * (xv * inv);

    const float4 peer = float4(
        simd_shuffle_xor(nv.x, 16u),
        simd_shuffle_xor(nv.y, 16u),
        simd_shuffle_xor(nv.z, 16u),
        simd_shuffle_xor(nv.w, 16u));
    const bool lo = lane < 16u;
    const float4 a = lo ? nv : peer;
    const float4 b = lo ? peer : nv;
    const float4 th = float(p.pos + row) * reinterpret_cast<device const float4 *>(tables + p.z)[lane & 15u];
    const float4 c = (p.flags & MK_FAST_TRIG)
        ? float4(metal::fast::cos(th.x), metal::fast::cos(th.y), metal::fast::cos(th.z), metal::fast::cos(th.w))
        : float4(metal::precise::cos(th.x), metal::precise::cos(th.y), metal::precise::cos(th.z), metal::precise::cos(th.w));
    const float4 s = (p.flags & MK_FAST_TRIG)
        ? float4(metal::fast::sin(th.x), metal::fast::sin(th.y), metal::fast::sin(th.z), metal::fast::sin(th.w))
        : float4(metal::precise::sin(th.x), metal::precise::sin(th.y), metal::precise::sin(th.z), metal::precise::sin(th.w));
    const float4 out = lo ? (a * c - b * s) : (a * s + b * c);

    const uint slot = (p.pos + row) % p.capacity;
    const uint kv_width = p.heads * 128u;
    device ushort4 *kp = reinterpret_cast<device ushort4 *>(ring + ulong(slot) * kv_width + ulong(h) * 128u);
    kp[lane] = ushort4(
        df_to_bf16_bits(out.x), df_to_bf16_bits(out.y), df_to_bf16_bits(out.z), df_to_bf16_bits(out.w));
}

// GQA-4 shared bidirectional sliding-window attention (p.heads == 4 * p.kv_heads, p.dim == 128).
// 1 TG of 256 threads (8 SIMDs) per (row, kv_head) loads K/V once for all 4 query heads.
inline void df_attention_gqa4_impl(
    device float *arena,
    device const ushort *k_ring,
    device const ushort *v_ring,
    constant MK &p,
    uint ctx_pos_in,
    uint tgid,
    uint simd,
    uint lane,
    threadgroup float *maxes,
    threadgroup float *sums,
    threadgroup float4 *outs) {
    const uint r = tgid / p.kv_heads;
    const uint kvh = tgid % p.kv_heads;
    if (r >= p.rows) return;

    const uint ctx_pos = ctx_pos_in;
    const uint q_pos = ctx_pos + r;
    const uint kv_width = p.kv_heads * 128u;
    uint ctx_start = (p.window != 0u && q_pos + 1u > p.window) ? (q_pos + 1u - p.window) : 0u;
    if (ctx_start > ctx_pos) ctx_start = ctx_pos;
    const uint key_end_rel = ((p.flags & 1u) != 0u) ? (r + 1u) : p.rows;
    const uint total_keys = (ctx_pos - ctx_start) + key_end_rel;
    const uint h0 = kvh * 4u;

    float4 qv[4], ov[4];
    float m_s[4], l_s[4];
    #pragma unroll
    for (uint g = 0u; g < 4u; ++g) {
        const device float4 *qp = reinterpret_cast<const device float4 *>(
            arena + ulong(p.x) + ulong(p.row0 + r) * p.xs + ulong(h0 + g) * 128u);
        qv[g] = qp[lane];
        ov[g] = float4(0.0f);
        m_s[g] = -INFINITY;
        l_s[g] = 0.0f;
    }

    constexpr float LOG2E_F = 1.4426950408889634f;
    for (uint idx = simd; idx < total_keys; idx += 8u) {
        const uint k_pos = ctx_start + idx;
        float4 kv, vv;
        if (k_pos < ctx_pos) {
            const uint slot = k_pos % p.capacity;
            const ulong base = ulong(slot) * kv_width + ulong(kvh) * 128u;
            const ushort4 kr = reinterpret_cast<device const ushort4 *>(k_ring + base)[lane];
            const ushort4 vr = reinterpret_cast<device const ushort4 *>(v_ring + base)[lane];
            kv = as_type<float4>(uint4(kr) << 16);
            vv = as_type<float4>(uint4(vr) << 16);
        } else {
            const uint nr = k_pos - ctx_pos;
            const device float4 *kp = reinterpret_cast<const device float4 *>(
                arena + ulong(p.y) + ulong(p.row0 + nr) * p.ys + ulong(kvh) * 128u);
            const device float4 *vp = reinterpret_cast<const device float4 *>(
                arena + ulong(p.z) + ulong(p.row0 + nr) * p.zs + ulong(kvh) * 128u);
            kv = kp[lane];
            vv = vp[lane];
        }
        #pragma unroll
        for (uint g = 0u; g < 4u; ++g) {
            const float score = simd_sum(dot(qv[g], kv)) * p.scale;
            const float m_next = max(m_s[g], score);
            const float alpha = (m_s[g] == -INFINITY) ? 0.0f : metal::fast::exp2((m_s[g] - m_next) * LOG2E_F);
            const float beta = metal::fast::exp2((score - m_next) * LOG2E_F);
            l_s[g] = l_s[g] * alpha + beta;
            ov[g] = ov[g] * alpha + beta * vv;
            m_s[g] = m_next;
        }
    }

    #pragma unroll
    for (uint g = 0u; g < 4u; ++g) {
        if (lane == 0u) {
            maxes[g * 8u + simd] = m_s[g];
            sums[g * 8u + simd] = l_s[g];
        }
        outs[(g * 8u + simd) * 32u + lane] = ov[g];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd < 4u) {
        const uint g = simd;
        float m_all = -INFINITY;
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) m_all = max(m_all, maxes[g * 8u + s]);
        float denom = 0.0f;
        float4 acc = float4(0.0f);
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) {
            const uint gs = g * 8u + s;
            if (sums[gs] == 0.0f) continue;
            const float scale_o = metal::fast::exp2((maxes[gs] - m_all) * LOG2E_F);
            denom += sums[gs] * scale_o;
            acc += scale_o * outs[gs * 32u + lane];
        }
        const float inv_d = denom > 0.0f ? (1.0f / denom) : 0.0f;
        device float4 *op = reinterpret_cast<device float4 *>(
            arena + ulong(p.every) + ulong(p.row0 + r) * p.pad_k + ulong(h0 + g) * 128u);
        op[lane] = acc * inv_d;
    }
}

kernel void df_attention_gqa4(
    device float *arena [[buffer(0)]],
    device const ushort *k_ring [[buffer(1)]],
    device const ushort *v_ring [[buffer(2)]],
    constant MK &p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float maxes[4u * 8u], sums[4u * 8u];
    threadgroup float4 outs[4u * 8u * 32u];
    df_attention_gqa4_impl(arena, k_ring, v_ring, p, p.pos, tgid, simd, lane, maxes, sums, outs);
}

kernel void df_attention_gqa4_dyn(
    device float *arena [[buffer(0)]],
    device const ushort *k_ring [[buffer(1)]],
    device const ushort *v_ring [[buffer(2)]],
    device const uint *pipe_state [[buffer(3)]],
    constant MK &p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float maxes[4u * 8u], sums[4u * 8u];
    threadgroup float4 outs[4u * 8u * 32u];
    df_attention_gqa4_impl(arena, k_ring, v_ring, p, pipe_state[0], tgid, simd, lane, maxes, sums, outs);
}

// BF16 MMA striped GQA-4 bidirectional sliding-window attention for DFlash 2 (D == 128, Hq == 4*Hkv, rows <= 8).
// Grid: Hkv * p.taps threadgroups of 128 threads (4 SIMDs/TG, 1 SIMD per Q head g=0..3).
// att_partials layout: [rows=8, Hq, stripes=p.taps, 132] floats (out[128], m, l, pad[2]).
inline void df_attention_gqa4_mma_keys_impl(
    device const float *arena,
    device const ushort *k_ring,
    device const ushort *v_ring,
    device float *att_partials,
    constant MK &p,
    uint ctx_pos_in,
    uint tgid,
    uint simd,
    uint lane,
    threadgroup bfloat *kv_tg) {
    const uint stripes = p.taps;
    const uint kvh = tgid / stripes;
    const uint stripe = tgid % stripes;
    if (kvh >= p.kv_heads || stripe >= stripes) return;

    const uint rows = min(p.rows, 8u);
    const uint ctx_pos = ctx_pos_in;
    const uint min_ctx_start_raw = (p.window != 0u && ctx_pos + 1u > p.window) ? (ctx_pos + 1u - p.window) : 0u;
    const uint min_ctx_start = min(ctx_pos, min_ctx_start_raw);
    const uint span = (ctx_pos - min_ctx_start) + rows;
    const uint num_tiles = (span + 15u) / 16u;
    const uint tile_start = (stripe * num_tiles) / stripes;
    const uint tile_end = ((stripe + 1u) * num_tiles) / stripes;

    const uint fm = ((lane / 4u) & 4u) + (lane / 2u) % 4u;
    const uint fn = (((lane / 4u) & 2u) + lane % 2u) * 2u;
    const bool row_ok = (fm < rows);
    const uint h = kvh * 4u + simd;
    const uint q_pos_fm = ctx_pos + fm;
    const uint first_r_raw = (p.window != 0u && q_pos_fm + 1u > p.window) ? (q_pos_fm + 1u - p.window) : 0u;
    const uint first_r = min(ctx_pos, first_r_raw);
    const uint max_key_pos = ((p.flags & 1u) != 0u) ? (ctx_pos + fm + 1u) : (ctx_pos + rows);
    const ulong stride = ulong(p.kv_heads) * 128u;
    constexpr float LOG2E_F = 1.4426950408889634f;
    const float qscale = p.scale * LOG2E_F;

    simdgroup_bfloat8x8 q0, q1, q2, q3, q4, q5, q6, q7, q8, q9, q10, q11, q12, q13, q14, q15;
    simdgroup_float8x8 a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15;
    const device float *q_base = row_ok ? (arena + ulong(p.x) + ulong(p.row0 + fm) * p.xs + ulong(h) * 128u + fn) : nullptr;
#define DF_MMA_INIT_QA(I) \
    q##I.thread_elements()[0] = row_ok ? bfloat(q_base[(I) * 8u]) : bfloat(0.0f); \
    q##I.thread_elements()[1] = row_ok ? bfloat(q_base[(I) * 8u + 1u]) : bfloat(0.0f); \
    a##I = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    DF_MMA_INIT_QA(0) DF_MMA_INIT_QA(1) DF_MMA_INIT_QA(2) DF_MMA_INIT_QA(3)
    DF_MMA_INIT_QA(4) DF_MMA_INIT_QA(5) DF_MMA_INIT_QA(6) DF_MMA_INIT_QA(7)
    DF_MMA_INIT_QA(8) DF_MMA_INIT_QA(9) DF_MMA_INIT_QA(10) DF_MMA_INIT_QA(11)
    DF_MMA_INIT_QA(12) DF_MMA_INIT_QA(13) DF_MMA_INIT_QA(14) DF_MMA_INIT_QA(15)
#undef DF_MMA_INIT_QA

    const device bfloat *k_ring_bf = reinterpret_cast<const device bfloat *>(k_ring);
    const device bfloat *v_ring_bf = reinterpret_cast<const device bfloat *>(v_ring);
    float row_max = -INFINITY;
    float row_sum = 0.0f;

    for (uint tile = tile_start; tile < tile_end; ++tile) {
        const uint t0 = min_ctx_start + tile * 16u;
        const bool aligned_ring = (t0 + 16u <= ctx_pos) && ((t0 % p.capacity) + 16u <= p.capacity);

        if (!aligned_ring) {
            for (uint rk = simd; rk < 16u; rk += 4u) {
                const uint k_pos = t0 + rk;
                bfloat4 kv4 = bfloat4(bfloat(0.0f));
                if (k_pos < ctx_pos) {
                    const uint slot = k_pos % p.capacity;
                    const ushort4 kr = reinterpret_cast<const device ushort4 *>(k_ring + ulong(slot) * stride + ulong(kvh) * 128u)[lane];
                    kv4 = as_type<bfloat4>(kr);
                } else if (k_pos < ctx_pos + rows) {
                    const uint nr = k_pos - ctx_pos;
                    kv4 = bfloat4(reinterpret_cast<const device float4 *>(arena + ulong(p.y) + ulong(p.row0 + nr) * p.ys + ulong(kvh) * 128u)[lane]);
                }
                reinterpret_cast<threadgroup bfloat4 *>(kv_tg + rk * 128u)[lane] = kv4;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#define DF_MMA_QK_LOAD(KB, KS, I) { \
    simdgroup_bfloat8x8 k0, k1; \
    simdgroup_load(k0, (KB) + (I) * 8u, (KS), ulong2(0), true); \
    simdgroup_multiply_accumulate(s0, q##I, k0, s0); \
    simdgroup_load(k1, (KB) + 8ul * (KS) + (I) * 8u, (KS), ulong2(0), true); \
    simdgroup_multiply_accumulate(s1, q##I, k1, s1); \
}
        if (aligned_ring) {
            const device bfloat *kb = k_ring_bf + ulong(t0 % p.capacity) * stride + ulong(kvh) * 128u;
            DF_MMA_QK_LOAD(kb, stride, 0) DF_MMA_QK_LOAD(kb, stride, 1) DF_MMA_QK_LOAD(kb, stride, 2) DF_MMA_QK_LOAD(kb, stride, 3)
            DF_MMA_QK_LOAD(kb, stride, 4) DF_MMA_QK_LOAD(kb, stride, 5) DF_MMA_QK_LOAD(kb, stride, 6) DF_MMA_QK_LOAD(kb, stride, 7)
            DF_MMA_QK_LOAD(kb, stride, 8) DF_MMA_QK_LOAD(kb, stride, 9) DF_MMA_QK_LOAD(kb, stride, 10) DF_MMA_QK_LOAD(kb, stride, 11)
            DF_MMA_QK_LOAD(kb, stride, 12) DF_MMA_QK_LOAD(kb, stride, 13) DF_MMA_QK_LOAD(kb, stride, 14) DF_MMA_QK_LOAD(kb, stride, 15)
        } else {
            const threadgroup bfloat *kb = kv_tg;
            DF_MMA_QK_LOAD(kb, 128ul, 0) DF_MMA_QK_LOAD(kb, 128ul, 1) DF_MMA_QK_LOAD(kb, 128ul, 2) DF_MMA_QK_LOAD(kb, 128ul, 3)
            DF_MMA_QK_LOAD(kb, 128ul, 4) DF_MMA_QK_LOAD(kb, 128ul, 5) DF_MMA_QK_LOAD(kb, 128ul, 6) DF_MMA_QK_LOAD(kb, 128ul, 7)
            DF_MMA_QK_LOAD(kb, 128ul, 8) DF_MMA_QK_LOAD(kb, 128ul, 9) DF_MMA_QK_LOAD(kb, 128ul, 10) DF_MMA_QK_LOAD(kb, 128ul, 11)
            DF_MMA_QK_LOAD(kb, 128ul, 12) DF_MMA_QK_LOAD(kb, 128ul, 13) DF_MMA_QK_LOAD(kb, 128ul, 14) DF_MMA_QK_LOAD(kb, 128ul, 15)
        }
#undef DF_MMA_QK_LOAD

        float tile_max = -INFINITY;
        uint orig_vis_mask = 0u;
#define DF_MMA_SCORE(S, KB, E) { \
    const uint j = (KB) * 8u + fn + (E); \
    const uint key_pos = t0 + j; \
    const bool vis = row_ok && (key_pos >= first_r) && (key_pos < max_key_pos); \
    float sc = -INFINITY; \
    if (vis) { \
        orig_vis_mask |= (1u << ((KB) * 2u + (E))); \
        sc = (S).thread_elements()[(E)] * qscale; \
        tile_max = max(tile_max, sc); \
    } \
    (S).thread_elements()[(E)] = sc; \
}
        DF_MMA_SCORE(s0, 0u, 0u)
        DF_MMA_SCORE(s0, 0u, 1u)
        DF_MMA_SCORE(s1, 1u, 0u)
        DF_MMA_SCORE(s1, 1u, 1u)
#undef DF_MMA_SCORE

        uint row_vis_mask = orig_vis_mask;
        row_vis_mask |= simd_shuffle_xor(row_vis_mask, 1);
        row_vis_mask |= simd_shuffle_xor(row_vis_mask, 8);
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, 1));
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, 8));

        const bool tile_has = (row_vis_mask != 0u);
        const float new_max = tile_has ? ((row_sum > 0.0f) ? max(row_max, tile_max) : tile_max) : row_max;
        const float factor = tile_has ? ((row_sum > 0.0f) ? metal::fast::exp2(row_max - new_max) : 0.0f) : 1.0f;
        float tile_sum = 0.0f;
        simdgroup_half8x8 p0, p1;
#define DF_MMA_PROB(P, S, KB, E) { \
    const float pr = (((orig_vis_mask >> ((KB) * 2u + (E))) & 1u) != 0u) \
        ? metal::fast::exp2((S).thread_elements()[(E)] - new_max) \
        : 0.0f; \
    (P).thread_elements()[(E)] = half(pr); \
    tile_sum += pr; \
}
        DF_MMA_PROB(p0, s0, 0u, 0u)
        DF_MMA_PROB(p0, s0, 0u, 1u)
        DF_MMA_PROB(p1, s1, 1u, 0u)
        DF_MMA_PROB(p1, s1, 1u, 1u)
#undef DF_MMA_PROB

        tile_sum += simd_shuffle_xor(tile_sum, 1);
        tile_sum += simd_shuffle_xor(tile_sum, 8);
        row_sum = row_sum * factor + tile_sum;
        row_max = new_max;

        if (!aligned_ring) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint rk = simd; rk < 16u; rk += 4u) {
                const uint k_pos = t0 + rk;
                bfloat4 vv4 = bfloat4(bfloat(0.0f));
                if (k_pos < ctx_pos) {
                    const uint slot = k_pos % p.capacity;
                    const ushort4 vr = reinterpret_cast<const device ushort4 *>(v_ring + ulong(slot) * stride + ulong(kvh) * 128u)[lane];
                    vv4 = as_type<bfloat4>(vr);
                } else if (k_pos < ctx_pos + rows) {
                    const uint nr = k_pos - ctx_pos;
                    vv4 = bfloat4(reinterpret_cast<const device float4 *>(arena + ulong(p.z) + ulong(p.row0 + nr) * p.zs + ulong(kvh) * 128u)[lane]);
                }
                reinterpret_cast<threadgroup bfloat4 *>(kv_tg + rk * 128u)[lane] = vv4;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

#define DF_MMA_PV_LOAD(VB, VS, I) { \
    a##I.thread_elements()[0] *= factor; \
    a##I.thread_elements()[1] *= factor; \
    simdgroup_bfloat8x8 v0, v1; \
    simdgroup_load(v0, (VB) + (I) * 8u, (VS)); \
    simdgroup_multiply_accumulate(a##I, p0, v0, a##I); \
    simdgroup_load(v1, (VB) + 8ul * (VS) + (I) * 8u, (VS)); \
    simdgroup_multiply_accumulate(a##I, p1, v1, a##I); \
}
        if (aligned_ring) {
            const device bfloat *vb = v_ring_bf + ulong(t0 % p.capacity) * stride + ulong(kvh) * 128u;
            DF_MMA_PV_LOAD(vb, stride, 0) DF_MMA_PV_LOAD(vb, stride, 1) DF_MMA_PV_LOAD(vb, stride, 2) DF_MMA_PV_LOAD(vb, stride, 3)
            DF_MMA_PV_LOAD(vb, stride, 4) DF_MMA_PV_LOAD(vb, stride, 5) DF_MMA_PV_LOAD(vb, stride, 6) DF_MMA_PV_LOAD(vb, stride, 7)
            DF_MMA_PV_LOAD(vb, stride, 8) DF_MMA_PV_LOAD(vb, stride, 9) DF_MMA_PV_LOAD(vb, stride, 10) DF_MMA_PV_LOAD(vb, stride, 11)
            DF_MMA_PV_LOAD(vb, stride, 12) DF_MMA_PV_LOAD(vb, stride, 13) DF_MMA_PV_LOAD(vb, stride, 14) DF_MMA_PV_LOAD(vb, stride, 15)
        } else {
            const threadgroup bfloat *vb = kv_tg;
            DF_MMA_PV_LOAD(vb, 128ul, 0) DF_MMA_PV_LOAD(vb, 128ul, 1) DF_MMA_PV_LOAD(vb, 128ul, 2) DF_MMA_PV_LOAD(vb, 128ul, 3)
            DF_MMA_PV_LOAD(vb, 128ul, 4) DF_MMA_PV_LOAD(vb, 128ul, 5) DF_MMA_PV_LOAD(vb, 128ul, 6) DF_MMA_PV_LOAD(vb, 128ul, 7)
            DF_MMA_PV_LOAD(vb, 128ul, 8) DF_MMA_PV_LOAD(vb, 128ul, 9) DF_MMA_PV_LOAD(vb, 128ul, 10) DF_MMA_PV_LOAD(vb, 128ul, 11)
            DF_MMA_PV_LOAD(vb, 128ul, 12) DF_MMA_PV_LOAD(vb, 128ul, 13) DF_MMA_PV_LOAD(vb, 128ul, 14) DF_MMA_PV_LOAD(vb, 128ul, 15)
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
#undef DF_MMA_PV_LOAD
    }

    if (row_ok) {
        device float *dst = att_partials + ((ulong(fm) * p.heads + h) * stripes + stripe) * 132u;
#define DF_MMA_STORE(I) \
    dst[(I) * 8u + fn] = a##I.thread_elements()[0]; \
    dst[(I) * 8u + fn + 1u] = a##I.thread_elements()[1];
        DF_MMA_STORE(0) DF_MMA_STORE(1) DF_MMA_STORE(2) DF_MMA_STORE(3)
        DF_MMA_STORE(4) DF_MMA_STORE(5) DF_MMA_STORE(6) DF_MMA_STORE(7)
        DF_MMA_STORE(8) DF_MMA_STORE(9) DF_MMA_STORE(10) DF_MMA_STORE(11)
        DF_MMA_STORE(12) DF_MMA_STORE(13) DF_MMA_STORE(14) DF_MMA_STORE(15)
#undef DF_MMA_STORE
        if (fn == 0u) {
            dst[128] = row_max;
            dst[129] = row_sum;
        }
    }
}

kernel void df_attention_gqa4_mma_keys(
    device const float *arena [[buffer(0)]],
    device const ushort *k_ring [[buffer(1)]],
    device const ushort *v_ring [[buffer(2)]],
    device float *att_partials [[buffer(3)]],
    constant MK &p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup bfloat kv_tg[16u * 128u];
    df_attention_gqa4_mma_keys_impl(arena, k_ring, v_ring, att_partials, p, p.pos, tgid, simd, lane, kv_tg);
}

kernel void df_attention_gqa4_mma_keys_dyn(
    device const float *arena [[buffer(0)]],
    device const ushort *k_ring [[buffer(1)]],
    device const ushort *v_ring [[buffer(2)]],
    device float *att_partials [[buffer(3)]],
    device const uint *pipe_state [[buffer(4)]],
    constant MK &p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup bfloat kv_tg[16u * 128u];
    df_attention_gqa4_mma_keys_impl(arena, k_ring, v_ring, att_partials, p, pipe_state[0], tgid, simd, lane, kv_tg);
}

// Coalesced 1-SIMD-per-(row, head) reduction over <=32 stripes (0 TG barriers, 16-byte aligned stride 132).
kernel void df_attention_gqa4_mma_merge(
    device float *arena [[buffer(0)]],
    device const float *att_partials [[buffer(1)]],
    constant MK &p [[buffer(8)]],
    uint gid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint simd_id = gid / 32u;
    const uint r = simd_id / p.heads;
    const uint h = simd_id % p.heads;
    if (r >= p.rows) return;

    const uint stripes = p.taps;
    const device float *src = att_partials + (ulong(r) * p.heads + h) * stripes * 132u;
    const float ms = (lane < stripes) ? src[ulong(lane) * 132u + 128u] : -INFINITY;
    const float ls = (lane < stripes) ? src[ulong(lane) * 132u + 129u] : 0.0f;
    const float m_all = simd_max(ms);
    const float scale = (ls > 0.0f) ? metal::fast::exp2(ms - m_all) : 0.0f;
    const float denom = simd_sum(ls * scale);

    float4 acc = float4(0.0f);
    for (uint s = 0u; s < stripes; ++s) {
        const float fk = simd_shuffle(scale, ushort(s));
        if (fk != 0.0f) {
            acc += fk * reinterpret_cast<const device float4 *>(src + ulong(s) * 132u)[lane];
        }
    }
    const float inv_d = denom > 0.0f ? (1.0f / denom) : 0.0f;
    reinterpret_cast<device float4 *>(arena + ulong(p.every) + ulong(p.row0 + r) * p.pad_k + ulong(h) * 128u)[lane] = acc * inv_d;
}

// GQA-8 shared bidirectional sliding-window attention (p.heads == 8 * p.kv_heads, p.dim == 128).
// 1 TG of 128 threads (4 SIMDs) per (row, kv_head) loads K/V once for all 8 query heads; fits in 16.5 KB TG memory.
inline void df_attention_gqa8_impl(
    device float *arena,
    device const ushort *k_ring,
    device const ushort *v_ring,
    constant MK &p,
    uint ctx_pos_in,
    uint tgid,
    uint simd,
    uint lane,
    threadgroup float *maxes,
    threadgroup float *sums,
    threadgroup float4 *outs) {
    const uint r = tgid / p.kv_heads;
    const uint kvh = tgid % p.kv_heads;
    if (r >= p.rows) return;

    const uint ctx_pos = ctx_pos_in;
    const uint q_pos = ctx_pos + r;
    const uint kv_width = p.kv_heads * 128u;
    uint ctx_start = (p.window != 0u && q_pos + 1u > p.window) ? (q_pos + 1u - p.window) : 0u;
    if (ctx_start > ctx_pos) ctx_start = ctx_pos;
    const uint key_end_rel = ((p.flags & 1u) != 0u) ? (r + 1u) : p.rows;
    const uint total_keys = (ctx_pos - ctx_start) + key_end_rel;
    const uint h0 = kvh * 8u;

    float4 qv[8], ov[8];
    float m_s[8], l_s[8];
    #pragma unroll
    for (uint g = 0u; g < 8u; ++g) {
        const device float4 *qp = reinterpret_cast<const device float4 *>(
            arena + ulong(p.x) + ulong(p.row0 + r) * p.xs + ulong(h0 + g) * 128u);
        qv[g] = qp[lane];
        ov[g] = float4(0.0f);
        m_s[g] = -INFINITY;
        l_s[g] = 0.0f;
    }

    constexpr float LOG2E_F = 1.4426950408889634f;
    for (uint idx = simd; idx < total_keys; idx += 4u) {
        const uint k_pos = ctx_start + idx;
        float4 kv, vv;
        if (k_pos < ctx_pos) {
            const uint slot = k_pos % p.capacity;
            const ulong base = ulong(slot) * kv_width + ulong(kvh) * 128u;
            const ushort4 kr = reinterpret_cast<device const ushort4 *>(k_ring + base)[lane];
            const ushort4 vr = reinterpret_cast<device const ushort4 *>(v_ring + base)[lane];
            kv = as_type<float4>(uint4(kr) << 16);
            vv = as_type<float4>(uint4(vr) << 16);
        } else {
            const uint nr = k_pos - ctx_pos;
            const device float4 *kp = reinterpret_cast<const device float4 *>(
                arena + ulong(p.y) + ulong(p.row0 + nr) * p.ys + ulong(kvh) * 128u);
            const device float4 *vp = reinterpret_cast<const device float4 *>(
                arena + ulong(p.z) + ulong(p.row0 + nr) * p.zs + ulong(kvh) * 128u);
            kv = kp[lane];
            vv = vp[lane];
        }
        #pragma unroll
        for (uint g = 0u; g < 8u; ++g) {
            const float score = simd_sum(dot(qv[g], kv)) * p.scale;
            const float m_next = max(m_s[g], score);
            const float alpha = (m_s[g] == -INFINITY) ? 0.0f : metal::fast::exp2((m_s[g] - m_next) * LOG2E_F);
            const float beta = metal::fast::exp2((score - m_next) * LOG2E_F);
            l_s[g] = l_s[g] * alpha + beta;
            ov[g] = ov[g] * alpha + beta * vv;
            m_s[g] = m_next;
        }
    }

    #pragma unroll
    for (uint g = 0u; g < 8u; ++g) {
        if (lane == 0u) {
            maxes[g * 4u + simd] = m_s[g];
            sums[g * 4u + simd] = l_s[g];
        }
        outs[(g * 4u + simd) * 32u + lane] = ov[g];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pass = 0u; pass < 2u; ++pass) {
        const uint g = simd + pass * 4u;
        float m_all = -INFINITY;
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) m_all = max(m_all, maxes[g * 4u + s]);
        float denom = 0.0f;
        float4 acc = float4(0.0f);
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            const uint gs = g * 4u + s;
            if (sums[gs] == 0.0f) continue;
            const float scale_o = metal::fast::exp2((maxes[gs] - m_all) * LOG2E_F);
            denom += sums[gs] * scale_o;
            acc += scale_o * outs[gs * 32u + lane];
        }
        const float inv_d = denom > 0.0f ? (1.0f / denom) : 0.0f;
        device float4 *op = reinterpret_cast<device float4 *>(
            arena + ulong(p.every) + ulong(p.row0 + r) * p.pad_k + ulong(h0 + g) * 128u);
        op[lane] = acc * inv_d;
    }
}

kernel void df_attention_gqa8(
    device float *arena [[buffer(0)]],
    device const ushort *k_ring [[buffer(1)]],
    device const ushort *v_ring [[buffer(2)]],
    constant MK &p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float maxes[8u * 4u], sums[8u * 4u];
    threadgroup float4 outs[8u * 4u * 32u];
    df_attention_gqa8_impl(arena, k_ring, v_ring, p, p.pos, tgid, simd, lane, maxes, sums, outs);
}

kernel void df_attention_gqa8_dyn(
    device float *arena [[buffer(0)]],
    device const ushort *k_ring [[buffer(1)]],
    device const ushort *v_ring [[buffer(2)]],
    device const uint *pipe_state [[buffer(3)]],
    constant MK &p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float maxes[8u * 4u], sums[8u * 4u];
    threadgroup float4 outs[8u * 4u * 32u];
    df_attention_gqa8_impl(arena, k_ring, v_ring, p, pipe_state[0], tgid, simd, lane, maxes, sums, outs);
}

// BF16 MMA striped GQA-8 bidirectional sliding-window attention for DFlash 2 (D == 128, Hq == 8*Hkv, rows <= 8).
// Grid: Hkv * p.taps threadgroups of 256 threads (8 SIMDs/TG, 1 SIMD per Q head g=0..7); 4 KB TG memory.
inline void df_attention_gqa8_mma_keys_impl(
    device const float *arena,
    device const ushort *k_ring,
    device const ushort *v_ring,
    device float *att_partials,
    constant MK &p,
    uint ctx_pos_in,
    uint tgid,
    uint simd,
    uint lane,
    threadgroup bfloat *kv_tg) {
    const uint stripes = p.taps;
    const uint kvh = tgid / stripes;
    const uint stripe = tgid % stripes;
    if (kvh >= p.kv_heads || stripe >= stripes) return;

    const uint rows = min(p.rows, 8u);
    const uint ctx_pos = ctx_pos_in;
    const uint min_ctx_start_raw = (p.window != 0u && ctx_pos + 1u > p.window) ? (ctx_pos + 1u - p.window) : 0u;
    const uint min_ctx_start = min(ctx_pos, min_ctx_start_raw);
    const uint span = (ctx_pos - min_ctx_start) + rows;
    const uint num_tiles = (span + 15u) / 16u;
    const uint tile_start = (stripe * num_tiles) / stripes;
    const uint tile_end = ((stripe + 1u) * num_tiles) / stripes;

    const uint fm = ((lane / 4u) & 4u) + (lane / 2u) % 4u;
    const uint fn = (((lane / 4u) & 2u) + lane % 2u) * 2u;
    const bool row_ok = (fm < rows);
    const uint h = kvh * 8u + simd;
    const uint q_pos_fm = ctx_pos + fm;
    const uint first_r_raw = (p.window != 0u && q_pos_fm + 1u > p.window) ? (q_pos_fm + 1u - p.window) : 0u;
    const uint first_r = min(ctx_pos, first_r_raw);
    const uint max_key_pos = ((p.flags & 1u) != 0u) ? (ctx_pos + fm + 1u) : (ctx_pos + rows);
    const ulong stride = ulong(p.kv_heads) * 128u;
    constexpr float LOG2E_F = 1.4426950408889634f;
    const float qscale = p.scale * LOG2E_F;

    simdgroup_bfloat8x8 q0, q1, q2, q3, q4, q5, q6, q7, q8, q9, q10, q11, q12, q13, q14, q15;
    simdgroup_float8x8 a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15;
    const device float *q_base = row_ok ? (arena + ulong(p.x) + ulong(p.row0 + fm) * p.xs + ulong(h) * 128u + fn) : nullptr;
#define DF_MMA8_INIT_QA(I) \
    q##I.thread_elements()[0] = row_ok ? bfloat(q_base[(I) * 8u]) : bfloat(0.0f); \
    q##I.thread_elements()[1] = row_ok ? bfloat(q_base[(I) * 8u + 1u]) : bfloat(0.0f); \
    a##I = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    DF_MMA8_INIT_QA(0) DF_MMA8_INIT_QA(1) DF_MMA8_INIT_QA(2) DF_MMA8_INIT_QA(3)
    DF_MMA8_INIT_QA(4) DF_MMA8_INIT_QA(5) DF_MMA8_INIT_QA(6) DF_MMA8_INIT_QA(7)
    DF_MMA8_INIT_QA(8) DF_MMA8_INIT_QA(9) DF_MMA8_INIT_QA(10) DF_MMA8_INIT_QA(11)
    DF_MMA8_INIT_QA(12) DF_MMA8_INIT_QA(13) DF_MMA8_INIT_QA(14) DF_MMA8_INIT_QA(15)
#undef DF_MMA8_INIT_QA

    const device bfloat *k_ring_bf = reinterpret_cast<const device bfloat *>(k_ring);
    const device bfloat *v_ring_bf = reinterpret_cast<const device bfloat *>(v_ring);
    float row_max = -INFINITY;
    float row_sum = 0.0f;

    for (uint tile = tile_start; tile < tile_end; ++tile) {
        const uint t0 = min_ctx_start + tile * 16u;
        const bool aligned_ring = (t0 + 16u <= ctx_pos) && ((t0 % p.capacity) + 16u <= p.capacity);

        if (!aligned_ring) {
            for (uint rk = simd; rk < 16u; rk += 8u) {
                const uint k_pos = t0 + rk;
                bfloat4 kv4 = bfloat4(bfloat(0.0f));
                if (k_pos < ctx_pos) {
                    const uint slot = k_pos % p.capacity;
                    const ushort4 kr = reinterpret_cast<const device ushort4 *>(k_ring + ulong(slot) * stride + ulong(kvh) * 128u)[lane];
                    kv4 = as_type<bfloat4>(kr);
                } else if (k_pos < ctx_pos + rows) {
                    const uint nr = k_pos - ctx_pos;
                    kv4 = bfloat4(reinterpret_cast<const device float4 *>(arena + ulong(p.y) + ulong(p.row0 + nr) * p.ys + ulong(kvh) * 128u)[lane]);
                }
                reinterpret_cast<threadgroup bfloat4 *>(kv_tg + rk * 128u)[lane] = kv4;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#define DF_MMA8_QK_LOAD(KB, KS, I) { \
    simdgroup_bfloat8x8 k0, k1; \
    simdgroup_load(k0, (KB) + (I) * 8u, (KS), ulong2(0), true); \
    simdgroup_multiply_accumulate(s0, q##I, k0, s0); \
    simdgroup_load(k1, (KB) + 8ul * (KS) + (I) * 8u, (KS), ulong2(0), true); \
    simdgroup_multiply_accumulate(s1, q##I, k1, s1); \
}
        if (aligned_ring) {
            const device bfloat *kb = k_ring_bf + ulong(t0 % p.capacity) * stride + ulong(kvh) * 128u;
            DF_MMA8_QK_LOAD(kb, stride, 0) DF_MMA8_QK_LOAD(kb, stride, 1) DF_MMA8_QK_LOAD(kb, stride, 2) DF_MMA8_QK_LOAD(kb, stride, 3)
            DF_MMA8_QK_LOAD(kb, stride, 4) DF_MMA8_QK_LOAD(kb, stride, 5) DF_MMA8_QK_LOAD(kb, stride, 6) DF_MMA8_QK_LOAD(kb, stride, 7)
            DF_MMA8_QK_LOAD(kb, stride, 8) DF_MMA8_QK_LOAD(kb, stride, 9) DF_MMA8_QK_LOAD(kb, stride, 10) DF_MMA8_QK_LOAD(kb, stride, 11)
            DF_MMA8_QK_LOAD(kb, stride, 12) DF_MMA8_QK_LOAD(kb, stride, 13) DF_MMA8_QK_LOAD(kb, stride, 14) DF_MMA8_QK_LOAD(kb, stride, 15)
        } else {
            const threadgroup bfloat *kb = kv_tg;
            DF_MMA8_QK_LOAD(kb, 128ul, 0) DF_MMA8_QK_LOAD(kb, 128ul, 1) DF_MMA8_QK_LOAD(kb, 128ul, 2) DF_MMA8_QK_LOAD(kb, 128ul, 3)
            DF_MMA8_QK_LOAD(kb, 128ul, 4) DF_MMA8_QK_LOAD(kb, 128ul, 5) DF_MMA8_QK_LOAD(kb, 128ul, 6) DF_MMA8_QK_LOAD(kb, 128ul, 7)
            DF_MMA8_QK_LOAD(kb, 128ul, 8) DF_MMA8_QK_LOAD(kb, 128ul, 9) DF_MMA8_QK_LOAD(kb, 128ul, 10) DF_MMA8_QK_LOAD(kb, 128ul, 11)
            DF_MMA8_QK_LOAD(kb, 128ul, 12) DF_MMA8_QK_LOAD(kb, 128ul, 13) DF_MMA8_QK_LOAD(kb, 128ul, 14) DF_MMA8_QK_LOAD(kb, 128ul, 15)
        }
#undef DF_MMA8_QK_LOAD

        float tile_max = -INFINITY;
        uint orig_vis_mask = 0u;
#define DF_MMA8_SCORE(S, KB, E) { \
    const uint j = (KB) * 8u + fn + (E); \
    const uint key_pos = t0 + j; \
    const bool vis = row_ok && (key_pos >= first_r) && (key_pos < max_key_pos); \
    float sc = -INFINITY; \
    if (vis) { \
        orig_vis_mask |= (1u << ((KB) * 2u + (E))); \
        sc = (S).thread_elements()[(E)] * qscale; \
        tile_max = max(tile_max, sc); \
    } \
    (S).thread_elements()[(E)] = sc; \
}
        DF_MMA8_SCORE(s0, 0u, 0u)
        DF_MMA8_SCORE(s0, 0u, 1u)
        DF_MMA8_SCORE(s1, 1u, 0u)
        DF_MMA8_SCORE(s1, 1u, 1u)
#undef DF_MMA8_SCORE

        uint row_vis_mask = orig_vis_mask;
        row_vis_mask |= simd_shuffle_xor(row_vis_mask, 1);
        row_vis_mask |= simd_shuffle_xor(row_vis_mask, 8);
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, 1));
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, 8));

        const bool tile_has = (row_vis_mask != 0u);
        const float new_max = tile_has ? ((row_sum > 0.0f) ? max(row_max, tile_max) : tile_max) : row_max;
        const float factor = tile_has ? ((row_sum > 0.0f) ? metal::fast::exp2(row_max - new_max) : 0.0f) : 1.0f;
        float tile_sum = 0.0f;
        simdgroup_half8x8 p0, p1;
#define DF_MMA8_PROB(P, S, KB, E) { \
    const float pr = (((orig_vis_mask >> ((KB) * 2u + (E))) & 1u) != 0u) \
        ? metal::fast::exp2((S).thread_elements()[(E)] - new_max) \
        : 0.0f; \
    (P).thread_elements()[(E)] = half(pr); \
    tile_sum += pr; \
}
        DF_MMA8_PROB(p0, s0, 0u, 0u)
        DF_MMA8_PROB(p0, s0, 0u, 1u)
        DF_MMA8_PROB(p1, s1, 1u, 0u)
        DF_MMA8_PROB(p1, s1, 1u, 1u)
#undef DF_MMA8_PROB

        tile_sum += simd_shuffle_xor(tile_sum, 1);
        tile_sum += simd_shuffle_xor(tile_sum, 8);
        row_sum = row_sum * factor + tile_sum;
        row_max = new_max;

        if (!aligned_ring) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint rk = simd; rk < 16u; rk += 8u) {
                const uint k_pos = t0 + rk;
                bfloat4 vv4 = bfloat4(bfloat(0.0f));
                if (k_pos < ctx_pos) {
                    const uint slot = k_pos % p.capacity;
                    const ushort4 vr = reinterpret_cast<const device ushort4 *>(v_ring + ulong(slot) * stride + ulong(kvh) * 128u)[lane];
                    vv4 = as_type<bfloat4>(vr);
                } else if (k_pos < ctx_pos + rows) {
                    const uint nr = k_pos - ctx_pos;
                    vv4 = bfloat4(reinterpret_cast<const device float4 *>(arena + ulong(p.z) + ulong(p.row0 + nr) * p.zs + ulong(kvh) * 128u)[lane]);
                }
                reinterpret_cast<threadgroup bfloat4 *>(kv_tg + rk * 128u)[lane] = vv4;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

#define DF_MMA8_PV_LOAD(VB, VS, I) { \
    a##I.thread_elements()[0] *= factor; \
    a##I.thread_elements()[1] *= factor; \
    simdgroup_bfloat8x8 v0, v1; \
    simdgroup_load(v0, (VB) + (I) * 8u, (VS)); \
    simdgroup_multiply_accumulate(a##I, p0, v0, a##I); \
    simdgroup_load(v1, (VB) + 8ul * (VS) + (I) * 8u, (VS)); \
    simdgroup_multiply_accumulate(a##I, p1, v1, a##I); \
}
        if (aligned_ring) {
            const device bfloat *vb = v_ring_bf + ulong(t0 % p.capacity) * stride + ulong(kvh) * 128u;
            DF_MMA8_PV_LOAD(vb, stride, 0) DF_MMA8_PV_LOAD(vb, stride, 1) DF_MMA8_PV_LOAD(vb, stride, 2) DF_MMA8_PV_LOAD(vb, stride, 3)
            DF_MMA8_PV_LOAD(vb, stride, 4) DF_MMA8_PV_LOAD(vb, stride, 5) DF_MMA8_PV_LOAD(vb, stride, 6) DF_MMA8_PV_LOAD(vb, stride, 7)
            DF_MMA8_PV_LOAD(vb, stride, 8) DF_MMA8_PV_LOAD(vb, stride, 9) DF_MMA8_PV_LOAD(vb, stride, 10) DF_MMA8_PV_LOAD(vb, stride, 11)
            DF_MMA8_PV_LOAD(vb, stride, 12) DF_MMA8_PV_LOAD(vb, stride, 13) DF_MMA8_PV_LOAD(vb, stride, 14) DF_MMA8_PV_LOAD(vb, stride, 15)
        } else {
            const threadgroup bfloat *vb = kv_tg;
            DF_MMA8_PV_LOAD(vb, 128ul, 0) DF_MMA8_PV_LOAD(vb, 128ul, 1) DF_MMA8_PV_LOAD(vb, 128ul, 2) DF_MMA8_PV_LOAD(vb, 128ul, 3)
            DF_MMA8_PV_LOAD(vb, 128ul, 4) DF_MMA8_PV_LOAD(vb, 128ul, 5) DF_MMA8_PV_LOAD(vb, 128ul, 6) DF_MMA8_PV_LOAD(vb, 128ul, 7)
            DF_MMA8_PV_LOAD(vb, 128ul, 8) DF_MMA8_PV_LOAD(vb, 128ul, 9) DF_MMA8_PV_LOAD(vb, 128ul, 10) DF_MMA8_PV_LOAD(vb, 128ul, 11)
            DF_MMA8_PV_LOAD(vb, 128ul, 12) DF_MMA8_PV_LOAD(vb, 128ul, 13) DF_MMA8_PV_LOAD(vb, 128ul, 14) DF_MMA8_PV_LOAD(vb, 128ul, 15)
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
#undef DF_MMA8_PV_LOAD
    }

    if (row_ok) {
        device float *dst = att_partials + ((ulong(fm) * p.heads + h) * stripes + stripe) * 132u;
#define DF_MMA8_STORE(I) \
    dst[(I) * 8u + fn] = a##I.thread_elements()[0]; \
    dst[(I) * 8u + fn + 1u] = a##I.thread_elements()[1];
        DF_MMA8_STORE(0) DF_MMA8_STORE(1) DF_MMA8_STORE(2) DF_MMA8_STORE(3)
        DF_MMA8_STORE(4) DF_MMA8_STORE(5) DF_MMA8_STORE(6) DF_MMA8_STORE(7)
        DF_MMA8_STORE(8) DF_MMA8_STORE(9) DF_MMA8_STORE(10) DF_MMA8_STORE(11)
        DF_MMA8_STORE(12) DF_MMA8_STORE(13) DF_MMA8_STORE(14) DF_MMA8_STORE(15)
#undef DF_MMA8_STORE
        if (fn == 0u) {
            dst[128] = row_max;
            dst[129] = row_sum;
        }
    }
}

kernel void df_attention_gqa8_mma_keys(
    device const float *arena [[buffer(0)]],
    device const ushort *k_ring [[buffer(1)]],
    device const ushort *v_ring [[buffer(2)]],
    device float *att_partials [[buffer(3)]],
    constant MK &p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup bfloat kv_tg[16u * 128u];
    df_attention_gqa8_mma_keys_impl(arena, k_ring, v_ring, att_partials, p, p.pos, tgid, simd, lane, kv_tg);
}

kernel void df_attention_gqa8_mma_keys_dyn(
    device const float *arena [[buffer(0)]],
    device const ushort *k_ring [[buffer(1)]],
    device const ushort *v_ring [[buffer(2)]],
    device float *att_partials [[buffer(3)]],
    device const uint *pipe_state [[buffer(4)]],
    constant MK &p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup bfloat kv_tg[16u * 128u];
    df_attention_gqa8_mma_keys_impl(arena, k_ring, v_ring, att_partials, p, pipe_state[0], tgid, simd, lane, kv_tg);
}

// Bidirectional sliding-window GQA for DFlash 2 (head_dim <= 256, 8 SIMDgroups per (row, head)).
// p.pos = ctx_pos (number of committed context tokens prior to noise block).
// Context keys [max(0, q_pos + 1 - p.window) .. p.pos - 1] live in k_ring/v_ring (bf16 ushort, capacity p.capacity).
// Noise keys [0 .. p.rows - 1] live in arena at k_off (p.y, p.ys) and v_off (p.z, p.zs).
// Q lives at p.x (p.xs), out lives at p.every (p.pad_k).
constant uint DF_ATT_SIMDS = 8u;
kernel void df_attention(
    device float *arena [[buffer(0)]],
    device const ushort *k_ring [[buffer(1)]],
    device const ushort *v_ring [[buffer(2)]],
    constant MK &p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float maxes[DF_ATT_SIMDS], sums[DF_ATT_SIMDS], outs[DF_ATT_SIMDS][256];
    uint r = tgid / p.heads;
    uint h = tgid % p.heads;
    if (r >= p.rows) return;

    uint ctx_pos = p.pos;
    uint q_pos = ctx_pos + r;
    uint kvh = h / (p.heads / p.kv_heads);
    uint kv_width = p.kv_heads * p.dim;
    uint ctx_start = (p.window != 0u && q_pos + 1u > p.window) ? (q_pos + 1u - p.window) : 0u;
    if (ctx_start > ctx_pos) ctx_start = ctx_pos;
    uint key_end_rel = ((p.flags & 1u) != 0u) ? (r + 1u) : p.rows;
    uint total_keys = (ctx_pos - ctx_start) + key_end_rel;

    uint E = (p.dim + 31u) / 32u;
    float qv[8], ov[8];
    device const float *qp = arena + ulong(p.x) + ulong(p.row0 + r) * p.xs + ulong(h) * p.dim;
    for (uint e = 0; e < E; ++e) {
        uint c = E * lane + e;
        qv[e] = (c < p.dim) ? qp[c] : 0.0f;
        ov[e] = 0.0f;
    }

    float m_s = -INFINITY;
    float l_s = 0.0f;
    for (uint idx = simd; idx < total_keys; idx += DF_ATT_SIMDS) {
        uint k_pos = ctx_start + idx;
        float dot_acc = 0.0f;
        float kv[8], vv[8];
        if (k_pos < ctx_pos) {
            uint slot = k_pos % p.capacity;
            ulong base = ulong(slot) * kv_width + ulong(kvh) * p.dim;
            for (uint e = 0; e < E; ++e) {
                uint c = E * lane + e;
                kv[e] = (c < p.dim) ? as_type<float>(uint(k_ring[base + c]) << 16) : 0.0f;
                vv[e] = (c < p.dim) ? as_type<float>(uint(v_ring[base + c]) << 16) : 0.0f;
                dot_acc += qv[e] * kv[e];
            }
        } else {
            uint nr = k_pos - ctx_pos;
            device const float *kp = arena + ulong(p.y) + ulong(p.row0 + nr) * p.ys + ulong(kvh) * p.dim;
            device const float *vp = arena + ulong(p.z) + ulong(p.row0 + nr) * p.zs + ulong(kvh) * p.dim;
            for (uint e = 0; e < E; ++e) {
                uint c = E * lane + e;
                kv[e] = (c < p.dim) ? kp[c] : 0.0f;
                vv[e] = (c < p.dim) ? vp[c] : 0.0f;
                dot_acc += qv[e] * kv[e];
            }
        }
        float score = simd_sum(dot_acc) * p.scale;
        float m_next = max(m_s, score);
        float alpha = (m_s == -INFINITY) ? 0.0f : metal::precise::exp(m_s - m_next);
        float beta = metal::precise::exp(score - m_next);
        l_s = l_s * alpha + beta;
        for (uint e = 0; e < E; ++e) ov[e] = ov[e] * alpha + beta * vv[e];
        m_s = m_next;
    }

    if (lane == 0u) {
        maxes[simd] = m_s;
        sums[simd] = l_s;
    }
    for (uint e = 0; e < E; ++e) {
        uint c = E * lane + e;
        if (c < p.dim) outs[simd][c] = ov[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd == 0u) {
        float m_all = -INFINITY;
        for (uint s = 0; s < DF_ATT_SIMDS; ++s) m_all = max(m_all, maxes[s]);
        float denom = 0.0f;
        float acc[8];
        for (uint e = 0; e < E; ++e) acc[e] = 0.0f;
        for (uint s = 0; s < DF_ATT_SIMDS; ++s) {
            if (sums[s] == 0.0f) continue;
            float w = sums[s] * metal::precise::exp(maxes[s] - m_all);
            float scale_o = metal::precise::exp(maxes[s] - m_all);
            denom += w;
            for (uint e = 0; e < E; ++e) {
                uint c = E * lane + e;
                if (c < p.dim) acc[e] += scale_o * outs[s][c];
            }
        }
        float inv_d = denom > 0.0f ? (1.0f / denom) : 0.0f;
        device float *op = arena + ulong(p.every) + ulong(p.row0 + r) * p.pad_k + ulong(h) * p.dim;
        for (uint e = 0; e < E; ++e) {
            uint c = E * lane + e;
            if (c < p.dim) op[c] = acc[e] * inv_d;
        }
    }
}

// Stage 1 of exact GPU top-k (k <= 16) over vocab [0 .. p.m).
// Dispatch grid: (p.rows * shards) threadgroups of 256 threads (shards = p.heads, e.g. 64).
// Outputs: part_vals [rows, shards, k], part_ids [rows, shards, k].
kernel void df_top16_part(
    device const float *logits [[buffer(0)]],
    device float *part_vals [[buffer(1)]],
    device uint *part_ids [[buffer(2)]],
    constant MK &p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float tg_v[8];
    threadgroup float tg_s[8];
    threadgroup float tg_cand_v[128];
    threadgroup uint tg_cand_i[128];

    uint shards = p.heads;
    uint top_k = p.n;
    uint r = tgid / shards;
    uint s = tgid % shards;
    if (r >= p.rows) return;

    uint chunk = (p.m + shards - 1u) / shards;
    uint lo = s * chunk;
    uint hi = min(p.m, lo + chunk);
    device const float *row_p = logits + ulong(p.x) + ulong(p.row0 + r) * p.xs;

    const uint n_shard = (hi > lo) ? (hi - lo) : 0u;
    if (n_shard <= 2048u && top_k <= 16u) {
        float lv[8];
        uint alive = 0u;
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            const uint idx = lo + tid + j * 256u;
            const bool ok = idx < hi;
            lv[j] = ok ? row_p[idx] : -INFINITY;
            if (ok) alive |= (1u << j);
        }

        if (p.kind != 0u) {
            float lmax = -INFINITY;
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                if ((alive & (1u << j)) != 0u) {
                    const float v = (p.eps > 0.0f) ? (p.eps * tanh(lv[j] / p.eps)) : lv[j];
                    lmax = max(lmax, v);
                }
            }
            const float smax = simd_max(lmax);
            if (lane == 0u) tg_v[simd] = smax;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd == 0u) {
                const float rmax = simd_max(lane < 8u ? tg_v[lane] : -INFINITY);
                if (lane == 0u) tg_s[0] = rmax;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float shard_max = tg_s[0];
            float lsum = 0.0f;
            if (shard_max > -1e30f) {
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    if ((alive & (1u << j)) != 0u) {
                        const float v = (p.eps > 0.0f) ? (p.eps * tanh(lv[j] / p.eps)) : lv[j];
                        lsum += metal::fast::exp2(max((v - shard_max) * 1.4426950408889634f, -128.0f));
                    }
                }
            }
            const float ssum = simd_sum(lsum);
            if (lane == 0u) tg_v[simd] = ssum;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float tot = 0.0f;
                for (uint w = 0u; w < 8u; ++w) tot += tg_v[w];
                const ulong stat_base = ulong(p.rows) * shards * top_k + (ulong(r) * shards + s) * 2u;
                part_vals[stat_base] = shard_max;
                part_vals[stat_base + 1u] = tot;
            }
        }

        float best_v = -INFINITY;
        uint best_i = 0xffffffffu;
        uint best_j = 0xffffffffu;
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            if ((alive & (1u << j)) != 0u) {
                const uint idx = lo + tid + j * 256u;
                if (lv[j] > best_v || (lv[j] == best_v && idx < best_i)) {
                    best_v = lv[j];
                    best_i = idx;
                    best_j = j;
                }
            }
        }

        for (uint k = 0u; k < top_k; ++k) {
            float bv = best_v;
            uint bi = best_i;
            for (uint off = 16u; off > 0u; off >>= 1) {
                const float ov = simd_shuffle_down(bv, off);
                const uint oi = simd_shuffle_down(bi, off);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            const uint mask_id = simd_broadcast_first(bi);
            if (lane == 0u) {
                tg_cand_v[simd * top_k + k] = bv;
                tg_cand_i[simd * top_k + k] = bi;
            }
            if (best_i == mask_id && best_j < 8u) {
                alive &= ~(1u << best_j);
                best_v = -INFINITY;
                best_i = 0xffffffffu;
                best_j = 0xffffffffu;
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    if ((alive & (1u << j)) != 0u) {
                        const uint idx = lo + tid + j * 256u;
                        if (lv[j] > best_v || (lv[j] == best_v && idx < best_i)) {
                            best_v = lv[j];
                            best_i = idx;
                            best_j = j;
                        }
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd == 0u) {
            const uint n_cand = 8u * top_k;
            float cv[4];
            uint ci[4];
            uint calive = 0u;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const uint idx = lane + j * 32u;
                if (idx < n_cand) {
                    cv[j] = tg_cand_v[idx];
                    ci[j] = tg_cand_i[idx];
                    calive |= (1u << j);
                } else {
                    cv[j] = -INFINITY;
                    ci[j] = 0xffffffffu;
                }
            }
            float cbv = -INFINITY;
            uint cbi = 0xffffffffu;
            uint cbj = 0xffffffffu;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                if ((calive & (1u << j)) != 0u) {
                    if (cv[j] > cbv || (cv[j] == cbv && ci[j] < cbi)) {
                        cbv = cv[j];
                        cbi = ci[j];
                        cbj = j;
                    }
                }
            }
            const ulong out_base = (ulong(r) * shards + s) * top_k;
            for (uint k = 0u; k < top_k; ++k) {
                float bv = cbv;
                uint bi = cbi;
                for (uint off = 16u; off > 0u; off >>= 1) {
                    const float ov = simd_shuffle_down(bv, off);
                    const uint oi = simd_shuffle_down(bi, off);
                    if (ov > bv || (ov == bv && oi < bi)) {
                        bv = ov;
                        bi = oi;
                    }
                }
                const uint win_id = simd_broadcast_first(bi);
                if (lane == 0u) {
                    part_vals[out_base + k] = bv;
                    part_ids[out_base + k] = bi;
                }
                if (cbi == win_id && cbj < 4u) {
                    calive &= ~(1u << cbj);
                    cbv = -INFINITY;
                    cbi = 0xffffffffu;
                    cbj = 0xffffffffu;
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j) {
                        if ((calive & (1u << j)) != 0u) {
                            if (cv[j] > cbv || (cv[j] == cbv && ci[j] < cbi)) {
                                cbv = cv[j];
                                cbi = ci[j];
                                cbj = j;
                            }
                        }
                    }
                }
            }
        }
        return;
    }
    threadgroup uint tg_i[8];
    threadgroup uint chosen_id;
    if (n_shard <= 4096u) {
        float lv[16];
        uint li[16];
        uint count = 0u;
        for (uint idx = lo + tid; idx < hi; idx += 256u) {
            lv[count] = row_p[idx];
            li[count] = idx;
            ++count;
        }

        if (p.kind != 0u) {
            float lmax = -INFINITY;
            for (uint j = 0u; j < count; ++j) {
                float v = (p.eps > 0.0f) ? (p.eps * tanh(lv[j] / p.eps)) : lv[j];
                lmax = max(lmax, v);
            }
            float smax = simd_max(lmax);
            if (lane == 0u) tg_v[simd] = smax;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd == 0u) {
                float rmax = simd_max(lane < 8u ? tg_v[lane] : -INFINITY);
                if (lane == 0u) tg_s[0] = rmax;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float shard_max = tg_s[0];
            float lsum = 0.0f;
            if (shard_max > -1e30f) {
                for (uint j = 0u; j < count; ++j) {
                    float v = (p.eps > 0.0f) ? (p.eps * tanh(lv[j] / p.eps)) : lv[j];
                    lsum += metal::fast::exp2(max((v - shard_max) * 1.4426950408889634f, -128.0f));
                }
            }
            float ssum = simd_sum(lsum);
            if (lane == 0u) tg_v[simd] = ssum;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float tot = 0.0f;
                for (uint w = 0u; w < 8u; ++w) tot += tg_v[w];
                ulong stat_base = ulong(p.rows) * shards * top_k + (ulong(r) * shards + s) * 2u;
                part_vals[stat_base] = shard_max;
                part_vals[stat_base + 1u] = tot;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        float best_v = -INFINITY;
        uint best_i = 0xffffffffu;
        uint best_j = 0xffffffffu;
        for (uint j = 0u; j < count; ++j) {
            if (lv[j] > best_v || (lv[j] == best_v && li[j] < best_i)) {
                best_v = lv[j];
                best_i = li[j];
                best_j = j;
            }
        }

        for (uint k = 0u; k < top_k; ++k) {
            float bv = best_v;
            uint bi = best_i;
            for (uint off = 16u; off > 0u; off >>= 1) {
                float ov = simd_shuffle_down(bv, off);
                uint oi = simd_shuffle_down(bi, off);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == 0u) {
                tg_v[simd] = bv;
                tg_i[simd] = bi;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid == 0u) {
                float mv = -INFINITY;
                uint mi = 0xffffffffu;
                for (uint w = 0u; w < 8u; ++w) {
                    if (tg_v[w] > mv || (tg_v[w] == mv && tg_i[w] < mi)) {
                        mv = tg_v[w];
                        mi = tg_i[w];
                    }
                }
                ulong out_idx = (ulong(r) * shards + s) * top_k + k;
                part_vals[out_idx] = mv;
                part_ids[out_idx] = mi;
                chosen_id = mi;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint mask_id = chosen_id;
            if (best_i == mask_id && best_j < count) {
                lv[best_j] = -INFINITY;
                li[best_j] = 0xffffffffu;
                best_v = -INFINITY;
                best_i = 0xffffffffu;
                best_j = 0xffffffffu;
                for (uint j = 0u; j < count; ++j) {
                    if (lv[j] > best_v || (lv[j] == best_v && li[j] < best_i)) {
                        best_v = lv[j];
                        best_i = li[j];
                        best_j = j;
                    }
                }
            }
        }
        return;
    }

    float lv[24];
    uint li[24];
    uint count = 0u;
    for (uint idx = lo + tid; idx < hi; idx += 256u) {
        if (count < 24u) {
            lv[count] = row_p[idx];
            li[count] = idx;
            ++count;
        }
    }

    if (p.kind != 0u) {
        float lmax = -INFINITY;
        for (uint j = 0u; j < count; ++j) {
            float v = (p.eps > 0.0f) ? (p.eps * tanh(lv[j] / p.eps)) : lv[j];
            lmax = max(lmax, v);
        }
        float smax = simd_max(lmax);
        if (lane == 0u) tg_v[simd] = smax;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd == 0u) {
            float rmax = simd_max(lane < 8u ? tg_v[lane] : -INFINITY);
            if (lane == 0u) tg_s[0] = rmax;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float shard_max = tg_s[0];
        float lsum = 0.0f;
        if (shard_max > -1e30f) {
            for (uint j = 0u; j < count; ++j) {
                float v = (p.eps > 0.0f) ? (p.eps * tanh(lv[j] / p.eps)) : lv[j];
                lsum += metal::precise::exp(v - shard_max);
            }
        }
        float ssum = simd_sum(lsum);
        if (lane == 0u) tg_v[simd] = ssum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float tot = 0.0f;
            for (uint w = 0u; w < 8u; ++w) tot += tg_v[w];
            ulong stat_base = ulong(p.rows) * shards * top_k + (ulong(r) * shards + s) * 2u;
            part_vals[stat_base] = shard_max;
            part_vals[stat_base + 1u] = tot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint k = 0u; k < top_k; ++k) {
        float bv = -INFINITY;
        uint bi = 0xffffffffu;
        for (uint j = 0u; j < count; ++j) {
            if (lv[j] > bv || (lv[j] == bv && li[j] < bi)) {
                bv = lv[j];
                bi = li[j];
            }
        }
        // SIMD reduce using shuffle.
        for (uint off = 16u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_down(bv, off);
            uint oi = simd_shuffle_down(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0u) {
            tg_v[simd] = bv;
            tg_i[simd] = bi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float mv = -INFINITY;
            uint mi = 0xffffffffu;
            for (uint w = 0u; w < 8u; ++w) {
                if (tg_v[w] > mv || (tg_v[w] == mv && tg_i[w] < mi)) {
                    mv = tg_v[w];
                    mi = tg_i[w];
                }
            }
            ulong out_idx = (ulong(r) * shards + s) * top_k + k;
            part_vals[out_idx] = mv;
            part_ids[out_idx] = mi;
            chosen_id = mi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint mask_id = chosen_id;
        for (uint j = 0u; j < count; ++j) {
            if (li[j] == mask_id) lv[j] = -INFINITY;
        }
    }
}

// Stage 2 of exact GPU top-k (k <= 16): merges (shards * top_k) <= 1024 candidates per row.
// Dispatch grid: p.rows threadgroups of 256 threads.
kernel void df_top16_merge(
    device const float *part_vals [[buffer(0)]],
    device const uint *part_ids [[buffer(1)]],
    device float *out_vals [[buffer(2)]],
    device uint *out_ids [[buffer(3)]],
    constant MK &p [[buffer(8)]],
    uint r [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float tg_v[20];
    threadgroup uint tg_i[8];
    threadgroup uint chosen_id;
    threadgroup float tg_cand_v[128];
    threadgroup uint tg_cand_i[128];

    if (r >= p.rows) return;
    uint shards = p.heads;
    uint top_k = p.n;
    uint total = shards * top_k;
    ulong row_base = ulong(r) * total;

    if (total <= 2048u && top_k <= 16u) {
        float lv[8];
        uint li[8];
        uint alive = 0u;
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            const uint idx = tid + j * 256u;
            if (idx < total) {
                lv[j] = part_vals[row_base + idx];
                li[j] = part_ids[row_base + idx];
                alive |= (1u << j);
            } else {
                lv[j] = -INFINITY;
                li[j] = 0xffffffffu;
            }
        }

        float best_v = -INFINITY;
        uint best_i = 0xffffffffu;
        uint best_j = 0xffffffffu;
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            if ((alive & (1u << j)) != 0u) {
                if (lv[j] > best_v || (lv[j] == best_v && li[j] < best_i)) {
                    best_v = lv[j];
                    best_i = li[j];
                    best_j = j;
                }
            }
        }

        for (uint k = 0u; k < top_k; ++k) {
            float bv = best_v;
            uint bi = best_i;
            for (uint off = 16u; off > 0u; off >>= 1) {
                const float ov = simd_shuffle_down(bv, off);
                const uint oi = simd_shuffle_down(bi, off);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            const uint mask_id = simd_broadcast_first(bi);
            if (lane == 0u) {
                tg_cand_v[simd * top_k + k] = bv;
                tg_cand_i[simd * top_k + k] = bi;
            }
            if (mask_id != 0xffffffffu) {
                bool hit = false;
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    if ((alive & (1u << j)) != 0u && li[j] == mask_id) {
                        alive &= ~(1u << j);
                        hit = true;
                    }
                }
                if (hit) {
                    best_v = -INFINITY;
                    best_i = 0xffffffffu;
                    best_j = 0xffffffffu;
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) {
                        if ((alive & (1u << j)) != 0u) {
                            if (lv[j] > best_v || (lv[j] == best_v && li[j] < best_i)) {
                                best_v = lv[j];
                                best_i = li[j];
                                best_j = j;
                            }
                        }
                    }
                }
            }
        }
        (void)best_j;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd == 0u) {
            const uint n_cand = 8u * top_k;
            float cv[4];
            uint ci[4];
            uint calive = 0u;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const uint idx = lane + j * 32u;
                if (idx < n_cand) {
                    cv[j] = tg_cand_v[idx];
                    ci[j] = tg_cand_i[idx];
                    calive |= (1u << j);
                } else {
                    cv[j] = -INFINITY;
                    ci[j] = 0xffffffffu;
                }
            }
            float cbv = -INFINITY;
            uint cbi = 0xffffffffu;
            uint cbj = 0xffffffffu;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                if ((calive & (1u << j)) != 0u) {
                    if (cv[j] > cbv || (cv[j] == cbv && ci[j] < cbi)) {
                        cbv = cv[j];
                        cbi = ci[j];
                        cbj = j;
                    }
                }
            }
            for (uint k = 0u; k < top_k; ++k) {
                float bv = cbv;
                uint bi = cbi;
                for (uint off = 16u; off > 0u; off >>= 1) {
                    const float ov = simd_shuffle_down(bv, off);
                    const uint oi = simd_shuffle_down(bi, off);
                    if (ov > bv || (ov == bv && oi < bi)) {
                        bv = ov;
                        bi = oi;
                    }
                }
                const uint win_id = simd_broadcast_first(bi);
                if (lane == 0u) {
                    const ulong out_idx = ulong(r) * top_k + k;
                    out_vals[out_idx] = bv;
                    out_ids[out_idx] = bi;
                    tg_v[2u + k] = bv;
                }
                if (win_id != 0xffffffffu) {
                    bool hit = false;
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j) {
                        if ((calive & (1u << j)) != 0u && ci[j] == win_id) {
                            calive &= ~(1u << j);
                            hit = true;
                        }
                    }
                    if (hit) {
                        cbv = -INFINITY;
                        cbi = 0xffffffffu;
                        cbj = 0xffffffffu;
                        #pragma unroll
                        for (uint j = 0u; j < 4u; ++j) {
                            if ((calive & (1u << j)) != 0u) {
                                if (cv[j] > cbv || (cv[j] == cbv && ci[j] < cbi)) {
                                    cbv = cv[j];
                                    cbi = ci[j];
                                    cbj = j;
                                }
                            }
                        }
                    }
                }
            }
            (void)cbj;
        } else if (simd == 1u && p.kind != 0u) {
            float smax_local = -INFINITY;
            float ssum_local = 0.0f;
            const ulong part_stat_base = ulong(p.rows) * shards * top_k + ulong(r) * shards * 2u;
            for (uint s = lane; s < shards; s += 32u) {
                const float m = part_vals[part_stat_base + ulong(s) * 2u];
                const float l = part_vals[part_stat_base + ulong(s) * 2u + 1u];
                if (l > 0.0f) {
                    if (m > smax_local) {
                        ssum_local = ssum_local * metal::precise::exp(smax_local - m) + l;
                        smax_local = m;
                    } else {
                        ssum_local += l * metal::precise::exp(m - smax_local);
                    }
                }
            }
            const float row_max = simd_max(smax_local);
            const float scaled_sum = (ssum_local > 0.0f && row_max > -1e30f) ? (ssum_local * metal::precise::exp(smax_local - row_max)) : 0.0f;
            const float z_total = simd_sum(scaled_sum);
            if (lane == 0u) {
                tg_v[0] = row_max;
                tg_v[1] = z_total;
            }
        }
        if (p.kind != 0u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd == 0u) {
                const float row_max = tg_v[0];
                const float z_total = tg_v[1];
                float term = 0.0f;
                if (lane < top_k && row_max > -1e30f) {
                    const float raw_v = tg_v[2u + lane];
                    const float cap_v = (p.eps > 0.0f) ? (p.eps * tanh(raw_v / p.eps)) : raw_v;
                    term = metal::precise::exp(cap_v - row_max);
                }
                const float z_top = simd_sum(term);
                if (lane == 0u) {
                    const float z_tail = max(z_total - z_top, 0.0f);
                    out_vals[ulong(p.rows) * top_k + r] = (z_tail > 1e-30f && row_max > -1e30f)
                        ? (row_max + metal::precise::log(z_tail))
                        : -1e30f;
                }
            }
        }
        return;
    }

    float lv[8];
    uint li[8];
    uint count = 0u;
    for (uint idx = tid; idx < total; idx += 256u) {
        if (count < 8u) {
            lv[count] = part_vals[row_base + idx];
            li[count] = part_ids[row_base + idx];
            ++count;
        }
    }

    for (uint k = 0u; k < top_k; ++k) {
        float bv = -INFINITY;
        uint bi = 0xffffffffu;
        for (uint j = 0u; j < count; ++j) {
            if (lv[j] > bv || (lv[j] == bv && li[j] < bi)) {
                bv = lv[j];
                bi = li[j];
            }
        }
        for (uint off = 16u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_down(bv, off);
            uint oi = simd_shuffle_down(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0u) {
            tg_v[simd] = bv;
            tg_i[simd] = bi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float mv = -INFINITY;
            uint mi = 0xffffffffu;
            for (uint w = 0u; w < 8u; ++w) {
                if (tg_v[w] > mv || (tg_v[w] == mv && tg_i[w] < mi)) {
                    mv = tg_v[w];
                    mi = tg_i[w];
                }
            }
            ulong out_idx = ulong(r) * top_k + k;
            out_vals[out_idx] = mv;
            out_ids[out_idx] = mi;
            chosen_id = mi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint mask_id = chosen_id;
        for (uint j = 0u; j < count; ++j) {
            if (li[j] == mask_id) lv[j] = -INFINITY;
        }
    }

    if (p.kind != 0u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float smax_local = -INFINITY;
        float ssum_local = 0.0f;
        const ulong part_stat_base = ulong(p.rows) * shards * top_k + ulong(r) * shards * 2u;
        for (uint s = tid; s < shards; s += 256u) {
            float m = part_vals[part_stat_base + ulong(s) * 2u];
            float l = part_vals[part_stat_base + ulong(s) * 2u + 1u];
            if (l > 0.0f) {
                if (m > smax_local) {
                    ssum_local = ssum_local * metal::precise::exp(smax_local - m) + l;
                    smax_local = m;
                } else {
                    ssum_local += l * metal::precise::exp(m - smax_local);
                }
            }
        }
        float sm_s = simd_max(smax_local);
        if (lane == 0u) tg_v[simd] = sm_s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd == 0u) {
            float gmax = simd_max(lane < 8u ? tg_v[lane] : -INFINITY);
            if (lane == 0u) tg_v[0] = gmax;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float row_max = tg_v[0];
        float scaled_sum = (ssum_local > 0.0f && row_max > -1e30f) ? (ssum_local * metal::precise::exp(smax_local - row_max)) : 0.0f;
        float s_tot = simd_sum(scaled_sum);
        if (lane == 0u) tg_v[simd] = s_tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float z_total = 0.0f;
            for (uint w = 0u; w < 8u; ++w) z_total += tg_v[w];
            float z_top = 0.0f;
            if (row_max > -1e30f) {
                for (uint k = 0u; k < top_k; ++k) {
                    float raw_v = out_vals[ulong(r) * top_k + k];
                    float cap_v = (p.eps > 0.0f) ? (p.eps * tanh(raw_v / p.eps)) : raw_v;
                    z_top += metal::precise::exp(cap_v - row_max);
                }
            }
            float z_tail = max(z_total - z_top, 0.0f);
            out_vals[ulong(p.rows) * top_k + r] = (z_tail > 1e-30f && row_max > -1e30f)
                ? (row_max + metal::precise::log(z_tail))
                : -1e30f;
        }
    }
}

// DFlash 2 CandidateSelector sequential greedy path decoding.
// One threadgroup of 512 threads (16 SIMDgroups, k = simd < top_k).
// p.rows = draft positions (B - 1, e.g. 7), p.n = selector_rank (e.g. 256),
// p.m = top_k (e.g. 16), p.pos = anchor_token, p.eps = softcap (30.0 for after_correction, 0 = none).
// p.w = pred_codebook byte offset, p.s = succ_codebook byte offset, p.dtype = codebook dtype (2 = bf16).
// When p.kind != 0, writes post-selector top-1 confidence as float bit-pattern to out_tokens[p.rows + 1 + pos].
inline void df_select_path_impl(
    device const float *h_sel,
    device const uchar *pred_cb,
    device const uchar *succ_cb,
    device const float *top_vals,
    device const uint *top_ids,
    device uint *out_tokens,
    constant MK &p,
    uint anchor_in,
    uint simd,
    uint lane,
    uint tid,
    threadgroup float *tg_scores,
    threadgroup uint *tg_cands,
    threadgroup uint *tg_prev) {
    uint top_k = p.m;
    uint rank = p.n;
    if (tid == 0u) {
        *tg_prev = anchor_in;
        out_tokens[0] = anchor_in;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pos = 0u; pos < p.rows; ++pos) {
        uint prev = *tg_prev;
        if (simd < top_k) {
            uint cand = top_ids[ulong(pos) * top_k + simd];
            float dot_acc = 0.0f;
            for (uint d = lane; d < rank; d += 32u) {
                float pr = mk_load(pred_cb, p.w, p.dtype, ulong(prev) * rank + d);
                float hs = h_sel[ulong(pos) * p.xs + p.x + d];
                float sc = mk_load(succ_cb, p.s, p.dtype, ulong(cand) * rank + d);
                dot_acc += pr * hs * sc;
            }
            float edge = simd_sum(dot_acc);
            if (lane == 0u) {
                float raw = top_vals[ulong(pos) * top_k + simd] + edge;
                tg_scores[simd] = (p.eps > 0.0f) ? (p.eps * tanh(raw / p.eps)) : raw;
                tg_cands[simd] = cand;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float best_s = -INFINITY;
            uint best_c = 0u;
            for (uint k = 0u; k < top_k; ++k) {
                float s = tg_scores[k];
                uint c = tg_cands[k];
                if (s > best_s || (s == best_s && c < best_c)) {
                    best_s = s;
                    best_c = c;
                }
            }
            if (p.kind != 0u) {
                float tail_lse = top_vals[ulong(p.rows) * top_k + pos];
                float m = best_s;
                if (tail_lse > -1e29f && tail_lse > m) m = tail_lse;
                float z = (tail_lse > -1e29f) ? metal::precise::exp(tail_lse - m) : 0.0f;
                for (uint k = 0u; k < top_k; ++k) {
                    z += metal::precise::exp(tg_scores[k] - m);
                }
                float conf = (z > 0.0f) ? clamp(metal::precise::exp(best_s - m) / z, 0.0f, 1.0f) : 0.0f;
                out_tokens[p.rows + 1u + pos] = as_type<uint>(conf);
            }
            *tg_prev = best_c;
            out_tokens[1u + pos] = best_c;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u && p.pad_k != 0u) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        atomic_store_explicit(reinterpret_cast<device atomic_uint *>(&out_tokens[p.pad_k]), p.pad_r, memory_order_relaxed);
    }
}

kernel void df_select_path(
    device const float *h_sel [[buffer(0)]],
    device const uchar *pred_cb [[buffer(1)]],
    device const uchar *succ_cb [[buffer(2)]],
    device const float *top_vals [[buffer(3)]],
    device const uint *top_ids [[buffer(4)]],
    device uint *out_tokens [[buffer(5)]],
    constant MK &p [[buffer(8)]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float tg_scores[32];
    threadgroup uint tg_cands[32];
    threadgroup uint tg_prev;
    df_select_path_impl(h_sel, pred_cb, succ_cb, top_vals, top_ids, out_tokens, p, p.pos, simd, lane, tid, tg_scores, tg_cands, &tg_prev);
}

kernel void df_select_path_dyn(
    device const float *h_sel [[buffer(0)]],
    device const uchar *pred_cb [[buffer(1)]],
    device const uchar *succ_cb [[buffer(2)]],
    device const float *top_vals [[buffer(3)]],
    device const uint *top_ids [[buffer(4)]],
    device uint *out_tokens [[buffer(5)]],
    device const uint *pipe_state [[buffer(6)]],
    constant MK &p [[buffer(8)]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float tg_scores[32];
    threadgroup uint tg_cands[32];
    threadgroup uint tg_prev;
    df_select_path_impl(h_sel, pred_cb, succ_cb, top_vals, top_ids, out_tokens, p, pipe_state[1], simd, lane, tid, tg_scores, tg_cands, &tg_prev);
}

inline void df_select_path_prep_impl(
    device const uchar *pred_cb,
    device const uchar *succ_cb,
    device const uint *top_ids,
    device float *arena,
    constant MK &p,
    uint anchor_in,
    uint gid) {
    const uint row_id = gid >> 5u;
    const uint lane = gid & 31u;
    const uint top_k = p.m;
    const uint n_pred = 1u + (p.rows - 1u) * top_k;
    const uint total_rows = n_pred + p.rows * top_k;
    if (row_id >= total_rows) return;
    const device uint4 *src;
    if (row_id < n_pred) {
        const uint tok = (row_id == 0u) ? anchor_in : top_ids[row_id - 1u];
        src = reinterpret_cast<const device uint4 *>(pred_cb + p.w + ulong(tok) * 512ul);
    } else {
        const uint tok = top_ids[row_id - n_pred];
        src = reinterpret_cast<const device uint4 *>(succ_cb + p.s + ulong(tok) * 512ul);
    }
    reinterpret_cast<device uint4 *>(arena + p.y)[ulong(row_id) * 32ul + lane] = src[lane];
}

kernel void df_select_path_prep(
    device const uchar *pred_cb [[buffer(0)]],
    device const uchar *succ_cb [[buffer(1)]],
    device const uint *top_ids [[buffer(2)]],
    device float *arena [[buffer(3)]],
    constant MK &p [[buffer(8)]],
    uint gid [[thread_position_in_grid]]) {
    df_select_path_prep_impl(pred_cb, succ_cb, top_ids, arena, p, p.pos, gid);
}

kernel void df_select_path_prep_dyn(
    device const uchar *pred_cb [[buffer(0)]],
    device const uchar *succ_cb [[buffer(1)]],
    device const uint *top_ids [[buffer(2)]],
    device float *arena [[buffer(3)]],
    device const uint *pipe_state [[buffer(4)]],
    constant MK &p [[buffer(8)]],
    uint gid [[thread_position_in_grid]]) {
    df_select_path_prep_impl(pred_cb, succ_cb, top_ids, arena, p, pipe_state[1], gid);
}

inline void df_select_path_fast_impl(
    device const float *arena,
    device const float *top_vals,
    device const uint *top_ids,
    device uint *out_tokens,
    constant MK &p,
    uint anchor_in,
    uint simd,
    uint lane,
    uint tid,
    threadgroup float *tg_scores,
    threadgroup uint *tg_cands,
    threadgroup uint *tg_prev_slot) {
    const uint top_k = p.m;
    const uint n_pred = 1u + (p.rows - 1u) * top_k;
    const device uint4 *pred_base = reinterpret_cast<const device uint4 *>(arena + p.y);
    const device uint4 *succ_base = pred_base + ulong(n_pred) * 32ul;
    if (tid == 0u) {
        *tg_prev_slot = 0u;
        out_tokens[0] = anchor_in;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pos = 0u; pos < p.rows; ++pos) {
        const uint prev_slot = *tg_prev_slot;
        if (simd < top_k) {
            const uint4 pr_u = pred_base[ulong(prev_slot) * 32ul + lane];
            const uint4 sc_u = succ_base[ulong(pos * top_k + simd) * 32ul + lane];
            const device float4 *hs4 = reinterpret_cast<const device float4 *>(arena + ulong(p.x) + ulong(pos) * p.xs);
            const float4 hs0 = hs4[lane * 2u];
            const float4 hs1 = hs4[lane * 2u + 1u];
            const float4 pr0 = as_type<float4>(uint4(as_type<ushort4>(pr_u.xy)) << 16);
            const float4 pr1 = as_type<float4>(uint4(as_type<ushort4>(pr_u.zw)) << 16);
            const float4 sc0 = as_type<float4>(uint4(as_type<ushort4>(sc_u.xy)) << 16);
            const float4 sc1 = as_type<float4>(uint4(as_type<ushort4>(sc_u.zw)) << 16);
            const float edge = simd_sum(dot(pr0 * hs0, sc0) + dot(pr1 * hs1, sc1));
            if (lane == 0u) {
                const float raw = top_vals[ulong(pos) * top_k + simd] + edge;
                tg_scores[simd] = (p.eps > 0.0f) ? (p.eps * tanh(raw / p.eps)) : raw;
                tg_cands[simd] = top_ids[ulong(pos) * top_k + simd];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float best_s = -INFINITY;
            uint best_c = 0u;
            uint best_k = 0u;
            for (uint k = 0u; k < top_k; ++k) {
                const float s = tg_scores[k];
                const uint c = tg_cands[k];
                if (s > best_s || (s == best_s && c < best_c)) {
                    best_s = s;
                    best_c = c;
                    best_k = k;
                }
            }
            if (p.kind != 0u) {
                const float tail_lse = top_vals[ulong(p.rows) * top_k + pos];
                float m = best_s;
                if (tail_lse > -1e29f && tail_lse > m) m = tail_lse;
                float z = (tail_lse > -1e29f) ? metal::precise::exp(tail_lse - m) : 0.0f;
                for (uint k = 0u; k < top_k; ++k) {
                    z += metal::precise::exp(tg_scores[k] - m);
                }
                const float conf = (z > 0.0f) ? clamp(metal::precise::exp(best_s - m) / z, 0.0f, 1.0f) : 0.0f;
                out_tokens[p.rows + 1u + pos] = as_type<uint>(conf);
            }
            *tg_prev_slot = 1u + pos * top_k + best_k;
            out_tokens[1u + pos] = best_c;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u && p.pad_k != 0u) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        atomic_store_explicit(reinterpret_cast<device atomic_uint *>(&out_tokens[p.pad_k]), p.pad_r, memory_order_relaxed);
    }
}

kernel void df_select_path_fast(
    device const float *arena [[buffer(0)]],
    device const float *top_vals [[buffer(1)]],
    device const uint *top_ids [[buffer(2)]],
    device uint *out_tokens [[buffer(3)]],
    constant MK &p [[buffer(8)]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float tg_scores[32];
    threadgroup uint tg_cands[32];
    threadgroup uint tg_prev_slot;
    df_select_path_fast_impl(arena, top_vals, top_ids, out_tokens, p, p.pos, simd, lane, tid, tg_scores, tg_cands, &tg_prev_slot);
}

kernel void df_select_path_fast_dyn(
    device const float *arena [[buffer(0)]],
    device const float *top_vals [[buffer(1)]],
    device const uint *top_ids [[buffer(2)]],
    device uint *out_tokens [[buffer(3)]],
    device const uint *pipe_state [[buffer(4)]],
    constant MK &p [[buffer(8)]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float tg_scores[32];
    threadgroup uint tg_cands[32];
    threadgroup uint tg_prev_slot;
    df_select_path_fast_impl(arena, top_vals, top_ids, out_tokens, p, pipe_state[1], simd, lane, tid, tg_scores, tg_cands, &tg_prev_slot);
}

// ---- Draft-only on-load Q4_0 / Q8_0 quantization & K=128 hardware half->float MMA kernels ----

template <bool IsQ8>
inline void df_quantize_bf16_impl(device const uchar *src, device uchar *dst_q, device uchar *dst_s,
                                  constant MK &p, uint gid, uint lane) {
    const uint g_idx = gid / 32u;
    const uint groups_per_row = p.n / 32u;
    const uint row = g_idx / groups_per_row;
    if (row >= p.pad_r) return;
    const uint g = g_idx % groups_per_row;
    const float wv = (row < p.m)
        ? as_type<float>(uint(reinterpret_cast<const device ushort *>(src + p.w)[ulong(row) * p.n + g * 32u + lane]) << 16)
        : 0.0f;
    const float amax = simd_max(fabs(wv));
    if constexpr (IsQ8) {
        const half sc = (amax > 0.0f) ? half(amax / 127.0f) : half(0.0h);
        const float inv = (float(sc) > 0.0f) ? (1.0f / float(sc)) : 0.0f;
        const char q = char(clamp(int(rint(wv * inv)), -127, 127));
        reinterpret_cast<device char *>(dst_q + p.s)[ulong(g_idx) * 32ul + lane] = q;
        if (lane == 0u) reinterpret_cast<device half *>(dst_s + p.b)[ulong(g_idx)] = sc;
    } else {
        const half sc = (amax > 0.0f) ? half(amax / 7.0f) : half(0.0h);
        const float inv = (float(sc) > 0.0f) ? (1.0f / float(sc)) : 0.0f;
        const int q = clamp(int(rint(wv * inv)), -7, 7);
        const uint u = uint(q + 8);
        const uint u_hi = simd_shuffle_down(u, 1u);
        if ((lane & 1u) == 0u) {
            dst_q[p.s + ulong(g_idx) * 16ul + (lane >> 1)] = uchar((u & 15u) | ((u_hi & 15u) << 4));
        }
        if (lane == 0u) reinterpret_cast<device half *>(dst_s + p.b)[ulong(g_idx)] = sc;
    }
}

kernel void df_quantize_bf16_to_q4(device const uchar *src [[buffer(0)]], device uchar *dst_q [[buffer(1)]],
                                   device uchar *dst_s [[buffer(2)]], constant MK &p [[buffer(8)]],
                                   uint gid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    df_quantize_bf16_impl<false>(src, dst_q, dst_s, p, gid, lane);
}

kernel void df_quantize_bf16_to_q8(device const uchar *src [[buffer(0)]], device uchar *dst_q [[buffer(1)]],
                                   device uchar *dst_s [[buffer(2)]], constant MK &p [[buffer(8)]],
                                   uint gid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    df_quantize_bf16_impl<true>(src, dst_q, dst_s, p, gid, lane);
}

template <bool IsQ8>
inline void df_dequant_group32(device const uchar *q_base, device const uchar *s_base,
                               ulong g_idx, threadgroup half *dst) {
    const half sc = reinterpret_cast<const device half *>(s_base)[g_idx];
    threadgroup half4 *bd = reinterpret_cast<threadgroup half4 *>(dst);
    if constexpr (!IsQ8) {
        const uint4 raw = reinterpret_cast<const device uint4 *>(q_base)[g_idx];
        const half h8 = half(8.0h);
        #pragma unroll
        for (uint w = 0u; w < 4u; ++w) {
            const uint v = raw[w];
            bd[w * 2u] = (half4(half(v & 15u), half((v >> 4) & 15u), half((v >> 8) & 15u), half((v >> 12) & 15u)) - h8) * sc;
            bd[w * 2u + 1u] = (half4(half((v >> 16) & 15u), half((v >> 20) & 15u), half((v >> 24) & 15u), half((v >> 28) & 15u)) - h8) * sc;
        }
    } else {
        const device uint4 *qp = reinterpret_cast<const device uint4 *>(q_base) + g_idx * 2ul;
        const uint4 r0 = qp[0];
        const uint4 r1 = qp[1];
        #pragma unroll
        for (uint w = 0u; w < 4u; ++w) {
            bd[w] = half4(as_type<char4>(r0[w])) * sc;
            bd[w + 4u] = half4(as_type<char4>(r1[w])) * sc;
        }
    }
}

template <bool IsQ8>
inline void df_q_mma_m8n16_impl(device const float *src, device const uchar *q_buf, device const uchar *s_buf,
                                device float *dst, constant MK &p,
                                threadgroup half *a_tg, threadgroup half *b_tg,
                                uint group, uint tid, uint simd, uint lane) {
    constexpr uint K = 128u, L = 136u;
    const uint n_tiles = (p.m + 15u) / 16u;
    const uint splits = max(p.taps, 1u);
    const uint split = group / n_tiles;
    if (split >= splits) return;
    const uint c0 = (group % n_tiles) * 16u;
    if (c0 >= p.m) return;

    const uint rows = min(p.rows, 8u);
    const uint k_blocks = p.n / K;
    const uint kb0 = (k_blocks * split) / splits;
    const uint kb1 = (k_blocks * (split + 1u)) / splits;
    const uint ar = tid / 8u, ac = (tid % 8u) * 16u;
    const uint wc = tid / 4u, wg = tid % 4u;
    const bool a_ok = ar < rows;
    const device float4 *xp = reinterpret_cast<const device float4 *>(src + p.x + ulong(p.row0 + (a_ok ? ar : 0u)) * p.xs);
    device const uchar *qb = q_buf + p.w;
    device const uchar *sb = s_buf + p.s;
    const ulong groups_per_row = p.n / 32u;
    const ulong w_row_base = ulong(c0 + wc) * groups_per_row + wg;

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint kb = kb0; kb < kb1; ++kb) {
        const uint k = kb * K;
        threadgroup half4 *ad = reinterpret_cast<threadgroup half4 *>(a_tg + ar * L + ac);
        #pragma unroll
        for (uint u = 0u; u < 4u; ++u) {
            ad[u] = half4(a_ok ? xp[(k + ac) / 4u + u] : float4(0.0f));
        }
        df_dequant_group32<IsQ8>(qb, sb, w_row_base + ulong(kb) * 4ul, b_tg + wc * L + wg * 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kf = 0u; kf < K; kf += 8u) {
            simdgroup_half8x8 af, bf;
            simdgroup_load(af, a_tg + kf, L);
            simdgroup_load(bf, b_tg + simd * 8u * L + kf, L, ulong2(0), true);
            simdgroup_multiply_accumulate(acc, af, bf, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint fr = ((lane / 4u) & 4u) + (lane / 2u) % 4u;
    const uint fc = (((lane / 4u) & 2u) + lane % 2u) * 2u;
    if (fr < rows) {
        const uint col = c0 + simd * 8u + fc;
        const float v0 = acc.thread_elements()[0];
        const float v1 = acc.thread_elements()[1];
        if (splits == 1u) {
            const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;
            device float *out = dst + p.y + ulong(p.row0 + fr) * p.ys + col;
            if (col < p.m) out[0] = round_out ? mk_bf16(v0) : v0;
            if (col + 1u < p.m) out[1] = round_out ? mk_bf16(v1) : v1;
        } else {
            device float *out = dst + (ulong(split) * rows + fr) * p.m + col;
            if (col < p.m) out[0] = v0;
            if (col + 1u < p.m) out[1] = v1;
        }
    }
}

#define DF_Q_MMA_M8N16(NAME, IS_Q8) \
    kernel void NAME(device const float *src [[buffer(0)]], device const uchar *q_buf [[buffer(1)]], \
                     device const uchar *s_buf [[buffer(2)]], device float *dst [[buffer(3)]], \
                     constant MK &p [[buffer(8)]], uint group [[threadgroup_position_in_grid]], \
                     uint tid [[thread_index_in_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]], \
                     uint lane [[thread_index_in_simdgroup]]) { \
        alignas(16) threadgroup half a_tg[8u * 136u]; \
        alignas(16) threadgroup half b_tg[16u * 136u]; \
        df_q_mma_m8n16_impl<IS_Q8>(src, q_buf, s_buf, dst, p, a_tg, b_tg, group, tid, simd, lane); \
    }
DF_Q_MMA_M8N16(df_q4_mma_m8n16, false)
DF_Q_MMA_M8N16(df_q8_mma_m8n16, true)
#undef DF_Q_MMA_M8N16

template <bool IsQ8>
inline void df_q_mma_m8n32_impl(device const float *src, device const uchar *q_buf, device const uchar *s_buf,
                                device float *dst, constant MK &p,
                                threadgroup half *a_tg, threadgroup half *b_tg,
                                uint group, uint tid, uint simd, uint lane) {
    constexpr uint K = 128u, L = 136u;
    const uint c0 = group * 32u;
    if (c0 >= p.m) return;

    const uint rows = min(p.rows, 8u);
    const uint k_blocks = p.n / K;
    const uint ar = tid / 16u, ac = (tid % 16u) * 8u;
    const uint wc = tid / 4u, wg = tid % 4u;
    const bool a_ok = ar < rows;
    const device float4 *xp = reinterpret_cast<const device float4 *>(src + p.x + ulong(p.row0 + (a_ok ? ar : 0u)) * p.xs);
    device const uchar *qb = q_buf + p.w;
    device const uchar *sb = s_buf + p.s;
    const ulong groups_per_row = p.n / 32u;
    const ulong w_row_base = ulong(c0 + wc) * groups_per_row + wg;

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint kb = 0u; kb < k_blocks; ++kb) {
        const uint k = kb * K;
        threadgroup half4 *ad = reinterpret_cast<threadgroup half4 *>(a_tg + ar * L + ac);
        ad[0] = half4(a_ok ? xp[(k + ac) / 4u] : float4(0.0f));
        ad[1] = half4(a_ok ? xp[(k + ac) / 4u + 1u] : float4(0.0f));
        df_dequant_group32<IsQ8>(qb, sb, w_row_base + ulong(kb) * 4ul, b_tg + wc * L + wg * 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kf = 0u; kf < K; kf += 8u) {
            simdgroup_half8x8 af, bf;
            simdgroup_load(af, a_tg + kf, L);
            simdgroup_load(bf, b_tg + simd * 8u * L + kf, L, ulong2(0), true);
            simdgroup_multiply_accumulate(acc, af, bf, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint fr = ((lane / 4u) & 4u) + (lane / 2u) % 4u;
    const uint fc = (((lane / 4u) & 2u) + lane % 2u) * 2u;
    if (fr < rows) {
        const uint col = c0 + simd * 8u + fc;
        const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;
        device float *out = dst + p.y + ulong(p.row0 + fr) * p.ys + col;
        if (col < p.m) {
            const float v0 = acc.thread_elements()[0];
            out[0] = round_out ? mk_bf16(v0) : v0;
        }
        if (col + 1u < p.m) {
            const float v1 = acc.thread_elements()[1];
            out[1] = round_out ? mk_bf16(v1) : v1;
        }
    }
}

#define DF_Q_MMA_M8N32(NAME, IS_Q8) \
    kernel void NAME(device const float *src [[buffer(0)]], device const uchar *q_buf [[buffer(1)]], \
                     device const uchar *s_buf [[buffer(2)]], device float *dst [[buffer(3)]], \
                     constant MK &p [[buffer(8)]], uint group [[threadgroup_position_in_grid]], \
                     uint tid [[thread_index_in_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]], \
                     uint lane [[thread_index_in_simdgroup]]) { \
        alignas(16) threadgroup half a_tg[8u * 136u]; \
        alignas(16) threadgroup half b_tg[32u * 136u]; \
        df_q_mma_m8n32_impl<IS_Q8>(src, q_buf, s_buf, dst, p, a_tg, b_tg, group, tid, simd, lane); \
    }
DF_Q_MMA_M8N32(df_q4_mma_m8n32, false)
DF_Q_MMA_M8N32(df_q8_mma_m8n32, true)
#undef DF_Q_MMA_M8N32

template <bool IsQ8>
inline void df_multi_q_mma_m8n16_impl(device const float *src, device const uchar *q_buf, device const uchar *s_buf,
                                      device float *dst, constant MKX &x,
                                      threadgroup half *a_tg, threadgroup half *b_tg,
                                      uint group, uint tid, uint simd, uint lane) {
    constant MK &p = x.p;
    uint which = 0u;
    uint local_tile = group;
    for (; which < x.count; ++which) {
        const uint n_tiles = (x.mat[which].m + 15u) / 16u;
        if (local_tile < n_tiles) break;
        local_tile -= n_tiles;
    }
    if (which >= x.count) return;

    constexpr uint K = 128u, L = 136u;
    const uint c0 = local_tile * 16u;
    const uint m_mat = x.mat[which].m;
    const uint rows = min(p.rows, 8u);
    const uint k_blocks = p.n / K;
    const uint ar = tid / 8u, ac = (tid % 8u) * 16u;
    const uint wc = tid / 4u, wg = tid % 4u;
    const bool a_ok = ar < rows;
    const device float4 *xp = reinterpret_cast<const device float4 *>(src + p.x + ulong(p.row0 + (a_ok ? ar : 0u)) * p.xs);
    device const uchar *qb = q_buf + x.mat[which].w;
    device const uchar *sb = s_buf + x.mat[which].s;
    const ulong groups_per_row = p.n / 32u;
    const ulong w_row_base = ulong(c0 + wc) * groups_per_row + wg;

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint kb = 0u; kb < k_blocks; ++kb) {
        const uint k = kb * K;
        threadgroup half4 *ad = reinterpret_cast<threadgroup half4 *>(a_tg + ar * L + ac);
        #pragma unroll
        for (uint u = 0u; u < 4u; ++u) {
            ad[u] = half4(a_ok ? xp[(k + ac) / 4u + u] : float4(0.0f));
        }
        df_dequant_group32<IsQ8>(qb, sb, w_row_base + ulong(kb) * 4ul, b_tg + wc * L + wg * 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kf = 0u; kf < K; kf += 8u) {
            simdgroup_half8x8 af, bf;
            simdgroup_load(af, a_tg + kf, L);
            simdgroup_load(bf, b_tg + simd * 8u * L + kf, L, ulong2(0), true);
            simdgroup_multiply_accumulate(acc, af, bf, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint fr = ((lane / 4u) & 4u) + (lane / 2u) % 4u;
    const uint fc = (((lane / 4u) & 2u) + lane % 2u) * 2u;
    if (fr < rows) {
        const uint col = c0 + simd * 8u + fc;
        const bool round_out = ((p.flags & MK_ROUND_OUT) != 0u) || (((x.kind >> which) & 1u) != 0u);
        device float *out = dst + x.mat[which].y + ulong(p.row0 + fr) * x.mat[which].ys + col;
        if (col < m_mat) {
            const float v0 = acc.thread_elements()[0];
            out[0] = round_out ? mk_bf16(v0) : v0;
        }
        if (col + 1u < m_mat) {
            const float v1 = acc.thread_elements()[1];
            out[1] = round_out ? mk_bf16(v1) : v1;
        }
    }
}

#define DF_MULTI_Q_MMA_M8N16(NAME, IS_Q8) \
    kernel void NAME(device const float *src [[buffer(0)]], device const uchar *q_buf [[buffer(1)]], \
                     device const uchar *s_buf [[buffer(2)]], device float *dst [[buffer(3)]], \
                     constant MKX &x [[buffer(8)]], uint group [[threadgroup_position_in_grid]], \
                     uint tid [[thread_index_in_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]], \
                     uint lane [[thread_index_in_simdgroup]]) { \
        alignas(16) threadgroup half a_tg[8u * 136u]; \
        alignas(16) threadgroup half b_tg[16u * 136u]; \
        df_multi_q_mma_m8n16_impl<IS_Q8>(src, q_buf, s_buf, dst, x, a_tg, b_tg, group, tid, simd, lane); \
    }
DF_MULTI_Q_MMA_M8N16(df_multi_q4_mma_m8n16, false)
DF_MULTI_Q_MMA_M8N16(df_multi_q8_mma_m8n16, true)
#undef DF_MULTI_Q_MMA_M8N16

template <bool IsQ8>
inline void df_q_gate_up_swiglu_mma_impl(device const float *src, device const uchar *q_buf, device const uchar *s_buf,
                                         device float *dst, constant MKX &x,
                                         threadgroup half *a_tg, threadgroup half *b_tg,
                                         uint group, uint tid, uint simd, uint lane) {
    constant MK &p = x.p;
    const uint m = x.mat[0].m;
    const uint c0 = group * 16u;
    if (c0 >= m) return;

    constexpr uint K = 128u, L = 136u;
    const uint rows = min(p.rows, 8u);
    const uint k_blocks = p.n / K;
    const uint ar = tid / 8u, ac = (tid % 8u) * 16u;
    const uint wc = tid / 4u, wg = tid % 4u;
    const bool a_ok = ar < rows;
    const device float4 *xp = reinterpret_cast<const device float4 *>(src + p.x + ulong(p.row0 + (a_ok ? ar : 0u)) * p.xs);
    device const uchar *qg = q_buf + x.mat[0].w, *sg = s_buf + x.mat[0].s;
    device const uchar *qu = q_buf + x.mat[1].w, *su = s_buf + x.mat[1].s;
    const ulong groups_per_row = p.n / 32u;
    const ulong w_row_base = ulong(c0 + wc) * groups_per_row + wg;

    simdgroup_float8x8 acc_g = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc_u = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint kb = 0u; kb < k_blocks; ++kb) {
        const uint k = kb * K;
        threadgroup half4 *ad = reinterpret_cast<threadgroup half4 *>(a_tg + ar * L + ac);
        #pragma unroll
        for (uint u = 0u; u < 4u; ++u) {
            ad[u] = half4(a_ok ? xp[(k + ac) / 4u + u] : float4(0.0f));
        }
        const ulong g_idx = w_row_base + ulong(kb) * 4ul;
        df_dequant_group32<IsQ8>(qg, sg, g_idx, b_tg + wc * L + wg * 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kf = 0u; kf < K; kf += 8u) {
            simdgroup_half8x8 af, bg;
            simdgroup_load(af, a_tg + kf, L);
            simdgroup_load(bg, b_tg + simd * 8u * L + kf, L, ulong2(0), true);
            simdgroup_multiply_accumulate(acc_g, af, bg, acc_g);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        df_dequant_group32<IsQ8>(qu, su, g_idx, b_tg + wc * L + wg * 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kf = 0u; kf < K; kf += 8u) {
            simdgroup_half8x8 af, bu;
            simdgroup_load(af, a_tg + kf, L);
            simdgroup_load(bu, b_tg + simd * 8u * L + kf, L, ulong2(0), true);
            simdgroup_multiply_accumulate(acc_u, af, bu, acc_u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint fr = ((lane / 4u) & 4u) + (lane / 2u) % 4u;
    const uint fc = (((lane / 4u) & 2u) + lane % 2u) * 2u;
    if (fr < rows) {
        const uint col = c0 + simd * 8u + fc;
        const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;
        device float *out = dst + x.mat[0].y + ulong(p.row0 + fr) * x.mat[0].ys + col;
        if (col < m) {
            const float g0 = acc_g.thread_elements()[0];
            const float u0 = acc_u.thread_elements()[0];
            const float res0 = (g0 * mk_sigmoid(g0)) * u0;
            out[0] = round_out ? mk_bf16(res0) : res0;
        }
        if (col + 1u < m) {
            const float g1 = acc_g.thread_elements()[1];
            const float u1 = acc_u.thread_elements()[1];
            const float res1 = (g1 * mk_sigmoid(g1)) * u1;
            out[1] = round_out ? mk_bf16(res1) : res1;
        }
    }
}

#define DF_Q_GATE_UP_SWIGLU(NAME, IS_Q8) \
    kernel void NAME(device const float *src [[buffer(0)]], device const uchar *q_buf [[buffer(1)]], \
                     device const uchar *s_buf [[buffer(2)]], device float *dst [[buffer(3)]], \
                     constant MKX &x [[buffer(8)]], uint group [[threadgroup_position_in_grid]], \
                     uint tid [[thread_index_in_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]], \
                     uint lane [[thread_index_in_simdgroup]]) { \
        alignas(16) threadgroup half a_tg[8u * 136u]; \
        alignas(16) threadgroup half b_tg[16u * 136u]; \
        df_q_gate_up_swiglu_mma_impl<IS_Q8>(src, q_buf, s_buf, dst, x, a_tg, b_tg, group, tid, simd, lane); \
    }
DF_Q_GATE_UP_SWIGLU(df_q4_gate_up_swiglu_mma, false)
DF_Q_GATE_UP_SWIGLU(df_q8_gate_up_swiglu_mma, true)
#undef DF_Q_GATE_UP_SWIGLU

inline void df_unpack_u32_to_bf4(threadgroup bfloat4 *wd, uint w, float sc, float bi) {
    wd[0] = bfloat4(float4(float(w & 0xfu), float((w >> 4) & 0xfu), float((w >> 8) & 0xfu), float((w >> 12) & 0xfu)) * sc + bi);
    wd[1] = bfloat4(float4(float((w >> 16) & 0xfu), float((w >> 20) & 0xfu), float((w >> 24) & 0xfu), float((w >> 28) & 0xfu)) * sc + bi);
}

// 4-SIMD BN=64 (16 cols/SIMD) Q4 g64 -> BF16 TG-staged hardware MMA for draft linear / lm_head (rows=1..8, n%64==0).
// Grid: ((p.m + 63) / 64) * 128, group 128. Buffers: 0=src, 1=wb, 2=sb, 3=bb, 4=dst.
kernel void df_mlx_q4_g64_bf16_mma_bn64(device const float *src [[buffer(0)]], device const uchar *wb [[buffer(1)]],
                                        device const uchar *sb [[buffer(2)]], device const uchar *bb [[buffer(3)]],
                                        device float *dst [[buffer(4)]], constant MK &p [[buffer(8)]],
                                        uint tgid [[threadgroup_position_in_grid]],
                                        uint simd [[simdgroup_index_in_threadgroup]],
                                        uint lane [[thread_index_in_simdgroup]]) {
    const uint tile_col0 = tgid * 64u;
    if (tile_col0 >= p.m) return;
    const uint col0 = tile_col0 + simd * 16u;
    const uint rows = min(p.rows, 8u);
    const uint tid = simd * 32u + lane;
    const uint ar = tid >> 4u;
    const uint ac4 = tid & 15u;
    const uint c_load = lane >> 1u;
    const uint half_k = lane & 1u;
    const uint col_l = col0 + c_load;
    const ulong row_bytes = ulong(p.n >> 1u);
    const ulong row_groups = ulong(p.n >> 6u);

    alignas(16) threadgroup bfloat As[8u * 72u];
    alignas(16) threadgroup bfloat Ws[4u][16u * 72u];
    threadgroup bfloat *my_Ws = Ws[simd];

    simdgroup_float8x8 C0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0u; k0 < p.n; k0 += 64u) {
        const float4 v = (ar < rows) ? *reinterpret_cast<const device float4 *>(src + p.x + ulong(p.row0 + ar) * p.xs + k0 + ac4 * 4u) : float4(0.0f);
        *reinterpret_cast<threadgroup bfloat4 *>(As + ar * 72u + ac4 * 4u) = bfloat4(v);

        threadgroup bfloat4 *wd = reinterpret_cast<threadgroup bfloat4 *>(my_Ws + c_load * 72u + half_k * 32u);
        if (col_l < p.m) {
            const uint4 cw = mk_load_u4_any(wb, p.w + ulong(col_l) * row_bytes + ulong(k0 >> 1u) + ulong(half_k) * 16ul);
            const ulong gr = ulong(col_l) * row_groups + ulong(k0 >> 6u);
            const float sc = mk_load_sb_any(sb, p.s, p.sdtype, gr);
            const float bi = mk_load_sb_any(bb, p.b, p.bdtype, gr);
            df_unpack_u32_to_bf4(wd + 0u, cw.x, sc, bi);
            df_unpack_u32_to_bf4(wd + 2u, cw.y, sc, bi);
            df_unpack_u32_to_bf4(wd + 4u, cw.z, sc, bi);
            df_unpack_u32_to_bf4(wd + 6u, cw.w, sc, bi);
        } else {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) wd[j] = bfloat4(bfloat(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kf = 0u; kf < 64u; kf += 8u) {
            simdgroup_bfloat8x8 af, b0, b1;
            simdgroup_load(af, As + kf, 72u);
            simdgroup_load(b0, my_Ws + kf, 72u, ulong2(0), true);
            simdgroup_load(b1, my_Ws + 8u * 72u + kf, 72u, ulong2(0), true);
            simdgroup_multiply_accumulate(C0, af, b0, C0);
            simdgroup_multiply_accumulate(C1, af, b1, C1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (col0 < p.m) {
        mk_q4_mma_store_tile8(dst + p.y, p.ys, p.row0, rows, p.m, col0, p.flags, lane, C0);
    }
    if (col0 + 8u < p.m) {
        mk_q4_mma_store_tile8(dst + p.y, p.ys, p.row0, rows, p.m, col0 + 8u, p.flags, lane, C1);
    }
}

// 4-SIMD double-buffered 1-barrier half8x8->float8x8 MMA for draft Q4 g64 linear / lm_head (BN=64, BK=64, rows=1..8).
// Grid: ((p.m + 63) / 64) * 128, group 128. Buffers: 0=src, 1=wb, 2=sb, 3=bb, 4=dst.
kernel void df_mlx_q4_g64_half_mma_bn64(device const float *src [[buffer(0)]], device const uchar *wb [[buffer(1)]],
                                        device const uchar *sb [[buffer(2)]], device const uchar *bb [[buffer(3)]],
                                        device float *dst [[buffer(4)]], constant MK &p [[buffer(8)]],
                                        uint tgid [[threadgroup_position_in_grid]],
                                        uint simd [[simdgroup_index_in_threadgroup]],
                                        uint lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup half As[2u * 8u * 72u];
    alignas(16) threadgroup half Ws[4u][16u * 72u];
    const uint tile_col0 = tgid * 64u;
    if (tile_col0 >= p.m) return;
    const uint col0 = tile_col0 + simd * 16u;
    const uint rows = min(p.rows, 8u);
    const uint tid = simd * 32u + lane;
    const uint ar = tid >> 4u;
    const uint ac4 = tid & 15u;
    const uint c_load = lane >> 1u;
    const uint half_k = lane & 1u;
    const uint col_l = col0 + c_load;
    const bool round_in = (p.flags & MK_ROUND_BF16) != 0u;
    const ulong row_bytes = ulong(p.n >> 1u);
    const ulong row_groups = ulong(p.n >> 6u);
    const device ulong *wp = reinterpret_cast<const device ulong *>(wb);
    const uint w_rem = uint(p.w & 7ul);
    const uint w_sh = w_rem << 3u;
    const uint w_rsh = 64u - w_sh;
    threadgroup half *my_Ws = Ws[simd];

    simdgroup_float8x8 C0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint buf = 0u;
    for (uint k0 = 0u; k0 < p.n; k0 += 64u) {
        threadgroup half *As_cur = As + buf * (8u * 72u);
        half4 hv = half4(0.0f);
        if (ar < rows) {
            float4 v = *reinterpret_cast<const device float4 *>(src + p.x + ulong(p.row0 + ar) * p.xs + k0 + ac4 * 4u);
            if (round_in) v = float4(mk_bf16(v.x), mk_bf16(v.y), mk_bf16(v.z), mk_bf16(v.w));
            hv = half4(v);
        }
        *reinterpret_cast<threadgroup half4 *>(As_cur + ar * 72u + ac4 * 4u) = hv;

        threadgroup half4 *wd = reinterpret_cast<threadgroup half4 *>(my_Ws + c_load * 72u + half_k * 32u);
        const bool active_col = col_l < p.m;
        const ulong gr = ulong(min(col_l, p.m - 1u)) * row_groups + ulong(k0 >> 6u);
        const float my_sb = active_col
            ? ((half_k == 0u) ? mk_load_sb_any(sb, p.s, p.sdtype, gr) : mk_load_sb_any(bb, p.b, p.bdtype, gr))
            : 0.0f;
        const float other_sb = simd_shuffle_xor(my_sb, 1u);
        if (active_col) {
            const uint4 cw = mk_load_u4_hoist(
                wp, p.w + ulong(col_l) * row_bytes + ulong(k0 >> 1u) + ulong(half_k) * 16ul,
                w_rem, w_sh, w_rsh);
            const half sc = half((half_k == 0u) ? my_sb : other_sb);
            const half bi = half((half_k == 0u) ? other_sb : my_sb);
            mk_unpack_u32_h4(wd + 0u, cw.x, sc, bi);
            mk_unpack_u32_h4(wd + 2u, cw.y, sc, bi);
            mk_unpack_u32_h4(wd + 4u, cw.z, sc, bi);
            mk_unpack_u32_h4(wd + 6u, cw.w, sc, bi);
        } else {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) wd[j] = half4(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kf = 0u; kf < 64u; kf += 8u) {
            simdgroup_half8x8 af, b0, b1;
            simdgroup_load(af, As_cur + kf, 72u);
            simdgroup_load(b0, my_Ws + kf, 72u, ulong2(0), true);
            simdgroup_load(b1, my_Ws + 8u * 72u + kf, 72u, ulong2(0), true);
            simdgroup_multiply_accumulate(C0, af, b0, C0);
            simdgroup_multiply_accumulate(C1, af, b1, C1);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        buf ^= 1u;
    }

    if (col0 < p.m) {
        mk_q4_mma_store_tile8(dst + p.y, p.ys, p.row0, rows, p.m, col0, p.flags, lane, C0);
    }
    if (col0 + 8u < p.m) {
        mk_q4_mma_store_tile8(dst + p.y, p.ys, p.row0, rows, p.m, col0 + 8u, p.flags, lane, C1);
    }
}

// Fast branchless 2-lane uint4 shuffle load (h_id = lane & 1u, reads 32 contiguous bytes across the pair).
inline uint4 df_load_u4_2lane_shuf(device const uchar *base, ulong row_byte_off, uint h_id) {
    const uint rem = uint(row_byte_off & 15ul);
    const device uint4 *p0 = reinterpret_cast<const device uint4 *>(base + (row_byte_off & ~15ul));
    const uint4 v0 = p0[h_id];
    if (rem == 0u) return v0;
    uint4 v1 = uint4(simd_shuffle_down(v0.x, 1u), simd_shuffle_down(v0.y, 1u),
                     simd_shuffle_down(v0.z, 1u), simd_shuffle_down(v0.w, 1u));
    if (h_id == 1u) v1 = p0[2];
    const uint ws = rem >> 2u;
    const uint4 a = (ws & 2u) ? uint4(v0.z, v0.w, v1.x, v1.y) : v0;
    const uint2 b = (ws & 2u) ? uint2(v1.z, v1.w) : uint2(v1.x, v1.y);
    const uint4 r = (ws & 1u) ? uint4(a.y, a.z, a.w, b.x) : a;
    const uint r4 = (ws & 1u) ? b.y : b.x;
    const uint brem = rem & 3u;
    if (brem == 0u) return r;
    const uint sh = brem * 8u, rsh = 32u - sh;
    return uint4((r.x >> sh) | (r.y << rsh), (r.y >> sh) | (r.z << rsh),
                 (r.z >> sh) | (r.w << rsh), (r.w >> sh) | (r4 << rsh));
}

// 1-SIMD BN=16 BK=32 half8x8->float8x8 MMA for draft Q4 g64 linear / lm_head (rows=1..8, n%64==0).
// Grid: ((p.m + 15) / 16) * 32, group 32. Buffers: 0=src, 1=wb, 2=sb, 3=bb, 4=dst.
kernel void df_mlx_q4_g64_half_mma_1s_bn16_bk32(
    device const float *src [[buffer(0)]], device const uchar *wb [[buffer(1)]],
    device const uchar *sb [[buffer(2)]], device const uchar *bb [[buffer(3)]],
    device float *dst [[buffer(4)]], constant MK &p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup half Xs[8u * 36u];
    alignas(16) threadgroup half Ws[16u * 36u];
    const uint col0 = tgid * 16u;
    if (col0 >= p.m) return;

    const uint rows = min(p.rows, 8u);
    const uint c_load = lane >> 1u;
    const uint half_k = lane & 1u;
    const uint col_l = col0 + c_load;
    const bool active_col = col_l < p.m;
    const uint ar0 = lane >> 3u;
    const uint ar1 = ar0 + 4u;
    const uint ac4 = lane & 7u;
    const bool round_in = (p.flags & MK_ROUND_BF16) != 0u;
    const ulong row_bytes = ulong(p.n >> 1u);
    const ulong row_groups = ulong(p.n >> 6u);
    const ulong col_grp = ulong(min(col_l, p.m - 1u)) * row_groups;
    const ulong col_w_base = p.w + ulong(min(col_l, p.m - 1u)) * row_bytes;

    simdgroup_float8x8 C0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0u; k0 < p.n; k0 += 64u) {
        const ulong gr = col_grp + ulong(k0 >> 6u);
        const float my_sb = active_col
            ? ((half_k == 0u) ? mk_load_sb_any(sb, p.s, p.sdtype, gr) : mk_load_sb_any(bb, p.b, p.bdtype, gr))
            : 0.0f;
        const float other_sb = simd_shuffle_xor(my_sb, 1u);
        const half sc = half((half_k == 0u) ? my_sb : other_sb);
        const half bi = half((half_k == 0u) ? other_sb : my_sb);

        const uint4 cw = active_col ? df_load_u4_2lane_shuf(wb, col_w_base + ulong(k0 >> 1u), half_k) : uint4(0u);
        const uint ox = simd_shuffle_xor(cw.x, 1u);
        const uint oy = simd_shuffle_xor(cw.y, 1u);
        const uint oz = simd_shuffle_xor(cw.z, 1u);
        const uint ow = simd_shuffle_xor(cw.w, 1u);

        threadgroup half4 *wd = reinterpret_cast<threadgroup half4 *>(Ws + c_load * 36u + half_k * 16u);
        #pragma unroll
        for (uint sub = 0u; sub < 2u; ++sub) {
            const uint k_sub = k0 + sub * 32u;
            half4 h0 = half4(0.0h), h1 = half4(0.0h);
            if (ar0 < rows) {
                float4 v0 = *reinterpret_cast<const device float4 *>(src + p.x + ulong(p.row0 + ar0) * p.xs + k_sub + ac4 * 4u);
                if (round_in) v0 = float4(mk_bf16(v0.x), mk_bf16(v0.y), mk_bf16(v0.z), mk_bf16(v0.w));
                h0 = half4(v0);
            }
            if (ar1 < rows) {
                float4 v1 = *reinterpret_cast<const device float4 *>(src + p.x + ulong(p.row0 + ar1) * p.xs + k_sub + ac4 * 4u);
                if (round_in) v1 = float4(mk_bf16(v1.x), mk_bf16(v1.y), mk_bf16(v1.z), mk_bf16(v1.w));
                h1 = half4(v1);
            }
            *reinterpret_cast<threadgroup half4 *>(Xs + ar0 * 36u + ac4 * 4u) = h0;
            *reinterpret_cast<threadgroup half4 *>(Xs + ar1 * 36u + ac4 * 4u) = h1;

            if (active_col) {
                const uint u0 = (sub == 0u) ? ((half_k == 0u) ? cw.x : oz) : ((half_k == 0u) ? ox : cw.z);
                const uint u1 = (sub == 0u) ? ((half_k == 0u) ? cw.y : ow) : ((half_k == 0u) ? oy : cw.w);
                mk_unpack_u32_h4(wd + 0u, u0, sc, bi);
                mk_unpack_u32_h4(wd + 2u, u1, sc, bi);
            } else {
                wd[0] = half4(0.0h);
                wd[1] = half4(0.0h);
                wd[2] = half4(0.0h);
                wd[3] = half4(0.0h);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kf = 0u; kf < 32u; kf += 8u) {
                simdgroup_half8x8 af, b0, b1;
                simdgroup_load(af, Xs + kf, 36u);
                simdgroup_load(b0, Ws + kf, 36u, ulong2(0), true);
                simdgroup_load(b1, Ws + 8u * 36u + kf, 36u, ulong2(0), true);
                simdgroup_multiply_accumulate(C0, af, b0, C0);
                simdgroup_multiply_accumulate(C1, af, b1, C1);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    mk_q4_mma_store_tile8(dst + p.y, p.ys, p.row0, rows, p.m, col0, p.flags, lane, C0);
    if (col0 + 8u < p.m) {
        mk_q4_mma_store_tile8(dst + p.y, p.ys, p.row0, rows, p.m, col0 + 8u, p.flags, lane, C1);
    }
}

// 1-SIMD BN=32 BK=32 non-transposed half8x8->float8x8 MMA for draft Q4 g64 linear / lm_head.
// Requires sdtype==2 && bdtype==2, !round_in, !round_out, n%64==0.
// Grid: ((p.m + 31) / 32) * 32, group 32. Buffers: 0=src, 1=wb, 2=sb, 3=bb, 4=dst.
kernel void df_mlx_q4_g64_half_mma_1s_bn32_bk32_notrans(
    device const float *src [[buffer(0)]], device const uchar *wb [[buffer(1)]],
    device const uchar *sb [[buffer(2)]], device const uchar *bb [[buffer(3)]],
    device float *dst [[buffer(4)]], constant MK &p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup half Ws[32u * 36u];
    alignas(16) threadgroup half As[8u * 36u];
    const uint col0 = tgid * 32u;
    if (col0 >= p.m) return;

    const uint rows = min(p.rows, 8u);
    const uint row = min(col0 + lane, p.m - 1u);
    const ulong ng = ulong(p.n >> 6u);
    const ulong w_row = p.w + ulong(row) * ulong(p.n >> 1u);
    const uint rem = uint(w_row & 15ul), ws = rem >> 2u, sh = (rem & 3u) * 8u, rsh = 32u - sh;
    const device uchar *wb_al = wb + (w_row & ~15ul);
    const ulong gr_row = ulong(row) * ng;
    threadgroup half4 *dst4 = reinterpret_cast<threadgroup half4 *>(Ws + lane * 36u);
    const uint ar = lane >> 2u, aq = lane & 3u;
    const bool ar_ok = ar < rows;
    const device float *xa_row = src + p.x + ulong(p.row0 + (ar_ok ? ar : 0u)) * p.xs;

    simdgroup_float8x8 C0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k = 0u; k < p.n; k += 64u) {
        const ulong gr = gr_row + ulong(k >> 6u);
        const half sc = half(mk_load_bf16_u(sb, p.s + gr * 2ul));
        const half bi = half(mk_load_bf16_u(bb, p.b + gr * 2ul));
        uint4 wa, wd;
        mk_load_u4x2_al16(wb_al, ulong(k >> 1u), rem, ws, sh, rsh, wa, wd);
        #pragma unroll
        for (uint sub = 0u; sub < 2u; ++sub) {
            const uint4 wv = (sub == 0u) ? wa : wd;
            mk_unpack_u32_h4(dst4 + 0u, wv.x, sc, bi);
            mk_unpack_u32_h4(dst4 + 2u, wv.y, sc, bi);
            mk_unpack_u32_h4(dst4 + 4u, wv.z, sc, bi);
            mk_unpack_u32_h4(dst4 + 6u, wv.w, sc, bi);
            const uint k_sub = k + sub * 32u;
            const device float4 *xp = reinterpret_cast<const device float4 *>(xa_row + k_sub + aq * 8u);
            threadgroup half4 *ap = reinterpret_cast<threadgroup half4 *>(As + ar * 36u + aq * 8u);
            ap[0] = ar_ok ? half4(xp[0]) : half4(0.0h);
            ap[1] = ar_ok ? half4(xp[1]) : half4(0.0h);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint k8 = 0u; k8 < 32u; k8 += 8u) {
                simdgroup_half8x8 ah, B0, B1, B2, B3;
                simdgroup_load(ah, As + k8, 36u, ulong2(0), false);
                simdgroup_load(B0, Ws +  0u * 36u + k8, 36u, ulong2(0), true);
                simdgroup_load(B1, Ws +  8u * 36u + k8, 36u, ulong2(0), true);
                simdgroup_load(B2, Ws + 16u * 36u + k8, 36u, ulong2(0), true);
                simdgroup_load(B3, Ws + 24u * 36u + k8, 36u, ulong2(0), true);
                simdgroup_multiply_accumulate(C0, ah, B0, C0);
                simdgroup_multiply_accumulate(C1, ah, B1, C1);
                simdgroup_multiply_accumulate(C2, ah, B2, C2);
                simdgroup_multiply_accumulate(C3, ah, B3, C3);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup float *outf = reinterpret_cast<threadgroup float *>(Ws);
    simdgroup_store(C0, outf + 0u,  32u);
    simdgroup_store(C1, outf + 8u,  32u);
    simdgroup_store(C2, outf + 16u, 32u);
    simdgroup_store(C3, outf + 24u, 32u);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = lane; i < 256u; i += 32u) {
        const uint rm = i >> 5u, rr = i & 31u;
        if (rm < rows && col0 + rr < p.m) {
            dst[p.y + ulong(p.row0 + rm) * p.ys + col0 + rr] = outf[i];
        }
    }
}

// 4-SIMD BN=64 BK=64 shared-As half8x8->float8x8 MMA for draft Q4 g64 lm_head / linears (rows=1..8, n%64==0).
// Requires sdtype==2 && bdtype==2, !round_in, !round_out.
// Grid: ((p.m + 63) / 64) * 128, group 128. Buffers: 0=src, 1=wb, 2=sb, 3=bb, 4=dst.
kernel void df_mlx_q4_g64_half_mma_4s_bn64_bk64_fast(
    device const float *src [[buffer(0)]], device const uchar *wb [[buffer(1)]],
    device const uchar *sb [[buffer(2)]], device const uchar *bb [[buffer(3)]],
    device float *dst [[buffer(4)]], constant MK &p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup half As[8u * 72u];
    alignas(16) threadgroup half Ws[4u * 16u * 72u];
    const uint tile_col0 = tgid * 64u;
    if (tile_col0 >= p.m) return;

    const uint col0 = tile_col0 + simd * 16u;
    const uint rows = min(p.rows, 8u);
    const uint tid = simd * 32u + lane;
    const uint ar = tid >> 4u, ac4 = tid & 15u;
    const bool ar_ok = ar < rows;
    const device float4 *xp_row = reinterpret_cast<const device float4 *>(src + p.x + ulong(p.row0 + (ar_ok ? ar : 0u)) * p.xs);

    const uint r_id = lane >> 1u, h_id = lane & 1u, base_l = lane & ~1u;
    const uint col_l = min(col0 + r_id, p.m - 1u);
    const ulong w_row = p.w + ulong(col_l) * ulong(p.n >> 1u);
    const uint rem = uint(w_row & 15ul), ws = rem >> 2u, sh = (rem & 3u) * 8u, rsh = 32u - sh;
    const device uchar *wb_al = wb + (w_row & ~15ul);
    const ulong gr_row = ulong(col_l) * ulong(p.n >> 6u);
    threadgroup half *my_Ws = Ws + simd * (16u * 72u);
    threadgroup half4 *dst4 = reinterpret_cast<threadgroup half4 *>(my_Ws + r_id * 72u + h_id * 32u);

    simdgroup_float8x8 C0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k = 0u; k < p.n; k += 64u) {
        *reinterpret_cast<threadgroup half4 *>(As + ar * 72u + ac4 * 4u) = ar_ok ? half4(xp_row[(k >> 2u) + ac4]) : half4(0.0h);
        const ulong gr = gr_row + ulong(k >> 6u);
        const float my_sb = mk_load_bf16_u((h_id == 0u) ? sb : bb, ((h_id == 0u) ? p.s : p.b) + gr * 2ul);
        const half sc = half(simd_shuffle(my_sb, base_l));
        const half bi = half(simd_shuffle(my_sb, base_l + 1u));
        const uint4 w16 = mk_load_u4_2lane_hoist(wb_al, ulong(k >> 1u), h_id, rem, ws, sh, rsh);
        mk_unpack_u32_h4(dst4 + 0u, w16.x, sc, bi);
        mk_unpack_u32_h4(dst4 + 2u, w16.y, sc, bi);
        mk_unpack_u32_h4(dst4 + 4u, w16.z, sc, bi);
        mk_unpack_u32_h4(dst4 + 6u, w16.w, sc, bi);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint k8 = 0u; k8 < 64u; k8 += 8u) {
            simdgroup_half8x8 ah, B0, B1;
            simdgroup_load(ah, As + k8, 72u, ulong2(0), false);
            simdgroup_load(B0, my_Ws + 0u * 72u + k8, 72u, ulong2(0), true);
            simdgroup_load(B1, my_Ws + 8u * 72u + k8, 72u, ulong2(0), true);
            simdgroup_multiply_accumulate(C0, ah, B0, C0);
            simdgroup_multiply_accumulate(C1, ah, B1, C1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *outf = reinterpret_cast<threadgroup float *>(my_Ws);
    simdgroup_store(C0, outf + 0u, 16u);
    simdgroup_store(C1, outf + 8u, 16u);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = lane; i < 128u; i += 32u) {
        const uint rm = i >> 4u, rr = i & 15u;
        if (rm < rows && col0 + rr < p.m) {
            dst[p.y + ulong(p.row0 + rm) * p.ys + col0 + rr] = outf[i];
        }
    }
}

// 4-SIMD BN=64 K_TILE=128 double-buffered register-direct C^T = W * X^T half8x8->float8x8 MMA.
// Requires sdtype==2 && bdtype==2, !round_in, !round_out, p.n % 128 == 0.
// Grid: ((p.m + 63) / 64) * 128, group 128. Buffers: 0=src, 1=wb, 2=sb, 3=bb, 4=dst.
template <bool AL16>
inline void df_mlx_q4_g64_regmma_half_4s_nt2_k128_db_impl(
    device const float *src, device const uchar *wb,
    device const uchar *sb, device const uchar *bb,
    device float *dst, constant MK &p,
    uint tgid, uint simd, uint lane,
    threadgroup half *As) {
    const uint tile_col0 = (tgid * 4u + simd) * 16u;
    const uint rows = min(p.rows, 8u);
    const uint tid = simd * 32u + lane;
    const uint fr = ((lane >> 2u) & 4u) + ((lane >> 1u) & 3u);
    const uint fc = (((lane >> 2u) & 2u) | (lane & 1u)) * 2u;
    const uint c = fc >> 1u;
    const ulong rb = ulong(p.n >> 1u), ng = ulong(p.n >> 6u);
    const device float *x_base = src + p.x + ulong(p.row0) * p.xs;

    const device uchar *wa[2];
    ulong gr_row[2];
    uint rem_c[2], ws_c[2], sh_c[2], rsh_c[2];
    #pragma unroll
    for (uint nt = 0u; nt < 2u; ++nt) {
        const uint col = min(tile_col0 + nt * 8u + fr, p.m - 1u);
        const ulong wr = p.w + ulong(col) * rb;
        if (!AL16) {
            rem_c[nt] = uint(wr & 15ul);
            ws_c[nt] = rem_c[nt] >> 2u;
            sh_c[nt] = (rem_c[nt] & 3u) * 8u;
            rsh_c[nt] = 32u - sh_c[nt];
            wa[nt] = wb + (wr & ~15ul);
        } else {
            rem_c[nt] = 0u; ws_c[nt] = 0u; sh_c[nt] = 0u; rsh_c[nt] = 32u;
            wa[nt] = wb + wr;
        }
        gr_row[nt] = ulong(col) * ng;
    }

    simdgroup_float8x8 C[2];
    C[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    C[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint buf = 0u;
    for (uint k0 = 0u; k0 < p.n; k0 += 128u) {
        threadgroup half *cur_As = As + buf * 1024u;
        mk_fill_as_k128<half>(x_base, p.xs, rows, k0, tid, 128u, cur_As);
        const ulong g_off = ulong((k0 >> 6u) + (c >> 1u));
        const ulong kb = ulong((k0 >> 1u) + c * 16u);
        uint4 wv[2];
        half sc[2], bi[2];
        #pragma unroll
        for (uint nt = 0u; nt < 2u; ++nt) {
            wv[nt] = AL16
                ? *reinterpret_cast<const device uint4 *>(wa[nt] + kb)
                : mk_load_u4_1lane(wa[nt], kb, rem_c[nt], ws_c[nt], sh_c[nt], rsh_c[nt]);
            sc[nt] = half(AL16 ? mk_load_bf16_al2(sb, p.s + (gr_row[nt] + g_off) * 2ul) : mk_load_bf16_u(sb, p.s + (gr_row[nt] + g_off) * 2ul));
            bi[nt] = half(AL16 ? mk_load_bf16_al2(bb, p.b + (gr_row[nt] + g_off) * 2ul) : mk_load_bf16_u(bb, p.b + (gr_row[nt] + g_off) * 2ul));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint j = 0u; j < 16u; ++j) {
            simdgroup_half8x8 Xm;
            simdgroup_load(Xm, cur_As + j * 64u, 8u, ulong2(0), false);
            const uint shf = (j & 3u) * 8u, widx = j >> 2u;
            #pragma unroll
            for (uint nt = 0u; nt < 2u; ++nt) {
                const uint byte_v = (wv[nt][widx] >> shf) & 0xffu;
                simdgroup_half8x8 Wm;
                Wm.thread_elements()[0] = fma(half(byte_v & 0xfu), sc[nt], bi[nt]);
                Wm.thread_elements()[1] = fma(half(byte_v >> 4u), sc[nt], bi[nt]);
                simdgroup_multiply_accumulate(C[nt], Wm, Xm, C[nt]);
            }
        }
        buf ^= 1u;
    }

    if (tile_col0 >= p.m) return;
    #pragma unroll
    for (uint nt = 0u; nt < 2u; ++nt) {
        const uint col = tile_col0 + nt * 8u + fr;
        if (col < p.m) {
            if (fc + 0u < rows) dst[p.y + ulong(p.row0 + fc + 0u) * p.ys + col] = C[nt].thread_elements()[0];
            if (fc + 1u < rows) dst[p.y + ulong(p.row0 + fc + 1u) * p.ys + col] = C[nt].thread_elements()[1];
        }
    }
}

kernel void df_mlx_q4_g64_regmma_half_4s_nt2_k128_db(
    device const float *src [[buffer(0)]], device const uchar *wb [[buffer(1)]],
    device const uchar *sb [[buffer(2)]], device const uchar *bb [[buffer(3)]],
    device float *dst [[buffer(4)]], constant MK &p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup half As[2048u];
    df_mlx_q4_g64_regmma_half_4s_nt2_k128_db_impl<false>(src, wb, sb, bb, dst, p, tgid, simd, lane, As);
}

kernel void df_mlx_q4_g64_regmma_half_4s_nt2_k128_db_al16(
    device const float *src [[buffer(0)]], device const uchar *wb [[buffer(1)]],
    device const uchar *sb [[buffer(2)]], device const uchar *bb [[buffer(3)]],
    device float *dst [[buffer(4)]], constant MK &p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup half As[2048u];
    df_mlx_q4_g64_regmma_half_4s_nt2_k128_db_impl<true>(src, wb, sb, bb, dst, p, tgid, simd, lane, As);
}
