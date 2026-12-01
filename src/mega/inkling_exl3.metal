// EXL3 quantized MoE + Block-FP8 dense/head kernels for nanoattention (Metal 3 SIMD & simdgroup MMA).
//
// Apache-2.0 attribution: the EXL3 `mcg` LCG codebook, circular 16-bit trellis bitstream
// windowing, 16x16 fragment placement, 128-point Sylvester Walsh-Hadamard transform,
// zero-TG register epilogues, and OCP Block-FP8 E4M3FN decoding follow `turboderp-org/exllamav3`
// and `grantoverton/TensorFold-pr` (Apache-2.0).

// Host mirror: Exl3Params in src/mega/gpu.zig (104 bytes).
struct MKExl3 {
    ulong shared_suh_a;
    ulong shared_suh_b;
    uint rows;
    uint row0;
    uint x;
    uint xs;
    uint routes;
    uint rs;
    uint y;
    uint ys;
    uint aux;
    uint aux_s;
    uint aux2;
    uint aux2_s;
    uint k;
    uint n;
    uint experts;
    uint top_k;
    uint flags;
    uint bits;
    uint num_active;
    float gate_cap;
    float up_cap;
    uint pad0;
};

// Host mirror: exl3.ExpertDesc in src/mega/exl3.zig (32 bytes).
struct MKExl3Desc {
    ulong trellis_off;
    ulong suh_off;
    ulong svh_off;
    uint tile_k_stride;
    uint bits_and_cb;
};

constant uint MK_EXL3_ROUND_BF16    = 1u << 0;
constant uint MK_EXL3_X_BY_ROW      = 1u << 1;
constant uint MK_EXL3_FUSE_DOWN_ROT = 1u << 2;
constant uint MK_EXL3_INPUT_BF16    = 1u << 3;
constant uint MK_EXL3_SHARED_A      = 1u << 4;
constant uint MK_EXL3_SHARED_B      = 1u << 5;
constant uint MK_EXL3_DUAL_PROJ     = 1u << 6;

// ============================================================================
// Block-FP8 (E4M3FN) Dense, Embed, Multi-Matrix, Prefill & LoopCD Kernels
// Supports arbitrary 4-byte aligned weights and scales (`offset % 4 == 0`),
// both `row_block == 1` (`1x128`) and `row_block == 128` (`128x128`).
// ============================================================================

constant ushort MK_E4M3_BF16[256] = {
    0x0000u, 0x3b00u, 0x3b80u, 0x3bc0u, 0x3c00u, 0x3c20u, 0x3c40u, 0x3c60u, 0x3c80u, 0x3c90u, 0x3ca0u, 0x3cb0u, 0x3cc0u, 0x3cd0u, 0x3ce0u, 0x3cf0u,
    0x3d00u, 0x3d10u, 0x3d20u, 0x3d30u, 0x3d40u, 0x3d50u, 0x3d60u, 0x3d70u, 0x3d80u, 0x3d90u, 0x3da0u, 0x3db0u, 0x3dc0u, 0x3dd0u, 0x3de0u, 0x3df0u,
    0x3e00u, 0x3e10u, 0x3e20u, 0x3e30u, 0x3e40u, 0x3e50u, 0x3e60u, 0x3e70u, 0x3e80u, 0x3e90u, 0x3ea0u, 0x3eb0u, 0x3ec0u, 0x3ed0u, 0x3ee0u, 0x3ef0u,
    0x3f00u, 0x3f10u, 0x3f20u, 0x3f30u, 0x3f40u, 0x3f50u, 0x3f60u, 0x3f70u, 0x3f80u, 0x3f90u, 0x3fa0u, 0x3fb0u, 0x3fc0u, 0x3fd0u, 0x3fe0u, 0x3ff0u,
    0x4000u, 0x4010u, 0x4020u, 0x4030u, 0x4040u, 0x4050u, 0x4060u, 0x4070u, 0x4080u, 0x4090u, 0x40a0u, 0x40b0u, 0x40c0u, 0x40d0u, 0x40e0u, 0x40f0u,
    0x4100u, 0x4110u, 0x4120u, 0x4130u, 0x4140u, 0x4150u, 0x4160u, 0x4170u, 0x4180u, 0x4190u, 0x41a0u, 0x41b0u, 0x41c0u, 0x41d0u, 0x41e0u, 0x41f0u,
    0x4200u, 0x4210u, 0x4220u, 0x4230u, 0x4240u, 0x4250u, 0x4260u, 0x4270u, 0x4280u, 0x4290u, 0x42a0u, 0x42b0u, 0x42c0u, 0x42d0u, 0x42e0u, 0x42f0u,
    0x4300u, 0x4310u, 0x4320u, 0x4330u, 0x4340u, 0x4350u, 0x4360u, 0x4370u, 0x4380u, 0x4390u, 0x43a0u, 0x43b0u, 0x43c0u, 0x43d0u, 0x43e0u, 0x7fc0u,
    0x8000u, 0xbb00u, 0xbb80u, 0xbbc0u, 0xbc00u, 0xbc20u, 0xbc40u, 0xbc60u, 0xbc80u, 0xbc90u, 0xbca0u, 0xbcb0u, 0xbcc0u, 0xbcd0u, 0xbce0u, 0xbcf0u,
    0xbd00u, 0xbd10u, 0xbd20u, 0xbd30u, 0xbd40u, 0xbd50u, 0xbd60u, 0xbd70u, 0xbd80u, 0xbd90u, 0xbda0u, 0xbdb0u, 0xbdc0u, 0xbdd0u, 0xbde0u, 0xbdf0u,
    0xbe00u, 0xbe10u, 0xbe20u, 0xbe30u, 0xbe40u, 0xbe50u, 0xbe60u, 0xbe70u, 0xbe80u, 0xbe90u, 0xbea0u, 0xbeb0u, 0xbec0u, 0xbed0u, 0xbee0u, 0xbef0u,
    0xbf00u, 0xbf10u, 0xbf20u, 0xbf30u, 0xbf40u, 0xbf50u, 0xbf60u, 0xbf70u, 0xbf80u, 0xbf90u, 0xbfa0u, 0xbfb0u, 0xbfc0u, 0xbfd0u, 0xbfe0u, 0xbff0u,
    0xc000u, 0xc010u, 0xc020u, 0xc030u, 0xc040u, 0xc050u, 0xc060u, 0xc070u, 0xc080u, 0xc090u, 0xc0a0u, 0xc0b0u, 0xc0c0u, 0xc0d0u, 0xc0e0u, 0xc0f0u,
    0xc100u, 0xc110u, 0xc120u, 0xc130u, 0xc140u, 0xc150u, 0xc160u, 0xc170u, 0xc180u, 0xc190u, 0xc1a0u, 0xc1b0u, 0xc1c0u, 0xc1d0u, 0xc1e0u, 0xc1f0u,
    0xc200u, 0xc210u, 0xc220u, 0xc230u, 0xc240u, 0xc250u, 0xc260u, 0xc270u, 0xc280u, 0xc290u, 0xc2a0u, 0xc2b0u, 0xc2c0u, 0xc2d0u, 0xc2e0u, 0xc2f0u,
    0xc300u, 0xc310u, 0xc320u, 0xc330u, 0xc340u, 0xc350u, 0xc360u, 0xc370u, 0xc380u, 0xc390u, 0xc3a0u, 0xc3b0u, 0xc3c0u, 0xc3d0u, 0xc3e0u, 0x7fc0u
};

inline bfloat4 mk_fp8x4_bf16(uint packed4) {
    const ushort4 bf(
        MK_E4M3_BF16[packed4 & 0xFFu],
        MK_E4M3_BF16[(packed4 >> 8) & 0xFFu],
        MK_E4M3_BF16[(packed4 >> 16) & 0xFFu],
        MK_E4M3_BF16[packed4 >> 24]
    );
    return as_type<bfloat4>(bf);
}

inline float mk_fp8_scale(device const uchar *s, ulong s_off, uint sdtype,
                          uint row, uint kb, uint row_block, uint scale_cols) {
    const uint rb = (row_block <= 1u) ? row : (row / row_block);
    return mk_load(s, s_off, sdtype, ulong(rb) * scale_cols + kb);
}

kernel void mk_embed_fp8(device const uchar *w [[buffer(0)]], device const uchar *s [[buffer(1)]],
                         device float *arena [[buffer(2)]], constant MK &p [[buffer(8)]],
                         uint i [[thread_position_in_grid]]) {
    const uint r = i / p.n, c = i % p.n;
    if (r >= p.rows) return;
    const uint row = p.row0 + r;
    const uint token = as_type<uint>(arena[p.x + row * p.xs]);
    const uint scale_cols = (p.n + 127u) / 128u;
    const ulong idx = ulong(token) * p.n + c;
    const float qv = mk_expert_e4m3(w[p.w + idx]);
    const float sc = mk_fp8_scale(s, p.s, p.sdtype, token, c / 128u, p.group, scale_cols);
    float v = qv * sc;
    if (p.flags & MK_ROUND_BF16) v = mk_bf16(v);
    arena[p.y + row * p.ys + c] = v;
}

kernel void mk_d2_embed_fp8_gated(device const uchar *w [[buffer(0)]], device const uchar *s [[buffer(1)]],
                                  device float *arena [[buffer(2)]], device atomic_uint *gate [[buffer(3)]],
                                  constant MK &p [[buffer(8)]], uint i [[thread_position_in_grid]]) {
    const uint r = i / p.n, c = i % p.n;
    if (r >= p.rows) return;
    const uint row = p.row0 + r;
    const uint word = atomic_load_explicit(gate, memory_order_relaxed);
    if ((word >> 20) != p.every) {
        if (c == 0u) atomic_store_explicit(gate + 1, 1u, memory_order_relaxed);
        arena[p.y + row * p.ys + c] = NAN;
        return;
    }
    const uint token = word & 0xfffffu;
    const uint scale_cols = (p.n + 127u) / 128u;
    const ulong idx = ulong(token) * p.n + c;
    const float qv = mk_expert_e4m3(w[p.w + idx]);
    const float sc = mk_fp8_scale(s, p.s, p.sdtype, token, c / 128u, p.group, scale_cols);
    float v = qv * sc;
    if (p.flags & MK_ROUND_BF16) v = mk_bf16(v);
    arena[p.y + row * p.ys + c] = v;
}

kernel void mk_fp8_linear_generic(device const uchar *w [[buffer(0)]], device const uchar *s [[buffer(1)]],
                                  device float *arena [[buffer(2)]], constant MK &p [[buffer(8)]],
                                  uint i [[thread_position_in_grid]]) {
    const uint simd_idx = i / 32u;
    const uint lane = i % 32u;
    const uint col = simd_idx % p.m;
    const uint r = simd_idx / p.m;
    if (r >= p.rows) return;
    const uint row = p.row0 + r;
    const uint scale_cols = (p.n + 127u) / 128u;
    device const uchar *wrow = w + p.w + ulong(col) * p.n;
    device const float *xrow = arena + p.x + ulong(row) * p.xs;
    float total = 0.0f;
    for (uint kb = 0u; kb < scale_cols; ++kb) {
        const uint k0 = kb * 128u;
        const uint kend = min(k0 + 128u, p.n);
        float blk = 0.0f;
        for (uint k = k0 + lane; k < kend; k += 32u) {
            blk = fma(xrow[k], mk_expert_e4m3(wrow[k]), blk);
        }
        blk = simd_sum(blk);
        if (lane == 0u) {
            const float sc = mk_fp8_scale(s, p.s, p.sdtype, col, kb, p.group, scale_cols);
            total += blk * sc;
        }
    }
    if (lane == 0u) {
        arena[p.y + ulong(row) * p.ys + col] = (p.flags & MK_ROUND_OUT) ? mk_bf16(total) : total;
    }
}

// Decode (rows == 1) Block-FP8 split-K GEMV for small M (`p.m <= 256`): INKLING_SPLITK_SIMDS (8) SIMDs = 256 threads/row.
kernel void mk_fp8_linear_decode_splitk(device const uchar *w [[buffer(0)]], device const uchar *s [[buffer(1)]],
                                        device float *arena [[buffer(2)]], constant MK &p [[buffer(8)]],
                                        uint col [[threadgroup_position_in_grid]],
                                        uint simd [[simdgroup_index_in_threadgroup]],
                                        uint lane [[thread_index_in_simdgroup]]) {
    if (col >= p.m) return;
    const uint k_blocks = p.n / 128u;
    const device uint *w4 = reinterpret_cast<const device uint *>(w + p.w + ulong(col) * p.n);
    const device float4 *x4 = reinterpret_cast<const device float4 *>(arena + p.x + ulong(p.row0) * p.xs);
    float acc = 0.0f;
    for (uint kb = simd; kb < k_blocks; kb += INKLING_SPLITK_SIMDS) {
        const uint w0 = w4[kb * 32u + lane];
        const float4 xv = x4[kb * 32u + lane];
        const float4 wv = float4(
            mk_expert_e4m3(uchar(w0 & 0xFFu)),
            mk_expert_e4m3(uchar((w0 >> 8) & 0xFFu)),
            mk_expert_e4m3(uchar((w0 >> 16) & 0xFFu)),
            mk_expert_e4m3(uchar(w0 >> 24))
        );
        const float d = fma(xv.w, wv.w, fma(xv.z, wv.z, fma(xv.y, wv.y, xv.x * wv.x)));
        const float blk = simd_sum(d);
        if (lane == 0u) {
            const float sc = mk_fp8_scale(s, p.s, p.sdtype, col, kb, p.group, k_blocks);
            acc += blk * sc;
        }
    }
    threadgroup float red[INKLING_SPLITK_SIMDS];
    if (lane == 0u) red[simd] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u) {
        const float total = simd_sum(lane < INKLING_SPLITK_SIMDS ? red[lane] : 0.0f);
        if (lane == 0u) {
            arena[p.y + ulong(p.row0) * p.ys + col] = (p.flags & MK_ROUND_OUT) ? mk_bf16(total) : total;
        }
    }
}

// Register-resident 4-row-per-SIMD Block-FP8 core for M=1 decode (supports arbitrary M, n % 128 == 0, w % 4 == 0).
template <bool Softcap, bool Dual, bool Fixed>
inline void mk_fp8_4x1_impl(
    device float *arena,
    uint xs_off, uint xs_stride, uint xw_off, uint xw_stride,
    uint y_off, uint ys, uint wy_off, uint wys,
    uint row0, uint col, uint m, uint n, bool round_out, float scale, float omega,
    device const uchar *w, ulong w_off,
    device const uchar *s, ulong s_off, uint sdtype, uint row_block,
    uint lane) {
    const uint valid = min(4u, m - col);
    const uint k_blocks = n / 128u;
    const device float4 *xs4 = reinterpret_cast<const device float4 *>(arena + xs_off + ulong(row0) * xs_stride);
    const device float4 *xw4 = Dual ? reinterpret_cast<const device float4 *>(arena + xw_off + ulong(row0) * xw_stride) : xs4;
    const device uint *w4_0 = reinterpret_cast<const device uint *>(w + w_off + ulong(col) * n);
    const device uint *w4_1 = (valid > 1u) ? reinterpret_cast<const device uint *>(w + w_off + ulong(col + 1u) * n) : w4_0;
    const device uint *w4_2 = (valid > 2u) ? reinterpret_cast<const device uint *>(w + w_off + ulong(col + 2u) * n) : w4_0;
    const device uint *w4_3 = (valid > 3u) ? reinterpret_cast<const device uint *>(w + w_off + ulong(col + 3u) * n) : w4_0;
    const bool shared_sc = (row_block > 1u) && ((col / row_block) == ((col + valid - 1u) / row_block));

    float accs0 = 0.0f, accs1 = 0.0f, accs2 = 0.0f, accs3 = 0.0f;
    float accw0 = 0.0f, accw1 = 0.0f, accw2 = 0.0f, accw3 = 0.0f;

    for (uint kb = 0u; kb < k_blocks; ++kb) {
        const uint kidx = kb * 32u + lane;
        const float4 xvs = xs4[kidx];
        const float4 xvw = Dual ? xw4[kidx] : xvs;

        const uint rw0 = w4_0[kidx];
        const uint rw1 = (valid > 1u) ? w4_1[kidx] : 0u;
        const uint rw2 = (valid > 2u) ? w4_2[kidx] : 0u;
        const uint rw3 = (valid > 3u) ? w4_3[kidx] : 0u;

        const float4 wv0(mk_expert_e4m3(uchar(rw0)), mk_expert_e4m3(uchar(rw0 >> 8)), mk_expert_e4m3(uchar(rw0 >> 16)), mk_expert_e4m3(uchar(rw0 >> 24)));
        const float4 wv1(mk_expert_e4m3(uchar(rw1)), mk_expert_e4m3(uchar(rw1 >> 8)), mk_expert_e4m3(uchar(rw1 >> 16)), mk_expert_e4m3(uchar(rw1 >> 24)));
        const float4 wv2(mk_expert_e4m3(uchar(rw2)), mk_expert_e4m3(uchar(rw2 >> 8)), mk_expert_e4m3(uchar(rw2 >> 16)), mk_expert_e4m3(uchar(rw2 >> 24)));
        const float4 wv3(mk_expert_e4m3(uchar(rw3)), mk_expert_e4m3(uchar(rw3 >> 8)), mk_expert_e4m3(uchar(rw3 >> 16)), mk_expert_e4m3(uchar(rw3 >> 24)));

        const float ds0 = simd_sum(fma(xvs.w, wv0.w, fma(xvs.z, wv0.z, fma(xvs.y, wv0.y, xvs.x * wv0.x))));
        const float ds1 = (valid > 1u) ? simd_sum(fma(xvs.w, wv1.w, fma(xvs.z, wv1.z, fma(xvs.y, wv1.y, xvs.x * wv1.x)))) : 0.0f;
        const float ds2 = (valid > 2u) ? simd_sum(fma(xvs.w, wv2.w, fma(xvs.z, wv2.z, fma(xvs.y, wv2.y, xvs.x * wv2.x)))) : 0.0f;
        const float ds3 = (valid > 3u) ? simd_sum(fma(xvs.w, wv3.w, fma(xvs.z, wv3.z, fma(xvs.y, wv3.y, xvs.x * wv3.x)))) : 0.0f;

        float dw0 = 0.0f, dw1 = 0.0f, dw2 = 0.0f, dw3 = 0.0f;
        if constexpr (Dual) {
            dw0 = simd_sum(fma(xvw.w, wv0.w, fma(xvw.z, wv0.z, fma(xvw.y, wv0.y, xvw.x * wv0.x))));
            dw1 = (valid > 1u) ? simd_sum(fma(xvw.w, wv1.w, fma(xvw.z, wv1.z, fma(xvw.y, wv1.y, xvw.x * wv1.x)))) : 0.0f;
            dw2 = (valid > 2u) ? simd_sum(fma(xvw.w, wv2.w, fma(xvw.z, wv2.z, fma(xvw.y, wv2.y, xvw.x * wv2.x)))) : 0.0f;
            dw3 = (valid > 3u) ? simd_sum(fma(xvw.w, wv3.w, fma(xvw.z, wv3.z, fma(xvw.y, wv3.y, xvw.x * wv3.x)))) : 0.0f;
        }

        if (lane == 0u) {
            const float sc0 = mk_fp8_scale(s, s_off, sdtype, col, kb, row_block, k_blocks);
            const float sc1 = shared_sc ? sc0 : ((valid > 1u) ? mk_fp8_scale(s, s_off, sdtype, col + 1u, kb, row_block, k_blocks) : 0.0f);
            const float sc2 = shared_sc ? sc0 : ((valid > 2u) ? mk_fp8_scale(s, s_off, sdtype, col + 2u, kb, row_block, k_blocks) : 0.0f);
            const float sc3 = shared_sc ? sc0 : ((valid > 3u) ? mk_fp8_scale(s, s_off, sdtype, col + 3u, kb, row_block, k_blocks) : 0.0f);
            accs0 = fma(ds0, sc0, accs0);
            if (valid > 1u) accs1 = fma(ds1, sc1, accs1);
            if (valid > 2u) accs2 = fma(ds2, sc2, accs2);
            if (valid > 3u) accs3 = fma(ds3, sc3, accs3);
            if constexpr (Dual) {
                accw0 = fma(dw0, sc0, accw0);
                if (valid > 1u) accw1 = fma(dw1, sc1, accw1);
                if (valid > 2u) accw2 = fma(dw2, sc2, accw2);
                if (valid > 3u) accw3 = fma(dw3, sc3, accw3);
            }
        }
    }

    if (lane == 0u) {
        const float vs[4] = { accs0, accs1, accs2, accs3 };
        const float vw[4] = { accw0, accw1, accw2, accw3 };
        device float *outs = arena + y_off + ulong(row0) * ys + col;
        device float *outw = Dual ? (arena + wy_off + ulong(row0) * wys + col) : outs;
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            if (j < valid) {
                if constexpr (Dual) {
                    const float ss = tanh(mk_bf16(vs[j]) / scale) * scale;
                    const float sw = tanh(mk_bf16(vw[j]) / scale) * scale;
                    if constexpr (Fixed) outs[j] = (omega == 0.0f) ? ss : (ss + omega * (ss - sw));
                    else { outs[j] = ss; outw[j] = sw; }
                } else if constexpr (Softcap) {
                    outs[j] = tanh(mk_bf16(vs[j]) / scale) * scale;
                } else {
                    outs[j] = round_out ? mk_bf16(vs[j]) : vs[j];
                }
            }
        }
    }
}

kernel void mk_fp8_linear_decode_4x1(device const uchar *w [[buffer(0)]], device const uchar *s [[buffer(1)]],
                                     device float *arena [[buffer(2)]], constant MK &p [[buffer(8)]],
                                     uint gid [[thread_position_in_grid]],
                                     uint lane [[thread_index_in_simdgroup]]) {
    const uint col = (gid / 32u) * 4u;
    if (col >= p.m) return;
    mk_fp8_4x1_impl<false, false, false>(
        arena, p.x, p.xs, p.x, p.xs, p.y, p.ys, p.y, p.ys,
        p.row0, col, p.m, p.n, (p.flags & MK_ROUND_OUT) != 0u, 0.0f, 0.0f,
        w, p.w, s, p.s, p.sdtype, p.group, lane);
}

kernel void mk_fp8_linear_4x1_softcap(device const uchar *w [[buffer(0)]], device const uchar *s [[buffer(1)]],
                                      device float *arena [[buffer(2)]], constant MK &p [[buffer(8)]],
                                      uint gid [[thread_position_in_grid]],
                                      uint lane [[thread_index_in_simdgroup]]) {
    const uint col = (gid / 32u) * 4u;
    if (col >= p.m) return;
    mk_fp8_4x1_impl<true, false, false>(
        arena, p.x, p.xs, p.x, p.xs, p.y, p.ys, p.y, p.ys,
        p.row0, col, p.m, p.n, true, p.scale, 0.0f,
        w, p.w, s, p.s, p.sdtype, p.group, lane);
}

kernel void mk_fp8_linear_4x2_softcap_loopcd(device const uchar *w [[buffer(0)]], device const uchar *s [[buffer(1)]],
                                             device float *arena [[buffer(2)]], constant MK &p [[buffer(8)]],
                                             uint gid [[thread_position_in_grid]],
                                             uint lane [[thread_index_in_simdgroup]]) {
    const uint col = (gid / 32u) * 4u;
    if (col >= p.m) return;
    mk_fp8_4x1_impl<true, true, true>(
        arena, p.x, p.xs, p.z, p.zs, p.y, p.ys, p.every, p.pad_k,
        p.row0, col, p.m, p.n, true, p.scale, p.eps,
        w, p.w, s, p.s, p.sdtype, p.group, lane);
}

kernel void mk_fp8_linear_4x2_softcap_dual(device const uchar *w [[buffer(0)]], device const uchar *s [[buffer(1)]],
                                           device float *arena [[buffer(2)]], constant MK &p [[buffer(8)]],
                                           uint gid [[thread_position_in_grid]],
                                           uint lane [[thread_index_in_simdgroup]]) {
    const uint col = (gid / 32u) * 4u;
    if (col >= p.m) return;
    mk_fp8_4x1_impl<true, true, false>(
        arena, p.x, p.xs, p.z, p.zs, p.y, p.ys, p.every, p.pad_k,
        p.row0, col, p.m, p.n, true, p.scale, p.eps,
        w, p.w, s, p.s, p.sdtype, p.group, lane);
}

kernel void mk_multi_fp8_4x1_vec(device const uchar *w [[buffer(0)]], device float *arena [[buffer(1)]],
                                 constant MKX &x [[buffer(8)]], uint gid [[thread_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    constant MK &p = x.p;
    uint which = 0u;
    uint local_simd = gid / 32u;
    for (; which < x.count; ++which) {
        const uint n_simds = (x.mat[which].m + 3u) / 4u;
        if (local_simd < n_simds) break;
        local_simd -= n_simds;
    }
    if (which >= x.count) return;
    const uint col = local_simd * 4u;
    const bool round_out = ((x.kind >> which) & 1u) != 0u;
    mk_fp8_4x1_impl<false, false, false>(
        arena, p.x, p.xs, p.x, p.xs, x.mat[which].y, x.mat[which].ys, x.mat[which].y, x.mat[which].ys,
        p.row0, col, x.mat[which].m, p.n, round_out, 0.0f, 0.0f,
        w, x.mat[which].w, w, x.mat[which].s, x.mat[which].sdtype, x.mat[which].bdtype, lane);
}

// Unified rows=1..8 Direct-read hardware MMA Block-FP8 helper (`TILE_N = 32`, `K_SUB = 32` per SIMD).
// Hoists full 128-K activation tile into `a_s` (and `a_w`) with only 2 threadgroup barriers per 128-K block,
// keeps weight staging to 2.56 KB (`K_SUB = 32`), and folds Block-FP8 scale once per 128-K block.
// Works with `w_off % 4 == 0`, arbitrary `m`, `n % 128 == 0`, `x_off % 4 == 0`, `xs % 4 == 0`.
template <uint TILE_N, bool Softcap, bool Dual, bool Fixed>
inline void mk_fp8_mma_direct_impl(
    device float *arena,
    uint xs_off, uint xs_stride, uint xw_off, uint xw_stride,
    uint y_off, uint ys, uint wy_off, uint wys,
    uint row0, uint rows_in, uint m, uint n, bool round_out, float scale, float omega,
    device const uchar *weights, ulong w_off,
    device const uchar *scales, ulong s_off, uint sdtype, uint row_block,
    uint c0,
    threadgroup bfloat *a_s, threadgroup bfloat *a_w, threadgroup bfloat (*w_tg)[8u * 40u],
    uint tid, uint simd, uint lane) {
    constexpr uint L_A = 136u, K_SUB = 32u, L_W = 40u;
    const uint rows = min(rows_in, 8u);
    const uint k_blocks = n / 128u;

    const uint ar = tid / 16u, ac = (tid % 16u) * 8u;
    const bool a_ok = ar < rows;
    const device float4 *xps = reinterpret_cast<const device float4 *>(arena + xs_off + ulong(row0 + (a_ok ? ar : 0u)) * xs_stride);
    const device float4 *xpw = Dual
        ? reinterpret_cast<const device float4 *>(arena + xw_off + ulong(row0 + (a_ok ? ar : 0u)) * xw_stride)
        : xps;

    const uint wr = lane / 4u;
    const uint wc = (lane % 4u) * 8u;
    const uint w_row_idx = min(c0 + simd * 8u + wr, m - 1u);
    const device uint *wp = reinterpret_cast<const device uint *>(weights + w_off + ulong(w_row_idx) * n);
    threadgroup bfloat *my_w = w_tg[simd];

    if (!a_ok) {
        threadgroup bfloat4 *as0 = reinterpret_cast<threadgroup bfloat4 *>(a_s + ar * L_A + ac);
        as0[0] = bfloat4(float4(0.0f));
        as0[1] = bfloat4(float4(0.0f));
        if constexpr (Dual) {
            threadgroup bfloat4 *aw0 = reinterpret_cast<threadgroup bfloat4 *>(a_w + ar * L_A + ac);
            aw0[0] = bfloat4(float4(0.0f));
            aw0[1] = bfloat4(float4(0.0f));
        }
    }

    float tot_s0 = 0.0f, tot_s1 = 0.0f;
    float tot_w0 = 0.0f, tot_w1 = 0.0f;

    const uint fr = ((lane / 4u) & 4u) + (lane / 2u) % 4u;
    const uint fc = (((lane / 4u) & 2u) + lane % 2u) * 2u;
    const uint col0 = min(c0 + simd * 8u + fc, m - 1u);
    const uint col1 = min(c0 + simd * 8u + fc + 1u, m - 1u);

    for (uint kb = 0u; kb < k_blocks; ++kb) {
        const uint k_base = kb * 128u;
        if (a_ok) {
            const uint ka4 = (k_base + ac) / 4u;
            threadgroup bfloat4 *as_d = reinterpret_cast<threadgroup bfloat4 *>(a_s + ar * L_A + ac);
            as_d[0] = bfloat4(xps[ka4]);
            as_d[1] = bfloat4(xps[ka4 + 1u]);
            if constexpr (Dual) {
                threadgroup bfloat4 *aw_d = reinterpret_cast<threadgroup bfloat4 *>(a_w + ar * L_A + ac);
                aw_d[0] = bfloat4(xpw[ka4]);
                aw_d[1] = bfloat4(xpw[ka4 + 1u]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 blk_s = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 blk_w = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        #pragma unroll
        for (uint sub = 0u; sub < 4u; ++sub) {
            const uint k_sub_off = sub * K_SUB;
            const uint kw4 = (k_base + k_sub_off + wc) / 4u;
            threadgroup bfloat4 *wd = reinterpret_cast<threadgroup bfloat4 *>(my_w + wr * L_W + wc);
            wd[0] = mk_fp8x4_bf16(wp[kw4]);
            wd[1] = mk_fp8x4_bf16(wp[kw4 + 1u]);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kf = 0u; kf < K_SUB; kf += 8u) {
                simdgroup_bfloat8x8 af_s, bf;
                simdgroup_load(bf, my_w + kf, L_W, ulong2(0), true);
                simdgroup_load(af_s, a_s + k_sub_off + kf, L_A);
                simdgroup_multiply_accumulate(blk_s, af_s, bf, blk_s);
                if constexpr (Dual) {
                    simdgroup_bfloat8x8 af_w;
                    simdgroup_load(af_w, a_w + k_sub_off + kf, L_A);
                    simdgroup_multiply_accumulate(blk_w, af_w, bf, blk_w);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        const float sc0 = mk_fp8_scale(scales, s_off, sdtype, col0, kb, row_block, k_blocks);
        const float sc1 = (row_block <= 1u)
            ? mk_fp8_scale(scales, s_off, sdtype, col1, kb, row_block, k_blocks)
            : sc0;
        tot_s0 = fma(blk_s.thread_elements()[0], sc0, tot_s0);
        tot_s1 = fma(blk_s.thread_elements()[1], sc1, tot_s1);
        if constexpr (Dual) {
            tot_w0 = fma(blk_w.thread_elements()[0], sc0, tot_w0);
            tot_w1 = fma(blk_w.thread_elements()[1], sc1, tot_w1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (fr < rows) {
        const uint out_col = c0 + simd * 8u + fc;
        device float *out_s = arena + y_off + ulong(row0 + fr) * ys + out_col;
        device float *out_w = Dual ? (arena + wy_off + ulong(row0 + fr) * wys + out_col) : out_s;
        if (out_col < m) {
            if constexpr (Dual) {
                const float rs = mk_bf16(tot_s0), rw = mk_bf16(tot_w0);
                const float ss = tanh(rs / scale) * scale;
                const float sw = tanh(rw / scale) * scale;
                if constexpr (Fixed) out_s[0] = (omega == 0.0f) ? ss : (ss + omega * (ss - sw));
                else { out_s[0] = ss; out_w[0] = sw; }
            } else if constexpr (Softcap) {
                const float r0 = mk_bf16(tot_s0);
                out_s[0] = tanh(r0 / scale) * scale;
            } else {
                out_s[0] = round_out ? mk_bf16(tot_s0) : tot_s0;
            }
        }
        if (out_col + 1u < m) {
            if constexpr (Dual) {
                const float rs = mk_bf16(tot_s1), rw = mk_bf16(tot_w1);
                const float ss = tanh(rs / scale) * scale;
                const float sw = tanh(rw / scale) * scale;
                if constexpr (Fixed) out_s[1] = (omega == 0.0f) ? ss : (ss + omega * (ss - sw));
                else { out_s[1] = ss; out_w[1] = sw; }
            } else if constexpr (Softcap) {
                const float r1 = mk_bf16(tot_s1);
                out_s[1] = tanh(r1 / scale) * scale;
            } else {
                out_s[1] = round_out ? mk_bf16(tot_s1) : tot_s1;
            }
        }
    }
}

kernel void mk_fp8_mma_m8n32_direct(device const uchar *w [[buffer(0)]], device const uchar *s [[buffer(1)]],
                                    device float *arena [[buffer(2)]], constant MK &p [[buffer(8)]],
                                    uint group [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    uint simd [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup bfloat a[8u * 136u];
    alignas(16) threadgroup bfloat w_tg[4][8u * 40u];
    const uint c0 = group * 32u;
    if (c0 >= p.m) return;
    mk_fp8_mma_direct_impl<32u, false, false, false>(
        arena, p.x, p.xs, p.x, p.xs, p.y, p.ys, p.y, p.ys,
        p.row0, p.rows, p.m, p.n, (p.flags & MK_ROUND_OUT) != 0u, p.scale, 0.0f,
        w, p.w, s, p.s, p.sdtype, p.group, c0, a, (threadgroup bfloat *)nullptr, w_tg, tid, simd, lane);
}

kernel void mk_fp8_mma_m8n32_softcap_direct(device const uchar *w [[buffer(0)]], device const uchar *s [[buffer(1)]],
                                            device float *arena [[buffer(2)]], constant MK &p [[buffer(8)]],
                                            uint group [[threadgroup_position_in_grid]],
                                            uint tid [[thread_index_in_threadgroup]],
                                            uint simd [[simdgroup_index_in_threadgroup]],
                                            uint lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup bfloat a[8u * 136u];
    alignas(16) threadgroup bfloat w_tg[4][8u * 40u];
    const uint c0 = group * 32u;
    if (c0 >= p.m) return;
    mk_fp8_mma_direct_impl<32u, true, false, false>(
        arena, p.x, p.xs, p.x, p.xs, p.y, p.ys, p.y, p.ys,
        p.row0, p.rows, p.m, p.n, true, p.scale, 0.0f,
        w, p.w, s, p.s, p.sdtype, p.group, c0, a, (threadgroup bfloat *)nullptr, w_tg, tid, simd, lane);
}

kernel void mk_fp8_mma_m8n32_softcap_loopcd_direct(device const uchar *w [[buffer(0)]], device const uchar *s [[buffer(1)]],
                                                   device float *arena [[buffer(2)]], constant MK &p [[buffer(8)]],
                                                   uint group [[threadgroup_position_in_grid]],
                                                   uint tid [[thread_index_in_threadgroup]],
                                                   uint simd [[simdgroup_index_in_threadgroup]],
                                                   uint lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup bfloat a_s[8u * 136u];
    alignas(16) threadgroup bfloat a_w[8u * 136u];
    alignas(16) threadgroup bfloat w_tg[4][8u * 40u];
    const uint c0 = group * 32u;
    if (c0 >= p.m) return;
    mk_fp8_mma_direct_impl<32u, true, true, true>(
        arena, p.x, p.xs, p.z, p.zs, p.y, p.ys, p.every, p.pad_k,
        p.row0, p.rows, p.m, p.n, true, p.scale, p.eps,
        w, p.w, s, p.s, p.sdtype, p.group, c0, a_s, a_w, w_tg, tid, simd, lane);
}

kernel void mk_fp8_mma_m8n32_softcap_dual_direct(device const uchar *w [[buffer(0)]], device const uchar *s [[buffer(1)]],
                                                 device float *arena [[buffer(2)]], constant MK &p [[buffer(8)]],
                                                 uint group [[threadgroup_position_in_grid]],
                                                 uint tid [[thread_index_in_threadgroup]],
                                                 uint simd [[simdgroup_index_in_threadgroup]],
                                                 uint lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup bfloat a_s[8u * 136u];
    alignas(16) threadgroup bfloat a_w[8u * 136u];
    alignas(16) threadgroup bfloat w_tg[4][8u * 40u];
    const uint c0 = group * 32u;
    if (c0 >= p.m) return;
    mk_fp8_mma_direct_impl<32u, true, true, false>(
        arena, p.x, p.xs, p.z, p.zs, p.y, p.ys, p.every, p.pad_k,
        p.row0, p.rows, p.m, p.n, true, p.scale, p.eps,
        w, p.w, s, p.s, p.sdtype, p.group, c0, a_s, a_w, w_tg, tid, simd, lane);
}

// Single-dispatch in-threadgroup Split-K Direct-read hardware MMA Block-FP8 helper (`M<=8, N=8, K=128` outer / `32` inner).
// `SIMDS` in {4, 6} (128 or 192 threads/TG) using union-aliased reduction (5.12 KB / 7.68 KB TG).
template <uint SIMDS>
union MKFp8SplitKTg {
    bfloat w[SIMDS][8u * 40u];
    float red[SIMDS][64u];
};

template <uint SIMDS>
inline void mk_fp8_mma_m8n8_intg_splitk_core(
    device float *arena,
    uint x_off, uint xs, uint y_off, uint ys,
    uint row0, uint rows_in, uint m, uint n, bool round_out,
    device const uchar *weights, ulong w_off,
    device const uchar *scales, ulong s_off, uint sdtype, uint row_block,
    uint c0,
    threadgroup bfloat (*a_tg)[8u * 40u], threadgroup MKFp8SplitKTg<SIMDS> &tg,
    uint simd, uint lane) {
    constexpr uint K_SUB = 32u, L = 40u;

    if (c0 >= m || simd >= SIMDS) return;
    const uint rows = min(rows_in, 8u);
    const uint k_blocks = n / 128u;
    const uint ar = lane / 4u;
    const uint ac = (lane % 4u) * 8u;
    const bool a_ok = ar < rows;
    const device float4 *xp = reinterpret_cast<const device float4 *>(arena + x_off + ulong(row0 + (a_ok ? ar : 0u)) * xs);
    const uint w_row_idx = min(c0 + ar, m - 1u);
    const device uint *wp = reinterpret_cast<const device uint *>(weights + w_off + ulong(w_row_idx) * n);
    threadgroup bfloat *my_a = a_tg[simd];
    threadgroup bfloat *my_w = tg.w[simd];

    if (!a_ok) {
        threadgroup bfloat4 *ad0 = reinterpret_cast<threadgroup bfloat4 *>(my_a + ar * L + ac);
        ad0[0] = bfloat4(float4(0.0f));
        ad0[1] = bfloat4(float4(0.0f));
    }

    const uint fr = ((lane / 4u) & 4u) + (lane / 2u) % 4u;
    const uint fc = (((lane / 4u) & 2u) + lane % 2u) * 2u;
    const uint col0 = min(c0 + fc, m - 1u);
    const uint col1 = min(c0 + fc + 1u, m - 1u);
    float tot0 = 0.0f, tot1 = 0.0f;

    for (uint kb = simd; kb < k_blocks; kb += SIMDS) {
        simdgroup_float8x8 blk = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint sub = 0u; sub < 4u; ++sub) {
            const uint k = kb * 128u + sub * 32u;
            const uint k4 = (k + ac) / 4u;
            threadgroup bfloat4 *ad = reinterpret_cast<threadgroup bfloat4 *>(my_a + ar * L + ac);
            threadgroup bfloat4 *wd = reinterpret_cast<threadgroup bfloat4 *>(my_w + ar * L + ac);
            if (a_ok) {
                ad[0] = bfloat4(xp[k4]);
                ad[1] = bfloat4(xp[k4 + 1u]);
            }
            wd[0] = mk_fp8x4_bf16(wp[k4]);
            wd[1] = mk_fp8x4_bf16(wp[k4 + 1u]);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint kf = 0u; kf < K_SUB; kf += 8u) {
                simdgroup_bfloat8x8 af, bf;
                simdgroup_load(af, my_a + kf, L);
                simdgroup_load(bf, my_w + kf, L, ulong2(0), true);
                simdgroup_multiply_accumulate(blk, af, bf, blk);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        const float sc0 = mk_fp8_scale(scales, s_off, sdtype, col0, kb, row_block, k_blocks);
        const float sc1 = (row_block <= 1u)
            ? mk_fp8_scale(scales, s_off, sdtype, col1, kb, row_block, k_blocks)
            : sc0;
        tot0 = fma(blk.thread_elements()[0], sc0, tot0);
        tot1 = fma(blk.thread_elements()[1], sc1, tot1);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    tg.red[simd][fr * 8u + fc] = tot0;
    tg.red[simd][fr * 8u + fc + 1u] = tot1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd == 0u && fr < rows) {
        const uint i0 = fr * 8u + fc;
        const uint i1 = i0 + 1u;
        float v0 = (tg.red[0][i0] + tg.red[1][i0]) + (tg.red[2][i0] + tg.red[3][i0]);
        float v1 = (tg.red[0][i1] + tg.red[1][i1]) + (tg.red[2][i1] + tg.red[3][i1]);
        if constexpr (SIMDS == 6u) {
            v0 += (tg.red[4][i0] + tg.red[5][i0]);
            v1 += (tg.red[4][i1] + tg.red[5][i1]);
        }
        const uint out_col = c0 + fc;
        device float *out = arena + y_off + ulong(row0 + fr) * ys + out_col;
        if (out_col < m) out[0] = round_out ? mk_bf16(v0) : v0;
        if (out_col + 1u < m) out[1] = round_out ? mk_bf16(v1) : v1;
    }
}

kernel void mk_fp8_mma_m8n8_intg_splitk(device const uchar *w [[buffer(0)]], device const uchar *s [[buffer(1)]],
                                        device float *arena [[buffer(2)]], constant MK &p [[buffer(8)]],
                                        uint group [[threadgroup_position_in_grid]],
                                        uint simd [[simdgroup_index_in_threadgroup]],
                                        uint lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup bfloat a_tg[4][8u * 40u];
    alignas(16) threadgroup MKFp8SplitKTg<4u> tg;
    mk_fp8_mma_m8n8_intg_splitk_core<4u>(
        arena, p.x, p.xs, p.y, p.ys,
        p.row0, p.rows, p.m, p.n, (p.flags & MK_ROUND_OUT) != 0u,
        w, p.w, s, p.s, p.sdtype, p.group, group * 8u,
        a_tg, tg, simd, lane);
}

kernel void mk_fp8_mma_m8n8_splitk6(device const uchar *w [[buffer(0)]], device const uchar *s [[buffer(1)]],
                                    device float *arena [[buffer(2)]], constant MK &p [[buffer(8)]],
                                    uint group [[threadgroup_position_in_grid]],
                                    uint simd [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup bfloat a_tg[6][8u * 40u];
    alignas(16) threadgroup MKFp8SplitKTg<6u> tg;
    mk_fp8_mma_m8n8_intg_splitk_core<6u>(
        arena, p.x, p.xs, p.y, p.ys,
        p.row0, p.rows, p.m, p.n, (p.flags & MK_ROUND_OUT) != 0u,
        w, p.w, s, p.s, p.sdtype, p.group, group * 8u,
        a_tg, tg, simd, lane);
}

// Fused multi-matrix in-threadgroup Split-K hardware MMA Block-FP8 projection (`M<=8, N=8, K=128`).
template <uint SIMDS>
inline void mk_multi_fp8_mma_splitk_impl(device const uchar *w, device float *arena, constant MKX &x,
                                         uint group, uint simd, uint lane,
                                         threadgroup bfloat (*a_tg)[8u * 40u], threadgroup MKFp8SplitKTg<SIMDS> &tg) {
    constant MK &p = x.p;
    uint which = 0u;
    uint local_tile = group;
    for (; which < x.count; ++which) {
        const uint n_tiles = (x.mat[which].m + 7u) / 8u;
        if (local_tile < n_tiles) break;
        local_tile -= n_tiles;
    }
    if (which >= x.count) return;
    const bool round_out = ((x.kind >> which) & 1u) != 0u;
    mk_fp8_mma_m8n8_intg_splitk_core<SIMDS>(
        arena, p.x, p.xs, x.mat[which].y, x.mat[which].ys,
        p.row0, p.rows, x.mat[which].m, p.n, round_out,
        w, x.mat[which].w, w, x.mat[which].s, x.mat[which].sdtype, x.mat[which].bdtype,
        local_tile * 8u, a_tg, tg, simd, lane);
}

kernel void mk_multi_fp8_mma_m8n8_intg_splitk(device const uchar *w [[buffer(0)]], device float *arena [[buffer(1)]],
                                                constant MKX &x [[buffer(8)]], uint group [[threadgroup_position_in_grid]],
                                                uint simd [[simdgroup_index_in_threadgroup]],
                                                uint lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup bfloat a_tg[4][8u * 40u];
    alignas(16) threadgroup MKFp8SplitKTg<4u> tg;
    mk_multi_fp8_mma_splitk_impl<4u>(w, arena, x, group, simd, lane, a_tg, tg);
}

kernel void mk_multi_fp8_mma_m8n8_splitk6(device const uchar *w [[buffer(0)]], device float *arena [[buffer(1)]],
                                          constant MKX &x [[buffer(8)]], uint group [[threadgroup_position_in_grid]],
                                          uint simd [[simdgroup_index_in_threadgroup]],
                                          uint lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup bfloat a_tg[6][8u * 40u];
    alignas(16) threadgroup MKFp8SplitKTg<6u> tg;
    mk_multi_fp8_mma_splitk_impl<6u>(w, arena, x, group, simd, lane, a_tg, tg);
}

// Prefill hardware MMA Block-FP8 linear (`M=32, N=32, K=128` outer / `32` inner, 128 threads = 4 SIMDs).
// Handles arbitrary `rows > 8` and `m`, requiring `n % 128 == 0, w % 4 == 0, x % 4 == 0, xs % 4 == 0`.
kernel void mk_fp8_mma_m32n32_prefill(device const uchar *w [[buffer(0)]], device const uchar *s [[buffer(1)]],
                                      device float *arena [[buffer(2)]], constant MK &p [[buffer(8)]],
                                      uint group [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]],
                                      uint simd [[simdgroup_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint K_SUB = 32u, L = 40u;
    alignas(16) threadgroup bfloat a_tg[32u * L];
    alignas(16) threadgroup bfloat w_tg[32u * L];

    const uint n_tiles = (p.m + 31u) / 32u;
    const uint r0 = (group / n_tiles) * 32u;
    const uint c0 = (group % n_tiles) * 32u;
    if (r0 >= p.rows || c0 >= p.m) return;

    const uint sr = simd / 2u; // 0..1 (16 rows each)
    const uint sc = simd % 2u; // 0..1 (16 cols each)
    const uint fr = ((lane / 4u) & 4u) + (lane / 2u) % 4u;
    const uint fc = (((lane / 4u) & 2u) + lane % 2u) * 2u;
    const uint k_blocks = p.n / 128u;

    const uint lr0 = tid / 8u;        // 0..15
    const uint lc = (tid % 8u) * 4u;  // 0..28

    float tot[2][2][2] = {{{0, 0}, {0, 0}}, {{0, 0}, {0, 0}}};

    for (uint kb = 0u; kb < k_blocks; ++kb) {
        simdgroup_float8x8 blk[2][2];
        #pragma unroll
        for (uint i = 0u; i < 2u; ++i)
            for (uint j = 0u; j < 2u; ++j)
                blk[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        #pragma unroll
        for (uint sub = 0u; sub < 4u; ++sub) {
            const uint k = kb * 128u + sub * 32u;
            #pragma unroll
            for (uint step = 0u; step < 2u; ++step) {
                const uint r_loc = step * 16u + lr0;
                const uint row_r = r0 + r_loc;
                const float4 xv = (row_r < p.rows)
                    ? reinterpret_cast<const device float4 *>(arena + p.x + ulong(p.row0 + row_r) * p.xs)[(k + lc) / 4u]
                    : float4(0.0f);
                reinterpret_cast<threadgroup bfloat4 *>(a_tg + r_loc * L + lc)[0] = bfloat4(xv);

                const uint row_c = min(c0 + r_loc, p.m - 1u);
                const uint w4 = reinterpret_cast<const device uint *>(w + p.w + ulong(row_c) * p.n + k + lc)[0];
                reinterpret_cast<threadgroup bfloat4 *>(w_tg + r_loc * L + lc)[0] = mk_fp8x4_bf16(w4);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kf = 0u; kf < K_SUB; kf += 8u) {
                simdgroup_bfloat8x8 af[2], bf[2];
                #pragma unroll
                for (uint i = 0u; i < 2u; ++i)
                    simdgroup_load(af[i], a_tg + (sr * 16u + i * 8u) * L + kf, L);
                #pragma unroll
                for (uint j = 0u; j < 2u; ++j)
                    simdgroup_load(bf[j], w_tg + (sc * 16u + j * 8u) * L + kf, L, ulong2(0), true);
                #pragma unroll
                for (uint i = 0u; i < 2u; ++i)
                    for (uint j = 0u; j < 2u; ++j)
                        simdgroup_multiply_accumulate(blk[i][j], af[i], bf[j], blk[i][j]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma unroll
        for (uint j = 0u; j < 2u; ++j) {
            const uint col0 = min(c0 + sc * 16u + j * 8u + fc, p.m - 1u);
            const uint col1 = min(c0 + sc * 16u + j * 8u + fc + 1u, p.m - 1u);
            const float sc0 = mk_fp8_scale(s, p.s, p.sdtype, col0, kb, p.group, k_blocks);
            const float sc1 = (p.group <= 1u)
                ? mk_fp8_scale(s, p.s, p.sdtype, col1, kb, p.group, k_blocks)
                : sc0;
            #pragma unroll
            for (uint i = 0u; i < 2u; ++i) {
                tot[i][j][0] = fma(blk[i][j].thread_elements()[0], sc0, tot[i][j][0]);
                tot[i][j][1] = fma(blk[i][j].thread_elements()[1], sc1, tot[i][j][1]);
            }
        }
    }

    const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i) {
        const uint r = r0 + sr * 16u + i * 8u + fr;
        if (r >= p.rows) continue;
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j) {
            const uint col = c0 + sc * 16u + j * 8u + fc;
            device float *out = arena + p.y + ulong(p.row0 + r) * p.ys + col;
            if (col < p.m) out[0] = round_out ? mk_bf16(tot[i][j][0]) : tot[i][j][0];
            if (col + 1u < p.m) out[1] = round_out ? mk_bf16(tot[i][j][1]) : tot[i][j][1];
        }
    }
}

// Fused multi-matrix direct-read hardware MMA Block-FP8 projection (rows=1..8, N=16, 64 threads = 2 SIMDs/TG).
// Each `x.mat[k]` carries its own weight offset (`w`), scale offset (`s`), scale dtype (`sdtype`),
// and `row_block` (`bdtype`, 1 or 128) within the shared `w` buffer.
kernel void mk_multi_fp8_mma_m8n16_direct(device const uchar *w [[buffer(0)]], device float *arena [[buffer(1)]],
                                           constant MKX &x [[buffer(8)]], uint group [[threadgroup_position_in_grid]],
                                           uint tid [[thread_index_in_threadgroup]],
                                           uint simd [[simdgroup_index_in_threadgroup]],
                                           uint lane [[thread_index_in_simdgroup]]) {
    constant MK &p = x.p;
    uint which = 0u;
    uint local_tile = group;
    for (; which < x.count; ++which) {
        const uint n_tiles = (x.mat[which].m + 15u) / 16u;
        if (local_tile < n_tiles) break;
        local_tile -= n_tiles;
    }
    if (which >= x.count) return;

    constexpr uint K_SUB = 64u, L = 72u;
    alignas(16) threadgroup bfloat a[8u * L];
    alignas(16) threadgroup bfloat w_tg[16u * L];

    const uint c0 = local_tile * 16u;
    const uint m_mat = x.mat[which].m;
    const ulong w_off = x.mat[which].w;
    const ulong s_off = x.mat[which].s;
    const uint sdtype = x.mat[which].sdtype;
    const uint row_block = x.mat[which].bdtype;
    const bool simd_ok = (c0 + simd * 8u) < m_mat;

    const uint rows = min(p.rows, 8u);
    const uint k_blocks = p.n / 128u;
    const uint ar = tid / 8u, ac = (tid % 8u) * 8u;
    const bool a_ok = ar < rows;
    const device float4 *xp = reinterpret_cast<const device float4 *>(arena + p.x + ulong(p.row0 + (a_ok ? ar : 0u)) * p.xs);

    const uint wr_sub = tid / 16u;     // 0..3
    const uint wc = (tid % 16u) * 4u;  // 0..60

    const uint fr = ((lane / 4u) & 4u) + (lane / 2u) % 4u;
    const uint fc = (((lane / 4u) & 2u) + lane % 2u) * 2u;
    const uint col0 = min(c0 + simd * 8u + fc, m_mat - 1u);
    const uint col1 = min(c0 + simd * 8u + fc + 1u, m_mat - 1u);
    float tot0 = 0.0f, tot1 = 0.0f;

    for (uint kb = 0u; kb < k_blocks; ++kb) {
        simdgroup_float8x8 blk = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint half_i = 0u; half_i < 2u; ++half_i) {
            const uint k = kb * 128u + half_i * 64u;
            const float4 v0 = a_ok ? xp[(k + ac) / 4u] : float4(0.0f);
            const float4 v1 = a_ok ? xp[(k + ac) / 4u + 1u] : float4(0.0f);
            reinterpret_cast<threadgroup bfloat4 *>(a + ar * L + ac)[0] = bfloat4(v0);
            reinterpret_cast<threadgroup bfloat4 *>(a + ar * L + ac)[1] = bfloat4(v1);

            #pragma unroll
            for (uint ri = 0u; ri < 4u; ++ri) {
                const uint r_loc = ri * 4u + wr_sub;
                const uint row_idx = min(c0 + r_loc, m_mat - 1u);
                const uint w4 = reinterpret_cast<const device uint *>(w + w_off + ulong(row_idx) * p.n + k + wc)[0];
                reinterpret_cast<threadgroup bfloat4 *>(w_tg + r_loc * L + wc)[0] = mk_fp8x4_bf16(w4);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (simd_ok) {
                #pragma unroll
                for (uint kf = 0u; kf < K_SUB; kf += 8u) {
                    simdgroup_bfloat8x8 af, bf;
                    simdgroup_load(af, a + kf, L);
                    simdgroup_load(bf, w_tg + simd * 8u * L + kf, L, ulong2(0), true);
                    simdgroup_multiply_accumulate(blk, af, bf, blk);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (simd_ok) {
            const float sc0 = mk_fp8_scale(w, s_off, sdtype, col0, kb, row_block, k_blocks);
            const float sc1 = (row_block <= 1u)
                ? mk_fp8_scale(w, s_off, sdtype, col1, kb, row_block, k_blocks)
                : sc0;
            tot0 = fma(blk.thread_elements()[0], sc0, tot0);
            tot1 = fma(blk.thread_elements()[1], sc1, tot1);
        }
    }

    if (simd_ok && fr < rows) {
        const uint col = c0 + simd * 8u + fc;
        const bool round_out = ((x.kind >> which) & 1u) != 0u;
        device float *out = arena + x.mat[which].y + ulong(p.row0 + fr) * x.mat[which].ys + col;
        if (col < m_mat) out[0] = round_out ? mk_bf16(tot0) : tot0;
        if (col + 1u < m_mat) out[1] = round_out ? mk_bf16(tot1) : tot1;
    }
}

// ============================================================================
// EXL3 Trellis MoE Kernels (Metal 3 SIMD + simdgroup_half8x8 + H128)
// ============================================================================

inline void mk_h128_simd(thread float4 &v, uint lane) {
    #pragma unroll
    for (uint d = 1u; d < 32u; d <<= 1u) {
        const float4 peer = simd_shuffle_xor(v, d);
        v = (lane & d) ? (peer - v) : (v + peer);
    }
    const float e = v.x + v.y;
    const float f = v.x - v.y;
    const float g = v.z + v.w;
    const float h = v.z - v.w;
    constexpr float H_NORM = 0.08838834764831845f; // 1.0 / sqrt(128.0)
    v = float4(e + g, f + h, e - g, f - h) * H_NORM;
}

inline half mk_exl3_mcg(uint state) {
    const uint x = ((state * 0xCBAC1FEDu) & 0x8FFF8FFFu) ^ 0x3B603B60u;
    const half2 h = as_type<half2>(x);
    return h.x + h.y;
}

inline half mk_exl3_code(uint state, uint cb) {
    if (cb == 1u) return mk_exl3_mcg(state);
    if (cb == 0u) {
        const uint x = (((state * 89226354u) + 64248484u) & 0x8FFF8FFFu) ^ 0x3B603B60u;
        const half2 h = as_type<half2>(x);
        return h.x + h.y;
    }
    const uint x = state * 0x83DCD12Du;
    const uint sum = 1024u + (x & 255u) + ((x >> 8) & 255u) + ((x >> 16) & 255u) + ((x >> 24) & 255u);
    return half(float(sum) * float(as_type<half>(ushort(0x1EEEu))) + float(as_type<half>(ushort(0xC931u))));
}

struct MKExl3K2Lane { uint s; uint s1; uint sh0; };
struct MKExl3K3Lane { uint s; uint s1; uint s2; uint off0; };

inline MKExl3K2Lane mk_exl3_k2_lane_init(uint lane) {
    const uint bit0 = (16u * lane + 498u) & 511u;
    const uint s = bit0 >> 5u;
    return { s, (s + 1u) & 15u, 34u - (bit0 & 31u) };
}

inline MKExl3K3Lane mk_exl3_k3_lane_init(uint lane) {
    uint bit0 = 24u * lane + 755u;
    if (bit0 >= 768u) bit0 -= 768u;
    if (bit0 >= 768u) bit0 -= 768u;
    const uint s = bit0 >> 5u;
    const uint s1 = (s == 23u) ? 0u : (s + 1u);
    const uint s2 = (s >= 22u) ? (s - 22u) : (s + 2u);
    return { s, s1, s2, bit0 & 31u };
}

inline void mk_exl3_lane_states_k2_fast(const device uint *tile, MKExl3K2Lane lp, thread ushort out[8]) {
    const ulong raw = (ulong(tile[lp.s]) << 32u) | ulong(tile[lp.s1]);
    const ulong r = raw >> lp.sh0;
    out[0] = ushort(r >> 14u);
    out[1] = ushort(r >> 12u);
    out[2] = ushort(r >> 10u);
    out[3] = ushort(r >> 8u);
    out[4] = ushort(r >> 6u);
    out[5] = ushort(r >> 4u);
    out[6] = ushort(r >> 2u);
    out[7] = ushort(r);
}

inline void mk_exl3_lane_states_k3_fast(const device uint *tile, MKExl3K3Lane lp, thread ushort out[8]) {
    const ulong hi = (ulong(tile[lp.s]) << 32u) | ulong(tile[lp.s1]);
    const ulong lo = (ulong(tile[lp.s1]) << 32u) | ulong(tile[lp.s2]);
    const uint a0 = uint((hi << lp.off0) >> 32u);
    const uint a1 = uint((lo << lp.off0) >> 32u);
    const ulong aligned = (ulong(a0) << 32u) | ulong(a1);
    out[0] = ushort(aligned >> 48u);
    out[1] = ushort(aligned >> 45u);
    out[2] = ushort(aligned >> 42u);
    out[3] = ushort(aligned >> 39u);
    out[4] = ushort(aligned >> 36u);
    out[5] = ushort(aligned >> 33u);
    out[6] = ushort(aligned >> 30u);
    out[7] = ushort(aligned >> 27u);
}

inline void mk_exl3_lane_states_k4_fast(const device uint *tile, uint lane, thread ushort out[8]) {
    const uint s = (lane + 31u) & 31u;
    const uint s1 = lane & 31u;
    const ulong raw = (ulong(tile[s]) << 32u) | ulong(tile[s1]);
    out[0] = ushort(raw >> 28u);
    out[1] = ushort(raw >> 24u);
    out[2] = ushort(raw >> 20u);
    out[3] = ushort(raw >> 16u);
    out[4] = ushort(raw >> 12u);
    out[5] = ushort(raw >> 8u);
    out[6] = ushort(raw >> 4u);
    out[7] = ushort(raw);
}

inline void mk_exl3_lane_states_generic(const device uint *tile, uint lane, uint bits, thread ushort out[8]) {
    const uint ring = 256u * bits;
    const uint words = 8u * bits;
    #pragma unroll
    for (uint e = 0u; e < 8u; ++e) {
        const uint end = (8u * lane + e + 1u) * bits;
        uint start = end + ring - 16u;
        if (start >= ring) start -= ring;
        const uint w = start >> 5u;
        const uint w1 = (w + 1u == words) ? 0u : (w + 1u);
        const ulong raw = (ulong(tile[w]) << 32u) | ulong(tile[w1]);
        out[e] = ushort(raw >> (48u - (start & 31u)));
    }
}

// Hoist per-token H128(x * suh) once per row into half-precision `scratch`.
// Reads `arena` ONCE per `(r, blk)`, rotating `shared_suh_a` (`aux`) and/or `shared_suh_b` (`aux2`).
// Dispatch: `rows * (k / 128) * 32` threads, group size 128.
kernel void mk_exl3_hoist_h128(device const float *arena [[buffer(0)]],
                                device const uchar *shard [[buffer(1)]],
                                device half *scratch [[buffer(2)]],
                                constant MKExl3 &p [[buffer(8)]],
                                uint sgid [[thread_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]]) {
    const uint simd_idx = sgid / 32u;
    const uint blocks_per_row = p.k / 128u;
    const bool has_a = (p.flags & MK_EXL3_SHARED_A) != 0u;
    const bool has_b = (p.flags & MK_EXL3_SHARED_B) != 0u;
    const uint total_blocks = p.rows * blocks_per_row;
    if (simd_idx >= total_blocks) return;
    const uint r = simd_idx / blocks_per_row;
    const uint blk = simd_idx % blocks_per_row;

    const ulong base_in = ulong(p.row0 + r) * p.xs + blk * 128u + lane;
    float4 x(
        arena[p.x + base_in],
        arena[p.x + base_in + 32u],
        arena[p.x + base_in + 64u],
        arena[p.x + base_in + 96u]
    );
    if (p.flags & MK_EXL3_INPUT_BF16) {
        x = float4(mk_bf16(x.x), mk_bf16(x.y), mk_bf16(x.z), mk_bf16(x.w));
    }

    if (has_a) {
        device const half *suh_a = reinterpret_cast<const device half *>(shard + p.shared_suh_a) + blk * 128u + lane;
        float4 v = x * float4(float(suh_a[0]), float(suh_a[32]), float(suh_a[64]), float(suh_a[96]));
        mk_h128_simd(v, lane);
        const ulong out_a = ulong(p.aux) + ulong(r) * p.k + blk * 128u + lane;
        scratch[out_a] = half(v.x);
        scratch[out_a + 32u] = half(v.y);
        scratch[out_a + 64u] = half(v.z);
        scratch[out_a + 96u] = half(v.w);
    }
    if (has_b) {
        device const half *suh_b = reinterpret_cast<const device half *>(shard + p.shared_suh_b) + blk * 128u + lane;
        float4 v = x * float4(float(suh_b[0]), float(suh_b[32]), float(suh_b[64]), float(suh_b[96]));
        mk_h128_simd(v, lane);
        const ulong out_b = ulong(has_a ? p.aux2 : p.aux) + ulong(r) * p.k + blk * 128u + lane;
        scratch[out_b] = half(v.x);
        scratch[out_b + 32u] = half(v.y);
        scratch[out_b + 64u] = half(v.z);
        scratch[out_b + 96u] = half(v.w);
    }
}

// Per-(row, slot) H128(x * desc[expert].suh) when suh is not shared across experts.
// Reads floats from `arena[p.x + ...]` (by `r` if `MK_EXL3_X_BY_ROW`, else `r*top_k + slot`),
// writes halves to `scratch[p.aux + (r * top_k + slot) * p.k + ...]`.
kernel void mk_exl3_rotate_in_pairs(device const float *arena [[buffer(0)]],
                                    device const uchar *shard [[buffer(1)]],
                                    device const MKExl3Desc *descs [[buffer(2)]],
                                    device half *scratch [[buffer(3)]],
                                    constant MKExl3 &p [[buffer(8)]],
                                    uint sgid [[thread_position_in_grid]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    const uint simd_idx = sgid / 32u;
    const uint blocks_per_slot = p.k / 128u;
    const uint slot_idx = simd_idx / blocks_per_slot;
    const uint blk = simd_idx % blocks_per_slot;
    const uint total_slots = p.rows * p.top_k;
    if (slot_idx >= total_slots) return;

    const uint r = slot_idx / p.top_k;
    const uint slot = slot_idx % p.top_k;
    const uint row = p.row0 + r;
    const uint expert = uint(arena[p.routes + ulong(row) * p.rs + slot]);
    const ulong out_base = ulong(p.aux) + ulong(slot_idx) * p.k + blk * 128u + lane;
    if (expert >= p.experts) {
        scratch[out_base] = half(0.0f);
        scratch[out_base + 32u] = half(0.0f);
        scratch[out_base + 64u] = half(0.0f);
        scratch[out_base + 96u] = half(0.0f);
        return;
    }

    const uint x_col = (p.flags & MK_EXL3_X_BY_ROW) ? 0u : (slot * p.k);
    const ulong in_base = ulong(p.x) + ulong(row) * p.xs + x_col + blk * 128u + lane;
    float4 x(arena[in_base], arena[in_base + 32u], arena[in_base + 64u], arena[in_base + 96u]);
    if (p.flags & MK_EXL3_INPUT_BF16) {
        x = float4(mk_bf16(x.x), mk_bf16(x.y), mk_bf16(x.z), mk_bf16(x.w));
    }
    device const half *suh = reinterpret_cast<const device half *>(shard + descs[expert].suh_off) + blk * 128u + lane;
    const float4 s = float4(float(suh[0]), float(suh[32]), float(suh[64]), float(suh[96]));
    float4 v = x * s;
    mk_h128_simd(v, lane);

    scratch[out_base] = half(v.x);
    scratch[out_base + 32u] = half(v.y);
    scratch[out_base + 64u] = half(v.z);
    scratch[out_base + 96u] = half(v.w);
}

template <uint Bits, bool McgOnly>
inline void mk_exl3_decode_lane(const device uint *tile, MKExl3K2Lane k2l, MKExl3K3Lane k3l,
                                uint lane, uint e_bits, uint cb, thread half w_out[8]) {
    ushort states[8];
    if constexpr (Bits == 2u) mk_exl3_lane_states_k2_fast(tile, k2l, states);
    else if constexpr (Bits == 3u) mk_exl3_lane_states_k3_fast(tile, k3l, states);
    else if constexpr (Bits == 4u) mk_exl3_lane_states_k4_fast(tile, lane, states);
    else {
        if (e_bits == 2u) mk_exl3_lane_states_k2_fast(tile, k2l, states);
        else if (e_bits == 3u) mk_exl3_lane_states_k3_fast(tile, k3l, states);
        else if (e_bits == 4u) mk_exl3_lane_states_k4_fast(tile, lane, states);
        else mk_exl3_lane_states_generic(tile, lane, e_bits, states);
    }
    #pragma unroll
    for (uint e = 0u; e < 8u; ++e) {
        w_out[e] = McgOnly ? mk_exl3_mcg(states[e]) : mk_exl3_code(states[e], cb);
    }
}

// Zero-barrier register FMA + warp shuffle reduction core for M=1 (dec1_16 and grouped/dense t_cnt == 1).
// Uses branchless K=2/3/4 lane decoders and matches mk_exl3_reg_batch_core bit-for-bit across rows=1..8.
template <uint RED_STRIDE, uint Bits, bool McgOnly>
inline void mk_exl3_reg1_core(
    const device uchar *trellis, uint tile_k_stride, ulong tile_n_byte,
    const device half *xp, device float *raw_out,
    uint e_bits, uint cb, uint k_tiles,
    threadgroup float (*red)[RED_STRIDE],
    uint tid, uint simd, uint lane) {
    const MKExl3K2Lane k2l = mk_exl3_k2_lane_init(lane);
    const MKExl3K3Lane k3l = mk_exl3_k3_lane_init(lane);
    const uint c0 = lane >> 2u;
    const uint rp = lane & 3u;
    const uint r0 = 2u * rp;
    const uint r1 = r0 + 8u;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint tk = simd; tk < k_tiles; tk += 4u) {
        const device uint *tile = reinterpret_cast<const device uint *>(trellis + ulong(tk) * tile_k_stride + tile_n_byte);
        half weights[8];
        mk_exl3_decode_lane<Bits, McgOnly>(tile, k2l, k3l, lane, e_bits, cb, weights);

        const device half *xk = xp + ulong(tk) * 16u;
        const half2 u01 = *reinterpret_cast<const device half2 *>(xk + r0);
        const half2 u23 = *reinterpret_cast<const device half2 *>(xk + r1);
        const float x0 = float(u01.x), x1 = float(u01.y), x2 = float(u23.x), x3 = float(u23.y);

        acc0 = fma(float(weights[0]), x0, acc0);
        acc0 = fma(float(weights[1]), x1, acc0);
        acc0 = fma(float(weights[2]), x2, acc0);
        acc0 = fma(float(weights[3]), x3, acc0);
        acc1 = fma(float(weights[4]), x0, acc1);
        acc1 = fma(float(weights[5]), x1, acc1);
        acc1 = fma(float(weights[6]), x2, acc1);
        acc1 = fma(float(weights[7]), x3, acc1);
    }

    acc0 += simd_shuffle_xor(acc0, 1u);
    acc0 += simd_shuffle_xor(acc0, 2u);
    acc1 += simd_shuffle_xor(acc1, 1u);
    acc1 += simd_shuffle_xor(acc1, 2u);
    if (rp == 0u) {
        red[simd][c0] = acc0;
        red[simd][c0 + 8u] = acc1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 16u) {
        raw_out[tid] = (red[0][tid] + red[1][tid]) + (red[2][tid] + red[3][tid]);
    }
}

template <uint MAX_M, uint Bits, bool McgOnly, bool Direct>
inline void mk_exl3_reg_batch_core(
    const device uchar *trellis, uint tile_k_stride, ulong tile_n_byte,
    uint e_bits, uint cb, uint k_tiles,
    const device half *rot_base, device float *raw_base,
    device const uint *sorted_slots, uint t_start, uint t_cnt,
    uint tn, uint n_cols, uint k_cols, uint top_k, bool shared_x,
    threadgroup float (*red)[8u * 16u], threadgroup uint *tg_sidx,
    uint tid, uint simd, uint lane) {
    if constexpr (!Direct) {
        if (tid < t_cnt) tg_sidx[tid] = sorted_slots[t_start + tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    ulong x_off[MAX_M];
    #pragma unroll
    for (uint m = 0u; m < MAX_M; ++m) {
        if constexpr (Direct) {
            x_off[m] = ulong(m) * k_cols;
        } else {
            const uint s_idx = (MAX_M == 2u || m < t_cnt) ? tg_sidx[m] : 0u;
            const uint xr = shared_x ? (s_idx / top_k) : s_idx;
            x_off[m] = ulong(xr) * k_cols;
        }
    }

    const MKExl3K2Lane k2l = mk_exl3_k2_lane_init(lane);
    const MKExl3K3Lane k3l = mk_exl3_k3_lane_init(lane);
    const uint c0 = lane >> 2u;
    const uint rp = lane & 3u;
    const uint r0 = 2u * rp;
    const uint r1 = r0 + 8u;

    float a0[MAX_M];
    float a1[MAX_M];
    #pragma unroll
    for (uint m = 0u; m < MAX_M; ++m) {
        a0[m] = 0.0f;
        a1[m] = 0.0f;
    }

    for (uint tk = simd; tk < k_tiles; tk += 4u) {
        const device uint *tile = reinterpret_cast<const device uint *>(trellis + ulong(tk) * tile_k_stride + tile_n_byte);
        half weights[8];
        mk_exl3_decode_lane<Bits, McgOnly>(tile, k2l, k3l, lane, e_bits, cb, weights);
        const float w0 = float(weights[0]), w1 = float(weights[1]), w2 = float(weights[2]), w3 = float(weights[3]);
        const float w4 = float(weights[4]), w5 = float(weights[5]), w6 = float(weights[6]), w7 = float(weights[7]);
        const uint tk_off = tk * 16u;

        #pragma unroll
        for (uint m = 0u; m < MAX_M; ++m) {
            if (MAX_M == 2u || m < t_cnt) {
                const device half *xk = rot_base + x_off[m] + tk_off;
                const half2 u01 = *reinterpret_cast<const device half2 *>(xk + r0);
                const half2 u23 = *reinterpret_cast<const device half2 *>(xk + r1);
                const float x0 = float(u01.x), x1 = float(u01.y), x2 = float(u23.x), x3 = float(u23.y);

                a0[m] = fma(w0, x0, a0[m]);
                a0[m] = fma(w1, x1, a0[m]);
                a0[m] = fma(w2, x2, a0[m]);
                a0[m] = fma(w3, x3, a0[m]);
                a1[m] = fma(w4, x0, a1[m]);
                a1[m] = fma(w5, x1, a1[m]);
                a1[m] = fma(w6, x2, a1[m]);
                a1[m] = fma(w7, x3, a1[m]);
            }
        }
    }

    #pragma unroll
    for (uint m = 0u; m < MAX_M; ++m) {
        if (MAX_M == 2u || m < t_cnt) {
            a0[m] += simd_shuffle_xor(a0[m], 1u);
            a0[m] += simd_shuffle_xor(a0[m], 2u);
            a1[m] += simd_shuffle_xor(a1[m], 1u);
            a1[m] += simd_shuffle_xor(a1[m], 2u);
            if (rp == 0u) {
                red[simd][m * 16u + c0] = a0[m];
                red[simd][m * 16u + c0 + 8u] = a1[m];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < t_cnt * 16u) {
        const uint m = tid / 16u;
        const uint col = tid % 16u;
        const uint off = m * 16u + col;
        const float sum = (red[0][off] + red[1][off]) + (red[2][off] + red[3][off]);
        const uint dst_row = Direct ? m : tg_sidx[m];
        raw_base[ulong(dst_row) * n_cols + tn * 16u + col] = sum;
    }
}

template <uint Bits, bool McgOnly, bool Direct>
inline void mk_exl3_reg8_dispatch(
    const device uchar *trellis, uint tile_k_stride, ulong tile_n_byte,
    uint e_bits, uint cb, uint k_tiles,
    const device half *rot_base, device float *raw_base,
    device const uint *sorted_slots, uint t_start, uint t_cnt,
    uint tn, uint n_cols, uint k_cols, uint top_k, bool shared_x,
    threadgroup float (*red)[8u * 16u], threadgroup uint *tg_sidx,
    uint tid, uint simd, uint lane) {
    if (t_cnt == 0u) return;
    if (t_cnt == 1u) {
        const uint s_idx = Direct ? 0u : sorted_slots[t_start];
        const uint xr = Direct ? 0u : (shared_x ? (s_idx / top_k) : s_idx);
        mk_exl3_reg1_core<128u, Bits, McgOnly>(
            trellis, tile_k_stride, tile_n_byte,
            rot_base + ulong(xr) * k_cols, raw_base + ulong(s_idx) * n_cols + tn * 16u,
            e_bits, cb, k_tiles, red, tid, simd, lane);
    } else if (t_cnt == 2u) {
        mk_exl3_reg_batch_core<2u, Bits, McgOnly, Direct>(
            trellis, tile_k_stride, tile_n_byte, e_bits, cb, k_tiles,
            rot_base, raw_base, sorted_slots, t_start, t_cnt, tn, n_cols, k_cols, top_k, shared_x,
            red, tg_sidx, tid, simd, lane);
    } else if (t_cnt <= 4u) {
        mk_exl3_reg_batch_core<4u, Bits, McgOnly, Direct>(
            trellis, tile_k_stride, tile_n_byte, e_bits, cb, k_tiles,
            rot_base, raw_base, sorted_slots, t_start, t_cnt, tn, n_cols, k_cols, top_k, shared_x,
            red, tg_sidx, tid, simd, lane);
    } else {
        mk_exl3_reg_batch_core<8u, Bits, McgOnly, Direct>(
            trellis, tile_k_stride, tile_n_byte, e_bits, cb, k_tiles,
            rot_base, raw_base, sorted_slots, t_start, t_cnt, tn, n_cols, k_cols, top_k, shared_x,
            red, tg_sidx, tid, simd, lane);
    }
}

// M=1 EXL3 split-K=4 register-resident GEMV (bit-exact with mk_exl3_grouped_mma_m8 across rows=1..8).
template <uint Bits>
inline void mk_exl3_dec1_16_impl(device const float *arena,
                                 device const uchar *shard,
                                 device const MKExl3Desc *descs_a,
                                 device const MKExl3Desc *descs_b,
                                 device uchar *scratch,
                                 constant MKExl3 &p,
                                 threadgroup float (*red)[16],
                                 uint group, uint tid, uint simd, uint lane) {
    const uint n_tiles = p.n / 16u;
    const uint per_proj = p.top_k * n_tiles;
    const uint proj = (p.flags & MK_EXL3_DUAL_PROJ) ? (group / per_proj) : 0u;
    const uint rem = group % per_proj;
    const uint slot = rem / n_tiles;
    const uint tn = rem % n_tiles;
    if (proj >= ((p.flags & MK_EXL3_DUAL_PROJ) ? 2u : 1u) || slot >= p.top_k) return;

    const bool is_b = proj == 1u;
    const device MKExl3Desc *descs = is_b ? descs_b : descs_a;
    const uint raw_off = is_b ? p.ys : p.y;
    const bool shared_x = is_b ? ((p.flags & MK_EXL3_SHARED_B) != 0u) : ((p.flags & MK_EXL3_SHARED_A) != 0u);
    const uint rot_off = (is_b ? p.aux2 : p.aux) + (shared_x ? 0u : (slot * p.k));

    device float *raw_base = reinterpret_cast<device float *>(scratch) + raw_off + ulong(slot) * p.n + tn * 16u;
    const uint expert = uint(arena[p.routes + ulong(p.row0) * p.rs + slot]);
    if (expert >= p.experts) {
        if (tid < 16u) raw_base[tid] = 0.0f;
        return;
    }

    const MKExl3Desc desc = descs[expert];
    const uint e_bits = (Bits != 0u) ? Bits : (desc.bits_and_cb & 0xFFFFu);
    const uint cb = desc.bits_and_cb >> 16u;
    const uint k_tiles = p.k / 16u;
    const ulong tile_n_byte = ulong(tn) * (32u * e_bits);
    const device uchar *trellis = shard + desc.trellis_off;
    const device half *xp = reinterpret_cast<const device half *>(scratch) + rot_off;

    if (cb == 1u) {
        mk_exl3_reg1_core<16u, Bits, true>(
            trellis, desc.tile_k_stride, tile_n_byte,
            xp, raw_base, e_bits, cb, k_tiles, red, tid, simd, lane);
    } else {
        mk_exl3_reg1_core<16u, Bits, false>(
            trellis, desc.tile_k_stride, tile_n_byte,
            xp, raw_base, e_bits, cb, k_tiles, red, tid, simd, lane);
    }
}

#define MK_EXL3_DEC1_KERNEL(B_VAL, SUFFIX) \
kernel void mk_exl3_dec1_16_##SUFFIX(device const float *arena [[buffer(0)]], device const uchar *shard [[buffer(1)]], \
                                     device const MKExl3Desc *descs_a [[buffer(2)]], device const MKExl3Desc *descs_b [[buffer(3)]], \
                                     device uchar *scratch [[buffer(4)]], constant MKExl3 &p [[buffer(8)]], \
                                     uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
                                     uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
    alignas(16) threadgroup float red[4][16]; \
    mk_exl3_dec1_16_impl<B_VAL>(arena, shard, descs_a, descs_b, scratch, p, red, group, tid, simd, lane); \
}
MK_EXL3_DEC1_KERNEL(2u, k2)
MK_EXL3_DEC1_KERNEL(3u, k3)
MK_EXL3_DEC1_KERNEL(4u, k4)
MK_EXL3_DEC1_KERNEL(0u, any)
#undef MK_EXL3_DEC1_KERNEL

// Single-TG parallel-prefix EXL3 expert tile & indirect-dispatch arg builder for rows >= 2 (128 threads = 4 SIMDs).
// Layout of `meta`:
//   meta[0] = num_tiles
//   meta[4..7]   = { num_tiles * aux * 2, 1, 1, 0 }  (indirect args: dual gate+up)
//   meta[8..11]  = { num_tiles * aux2,    1, 1, 0 }  (indirect args: down)
//   meta[12..15] = { num_tiles * aux,     1, 1, 0 }  (indirect args: single gate/up)
//   meta[16..]   = tile_expert[max], tile_start[max], tile_count[max], sorted_slots[total]
kernel void mk_exl3_build_groups(device const float *arena [[buffer(0)]],
                                 device uint *meta [[buffer(1)]],
                                 constant MKExl3 &p [[buffer(8)]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint simd [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    const uint E = min(p.experts, 512u);
    const uint m_shift = (p.rows <= 8u) ? 3u : 4u;
    const uint m_tile = 1u << m_shift;
    const uint total = p.rows * p.top_k;
    const uint max_tiles = total;

    threadgroup atomic_uint tg_count[512];
    threadgroup uint tg_off[513];
    threadgroup uint tg_tile_base[513];
    threadgroup uint sg_tot_c[4];
    threadgroup uint sg_tot_t[4];
    threadgroup uint sg_base_c[4];
    threadgroup uint sg_base_t[4];
    threadgroup uint tg_run_c;
    threadgroup uint tg_run_t;

    for (uint e = tid; e < E; e += 128u) atomic_store_explicit(&tg_count[e], 0u, memory_order_relaxed);
    if (tid == 0u) {
        tg_run_c = 0u;
        tg_run_t = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < total; i += 128u) {
        const uint row = p.row0 + i / p.top_k;
        const uint slot = i % p.top_k;
        const uint e = uint(arena[p.routes + ulong(row) * p.rs + slot]);
        if (e < E) atomic_fetch_add_explicit(&tg_count[e], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint base = 0u; base < E; base += 128u) {
        const uint e = base + tid;
        const uint c = (e < E) ? atomic_load_explicit(&tg_count[e], memory_order_relaxed) : 0u;
        const uint nt = (c + m_tile - 1u) >> m_shift;
        const uint pc = simd_prefix_exclusive_sum(c);
        const uint pt = simd_prefix_exclusive_sum(nt);
        if (lane == 31u) {
            sg_tot_c[simd] = pc + c;
            sg_tot_t[simd] = pt + nt;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint bc = 0u, bt = 0u;
            for (uint s = 0u; s < 4u; ++s) {
                sg_base_c[s] = tg_run_c + bc;
                sg_base_t[s] = tg_run_t + bt;
                bc += sg_tot_c[s];
                bt += sg_tot_t[s];
            }
            tg_run_c += bc;
            tg_run_t += bt;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (e < E) {
            const uint off_e = sg_base_c[simd] + pc;
            const uint tb_e = sg_base_t[simd] + pt;
            tg_off[e] = off_e;
            tg_tile_base[e] = tb_e;
            atomic_store_explicit(&tg_count[e], off_e, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        tg_off[E] = tg_run_c;
        tg_tile_base[E] = tg_run_t;
        meta[0] = tg_run_t;
        meta[4] = tg_run_t * p.aux * 2u; meta[5] = 1u; meta[6] = 1u; meta[7] = 0u;
        meta[8] = tg_run_t * p.aux2;     meta[9] = 1u; meta[10] = 1u; meta[11] = 0u;
        meta[12] = tg_run_t * p.aux;     meta[13] = 1u; meta[14] = 1u; meta[15] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device uint *tile_expert = meta + 16u;
    device uint *tile_start = tile_expert + max_tiles;
    device uint *tile_count = tile_start + max_tiles;
    device uint *sorted_slots = tile_count + max_tiles;

    for (uint i = tid; i < total; i += 128u) {
        const uint row = p.row0 + i / p.top_k;
        const uint slot = i % p.top_k;
        const uint e = uint(arena[p.routes + ulong(row) * p.rs + slot]);
        if (e < E) {
            const uint pos = atomic_fetch_add_explicit(&tg_count[e], 1u, memory_order_relaxed);
            sorted_slots[pos] = i;
        }
    }

    for (uint e = tid; e < E; e += 128u) {
        const uint s0 = tg_off[e];
        const uint s1 = tg_off[e + 1u];
        const uint c = s1 - s0;
        if (c > 0u) {
            const uint tb = tg_tile_base[e];
            const uint nt = (c + m_tile - 1u) >> m_shift;
            for (uint t = 0u; t < nt; ++t) {
                tile_expert[tb + t] = e;
                tile_start[tb + t] = s0 + (t << m_shift);
                tile_count[tb + t] = min(m_tile, c - (t << m_shift));
            }
        }
    }
}

// Grouped Metal 3 MMA kernel (`M_TILE = 16`, `Bits = 2, 3` or `0` dynamic) shared across MoE prefill & dense EXL3 prefill (`rows > 8`).
template <uint M_TILE, uint Bits, bool McgOnly, bool Direct>
inline void mk_exl3_grouped_mma_core(const device uchar *trellis, uint tile_k_stride, ulong tile_n_byte,
                                     uint e_bits, uint cb, uint k_tiles,
                                     const device half *rot_base, device float *raw_base,
                                     device const uint *sorted_slots, uint t_start, uint t_cnt,
                                     uint tn, uint n_cols, uint k_cols, uint top_k, bool shared_x,
                                     threadgroup half (*x_tg)[M_TILE * 24u],
                                     threadgroup half (*w_tg)[16u * 24u],
                                     threadgroup float (*red)[M_TILE * 16u],
                                     threadgroup uint *tg_sidx, threadgroup uint *tg_xrow,
                                     uint tid, uint simd, uint lane) {
    constexpr uint K_STRIDE = 24u;
    if constexpr (!Direct) {
        if (tid < t_cnt) {
            const uint s_idx = sorted_slots[t_start + tid];
            tg_sidx[tid] = s_idx;
            tg_xrow[tid] = shared_x ? (s_idx / top_k) : s_idx;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_float8x8 acc[M_TILE / 8u][2];
    #pragma unroll
    for (uint i = 0u; i < M_TILE / 8u; ++i)
        for (uint j = 0u; j < 2u; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const MKExl3K2Lane k2l = mk_exl3_k2_lane_init(lane);
    const MKExl3K3Lane k3l = mk_exl3_k3_lane_init(lane);
    const uint w_r0 = 2u * (lane & 3u);
    const uint w_c0 = lane >> 2u;
    const uint lr = lane / 4u;
    const uint lc = (lane % 4u) * 4u;

    for (uint tk = simd; tk < k_tiles; tk += 4u) {
        const device uint *tile = reinterpret_cast<const device uint *>(trellis + ulong(tk) * tile_k_stride + tile_n_byte);
        half weights[8];
        mk_exl3_decode_lane<Bits, McgOnly>(tile, k2l, k3l, lane, e_bits, cb, weights);

        #pragma unroll
        for (uint e = 0u; e < 8u; ++e) {
            const uint wr = w_r0 + (e & 1u) + 8u * ((e >> 1u) & 1u);
            const uint wc = w_c0 + 8u * (e >> 2u);
            w_tg[simd][wr * K_STRIDE + wc] = weights[e];
        }

        #pragma unroll
        for (uint step = 0u; step < M_TILE / 8u; ++step) {
            const uint m = step * 8u + lr;
            half4 xv = half4(0.0h);
            if (m < t_cnt) {
                const uint x_row = Direct ? m : tg_xrow[m];
                xv = *reinterpret_cast<const device half4 *>(rot_base + ulong(x_row) * k_cols + tk * 16u + lc);
            }
            *reinterpret_cast<threadgroup half4 *>(x_tg[simd] + m * K_STRIDE + lc) = xv;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_half8x8 bf00, bf01, bf10, bf11;
        simdgroup_load(bf00, w_tg[simd], K_STRIDE);
        simdgroup_load(bf01, w_tg[simd] + 8u, K_STRIDE);
        simdgroup_load(bf10, w_tg[simd] + 8u * K_STRIDE, K_STRIDE);
        simdgroup_load(bf11, w_tg[simd] + 8u * K_STRIDE + 8u, K_STRIDE);

        #pragma unroll
        for (uint i = 0u; i < M_TILE / 8u; ++i) {
            simdgroup_half8x8 af0, af1;
            simdgroup_load(af0, x_tg[simd] + i * 8u * K_STRIDE, K_STRIDE);
            simdgroup_load(af1, x_tg[simd] + i * 8u * K_STRIDE + 8u, K_STRIDE);
            simdgroup_multiply_accumulate(acc[i][0], af0, bf00, acc[i][0]);
            simdgroup_multiply_accumulate(acc[i][0], af1, bf10, acc[i][0]);
            simdgroup_multiply_accumulate(acc[i][1], af0, bf01, acc[i][1]);
            simdgroup_multiply_accumulate(acc[i][1], af1, bf11, acc[i][1]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint fr = ((lane / 4u) & 4u) + (lane / 2u) % 4u;
    const uint fc = (((lane / 4u) & 2u) + lane % 2u) * 2u;
    #pragma unroll
    for (uint i = 0u; i < M_TILE / 8u; ++i) {
        const uint m = i * 8u + fr;
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j) {
            const uint col = j * 8u + fc;
            red[simd][m * 16u + col] = acc[i][j].thread_elements()[0];
            red[simd][m * 16u + col + 1u] = acc[i][j].thread_elements()[1];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < t_cnt * 16u; idx += 128u) {
        const uint m = idx / 16u;
        const uint col = idx % 16u;
        const float sum = (red[0][m * 16u + col] + red[1][m * 16u + col]) +
                          (red[2][m * 16u + col] + red[3][m * 16u + col]);
        if constexpr (Direct) {
            raw_base[ulong(m) * n_cols + tn * 16u + col] = sum;
        } else {
            const uint slot_idx = tg_sidx[m];
            raw_base[ulong(slot_idx) * n_cols + tn * 16u + col] = sum;
        }
    }
}

struct MKExl3GroupedTile {
    ulong trellis_off;
    ulong tile_n_byte;
    uint tile_k_stride;
    uint tn;
    uint t_start;
    uint t_cnt;
    uint raw_off;
    uint rot_off;
    uint e_bits;
    uint cb;
    bool shared_x;
};

template <uint Bits>
inline bool mk_exl3_resolve_grouped_tile(device const MKExl3Desc *descs_a,
                                         device const MKExl3Desc *descs_b,
                                         device const uint *meta,
                                         constant MKExl3 &p,
                                         uint group,
                                         thread MKExl3GroupedTile &out) {
    const uint num_tiles = meta[0];
    if (num_tiles == 0u) return false;
    const uint n_tiles = p.n / 16u;
    const uint per_proj = num_tiles * n_tiles;
    const uint proj = (p.flags & MK_EXL3_DUAL_PROJ) ? (group / per_proj) : 0u;
    const uint rem = group % per_proj;
    const uint tile_idx = rem / n_tiles;
    const uint tn = rem % n_tiles;

    if (proj >= ((p.flags & MK_EXL3_DUAL_PROJ) ? 2u : 1u) || tile_idx >= num_tiles) return false;

    const uint max_tiles = p.num_active;
    device const uint *tile_expert = meta + 16u;
    device const uint *tile_start = tile_expert + max_tiles;
    device const uint *tile_count = tile_start + max_tiles;
    const uint expert = tile_expert[tile_idx];
    const bool is_b = proj == 1u;
    const MKExl3Desc desc = (is_b ? descs_b : descs_a)[expert];
    const uint e_bits = (Bits != 0u) ? Bits : (desc.bits_and_cb & 0xFFFFu);

    out.trellis_off = desc.trellis_off;
    out.tile_n_byte = ulong(tn) * (32u * e_bits);
    out.tile_k_stride = desc.tile_k_stride;
    out.tn = tn;
    out.t_start = tile_start[tile_idx];
    out.t_cnt = tile_count[tile_idx];
    out.raw_off = is_b ? p.ys : p.y;
    out.rot_off = is_b ? p.aux2 : p.aux;
    out.e_bits = e_bits;
    out.cb = desc.bits_and_cb >> 16u;
    out.shared_x = is_b ? ((p.flags & MK_EXL3_SHARED_B) != 0u) : ((p.flags & MK_EXL3_SHARED_A) != 0u);
    return true;
}

template <uint Bits>
inline void mk_exl3_grouped_mma_m8_impl(device const uchar *shard,
                                        device const MKExl3Desc *descs_a,
                                        device const MKExl3Desc *descs_b,
                                        device uchar *scratch,
                                        device const uint *meta,
                                        constant MKExl3 &p,
                                        threadgroup float (*red)[8u * 16u],
                                        threadgroup uint *tg_sidx,
                                        uint group, uint tid, uint simd, uint lane) {
    MKExl3GroupedTile t;
    if (!mk_exl3_resolve_grouped_tile<Bits>(descs_a, descs_b, meta, p, group, t)) return;
    device const uint *sorted_slots = meta + 16u + 3u * p.num_active;
    const uint k_tiles = p.k / 16u;
    const device uchar *trellis = shard + t.trellis_off;
    const device half *rot_base = reinterpret_cast<const device half *>(scratch) + t.rot_off;
    device float *raw_base = reinterpret_cast<device float *>(scratch) + t.raw_off;

    if (t.cb == 1u) {
        mk_exl3_reg8_dispatch<Bits, true, false>(
            trellis, t.tile_k_stride, t.tile_n_byte, t.e_bits, t.cb, k_tiles,
            rot_base, raw_base, sorted_slots, t.t_start, t.t_cnt, t.tn, p.n, p.k, p.top_k, t.shared_x,
            red, tg_sidx, tid, simd, lane);
    } else {
        mk_exl3_reg8_dispatch<Bits, false, false>(
            trellis, t.tile_k_stride, t.tile_n_byte, t.e_bits, t.cb, k_tiles,
            rot_base, raw_base, sorted_slots, t.t_start, t.t_cnt, t.tn, p.n, p.k, p.top_k, t.shared_x,
            red, tg_sidx, tid, simd, lane);
    }
}

template <uint M_TILE>
union MKExl3M16Tg {
    half w[4][16u * 24u];
    float red[4][M_TILE * 16u];
};

template <uint M_TILE, uint Bits>
inline void mk_exl3_grouped_mma_impl(device const uchar *shard,
                                     device const MKExl3Desc *descs_a,
                                     device const MKExl3Desc *descs_b,
                                     device uchar *scratch,
                                     device const uint *meta,
                                     constant MKExl3 &p,
                                     threadgroup half (*x_tg)[M_TILE * 24u],
                                     threadgroup MKExl3M16Tg<M_TILE> &tg,
                                     threadgroup uint *tg_sidx,
                                     threadgroup uint *tg_xrow,
                                     uint group, uint tid, uint simd, uint lane) {
    MKExl3GroupedTile t;
    if (!mk_exl3_resolve_grouped_tile<Bits>(descs_a, descs_b, meta, p, group, t)) return;
    device const uint *sorted_slots = meta + 16u + 3u * p.num_active;
    const uint k_tiles = p.k / 16u;
    const device uchar *trellis = shard + t.trellis_off;
    const device half *rot_base = reinterpret_cast<const device half *>(scratch) + t.rot_off;
    device float *raw_base = reinterpret_cast<device float *>(scratch) + t.raw_off;

    if (t.cb == 1u) {
        mk_exl3_grouped_mma_core<M_TILE, Bits, true, false>(trellis, t.tile_k_stride, t.tile_n_byte, t.e_bits, t.cb, k_tiles, rot_base, raw_base, sorted_slots, t.t_start, t.t_cnt, t.tn, p.n, p.k, p.top_k, t.shared_x, x_tg, tg.w, tg.red, tg_sidx, tg_xrow, tid, simd, lane);
    } else {
        mk_exl3_grouped_mma_core<M_TILE, Bits, false, false>(trellis, t.tile_k_stride, t.tile_n_byte, t.e_bits, t.cb, k_tiles, rot_base, raw_base, sorted_slots, t.t_start, t.t_cnt, t.tn, p.n, p.k, p.top_k, t.shared_x, x_tg, tg.w, tg.red, tg_sidx, tg_xrow, tid, simd, lane);
    }
}

#define MK_EXL3_GROUPED_MMA8(B_VAL, SUFFIX) \
kernel void mk_exl3_grouped_mma_m8_##SUFFIX(device const uchar *shard [[buffer(0)]], \
                                            device const MKExl3Desc *descs_a [[buffer(1)]], \
                                            device const MKExl3Desc *descs_b [[buffer(2)]], \
                                            device uchar *scratch [[buffer(3)]], \
                                            device const uint *meta [[buffer(4)]], \
                                            constant MKExl3 &p [[buffer(8)]], \
                                            uint group [[threadgroup_position_in_grid]], \
                                            uint tid [[thread_index_in_threadgroup]], \
                                            uint simd [[simdgroup_index_in_threadgroup]], \
                                            uint lane [[thread_index_in_simdgroup]]) { \
    alignas(16) threadgroup float red[4][8u * 16u]; \
    threadgroup uint tg_sidx[8]; \
    mk_exl3_grouped_mma_m8_impl<B_VAL>(shard, descs_a, descs_b, scratch, meta, p, red, tg_sidx, group, tid, simd, lane); \
}
MK_EXL3_GROUPED_MMA8(2u, k2)
MK_EXL3_GROUPED_MMA8(3u, k3)
MK_EXL3_GROUPED_MMA8(4u, k4)
MK_EXL3_GROUPED_MMA8(0u, any)
#undef MK_EXL3_GROUPED_MMA8

#define MK_EXL3_GROUPED(M_VAL, B_VAL, SUFFIX) \
kernel void mk_exl3_grouped_mma_m##M_VAL##_##SUFFIX(device const uchar *shard [[buffer(0)]], \
                                                    device const MKExl3Desc *descs_a [[buffer(1)]], \
                                                    device const MKExl3Desc *descs_b [[buffer(2)]], \
                                                    device uchar *scratch [[buffer(3)]], \
                                                    device const uint *meta [[buffer(4)]], \
                                                    constant MKExl3 &p [[buffer(8)]], \
                                                    uint group [[threadgroup_position_in_grid]], \
                                                    uint tid [[thread_index_in_threadgroup]], \
                                                    uint simd [[simdgroup_index_in_threadgroup]], \
                                                    uint lane [[thread_index_in_simdgroup]]) { \
    alignas(16) threadgroup half x_tg[4][uint(M_VAL) * 24u]; \
    alignas(16) threadgroup MKExl3M16Tg<uint(M_VAL)> tg; \
    threadgroup uint tg_sidx[uint(M_VAL)]; \
    threadgroup uint tg_xrow[uint(M_VAL)]; \
    mk_exl3_grouped_mma_impl<uint(M_VAL), B_VAL>(shard, descs_a, descs_b, scratch, meta, p, x_tg, tg, tg_sidx, tg_xrow, group, tid, simd, lane); \
}
MK_EXL3_GROUPED(16, 2u, k2)
MK_EXL3_GROUPED(16, 3u, k3)
MK_EXL3_GROUPED(16, 4u, k4)
MK_EXL3_GROUPED(16, 0u, any)
#undef MK_EXL3_GROUPED

// Model-agnostic single-matrix EXL3 dense linear kernels (`rows = 1..8` and `rows > 8`) reusing the exact same MMA cores.
template <uint Bits>
inline void mk_exl3_dense_mma_m8_impl(device const uchar *trellis_buf, device uchar *scratch, constant MKExl3 &p,
                                      threadgroup float (*red)[8u * 16u],
                                      uint group, uint tid, uint simd, uint lane) {
    const uint n_tiles = p.n / 16u;
    if (group >= n_tiles || p.rows == 0u) return;
    const uint e_bits = (Bits != 0u) ? Bits : p.bits;
    const uint cb = p.aux2_s;
    const uint k_tiles = p.k / 16u;
    const ulong tile_n_byte = ulong(group) * (32u * e_bits);
    const device uchar *trellis = trellis_buf + p.shared_suh_a;
    const device half *rot_base = reinterpret_cast<const device half *>(scratch) + p.aux;
    device float *raw_base = reinterpret_cast<device float *>(scratch) + p.y;
    const uint t_cnt = min(p.rows, 8u);
    if (cb == 1u) {
        mk_exl3_reg8_dispatch<Bits, true, true>(
            trellis, p.aux_s, tile_n_byte, e_bits, cb, k_tiles,
            rot_base, raw_base, (device const uint *)nullptr, 0u, t_cnt, group, p.n, p.k, 1u, true,
            red, (threadgroup uint *)nullptr, tid, simd, lane);
    } else {
        mk_exl3_reg8_dispatch<Bits, false, true>(
            trellis, p.aux_s, tile_n_byte, e_bits, cb, k_tiles,
            rot_base, raw_base, (device const uint *)nullptr, 0u, t_cnt, group, p.n, p.k, 1u, true,
            red, (threadgroup uint *)nullptr, tid, simd, lane);
    }
}

template <uint Bits>
inline void mk_exl3_dense_mma_m16_impl(device const uchar *trellis_buf, device uchar *scratch, constant MKExl3 &p,
                                       threadgroup half (*x_tg)[16u * 24u], threadgroup MKExl3M16Tg<16u> &tg,
                                       uint group, uint tid, uint simd, uint lane) {
    const uint n_tiles = p.n / 16u;
    const uint r_tiles = (p.rows + 15u) / 16u;
    const uint tr = group / n_tiles;
    const uint tn = group % n_tiles;
    if (tr >= r_tiles) return;
    const uint r_start = tr * 16u;
    const uint t_cnt = min(16u, p.rows - r_start);
    const uint e_bits = (Bits != 0u) ? Bits : p.bits;
    const uint cb = p.aux2_s;
    const uint k_tiles = p.k / 16u;
    const ulong tile_n_byte = ulong(tn) * (32u * e_bits);
    const device uchar *trellis = trellis_buf + p.shared_suh_a;
    const device half *rot_base = reinterpret_cast<const device half *>(scratch) + p.aux + ulong(r_start) * p.k;
    device float *raw_base = reinterpret_cast<device float *>(scratch) + p.y + ulong(r_start) * p.n;
    if (cb == 1u) {
        mk_exl3_grouped_mma_core<16u, Bits, true, true>(
            trellis, p.aux_s, tile_n_byte, e_bits, cb, k_tiles,
            rot_base, raw_base, (device const uint *)nullptr, 0u, t_cnt, tn, p.n, p.k, 1u, true,
            x_tg, tg.w, tg.red, (threadgroup uint *)nullptr, (threadgroup uint *)nullptr, tid, simd, lane);
    } else {
        mk_exl3_grouped_mma_core<16u, Bits, false, true>(
            trellis, p.aux_s, tile_n_byte, e_bits, cb, k_tiles,
            rot_base, raw_base, (device const uint *)nullptr, 0u, t_cnt, tn, p.n, p.k, 1u, true,
            x_tg, tg.w, tg.red, (threadgroup uint *)nullptr, (threadgroup uint *)nullptr, tid, simd, lane);
    }
}

#define MK_EXL3_DENSE_M8(B_VAL, SUFFIX) \
kernel void mk_exl3_dense_mma_m8_##SUFFIX(device const uchar *trellis_buf [[buffer(0)]], \
                                          device uchar *scratch [[buffer(1)]], \
                                          constant MKExl3 &p [[buffer(8)]], \
                                          uint group [[threadgroup_position_in_grid]], \
                                          uint tid [[thread_index_in_threadgroup]], \
                                          uint simd [[simdgroup_index_in_threadgroup]], \
                                          uint lane [[thread_index_in_simdgroup]]) { \
    alignas(16) threadgroup float red[4][8u * 16u]; \
    mk_exl3_dense_mma_m8_impl<B_VAL>(trellis_buf, scratch, p, red, group, tid, simd, lane); \
} \
kernel void mk_exl3_dense_mma_m16_##SUFFIX(device const uchar *trellis_buf [[buffer(0)]], \
                                           device uchar *scratch [[buffer(1)]], \
                                           constant MKExl3 &p [[buffer(8)]], \
                                           uint group [[threadgroup_position_in_grid]], \
                                           uint tid [[thread_index_in_threadgroup]], \
                                           uint simd [[simdgroup_index_in_threadgroup]], \
                                           uint lane [[thread_index_in_simdgroup]]) { \
    alignas(16) threadgroup half x_tg[4][16u * 24u]; \
    alignas(16) threadgroup MKExl3M16Tg<16u> tg; \
    mk_exl3_dense_mma_m16_impl<B_VAL>(trellis_buf, scratch, p, x_tg, tg, group, tid, simd, lane); \
}
MK_EXL3_DENSE_M8(2u, k2)
MK_EXL3_DENSE_M8(3u, k3)
MK_EXL3_DENSE_M8(4u, k4)
MK_EXL3_DENSE_M8(0u, any)
#undef MK_EXL3_DENSE_M8

kernel void mk_exl3_dense_epilogue_h128(device const uchar *svh_buf [[buffer(0)]],
                                        device const float *scratch [[buffer(1)]],
                                        device float *arena [[buffer(2)]],
                                        constant MKExl3 &p [[buffer(8)]],
                                        uint sgid [[thread_position_in_grid]],
                                        uint lane [[thread_index_in_simdgroup]]) {
    const uint simd_idx = sgid / 32u;
    const uint blocks_per_row = p.n / 128u;
    const uint r = simd_idx / blocks_per_row;
    const uint blk = simd_idx % blocks_per_row;
    if (r >= p.rows) return;

    device const float *raw = scratch + p.aux + ulong(r) * p.n + blk * 128u + lane;
    float4 v(raw[0], raw[32], raw[64], raw[96]);
    mk_h128_simd(v, lane);
    device const half *svh = reinterpret_cast<const device half *>(svh_buf + p.shared_suh_b) + blk * 128u + lane;
    v *= float4(float(svh[0]), float(svh[32]), float(svh[64]), float(svh[96]));
    if (p.flags & MK_EXL3_ROUND_BF16) {
        v = float4(mk_bf16(v.x), mk_bf16(v.y), mk_bf16(v.z), mk_bf16(v.w));
    }
    device float *out = arena + p.y + ulong(p.row0 + r) * p.ys + blk * 128u + lane;
    out[0] = v.x;
    out[32] = v.y;
    out[64] = v.z;
    out[96] = v.w;
}

// Zero-TG register epilogue for gate_up:
// H128(raw_g) * svh_g, H128(raw_u) * svh_u -> optional BF16 -> capped SwiGLU -> optional BF16
// -> either store float to `arena` OR fused `H128(val * down.suh)` -> half `scratch[p.y]` (`MK_EXL3_FUSE_DOWN_ROT`).
// Grid: `rows * top_k * (n / 128) * 32` threads, group size 128.
kernel void mk_exl3_swiglu_rot(device float *arena [[buffer(0)]],
                               device const uchar *shard [[buffer(1)]],
                               device const MKExl3Desc *gate_descs [[buffer(2)]],
                               device const MKExl3Desc *up_descs [[buffer(3)]],
                               device const MKExl3Desc *down_descs [[buffer(4)]],
                               device uchar *scratch [[buffer(5)]],
                               constant MKExl3 &p [[buffer(8)]],
                               uint sgid [[thread_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]]) {
    const uint simd_idx = sgid / 32u;
    const uint blocks_per_slot = p.n / 128u;
    const uint slot_idx = simd_idx / blocks_per_slot;
    const uint blk = simd_idx % blocks_per_slot;
    if (slot_idx >= p.rows * p.top_k) return;

    const uint r = slot_idx / p.top_k;
    const uint slot = slot_idx % p.top_k;
    const uint row = p.row0 + r;
    const uint expert = uint(arena[p.routes + ulong(row) * p.rs + slot]);
    const bool round_bf16 = (p.flags & MK_EXL3_ROUND_BF16) != 0u;
    const bool fuse_down = (p.flags & MK_EXL3_FUSE_DOWN_ROT) != 0u;

    float4 val(0.0f);
    if (expert < p.experts) {
        device const float *rg = reinterpret_cast<const device float *>(scratch) + p.aux + ulong(slot_idx) * p.n + blk * 128u + lane;
        device const float *ru = reinterpret_cast<const device float *>(scratch) + p.aux2 + ulong(slot_idx) * p.n + blk * 128u + lane;
        float4 vg(rg[0], rg[32], rg[64], rg[96]);
        float4 vu(ru[0], ru[32], ru[64], ru[96]);
        mk_h128_simd(vg, lane);
        mk_h128_simd(vu, lane);

        device const half *svh_g = reinterpret_cast<const device half *>(shard + gate_descs[expert].svh_off) + blk * 128u + lane;
        device const half *svh_u = reinterpret_cast<const device half *>(shard + up_descs[expert].svh_off) + blk * 128u + lane;
        vg *= float4(float(svh_g[0]), float(svh_g[32]), float(svh_g[64]), float(svh_g[96]));
        vu *= float4(float(svh_u[0]), float(svh_u[32]), float(svh_u[64]), float(svh_u[96]));

        if (round_bf16) {
            vg = float4(mk_bf16(vg.x), mk_bf16(vg.y), mk_bf16(vg.z), mk_bf16(vg.w));
            vu = float4(mk_bf16(vu.x), mk_bf16(vu.y), mk_bf16(vu.z), mk_bf16(vu.w));
        }

        const float4 sg = float4(
            ((tanh(vg.x / p.gate_cap) * p.gate_cap) * mk_sigmoid(vg.x)) * (tanh(vu.x / p.up_cap) * p.up_cap),
            ((tanh(vg.y / p.gate_cap) * p.gate_cap) * mk_sigmoid(vg.y)) * (tanh(vu.y / p.up_cap) * p.up_cap),
            ((tanh(vg.z / p.gate_cap) * p.gate_cap) * mk_sigmoid(vg.z)) * (tanh(vu.z / p.up_cap) * p.up_cap),
            ((tanh(vg.w / p.gate_cap) * p.gate_cap) * mk_sigmoid(vg.w)) * (tanh(vu.w / p.up_cap) * p.up_cap)
        );
        val = round_bf16 ? float4(mk_bf16(sg.x), mk_bf16(sg.y), mk_bf16(sg.z), mk_bf16(sg.w)) : sg;
    }

    if (fuse_down) {
        float4 rot = float4(0.0f);
        if (expert < p.experts) {
            device const half *suh_d = reinterpret_cast<const device half *>(shard + down_descs[expert].suh_off) + blk * 128u + lane;
            rot = val * float4(float(suh_d[0]), float(suh_d[32]), float(suh_d[64]), float(suh_d[96]));
            mk_h128_simd(rot, lane);
        }
        device half *rot_out = reinterpret_cast<device half *>(scratch) + p.y + ulong(slot_idx) * p.n + blk * 128u + lane;
        rot_out[0] = half(rot.x);
        rot_out[32] = half(rot.y);
        rot_out[64] = half(rot.z);
        rot_out[96] = half(rot.w);
    } else {
        device float *out = arena + p.y + ulong(row) * p.ys + slot * p.n + blk * 128u + lane;
        out[0] = val.x;
        out[32] = val.y;
        out[64] = val.z;
        out[96] = val.w;
    }
}

// Zero-TG register epilogue for expert_down:
// Accumulates H128(raw_d) * svh_d across slots 0..top_k-1 in ascending slot order with router gamma,
// matching `mk_expert_down_simd` rounding order. Grid: `rows * (n / 128) * 32` threads, group size 128.
kernel void mk_exl3_down_combine(device float *arena [[buffer(0)]],
                                 device const uchar *shard [[buffer(1)]],
                                 device const MKExl3Desc *down_descs [[buffer(2)]],
                                 device const float *scratch [[buffer(3)]],
                                 constant MKExl3 &p [[buffer(8)]],
                                 uint sgid [[thread_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    const uint simd_idx = sgid / 32u;
    const uint blocks_per_row = p.n / 128u;
    const uint r = simd_idx / blocks_per_row;
    const uint blk = simd_idx % blocks_per_row;
    if (r >= p.rows) return;

    const uint row = p.row0 + r;
    const bool round_bf16 = (p.flags & MK_EXL3_ROUND_BF16) != 0u;
    device const float *routes = arena + p.routes + ulong(row) * p.rs;

    float4 acc(0.0f);
    for (uint slot = 0u; slot < p.top_k; ++slot) {
        const uint expert = uint(routes[slot]);
        if (expert >= p.experts) continue;
        const float gamma = routes[p.top_k + slot];
        const ulong slot_idx = ulong(r) * p.top_k + slot;
        device const float *rd = scratch + p.aux + slot_idx * p.n + blk * 128u + lane;
        float4 v(rd[0], rd[32], rd[64], rd[96]);
        mk_h128_simd(v, lane);
        device const half *svh = reinterpret_cast<const device half *>(shard + down_descs[expert].svh_off) + blk * 128u + lane;
        v *= float4(float(svh[0]), float(svh[32]), float(svh[64]), float(svh[96]));
        if (round_bf16) v = float4(mk_bf16(v.x), mk_bf16(v.y), mk_bf16(v.z), mk_bf16(v.w));
        acc = fma(v, float4(gamma), acc);
    }

    if (round_bf16) {
        acc = float4(mk_bf16(acc.x), mk_bf16(acc.y), mk_bf16(acc.z), mk_bf16(acc.w));
    }
    device float *out = arena + p.y + ulong(row) * p.ys + blk * 128u + lane;
    out[0] = acc.x;
    out[32] = acc.y;
    out[64] = acc.z;
    out[96] = acc.w;
}
