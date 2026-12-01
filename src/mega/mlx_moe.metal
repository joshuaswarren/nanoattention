// MLX SwitchMLP (affine 4-bit and 8-bit 3D `[experts, out, in]`) routed MoE kernels.
// Row-independent SIMD reductions guarantee 0-ULP `rows = 1` vs `rows = 2..N` bit-exact parity.

// Host mirror: MlxMoeParams in src/mega/gpu.zig (136 bytes).
struct MKMlxMoe {
    ulong w0, s0, b0;
    ulong w1, s1, b1;
    uint rows, row0;
    uint x, xs;
    uint routes, rs;
    uint y, ys;
    uint k, n;
    uint experts, top_k;
    uint bits0, bits1;
    uint group, flags;
    uint sdtype0, bdtype0;
    uint sdtype1, bdtype1;
    float gate_cap, up_cap;
};

constant uint MK_MLX_MOE_ROUND_BF16 = 1u << 0;
constant uint MK_MLX_MOE_INPUT_BF16 = 1u << 1;

inline float mk_mlx_affine_dot(
    device const float *x,
    device const uchar *w, ulong w_off,
    device const uchar *s, ulong s_off, uint sdtype,
    device const uchar *b, ulong b_off, uint bdtype,
    uint bits, uint group, ulong row_idx, uint k, bool input_bf16, uint lane) {
    const uint k_groups = k / group;
    const ulong w_row_base = w_off + row_idx * ((ulong(k) * bits) / 8ul);
    const ulong s_row_base = row_idx * k_groups;
    float acc = 0.0f;
    for (uint g = 0u; g < k_groups; ++g) {
        const uint k0 = g * group;
        const float sc = mk_load(s, s_off, sdtype, s_row_base + g);
        const float bi = mk_load(b, b_off, bdtype, s_row_base + g);
        float gsum = 0.0f;
        float xsum = 0.0f;
        if (bits == 4u && (group & 63u) == 0u) {
            const ulong w_g_base = w_row_base + k0 / 2u;
            for (uint o = lane * 2u; o < group; o += 64u) {
                float x0 = x[k0 + o];
                float x1 = x[k0 + o + 1u];
                if (input_bf16) {
                    x0 = mk_bf16(x0);
                    x1 = mk_bf16(x1);
                }
                const uchar byte = w[w_g_base + o / 2u];
                gsum = fma(x0, float(byte & 0x0Fu), gsum);
                gsum = fma(x1, float(byte >> 4u), gsum);
                xsum += x0 + x1;
            }
        } else {
            for (uint o = lane; o < group; o += 32u) {
                float xv = x[k0 + o];
                if (input_bf16) xv = mk_bf16(xv);
                const uint idx = k0 + o;
                const uchar q = (bits == 8u)
                    ? w[w_row_base + idx]
                    : ((idx & 1u) == 0u ? (w[w_row_base + idx / 2u] & 0x0Fu) : (w[w_row_base + idx / 2u] >> 4u));
                gsum = fma(xv, float(q), gsum);
                xsum += xv;
            }
        }
        acc = fma(gsum, sc, fma(xsum, bi, acc));
    }
    return simd_sum(acc);
}

inline void mk_mlx_affine_dot_pair(
    device const float *x,
    device const uchar *w0, ulong w0_off, device const uchar *s0, ulong s0_off, uint sdtype0,
    device const uchar *b0, ulong b0_off, uint bdtype0,
    device const uchar *w1, ulong w1_off, device const uchar *s1, ulong s1_off, uint sdtype1,
    device const uchar *b1, ulong b1_off, uint bdtype1,
    uint bits, uint group, ulong row_idx, uint k, bool input_bf16, uint lane,
    thread float &out0, thread float &out1) {
    const uint k_groups = k / group;
    const ulong row_bytes = (ulong(k) * bits) / 8ul;
    const ulong w0_row = w0_off + row_idx * row_bytes;
    const ulong w1_row = w1_off + row_idx * row_bytes;
    const ulong s_row_base = row_idx * k_groups;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint g = 0u; g < k_groups; ++g) {
        const uint k0 = g * group;
        const float sc0 = mk_load(s0, s0_off, sdtype0, s_row_base + g);
        const float bi0 = mk_load(b0, b0_off, bdtype0, s_row_base + g);
        const float sc1 = mk_load(s1, s1_off, sdtype1, s_row_base + g);
        const float bi1 = mk_load(b1, b1_off, bdtype1, s_row_base + g);
        float gsum0 = 0.0f;
        float gsum1 = 0.0f;
        float xsum = 0.0f;
        if (bits == 4u && (group & 63u) == 0u) {
            const ulong half_k0 = k0 / 2u;
            for (uint o = lane * 2u; o < group; o += 64u) {
                float x0 = x[k0 + o];
                float x1 = x[k0 + o + 1u];
                if (input_bf16) {
                    x0 = mk_bf16(x0);
                    x1 = mk_bf16(x1);
                }
                const uchar byte0 = w0[w0_row + half_k0 + o / 2u];
                const uchar byte1 = w1[w1_row + half_k0 + o / 2u];
                gsum0 = fma(x0, float(byte0 & 0x0Fu), gsum0);
                gsum0 = fma(x1, float(byte0 >> 4u), gsum0);
                gsum1 = fma(x0, float(byte1 & 0x0Fu), gsum1);
                gsum1 = fma(x1, float(byte1 >> 4u), gsum1);
                xsum += x0 + x1;
            }
        } else {
            for (uint o = lane; o < group; o += 32u) {
                float xv = x[k0 + o];
                if (input_bf16) xv = mk_bf16(xv);
                const uint idx = k0 + o;
                const uchar q0 = (bits == 8u)
                    ? w0[w0_row + idx]
                    : ((idx & 1u) == 0u ? (w0[w0_row + idx / 2u] & 0x0Fu) : (w0[w0_row + idx / 2u] >> 4u));
                const uchar q1 = (bits == 8u)
                    ? w1[w1_row + idx]
                    : ((idx & 1u) == 0u ? (w1[w1_row + idx / 2u] & 0x0Fu) : (w1[w1_row + idx / 2u] >> 4u));
                gsum0 = fma(xv, float(q0), gsum0);
                gsum1 = fma(xv, float(q1), gsum1);
                xsum += xv;
            }
        }
        acc0 = fma(gsum0, sc0, fma(xsum, bi0, acc0));
        acc1 = fma(gsum1, sc1, fma(xsum, bi1, acc1));
    }
    out0 = simd_sum(acc0);
    out1 = simd_sum(acc1);
}

// 1 SIMD per (r, slot, j) across arbitrary rows >= 1; grid = rows * top_k * n * 32, group = 128.
kernel void mk_mlx_expert_gate_up_swiglu(
    device float *arena [[buffer(0)]],
    device const uchar *gate_w [[buffer(1)]],
    device const uchar *gate_s [[buffer(2)]],
    device const uchar *gate_b [[buffer(3)]],
    device const uchar *up_w [[buffer(4)]],
    device const uchar *up_s [[buffer(5)]],
    device const uchar *up_b [[buffer(6)]],
    constant MKMlxMoe &p [[buffer(8)]],
    uint gid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint simd_idx = gid / 32u;
    const uint total = p.rows * p.top_k * p.n;
    if (simd_idx >= total) return;

    const uint r = simd_idx / (p.top_k * p.n);
    const uint rem = simd_idx % (p.top_k * p.n);
    const uint slot = rem / p.n;
    const uint j = rem % p.n;
    const uint row = p.row0 + r;

    const uint expert = uint(arena[p.routes + ulong(row) * p.rs + slot]);
    const bool round_bf16 = (p.flags & MK_MLX_MOE_ROUND_BF16) != 0u;
    const bool input_bf16 = (p.flags & MK_MLX_MOE_INPUT_BF16) != 0u;

    if (expert >= p.experts) {
        if (lane == 0u) arena[p.y + ulong(row) * p.ys + ulong(slot) * p.n + j] = 0.0f;
        return;
    }

    device const float *x = arena + p.x + ulong(row) * p.xs;
    const ulong row_idx = ulong(expert) * p.n + j;
    float gate = 0.0f, up = 0.0f;
    if (p.bits0 == p.bits1) {
        mk_mlx_affine_dot_pair(
            x,
            gate_w, p.w0, gate_s, p.s0, p.sdtype0, gate_b, p.b0, p.bdtype0,
            up_w, p.w1, up_s, p.s1, p.sdtype1, up_b, p.b1, p.bdtype1,
            p.bits0, p.group, row_idx, p.k, input_bf16, lane, gate, up);
    } else {
        gate = mk_mlx_affine_dot(x, gate_w, p.w0, gate_s, p.s0, p.sdtype0, gate_b, p.b0, p.bdtype0, p.bits0, p.group, row_idx, p.k, input_bf16, lane);
        up = mk_mlx_affine_dot(x, up_w, p.w1, up_s, p.s1, p.sdtype1, up_b, p.b1, p.bdtype1, p.bits1, p.group, row_idx, p.k, input_bf16, lane);
    }

    if (lane == 0u) {
        if (round_bf16) {
            gate = mk_bf16(gate);
            up = mk_bf16(up);
        }
        float val = ((tanh(gate / p.gate_cap) * p.gate_cap) * mk_sigmoid(gate)) * (tanh(up / p.up_cap) * p.up_cap);
        if (round_bf16) val = mk_bf16(val);
        arena[p.y + ulong(row) * p.ys + ulong(slot) * p.n + j] = val;
    }
}

// 1 SIMD per (r, j) iterating ascending slot = 0..top_k-1; grid = rows * n * 32, group = 128.
kernel void mk_mlx_expert_down_combine(
    device float *arena [[buffer(0)]],
    device const uchar *down_w [[buffer(1)]],
    device const uchar *down_s [[buffer(2)]],
    device const uchar *down_b [[buffer(3)]],
    constant MKMlxMoe &p [[buffer(8)]],
    uint gid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint simd_idx = gid / 32u;
    const uint total = p.rows * p.n;
    if (simd_idx >= total) return;

    const uint r = simd_idx / p.n;
    const uint j = simd_idx % p.n;
    const uint row = p.row0 + r;
    const bool round_bf16 = (p.flags & MK_MLX_MOE_ROUND_BF16) != 0u;
    const bool input_bf16 = (p.flags & MK_MLX_MOE_INPUT_BF16) != 0u;
    device const float *routes = arena + p.routes + ulong(row) * p.rs;

    float acc = 0.0f;
    for (uint slot = 0u; slot < p.top_k; ++slot) {
        const uint expert = uint(routes[slot]);
        if (expert >= p.experts) continue;
        const float gamma = routes[p.top_k + slot];
        device const float *x = arena + p.x + ulong(row) * p.xs + ulong(slot) * p.k;
        float dot = mk_mlx_affine_dot(
            x, down_w, p.w0, down_s, p.s0, p.sdtype0, down_b, p.b0, p.bdtype0,
            p.bits0, p.group, ulong(expert) * p.n + j, p.k, input_bf16, lane);
        if (lane == 0u) {
            if (round_bf16) dot = mk_bf16(dot);
            acc = fma(dot, gamma, acc);
        }
    }
    if (lane == 0u) {
        arena[p.y + ulong(row) * p.ys + j] = round_bf16 ? mk_bf16(acc) : acc;
    }
}
