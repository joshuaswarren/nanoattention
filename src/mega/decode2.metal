// ===== decode climb 2 (c2-decode): single-row decode variants, each behind a knob
// whose default leaves the reference schedule unchanged. Every kernel here
// reproduces the per-row expression trees of the kernels it replaces
// (kernels.metal, fused.metal, decode.metal) bit for bit; kernel_tests.zig
// checks each against its reference dispatch sequence.

// An empty launch, for measuring dispatch and barrier cost (nano d2-probe).
kernel void mk_d2_empty(device float *arena [[buffer(0)]], constant MK &p [[buffer(8)]],
                        uint i [[thread_position_in_grid]]) {
    if (p.flags == 0xffffffffu && i == 0) arena[0] = 1.0f;
}

// ---- gated pre-encoded decode (knob d2_gate) ----
// The token arrives packed with a generation number in one word, written by the
// host after the previous token was read back: gate[0] = gen << 20 | token.
// mk_d2_gate_packed holds the command buffer until it is written: one thread
// spins until gate[0] carries generation p.every, at most p.n iterations, and
// records the iterations in gate[2]. It touches nothing else, so no result
// depends on it; a gate that gives up early costs a recomputation (below).
// mk_d2_embed_gated is mk_embed with the token taken from that word; if the
// word does not carry the expected generation (the gate gave up first) every
// output is NaN, so the forward's argmax returns the non-finite sentinel, and
// gate[1] is set so the host knows to recompute the token synchronously.
// Pass `arena` so Metal tracks the RAW hazard against the previous forward's
// argmax write instead of scheduling the next gate's spin loop alongside it.
kernel void mk_d2_gate_packed(device atomic_uint *gate [[buffer(0)]],
                              device const uint *arena [[buffer(1)]],
                              constant MK &p [[buffer(8)]],
                              uint i [[thread_position_in_grid]]) {
    if (i != 0) return;
    uint it = 0;
    if (p.flags == 0xffffffffu) it += arena[0];
    for (; it < p.n; ++it)
        if ((atomic_load_explicit(gate, memory_order_relaxed) >> 20) == p.every) break;
    atomic_store_explicit(gate + 2, it, memory_order_relaxed);
}
kernel void mk_d2_embed_gated(device const uchar *w [[buffer(0)]], device const uchar *s [[buffer(1)]],
                              device const uchar *b [[buffer(2)]], device float *arena [[buffer(3)]],
                              device atomic_uint *gate [[buffer(4)]],
                              constant MK &p [[buffer(8)]], uint i [[thread_position_in_grid]]) {
    uint r = i / p.n, c = i % p.n;
    if (r >= p.rows) return;
    uint row = p.row0 + r;
    uint word = atomic_load_explicit(gate, memory_order_relaxed);
    if ((word >> 20) != p.every) {
        if (c == 0) atomic_store_explicit(gate + 1, 1u, memory_order_relaxed);
        arena[p.y + row * p.ys + c] = NAN;
        return;
    }
    uint token = word & 0xfffffu;
    ulong index = ulong(token) * p.n + c;
    float v;
    if (p.bits == 0) v = mk_load(w, p.w, p.dtype, index);
    else {
        ulong group = index / p.group;
        float scale = mk_load(s, p.s, p.sdtype, group), bias = mk_load(b, p.b, p.bdtype, group);
        float code = mk_code(w, p.w, p.bits, index);
        if (p.flags & MK_ROUND_BF16) v = mk_bf16(mk_bf16(scale * code) + bias);
        else v = scale * code + bias;
    }
    arena[p.y + row * p.ys + c] = v;
}

// ---- sandwich norm with operands held in registers (knob d2_norm_regs) ----
// mk_norm_add_norm for n <= 4 * threads (one word group per thread): each thread
// loads its y, r and both weights once, keeps r in registers for the second
// norm and the output (mk_norm_add_norm stores r and reads it back), and writes
// r and out once. Vectorized loads/stores and separate partial arrays cut
// barriers from 8 to 4 while preserving bit-identical reductions.
kernel void mk_d2_norm_add_norm(device const uchar *w [[buffer(0)]], device float *arena [[buffer(1)]],
                                constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                uint lid [[thread_position_in_threadgroup]], uint tg [[threads_per_threadgroup]],
                                uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial1[33], partial2[33];
    if (tgid >= p.rows) return;
    uint row = p.row0 + tgid;
    ulong yoff = ulong(p.x) + ulong(row) * p.xs;
    ulong roff = ulong(p.y) + ulong(row) * p.ys;
    ulong ooff = ulong(p.z) + ulong(row) * p.zs;
    device const float *y = arena + yoff;
    device float *res = arena + roff;
    device float *out = arena + ooff;
    uint base = lid * 4u;
    bool vec4 = base + 4u <= p.n;
    float yv[4], rv[4], w0[4], w1[4];
    if (vec4 && (yoff & 3u) == 0u) {
        float4 vy = *(device const float4 *)(y + base);
        yv[0] = vy.x; yv[1] = vy.y; yv[2] = vy.z; yv[3] = vy.w;
    } else {
        for (uint j = 0; j < 4u; ++j) if (base + j < p.n) yv[j] = y[base + j];
    }
    if (vec4 && (roff & 3u) == 0u) {
        float4 vr = *(device const float4 *)(res + base);
        rv[0] = vr.x; rv[1] = vr.y; rv[2] = vr.z; rv[3] = vr.w;
    } else {
        for (uint j = 0; j < 4u; ++j) if (base + j < p.n) rv[j] = res[base + j];
    }
    if (vec4 && p.dtype == 2u && (p.w & 1u) == 0u) {
        ushort4 wh = ushort4(*(device const packed_ushort4 *)(w + p.w + ulong(base) * 2ul));
        w0[0] = as_type<float>(uint(wh.x) << 16);
        w0[1] = as_type<float>(uint(wh.y) << 16);
        w0[2] = as_type<float>(uint(wh.z) << 16);
        w0[3] = as_type<float>(uint(wh.w) << 16);
    } else {
        for (uint j = 0; j < 4u; ++j) if (base + j < p.n) w0[j] = mk_load(w, p.w, p.dtype, base + j);
    }
    if (vec4 && p.sdtype == 2u && (p.s & 1u) == 0u) {
        ushort4 wh = ushort4(*(device const packed_ushort4 *)(w + p.s + ulong(base) * 2ul));
        w1[0] = as_type<float>(uint(wh.x) << 16);
        w1[1] = as_type<float>(uint(wh.y) << 16);
        w1[2] = as_type<float>(uint(wh.z) << 16);
        w1[3] = as_type<float>(uint(wh.w) << 16);
    } else {
        for (uint j = 0; j < 4u; ++j) if (base + j < p.n) w1[j] = mk_load(w, p.s, p.sdtype, base + j);
    }
    float acc = 0;
    for (uint j = 0; j < 4u; ++j) if (base + j < p.n) { float v = yv[j]; acc += v * v; }
    uint nsimds = (tg + 31u) / 32u;
    acc = simd_sum(acc);
    if (lane == 0) partial1[simd] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0) {
        acc = simd_sum(lane < nsimds ? partial1[lane] : 0.0f);
        if (lane == 0) partial1[32] = metal::precise::rsqrt(acc / float(p.n) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = partial1[32];
    acc = 0;
    for (uint j = 0; j < 4u; ++j) if (base + j < p.n) {
        float v = yv[j] * inv;
        float t = w0[j] * v;
        float r = p.kind == 0 ? rv[j] + t : t + rv[j];
        rv[j] = r;
        acc += r * r;
    }
    acc = simd_sum(acc);
    if (lane == 0) partial2[simd] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0) {
        acc = simd_sum(lane < nsimds ? partial2[lane] : 0.0f);
        if (lane == 0) partial2[32] = metal::precise::rsqrt(acc / float(p.n) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv2 = partial2[32];
    if (vec4 && (roff & 3u) == 0u) {
        *(device float4 *)(res + base) = float4(rv[0], rv[1], rv[2], rv[3]);
    } else {
        for (uint j = 0; j < 4u; ++j) if (base + j < p.n) res[base + j] = rv[j];
    }
    if (vec4 && (ooff & 3u) == 0u) {
        *(device float4 *)(out + base) = float4(w1[0] * (rv[0] * inv2), w1[1] * (rv[1] * inv2),
                                                w1[2] * (rv[2] * inv2), w1[3] * (rv[3] * inv2));
    } else {
        for (uint j = 0; j < 4u; ++j) if (base + j < p.n) {
            float v = rv[j] * inv2;
            out[base + j] = w1[j] * v;
        }
    }
}

// ---- bit-exact Q4 linear for K=2048, group=64, BF16 s/b (+ fused argmax stage 1) ----
template <uint R>
inline void mk_q4_static_2048_eval(device const uchar *wb, device const uchar *sb, device const uchar *bb,
                                   device const float *arena, constant MK &p, uint first, uint lane,
                                   thread float (&v_out)[R]) {
    ulong xoff = ulong(p.x) + ulong(p.row0) * p.xs;
    bool aligned_x = (xoff & 3u) == 0u;
    bool even_s = (p.s & 1ul) == 0ul, even_b = (p.b & 1ul) == 0ul;
    float acc[R];
    for (uint r = 0; r < R; ++r) acc[r] = 0;
    for (uint seg = lane; seg < 128u; seg += 32u) {
        float xv[16];
        device const float *xp = arena + xoff + seg * 16u;
        float xsum = aligned_x ? mk_q4_load_aligned(xp, xv) : mk_q4_load(xp, xv);
        for (uint r = 0; r < R; ++r) {
            uint row = first + r;
            if (row >= p.m) continue;
            ushort4 hw = mk_q4_hwords(wb, p.w, ulong(row) * 1024ul + ulong(seg) * 8ul);
            ulong group = ulong(row) * 32ul + (seg >> 2);
            float scale = mk_bf16_load(sb, p.s, even_s, group);
            float bias = mk_bf16_load(bb, p.b, even_b, group);
            acc[r] += scale * mk_q4_dot4(xv, hw) + xsum * bias;
        }
    }
    for (uint r = 0; r < R; ++r) v_out[r] = simd_sum(acc[r]);
}
kernel void mk_linear_q4_static_2048_r4(device const uchar *w [[buffer(0)]], device const uchar *s [[buffer(1)]],
                                       device const uchar *b [[buffer(2)]], device float *arena [[buffer(3)]],
                                       constant MK &p [[buffer(8)]], uint gid [[thread_position_in_grid]],
                                       uint lane [[thread_index_in_simdgroup]]) {
    uint first = (gid / 32u) * 4u;
    if (first >= p.m) return;
    float v[4];
    mk_q4_static_2048_eval<4u>(w, s, b, arena, p, first, lane, v);
    if (lane == 0) {
        device float *out = arena + p.y + ulong(p.row0) * p.ys;
        for (uint r = 0; r < 4u; ++r) if (first + r < p.m) out[first + r] = v[r];
    }
}
template <uint R>
inline void mk_q4_static_2048_argmax_impl(device const uchar *w, device const uchar *s, device const uchar *b,
                                          device float *arena, device float *P, constant MK &p,
                                          uint tgid, uint simd, uint lane,
                                          threadgroup float *tg_v, threadgroup uint *tg_i, threadgroup uint *tg_b) {
    uint first = (tgid * 8u + simd) * R;
    float best = -INFINITY;
    uint idx = 0xffffffffu, inv = 0u;
    if (first < p.m) {
        float v[R];
        mk_q4_static_2048_eval<R>(w, s, b, arena, p, first, lane, v);
        if (lane == 0) {
            device float *out = arena + p.y + ulong(p.row0) * p.ys;
            for (uint r = 0; r < R; ++r) {
                uint row = first + r;
                if (row >= p.m) break;
                float vr = v[r];
                out[row] = vr;
                inv |= isfinite(vr) ? 0u : 1u;
                if (vr > best) { best = vr; idx = row; }
            }
        }
    }
    if (lane == 0) {
        tg_v[simd] = best;
        tg_i[simd] = idx;
        tg_b[simd] = inv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0) {
        float lv = lane < 8u ? tg_v[lane] : -INFINITY;
        uint li = lane < 8u ? tg_i[lane] : 0xffffffffu;
        uint lb = lane < 8u ? tg_b[lane] : 0u;
        float top = simd_max(lv);
        uint winner = simd_min(lv == top ? li : 0xffffffffu);
        uint any_bad = simd_max(lb);
        if (lane == 0) {
            device float *o = P + ulong(tgid) * 3ul;
            o[0] = top;
            o[1] = as_type<float>(winner);
            o[2] = as_type<float>(any_bad);
        }
    }
}
kernel void mk_linear_q4_static_2048_r2_argmax(device const uchar *w [[buffer(0)]], device const uchar *s [[buffer(1)]],
                                              device const uchar *b [[buffer(2)]], device float *arena [[buffer(3)]],
                                              device float *P [[buffer(4)]], constant MK &p [[buffer(8)]],
                                              uint tgid [[threadgroup_position_in_grid]],
                                              uint simd [[simdgroup_index_in_threadgroup]],
                                              uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tg_v[8];
    threadgroup uint tg_i[8], tg_b[8];
    mk_q4_static_2048_argmax_impl<2u>(w, s, b, arena, P, p, tgid, simd, lane, tg_v, tg_i, tg_b);
}
kernel void mk_linear_q4_static_2048_r4_argmax(device const uchar *w [[buffer(0)]], device const uchar *s [[buffer(1)]],
                                              device const uchar *b [[buffer(2)]], device float *arena [[buffer(3)]],
                                              device float *P [[buffer(4)]], constant MK &p [[buffer(8)]],
                                              uint tgid [[threadgroup_position_in_grid]],
                                              uint simd [[simdgroup_index_in_threadgroup]],
                                              uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tg_v[8];
    threadgroup uint tg_i[8], tg_b[8];
    mk_q4_static_2048_argmax_impl<4u>(w, s, b, arena, P, p, tgid, simd, lane, tg_v, tg_i, tg_b);
}
