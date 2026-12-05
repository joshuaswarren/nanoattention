// Qwen4-MoE kernels: per-group RMSNorm, GatedResidual hyper-connections + stream-mean
// capture, SplitMix64 PLE hashing + gated dilated conv1d, FP32 top-k softmax routing +
// 3D MLX affine Q4 MoE, QSA block-sparse attention, and deferred-commit GDN tape.

// ---- Per-group RMSNorm ------------------------------------------------------
// Group g (0..heads-1) of width p.n uses weight slice w[g * p.n + col].
kernel void mk_rmsnorm_per_group(device const uchar *w [[buffer(0)]], device float *arena [[buffer(1)]],
                                 constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                 uint lid [[thread_position_in_threadgroup]], uint tg [[threads_per_threadgroup]],
                                 uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[33];
    uint r = tgid / p.heads, g = tgid % p.heads;
    if (r >= p.rows) return;
    uint row = p.row0 + r;
    device const float *x = arena + p.x + ulong(row) * p.xs + ulong(g) * p.n;
    device float *y = arena + p.y + ulong(row) * p.ys + ulong(g) * p.n;
    float inv = mk_inv_rms(x, p.n, p.eps, lid, tg, simd, lane, partial);
    ulong w_base = ulong(g) * p.n;
    for (uint base = lid * 4u; base < p.n; base += tg * 4u)
        for (uint j = 0; j < 4u; ++j) if (base + j < p.n) {
            float v = x[base + j] * inv;
            if (p.flags & MK_ROUND_BF16) v = mk_bf16(v);
            float res = (p.flags & MK_HAS_WEIGHT) ? mk_load(w, p.w, p.dtype, w_base + base + j) * v : v;
            y[base + j] = (p.flags & MK_ROUND_OUT) ? mk_bf16(res) : res;
        }
}

// ---- Universal Aligned Load Helpers -----------------------------------------
// Guarantees coalesced aligned loads across arbitrary safetensors byte offsets.
inline uint mk_load_u32_any(device const uchar *base, ulong addr) {
    const uint rem = uint(addr & 3ul);
    const ulong idx = addr >> 2ul;
    const device uint *p = reinterpret_cast<const device uint *>(base);
    const uint a = p[idx];
    if (rem == 0u) return a;
    const uint b = p[idx + 1ul];
    const uint sh = rem << 3u;
    return (a >> sh) | (b << (32u - sh));
}

inline ushort mk_load_u16_any(device const uchar *base, ulong addr) {
    const uint rem = uint(addr & 3ul);
    const ulong idx = addr >> 2ul;
    const device uint *p = reinterpret_cast<const device uint *>(base);
    const uint a = p[idx];
    if (rem <= 2u) return ushort(a >> (rem << 3u));
    const uint b = p[idx + 1ul];
    return ushort((a >> 24u) | ((b & 0xffu) << 8u));
}

inline float mk_load_bf16_any(device const uchar *base, ulong addr) {
    return as_type<float>(uint(mk_load_u16_any(base, addr)) << 16u);
}

inline float mk_load_bf16_u(device const uchar *base, ulong off) {
    const ushort u = ((off & 1ul) == 0ul)
        ? *reinterpret_cast<const device ushort *>(base + off)
        : (ushort(base[off]) | (ushort(base[off + 1ul]) << 8u));
    return as_type<float>(uint(u) << 16u);
}

inline float mk_load_bf16_al2(device const uchar *base, ulong off) {
    return as_type<float>(uint(*reinterpret_cast<const device ushort *>(base + off)) << 16u);
}

inline float mk_load_sb_any(device const uchar *base, ulong off, uint dtype, ulong idx) {
    return (dtype == 2u) ? mk_load_bf16_any(base, off + idx * 2ul) : mk_load(base, off, dtype, idx);
}

inline uint2 mk_load_u2_any(device const uchar *base, ulong addr) {
    const uint rem = uint(addr & 7ul);
    const ulong idx = addr >> 3ul;
    const device ulong *p = reinterpret_cast<const device ulong *>(base);
    ulong a = p[idx];
    if (rem != 0u) {
        const uint sh = rem << 3u;
        a = (a >> sh) | (p[idx + 1ul] << (64u - sh));
    }
    return as_type<uint2>(a);
}

inline uint4 mk_load_u4_any(device const uchar *base, ulong addr) {
    const uint rem = uint(addr & 7ul);
    const ulong idx = addr >> 3ul;
    const device ulong *p = reinterpret_cast<const device ulong *>(base);
    const ulong a0 = p[idx];
    const ulong a1 = p[idx + 1ul];
    if (rem == 0u) return as_type<uint4>(ulong2(a0, a1));
    const ulong a2 = p[idx + 2ul];
    const uint sh = rem << 3u;
    const uint rsh = 64u - sh;
    return as_type<uint4>(ulong2((a0 >> sh) | (a1 << rsh), (a1 >> sh) | (a2 << rsh)));
}

inline uint2 mk_load_u2_hoist(const device ulong *p, ulong addr, uint rem, uint sh, uint rsh) {
    const ulong idx = addr >> 3ul;
    ulong a = p[idx];
    if (rem != 0u) a = (a >> sh) | (p[idx + 1ul] << rsh);
    return as_type<uint2>(a);
}

inline uint4 mk_load_u4_hoist(const device ulong *p, ulong addr, uint rem, uint sh, uint rsh) {
    const ulong idx = addr >> 3ul;
    const ulong a0 = p[idx];
    const ulong a1 = p[idx + 1ul];
    if (rem == 0u) return as_type<uint4>(ulong2(a0, a1));
    const ulong a2 = p[idx + 2ul];
    return as_type<uint4>(ulong2((a0 >> sh) | (a1 << rsh), (a1 >> sh) | (a2 << rsh)));
}

inline void mk_unpack_u32_h4(threadgroup half4 *wd, uint w, half sc, half bi) {
    const half sc_hi = sc * half(0.0625f);
    const uint b0 = w & 0xffu, b1 = (w >> 8u) & 0xffu, b2 = (w >> 16u) & 0xffu, b3 = w >> 24u;
    wd[0] = half4(fma(half(b0 & 0x0fu), sc, bi), fma(half(b0 & 0xf0u), sc_hi, bi),
                  fma(half(b1 & 0x0fu), sc, bi), fma(half(b1 & 0xf0u), sc_hi, bi));
    wd[1] = half4(fma(half(b2 & 0x0fu), sc, bi), fma(half(b2 & 0xf0u), sc_hi, bi),
                  fma(half(b3 & 0x0fu), sc, bi), fma(half(b3 & 0xf0u), sc_hi, bi));
}

inline float4 mk_load4(device const uchar *w, ulong off, uint dtype, ulong base) {
    if (dtype == 2u) {
        const uint2 u = mk_load_u2_any(w, off + base * 2ul);
        return float4(as_type<float>((u.x & 0xffffu) << 16u), as_type<float>(u.x & 0xffff0000u),
                      as_type<float>((u.y & 0xffffu) << 16u), as_type<float>(u.y & 0xffff0000u));
    }
    if (dtype == 0u) {
        return as_type<float4>(mk_load_u4_any(w, off + base * 4ul));
    }
    const uint2 u = mk_load_u2_any(w, off + base * 2ul);
    return float4(as_type<half4>(u));
}

kernel void mk_rmsnorm_per_group_vec(device const uchar *w [[buffer(0)]], device float *arena [[buffer(1)]],
                                     constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                     uint lid [[thread_position_in_threadgroup]], uint tg [[threads_per_threadgroup]],
                                     uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[33];
    uint r = tgid / p.heads, g = tgid % p.heads;
    if (r >= p.rows) return;
    uint row = p.row0 + r;
    const uint n4 = p.n / 4u;
    device const float4 *xp = (device const float4 *)(arena + p.x + ulong(row) * p.xs + ulong(g) * p.n);
    device float4 *yp = (device float4 *)(arena + p.y + ulong(row) * p.ys + ulong(g) * p.n);
    float4 xv[4];
    float acc = 0.0f;
    for (uint k = 0u; k < 4u; ++k) {
        uint idx = lid + k * tg;
        float4 v = (idx < n4) ? xp[idx] : float4(0.0f);
        xv[k] = v;
        acc += dot(v, v);
    }
    uint nsimds = (tg + 31u) / 32u;
    acc = simd_sum(acc);
    if (lane == 0u) partial[simd] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u) {
        float tot = simd_sum(lane < nsimds ? partial[lane] : 0.0f);
        if (lane == 0u) partial[32] = metal::precise::rsqrt(tot / float(p.n) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = partial[32];
    for (uint k = 0u; k < 4u; ++k) {
        uint idx = lid + k * tg;
        if (idx >= n4) break;
        float4 v = xv[k] * inv;
        if (p.flags & MK_ROUND_BF16) {
            for (uint j = 0; j < 4u; ++j) v[j] = mk_bf16(v[j]);
        }
        if (p.flags & MK_HAS_WEIGHT) {
            ulong base = ulong(g) * p.n + ulong(idx) * 4u;
            v *= mk_load4(w, p.w, p.dtype, base);
        }
        if (p.flags & MK_ROUND_OUT) {
            for (uint j = 0; j < 4u; ++j) v[j] = mk_bf16(v[j]);
        }
        yp[idx] = v;
    }
}

// ---- Hyper-Connections + Stream-Mean Capture --------------------------------
// Tiles [rows, H] -> [rows, streams * H]; p.n = H, p.heads = streams.
kernel void mk_hyper_init(device float *arena [[buffer(0)]], constant MK &p [[buffer(8)]],
                          uint gid [[thread_position_in_grid]]) {
    uint total_w = p.heads * p.n;
    if (gid >= p.rows * total_w) return;
    uint r = gid / total_w, idx = gid % total_w, c = idx % p.n;
    uint row = p.row0 + r;
    arena[p.y + ulong(row) * p.ys + idx] = arena[p.x + ulong(row) * p.xs + c];
}

// out[:low_width] = silu(down / streams), out[low_width..] = 2 * sigmoid(down / streams).
// p.m = low_width, p.n = total_width, p.heads = streams.
kernel void mk_hyper_low_gate(device float *arena [[buffer(0)]], constant MK &p [[buffer(8)]],
                              uint gid [[thread_position_in_grid]]) {
    if (gid >= p.rows * p.n) return;
    uint r = gid / p.n, c = gid % p.n;
    uint row = p.row0 + r;
    float v = arena[p.x + ulong(row) * p.xs + c] / float(p.heads);
    float res = (c < p.m) ? (v * mk_sigmoid(v)) : (2.0f * mk_sigmoid(v));
    arena[p.y + ulong(row) * p.ys + c] = res;
}

// out[c] = mean_s(normed[s*H + c] * sigmoid(gate[s*H + c])); p.n = H, p.heads = streams.
kernel void mk_hyper_mix(device float *arena [[buffer(0)]], constant MK &p [[buffer(8)]],
                         uint gid [[thread_position_in_grid]]) {
    if (gid >= p.rows * p.n) return;
    uint r = gid / p.n, c = gid % p.n;
    uint row = p.row0 + r;
    device const float *np = arena + p.x + ulong(row) * p.xs + c;
    device const float *gp = arena + p.y + ulong(row) * p.ys + c;
    float acc = 0.0f;
    for (uint s = 0; s < p.heads; ++s) {
        acc += np[ulong(s) * p.n] * mk_sigmoid(gp[ulong(s) * p.n]);
    }
    arena[p.z + ulong(row) * p.zs + c] = acc / float(p.heads);
}

kernel void mk_hyper_mix_vec4(device float *arena [[buffer(0)]], constant MK &p [[buffer(8)]],
                              uint gid [[thread_position_in_grid]]) {
    uint nw = p.n / 4u;
    if (gid >= p.rows * nw) return;
    uint r = gid / nw, q = gid % nw;
    uint row = p.row0 + r;
    device const float4 *np = (device const float4 *)(arena + p.x + ulong(row) * p.xs) + q;
    device const float4 *gp = (device const float4 *)(arena + p.y + ulong(row) * p.ys) + q;
    float4 acc = float4(0.0f);
    for (uint s = 0; s < p.heads; ++s) {
        float4 nv = np[ulong(s) * nw];
        float4 gv = gp[ulong(s) * nw];
        float4 sig = float4(mk_sigmoid(gv.x), mk_sigmoid(gv.y), mk_sigmoid(gv.z), mk_sigmoid(gv.w));
        acc += nv * sig;
    }
    ((device float4 *)(arena + p.z + ulong(row) * p.zs))[q] = acc / float(p.heads);
}

// In-place: streams[s*H + c] += branch[c] * inject[s]; p.n = H, p.heads = streams.
kernel void mk_hyper_combine(device float *arena [[buffer(0)]], constant MK &p [[buffer(8)]],
                             uint gid [[thread_position_in_grid]]) {
    uint total_w = p.heads * p.n;
    if (gid >= p.rows * total_w) return;
    uint r = gid / total_w, idx = gid % total_w;
    uint s = idx / p.n, c = idx % p.n;
    uint row = p.row0 + r;
    arena[p.z + ulong(row) * p.zs + idx] += arena[p.x + ulong(row) * p.xs + c] * arena[p.y + ulong(row) * p.ys + s];
}

kernel void mk_hyper_combine_vec4(device float *arena [[buffer(0)]], constant MK &p [[buffer(8)]],
                                  uint gid [[thread_position_in_grid]]) {
    uint nw = p.n / 4u;
    uint total_q = p.heads * nw;
    if (gid >= p.rows * total_q) return;
    uint r = gid / total_q, qidx = gid % total_q;
    uint s = qidx / nw, q = qidx % nw;
    uint row = p.row0 + r;
    float inj = arena[p.y + ulong(row) * p.ys + s];
    float4 bv = ((device const float4 *)(arena + p.x + ulong(row) * p.xs))[q];
    ((device float4 *)(arena + p.z + ulong(row) * p.zs))[qidx] += bv * inj;
}

// Averages `p.heads` streams of width `p.n` from arena row `p.pos + r` into dst row `p.row0 + r`.
kernel void mk_stream_mean_capture(device const float *arena [[buffer(0)]], device float *dst [[buffer(1)]],
                                   constant MK &p [[buffer(8)]], uint gid [[thread_position_in_grid]]) {
    if (gid >= p.rows * p.n) return;
    uint r = gid / p.n, c = gid % p.n;
    device const float *src = arena + p.x + ulong(p.pos + r) * p.xs + c;
    float acc = 0.0f;
    for (uint s = 0; s < p.heads; ++s) acc += src[ulong(s) * p.n];
    dst[ulong(p.row0 + r) * p.ys + p.y + c] = acc / float(p.heads);
}

// Copies `p.n` float4 elements per row from arena row `p.pos + r` into dst row `p.row0 + r`.
kernel void mk_capture_vec4(device const float *arena [[buffer(0)]], device float *dst [[buffer(1)]],
                            constant MK &p [[buffer(8)]], uint gid [[thread_position_in_grid]]) {
    if (gid >= p.rows * p.n) return;
    uint r = gid / p.n, c4 = gid % p.n;
    device const float4 *src = reinterpret_cast<device const float4 *>(arena + p.x + ulong(p.pos + r) * p.xs);
    device float4 *out = reinterpret_cast<device float4 *>(dst + ulong(p.row0 + r) * p.ys + p.y);
    out[c4] = src[c4];
}

// ---- PLE N-Gram Hashing & Gated Dilated Conv -------------------------------
inline uint ple_token_at(device const float *arena, constant MK &p, device const float *history,
                         long abs_pos, uint eos) {
    if (abs_pos < 0) return eos;
    long batch_start = long(p.pos) + long(p.row0);
    if (abs_pos >= batch_start) {
        return as_type<uint>(arena[p.x + ulong(abs_pos - long(p.pos)) * p.xs]);
    }
    return as_type<uint>(history[ulong(abs_pos) % p.capacity]);
}

// Computes exact SplitMix64 n-gram table indices for each new row and writes tokens to history.
// meta layout at byte offset p.w: [u64 mults[ngram_size]] followed by [u32 head_vocabs[out_heads]].
// p.n = ngram_size, p.m = heads_per_ngram, p.heads = out_heads, p.dim = eos_token.
kernel void mk_ple_hash(device float *arena [[buffer(0)]], device float *history [[buffer(1)]],
                        device const uchar *meta [[buffer(2)]], constant MK &p [[buffer(8)]],
                        uint gid [[thread_position_in_grid]]) {
    if (gid >= p.rows) return;
    uint row = p.row0 + gid;
    long abs_pos = long(p.pos) + long(row);
    uint tok0 = as_type<uint>(arena[p.x + ulong(row) * p.xs]);
    history[ulong(abs_pos) % p.capacity] = as_type<float>(tok0);

    device const ulong *mults = (device const ulong *)(meta + p.w);
    device const uint *vocabs = (device const uint *)(meta + p.w + ulong(p.n) * 8ul);

    uint prev_tok = tok0;
    ulong mixed = ulong(tok0) * mults[0];
    for (uint s = 1; s < p.n; ++s) {
        uint ts;
        if (s == 1u) {
            ts = ple_token_at(arena, p, history, abs_pos - 1, p.dim);
        } else {
            uint older = ple_token_at(arena, p, history, abs_pos - long(s), p.dim);
            ts = (prev_tok == p.dim) ? p.dim : older;
        }
        prev_tok = ts;
        mixed ^= ulong(ts) * mults[s];
        uint base_h = (s - 1u) * p.m;
        for (uint k = 0; k < p.m; ++k) {
            uint h = base_h + k;
            uint row_id = uint(mixed % ulong(vocabs[h]));
            arena[p.y + ulong(row) * p.ys + h] = as_type<float>(row_id);
        }
    }
}

// Phase 1 of ple_gate_conv: per-(row, stream) RMSNorm(key), RMSNorm(streams), signed-sqrt-sigmoid gate,
// in-place `streams += gated`, and RMSNorm(gated) -> conv_ring[abs_pos % capacity].
// Buffers: 0=arena, 1=conv_ring, 2=norm_key, 3=norm_query, 4=norm_conv.
// p.x/xs=key, p.y/ys=value, p.z/zs=streams; p.w/dtype=nk, p.s/sdtype=nq, p.b/bdtype=nc;
// p.heads=stream_count, p.dim=H, p.capacity=ring_cap, p.eps=eps.
kernel void mk_ple_gate_prep(device float *arena [[buffer(0)]], device float *conv_ring [[buffer(1)]],
                             device const uchar *nk_w [[buffer(2)]], device const uchar *nq_w [[buffer(3)]],
                             device const uchar *nc_w [[buffer(4)]], constant MK &p [[buffer(8)]],
                             uint tgid [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]],
                             uint tg [[threads_per_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[33];
    uint r = tgid / p.heads, s = tgid % p.heads;
    if (r >= p.rows) return;
    uint row = p.row0 + r;
    uint H = p.dim;
    ulong hc_off = ulong(s) * H;

    device const float *kp = arena + p.x + ulong(row) * p.xs + hc_off;
    device const float *vp = arena + p.y + ulong(row) * p.ys;
    device float *sp = arena + p.z + ulong(row) * p.zs + hc_off;

    float k2 = 0.0f, q2 = 0.0f;
    for (uint c = lid; c < H; c += tg) {
        float kv = kp[c], qv = sp[c];
        k2 += kv * kv;
        q2 += qv * qv;
    }
    k2 = simd_sum(k2);
    q2 = simd_sum(q2);
    uint nsimds = (tg + 31u) / 32u;
    if (lane == 0u) partial[simd] = k2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u) {
        float tot = simd_sum(lane < nsimds ? partial[lane] : 0.0f);
        if (lane == 0u) partial[32] = metal::precise::rsqrt(tot / float(H) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_k = partial[32];

    if (lane == 0u) partial[simd] = q2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u) {
        float tot = simd_sum(lane < nsimds ? partial[lane] : 0.0f);
        if (lane == 0u) partial[32] = metal::precise::rsqrt(tot / float(H) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_q = partial[32];

    float dot = 0.0f;
    for (uint c = lid; c < H; c += tg) {
        float k_normed = (kp[c] * inv_k) * mk_load(nk_w, p.w, p.dtype, hc_off + c);
        float q_normed = (sp[c] * inv_q) * mk_load(nq_w, p.s, p.sdtype, hc_off + c);
        dot += k_normed * q_normed;
    }
    dot = simd_sum(dot);
    if (lane == 0u) partial[simd] = dot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u) {
        float tot = simd_sum(lane < nsimds ? partial[lane] : 0.0f);
        if (lane == 0u) {
            float d = tot * metal::precise::rsqrt(float(H));
            float sgn = (d > 0.0f) ? 1.0f : ((d < 0.0f) ? -1.0f : 0.0f);
            float gval = metal::precise::sqrt(metal::max(metal::fabs(d), 1e-6f)) * sgn;
            partial[32] = mk_sigmoid(gval);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sig = partial[32];

    float g2 = 0.0f;
    for (uint c = lid; c < H; c += tg) {
        float gv = sig * vp[c];
        sp[c] += gv;
        g2 += gv * gv;
    }
    g2 = simd_sum(g2);
    if (lane == 0u) partial[simd] = g2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u) {
        float tot = simd_sum(lane < nsimds ? partial[lane] : 0.0f);
        if (lane == 0u) partial[32] = metal::precise::rsqrt(tot / float(H) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_c = partial[32];

    ulong ring_slot = ulong((p.pos + row) % p.capacity) * (p.heads * H) + hc_off;
    for (uint c = lid; c < H; c += tg) {
        float gv = sig * vp[c];
        conv_ring[ring_slot + c] = (gv * inv_c) * mk_load(nc_w, p.b, p.bdtype, hc_off + c);
    }
}

// Phase 2 of ple_gate_conv: dilated causal depthwise conv1d + silu added into `streams`.
// p.z/zs=streams, p.n=hc_dim, p.taps=k, p.every=dilation, p.capacity=ring_cap, p.w/dtype=conv_weight.
kernel void mk_ple_conv_add(device float *arena [[buffer(0)]], device const float *conv_ring [[buffer(1)]],
                            device const uchar *cw [[buffer(2)]], constant MK &p [[buffer(8)]],
                            uint gid [[thread_position_in_grid]]) {
    if (gid >= p.rows * p.n) return;
    uint r = gid / p.n, c = gid % p.n;
    uint row = p.row0 + r;
    long abs_pos = long(p.pos) + long(row);
    float acc = 0.0f;
    for (uint k = 0; k < p.taps; ++k) {
        long q = abs_pos - long(p.taps - 1u - k) * long(p.every);
        float u = q < 0 ? 0.0f : conv_ring[ulong(q % p.capacity) * p.n + c];
        acc += mk_load(cw, p.w, p.dtype, ulong(c) * p.taps + k) * u;
    }
    arena[p.z + ulong(row) * p.zs + c] += acc * mk_sigmoid(acc);
}

// ---- Sparse MoE Routing & 3D MLX Affine Q4 Kernels -------------------------
inline void mk_topk_softmax_tg(
    threadgroup float *scores, uint n_experts, uint top_k,
    device float *out, uint lid, uint simd, uint lane,
    threadgroup float *simd_v, threadgroup uint *simd_i,
    threadgroup float *sel_v, threadgroup uint *sel_i) {
    for (uint k = 0u; k < top_k; ++k) {
        float lv = -INFINITY;
        uint li = 0xffffffffu;
        for (uint e = lid; e < n_experts; e += 256u) {
            float v = scores[e];
            if (v > lv || (v == lv && e < li)) { lv = v; li = e; }
        }
        float top_v = simd_max(lv);
        uint cand_i = (lv == top_v) ? li : 0xffffffffu;
        uint top_i = simd_min(cand_i);
        if (lane == 0u) { simd_v[simd] = top_v; simd_i[simd] = top_i; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd == 0u) {
            float fv = (lane < 8u) ? simd_v[lane] : -INFINITY;
            uint fi = (lane < 8u) ? simd_i[lane] : 0xffffffffu;
            float best_v = simd_max(fv);
            uint best_i = simd_min((fv == best_v) ? fi : 0xffffffffu);
            if (lane == 0u) {
                sel_v[k] = best_v;
                sel_i[k] = best_i;
                if (best_i < 512u) scores[best_i] = -INFINITY;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lid < top_k) {
        float mx = sel_v[0];
        for (uint j = 1u; j < top_k; ++j) mx = max(mx, sel_v[j]);
        float sum = 0.0f;
        for (uint j = 0u; j < top_k; ++j) sum += metal::precise::exp(sel_v[j] - mx);
        float w = metal::precise::exp(sel_v[lid] - mx) / sum;
        out[lid] = as_type<float>(sel_i[lid]);
        out[top_k + lid] = w;
    }
}

inline void mk_rescan_8(
    float v0, float v1, float v2, float v3, float v4, float v5, float v6, float v7,
    uint e0, uint e1, uint e2, uint e3, uint e4, uint e5, uint e6, uint e7,
    uint n_experts, thread float &lv, thread uint &li) {
    lv = -INFINITY;
    li = 0xffffffffu;
    if (e0 < n_experts && (v0 > lv || (v0 == lv && e0 < li))) { lv = v0; li = e0; }
    if (e1 < n_experts && (v1 > lv || (v1 == lv && e1 < li))) { lv = v1; li = e1; }
    if (e2 < n_experts && (v2 > lv || (v2 == lv && e2 < li))) { lv = v2; li = e2; }
    if (e3 < n_experts && (v3 > lv || (v3 == lv && e3 < li))) { lv = v3; li = e3; }
    if (e4 < n_experts && (v4 > lv || (v4 == lv && e4 < li))) { lv = v4; li = e4; }
    if (e5 < n_experts && (v5 > lv || (v5 == lv && e5 < li))) { lv = v5; li = e5; }
    if (e6 < n_experts && (v6 > lv || (v6 == lv && e6 < li))) { lv = v6; li = e6; }
    if (e7 < n_experts && (v7 > lv || (v7 == lv && e7 < li))) { lv = v7; li = e7; }
}

inline uint mk_topk_softmax_simd_reg(
    device const float *lp, uint n_experts, uint top_k,
    device float *out, uint lane) {
    const uint e0 = lane;
    const uint e1 = lane + 32u;
    const uint e2 = lane + 64u;
    const uint e3 = lane + 96u;
    const uint e4 = lane + 128u;
    const uint e5 = lane + 160u;
    const uint e6 = lane + 192u;
    const uint e7 = lane + 224u;
    float v0 = (e0 < n_experts) ? lp[e0] : -INFINITY;
    float v1 = (e1 < n_experts) ? lp[e1] : -INFINITY;
    float v2 = (e2 < n_experts) ? lp[e2] : -INFINITY;
    float v3 = (e3 < n_experts) ? lp[e3] : -INFINITY;
    float v4 = (e4 < n_experts) ? lp[e4] : -INFINITY;
    float v5 = (e5 < n_experts) ? lp[e5] : -INFINITY;
    float v6 = (e6 < n_experts) ? lp[e6] : -INFINITY;
    float v7 = (e7 < n_experts) ? lp[e7] : -INFINITY;

    float lv;
    uint li;
    mk_rescan_8(v0, v1, v2, v3, v4, v5, v6, v7, e0, e1, e2, e3, e4, e5, e6, e7, n_experts, lv, li);

    float my_v = -INFINITY;
    uint my_i = 0xffffffffu;
    for (uint k = 0u; k < top_k; ++k) {
        const float top_v = simd_max(lv);
        const uint top_i = simd_min((lv == top_v) ? li : 0xffffffffu);
        if (lane == k) {
            my_v = top_v;
            my_i = top_i;
        }
        if ((top_i & 31u) == lane && top_i < n_experts) {
            const uint q = top_i >> 5u;
            if (q == 0u) v0 = -INFINITY;
            else if (q == 1u) v1 = -INFINITY;
            else if (q == 2u) v2 = -INFINITY;
            else if (q == 3u) v3 = -INFINITY;
            else if (q == 4u) v4 = -INFINITY;
            else if (q == 5u) v5 = -INFINITY;
            else if (q == 6u) v6 = -INFINITY;
            else if (q == 7u) v7 = -INFINITY;
            if (k + 1u < top_k) {
                mk_rescan_8(v0, v1, v2, v3, v4, v5, v6, v7, e0, e1, e2, e3, e4, e5, e6, e7, n_experts, lv, li);
            }
        }
    }
    const float mx = simd_shuffle(my_v, 0u);
    const float ev = (lane < top_k) ? metal::precise::exp(my_v - mx) : 0.0f;
    float sum = 0.0f;
    for (uint j = 0u; j < top_k; ++j) sum += simd_shuffle(ev, j);
    if (lane < top_k) {
        out[lane] = as_type<float>(my_i);
        out[top_k + lane] = ev / sum;
    }
    return my_i;
}

// One threadgroup (256 threads) per row; writes top_k u32 expert IDs then top_k softmax weights.
// p.n = experts (<= 512), p.m = top_k (<= 16).
kernel void mk_route_topk_softmax(device float *arena [[buffer(0)]], constant MK &p [[buffer(8)]],
                                  uint tgid [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]],
                                  uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    if (tgid >= p.rows) return;
    uint row = p.row0 + tgid;
    if (p.n <= 256u && p.m > 0u && p.m <= 32u) {
        if (simd == 0u) {
            mk_topk_softmax_simd_reg(arena + p.x + ulong(row) * p.xs, p.n, p.m, arena + p.y + ulong(row) * p.ys, lane);
        }
        return;
    }
    threadgroup float scores[512];
    threadgroup float simd_v[8];
    threadgroup uint simd_i[8];
    threadgroup float sel_v[16];
    threadgroup uint sel_i[16];

    device const float *lp = arena + p.x + ulong(row) * p.xs;
    for (uint e = lid; e < 512u; e += 256u) {
        scores[e] = (e < p.n) ? lp[e] : -INFINITY;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mk_topk_softmax_tg(scores, p.n, p.m, arena + p.y + ulong(row) * p.ys, lid, simd, lane, simd_v, simd_i, sel_v, sel_i);
}

// Fused BF16/dense router linear + top-k softmax: grid = rows * 256, group 256.
// Buffers: 0=w, 1=arena. Requires p.m <= 512, p.n <= 4096, p.heads <= 16.
kernel void mk_qwen4_router_bf16_topk(device const uchar *wb [[buffer(0)]], device float *arena [[buffer(1)]],
                                      constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                      uint lid [[thread_position_in_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]]) {
    if (tgid >= p.rows || p.m > 512u || p.n > 4096u || p.heads > 16u) return;
    alignas(16) threadgroup float x_tg[4096];
    threadgroup float scores[512];
    threadgroup float simd_v[8];
    threadgroup uint simd_i[8];
    threadgroup float sel_v[16];
    threadgroup uint sel_i[16];

    const uint row = p.row0 + tgid;
    const device float *xp = arena + p.x + ulong(row) * p.xs;
    if ((p.x & 3u) == 0u && (p.xs & 3u) == 0u && (p.n & 3u) == 0u) {
        const device float4 *xp4 = reinterpret_cast<const device float4 *>(xp);
        threadgroup float4 *xt4 = reinterpret_cast<threadgroup float4 *>(x_tg);
        const uint n4 = p.n / 4u;
        for (uint j4 = lid; j4 < n4; j4 += 256u) xt4[j4] = xp4[j4];
    } else {
        for (uint c = lid; c < p.n; c += 256u) x_tg[c] = xp[c];
    }
    for (uint e = p.m + lid; e < 512u; e += 256u) scores[e] = -INFINITY;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool aligned_bf16 = (p.dtype == 2u) && ((p.w & 7ul) == 0ul) && ((p.n & 3u) == 0u);
    for (uint e = simd; e < p.m; e += 8u) {
        float acc = 0.0f;
        if (aligned_bf16) {
            const device ushort4 *wp = reinterpret_cast<const device ushort4 *>(wb + p.w + ulong(e) * p.n * 2ul);
            const threadgroup float4 *xt4 = reinterpret_cast<const threadgroup float4 *>(x_tg);
            const uint n4 = p.n / 4u;
            for (uint j4 = lane; j4 < n4; j4 += 32u) {
                const ushort4 h = wp[j4];
                const float4 wv = float4(as_type<float>(uint(h.x) << 16), as_type<float>(uint(h.y) << 16),
                                         as_type<float>(uint(h.z) << 16), as_type<float>(uint(h.w) << 16));
                acc += dot(wv, xt4[j4]);
            }
        } else {
            const ulong row_base = ulong(e) * p.n;
            for (uint j = lane; j < p.n; j += 32u) acc += mk_load(wb, p.w, p.dtype, row_base + j) * x_tg[j];
        }
        acc = simd_sum(acc);
        if (lane == 0u) scores[e] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mk_topk_softmax_tg(scores, p.m, p.heads, arena + p.y + ulong(row) * p.ys, lid, simd, lane, simd_v, simd_i, sel_v, sel_i);
}

// 3D MLX affine Q4 MoE gate+up+SwiGLU: grid = rows * top_k * ((N + 1) / 2) * 32.
// Buffers: 0=gate_w, 1=gate_s, 2=gate_b, 3=up_w, 4=up_s, 5=up_b, 6=arena.
kernel void mk_mlx_moe_gate_up_q4(device const uchar *gw [[buffer(0)]], device const uchar *gs [[buffer(1)]],
                                  device const uchar *gb [[buffer(2)]], device const uchar *uw [[buffer(3)]],
                                  device const uchar *us [[buffer(4)]], device const uchar *ub [[buffer(5)]],
                                  device float *arena [[buffer(6)]], constant MKX &mx [[buffer(8)]],
                                  uint gid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    constant MK &p = mx.p;
    uint simd = gid / 32u;
    uint r_tiles = (p.m + 1u) / 2u;
    uint pair_idx = simd / r_tiles;
    uint first = (simd % r_tiles) * 2u;
    if (pair_idx >= p.rows * p.heads) return;

    uint r = pair_idx / p.heads;
    uint slot = pair_idx % p.heads;
    uint row = p.row0 + r;
    uint eid = as_type<uint>(arena[p.z + ulong(row) * p.zs + slot]);
    if (eid >= p.dim) return;

    uint n = p.n, group = p.group;
    uint row_words = n / 8u, row_groups = n / group, seg_group = group / 16u;
    ulong e_w_bytes = ulong(p.m) * (n / 2u);
    ulong esz_g = mx.mat[0].sdtype == 0u ? 4ul : 2ul;
    ulong esz_u = mx.mat[1].sdtype == 0u ? 4ul : 2ul;
    ulong e_sb_g_bytes = ulong(p.m) * row_groups * esz_g;
    ulong e_sb_u_bytes = ulong(p.m) * row_groups * esz_u;

    ulong gw_off = mx.mat[0].w + ulong(eid) * e_w_bytes;
    ulong gs_off = mx.mat[0].s + ulong(eid) * e_sb_g_bytes;
    ulong gb_off = mx.mat[0].b + ulong(eid) * e_sb_g_bytes;
    ulong uw_off = mx.mat[1].w + ulong(eid) * e_w_bytes;
    ulong us_off = mx.mat[1].s + ulong(eid) * e_sb_u_bytes;
    ulong ub_off = mx.mat[1].b + ulong(eid) * e_sb_u_bytes;

    float g_acc[2] = {0.0f, 0.0f}, u_acc[2] = {0.0f, 0.0f};
    device const float *xp = arena + p.x + ulong(row) * p.xs;
    for (uint seg = lane; seg < n / 16u; seg += 32u) {
        device const float *x = xp + seg * 16u;
        float xv[16], xsum = 0.0f;
        for (uint j = 0; j < 16u; j += 4u) {
            float v0 = x[j], v1 = x[j + 1u], v2 = x[j + 2u], v3 = x[j + 3u];
            xsum += v0 + v1 + v2 + v3;
            xv[j] = v0; xv[j + 1u] = v1 / 16.0f; xv[j + 2u] = v2 / 256.0f; xv[j + 3u] = v3 / 4096.0f;
        }
        for (uint rr = 0; rr < 2u; ++rr) {
            uint orow = first + rr;
            if (orow >= p.m) continue;
            ulong wbase = ulong(orow) * row_words + seg * 2u;
            uint gr = orow * row_groups + seg / seg_group;

            uint gc0 = mk_word(gw, gw_off, wbase), gc1 = mk_word(gw, gw_off, wbase + 1u);
            float gsc = mk_load(gs, gs_off, mx.mat[0].sdtype, gr), gbi = mk_load(gb, gb_off, mx.mat[0].bdtype, gr);
            float gdot = 0.0f;
            for (uint j = 0; j < 16u; j += 4u) {
                uint hw = ((j & 7u) < 4u ? (j < 8u ? gc0 : gc1) : ((j < 8u ? gc0 : gc1) >> 16));
                gdot += xv[j] * float(hw & 0x000fu) + xv[j + 1u] * float(hw & 0x00f0u) +
                        xv[j + 2u] * float(hw & 0x0f00u) + xv[j + 3u] * float(hw & 0xf000u);
            }
            g_acc[rr] += gsc * gdot + xsum * gbi;

            uint uc0 = mk_word(uw, uw_off, wbase), uc1 = mk_word(uw, uw_off, wbase + 1u);
            float usc = mk_load(us, us_off, mx.mat[1].sdtype, gr), ubi = mk_load(ub, ub_off, mx.mat[1].bdtype, gr);
            float udot = 0.0f;
            for (uint j = 0; j < 16u; j += 4u) {
                uint hw = ((j & 7u) < 4u ? (j < 8u ? uc0 : uc1) : ((j < 8u ? uc0 : uc1) >> 16));
                udot += xv[j] * float(hw & 0x000fu) + xv[j + 1u] * float(hw & 0x00f0u) +
                        xv[j + 2u] * float(hw & 0x0f00u) + xv[j + 3u] * float(hw & 0xf000u);
            }
            u_acc[rr] += usc * udot + xsum * ubi;
        }
    }
    device float *out = arena + p.y + ulong(row) * p.ys + ulong(slot) * p.m;
    for (uint rr = 0; rr < 2u; ++rr) {
        float gs_val = simd_sum(g_acc[rr]);
        float us_val = simd_sum(u_acc[rr]);
        if (lane == 0u && first + rr < p.m) {
            out[first + rr] = (gs_val * mk_sigmoid(gs_val)) * us_val;
        }
    }
}

// 3D MLX affine Q4 MoE down + weighted sum over top_k: one 256-thread group per (row, R=2 outputs).
// Deterministic sum in ascending slot order 0..top_k-1.
kernel void mk_mlx_moe_down_q4(device const uchar *dw [[buffer(0)]], device const uchar *ds [[buffer(1)]],
                               device const uchar *db [[buffer(2)]], device float *arena [[buffer(3)]],
                               constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                               uint lid [[thread_position_in_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    uint r_tiles = (p.m + 1u) / 2u;
    uint r = tgid / r_tiles;
    uint first = (tgid % r_tiles) * 2u;
    if (r >= p.rows) return;
    uint row = p.row0 + r;

    threadgroup float slot_vals[16][2];
    if (lid < 32u) slot_vals[lid / 2u][lid & 1u] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint k_dim = p.n, group = p.group;
    uint row_words = k_dim / 8u, row_groups = k_dim / group, seg_group = group / 16u;
    ulong e_w_bytes = ulong(p.m) * (k_dim / 2u);
    ulong esz = p.sdtype == 0u ? 4ul : 2ul;
    ulong e_sb_bytes = ulong(p.m) * row_groups * esz;
    device const float *routes = arena + p.z + ulong(row) * p.zs;

    for (uint slot = simd; slot < p.heads; slot += 8u) {
        uint eid = as_type<uint>(routes[slot]);
        float rw = routes[p.heads + slot];
        float acc[2] = {0.0f, 0.0f};
        if (eid < p.dim) {
            ulong w_off = p.w + ulong(eid) * e_w_bytes;
            ulong s_off = p.s + ulong(eid) * e_sb_bytes;
            ulong b_off = p.b + ulong(eid) * e_sb_bytes;
            device const float *xp = arena + p.x + ulong(row) * p.xs + ulong(slot) * k_dim;
            for (uint seg = lane; seg < k_dim / 16u; seg += 32u) {
                device const float *x = xp + seg * 16u;
                float xv[16], xsum = 0.0f;
                for (uint j = 0; j < 16u; j += 4u) {
                    float v0 = x[j], v1 = x[j + 1u], v2 = x[j + 2u], v3 = x[j + 3u];
                    xsum += v0 + v1 + v2 + v3;
                    xv[j] = v0; xv[j + 1u] = v1 / 16.0f; xv[j + 2u] = v2 / 256.0f; xv[j + 3u] = v3 / 4096.0f;
                }
                for (uint rr = 0; rr < 2u; ++rr) {
                    uint orow = first + rr;
                    if (orow >= p.m) continue;
                    ulong wbase = ulong(orow) * row_words + seg * 2u;
                    uint gr = orow * row_groups + seg / seg_group;
                    uint c0 = mk_word(dw, w_off, wbase), c1 = mk_word(dw, w_off, wbase + 1u);
                    float sc = mk_load(ds, s_off, p.sdtype, gr), bi = mk_load(db, b_off, p.bdtype, gr);
                    float dot = 0.0f;
                    for (uint j = 0; j < 16u; j += 4u) {
                        uint hw = ((j & 7u) < 4u ? (j < 8u ? c0 : c1) : ((j < 8u ? c0 : c1) >> 16));
                        dot += xv[j] * float(hw & 0x000fu) + xv[j + 1u] * float(hw & 0x00f0u) +
                               xv[j + 2u] * float(hw & 0x0f00u) + xv[j + 3u] * float(hw & 0xf000u);
                    }
                    acc[rr] += sc * dot + xsum * bi;
                }
            }
        }
        for (uint rr = 0; rr < 2u; ++rr) {
            float sum = simd_sum(acc[rr]) * rw;
            if (lane == 0u && first + rr < p.m) slot_vals[slot][rr] = sum;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u && lane < 2u && first + lane < p.m) {
        float tot = 0.0f;
        for (uint slot = 0; slot < p.heads; ++slot) tot += slot_vals[slot][lane];
        arena[p.y + ulong(row) * p.ys + first + lane] = tot;
    }
}

// ---- QSA Block-Sparse Attention ---------------------------------------------
// qsa_in packs: [q_gate(2*heads*dim) | k(kv_heads*dim) | v(kv_heads*dim) | idx_q(idx_heads*idx_dim) | idx_k(idx_dim)].
// Buffers: 0=arena, 1=q_norm, 2=k_norm, 3=idx_q_norm, 4=freqs, 5=k_cache, 6=v_cache, 7=idx_raw_k.
// Wait: max 8 buffers! We split prep into (q, k, v) and (idx_q, idx_raw_k) OR pack k_cache/v_cache vs scratch.
// Let's make two ultra-clean prep kernels so neither ever approaches the 8-buffer limit:
// 1. mk_qsa_prep_qkv: 0=arena, 1=qsa_q, 2=q_norm, 3=k_norm, 4=freqs, 5=k_cache, 6=v_cache (7 buffers!)
kernel void mk_qsa_prep_qkv(device const float *arena [[buffer(0)]], device float *qsa_q [[buffer(1)]],
                            device const uchar *qn_w [[buffer(2)]], device const uchar *kn_w [[buffer(3)]],
                            device const float *freqs [[buffer(4)]], device float *k_cache [[buffer(5)]],
                            device float *v_cache [[buffer(6)]], constant MK &p [[buffer(8)]],
                            uint tgid [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    // 1 SIMD (32 threads) per (row, head) where head 0..heads-1 = Q, heads..heads+kv_heads-1 = K(+V).
    threadgroup float tmp[4][256];
    uint total_heads = p.heads + p.kv_heads;
    uint unit = tgid * 4u + simd;
    bool active = unit < p.rows * total_heads;
    uint r = active ? (unit / total_heads) : 0u;
    uint u = active ? (unit % total_heads) : 0u;
    uint row = p.row0 + r;
    uint abs_pos = p.pos + row;
    uint q_dim = p.heads * p.dim;
    uint kv_dim = p.kv_heads * p.dim;
    uint E = (p.dim + 31u) / 32u;
    uint half_rot = p.rot / 2u;

    device const float *in_row = arena + p.x + ulong(row) * p.xs;
    if (active) {
        if (u < p.heads) {
            device const float *qp = in_row + ulong(u) * (2u * p.dim);
            float vals[8], s2 = 0.0f;
            for (uint e = 0; e < E; ++e) {
                uint d = lane + 32u * e;
                float v = (d < p.dim) ? qp[d] : 0.0f;
                vals[e] = v;
                s2 += v * v;
            }
            float inv = metal::precise::rsqrt(simd_sum(s2) / float(p.dim) + p.eps);
            for (uint e = 0; e < E; ++e) {
                uint d = lane + 32u * e;
                if (d < p.dim) tmp[simd][d] = (vals[e] * inv) * mk_load(qn_w, p.w, p.dtype, d);
            }
        } else {
            uint g = u - p.heads;
            device const float *kp = in_row + 2u * q_dim + ulong(g) * p.dim;
            device const float *vp = in_row + 2u * q_dim + kv_dim + ulong(g) * p.dim;
            ulong cache_base = ulong(abs_pos % p.capacity) * kv_dim + ulong(g) * p.dim;
            float vals[8], s2 = 0.0f;
            for (uint e = 0; e < E; ++e) {
                uint d = lane + 32u * e;
                float v = (d < p.dim) ? kp[d] : 0.0f;
                vals[e] = v;
                s2 += v * v;
                if (d < p.dim) v_cache[cache_base + d] = vp[d];
            }
            float inv = metal::precise::rsqrt(simd_sum(s2) / float(p.dim) + p.eps);
            for (uint e = 0; e < E; ++e) {
                uint d = lane + 32u * e;
                if (d < p.dim) tmp[simd][d] = (vals[e] * inv) * mk_load(kn_w, p.s, p.sdtype, d);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!active) return;

    device float *dst = (u < p.heads)
        ? (qsa_q + ulong(r) * q_dim + ulong(u) * p.dim)
        : (k_cache + ulong(abs_pos % p.capacity) * kv_dim + ulong(u - p.heads) * p.dim);
    for (uint e = 0; e < E; ++e) {
        uint d = lane + 32u * e;
        if (d >= p.dim) continue;
        float val = tmp[simd][d];
        if (d >= p.rot) { dst[d] = val; continue; }
        uint j = d < half_rot ? d : d - half_rot;
        uint other_d = d < half_rot ? d + half_rot : d - half_rot;
        float partner = tmp[simd][other_d];
        float theta = float(abs_pos) * freqs[p.z + j];
        float c = metal::precise::cos(theta), s = metal::precise::sin(theta);
        dst[d] = (d < half_rot) ? (val * c - partner * s) : (partner * s + val * c);
    }
}

// Register-direct zero-SMEM QKV prep for dim == 256 && rot == 64 (half_rot == 32).
// Grid: p.rows * (p.heads + p.kv_heads) * 32, group 32. Same 7 buffers as mk_qsa_prep_qkv.
kernel void mk_qsa_prep_qkv_r64(device const float *arena [[buffer(0)]], device float *qsa_q [[buffer(1)]],
                                device const uchar *qn_w [[buffer(2)]], device const uchar *kn_w [[buffer(3)]],
                                device const float *freqs [[buffer(4)]], device float *k_cache [[buffer(5)]],
                                device float *v_cache [[buffer(6)]], constant MK &p [[buffer(8)]],
                                uint gid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint total_heads = p.heads + p.kv_heads;
    const uint unit = gid / 32u;
    if (unit >= p.rows * total_heads || p.dim != 256u || p.rot != 64u) return;
    const uint r = unit / total_heads;
    const uint u = unit % total_heads;
    const uint row = p.row0 + r;
    const uint abs_pos = p.pos + row;
    const uint q_dim = p.heads * 256u;
    const uint kv_dim = p.kv_heads * 256u;
    device const float *in_row = arena + p.x + ulong(row) * p.xs;

    float vals[8];
    float s2 = 0.0f;
    const bool is_q = (u < p.heads);
    device const float *srcp = is_q
        ? (in_row + ulong(u) * 512u)
        : (in_row + 2u * q_dim + ulong(u - p.heads) * 256u);
    device const float *vp = is_q ? nullptr : (srcp + kv_dim);
    const ulong cache_base = is_q ? 0ul : (ulong(abs_pos % p.capacity) * kv_dim + ulong(u - p.heads) * 256u);

    #pragma unroll
    for (uint e = 0u; e < 8u; ++e) {
        const uint d = lane + 32u * e;
        const float v = srcp[d];
        vals[e] = v;
        s2 += v * v;
        if (!is_q) v_cache[cache_base + d] = vp[d];
    }
    const float inv = metal::precise::rsqrt(simd_sum(s2) / 256.0f + p.eps);
    device const uchar *nw = is_q ? qn_w : kn_w;
    const ulong nw_off = is_q ? p.w : p.s;
    const uint nw_dt = is_q ? p.dtype : p.sdtype;

    float nval[8];
    #pragma unroll
    for (uint e = 0u; e < 8u; ++e) {
        const uint d = lane + 32u * e;
        nval[e] = (vals[e] * inv) * mk_load(nw, nw_off, nw_dt, d);
    }

    device float *dst = is_q
        ? (qsa_q + ulong(r) * q_dim + ulong(u) * 256u)
        : (k_cache + cache_base);
    const float theta = float(abs_pos) * freqs[p.z + lane];
    const float c = metal::precise::cos(theta);
    const float s = metal::precise::sin(theta);
    dst[lane] = nval[0] * c - nval[1] * s;
    dst[lane + 32u] = nval[0] * s + nval[1] * c;
    #pragma unroll
    for (uint e = 2u; e < 8u; ++e) {
        dst[lane + 32u * e] = nval[e];
    }
}

// 2. mk_qsa_prep_idx: normalizes + RoPE idx_q into qsa_iq (when p.kind != 0) and stores raw idx_k into idx_raw_k.
// Buffers: 0=arena, 1=qsa_iq, 2=idx_q_norm, 3=freqs, 4=idx_raw_k.
kernel void mk_qsa_prep_idx(device const float *arena [[buffer(0)]], device float *qsa_iq [[buffer(1)]],
                            device const uchar *iqn_w [[buffer(2)]], device const float *freqs [[buffer(3)]],
                            device float *idx_raw_k [[buffer(4)]], constant MK &p [[buffer(8)]],
                            uint tgid [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tmp[4][256];
    bool need_iq = (p.kind != 0u);
    uint total_units = need_iq ? (p.heads + 1u) : 1u;
    uint unit = tgid * 4u + simd;
    bool active = unit < p.rows * total_units;
    uint r = active ? (unit / total_units) : 0u;
    uint u = active ? (need_iq ? (unit % total_units) : p.heads) : 0u;
    uint row = p.row0 + r;
    uint abs_pos = p.pos + row;
    uint E = (p.dim + 31u) / 32u;
    uint half_rot = p.rot / 2u;
    device const float *idx_base = arena + p.x + ulong(row) * p.xs + p.y;

    if (active) {
        if (u < p.heads) {
            device const float *iqp = idx_base + ulong(u) * p.dim;
            float vals[8], s2 = 0.0f;
            for (uint e = 0; e < E; ++e) {
                uint d = lane + 32u * e;
                float v = (d < p.dim) ? iqp[d] : 0.0f;
                vals[e] = v;
                s2 += v * v;
            }
            float inv = metal::precise::rsqrt(simd_sum(s2) / float(p.dim) + p.eps);
            for (uint e = 0; e < E; ++e) {
                uint d = lane + 32u * e;
                if (d < p.dim) tmp[simd][d] = (vals[e] * inv) * mk_load(iqn_w, p.w, p.dtype, d);
            }
        } else {
            device const float *ikp = idx_base + ulong(p.heads) * p.dim;
            device float *dst = idx_raw_k + ulong(abs_pos % p.capacity) * p.dim;
            for (uint d = lane; d < p.dim; d += 32u) dst[d] = ikp[d];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!active || u >= p.heads) return;

    device float *iq_out = qsa_iq + ulong(r) * (p.heads * p.dim) + ulong(u) * p.dim;
    for (uint e = 0; e < E; ++e) {
        uint d = lane + 32u * e;
        if (d >= p.dim) continue;
        float val = tmp[simd][d];
        if (d >= p.rot) { iq_out[d] = val; continue; }
        uint j = d < half_rot ? d : d - half_rot;
        uint other_d = d < half_rot ? d + half_rot : d - half_rot;
        float partner = tmp[simd][other_d];
        float theta = float(abs_pos) * freqs[p.z + j];
        float c = metal::precise::cos(theta), s = metal::precise::sin(theta);
        iq_out[d] = (d < half_rot) ? (val * c - partner * s) : (partner * s + val * c);
    }
}

// 3. mk_qsa_pool_blocks: for each new token where (abs_pos + 1) % compress_ratio == 0,
// mean-pool `compress_ratio` raw keys -> k_layernorm -> RoPE(abs_pos - (compress_ratio - 1)) -> idx_block_k[abs_pos].
kernel void mk_qsa_pool_blocks(device const float *idx_raw_k [[buffer(0)]], device float *idx_block_k [[buffer(1)]],
                               device const uchar *ikn_w [[buffer(2)]], device const float *freqs [[buffer(3)]],
                               constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                               uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tmp[4][256];
    uint r = tgid * 4u + simd;
    bool active = r < p.rows;
    uint row = active ? (p.row0 + r) : 0u;
    uint abs_pos = p.pos + row;
    active = active && ((abs_pos + 1u) % p.every == 0u);

    uint blk_start = active ? (abs_pos + 1u - p.every) : 0u;
    uint E = (p.dim + 31u) / 32u;
    uint half_rot = p.rot / 2u;
    if (active) {
        float vals[8], s2 = 0.0f;
        for (uint e = 0; e < E; ++e) {
            uint d = lane + 32u * e;
            float acc = 0.0f;
            if (d < p.dim) {
                for (uint t = 0; t < p.every; ++t) {
                    acc += idx_raw_k[ulong((blk_start + t) % p.capacity) * p.dim + d];
                }
                acc /= float(p.every);
            }
            vals[e] = acc;
            s2 += acc * acc;
        }
        float inv = metal::precise::rsqrt(simd_sum(s2) / float(p.dim) + p.eps);
        for (uint e = 0; e < E; ++e) {
            uint d = lane + 32u * e;
            if (d < p.dim) tmp[simd][d] = (vals[e] * inv) * mk_load(ikn_w, p.w, p.dtype, d);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!active) return;

    const ulong dst_slot = ((p.flags & 1u) != 0u) ? (ulong(abs_pos / p.every) % p.capacity) : (ulong(abs_pos) % p.capacity);
    device float *dst = idx_block_k + dst_slot * p.dim;
    for (uint e = 0; e < E; ++e) {
        uint d = lane + 32u * e;
        if (d >= p.dim) continue;
        float val = tmp[simd][d];
        if (d >= p.rot) { dst[d] = val; continue; }
        uint j = d < half_rot ? d : d - half_rot;
        uint other_d = d < half_rot ? d + half_rot : d - half_rot;
        float partner = tmp[simd][other_d];
        float theta = float(blk_start) * freqs[p.z + j];
        float c = metal::precise::cos(theta), s = metal::precise::sin(theta);
        dst[d] = (d < half_rot) ? (val * c - partner * s) : (partner * s + val * c);
    }
}

kernel void mk_qsa_pool_blocks_packed(device const float *idx_raw_k [[buffer(0)]], device float *idx_block_k [[buffer(1)]],
                                      device const uchar *ikn_w [[buffer(2)]], device const float *freqs [[buffer(3)]],
                                      constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                      uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tmp[4][256];
    const uint first_r = (p.every - 1u - ((p.pos + p.row0) % p.every)) % p.every;
    const uint r = first_r + (tgid * 4u + simd) * p.every;
    const bool active = r < p.rows;
    const uint abs_pos = active ? (p.pos + p.row0 + r) : 0u;
    const uint blk_start = active ? (abs_pos + 1u - p.every) : 0u;
    const uint E = (p.dim + 31u) / 32u;
    const uint half_rot = p.rot / 2u;
    if (active) {
        float vals[8], s2 = 0.0f;
        for (uint e = 0; e < E; ++e) {
            uint d = lane + 32u * e;
            float acc = 0.0f;
            if (d < p.dim) {
                for (uint t = 0; t < p.every; ++t) {
                    acc += idx_raw_k[ulong((blk_start + t) % p.capacity) * p.dim + d];
                }
                acc /= float(p.every);
            }
            vals[e] = acc;
            s2 += acc * acc;
        }
        float inv = metal::precise::rsqrt(simd_sum(s2) / float(p.dim) + p.eps);
        for (uint e = 0; e < E; ++e) {
            uint d = lane + 32u * e;
            if (d < p.dim) tmp[simd][d] = (vals[e] * inv) * mk_load(ikn_w, p.w, p.dtype, d);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!active) return;

    const ulong dst_slot = ((p.flags & 1u) != 0u) ? (ulong(abs_pos / p.every) % p.capacity) : (ulong(abs_pos) % p.capacity);
    device float *dst = idx_block_k + dst_slot * p.dim;
    for (uint e = 0; e < E; ++e) {
        uint d = lane + 32u * e;
        if (d >= p.dim) continue;
        float val = tmp[simd][d];
        if (d >= p.rot) { dst[d] = val; continue; }
        uint j = d < half_rot ? d : d - half_rot;
        uint other_d = d < half_rot ? d + half_rot : d - half_rot;
        float partner = tmp[simd][other_d];
        float theta = float(blk_start) * freqs[p.z + j];
        float c = metal::precise::cos(theta), s = metal::precise::sin(theta);
        dst[d] = (d < half_rot) ? (val * c - partner * s) : (partner * s + val * c);
    }
}

// Fused register-direct indexer prep + block pooling for idx_dim == 128 && rot == 64 (half_rot == 32).
// Pool units read positions >= pos+row0 directly from arena and < pos+row0 from idx_raw_k (zero RAW race).
// Grid: (iq_units + ik_units + pool_units) * 32, group 32.
// Buffers: 0=arena, 1=qsa_iq, 2=iqn_w, 3=ikn_w, 4=freqs, 5=idx_raw_k, 6=idx_block_k.
kernel void mk_qsa_prep_idx_pool(device const float *arena [[buffer(0)]], device float *qsa_iq [[buffer(1)]],
                                 device const uchar *iqn_w [[buffer(2)]], device const uchar *ikn_w [[buffer(3)]],
                                 device const float *freqs [[buffer(4)]], device float *idx_raw_k [[buffer(5)]],
                                 device float *idx_block_k [[buffer(6)]], constant MK &p [[buffer(8)]],
                                 uint gid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    if (p.dim != 128u || p.rot != 64u) return;
    const uint iq_units = (p.kind != 0u) ? (p.rows * p.heads) : 0u;
    const uint ik_units = p.rows;
    const uint pool_units = p.pad_r;
    const uint unit = gid / 32u;
    if (unit >= iq_units + ik_units + pool_units) return;

    if (unit < iq_units) {
        const uint r = unit / p.heads;
        const uint u = unit % p.heads;
        const uint row = p.row0 + r;
        const uint abs_pos = p.pos + row;
        device const float *iqp = arena + p.x + ulong(row) * p.xs + p.y + ulong(u) * 128u;
        float vals[4], s2 = 0.0f;
        #pragma unroll
        for (uint e = 0u; e < 4u; ++e) {
            const float v = iqp[lane + 32u * e];
            vals[e] = v;
            s2 += v * v;
        }
        const float inv = metal::precise::rsqrt(simd_sum(s2) / 128.0f + p.eps);
        float nval[4];
        #pragma unroll
        for (uint e = 0u; e < 4u; ++e) {
            const uint d = lane + 32u * e;
            nval[e] = (vals[e] * inv) * mk_load(iqn_w, p.w, p.dtype, d);
        }
        device float *iq_out = qsa_iq + ulong(r) * (p.heads * 128u) + ulong(u) * 128u;
        const float theta = float(abs_pos) * freqs[p.z + lane];
        const float c = metal::precise::cos(theta);
        const float s = metal::precise::sin(theta);
        iq_out[lane] = nval[0] * c - nval[1] * s;
        iq_out[lane + 32u] = nval[0] * s + nval[1] * c;
        iq_out[lane + 64u] = nval[2];
        iq_out[lane + 96u] = nval[3];
    } else if (unit < iq_units + ik_units) {
        const uint r = unit - iq_units;
        const uint row = p.row0 + r;
        const uint abs_pos = p.pos + row;
        device const float *ikp = arena + p.x + ulong(row) * p.xs + p.y + ulong(p.heads) * 128u;
        device float *dst = idx_raw_k + ulong(abs_pos % p.capacity) * 128u;
        #pragma unroll
        for (uint e = 0u; e < 4u; ++e) {
            const uint d = lane + 32u * e;
            dst[d] = ikp[d];
        }
    } else {
        const uint bo = unit - iq_units - ik_units;
        const uint start_abs = p.pos + p.row0;
        const uint first_r = (p.every - 1u - (start_abs % p.every)) % p.every;
        const uint abs_pos = start_abs + first_r + bo * p.every;
        const uint blk_start = abs_pos + 1u - p.every;
        float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        for (uint t = 0u; t < p.every; ++t) {
            const uint pos_t = blk_start + t;
            device const float *src_t = (pos_t >= start_abs)
                ? (arena + p.x + ulong(pos_t - p.pos) * p.xs + p.y + ulong(p.heads) * 128u)
                : (idx_raw_k + ulong(pos_t % p.capacity) * 128u);
            #pragma unroll
            for (uint e = 0u; e < 4u; ++e) {
                acc[e] += src_t[lane + 32u * e];
            }
        }
        float s2 = 0.0f;
        #pragma unroll
        for (uint e = 0u; e < 4u; ++e) {
            acc[e] /= float(p.every);
            s2 += acc[e] * acc[e];
        }
        const float inv = metal::precise::rsqrt(simd_sum(s2) / 128.0f + p.eps);
        float nval[4];
        #pragma unroll
        for (uint e = 0u; e < 4u; ++e) {
            const uint d = lane + 32u * e;
            nval[e] = (acc[e] * inv) * mk_load(ikn_w, p.s, p.sdtype, d);
        }
        const ulong dst_slot = ((p.flags & 1u) != 0u) ? (ulong(abs_pos / p.every) % p.pad_k) : (ulong(abs_pos) % p.pad_k);
        device float *dst = idx_block_k + dst_slot * 128u;
        const float theta = float(blk_start) * freqs[p.z + lane];
        const float c = metal::precise::cos(theta);
        const float s = metal::precise::sin(theta);
        dst[lane] = nval[0] * c - nval[1] * s;
        dst[lane + 32u] = nval[0] * s + nval[1] * c;
        dst[lane + 64u] = nval[2];
        dst[lane + 96u] = nval[3];
    }
}

// 4. mk_qsa_score_blocks: computes non-negative block scores for query rows [row0..row0+rows).
// Wait: qsa_iq is offset by chunk_r vs r; keep p.row0 = start row in forward, p.pad_r = row offset within qsa_iq.
// Actually even simpler: write qsa_iq/qsa_q starting at `r = 0..rows-1` in prep, and here `p.pad_r` is row offset within batch.
// Grid: ((n_max_blocks + 31) / 32 * rows) SIMDs? Each thread (b, r) computes dot across idx_heads * idx_dim.
// 1 threadgroup (256 threads) per (row r_chunk, block_tile b_tile of 8? No, 1 SIMD per (r, b)!):
// 1 SIMD per (r, block b) computes sum_{ih=0..idx_heads-1} max(dot(iq, bk), 0) * rsqrt(idx_dim).
// Grid: rows * n_blocks_max * 32.
kernel void mk_qsa_score_blocks(device const float *qsa_iq [[buffer(0)]], device const float *idx_block_k [[buffer(1)]],
                                device float *scores [[buffer(2)]], constant MK &p [[buffer(8)]],
                                uint gid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint simd = gid / 32u;
    uint r = simd / p.m;
    uint b = simd % p.m;
    if (r >= p.rows) return;
    uint abs_pos = p.pos + p.row0 + r;
    uint n_complete = (abs_pos + 1u) / p.every;
    if (b >= n_complete) return;

    device const float *iq_row = qsa_iq + ulong(p.pad_r + r) * (p.heads * p.dim);
    const ulong bk_slot = ((p.flags & 1u) != 0u) ? (ulong(b) % p.capacity) : (ulong(b * p.every + p.every - 1u) % p.capacity);
    device const float *bk = idx_block_k + bk_slot * p.dim;
    float s = 0.0f;
    if ((p.dim & 3u) == 0u) {
        const device float4 *bk4 = reinterpret_cast<const device float4 *>(bk);
        const uint d4_end = p.dim / 4u;
        for (uint ih = 0; ih < p.heads; ++ih) {
            float dot_v = 0.0f;
            const device float4 *q4 = reinterpret_cast<const device float4 *>(iq_row + ulong(ih) * p.dim);
            for (uint d4 = lane; d4 < d4_end; d4 += 32u) dot_v += dot(q4[d4], bk4[d4]);
            s += max(simd_sum(dot_v), 0.0f);
        }
    } else {
        for (uint ih = 0; ih < p.heads; ++ih) {
            float dot_v = 0.0f;
            device const float *qptr = iq_row + ulong(ih) * p.dim;
            for (uint d = lane; d < p.dim; d += 32u) dot_v += qptr[d] * bk[d];
            s += max(simd_sum(dot_v), 0.0f);
        }
    }
    if (lane == 0u) {
        scores[ulong(r) * p.m + b] = s * metal::precise::rsqrt(float(p.dim));
    }
}

// 5. mk_qsa_topk_blocks: exact 12-bit 2-pass + in-TG radix selection of top `top_k = p.n` (`<= 512`) blocks from `n_complete`.
// One 256-thread group per row r; reads `scores[r, 0..n_complete-1]`, writes uint32 block IDs to `qsa_sel[r, 0..top_k-1]`.
// Non-negative finite floats have order-preserving uint32 bit representation.
kernel void mk_qsa_topk_blocks(device const float *scores [[buffer(0)]], device uint *qsa_sel [[buffer(1)]],
                               constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                               uint lid [[thread_position_in_threadgroup]]) {
    if (tgid >= p.rows) return;
    const uint abs_pos = p.pos + p.row0 + tgid;
    const uint n_complete = (abs_pos + 1u) / p.every;
    const uint k_sel = min(p.n, n_complete);
    device uint *dst = qsa_sel + ulong(p.pad_r + tgid) * p.n;
    if (n_complete <= p.n) {
        for (uint i = lid; i < k_sel; i += 256u) dst[i] = i;
        return;
    }
    if (k_sel == 0u) return;

    device const float *row_s = scores + ulong(tgid) * p.m;
    const uint simd = lid >> 5u;
    const uint lane = lid & 31u;
    const bool aligned4 = ((p.m & 3u) == 0u);

    threadgroup atomic_uint slab[4096];
    threadgroup uint s_blk[256];
    threadgroup uint tg_off[8];
    threadgroup uint pref12_tg, gt12_tg, eq12_tg, cand_cnt_tg, thresh_tg, need_tg, tg_base;

    if (n_complete <= 2048u) {
        atomic_store_explicit(&slab[2048u + lid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (aligned4) {
            const uint n4 = n_complete >> 2u;
            device const float4 *row_s4 = reinterpret_cast<device const float4 *>(row_s);
            for (uint i = lid; i < n4; i += 256u) {
                const float4 fv = row_s4[i];
                const uint b0 = (fv.x > 0.0f && isfinite(fv.x)) ? as_type<uint>(fv.x) : 0u;
                const uint b1 = (fv.y > 0.0f && isfinite(fv.y)) ? as_type<uint>(fv.y) : 0u;
                const uint b2 = (fv.z > 0.0f && isfinite(fv.z)) ? as_type<uint>(fv.z) : 0u;
                const uint b3 = (fv.w > 0.0f && isfinite(fv.w)) ? as_type<uint>(fv.w) : 0u;
                const uint base_i = i << 2u;
                atomic_store_explicit(&slab[base_i + 0u], b0, memory_order_relaxed);
                atomic_store_explicit(&slab[base_i + 1u], b1, memory_order_relaxed);
                atomic_store_explicit(&slab[base_i + 2u], b2, memory_order_relaxed);
                atomic_store_explicit(&slab[base_i + 3u], b3, memory_order_relaxed);
                atomic_fetch_add_explicit(&slab[2048u + (b0 >> 23u)], 1u, memory_order_relaxed);
                atomic_fetch_add_explicit(&slab[2048u + (b1 >> 23u)], 1u, memory_order_relaxed);
                atomic_fetch_add_explicit(&slab[2048u + (b2 >> 23u)], 1u, memory_order_relaxed);
                atomic_fetch_add_explicit(&slab[2048u + (b3 >> 23u)], 1u, memory_order_relaxed);
            }
            if (lid < (n_complete & 3u)) {
                const uint idx = (n4 << 2u) + lid;
                const float fv = row_s[idx];
                const uint b0 = (fv > 0.0f && isfinite(fv)) ? as_type<uint>(fv) : 0u;
                atomic_store_explicit(&slab[idx], b0, memory_order_relaxed);
                atomic_fetch_add_explicit(&slab[2048u + (b0 >> 23u)], 1u, memory_order_relaxed);
            }
        } else {
            for (uint b = lid; b < n_complete; b += 256u) {
                const float fv = row_s[b];
                const uint b0 = (fv > 0.0f && isfinite(fv)) ? as_type<uint>(fv) : 0u;
                atomic_store_explicit(&slab[b], b0, memory_order_relaxed);
                atomic_fetch_add_explicit(&slab[2048u + (b0 >> 23u)], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        s_blk[255u - lid] = atomic_load_explicit(&slab[2048u + lid], memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd == 0u) {
            uint running = 0u;
            uint found_idx = 255u;
            for (uint cg = 0u; cg < 256u; cg += 32u) {
                const uint v = s_blk[cg + lane];
                const uint incl = simd_prefix_inclusive_sum(v);
                const uint tot = simd_sum(v);
                if (running + tot >= k_sel) {
                    const uint hit_mask = uint(simd_vote::vote_t(simd_ballot(running + incl >= k_sel)));
                    const uint hit_lane = ctz(hit_mask);
                    found_idx = cg + hit_lane;
                    if (hit_lane > 0u) running += simd_shuffle(incl, hit_lane - 1u);
                    break;
                }
                running += tot;
            }
            if (lane == 0u) {
                thresh_tg = 255u - found_idx;
                need_tg = k_sel - running;
                tg_base = 0u;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint pshifts[3] = { 23u, 15u, 7u };
        const uint shifts[3]  = { 15u,  7u, 0u };
        const uint masks[3]   = { 255u, 255u, 127u };
        const uint lshifts[3] = { 8u, 8u, 7u };
        for (uint st = 0u; st < 3u; ++st) {
            atomic_store_explicit(&slab[2048u + lid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint pref = thresh_tg;
            const uint psh = pshifts[st];
            const uint sh = shifts[st];
            const uint msk = masks[st];
            for (uint i = lid; i < n_complete; i += 256u) {
                const uint bits = atomic_load_explicit(&slab[i], memory_order_relaxed);
                if ((bits >> psh) == pref) {
                    atomic_fetch_add_explicit(&slab[2048u + ((bits >> sh) & msk)], 1u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            s_blk[255u - lid] = atomic_load_explicit(&slab[2048u + lid], memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd == 0u) {
                uint running = 0u;
                uint found_idx = 255u;
                const uint need = need_tg;
                for (uint cg = 0u; cg < 256u; cg += 32u) {
                    const uint v = s_blk[cg + lane];
                    const uint incl = simd_prefix_inclusive_sum(v);
                    const uint tot = simd_sum(v);
                    if (running + tot >= need) {
                        const uint hit_mask = uint(simd_vote::vote_t(simd_ballot(running + incl >= need)));
                        const uint hit_lane = ctz(hit_mask);
                        found_idx = cg + hit_lane;
                        if (hit_lane > 0u) running += simd_shuffle(incl, hit_lane - 1u);
                        break;
                    }
                    running += tot;
                }
                if (lane == 0u) {
                    const uint chosen = 255u - found_idx;
                    need_tg = need - running;
                    thresh_tg = (pref << lshifts[st]) | chosen;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const uint thresh = thresh_tg;
        for (uint pass = 0u; pass < 2u; ++pass) {
            for (uint chunk = 0u; chunk < n_complete; chunk += 256u) {
                const uint base0 = tg_base;
                if (base0 >= k_sel) break;
                const uint idx = chunk + lid;
                uint take = 0u;
                if (idx < n_complete) {
                    const uint bits = atomic_load_explicit(&slab[idx], memory_order_relaxed);
                    take = ((pass == 0u) ? (bits > thresh) : (bits == thresh)) ? 1u : 0u;
                }
                const uint loff = simd_prefix_exclusive_sum(take);
                const uint stot = simd_sum(take);
                if (lane == 0u) tg_off[simd] = stot;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (simd == 0u) {
                    const uint c = (lane < 8u) ? tg_off[lane] : 0u;
                    const uint pref = simd_prefix_exclusive_sum(c);
                    const uint ctot = simd_sum(c);
                    if (lane < 8u) tg_off[lane] = pref;
                    if (lane == 0u) tg_base = base0 + ctot;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (take != 0u) {
                    const uint slot = base0 + tg_off[simd] + loff;
                    if (slot < k_sel) dst[slot] = idx;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        return;
    }

    for (uint i = lid; i < 4096u; i += 256u) atomic_store_explicit(&slab[i], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass 1: 4096-bin histogram on top 12 bits (bits >> 19).
    if (aligned4) {
        const uint n4 = n_complete >> 2u;
        device const float4 *row_s4 = reinterpret_cast<device const float4 *>(row_s);
        for (uint i = lid; i < n4; i += 256u) {
            const float4 fv = row_s4[i];
            const uint b0 = (fv.x > 0.0f && isfinite(fv.x)) ? (as_type<uint>(fv.x) >> 19u) : 0u;
            const uint b1 = (fv.y > 0.0f && isfinite(fv.y)) ? (as_type<uint>(fv.y) >> 19u) : 0u;
            const uint b2 = (fv.z > 0.0f && isfinite(fv.z)) ? (as_type<uint>(fv.z) >> 19u) : 0u;
            const uint b3 = (fv.w > 0.0f && isfinite(fv.w)) ? (as_type<uint>(fv.w) >> 19u) : 0u;
            atomic_fetch_add_explicit(&slab[b0], 1u, memory_order_relaxed);
            atomic_fetch_add_explicit(&slab[b1], 1u, memory_order_relaxed);
            atomic_fetch_add_explicit(&slab[b2], 1u, memory_order_relaxed);
            atomic_fetch_add_explicit(&slab[b3], 1u, memory_order_relaxed);
        }
        if (lid < (n_complete & 3u)) {
            const float fv = row_s[(n4 << 2u) + lid];
            const uint b0 = (fv > 0.0f && isfinite(fv)) ? (as_type<uint>(fv) >> 19u) : 0u;
            atomic_fetch_add_explicit(&slab[b0], 1u, memory_order_relaxed);
        }
    } else {
        for (uint b = lid; b < n_complete; b += 256u) {
            const float fv = row_s[b];
            const uint b0 = (fv > 0.0f && isfinite(fv)) ? (as_type<uint>(fv) >> 19u) : 0u;
            atomic_fetch_add_explicit(&slab[b0], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel reduction into 256 descending groups of 16 bins.
    {
        const uint hi_bin = 4095u - lid * 16u;
        uint sum16 = 0u;
        #pragma unroll
        for (uint j = 0u; j < 16u; ++j) sum16 += atomic_load_explicit(&slab[hi_bin - j], memory_order_relaxed);
        s_blk[lid] = sum16;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd == 0u) {
        uint running = 0u;
        uint found_g = 255u;
        for (uint cg = 0u; cg < 256u; cg += 32u) {
            const uint v = s_blk[cg + lane];
            const uint incl = simd_prefix_inclusive_sum(v);
            const uint tot = simd_sum(v);
            if (running + tot >= k_sel) {
                const uint hit_mask = uint(simd_vote::vote_t(simd_ballot(running + incl >= k_sel)));
                const uint hit_lane = ctz(hit_mask);
                found_g = cg + hit_lane;
                const uint prev_lane = (hit_lane > 0u) ? (hit_lane - 1u) : 0u;
                const uint prev_in_cg = simd_shuffle(incl, prev_lane);
                if (hit_lane > 0u) running += prev_in_cg;
                break;
            }
            running += tot;
        }
        if (lane == 0u) {
            const uint hi_bin = 4095u - found_g * 16u;
            uint rem = k_sel - running;
            uint chosen = hi_bin - 15u;
            uint eqc = 0u;
            for (uint j = 0u; j < 16u; ++j) {
                const uint c = atomic_load_explicit(&slab[hi_bin - j], memory_order_relaxed);
                if (c >= rem) { chosen = hi_bin - j; eqc = c; break; }
                rem -= c;
                running += c;
            }
            pref12_tg = chosen;
            gt12_tg = running;
            eq12_tg = eqc;
            cand_cnt_tg = 0u;
            tg_base = 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint pref12 = pref12_tg;
    const uint tot_cand = gt12_tg + eq12_tg;

    if (tot_cand <= 2048u) {
        // Pass 2: gather candidates (bits >> 19 >= pref12) into slab[0..2047] (bits) & slab[2048..4095] (ids).
        for (uint chunk = 0u; chunk < n_complete; chunk += 1024u) {
            const uint base_c = cand_cnt_tg;
            const uint b0 = chunk + lid * 4u;
            uint bits4[4] = {0u, 0u, 0u, 0u};
            uint mask4 = 0u;
            if (aligned4 && b0 + 3u < n_complete) {
                const float4 fv = *reinterpret_cast<device const float4 *>(row_s + b0);
                bits4[0] = (fv.x > 0.0f && isfinite(fv.x)) ? as_type<uint>(fv.x) : 0u;
                bits4[1] = (fv.y > 0.0f && isfinite(fv.y)) ? as_type<uint>(fv.y) : 0u;
                bits4[2] = (fv.z > 0.0f && isfinite(fv.z)) ? as_type<uint>(fv.z) : 0u;
                bits4[3] = (fv.w > 0.0f && isfinite(fv.w)) ? as_type<uint>(fv.w) : 0u;
                if ((bits4[0] >> 19u) >= pref12) mask4 |= 1u;
                if ((bits4[1] >> 19u) >= pref12) mask4 |= 2u;
                if ((bits4[2] >> 19u) >= pref12) mask4 |= 4u;
                if ((bits4[3] >> 19u) >= pref12) mask4 |= 8u;
            } else {
                for (uint j = 0u; j < 4u; ++j) {
                    if (b0 + j < n_complete) {
                        const float fv = row_s[b0 + j];
                        bits4[j] = (fv > 0.0f && isfinite(fv)) ? as_type<uint>(fv) : 0u;
                        if ((bits4[j] >> 19u) >= pref12) mask4 |= (1u << j);
                    }
                }
            }
            const uint cnt = popcount(mask4);
            const uint loff = simd_prefix_exclusive_sum(cnt);
            const uint stot = simd_sum(cnt);
            if (lane == 0u) tg_off[simd] = stot;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd == 0u) {
                const uint c = (lane < 8u) ? tg_off[lane] : 0u;
                const uint pref = simd_prefix_exclusive_sum(c);
                const uint ctot = simd_sum(c);
                if (lane < 8u) tg_off[lane] = pref;
                if (lane == 0u) cand_cnt_tg = base_c + ctot;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (mask4 != 0u) {
                uint pos = base_c + tg_off[simd] + loff;
                for (uint j = 0u; j < 4u; ++j) {
                    if ((mask4 & (1u << j)) != 0u) {
                        atomic_store_explicit(&slab[pos], bits4[j], memory_order_relaxed);
                        atomic_store_explicit(&slab[2048u + pos], b0 + j, memory_order_relaxed);
                        pos++;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const uint n_cand = cand_cnt_tg;
        threadgroup atomic_uint h16[16];
        if (lid == 0u) {
            thresh_tg = pref12;
            need_tg = k_sel - gt12_tg;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint shifts[5] = { 16u, 12u, 8u, 4u, 0u };
        const uint masks[5] = { 7u, 15u, 15u, 15u, 15u };
        const uint pshifts[5] = { 19u, 16u, 12u, 8u, 4u };
        const uint lshifts[5] = { 3u, 4u, 4u, 4u, 4u };
        for (uint st = 0u; st < 5u; ++st) {
            if (lid < 16u) atomic_store_explicit(&h16[lid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint pref = thresh_tg;
            const uint sh = shifts[st];
            const uint psh = pshifts[st];
            const uint msk = masks[st];
            for (uint i = lid; i < n_cand; i += 256u) {
                const uint bits = atomic_load_explicit(&slab[i], memory_order_relaxed);
                if ((bits >> psh) == pref) {
                    atomic_fetch_add_explicit(&h16[(bits >> sh) & msk], 1u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (lid == 0u) {
                uint rem = need_tg;
                uint chosen = 0u;
                for (int d = int(msk); d >= 0; --d) {
                    const uint c = atomic_load_explicit(&h16[d], memory_order_relaxed);
                    if (c >= rem) { chosen = uint(d); break; }
                    rem -= c;
                }
                need_tg = rem;
                thresh_tg = (pref << lshifts[st]) | chosen;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const uint thresh = thresh_tg;
        for (uint pass = 0u; pass < 2u; ++pass) {
            for (uint chunk = 0u; chunk < n_cand; chunk += 256u) {
                const uint base0 = tg_base;
                if (base0 >= k_sel) break;
                const uint idx = chunk + lid;
                uint take = 0u;
                if (idx < n_cand) {
                    const uint bits = atomic_load_explicit(&slab[idx], memory_order_relaxed);
                    take = ((pass == 0u) ? (bits > thresh) : (bits == thresh)) ? 1u : 0u;
                }
                const uint loff = simd_prefix_exclusive_sum(take);
                const uint stot = simd_sum(take);
                if (lane == 0u) tg_off[simd] = stot;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (simd == 0u) {
                    const uint c = (lane < 8u) ? tg_off[lane] : 0u;
                    const uint pref = simd_prefix_exclusive_sum(c);
                    const uint ctot = simd_sum(c);
                    if (lane < 8u) tg_off[lane] = pref;
                    if (lane == 0u) tg_base = base0 + ctot;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (take != 0u) {
                    const uint slot = base0 + tg_off[simd] + loff;
                    if (slot < k_sel) dst[slot] = atomic_load_explicit(&slab[2048u + idx], memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    } else {
        // Fallback when >2048 candidates fall in bits >= pref12 (heavy ties).
        threadgroup atomic_uint h16[16];
        if (lid == 0u) {
            thresh_tg = pref12;
            need_tg = k_sel - gt12_tg;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint shifts[5] = { 16u, 12u, 8u, 4u, 0u };
        const uint masks[5] = { 7u, 15u, 15u, 15u, 15u };
        const uint pshifts[5] = { 19u, 16u, 12u, 8u, 4u };
        const uint lshifts[5] = { 3u, 4u, 4u, 4u, 4u };
        for (uint st = 0u; st < 5u; ++st) {
            if (lid < 16u) atomic_store_explicit(&h16[lid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint pref = thresh_tg;
            const uint sh = shifts[st];
            const uint psh = pshifts[st];
            const uint msk = masks[st];
            for (uint b = lid; b < n_complete; b += 256u) {
                const float fv = row_s[b];
                const uint bits = (fv > 0.0f && isfinite(fv)) ? as_type<uint>(fv) : 0u;
                if ((bits >> psh) == pref) {
                    atomic_fetch_add_explicit(&h16[(bits >> sh) & msk], 1u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (lid == 0u) {
                uint rem = need_tg;
                uint chosen = 0u;
                for (int d = int(msk); d >= 0; --d) {
                    const uint c = atomic_load_explicit(&h16[d], memory_order_relaxed);
                    if (c >= rem) { chosen = uint(d); break; }
                    rem -= c;
                }
                need_tg = rem;
                thresh_tg = (pref << lshifts[st]) | chosen;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const uint thresh = thresh_tg;
        for (uint pass = 0u; pass < 2u; ++pass) {
            for (uint chunk = 0u; chunk < n_complete; chunk += 256u) {
                const uint base0 = tg_base;
                if (base0 >= k_sel) break;
                const uint b = chunk + lid;
                uint take = 0u;
                if (b < n_complete) {
                    const float fv = row_s[b];
                    const uint bits = (fv > 0.0f && isfinite(fv)) ? as_type<uint>(fv) : 0u;
                    take = ((pass == 0u) ? (bits > thresh) : (bits == thresh)) ? 1u : 0u;
                }
                const uint loff = simd_prefix_exclusive_sum(take);
                const uint stot = simd_sum(take);
                if (lane == 0u) tg_off[simd] = stot;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (simd == 0u) {
                    const uint c = (lane < 8u) ? tg_off[lane] : 0u;
                    const uint pref = simd_prefix_exclusive_sum(c);
                    const uint ctot = simd_sum(c);
                    if (lane < 8u) tg_off[lane] = pref;
                    if (lane == 0u) tg_base = base0 + ctot;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (take != 0u) {
                    const uint slot = base0 + tg_off[simd] + loff;
                    if (slot < k_sel) dst[slot] = b;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

// 6. mk_qsa_attn_dense: causal GQA (kv_len <= budget) + fused sigmoid gate from qsa_in.
// Buffers: 0=arena, 1=qsa_q, 2=k_cache, 3=v_cache.
constant uint MK_QSA_SIMDS = 8;
kernel void mk_qsa_attn_dense(device float *arena [[buffer(0)]], device const float *qsa_q [[buffer(1)]],
                              device const float *k_cache [[buffer(2)]], device const float *v_cache [[buffer(3)]],
                              constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                              uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float maxes[MK_QSA_SIMDS], sums[MK_QSA_SIMDS], outs[MK_QSA_SIMDS][256];
    uint r = tgid / p.heads, h = tgid % p.heads;
    if (r >= p.rows) return;
    uint row = p.row0 + r;
    uint position = p.pos + row;
    uint kvh = h / (p.heads / p.kv_heads);
    uint E = (p.dim + 31u) / 32u;
    float q[8], o[8];
    device const float *qp = qsa_q + ulong(r) * (p.heads * p.dim) + ulong(h) * p.dim;
    for (uint e = 0; e < 8u; ++e) {
        uint d = lane + 32u * e;
        q[e] = (e < E && d < p.dim) ? p.scale * qp[d] : 0.0f;
        o[e] = 0.0f;
    }
    float m = -INFINITY, l = 0.0f;
    for (uint t = simd; t <= position; t += MK_QSA_SIMDS) {
        ulong base = ulong(t % p.capacity) * (p.kv_heads * p.dim) + ulong(kvh) * p.dim;
        float dot = 0.0f;
        for (uint e = 0; e < E; ++e) { uint d = lane + 32u * e; if (d < p.dim) dot += q[e] * k_cache[base + d]; }
        dot = simd_sum(dot);
        float nm = max(m, dot);
        float f = (l == 0.0f) ? 0.0f : metal::precise::exp(m - nm);
        float es = metal::precise::exp(dot - nm);
        m = nm;
        l = l * f + es;
        for (uint e = 0; e < E; ++e) { uint d = lane + 32u * e; if (d < p.dim) o[e] = o[e] * f + es * v_cache[base + d]; }
    }
    if (lane == 0u) { maxes[simd] = m; sums[simd] = l; }
    for (uint e = 0; e < E; ++e) { uint d = lane + 32u * e; if (d < p.dim) outs[simd][d] = o[e]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd != 0u) return;
    float M = maxes[0];
    for (uint s = 1; s < MK_QSA_SIMDS; ++s) M = max(M, maxes[s]);
    float total = 0.0f;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint s = 0; s < MK_QSA_SIMDS; ++s) {
        float f = sums[s] == 0.0f ? 0.0f : metal::precise::exp(maxes[s] - M);
        total += sums[s] * f;
        for (uint e = 0; e < E; ++e) { uint d = lane + 32u * e; if (d < p.dim) acc[e] += outs[s][d] * f; }
    }
    device const float *gate_p = arena + p.x + ulong(row) * p.xs + ulong(h) * (2u * p.dim) + p.dim;
    device float *out = arena + p.y + ulong(row) * p.ys + ulong(h) * p.dim;
    for (uint e = 0; e < E; ++e) {
        uint d = lane + 32u * e;
        if (d < p.dim) out[d] = (acc[e] / total) * mk_sigmoid(gate_p[d]);
    }
}

// 7. mk_qsa_attn_sparse: attends top-m selected complete blocks + partial tail block + fused sigmoid gate.
// Buffers: 0=arena, 1=qsa_q, 2=k_cache, 3=v_cache, 4=qsa_sel.
// p.m = top_blocks (e.g. 512), p.every = compress_ratio (4).
kernel void mk_qsa_attn_sparse(device float *arena [[buffer(0)]], device const float *qsa_q [[buffer(1)]],
                               device const float *k_cache [[buffer(2)]], device const float *v_cache [[buffer(3)]],
                               device const uint *qsa_sel [[buffer(4)]], constant MK &p [[buffer(8)]],
                               uint tgid [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float maxes[MK_QSA_SIMDS], sums[MK_QSA_SIMDS], outs[MK_QSA_SIMDS][256];
    uint r = tgid / p.heads, h = tgid % p.heads;
    if (r >= p.rows) return;
    uint row = p.row0 + r;
    uint position = p.pos + row;
    uint n_complete = (position + 1u) / p.every;
    uint n_sel = min(p.m, n_complete);
    uint partial_start = n_complete * p.every;
    uint partial_len = position + 1u - partial_start;
    uint total_toks = n_sel * p.every + partial_len;

    uint kvh = h / (p.heads / p.kv_heads);
    uint E = (p.dim + 31u) / 32u;
    float q[8], o[8];
    device const float *qp = qsa_q + ulong(r) * (p.heads * p.dim) + ulong(h) * p.dim;
    for (uint e = 0; e < 8u; ++e) {
        uint d = lane + 32u * e;
        q[e] = (e < E && d < p.dim) ? p.scale * qp[d] : 0.0f;
        o[e] = 0.0f;
    }
    device const uint *sel_row = qsa_sel + ulong(r) * p.m;
    float m = -INFINITY, l = 0.0f;
    for (uint idx = simd; idx < total_toks; idx += MK_QSA_SIMDS) {
        uint t;
        if (idx < n_sel * p.every) {
            uint blk = sel_row[idx / p.every];
            t = blk * p.every + (idx % p.every);
        } else {
            t = partial_start + (idx - n_sel * p.every);
        }
        ulong base = ulong(t % p.capacity) * (p.kv_heads * p.dim) + ulong(kvh) * p.dim;
        float dot = 0.0f;
        for (uint e = 0; e < E; ++e) { uint d = lane + 32u * e; if (d < p.dim) dot += q[e] * k_cache[base + d]; }
        dot = simd_sum(dot);
        float nm = max(m, dot);
        float f = (l == 0.0f) ? 0.0f : metal::precise::exp(m - nm);
        float es = metal::precise::exp(dot - nm);
        m = nm;
        l = l * f + es;
        for (uint e = 0; e < E; ++e) { uint d = lane + 32u * e; if (d < p.dim) o[e] = o[e] * f + es * v_cache[base + d]; }
    }
    if (lane == 0u) { maxes[simd] = m; sums[simd] = l; }
    for (uint e = 0; e < E; ++e) { uint d = lane + 32u * e; if (d < p.dim) outs[simd][d] = o[e]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd != 0u) return;
    float M = maxes[0];
    for (uint s = 1; s < MK_QSA_SIMDS; ++s) M = max(M, maxes[s]);
    float total = 0.0f;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint s = 0; s < MK_QSA_SIMDS; ++s) {
        float f = sums[s] == 0.0f ? 0.0f : metal::precise::exp(maxes[s] - M);
        total += sums[s] * f;
        for (uint e = 0; e < E; ++e) { uint d = lane + 32u * e; if (d < p.dim) acc[e] += outs[s][d] * f; }
    }
    device const float *gate_p = arena + p.x + ulong(row) * p.xs + ulong(h) * (2u * p.dim) + p.dim;
    device float *out = arena + p.y + ulong(row) * p.ys + ulong(h) * p.dim;
    for (uint e = 0; e < E; ++e) {
        uint d = lane + 32u * e;
        if (d < p.dim) out[d] = (acc[e] / total) * mk_sigmoid(gate_p[d]);
    }
}

// ---- Deferred-Commit GDN Tape -----------------------------------------------
// Tape row layout per GDN layer (stride = key_dim + val_dim + 2 * v_heads floats):
//   [ k_norm (kv_heads * dim) | v (v_heads * m) | g_val (v_heads) | beta_val (v_heads) ]
kernel void mk_gdn_verify_tape(device const uchar *a_log [[buffer(0)]], device const uchar *dt_bias [[buffer(1)]],
                               device float *arena [[buffer(2)]], device float *state [[buffer(3)]],
                               device const float *tape_prev [[buffer(4)]], device float *tape_curr [[buffer(5)]],
                               constant MK &p [[buffer(8)]], uint gid [[thread_position_in_grid]],
                               uint tg [[threads_per_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    uint simd_id = gid / 32u;
    if (simd_id >= p.heads * p.m) return;
    uint hv = simd_id / p.m;
    uint dv = simd_id % p.m;
    uint hk = hv / (p.heads / p.kv_heads);
    uint key_dim = p.kv_heads * p.dim;
    uint val_dim = p.heads * p.m;
    uint E = (p.dim + 31u) / 32u;

    device float *st_ptr = state + (ulong(hv) * p.m + dv) * p.dim;
    float a_exp = metal::precise::exp(mk_load(a_log, p.w, p.dtype, hv));
    float dt_b = mk_load(dt_bias, p.s, p.sdtype, hv);
    float scale_q = metal::rsqrt(float(p.dim));

    // Fast path for dim==128 with 4-float aligned tape and 4 SIMDs/TG sharing (hv, q, k, g, beta).
    const bool tg_shared = (p.dim == 128u) && ((p.m % 4u) == 0u) && ((p.x & 3u) == 0u) && ((p.xs & 3u) == 0u) && ((p.capacity & 3u) == 0u) && (tg == 128u);
    alignas(16) threadgroup float tg_qn[128];
    alignas(16) threadgroup float tg_kn[128];
    threadgroup float tg_gb[2];

    if (tg_shared) {
        device float4 *st4_ptr = reinterpret_cast<device float4 *>(st_ptr);
        float4 st4 = st4_ptr[lane];
        for (uint fr = 0u; fr < p.taps; ++fr) {
            device const float *tr = tape_prev + ulong(fr) * p.capacity;
            float4 kn4 = reinterpret_cast<const device float4 *>(tr + ulong(hk) * 128u)[lane];
            float v_val = tr[key_dim + ulong(hv) * p.m + dv];
            float g_val = tr[key_dim + val_dim + hv];
            float beta_val = tr[key_dim + val_dim + p.heads + hv];
            st4 *= g_val;
            float kv_mem = simd_sum(dot(st4, kn4));
            st4 += kn4 * ((v_val - kv_mem) * beta_val);
        }
        if (p.taps > 0u) st4_ptr[lane] = st4;

        bool write_k = (hv % (p.heads / p.kv_heads)) == 0u && (simd == 0u) && (dv == 0u);
        for (uint r = 0u; r < p.rows; ++r) {
            uint row = p.row0 + r;
            device const float *row_qkv = arena + p.x + ulong(row) * p.xs;
            float v_val = row_qkv[2u * key_dim + ulong(hv) * p.m + dv];
            device float *tc = tape_curr + ulong(r) * p.capacity;
            if (simd == 0u) {
                float a_val = arena[p.y + ulong(row) * p.ys + hv];
                float b_val = arena[p.z + ulong(row) * p.zs + hv];
                float sp_in = a_val + dt_b;
                float sp = sp_in > 20.0f ? sp_in : metal::precise::log(1.0f + metal::precise::exp(sp_in));
                float g_val = metal::precise::exp(-a_exp * sp);
                float beta_val = mk_sigmoid(b_val);
                float4 qq4 = reinterpret_cast<const device float4 *>(row_qkv + ulong(hk) * 128u)[lane];
                float4 kk4 = reinterpret_cast<const device float4 *>(row_qkv + key_dim + ulong(hk) * 128u)[lane];
                float q_inv = metal::rsqrt(simd_sum(dot(qq4, qq4)) + p.eps) * scale_q;
                float k_inv = metal::rsqrt(simd_sum(dot(kk4, kk4)) + p.eps);
                float4 qn4 = qq4 * q_inv;
                float4 kn4 = kk4 * k_inv;
                reinterpret_cast<threadgroup float4 *>(tg_qn)[lane] = qn4;
                reinterpret_cast<threadgroup float4 *>(tg_kn)[lane] = kn4;
                if (write_k) reinterpret_cast<device float4 *>(tc + ulong(hk) * 128u)[lane] = kn4;
                if (lane == 0u) {
                    tg_gb[0] = g_val;
                    tg_gb[1] = beta_val;
                    if (dv == 0u) {
                        tc[key_dim + val_dim + hv] = g_val;
                        tc[key_dim + val_dim + p.heads + hv] = beta_val;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (lane == 0u) tc[key_dim + ulong(hv) * p.m + dv] = v_val;
            float4 qn4 = reinterpret_cast<threadgroup float4 *>(tg_qn)[lane];
            float4 kn4 = reinterpret_cast<threadgroup float4 *>(tg_kn)[lane];
            float g_val = tg_gb[0];
            float beta_val = tg_gb[1];
            st4 *= g_val;
            float kv_mem = simd_sum(dot(st4, kn4));
            st4 += kn4 * ((v_val - kv_mem) * beta_val);
            float out = simd_sum(dot(st4, qn4));
            if (lane == 0u) arena[p.every + ulong(row) * p.pad_k + ulong(hv) * p.m + dv] = out;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }

    float st[8];
    for (uint e = 0; e < E; ++e) {
        uint c = E * lane + e;
        st[e] = (c < p.dim) ? st_ptr[c] : 0.0f;
    }

    // Fold accepted rows from previous speculative tape into registers and commit to global `state`.
    for (uint fr = 0; fr < p.taps; ++fr) {
        device const float *tr = tape_prev + ulong(fr) * p.capacity;
        device const float *kn_ptr = tr + ulong(hk) * p.dim;
        float v_val = tr[key_dim + ulong(hv) * p.m + dv];
        float g_val = tr[key_dim + val_dim + hv];
        float beta_val = tr[key_dim + val_dim + p.heads + hv];
        float kv_mem = 0.0f;
        float kn[8];
        for (uint e = 0; e < E; ++e) {
            uint c = E * lane + e;
            float kval = (c < p.dim) ? kn_ptr[c] : 0.0f;
            kn[e] = kval;
            st[e] *= g_val;
            kv_mem += st[e] * kval;
        }
        kv_mem = simd_sum(kv_mem);
        float delta = (v_val - kv_mem) * beta_val;
        for (uint e = 0; e < E; ++e) st[e] += kn[e] * delta;
    }
    if (p.taps > 0u) {
        for (uint e = 0; e < E; ++e) {
            uint c = E * lane + e;
            if (c < p.dim) st_ptr[c] = st[e];
        }
    }

    bool write_k = (hv % (p.heads / p.kv_heads)) == 0u && dv == 0u;
    bool write_scalar = dv == 0u && lane == 0u;

    for (uint r = 0; r < p.rows; ++r) {
        uint row = p.row0 + r;
        device const float *row_qkv = arena + p.x + ulong(row) * p.xs;
        device const float *q_ptr = row_qkv + ulong(hk) * p.dim;
        device const float *k_ptr = row_qkv + key_dim + ulong(hk) * p.dim;
        float v_val = row_qkv[2u * key_dim + ulong(hv) * p.m + dv];
        float a_val = arena[p.y + ulong(row) * p.ys + hv];
        float b_val = arena[p.z + ulong(row) * p.zs + hv];

        float sp_in = a_val + dt_b;
        float sp = sp_in > 20.0f ? sp_in : metal::precise::log(1.0f + metal::precise::exp(sp_in));
        float g_val = metal::precise::exp(-a_exp * sp);
        float beta_val = mk_sigmoid(b_val);

        float qv[8], kv[8], q2 = 0.0f, k2 = 0.0f;
        for (uint e = 0; e < E; ++e) {
            uint c = E * lane + e;
            float qq = (c < p.dim) ? q_ptr[c] : 0.0f;
            float kk = (c < p.dim) ? k_ptr[c] : 0.0f;
            qv[e] = qq; kv[e] = kk;
            q2 += qq * qq; k2 += kk * kk;
        }
        float q_inv = metal::rsqrt(simd_sum(q2) + p.eps) * scale_q;
        float k_inv = metal::rsqrt(simd_sum(k2) + p.eps);

        device float *tc = tape_curr + ulong(r) * p.capacity;
        float kv_mem = 0.0f;
        for (uint e = 0; e < E; ++e) {
            float kn = kv[e] * k_inv;
            st[e] *= g_val;
            kv_mem += st[e] * kn;
            uint c = E * lane + e;
            if (write_k && c < p.dim) tc[ulong(hk) * p.dim + c] = kn;
        }
        if (lane == 0u) tc[key_dim + ulong(hv) * p.m + dv] = v_val;
        if (write_scalar) {
            tc[key_dim + val_dim + hv] = g_val;
            tc[key_dim + val_dim + p.heads + hv] = beta_val;
        }
        kv_mem = simd_sum(kv_mem);
        float delta = (v_val - kv_mem) * beta_val;

        float out = 0.0f;
        for (uint e = 0; e < E; ++e) {
            st[e] += (kv[e] * k_inv) * delta;
            out += st[e] * (qv[e] * q_inv);
        }
        out = simd_sum(out);
        if (lane == 0u) arena[p.every + ulong(row) * p.pad_k + ulong(hv) * p.m + dv] = out;
    }
}

kernel void mk_gdn_flush_tape(device float *state [[buffer(0)]], device const float *tape_prev [[buffer(1)]],
                              constant MK &p [[buffer(8)]], uint gid [[thread_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]]) {
    if (p.taps == 0u) return;
    uint simd_id = gid / 32u;
    if (simd_id >= p.heads * p.m) return;
    uint hv = simd_id / p.m;
    uint dv = simd_id % p.m;
    uint hk = hv / (p.heads / p.kv_heads);
    uint key_dim = p.kv_heads * p.dim;
    uint val_dim = p.heads * p.m;
    uint E = (p.dim + 31u) / 32u;

    device float *st_ptr = state + (ulong(hv) * p.m + dv) * p.dim;
    if (p.dim == 128u && ((p.capacity & 3u) == 0u)) {
        device float4 *st4_ptr = reinterpret_cast<device float4 *>(st_ptr);
        float4 st4 = st4_ptr[lane];
        for (uint fr = 0u; fr < p.taps; ++fr) {
            device const float *tr = tape_prev + ulong(fr) * p.capacity;
            float4 kn4 = reinterpret_cast<const device float4 *>(tr + ulong(hk) * 128u)[lane];
            float v_val = tr[key_dim + ulong(hv) * p.m + dv];
            float g_val = tr[key_dim + val_dim + hv];
            float beta_val = tr[key_dim + val_dim + p.heads + hv];
            st4 *= g_val;
            float kv_mem = simd_sum(dot(st4, kn4));
            st4 += kn4 * ((v_val - kv_mem) * beta_val);
        }
        st4_ptr[lane] = st4;
        return;
    }
    float st[8];
    for (uint e = 0; e < E; ++e) {
        uint c = E * lane + e;
        st[e] = (c < p.dim) ? st_ptr[c] : 0.0f;
    }
    for (uint fr = 0; fr < p.taps; ++fr) {
        device const float *tr = tape_prev + ulong(fr) * p.capacity;
        device const float *kn_ptr = tr + ulong(hk) * p.dim;
        float v_val = tr[key_dim + ulong(hv) * p.m + dv];
        float g_val = tr[key_dim + val_dim + hv];
        float beta_val = tr[key_dim + val_dim + p.heads + hv];
        float kv_mem = 0.0f;
        float kn[8];
        for (uint e = 0; e < E; ++e) {
            uint c = E * lane + e;
            float kval = (c < p.dim) ? kn_ptr[c] : 0.0f;
            kn[e] = kval;
            st[e] *= g_val;
            kv_mem += st[e] * kval;
        }
        kv_mem = simd_sum(kv_mem);
        float delta = (v_val - kv_mem) * beta_val;
        for (uint e = 0; e < E; ++e) st[e] += kn[e] * delta;
    }
    for (uint e = 0; e < E; ++e) {
        uint c = E * lane + e;
        if (c < p.dim) st_ptr[c] = st[e];
    }
}

// Fused pre-GDN store + causal conv + silu: grid = p.n threads (1 thread/channel across all rows).
// Buffers: 0=conv_ring, 1=conv_w, 2=arena. Requires p.taps <= 8.
kernel void mk_gdn_prep_conv_silu(device float *ring [[buffer(0)]], device const uchar *cw [[buffer(1)]],
                                  device float *arena [[buffer(2)]], constant MK &p [[buffer(8)]],
                                  uint c [[thread_position_in_grid]]) {
    if (c >= p.n || p.taps == 0u || p.taps > 8u) return;
    float hist[8];
    float wt[8];
    const uint taps = p.taps;
    for (uint k = 0u; k < taps; ++k) wt[k] = mk_load(cw, p.w, p.dtype, ulong(c) * taps + k);
    long pos0 = long(p.pos) + long(p.row0);
    for (uint k = 0u; k + 1u < taps; ++k) {
        long q = pos0 - long(taps - 1u) + long(k);
        hist[k] = q < 0 ? 0.0f : ring[ulong(q % p.capacity) * p.n + c];
    }
    for (uint r = 0u; r < p.rows; ++r) {
        uint row = p.row0 + r;
        float x = arena[p.x + ulong(row) * p.xs + c];
        ring[ulong((p.pos + row) % p.capacity) * p.n + c] = x;
        hist[taps - 1u] = x;
        float acc = 0.0f;
        for (uint k = 0u; k < taps; ++k) acc += wt[k] * hist[k];
        arena[p.y + ulong(row) * p.ys + c] = acc * mk_sigmoid(acc);
        for (uint k = 0u; k + 1u < taps; ++k) hist[k] = hist[k + 1u];
    }
}

// Vectorized 4-channel causal conv+SiLU for taps == 4, aligned float4 arena/ring, rows <= 16.
// Grid: p.n / 4 threads, group min(p.n / 4, 32). Buffers: 0=conv_ring, 1=conv_w, 2=arena.
kernel void mk_gdn_prep_conv_silu_vec4_t4(device float *ring [[buffer(0)]], device const uchar *cw [[buffer(1)]],
                                          device float *arena [[buffer(2)]], constant MK &p [[buffer(8)]],
                                          uint c4 [[thread_position_in_grid]]) {
    const uint n4 = p.n >> 2u;
    if (p.taps != 4u || (p.n & 3u) != 0u || p.capacity == 0u || c4 >= n4) return;
    const uint c = c4 << 2u;
    const float4 t0 = mk_load4(cw, p.w, p.dtype, ulong(c + 0u) * 4ul);
    const float4 t1 = mk_load4(cw, p.w, p.dtype, ulong(c + 1u) * 4ul);
    const float4 t2 = mk_load4(cw, p.w, p.dtype, ulong(c + 2u) * 4ul);
    const float4 t3 = mk_load4(cw, p.w, p.dtype, ulong(c + 3u) * 4ul);
    const float4 wt0 = float4(t0.x, t1.x, t2.x, t3.x);
    const float4 wt1 = float4(t0.y, t1.y, t2.y, t3.y);
    const float4 wt2 = float4(t0.z, t1.z, t2.z, t3.z);
    const float4 wt3 = float4(t0.w, t1.w, t2.w, t3.w);
    device float4 *ring4 = reinterpret_cast<device float4 *>(ring);
    const ulong cap = ulong(p.capacity);
    const ulong pos0 = ulong(p.pos) + ulong(p.row0);
    float4 h0 = (pos0 >= 3ul) ? ring4[((pos0 - 3ul) % cap) * n4 + c4] : float4(0.0f);
    float4 h1 = (pos0 >= 2ul) ? ring4[((pos0 - 2ul) % cap) * n4 + c4] : float4(0.0f);
    float4 h2 = (pos0 >= 1ul) ? ring4[((pos0 - 1ul) % cap) * n4 + c4] : float4(0.0f);
    uint slot = uint(pos0 % cap);
    const uint cap32 = p.capacity;
    for (uint r = 0u; r < p.rows; ++r) {
        const uint row = p.row0 + r;
        const float4 x = *reinterpret_cast<const device float4 *>(arena + p.x + ulong(row) * p.xs + c);
        ring4[ulong(slot) * n4 + c4] = x;
        slot += 1u;
        if (slot == cap32) slot = 0u;
        float4 acc = wt0 * h0;
        acc += wt1 * h1;
        acc += wt2 * h2;
        acc += wt3 * x;
        *reinterpret_cast<device float4 *>(arena + p.y + ulong(row) * p.ys + c) =
            float4(acc.x * mk_sigmoid(acc.x), acc.y * mk_sigmoid(acc.y),
                   acc.z * mk_sigmoid(acc.z), acc.w * mk_sigmoid(acc.w));
        h0 = h1;
        h1 = h2;
        h2 = x;
    }
}

// Fused post-GDN RMSNorm(group=128) + SiLU/sigmoid gate mul: grid = rows * heads * 32. Buffers: 0=norm_w, 1=arena.
kernel void mk_gdn_norm_gate(device const uchar *nw [[buffer(0)]], device float *arena [[buffer(1)]],
                             constant MK &p [[buffer(8)]], uint gid [[thread_position_in_grid]],
                             uint lane [[thread_index_in_simdgroup]]) {
    const uint simd = gid / 32u;
    const uint r = simd / p.heads;
    const uint h = simd % p.heads;
    if (r >= p.rows) return;
    const uint row = p.row0 + r;
    const device float4 *xp = reinterpret_cast<const device float4 *>(arena + p.x + ulong(row) * p.xs + ulong(h) * 128u);
    const device float4 *zp = reinterpret_cast<const device float4 *>(arena + p.z + ulong(row) * p.zs + ulong(h) * 128u);
    device float4 *yp = reinterpret_cast<device float4 *>(arena + p.y + ulong(row) * p.ys + ulong(h) * 128u);
    float4 xv = xp[lane];
    float inv = metal::precise::rsqrt(simd_sum(dot(xv, xv)) / 128.0f + p.eps);
    float4 zv = zp[lane];
    float4 gate = (p.act_b == 2u)
        ? float4(mk_sigmoid(zv.x), mk_sigmoid(zv.y), mk_sigmoid(zv.z), mk_sigmoid(zv.w))
        : float4(zv.x * mk_sigmoid(zv.x), zv.y * mk_sigmoid(zv.y), zv.z * mk_sigmoid(zv.z), zv.w * mk_sigmoid(zv.w));
    const float4 wv = mk_load4(nw, p.w, p.dtype, ulong(lane) * 4ul);
    yp[lane] = (xv * inv * wv) * gate;
}

// ---- Striped GQA-8 QSA attention (D == 256, Hq == 8 * Hkv) ------------------
// 8 SIMDs/TG share 1 KV head via cooperative 2KB threadgroup K/V buffer (8x less KV DRAM traffic).
// Grid: rows * kv_heads * stripes * 256, group 256. Buffers: 0=qsa_q, 1=k_cache, 2=v_cache, 3=partials[, 4=qsa_sel].
kernel void mk_qsa_attn_dense_striped(device const float *qsa_q [[buffer(0)]], device const float *k_cache [[buffer(1)]],
                                      device const float *v_cache [[buffer(2)]], device float *partials [[buffer(3)]],
                                      constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                      uint lid [[thread_position_in_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup float k_tg[256];
    alignas(16) threadgroup float v_tg[256];
    const uint S = p.taps;
    const uint r = tgid / (p.kv_heads * S);
    const uint rem = tgid % (p.kv_heads * S);
    const uint kvh = rem / S;
    const uint stripe = rem % S;
    if (r >= p.rows) return;
    const uint row = p.row0 + r;
    const uint position = p.pos + row;
    const uint h = kvh * 8u + simd;

    const device float4 *qp4 = reinterpret_cast<const device float4 *>(qsa_q + ulong(r) * (p.heads * 256u) + ulong(h) * 256u);
    const float4 q0 = qp4[lane] * p.scale;
    const float4 q1 = qp4[lane + 32u] * p.scale;
    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    float m = -INFINITY, l = 0.0f;

    const threadgroup float4 *kt4 = reinterpret_cast<const threadgroup float4 *>(k_tg);
    const threadgroup float4 *vt4 = reinterpret_cast<const threadgroup float4 *>(v_tg);
    for (uint t = stripe; t <= position; t += S) {
        const ulong base = ulong(t % p.capacity) * (p.kv_heads * 256u) + ulong(kvh) * 256u;
        k_tg[lid] = k_cache[base + lid];
        v_tg[lid] = v_cache[base + lid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float dot_v = simd_sum(dot(q0, kt4[lane]) + dot(q1, kt4[lane + 32u]));
        const float nm = max(m, dot_v);
        const float f = (l == 0.0f) ? 0.0f : metal::precise::exp(m - nm);
        const float es = metal::precise::exp(dot_v - nm);
        m = nm;
        l = l * f + es;
        o0 = o0 * f + es * vt4[lane];
        o1 = o1 * f + es * vt4[lane + 32u];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float *dst = partials + ((ulong(r) * p.heads + h) * S + stripe) * 258u;
    reinterpret_cast<device float4 *>(dst)[lane] = o0;
    reinterpret_cast<device float4 *>(dst)[lane + 32u] = o1;
    if (lane == 0u) {
        dst[256] = m;
        dst[257] = l;
    }
}

kernel void mk_qsa_attn_sparse_striped(device const float *qsa_q [[buffer(0)]], device const float *k_cache [[buffer(1)]],
                                       device const float *v_cache [[buffer(2)]], device float *partials [[buffer(3)]],
                                       device const uint *qsa_sel [[buffer(4)]], constant MK &p [[buffer(8)]],
                                       uint tgid [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]],
                                       uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup float k_tg[256];
    alignas(16) threadgroup float v_tg[256];
    const uint S = p.taps;
    const uint r = tgid / (p.kv_heads * S);
    const uint rem = tgid % (p.kv_heads * S);
    const uint kvh = rem / S;
    const uint stripe = rem % S;
    if (r >= p.rows) return;
    const uint row = p.row0 + r;
    const uint position = p.pos + row;
    const uint h = kvh * 8u + simd;

    const uint n_complete = (position + 1u) / p.every;
    const uint n_sel = min(p.m, n_complete);
    const uint partial_start = n_complete * p.every;
    const uint total_toks = n_sel * p.every + (position + 1u - partial_start);
    const device uint *sel_row = qsa_sel + ulong(r) * p.m;

    const device float4 *qp4 = reinterpret_cast<const device float4 *>(qsa_q + ulong(r) * (p.heads * 256u) + ulong(h) * 256u);
    const float4 q0 = qp4[lane] * p.scale;
    const float4 q1 = qp4[lane + 32u] * p.scale;
    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    float m = -INFINITY, l = 0.0f;

    const threadgroup float4 *kt4 = reinterpret_cast<const threadgroup float4 *>(k_tg);
    const threadgroup float4 *vt4 = reinterpret_cast<const threadgroup float4 *>(v_tg);
    for (uint idx = stripe; idx < total_toks; idx += S) {
        const uint t = (idx < n_sel * p.every) ? (sel_row[idx / p.every] * p.every + (idx % p.every))
                                               : (partial_start + (idx - n_sel * p.every));
        const ulong base = ulong(t % p.capacity) * (p.kv_heads * 256u) + ulong(kvh) * 256u;
        k_tg[lid] = k_cache[base + lid];
        v_tg[lid] = v_cache[base + lid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float dot_v = simd_sum(dot(q0, kt4[lane]) + dot(q1, kt4[lane + 32u]));
        const float nm = max(m, dot_v);
        const float f = (l == 0.0f) ? 0.0f : metal::precise::exp(m - nm);
        const float es = metal::precise::exp(dot_v - nm);
        m = nm;
        l = l * f + es;
        o0 = o0 * f + es * vt4[lane];
        o1 = o1 * f + es * vt4[lane + 32u];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float *dst = partials + ((ulong(r) * p.heads + h) * S + stripe) * 258u;
    reinterpret_cast<device float4 *>(dst)[lane] = o0;
    reinterpret_cast<device float4 *>(dst)[lane + 32u] = o1;
    if (lane == 0u) {
        dst[256] = m;
        dst[257] = l;
    }
}

// Merge S stripes + apply fused sigmoid gate: grid = rows * p.heads * 32, group min(..., 128).
// Buffers: 0=arena, 1=partials. Requires p.dim == 256, p.x/xs/y/ys % 4 == 0.
kernel void mk_qsa_attn_merge(device float *arena [[buffer(0)]], device const float *partials [[buffer(1)]],
                              constant MK &p [[buffer(8)]], uint gid [[thread_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]]) {
    const uint simd = gid / 32u;
    const uint r = simd / p.heads;
    const uint h = simd % p.heads;
    if (r >= p.rows) return;
    const uint row = p.row0 + r;
    const uint S = p.taps;
    const device float *base = partials + ulong(r * p.heads + h) * S * 258u;

    float M = -INFINITY;
    for (uint s = 0u; s < S; ++s) {
        const float l_s = base[s * 258u + 257u];
        if (l_s > 0.0f) M = max(M, base[s * 258u + 256u]);
    }
    float total = 0.0f;
    float4 a0 = float4(0.0f), a1 = float4(0.0f);
    for (uint s = 0u; s < S; ++s) {
        const device float *sp = base + s * 258u;
        const float l_s = sp[257u];
        if (l_s == 0.0f) continue;
        const float f = metal::precise::exp(sp[256u] - M);
        total += l_s * f;
        const device float4 *sp4 = reinterpret_cast<const device float4 *>(sp);
        a0 += sp4[lane] * f;
        a1 += sp4[lane + 32u] * f;
    }
    const device float4 *gp4 = reinterpret_cast<const device float4 *>(arena + p.x + ulong(row) * p.xs + ulong(h) * 512u + 256u);
    device float4 *op4 = reinterpret_cast<device float4 *>(arena + p.y + ulong(row) * p.ys + ulong(h) * 256u);
    const float4 g0 = gp4[lane];
    const float4 g1 = gp4[lane + 32u];
    const float4 sig0 = float4(mk_sigmoid(g0.x), mk_sigmoid(g0.y), mk_sigmoid(g0.z), mk_sigmoid(g0.w));
    const float4 sig1 = float4(mk_sigmoid(g1.x), mk_sigmoid(g1.y), mk_sigmoid(g1.z), mk_sigmoid(g1.w));
    const float inv_t = 1.0f / total;
    op4[lane] = (a0 * inv_t) * sig0;
    op4[lane + 32u] = (a1 * inv_t) * sig1;
}

// ---- Target T=2..8 1-SIMD BM=8, BN=16, BK=32 FP32 MMA & small-M Q4 g64 verify kernels --
inline void mk_q4_g64_unpack16(
    device const uchar *wb, ulong w_off, device const uint *wp, bool aligned_w,
    device const uchar *sb, ulong s_off, device const ushort *sp, uint sdtype, bool fast_s,
    device const uchar *bb, ulong b_off, device const ushort *bp_s, uint bdtype, bool fast_b,
    uint col, uint row_words, uint row_groups, uint seg,
    thread float4 &w0, thread float4 &w1, thread float4 &w2, thread float4 &w3) {
    (void)wp; (void)aligned_w; (void)sp; (void)fast_s; (void)bp_s; (void)fast_b;
    const uint g = seg / 4u;
    const ulong gr = ulong(col) * row_groups + g;
    const float sc = mk_load_sb_any(sb, s_off, sdtype, gr);
    const float bi = mk_load_sb_any(bb, b_off, bdtype, gr);
    const ulong wbase = ulong(col) * row_words + seg * 2u;
    const uint2 cw = mk_load_u2_any(wb, w_off + wbase * 4ul);
    const uint c0 = cw.x, c1 = cw.y;
    w0 = float4(float(c0 & 0xfu), float((c0 >> 4) & 0xfu), float((c0 >> 8) & 0xfu), float((c0 >> 12) & 0xfu)) * sc + bi;
    w1 = float4(float((c0 >> 16) & 0xfu), float((c0 >> 20) & 0xfu), float((c0 >> 24) & 0xfu), float((c0 >> 28) & 0xfu)) * sc + bi;
    w2 = float4(float(c1 & 0xfu), float((c1 >> 4) & 0xfu), float((c1 >> 8) & 0xfu), float((c1 >> 12) & 0xfu)) * sc + bi;
    w3 = float4(float((c1 >> 16) & 0xfu), float((c1 >> 20) & 0xfu), float((c1 >> 24) & 0xfu), float((c1 >> 28) & 0xfu)) * sc + bi;
}

inline void mk_q4_g64_s1_m8n16_core(
    device const float *arena, uint x_off, uint xs, uint row0, uint rows, uint flags,
    device const uchar *wb, ulong w_off,
    device const uchar *sb, ulong s_off, uint sdtype,
    device const uchar *bb, ulong b_off, uint bdtype,
    device float *out_base, uint ys, uint n, uint m, uint y_col, uint lane,
    threadgroup float *Ws) {
    constexpr uint LDW = 36u;
    if (y_col >= m) return;
    const uint row_words = n / 8u;
    const uint row_groups = n / 64u;
    const bool round_in = (flags & MK_ROUND_BF16) != 0u;
    const bool round_out = (flags & MK_ROUND_OUT) != 0u;
    const bool aligned_w = (w_off & 3ul) == 0ul;
    const bool fast_s = (sdtype == 2u) && ((s_off & 1ul) == 0ul);
    const bool fast_b = (bdtype == 2u) && ((b_off & 1ul) == 0ul);
    const device uint *wp = reinterpret_cast<const device uint *>(wb + w_off);
    const device ushort *sp = reinterpret_cast<const device ushort *>(sb + s_off);
    const device ushort *bp_s = reinterpret_cast<const device ushort *>(bb + b_off);

    const uint qid = lane / 4u;
    const uint sm = (qid & 4u) + (lane / 2u) % 4u;
    const uint sn = (qid & 2u) * 2u + (lane % 2u) * 2u;
    const device float *xa = arena + x_off + ulong(row0 + min(sm, rows - 1u)) * xs + sn;
    const uint row_l = lane / 2u;
    const uint half_k = lane & 1u;
    const uint col_l = y_col + row_l;

    simdgroup_float8x8 C0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0u; k0 < n; k0 += 32u) {
        threadgroup float4 *wd = reinterpret_cast<threadgroup float4 *>(Ws + row_l * LDW + half_k * 16u);
        if (col_l < m) {
            float4 w0, w1, w2, w3;
            mk_q4_g64_unpack16(wb, w_off, wp, aligned_w, sb, s_off, sp, sdtype, fast_s,
                               bb, b_off, bp_s, bdtype, fast_b, col_l, row_words, row_groups, (k0 / 16u) + half_k,
                               w0, w1, w2, w3);
            wd[0] = w0; wd[1] = w1; wd[2] = w2; wd[3] = w3;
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
        device float *out = out_base + ulong(row0 + sm) * ys;
        const uint o0 = y_col + sn;
        const uint o1 = y_col + 8u + sn;
        for (uint e = 0u; e < 2u; ++e) {
            if (o0 + e < m) {
                const float v = C0.thread_elements()[e];
                out[o0 + e] = round_out ? mk_bf16(v) : v;
            }
            if (o1 + e < m) {
                const float v = C1.thread_elements()[e];
                out[o1 + e] = round_out ? mk_bf16(v) : v;
            }
        }
    }
}

// Grid: ((m + 15) / 16) * 32, group 32. Buffers: 0=w, 1=s, 2=b, 3=arena.
kernel void mk_mlx_q4_g64_s1_m8n16(device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
                                   device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
                                   constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                   uint lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup float Ws[16u * 36u];
    mk_q4_g64_s1_m8n16_core(arena, p.x, p.xs, p.row0, min(p.rows, 8u), p.flags,
                            wb, p.w, sb, p.s, p.sdtype, bb, p.b, p.bdtype,
                            arena + p.y, p.ys, p.n, p.m, tgid * 16u, lane, Ws);
}

// Fused multi-matrix 1-SIMD BM=8, BN=16, BK=32 FP32 MMA (rows=2..8).
// Grid: sum((mat[k].m + 15) / 16) * 32, group 32. Buffers: 0=shared w/s/b buffer, 1=arena.
kernel void mk_mlx_q4_g64_multi_s1_m8n16(device const uchar *wb [[buffer(0)]], device float *arena [[buffer(1)]],
                                         constant MKX &mx [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                         uint lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup float Ws[16u * 36u];
    uint tile = tgid;
    uint mi = 0u;
    for (; mi < mx.count; ++mi) {
        uint nt = (mx.mat[mi].m + 15u) / 16u;
        if (tile < nt) break;
        tile -= nt;
    }
    if (mi >= mx.count) return;
    constant MKMat &mt = mx.mat[mi];
    mk_q4_g64_s1_m8n16_core(arena, mx.p.x, mx.p.xs, mx.p.row0, min(mx.p.rows, 8u), mx.p.flags,
                            wb, mt.w, wb, mt.s, mt.sdtype, wb, mt.b, mt.bdtype,
                            arena + mt.y, mt.ys, mx.p.n, mt.m, tile * 16u, lane, Ws);
}

// Grid: m * 32, group 128. Small-M register-direct Q4 g64 verify (m <= 512). Buffers: 0=w, 1=s, 2=b, 3=arena.
kernel void mk_mlx_q4_g64_verify_r1(device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
                                    device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
                                    constant MK &p [[buffer(8)]], uint gid [[thread_position_in_grid]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    const uint col = gid / 32u;
    if (col >= p.m) return;
    const uint rows = min(p.rows, 8u);
    const uint row_words = p.n / 8u;
    const uint row_groups = p.n / 64u;
    const bool round_in = (p.flags & MK_ROUND_BF16) != 0u;
    const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;
    const bool aligned_w = (p.w & 3ul) == 0ul;
    const bool fast_s = (p.sdtype == 2u) && ((p.s & 1ul) == 0ul);
    const bool fast_b = (p.bdtype == 2u) && ((p.b & 1ul) == 0ul);
    const device uint *wp = reinterpret_cast<const device uint *>(wb + p.w);
    const device ushort *sp = reinterpret_cast<const device ushort *>(sb + p.s);
    const device ushort *bp_s = reinterpret_cast<const device ushort *>(bb + p.b);

    float acc[8];
    for (uint t = 0u; t < 8u; ++t) acc[t] = 0.0f;

    for (uint seg = lane; seg < p.n / 16u; seg += 32u) {
        float4 w0, w1, w2, w3;
        mk_q4_g64_unpack16(wb, p.w, wp, aligned_w, sb, p.s, sp, p.sdtype, fast_s,
                           bb, p.b, bp_s, p.bdtype, fast_b, col, row_words, row_groups, seg, w0, w1, w2, w3);
        for (uint t = 0u; t < rows; ++t) {
            const device float4 *xp = reinterpret_cast<const device float4 *>(arena + p.x + ulong(p.row0 + t) * p.xs + seg * 16u);
            float4 a0 = xp[0], a1 = xp[1], a2 = xp[2], a3 = xp[3];
            if (round_in) {
                a0 = float4(mk_bf16(a0.x), mk_bf16(a0.y), mk_bf16(a0.z), mk_bf16(a0.w));
                a1 = float4(mk_bf16(a1.x), mk_bf16(a1.y), mk_bf16(a1.z), mk_bf16(a1.w));
                a2 = float4(mk_bf16(a2.x), mk_bf16(a2.y), mk_bf16(a2.z), mk_bf16(a2.w));
                a3 = float4(mk_bf16(a3.x), mk_bf16(a3.y), mk_bf16(a3.z), mk_bf16(a3.w));
            }
            acc[t] += dot(w0, a0) + dot(w1, a1) + dot(w2, a2) + dot(w3, a3);
        }
    }

    for (uint t = 0u; t < rows; ++t) {
        const float s = simd_sum(acc[t]);
        if (lane == 0u) arena[p.y + ulong(p.row0 + t) * p.ys + col] = round_out ? mk_bf16(s) : s;
    }
}

// Fused SwiGLU register-direct Q4 g64 verify (rows=2..8): out = silu(gate(x)) * up(x).
// Grid: m * 32, group 128. Buffers: 0=shared w/s/b buffer, 1=arena.
kernel void mk_mlx_q4_g64_glu_verify_r1(device const uchar *wb [[buffer(0)]], device float *arena [[buffer(1)]],
                                        constant MKX &mx [[buffer(8)]], uint gid [[thread_position_in_grid]],
                                        uint lane [[thread_index_in_simdgroup]]) {
    constant MK &p = mx.p;
    constant MKMat &mg = mx.mat[0];
    constant MKMat &mu = mx.mat[1];
    const uint m = mg.m;
    const uint col = gid / 32u;
    if (col >= m) return;
    const uint rows = min(p.rows, 8u);
    const uint row_words = p.n / 8u;
    const uint row_groups = p.n / 64u;
    const bool round_in = (p.flags & MK_ROUND_BF16) != 0u;
    const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;
    const bool ag_w = (mg.w & 3ul) == 0ul, fg_s = (mg.sdtype == 2u) && ((mg.s & 1ul) == 0ul), fg_b = (mg.bdtype == 2u) && ((mg.b & 1ul) == 0ul);
    const bool au_w = (mu.w & 3ul) == 0ul, fu_s = (mu.sdtype == 2u) && ((mu.s & 1ul) == 0ul), fu_b = (mu.bdtype == 2u) && ((mu.b & 1ul) == 0ul);
    const device uint *gw = reinterpret_cast<const device uint *>(wb + mg.w);
    const device ushort *gs = reinterpret_cast<const device ushort *>(wb + mg.s);
    const device ushort *gb = reinterpret_cast<const device ushort *>(wb + mg.b);
    const device uint *uw = reinterpret_cast<const device uint *>(wb + mu.w);
    const device ushort *us = reinterpret_cast<const device ushort *>(wb + mu.s);
    const device ushort *ub = reinterpret_cast<const device ushort *>(wb + mu.b);

    float acc_g[8], acc_u[8];
    for (uint t = 0u; t < 8u; ++t) { acc_g[t] = 0.0f; acc_u[t] = 0.0f; }

    for (uint g = lane; g < row_groups; g += 32u) {
        const ulong gr = ulong(col) * row_groups + g;
        const float sc_g = fg_s ? as_type<float>(uint(gs[gr]) << 16) : mk_load(wb, mg.s, mg.sdtype, gr);
        const float bi_g = fg_b ? as_type<float>(uint(gb[gr]) << 16) : mk_load(wb, mg.b, mg.bdtype, gr);
        const float sc_u = fu_s ? as_type<float>(uint(us[gr]) << 16) : mk_load(wb, mu.s, mu.sdtype, gr);
        const float bi_u = fu_b ? as_type<float>(uint(ub[gr]) << 16) : mk_load(wb, mu.b, mu.bdtype, gr);
        const ulong wbase0 = ulong(col) * row_words + ulong(g) * 8ul;
        #pragma unroll
        for (uint s4 = 0u; s4 < 4u; ++s4) {
            const ulong wb_i = wbase0 + s4 * 2ul;
            const uint cg0 = ag_w ? gw[wb_i] : mk_word(wb, mg.w, wb_i);
            const uint cg1 = ag_w ? gw[wb_i + 1ul] : mk_word(wb, mg.w, wb_i + 1ul);
            const uint cu0 = au_w ? uw[wb_i] : mk_word(wb, mu.w, wb_i);
            const uint cu1 = au_w ? uw[wb_i + 1ul] : mk_word(wb, mu.w, wb_i + 1ul);
            const float4 g0 = float4(float(cg0 & 0xfu), float((cg0 >> 4) & 0xfu), float((cg0 >> 8) & 0xfu), float((cg0 >> 12) & 0xfu)) * sc_g + bi_g;
            const float4 g1 = float4(float((cg0 >> 16) & 0xfu), float((cg0 >> 20) & 0xfu), float((cg0 >> 24) & 0xfu), float((cg0 >> 28) & 0xfu)) * sc_g + bi_g;
            const float4 g2 = float4(float(cg1 & 0xfu), float((cg1 >> 4) & 0xfu), float((cg1 >> 8) & 0xfu), float((cg1 >> 12) & 0xfu)) * sc_g + bi_g;
            const float4 g3 = float4(float((cg1 >> 16) & 0xfu), float((cg1 >> 20) & 0xfu), float((cg1 >> 24) & 0xfu), float((cg1 >> 28) & 0xfu)) * sc_g + bi_g;
            const float4 u0 = float4(float(cu0 & 0xfu), float((cu0 >> 4) & 0xfu), float((cu0 >> 8) & 0xfu), float((cu0 >> 12) & 0xfu)) * sc_u + bi_u;
            const float4 u1 = float4(float((cu0 >> 16) & 0xfu), float((cu0 >> 20) & 0xfu), float((cu0 >> 24) & 0xfu), float((cu0 >> 28) & 0xfu)) * sc_u + bi_u;
            const float4 u2 = float4(float(cu1 & 0xfu), float((cu1 >> 4) & 0xfu), float((cu1 >> 8) & 0xfu), float((cu1 >> 12) & 0xfu)) * sc_u + bi_u;
            const float4 u3 = float4(float((cu1 >> 16) & 0xfu), float((cu1 >> 20) & 0xfu), float((cu1 >> 24) & 0xfu), float((cu1 >> 28) & 0xfu)) * sc_u + bi_u;
            const uint k_off = g * 64u + s4 * 16u;
            for (uint t = 0u; t < rows; ++t) {
                const device float4 *xp = reinterpret_cast<const device float4 *>(arena + p.x + ulong(p.row0 + t) * p.xs + k_off);
                float4 a0 = xp[0], a1 = xp[1], a2 = xp[2], a3 = xp[3];
                if (round_in) {
                    a0 = float4(mk_bf16(a0.x), mk_bf16(a0.y), mk_bf16(a0.z), mk_bf16(a0.w));
                    a1 = float4(mk_bf16(a1.x), mk_bf16(a1.y), mk_bf16(a1.z), mk_bf16(a1.w));
                    a2 = float4(mk_bf16(a2.x), mk_bf16(a2.y), mk_bf16(a2.z), mk_bf16(a2.w));
                    a3 = float4(mk_bf16(a3.x), mk_bf16(a3.y), mk_bf16(a3.z), mk_bf16(a3.w));
                }
                acc_g[t] += dot(g0, a0) + dot(g1, a1) + dot(g2, a2) + dot(g3, a3);
                acc_u[t] += dot(u0, a0) + dot(u1, a1) + dot(u2, a2) + dot(u3, a3);
            }
        }
    }

    for (uint t = 0u; t < rows; ++t) {
        const float gs_v = simd_sum(acc_g[t]);
        const float us_v = simd_sum(acc_u[t]);
        if (lane == 0u) {
            const float res = (gs_v * mk_sigmoid(gs_v)) * us_v;
            arena[p.y + ulong(p.row0 + t) * p.ys + col] = round_out ? mk_bf16(res) : res;
        }
    }
}

// ---- Fast 1-lane-per-group T=1 & expert-grouped T=2..8 Q4 g64 MoE --------
inline float mk_q4_dot_cw(uint cw, float4 x0, float4 x1) {
    float4 q0 = float4(float(cw & 0xfu), float((cw >> 4) & 0xfu), float((cw >> 8) & 0xfu), float((cw >> 12) & 0xfu));
    float4 q1 = float4(float((cw >> 16) & 0xfu), float((cw >> 20) & 0xfu), float((cw >> 24) & 0xfu), float((cw >> 28) & 0xfu));
    return dot(x0, q0) + dot(x1, q1);
}

inline float mk_q4_dot_cw4_stream(uint4 cw, device const float4 *xp4, bool round_in, thread float &xsum) {
    float acc = 0.0f, s = 0.0f;
    #define MK_Q4_STREAM_PAIR(word, i0, i1) do { \
        float4 xa = xp4[(i0)]; \
        float4 xb = xp4[(i1)]; \
        if (round_in) { \
            xa = float4(mk_bf16(xa.x), mk_bf16(xa.y), mk_bf16(xa.z), mk_bf16(xa.w)); \
            xb = float4(mk_bf16(xb.x), mk_bf16(xb.y), mk_bf16(xb.z), mk_bf16(xb.w)); \
        } \
        s += (xa.x + xa.y + xa.z + xa.w) + (xb.x + xb.y + xb.z + xb.w); \
        acc += mk_q4_dot_cw((word), xa, xb); \
    } while (0)
    MK_Q4_STREAM_PAIR(cw.x, 0u, 1u);
    MK_Q4_STREAM_PAIR(cw.y, 2u, 3u);
    MK_Q4_STREAM_PAIR(cw.z, 4u, 5u);
    MK_Q4_STREAM_PAIR(cw.w, 6u, 7u);
    #undef MK_Q4_STREAM_PAIR
    xsum = s;
    return acc;
}

inline void mk_q4_dual_dot_cw4_stream(uint4 cg, uint4 cu, device const float4 *xp4, bool round_in,
                                      thread float &gd, thread float &ud, thread float &xsum) {
    float g = 0.0f, u = 0.0f, s = 0.0f;
    #define MK_Q4_DUAL_PAIR(wg, wu, i0, i1) do { \
        float4 xa = xp4[(i0)]; \
        float4 xb = xp4[(i1)]; \
        if (round_in) { \
            xa = float4(mk_bf16(xa.x), mk_bf16(xa.y), mk_bf16(xa.z), mk_bf16(xa.w)); \
            xb = float4(mk_bf16(xb.x), mk_bf16(xb.y), mk_bf16(xb.z), mk_bf16(xb.w)); \
        } \
        s += (xa.x + xa.y + xa.z + xa.w) + (xb.x + xb.y + xb.z + xb.w); \
        g += mk_q4_dot_cw((wg), xa, xb); \
        u += mk_q4_dot_cw((wu), xa, xb); \
    } while (0)
    MK_Q4_DUAL_PAIR(cg.x, cu.x, 0u, 1u);
    MK_Q4_DUAL_PAIR(cg.y, cu.y, 2u, 3u);
    MK_Q4_DUAL_PAIR(cg.z, cu.z, 4u, 5u);
    MK_Q4_DUAL_PAIR(cg.w, cu.w, 6u, 7u);
    #undef MK_Q4_DUAL_PAIR
    gd = g;
    ud = u;
    xsum = s;
}

// T=1 fast gate+up+SwiGLU for n==2048 (1 lane = 1 exact g64 group = 64 floats), R=4 rows/SIMD.
// Grid: rows * top_k * ((m + 3) / 4) * 32, group 128. Requires aligned uint w & ushort bf16 s/b.
kernel void mk_mlx_moe_gate_up_q4_g64_fast(device const uchar *gw [[buffer(0)]], device const uchar *gs [[buffer(1)]],
                                           device const uchar *gb [[buffer(2)]], device const uchar *uw [[buffer(3)]],
                                           device const uchar *us [[buffer(4)]], device const uchar *ub [[buffer(5)]],
                                           device float *arena [[buffer(6)]], constant MKX &mx [[buffer(8)]],
                                           uint gid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    constant MK &p = mx.p;
    const uint simd = gid / 32u;
    const uint r_tiles = (p.m + 3u) / 4u;
    const uint pair_idx = simd / r_tiles;
    const uint first = (simd % r_tiles) * 4u;
    if (pair_idx >= p.rows * p.heads) return;
    const uint r = pair_idx / p.heads;
    const uint slot = pair_idx % p.heads;
    const uint row = p.row0 + r;
    const uint eid = as_type<uint>(arena[p.z + ulong(row) * p.zs + slot]);
    if (eid >= p.dim) return;

    const device float4 *xp4 = reinterpret_cast<const device float4 *>(arena + p.x + ulong(row) * p.xs + lane * 64u);
    float4 xv[16];
    float xsum = 0.0f;
    #pragma unroll
    for (uint j = 0u; j < 16u; ++j) {
        xv[j] = xp4[j];
        xsum += xv[j].x + xv[j].y + xv[j].z + xv[j].w;
    }

    const ulong row_words = 256ul; // 2048 / 8
    const ulong row_groups = 32ul; // 2048 / 64
    const ulong e_w_bytes = ulong(p.m) * 1024ul;
    const ulong e_sb_bytes = ulong(p.m) * row_groups * 2ul;
    const device uint *gwp = reinterpret_cast<const device uint *>(gw + mx.mat[0].w + ulong(eid) * e_w_bytes);
    const device ushort *gsp = reinterpret_cast<const device ushort *>(gs + mx.mat[0].s + ulong(eid) * e_sb_bytes);
    const device ushort *gbp = reinterpret_cast<const device ushort *>(gb + mx.mat[0].b + ulong(eid) * e_sb_bytes);
    const device uint *uwp = reinterpret_cast<const device uint *>(uw + mx.mat[1].w + ulong(eid) * e_w_bytes);
    const device ushort *usp = reinterpret_cast<const device ushort *>(us + mx.mat[1].s + ulong(eid) * e_sb_bytes);
    const device ushort *ubp = reinterpret_cast<const device ushort *>(ub + mx.mat[1].b + ulong(eid) * e_sb_bytes);
    device float *out = arena + p.y + ulong(row) * p.ys + ulong(slot) * p.m;

    for (uint rr = 0u; rr < 4u; ++rr) {
        const uint orow = first + rr;
        if (orow >= p.m) break;
        const ulong gr = ulong(orow) * row_groups + lane;
        const ulong wb_off = ulong(orow) * row_words + lane * 8u;
        const float gsc = as_type<float>(uint(gsp[gr]) << 16);
        const float gbi = as_type<float>(uint(gbp[gr]) << 16);
        const float usc = as_type<float>(uint(usp[gr]) << 16);
        const float ubi = as_type<float>(uint(ubp[gr]) << 16);
        float gd = 0.0f, ud = 0.0f;
        #pragma unroll
        for (uint w = 0u; w < 8u; ++w) {
            gd += mk_q4_dot_cw(gwp[wb_off + w], xv[2u * w], xv[2u * w + 1u]);
            ud += mk_q4_dot_cw(uwp[wb_off + w], xv[2u * w], xv[2u * w + 1u]);
        }
        const float gv = simd_sum(gsc * gd + xsum * gbi);
        const float uv = simd_sum(usc * ud + xsum * ubi);
        if (lane == 0u) out[orow] = (gv * mk_sigmoid(gv)) * uv;
    }
}

// Fast 4-row MoE down for n==512, group==64, BF16 s/b (handles arbitrary safetensors byte offsets).
// Grid: rows * ((m + 3) / 4) * 256, group 256. Deterministic ascending slot reduction.
kernel void mk_mlx_moe_down_q4_g64_fast(device const uchar *dw [[buffer(0)]], device const uchar *ds [[buffer(1)]],
                                        device const uchar *db [[buffer(2)]], device float *arena [[buffer(3)]],
                                        constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                        uint lid [[thread_position_in_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]],
                                        uint lane [[thread_index_in_simdgroup]]) {
    const uint r_tiles = (p.m + 3u) / 4u;
    const uint r = tgid / r_tiles;
    const uint first = (tgid % r_tiles) * 4u;
    if (r >= p.rows) return;
    const uint row = p.row0 + r;

    threadgroup float slot_vals[16][4];
    if (lid < 64u) slot_vals[lid / 4u][lid & 3u] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong e_w_bytes = ulong(p.m) * 256ul; // 512 / 2
    const ulong e_sb_bytes = ulong(p.m) * 16ul; // 8 groups * 2B
    device const float *routes = arena + p.z + ulong(row) * p.zs;
    const uint gr_lane = lane / 4u;

    for (uint slot = simd; slot < p.heads; slot += 8u) {
        const uint eid = as_type<uint>(routes[slot]);
        const float rw = routes[p.heads + slot];
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (eid < p.dim) {
            const ulong w_off = p.w + ulong(eid) * e_w_bytes;
            const ulong s_off = p.s + ulong(eid) * e_sb_bytes;
            const ulong b_off = p.b + ulong(eid) * e_sb_bytes;
            const device float4 *xp4 = reinterpret_cast<const device float4 *>(arena + p.x + ulong(row) * p.xs + ulong(slot) * 512u + lane * 16u);
            const float4 x0 = xp4[0], x1 = xp4[1], x2 = xp4[2], x3 = xp4[3];
            const float xsum = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w) +
                               (x2.x + x2.y + x2.z + x2.w) + (x3.x + x3.y + x3.z + x3.w);
            for (uint rr = 0u; rr < 4u; ++rr) {
                const uint orow = first + rr;
                if (orow >= p.m) break;
                const ulong gr = ulong(orow) * 8ul + gr_lane;
                const ulong wb_off = ulong(orow) * 64ul + lane * 2u;
                const float sc = mk_load_bf16_any(ds, s_off + gr * 2ul);
                const float bi = mk_load_bf16_any(db, b_off + gr * 2ul);
                const uint2 cw = mk_load_u2_any(dw, w_off + wb_off * 4ul);
                const float d = mk_q4_dot_cw(cw.x, x0, x1) + mk_q4_dot_cw(cw.y, x2, x3);
                acc[rr] = sc * d + xsum * bi;
            }
        }
        for (uint rr = 0u; rr < 4u; ++rr) {
            const float sum = simd_sum(acc[rr]) * rw;
            if (lane == 0u && first + rr < p.m) slot_vals[slot][rr] = sum;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid < 4u && first + lid < p.m) {
        float tot = 0.0f;
        for (uint slot = 0u; slot < p.heads; ++slot) tot += slot_vals[slot][lid];
        arena[p.y + ulong(row) * p.ys + first + lid] = tot;
    }
}

// Group T<=8 routing pairs (rows * top_k <= 128) by ascending expert ID in TG memory.
// group_buf layout (u32): [0]=unique_count, [1..128]=unique_eids, [129..257]=bucket_offsets, [258..385]=(r<<8)|slot.
kernel void mk_mlx_moe_group_routes(device const float *arena [[buffer(0)]], device uint *group_buf [[buffer(1)]],
                                    constant MK &p [[buffer(8)]], uint lid [[thread_position_in_threadgroup]]) {
    threadgroup uint tg_eid[128], tg_pair[128], s_eid[128], s_pair[128];
    const uint n_pairs = min(p.rows * p.heads, 128u);
    if (lid < n_pairs) {
        const uint r = lid / p.heads;
        const uint slot = lid % p.heads;
        const uint eid = as_type<uint>(arena[p.x + ulong(p.row0 + r) * p.xs + slot]);
        tg_eid[lid] = (eid < p.dim) ? eid : 0xffffffffu;
        tg_pair[lid] = (r << 8u) | slot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid < n_pairs) {
        const uint my_e = tg_eid[lid];
        uint rank = 0u;
        for (uint j = 0u; j < n_pairs; ++j) {
            const uint oe = tg_eid[j];
            if (oe < my_e || (oe == my_e && j < lid)) ++rank;
        }
        s_eid[rank] = my_e;
        s_pair[rank] = tg_pair[lid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0u) {
        uint uc = 0u;
        uint valid = 0u;
        uint prev = 0xffffffffu;
        for (uint i = 0u; i < n_pairs; ++i) {
            const uint e = s_eid[i];
            if (e == 0xffffffffu) break;
            group_buf[258u + valid] = s_pair[i];
            if (e != prev) {
                group_buf[1u + uc] = e;
                group_buf[129u + uc] = valid;
                prev = e;
                ++uc;
            }
            ++valid;
        }
        group_buf[129u + uc] = valid;
        group_buf[0] = uc;
    }
}

// Grouped T=2..8 MoE gate+up+SwiGLU for n==2048, group==64, bf16 s/b: reads expert weights ONCE per bucket, R=2 rows/SIMD.
// Grid: max_pairs * ((m + 1) / 2) * 32, group 128. Buffers: 0..5=weights/sb, 6=arena, 7=group_buf.
kernel void mk_mlx_moe_gate_up_q4_grouped(device const uchar *gw [[buffer(0)]], device const uchar *gs [[buffer(1)]],
                                          device const uchar *gb [[buffer(2)]], device const uchar *uw [[buffer(3)]],
                                          device const uchar *us [[buffer(4)]], device const uchar *ub [[buffer(5)]],
                                          device float *arena [[buffer(6)]], device const uint *group_buf [[buffer(7)]],
                                          constant MKX &mx [[buffer(8)]], uint gid [[thread_position_in_grid]],
                                          uint lane [[thread_index_in_simdgroup]]) {
    constant MK &p = mx.p;
    const uint simd = gid / 32u;
    const uint r_tiles = (p.m + 1u) / 2u;
    const uint uid = simd / r_tiles;
    const uint first = (simd % r_tiles) * 2u;
    if (uid >= group_buf[0]) return;
    const uint eid = group_buf[1u + uid];
    const uint b_start = group_buf[129u + uid];
    const uint b_end = group_buf[129u + uid + 1u];

    const ulong row_words = 256ul;
    const ulong row_groups = 32ul;
    const ulong e_w_bytes = ulong(p.m) * 1024ul;
    const ulong e_sb_bytes = ulong(p.m) * row_groups * 2ul;
    const ulong gw_off = mx.mat[0].w + ulong(eid) * e_w_bytes;
    const ulong gs_off = mx.mat[0].s + ulong(eid) * e_sb_bytes;
    const ulong gb_off = mx.mat[0].b + ulong(eid) * e_sb_bytes;
    const ulong uw_off = mx.mat[1].w + ulong(eid) * e_w_bytes;
    const ulong us_off = mx.mat[1].s + ulong(eid) * e_sb_bytes;
    const ulong ub_off = mx.mat[1].b + ulong(eid) * e_sb_bytes;
    const bool aligned_gw = (gw_off & 3ul) == 0ul, aligned_uw = (uw_off & 3ul) == 0ul;
    const bool fast_gs = (gs_off & 1ul) == 0ul, fast_gb = (gb_off & 1ul) == 0ul;
    const bool fast_us = (us_off & 1ul) == 0ul, fast_ub = (ub_off & 1ul) == 0ul;
    const device uint *gwp = reinterpret_cast<const device uint *>(gw + gw_off);
    const device ushort *gsp = reinterpret_cast<const device ushort *>(gs + gs_off);
    const device ushort *gbp = reinterpret_cast<const device ushort *>(gb + gb_off);
    const device uint *uwp = reinterpret_cast<const device uint *>(uw + uw_off);
    const device ushort *usp = reinterpret_cast<const device ushort *>(us + us_off);
    const device ushort *ubp = reinterpret_cast<const device ushort *>(ub + ub_off);

    for (uint rr = 0u; rr < 2u; ++rr) {
        const uint orow = first + rr;
        if (orow >= p.m) break;
        const ulong gr = ulong(orow) * row_groups + lane;
        const ulong wb_off = ulong(orow) * row_words + lane * 8u;
        const float gsc = fast_gs ? as_type<float>(uint(gsp[gr]) << 16) : mk_load(gs, gs_off, 2u, gr);
        const float gbi = fast_gb ? as_type<float>(uint(gbp[gr]) << 16) : mk_load(gb, gb_off, 2u, gr);
        const float usc = fast_us ? as_type<float>(uint(usp[gr]) << 16) : mk_load(us, us_off, 2u, gr);
        const float ubi = fast_ub ? as_type<float>(uint(ubp[gr]) << 16) : mk_load(ub, ub_off, 2u, gr);
        uint cg[8], cu[8];
        #pragma unroll
        for (uint w = 0u; w < 8u; ++w) {
            cg[w] = aligned_gw ? gwp[wb_off + w] : mk_word(gw, gw_off, wb_off + w);
            cu[w] = aligned_uw ? uwp[wb_off + w] : mk_word(uw, uw_off, wb_off + w);
        }

        for (uint bi = b_start; bi < b_end; ++bi) {
            const uint pair = group_buf[258u + bi];
            const uint r = pair >> 8u;
            const uint slot = pair & 0xffu;
            const uint row = p.row0 + r;
            const device float4 *xp4 = reinterpret_cast<const device float4 *>(arena + p.x + ulong(row) * p.xs + lane * 64u);
            float gd = 0.0f, ud = 0.0f, xsum = 0.0f;
            #pragma unroll
            for (uint w = 0u; w < 8u; ++w) {
                const float4 x0 = xp4[2u * w];
                const float4 x1 = xp4[2u * w + 1u];
                xsum += (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);
                gd += mk_q4_dot_cw(cg[w], x0, x1);
                ud += mk_q4_dot_cw(cu[w], x0, x1);
            }
            const float gv = simd_sum(gsc * gd + xsum * gbi);
            const float uv = simd_sum(usc * ud + xsum * ubi);
            if (lane == 0u) arena[p.y + ulong(row) * p.ys + ulong(slot) * p.m + orow] = (gv * mk_sigmoid(gv)) * uv;
        }
    }
}

// Grouped T=2..8 MoE down for n==512, group==64, bf16 s/b: writes per-slot outputs into moe_down_tmp.
// Grid: max_pairs * ((m + 3) / 4) * 32, group 128. Buffers: 0=dw, 1=ds, 2=db, 3=arena, 4=group_buf, 5=moe_down_tmp.
kernel void mk_mlx_moe_down_q4_grouped(device const uchar *dw [[buffer(0)]], device const uchar *ds [[buffer(1)]],
                                       device const uchar *db [[buffer(2)]], device const float *arena [[buffer(3)]],
                                       device const uint *group_buf [[buffer(4)]], device float *moe_down_tmp [[buffer(5)]],
                                       constant MK &p [[buffer(8)]], uint gid [[thread_position_in_grid]],
                                       uint lane [[thread_index_in_simdgroup]]) {
    const uint simd = gid / 32u;
    const uint r_tiles = (p.m + 3u) / 4u;
    const uint uid = simd / r_tiles;
    const uint first = (simd % r_tiles) * 4u;
    if (uid >= group_buf[0]) return;
    const uint eid = group_buf[1u + uid];
    const uint b_start = group_buf[129u + uid];
    const uint b_end = group_buf[129u + uid + 1u];

    const ulong e_w_bytes = ulong(p.m) * 256ul;
    const ulong e_sb_bytes = ulong(p.m) * 16ul;
    const ulong w_off = p.w + ulong(eid) * e_w_bytes;
    const ulong s_off = p.s + ulong(eid) * e_sb_bytes;
    const ulong b_off = p.b + ulong(eid) * e_sb_bytes;
    const bool aligned_w = (w_off & 3ul) == 0ul;
    const bool fast_s = (s_off & 1ul) == 0ul;
    const bool fast_b = (b_off & 1ul) == 0ul;
    const device uint *wp = reinterpret_cast<const device uint *>(dw + w_off);
    const device ushort *sp = reinterpret_cast<const device ushort *>(ds + s_off);
    const device ushort *bp_s = reinterpret_cast<const device ushort *>(db + b_off);
    const uint gr_lane = lane / 4u;

    for (uint rr = 0u; rr < 4u; ++rr) {
        const uint orow = first + rr;
        if (orow >= p.m) break;
        const ulong gr = ulong(orow) * 8ul + gr_lane;
        const ulong wb_off = ulong(orow) * 64ul + lane * 2u;
        const float sc = fast_s ? as_type<float>(uint(sp[gr]) << 16) : mk_load(ds, s_off, 2u, gr);
        const float bi = fast_b ? as_type<float>(uint(bp_s[gr]) << 16) : mk_load(db, b_off, 2u, gr);
        const uint cw0 = aligned_w ? wp[wb_off] : mk_word(dw, w_off, wb_off);
        const uint cw1 = aligned_w ? wp[wb_off + 1u] : mk_word(dw, w_off, wb_off + 1u);

        for (uint bi_idx = b_start; bi_idx < b_end; ++bi_idx) {
            const uint pair = group_buf[258u + bi_idx];
            const uint r = pair >> 8u;
            const uint slot = pair & 0xffu;
            const uint row = p.row0 + r;
            const device float4 *xp4 = reinterpret_cast<const device float4 *>(arena + p.x + ulong(row) * p.xs + ulong(slot) * 512u + lane * 16u);
            const float4 x0 = xp4[0], x1 = xp4[1], x2 = xp4[2], x3 = xp4[3];
            const float xsum = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w) +
                               (x2.x + x2.y + x2.z + x2.w) + (x3.x + x3.y + x3.z + x3.w);
            const float d = mk_q4_dot_cw(cw0, x0, x1) + mk_q4_dot_cw(cw1, x2, x3);
            const float tot = simd_sum(sc * d + xsum * bi);
            if (lane == 0u) {
                const float rw = arena[p.z + ulong(row) * p.zs + p.heads + slot];
                moe_down_tmp[(ulong(r) * p.heads + slot) * p.m + orow] = tot * rw;
            }
        }
    }
}

// Deterministic ascending slot reduction for grouped MoE down: grid = rows * (p.m / 4), buffers: 0=tmp, 1=arena.
kernel void mk_mlx_moe_reduce_slots(device const float *moe_down_tmp [[buffer(0)]], device float *arena [[buffer(1)]],
                                    constant MK &p [[buffer(8)]], uint gid [[thread_position_in_grid]]) {
    const uint m4 = p.m / 4u;
    if (gid >= p.rows * m4) return;
    const uint r = gid / m4;
    const uint c4 = gid % m4;
    float4 tot = float4(0.0f);
    for (uint slot = 0u; slot < p.heads; ++slot) {
        tot += reinterpret_cast<const device float4 *>(moe_down_tmp + (ulong(r) * p.heads + slot) * p.m)[c4];
    }
    reinterpret_cast<device float4 *>(arena + p.y + ulong(p.row0 + r) * p.ys)[c4] = tot;
}

// ---- Phase 2 Prefill Kernels (Grouped MoE MMA, QSA MMA/GQA8, Tiled GDN/Conv, BF16 MMA) ----

// Histogram-buckets prefill routing pairs `(r, slot)` by expert ID into <=8-row MMA tiles.
// Grid: 256, group 256. Buffers: 0=arena, 1=group_buf. p.pad_k = max_tiles, p.heads = top_k, p.dim = experts (<=512).
kernel void mk_mlx_moe_group_prefill(device const float *arena [[buffer(0)]], device uint *group_buf [[buffer(1)]],
                                     constant MK &p [[buffer(8)]], uint lid [[thread_position_in_threadgroup]]) {
    if (p.dim > 512u) return;
    threadgroup atomic_uint counts[512];
    threadgroup atomic_uint cursors[512];
    threadgroup uint offsets[512];
    threadgroup uint tile_offsets[512];

    for (uint e = lid; e < p.dim; e += 256u) {
        atomic_store_explicit(&counts[e], 0u, memory_order_relaxed);
        atomic_store_explicit(&cursors[e], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint n_pairs = p.rows * p.heads;
    for (uint i = lid; i < n_pairs; i += 256u) {
        const uint r = i / p.heads;
        const uint slot = i % p.heads;
        const uint eid = as_type<uint>(arena[p.x + ulong(p.row0 + r) * p.xs + slot]);
        if (eid < p.dim) atomic_fetch_add_explicit(&counts[eid], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lid == 0u) {
        uint off = 0u;
        uint toff = 0u;
        for (uint e = 0u; e < p.dim; ++e) {
            const uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
            offsets[e] = off;
            tile_offsets[e] = toff;
            off += c;
            toff += (c + 7u) / 8u;
        }
        group_buf[0] = toff;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint max_tiles = p.pad_k;
    for (uint i = lid; i < n_pairs; i += 256u) {
        const uint r = i / p.heads;
        const uint slot = i % p.heads;
        const uint eid = as_type<uint>(arena[p.x + ulong(p.row0 + r) * p.xs + slot]);
        if (eid < p.dim) {
            const uint pos = offsets[eid] + atomic_fetch_add_explicit(&cursors[eid], 1u, memory_order_relaxed);
            group_buf[1u + 3u * max_tiles + pos] = (r << 8u) | slot;
        }
    }

    for (uint e = lid; e < p.dim; e += 256u) {
        const uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
        const uint nt = (c + 7u) / 8u;
        const uint off0 = offsets[e];
        const uint t0 = tile_offsets[e];
        for (uint k = 0u; k < nt; ++k) {
            const uint ti = t0 + k;
            group_buf[1u + ti] = e;
            group_buf[1u + max_tiles + ti] = off0 + k * 8u;
            group_buf[1u + 2u * max_tiles + ti] = min(8u, c - k * 8u);
        }
    }
}

// Grouped prefill MoE gate+up+SwiGLU via 1-SIMD BM=8, BN=16, BK=32 FP32 MMA.
// Grid: dispatch_tiles * ((m + 15) / 16) * 32, group 32. Buffers: 0..5=weights/s/b, 6=arena, 7=group_buf.
kernel void mk_mlx_moe_gate_up_q4_prefill_mma(device const uchar *gw [[buffer(0)]], device const uchar *gs [[buffer(1)]],
                                              device const uchar *gb [[buffer(2)]], device const uchar *uw [[buffer(3)]],
                                              device const uchar *us [[buffer(4)]], device const uchar *ub [[buffer(5)]],
                                              device float *arena [[buffer(6)]], device const uint *group_buf [[buffer(7)]],
                                              constant MKX &mx [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                              uint lane [[thread_index_in_simdgroup]]) {
    constant MK &p = mx.p;
    const uint n_tiles = (p.m + 15u) / 16u;
    const uint tile_id = tgid / n_tiles;
    const uint y_col = (tgid % n_tiles) * 16u;
    if (tile_id >= group_buf[0] || y_col >= p.m) return;

    const uint max_tiles = p.pad_k;
    const uint eid = group_buf[1u + tile_id];
    const uint t_start = group_buf[1u + max_tiles + tile_id];
    const uint t_cnt = group_buf[1u + 2u * max_tiles + tile_id];
    if (t_cnt == 0u) return;

    const bool round_in = (p.flags & MK_ROUND_BF16) != 0u;
    const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;
    const uint row_words = p.n / 8u;
    const uint row_groups = p.n / 64u;
    const ulong e_w_bytes = ulong(p.m) * (p.n / 2u);
    const ulong e_sb_bytes = ulong(p.m) * row_groups * 2ul;

    const ulong gw_off = mx.mat[0].w + ulong(eid) * e_w_bytes;
    const ulong gs_off = mx.mat[0].s + ulong(eid) * e_sb_bytes;
    const ulong gb_off = mx.mat[0].b + ulong(eid) * e_sb_bytes;
    const ulong uw_off = mx.mat[1].w + ulong(eid) * e_w_bytes;
    const ulong us_off = mx.mat[1].s + ulong(eid) * e_sb_bytes;
    const ulong ub_off = mx.mat[1].b + ulong(eid) * e_sb_bytes;
    const bool aligned_gw = (gw_off & 3ul) == 0ul, aligned_uw = (uw_off & 3ul) == 0ul;
    const bool fast_gs = (mx.mat[0].sdtype == 2u) && ((gs_off & 1ul) == 0ul);
    const bool fast_gb = (mx.mat[0].bdtype == 2u) && ((gb_off & 1ul) == 0ul);
    const bool fast_us = (mx.mat[1].sdtype == 2u) && ((us_off & 1ul) == 0ul);
    const bool fast_ub = (mx.mat[1].bdtype == 2u) && ((ub_off & 1ul) == 0ul);
    const device uint *gwp = reinterpret_cast<const device uint *>(gw + gw_off);
    const device ushort *gsp = reinterpret_cast<const device ushort *>(gs + gs_off);
    const device ushort *gbp = reinterpret_cast<const device ushort *>(gb + gb_off);
    const device uint *uwp = reinterpret_cast<const device uint *>(uw + uw_off);
    const device ushort *usp = reinterpret_cast<const device ushort *>(us + us_off);
    const device ushort *ubp = reinterpret_cast<const device ushort *>(ub + ub_off);

    const uint qid = lane / 4u;
    const uint sm = (qid & 4u) + (lane / 2u) % 4u;
    const uint sn = (qid & 2u) * 2u + (lane % 2u) * 2u;
    const uint pair = group_buf[1u + 3u * max_tiles + t_start + min(sm, t_cnt - 1u)];
    const uint r_sm = pair >> 8u;
    const uint slot_sm = pair & 0xffu;
    const uint row_sm = p.row0 + r_sm;
    const device float *xa = arena + p.x + ulong(row_sm) * p.xs + sn;

    const uint row_l = lane / 2u;
    const uint half_k = lane & 1u;
    const uint col_l = y_col + row_l;

    constexpr uint LDW = 36u;
    alignas(16) threadgroup float Ws[16u * 36u];
    simdgroup_float8x8 Cg0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 Cg1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 Cu0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 Cu1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0u; k0 < p.n; k0 += 32u) {
        simdgroup_float8x8 A[4];
        #pragma unroll
        for (uint ui = 0u; ui < 4u; ++ui) {
            const float2 av = *reinterpret_cast<const device float2 *>(xa + k0 + ui * 8u);
            A[ui].thread_elements()[0] = round_in ? mk_bf16(av.x) : av.x;
            A[ui].thread_elements()[1] = round_in ? mk_bf16(av.y) : av.y;
        }

        threadgroup float4 *wd = reinterpret_cast<threadgroup float4 *>(Ws + row_l * LDW + half_k * 16u);
        if (col_l < p.m) {
            float4 w0, w1, w2, w3;
            mk_q4_g64_unpack16(gw, gw_off, gwp, aligned_gw, gs, gs_off, gsp, mx.mat[0].sdtype, fast_gs,
                               gb, gb_off, gbp, mx.mat[0].bdtype, fast_gb, col_l, row_words, row_groups, (k0 / 16u) + half_k,
                               w0, w1, w2, w3);
            wd[0] = w0; wd[1] = w1; wd[2] = w2; wd[3] = w3;
        } else {
            wd[0] = float4(0.0f); wd[1] = float4(0.0f); wd[2] = float4(0.0f); wd[3] = float4(0.0f);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint ui = 0u; ui < 4u; ++ui) {
            const uint kk = ui * 8u;
            simdgroup_float8x8 B0, B1;
            threadgroup const float *p0 = Ws + ulong(sn) * LDW + kk + sm;
            B0.thread_elements()[0] = p0[0];
            B0.thread_elements()[1] = p0[LDW];
            threadgroup const float *p1 = Ws + ulong(8u + sn) * LDW + kk + sm;
            B1.thread_elements()[0] = p1[0];
            B1.thread_elements()[1] = p1[LDW];
            simdgroup_multiply_accumulate(Cg0, A[ui], B0, Cg0);
            simdgroup_multiply_accumulate(Cg1, A[ui], B1, Cg1);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if (col_l < p.m) {
            float4 w0, w1, w2, w3;
            mk_q4_g64_unpack16(uw, uw_off, uwp, aligned_uw, us, us_off, usp, mx.mat[1].sdtype, fast_us,
                               ub, ub_off, ubp, mx.mat[1].bdtype, fast_ub, col_l, row_words, row_groups, (k0 / 16u) + half_k,
                               w0, w1, w2, w3);
            wd[0] = w0; wd[1] = w1; wd[2] = w2; wd[3] = w3;
        } else {
            wd[0] = float4(0.0f); wd[1] = float4(0.0f); wd[2] = float4(0.0f); wd[3] = float4(0.0f);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint ui = 0u; ui < 4u; ++ui) {
            const uint kk = ui * 8u;
            simdgroup_float8x8 B0, B1;
            threadgroup const float *p0 = Ws + ulong(sn) * LDW + kk + sm;
            B0.thread_elements()[0] = p0[0];
            B0.thread_elements()[1] = p0[LDW];
            threadgroup const float *p1 = Ws + ulong(8u + sn) * LDW + kk + sm;
            B1.thread_elements()[0] = p1[0];
            B1.thread_elements()[1] = p1[LDW];
            simdgroup_multiply_accumulate(Cu0, A[ui], B0, Cu0);
            simdgroup_multiply_accumulate(Cu1, A[ui], B1, Cu1);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sm < t_cnt) {
        device float *out = arena + p.y + ulong(row_sm) * p.ys + ulong(slot_sm) * p.m;
        const uint o0 = y_col + sn;
        const uint o1 = y_col + 8u + sn;
        for (uint e = 0u; e < 2u; ++e) {
            if (o0 + e < p.m) {
                const float gv = Cg0.thread_elements()[e];
                const float uv = Cu0.thread_elements()[e];
                const float res = (gv * mk_sigmoid(gv)) * uv;
                out[o0 + e] = round_out ? mk_bf16(res) : res;
            }
            if (o1 + e < p.m) {
                const float gv = Cg1.thread_elements()[e];
                const float uv = Cu1.thread_elements()[e];
                const float res = (gv * mk_sigmoid(gv)) * uv;
                out[o1 + e] = round_out ? mk_bf16(res) : res;
            }
        }
    }
}

// Grouped prefill MoE down via 1-SIMD BM=8, BN=16, BK=32 FP32 MMA: writes weighted slot output to moe_down_tmp.
// Grid: dispatch_tiles * ((m + 15) / 16) * 32, group 32. Buffers: 0=dw, 1=ds, 2=db, 3=arena, 4=group_buf, 5=moe_down_tmp.
kernel void mk_mlx_moe_down_q4_prefill_mma(device const uchar *dw [[buffer(0)]], device const uchar *ds [[buffer(1)]],
                                           device const uchar *db [[buffer(2)]], device const float *arena [[buffer(3)]],
                                           device const uint *group_buf [[buffer(4)]], device float *moe_down_tmp [[buffer(5)]],
                                           constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                           uint lane [[thread_index_in_simdgroup]]) {
    const uint n_tiles = (p.m + 15u) / 16u;
    const uint tile_id = tgid / n_tiles;
    const uint y_col = (tgid % n_tiles) * 16u;
    if (tile_id >= group_buf[0] || y_col >= p.m) return;

    const uint max_tiles = p.pad_k;
    const uint eid = group_buf[1u + tile_id];
    const uint t_start = group_buf[1u + max_tiles + tile_id];
    const uint t_cnt = group_buf[1u + 2u * max_tiles + tile_id];
    if (t_cnt == 0u) return;

    const bool round_in = (p.flags & MK_ROUND_BF16) != 0u;
    const uint row_words = p.n / 8u;
    const uint row_groups = p.n / 64u;
    const ulong e_w_bytes = ulong(p.m) * (p.n / 2u);
    const ulong e_sb_bytes = ulong(p.m) * row_groups * 2ul;

    const ulong w_off = p.w + ulong(eid) * e_w_bytes;
    const ulong s_off = p.s + ulong(eid) * e_sb_bytes;
    const ulong b_off = p.b + ulong(eid) * e_sb_bytes;
    const bool aligned_w = (w_off & 3ul) == 0ul;
    const bool fast_s = (p.sdtype == 2u) && ((s_off & 1ul) == 0ul);
    const bool fast_b = (p.bdtype == 2u) && ((b_off & 1ul) == 0ul);
    const device uint *wp = reinterpret_cast<const device uint *>(dw + w_off);
    const device ushort *sp = reinterpret_cast<const device ushort *>(ds + s_off);
    const device ushort *bp_s = reinterpret_cast<const device ushort *>(db + b_off);

    const uint qid = lane / 4u;
    const uint sm = (qid & 4u) + (lane / 2u) % 4u;
    const uint sn = (qid & 2u) * 2u + (lane % 2u) * 2u;
    const uint pair = group_buf[1u + 3u * max_tiles + t_start + min(sm, t_cnt - 1u)];
    const uint r_sm = pair >> 8u;
    const uint slot_sm = pair & 0xffu;
    const uint row_sm = p.row0 + r_sm;
    const device float *xa = arena + p.x + ulong(row_sm) * p.xs + ulong(slot_sm) * p.n + sn;

    const uint row_l = lane / 2u;
    const uint half_k = lane & 1u;
    const uint col_l = y_col + row_l;

    constexpr uint LDW = 36u;
    alignas(16) threadgroup float Ws[16u * 36u];
    simdgroup_float8x8 C0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0u; k0 < p.n; k0 += 32u) {
        threadgroup float4 *wd = reinterpret_cast<threadgroup float4 *>(Ws + row_l * LDW + half_k * 16u);
        if (col_l < p.m) {
            float4 w0, w1, w2, w3;
            mk_q4_g64_unpack16(dw, w_off, wp, aligned_w, ds, s_off, sp, p.sdtype, fast_s,
                               db, b_off, bp_s, p.bdtype, fast_b, col_l, row_words, row_groups, (k0 / 16u) + half_k,
                               w0, w1, w2, w3);
            wd[0] = w0; wd[1] = w1; wd[2] = w2; wd[3] = w3;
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

    if (sm < t_cnt) {
        const float rw = arena[p.z + ulong(row_sm) * p.zs + p.heads + slot_sm];
        device float *dst = moe_down_tmp + (ulong(r_sm) * p.heads + slot_sm) * p.m;
        const uint o0 = y_col + sn;
        const uint o1 = y_col + 8u + sn;
        for (uint e = 0u; e < 2u; ++e) {
            if (o0 + e < p.m) dst[o0 + e] = C0.thread_elements()[e] * rw;
            if (o1 + e < p.m) dst[o1 + e] = C1.thread_elements()[e] * rw;
        }
    }
}

// Tiled BM=32 x BN=32 FP32 MMA block scorer for QSA (p.dim == 128, p.heads == 4).
// Grid: ((rows + 31) / 32) * ((p.m + 31) / 32) * 128, group 128. Buffers: 0=qsa_iq, 1=idx_block_k, 2=scores.
kernel void mk_qsa_score_blocks_mma(device const float *qsa_iq [[buffer(0)]], device const float *idx_block_k [[buffer(1)]],
                                    device float *scores [[buffer(2)]], constant MK &p [[buffer(8)]],
                                    uint tgid [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]],
                                    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint tiles_b = (p.m + 31u) / 32u;
    const uint tr = tgid / tiles_b;
    const uint tb = tgid % tiles_b;
    const uint r0 = tr * 32u;
    const uint b0 = tb * 32u;
    if (r0 >= p.rows || b0 >= p.m) return;
    const uint max_r = min(r0 + 31u, p.rows - 1u);
    const uint max_nc = (p.pos + p.row0 + max_r + 1u) / p.every;
    if (b0 >= max_nc) return;

    alignas(16) threadgroup float K_tg[128u * 36u];
    alignas(16) threadgroup float Q_tg[32u * 36u];

    const bool compact = (p.flags & 1u) != 0u;
    MK_UNROLL
    for (uint pass = 0u; pass < 8u; ++pass) {
        const uint bi = pass * 4u + simd;
        const uint b = b0 + bi;
        const ulong bk_slot = compact ? (ulong(b) % p.capacity) : (ulong(b * p.every + p.every - 1u) % p.capacity);
        const float4 kv = (b < max_nc)
            ? reinterpret_cast<const device float4 *>(idx_block_k + bk_slot * 128u)[lane]
            : float4(0.0f);
        const uint k0 = lane * 4u;
        K_tg[(k0 + 0u) * 36u + bi] = kv.x;
        K_tg[(k0 + 1u) * 36u + bi] = kv.y;
        K_tg[(k0 + 2u) * 36u + bi] = kv.z;
        K_tg[(k0 + 3u) * 36u + bi] = kv.w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 S00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 S01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 S10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 S11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const uint sr = (simd >> 1) * 16u;
    const uint sb = (simd & 1u) * 16u;

    for (uint ih = 0u; ih < 4u; ++ih) {
        simdgroup_float8x8 C00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 C01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 C10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 C11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint k0 = 0u; k0 < 128u; k0 += 32u) {
            MK_UNROLL
            for (uint pass = 0u; pass < 2u; ++pass) {
                const uint ri = (lid >> 3) + pass * 16u;
                const uint k4 = (lid & 7u) * 4u;
                const uint gr = r0 + ri;
                const float4 qv = (gr < p.rows)
                    ? *reinterpret_cast<const device float4 *>(qsa_iq + ulong(p.pad_r + gr) * 512u + ulong(ih) * 128u + k0 + k4)
                    : float4(0.0f);
                *reinterpret_cast<threadgroup float4 *>(Q_tg + ri * 36u + k4) = qv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            MK_UNROLL
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_float8x8 a0, a1, b0m, b1m;
                simdgroup_load(a0, Q_tg + (sr + 0u) * 36u + ks, 36u);
                simdgroup_load(a1, Q_tg + (sr + 8u) * 36u + ks, 36u);
                simdgroup_load(b0m, K_tg + (k0 + ks) * 36u + sb + 0u, 36u);
                simdgroup_load(b1m, K_tg + (k0 + ks) * 36u + sb + 8u, 36u);
                simdgroup_multiply_accumulate(C00, a0, b0m, C00);
                simdgroup_multiply_accumulate(C01, a0, b1m, C01);
                simdgroup_multiply_accumulate(C10, a1, b0m, C10);
                simdgroup_multiply_accumulate(C11, a1, b1m, C11);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        MK_UNROLL
        for (uint e = 0u; e < 2u; ++e) {
            S00.thread_elements()[e] += max(C00.thread_elements()[e], 0.0f);
            S01.thread_elements()[e] += max(C01.thread_elements()[e], 0.0f);
            S10.thread_elements()[e] += max(C10.thread_elements()[e], 0.0f);
            S11.thread_elements()[e] += max(C11.thread_elements()[e], 0.0f);
        }
    }

    simdgroup_store(S00, Q_tg + (sr + 0u) * 36u + sb + 0u, 36u);
    simdgroup_store(S01, Q_tg + (sr + 0u) * 36u + sb + 8u, 36u);
    simdgroup_store(S10, Q_tg + (sr + 8u) * 36u + sb + 0u, 36u);
    simdgroup_store(S11, Q_tg + (sr + 8u) * 36u + sb + 8u, 36u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_s = metal::precise::rsqrt(128.0f);
    for (uint pass = 0u; pass < 2u; ++pass) {
        const uint ri = (lid >> 3) + pass * 16u;
        const uint bl = (lid & 7u) * 4u;
        const uint gr = r0 + ri;
        if (gr < p.rows) {
            const uint nc = (p.pos + p.row0 + gr + 1u) / p.every;
            MK_UNROLL
            for (uint j = 0u; j < 4u; ++j) {
                const uint gb = b0 + bl + j;
                if (gb < nc) scores[ulong(gr) * p.m + gb] = Q_tg[ri * 36u + bl + j] * inv_s;
            }
        }
    }
}

// Verify-M (rows <= 8) 4-SIMD register- resident-Q QSA block scorer: 32 blocks/TG, 4 KB TG, 1 barrier.
kernel void mk_qsa_score_blocks_verify_mma(device const float *qsa_iq [[buffer(0)]], device const float *idx_block_k [[buffer(1)]],
                                           device float *scores [[buffer(2)]], constant MK &p [[buffer(8)]],
                                           uint tgid [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]],
                                           uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint b0 = tgid * 32u;
    if (b0 >= p.m) return;
    const uint rows = min(p.rows, 8u);
    const uint max_nc = (p.pos + p.row0 + rows) / p.every;
    if (b0 >= max_nc) return;

    alignas(16) threadgroup float S_tg[4u * 8u * 32u];
    const uint fr = ((lane >> 2u) & 4u) + ((lane >> 1u) & 3u);
    const uint fc = (((lane >> 2u) & 2u) | (lane & 1u)) * 2u;
    const bool r_ok = (fr < rows);
    const device float *qb = r_ok ? (qsa_iq + ulong(p.pad_r + fr) * 512u + ulong(simd) * 128u + fc) : nullptr;
    simdgroup_float8x8 Qr[16];
    MK_UNROLL
    for (uint k = 0u; k < 16u; ++k) {
        Qr[k].thread_elements()[0] = r_ok ? qb[k * 8u + 0u] : 0.0f;
        Qr[k].thread_elements()[1] = r_ok ? qb[k * 8u + 1u] : 0.0f;
    }

    const bool compact = (p.flags & 1u) != 0u;
    const ulong k_stride = compact ? 128ul : ulong(p.every) * 128ul;
    const bool direct_ok = compact
        ? ((b0 + 31u < max_nc) && (ulong(b0 + 31u) < ulong(p.capacity)))
        : ((b0 + 31u < max_nc) && (ulong(b0 + 31u) * p.every + p.every - 1ul < ulong(p.capacity)));
    threadgroup float *my_s = S_tg + simd * 256u;

    if (direct_ok) {
        #pragma unroll
        for (uint g = 0u; g < 4u; ++g) {
            const ulong base = compact
                ? (ulong(b0 + g * 8u) * 128ul)
                : ((ulong(b0 + g * 8u) * p.every + p.every - 1ul) * 128ul);
            simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            MK_UNROLL
            for (uint k = 0u; k < 16u; ++k) {
                simdgroup_float8x8 Km;
                simdgroup_load(Km, idx_block_k + base + k * 8u, k_stride, ulong2(0), true);
                simdgroup_multiply_accumulate(C, Qr[k], Km, C);
            }
            C.thread_elements()[0] = max(C.thread_elements()[0], 0.0f);
            C.thread_elements()[1] = max(C.thread_elements()[1], 0.0f);
            simdgroup_store(C, my_s + g * 8u, 32u);
        }
    } else {
        #pragma unroll
        for (uint g = 0u; g < 4u; ++g) {
            simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            const uint b_lane0 = b0 + g * 8u + fc;
            const uint b_lane1 = b_lane0 + 1u;
            const bool v0 = (b_lane0 < max_nc);
            const bool v1 = (b_lane1 < max_nc);
            const ulong o0 = v0 ? ((compact ? ulong(b_lane0) : (ulong(b_lane0) * p.every + p.every - 1ul)) % p.capacity) * 128ul : 0ul;
            const ulong o1 = v1 ? ((compact ? ulong(b_lane1) : (ulong(b_lane1) * p.every + p.every - 1ul)) % p.capacity) * 128ul : 0ul;
            MK_UNROLL
            for (uint k = 0u; k < 16u; ++k) {
                simdgroup_float8x8 Km;
                Km.thread_elements()[0] = v0 ? idx_block_k[o0 + k * 8u + fr] : 0.0f;
                Km.thread_elements()[1] = v1 ? idx_block_k[o1 + k * 8u + fr] : 0.0f;
                simdgroup_multiply_accumulate(C, Qr[k], Km, C);
            }
            C.thread_elements()[0] = max(C.thread_elements()[0], 0.0f);
            C.thread_elements()[1] = max(C.thread_elements()[1], 0.0f);
            simdgroup_store(C, my_s + g * 8u, 32u);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_s = metal::precise::rsqrt(128.0f);
    for (uint i = lid; i < rows * 32u; i += 128u) {
        const uint r = i >> 5u;
        const uint bl = i & 31u;
        const uint gb = b0 + bl;
        const uint nc = (p.pos + p.row0 + r + 1u) / p.every;
        if (gb < nc) {
            const float sum = (S_tg[0u + i] + S_tg[256u + i]) + (S_tg[512u + i] + S_tg[768u + i]);
            scores[ulong(r) * p.m + gb] = sum * inv_s;
        }
    }
}

// 4-token cooperatively staged GQA-8 QSA dense prefill (D == 256, Hq == 8 * Hkv).
// Grid: rows * kv_heads * 256, group 256. Buffers: 0=arena, 1=qsa_q, 2=k_cache, 3=v_cache.
kernel void mk_qsa_attn_dense_prefill_gqa8(device float *arena [[buffer(0)]], device const float *qsa_q [[buffer(1)]],
                                           device const float *k_cache [[buffer(2)]], device const float *v_cache [[buffer(3)]],
                                           constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                           uint lid [[thread_position_in_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]],
                                           uint lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup float k_tg[4][256];
    alignas(16) threadgroup float v_tg[4][256];
    const uint r = tgid / p.kv_heads;
    const uint kvh = tgid % p.kv_heads;
    if (r >= p.rows) return;
    const uint row = p.row0 + r;
    const uint position = p.pos + row;
    const uint h = kvh * 8u + simd;

    const device float4 *qp4 = reinterpret_cast<const device float4 *>(qsa_q + ulong(r) * (p.heads * 256u) + ulong(h) * 256u);
    const float4 q0 = qp4[lane] * p.scale;
    const float4 q1 = qp4[lane + 32u] * p.scale;
    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    float m = -INFINITY, l = 0.0f;

    const uint tk = lid / 64u;
    const uint d4 = lid & 63u;
    for (uint t0 = 0u; t0 <= position; t0 += 4u) {
        const uint cnt = min(4u, position + 1u - t0);
        if (tk < cnt) {
            const ulong base = ulong((t0 + tk) % p.capacity) * (p.kv_heads * 256u) + ulong(kvh) * 256u;
            reinterpret_cast<threadgroup float4 *>(k_tg[tk])[d4] = reinterpret_cast<const device float4 *>(k_cache + base)[d4];
            reinterpret_cast<threadgroup float4 *>(v_tg[tk])[d4] = reinterpret_cast<const device float4 *>(v_cache + base)[d4];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint u = 0u; u < cnt; ++u) {
            const threadgroup float4 *kt4 = reinterpret_cast<const threadgroup float4 *>(k_tg[u]);
            const threadgroup float4 *vt4 = reinterpret_cast<const threadgroup float4 *>(v_tg[u]);
            const float dot_v = simd_sum(dot(q0, kt4[lane]) + dot(q1, kt4[lane + 32u]));
            const float nm = max(m, dot_v);
            const float f = (l == 0.0f) ? 0.0f : metal::precise::exp(m - nm);
            const float es = metal::precise::exp(dot_v - nm);
            m = nm;
            l = l * f + es;
            o0 = o0 * f + es * vt4[lane];
            o1 = o1 * f + es * vt4[lane + 32u];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    const device float4 *gp4 = reinterpret_cast<const device float4 *>(arena + p.x + ulong(row) * p.xs + ulong(h) * 512u + 256u);
    device float4 *op4 = reinterpret_cast<device float4 *>(arena + p.y + ulong(row) * p.ys + ulong(h) * 256u);
    const float4 g0 = gp4[lane], g1 = gp4[lane + 32u];
    const float4 s0 = float4(mk_sigmoid(g0.x), mk_sigmoid(g0.y), mk_sigmoid(g0.z), mk_sigmoid(g0.w));
    const float4 s1 = float4(mk_sigmoid(g1.x), mk_sigmoid(g1.y), mk_sigmoid(g1.z), mk_sigmoid(g1.w));
    op4[lane] = (o0 * inv_l) * s0;
    op4[lane + 32u] = (o1 * inv_l) * s1;
}

// 4-token cooperatively staged GQA-8 QSA sparse prefill (D == 256, Hq == 8 * Hkv, compress_ratio == 4).
// Grid: rows * kv_heads * 256, group 256. Buffers: 0=arena, 1=qsa_q, 2=k_cache, 3=v_cache, 4=qsa_sel.
kernel void mk_qsa_attn_sparse_prefill_gqa8(device float *arena [[buffer(0)]], device const float *qsa_q [[buffer(1)]],
                                            device const float *k_cache [[buffer(2)]], device const float *v_cache [[buffer(3)]],
                                            device const uint *qsa_sel [[buffer(4)]], constant MK &p [[buffer(8)]],
                                            uint tgid [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]],
                                            uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup float k_tg[4][256];
    alignas(16) threadgroup float v_tg[4][256];
    const uint r = tgid / p.kv_heads;
    const uint kvh = tgid % p.kv_heads;
    if (r >= p.rows) return;
    const uint row = p.row0 + r;
    const uint position = p.pos + row;
    const uint h = kvh * 8u + simd;

    const uint n_complete = (position + 1u) / 4u;
    const uint n_sel = min(p.m, n_complete);
    const uint partial_start = n_complete * 4u;
    const uint partial_len = position + 1u - partial_start;
    const device uint *sel_row = qsa_sel + ulong(r) * p.m;

    const device float4 *qp4 = reinterpret_cast<const device float4 *>(qsa_q + ulong(r) * (p.heads * 256u) + ulong(h) * 256u);
    const float4 q0 = qp4[lane] * p.scale;
    const float4 q1 = qp4[lane + 32u] * p.scale;
    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    float m = -INFINITY, l = 0.0f;

    const uint tk = lid / 64u;
    const uint d4 = lid & 63u;
    for (uint bi = 0u; bi < n_sel; ++bi) {
        const uint t = sel_row[bi] * 4u + tk;
        const ulong base = ulong(t % p.capacity) * (p.kv_heads * 256u) + ulong(kvh) * 256u;
        reinterpret_cast<threadgroup float4 *>(k_tg[tk])[d4] = reinterpret_cast<const device float4 *>(k_cache + base)[d4];
        reinterpret_cast<threadgroup float4 *>(v_tg[tk])[d4] = reinterpret_cast<const device float4 *>(v_cache + base)[d4];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint u = 0u; u < 4u; ++u) {
            const threadgroup float4 *kt4 = reinterpret_cast<const threadgroup float4 *>(k_tg[u]);
            const threadgroup float4 *vt4 = reinterpret_cast<const threadgroup float4 *>(v_tg[u]);
            const float dot_v = simd_sum(dot(q0, kt4[lane]) + dot(q1, kt4[lane + 32u]));
            const float nm = max(m, dot_v);
            const float f = (l == 0.0f) ? 0.0f : metal::precise::exp(m - nm);
            const float es = metal::precise::exp(dot_v - nm);
            m = nm;
            l = l * f + es;
            o0 = o0 * f + es * vt4[lane];
            o1 = o1 * f + es * vt4[lane + 32u];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (partial_len > 0u) {
        if (tk < partial_len) {
            const uint t = partial_start + tk;
            const ulong base = ulong(t % p.capacity) * (p.kv_heads * 256u) + ulong(kvh) * 256u;
            reinterpret_cast<threadgroup float4 *>(k_tg[tk])[d4] = reinterpret_cast<const device float4 *>(k_cache + base)[d4];
            reinterpret_cast<threadgroup float4 *>(v_tg[tk])[d4] = reinterpret_cast<const device float4 *>(v_cache + base)[d4];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint u = 0u; u < partial_len; ++u) {
            const threadgroup float4 *kt4 = reinterpret_cast<const threadgroup float4 *>(k_tg[u]);
            const threadgroup float4 *vt4 = reinterpret_cast<const threadgroup float4 *>(v_tg[u]);
            const float dot_v = simd_sum(dot(q0, kt4[lane]) + dot(q1, kt4[lane + 32u]));
            const float nm = max(m, dot_v);
            const float f = (l == 0.0f) ? 0.0f : metal::precise::exp(m - nm);
            const float es = metal::precise::exp(dot_v - nm);
            m = nm;
            l = l * f + es;
            o0 = o0 * f + es * vt4[lane];
            o1 = o1 * f + es * vt4[lane + 32u];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    const device float4 *gp4 = reinterpret_cast<const device float4 *>(arena + p.x + ulong(row) * p.xs + ulong(h) * 512u + 256u);
    device float4 *op4 = reinterpret_cast<device float4 *>(arena + p.y + ulong(row) * p.ys + ulong(h) * 256u);
    const float4 g0 = gp4[lane], g1 = gp4[lane + 32u];
    const float4 s0 = float4(mk_sigmoid(g0.x), mk_sigmoid(g0.y), mk_sigmoid(g0.z), mk_sigmoid(g0.w));
    const float4 s1 = float4(mk_sigmoid(g1.x), mk_sigmoid(g1.y), mk_sigmoid(g1.z), mk_sigmoid(g1.w));
    op4[lane] = (o0 * inv_l) * s0;
    op4[lane + 32u] = (o1 * inv_l) * s1;
}

// 2-row coalesced GQA-8 QSA dense prefill (D == 256, Hq == 8 * Hkv, 8 KB TG, 4-token block-max + fast::exp2).
// Grid: ((rows + 1) / 2) * kv_heads * 256, group 256. Buffers: 0=arena, 1=qsa_q, 2=k_cache, 3=v_cache.
kernel void mk_qsa_attn_dense_prefill_gqa8_2r(device float *arena [[buffer(0)]], device const float *qsa_q [[buffer(1)]],
                                              device const float *k_cache [[buffer(2)]], device const float *v_cache [[buffer(3)]],
                                              constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                              uint lid [[thread_position_in_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]],
                                              uint lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup float k_tg[4][256];
    alignas(16) threadgroup float v_tg[4][256];
    const uint r_pairs = (p.rows + 1u) / 2u;
    const uint rp_raw = tgid / p.kv_heads;
    if (rp_raw >= r_pairs) return;
    const uint rp = r_pairs - 1u - rp_raw;
    const uint kvh = tgid % p.kv_heads;
    const uint r0 = rp * 2u;
    const uint r1 = r0 + 1u;
    const bool has_r1 = (r1 < p.rows);
    const uint row0_g = p.row0 + r0;
    const uint pos0 = p.pos + row0_g;
    const uint pos1 = has_r1 ? (pos0 + 1u) : pos0;
    const uint h = kvh * 8u + simd;
    const float scale_log2 = p.scale * M_LOG2E_F;

    const device float4 *qp4_a = reinterpret_cast<const device float4 *>(qsa_q + ulong(r0) * (p.heads * 256u) + ulong(h) * 256u);
    const float4 q0a = qp4_a[lane] * scale_log2;
    const float4 q1a = qp4_a[lane + 32u] * scale_log2;
    const device float4 *qp4_b = reinterpret_cast<const device float4 *>(qsa_q + ulong(has_r1 ? r1 : r0) * (p.heads * 256u) + ulong(h) * 256u);
    const float4 q0b = qp4_b[lane] * scale_log2;
    const float4 q1b = qp4_b[lane + 32u] * scale_log2;

    float4 o0a = float4(0.0f), o1a = float4(0.0f);
    float4 o0b = float4(0.0f), o1b = float4(0.0f);
    float ma = -FLT_MAX, la = 0.0f;
    float mb = -FLT_MAX, lb = 0.0f;

    const uint tk = lid / 64u;
    const uint d4 = lid & 63u;
    const threadgroup float4 *kt4 = reinterpret_cast<const threadgroup float4 *>(k_tg);
    const threadgroup float4 *vt4 = reinterpret_cast<const threadgroup float4 *>(v_tg);

    for (uint t0 = 0u; t0 <= pos1; t0 += 4u) {
        const uint cnt = min(4u, pos1 + 1u - t0);
        if (tk < cnt) {
            uint t = t0 + tk;
            if (t >= p.capacity) t %= p.capacity;
            const ulong base = ulong(t) * (p.kv_heads * 256u) + ulong(kvh) * 256u;
            reinterpret_cast<threadgroup float4 *>(k_tg[tk])[d4] = reinterpret_cast<const device float4 *>(k_cache + base)[d4];
            reinterpret_cast<threadgroup float4 *>(v_tg[tk])[d4] = reinterpret_cast<const device float4 *>(v_cache + base)[d4];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (t0 + 3u <= pos0) {
            const float4 k00 = kt4[lane], k01 = kt4[lane + 32u];
            const float4 k10 = kt4[64u + lane], k11 = kt4[64u + lane + 32u];
            const float4 k20 = kt4[128u + lane], k21 = kt4[128u + lane + 32u];
            const float4 k30 = kt4[192u + lane], k31 = kt4[192u + lane + 32u];

            const float sa0 = simd_sum(dot(q0a, k00) + dot(q1a, k01));
            const float sa1 = simd_sum(dot(q0a, k10) + dot(q1a, k11));
            const float sa2 = simd_sum(dot(q0a, k20) + dot(q1a, k21));
            const float sa3 = simd_sum(dot(q0a, k30) + dot(q1a, k31));
            const float bma = max(max(sa0, sa1), max(sa2, sa3));
            const float nma = max(ma, bma);
            const float fa = (la == 0.0f) ? 0.0f : fast::exp2(ma - nma);
            ma = nma;
            const float wa0 = fast::exp2(sa0 - nma);
            const float wa1 = fast::exp2(sa1 - nma);
            const float wa2 = fast::exp2(sa2 - nma);
            const float wa3 = fast::exp2(sa3 - nma);
            la = la * fa + ((wa0 + wa1) + (wa2 + wa3));

            const float4 v00 = vt4[lane], v01 = vt4[lane + 32u];
            const float4 v10 = vt4[64u + lane], v11 = vt4[64u + lane + 32u];
            const float4 v20 = vt4[128u + lane], v21 = vt4[128u + lane + 32u];
            const float4 v30 = vt4[192u + lane], v31 = vt4[192u + lane + 32u];
            o0a = o0a * fa + wa0 * v00 + wa1 * v10 + wa2 * v20 + wa3 * v30;
            o1a = o1a * fa + wa0 * v01 + wa1 * v11 + wa2 * v21 + wa3 * v31;

            if (has_r1) {
                const float sb0 = simd_sum(dot(q0b, k00) + dot(q1b, k01));
                const float sb1 = simd_sum(dot(q0b, k10) + dot(q1b, k11));
                const float sb2 = simd_sum(dot(q0b, k20) + dot(q1b, k21));
                const float sb3 = simd_sum(dot(q0b, k30) + dot(q1b, k31));
                const float bmb = max(max(sb0, sb1), max(sb2, sb3));
                const float nmb = max(mb, bmb);
                const float fb = (lb == 0.0f) ? 0.0f : fast::exp2(mb - nmb);
                mb = nmb;
                const float wb0 = fast::exp2(sb0 - nmb);
                const float wb1 = fast::exp2(sb1 - nmb);
                const float wb2 = fast::exp2(sb2 - nmb);
                const float wb3 = fast::exp2(sb3 - nmb);
                lb = lb * fb + ((wb0 + wb1) + (wb2 + wb3));
                o0b = o0b * fb + wb0 * v00 + wb1 * v10 + wb2 * v20 + wb3 * v30;
                o1b = o1b * fb + wb0 * v01 + wb1 * v11 + wb2 * v21 + wb3 * v31;
            }
        } else {
            for (uint u = 0u; u < cnt; ++u) {
                const float4 ku0 = kt4[u * 64u + lane], ku1 = kt4[u * 64u + lane + 32u];
                const float4 vu0 = vt4[u * 64u + lane], vu1 = vt4[u * 64u + lane + 32u];
                const float dot_a = simd_sum(dot(q0a, ku0) + dot(q1a, ku1));
                const float dot_b = has_r1 ? simd_sum(dot(q0b, ku0) + dot(q1b, ku1)) : 0.0f;
                if (t0 + u <= pos0) {
                    const float nma = max(ma, dot_a);
                    const float fa = (la == 0.0f) ? 0.0f : fast::exp2(ma - nma);
                    const float esa = fast::exp2(dot_a - nma);
                    ma = nma;
                    la = la * fa + esa;
                    o0a = o0a * fa + esa * vu0;
                    o1a = o1a * fa + esa * vu1;
                }
                if (has_r1 && (t0 + u <= pos1)) {
                    const float nmb = max(mb, dot_b);
                    const float fb = (lb == 0.0f) ? 0.0f : fast::exp2(mb - nmb);
                    const float esb = fast::exp2(dot_b - nmb);
                    mb = nmb;
                    lb = lb * fb + esb;
                    o0b = o0b * fb + esb * vu0;
                    o1b = o1b * fb + esb * vu1;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    {
        const float inv_la = (la > 0.0f) ? (1.0f / la) : 0.0f;
        const device float4 *gp4 = reinterpret_cast<const device float4 *>(arena + p.x + ulong(row0_g) * p.xs + ulong(h) * 512u + 256u);
        device float4 *op4 = reinterpret_cast<device float4 *>(arena + p.y + ulong(row0_g) * p.ys + ulong(h) * 256u);
        const float4 g0 = gp4[lane], g1 = gp4[lane + 32u];
        op4[lane] = (o0a * inv_la) * float4(mk_sigmoid(g0.x), mk_sigmoid(g0.y), mk_sigmoid(g0.z), mk_sigmoid(g0.w));
        op4[lane + 32u] = (o1a * inv_la) * float4(mk_sigmoid(g1.x), mk_sigmoid(g1.y), mk_sigmoid(g1.z), mk_sigmoid(g1.w));
    }
    if (has_r1) {
        const uint row1_g = row0_g + 1u;
        const float inv_lb = (lb > 0.0f) ? (1.0f / lb) : 0.0f;
        const device float4 *gp4 = reinterpret_cast<const device float4 *>(arena + p.x + ulong(row1_g) * p.xs + ulong(h) * 512u + 256u);
        device float4 *op4 = reinterpret_cast<device float4 *>(arena + p.y + ulong(row1_g) * p.ys + ulong(h) * 256u);
        const float4 g0 = gp4[lane], g1 = gp4[lane + 32u];
        op4[lane] = (o0b * inv_lb) * float4(mk_sigmoid(g0.x), mk_sigmoid(g0.y), mk_sigmoid(g0.z), mk_sigmoid(g0.w));
        op4[lane + 32u] = (o1b * inv_lb) * float4(mk_sigmoid(g1.x), mk_sigmoid(g1.y), mk_sigmoid(g1.z), mk_sigmoid(g1.w));
    }
}

// Fast GQA-8 QSA sparse prefill: kvh-outer SLC grid, block bi+1 register prefetch, 4-tok block-max + fast::exp2.
// Grid: rows * kv_heads * 256, group 256. Buffers: 0=arena, 1=qsa_q, 2=k_cache, 3=v_cache, 4=qsa_sel.
kernel void mk_qsa_attn_sparse_prefill_gqa8_fast(device float *arena [[buffer(0)]], device const float *qsa_q [[buffer(1)]],
                                                 device const float *k_cache [[buffer(2)]], device const float *v_cache [[buffer(3)]],
                                                 device const uint *qsa_sel [[buffer(4)]], constant MK &p [[buffer(8)]],
                                                 uint tgid [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]],
                                                 uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup float k_tg[4][256];
    alignas(16) threadgroup float v_tg[4][256];
    const uint kvh = tgid / p.rows;
    const uint r = tgid % p.rows;
    if (kvh >= p.kv_heads) return;
    const uint row = p.row0 + r;
    const uint position = p.pos + row;
    const uint h = kvh * 8u + simd;

    const uint n_complete = (position + 1u) / 4u;
    const uint n_sel = min(p.m, n_complete);
    const uint partial_start = n_complete * 4u;
    const uint partial_len = position + 1u - partial_start;
    const device uint *sel_row = qsa_sel + ulong(r) * p.m;

    const float scale_log2 = p.scale * M_LOG2E_F;
    const device float4 *qp4 = reinterpret_cast<const device float4 *>(qsa_q + ulong(r) * (p.heads * 256u) + ulong(h) * 256u);
    const float4 q0 = qp4[lane] * scale_log2;
    const float4 q1 = qp4[lane + 32u] * scale_log2;
    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    float m = -FLT_MAX, l = 0.0f;

    const uint tk = lid / 64u;
    const uint d4 = lid & 63u;
    const threadgroup float4 *kt4 = reinterpret_cast<const threadgroup float4 *>(k_tg);
    const threadgroup float4 *vt4 = reinterpret_cast<const threadgroup float4 *>(v_tg);

    if (n_sel > 0u) {
        uint t = sel_row[0] * 4u + tk;
        if (t >= p.capacity) t %= p.capacity;
        const ulong base = ulong(t) * (p.kv_heads * 256u) + ulong(kvh) * 256u;
        reinterpret_cast<threadgroup float4 *>(k_tg[tk])[d4] = reinterpret_cast<const device float4 *>(k_cache + base)[d4];
        reinterpret_cast<threadgroup float4 *>(v_tg[tk])[d4] = reinterpret_cast<const device float4 *>(v_cache + base)[d4];
    }

    for (uint bi = 0u; bi < n_sel; ++bi) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float4 k_next = float4(0.0f), v_next = float4(0.0f);
        if (bi + 1u < n_sel) {
            uint tn = sel_row[bi + 1u] * 4u + tk;
            if (tn >= p.capacity) tn %= p.capacity;
            const ulong base_n = ulong(tn) * (p.kv_heads * 256u) + ulong(kvh) * 256u;
            k_next = reinterpret_cast<const device float4 *>(k_cache + base_n)[d4];
            v_next = reinterpret_cast<const device float4 *>(v_cache + base_n)[d4];
        }

        const float s0 = simd_sum(dot(q0, kt4[lane]) + dot(q1, kt4[lane + 32u]));
        const float s1 = simd_sum(dot(q0, kt4[64u + lane]) + dot(q1, kt4[64u + lane + 32u]));
        const float s2 = simd_sum(dot(q0, kt4[128u + lane]) + dot(q1, kt4[128u + lane + 32u]));
        const float s3 = simd_sum(dot(q0, kt4[192u + lane]) + dot(q1, kt4[192u + lane + 32u]));
        const float bm = max(max(s0, s1), max(s2, s3));
        const float nm = max(m, bm);
        const float f = (l == 0.0f) ? 0.0f : fast::exp2(m - nm);
        m = nm;
        const float w0 = fast::exp2(s0 - nm);
        const float w1 = fast::exp2(s1 - nm);
        const float w2 = fast::exp2(s2 - nm);
        const float w3 = fast::exp2(s3 - nm);
        l = l * f + ((w0 + w1) + (w2 + w3));
        o0 = o0 * f + w0 * vt4[lane] + w1 * vt4[64u + lane] + w2 * vt4[128u + lane] + w3 * vt4[192u + lane];
        o1 = o1 * f + w0 * vt4[lane + 32u] + w1 * vt4[64u + lane + 32u] + w2 * vt4[128u + lane + 32u] + w3 * vt4[192u + lane + 32u];

        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (bi + 1u < n_sel) {
            reinterpret_cast<threadgroup float4 *>(k_tg[tk])[d4] = k_next;
            reinterpret_cast<threadgroup float4 *>(v_tg[tk])[d4] = v_next;
        }
    }

    if (partial_len > 0u) {
        if (tk < partial_len) {
            uint t = partial_start + tk;
            if (t >= p.capacity) t %= p.capacity;
            const ulong base = ulong(t) * (p.kv_heads * 256u) + ulong(kvh) * 256u;
            reinterpret_cast<threadgroup float4 *>(k_tg[tk])[d4] = reinterpret_cast<const device float4 *>(k_cache + base)[d4];
            reinterpret_cast<threadgroup float4 *>(v_tg[tk])[d4] = reinterpret_cast<const device float4 *>(v_cache + base)[d4];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint u = 0u; u < partial_len; ++u) {
            const float dot_v = simd_sum(dot(q0, kt4[u * 64u + lane]) + dot(q1, kt4[u * 64u + lane + 32u]));
            const float nm = max(m, dot_v);
            const float f = (l == 0.0f) ? 0.0f : fast::exp2(m - nm);
            const float es = fast::exp2(dot_v - nm);
            m = nm;
            l = l * f + es;
            o0 = o0 * f + es * vt4[u * 64u + lane];
            o1 = o1 * f + es * vt4[u * 64u + lane + 32u];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    const device float4 *gp4 = reinterpret_cast<const device float4 *>(arena + p.x + ulong(row) * p.xs + ulong(h) * 512u + 256u);
    device float4 *op4 = reinterpret_cast<device float4 *>(arena + p.y + ulong(row) * p.ys + ulong(h) * 256u);
    const float4 g0 = gp4[lane], g1 = gp4[lane + 32u];
    const float4 sig0 = float4(mk_sigmoid(g0.x), mk_sigmoid(g0.y), mk_sigmoid(g0.z), mk_sigmoid(g0.w));
    const float4 sig1 = float4(mk_sigmoid(g1.x), mk_sigmoid(g1.y), mk_sigmoid(g1.z), mk_sigmoid(g1.w));
    op4[lane] = (o0 * inv_l) * sig0;
    op4[lane + 32u] = (o1 * inv_l) * sig1;
}

// Parallel 8-row-tiled causal conv + silu reading ring read-only (pairs with mk_gdn_ring_update_tail).
// Grid: ((rows + 7) / 8) * p.n, group min(..., 256). Buffers: 0=conv_ring, 1=conv_w, 2=arena.
kernel void mk_gdn_conv_silu_parallel(device const float *ring [[buffer(0)]], device const uchar *cw [[buffer(1)]],
                                      device float *arena [[buffer(2)]], constant MK &p [[buffer(8)]],
                                      uint gid [[thread_position_in_grid]]) {
    const uint r0 = (gid / p.n) * 8u;
    const uint c = gid % p.n;
    if (r0 >= p.rows || p.taps == 0u || p.taps > 8u) return;

    float wt[8];
    const uint taps = p.taps;
    for (uint k = 0u; k < taps; ++k) wt[k] = mk_load(cw, p.w, p.dtype, ulong(c) * taps + k);

    const long batch_start = long(p.pos) + long(p.row0);
    const long tile_start = batch_start + long(r0);
    float hist[8];
    for (uint k = 0u; k + 1u < taps; ++k) {
        const long q = tile_start - long(taps - 1u) + long(k);
        if (q < 0) hist[k] = 0.0f;
        else if (q < batch_start) hist[k] = ring[ulong(q % p.capacity) * p.n + c];
        else hist[k] = arena[p.x + ulong(p.row0 + uint(q - batch_start)) * p.xs + c];
    }

    const uint cnt = min(8u, p.rows - r0);
    for (uint u = 0u; u < cnt; ++u) {
        const uint row = p.row0 + r0 + u;
        const float x = arena[p.x + ulong(row) * p.xs + c];
        hist[taps - 1u] = x;
        float acc = 0.0f;
        for (uint k = 0u; k < taps; ++k) acc += wt[k] * hist[k];
        arena[p.y + ulong(row) * p.ys + c] = acc * mk_sigmoid(acc);
        for (uint k = 0u; k + 1u < taps; ++k) hist[k] = hist[k + 1u];
    }
}

kernel void mk_gdn_conv_silu_parallel32(device const float *ring [[buffer(0)]], device const uchar *cw [[buffer(1)]],
                                          device float *arena [[buffer(2)]], constant MK &p [[buffer(8)]],
                                          uint gid [[thread_position_in_grid]]) {
    const uint r0 = (gid / p.n) * 32u;
    const uint c = gid % p.n;
    if (r0 >= p.rows || p.taps == 0u || p.taps > 8u) return;

    float wt[8];
    const uint taps = p.taps;
    for (uint k = 0u; k < taps; ++k) wt[k] = mk_load(cw, p.w, p.dtype, ulong(c) * taps + k);

    const long batch_start = long(p.pos) + long(p.row0);
    const long tile_start = batch_start + long(r0);
    float hist[8];
    for (uint k = 0u; k + 1u < taps; ++k) {
        const long q = tile_start - long(taps - 1u) + long(k);
        if (q < 0) hist[k] = 0.0f;
        else if (q < batch_start) hist[k] = ring[ulong(q % p.capacity) * p.n + c];
        else hist[k] = arena[p.x + ulong(p.row0 + uint(q - batch_start)) * p.xs + c];
    }

    const uint cnt = min(32u, p.rows - r0);
    for (uint u = 0u; u < cnt; ++u) {
        const uint row = p.row0 + r0 + u;
        const float x = arena[p.x + ulong(row) * p.xs + c];
        hist[taps - 1u] = x;
        float acc = 0.0f;
        for (uint k = 0u; k < taps; ++k) acc += wt[k] * hist[k];
        arena[p.y + ulong(row) * p.ys + c] = acc * mk_sigmoid(acc);
        for (uint k = 0u; k + 1u < taps; ++k) hist[k] = hist[k + 1u];
    }
}

// Writes the final tail = min(rows, p.capacity) rows from arena[p.x] into conv_ring after parallel conv.
// Grid: tail * p.n, group min(..., 256). Buffers: 0=conv_ring, 1=arena.
kernel void mk_gdn_ring_update_tail(device float *ring [[buffer(0)]], device const float *arena [[buffer(1)]],
                                    constant MK &p [[buffer(8)]], uint gid [[thread_position_in_grid]]) {
    if (gid >= p.rows * p.n) return;
    const uint r = gid / p.n;
    const uint c = gid % p.n;
    const uint row = p.row0 + r;
    ring[ulong((p.pos + row) % p.capacity) * p.n + c] = arena[p.x + ulong(row) * p.xs + c];
}

// 16-token cooperatively staged GDN prefill (p.dim == 128, p.m == 128).
// 1 TG of 256 threads (8 SIMDs) owns 8 dv columns of 1 hv: stages normalized q/k and g/beta across 16 tokens once.
// Grid: p.heads * (p.m / 8) * 256, group 256. Buffers: 0=a_log, 1=dt_bias, 2=arena, 3=state.
kernel void mk_gated_delta_net_prefill(device const uchar *a_log [[buffer(0)]], device const uchar *dt_bias [[buffer(1)]],
                                       device float *arena [[buffer(2)]], device float *state [[buffer(3)]],
                                       constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                       uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint tiles_dv = p.m / 8u;
    const uint hv = tgid / tiles_dv;
    const uint dv = (tgid % tiles_dv) * 8u + simd;
    if (hv >= p.heads) return;

    const uint hk = hv / (p.heads / p.kv_heads);
    const uint key_dim = p.kv_heads * 128u;
    const float a_exp = metal::precise::exp(mk_load(a_log, p.w, p.dtype, hv));
    const float dt_b = mk_load(dt_bias, p.s, p.sdtype, hv);
    const float scale_q = metal::rsqrt(128.0f);

    device float4 *st4_ptr = reinterpret_cast<device float4 *>(state + (ulong(hv) * p.m + dv) * 128u);
    float4 st4 = st4_ptr[lane];

    alignas(16) threadgroup float q_tg[16][128];
    alignas(16) threadgroup float k_tg[16][128];
    threadgroup float g_tg[16], b_tg[16];

    for (uint r0 = 0u; r0 < p.rows; r0 += 16u) {
        const uint cnt = min(16u, p.rows - r0);
        for (uint u = simd; u < cnt; u += 8u) {
            const uint row = p.row0 + r0 + u;
            device const float *row_qkv = arena + p.x + ulong(row) * p.xs;
            const float4 qq4 = reinterpret_cast<const device float4 *>(row_qkv + ulong(hk) * 128u)[lane];
            const float4 kk4 = reinterpret_cast<const device float4 *>(row_qkv + key_dim + ulong(hk) * 128u)[lane];
            const float q_inv = metal::rsqrt(simd_sum(dot(qq4, qq4)) + p.eps) * scale_q;
            const float k_inv = metal::rsqrt(simd_sum(dot(kk4, kk4)) + p.eps);
            reinterpret_cast<threadgroup float4 *>(q_tg[u])[lane] = qq4 * q_inv;
            reinterpret_cast<threadgroup float4 *>(k_tg[u])[lane] = kk4 * k_inv;
            if (lane == 0u) {
                const float a_val = arena[p.y + ulong(row) * p.ys + hv];
                const float b_val = arena[p.z + ulong(row) * p.zs + hv];
                const float sp_in = a_val + dt_b;
                const float sp = sp_in > 20.0f ? sp_in : metal::precise::log(1.0f + metal::precise::exp(sp_in));
                g_tg[u] = metal::precise::exp(-a_exp * sp);
                b_tg[u] = mk_sigmoid(b_val);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint u = 0u; u < cnt; ++u) {
            const uint row = p.row0 + r0 + u;
            const float4 qn4 = reinterpret_cast<const threadgroup float4 *>(q_tg[u])[lane];
            const float4 kn4 = reinterpret_cast<const threadgroup float4 *>(k_tg[u])[lane];
            const float g_val = g_tg[u];
            const float beta_val = b_tg[u];
            const float v_val = arena[p.x + ulong(row) * p.xs + 2u * key_dim + ulong(hv) * p.m + dv];
            st4 *= g_val;
            const float kv_mem = simd_sum(dot(st4, kn4));
            const float delta = (v_val - kv_mem) * beta_val;
            st4 += kn4 * delta;
            const float out = simd_sum(dot(st4, qn4));
            if (lane == 0u) arena[p.every + ulong(row) * p.pad_k + ulong(hv) * p.m + dv] = out;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    st4_ptr[lane] = st4;
}

// 8-token cooperatively staged GDN prefill (8.7 KB TG -> 3 TGs/core, 2 dv/SIMD ILP, p.dim == 128).
// Grid: p.heads * (p.m / 8) * 128, group 128. Buffers: 0=a_log, 1=dt_bias, 2=arena, 3=state.
kernel void mk_gated_delta_net_prefill_c8(device const uchar *a_log [[buffer(0)]], device const uchar *dt_bias [[buffer(1)]],
                                          device float *arena [[buffer(2)]], device float *state [[buffer(3)]],
                                          constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                          uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint tiles_dv = p.m / 8u;
    const uint hv = tgid / tiles_dv;
    const uint dv_base = (tgid % tiles_dv) * 8u;
    if (hv >= p.heads) return;

    const uint dv0 = dv_base + simd * 2u;
    const uint dv1 = dv0 + 1u;
    const uint hk = hv / (p.heads / p.kv_heads);
    const uint key_dim = p.kv_heads * 128u;
    const float a_exp = metal::precise::exp(mk_load(a_log, p.w, p.dtype, hv));
    const float dt_b = mk_load(dt_bias, p.s, p.sdtype, hv);
    const float scale_q = metal::rsqrt(128.0f);

    device float4 *st4_p0 = reinterpret_cast<device float4 *>(state + (ulong(hv) * p.m + dv0) * 128u);
    device float4 *st4_p1 = reinterpret_cast<device float4 *>(state + (ulong(hv) * p.m + dv1) * 128u);
    float4 st0 = st4_p0[lane];
    float4 st1 = st4_p1[lane];

    alignas(16) threadgroup float q_tg[8][128];
    alignas(16) threadgroup float k_tg[8][128];
    alignas(16) threadgroup float v_tg[8][8];
    alignas(16) threadgroup float o_tg[8][8];
    threadgroup float g_tg[8], b_tg[8];

    for (uint r0 = 0u; r0 < p.rows; r0 += 8u) {
        const uint cnt = min(8u, p.rows - r0);
        for (uint u = simd; u < cnt; u += 4u) {
            const uint row = p.row0 + r0 + u;
            device const float *row_qkv = arena + p.x + ulong(row) * p.xs;
            const float4 qq4 = reinterpret_cast<const device float4 *>(row_qkv + ulong(hk) * 128u)[lane];
            const float4 kk4 = reinterpret_cast<const device float4 *>(row_qkv + key_dim + ulong(hk) * 128u)[lane];
            const float q_inv = metal::rsqrt(simd_sum(dot(qq4, qq4)) + p.eps) * scale_q;
            const float k_inv = metal::rsqrt(simd_sum(dot(kk4, kk4)) + p.eps);
            reinterpret_cast<threadgroup float4 *>(q_tg[u])[lane] = qq4 * q_inv;
            reinterpret_cast<threadgroup float4 *>(k_tg[u])[lane] = kk4 * k_inv;
            if (lane < 8u) {
                v_tg[u][lane] = row_qkv[2u * key_dim + ulong(hv) * p.m + dv_base + lane];
            }
            if (lane == 0u) {
                const float a_val = arena[p.y + ulong(row) * p.ys + hv];
                const float b_val = arena[p.z + ulong(row) * p.zs + hv];
                const float sp_in = a_val + dt_b;
                const float sp = sp_in > 20.0f ? sp_in : metal::precise::log(1.0f + metal::precise::exp(sp_in));
                g_tg[u] = metal::precise::exp(-a_exp * sp);
                b_tg[u] = mk_sigmoid(b_val);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint u = 0u; u < cnt; ++u) {
            const float4 qn4 = reinterpret_cast<const threadgroup float4 *>(q_tg[u])[lane];
            const float4 kn4 = reinterpret_cast<const threadgroup float4 *>(k_tg[u])[lane];
            const float g_val = g_tg[u];
            const float beta_val = b_tg[u];
            const float v0 = v_tg[u][simd * 2u];
            const float v1 = v_tg[u][simd * 2u + 1u];
            st0 *= g_val;
            st1 *= g_val;
            const float kv0 = simd_sum(dot(st0, kn4));
            const float kv1 = simd_sum(dot(st1, kn4));
            st0 += kn4 * ((v0 - kv0) * beta_val);
            st1 += kn4 * ((v1 - kv1) * beta_val);
            const float out0 = simd_sum(dot(st0, qn4));
            const float out1 = simd_sum(dot(st1, qn4));
            if (lane == 0u) {
                o_tg[u][simd * 2u] = out0;
                o_tg[u][simd * 2u + 1u] = out1;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint u = simd; u < cnt; u += 4u) {
            if (lane < 8u) {
                const uint row = p.row0 + r0 + u;
                arena[p.every + ulong(row) * p.pad_k + ulong(hv) * p.m + dv_base + lane] = o_tg[u][lane];
            }
        }
    }
    st4_p0[lane] = st0;
    st4_p1[lane] = st1;
}

// 8-token cooperatively staged GDN prefill (4 dv/SIMD, 16 dv/TG, 9.2 KB TG, p.dim == 128).
// Grid: p.heads * (p.m / 16) * 128, group 128. Buffers: 0=a_log, 1=dt_bias, 2=arena, 3=state.
kernel void mk_gated_delta_net_prefill_c8_4dv(device const uchar *a_log [[buffer(0)]], device const uchar *dt_bias [[buffer(1)]],
                                              device float *arena [[buffer(2)]], device float *state [[buffer(3)]],
                                              constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                              uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint tiles_dv = p.m / 16u;
    const uint hv = tgid / tiles_dv;
    const uint dv_base = (tgid % tiles_dv) * 16u;
    if (hv >= p.heads) return;

    const uint dv0 = dv_base + simd * 4u;
    const uint hk = hv / (p.heads / p.kv_heads);
    const uint key_dim = p.kv_heads * 128u;
    const float a_exp = metal::precise::exp(mk_load(a_log, p.w, p.dtype, hv));
    const float dt_b = mk_load(dt_bias, p.s, p.sdtype, hv);
    const float scale_q = metal::rsqrt(128.0f);

    device float4 *st_ptr[4];
    float4 st[4];
    MK_UNROLL
    for (uint j = 0u; j < 4u; ++j) {
        st_ptr[j] = reinterpret_cast<device float4 *>(state + (ulong(hv) * p.m + dv0 + j) * 128u);
        st[j] = st_ptr[j][lane];
    }

    alignas(16) threadgroup float q_tg[8][128];
    alignas(16) threadgroup float k_tg[8][128];
    alignas(16) threadgroup float v_tg[8][16];
    alignas(16) threadgroup float o_tg[8][16];
    threadgroup float g_tg[8], b_tg[8];

    for (uint r0 = 0u; r0 < p.rows; r0 += 8u) {
        const uint cnt = min(8u, p.rows - r0);
        for (uint u = simd; u < cnt; u += 4u) {
            const uint row = p.row0 + r0 + u;
            device const float *row_qkv = arena + p.x + ulong(row) * p.xs;
            const float4 qq4 = reinterpret_cast<const device float4 *>(row_qkv + ulong(hk) * 128u)[lane];
            const float4 kk4 = reinterpret_cast<const device float4 *>(row_qkv + key_dim + ulong(hk) * 128u)[lane];
            const float q_inv = metal::rsqrt(simd_sum(dot(qq4, qq4)) + p.eps) * scale_q;
            const float k_inv = metal::rsqrt(simd_sum(dot(kk4, kk4)) + p.eps);
            reinterpret_cast<threadgroup float4 *>(q_tg[u])[lane] = qq4 * q_inv;
            reinterpret_cast<threadgroup float4 *>(k_tg[u])[lane] = kk4 * k_inv;
            if (lane < 16u) {
                v_tg[u][lane] = row_qkv[2u * key_dim + ulong(hv) * p.m + dv_base + lane];
            }
            if (lane == 0u) {
                const float a_val = arena[p.y + ulong(row) * p.ys + hv];
                const float b_val = arena[p.z + ulong(row) * p.zs + hv];
                const float sp_in = a_val + dt_b;
                const float sp = sp_in > 20.0f ? sp_in : metal::precise::log(1.0f + metal::precise::exp(sp_in));
                g_tg[u] = metal::precise::exp(-a_exp * sp);
                b_tg[u] = mk_sigmoid(b_val);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto step_u = [&](uint u) {
            const float4 qn4 = reinterpret_cast<const threadgroup float4 *>(q_tg[u])[lane];
            const float4 kn4 = reinterpret_cast<const threadgroup float4 *>(k_tg[u])[lane];
            const float g_val = g_tg[u];
            const float beta_val = b_tg[u];
            MK_UNROLL
            for (uint j = 0u; j < 4u; ++j) {
                const float vj = v_tg[u][simd * 4u + j];
                st[j] *= g_val;
                const float kvj = simd_sum(dot(st[j], kn4));
                st[j] += kn4 * ((vj - kvj) * beta_val);
                const float outj = simd_sum(dot(st[j], qn4));
                if (lane == 0u) o_tg[u][simd * 4u + j] = outj;
            }
        };
        if (cnt == 8u) {
            MK_UNROLL
            for (uint u = 0u; u < 8u; ++u) step_u(u);
        } else {
            for (uint u = 0u; u < cnt; ++u) step_u(u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint u = simd; u < cnt; u += 4u) {
            if (lane < 16u) {
                const uint row = p.row0 + r0 + u;
                arena[p.every + ulong(row) * p.pad_k + ulong(hv) * p.m + dv_base + lane] = o_tg[u][lane];
            }
        }
    }
    MK_UNROLL
    for (uint j = 0u; j < 4u; ++j) st_ptr[j][lane] = st[j];
}

// Chunkwise WY FP32 MMA GDN prefill (C=16, DV_TILE=32, 4 SIMDs = 128 threads, dk=128, dv%32==0).
// Grid: v_heads * (p.m / 32) * 128, group 128. Buffers: 0=a_log, 1=dt_bias, 2=arena, 3=state.
kernel void mk_gated_delta_net_prefill_wy16_fp32(device const uchar *a_log [[buffer(0)]], device const uchar *dt_bias [[buffer(1)]],
                                                 device float *arena [[buffer(2)]], device float *state [[buffer(3)]],
                                                 constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                                 uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint tiles_dv = p.m / 32u;
    const uint hv = tgid / tiles_dv;
    const uint dv_base = (tgid % tiles_dv) * 32u;
    if (hv >= p.heads) return;

    const uint dv0 = dv_base + simd * 8u;
    const uint hk = hv / (p.heads / p.kv_heads);
    const uint key_dim = p.kv_heads * 128u;
    const float a_exp = metal::precise::exp(mk_load(a_log, p.w, p.dtype, hv));
    const float dt_b = mk_load(dt_bias, p.s, p.sdtype, hv);
    const float scale_q = metal::rsqrt(128.0f);

    const uint qid = lane / 4u;
    const uint sm = (qid & 4u) + (lane / 2u) % 4u;
    const uint sn = (qid & 2u) * 2u + (lane % 2u) * 2u;

    device float *st_base = state + (ulong(hv) * p.m + dv0) * 128u;
    simdgroup_float8x8 St[16];
    MK_UNROLL
    for (uint d = 0u; d < 16u; ++d) {
        simdgroup_load(St[d], st_base + d * 8u, 128u, ulong2(0, 0), false);
    }

    alignas(16) threadgroup float Q_tg[16][132];
    alignas(16) threadgroup float K_tg[16][132];
    alignas(16) threadgroup float G_kk[16u * 16u];
    alignas(16) threadgroup float G_qk[16u * 16u];
    alignas(16) threadgroup float L_inv[16u * 16u];
    alignas(16) threadgroup float S_sc[4][8u * 20u];
    alignas(16) threadgroup float V_tg[16u * 32u];
    threadgroup float cs_tg[16], beta_tg[16], gamma_tg[16];

    threadgroup float *my_sc = S_sc[simd];

    for (uint r0 = 0u; r0 < p.rows; r0 += 16u) {
        const uint cnt = min(16u, p.rows - r0);
        for (uint u = simd; u < 16u; u += 4u) {
            if (u < cnt) {
                const uint row = p.row0 + r0 + u;
                device const float *row_qkv = arena + p.x + ulong(row) * p.xs;
                const float4 qq4 = reinterpret_cast<const device float4 *>(row_qkv + ulong(hk) * 128u)[lane];
                const float4 kk4 = reinterpret_cast<const device float4 *>(row_qkv + key_dim + ulong(hk) * 128u)[lane];
                const float q_inv = metal::rsqrt(simd_sum(dot(qq4, qq4)) + p.eps) * scale_q;
                const float k_inv = metal::rsqrt(simd_sum(dot(kk4, kk4)) + p.eps);
                reinterpret_cast<threadgroup float4 *>(Q_tg[u])[lane] = qq4 * q_inv;
                reinterpret_cast<threadgroup float4 *>(K_tg[u])[lane] = kk4 * k_inv;
                V_tg[u * 32u + lane] = row_qkv[2u * key_dim + ulong(hv) * p.m + dv_base + lane];
                if (lane == 0u) {
                    const float a_val = arena[p.y + ulong(row) * p.ys + hv];
                    const float b_val = arena[p.z + ulong(row) * p.zs + hv];
                    const float sp_in = a_val + dt_b;
                    const float sp = sp_in > 20.0f ? sp_in : metal::precise::log(1.0f + metal::precise::exp(sp_in));
                    cs_tg[u] = fmax(-a_exp * sp, -80.0f);
                    beta_tg[u] = mk_sigmoid(b_val);
                }
            } else {
                reinterpret_cast<threadgroup float4 *>(Q_tg[u])[lane] = float4(0.0f);
                reinterpret_cast<threadgroup float4 *>(K_tg[u])[lane] = float4(0.0f);
                V_tg[u * 32u + lane] = 0.0f;
                if (lane == 0u) {
                    cs_tg[u] = 0.0f;
                    beta_tg[u] = 0.0f;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd == 0u) {
            const float lg = (lane < 16u) ? cs_tg[lane] : 0.0f;
            const float ps = simd_prefix_exclusive_sum(lg) + lg;
            if (lane < 16u) {
                cs_tg[lane] = ps;
                gamma_tg[lane] = metal::precise::exp(ps);
            }
        }

        // Compute G_kk = K @ K^T (simds 0,1) and G_qk = Q @ K^T (simds 2,3).
        {
            const bool is_qk = (simd >= 2u);
            const uint row_off = (simd & 1u) * 8u;
            simdgroup_float8x8 G0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 G1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            MK_UNROLL
            for (uint d = 0u; d < 16u; ++d) {
                simdgroup_float8x8 Am, Kb0, Kb1;
                if (is_qk) {
                    const float2 av = *reinterpret_cast<const threadgroup float2 *>(&Q_tg[row_off + sm][d * 8u + sn]);
                    Am.thread_elements()[0] = av.x;
                    Am.thread_elements()[1] = av.y;
                } else {
                    const float2 av = *reinterpret_cast<const threadgroup float2 *>(&K_tg[row_off + sm][d * 8u + sn]);
                    Am.thread_elements()[0] = av.x;
                    Am.thread_elements()[1] = av.y;
                }
                const threadgroup float *pk0 = &K_tg[sn][d * 8u + sm];
                Kb0.thread_elements()[0] = pk0[0];
                Kb0.thread_elements()[1] = pk0[132];
                const threadgroup float *pk1 = &K_tg[8u + sn][d * 8u + sm];
                Kb1.thread_elements()[0] = pk1[0];
                Kb1.thread_elements()[1] = pk1[132];
                simdgroup_multiply_accumulate(G0, Am, Kb0, G0);
                simdgroup_multiply_accumulate(G1, Am, Kb1, G1);
            }
            threadgroup float *g_dst = is_qk ? (G_qk + row_off * 16u) : (G_kk + row_off * 16u);
            simdgroup_store(G0, g_dst + 0u, 16u);
            simdgroup_store(G1, g_dst + 8u, 16u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd == 0u && lane < 16u) {
            const uint col = lane;
            for (uint r = 0u; r < col; ++r) L_inv[r * 16u + col] = 0.0f;
            L_inv[col * 16u + col] = 1.0f;
            for (uint r = col + 1u; r < 16u; ++r) {
                float acc = 0.0f;
                const float br = beta_tg[r];
                const float csr = cs_tg[r];
                for (uint j = col; j < r; ++j) {
                    const float l_rj = br * metal::precise::exp(csr - cs_tg[j]) * G_kk[r * 16u + j];
                    acc = fma(l_rj, L_inv[j * 16u + col], acc);
                }
                L_inv[r * 16u + col] = -acc;
            }
        }
        if (simd == 1u) {
            for (uint idx = lane; idx < 256u; idx += 32u) {
                const uint r = idx >> 4u;
                const uint j = idx & 15u;
                G_qk[idx] = (j <= r) ? (metal::precise::exp(cs_tg[r] - cs_tg[j]) * G_qk[idx]) : 0.0f;
            }
        }

        // All 4 SIMDs compute Sk = St @ K^T and Sq = St @ Q^T while Q_tg, K_tg remain read-only.
        simdgroup_float8x8 Sk0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 Sk1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 Sq0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 Sq1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        MK_UNROLL
        for (uint d = 0u; d < 16u; ++d) {
            simdgroup_float8x8 Kb0, Kb1, Qb0, Qb1;
            const threadgroup float *pk0 = &K_tg[sn][d * 8u + sm];
            Kb0.thread_elements()[0] = pk0[0];
            Kb0.thread_elements()[1] = pk0[132];
            const threadgroup float *pk1 = &K_tg[8u + sn][d * 8u + sm];
            Kb1.thread_elements()[0] = pk1[0];
            Kb1.thread_elements()[1] = pk1[132];
            simdgroup_multiply_accumulate(Sk0, St[d], Kb0, Sk0);
            simdgroup_multiply_accumulate(Sk1, St[d], Kb1, Sk1);

            const threadgroup float *pq0 = &Q_tg[sn][d * 8u + sm];
            Qb0.thread_elements()[0] = pq0[0];
            Qb0.thread_elements()[1] = pq0[132];
            const threadgroup float *pq1 = &Q_tg[8u + sn][d * 8u + sm];
            Qb1.thread_elements()[0] = pq1[0];
            Qb1.thread_elements()[1] = pq1[132];
            simdgroup_multiply_accumulate(Sq0, St[d], Qb0, Sq0);
            simdgroup_multiply_accumulate(Sq1, St[d], Qb1, Sq1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // R = beta * (V - gamma * Sk) in private SIMD scratch S_sc[simd]
        simdgroup_store(Sk0, my_sc + 0u, 20u);
        simdgroup_store(Sk1, my_sc + 8u, 20u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        MK_UNROLL
        for (uint k = 0u; k < 4u; ++k) {
            const uint idx = k * 32u + lane;
            const uint r_loc = idx >> 4u;
            const uint u = idx & 15u;
            my_sc[r_loc * 20u + u] = beta_tg[u] * (V_tg[u * 32u + simd * 8u + r_loc] - gamma_tg[u] * my_sc[r_loc * 20u + u]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 R0, R1;
        simdgroup_load(R0, my_sc + 0u, 20u, ulong2(0, 0), false);
        simdgroup_load(R1, my_sc + 8u, 20u, ulong2(0, 0), false);

        // D = R @ L_inv^T
        simdgroup_float8x8 L00, L10, L11;
        {
            const threadgroup float *p00 = L_inv + sn * 16u + sm;
            L00.thread_elements()[0] = p00[0];
            L00.thread_elements()[1] = p00[16];
            const threadgroup float *p10 = L_inv + (8u + sn) * 16u + sm;
            L10.thread_elements()[0] = p10[0];
            L10.thread_elements()[1] = p10[16];
            const threadgroup float *p11 = L_inv + (8u + sn) * 16u + 8u + sm;
            L11.thread_elements()[0] = p11[0];
            L11.thread_elements()[1] = p11[16];
        }
        simdgroup_float8x8 D0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 D1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_multiply_accumulate(D0, R0, L00, D0);
        simdgroup_multiply_accumulate(D1, R0, L10, D1);
        simdgroup_multiply_accumulate(D1, R1, L11, D1);

        // O = Sq * diag(gamma) + D @ M^T (where M is stored in G_qk)
        Sq0.thread_elements()[0] *= gamma_tg[sn];
        Sq0.thread_elements()[1] *= gamma_tg[sn + 1u];
        Sq1.thread_elements()[0] *= gamma_tg[8u + sn];
        Sq1.thread_elements()[1] *= gamma_tg[8u + sn + 1u];
        simdgroup_float8x8 M00, M10, M11;
        {
            const threadgroup float *m00 = G_qk + sn * 16u + sm;
            M00.thread_elements()[0] = m00[0];
            M00.thread_elements()[1] = m00[16];
            const threadgroup float *m10 = G_qk + (8u + sn) * 16u + sm;
            M10.thread_elements()[0] = m10[0];
            M10.thread_elements()[1] = m10[16];
            const threadgroup float *m11 = G_qk + (8u + sn) * 16u + 8u + sm;
            M11.thread_elements()[0] = m11[0];
            M11.thread_elements()[1] = m11[16];
        }
        simdgroup_float8x8 O0, O1;
        simdgroup_multiply_accumulate(O0, D0, M00, Sq0);
        simdgroup_multiply_accumulate(O1, D0, M10, Sq1);
        simdgroup_multiply_accumulate(O1, D1, M11, O1);

        simdgroup_store(O0, my_sc + 0u, 20u);
        simdgroup_store(O1, my_sc + 8u, 20u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        MK_UNROLL
        for (uint k = 0u; k < 4u; ++k) {
            const uint idx = k * 32u + lane;
            const uint r_loc = idx >> 4u;
            const uint u = idx & 15u;
            if (u < cnt) {
                const uint row = p.row0 + r0 + u;
                arena[p.every + ulong(row) * p.pad_k + ulong(hv) * p.m + dv0 + r_loc] = my_sc[r_loc * 20u + u];
            }
        }

        // Update persistent state St[16]
        const float cs_end = cs_tg[cnt - 1u];
        const float gamma_end = gamma_tg[cnt - 1u];
        D0.thread_elements()[0] *= (sn < cnt) ? metal::precise::exp(cs_end - cs_tg[sn]) : 0.0f;
        D0.thread_elements()[1] *= (sn + 1u < cnt) ? metal::precise::exp(cs_end - cs_tg[sn + 1u]) : 0.0f;
        D1.thread_elements()[0] *= (8u + sn < cnt) ? metal::precise::exp(cs_end - cs_tg[8u + sn]) : 0.0f;
        D1.thread_elements()[1] *= (8u + sn + 1u < cnt) ? metal::precise::exp(cs_end - cs_tg[8u + sn + 1u]) : 0.0f;
        MK_UNROLL
        for (uint d = 0u; d < 16u; ++d) {
            St[d].thread_elements()[0] *= gamma_end;
            St[d].thread_elements()[1] *= gamma_end;
            simdgroup_float8x8 K0, K1;
            {
                const float2 kv = *reinterpret_cast<const threadgroup float2 *>(&K_tg[sm][d * 8u + sn]);
                K0.thread_elements()[0] = kv.x;
                K0.thread_elements()[1] = kv.y;
            }
            {
                const float2 kv = *reinterpret_cast<const threadgroup float2 *>(&K_tg[8u + sm][d * 8u + sn]);
                K1.thread_elements()[0] = kv.x;
                K1.thread_elements()[1] = kv.y;
            }
            simdgroup_multiply_accumulate(St[d], D0, K0, St[d]);
            simdgroup_multiply_accumulate(St[d], D1, K1, St[d]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    MK_UNROLL
    for (uint d = 0u; d < 16u; ++d) {
        simdgroup_store(St[d], st_base + d * 8u, 128u);
    }
}

// Unaligned-safe BM=16 x BN=32 FP32 MMA BF16 linear prefill (p.n % 32 == 0, p.x/xs % 4 == 0).
// Grid: ((rows + 15) / 16) * ((p.m + 31) / 32) * 128, group 128. Buffers: 0=wb, 1=arena.
kernel void mk_bf16_prefill_mma_m16n32(device const uchar *wb [[buffer(0)]], device float *arena [[buffer(1)]],
                                       constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                       uint lid [[thread_position_in_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]]) {
    const uint tiles_m = (p.m + 31u) / 32u;
    const uint tr = tgid / tiles_m;
    const uint tm = tgid % tiles_m;
    const uint r_base = tr * 16u;
    const uint m_base = tm * 32u;
    if (r_base >= p.rows || m_base >= p.m) return;

    const bool round_in = (p.flags & MK_ROUND_BF16) != 0u;
    const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;

    alignas(16) threadgroup float Xs[16u * 36u];
    alignas(16) threadgroup float Ws[32u * 36u];
    simdgroup_float8x8 C0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint xr = lid >> 3;
    const uint xk4 = (lid & 7u) * 4u;
    const uint gr_x = r_base + xr;

    for (uint k0 = 0u; k0 < p.n; k0 += 32u) {
        float4 xv = (gr_x < p.rows)
            ? *reinterpret_cast<const device float4 *>(arena + p.x + ulong(p.row0 + gr_x) * p.xs + k0 + xk4)
            : float4(0.0f);
        if (round_in) xv = float4(mk_bf16(xv.x), mk_bf16(xv.y), mk_bf16(xv.z), mk_bf16(xv.w));
        *reinterpret_cast<threadgroup float4 *>(Xs + xr * 36u + xk4) = xv;

        for (uint pass = 0u; pass < 2u; ++pass) {
            const uint ci = xr + pass * 16u;
            const uint gm = m_base + ci;
            float4 wv = float4(0.0f);
            if (gm < p.m) {
                const ulong elem_off = ulong(gm) * p.n + k0 + xk4;
                const uint2 cw = mk_load_u2_any(wb, p.w + elem_off * 2ul);
                wv = float4(as_type<float>((cw.x & 0xffffu) << 16u), as_type<float>(cw.x & 0xffff0000u),
                            as_type<float>((cw.y & 0xffffu) << 16u), as_type<float>(cw.y & 0xffff0000u));
            }
            Ws[(xk4 + 0u) * 36u + ci] = wv.x;
            Ws[(xk4 + 1u) * 36u + ci] = wv.y;
            Ws[(xk4 + 2u) * 36u + ci] = wv.z;
            Ws[(xk4 + 3u) * 36u + ci] = wv.w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint sr = (simd >> 1) * 8u;
        const uint sm = (simd & 1u) * 16u;
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_float8x8 a0, b0, b1;
            simdgroup_load(a0, Xs + sr * 36u + ks, 36u);
            simdgroup_load(b0, Ws + ks * 36u + sm + 0u, 36u);
            simdgroup_load(b1, Ws + ks * 36u + sm + 8u, 36u);
            simdgroup_multiply_accumulate(C0, a0, b0, C0);
            simdgroup_multiply_accumulate(C1, a0, b1, C1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint sr = (simd >> 1) * 8u;
    const uint sm = (simd & 1u) * 16u;
    simdgroup_store(C0, Ws + sr * 36u + sm + 0u, 36u);
    simdgroup_store(C1, Ws + sr * 36u + sm + 8u, 36u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint orow = lid >> 3;
    const uint gr_o = r_base + orow;
    if (gr_o < p.rows) {
        const uint oc4 = (lid & 7u) * 4u;
        device float *out = arena + p.y + ulong(p.row0 + gr_o) * p.ys;
        for (uint j = 0u; j < 4u; ++j) {
            const uint gm = m_base + oc4 + j;
            if (gm < p.m) {
                const float v = Ws[orow * 36u + oc4 + j];
                out[gm] = round_out ? mk_bf16(v) : v;
            }
        }
    }
}

// ---- Phase 3 Decode & Verify Kernels (Fast R=1 Q4, Streaming R=2 MoE, Split-K MMA, Shared Gate+Add) ----

template <uint K = 0>
inline float mk_q4_fast_r1_dot(device const uchar *wb, ulong w_off, device const uchar *sb, ulong s_off,
                               device const uchar *bb, ulong b_off, device const float *x,
                               uint col, uint n_runtime, uint lane) {
    const uint n = K ? K : n_runtime;
    if (n >= 1024u && (n % 1024u) == 0u) {
        const ulong row_bytes = ulong(n >> 1u);
        const ulong row_groups = ulong(n >> 6u);
        const uint blocks = n >> 10u;
        float acc = 0.0f;
        for (uint k_blk = 0u; k_blk < blocks; ++k_blk) {
            const ulong gr = ulong(col) * row_groups + ulong(k_blk * 16u + (lane >> 1u));
            const ulong bo = ulong(col) * row_bytes + ulong(k_blk) * 512ul + ulong(lane) * 16ul;
            const uint4 cw = mk_load_u4_any(wb, w_off + bo);
            const float sc = mk_load_bf16_any(sb, s_off + gr * 2ul);
            const float bi = mk_load_bf16_any(bb, b_off + gr * 2ul);
            const device float4 *xp4 = reinterpret_cast<const device float4 *>(x + k_blk * 1024u + lane * 32u);
            float xsum = 0.0f;
            const float d = mk_q4_dot_cw4_stream(cw, xp4, false, xsum);
            acc += sc * d + xsum * bi;
        }
        return simd_sum(acc);
    }
    const uint row_words = n / 8u;
    const uint row_groups = n / 64u;
    float acc = 0.0f;
    for (uint seg = lane; seg < n / 16u; seg += 32u) {
        const device float4 *xp4 = reinterpret_cast<const device float4 *>(x + seg * 16u);
        const float4 x0 = xp4[0], x1 = xp4[1], x2 = xp4[2], x3 = xp4[3];
        const float xsum = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w) +
                           (x2.x + x2.y + x2.z + x2.w) + (x3.x + x3.y + x3.z + x3.w);
        const ulong wbase = ulong(col) * row_words + ulong(seg) * 2ul;
        const uint2 cw = mk_load_u2_any(wb, w_off + wbase * 4ul);
        const ulong gr = ulong(col) * row_groups + (seg / 4u);
        const float sc = mk_load_bf16_any(sb, s_off + gr * 2ul);
        const float bi = mk_load_bf16_any(bb, b_off + gr * 2ul);
        const float d = mk_q4_dot_cw(cw.x, x0, x1) + mk_q4_dot_cw(cw.y, x2, x3);
        acc += sc * d + xsum * bi;
    }
    return simd_sum(acc);
}

#define MK_Q4_FAST_R1(K) \
kernel void mk_linear_q4_fast_r1_k##K(device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]], \
                                       device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]], \
                                       constant MK &p [[buffer(8)]], uint gid [[thread_position_in_grid]], \
                                       uint lane [[thread_index_in_simdgroup]]) { \
    const uint col = gid / 32u; \
    if (col >= p.m) return; \
    const device float *x = arena + p.x + ulong(p.row0) * p.xs; \
    const float sum = mk_q4_fast_r1_dot<K>(wb, p.w, sb, p.s, bb, p.b, x, col, K, lane); \
    if (lane == 0u) arena[p.y + ulong(p.row0) * p.ys + col] = sum; \
}
MK_Q4_FAST_R1(256) MK_Q4_FAST_R1(512) MK_Q4_FAST_R1(2048) MK_Q4_FAST_R1(4096) MK_Q4_FAST_R1(8192)

// 4-SIMD single-dispatch split-K Q4 g64 decode for K==8192, small M (e.g. QKV/gate_proj).
// Grid: p.m * 128, group 128. Buffers: 0=w, 1=s, 2=b, 3=arena.
kernel void mk_linear_q4_fast_r1_k8192_sk4(device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
                                           device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
                                           constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                           uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float s_red[4];
    const uint col = tgid;
    if (col >= p.m) return;
    const device float *x = arena + p.x + ulong(p.row0) * p.xs;
    float acc = 0.0f;
    #pragma unroll
    for (uint k_sub = 0u; k_sub < 2u; ++k_sub) {
        const uint k_base = simd * 2048u + k_sub * 1024u;
        const ulong gr = ulong(col) * 128ul + ulong((k_base >> 6u) + (lane >> 1u));
        const ulong bo = ulong(col) * 4096ul + ulong(k_base >> 1u) + ulong(lane) * 16ul;
        const uint4 cw = mk_load_u4_any(wb, p.w + bo);
        const float sc = mk_load_bf16_any(sb, p.s + gr * 2ul);
        const float bi = mk_load_bf16_any(bb, p.b + gr * 2ul);
        const device float4 *xp4 = reinterpret_cast<const device float4 *>(x + k_base + lane * 32u);
        float xsum = 0.0f;
        const float d = mk_q4_dot_cw4_stream(cw, xp4, false, xsum);
        acc += sc * d + xsum * bi;
    }
    acc = simd_sum(acc);
    if (lane == 0u) s_red[simd] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u && lane == 0u) {
        const float sum = (s_red[0] + s_red[1]) + (s_red[2] + s_red[3]);
        arena[p.y + ulong(p.row0) * p.ys + col] = (p.flags & MK_ROUND_OUT) ? mk_bf16(sum) : sum;
    }
}

// 16-lane half-SIMD 2-row Q4 g64 decode for K==256, large M (zero idle lanes).
// Grid: ((p.m + 1) / 2) * 32, group 128. Buffers: 0=w, 1=s, 2=b, 3=arena.
kernel void mk_linear_q4_fast_r2_k256(device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
                                      device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
                                      constant MK &p [[buffer(8)]], uint gid [[thread_position_in_grid]],
                                      uint lane [[thread_index_in_simdgroup]]) {
    const uint simd_g = gid / 32u;
    const uint sub = lane >> 4u;
    const uint seg = lane & 15u;
    const uint col = simd_g * 2u + sub;
    const device float *x = arena + p.x + ulong(p.row0) * p.xs;
    const device float4 *xp4 = reinterpret_cast<const device float4 *>(x + seg * 16u);
    const float4 x0 = xp4[0], x1 = xp4[1], x2 = xp4[2], x3 = xp4[3];
    float acc = 0.0f;
    if (col < p.m) {
        const float xsum = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w) +
                           (x2.x + x2.y + x2.z + x2.w) + (x3.x + x3.y + x3.z + x3.w);
        const ulong wbase = ulong(col) * 32ul + ulong(seg) * 2ul;
        const uint2 cw = mk_load_u2_any(wb, p.w + wbase * 4ul);
        const ulong gr = ulong(col) * 4ul + (seg >> 2u);
        const float sc = mk_load_bf16_any(sb, p.s + gr * 2ul);
        const float bi = mk_load_bf16_any(bb, p.b + gr * 2ul);
        acc = sc * (mk_q4_dot_cw(cw.x, x0, x1) + mk_q4_dot_cw(cw.y, x2, x3)) + xsum * bi;
    }
    acc += simd_shuffle_xor(acc, 8u);
    acc += simd_shuffle_xor(acc, 4u);
    acc += simd_shuffle_xor(acc, 2u);
    acc += simd_shuffle_xor(acc, 1u);
    if (seg == 0u && col < p.m) {
        arena[p.y + ulong(p.row0) * p.ys + col] = (p.flags & MK_ROUND_OUT) ? mk_bf16(acc) : acc;
    }
}

// 4-row streaming Q4 g64 decode for K==2048, large M (e.g. lm_head): loads x once per 4 rows.
// Grid: ((p.m + 3) / 4) * 32, group 128. Buffers: 0=w, 1=s, 2=b, 3=arena.
kernel void mk_linear_q4_fast_r4_k2048(device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
                                       device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
                                       constant MK &p [[buffer(8)]], uint gid [[thread_position_in_grid]],
                                       uint lane [[thread_index_in_simdgroup]]) {
    const uint col0 = (gid / 32u) * 4u;
    if (col0 >= p.m) return;
    const device float *x = arena + p.x + ulong(p.row0) * p.xs;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint seg = lane; seg < 128u; seg += 32u) {
        const device float4 *xp4 = reinterpret_cast<const device float4 *>(x + seg * 16u);
        const float4 x0 = xp4[0], x1 = xp4[1], x2 = xp4[2], x3 = xp4[3];
        const float xsum = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w) +
                           (x2.x + x2.y + x2.z + x2.w) + (x3.x + x3.y + x3.z + x3.w);
        const uint grp_k = seg >> 2u;
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            const uint col = col0 + r;
            if (col < p.m) {
                const ulong wbase = ulong(col) * 256ul + ulong(seg) * 2ul;
                const uint2 cw = mk_load_u2_any(wb, p.w + wbase * 4ul);
                const ulong gr = ulong(col) * 32ul + grp_k;
                const float sc = mk_load_bf16_any(sb, p.s + gr * 2ul);
                const float bi = mk_load_bf16_any(bb, p.b + gr * 2ul);
                acc[r] += sc * (mk_q4_dot_cw(cw.x, x0, x1) + mk_q4_dot_cw(cw.y, x2, x3)) + xsum * bi;
            }
        }
    }
    const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;
    device float *out = arena + p.y + ulong(p.row0) * p.ys;
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        const float s = simd_sum(acc[r]);
        if (lane == 0u && col0 + r < p.m) out[col0 + r] = round_out ? mk_bf16(s) : s;
    }
}

// Fast 2-SIMD split-K dense BF16 decode for rows == 1 (p.n % 32 == 0, p.x % 4 == 0, p.xs % 4 == 0).
// Grid: p.m * 64, group 64. Buffers: 0=w, 1=arena.
kernel void mk_bf16_decode_r1_sk2(device const uchar *w [[buffer(0)]], device float *arena [[buffer(1)]],
                                  constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                  uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float s_red[2];
    const uint col = tgid;
    if (col >= p.m) return;
    const bool round_in = (p.flags & MK_ROUND_BF16) != 0u;
    const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;
    const ulong row_off = p.w + ulong(col) * p.n * 2ul;
    const uint n8 = p.n >> 3u;
    const uint mid8 = n8 >> 1u;
    const uint j8_0 = (simd == 0u) ? 0u : mid8;
    const uint j8_1 = (simd == 0u) ? mid8 : n8;
    const device float4 *xp4 = reinterpret_cast<const device float4 *>(arena + p.x + ulong(p.row0) * p.xs);

    float acc = 0.0f;
    for (uint j8 = j8_0 + lane; j8 < j8_1; j8 += 32u) {
        const uint4 cw = mk_load_u4_any(w, row_off + ulong(j8) * 16ul);
        const uint k4 = j8 << 1u;
        const float4 w0 = float4(as_type<float>((cw.x & 0xffffu) << 16u), as_type<float>(cw.x & 0xffff0000u),
                                 as_type<float>((cw.y & 0xffffu) << 16u), as_type<float>(cw.y & 0xffff0000u));
        const float4 w1 = float4(as_type<float>((cw.z & 0xffffu) << 16u), as_type<float>(cw.z & 0xffff0000u),
                                 as_type<float>((cw.w & 0xffffu) << 16u), as_type<float>(cw.w & 0xffff0000u));
        float4 x0 = xp4[k4];
        float4 x1 = xp4[k4 + 1u];
        if (round_in) {
            x0 = float4(mk_bf16(x0.x), mk_bf16(x0.y), mk_bf16(x0.z), mk_bf16(x0.w));
            x1 = float4(mk_bf16(x1.x), mk_bf16(x1.y), mk_bf16(x1.z), mk_bf16(x1.w));
        }
        acc += dot(w0, x0) + dot(w1, x1);
    }
    acc = simd_sum(acc);
    if (lane == 0u) s_red[simd] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u && lane == 0u) {
        const float sum = s_red[0] + s_red[1];
        arena[p.y + ulong(p.row0) * p.ys + col] = round_out ? mk_bf16(sum) : sum;
    }
}

// Fast 1-SIMD/col vectorized BF16 verify kernel (rows = 1..8, p.n % 32 == 0, p.x % 4 == 0, p.xs % 4 == 0).
// Grid: p.m * 32, group min(p.m * 32, 128). Buffers: 0=w, 1=arena.
kernel void mk_bf16_verify_r1(device const uchar *w [[buffer(0)]], device float *arena [[buffer(1)]],
                              constant MK &p [[buffer(8)]], uint gid [[thread_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]]) {
    const uint col = gid / 32u;
    if (col >= p.m) return;
    const uint rows = min(p.rows, 8u);
    const bool round_in = (p.flags & MK_ROUND_BF16) != 0u;
    const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;
    const ulong row_off = p.w + ulong(col) * p.n * 2ul;
    const uint n4 = p.n / 4u;

    float acc[8];
    for (uint t = 0u; t < 8u; ++t) acc[t] = 0.0f;

    if ((row_off & 7ul) == 0ul) {
        const device ushort4 *wp = reinterpret_cast<const device ushort4 *>(w + row_off);
        for (uint j4 = lane; j4 < n4; j4 += 32u) {
            const ushort4 h = wp[j4];
            const float4 wv = float4(as_type<float>(uint(h.x) << 16), as_type<float>(uint(h.y) << 16),
                                     as_type<float>(uint(h.z) << 16), as_type<float>(uint(h.w) << 16));
            for (uint t = 0u; t < rows; ++t) {
                float4 xv = *reinterpret_cast<const device float4 *>(arena + p.x + ulong(p.row0 + t) * p.xs + j4 * 4u);
                if (round_in) xv = float4(mk_bf16(xv.x), mk_bf16(xv.y), mk_bf16(xv.z), mk_bf16(xv.w));
                acc[t] += dot(wv, xv);
            }
        }
    } else {
        for (uint j4 = lane; j4 < n4; j4 += 32u) {
            const uint c0 = mk_word(w, row_off, ulong(j4) * 2ul);
            const uint c1 = mk_word(w, row_off, ulong(j4) * 2ul + 1ul);
            const float4 wv = float4(as_type<float>((c0 & 0xffffu) << 16), as_type<float>(c0 & 0xffff0000u),
                                     as_type<float>((c1 & 0xffffu) << 16), as_type<float>(c1 & 0xffff0000u));
            for (uint t = 0u; t < rows; ++t) {
                float4 xv = *reinterpret_cast<const device float4 *>(arena + p.x + ulong(p.row0 + t) * p.xs + j4 * 4u);
                if (round_in) xv = float4(mk_bf16(xv.x), mk_bf16(xv.y), mk_bf16(xv.z), mk_bf16(xv.w));
                acc[t] += dot(wv, xv);
            }
        }
    }
    for (uint t = 0u; t < rows; ++t) {
        const float s = simd_sum(acc[t]);
        if (lane == 0u) arena[p.y + ulong(p.row0 + t) * p.ys + col] = round_out ? mk_bf16(s) : s;
    }
}

// Fast 4-SIMD split-K vectorized BF16 verify kernel (rows = 2..8, p.m <= 512, p.n >= 512).
// Grid: p.m * 128, group 128. Buffers: 0=w, 1=arena.
kernel void mk_bf16_verify_r1_sk4(device const uchar *w [[buffer(0)]], device float *arena [[buffer(1)]],
                                  constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                  uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float s_red[4][8];
    const uint col = tgid;
    if (col >= p.m) return;
    const uint rows = min(p.rows, 8u);
    const bool round_in = (p.flags & MK_ROUND_BF16) != 0u;
    const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;
    const ulong row_off = p.w + ulong(col) * p.n * 2ul;
    const uint n4 = p.n / 4u;
    const uint j4_0 = (simd * n4) / 4u;
    const uint j4_1 = ((simd + 1u) * n4) / 4u;

    const device float *base_x = arena + p.x;
    const device float4 *x0p = reinterpret_cast<const device float4 *>(base_x + ulong(p.row0) * p.xs);
    const device float4 *x1p = reinterpret_cast<const device float4 *>(base_x + ulong(p.row0 + min(1u, rows - 1u)) * p.xs);
    const device float4 *x2p = reinterpret_cast<const device float4 *>(base_x + ulong(p.row0 + min(2u, rows - 1u)) * p.xs);
    const device float4 *x3p = reinterpret_cast<const device float4 *>(base_x + ulong(p.row0 + min(3u, rows - 1u)) * p.xs);
    const device float4 *x4p = reinterpret_cast<const device float4 *>(base_x + ulong(p.row0 + min(4u, rows - 1u)) * p.xs);
    const device float4 *x5p = reinterpret_cast<const device float4 *>(base_x + ulong(p.row0 + min(5u, rows - 1u)) * p.xs);
    const device float4 *x6p = reinterpret_cast<const device float4 *>(base_x + ulong(p.row0 + min(6u, rows - 1u)) * p.xs);
    const device float4 *x7p = reinterpret_cast<const device float4 *>(base_x + ulong(p.row0 + min(7u, rows - 1u)) * p.xs);

    auto load_x4 = [&](const device float4 *xp, uint idx) -> float4 {
        float4 v = xp[idx];
        return round_in ? float4(mk_bf16(v.x), mk_bf16(v.y), mk_bf16(v.z), mk_bf16(v.w)) : v;
    };

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    if ((p.n & 63u) == 0u) {
        const uint j8_0 = j4_0 >> 1u;
        const uint j8_1 = j4_1 >> 1u;
        for (uint j8 = j8_0 + lane; j8 < j8_1; j8 += 32u) {
            const uint k0 = j8 << 1u;
            const uint4 cw = mk_load_u4_any(w, row_off + ulong(j8) * 16ul);
            const float4 w0 = float4(as_type<float>((cw.x & 0xffffu) << 16u), as_type<float>(cw.x & 0xffff0000u),
                                     as_type<float>((cw.y & 0xffffu) << 16u), as_type<float>(cw.y & 0xffff0000u));
            const float4 w1 = float4(as_type<float>((cw.z & 0xffffu) << 16u), as_type<float>(cw.z & 0xffff0000u),
                                     as_type<float>((cw.w & 0xffffu) << 16u), as_type<float>(cw.w & 0xffff0000u));
            a0 += dot(w0, load_x4(x0p, k0)) + dot(w1, load_x4(x0p, k0 + 1u));
            a1 += dot(w0, load_x4(x1p, k0)) + dot(w1, load_x4(x1p, k0 + 1u));
            if (rows > 2u) a2 += dot(w0, load_x4(x2p, k0)) + dot(w1, load_x4(x2p, k0 + 1u));
            if (rows > 3u) a3 += dot(w0, load_x4(x3p, k0)) + dot(w1, load_x4(x3p, k0 + 1u));
            if (rows > 4u) {
                a4 += dot(w0, load_x4(x4p, k0)) + dot(w1, load_x4(x4p, k0 + 1u));
                if (rows > 5u) a5 += dot(w0, load_x4(x5p, k0)) + dot(w1, load_x4(x5p, k0 + 1u));
                if (rows > 6u) a6 += dot(w0, load_x4(x6p, k0)) + dot(w1, load_x4(x6p, k0 + 1u));
                if (rows > 7u) a7 += dot(w0, load_x4(x7p, k0)) + dot(w1, load_x4(x7p, k0 + 1u));
            }
        }
    } else {
        for (uint j4 = j4_0 + lane; j4 < j4_1; j4 += 32u) {
            const uint2 cw = mk_load_u2_any(w, row_off + ulong(j4) * 8ul);
            const float4 wv = float4(as_type<float>((cw.x & 0xffffu) << 16u), as_type<float>(cw.x & 0xffff0000u),
                                     as_type<float>((cw.y & 0xffffu) << 16u), as_type<float>(cw.y & 0xffff0000u));
            a0 += dot(wv, load_x4(x0p, j4));
            a1 += dot(wv, load_x4(x1p, j4));
            if (rows > 2u) a2 += dot(wv, load_x4(x2p, j4));
            if (rows > 3u) a3 += dot(wv, load_x4(x3p, j4));
            if (rows > 4u) {
                a4 += dot(wv, load_x4(x4p, j4));
                if (rows > 5u) a5 += dot(wv, load_x4(x5p, j4));
                if (rows > 6u) a6 += dot(wv, load_x4(x6p, j4));
                if (rows > 7u) a7 += dot(wv, load_x4(x7p, j4));
            }
        }
    }
    s_red[simd][0] = simd_sum(a0);
    s_red[simd][1] = simd_sum(a1);
    if (rows > 2u) s_red[simd][2] = simd_sum(a2);
    if (rows > 3u) s_red[simd][3] = simd_sum(a3);
    if (rows > 4u) {
        s_red[simd][4] = simd_sum(a4);
        if (rows > 5u) s_red[simd][5] = simd_sum(a5);
        if (rows > 6u) s_red[simd][6] = simd_sum(a6);
        if (rows > 7u) s_red[simd][7] = simd_sum(a7);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u && lane < rows) {
        const float sum = (s_red[0][lane] + s_red[1][lane]) + (s_red[2][lane] + s_red[3][lane]);
        arena[p.y + ulong(p.row0 + lane) * p.ys + col] = round_out ? mk_bf16(sum) : sum;
    }
}

kernel void mk_multi_q4_fast_r1_2048(device const uchar *wb [[buffer(0)]], device float *arena [[buffer(1)]],
                                     constant MKX &mx [[buffer(8)]], uint gid [[thread_position_in_grid]],
                                     uint lane [[thread_index_in_simdgroup]]) {
    uint local = gid / 32u;
    uint which = 0u;
    for (; which < mx.count; ++which) {
        if (local < mx.mat[which].m) break;
        local -= mx.mat[which].m;
    }
    if (which >= mx.count) return;
    constant MK &p = mx.p;
    constant MKMat &mat = mx.mat[which];
    const device float *x = arena + p.x + ulong(p.row0) * p.xs;
    const float sum = mk_q4_fast_r1_dot<2048u>(wb, mat.w, wb, mat.s, wb, mat.b, x, local, 2048u, lane);
    if (lane == 0u) arena[mat.y + ulong(p.row0) * mat.ys + local] = sum;
}

kernel void mk_glu_q4_fast_r1_2048(device const uchar *wb [[buffer(0)]], device float *arena [[buffer(1)]],
                                   constant MKX &mx [[buffer(8)]], uint gid [[thread_position_in_grid]],
                                   uint lane [[thread_index_in_simdgroup]]) {
    const uint col = gid / 32u;
    constant MKMat &m0 = mx.mat[0];
    constant MKMat &m1 = mx.mat[1];
    if (col >= m0.m) return;
    constant MK &p = mx.p;
    const device float *x = arena + p.x + ulong(p.row0) * p.xs;

    float a0 = 0.0f, a1 = 0.0f;
    #pragma unroll
    for (uint k_blk = 0u; k_blk < 2u; ++k_blk) {
        const ulong gr = ulong(col) * 32ul + ulong(k_blk * 16u + (lane >> 1u));
        const ulong bo = ulong(col) * 1024ul + ulong(k_blk) * 512ul + ulong(lane) * 16ul;
        const uint4 cg = mk_load_u4_any(wb, m0.w + bo);
        const uint4 cu = mk_load_u4_any(wb, m1.w + bo);
        const float sc0 = mk_load_bf16_any(wb, m0.s + gr * 2ul);
        const float bi0 = mk_load_bf16_any(wb, m0.b + gr * 2ul);
        const float sc1 = mk_load_bf16_any(wb, m1.s + gr * 2ul);
        const float bi1 = mk_load_bf16_any(wb, m1.b + gr * 2ul);
        float gd = 0.0f, ud = 0.0f, xsum = 0.0f;
        mk_q4_dual_dot_cw4_stream(cg, cu, reinterpret_cast<const device float4 *>(x + k_blk * 1024u + lane * 32u), false, gd, ud, xsum);
        a0 += sc0 * gd + xsum * bi0;
        a1 += sc1 * ud + xsum * bi1;
    }
    const float va = mk_act(simd_sum(a0), mx.act_a);
    const float vb = mk_act(simd_sum(a1), mx.act_b);
    if (lane == 0u) arena[p.y + ulong(p.row0) * p.ys + col] = (mx.kind == 0u) ? (va + vb) : (va * vb);
}

// Streaming R=2 MoE gate+up+SwiGLU for T=1, n==2048, group==64, bf16 s/b (low-register coalesced uint4 loads).
// Grid: rows * top_k * ((m + 1) / 2) * 32, group min(..., 128). Buffers: 0..5=weights/s/b, 6=arena.
kernel void mk_mlx_moe_gate_up_q4_fast_r2(device const uchar *gw [[buffer(0)]], device const uchar *gs [[buffer(1)]],
                                          device const uchar *gb [[buffer(2)]], device const uchar *uw [[buffer(3)]],
                                          device const uchar *us [[buffer(4)]], device const uchar *ub [[buffer(5)]],
                                          device float *arena [[buffer(6)]], constant MKX &mx [[buffer(8)]],
                                          uint gid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    constant MK &p = mx.p;
    const uint simd = gid / 32u;
    const uint r_tiles = (p.m + 1u) / 2u;
    const uint pair_idx = simd / r_tiles;
    const uint first = (simd % r_tiles) * 2u;
    if (pair_idx >= p.rows * p.heads) return;
    const uint r = pair_idx / p.heads;
    const uint slot = pair_idx % p.heads;
    const uint row = p.row0 + r;
    const uint eid = as_type<uint>(arena[p.z + ulong(row) * p.zs + slot]);
    if (eid >= p.dim) return;

    const ulong e_w_bytes = ulong(p.m) * 1024ul;
    const ulong e_sb_bytes = ulong(p.m) * 64ul;
    const ulong gw_off = mx.mat[0].w + ulong(eid) * e_w_bytes;
    const ulong gs_off = mx.mat[0].s + ulong(eid) * e_sb_bytes;
    const ulong gb_off = mx.mat[0].b + ulong(eid) * e_sb_bytes;
    const ulong uw_off = mx.mat[1].w + ulong(eid) * e_w_bytes;
    const ulong us_off = mx.mat[1].s + ulong(eid) * e_sb_bytes;
    const ulong ub_off = mx.mat[1].b + ulong(eid) * e_sb_bytes;
    const device float *x = arena + p.x + ulong(row) * p.xs;
    device float *out = arena + p.y + ulong(row) * p.ys + ulong(slot) * p.m;

    for (uint rr = 0u; rr < 2u; ++rr) {
        const uint orow = first + rr;
        if (orow >= p.m) break;
        float g_acc = 0.0f, u_acc = 0.0f;
        for (uint k_blk = 0u; k_blk < 2u; ++k_blk) {
            const device float4 *xp4 = reinterpret_cast<const device float4 *>(x + k_blk * 1024u + lane * 32u);
            const ulong gr = ulong(orow) * 32ul + ulong(k_blk * 16u + (lane >> 1u));
            const ulong bo = ulong(orow) * 1024ul + ulong(k_blk) * 512ul + ulong(lane) * 16ul;
            const float gsc = mk_load_bf16_any(gs, gs_off + gr * 2ul);
            const float gbi = mk_load_bf16_any(gb, gb_off + gr * 2ul);
            const float usc = mk_load_bf16_any(us, us_off + gr * 2ul);
            const float ubi = mk_load_bf16_any(ub, ub_off + gr * 2ul);
            const uint4 cg = mk_load_u4_any(gw, gw_off + bo);
            const uint4 cu = mk_load_u4_any(uw, uw_off + bo);
            float gd = 0.0f, ud = 0.0f, xsum = 0.0f;
            mk_q4_dual_dot_cw4_stream(cg, cu, xp4, false, gd, ud, xsum);
            g_acc += gsc * gd + xsum * gbi;
            u_acc += usc * ud + xsum * ubi;
        }
        const float gv = simd_sum(g_acc);
        const float uv = simd_sum(u_acc);
        if (lane == 0u) out[orow] = (gv * mk_sigmoid(gv)) * uv;
    }
}

// Split-K 1-SIMD BM=8, BN=16, BK=32 FP32 MMA for Q4 g64 verify (rows=2..8).
// Grid: splits * ((m + 15) / 16) * 32, group 32. Buffers: 0=w, 1=s, 2=b, 3=arena, 4=splitk_sbuf.
kernel void mk_mlx_q4_g64_s1_m8n16_splitk(device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
                                          device const uchar *bb [[buffer(2)]], device const float *arena [[buffer(3)]],
                                          device float *sbuf [[buffer(4)]], constant MK &p [[buffer(8)]],
                                          uint tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint splits = p.taps;
    const uint n_tiles = (p.m + 15u) / 16u;
    const uint sp_id = tgid / n_tiles;
    const uint y_col = (tgid % n_tiles) * 16u;
    if (sp_id >= splits || y_col >= p.m) return;

    const uint rows = min(p.rows, 8u);
    const uint row_words = p.n / 8u;
    const uint row_groups = p.n / 64u;
    const bool round_in = (p.flags & MK_ROUND_BF16) != 0u;
    const bool aligned_w = (p.w & 3ul) == 0ul;
    const bool fast_s = (p.sdtype == 2u) && ((p.s & 1ul) == 0ul);
    const bool fast_b = (p.bdtype == 2u) && ((p.b & 1ul) == 0ul);
    const device uint *wp = reinterpret_cast<const device uint *>(wb + p.w);
    const device ushort *sp = reinterpret_cast<const device ushort *>(sb + p.s);
    const device ushort *bp_s = reinterpret_cast<const device ushort *>(bb + p.b);

    const uint qid = lane / 4u;
    const uint sm = (qid & 4u) + (lane / 2u) % 4u;
    const uint sn = (qid & 2u) * 2u + (lane % 2u) * 2u;
    const device float *xa = arena + p.x + ulong(p.row0 + min(sm, rows - 1u)) * p.xs + sn;
    const uint row_l = lane / 2u;
    const uint half_k = lane & 1u;
    const uint col_l = y_col + row_l;

    const uint k_blocks = p.n / 32u;
    const uint kb0 = (sp_id * k_blocks) / splits;
    const uint kb1 = ((sp_id + 1u) * k_blocks) / splits;

    constexpr uint LDW = 36u;
    alignas(16) threadgroup float Ws[16u * 36u];
    simdgroup_float8x8 C0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint kb = kb0; kb < kb1; ++kb) {
        const uint k0 = kb * 32u;
        threadgroup float4 *wd = reinterpret_cast<threadgroup float4 *>(Ws + row_l * LDW + half_k * 16u);
        if (col_l < p.m) {
            float4 w0, w1, w2, w3;
            mk_q4_g64_unpack16(wb, p.w, wp, aligned_w, sb, p.s, sp, p.sdtype, fast_s,
                               bb, p.b, bp_s, p.bdtype, fast_b, col_l, row_words, row_groups, (k0 / 16u) + half_k,
                               w0, w1, w2, w3);
            wd[0] = w0; wd[1] = w1; wd[2] = w2; wd[3] = w3;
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
        device float *out = sbuf + (ulong(sp_id) * rows + sm) * p.m;
        const uint o0 = y_col + sn;
        const uint o1 = y_col + 8u + sn;
        for (uint e = 0u; e < 2u; ++e) {
            if (o0 + e < p.m) out[o0 + e] = C0.thread_elements()[e];
            if (o1 + e < p.m) out[o1 + e] = C1.thread_elements()[e];
        }
    }
}

// Deterministic split-K reduction for mk_mlx_q4_g64_s1_m8n16_splitk: grid = rows * m, group min(..., 256).
// Buffers: 0=sbuf, 1=arena.
kernel void mk_q4_splitk_reduce(device const float *sbuf [[buffer(0)]], device float *arena [[buffer(1)]],
                                constant MK &p [[buffer(8)]], uint gid [[thread_position_in_grid]]) {
    const uint rows = min(p.rows, 8u);
    if (gid >= rows * p.m) return;
    const uint r = gid / p.m;
    const uint col = gid % p.m;
    const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;
    float acc = 0.0f;
    for (uint sp = 0u; sp < p.taps; ++sp) {
        acc += sbuf[(ulong(sp) * rows + r) * p.m + col];
    }
    arena[p.y + ulong(p.row0 + r) * p.ys + col] = round_out ? mk_bf16(acc) : acc;
}

// Fused shared expert scalar sigmoid gate + residual add: out = other + sh_out * sigmoid(sh_scalar).
// Grid: rows * (width / 4), group min(..., 256). p.n = width / 4. Buffers: 0=arena.
kernel void mk_qwen4_shared_gate_add(device float *arena [[buffer(0)]], constant MK &p [[buffer(8)]],
                                     uint gid [[thread_position_in_grid]]) {
    if (gid >= p.rows * p.n) return;
    const uint r = gid / p.n;
    const uint c4 = gid % p.n;
    const uint row = p.row0 + r;
    const float4 ov = reinterpret_cast<const device float4 *>(arena + p.x + ulong(row) * p.xs)[c4];
    const float4 sv = reinterpret_cast<const device float4 *>(arena + p.y + ulong(row) * p.ys)[c4];
    const float g = mk_sigmoid(arena[p.z + ulong(row) * p.zs]);
    reinterpret_cast<device float4 *>(arena + p.every + ulong(row) * p.pad_k)[c4] = ov + sv * g;
}

// ---- Wave A: Double-Buffered BM=32/64 BN=16 FP32 MMA Prefill MoE & Q4 Linears ----

// Histogram-buckets prefill routing pairs `(r, slot)` by expert ID into <=TILE_BM-row MMA tiles.
// Grid: 256, group 256. Buffers: 0=arena, 1=group_buf. p.pad_k = max_tiles, p.heads = top_k, p.dim = experts (<=512).
template <uint TILE_BM>
kernel void mk_mlx_moe_group_prefill_t(device const float *arena [[buffer(0)]], device uint *group_buf [[buffer(1)]],
                                       constant MK &p [[buffer(8)]], uint lid [[thread_position_in_threadgroup]]) {
    if (p.dim > 512u) return;
    threadgroup atomic_uint counts[512];
    threadgroup atomic_uint cursors[512];
    threadgroup uint offsets[512];
    threadgroup uint tile_offsets[512];

    for (uint e = lid; e < p.dim; e += 256u) {
        atomic_store_explicit(&counts[e], 0u, memory_order_relaxed);
        atomic_store_explicit(&cursors[e], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint n_pairs = p.rows * p.heads;
    for (uint i = lid; i < n_pairs; i += 256u) {
        const uint r = i / p.heads;
        const uint slot = i % p.heads;
        const uint eid = as_type<uint>(arena[p.x + ulong(p.row0 + r) * p.xs + slot]);
        if (eid < p.dim) atomic_fetch_add_explicit(&counts[eid], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lid == 0u) {
        uint off = 0u;
        uint toff = 0u;
        for (uint e = 0u; e < p.dim; ++e) {
            const uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
            offsets[e] = off;
            tile_offsets[e] = toff;
            off += c;
            toff += (c + TILE_BM - 1u) / TILE_BM;
        }
        group_buf[0] = toff;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint max_tiles = p.pad_k;
    for (uint i = lid; i < n_pairs; i += 256u) {
        const uint r = i / p.heads;
        const uint slot = i % p.heads;
        const uint eid = as_type<uint>(arena[p.x + ulong(p.row0 + r) * p.xs + slot]);
        if (eid < p.dim) {
            const uint pos = offsets[eid] + atomic_fetch_add_explicit(&cursors[eid], 1u, memory_order_relaxed);
            group_buf[1u + 3u * max_tiles + pos] = (r << 8u) | slot;
        }
    }

    for (uint e = lid; e < p.dim; e += 256u) {
        const uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
        const uint nt = (c + TILE_BM - 1u) / TILE_BM;
        const uint off0 = offsets[e];
        const uint t0 = tile_offsets[e];
        for (uint k = 0u; k < nt; ++k) {
            const uint ti = t0 + k;
            group_buf[1u + ti] = e;
            group_buf[1u + max_tiles + ti] = off0 + k * TILE_BM;
            group_buf[1u + 2u * max_tiles + ti] = min(TILE_BM, c - k * TILE_BM);
        }
    }
}

template [[host_name("mk_mlx_moe_group_prefill32")]] kernel void mk_mlx_moe_group_prefill_t<32u>(
    device const float *, device uint *, constant MK &, uint);
template [[host_name("mk_mlx_moe_group_prefill64")]] kernel void mk_mlx_moe_group_prefill_t<64u>(
    device const float *, device uint *, constant MK &, uint);

// Double-buffered BM=32, BN=16, BK=32 (2 matrices), 2-SIMD FP32 MMA prefill MoE gate+up+SwiGLU.
// Grid: dispatch_tiles * ((m + 15) / 16) * 64, group 64. Buffers: 0..5=weights/s/b, 6=arena, 7=group_buf.
kernel void mk_mlx_moe_gate_up_q4_prefill_mlx2(device const uchar *gw [[buffer(0)]], device const uchar *gs [[buffer(1)]],
                                                device const uchar *gb [[buffer(2)]], device const uchar *uw [[buffer(3)]],
                                                device const uchar *us [[buffer(4)]], device const uchar *ub [[buffer(5)]],
                                                device float *arena [[buffer(6)]], device const uint *group_buf [[buffer(7)]],
                                                constant MKX &mx [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                                uint lid [[thread_position_in_threadgroup]],
                                                uint simd [[simdgroup_index_in_threadgroup]],
                                                uint lane [[thread_index_in_simdgroup]]) {
    constant MK &p = mx.p;
    const uint n_tiles = (p.m + 15u) / 16u;
    const uint tile_id = tgid / n_tiles;
    const uint y_col = (tgid % n_tiles) * 16u;
    if (tile_id >= group_buf[0] || y_col >= p.m) return;

    const uint max_tiles = p.pad_k;
    const uint eid = group_buf[1u + tile_id];
    const uint t_start = group_buf[1u + max_tiles + tile_id];
    const uint t_cnt = group_buf[1u + 2u * max_tiles + tile_id];
    if (t_cnt == 0u) return;

    const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;
    const uint row_groups = p.n / 64u;
    const ulong e_w_bytes = ulong(p.m) * (p.n / 2u);
    const ulong e_sb_bytes = ulong(p.m) * row_groups * 2ul;

    const uint qid = lane / 4u;
    const uint sm = (qid & 4u) + (lane / 2u) % 4u;
    const uint sn = (qid & 2u) * 2u + (lane % 2u) * 2u;

    device const float *xa[2];
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i) {
        const uint rl = min(8u * simd + 16u * i + sm, t_cnt - 1u);
        const uint r_i = group_buf[1u + 3u * max_tiles + t_start + rl] >> 8u;
        xa[i] = arena + p.x + ulong(p.row0 + r_i) * p.xs + sn;
    }

    const uint row_w = lid >> 2u;
    const uint col_w = (lid & 3u) * 8u;
    const uint o_safe = min(y_col + row_w, p.m - 1u);
    const ulong w_byte0 = ulong(o_safe) * (p.n / 2u) + (col_w / 2u);
    const ulong sb_byte0 = ulong(o_safe) * row_groups * 2ul;

    const ulong gw_off = mx.mat[0].w + ulong(eid) * e_w_bytes + w_byte0;
    const ulong uw_off = mx.mat[1].w + ulong(eid) * e_w_bytes + w_byte0;
    const ulong gs_off = mx.mat[0].s + ulong(eid) * e_sb_bytes + sb_byte0;
    const ulong gb_off = mx.mat[0].b + ulong(eid) * e_sb_bytes + sb_byte0;
    const ulong us_off = mx.mat[1].s + ulong(eid) * e_sb_bytes + sb_byte0;
    const ulong ub_off = mx.mat[1].b + ulong(eid) * e_sb_bytes + sb_byte0;

    constexpr uint BK = 32u;
    constexpr uint LDW = 36u;
    constexpr uint WTILE = 16u * LDW;
    alignas(16) threadgroup float Ws[2u * 2u * WTILE];

    simdgroup_float8x8 C[2][2][2];
    #pragma unroll
    for (uint m = 0u; m < 2u; ++m)
        for (uint i = 0u; i < 2u; ++i)
            for (uint j = 0u; j < 2u; ++j)
                C[m][i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint cg = 0u, cu = 0u;
    float sg = 0.0f, bg = 0.0f, su = 0.0f, bu = 0.0f;
    auto fetch = [&](uint k0) {
        const ulong wb_k = ulong(k0 / 2u);
        const ulong sbb = ulong(k0 / 64u) * 2ul;
        cg = mk_load_u32_any(gw, gw_off + wb_k);
        cu = mk_load_u32_any(uw, uw_off + wb_k);
        sg = mk_load_bf16_any(gs, gs_off + sbb);
        bg = mk_load_bf16_any(gb, gb_off + sbb);
        su = mk_load_bf16_any(us, us_off + sbb);
        bu = mk_load_bf16_any(ub, ub_off + sbb);
    };
    auto store = [&](threadgroup float *wt) {
        float gv[8], uv[8];
        const float sg_hi = sg * 0.0625f;
        const float su_hi = su * 0.0625f;
        #pragma unroll
        for (uint q = 0u; q < 4u; ++q) {
            const uint sh = q << 3u;
            const uint g_byte = cg >> sh;
            gv[2u * q] = sg * float(g_byte & 0x0fu) + bg;
            gv[2u * q + 1u] = sg_hi * float(g_byte & 0xf0u) + bg;
            const uint u_byte = cu >> sh;
            uv[2u * q] = su * float(u_byte & 0x0fu) + bu;
            uv[2u * q + 1u] = su_hi * float(u_byte & 0xf0u) + bu;
        }
        threadgroup float4 *dg = reinterpret_cast<threadgroup float4 *>(wt + row_w * LDW + col_w);
        threadgroup float4 *du = reinterpret_cast<threadgroup float4 *>(wt + WTILE + row_w * LDW + col_w);
        dg[0] = float4(gv[0], gv[1], gv[2], gv[3]);
        dg[1] = float4(gv[4], gv[5], gv[6], gv[7]);
        du[0] = float4(uv[0], uv[1], uv[2], uv[3]);
        du[1] = float4(uv[4], uv[5], uv[6], uv[7]);
    };

    fetch(0u);
    store(Ws);
    if (BK < p.n) fetch(BK);
    uint buf = 0u;

    for (uint k0 = 0u; k0 < p.n; k0 += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const float *wt = Ws + buf * 2u * WTILE;
        #pragma unroll
        for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_float8x8 A[2], B[2][2];
            #pragma unroll
            for (uint i = 0u; i < 2u; ++i) {
                const float2 av = *reinterpret_cast<const device float2 *>(xa[i] + k0 + kk);
                A[i].thread_elements()[0] = av.x;
                A[i].thread_elements()[1] = av.y;
            }
            #pragma unroll
            for (uint m = 0u; m < 2u; ++m) {
                #pragma unroll
                for (uint j = 0u; j < 2u; ++j) {
                    threadgroup const float *fp = wt + m * WTILE + (8u * j + sn) * LDW + kk + sm;
                    B[m][j].thread_elements()[0] = fp[0];
                    B[m][j].thread_elements()[1] = fp[LDW];
                }
            }
            #pragma unroll
            for (uint m = 0u; m < 2u; ++m) {
                #pragma unroll
                for (uint i = 0u; i < 2u; ++i) {
                    #pragma unroll
                    for (uint j = 0u; j < 2u; ++j) {
                        simdgroup_multiply_accumulate(C[m][i][j], A[i], B[m][j], C[m][i][j]);
                    }
                }
            }
        }
        if (k0 + BK < p.n) {
            store(Ws + (1u - buf) * 2u * WTILE);
            if (k0 + 2u * BK < p.n) fetch(k0 + 2u * BK);
        }
        buf = 1u - buf;
    }

    #pragma unroll
    for (uint i = 0u; i < 2u; ++i) {
        const uint rl = 8u * simd + 16u * i + sm;
        if (rl < t_cnt) {
            const uint pair = group_buf[1u + 3u * max_tiles + t_start + rl];
            const uint r_i = pair >> 8u;
            const uint slot_i = pair & 0xffu;
            device float *out = arena + p.y + ulong(p.row0 + r_i) * p.ys + ulong(slot_i) * p.m;
            #pragma unroll
            for (uint j = 0u; j < 2u; ++j) {
                const uint o = y_col + 8u * j + sn;
                #pragma unroll
                for (uint e = 0u; e < 2u; ++e) {
                    if (o + e < p.m) {
                        const float gv = C[0][i][j].thread_elements()[e];
                        const float uv = C[1][i][j].thread_elements()[e];
                        const float res = (gv * mk_sigmoid(gv)) * uv;
                        out[o + e] = round_out ? mk_bf16(res) : res;
                    }
                }
            }
        }
    }
}

// Double-buffered BM=32, BN=16, BK=64, 2-SIMD FP32 MMA prefill MoE down -> weighted slot output in moe_down_tmp.
// Grid: dispatch_tiles * ((m + 15) / 16) * 64, group 64. Buffers: 0=dw, 1=ds, 2=db, 3=arena, 4=group_buf, 5=moe_down_tmp.
kernel void mk_mlx_moe_down_q4_prefill_mlx2(device const uchar *dw [[buffer(0)]], device const uchar *ds [[buffer(1)]],
                                            device const uchar *db [[buffer(2)]], device const float *arena [[buffer(3)]],
                                            device const uint *group_buf [[buffer(4)]], device float *moe_down_tmp [[buffer(5)]],
                                            constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                            uint lid [[thread_position_in_threadgroup]],
                                            uint simd [[simdgroup_index_in_threadgroup]],
                                            uint lane [[thread_index_in_simdgroup]]) {
    const uint n_tiles = (p.m + 15u) / 16u;
    const uint tile_id = tgid / n_tiles;
    const uint y_col = (tgid % n_tiles) * 16u;
    if (tile_id >= group_buf[0] || y_col >= p.m) return;

    const uint max_tiles = p.pad_k;
    const uint eid = group_buf[1u + tile_id];
    const uint t_start = group_buf[1u + max_tiles + tile_id];
    const uint t_cnt = group_buf[1u + 2u * max_tiles + tile_id];
    if (t_cnt == 0u) return;

    const uint row_groups = p.n / 64u;
    const ulong e_w_bytes = ulong(p.m) * (p.n / 2u);
    const ulong e_sb_bytes = ulong(p.m) * row_groups * 2ul;

    const ulong w_off = p.w + ulong(eid) * e_w_bytes;
    const ulong s_off = p.s + ulong(eid) * e_sb_bytes;
    const ulong b_off = p.b + ulong(eid) * e_sb_bytes;

    const uint qid = lane / 4u;
    const uint sm = (qid & 4u) + (lane / 2u) % 4u;
    const uint sn = (qid & 2u) * 2u + (lane % 2u) * 2u;

    device const float *xa[2];
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i) {
        const uint rl = min(8u * simd + 16u * i + sm, t_cnt - 1u);
        const uint pair = group_buf[1u + 3u * max_tiles + t_start + rl];
        const uint r_i = pair >> 8u;
        const uint slot_i = pair & 0xffu;
        xa[i] = arena + p.x + ulong(p.row0 + r_i) * p.xs + ulong(slot_i) * p.n + sn;
    }

    uint row_u[2], col_u[2];
    ulong dw_off[2], ds_off[2], db_off[2];
    #pragma unroll
    for (uint r = 0u; r < 2u; ++r) {
        const uint c = lid + 64u * r;
        row_u[r] = c / 8u;
        col_u[r] = (c & 7u) * 8u;
        const uint o_safe = min(y_col + row_u[r], p.m - 1u);
        dw_off[r] = w_off + ulong(o_safe) * (p.n / 2u) + (col_u[r] / 2u);
        const ulong sb_byte0 = ulong(o_safe) * row_groups * 2ul;
        ds_off[r] = s_off + sb_byte0;
        db_off[r] = b_off + sb_byte0;
    }

    constexpr uint BK = 64u;
    constexpr uint LDW = 68u;
    constexpr uint WTILE = 16u * LDW;
    alignas(16) threadgroup float Ws[2u * WTILE];

    simdgroup_float8x8 C[2][2];
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i)
        for (uint j = 0u; j < 2u; ++j)
            C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint cw[2] = {0u, 0u};
    float sc[2] = {0.0f, 0.0f}, bi[2] = {0.0f, 0.0f};
    auto fetch = [&](uint k0) {
        const ulong wb_k = ulong(k0 / 2u);
        const ulong sbb = ulong(k0 / 64u) * 2ul;
        #pragma unroll
        for (uint r = 0u; r < 2u; ++r) {
            cw[r] = mk_load_u32_any(dw, dw_off[r] + wb_k);
            sc[r] = mk_load_bf16_any(ds, ds_off[r] + sbb);
            bi[r] = mk_load_bf16_any(db, db_off[r] + sbb);
        }
    };
    auto store = [&](threadgroup float *wt) {
        #pragma unroll
        for (uint r = 0u; r < 2u; ++r) {
            float v[8];
            const float sc_hi = sc[r] * 0.0625f;
            const uint cw_r = cw[r];
            #pragma unroll
            for (uint q = 0u; q < 4u; ++q) {
                const uint byte = cw_r >> (q << 3u);
                v[2u * q] = sc[r] * float(byte & 0x0fu) + bi[r];
                v[2u * q + 1u] = sc_hi * float(byte & 0xf0u) + bi[r];
            }
            threadgroup float4 *d = reinterpret_cast<threadgroup float4 *>(wt + row_u[r] * LDW + col_u[r]);
            d[0] = float4(v[0], v[1], v[2], v[3]);
            d[1] = float4(v[4], v[5], v[6], v[7]);
        }
    };

    fetch(0u);
    store(Ws);
    if (BK < p.n) fetch(BK);
    uint buf = 0u;

    for (uint k0 = 0u; k0 < p.n; k0 += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const float *wt = Ws + buf * WTILE;
        #pragma unroll
        for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_float8x8 A[2], B[2];
            #pragma unroll
            for (uint i = 0u; i < 2u; ++i) {
                const float2 av = *reinterpret_cast<const device float2 *>(xa[i] + k0 + kk);
                A[i].thread_elements()[0] = av.x;
                A[i].thread_elements()[1] = av.y;
            }
            #pragma unroll
            for (uint j = 0u; j < 2u; ++j) {
                threadgroup const float *fp = wt + (8u * j + sn) * LDW + kk + sm;
                B[j].thread_elements()[0] = fp[0];
                B[j].thread_elements()[1] = fp[LDW];
            }
            #pragma unroll
            for (uint i = 0u; i < 2u; ++i) {
                simdgroup_multiply_accumulate(C[i][0], A[i], B[0], C[i][0]);
                simdgroup_multiply_accumulate(C[i][1], A[i], B[1], C[i][1]);
            }
        }
        if (k0 + BK < p.n) {
            store(Ws + (1u - buf) * WTILE);
            if (k0 + 2u * BK < p.n) fetch(k0 + 2u * BK);
        }
        buf = 1u - buf;
    }

    #pragma unroll
    for (uint i = 0u; i < 2u; ++i) {
        const uint rl = 8u * simd + 16u * i + sm;
        if (rl < t_cnt) {
            const uint pair = group_buf[1u + 3u * max_tiles + t_start + rl];
            const uint r_i = pair >> 8u;
            const uint slot_i = pair & 0xffu;
            const uint row_sm = p.row0 + r_i;
            const float rw = arena[p.z + ulong(row_sm) * p.zs + p.heads + slot_i];
            device float *dst = moe_down_tmp + (ulong(r_i) * p.heads + slot_i) * p.m;
            #pragma unroll
            for (uint j = 0u; j < 2u; ++j) {
                const uint o = y_col + 8u * j + sn;
                #pragma unroll
                for (uint e = 0u; e < 2u; ++e) {
                    if (o + e < p.m) dst[o + e] = C[i][j].thread_elements()[e] * rw;
                }
            }
        }
    }
}

// Split-K BM=64, BN=16, BK=64 2-SIMD FP32 MMA Q4 g64 prefill (writes FP32 partials for mk_mlx_splitk_accum).
// Grid: p.kind * ((m + 15) / 16) * ((rows + 63) / 64) * 64, group 64. Buffers: 0=w, 1=s, 2=b, 3=arena, 4=partials.
kernel void mk_q4_mlx2_qmm_splitk_bf16_g64(device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
                                           device const uchar *bb [[buffer(2)]], device const float *arena [[buffer(3)]],
                                           device float *partials [[buffer(4)]], constant MK &p [[buffer(8)]],
                                           uint tgid [[threadgroup_position_in_grid]],
                                           uint lid [[thread_position_in_threadgroup]],
                                           uint simd [[simdgroup_index_in_threadgroup]],
                                           uint lane [[thread_index_in_simdgroup]]) {
    const uint n_tiles = (p.m + 15u) / 16u;
    const uint m_tiles = (p.rows + 63u) / 64u;
    const uint per_part = n_tiles * m_tiles;
    const uint part = tgid / per_part;
    const uint rem = tgid % per_part;
    const uint y_col = (rem % n_tiles) * 16u;
    const uint y_row = (rem / n_tiles) * 64u;
    if (part >= p.kind || y_row >= p.rows || y_col >= p.m) return;

    const uint k_start = part * p.dim;
    const uint k_end = k_start + p.dim;
    const uint row_groups = p.n / 64u;

    const uint qid = lane / 4u;
    const uint sm = (qid & 4u) + (lane / 2u) % 4u;
    const uint sn = (qid & 2u) * 2u + (lane % 2u) * 2u;

    device const float *xa[4];
    MK_UNROLL
    for (uint i = 0u; i < 4u; ++i)
        xa[i] = arena + p.x + ulong(p.row0 + min(y_row + 8u * simd + 16u * i + sm, p.rows - 1u)) * p.xs + sn;

    uint row_u[2], col_u[2];
    ulong w_off_r[2], s_off_r[2], b_off_r[2];
    MK_UNROLL
    for (uint r = 0u; r < 2u; ++r) {
        const uint c = lid + 64u * r;
        row_u[r] = c / 8u;
        col_u[r] = (c & 7u) * 8u;
        const uint o_safe = min(y_col + row_u[r], p.m - 1u);
        w_off_r[r] = p.w + ulong(o_safe) * (p.n / 2u) + (col_u[r] / 2u);
        const ulong sb_byte0 = ulong(o_safe) * row_groups * 2ul;
        s_off_r[r] = p.s + sb_byte0;
        b_off_r[r] = p.b + sb_byte0;
    }

    constexpr uint BK = 64u;
    constexpr uint LDW = 68u;
    constexpr uint WTILE = 16u * LDW;
    alignas(16) threadgroup float Ws[2u * WTILE];

    simdgroup_float8x8 C[4][2];
    MK_UNROLL
    for (uint i = 0u; i < 4u; ++i)
        for (uint j = 0u; j < 2u; ++j)
            C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint cw[2] = {0u, 0u};
    float sc[2] = {0.0f, 0.0f}, bi[2] = {0.0f, 0.0f};
    auto fetch = [&](uint k0) {
        const ulong wb_k = ulong(k0 / 2u);
        const ulong sbb = ulong(k0 / 64u) * 2ul;
        MK_UNROLL
        for (uint r = 0u; r < 2u; ++r) {
            cw[r] = mk_load_u32_any(wb, w_off_r[r] + wb_k);
            sc[r] = mk_load_bf16_any(sb, s_off_r[r] + sbb);
            bi[r] = mk_load_bf16_any(bb, b_off_r[r] + sbb);
        }
    };
    auto store = [&](threadgroup float *wt) {
        MK_UNROLL
        for (uint r = 0u; r < 2u; ++r) {
            float v[8];
            const float sc_hi = sc[r] * 0.0625f;
            const uint cw_r = cw[r];
            MK_UNROLL
            for (uint q = 0u; q < 4u; ++q) {
                const uint byte = cw_r >> (q << 3u);
                v[2u * q] = sc[r] * float(byte & 0x0fu) + bi[r];
                v[2u * q + 1u] = sc_hi * float(byte & 0xf0u) + bi[r];
            }
            threadgroup float4 *d = reinterpret_cast<threadgroup float4 *>(wt + row_u[r] * LDW + col_u[r]);
            d[0] = float4(v[0], v[1], v[2], v[3]);
            d[1] = float4(v[4], v[5], v[6], v[7]);
        }
    };

    fetch(k_start);
    store(Ws);
    if (k_start + BK < k_end) fetch(k_start + BK);
    uint buf = 0u;

    for (uint k0 = k_start; k0 < k_end; k0 += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const float *wt = Ws + buf * WTILE;
        MK_UNROLL
        for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_float8x8 A[4], B[2];
            MK_UNROLL
            for (uint i = 0u; i < 4u; ++i) {
                const float2 av = *reinterpret_cast<const device float2 *>(xa[i] + k0 + kk);
                A[i].thread_elements()[0] = av.x;
                A[i].thread_elements()[1] = av.y;
            }
            MK_UNROLL
            for (uint j = 0u; j < 2u; ++j) {
                threadgroup const float *fp = wt + (8u * j + sn) * LDW + kk + sm;
                B[j].thread_elements()[0] = fp[0];
                B[j].thread_elements()[1] = fp[LDW];
            }
            MK_UNROLL
            for (uint i = 0u; i < 4u; ++i) {
                simdgroup_multiply_accumulate(C[i][0], A[i], B[0], C[i][0]);
                simdgroup_multiply_accumulate(C[i][1], A[i], B[1], C[i][1]);
            }
        }
        if (k0 + BK < k_end) {
            store(Ws + (1u - buf) * WTILE);
            if (k0 + 2u * BK < k_end) fetch(k0 + 2u * BK);
        }
        buf = 1u - buf;
    }

    device float *y = partials + ulong(part) * p.rows * p.m;
    MK_UNROLL
    for (uint i = 0u; i < 4u; ++i) {
        const uint t = y_row + 8u * simd + 16u * i + sm;
        if (t < p.rows) {
            MK_UNROLL
            for (uint j = 0u; j < 2u; ++j) {
                const uint o = y_col + 8u * j + sn;
                MK_UNROLL
                for (uint e = 0u; e < 2u; ++e) {
                    if (o + e < p.m) y[ulong(t) * p.m + o + e] = C[i][j].thread_elements()[e];
                }
            }
        }
    }
}

// Fast 1-output-column prefill Q4 g64 bf16-s/b dot product (e.g. shared_expert_gate).
// Grid: rows * 32, group min(rows * 32, 128). Buffers: 0=w, 1=s, 2=b, 3=arena.
kernel void mk_q4_prefill_col1_g64(device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
                                   device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
                                   constant MK &p [[buffer(8)]], uint gid [[thread_position_in_grid]],
                                   uint lane [[thread_index_in_simdgroup]]) {
    const uint r = gid / 32u;
    if (r >= p.rows) return;
    const device float *x = arena + p.x + ulong(p.row0 + r) * p.xs;
    float acc = 0.0f;
    for (uint seg = lane; seg < p.n / 16u; seg += 32u) {
        const device float4 *xp4 = reinterpret_cast<const device float4 *>(x + seg * 16u);
        const float4 x0 = xp4[0], x1 = xp4[1], x2 = xp4[2], x3 = xp4[3];
        const float xsum = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w) +
                           (x2.x + x2.y + x2.z + x2.w) + (x3.x + x3.y + x3.z + x3.w);
        const ulong wbase = ulong(seg) * 2ul;
        const uint2 cw = mk_load_u2_any(wb, p.w + wbase * 4ul);
        const ulong gr = ulong(seg / 4u);
        const float sc = mk_load_bf16_any(sb, p.s + gr * 2ul);
        const float bi = mk_load_bf16_any(bb, p.b + gr * 2ul);
        acc += sc * (mk_q4_dot_cw(cw.x, x0, x1) + mk_q4_dot_cw(cw.y, x2, x3)) + xsum * bi;
    }
    const float sum = simd_sum(acc);
    if (lane == 0u) arena[p.y + ulong(p.row0 + r) * p.ys] = (p.flags & MK_ROUND_OUT) ? mk_bf16(sum) : sum;
}

// Gather input activations into contiguous expert-sorted order inside x_sorted (`moe_down_tmp`).
// Grid: rows * top_k * (p.n / 4), group min(..., 256). Buffers: 0=arena, 1=group_buf, 2=x_sorted.
kernel void mk_mlx_moe_gather_x(device const float *arena [[buffer(0)]], device const uint *group_buf [[buffer(1)]],
                                device float *x_sorted [[buffer(2)]], constant MK &p [[buffer(8)]],
                                uint gid [[thread_position_in_grid]]) {
    const uint n_tiles_tot = group_buf[0];
    if (n_tiles_tot == 0u) return;
    const uint total_valid = group_buf[1u + p.pad_k + n_tiles_tot - 1u] + group_buf[1u + 2u * p.pad_k + n_tiles_tot - 1u];
    const uint n4 = p.n / 4u;
    const uint pos = gid / n4;
    const uint c4 = gid % n4;
    if (pos >= total_valid) return;
    const uint r_i = group_buf[1u + 3u * p.pad_k + pos] >> 8u;
    reinterpret_cast<device float4 *>(x_sorted + ulong(pos) * p.n)[c4] =
        reinterpret_cast<const device float4 *>(arena + p.x + ulong(p.row0 + r_i) * p.xs)[c4];
}

// Double-buffered BM=32, BN=16, BK=64, 2-SIMD FP32 MMA prefill MoE gate -> silu(gate) in contiguous moe_mid.
// Grid: dispatch_tiles * ((m + 15) / 16) * 64, group 64. Buffers: 0=gw, 1=gs, 2=gb, 3=x_sorted, 4=group_buf, 5=arena.
kernel void mk_mlx_moe_gate_q4_prefill_sorted(device const uchar *gw [[buffer(0)]], device const uchar *gs [[buffer(1)]],
                                              device const uchar *gb [[buffer(2)]], device const float *x_sorted [[buffer(3)]],
                                              device const uint *group_buf [[buffer(4)]], device float *arena [[buffer(5)]],
                                              constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                              uint lid [[thread_position_in_threadgroup]],
                                              uint simd [[simdgroup_index_in_threadgroup]],
                                              uint lane [[thread_index_in_simdgroup]]) {
    const uint n_tiles = (p.m + 15u) / 16u;
    const uint tile_id = tgid / n_tiles;
    const uint y_col = (tgid % n_tiles) * 16u;
    if (tile_id >= group_buf[0] || y_col >= p.m) return;

    const uint max_tiles = p.pad_k;
    const uint eid = group_buf[1u + tile_id];
    const uint t_start = group_buf[1u + max_tiles + tile_id];
    const uint t_cnt = group_buf[1u + 2u * max_tiles + tile_id];
    if (t_cnt == 0u) return;

    const uint row_groups = p.n / 64u;
    const ulong e_w_bytes = ulong(p.m) * (p.n / 2u);
    const ulong e_sb_bytes = ulong(p.m) * row_groups * 2ul;

    const ulong w_off = p.w + ulong(eid) * e_w_bytes;
    const ulong s_off = p.s + ulong(eid) * e_sb_bytes;
    const ulong b_off = p.b + ulong(eid) * e_sb_bytes;

    const uint qid = lane / 4u;
    const uint sm = (qid & 4u) + (lane / 2u) % 4u;
    const uint sn = (qid & 2u) * 2u + (lane % 2u) * 2u;

    device const float *xa[2];
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i) {
        const uint rl = min(8u * simd + 16u * i + sm, t_cnt - 1u);
        xa[i] = x_sorted + ulong(t_start + rl) * p.n + sn;
    }

    uint row_u[2], col_u[2];
    ulong w_off_r[2], s_off_r[2], b_off_r[2];
    #pragma unroll
    for (uint r = 0u; r < 2u; ++r) {
        const uint c = lid + 64u * r;
        row_u[r] = c / 8u;
        col_u[r] = (c & 7u) * 8u;
        const uint o_safe = min(y_col + row_u[r], p.m - 1u);
        w_off_r[r] = w_off + ulong(o_safe) * (p.n / 2u) + (col_u[r] / 2u);
        const ulong sb_byte0 = ulong(o_safe) * row_groups * 2ul;
        s_off_r[r] = s_off + sb_byte0;
        b_off_r[r] = b_off + sb_byte0;
    }

    constexpr uint BK = 64u;
    constexpr uint LDW = 68u;
    constexpr uint WTILE = 16u * LDW;
    alignas(16) threadgroup float Ws[2u * WTILE];

    simdgroup_float8x8 C[2][2];
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i)
        for (uint j = 0u; j < 2u; ++j)
            C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint cw[2] = {0u, 0u};
    float sc[2] = {0.0f, 0.0f}, bi[2] = {0.0f, 0.0f};
    auto fetch = [&](uint k0) {
        const ulong wb_k = ulong(k0 / 2u);
        const ulong sbb = ulong(k0 / 64u) * 2ul;
        #pragma unroll
        for (uint r = 0u; r < 2u; ++r) {
            cw[r] = mk_load_u32_any(gw, w_off_r[r] + wb_k);
            sc[r] = mk_load_bf16_any(gs, s_off_r[r] + sbb);
            bi[r] = mk_load_bf16_any(gb, b_off_r[r] + sbb);
        }
    };
    auto store = [&](threadgroup float *wt) {
        #pragma unroll
        for (uint r = 0u; r < 2u; ++r) {
            float v[8];
            const float sc_hi = sc[r] * 0.0625f;
            const uint cw_r = cw[r];
            #pragma unroll
            for (uint q = 0u; q < 4u; ++q) {
                const uint byte = cw_r >> (q << 3u);
                v[2u * q] = sc[r] * float(byte & 0x0fu) + bi[r];
                v[2u * q + 1u] = sc_hi * float(byte & 0xf0u) + bi[r];
            }
            threadgroup float4 *d = reinterpret_cast<threadgroup float4 *>(wt + row_u[r] * LDW + col_u[r]);
            d[0] = float4(v[0], v[1], v[2], v[3]);
            d[1] = float4(v[4], v[5], v[6], v[7]);
        }
    };

    fetch(0u);
    store(Ws);
    if (BK < p.n) fetch(BK);
    uint buf = 0u;

    for (uint k0 = 0u; k0 < p.n; k0 += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const float *wt = Ws + buf * WTILE;
        #pragma unroll
        for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_float8x8 A[2], B[2];
            #pragma unroll
            for (uint i = 0u; i < 2u; ++i) {
                const float2 av = *reinterpret_cast<const device float2 *>(xa[i] + k0 + kk);
                A[i].thread_elements()[0] = av.x;
                A[i].thread_elements()[1] = av.y;
            }
            #pragma unroll
            for (uint j = 0u; j < 2u; ++j) {
                threadgroup const float *fp = wt + (8u * j + sn) * LDW + kk + sm;
                B[j].thread_elements()[0] = fp[0];
                B[j].thread_elements()[1] = fp[LDW];
            }
            #pragma unroll
            for (uint i = 0u; i < 2u; ++i) {
                simdgroup_multiply_accumulate(C[i][0], A[i], B[0], C[i][0]);
                simdgroup_multiply_accumulate(C[i][1], A[i], B[1], C[i][1]);
            }
        }
        if (k0 + BK < p.n) {
            store(Ws + (1u - buf) * WTILE);
            if (k0 + 2u * BK < p.n) fetch(k0 + 2u * BK);
        }
        buf = 1u - buf;
    }

    #pragma unroll
    for (uint i = 0u; i < 2u; ++i) {
        const uint rl = 8u * simd + 16u * i + sm;
        if (rl < t_cnt) {
            device float *out = arena + p.y + ulong(p.row0) * p.ys + ulong(t_start + rl) * p.m;
            #pragma unroll
            for (uint j = 0u; j < 2u; ++j) {
                const uint o = y_col + 8u * j + sn;
                #pragma unroll
                for (uint e = 0u; e < 2u; ++e) {
                    if (o + e < p.m) {
                        const float gv = C[i][j].thread_elements()[e];
                        out[o + e] = gv * mk_sigmoid(gv);
                    }
                }
            }
        }
    }
}

// Double-buffered BM=32, BN=16, BK=64, 2-SIMD FP32 MMA prefill MoE up * moe_mid in-place.
// Grid: dispatch_tiles * ((m + 15) / 16) * 64, group 64. Buffers: 0=uw, 1=us, 2=ub, 3=x_sorted, 4=group_buf, 5=arena.
kernel void mk_mlx_moe_up_mul_q4_prefill_sorted(device const uchar *uw [[buffer(0)]], device const uchar *us [[buffer(1)]],
                                                device const uchar *ub [[buffer(2)]], device const float *x_sorted [[buffer(3)]],
                                                device const uint *group_buf [[buffer(4)]], device float *arena [[buffer(5)]],
                                                constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                                uint lid [[thread_position_in_threadgroup]],
                                                uint simd [[simdgroup_index_in_threadgroup]],
                                                uint lane [[thread_index_in_simdgroup]]) {
    const uint n_tiles = (p.m + 15u) / 16u;
    const uint tile_id = tgid / n_tiles;
    const uint y_col = (tgid % n_tiles) * 16u;
    if (tile_id >= group_buf[0] || y_col >= p.m) return;

    const uint max_tiles = p.pad_k;
    const uint eid = group_buf[1u + tile_id];
    const uint t_start = group_buf[1u + max_tiles + tile_id];
    const uint t_cnt = group_buf[1u + 2u * max_tiles + tile_id];
    if (t_cnt == 0u) return;

    const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;
    const uint row_groups = p.n / 64u;
    const ulong e_w_bytes = ulong(p.m) * (p.n / 2u);
    const ulong e_sb_bytes = ulong(p.m) * row_groups * 2ul;

    const ulong w_off = p.w + ulong(eid) * e_w_bytes;
    const ulong s_off = p.s + ulong(eid) * e_sb_bytes;
    const ulong b_off = p.b + ulong(eid) * e_sb_bytes;

    const uint qid = lane / 4u;
    const uint sm = (qid & 4u) + (lane / 2u) % 4u;
    const uint sn = (qid & 2u) * 2u + (lane % 2u) * 2u;

    device const float *xa[2];
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i) {
        const uint rl = min(8u * simd + 16u * i + sm, t_cnt - 1u);
        xa[i] = x_sorted + ulong(t_start + rl) * p.n + sn;
    }

    uint row_u[2], col_u[2];
    ulong w_off_r[2], s_off_r[2], b_off_r[2];
    #pragma unroll
    for (uint r = 0u; r < 2u; ++r) {
        const uint c = lid + 64u * r;
        row_u[r] = c / 8u;
        col_u[r] = (c & 7u) * 8u;
        const uint o_safe = min(y_col + row_u[r], p.m - 1u);
        w_off_r[r] = w_off + ulong(o_safe) * (p.n / 2u) + (col_u[r] / 2u);
        const ulong sb_byte0 = ulong(o_safe) * row_groups * 2ul;
        s_off_r[r] = s_off + sb_byte0;
        b_off_r[r] = b_off + sb_byte0;
    }

    constexpr uint BK = 64u;
    constexpr uint LDW = 68u;
    constexpr uint WTILE = 16u * LDW;
    alignas(16) threadgroup float Ws[2u * WTILE];

    simdgroup_float8x8 C[2][2];
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i)
        for (uint j = 0u; j < 2u; ++j)
            C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint cw[2] = {0u, 0u};
    float sc[2] = {0.0f, 0.0f}, bi[2] = {0.0f, 0.0f};
    auto fetch = [&](uint k0) {
        const ulong wb_k = ulong(k0 / 2u);
        const ulong sbb = ulong(k0 / 64u) * 2ul;
        #pragma unroll
        for (uint r = 0u; r < 2u; ++r) {
            cw[r] = mk_load_u32_any(uw, w_off_r[r] + wb_k);
            sc[r] = mk_load_bf16_any(us, s_off_r[r] + sbb);
            bi[r] = mk_load_bf16_any(ub, b_off_r[r] + sbb);
        }
    };
    auto store = [&](threadgroup float *wt) {
        #pragma unroll
        for (uint r = 0u; r < 2u; ++r) {
            float v[8];
            const float sc_hi = sc[r] * 0.0625f;
            const uint cw_r = cw[r];
            #pragma unroll
            for (uint q = 0u; q < 4u; ++q) {
                const uint byte = cw_r >> (q << 3u);
                v[2u * q] = sc[r] * float(byte & 0x0fu) + bi[r];
                v[2u * q + 1u] = sc_hi * float(byte & 0xf0u) + bi[r];
            }
            threadgroup float4 *d = reinterpret_cast<threadgroup float4 *>(wt + row_u[r] * LDW + col_u[r]);
            d[0] = float4(v[0], v[1], v[2], v[3]);
            d[1] = float4(v[4], v[5], v[6], v[7]);
        }
    };

    fetch(0u);
    store(Ws);
    if (BK < p.n) fetch(BK);
    uint buf = 0u;

    for (uint k0 = 0u; k0 < p.n; k0 += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const float *wt = Ws + buf * WTILE;
        #pragma unroll
        for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_float8x8 A[2], B[2];
            #pragma unroll
            for (uint i = 0u; i < 2u; ++i) {
                const float2 av = *reinterpret_cast<const device float2 *>(xa[i] + k0 + kk);
                A[i].thread_elements()[0] = av.x;
                A[i].thread_elements()[1] = av.y;
            }
            #pragma unroll
            for (uint j = 0u; j < 2u; ++j) {
                threadgroup const float *fp = wt + (8u * j + sn) * LDW + kk + sm;
                B[j].thread_elements()[0] = fp[0];
                B[j].thread_elements()[1] = fp[LDW];
            }
            #pragma unroll
            for (uint i = 0u; i < 2u; ++i) {
                simdgroup_multiply_accumulate(C[i][0], A[i], B[0], C[i][0]);
                simdgroup_multiply_accumulate(C[i][1], A[i], B[1], C[i][1]);
            }
        }
        if (k0 + BK < p.n) {
            store(Ws + (1u - buf) * WTILE);
            if (k0 + 2u * BK < p.n) fetch(k0 + 2u * BK);
        }
        buf = 1u - buf;
    }

    #pragma unroll
    for (uint i = 0u; i < 2u; ++i) {
        const uint rl = 8u * simd + 16u * i + sm;
        if (rl < t_cnt) {
            device float *out = arena + p.y + ulong(p.row0) * p.ys + ulong(t_start + rl) * p.m;
            #pragma unroll
            for (uint j = 0u; j < 2u; ++j) {
                const uint o = y_col + 8u * j + sn;
                #pragma unroll
                for (uint e = 0u; e < 2u; ++e) {
                    if (o + e < p.m) {
                        const float res = out[o + e] * C[i][j].thread_elements()[e];
                        out[o + e] = round_out ? mk_bf16(res) : res;
                    }
                }
            }
        }
    }
}

// Double-buffered BM=32, BN=16, BK=64, 2-SIMD FP32 MMA prefill MoE down reading contiguous sorted moe_mid -> moe_down_tmp.
// Grid: dispatch_tiles * ((m + 15) / 16) * 64, group 64. Buffers: 0=dw, 1=ds, 2=db, 3=arena, 4=group_buf, 5=moe_down_tmp.
kernel void mk_mlx_moe_down_q4_prefill_sorted(device const uchar *dw [[buffer(0)]], device const uchar *ds [[buffer(1)]],
                                              device const uchar *db [[buffer(2)]], device const float *arena [[buffer(3)]],
                                              device const uint *group_buf [[buffer(4)]], device float *moe_down_tmp [[buffer(5)]],
                                              constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                              uint lid [[thread_position_in_threadgroup]],
                                              uint simd [[simdgroup_index_in_threadgroup]],
                                              uint lane [[thread_index_in_simdgroup]]) {
    const uint n_tiles = (p.m + 15u) / 16u;
    const uint tile_id = tgid / n_tiles;
    const uint y_col = (tgid % n_tiles) * 16u;
    if (tile_id >= group_buf[0] || y_col >= p.m) return;

    const uint max_tiles = p.pad_k;
    const uint eid = group_buf[1u + tile_id];
    const uint t_start = group_buf[1u + max_tiles + tile_id];
    const uint t_cnt = group_buf[1u + 2u * max_tiles + tile_id];
    if (t_cnt == 0u) return;

    const uint row_groups = p.n / 64u;
    const ulong e_w_bytes = ulong(p.m) * (p.n / 2u);
    const ulong e_sb_bytes = ulong(p.m) * row_groups * 2ul;

    const ulong w_off = p.w + ulong(eid) * e_w_bytes;
    const ulong s_off = p.s + ulong(eid) * e_sb_bytes;
    const ulong b_off = p.b + ulong(eid) * e_sb_bytes;

    const uint qid = lane / 4u;
    const uint sm = (qid & 4u) + (lane / 2u) % 4u;
    const uint sn = (qid & 2u) * 2u + (lane % 2u) * 2u;

    device const float *xa[2];
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i) {
        const uint rl = min(8u * simd + 16u * i + sm, t_cnt - 1u);
        xa[i] = arena + p.x + ulong(p.row0) * p.xs + ulong(t_start + rl) * p.n + sn;
    }

    uint row_u[2], col_u[2];
    ulong dw_off[2], ds_off[2], db_off[2];
    #pragma unroll
    for (uint r = 0u; r < 2u; ++r) {
        const uint c = lid + 64u * r;
        row_u[r] = c / 8u;
        col_u[r] = (c & 7u) * 8u;
        const uint o_safe = min(y_col + row_u[r], p.m - 1u);
        dw_off[r] = w_off + ulong(o_safe) * (p.n / 2u) + (col_u[r] / 2u);
        const ulong sb_byte0 = ulong(o_safe) * row_groups * 2ul;
        ds_off[r] = s_off + sb_byte0;
        db_off[r] = b_off + sb_byte0;
    }

    constexpr uint BK = 64u;
    constexpr uint LDW = 68u;
    constexpr uint WTILE = 16u * LDW;
    alignas(16) threadgroup float Ws[2u * WTILE];

    simdgroup_float8x8 C[2][2];
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i)
        for (uint j = 0u; j < 2u; ++j)
            C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint cw[2] = {0u, 0u};
    float sc[2] = {0.0f, 0.0f}, bi[2] = {0.0f, 0.0f};
    auto fetch = [&](uint k0) {
        const ulong wb_k = ulong(k0 / 2u);
        const ulong sbb = ulong(k0 / 64u) * 2ul;
        #pragma unroll
        for (uint r = 0u; r < 2u; ++r) {
            cw[r] = mk_load_u32_any(dw, dw_off[r] + wb_k);
            sc[r] = mk_load_bf16_any(ds, ds_off[r] + sbb);
            bi[r] = mk_load_bf16_any(db, db_off[r] + sbb);
        }
    };
    auto store = [&](threadgroup float *wt) {
        #pragma unroll
        for (uint r = 0u; r < 2u; ++r) {
            float v[8];
            const float sc_hi = sc[r] * 0.0625f;
            const uint cw_r = cw[r];
            #pragma unroll
            for (uint q = 0u; q < 4u; ++q) {
                const uint byte = cw_r >> (q << 3u);
                v[2u * q] = sc[r] * float(byte & 0x0fu) + bi[r];
                v[2u * q + 1u] = sc_hi * float(byte & 0xf0u) + bi[r];
            }
            threadgroup float4 *d = reinterpret_cast<threadgroup float4 *>(wt + row_u[r] * LDW + col_u[r]);
            d[0] = float4(v[0], v[1], v[2], v[3]);
            d[1] = float4(v[4], v[5], v[6], v[7]);
        }
    };

    fetch(0u);
    store(Ws);
    if (BK < p.n) fetch(BK);
    uint buf = 0u;

    for (uint k0 = 0u; k0 < p.n; k0 += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const float *wt = Ws + buf * WTILE;
        #pragma unroll
        for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_float8x8 A[2], B[2];
            #pragma unroll
            for (uint i = 0u; i < 2u; ++i) {
                const float2 av = *reinterpret_cast<const device float2 *>(xa[i] + k0 + kk);
                A[i].thread_elements()[0] = av.x;
                A[i].thread_elements()[1] = av.y;
            }
            #pragma unroll
            for (uint j = 0u; j < 2u; ++j) {
                threadgroup const float *fp = wt + (8u * j + sn) * LDW + kk + sm;
                B[j].thread_elements()[0] = fp[0];
                B[j].thread_elements()[1] = fp[LDW];
            }
            #pragma unroll
            for (uint i = 0u; i < 2u; ++i) {
                simdgroup_multiply_accumulate(C[i][0], A[i], B[0], C[i][0]);
                simdgroup_multiply_accumulate(C[i][1], A[i], B[1], C[i][1]);
            }
        }
        if (k0 + BK < p.n) {
            store(Ws + (1u - buf) * WTILE);
            if (k0 + 2u * BK < p.n) fetch(k0 + 2u * BK);
        }
        buf = 1u - buf;
    }

    #pragma unroll
    for (uint i = 0u; i < 2u; ++i) {
        const uint rl = 8u * simd + 16u * i + sm;
        if (rl < t_cnt) {
            const uint pair = group_buf[1u + 3u * max_tiles + t_start + rl];
            const uint r_i = pair >> 8u;
            const uint slot_i = pair & 0xffu;
            const uint row_sm = p.row0 + r_i;
            const float rw = arena[p.z + ulong(row_sm) * p.zs + p.heads + slot_i];
            device float *dst = moe_down_tmp + (ulong(r_i) * p.heads + slot_i) * p.m;
            #pragma unroll
            for (uint j = 0u; j < 2u; ++j) {
                const uint o = y_col + 8u * j + sn;
                const float2 val = float2(C[i][j].thread_elements()[0] * rw, C[i][j].thread_elements()[1] * rw);
                if (o + 1u < p.m) {
                    *reinterpret_cast<device float2 *>(dst + o) = val;
                } else if (o < p.m) {
                    dst[o] = val.x;
                }
            }
        }
    }
}

// Full-FP32 8-SIMD D-split direct-load GQA-8 QSA dense prefill (D == 256, Hq == 8 * Hkv, BQ=2 pos x 8 heads, BK=32).
// Grid: ((rows + 1) / 2) * kv_heads * 256, group 256. Buffers: 0=arena, 1=qsa_q, 2=k_cache, 3=v_cache.
kernel void mk_qsa_attn_dense_prefill_mma(device float *arena [[buffer(0)]], device const float *qsa_q [[buffer(1)]],
                                          device const float *k_cache [[buffer(2)]], device const float *v_cache [[buffer(3)]],
                                          constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                          uint lid [[thread_position_in_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]],
                                          uint lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup float S_tg[8u * 16u * 32u];
    alignas(16) threadgroup float P_tg[16u * 32u];
    threadgroup float m_tg[16u], l_tg[16u], alpha_tg[16u];

    const uint r_pairs = (p.rows + 1u) / 2u;
    const uint kvh = tgid / r_pairs;
    const uint rp_raw = tgid % r_pairs;
    if (kvh >= p.kv_heads) return;
    const uint rp = r_pairs - 1u - rp_raw;
    const uint r0 = rp * 2u;
    const uint r1 = r0 + 1u;
    const bool has_r1 = (r1 < p.rows);
    const uint row0_g = p.row0 + r0;
    const uint pos0 = p.pos + row0_g;
    const uint pos1 = has_r1 ? (pos0 + 1u) : pos0;
    const uint h0 = kvh * 8u;
    const uint d0 = simd * 32u;

    const uint qid = lane / 4u;
    const uint my_row = (qid & 4u) + (lane / 2u) % 4u;
    const float scale_log2 = p.scale * M_LOG2E_F;

    threadgroup float *my_s = S_tg + simd * 512u;

    simdgroup_float8x8 Qr_0[4], Qr_1[4], Or_0[4], Or_1[4];
    MK_UNROLL
    for (uint d = 0u; d < 4u; ++d) {
        simdgroup_load(Qr_0[d], qsa_q + ulong(r0) * (p.heads * 256u) + ulong(h0) * 256u + d0 + d * 8u, 256u);
        simdgroup_load(Qr_1[d], qsa_q + ulong(has_r1 ? r1 : r0) * (p.heads * 256u) + ulong(h0) * 256u + d0 + d * 8u, 256u);
        Qr_0[d].thread_elements()[0] *= scale_log2;
        Qr_0[d].thread_elements()[1] *= scale_log2;
        Qr_1[d].thread_elements()[0] *= scale_log2;
        Qr_1[d].thread_elements()[1] *= scale_log2;
        Or_0[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        Or_1[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    if (lid < 16u) {
        m_tg[lid] = -INFINITY;
        l_tg[lid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint kb = 0u; kb <= pos1; kb += 32u) {
        const uint tk0 = kb;
        const uint tk1 = (kb + 8u < p.capacity) ? (kb + 8u) : 0u;
        const uint tk2 = (kb + 16u < p.capacity) ? (kb + 16u) : 0u;
        const uint tk3 = (kb + 24u < p.capacity) ? (kb + 24u) : 0u;

        simdgroup_float8x8 S00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 S01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 S02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 S03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 S10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 S11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 S12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 S13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        MK_UNROLL
        for (uint d = 0u; d < 4u; ++d) {
            simdgroup_float8x8 K0, K1, K2, K3;
            simdgroup_load(K0, k_cache + (ulong(tk0) * p.kv_heads + kvh) * 256u + d0 + d * 8u, p.kv_heads * 256u, ulong2(0, 0), true);
            simdgroup_load(K1, k_cache + (ulong(tk1) * p.kv_heads + kvh) * 256u + d0 + d * 8u, p.kv_heads * 256u, ulong2(0, 0), true);
            simdgroup_load(K2, k_cache + (ulong(tk2) * p.kv_heads + kvh) * 256u + d0 + d * 8u, p.kv_heads * 256u, ulong2(0, 0), true);
            simdgroup_load(K3, k_cache + (ulong(tk3) * p.kv_heads + kvh) * 256u + d0 + d * 8u, p.kv_heads * 256u, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(S00, Qr_0[d], K0, S00);
            simdgroup_multiply_accumulate(S01, Qr_0[d], K1, S01);
            simdgroup_multiply_accumulate(S02, Qr_0[d], K2, S02);
            simdgroup_multiply_accumulate(S03, Qr_0[d], K3, S03);
            simdgroup_multiply_accumulate(S10, Qr_1[d], K0, S10);
            simdgroup_multiply_accumulate(S11, Qr_1[d], K1, S11);
            simdgroup_multiply_accumulate(S12, Qr_1[d], K2, S12);
            simdgroup_multiply_accumulate(S13, Qr_1[d], K3, S13);
        }

        simdgroup_store(S00, my_s + 0u, 32u);
        simdgroup_store(S01, my_s + 8u, 32u);
        simdgroup_store(S02, my_s + 16u, 32u);
        simdgroup_store(S03, my_s + 24u, 32u);
        simdgroup_store(S10, my_s + 256u + 0u, 32u);
        simdgroup_store(S11, my_s + 256u + 8u, 32u);
        simdgroup_store(S12, my_s + 256u + 16u, 32u);
        simdgroup_store(S13, my_s + 256u + 24u, 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            const uint r = lid >> 4u;
            const uint t16 = lid & 15u;
            const uint c0 = t16 << 1u;
            const uint gq = (r < 8u) ? pos0 : pos1;
            const bool full_causal = (kb + 31u <= pos0);

            float s0 = 0.0f;
            float s1 = 0.0f;
            MK_UNROLL
            for (uint si = 0u; si < 8u; ++si) {
                s0 += S_tg[si * 512u + r * 32u + c0];
                s1 += S_tg[si * 512u + r * 32u + c0 + 1u];
            }
            s0 = (full_causal || ((kb + c0) <= gq)) ? s0 : -INFINITY;
            s1 = (full_causal || ((kb + c0 + 1u) <= gq)) ? s1 : -INFINITY;

            float rm = fmax(s0, s1);
            rm = fmax(rm, simd_shuffle_xor(rm, 8u));
            rm = fmax(rm, simd_shuffle_xor(rm, 4u));
            rm = fmax(rm, simd_shuffle_xor(rm, 2u));
            rm = fmax(rm, simd_shuffle_xor(rm, 1u));

            const float m_old = m_tg[r];
            const float m_new = fmax(m_old, rm);
            const float p0 = (s0 == -INFINITY) ? 0.0f : fast::exp2(s0 - m_new);
            const float p1 = (s1 == -INFINITY) ? 0.0f : fast::exp2(s1 - m_new);
            P_tg[r * 32u + c0] = p0;
            P_tg[r * 32u + c0 + 1u] = p1;

            float ls = p0 + p1;
            ls += simd_shuffle_xor(ls, 8u);
            ls += simd_shuffle_xor(ls, 4u);
            ls += simd_shuffle_xor(ls, 2u);
            ls += simd_shuffle_xor(ls, 1u);

            if (t16 == 0u) {
                const float alpha = (m_old == -INFINITY) ? 0.0f : fast::exp2(m_old - m_new);
                m_tg[r] = m_new;
                l_tg[r] = l_tg[r] * alpha + ls;
                alpha_tg[r] = alpha;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float a0 = alpha_tg[my_row];
        const float a1 = alpha_tg[8u + my_row];
        if (a0 != 1.0f) {
            MK_UNROLL
            for (uint d = 0u; d < 4u; ++d) {
                Or_0[d].thread_elements()[0] *= a0;
                Or_0[d].thread_elements()[1] *= a0;
            }
        }
        if (a1 != 1.0f) {
            MK_UNROLL
            for (uint d = 0u; d < 4u; ++d) {
                Or_1[d].thread_elements()[0] *= a1;
                Or_1[d].thread_elements()[1] *= a1;
            }
        }

        simdgroup_float8x8 P00, P01, P02, P03, P10, P11, P12, P13;
        simdgroup_load(P00, P_tg + 0u, 32u);
        simdgroup_load(P01, P_tg + 8u, 32u);
        simdgroup_load(P02, P_tg + 16u, 32u);
        simdgroup_load(P03, P_tg + 24u, 32u);
        simdgroup_load(P10, P_tg + 256u + 0u, 32u);
        simdgroup_load(P11, P_tg + 256u + 8u, 32u);
        simdgroup_load(P12, P_tg + 256u + 16u, 32u);
        simdgroup_load(P13, P_tg + 256u + 24u, 32u);

        MK_UNROLL
        for (uint d = 0u; d < 4u; ++d) {
            simdgroup_float8x8 V0, V1, V2, V3;
            simdgroup_load(V0, v_cache + (ulong(tk0) * p.kv_heads + kvh) * 256u + d0 + d * 8u, p.kv_heads * 256u);
            simdgroup_load(V1, v_cache + (ulong(tk1) * p.kv_heads + kvh) * 256u + d0 + d * 8u, p.kv_heads * 256u);
            simdgroup_load(V2, v_cache + (ulong(tk2) * p.kv_heads + kvh) * 256u + d0 + d * 8u, p.kv_heads * 256u);
            simdgroup_load(V3, v_cache + (ulong(tk3) * p.kv_heads + kvh) * 256u + d0 + d * 8u, p.kv_heads * 256u);
            simdgroup_multiply_accumulate(Or_0[d], P00, V0, Or_0[d]);
            simdgroup_multiply_accumulate(Or_0[d], P01, V1, Or_0[d]);
            simdgroup_multiply_accumulate(Or_0[d], P02, V2, Or_0[d]);
            simdgroup_multiply_accumulate(Or_0[d], P03, V3, Or_0[d]);
            simdgroup_multiply_accumulate(Or_1[d], P10, V0, Or_1[d]);
            simdgroup_multiply_accumulate(Or_1[d], P11, V1, Or_1[d]);
            simdgroup_multiply_accumulate(Or_1[d], P12, V2, Or_1[d]);
            simdgroup_multiply_accumulate(Or_1[d], P13, V3, Or_1[d]);
        }
    }

    const float inv0 = (l_tg[my_row] > 0.0f) ? (1.0f / l_tg[my_row]) : 0.0f;
    MK_UNROLL
    for (uint d = 0u; d < 4u; ++d) {
        Or_0[d].thread_elements()[0] *= inv0;
        Or_0[d].thread_elements()[1] *= inv0;
        simdgroup_store(Or_0[d], my_s + d * 8u, 32u);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    {
        const uint hr = lane >> 2u;
        const uint c0 = (lane & 3u) * 8u;
        const threadgroup float4 *o4 = reinterpret_cast<const threadgroup float4 *>(my_s + hr * 32u + c0);
        const device float4 *gp4 = reinterpret_cast<const device float4 *>(arena + p.x + ulong(row0_g) * p.xs + ulong(h0 + hr) * 512u + 256u + d0 + c0);
        device float4 *op4 = reinterpret_cast<device float4 *>(arena + p.y + ulong(row0_g) * p.ys + ulong(h0 + hr) * 256u + d0 + c0);
        const float4 g0 = gp4[0], g1 = gp4[1];
        op4[0] = o4[0] * float4(mk_sigmoid(g0.x), mk_sigmoid(g0.y), mk_sigmoid(g0.z), mk_sigmoid(g0.w));
        op4[1] = o4[1] * float4(mk_sigmoid(g1.x), mk_sigmoid(g1.y), mk_sigmoid(g1.z), mk_sigmoid(g1.w));
    }

    if (has_r1) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint row1_g = row0_g + 1u;
        const float inv1 = (l_tg[8u + my_row] > 0.0f) ? (1.0f / l_tg[8u + my_row]) : 0.0f;
        MK_UNROLL
        for (uint d = 0u; d < 4u; ++d) {
            Or_1[d].thread_elements()[0] *= inv1;
            Or_1[d].thread_elements()[1] *= inv1;
            simdgroup_store(Or_1[d], my_s + d * 8u, 32u);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint hr = lane >> 2u;
        const uint c0 = (lane & 3u) * 8u;
        const threadgroup float4 *o4 = reinterpret_cast<const threadgroup float4 *>(my_s + hr * 32u + c0);
        const device float4 *gp4 = reinterpret_cast<const device float4 *>(arena + p.x + ulong(row1_g) * p.xs + ulong(h0 + hr) * 512u + 256u + d0 + c0);
        device float4 *op4 = reinterpret_cast<device float4 *>(arena + p.y + ulong(row1_g) * p.ys + ulong(h0 + hr) * 256u + d0 + c0);
        const float4 g0 = gp4[0], g1 = gp4[1];
        op4[0] = o4[0] * float4(mk_sigmoid(g0.x), mk_sigmoid(g0.y), mk_sigmoid(g0.z), mk_sigmoid(g0.w));
        op4[1] = o4[1] * float4(mk_sigmoid(g1.x), mk_sigmoid(g1.y), mk_sigmoid(g1.z), mk_sigmoid(g1.w));
    }
}

// Full-FP32 9 KB hybrid direct/staged 8-SIMD D-split GQA-8 QSA sparse prefill (D == 256, Hq == 8 * Hkv, compress_ratio == 4).
// Grid: rows * kv_heads * 256, group 256. Buffers: 0=arena, 1=qsa_q, 2=k_cache, 3=v_cache, 4=qsa_sel.
kernel void mk_qsa_attn_sparse_prefill_mma(device float *arena [[buffer(0)]], device const float *qsa_q [[buffer(1)]],
                                           device const float *k_cache [[buffer(2)]], device const float *v_cache [[buffer(3)]],
                                           device const uint *qsa_sel [[buffer(4)]], constant MK &p [[buffer(8)]],
                                           uint tgid [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]],
                                           uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup float S_tg[8u * 256u];
    alignas(16) threadgroup float P_tg[8u * 32u];
    threadgroup float alpha_tg[8u];

    const uint kvh = tgid / p.rows;
    const uint r = tgid % p.rows;
    if (kvh >= p.kv_heads) return;

    const uint row = p.row0 + r;
    const uint position = p.pos + row;
    const uint h0 = kvh * 8u;
    const uint d0 = simd * 32u;

    const uint n_complete = (position + 1u) / 4u;
    const uint n_sel = min(p.m, n_complete);
    const uint partial_start = n_complete * 4u;
    const uint partial_len = position + 1u - partial_start;
    const device uint *sel_row = qsa_sel + ulong(r) * p.m;

    const uint qid = lane / 4u;
    const uint my_row = (qid & 4u) + (lane / 2u) % 4u;
    const float scale_log2 = p.scale * M_LOG2E_F;

    threadgroup float *my_s = S_tg + simd * 256u;

    simdgroup_float8x8 Qr[4], Or[4];
    MK_UNROLL
    for (uint d = 0u; d < 4u; ++d) {
        simdgroup_load(Qr[d], qsa_q + ulong(r) * (p.heads * 256u) + ulong(h0) * 256u + d0 + d * 8u, 256u);
        Qr[d].thread_elements()[0] *= scale_log2;
        Qr[d].thread_elements()[1] *= scale_log2;
        Or[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    float m_reg = -INFINITY;
    float l_reg = 0.0f;

    const uint kr = lane >> 2u;
    const uint kc = (lane & 3u) << 3u;

    for (uint bi = 0u; bi + 8u <= n_sel; bi += 8u) {
        const uint ba0 = sel_row[bi + 0u], bb0 = sel_row[bi + 1u];
        const uint ba1 = sel_row[bi + 2u], bb1 = sel_row[bi + 3u];
        const uint ba2 = sel_row[bi + 4u], bb2 = sel_row[bi + 5u];
        const uint ba3 = sel_row[bi + 6u], bb3 = sel_row[bi + 7u];

        simdgroup_float8x8 S0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 S1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 S2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 S3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        auto accum_k_tile = [&](uint ba, uint bb, thread simdgroup_float8x8 &Sacc) {
            if (bb == ba + 1u && (ba * 4u + 7u < p.capacity)) {
                const ulong base = (ulong(ba * 4u) * p.kv_heads + kvh) * 256u + d0;
                MK_UNROLL
                for (uint d = 0u; d < 4u; ++d) {
                    simdgroup_float8x8 Km;
                    simdgroup_load(Km, k_cache + base + d * 8u, p.kv_heads * 256u, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(Sacc, Qr[d], Km, Sacc);
                }
            } else {
                uint gk = ((kr < 4u) ? ba : bb) * 4u + (kr & 3u);
                if (gk >= p.capacity) gk %= p.capacity;
                const device float4 *kp = reinterpret_cast<const device float4 *>(k_cache + (ulong(gk) * p.kv_heads + kvh) * 256u + d0 + kc);
                threadgroup float4 *dp = reinterpret_cast<threadgroup float4 *>(my_s + kr * 32u + kc);
                dp[0] = kp[0];
                dp[1] = kp[1];
                simdgroup_barrier(mem_flags::mem_threadgroup);
                MK_UNROLL
                for (uint d = 0u; d < 4u; ++d) {
                    simdgroup_float8x8 Km;
                    simdgroup_load(Km, my_s + d * 8u, 32u, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(Sacc, Qr[d], Km, Sacc);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        };

        accum_k_tile(ba0, bb0, S0);
        accum_k_tile(ba1, bb1, S1);
        accum_k_tile(ba2, bb2, S2);
        accum_k_tile(ba3, bb3, S3);

        simdgroup_store(S0, my_s + 0u, 32u);
        simdgroup_store(S1, my_s + 8u, 32u);
        simdgroup_store(S2, my_s + 16u, 32u);
        simdgroup_store(S3, my_s + 24u, 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            const uint hr = simd;
            const uint c = lane;
            float s = 0.0f;
            MK_UNROLL
            for (uint si = 0u; si < 8u; ++si) s += S_tg[si * 256u + hr * 32u + c];
            const float rm = simd_max(s);
            const float m_old = m_reg;
            const float m_new = fmax(m_old, rm);
            const float pval = fast::exp2(s - m_new);
            P_tg[hr * 32u + c] = pval;
            const float ls = simd_sum(pval);
            const float alpha = (m_old == -INFINITY) ? 0.0f : fast::exp2(m_old - m_new);
            m_reg = m_new;
            l_reg = l_reg * alpha + ls;
            if (c == 0u) alpha_tg[hr] = alpha;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float a0 = alpha_tg[my_row];
        if (a0 != 1.0f) {
            MK_UNROLL
            for (uint d = 0u; d < 4u; ++d) {
                Or[d].thread_elements()[0] *= a0;
                Or[d].thread_elements()[1] *= a0;
            }
        }

        simdgroup_float8x8 P0, P1, P2, P3;
        simdgroup_load(P0, P_tg + 0u, 32u);
        simdgroup_load(P1, P_tg + 8u, 32u);
        simdgroup_load(P2, P_tg + 16u, 32u);
        simdgroup_load(P3, P_tg + 24u, 32u);

        auto accum_v_tile = [&](uint ba, uint bb, thread const simdgroup_float8x8 &Pm) {
            if (bb == ba + 1u && (ba * 4u + 7u < p.capacity)) {
                const ulong base = (ulong(ba * 4u) * p.kv_heads + kvh) * 256u + d0;
                MK_UNROLL
                for (uint d = 0u; d < 4u; ++d) {
                    simdgroup_float8x8 Vm;
                    simdgroup_load(Vm, v_cache + base + d * 8u, p.kv_heads * 256u);
                    simdgroup_multiply_accumulate(Or[d], Pm, Vm, Or[d]);
                }
            } else {
                uint gk = ((kr < 4u) ? ba : bb) * 4u + (kr & 3u);
                if (gk >= p.capacity) gk %= p.capacity;
                const device float4 *vp = reinterpret_cast<const device float4 *>(v_cache + (ulong(gk) * p.kv_heads + kvh) * 256u + d0 + kc);
                threadgroup float4 *dp = reinterpret_cast<threadgroup float4 *>(my_s + kr * 32u + kc);
                dp[0] = vp[0];
                dp[1] = vp[1];
                simdgroup_barrier(mem_flags::mem_threadgroup);
                MK_UNROLL
                for (uint d = 0u; d < 4u; ++d) {
                    simdgroup_float8x8 Vm;
                    simdgroup_load(Vm, my_s + d * 8u, 32u);
                    simdgroup_multiply_accumulate(Or[d], Pm, Vm, Or[d]);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        };

        accum_v_tile(ba0, bb0, P0);
        accum_v_tile(ba1, bb1, P1);
        accum_v_tile(ba2, bb2, P2);
        accum_v_tile(ba3, bb3, P3);
    }

    const uint bi_rem = n_sel & ~7u;
    const uint rem_blk_toks = (n_sel - bi_rem) * 4u;
    const uint rem_toks = rem_blk_toks + partial_len;
    if (rem_toks > 0u) {
        simdgroup_float8x8 St[4];
        for (uint kt = 0u; kt < 4u; ++kt) {
            St[kt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            if (kt * 8u < rem_toks) {
                const uint u = kt * 8u + kr;
                threadgroup float4 *dp = reinterpret_cast<threadgroup float4 *>(my_s + kr * 32u + kc);
                if (u < rem_toks) {
                    uint gk = (u < rem_blk_toks) ? (sel_row[bi_rem + (u >> 2u)] * 4u + (u & 3u)) : (partial_start + (u - rem_blk_toks));
                    if (gk >= p.capacity) gk %= p.capacity;
                    const device float4 *kp = reinterpret_cast<const device float4 *>(k_cache + (ulong(gk) * p.kv_heads + kvh) * 256u + d0 + kc);
                    dp[0] = kp[0];
                    dp[1] = kp[1];
                } else {
                    dp[0] = float4(0.0f);
                    dp[1] = float4(0.0f);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                MK_UNROLL
                for (uint d = 0u; d < 4u; ++d) {
                    simdgroup_float8x8 Km;
                    simdgroup_load(Km, my_s + d * 8u, 32u, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(St[kt], Qr[d], Km, St[kt]);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        for (uint kt = 0u; kt < 4u; ++kt) simdgroup_store(St[kt], my_s + kt * 8u, 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            const uint hr = simd;
            const uint c = lane;
            const bool valid = (c < rem_toks);
            float s = 0.0f;
            MK_UNROLL
            for (uint si = 0u; si < 8u; ++si) s += S_tg[si * 256u + hr * 32u + c];
            s = valid ? s : -INFINITY;
            const float rm = simd_max(s);
            const float m_old = m_reg;
            const float m_new = fmax(m_old, rm);
            const float pval = valid ? fast::exp2(s - m_new) : 0.0f;
            P_tg[hr * 32u + c] = pval;
            const float ls = simd_sum(pval);
            const float alpha = (m_old == -INFINITY) ? 0.0f : fast::exp2(m_old - m_new);
            m_reg = m_new;
            l_reg = l_reg * alpha + ls;
            if (c == 0u) alpha_tg[hr] = alpha;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float a0 = alpha_tg[my_row];
        if (a0 != 1.0f) {
            MK_UNROLL
            for (uint d = 0u; d < 4u; ++d) {
                Or[d].thread_elements()[0] *= a0;
                Or[d].thread_elements()[1] *= a0;
            }
        }

        for (uint kt = 0u; kt < 4u; ++kt) {
            if (kt * 8u < rem_toks) {
                const uint u = kt * 8u + kr;
                threadgroup float4 *dp = reinterpret_cast<threadgroup float4 *>(my_s + kr * 32u + kc);
                if (u < rem_toks) {
                    uint gk = (u < rem_blk_toks) ? (sel_row[bi_rem + (u >> 2u)] * 4u + (u & 3u)) : (partial_start + (u - rem_blk_toks));
                    if (gk >= p.capacity) gk %= p.capacity;
                    const device float4 *vp = reinterpret_cast<const device float4 *>(v_cache + (ulong(gk) * p.kv_heads + kvh) * 256u + d0 + kc);
                    dp[0] = vp[0];
                    dp[1] = vp[1];
                } else {
                    dp[0] = float4(0.0f);
                    dp[1] = float4(0.0f);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                simdgroup_float8x8 Pm;
                simdgroup_load(Pm, P_tg + kt * 8u, 32u);
                MK_UNROLL
                for (uint d = 0u; d < 4u; ++d) {
                    simdgroup_float8x8 Vm;
                    simdgroup_load(Vm, my_s + d * 8u, 32u);
                    simdgroup_multiply_accumulate(Or[d], Pm, Vm, Or[d]);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    if (lane == 0u) alpha_tg[simd] = (l_reg > 0.0f) ? (1.0f / l_reg) : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv0 = alpha_tg[my_row];
    MK_UNROLL
    for (uint d = 0u; d < 4u; ++d) {
        Or[d].thread_elements()[0] *= inv0;
        Or[d].thread_elements()[1] *= inv0;
        simdgroup_store(Or[d], my_s + d * 8u, 32u);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    {
        const uint hr = lane >> 2u;
        const uint c0 = (lane & 3u) * 8u;
        const threadgroup float4 *o4 = reinterpret_cast<const threadgroup float4 *>(my_s + hr * 32u + c0);
        const device float4 *gp4 = reinterpret_cast<const device float4 *>(arena + p.x + ulong(row) * p.xs + ulong(h0 + hr) * 512u + 256u + d0 + c0);
        device float4 *op4 = reinterpret_cast<device float4 *>(arena + p.y + ulong(row) * p.ys + ulong(h0 + hr) * 256u + d0 + c0);
        const float4 g0 = gp4[0], g1 = gp4[1];
        op4[0] = o4[0] * float4(mk_sigmoid(g0.x), mk_sigmoid(g0.y), mk_sigmoid(g0.z), mk_sigmoid(g0.w));
        op4[1] = o4[1] * float4(mk_sigmoid(g1.x), mk_sigmoid(g1.y), mk_sigmoid(g1.z), mk_sigmoid(g1.w));
    }
}

// 4-SIMD D=64/SIMD GQA-8 QSA sparse prefill MMA (5.6 KB TG, D == 256, Hq == 8 * Hkv, compress_ratio == 4).
// Grid: rows * kv_heads * 128, group 128. Buffers: 0=arena, 1=qsa_q, 2=k_cache, 3=v_cache, 4=qsa_sel.
kernel void mk_qsa_attn_sparse_prefill_4s_mma(device float *arena [[buffer(0)]], device const float *qsa_q [[buffer(1)]],
                                              device const float *k_cache [[buffer(2)]], device const float *v_cache [[buffer(3)]],
                                              device const uint *qsa_sel [[buffer(4)]], constant MK &p [[buffer(8)]],
                                              uint tgid [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
                                              uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint ST_LD = 36u;
    constexpr uint SLICE_S = 8u * ST_LD;
    alignas(16) threadgroup float S_tg[4u * SLICE_S];
    alignas(16) threadgroup float P_tg[8u * 32u];
    threadgroup float alpha_tg[8u];

    const uint kvh = tgid / p.rows;
    const uint r = tgid % p.rows;
    if (kvh >= p.kv_heads) return;

    const uint row = p.row0 + r;
    const uint position = p.pos + row;
    const uint h0 = kvh * 8u;
    const uint d0 = simd * 64u;

    const uint n_complete = (position + 1u) / 4u;
    const uint n_sel = min(p.m, n_complete);
    const uint partial_start = n_complete * 4u;
    const uint partial_len = position + 1u - partial_start;
    const device uint *sel_row = qsa_sel + ulong(r) * p.m;

    const uint qid = lane / 4u;
    const uint my_row = (qid & 4u) + (lane / 2u) % 4u;
    const float scale_log2 = p.scale * M_LOG2E_F;

    threadgroup float *my_s = S_tg + simd * SLICE_S;

    simdgroup_float8x8 Qr[8], Or[8];
    MK_UNROLL
    for (uint d = 0u; d < 8u; ++d) {
        simdgroup_load(Qr[d], qsa_q + ulong(r) * (p.heads * 256u) + ulong(h0) * 256u + d0 + d * 8u, 256u);
        Qr[d].thread_elements()[0] *= scale_log2;
        Qr[d].thread_elements()[1] *= scale_log2;
        Or[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    float m_reg[2] = {-INFINITY, -INFINITY};
    float l_reg[2] = {0.0f, 0.0f};
    const uint kr = lane >> 2u, kc = (lane & 3u) << 3u;

    for (uint bi = 0u; bi + 8u <= n_sel; bi += 8u) {
        const uint ba0 = sel_row[bi + 0u], bb0 = sel_row[bi + 1u];
        const uint ba1 = sel_row[bi + 2u], bb1 = sel_row[bi + 3u];
        const uint ba2 = sel_row[bi + 4u], bb2 = sel_row[bi + 5u];
        const uint ba3 = sel_row[bi + 6u], bb3 = sel_row[bi + 7u];

        simdgroup_float8x8 S0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 S1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 S2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 S3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        auto accum_k_tile = [&](uint ba, uint bb, thread simdgroup_float8x8 &Sacc) {
            if (bb == ba + 1u && (ba * 4u + 7u < p.capacity)) {
                const ulong base = (ulong(ba * 4u) * p.kv_heads + kvh) * 256u + d0;
                MK_UNROLL
                for (uint d = 0u; d < 8u; ++d) {
                    simdgroup_float8x8 Km;
                    simdgroup_load(Km, k_cache + base + d * 8u, p.kv_heads * 256u, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(Sacc, Qr[d], Km, Sacc);
                }
            } else {
                uint gk = ((kr < 4u) ? ba : bb) * 4u + (kr & 3u);
                if (gk >= p.capacity) gk %= p.capacity;
                const ulong kb_row = (ulong(gk) * p.kv_heads + kvh) * 256u + d0 + kc;
                MK_UNROLL
                for (uint h2 = 0u; h2 < 2u; ++h2) {
                    const device float4 *kp = reinterpret_cast<const device float4 *>(k_cache + kb_row + h2 * 32u);
                    threadgroup float4 *dp = reinterpret_cast<threadgroup float4 *>(my_s + kr * ST_LD + kc);
                    dp[0] = kp[0];
                    dp[1] = kp[1];
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    MK_UNROLL
                    for (uint d = 0u; d < 4u; ++d) {
                        simdgroup_float8x8 Km;
                        simdgroup_load(Km, my_s + d * 8u, ST_LD, ulong2(0, 0), true);
                        simdgroup_multiply_accumulate(Sacc, Qr[h2 * 4u + d], Km, Sacc);
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        };

        accum_k_tile(ba0, bb0, S0);
        accum_k_tile(ba1, bb1, S1);
        accum_k_tile(ba2, bb2, S2);
        accum_k_tile(ba3, bb3, S3);

        simdgroup_store(S0, my_s + 0u, ST_LD);
        simdgroup_store(S1, my_s + 8u, ST_LD);
        simdgroup_store(S2, my_s + 16u, ST_LD);
        simdgroup_store(S3, my_s + 24u, ST_LD);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        MK_UNROLL
        for (uint pass = 0u; pass < 2u; ++pass) {
            const uint hr = simd + pass * 4u, c = lane;
            float s = 0.0f;
            MK_UNROLL
            for (uint si = 0u; si < 4u; ++si) s += S_tg[si * SLICE_S + hr * ST_LD + c];
            const float rm = simd_max(s);
            const float m_old = m_reg[pass];
            const float m_new = fmax(m_old, rm);
            const float pval = fast::exp2(s - m_new);
            P_tg[hr * 32u + c] = pval;
            const float ls = simd_sum(pval);
            const float alpha = (m_old == -INFINITY) ? 0.0f : fast::exp2(m_old - m_new);
            m_reg[pass] = m_new;
            l_reg[pass] = l_reg[pass] * alpha + ls;
            if (c == 0u) alpha_tg[hr] = alpha;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float a0 = alpha_tg[my_row];
        if (a0 != 1.0f) {
            MK_UNROLL
            for (uint d = 0u; d < 8u; ++d) {
                Or[d].thread_elements()[0] *= a0;
                Or[d].thread_elements()[1] *= a0;
            }
        }

        simdgroup_float8x8 P0, P1, P2, P3;
        simdgroup_load(P0, P_tg + 0u, 32u);
        simdgroup_load(P1, P_tg + 8u, 32u);
        simdgroup_load(P2, P_tg + 16u, 32u);
        simdgroup_load(P3, P_tg + 24u, 32u);

        auto accum_v_tile = [&](uint ba, uint bb, thread const simdgroup_float8x8 &Pm) {
            if (bb == ba + 1u && (ba * 4u + 7u < p.capacity)) {
                const ulong base = (ulong(ba * 4u) * p.kv_heads + kvh) * 256u + d0;
                MK_UNROLL
                for (uint d = 0u; d < 8u; ++d) {
                    simdgroup_float8x8 Vm;
                    simdgroup_load(Vm, v_cache + base + d * 8u, p.kv_heads * 256u);
                    simdgroup_multiply_accumulate(Or[d], Pm, Vm, Or[d]);
                }
            } else {
                uint gv = ((kr < 4u) ? ba : bb) * 4u + (kr & 3u);
                if (gv >= p.capacity) gv %= p.capacity;
                const ulong vb_row = (ulong(gv) * p.kv_heads + kvh) * 256u + d0 + kc;
                MK_UNROLL
                for (uint h2 = 0u; h2 < 2u; ++h2) {
                    const device float4 *vp = reinterpret_cast<const device float4 *>(v_cache + vb_row + h2 * 32u);
                    threadgroup float4 *dp = reinterpret_cast<threadgroup float4 *>(my_s + kr * ST_LD + kc);
                    dp[0] = vp[0];
                    dp[1] = vp[1];
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    MK_UNROLL
                    for (uint d = 0u; d < 4u; ++d) {
                        simdgroup_float8x8 Vm;
                        simdgroup_load(Vm, my_s + d * 8u, ST_LD);
                        simdgroup_multiply_accumulate(Or[h2 * 4u + d], Pm, Vm, Or[h2 * 4u + d]);
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        };

        accum_v_tile(ba0, bb0, P0);
        accum_v_tile(ba1, bb1, P1);
        accum_v_tile(ba2, bb2, P2);
        accum_v_tile(ba3, bb3, P3);
    }

    const uint bi_rem = n_sel & ~7u;
    const uint rem_blk_toks = (n_sel - bi_rem) * 4u;
    const uint rem_toks = rem_blk_toks + partial_len;
    if (rem_toks > 0u) {
        simdgroup_float8x8 St[4];
        for (uint kt = 0u; kt < 4u; ++kt) {
            St[kt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            if (kt * 8u < rem_toks) {
                const uint u = kt * 8u + kr;
                uint gk = 0u;
                const bool u_ok = (u < rem_toks);
                if (u_ok) {
                    gk = (u < rem_blk_toks) ? (sel_row[bi_rem + (u >> 2u)] * 4u + (u & 3u)) : (partial_start + (u - rem_blk_toks));
                    if (gk >= p.capacity) gk %= p.capacity;
                }
                const ulong kb_row = (ulong(gk) * p.kv_heads + kvh) * 256u + d0 + kc;
                MK_UNROLL
                for (uint h2 = 0u; h2 < 2u; ++h2) {
                    threadgroup float4 *dp = reinterpret_cast<threadgroup float4 *>(my_s + kr * ST_LD + kc);
                    if (u_ok) {
                        const device float4 *kp = reinterpret_cast<const device float4 *>(k_cache + kb_row + h2 * 32u);
                        dp[0] = kp[0];
                        dp[1] = kp[1];
                    } else {
                        dp[0] = float4(0.0f);
                        dp[1] = float4(0.0f);
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    MK_UNROLL
                    for (uint d = 0u; d < 4u; ++d) {
                        simdgroup_float8x8 Km;
                        simdgroup_load(Km, my_s + d * 8u, ST_LD, ulong2(0, 0), true);
                        simdgroup_multiply_accumulate(St[kt], Qr[h2 * 4u + d], Km, St[kt]);
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }
        for (uint kt = 0u; kt < 4u; ++kt) simdgroup_store(St[kt], my_s + kt * 8u, ST_LD);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        MK_UNROLL
        for (uint pass = 0u; pass < 2u; ++pass) {
            const uint hr = simd + pass * 4u, c = lane;
            const bool valid = (c < rem_toks);
            float s = 0.0f;
            MK_UNROLL
            for (uint si = 0u; si < 4u; ++si) s += S_tg[si * SLICE_S + hr * ST_LD + c];
            s = valid ? s : -INFINITY;
            const float rm = simd_max(s);
            const float m_old = m_reg[pass];
            const float m_new = fmax(m_old, rm);
            const float pval = valid ? fast::exp2(s - m_new) : 0.0f;
            P_tg[hr * 32u + c] = pval;
            const float ls = simd_sum(pval);
            const float alpha = (m_old == -INFINITY) ? 0.0f : fast::exp2(m_old - m_new);
            m_reg[pass] = m_new;
            l_reg[pass] = l_reg[pass] * alpha + ls;
            if (c == 0u) alpha_tg[hr] = alpha;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float a0 = alpha_tg[my_row];
        if (a0 != 1.0f) {
            MK_UNROLL
            for (uint d = 0u; d < 8u; ++d) {
                Or[d].thread_elements()[0] *= a0;
                Or[d].thread_elements()[1] *= a0;
            }
        }

        for (uint kt = 0u; kt < 4u; ++kt) {
            if (kt * 8u < rem_toks) {
                const uint u = kt * 8u + kr;
                uint gk = 0u;
                const bool u_ok = (u < rem_toks);
                if (u_ok) {
                    gk = (u < rem_blk_toks) ? (sel_row[bi_rem + (u >> 2u)] * 4u + (u & 3u)) : (partial_start + (u - rem_blk_toks));
                    if (gk >= p.capacity) gk %= p.capacity;
                }
                simdgroup_float8x8 Pm;
                simdgroup_load(Pm, P_tg + kt * 8u, 32u);
                const ulong vb_row = (ulong(gk) * p.kv_heads + kvh) * 256u + d0 + kc;
                MK_UNROLL
                for (uint h2 = 0u; h2 < 2u; ++h2) {
                    threadgroup float4 *dp = reinterpret_cast<threadgroup float4 *>(my_s + kr * ST_LD + kc);
                    if (u_ok) {
                        const device float4 *vp = reinterpret_cast<const device float4 *>(v_cache + vb_row + h2 * 32u);
                        dp[0] = vp[0];
                        dp[1] = vp[1];
                    } else {
                        dp[0] = float4(0.0f);
                        dp[1] = float4(0.0f);
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    MK_UNROLL
                    for (uint d = 0u; d < 4u; ++d) {
                        simdgroup_float8x8 Vm;
                        simdgroup_load(Vm, my_s + d * 8u, ST_LD);
                        simdgroup_multiply_accumulate(Or[h2 * 4u + d], Pm, Vm, Or[h2 * 4u + d]);
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }
    }

    if (lane == 0u) {
        alpha_tg[simd] = (l_reg[0] > 0.0f) ? (1.0f / l_reg[0]) : 0.0f;
        alpha_tg[simd + 4u] = (l_reg[1] > 0.0f) ? (1.0f / l_reg[1]) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv0 = alpha_tg[my_row];
    MK_UNROLL
    for (uint h2 = 0u; h2 < 2u; ++h2) {
        MK_UNROLL
        for (uint d = 0u; d < 4u; ++d) {
            const uint idx = h2 * 4u + d;
            Or[idx].thread_elements()[0] *= inv0;
            Or[idx].thread_elements()[1] *= inv0;
            simdgroup_store(Or[idx], my_s + d * 8u, ST_LD);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint hr = lane >> 2u, c0 = (lane & 3u) * 8u;
        const threadgroup float4 *o4 = reinterpret_cast<const threadgroup float4 *>(my_s + hr * ST_LD + c0);
        const device float4 *gp4 = reinterpret_cast<const device float4 *>(arena + p.x + ulong(row) * p.xs + ulong(h0 + hr) * 512u + 256u + d0 + h2 * 32u + c0);
        device float4 *op4 = reinterpret_cast<device float4 *>(arena + p.y + ulong(row) * p.ys + ulong(h0 + hr) * 256u + d0 + h2 * 32u + c0);
        const float4 g0 = gp4[0], g1 = gp4[1];
        op4[0] = o4[0] * float4(mk_sigmoid(g0.x), mk_sigmoid(g0.y), mk_sigmoid(g0.z), mk_sigmoid(g0.w));
        op4[1] = o4[1] * float4(mk_sigmoid(g1.x), mk_sigmoid(g1.y), mk_sigmoid(g1.z), mk_sigmoid(g1.w));
        if (h2 == 0u) simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Striped FP32 9 KB hybrid direct/staged 8-SIMD D-split GQA-8 QSA sparse decode/verify attention (D == 256, Hq == 8 * Hkv, compress_ratio == 4).
// Writes unnormalized O + log_e m_reg + l_reg to `partials` for `mk_qsa_attn_merge`.
// Grid: rows * kv_heads * stripes * 256, group 256. Buffers: 0=qsa_q, 1=k_cache, 2=v_cache, 3=partials, 4=qsa_sel.
kernel void mk_qsa_attn_sparse_striped_mma(device const float *qsa_q [[buffer(0)]], device const float *k_cache [[buffer(1)]],
                                           device const float *v_cache [[buffer(2)]], device float *partials [[buffer(3)]],
                                           device const uint *qsa_sel [[buffer(4)]], constant MK &p [[buffer(8)]],
                                           uint tgid [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]],
                                           uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup float S_tg[8u * 256u];
    alignas(16) threadgroup float P_tg[8u * 32u];
    threadgroup float alpha_tg[8u];

    const uint S = p.taps;
    const uint r = tgid / (p.kv_heads * S);
    const uint rem = tgid % (p.kv_heads * S);
    const uint kvh = rem / S;
    const uint stripe = rem % S;
    if (r >= p.rows) return;

    const uint row = p.row0 + r;
    const uint position = p.pos + row;
    const uint h0 = kvh * 8u;
    const uint d0 = simd * 32u;

    const uint n_complete = (position + 1u) / 4u;
    const uint n_sel = min(p.m, n_complete);
    const uint partial_start = n_complete * 4u;
    const uint partial_len = position + 1u - partial_start;
    const uint n_full_tiles = n_sel >> 3u;
    const device uint *sel_row = qsa_sel + ulong(r) * p.m;

    const uint qid = lane / 4u;
    const uint my_row = (qid & 4u) + (lane / 2u) % 4u;
    const float scale_log2 = p.scale * M_LOG2E_F;

    threadgroup float *my_s = S_tg + simd * 256u;

    simdgroup_float8x8 Qr[4], Or[4];
    MK_UNROLL
    for (uint d = 0u; d < 4u; ++d) {
        simdgroup_load(Qr[d], qsa_q + ulong(r) * (p.heads * 256u) + ulong(h0) * 256u + d0 + d * 8u, 256u);
        Qr[d].thread_elements()[0] *= scale_log2;
        Qr[d].thread_elements()[1] *= scale_log2;
        Or[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    float m_reg = -INFINITY;
    float l_reg = 0.0f;

    const uint kr = lane >> 2u;
    const uint kc = (lane & 3u) << 3u;

    for (uint ti = stripe; ti < n_full_tiles; ti += S) {
        const uint bi = ti * 8u;
        const uint ba0 = sel_row[bi + 0u], bb0 = sel_row[bi + 1u];
        const uint ba1 = sel_row[bi + 2u], bb1 = sel_row[bi + 3u];
        const uint ba2 = sel_row[bi + 4u], bb2 = sel_row[bi + 5u];
        const uint ba3 = sel_row[bi + 6u], bb3 = sel_row[bi + 7u];

        simdgroup_float8x8 S0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 S1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 S2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 S3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        auto accum_k_tile = [&](uint ba, uint bb, thread simdgroup_float8x8 &Sacc) {
            if (bb == ba + 1u && (ba * 4u + 7u < p.capacity)) {
                const ulong base = (ulong(ba * 4u) * p.kv_heads + kvh) * 256u + d0;
                MK_UNROLL
                for (uint d = 0u; d < 4u; ++d) {
                    simdgroup_float8x8 Km;
                    simdgroup_load(Km, k_cache + base + d * 8u, p.kv_heads * 256u, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(Sacc, Qr[d], Km, Sacc);
                }
            } else {
                uint gk = ((kr < 4u) ? ba : bb) * 4u + (kr & 3u);
                if (gk >= p.capacity) gk %= p.capacity;
                const device float4 *kp = reinterpret_cast<const device float4 *>(k_cache + (ulong(gk) * p.kv_heads + kvh) * 256u + d0 + kc);
                threadgroup float4 *dp = reinterpret_cast<threadgroup float4 *>(my_s + kr * 32u + kc);
                dp[0] = kp[0];
                dp[1] = kp[1];
                simdgroup_barrier(mem_flags::mem_threadgroup);
                MK_UNROLL
                for (uint d = 0u; d < 4u; ++d) {
                    simdgroup_float8x8 Km;
                    simdgroup_load(Km, my_s + d * 8u, 32u, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(Sacc, Qr[d], Km, Sacc);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        };

        accum_k_tile(ba0, bb0, S0);
        accum_k_tile(ba1, bb1, S1);
        accum_k_tile(ba2, bb2, S2);
        accum_k_tile(ba3, bb3, S3);

        simdgroup_store(S0, my_s + 0u, 32u);
        simdgroup_store(S1, my_s + 8u, 32u);
        simdgroup_store(S2, my_s + 16u, 32u);
        simdgroup_store(S3, my_s + 24u, 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            const uint hr = simd;
            const uint c = lane;
            float s = 0.0f;
            MK_UNROLL
            for (uint si = 0u; si < 8u; ++si) s += S_tg[si * 256u + hr * 32u + c];
            const float rm = simd_max(s);
            const float m_old = m_reg;
            const float m_new = fmax(m_old, rm);
            const float pval = fast::exp2(s - m_new);
            P_tg[hr * 32u + c] = pval;
            const float ls = simd_sum(pval);
            const float alpha = (m_old == -INFINITY) ? 0.0f : fast::exp2(m_old - m_new);
            m_reg = m_new;
            l_reg = l_reg * alpha + ls;
            if (c == 0u) alpha_tg[hr] = alpha;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float a0 = alpha_tg[my_row];
        if (a0 != 1.0f) {
            MK_UNROLL
            for (uint d = 0u; d < 4u; ++d) {
                Or[d].thread_elements()[0] *= a0;
                Or[d].thread_elements()[1] *= a0;
            }
        }

        simdgroup_float8x8 P0, P1, P2, P3;
        simdgroup_load(P0, P_tg + 0u, 32u);
        simdgroup_load(P1, P_tg + 8u, 32u);
        simdgroup_load(P2, P_tg + 16u, 32u);
        simdgroup_load(P3, P_tg + 24u, 32u);

        auto accum_v_tile = [&](uint ba, uint bb, thread const simdgroup_float8x8 &Pm) {
            if (bb == ba + 1u && (ba * 4u + 7u < p.capacity)) {
                const ulong base = (ulong(ba * 4u) * p.kv_heads + kvh) * 256u + d0;
                MK_UNROLL
                for (uint d = 0u; d < 4u; ++d) {
                    simdgroup_float8x8 Vm;
                    simdgroup_load(Vm, v_cache + base + d * 8u, p.kv_heads * 256u);
                    simdgroup_multiply_accumulate(Or[d], Pm, Vm, Or[d]);
                }
            } else {
                uint gk = ((kr < 4u) ? ba : bb) * 4u + (kr & 3u);
                if (gk >= p.capacity) gk %= p.capacity;
                const device float4 *vp = reinterpret_cast<const device float4 *>(v_cache + (ulong(gk) * p.kv_heads + kvh) * 256u + d0 + kc);
                threadgroup float4 *dp = reinterpret_cast<threadgroup float4 *>(my_s + kr * 32u + kc);
                dp[0] = vp[0];
                dp[1] = vp[1];
                simdgroup_barrier(mem_flags::mem_threadgroup);
                MK_UNROLL
                for (uint d = 0u; d < 4u; ++d) {
                    simdgroup_float8x8 Vm;
                    simdgroup_load(Vm, my_s + d * 8u, 32u);
                    simdgroup_multiply_accumulate(Or[d], Pm, Vm, Or[d]);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        };

        accum_v_tile(ba0, bb0, P0);
        accum_v_tile(ba1, bb1, P1);
        accum_v_tile(ba2, bb2, P2);
        accum_v_tile(ba3, bb3, P3);
    }

    const uint bi_rem = n_sel & ~7u;
    const uint rem_blk_toks = (n_sel - bi_rem) * 4u;
    const uint rem_toks = rem_blk_toks + partial_len;
    if (stripe == (S - 1u) && rem_toks > 0u) {
        simdgroup_float8x8 St[4];
        for (uint kt = 0u; kt < 4u; ++kt) {
            St[kt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            if (kt * 8u < rem_toks) {
                const uint u = kt * 8u + kr;
                threadgroup float4 *dp = reinterpret_cast<threadgroup float4 *>(my_s + kr * 32u + kc);
                if (u < rem_toks) {
                    uint gk = (u < rem_blk_toks) ? (sel_row[bi_rem + (u >> 2u)] * 4u + (u & 3u)) : (partial_start + (u - rem_blk_toks));
                    if (gk >= p.capacity) gk %= p.capacity;
                    const device float4 *kp = reinterpret_cast<const device float4 *>(k_cache + (ulong(gk) * p.kv_heads + kvh) * 256u + d0 + kc);
                    dp[0] = kp[0];
                    dp[1] = kp[1];
                } else {
                    dp[0] = float4(0.0f);
                    dp[1] = float4(0.0f);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                MK_UNROLL
                for (uint d = 0u; d < 4u; ++d) {
                    simdgroup_float8x8 Km;
                    simdgroup_load(Km, my_s + d * 8u, 32u, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(St[kt], Qr[d], Km, St[kt]);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        for (uint kt = 0u; kt < 4u; ++kt) simdgroup_store(St[kt], my_s + kt * 8u, 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            const uint hr = simd;
            const uint c = lane;
            const bool valid = (c < rem_toks);
            float s = 0.0f;
            MK_UNROLL
            for (uint si = 0u; si < 8u; ++si) s += S_tg[si * 256u + hr * 32u + c];
            s = valid ? s : -INFINITY;
            const float rm = simd_max(s);
            const float m_old = m_reg;
            const float m_new = fmax(m_old, rm);
            const float pval = valid ? fast::exp2(s - m_new) : 0.0f;
            P_tg[hr * 32u + c] = pval;
            const float ls = simd_sum(pval);
            const float alpha = (m_old == -INFINITY) ? 0.0f : fast::exp2(m_old - m_new);
            m_reg = m_new;
            l_reg = l_reg * alpha + ls;
            if (c == 0u) alpha_tg[hr] = alpha;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float a0 = alpha_tg[my_row];
        if (a0 != 1.0f) {
            MK_UNROLL
            for (uint d = 0u; d < 4u; ++d) {
                Or[d].thread_elements()[0] *= a0;
                Or[d].thread_elements()[1] *= a0;
            }
        }

        for (uint kt = 0u; kt < 4u; ++kt) {
            if (kt * 8u < rem_toks) {
                const uint u = kt * 8u + kr;
                threadgroup float4 *dp = reinterpret_cast<threadgroup float4 *>(my_s + kr * 32u + kc);
                if (u < rem_toks) {
                    uint gk = (u < rem_blk_toks) ? (sel_row[bi_rem + (u >> 2u)] * 4u + (u & 3u)) : (partial_start + (u - rem_blk_toks));
                    if (gk >= p.capacity) gk %= p.capacity;
                    const device float4 *vp = reinterpret_cast<const device float4 *>(v_cache + (ulong(gk) * p.kv_heads + kvh) * 256u + d0 + kc);
                    dp[0] = vp[0];
                    dp[1] = vp[1];
                } else {
                    dp[0] = float4(0.0f);
                    dp[1] = float4(0.0f);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                simdgroup_float8x8 Pm;
                simdgroup_load(Pm, P_tg + kt * 8u, 32u);
                MK_UNROLL
                for (uint d = 0u; d < 4u; ++d) {
                    simdgroup_float8x8 Vm;
                    simdgroup_load(Vm, my_s + d * 8u, 32u);
                    simdgroup_multiply_accumulate(Or[d], Pm, Vm, Or[d]);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    MK_UNROLL
    for (uint d = 0u; d < 4u; ++d) {
        simdgroup_store(Or[d], my_s + d * 8u, 32u);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    {
        const uint hr = lane >> 2u;
        const uint c0 = (lane & 3u) * 8u;
        const threadgroup float2 *o2 = reinterpret_cast<const threadgroup float2 *>(my_s + hr * 32u + c0);
        device float *dst = partials + ((ulong(r) * p.heads + (h0 + hr)) * S + stripe) * 258u + d0 + c0;
        device float2 *dst2 = reinterpret_cast<device float2 *>(dst);
        dst2[0] = o2[0];
        dst2[1] = o2[1];
        dst2[2] = o2[2];
        dst2[3] = o2[3];
    }
    if (lane == 0u) {
        device float *dst_ml = partials + ((ulong(r) * p.heads + (h0 + simd)) * S + stripe) * 258u;
        dst_ml[256] = (l_reg > 0.0f) ? (m_reg * M_LN2_F) : -INFINITY;
        dst_ml[257] = l_reg;
    }
}

// Striped FP32 9 KB hybrid direct/staged 8-SIMD D-split GQA-8 QSA dense decode/verify attention (D == 256, Hq == 8 * Hkv).
// Writes unnormalized O + log_e m_reg + l_reg to `partials` for `mk_qsa_attn_merge`.
// Grid: rows * kv_heads * stripes * 256, group 256. Buffers: 0=qsa_q, 1=k_cache, 2=v_cache, 3=partials.
kernel void mk_qsa_attn_dense_striped_mma(device const float *qsa_q [[buffer(0)]], device const float *k_cache [[buffer(1)]],
                                          device const float *v_cache [[buffer(2)]], device float *partials [[buffer(3)]],
                                          constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                          uint lid [[thread_position_in_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]],
                                          uint lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup float S_tg[8u * 256u];
    alignas(16) threadgroup float P_tg[8u * 32u];
    threadgroup float alpha_tg[8u];

    const uint S = p.taps;
    const uint r = tgid / (p.kv_heads * S);
    const uint rem = tgid % (p.kv_heads * S);
    const uint kvh = rem / S;
    const uint stripe = rem % S;
    if (r >= p.rows) return;

    const uint row = p.row0 + r;
    const uint position = p.pos + row;
    const uint h0 = kvh * 8u;
    const uint d0 = simd * 32u;

    const uint n_toks = position + 1u;
    const uint n_tiles = (n_toks + 31u) / 32u;

    const uint qid = lane / 4u;
    const uint my_row = (qid & 4u) + (lane / 2u) % 4u;
    const float scale_log2 = p.scale * M_LOG2E_F;

    threadgroup float *my_s = S_tg + simd * 256u;

    simdgroup_float8x8 Qr[4], Or[4];
    MK_UNROLL
    for (uint d = 0u; d < 4u; ++d) {
        simdgroup_load(Qr[d], qsa_q + ulong(r) * (p.heads * 256u) + ulong(h0) * 256u + d0 + d * 8u, 256u);
        Qr[d].thread_elements()[0] *= scale_log2;
        Qr[d].thread_elements()[1] *= scale_log2;
        Or[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    float m_reg = -INFINITY;
    float l_reg = 0.0f;

    const uint kr = lane >> 2u;
    const uint kc = (lane & 3u) << 3u;

    for (uint ti = stripe; ti < n_tiles; ti += S) {
        const uint kb = ti * 32u;
        const uint tile_len = min(32u, n_toks - kb);
        const bool fast_tile = (tile_len == 32u) && (kb + 31u < p.capacity);

        if (fast_tile) {
            simdgroup_float8x8 S0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 S1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 S2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 S3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

            const ulong base0 = (ulong(kb + 0u) * p.kv_heads + kvh) * 256u + d0;
            const ulong base1 = (ulong(kb + 8u) * p.kv_heads + kvh) * 256u + d0;
            const ulong base2 = (ulong(kb + 16u) * p.kv_heads + kvh) * 256u + d0;
            const ulong base3 = (ulong(kb + 24u) * p.kv_heads + kvh) * 256u + d0;

            MK_UNROLL
            for (uint d = 0u; d < 4u; ++d) {
                simdgroup_float8x8 K0, K1, K2, K3;
                simdgroup_load(K0, k_cache + base0 + d * 8u, p.kv_heads * 256u, ulong2(0, 0), true);
                simdgroup_load(K1, k_cache + base1 + d * 8u, p.kv_heads * 256u, ulong2(0, 0), true);
                simdgroup_load(K2, k_cache + base2 + d * 8u, p.kv_heads * 256u, ulong2(0, 0), true);
                simdgroup_load(K3, k_cache + base3 + d * 8u, p.kv_heads * 256u, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(S0, Qr[d], K0, S0);
                simdgroup_multiply_accumulate(S1, Qr[d], K1, S1);
                simdgroup_multiply_accumulate(S2, Qr[d], K2, S2);
                simdgroup_multiply_accumulate(S3, Qr[d], K3, S3);
            }

            simdgroup_store(S0, my_s + 0u, 32u);
            simdgroup_store(S1, my_s + 8u, 32u);
            simdgroup_store(S2, my_s + 16u, 32u);
            simdgroup_store(S3, my_s + 24u, 32u);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            {
                const uint hr = simd;
                const uint c = lane;
                float s = 0.0f;
                MK_UNROLL
                for (uint si = 0u; si < 8u; ++si) s += S_tg[si * 256u + hr * 32u + c];
                const float rm = simd_max(s);
                const float m_old = m_reg;
                const float m_new = fmax(m_old, rm);
                const float pval = fast::exp2(s - m_new);
                P_tg[hr * 32u + c] = pval;
                const float ls = simd_sum(pval);
                const float alpha = (m_old == -INFINITY) ? 0.0f : fast::exp2(m_old - m_new);
                m_reg = m_new;
                l_reg = l_reg * alpha + ls;
                if (c == 0u) alpha_tg[hr] = alpha;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const float a0 = alpha_tg[my_row];
            if (a0 != 1.0f) {
                MK_UNROLL
                for (uint d = 0u; d < 4u; ++d) {
                    Or[d].thread_elements()[0] *= a0;
                    Or[d].thread_elements()[1] *= a0;
                }
            }

            simdgroup_float8x8 P0, P1, P2, P3;
            simdgroup_load(P0, P_tg + 0u, 32u);
            simdgroup_load(P1, P_tg + 8u, 32u);
            simdgroup_load(P2, P_tg + 16u, 32u);
            simdgroup_load(P3, P_tg + 24u, 32u);

            MK_UNROLL
            for (uint d = 0u; d < 4u; ++d) {
                simdgroup_float8x8 V0, V1, V2, V3;
                simdgroup_load(V0, v_cache + base0 + d * 8u, p.kv_heads * 256u);
                simdgroup_load(V1, v_cache + base1 + d * 8u, p.kv_heads * 256u);
                simdgroup_load(V2, v_cache + base2 + d * 8u, p.kv_heads * 256u);
                simdgroup_load(V3, v_cache + base3 + d * 8u, p.kv_heads * 256u);
                simdgroup_multiply_accumulate(Or[d], P0, V0, Or[d]);
                simdgroup_multiply_accumulate(Or[d], P1, V1, Or[d]);
                simdgroup_multiply_accumulate(Or[d], P2, V2, Or[d]);
                simdgroup_multiply_accumulate(Or[d], P3, V3, Or[d]);
            }
        } else {
            simdgroup_float8x8 St[4];
            for (uint kt = 0u; kt < 4u; ++kt) {
                St[kt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                if (kt * 8u < tile_len) {
                    if ((kt + 1u) * 8u <= tile_len && kb + kt * 8u + 7u < p.capacity) {
                        const ulong base = (ulong(kb + kt * 8u) * p.kv_heads + kvh) * 256u + d0;
                        MK_UNROLL
                        for (uint d = 0u; d < 4u; ++d) {
                            simdgroup_float8x8 Km;
                            simdgroup_load(Km, k_cache + base + d * 8u, p.kv_heads * 256u, ulong2(0, 0), true);
                            simdgroup_multiply_accumulate(St[kt], Qr[d], Km, St[kt]);
                        }
                    } else {
                        const uint u = kt * 8u + kr;
                        threadgroup float4 *dp = reinterpret_cast<threadgroup float4 *>(my_s + kr * 32u + kc);
                        if (u < tile_len) {
                            uint gk = kb + u;
                            if (gk >= p.capacity) gk %= p.capacity;
                            const device float4 *kp = reinterpret_cast<const device float4 *>(k_cache + (ulong(gk) * p.kv_heads + kvh) * 256u + d0 + kc);
                            dp[0] = kp[0];
                            dp[1] = kp[1];
                        } else {
                            dp[0] = float4(0.0f);
                            dp[1] = float4(0.0f);
                        }
                        simdgroup_barrier(mem_flags::mem_threadgroup);
                        MK_UNROLL
                        for (uint d = 0u; d < 4u; ++d) {
                            simdgroup_float8x8 Km;
                            simdgroup_load(Km, my_s + d * 8u, 32u, ulong2(0, 0), true);
                            simdgroup_multiply_accumulate(St[kt], Qr[d], Km, St[kt]);
                        }
                        simdgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
            }
            for (uint kt = 0u; kt < 4u; ++kt) simdgroup_store(St[kt], my_s + kt * 8u, 32u);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            {
                const uint hr = simd;
                const uint c = lane;
                const bool valid = (c < tile_len);
                float s = 0.0f;
                MK_UNROLL
                for (uint si = 0u; si < 8u; ++si) s += S_tg[si * 256u + hr * 32u + c];
                s = valid ? s : -INFINITY;
                const float rm = simd_max(s);
                const float m_old = m_reg;
                const float m_new = fmax(m_old, rm);
                const float pval = valid ? fast::exp2(s - m_new) : 0.0f;
                P_tg[hr * 32u + c] = pval;
                const float ls = simd_sum(pval);
                const float alpha = (m_old == -INFINITY) ? 0.0f : fast::exp2(m_old - m_new);
                m_reg = m_new;
                l_reg = l_reg * alpha + ls;
                if (c == 0u) alpha_tg[hr] = alpha;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const float a0 = alpha_tg[my_row];
            if (a0 != 1.0f) {
                MK_UNROLL
                for (uint d = 0u; d < 4u; ++d) {
                    Or[d].thread_elements()[0] *= a0;
                    Or[d].thread_elements()[1] *= a0;
                }
            }

            for (uint kt = 0u; kt < 4u; ++kt) {
                if (kt * 8u < tile_len) {
                    simdgroup_float8x8 Pm;
                    simdgroup_load(Pm, P_tg + kt * 8u, 32u);
                    if ((kt + 1u) * 8u <= tile_len && kb + kt * 8u + 7u < p.capacity) {
                        const ulong base = (ulong(kb + kt * 8u) * p.kv_heads + kvh) * 256u + d0;
                        MK_UNROLL
                        for (uint d = 0u; d < 4u; ++d) {
                            simdgroup_float8x8 Vm;
                            simdgroup_load(Vm, v_cache + base + d * 8u, p.kv_heads * 256u);
                            simdgroup_multiply_accumulate(Or[d], Pm, Vm, Or[d]);
                        }
                    } else {
                        const uint u = kt * 8u + kr;
                        threadgroup float4 *dp = reinterpret_cast<threadgroup float4 *>(my_s + kr * 32u + kc);
                        if (u < tile_len) {
                            uint gk = kb + u;
                            if (gk >= p.capacity) gk %= p.capacity;
                            const device float4 *vp = reinterpret_cast<const device float4 *>(v_cache + (ulong(gk) * p.kv_heads + kvh) * 256u + d0 + kc);
                            dp[0] = vp[0];
                            dp[1] = vp[1];
                        } else {
                            dp[0] = float4(0.0f);
                            dp[1] = float4(0.0f);
                        }
                        simdgroup_barrier(mem_flags::mem_threadgroup);
                        MK_UNROLL
                        for (uint d = 0u; d < 4u; ++d) {
                            simdgroup_float8x8 Vm;
                            simdgroup_load(Vm, my_s + d * 8u, 32u);
                            simdgroup_multiply_accumulate(Or[d], Pm, Vm, Or[d]);
                        }
                        simdgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
            }
        }
    }

    MK_UNROLL
    for (uint d = 0u; d < 4u; ++d) {
        simdgroup_store(Or[d], my_s + d * 8u, 32u);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    {
        const uint hr = lane >> 2u;
        const uint c0 = (lane & 3u) * 8u;
        const threadgroup float2 *o2 = reinterpret_cast<const threadgroup float2 *>(my_s + hr * 32u + c0);
        device float *dst = partials + ((ulong(r) * p.heads + (h0 + hr)) * S + stripe) * 258u + d0 + c0;
        device float2 *dst2 = reinterpret_cast<device float2 *>(dst);
        dst2[0] = o2[0];
        dst2[1] = o2[1];
        dst2[2] = o2[2];
        dst2[3] = o2[3];
    }
    if (lane == 0u) {
        device float *dst_ml = partials + ((ulong(r) * p.heads + (h0 + simd)) * S + stripe) * 258u;
        dst_ml[256] = (l_reg > 0.0f) ? (m_reg * M_LN2_F) : -INFINITY;
        dst_ml[257] = l_reg;
    }
}

// 4-SIMD BM=32, BN=16, BK=64 fused SwiGLU (silu(gate) * up) FP32 MMA prefill reading contiguous x_sorted.
// Grid: dispatch_tiles * ((m + 15) / 16) * 128, group 128. Buffers: 0=g_buf, 1=u_buf, 2=x_sorted, 3=group_buf, 4=arena.
kernel void mk_mlx_moe_gate_up_q4_prefill_sorted_4s(device const uchar *g_buf [[buffer(0)]], device const uchar *u_buf [[buffer(1)]],
                                                   device const float *x_sorted [[buffer(2)]], device const uint *group_buf [[buffer(3)]],
                                                   device float *arena [[buffer(4)]], constant MKX &mx [[buffer(8)]],
                                                   uint tgid [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]],
                                                   uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constant MK &p = mx.p;
    constant MKMat &mg = mx.mat[0];
    constant MKMat &mu = mx.mat[1];
    const uint m = mg.m;
    const uint n_tiles = (m + 15u) / 16u;
    const uint tile_id = tgid / n_tiles;
    const uint y_col = (tgid % n_tiles) * 16u;
    if (tile_id >= group_buf[0] || y_col >= m) return;

    const uint max_tiles = p.pad_k;
    const uint eid = group_buf[1u + tile_id];
    const uint t_start = group_buf[1u + max_tiles + tile_id];
    const uint t_cnt = group_buf[1u + 2u * max_tiles + tile_id];
    if (t_cnt == 0u) return;

    const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;
    const uint is_up = simd >> 1u;
    const uint sm_id = simd & 1u;

    const uint row_groups = p.n / 64u;
    const ulong e_w_bytes = ulong(m) * (p.n / 2u);
    const ulong e_sb_bytes = ulong(m) * row_groups * 2ul;

    const uint qid = lane / 4u;
    const uint sm = (qid & 4u) + (lane / 2u) % 4u;
    const uint sn = (qid & 2u) * 2u + (lane % 2u) * 2u;

    device const float *xa[2];
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i) {
        const uint rl = min(16u * sm_id + 8u * i + sm, t_cnt - 1u);
        xa[i] = x_sorted + ulong(t_start + rl) * p.n + sn;
    }

    const uint sub_tid = lid & 63u;
    const uint which = lid >> 6u;
    device const uchar *buf_w = (which == 0u) ? g_buf : u_buf;
    constant MKMat &mw = (which == 0u) ? mg : mu;
    const ulong w_off = mw.w + ulong(eid) * e_w_bytes;
    const ulong s_off = mw.s + ulong(eid) * e_sb_bytes;
    const ulong b_off = mw.b + ulong(eid) * e_sb_bytes;

    uint row_u[2], col_u[2];
    ulong w_off_r[2], s_off_r[2], b_off_r[2];
    #pragma unroll
    for (uint r = 0u; r < 2u; ++r) {
        const uint c = sub_tid + 64u * r;
        row_u[r] = c / 8u;
        col_u[r] = (c & 7u) * 8u;
        const uint o_safe = min(y_col + row_u[r], m - 1u);
        w_off_r[r] = w_off + ulong(o_safe) * (p.n / 2u) + (col_u[r] / 2u);
        const ulong sb_byte0 = ulong(o_safe) * row_groups * 2ul;
        s_off_r[r] = s_off + sb_byte0;
        b_off_r[r] = b_off + sb_byte0;
    }

    constexpr uint BK = 64u;
    constexpr uint LDW = 68u;
    constexpr uint WTILE = 16u * LDW;
    alignas(16) threadgroup float Ws[2u * WTILE];

    simdgroup_float8x8 C[2][2];
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i)
        for (uint j = 0u; j < 2u; ++j)
            C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint cw[2] = {0u, 0u};
    float sc[2] = {0.0f, 0.0f}, bi[2] = {0.0f, 0.0f};
    auto fetch = [&](uint k0) {
        const ulong wb_k = ulong(k0 / 2u);
        const ulong sbb = ulong(k0 / 64u) * 2ul;
        #pragma unroll
        for (uint r = 0u; r < 2u; ++r) {
            cw[r] = mk_load_u32_any(buf_w, w_off_r[r] + wb_k);
            sc[r] = mk_load_bf16_any(buf_w, s_off_r[r] + sbb);
            bi[r] = mk_load_bf16_any(buf_w, b_off_r[r] + sbb);
        }
    };
    auto store = [&](threadgroup float *wt_base) {
        threadgroup float *wt = wt_base + which * WTILE;
        #pragma unroll
        for (uint r = 0u; r < 2u; ++r) {
            float v[8];
            const float sc_hi = sc[r] * 0.0625f;
            const uint cw_r = cw[r];
            #pragma unroll
            for (uint q = 0u; q < 4u; ++q) {
                const uint byte = cw_r >> (q << 3u);
                v[2u * q] = sc[r] * float(byte & 0x0fu) + bi[r];
                v[2u * q + 1u] = sc_hi * float(byte & 0xf0u) + bi[r];
            }
            threadgroup float4 *d = reinterpret_cast<threadgroup float4 *>(wt + row_u[r] * LDW + col_u[r]);
            d[0] = float4(v[0], v[1], v[2], v[3]);
            d[1] = float4(v[4], v[5], v[6], v[7]);
        }
    };

    fetch(0u);
    for (uint k0 = 0u; k0 < p.n; k0 += BK) {
        store(Ws);
        if (k0 + BK < p.n) fetch(k0 + BK);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const float *wt = Ws + is_up * WTILE;
        #pragma unroll
        for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_float8x8 A[2], B[2];
            #pragma unroll
            for (uint i = 0u; i < 2u; ++i) {
                const float2 av = *reinterpret_cast<const device float2 *>(xa[i] + k0 + kk);
                A[i].thread_elements()[0] = av.x;
                A[i].thread_elements()[1] = av.y;
            }
            #pragma unroll
            for (uint j = 0u; j < 2u; ++j) {
                threadgroup const float *fp = wt + (8u * j + sn) * LDW + kk + sm;
                B[j].thread_elements()[0] = fp[0];
                B[j].thread_elements()[1] = fp[LDW];
            }
            #pragma unroll
            for (uint i = 0u; i < 2u; ++i) {
                simdgroup_multiply_accumulate(C[i][0], A[i], B[0], C[i][0]);
                simdgroup_multiply_accumulate(C[i][1], A[i], B[1], C[i][1]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *g_stg = Ws;
    if (is_up == 0u) {
        #pragma unroll
        for (uint i = 0u; i < 2u; ++i) {
            const uint r_loc = 16u * sm_id + 8u * i + sm;
            #pragma unroll
            for (uint j = 0u; j < 2u; ++j) {
                const uint c_loc = 8u * j + sn;
                *reinterpret_cast<threadgroup float2 *>(g_stg + r_loc * 16u + c_loc) = float2(C[i][j].thread_elements()[0], C[i][j].thread_elements()[1]);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (is_up == 1u) {
        #pragma unroll
        for (uint i = 0u; i < 2u; ++i) {
            const uint rl = 16u * sm_id + 8u * i + sm;
            if (rl < t_cnt) {
                device float *out = arena + p.y + ulong(p.row0) * p.ys + ulong(t_start + rl) * m;
                #pragma unroll
                for (uint j = 0u; j < 2u; ++j) {
                    const uint c_loc = 8u * j + sn;
                    const uint o = y_col + c_loc;
                    const float2 gv = *reinterpret_cast<threadgroup float2 *>(g_stg + rl * 16u + c_loc);
                    const float2 uv = float2(C[i][j].thread_elements()[0], C[i][j].thread_elements()[1]);
                    const float r0 = (gv.x * mk_sigmoid(gv.x)) * uv.x;
                    const float r1 = (gv.y * mk_sigmoid(gv.y)) * uv.y;
                    if (o < m) out[o] = round_out ? mk_bf16(r0) : r0;
                    if (o + 1u < m) out[o + 1u] = round_out ? mk_bf16(r1) : r1;
                }
            }
        }
    }
}

// 4-SIMD (2x2) BM=32, BN=32, BK=32 1-barrier double-buffered fused SwiGLU (silu(gate) * up) FP32 MMA prefill reading contiguous x_sorted.
// Grid: dispatch_tiles * ((m + 31) / 32) * 128, group 128. Buffers: 0=g_buf, 1=u_buf, 2=x_sorted, 3=group_buf, 4=arena.
inline void mk_unpack_u32_f4_sc16(threadgroup float4 *dst, uint w, float sc, float sc16, float bi) {
    dst[0] = float4(fma(float(w & 0xfu), sc, bi), fma(float(w & 0xf0u), sc16, bi),
                    fma(float((w >> 8u) & 0xfu), sc, bi), fma(float((w >> 8u) & 0xf0u), sc16, bi));
    dst[1] = float4(fma(float((w >> 16u) & 0xfu), sc, bi), fma(float((w >> 16u) & 0xf0u), sc16, bi),
                    fma(float((w >> 24u) & 0xfu), sc, bi), fma(float((w >> 24u) & 0xf0u), sc16, bi));
}

kernel void mk_mlx_moe_gate_up_q4_prefill_sorted_bn32(device const uchar *g_buf [[buffer(0)]], device const uchar *u_buf [[buffer(1)]],
                                                     device const float *x_sorted [[buffer(2)]], device const uint *group_buf [[buffer(3)]],
                                                     device float *arena [[buffer(4)]], constant MKX &mx [[buffer(8)]],
                                                     uint tgid [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]],
                                                     uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constant MK &p = mx.p;
    constant MKMat &mg = mx.mat[0];
    constant MKMat &mu = mx.mat[1];
    const uint m = mg.m;
    const uint n_tiles = (m + 31u) / 32u;
    const uint tile_id = tgid / n_tiles;
    const uint y_col = (tgid % n_tiles) * 32u;
    if (tile_id >= group_buf[0] || y_col >= m) return;

    const uint max_tiles = p.pad_k;
    const uint eid = group_buf[1u + tile_id];
    const uint t_start = group_buf[1u + max_tiles + tile_id];
    const uint t_cnt = group_buf[1u + 2u * max_tiles + tile_id];
    if (t_cnt == 0u) return;

    const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;
    const uint sm_id = simd >> 1u;
    const uint sn_id = simd & 1u;
    const uint sn_off = sn_id * 16u;
    const bool active_sm = (sm_id == 0u) || (t_cnt > 16u);
    const bool need_i1 = (t_cnt > 16u * sm_id + 8u);

    const uint row_groups = p.n / 64u;
    const ulong e_w_bytes = ulong(m) * (p.n / 2u);
    const ulong e_sb_bytes = ulong(m) * row_groups * 2ul;

    const uint qid = lane / 4u;
    const uint sm = (qid & 4u) + (lane / 2u) % 4u;
    const uint sn = (qid & 2u) * 2u + (lane % 2u) * 2u;

    device const float *xa[2];
    MK_UNROLL
    for (uint i = 0u; i < 2u; ++i) {
        const uint rl = min(16u * sm_id + 8u * i + sm, t_cnt - 1u);
        xa[i] = x_sorted + ulong(t_start + rl) * p.n + sn;
    }

    const uint row_u = lid >> 2u;
    const uint col_u = (lid & 3u) * 8u;
    const uint o_safe = min(y_col + row_u, m - 1u);
    const ulong gw_r = mg.w + ulong(eid) * e_w_bytes + ulong(o_safe) * (p.n / 2u) + (col_u / 2u);
    const ulong uw_r = mu.w + ulong(eid) * e_w_bytes + ulong(o_safe) * (p.n / 2u) + (col_u / 2u);
    const ulong sb_o = ulong(eid) * e_sb_bytes + ulong(o_safe) * row_groups * 2ul;
    const bool alg = ((gw_r & 3ul) == 0ul);
    const bool alu = ((uw_r & 3ul) == 0ul);
    const bool al_sb = ((mg.s & 1ul) == 0ul) && ((mg.b & 1ul) == 0ul) && ((mu.s & 1ul) == 0ul) && ((mu.b & 1ul) == 0ul);
    const uint lir = lane & 3u;
    const uint r_base = lane & ~3u;

    constexpr uint BK = 32u;
    constexpr uint LDW = 36u;
    constexpr uint WTILE = 32u * LDW;
    alignas(16) threadgroup float Ws[2u * WTILE];

    simdgroup_float8x8 Cg[2][2], Cu[2][2];
    MK_UNROLL
    for (uint i = 0u; i < 2u; ++i)
        MK_UNROLL
        for (uint j = 0u; j < 2u; ++j) {
            Cg[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            Cu[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

    uint cwg = 0u, cwu = 0u;
    float scg = 0.0f, big = 0.0f, scu = 0.0f, biu = 0.0f;
    auto fetch = [&](uint k0) {
        const ulong wb_k = ulong(k0 / 2u);
        cwg = alg ? *reinterpret_cast<const device uint *>(g_buf + gw_r + wb_k) : mk_load_u32_any(g_buf, gw_r + wb_k);
        cwu = alu ? *reinterpret_cast<const device uint *>(u_buf + uw_r + wb_k) : mk_load_u32_any(u_buf, uw_r + wb_k);
        if ((k0 & 32u) == 0u) {
            const ulong sbb = ulong(k0 / 64u) * 2ul;
            device const uchar *sb_buf = (lir < 2u) ? g_buf : u_buf;
            const ulong sb_off = ((lir == 0u) ? mg.s : ((lir == 1u) ? mg.b : ((lir == 2u) ? mu.s : mu.b))) + sb_o + sbb;
            const float sbv = al_sb ? mk_load_bf16_al2(sb_buf, sb_off) : mk_load_bf16_u(sb_buf, sb_off);
            scg = simd_shuffle(sbv, r_base);
            big = simd_shuffle(sbv, r_base + 1u);
            scu = simd_shuffle(sbv, r_base + 2u);
            biu = simd_shuffle(sbv, r_base + 3u);
        }
    };

    fetch(0u);
    for (uint k0 = 0u; k0 < p.n; k0 += BK) {
        {
            float vg[8], vu[8];
            const float sg_hi = scg * 0.0625f;
            const float su_hi = scu * 0.0625f;
            MK_UNROLL
            for (uint q = 0u; q < 4u; ++q) {
                const uint bg = cwg >> (q << 3u);
                const uint bu = cwu >> (q << 3u);
                vg[2u * q] = fma(scg, float(bg & 0x0fu), big);
                vg[2u * q + 1u] = fma(sg_hi, float(bg & 0xf0u), big);
                vu[2u * q] = fma(scu, float(bu & 0x0fu), biu);
                vu[2u * q + 1u] = fma(su_hi, float(bu & 0xf0u), biu);
            }
            threadgroup float4 *dg = reinterpret_cast<threadgroup float4 *>(Ws + row_u * LDW + col_u);
            threadgroup float4 *du = reinterpret_cast<threadgroup float4 *>(Ws + WTILE + row_u * LDW + col_u);
            dg[0] = float4(vg[0], vg[1], vg[2], vg[3]);
            dg[1] = float4(vg[4], vg[5], vg[6], vg[7]);
            du[0] = float4(vu[0], vu[1], vu[2], vu[3]);
            du[1] = float4(vu[4], vu[5], vu[6], vu[7]);
        }
        if (k0 + BK < p.n) fetch(k0 + BK);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active_sm) {
            if (need_i1) {
                MK_UNROLL
                for (uint ui = 0u; ui < 4u; ++ui) {
                    const uint kk = ui * 8u;
                    simdgroup_float8x8 A0, A1, Bg0, Bg1, Bu0, Bu1;
                    {
                        const float2 av = *reinterpret_cast<const device float2 *>(xa[0] + k0 + kk);
                        A0.thread_elements()[0] = av.x;
                        A0.thread_elements()[1] = av.y;
                    }
                    {
                        const float2 av = *reinterpret_cast<const device float2 *>(xa[1] + k0 + kk);
                        A1.thread_elements()[0] = av.x;
                        A1.thread_elements()[1] = av.y;
                    }
                    threadgroup const float *fg0 = Ws + (sn_off + sn) * LDW + kk + sm;
                    threadgroup const float *fg1 = Ws + (sn_off + 8u + sn) * LDW + kk + sm;
                    Bg0.thread_elements()[0] = fg0[0];
                    Bg0.thread_elements()[1] = fg0[LDW];
                    Bg1.thread_elements()[0] = fg1[0];
                    Bg1.thread_elements()[1] = fg1[LDW];
                    simdgroup_multiply_accumulate(Cg[0][0], A0, Bg0, Cg[0][0]);
                    simdgroup_multiply_accumulate(Cg[0][1], A0, Bg1, Cg[0][1]);
                    simdgroup_multiply_accumulate(Cg[1][0], A1, Bg0, Cg[1][0]);
                    simdgroup_multiply_accumulate(Cg[1][1], A1, Bg1, Cg[1][1]);
                    threadgroup const float *fu0 = fg0 + WTILE;
                    threadgroup const float *fu1 = fg1 + WTILE;
                    Bu0.thread_elements()[0] = fu0[0];
                    Bu0.thread_elements()[1] = fu0[LDW];
                    Bu1.thread_elements()[0] = fu1[0];
                    Bu1.thread_elements()[1] = fu1[LDW];
                    simdgroup_multiply_accumulate(Cu[0][0], A0, Bu0, Cu[0][0]);
                    simdgroup_multiply_accumulate(Cu[0][1], A0, Bu1, Cu[0][1]);
                    simdgroup_multiply_accumulate(Cu[1][0], A1, Bu0, Cu[1][0]);
                    simdgroup_multiply_accumulate(Cu[1][1], A1, Bu1, Cu[1][1]);
                }
            } else {
                MK_UNROLL
                for (uint ui = 0u; ui < 4u; ++ui) {
                    const uint kk = ui * 8u;
                    simdgroup_float8x8 A0, Bg0, Bg1, Bu0, Bu1;
                    {
                        const float2 av = *reinterpret_cast<const device float2 *>(xa[0] + k0 + kk);
                        A0.thread_elements()[0] = av.x;
                        A0.thread_elements()[1] = av.y;
                    }
                    threadgroup const float *fg0 = Ws + (sn_off + sn) * LDW + kk + sm;
                    threadgroup const float *fg1 = Ws + (sn_off + 8u + sn) * LDW + kk + sm;
                    Bg0.thread_elements()[0] = fg0[0];
                    Bg0.thread_elements()[1] = fg0[LDW];
                    Bg1.thread_elements()[0] = fg1[0];
                    Bg1.thread_elements()[1] = fg1[LDW];
                    simdgroup_multiply_accumulate(Cg[0][0], A0, Bg0, Cg[0][0]);
                    simdgroup_multiply_accumulate(Cg[0][1], A0, Bg1, Cg[0][1]);
                    threadgroup const float *fu0 = fg0 + WTILE;
                    threadgroup const float *fu1 = fg1 + WTILE;
                    Bu0.thread_elements()[0] = fu0[0];
                    Bu0.thread_elements()[1] = fu0[LDW];
                    Bu1.thread_elements()[0] = fu1[0];
                    Bu1.thread_elements()[1] = fu1[LDW];
                    simdgroup_multiply_accumulate(Cu[0][0], A0, Bu0, Cu[0][0]);
                    simdgroup_multiply_accumulate(Cu[0][1], A0, Bu1, Cu[0][1]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (active_sm) {
        MK_UNROLL
        for (uint i = 0u; i < 2u; ++i) {
            if (i == 1u && !need_i1) break;
            const uint rl = 16u * sm_id + 8u * i + sm;
            if (rl < t_cnt) {
                device float *out = arena + p.y + ulong(p.row0) * p.ys + ulong(t_start + rl) * m;
                MK_UNROLL
                for (uint j = 0u; j < 2u; ++j) {
                    const uint o = y_col + sn_off + 8u * j + sn;
                    const float gx = Cg[i][j].thread_elements()[0], gy = Cg[i][j].thread_elements()[1];
                    const float ux = Cu[i][j].thread_elements()[0], uy = Cu[i][j].thread_elements()[1];
                    const float r0 = (gx * mk_sigmoid(gx)) * ux;
                    const float r1 = (gy * mk_sigmoid(gy)) * uy;
                    if (o < m) out[o] = round_out ? mk_bf16(r0) : r0;
                    if (o + 1u < m) out[o + 1u] = round_out ? mk_bf16(r1) : r1;
                }
            }
        }
    }
}

// 4-SIMD (2x2) BM=32, BN=32, BK=64 FP32 MMA prefill MoE down reading contiguous sorted moe_mid -> moe_down_tmp.
// Grid: dispatch_tiles * ((m + 31) / 32) * 128, group 128. Buffers: 0=dw, 1=ds, 2=db, 3=arena, 4=group_buf, 5=moe_down_tmp.
kernel void mk_mlx_moe_down_q4_prefill_sorted_bn32(device const uchar *dw [[buffer(0)]], device const uchar *ds [[buffer(1)]],
                                                   device const uchar *db [[buffer(2)]], device const float *arena [[buffer(3)]],
                                                   device const uint *group_buf [[buffer(4)]], device float *moe_down_tmp [[buffer(5)]],
                                                   constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                                   uint lid [[thread_position_in_threadgroup]],
                                                   uint simd [[simdgroup_index_in_threadgroup]],
                                                   uint lane [[thread_index_in_simdgroup]]) {
    const uint n_tiles = (p.m + 31u) / 32u;
    const uint tile_id = tgid / n_tiles;
    const uint y_col = (tgid % n_tiles) * 32u;
    if (tile_id >= group_buf[0] || y_col >= p.m) return;

    const uint max_tiles = p.pad_k;
    const uint eid = group_buf[1u + tile_id];
    const uint t_start = group_buf[1u + max_tiles + tile_id];
    const uint t_cnt = group_buf[1u + 2u * max_tiles + tile_id];
    if (t_cnt == 0u) return;

    const uint sm_id = simd >> 1u;
    const uint sn_id = simd & 1u;
    const uint sn_off = sn_id * 16u;
    const bool active_sm = (sm_id == 0u) || (t_cnt > 16u);
    const bool need_i1 = (t_cnt > 16u * sm_id + 8u);

    const uint row_groups = p.n / 64u;
    const ulong e_w_bytes = ulong(p.m) * (p.n / 2u);
    const ulong e_sb_bytes = ulong(p.m) * row_groups * 2ul;

    const ulong w_off = p.w + ulong(eid) * e_w_bytes;
    const ulong s_off = p.s + ulong(eid) * e_sb_bytes;
    const ulong b_off = p.b + ulong(eid) * e_sb_bytes;
    const bool al4 = ((w_off & 3ul) == 0ul);

    const uint qid = lane / 4u;
    const uint sm = (qid & 4u) + (lane / 2u) % 4u;
    const uint sn = (qid & 2u) * 2u + (lane % 2u) * 2u;

    device const float *xa[2];
    MK_UNROLL
    for (uint i = 0u; i < 2u; ++i) {
        const uint rl = min(16u * sm_id + 8u * i + sm, t_cnt - 1u);
        xa[i] = arena + p.x + ulong(p.row0) * p.xs + ulong(t_start + rl) * p.n + sn;
    }

    uint row_u[2], col_u[2];
    ulong dw_off[2], ds_off[2], db_off[2];
    MK_UNROLL
    for (uint r = 0u; r < 2u; ++r) {
        const uint c = lid + 128u * r;
        row_u[r] = c / 8u;
        col_u[r] = (c & 7u) * 8u;
        const uint o_safe = min(y_col + row_u[r], p.m - 1u);
        dw_off[r] = w_off + ulong(o_safe) * (p.n / 2u) + (col_u[r] / 2u);
        const ulong sb_byte0 = ulong(o_safe) * row_groups * 2ul;
        ds_off[r] = s_off + sb_byte0;
        db_off[r] = b_off + sb_byte0;
    }

    const uint lir = lane & 7u;
    const uint r_base = lane & ~7u;
    constexpr uint BK = 64u;
    constexpr uint LDW = 68u;
    alignas(16) threadgroup float Ws[32u * LDW];

    simdgroup_float8x8 C[2][2];
    MK_UNROLL
    for (uint i = 0u; i < 2u; ++i)
        MK_UNROLL
        for (uint j = 0u; j < 2u; ++j)
            C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint cw[2] = {0u, 0u};
    float sc[2] = {0.0f, 0.0f}, bi[2] = {0.0f, 0.0f};
    auto fetch = [&](uint k0) {
        const ulong wb_k = ulong(k0 / 2u);
        const ulong sbb = ulong(k0 / 64u) * 2ul;
        MK_UNROLL
        for (uint r = 0u; r < 2u; ++r) {
            cw[r] = al4 ? *reinterpret_cast<const device uint *>(dw + dw_off[r] + wb_k)
                        : mk_load_u32_any(dw, dw_off[r] + wb_k);
            const float sb_v = (lir < 2u) ? mk_load_bf16_u((lir == 0u) ? ds : db, ((lir == 0u) ? ds_off[r] : db_off[r]) + sbb) : 0.0f;
            sc[r] = simd_shuffle(sb_v, r_base);
            bi[r] = simd_shuffle(sb_v, r_base + 1u);
        }
    };
    auto store = [&](threadgroup float *wt) {
        MK_UNROLL
        for (uint r = 0u; r < 2u; ++r) {
            float v[8];
            const float sc_hi = sc[r] * 0.0625f;
            const uint cw_r = cw[r];
            MK_UNROLL
            for (uint q = 0u; q < 4u; ++q) {
                const uint byte = cw_r >> (q << 3u);
                v[2u * q] = fma(sc[r], float(byte & 0x0fu), bi[r]);
                v[2u * q + 1u] = fma(sc_hi, float(byte & 0xf0u), bi[r]);
            }
            threadgroup float4 *d = reinterpret_cast<threadgroup float4 *>(wt + row_u[r] * LDW + col_u[r]);
            d[0] = float4(v[0], v[1], v[2], v[3]);
            d[1] = float4(v[4], v[5], v[6], v[7]);
        }
    };

    fetch(0u);
    for (uint k0 = 0u; k0 < p.n; k0 += BK) {
        store(Ws);
        if (k0 + BK < p.n) fetch(k0 + BK);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active_sm) {
            if (need_i1) {
                MK_UNROLL
                for (uint kk = 0u; kk < BK; kk += 8u) {
                    simdgroup_float8x8 A0, A1, B0, B1;
                    {
                        const float2 av = *reinterpret_cast<const device float2 *>(xa[0] + k0 + kk);
                        A0.thread_elements()[0] = av.x;
                        A0.thread_elements()[1] = av.y;
                    }
                    {
                        const float2 av = *reinterpret_cast<const device float2 *>(xa[1] + k0 + kk);
                        A1.thread_elements()[0] = av.x;
                        A1.thread_elements()[1] = av.y;
                    }
                    {
                        threadgroup const float *fp = Ws + (sn_off + sn) * LDW + kk + sm;
                        B0.thread_elements()[0] = fp[0];
                        B0.thread_elements()[1] = fp[LDW];
                    }
                    {
                        threadgroup const float *fp = Ws + (sn_off + 8u + sn) * LDW + kk + sm;
                        B1.thread_elements()[0] = fp[0];
                        B1.thread_elements()[1] = fp[LDW];
                    }
                    simdgroup_multiply_accumulate(C[0][0], A0, B0, C[0][0]);
                    simdgroup_multiply_accumulate(C[0][1], A0, B1, C[0][1]);
                    simdgroup_multiply_accumulate(C[1][0], A1, B0, C[1][0]);
                    simdgroup_multiply_accumulate(C[1][1], A1, B1, C[1][1]);
                }
            } else {
                MK_UNROLL
                for (uint kk = 0u; kk < BK; kk += 8u) {
                    simdgroup_float8x8 A0, B0, B1;
                    {
                        const float2 av = *reinterpret_cast<const device float2 *>(xa[0] + k0 + kk);
                        A0.thread_elements()[0] = av.x;
                        A0.thread_elements()[1] = av.y;
                    }
                    {
                        threadgroup const float *fp = Ws + (sn_off + sn) * LDW + kk + sm;
                        B0.thread_elements()[0] = fp[0];
                        B0.thread_elements()[1] = fp[LDW];
                    }
                    {
                        threadgroup const float *fp = Ws + (sn_off + 8u + sn) * LDW + kk + sm;
                        B1.thread_elements()[0] = fp[0];
                        B1.thread_elements()[1] = fp[LDW];
                    }
                    simdgroup_multiply_accumulate(C[0][0], A0, B0, C[0][0]);
                    simdgroup_multiply_accumulate(C[0][1], A0, B1, C[0][1]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const bool even_m = ((p.m & 1u) == 0u);
    if (active_sm) {
        MK_UNROLL
        for (uint i = 0u; i < 2u; ++i) {
            if (i == 1u && !need_i1) break;
            const uint rl = 16u * sm_id + 8u * i + sm;
            if (rl < t_cnt) {
                const uint pair = group_buf[1u + 3u * max_tiles + t_start + rl];
                const uint r_i = pair >> 8u;
                const uint slot_i = pair & 0xffu;
                const uint row_sm = p.row0 + r_i;
                const float rw = arena[p.z + ulong(row_sm) * p.zs + p.heads + slot_i];
                device float *dst = moe_down_tmp + (ulong(r_i) * p.heads + slot_i) * p.m;
                MK_UNROLL
                for (uint j = 0u; j < 2u; ++j) {
                    const uint o = y_col + sn_off + 8u * j + sn;
                    const float2 val = float2(C[i][j].thread_elements()[0] * rw, C[i][j].thread_elements()[1] * rw);
                    if (even_m && (o + 1u < p.m)) {
                        *reinterpret_cast<device float2 *>(dst + o) = val;
                    } else {
                        if (o < p.m) dst[o] = val.x;
                        if (o + 1u < p.m) dst[o + 1u] = val.y;
                    }
                }
            }
        }
    }
}

// 2-SIMD (2x1) BM=32, BN=16, BK=32 double-buffered FP32 MMA prefill MoE down reading contiguous sorted moe_mid -> moe_down_tmp.
// Grid: dispatch_tiles * ((m + 15) / 16) * 64, group 64. Buffers: 0=dw, 1=ds, 2=db, 3=arena, 4=group_buf, 5=moe_down_tmp.
kernel void mk_mlx_moe_down_q4_prefill_sorted_2s_bn16_db(
    device const uchar *dw [[buffer(0)]], device const uchar *ds [[buffer(1)]],
    device const uchar *db [[buffer(2)]], device const float *arena [[buffer(3)]],
    device const uint *group_buf [[buffer(4)]], device float *moe_down_tmp [[buffer(5)]],
    constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint n_tiles = (p.m + 15u) / 16u;
    const uint tile_id = tgid / n_tiles;
    const uint y_col = (tgid % n_tiles) * 16u;
    if (tile_id >= group_buf[0] || y_col >= p.m) return;

    const uint max_tiles = p.pad_k;
    const uint eid = group_buf[1u + tile_id];
    const uint t_start = group_buf[1u + max_tiles + tile_id];
    const uint t_cnt = group_buf[1u + 2u * max_tiles + tile_id];
    if (t_cnt == 0u) return;

    const uint sm_id = simd;
    const bool active_sm = (sm_id == 0u) || (t_cnt > 16u);
    const bool need_i1 = (t_cnt > 16u * sm_id + 8u);

    const uint row_groups = p.n / 64u;
    const ulong e_w_bytes = ulong(p.m) * (p.n / 2u);
    const ulong e_sb_bytes = ulong(p.m) * row_groups * 2ul;
    const ulong w_off = p.w + ulong(eid) * e_w_bytes;
    const ulong s_off = p.s + ulong(eid) * e_sb_bytes;
    const ulong b_off = p.b + ulong(eid) * e_sb_bytes;
    const bool al4 = ((w_off & 3ul) == 0ul);

    const uint qid = lane / 4u;
    const uint sm = (qid & 4u) + (lane / 2u) % 4u;
    const uint sn = (qid & 2u) * 2u + (lane % 2u) * 2u;

    device const float *xa[2];
    MK_UNROLL for (uint i = 0u; i < 2u; ++i) {
        const uint rl = min(16u * sm_id + 8u * i + sm, t_cnt - 1u);
        xa[i] = arena + p.x + ulong(p.row0) * p.xs + ulong(t_start + rl) * p.n + sn;
    }

    const uint row_u = lid >> 2u, col_u = (lid & 3u) * 8u;
    const uint o_safe = min(y_col + row_u, p.m - 1u);
    const ulong dw_off = w_off + ulong(o_safe) * (p.n / 2u) + (col_u / 2u);
    const ulong sb_byte0 = ulong(o_safe) * row_groups * 2ul;
    const ulong ds_off = s_off + sb_byte0;
    const ulong db_off = b_off + sb_byte0;
    const uint lir = lane & 3u, r_base = lane & ~3u;
    const bool al_sb = ((s_off & 1ul) == 0ul) && ((b_off & 1ul) == 0ul);

    constexpr uint BK = 32u, LDW = 36u, WTILE = 16u * LDW;
    alignas(16) threadgroup float Ws[2u * WTILE];

    simdgroup_float8x8 C[2][2];
    MK_UNROLL for (uint i = 0u; i < 2u; ++i)
        MK_UNROLL for (uint j = 0u; j < 2u; ++j)
            C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint cw = 0u;
    float sc = 0.0f, bi = 0.0f;
    auto fetch = [&](uint k0) {
        const ulong wb_k = ulong(k0 / 2u);
        cw = al4 ? *reinterpret_cast<const device uint *>(dw + dw_off + wb_k) : mk_load_u32_any(dw, dw_off + wb_k);
        if ((k0 & 32u) == 0u) {
            const ulong sbb = ulong(k0 / 64u) * 2ul;
            const ulong sb_addr = ((lir == 0u) ? ds_off : db_off) + sbb;
            device const uchar *sb_buf = (lir == 0u) ? ds : db;
            const float sb_v = (lir < 2u) ? (al_sb ? mk_load_bf16_al2(sb_buf, sb_addr) : mk_load_bf16_u(sb_buf, sb_addr)) : 0.0f;
            sc = simd_shuffle(sb_v, r_base);
            bi = simd_shuffle(sb_v, r_base + 1u);
        }
    };
    auto store = [&](threadgroup float *wt) {
        mk_unpack_u32_f4_sc16(reinterpret_cast<threadgroup float4 *>(wt + row_u * LDW + col_u), cw, sc, sc * 0.0625f, bi);
    };

    fetch(0u);
    store(Ws);
    if (BK < p.n) fetch(BK);
    uint buf = 0u;

    for (uint k0 = 0u; k0 < p.n; k0 += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const float *wt = Ws + buf * WTILE;
        if (active_sm) {
            if (need_i1) {
                MK_UNROLL for (uint kk = 0u; kk < BK; kk += 8u) {
                    simdgroup_float8x8 A0, A1, B0, B1;
                    { const float2 av = *reinterpret_cast<const device float2 *>(xa[0] + k0 + kk); A0.thread_elements()[0] = av.x; A0.thread_elements()[1] = av.y; }
                    { const float2 av = *reinterpret_cast<const device float2 *>(xa[1] + k0 + kk); A1.thread_elements()[0] = av.x; A1.thread_elements()[1] = av.y; }
                    { threadgroup const float *fp = wt + sn * LDW + kk + sm; B0.thread_elements()[0] = fp[0]; B0.thread_elements()[1] = fp[LDW]; }
                    { threadgroup const float *fp = wt + (8u + sn) * LDW + kk + sm; B1.thread_elements()[0] = fp[0]; B1.thread_elements()[1] = fp[LDW]; }
                    simdgroup_multiply_accumulate(C[0][0], A0, B0, C[0][0]);
                    simdgroup_multiply_accumulate(C[0][1], A0, B1, C[0][1]);
                    simdgroup_multiply_accumulate(C[1][0], A1, B0, C[1][0]);
                    simdgroup_multiply_accumulate(C[1][1], A1, B1, C[1][1]);
                }
            } else {
                MK_UNROLL for (uint kk = 0u; kk < BK; kk += 8u) {
                    simdgroup_float8x8 A0, B0, B1;
                    { const float2 av = *reinterpret_cast<const device float2 *>(xa[0] + k0 + kk); A0.thread_elements()[0] = av.x; A0.thread_elements()[1] = av.y; }
                    { threadgroup const float *fp = wt + sn * LDW + kk + sm; B0.thread_elements()[0] = fp[0]; B0.thread_elements()[1] = fp[LDW]; }
                    { threadgroup const float *fp = wt + (8u + sn) * LDW + kk + sm; B1.thread_elements()[0] = fp[0]; B1.thread_elements()[1] = fp[LDW]; }
                    simdgroup_multiply_accumulate(C[0][0], A0, B0, C[0][0]);
                    simdgroup_multiply_accumulate(C[0][1], A0, B1, C[0][1]);
                }
            }
        }
        if (k0 + BK < p.n) {
            store(Ws + (1u - buf) * WTILE);
            if (k0 + 2u * BK < p.n) fetch(k0 + 2u * BK);
        }
        buf = 1u - buf;
    }

    const bool even_m = ((p.m & 1u) == 0u);
    if (active_sm) {
        MK_UNROLL for (uint i = 0u; i < 2u; ++i) {
            if (i == 1u && !need_i1) break;
            const uint rl = 16u * sm_id + 8u * i + sm;
            if (rl < t_cnt) {
                const uint pair = group_buf[1u + 3u * max_tiles + t_start + rl];
                const uint r_i = pair >> 8u, slot_i = pair & 0xffu;
                const uint row_sm = p.row0 + r_i;
                const float rw = arena[p.z + ulong(row_sm) * p.zs + p.heads + slot_i];
                device float *dst = moe_down_tmp + (ulong(r_i) * p.heads + slot_i) * p.m;
                MK_UNROLL for (uint j = 0u; j < 2u; ++j) {
                    const uint o = y_col + 8u * j + sn;
                    const float2 val = float2(C[i][j].thread_elements()[0] * rw, C[i][j].thread_elements()[1] * rw);
                    if (even_m && (o + 1u < p.m)) {
                        *reinterpret_cast<device float2 *>(dst + o) = val;
                    } else {
                        if (o < p.m) dst[o] = val.x;
                        if (o + 1u < p.m) dst[o + 1u] = val.y;
                    }
                }
            }
        }
    }
}

// ---- Wave 3 Zero-Shuffle TG-Staged Q4 MMA, Hyper-Fusion, Zero-Spill MoE & GDN Kernels ----

inline void mk_q4_mma_store_tile8(device float *out_base, uint ys, uint row0, uint rows, uint m, uint col0,
                                  uint flags, uint lane, simdgroup_float8x8 C) {
    const uint qid = lane >> 2u;
    const uint sm = (qid & 4u) + ((lane >> 1u) & 3u);
    if (sm >= rows) return;
    const uint sn = ((qid & 2u) << 1u) + ((lane & 1u) << 1u);
    const bool round_out = (flags & MK_ROUND_OUT) != 0u;
    device float *out = out_base + ulong(row0 + sm) * ys;
    const uint o0 = col0 + sn;
    if (o0 < m) out[o0] = round_out ? mk_bf16(C.thread_elements()[0]) : C.thread_elements()[0];
    if (o0 + 1u < m) out[o0 + 1u] = round_out ? mk_bf16(C.thread_elements()[1]) : C.thread_elements()[1];
}

inline void mk_q4_g64_unpack_half_ws(threadgroup float *my_Ws, uint c_load, uint q_half, uint col_l, uint m,
                                      uint2 cw, float sc, float bi) {
    threadgroup float4 *wd = reinterpret_cast<threadgroup float4 *>(my_Ws + c_load * 36u + q_half * 16u);
    if (col_l < m) {
        const uint c0 = cw.x, c1 = cw.y;
        wd[0] = float4(float(c0 & 0xfu), float((c0 >> 4) & 0xfu), float((c0 >> 8) & 0xfu), float((c0 >> 12) & 0xfu)) * sc + bi;
        wd[1] = float4(float((c0 >> 16) & 0xfu), float((c0 >> 20) & 0xfu), float((c0 >> 24) & 0xfu), float((c0 >> 28) & 0xfu)) * sc + bi;
        wd[2] = float4(float(c1 & 0xfu), float((c1 >> 4) & 0xfu), float((c1 >> 8) & 0xfu), float((c1 >> 12) & 0xfu)) * sc + bi;
        wd[3] = float4(float((c1 >> 16) & 0xfu), float((c1 >> 20) & 0xfu), float((c1 >> 24) & 0xfu), float((c1 >> 28) & 0xfu)) * sc + bi;
    } else {
        wd[0] = float4(0.0f);
        wd[1] = float4(0.0f);
        wd[2] = float4(0.0f);
        wd[3] = float4(0.0f);
    }
}

// 4-SIMD TG-staged FP32 MMA core: BN=32 (8 cols/SIMD), BK=64 (1 Q4 g64 group).
// Caller MUST guard at threadgroup level only (never return early on per-SIMD col0 >= m).
inline void mk_q4_g64_tg_mma_bn32_core(
    device const float *arena, uint x_off, uint xs, uint row0, uint rows, uint flags,
    device const uchar *wb, ulong w_off,
    device const uchar *sb, ulong s_off, uint sdtype,
    device const uchar *bb, ulong b_off, uint bdtype,
    uint n, uint m, uint col0, uint simd, uint lane,
    threadgroup float *As, threadgroup float *my_Ws,
    thread simdgroup_float8x8 &C) {
    const uint tid = simd * 32u + lane;
    const uint ar = tid >> 4u;
    const uint ac4 = tid & 15u;
    const uint c_load = lane >> 2u;
    const uint q = lane & 3u;
    const uint col_l = col0 + c_load;
    const bool round_in = (flags & MK_ROUND_BF16) != 0u;
    const ulong row_bytes = ulong(n >> 1u);
    const ulong row_groups = ulong(n >> 6u);
    const device float *x_base = arena + x_off;

    C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint k0 = 0u; k0 < n; k0 += 64u) {
        if (ar < rows) {
            float4 v = *reinterpret_cast<const device float4 *>(x_base + ulong(row0 + ar) * xs + k0 + ac4 * 4u);
            if (round_in) v = float4(mk_bf16(v.x), mk_bf16(v.y), mk_bf16(v.z), mk_bf16(v.w));
            *reinterpret_cast<threadgroup float4 *>(As + ar * 68u + ac4 * 4u) = v;
        } else {
            *reinterpret_cast<threadgroup float4 *>(As + ar * 68u + ac4 * 4u) = float4(0.0f);
        }

        uint2 cw = uint2(0u);
        float sc = 0.0f, bi = 0.0f;
        if (col_l < m) {
            cw = mk_load_u2_any(wb, w_off + ulong(col_l) * row_bytes + ulong(k0 >> 1u) + ulong(q) * 8ul);
            const ulong gr = ulong(col_l) * row_groups + ulong(k0 >> 6u);
            sc = mk_load_sb_any(sb, s_off, sdtype, gr);
            bi = mk_load_sb_any(bb, b_off, bdtype, gr);
        }
        if (q < 2u) {
            mk_q4_g64_unpack_half_ws(my_Ws, c_load, q, col_l, m, cw, sc, bi);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_float8x8 A, B;
            simdgroup_load(A, As + kk, 68u);
            simdgroup_load(B, my_Ws + kk, 36u, ulong2(0), true);
            simdgroup_multiply_accumulate(C, A, B, C);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if (q >= 2u) {
            mk_q4_g64_unpack_half_ws(my_Ws, c_load, q - 2u, col_l, m, cw, sc, bi);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_float8x8 A, B;
            simdgroup_load(A, As + 32u + kk, 68u);
            simdgroup_load(B, my_Ws + kk, 36u, ulong2(0), true);
            simdgroup_multiply_accumulate(C, A, B, C);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// 4-SIMD BN=32 Q4 g64 TG-staged hardware MMA (rows=2..8, n%64==0).
// Grid: ((p.m + 31) / 32) * 128, group 128. Buffers: 0=w, 1=s, 2=b, 3=arena.
kernel void mk_q4_g64_tg_mma_bn32(device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
                                  device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
                                  constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                  uint simd [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup float As[8u * 68u];
    alignas(16) threadgroup float Ws[4u][8u * 36u];
    const uint tile_col0 = tgid * 32u;
    if (tile_col0 >= p.m) return;
    const uint col0 = tile_col0 + simd * 8u;
    const uint rows = min(p.rows, 8u);
    simdgroup_float8x8 C;
    mk_q4_g64_tg_mma_bn32_core(arena, p.x, p.xs, p.row0, rows, p.flags,
                               wb, p.w, sb, p.s, p.sdtype, bb, p.b, p.bdtype,
                               p.n, p.m, col0, simd, lane, As, Ws[simd], C);
    if (col0 < p.m) {
        mk_q4_mma_store_tile8(arena + p.y, p.ys, p.row0, rows, p.m, col0, p.flags, lane, C);
    }
}

// Fused multi-matrix BN=32 Q4 g64 TG-staged hardware MMA (rows=2..8, n%64==0).
// Grid: sum((mat[k].m + 31) / 32) * 128, group 128. Buffers: 0=shared w/s/b buffer, 1=arena.
kernel void mk_q4_g64_tg_mma_multi_bn32(device const uchar *wb [[buffer(0)]], device float *arena [[buffer(1)]],
                                        constant MKX &mx [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                        uint simd [[simdgroup_index_in_threadgroup]],
                                        uint lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup float As[8u * 68u];
    alignas(16) threadgroup float Ws[4u][8u * 36u];
    uint tile = tgid;
    uint mi = 0u;
    for (; mi < mx.count; ++mi) {
        const uint nt = (mx.mat[mi].m + 31u) / 32u;
        if (tile < nt) break;
        tile -= nt;
    }
    if (mi >= mx.count) return;
    constant MKMat &mt = mx.mat[mi];
    const uint tile_col0 = tile * 32u;
    if (tile_col0 >= mt.m) return;
    const uint col0 = tile_col0 + simd * 8u;
    const uint rows = min(mx.p.rows, 8u);
    simdgroup_float8x8 C;
    mk_q4_g64_tg_mma_bn32_core(arena, mx.p.x, mx.p.xs, mx.p.row0, rows, mx.p.flags,
                               wb, mt.w, wb, mt.s, mt.sdtype, wb, mt.b, mt.bdtype,
                               mx.p.n, mt.m, col0, simd, lane, As, Ws[simd], C);
    if (col0 < mt.m) {
        mk_q4_mma_store_tile8(arena + mt.y, mt.ys, mx.p.row0, rows, mt.m, col0, mx.p.flags, lane, C);
    }
}

// 4-SIMD split-K BN=8 Q4 g64 TG-staged hardware MMA (rows=2..8, n%256==0).
// Zero threadgroup barriers inside K loop; only private per-SIMD Ws[4][8*36] + 1 final reduction barrier.
// Grid: ((p.m + 7) / 8) * 128, group 128. Buffers: 0=w, 1=s, 2=b, 3=arena.
kernel void mk_q4_g64_tg_mma_sk4(device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
                                 device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
                                 constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                 uint simd [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    const uint col0 = tgid * 8u;
    if (col0 >= p.m) return;
    const uint rows = min(p.rows, 8u);
    const uint k_chunk = p.n >> 2u;
    const uint k_begin = simd * k_chunk;
    const uint k_end = k_begin + k_chunk;
    const bool round_in = (p.flags & MK_ROUND_BF16) != 0u;
    const ulong row_bytes = ulong(p.n >> 1u);
    const ulong row_groups = ulong(p.n >> 6u);

    alignas(16) threadgroup float Ws[4u][8u * 36u];
    threadgroup float s_out[4u][8u][8u];
    threadgroup float *my_Ws = Ws[simd];

    const uint c_load = lane >> 2u;
    const uint q = lane & 3u;
    const uint col_l = col0 + c_load;
    const uint qid = lane >> 2u;
    const uint sm = (qid & 4u) + ((lane >> 1u) & 3u);
    const uint sn = ((qid & 2u) << 1u) + ((lane & 1u) << 1u);
    const device float *xa = (sm < rows) ? (arena + p.x + ulong(p.row0 + sm) * p.xs + sn) : nullptr;

    simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint k0 = k_begin; k0 < k_end; k0 += 64u) {
        uint2 cw = uint2(0u);
        float sc = 0.0f, bi = 0.0f;
        if (col_l < p.m) {
            cw = mk_load_u2_any(wb, p.w + ulong(col_l) * row_bytes + ulong(k0 >> 1u) + ulong(q) * 8ul);
            const ulong gr = ulong(col_l) * row_groups + ulong(k0 >> 6u);
            sc = mk_load_sb_any(sb, p.s, p.sdtype, gr);
            bi = mk_load_sb_any(bb, p.b, p.bdtype, gr);
        }
        if (q < 2u) {
            mk_q4_g64_unpack_half_ws(my_Ws, c_load, q, col_l, p.m, cw, sc, bi);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_float8x8 A, B;
            float2 av = float2(0.0f);
            if (sm < rows) {
                av = *reinterpret_cast<const device float2 *>(xa + k0 + kk);
                if (round_in) av = float2(mk_bf16(av.x), mk_bf16(av.y));
            }
            A.thread_elements()[0] = av.x;
            A.thread_elements()[1] = av.y;
            simdgroup_load(B, my_Ws + kk, 36u, ulong2(0), true);
            simdgroup_multiply_accumulate(C, A, B, C);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if (q >= 2u) {
            mk_q4_g64_unpack_half_ws(my_Ws, c_load, q - 2u, col_l, p.m, cw, sc, bi);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_float8x8 A, B;
            float2 av = float2(0.0f);
            if (sm < rows) {
                av = *reinterpret_cast<const device float2 *>(xa + k0 + 32u + kk);
                if (round_in) av = float2(mk_bf16(av.x), mk_bf16(av.y));
            }
            A.thread_elements()[0] = av.x;
            A.thread_elements()[1] = av.y;
            simdgroup_load(B, my_Ws + kk, 36u, ulong2(0), true);
            simdgroup_multiply_accumulate(C, A, B, C);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sm < rows) {
        s_out[simd][sm][sn] = C.thread_elements()[0];
        s_out[simd][sm][sn + 1u] = C.thread_elements()[1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd == 0u && sm < rows) {
        const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;
        device float *out = arena + p.y + ulong(p.row0 + sm) * p.ys;
        const uint o0 = col0 + sn;
        if (o0 < p.m) {
            const float v = (s_out[0][sm][sn] + s_out[1][sm][sn]) + (s_out[2][sm][sn] + s_out[3][sm][sn]);
            out[o0] = round_out ? mk_bf16(v) : v;
        }
        if (o0 + 1u < p.m) {
            const float v = (s_out[0][sm][sn + 1u] + s_out[1][sm][sn + 1u]) + (s_out[2][sm][sn + 1u] + s_out[3][sm][sn + 1u]);
            out[o0 + 1u] = round_out ? mk_bf16(v) : v;
        }
    }
}

// Fused GLU Q4 g64 1-SIMD/col streaming uint4 verify (rows=2..8, n%1024==0).
// Grid: ((m + 3) / 4) * 128, group 128. Buffers: 0=shared w/s/b buffer, 1=arena.
kernel void mk_q4_g64_glu_verify_u4(device const uchar *wb [[buffer(0)]], device float *arena [[buffer(1)]],
                                    constant MKX &mx [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                    uint simd [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    constant MK &p = mx.p;
    constant MKMat &mg = mx.mat[0];
    constant MKMat &mu = mx.mat[1];
    const uint m = mg.m;
    const uint orow = tgid * 4u + simd;
    if (orow >= m) return;
    const uint rows = min(p.rows, 8u);
    const bool round_in = (p.flags & MK_ROUND_BF16) != 0u;
    const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;
    const ulong row_bytes = ulong(p.n >> 1u);
    const ulong row_groups = ulong(p.n >> 6u);
    const ulong gr_row = ulong(orow) * row_groups;
    const ulong bo_row = ulong(orow) * row_bytes;
    const device float *base_x = arena + p.x;

    float ga0 = 0.0f, ga1 = 0.0f, ga2 = 0.0f, ga3 = 0.0f, ga4 = 0.0f, ga5 = 0.0f, ga6 = 0.0f, ga7 = 0.0f;
    float ua0 = 0.0f, ua1 = 0.0f, ua2 = 0.0f, ua3 = 0.0f, ua4 = 0.0f, ua5 = 0.0f, ua6 = 0.0f, ua7 = 0.0f;
    for (uint k0 = 0u; k0 < p.n; k0 += 1024u) {
        const uint k_off = k0 + lane * 32u;
        const ulong gr = gr_row + ulong((k0 >> 6u) + (lane >> 1u));
        const ulong bo = bo_row + ulong(k_off >> 1u);
        const uint4 cg = mk_load_u4_any(wb, mg.w + bo);
        const uint4 cu = mk_load_u4_any(wb, mu.w + bo);
        const float gsc = mk_load_sb_any(wb, mg.s, mg.sdtype, gr);
        const float gbi = mk_load_sb_any(wb, mg.b, mg.bdtype, gr);
        const float usc = mk_load_sb_any(wb, mu.s, mu.sdtype, gr);
        const float ubi = mk_load_sb_any(wb, mu.b, mu.bdtype, gr);

        float gd, ud, xsum;
        #define MK_GLU_ROW(r_idx, ga, ua) do { \
            const device float4 *xp4 = reinterpret_cast<const device float4 *>(base_x + ulong(p.row0 + (r_idx)) * p.xs + k_off); \
            mk_q4_dual_dot_cw4_stream(cg, cu, xp4, round_in, gd, ud, xsum); \
            (ga) += gsc * gd + xsum * gbi; \
            (ua) += usc * ud + xsum * ubi; \
        } while (0)
        MK_GLU_ROW(0u, ga0, ua0);
        if (rows > 1u) MK_GLU_ROW(1u, ga1, ua1);
        if (rows > 2u) MK_GLU_ROW(2u, ga2, ua2);
        if (rows > 3u) MK_GLU_ROW(3u, ga3, ua3);
        if (rows > 4u) {
            MK_GLU_ROW(4u, ga4, ua4);
            if (rows > 5u) MK_GLU_ROW(5u, ga5, ua5);
            if (rows > 6u) MK_GLU_ROW(6u, ga6, ua6);
            if (rows > 7u) MK_GLU_ROW(7u, ga7, ua7);
        }
        #undef MK_GLU_ROW
    }

    #define MK_GLU_STORE(r_idx, ga, ua) do { \
        const float va = mk_act(simd_sum(ga), mx.act_a); \
        const float vb = mk_act(simd_sum(ua), mx.act_b); \
        if (lane == 0u) { \
            const float res = (mx.kind == 0u) ? (va + vb) : (va * vb); \
            arena[p.y + ulong(p.row0 + (r_idx)) * p.ys + orow] = round_out ? mk_bf16(res) : res; \
        } \
    } while (0)
    MK_GLU_STORE(0u, ga0, ua0);
    if (rows > 1u) MK_GLU_STORE(1u, ga1, ua1);
    if (rows > 2u) MK_GLU_STORE(2u, ga2, ua2);
    if (rows > 3u) MK_GLU_STORE(3u, ga3, ua3);
    if (rows > 4u) {
        MK_GLU_STORE(4u, ga4, ua4);
        if (rows > 5u) MK_GLU_STORE(5u, ga5, ua5);
        if (rows > 6u) MK_GLU_STORE(6u, ga6, ua6);
        if (rows > 7u) MK_GLU_STORE(7u, ga7, ua7);
    }
    #undef MK_GLU_STORE
}

// High-occupancy zero-loop R=2/SIMD verify kernel for n==512, m>512 (e.g., shared_expert down [2048, 512]).
// Grid: ((p.m + 7) / 8) * 128, group 128. Buffers: 0=w, 1=s, 2=b, 3=arena.
kernel void mk_q4_g64_verify_k512_r2(device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
                                     device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
                                     constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                     uint simd [[simdgroup_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]]) {
    const uint first = tgid * 8u + simd * 2u;
    if (first >= p.m) return;
    const uint rows = min(p.rows, 8u);
    const bool round_in = (p.flags & MK_ROUND_BF16) != 0u;
    const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;
    const bool has_r1 = (first + 1u) < p.m;
    const uint grp = lane >> 2u;

    const ulong bo0 = ulong(first) * 256ul + ulong(lane) * 8ul;
    const ulong gr0 = ulong(first) * 8ul + grp;
    const uint2 cw0 = mk_load_u2_any(wb, p.w + bo0);
    const float sc0 = mk_load_sb_any(sb, p.s, p.sdtype, gr0);
    const float bi0 = mk_load_sb_any(bb, p.b, p.bdtype, gr0);

    uint2 cw1 = uint2(0u);
    float sc1 = 0.0f, bi1 = 0.0f;
    if (has_r1) {
        cw1 = mk_load_u2_any(wb, p.w + bo0 + 256ul);
        sc1 = mk_load_sb_any(sb, p.s, p.sdtype, gr0 + 8ul);
        bi1 = mk_load_sb_any(bb, p.b, p.bdtype, gr0 + 8ul);
    }

    const device float *base_x = arena + p.x + lane * 16u;
    for (uint r = 0u; r < rows; ++r) {
        const device float4 *xp4 = reinterpret_cast<const device float4 *>(base_x + ulong(p.row0 + r) * p.xs);
        float4 x0 = xp4[0], x1 = xp4[1], x2 = xp4[2], x3 = xp4[3];
        if (round_in) {
            x0 = float4(mk_bf16(x0.x), mk_bf16(x0.y), mk_bf16(x0.z), mk_bf16(x0.w));
            x1 = float4(mk_bf16(x1.x), mk_bf16(x1.y), mk_bf16(x1.z), mk_bf16(x1.w));
            x2 = float4(mk_bf16(x2.x), mk_bf16(x2.y), mk_bf16(x2.z), mk_bf16(x2.w));
            x3 = float4(mk_bf16(x3.x), mk_bf16(x3.y), mk_bf16(x3.z), mk_bf16(x3.w));
        }
        const float xsum = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w) +
                           (x2.x + x2.y + x2.z + x2.w) + (x3.x + x3.y + x3.z + x3.w);
        const float tot0 = simd_sum(sc0 * (mk_q4_dot_cw(cw0.x, x0, x1) + mk_q4_dot_cw(cw0.y, x2, x3)) + xsum * bi0);
        if (lane == 0u) arena[p.y + ulong(p.row0 + r) * p.ys + first] = round_out ? mk_bf16(tot0) : tot0;
        if (has_r1) {
            const float tot1 = simd_sum(sc1 * (mk_q4_dot_cw(cw1.x, x0, x1) + mk_q4_dot_cw(cw1.y, x2, x3)) + xsum * bi1);
            if (lane == 0u) arena[p.y + ulong(p.row0 + r) * p.ys + first + 1u] = round_out ? mk_bf16(tot1) : tot1;
        }
    }
}

// 8-SIMD split-K zero-loop 16-byte coalesced Q4 g64 verify kernel (n==8192, m<=512, rows=2..8).
// Optional hyper_low_gate epilogue when p.pad_k != 0 (p.pad_k = low_width, p.heads = streams).
// Grid: p.m * 256, group 256. Buffers: 0=w, 1=s, 2=b, 3=arena.
kernel void mk_q4_g64_verify_sk8_k8192(device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
                                       device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
                                       constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                       uint simd [[simdgroup_index_in_threadgroup]],
                                       uint lane [[thread_index_in_simdgroup]]) {
    const uint col = tgid;
    if (col >= p.m) return;
    const uint rows = min(p.rows, 8u);
    const bool round_in = (p.flags & MK_ROUND_BF16) != 0u;
    const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;
    const uint tid = simd * 32u + lane;
    const uint k_off = tid * 32u;
    const ulong bo = ulong(col) * 4096ul + ulong(k_off >> 1u);
    const ulong gr = ulong(col) * 128ul + ulong(k_off >> 6u);
    const uint4 cw = mk_load_u4_any(wb, p.w + bo);
    const float sc = mk_load_sb_any(sb, p.s, p.sdtype, gr);
    const float bi = mk_load_sb_any(bb, p.b, p.bdtype, gr);
    const device float *base_x = arena + p.x + k_off;

    threadgroup float s_red[8][8];
    #define MK_SK8_ROW(r_idx) do { \
        float xsum = 0.0f; \
        const float d = mk_q4_dot_cw4_stream(cw, reinterpret_cast<const device float4 *>(base_x + ulong(p.row0 + (r_idx)) * p.xs), round_in, xsum); \
        const float sr = simd_sum(sc * d + xsum * bi); \
        if (lane == 0u) s_red[simd][(r_idx)] = sr; \
    } while (0)
    MK_SK8_ROW(0u);
    if (rows > 1u) MK_SK8_ROW(1u);
    if (rows > 2u) MK_SK8_ROW(2u);
    if (rows > 3u) MK_SK8_ROW(3u);
    if (rows > 4u) {
        MK_SK8_ROW(4u);
        if (rows > 5u) MK_SK8_ROW(5u);
        if (rows > 6u) MK_SK8_ROW(6u);
        if (rows > 7u) MK_SK8_ROW(7u);
    }
    #undef MK_SK8_ROW
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd == 0u && lane < rows) {
        float sum = ((s_red[0][lane] + s_red[1][lane]) + (s_red[2][lane] + s_red[3][lane])) +
                    ((s_red[4][lane] + s_red[5][lane]) + (s_red[6][lane] + s_red[7][lane]));
        if (p.pad_k != 0u) {
            const float v = sum / float(p.heads);
            sum = (col < p.pad_k) ? (v * mk_sigmoid(v)) : (2.0f * mk_sigmoid(v));
        }
        arena[p.y + ulong(p.row0 + lane) * p.ys + col] = round_out ? mk_bf16(sum) : sum;
    }
}

// Low-register universal-aligned 4-SIMD split-K Q4 g64 verify (rows=2..8, m<=512, n>=512 & n%512==0).
// Optional hyper_low_gate epilogue when p.pad_k != 0 (p.pad_k = low_width, p.heads = streams).
// Grid: p.m * 128, group 128. Buffers: 0=w, 1=s, 2=b, 3=arena.
kernel void mk_q4_g64_verify_sk4_fast(device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
                                      device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
                                      constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                      uint simd [[simdgroup_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]]) {
    const uint col = tgid;
    if (col >= p.m) return;
    const uint rows = min(p.rows, 8u);
    const ulong row_bytes = ulong(p.n >> 1u);
    const ulong row_groups = ulong(p.n >> 6u);
    const uint k_segs = p.n >> 4u;
    const uint seg_per_simd = k_segs >> 2u;
    const bool round_in = (p.flags & MK_ROUND_BF16) != 0u;
    const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;

    const device float *base_x = arena + p.x;
    auto dot_row = [&](ulong xrow_off, uint seg, uint2 cw, float sc, float bi) -> float {
        const device float4 *rp = reinterpret_cast<const device float4 *>(base_x + xrow_off + ulong(seg) * 16ul);
        float4 xa = rp[0], xb = rp[1];
        if (round_in) {
            xa = float4(mk_bf16(xa.x), mk_bf16(xa.y), mk_bf16(xa.z), mk_bf16(xa.w));
            xb = float4(mk_bf16(xb.x), mk_bf16(xb.y), mk_bf16(xb.z), mk_bf16(xb.w));
        }
        float xsum = (xa.x + xa.y + xa.z + xa.w) + (xb.x + xb.y + xb.z + xb.w);
        float d = mk_q4_dot_cw(cw.x, xa, xb);
        xa = rp[2]; xb = rp[3];
        if (round_in) {
            xa = float4(mk_bf16(xa.x), mk_bf16(xa.y), mk_bf16(xa.z), mk_bf16(xa.w));
            xb = float4(mk_bf16(xb.x), mk_bf16(xb.y), mk_bf16(xb.z), mk_bf16(xb.w));
        }
        xsum += (xa.x + xa.y + xa.z + xa.w) + (xb.x + xb.y + xb.z + xb.w);
        d += mk_q4_dot_cw(cw.y, xa, xb);
        return sc * d + xsum * bi;
    };

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    const uint seg0 = simd * seg_per_simd;
    const uint seg1 = seg0 + seg_per_simd;
    const ulong bo_row = ulong(col) * row_bytes;
    const ulong gr_row = ulong(col) * row_groups;
    for (uint seg = seg0 + lane; seg < seg1; seg += 32u) {
        const uint2 cw = mk_load_u2_any(wb, p.w + bo_row + ulong(seg) * 8ul);
        const ulong gr = gr_row + ulong(seg >> 2u);
        const float sc = mk_load_sb_any(sb, p.s, p.sdtype, gr);
        const float bi = mk_load_sb_any(bb, p.b, p.bdtype, gr);

        a0 += dot_row(ulong(p.row0) * p.xs, seg, cw, sc, bi);
        if (rows > 1u) a1 += dot_row(ulong(p.row0 + 1u) * p.xs, seg, cw, sc, bi);
        if (rows > 2u) a2 += dot_row(ulong(p.row0 + 2u) * p.xs, seg, cw, sc, bi);
        if (rows > 3u) a3 += dot_row(ulong(p.row0 + 3u) * p.xs, seg, cw, sc, bi);
        if (rows > 4u) {
            a4 += dot_row(ulong(p.row0 + 4u) * p.xs, seg, cw, sc, bi);
            if (rows > 5u) a5 += dot_row(ulong(p.row0 + 5u) * p.xs, seg, cw, sc, bi);
            if (rows > 6u) a6 += dot_row(ulong(p.row0 + 6u) * p.xs, seg, cw, sc, bi);
            if (rows > 7u) a7 += dot_row(ulong(p.row0 + 7u) * p.xs, seg, cw, sc, bi);
        }
    }

    threadgroup float s_red[4][8];
    #define MK_SK4_STORE(r_idx, acc) do { \
        const float sr = simd_sum(acc); \
        if (lane == 0u) s_red[simd][(r_idx)] = sr; \
    } while (0)
    MK_SK4_STORE(0u, a0);
    if (rows > 1u) MK_SK4_STORE(1u, a1);
    if (rows > 2u) MK_SK4_STORE(2u, a2);
    if (rows > 3u) MK_SK4_STORE(3u, a3);
    if (rows > 4u) {
        MK_SK4_STORE(4u, a4);
        if (rows > 5u) MK_SK4_STORE(5u, a5);
        if (rows > 6u) MK_SK4_STORE(6u, a6);
        if (rows > 7u) MK_SK4_STORE(7u, a7);
    }
    #undef MK_SK4_STORE
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u && lane < rows) {
        float sum = (s_red[0][lane] + s_red[1][lane]) + (s_red[2][lane] + s_red[3][lane]);
        if (p.pad_k != 0u) {
            const float v = sum / float(p.heads);
            sum = (col < p.pad_k) ? (v * mk_sigmoid(v)) : (2.0f * mk_sigmoid(v));
        }
        arena[p.y + ulong(p.row0 + lane) * p.ys + col] = round_out ? mk_bf16(sum) : sum;
    }
}

// T=1 fused w_down + hyper_low_gate (n >= 512 && n % 512 == 0).
// Grid: p.m * 128, group 128. Buffers: 0=w, 1=s, 2=b, 3=arena. p.pad_k=low_width, p.heads=streams.
kernel void mk_q4_g64_hyper_down_gate_r1(device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
                                         device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
                                         constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                         uint simd [[simdgroup_index_in_threadgroup]],
                                         uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float s_red[4];
    const uint col = tgid;
    if (col >= p.m) return;
    const ulong row_bytes = ulong(p.n >> 1u);
    const ulong row_groups = ulong(p.n >> 6u);
    const uint k_segs = p.n >> 5u;
    const uint seg_per_simd = k_segs >> 2u;
    const bool round_in = (p.flags & MK_ROUND_BF16) != 0u;
    const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;
    const device float *x = arena + p.x + ulong(p.row0) * p.xs;

    float acc = 0.0f;
    const uint seg0 = simd * seg_per_simd;
    const uint seg1 = seg0 + seg_per_simd;
    const ulong bo_row = ulong(col) * row_bytes;
    const ulong gr_row = ulong(col) * row_groups;
    for (uint seg = seg0 + lane; seg < seg1; seg += 32u) {
        const ulong bo = bo_row + ulong(seg) * 16ul;
        const ulong gr = gr_row + ulong(seg >> 1u);
        const uint4 cw = mk_load_u4_any(wb, p.w + bo);
        const float sc = mk_load_sb_any(sb, p.s, p.sdtype, gr);
        const float bi = mk_load_sb_any(bb, p.b, p.bdtype, gr);
        float xsum = 0.0f;
        const float d = mk_q4_dot_cw4_stream(cw, reinterpret_cast<const device float4 *>(x + ulong(seg) * 32ul), round_in, xsum);
        acc += sc * d + xsum * bi;
    }
    acc = simd_sum(acc);
    if (lane == 0u) s_red[simd] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u && lane == 0u) {
        const float sum = (s_red[0] + s_red[1]) + (s_red[2] + s_red[3]);
        const float v = sum / float(p.heads);
        const float res = (col < p.pad_k) ? (v * mk_sigmoid(v)) : (2.0f * mk_sigmoid(v));
        arena[p.y + ulong(p.row0) * p.ys + col] = round_out ? mk_bf16(res) : res;
    }
}

// T=2..8 zero-TG zero-barrier fused w_up + hyper_mix for 4 streams (n%256==0, p.heads==4, w_up=[4*m, n]).
// Grid: ((p.m + 15) / 16) * 128, group 128 (4 channels/SIMD, 8 lanes/channel). Buffers: 0=w, 1=s, 2=b, 3=arena.
kernel void mk_q4_g64_hyper_up_mix_mma(device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
                                       device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
                                       constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                       uint simd [[simdgroup_index_in_threadgroup]],
                                       uint lane [[thread_index_in_simdgroup]]) {
    const uint c = tgid * 16u + simd * 4u + (lane >> 3u);
    if (c >= p.m) return;
    const uint rows = min(p.rows, 8u);
    const uint sub = lane & 7u;
    const bool round_in = (p.flags & MK_ROUND_BF16) != 0u;
    const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;
    const ulong row_bytes = ulong(p.n >> 1u);
    const ulong row_groups = ulong(p.n >> 6u);
    const device float *base_x = arena + p.x;

    float mix0 = 0.0f, mix1 = 0.0f, mix2 = 0.0f, mix3 = 0.0f;
    float mix4 = 0.0f, mix5 = 0.0f, mix6 = 0.0f, mix7 = 0.0f;

    for (uint s = 0u; s < 4u; ++s) {
        const ulong orow = ulong(s) * p.m + c;
        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
        float g4 = 0.0f, g5 = 0.0f, g6 = 0.0f, g7 = 0.0f;
        for (uint k0 = 0u; k0 < p.n; k0 += 256u) {
            const uint k_off = k0 + sub * 32u;
            const ulong bo = orow * row_bytes + ulong(k_off >> 1u);
            const ulong gr = orow * row_groups + ulong((k0 >> 6u) + (sub >> 1u));
            const uint4 cw = mk_load_u4_any(wb, p.w + bo);
            const float sc = mk_load_sb_any(sb, p.s, p.sdtype, gr);
            const float bi = mk_load_sb_any(bb, p.b, p.bdtype, gr);

            #define MK_UPMIX_ROW(r_idx, gacc) do { \
                float xsum = 0.0f; \
                const float d = mk_q4_dot_cw4_stream(cw, reinterpret_cast<const device float4 *>(base_x + ulong(p.row0 + (r_idx)) * p.xs + k_off), round_in, xsum); \
                (gacc) += sc * d + xsum * bi; \
            } while (0)
            MK_UPMIX_ROW(0u, g0);
            if (rows > 1u) MK_UPMIX_ROW(1u, g1);
            if (rows > 2u) MK_UPMIX_ROW(2u, g2);
            if (rows > 3u) MK_UPMIX_ROW(3u, g3);
            if (rows > 4u) {
                MK_UPMIX_ROW(4u, g4);
                if (rows > 5u) MK_UPMIX_ROW(5u, g5);
                if (rows > 6u) MK_UPMIX_ROW(6u, g6);
                if (rows > 7u) MK_UPMIX_ROW(7u, g7);
            }
            #undef MK_UPMIX_ROW
        }
        #define MK_REDUCE8(gval) do { \
            (gval) += simd_shuffle_xor((gval), 4u); \
            (gval) += simd_shuffle_xor((gval), 2u); \
            (gval) += simd_shuffle_xor((gval), 1u); \
        } while (0)
        MK_REDUCE8(g0);
        if (rows > 1u) MK_REDUCE8(g1);
        if (rows > 2u) MK_REDUCE8(g2);
        if (rows > 3u) MK_REDUCE8(g3);
        if (rows > 4u) {
            MK_REDUCE8(g4);
            if (rows > 5u) MK_REDUCE8(g5);
            if (rows > 6u) MK_REDUCE8(g6);
            if (rows > 7u) MK_REDUCE8(g7);
        }
        #undef MK_REDUCE8

        if (sub == 0u) {
            const ulong s_off = ulong(s) * p.m + c;
            mix0 += arena[p.z + ulong(p.row0) * p.zs + s_off] * mk_sigmoid(g0);
            if (rows > 1u) mix1 += arena[p.z + ulong(p.row0 + 1u) * p.zs + s_off] * mk_sigmoid(g1);
            if (rows > 2u) mix2 += arena[p.z + ulong(p.row0 + 2u) * p.zs + s_off] * mk_sigmoid(g2);
            if (rows > 3u) mix3 += arena[p.z + ulong(p.row0 + 3u) * p.zs + s_off] * mk_sigmoid(g3);
            if (rows > 4u) {
                mix4 += arena[p.z + ulong(p.row0 + 4u) * p.zs + s_off] * mk_sigmoid(g4);
                if (rows > 5u) mix5 += arena[p.z + ulong(p.row0 + 5u) * p.zs + s_off] * mk_sigmoid(g5);
                if (rows > 6u) mix6 += arena[p.z + ulong(p.row0 + 6u) * p.zs + s_off] * mk_sigmoid(g6);
                if (rows > 7u) mix7 += arena[p.z + ulong(p.row0 + 7u) * p.zs + s_off] * mk_sigmoid(g7);
            }
        }
    }

    if (sub == 0u) {
        #define MK_STORE_MIX(r_idx, mval) do { \
            const float val = (mval) * 0.25f; \
            arena[p.y + ulong(p.row0 + (r_idx)) * p.ys + c] = round_out ? mk_bf16(val) : val; \
        } while (0)
        MK_STORE_MIX(0u, mix0);
        if (rows > 1u) MK_STORE_MIX(1u, mix1);
        if (rows > 2u) MK_STORE_MIX(2u, mix2);
        if (rows > 3u) MK_STORE_MIX(3u, mix3);
        if (rows > 4u) {
            MK_STORE_MIX(4u, mix4);
            if (rows > 5u) MK_STORE_MIX(5u, mix5);
            if (rows > 6u) MK_STORE_MIX(6u, mix6);
            if (rows > 7u) MK_STORE_MIX(7u, mix7);
        }
        #undef MK_STORE_MIX
    }
}

// T=1 fused w_up + hyper_mix for 4 streams, n==256, w_up=[4*m, 256].
// Grid: ((p.m + 3) / 4) * 128, group 128. Buffers: 0=w, 1=s, 2=b, 3=arena.
kernel void mk_q4_g64_hyper_up_mix_r1(device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
                                      device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
                                      constant MK &p [[buffer(8)]], uint gid [[thread_position_in_grid]],
                                      uint lane [[thread_index_in_simdgroup]]) {
    const uint c = gid / 32u;
    if (c >= p.m) return;
    const bool round_in = (p.flags & MK_ROUND_BF16) != 0u;
    const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;

    const device float4 *xp4 = reinterpret_cast<const device float4 *>(arena + p.x + ulong(p.row0) * p.xs + lane * 8u);
    float4 x0 = xp4[0], x1 = xp4[1];
    if (round_in) {
        x0 = float4(mk_bf16(x0.x), mk_bf16(x0.y), mk_bf16(x0.z), mk_bf16(x0.w));
        x1 = float4(mk_bf16(x1.x), mk_bf16(x1.y), mk_bf16(x1.z), mk_bf16(x1.w));
    }
    const float xsum = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);
    const uint grp = lane >> 3u;
    const ulong n_row_base = p.z + ulong(p.row0) * p.zs + c;

    float mix_acc = 0.0f;
    #pragma unroll
    for (uint s = 0u; s < 4u; ++s) {
        const ulong orow = ulong(s) * p.m + c;
        const ulong wi = orow * 32ul + lane;
        const ulong gi = orow * 4ul + grp;
        const uint cw = mk_load_u32_any(wb, p.w + wi * 4ul);
        const float sc = mk_load_sb_any(sb, p.s, p.sdtype, gi);
        const float bi = mk_load_sb_any(bb, p.b, p.bdtype, gi);
        const float g = simd_sum(sc * mk_q4_dot_cw(cw, x0, x1) + xsum * bi);
        if (lane == 0u) mix_acc += arena[n_row_base + ulong(s) * p.m] * mk_sigmoid(g);
    }
    if (lane == 0u) {
        const float val = mix_acc * 0.25f;
        arena[p.y + ulong(p.row0) * p.ys + c] = round_out ? mk_bf16(val) : val;
    }
}

// Fused hyper_combine (in-place streams += branch * inject) + per-group RMSNorm -> hc_normed.
// p.x/xs=branch, p.y/ys=inject, p.z/zs=streams, p.every/pad_k=hc_normed, p.n=H, p.heads=streams.
// Grid: p.rows * p.heads * tg, group tg. Buffers: 0=norm_w, 1=arena.
kernel void mk_hyper_combine_rmsnorm_vec(device const uchar *w [[buffer(0)]], device float *arena [[buffer(1)]],
                                         constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                         uint lid [[thread_position_in_threadgroup]], uint tg [[threads_per_threadgroup]],
                                         uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[33];
    const uint r = tgid / p.heads;
    const uint s = tgid % p.heads;
    if (r >= p.rows) return;
    const uint row = p.row0 + r;
    const uint n4 = p.n / 4u;
    const float inj = arena[p.y + ulong(row) * p.ys + s];
    device const float4 *bp = reinterpret_cast<const device float4 *>(arena + p.x + ulong(row) * p.xs);
    device float4 *sp = reinterpret_cast<device float4 *>(arena + p.z + ulong(row) * p.zs + ulong(s) * p.n);
    device float4 *yp = reinterpret_cast<device float4 *>(arena + p.every + ulong(row) * p.pad_k + ulong(s) * p.n);

    float4 xv[4];
    float acc = 0.0f;
    for (uint k = 0u; k < 4u; ++k) {
        const uint idx = lid + k * tg;
        float4 v = float4(0.0f);
        if (idx < n4) {
            v = sp[idx] + bp[idx] * inj;
            sp[idx] = v;
        }
        xv[k] = v;
        acc += dot(v, v);
    }
    const uint nsimds = (tg + 31u) / 32u;
    acc = simd_sum(acc);
    if (lane == 0u) partial[simd] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u) {
        const float tot = simd_sum(lane < nsimds ? partial[lane] : 0.0f);
        if (lane == 0u) partial[32] = metal::precise::rsqrt(tot / float(p.n) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = partial[32];
    for (uint k = 0u; k < 4u; ++k) {
        const uint idx = lid + k * tg;
        if (idx >= n4) break;
        float4 v = xv[k] * inv;
        if (p.flags & MK_ROUND_BF16) {
            for (uint j = 0; j < 4u; ++j) v[j] = mk_bf16(v[j]);
        }
        if (p.flags & MK_HAS_WEIGHT) {
            v *= mk_load4(w, p.w, p.dtype, ulong(s) * p.n + ulong(idx) * 4u);
        }
        if (p.flags & MK_ROUND_OUT) {
            for (uint j = 0; j < 4u; ++j) v[j] = mk_bf16(v[j]);
        }
        yp[idx] = v;
    }
}

// 4-op fused shared_gate_add + hyper_combine (in-place streams) + per-group RMSNorm -> hc_normed.
// mx.p: x/xs=routed_out, y/ys=inject, z/zs=streams, every/pad_k=hc_normed, n=H, heads=streams.
// mx.mat[0].y/ys=sh_out, mx.mat[1].y/ys=sh_scalar. Grid: rows * heads * tg, group tg.
kernel void mk_qwen4_shared_combine_rmsnorm_vec(device const uchar *w [[buffer(0)]], device float *arena [[buffer(1)]],
                                                constant MKX &mx [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                                uint lid [[thread_position_in_threadgroup]], uint tg [[threads_per_threadgroup]],
                                                uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constant MK &p = mx.p;
    threadgroup float partial[33];
    const uint r = tgid / p.heads;
    const uint s = tgid % p.heads;
    if (r >= p.rows) return;
    const uint row = p.row0 + r;
    const uint n4 = p.n / 4u;
    const float sh_g = mk_sigmoid(arena[mx.mat[1].y + ulong(row) * mx.mat[1].ys]);
    const float inj = arena[p.y + ulong(row) * p.ys + s];
    device const float4 *op = reinterpret_cast<const device float4 *>(arena + p.x + ulong(row) * p.xs);
    device const float4 *shp = reinterpret_cast<const device float4 *>(arena + mx.mat[0].y + ulong(row) * mx.mat[0].ys);
    device float4 *sp = reinterpret_cast<device float4 *>(arena + p.z + ulong(row) * p.zs + ulong(s) * p.n);
    device float4 *yp = reinterpret_cast<device float4 *>(arena + p.every + ulong(row) * p.pad_k + ulong(s) * p.n);

    float4 xv[4];
    float acc = 0.0f;
    for (uint k = 0u; k < 4u; ++k) {
        const uint idx = lid + k * tg;
        float4 v = float4(0.0f);
        if (idx < n4) {
            const float4 br = op[idx] + shp[idx] * sh_g;
            v = sp[idx] + br * inj;
            sp[idx] = v;
        }
        xv[k] = v;
        acc += dot(v, v);
    }
    const uint nsimds = (tg + 31u) / 32u;
    acc = simd_sum(acc);
    if (lane == 0u) partial[simd] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u) {
        const float tot = simd_sum(lane < nsimds ? partial[lane] : 0.0f);
        if (lane == 0u) partial[32] = metal::precise::rsqrt(tot / float(p.n) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = partial[32];
    for (uint k = 0u; k < 4u; ++k) {
        const uint idx = lid + k * tg;
        if (idx >= n4) break;
        float4 v = xv[k] * inv;
        if (p.flags & MK_ROUND_BF16) {
            for (uint j = 0; j < 4u; ++j) v[j] = mk_bf16(v[j]);
        }
        if (p.flags & MK_HAS_WEIGHT) {
            v *= mk_load4(w, p.w, p.dtype, ulong(s) * p.n + ulong(idx) * 4u);
        }
        if (p.flags & MK_ROUND_OUT) {
            for (uint j = 0; j < 4u; ++j) v[j] = mk_bf16(v[j]);
        }
        yp[idx] = v;
    }
}

// Register-only top-k softmax routing + group_routes for rows=2..8, p.n <= 256, p.m <= 16, p.rows * p.m <= 128.
// Grid: 256, group 256. Buffers: 0=arena, 1=group_buf.
kernel void mk_route_topk_softmax_group(device float *arena [[buffer(0)]], device uint *group_buf [[buffer(1)]],
                                        constant MK &p [[buffer(8)]], uint lid [[thread_position_in_threadgroup]],
                                        uint simd [[simdgroup_index_in_threadgroup]],
                                        uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint tg_eid[128];
    threadgroup uint tg_pair[128];
    threadgroup uint s_eid[128];
    threadgroup uint s_pair[128];

    if (simd < p.rows) {
        const uint row = p.row0 + simd;
        const uint eid = mk_topk_softmax_simd_reg(
            arena + p.x + ulong(row) * p.xs, p.n, p.m,
            arena + p.y + ulong(row) * p.ys, lane);
        if (lane < p.m) {
            const uint pidx = simd * p.m + lane;
            if (pidx < 128u) {
                tg_eid[pidx] = (eid < p.n) ? eid : 0xffffffffu;
                tg_pair[pidx] = (simd << 8u) | lane;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint n_pairs = min(p.rows * p.m, 128u);
    if (lid < n_pairs) {
        const uint my_e = tg_eid[lid];
        uint rank = 0u;
        for (uint j = 0u; j < n_pairs; ++j) {
            const uint oe = tg_eid[j];
            if (oe < my_e || (oe == my_e && j < lid)) ++rank;
        }
        s_eid[rank] = my_e;
        s_pair[rank] = tg_pair[lid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lid == 0u) {
        uint uc = 0u, valid = 0u, prev = 0xffffffffu;
        for (uint i = 0u; i < n_pairs; ++i) {
            const uint e = s_eid[i];
            if (e == 0xffffffffu) break;
            group_buf[258u + valid] = s_pair[i];
            if (e != prev) {
                group_buf[1u + uc] = e;
                group_buf[129u + uc] = valid;
                prev = e;
                ++uc;
            }
            ++valid;
        }
        group_buf[129u + uc] = valid;
        group_buf[0] = uc;
    }
}

// Low-register universal-aligned grouped T=2..8 MoE gate+up+SwiGLU for n==2048, group==64, bf16 s/b.
// Grid: max_pairs * ((p.m + 7) / 8) * 128, group 128. Buffers: 0..5=weights/sb, 6=arena, 7=group_buf.
kernel void mk_mlx_moe_gate_up_q4_grouped_v2(device const uchar *gw [[buffer(0)]], device const uchar *gs [[buffer(1)]],
                                             device const uchar *gb [[buffer(2)]], device const uchar *uw [[buffer(3)]],
                                             device const uchar *us [[buffer(4)]], device const uchar *ub [[buffer(5)]],
                                             device float *arena [[buffer(6)]], device const uint *group_buf [[buffer(7)]],
                                             constant MKX &mx [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                             uint simd [[simdgroup_index_in_threadgroup]],
                                             uint lane [[thread_index_in_simdgroup]]) {
    constant MK &p = mx.p;
    const uint tg_r_tiles = (p.m + 7u) / 8u;
    const uint uid = tgid / tg_r_tiles;
    const uint first = (tgid % tg_r_tiles) * 8u + simd * 2u;
    if (uid >= group_buf[0] || first >= p.m) return;
    const uint eid = group_buf[1u + uid];
    const uint b_start = group_buf[129u + uid];
    const uint b_end = group_buf[129u + uid + 1u];
    const uint b_cnt = b_end - b_start;
    if (b_cnt == 0u) return;

    const ulong row_bytes = 1024ul;
    const ulong row_groups = 32ul;
    const ulong e_sb_bytes = ulong(p.m) * row_groups * 2ul;
    const ulong gw_off = mx.mat[0].w + ulong(eid) * (ulong(p.m) * row_bytes);
    const ulong gs_off = mx.mat[0].s + ulong(eid) * e_sb_bytes;
    const ulong gb_off = mx.mat[0].b + ulong(eid) * e_sb_bytes;
    const ulong uw_off = mx.mat[1].w + ulong(eid) * (ulong(p.m) * row_bytes);
    const ulong us_off = mx.mat[1].s + ulong(eid) * e_sb_bytes;
    const ulong ub_off = mx.mat[1].b + ulong(eid) * e_sb_bytes;
    const bool round_in = (p.flags & MK_ROUND_BF16) != 0u;

    if (b_cnt == 1u) {
        const uint pair = group_buf[258u + b_start];
        const uint r = pair >> 8u;
        const uint slot = pair & 0xffu;
        const uint row = p.row0 + r;
        const device float *x = arena + p.x + ulong(row) * p.xs;
        device float *out = arena + p.y + ulong(row) * p.ys + ulong(slot) * p.m;

        for (uint rr = 0u; rr < 2u; ++rr) {
            const uint orow = first + rr;
            if (orow >= p.m) break;
            float ga = 0.0f, ua = 0.0f;
            const ulong gr_base = ulong(orow) * row_groups;
            const ulong bo_base = ulong(orow) * row_bytes;
            for (uint k_blk = 0u; k_blk < 2u; ++k_blk) {
                const ulong gr = gr_base + ulong(k_blk * 16u + (lane >> 1u));
                const ulong bo = bo_base + ulong(k_blk) * 512ul + ulong(lane) * 16ul;
                const float gsc = mk_load_bf16_any(gs, gs_off + gr * 2ul);
                const float gbi = mk_load_bf16_any(gb, gb_off + gr * 2ul);
                const float usc = mk_load_bf16_any(us, us_off + gr * 2ul);
                const float ubi = mk_load_bf16_any(ub, ub_off + gr * 2ul);
                const uint4 cg = mk_load_u4_any(gw, gw_off + bo);
                const uint4 cu = mk_load_u4_any(uw, uw_off + bo);
                float gd = 0.0f, ud = 0.0f, xsum = 0.0f;
                mk_q4_dual_dot_cw4_stream(cg, cu, reinterpret_cast<const device float4 *>(x + k_blk * 1024u + lane * 32u), round_in, gd, ud, xsum);
                ga += gsc * gd + xsum * gbi;
                ua += usc * ud + xsum * ubi;
            }
            const float gv = simd_sum(ga);
            const float uv = simd_sum(ua);
            if (lane == 0u) out[orow] = (gv * mk_sigmoid(gv)) * uv;
        }
        return;
    }

    for (uint rr = 0u; rr < 2u; ++rr) {
        const uint orow = first + rr;
        if (orow >= p.m) break;
        const ulong gr_base = ulong(orow) * row_groups;
        const ulong bo_base = ulong(orow) * row_bytes;
        for (uint ch = 0u; ch < b_cnt; ch += 4u) {
            const uint cnt = min(4u, b_cnt - ch);
            const uint p0 = group_buf[258u + b_start + ch];
            const uint p1 = (cnt > 1u) ? group_buf[258u + b_start + ch + 1u] : p0;
            const uint p2 = (cnt > 2u) ? group_buf[258u + b_start + ch + 2u] : p0;
            const uint p3 = (cnt > 3u) ? group_buf[258u + b_start + ch + 3u] : p0;
            const uint r0 = p.row0 + (p0 >> 8u), s0 = p0 & 0xffu;
            const uint r1 = p.row0 + (p1 >> 8u), s1 = p1 & 0xffu;
            const uint r2 = p.row0 + (p2 >> 8u), s2 = p2 & 0xffu;
            const uint r3 = p.row0 + (p3 >> 8u), s3 = p3 & 0xffu;

            float ga0 = 0.0f, ga1 = 0.0f, ga2 = 0.0f, ga3 = 0.0f;
            float ua0 = 0.0f, ua1 = 0.0f, ua2 = 0.0f, ua3 = 0.0f;
            for (uint k_blk = 0u; k_blk < 2u; ++k_blk) {
                const uint k_off = k_blk * 1024u + lane * 32u;
                const ulong gr = gr_base + ulong(k_blk * 16u + (lane >> 1u));
                const ulong bo = bo_base + ulong(k_blk) * 512ul + ulong(lane) * 16ul;
                const float gsc = mk_load_bf16_any(gs, gs_off + gr * 2ul);
                const float gbi = mk_load_bf16_any(gb, gb_off + gr * 2ul);
                const float usc = mk_load_bf16_any(us, us_off + gr * 2ul);
                const float ubi = mk_load_bf16_any(ub, ub_off + gr * 2ul);
                const uint4 cg = mk_load_u4_any(gw, gw_off + bo);
                const uint4 cu = mk_load_u4_any(uw, uw_off + bo);

                float gd = 0.0f, ud = 0.0f, xsum = 0.0f;
                mk_q4_dual_dot_cw4_stream(cg, cu, reinterpret_cast<const device float4 *>(arena + p.x + ulong(r0) * p.xs + k_off), round_in, gd, ud, xsum);
                ga0 += gsc * gd + xsum * gbi;
                ua0 += usc * ud + xsum * ubi;

                if (cnt > 1u) {
                    mk_q4_dual_dot_cw4_stream(cg, cu, reinterpret_cast<const device float4 *>(arena + p.x + ulong(r1) * p.xs + k_off), round_in, gd, ud, xsum);
                    ga1 += gsc * gd + xsum * gbi;
                    ua1 += usc * ud + xsum * ubi;
                }
                if (cnt > 2u) {
                    mk_q4_dual_dot_cw4_stream(cg, cu, reinterpret_cast<const device float4 *>(arena + p.x + ulong(r2) * p.xs + k_off), round_in, gd, ud, xsum);
                    ga2 += gsc * gd + xsum * gbi;
                    ua2 += usc * ud + xsum * ubi;
                }
                if (cnt > 3u) {
                    mk_q4_dual_dot_cw4_stream(cg, cu, reinterpret_cast<const device float4 *>(arena + p.x + ulong(r3) * p.xs + k_off), round_in, gd, ud, xsum);
                    ga3 += gsc * gd + xsum * gbi;
                    ua3 += usc * ud + xsum * ubi;
                }
            }

            const float gv0 = simd_sum(ga0), uv0 = simd_sum(ua0);
            if (lane == 0u) arena[p.y + ulong(r0) * p.ys + ulong(s0) * p.m + orow] = (gv0 * mk_sigmoid(gv0)) * uv0;
            if (cnt > 1u) {
                const float gv1 = simd_sum(ga1), uv1 = simd_sum(ua1);
                if (lane == 0u) arena[p.y + ulong(r1) * p.ys + ulong(s1) * p.m + orow] = (gv1 * mk_sigmoid(gv1)) * uv1;
            }
            if (cnt > 2u) {
                const float gv2 = simd_sum(ga2), uv2 = simd_sum(ua2);
                if (lane == 0u) arena[p.y + ulong(r2) * p.ys + ulong(s2) * p.m + orow] = (gv2 * mk_sigmoid(gv2)) * uv2;
            }
            if (cnt > 3u) {
                const float gv3 = simd_sum(ga3), uv3 = simd_sum(ua3);
                if (lane == 0u) arena[p.y + ulong(r3) * p.ys + ulong(s3) * p.m + orow] = (gv3 * mk_sigmoid(gv3)) * uv3;
            }
        }
    }
}

// Universal-aligned coalesced grouped T=2..8 MoE down for n==512, group==64, bf16 s/b.
// Grid: max_pairs * ((p.m + 15) / 16) * 128, group 128. Buffers: 0=dw, 1=ds, 2=db, 3=arena, 4=group_buf, 5=moe_down_tmp.
kernel void mk_mlx_moe_down_q4_grouped_v2(device const uchar *dw [[buffer(0)]], device const uchar *ds [[buffer(1)]],
                                          device const uchar *db [[buffer(2)]], device const float *arena [[buffer(3)]],
                                          device const uint *group_buf [[buffer(4)]], device float *moe_down_tmp [[buffer(5)]],
                                          constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                          uint simd [[simdgroup_index_in_threadgroup]],
                                          uint lane [[thread_index_in_simdgroup]]) {
    const uint tg_r_tiles = (p.m + 15u) / 16u;
    const uint uid = tgid / tg_r_tiles;
    const uint first = (tgid % tg_r_tiles) * 16u + simd * 4u;
    if (uid >= group_buf[0] || first >= p.m) return;
    const uint eid = group_buf[1u + uid];
    const uint b_start = group_buf[129u + uid];
    const uint b_end = group_buf[129u + uid + 1u];
    const uint b_cnt = b_end - b_start;
    if (b_cnt == 0u) return;

    const ulong e_w_bytes = ulong(p.m) * 256ul;
    const ulong e_sb_bytes = ulong(p.m) * 16ul;
    const ulong w_off = p.w + ulong(eid) * e_w_bytes;
    const ulong s_off = p.s + ulong(eid) * e_sb_bytes;
    const ulong b_off = p.b + ulong(eid) * e_sb_bytes;
    const uint gr_lane = lane >> 2u;

    if (b_cnt == 1u) {
        const uint pair = group_buf[258u + b_start];
        const uint r = pair >> 8u;
        const uint slot = pair & 0xffu;
        const uint row = p.row0 + r;
        const device float4 *xp4 = reinterpret_cast<const device float4 *>(
            arena + p.x + ulong(row) * p.xs + ulong(slot) * 512u + lane * 16u);
        const float4 x0 = xp4[0], x1 = xp4[1], x2 = xp4[2], x3 = xp4[3];
        const float xsum = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w) +
                           (x2.x + x2.y + x2.z + x2.w) + (x3.x + x3.y + x3.z + x3.w);
        const float rw = (lane == 0u) ? arena[p.z + ulong(row) * p.zs + p.heads + slot] : 0.0f;
        device float *dst = moe_down_tmp + (ulong(r) * p.heads + slot) * p.m;
        for (uint rr = 0u; rr < 4u; ++rr) {
            const uint orow = first + rr;
            if (orow >= p.m) break;
            const ulong gr = ulong(orow) * 8ul + gr_lane;
            const ulong bo = ulong(orow) * 256ul + ulong(lane) * 8ul;
            const float sc = mk_load_bf16_any(ds, s_off + gr * 2ul);
            const float bi = mk_load_bf16_any(db, b_off + gr * 2ul);
            const uint2 cw = mk_load_u2_any(dw, w_off + bo);
            const float d = mk_q4_dot_cw(cw.x, x0, x1) + mk_q4_dot_cw(cw.y, x2, x3);
            const float tot = simd_sum(sc * d + xsum * bi);
            if (lane == 0u) dst[orow] = tot * rw;
        }
        return;
    }

    auto dot_down = [&](uint2 cw, float sc, float bi, uint r, uint slot) -> float {
        const device float4 *xp4 = reinterpret_cast<const device float4 *>(
            arena + p.x + ulong(p.row0 + r) * p.xs + ulong(slot) * 512u + lane * 16u);
        const float4 x0 = xp4[0], x1 = xp4[1], x2 = xp4[2], x3 = xp4[3];
        const float xsum = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w) +
                           (x2.x + x2.y + x2.z + x2.w) + (x3.x + x3.y + x3.z + x3.w);
        return sc * (mk_q4_dot_cw(cw.x, x0, x1) + mk_q4_dot_cw(cw.y, x2, x3)) + xsum * bi;
    };

    for (uint rr = 0u; rr < 4u; ++rr) {
        const uint orow = first + rr;
        if (orow >= p.m) break;
        const ulong gr = ulong(orow) * 8ul + gr_lane;
        const ulong bo = ulong(orow) * 256ul + ulong(lane) * 8ul;
        const float sc = mk_load_bf16_any(ds, s_off + gr * 2ul);
        const float bi = mk_load_bf16_any(db, b_off + gr * 2ul);
        const uint2 cw = mk_load_u2_any(dw, w_off + bo);

        for (uint ch = 0u; ch < b_cnt; ch += 4u) {
            const uint cnt = min(4u, b_cnt - ch);
            const uint p0 = group_buf[258u + b_start + ch];
            const uint p1 = (cnt > 1u) ? group_buf[258u + b_start + ch + 1u] : p0;
            const uint p2 = (cnt > 2u) ? group_buf[258u + b_start + ch + 2u] : p0;
            const uint p3 = (cnt > 3u) ? group_buf[258u + b_start + ch + 3u] : p0;
            const uint r0 = p0 >> 8u, s0 = p0 & 0xffu;
            const uint r1 = p1 >> 8u, s1 = p1 & 0xffu;
            const uint r2 = p2 >> 8u, s2 = p2 & 0xffu;
            const uint r3 = p3 >> 8u, s3 = p3 & 0xffu;

            const float t0 = simd_sum(dot_down(cw, sc, bi, r0, s0));
            if (lane == 0u) {
                const float rw = arena[p.z + ulong(p.row0 + r0) * p.zs + p.heads + s0];
                moe_down_tmp[(ulong(r0) * p.heads + s0) * p.m + orow] = t0 * rw;
            }
            if (cnt > 1u) {
                const float t1 = simd_sum(dot_down(cw, sc, bi, r1, s1));
                if (lane == 0u) {
                    const float rw = arena[p.z + ulong(p.row0 + r1) * p.zs + p.heads + s1];
                    moe_down_tmp[(ulong(r1) * p.heads + s1) * p.m + orow] = t1 * rw;
                }
            }
            if (cnt > 2u) {
                const float t2 = simd_sum(dot_down(cw, sc, bi, r2, s2));
                if (lane == 0u) {
                    const float rw = arena[p.z + ulong(p.row0 + r2) * p.zs + p.heads + s2];
                    moe_down_tmp[(ulong(r2) * p.heads + s2) * p.m + orow] = t2 * rw;
                }
            }
            if (cnt > 3u) {
                const float t3 = simd_sum(dot_down(cw, sc, bi, r3, s3));
                if (lane == 0u) {
                    const float rw = arena[p.z + ulong(p.row0 + r3) * p.zs + p.heads + s3];
                    moe_down_tmp[(ulong(r3) * p.heads + s3) * p.m + orow] = t3 * rw;
                }
            }
        }
    }
}

// Fast 4-dv/SIMD parallel-prep GDN deferred-commit verify tape (dim==128, m%16==0, rows<=8).
// Grid: p.heads * (p.m / 4) * 32, group 128. Buffers: 0=a_log, 1=dt_bias, 2=arena, 3=state, 4=tape_prev, 5=tape_curr.
kernel void mk_gdn_verify_tape_v2(device const uchar *a_log [[buffer(0)]], device const uchar *dt_bias [[buffer(1)]],
                                   device float *arena [[buffer(2)]], device float *state [[buffer(3)]],
                                   device const float *tape_prev [[buffer(4)]], device float *tape_curr [[buffer(5)]],
                                   constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                   uint simd [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]]) {
    const uint tg_per_head = p.m / 16u;
    const uint hv = tgid / tg_per_head;
    if (hv >= p.heads) return;
    const uint tg_in_head = tgid % tg_per_head;
    const uint tg_dv0 = tg_in_head * 16u;
    const uint dv_base = tg_dv0 + simd * 4u;
    const uint hk = hv / (p.heads / p.kv_heads);
    const uint key_dim = p.kv_heads * 128u;
    const uint val_dim = p.heads * p.m;

    device float4 *sp0 = reinterpret_cast<device float4 *>(state + (ulong(hv) * p.m + dv_base) * 128ul);
    device float4 *sp1 = sp0 + 32;
    device float4 *sp2 = sp0 + 64;
    device float4 *sp3 = sp0 + 96;
    float4 st0 = sp0[lane];
    float4 st1 = sp1[lane];
    float4 st2 = sp2[lane];
    float4 st3 = sp3[lane];

    for (uint fr = 0u; fr < p.taps; ++fr) {
        device const float *tr = tape_prev + ulong(fr) * p.capacity;
        const float4 kn4 = reinterpret_cast<const device float4 *>(tr + ulong(hk) * 128u)[lane];
        device const float *vp = tr + key_dim + ulong(hv) * p.m + dv_base;
        const float g_val = tr[key_dim + val_dim + hv];
        const float beta_val = tr[key_dim + val_dim + p.heads + hv];
        st0 *= g_val; st1 *= g_val; st2 *= g_val; st3 *= g_val;
        const float kv0 = simd_sum(dot(st0, kn4));
        const float kv1 = simd_sum(dot(st1, kn4));
        const float kv2 = simd_sum(dot(st2, kn4));
        const float kv3 = simd_sum(dot(st3, kn4));
        st0 += kn4 * ((vp[0] - kv0) * beta_val);
        st1 += kn4 * ((vp[1] - kv1) * beta_val);
        st2 += kn4 * ((vp[2] - kv2) * beta_val);
        st3 += kn4 * ((vp[3] - kv3) * beta_val);
    }
    if (p.taps > 0u) {
        sp0[lane] = st0; sp1[lane] = st1; sp2[lane] = st2; sp3[lane] = st3;
    }

    alignas(16) threadgroup float tg_qn[8][128];
    alignas(16) threadgroup float tg_kn[8][128];
    threadgroup float tg_gb[8][2];
    const uint rows = min(p.rows, 8u);
    const float a_exp = metal::precise::exp(mk_load(a_log, p.w, p.dtype, hv));
    const float dt_b = mk_load(dt_bias, p.s, p.sdtype, hv);
    const float scale_q = metal::rsqrt(128.0f);
    const bool write_scalar_tg = (tg_dv0 == 0u);
    const bool write_k = write_scalar_tg && ((hv % (p.heads / p.kv_heads)) == 0u);

    for (uint r = simd; r < rows; r += 4u) {
        const uint row = p.row0 + r;
        device const float *row_qkv = arena + p.x + ulong(row) * p.xs;
        const float a_val = arena[p.y + ulong(row) * p.ys + hv];
        const float b_val = arena[p.z + ulong(row) * p.zs + hv];
        const float sp_in = a_val + dt_b;
        const float sp = sp_in > 20.0f ? sp_in : metal::precise::log(1.0f + metal::precise::exp(sp_in));
        const float g_val = metal::precise::exp(-a_exp * sp);
        const float beta_val = mk_sigmoid(b_val);
        const float4 qq4 = reinterpret_cast<const device float4 *>(row_qkv + ulong(hk) * 128u)[lane];
        const float4 kk4 = reinterpret_cast<const device float4 *>(row_qkv + key_dim + ulong(hk) * 128u)[lane];
        const float q_inv = metal::rsqrt(simd_sum(dot(qq4, qq4)) + p.eps) * scale_q;
        const float k_inv = metal::rsqrt(simd_sum(dot(kk4, kk4)) + p.eps);
        const float4 qn4 = qq4 * q_inv;
        const float4 kn4 = kk4 * k_inv;
        reinterpret_cast<threadgroup float4 *>(tg_qn[r])[lane] = qn4;
        reinterpret_cast<threadgroup float4 *>(tg_kn[r])[lane] = kn4;
        device float *tc = tape_curr + ulong(r) * p.capacity;
        if (write_k) reinterpret_cast<device float4 *>(tc + ulong(hk) * 128u)[lane] = kn4;
        if (lane == 0u) {
            tg_gb[r][0] = g_val;
            tg_gb[r][1] = beta_val;
            if (write_scalar_tg) {
                tc[key_dim + val_dim + hv] = g_val;
                tc[key_dim + val_dim + p.heads + hv] = beta_val;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint r = 0u; r < rows; ++r) {
        const uint row = p.row0 + r;
        const float4 qn4 = reinterpret_cast<threadgroup float4 *>(tg_qn[r])[lane];
        const float4 kn4 = reinterpret_cast<threadgroup float4 *>(tg_kn[r])[lane];
        const float g_val = tg_gb[r][0];
        const float beta_val = tg_gb[r][1];
        const float4 vv4 = reinterpret_cast<const device float4 *>(
            arena + p.x + ulong(row) * p.xs + 2u * key_dim + ulong(hv) * p.m + dv_base)[0];
        if (lane == 0u) {
            reinterpret_cast<device float4 *>(
                tape_curr + ulong(r) * p.capacity + key_dim + ulong(hv) * p.m + dv_base)[0] = vv4;
        }
        st0 *= g_val; st1 *= g_val; st2 *= g_val; st3 *= g_val;
        const float kv0 = simd_sum(dot(st0, kn4));
        const float kv1 = simd_sum(dot(st1, kn4));
        const float kv2 = simd_sum(dot(st2, kn4));
        const float kv3 = simd_sum(dot(st3, kn4));
        st0 += kn4 * ((vv4.x - kv0) * beta_val);
        st1 += kn4 * ((vv4.y - kv1) * beta_val);
        st2 += kn4 * ((vv4.z - kv2) * beta_val);
        st3 += kn4 * ((vv4.w - kv3) * beta_val);
        const float o0 = simd_sum(dot(st0, qn4));
        const float o1 = simd_sum(dot(st1, qn4));
        const float o2 = simd_sum(dot(st2, qn4));
        const float o3 = simd_sum(dot(st3, qn4));
        if (lane == 0u) {
            device float *outp = arena + p.every + ulong(row) * p.pad_k + ulong(hv) * p.m + dv_base;
            if ((p.every & 3u) == 0u && (p.pad_k & 3u) == 0u) {
                reinterpret_cast<device float4 *>(outp)[0] = float4(o0, o1, o2, o3);
            } else {
                outp[0] = o0; outp[1] = o1; outp[2] = o2; outp[3] = o3;
            }
        }
    }
}

// Fused 4-tap conv+SiLU + gated_delta_net verify tape (rows <= R_MAX, conv runs BEFORE loading state).
// Grid: p.heads * (p.m / 4) * 32, group 128.
// Buffers: 0=a_log, 1=dt_bias, 2=arena, 3=state, 4=tape_prev, 5=tape_curr, 6=conv_ring, 7=conv_w, 8=MKX.
template <uint R_MAX>
inline void mk_gdn_conv_verify_tape_impl(
    device const uchar *a_log, device const uchar *dt_bias,
    device float *arena, device float *state,
    device const float *tape_prev, device float *tape_curr,
    device float *ring, device const uchar *cw,
    constant MKX &mx, uint tgid, uint simd, uint lane,
    threadgroup float (*tg_qn)[128], threadgroup float (*tg_kn)[128],
    threadgroup float (*tg_gb)[2]) {
    constant MK &p = mx.p;
    constant MKMat &cm = mx.mat[0];
    const uint tg_per_head = p.m / 16u;
    const uint hv = tgid / tg_per_head;
    if (hv >= p.heads) return;
    const uint tg_in_head = tgid % tg_per_head;
    const uint tg_dv0 = tg_in_head * 16u;
    const uint dv_base = tg_dv0 + simd * 4u;
    const uint heads_per_k = p.heads / p.kv_heads;
    const uint hk = hv / heads_per_k;
    const uint key_dim = p.kv_heads * 128u;
    const uint val_dim = p.heads * p.m;
    const uint rows = min(p.rows, R_MAX);
    const uint ring_cap = cm.m;
    const uint conv_n = cm.y;
    const uint conv_n4 = conv_n >> 2u;
    const ulong pos0 = ulong(p.pos) + ulong(p.row0);
    const bool write_scalar_tg = (tg_dv0 == 0u);
    const bool write_qk = write_scalar_tg && ((hv % heads_per_k) == 0u);

    // Phase 1a & 1b: Q/K 4-tap conv+SiLU+norm (simd 0, 1) & gate scalars (simd 2) BEFORE loading state.
    if (simd < 2u) {
        const uint qk_base = (simd == 0u) ? 0u : key_dim;
        const uint c = qk_base + hk * 128u + lane * 4u;
        const uint c4 = c >> 2u;
        const float4 t0 = mk_load4(cw, cm.w, cm.sdtype, ulong(c + 0u) * 4ul);
        const float4 t1 = mk_load4(cw, cm.w, cm.sdtype, ulong(c + 1u) * 4ul);
        const float4 t2 = mk_load4(cw, cm.w, cm.sdtype, ulong(c + 2u) * 4ul);
        const float4 t3 = mk_load4(cw, cm.w, cm.sdtype, ulong(c + 3u) * 4ul);
        const float4 wt0 = float4(t0.x, t1.x, t2.x, t3.x);
        const float4 wt1 = float4(t0.y, t1.y, t2.y, t3.y);
        const float4 wt2 = float4(t0.z, t1.z, t2.z, t3.z);
        const float4 wt3 = float4(t0.w, t1.w, t2.w, t3.w);
        device float4 *ring4 = reinterpret_cast<device float4 *>(ring);
        const ulong rcap = ulong(ring_cap);
        float4 h0 = (pos0 >= 3ul) ? ring4[((pos0 - 3ul) % rcap) * conv_n4 + c4] : float4(0.0f);
        float4 h1 = (pos0 >= 2ul) ? ring4[((pos0 - 2ul) % rcap) * conv_n4 + c4] : float4(0.0f);
        float4 h2 = (pos0 >= 1ul) ? ring4[((pos0 - 1ul) % rcap) * conv_n4 + c4] : float4(0.0f);
        uint slot = uint(pos0 % rcap);
        const float scale_q = metal::rsqrt(128.0f);
        for (uint r = 0u; r < rows; ++r) {
            const uint row = p.row0 + r;
            const float4 x = *reinterpret_cast<const device float4 *>(arena + p.x + ulong(row) * p.xs + c);
            if (write_qk) {
                ring4[ulong(slot) * conv_n4 + c4] = x;
                slot += 1u;
                if (slot == ring_cap) slot = 0u;
            }
            float4 acc = wt0 * h0;
            acc += wt1 * h1;
            acc += wt2 * h2;
            acc += wt3 * x;
            const float4 act = float4(acc.x * mk_sigmoid(acc.x), acc.y * mk_sigmoid(acc.y),
                                      acc.z * mk_sigmoid(acc.z), acc.w * mk_sigmoid(acc.w));
            if (simd == 0u) {
                const float q_inv = metal::rsqrt(simd_sum(dot(act, act)) + p.eps) * scale_q;
                reinterpret_cast<threadgroup float4 *>(tg_qn[r])[lane] = act * q_inv;
            } else {
                const float k_inv = metal::rsqrt(simd_sum(dot(act, act)) + p.eps);
                const float4 kn4 = act * k_inv;
                reinterpret_cast<threadgroup float4 *>(tg_kn[r])[lane] = kn4;
                if (write_qk) {
                    device float *tc = tape_curr + ulong(r) * p.capacity;
                    reinterpret_cast<device float4 *>(tc + ulong(hk) * 128u)[lane] = kn4;
                }
            }
            h0 = h1;
            h1 = h2;
            h2 = x;
        }
    } else if (simd == 2u && lane < rows) {
        const float a_exp = metal::precise::exp(mk_load(a_log, p.w, p.dtype, hv));
        const float dt_b = mk_load(dt_bias, p.s, p.sdtype, hv);
        const uint row = p.row0 + lane;
        const float a_val = arena[p.y + ulong(row) * p.ys + hv];
        const float b_val = arena[p.z + ulong(row) * p.zs + hv];
        const float sp_in = a_val + dt_b;
        const float sp = sp_in > 20.0f ? sp_in : metal::precise::log(1.0f + metal::precise::exp(sp_in));
        const float g_val = metal::precise::exp(-a_exp * sp);
        const float beta_val = mk_sigmoid(b_val);
        tg_gb[lane][0] = g_val;
        tg_gb[lane][1] = beta_val;
        if (write_scalar_tg) {
            device float *tc = tape_curr + ulong(lane) * p.capacity;
            tc[key_dim + val_dim + hv] = g_val;
            tc[key_dim + val_dim + p.heads + hv] = beta_val;
        }
    }

    // Phase 1c: V 4-tap conv+SiLU kept in per-lane registers (`v_reg[r]` on lanes 0..3) and written to ring + tape_curr.
    float v_reg[R_MAX];
    if (lane < 4u) {
        const uint vc = 2u * key_dim + ulong(hv) * p.m + dv_base + lane;
        const float4 vw = mk_load4(cw, cm.w, cm.sdtype, ulong(vc) * 4ul);
        const ulong rcap = ulong(ring_cap);
        float vh0 = (pos0 >= 3ul) ? ring[((pos0 - 3ul) % rcap) * conv_n + vc] : 0.0f;
        float vh1 = (pos0 >= 2ul) ? ring[((pos0 - 2ul) % rcap) * conv_n + vc] : 0.0f;
        float vh2 = (pos0 >= 1ul) ? ring[((pos0 - 1ul) % rcap) * conv_n + vc] : 0.0f;
        uint vslot = uint(pos0 % rcap);
        for (uint r = 0u; r < rows; ++r) {
            const uint row = p.row0 + r;
            const float vx = arena[p.x + ulong(row) * p.xs + vc];
            ring[ulong(vslot) * conv_n + vc] = vx;
            vslot += 1u;
            if (vslot == ring_cap) vslot = 0u;
            float vacc = vw.x * vh0;
            vacc += vw.y * vh1;
            vacc += vw.z * vh2;
            vacc += vw.w * vx;
            const float vact = vacc * mk_sigmoid(vacc);
            v_reg[r] = vact;
            tape_curr[ulong(r) * p.capacity + key_dim + ulong(hv) * p.m + dv_base + lane] = vact;
            vh0 = vh1;
            vh1 = vh2;
            vh2 = vx;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2 & 3: load recurrent state, fold uncommitted tape_prev, update & emit output.
    device float4 *sp0 = reinterpret_cast<device float4 *>(state + (ulong(hv) * p.m + dv_base) * 128ul);
    device float4 *sp1 = sp0 + 32;
    device float4 *sp2 = sp0 + 64;
    device float4 *sp3 = sp0 + 96;
    float4 st0 = sp0[lane];
    float4 st1 = sp1[lane];
    float4 st2 = sp2[lane];
    float4 st3 = sp3[lane];

    for (uint fr = 0u; fr < p.taps; ++fr) {
        device const float *tr = tape_prev + ulong(fr) * p.capacity;
        const float4 kn4 = reinterpret_cast<const device float4 *>(tr + ulong(hk) * 128u)[lane];
        device const float *vp = tr + key_dim + ulong(hv) * p.m + dv_base;
        const float g_val = tr[key_dim + val_dim + hv];
        const float beta_val = tr[key_dim + val_dim + p.heads + hv];
        st0 *= g_val; st1 *= g_val; st2 *= g_val; st3 *= g_val;
        const float kv0 = simd_sum(dot(st0, kn4));
        const float kv1 = simd_sum(dot(st1, kn4));
        const float kv2 = simd_sum(dot(st2, kn4));
        const float kv3 = simd_sum(dot(st3, kn4));
        st0 += kn4 * ((vp[0] - kv0) * beta_val);
        st1 += kn4 * ((vp[1] - kv1) * beta_val);
        st2 += kn4 * ((vp[2] - kv2) * beta_val);
        st3 += kn4 * ((vp[3] - kv3) * beta_val);
    }
    if (p.taps > 0u) {
        sp0[lane] = st0; sp1[lane] = st1; sp2[lane] = st2; sp3[lane] = st3;
    }

    for (uint r = 0u; r < rows; ++r) {
        const uint row = p.row0 + r;
        const float4 qn4 = reinterpret_cast<threadgroup float4 *>(tg_qn[r])[lane];
        const float4 kn4 = reinterpret_cast<threadgroup float4 *>(tg_kn[r])[lane];
        const float g_val = tg_gb[r][0];
        const float beta_val = tg_gb[r][1];
        const float v0 = simd_shuffle(v_reg[r], 0u);
        const float v1 = simd_shuffle(v_reg[r], 1u);
        const float v2 = simd_shuffle(v_reg[r], 2u);
        const float v3 = simd_shuffle(v_reg[r], 3u);
        st0 *= g_val; st1 *= g_val; st2 *= g_val; st3 *= g_val;
        const float kv0 = simd_sum(dot(st0, kn4));
        const float kv1 = simd_sum(dot(st1, kn4));
        const float kv2 = simd_sum(dot(st2, kn4));
        const float kv3 = simd_sum(dot(st3, kn4));
        st0 += kn4 * ((v0 - kv0) * beta_val);
        st1 += kn4 * ((v1 - kv1) * beta_val);
        st2 += kn4 * ((v2 - kv2) * beta_val);
        st3 += kn4 * ((v3 - kv3) * beta_val);
        const float o0 = simd_sum(dot(st0, qn4));
        const float o1 = simd_sum(dot(st1, qn4));
        const float o2 = simd_sum(dot(st2, qn4));
        const float o3 = simd_sum(dot(st3, qn4));
        if (lane == 0u) {
            device float *outp = arena + p.every + ulong(row) * p.pad_k + ulong(hv) * p.m + dv_base;
            if ((p.every & 3u) == 0u && (p.pad_k & 3u) == 0u) {
                reinterpret_cast<device float4 *>(outp)[0] = float4(o0, o1, o2, o3);
            } else {
                outp[0] = o0; outp[1] = o1; outp[2] = o2; outp[3] = o3;
            }
        }
    }
}

kernel void mk_gdn_conv_verify_tape_r4(
    device const uchar *a_log [[buffer(0)]], device const uchar *dt_bias [[buffer(1)]],
    device float *arena [[buffer(2)]], device float *state [[buffer(3)]],
    device const float *tape_prev [[buffer(4)]], device float *tape_curr [[buffer(5)]],
    device float *ring [[buffer(6)]], device const uchar *cw [[buffer(7)]],
    constant MKX &mx [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup float tg_qn[4][128];
    alignas(16) threadgroup float tg_kn[4][128];
    threadgroup float tg_gb[4][2];
    mk_gdn_conv_verify_tape_impl<4u>(a_log, dt_bias, arena, state, tape_prev, tape_curr, ring, cw, mx, tgid, simd, lane, tg_qn, tg_kn, tg_gb);
}

kernel void mk_gdn_conv_verify_tape_r8(
    device const uchar *a_log [[buffer(0)]], device const uchar *dt_bias [[buffer(1)]],
    device float *arena [[buffer(2)]], device float *state [[buffer(3)]],
    device const float *tape_prev [[buffer(4)]], device float *tape_curr [[buffer(5)]],
    device float *ring [[buffer(6)]], device const uchar *cw [[buffer(7)]],
    constant MKX &mx [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup float tg_qn[8][128];
    alignas(16) threadgroup float tg_kn[8][128];
    threadgroup float tg_gb[8][2];
    mk_gdn_conv_verify_tape_impl<8u>(a_log, dt_bias, arena, state, tape_prev, tape_curr, ring, cw, mx, tgid, simd, lane, tg_qn, tg_kn, tg_gb);
}

// ---- Wave 4 Half-Precision MMA & Split-Bucket MoE Kernels -------------------

// 4-SIMD double-buffered 1-barrier half8x8->float8x8 MMA core (BN=64, 16 cols/SIMD, BK=64).
// Caller MUST guard at threadgroup level only (never return early on per-SIMD col0 >= m).
inline void mk_q4_g64_half_mma_bn64_core(
    device const float *arena, uint x_off, uint xs, uint row0, uint rows, uint flags,
    device const uchar *wb, ulong w_off,
    device const uchar *sb, ulong s_off, uint sdtype,
    device const uchar *bb, ulong b_off, uint bdtype,
    uint n, uint m, uint col0, uint simd, uint lane,
    threadgroup half *As_all, threadgroup half *my_Ws,
    thread simdgroup_float8x8 &C0, thread simdgroup_float8x8 &C1) {
    const uint tid = simd * 32u + lane;
    const uint ar = tid >> 4u;
    const uint ac4 = tid & 15u;
    const uint c_load = lane >> 1u;
    const uint half_k = lane & 1u;
    const uint col_l = col0 + c_load;
    const bool round_in = (flags & MK_ROUND_BF16) != 0u;
    const ulong row_bytes = ulong(n >> 1u);
    const ulong row_groups = ulong(n >> 6u);
    const device float *x_base = arena + x_off;
    const device ulong *wp = reinterpret_cast<const device ulong *>(wb);
    const uint w_rem = uint(w_off & 7ul);
    const uint w_sh = w_rem << 3u;
    const uint w_rsh = 64u - w_sh;

    C0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    C1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint buf = 0u;
    for (uint k0 = 0u; k0 < n; k0 += 64u) {
        threadgroup half *As = As_all + buf * (8u * 72u);
        half4 hv = half4(0.0f);
        if (ar < rows) {
            float4 v = *reinterpret_cast<const device float4 *>(x_base + ulong(row0 + ar) * xs + k0 + ac4 * 4u);
            if (round_in) v = float4(mk_bf16(v.x), mk_bf16(v.y), mk_bf16(v.z), mk_bf16(v.w));
            hv = half4(v);
        }
        *reinterpret_cast<threadgroup half4 *>(As + ar * 72u + ac4 * 4u) = hv;

        threadgroup half4 *wd = reinterpret_cast<threadgroup half4 *>(my_Ws + c_load * 72u + half_k * 32u);
        const bool active_col = col_l < m;
        const ulong gr = ulong(min(col_l, m - 1u)) * row_groups + ulong(k0 >> 6u);
        const float my_sb = active_col
            ? ((half_k == 0u) ? mk_load_sb_any(sb, s_off, sdtype, gr) : mk_load_sb_any(bb, b_off, bdtype, gr))
            : 0.0f;
        const float other_sb = simd_shuffle_xor(my_sb, 1u);
        if (active_col) {
            const uint4 cw = mk_load_u4_hoist(
                wp, w_off + ulong(col_l) * row_bytes + ulong(k0 >> 1u) + ulong(half_k) * 16ul,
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
            simdgroup_load(af, As + kf, 72u);
            simdgroup_load(b0, my_Ws + kf, 72u, ulong2(0), true);
            simdgroup_load(b1, my_Ws + 8u * 72u + kf, 72u, ulong2(0), true);
            simdgroup_multiply_accumulate(C0, af, b0, C0);
            simdgroup_multiply_accumulate(C1, af, b1, C1);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        buf ^= 1u;
    }
}

// 4-SIMD BN=64 Q4 g64 half-MMA (rows=2..8, n%64==0).
// Grid: ((p.m + 63) / 64) * 128, group 128. Buffers: 0=w, 1=s, 2=b, 3=arena.
kernel void mk_q4_g64_half_mma_bn64(device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
                                    device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
                                    constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                    uint simd [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup half As[2u * 8u * 72u];
    alignas(16) threadgroup half Ws[4u][16u * 72u];
    const uint tile_col0 = tgid * 64u;
    if (tile_col0 >= p.m) return;
    const uint col0 = tile_col0 + simd * 16u;
    const uint rows = min(p.rows, 8u);
    simdgroup_float8x8 C0, C1;
    mk_q4_g64_half_mma_bn64_core(arena, p.x, p.xs, p.row0, rows, p.flags,
                                 wb, p.w, sb, p.s, p.sdtype, bb, p.b, p.bdtype,
                                 p.n, p.m, col0, simd, lane, As, Ws[simd], C0, C1);
    if (col0 < p.m) {
        mk_q4_mma_store_tile8(arena + p.y, p.ys, p.row0, rows, p.m, col0, p.flags, lane, C0);
    }
    if (col0 + 8u < p.m) {
        mk_q4_mma_store_tile8(arena + p.y, p.ys, p.row0, rows, p.m, col0 + 8u, p.flags, lane, C1);
    }
}

// Fused multi-matrix BN=64 Q4 g64 half-MMA (rows=2..8, n%64==0).
// Grid: sum((mat[k].m + 63) / 64) * 128, group 128. Buffers: 0=shared w/s/b, 1=arena.
kernel void mk_q4_g64_half_mma_multi_bn64(device const uchar *wb [[buffer(0)]], device float *arena [[buffer(1)]],
                                          constant MKX &mx [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                          uint simd [[simdgroup_index_in_threadgroup]],
                                          uint lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup half As[2u * 8u * 72u];
    alignas(16) threadgroup half Ws[4u][16u * 72u];
    uint tile = tgid;
    uint mi = 0u;
    for (; mi < mx.count; ++mi) {
        const uint nt = (mx.mat[mi].m + 63u) / 64u;
        if (tile < nt) break;
        tile -= nt;
    }
    if (mi >= mx.count) return;
    constant MKMat &mt = mx.mat[mi];
    const uint tile_col0 = tile * 64u;
    if (tile_col0 >= mt.m) return;
    const uint col0 = tile_col0 + simd * 16u;
    const uint rows = min(mx.p.rows, 8u);
    simdgroup_float8x8 C0, C1;
    mk_q4_g64_half_mma_bn64_core(arena, mx.p.x, mx.p.xs, mx.p.row0, rows, mx.p.flags,
                                 wb, mt.w, wb, mt.s, mt.sdtype, wb, mt.b, mt.bdtype,
                                 mx.p.n, mt.m, col0, simd, lane, As, Ws[simd], C0, C1);
    if (col0 < mt.m) {
        mk_q4_mma_store_tile8(arena + mt.y, mt.ys, mx.p.row0, rows, mt.m, col0, mx.p.flags, lane, C0);
    }
    if (col0 + 8u < mt.m) {
        mk_q4_mma_store_tile8(arena + mt.y, mt.ys, mx.p.row0, rows, mt.m, col0 + 8u, mx.p.flags, lane, C1);
    }
}

// 8-SIMD split-K BN=8 half8x8->float8x8 MMA (rows=2..8, n%512==0).
// Optional hyper_low_gate epilogue when p.pad_k != 0 (p.pad_k = low_width, p.heads = streams).
// Zero threadgroup barriers inside K-loop. Grid: ((p.m + 7) / 8) * 256, group 256.
kernel void mk_q4_g64_half_mma_sk8_bn8(device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
                                       device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
                                       constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                       uint simd [[simdgroup_index_in_threadgroup]],
                                       uint lane [[thread_index_in_simdgroup]]) {
    const uint col0 = tgid * 8u;
    if (col0 >= p.m) return;
    const uint rows = min(p.rows, 8u);
    const uint k_chunk = p.n >> 3u;
    const uint k_begin = simd * k_chunk;
    const uint k_end = k_begin + k_chunk;
    const bool round_in = (p.flags & MK_ROUND_BF16) != 0u;
    const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;
    const ulong row_bytes = ulong(p.n >> 1u);
    const ulong row_groups = ulong(p.n >> 6u);
    const device ulong *wp = reinterpret_cast<const device ulong *>(wb);
    const uint w_rem = uint(p.w & 7ul);
    const uint w_sh = w_rem << 3u;
    const uint w_rsh = 64u - w_sh;

    alignas(16) threadgroup half Ws[8u][8u * 72u];
    threadgroup float s_out[8u][8u][8u];
    threadgroup half *my_Ws = Ws[simd];

    const uint c_load = lane >> 2u;
    const uint q = lane & 3u;
    const uint col_l = col0 + c_load;
    const uint lane_base = lane & ~3u;
    const uint qid = lane >> 2u;
    const uint sm = (qid & 4u) + ((lane >> 1u) & 3u);
    const uint sn = ((qid & 2u) << 1u) + ((lane & 1u) << 1u);
    const device float *xa = (sm < rows) ? (arena + p.x + ulong(p.row0 + sm) * p.xs + sn) : nullptr;

    simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint k0 = k_begin; k0 < k_end; k0 += 64u) {
        threadgroup half4 *wd = reinterpret_cast<threadgroup half4 *>(my_Ws + c_load * 72u + q * 16u);
        const bool active_col = col_l < p.m;
        const ulong gr = ulong(min(col_l, p.m - 1u)) * row_groups + ulong(k0 >> 6u);
        float my_sb = 0.0f;
        if (active_col) {
            if (q == 0u) my_sb = mk_load_sb_any(sb, p.s, p.sdtype, gr);
            else if (q == 1u) my_sb = mk_load_sb_any(bb, p.b, p.bdtype, gr);
        }
        const half sc = half(simd_shuffle(my_sb, lane_base));
        const half bi = half(simd_shuffle(my_sb, lane_base + 1u));
        if (active_col) {
            const uint2 cw = mk_load_u2_hoist(
                wp, p.w + ulong(col_l) * row_bytes + ulong(k0 >> 1u) + ulong(q) * 8ul,
                w_rem, w_sh, w_rsh);
            mk_unpack_u32_h4(wd + 0u, cw.x, sc, bi);
            mk_unpack_u32_h4(wd + 2u, cw.y, sc, bi);
        } else {
            wd[0] = half4(0.0f); wd[1] = half4(0.0f); wd[2] = half4(0.0f); wd[3] = half4(0.0f);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kf = 0u; kf < 64u; kf += 8u) {
            simdgroup_half8x8 af, b0;
            float2 av = float2(0.0f);
            if (sm < rows) {
                av = *reinterpret_cast<const device float2 *>(xa + k0 + kf);
                if (round_in) av = float2(mk_bf16(av.x), mk_bf16(av.y));
            }
            af.thread_elements()[0] = half(av.x);
            af.thread_elements()[1] = half(av.y);
            simdgroup_load(b0, my_Ws + kf, 72u, ulong2(0), true);
            simdgroup_multiply_accumulate(C, af, b0, C);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sm < rows) {
        s_out[simd][sm][sn] = C.thread_elements()[0];
        s_out[simd][sm][sn + 1u] = C.thread_elements()[1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd == 0u && sm < rows) {
        device float *out = arena + p.y + ulong(p.row0 + sm) * p.ys;
        const uint o0 = col0 + sn;
        if (o0 < p.m) {
            float v = ((s_out[0][sm][sn] + s_out[1][sm][sn]) + (s_out[2][sm][sn] + s_out[3][sm][sn])) +
                      ((s_out[4][sm][sn] + s_out[5][sm][sn]) + (s_out[6][sm][sn] + s_out[7][sm][sn]));
            if (p.pad_k != 0u) {
                const float g = v / float(p.heads);
                v = (o0 < p.pad_k) ? (g * mk_sigmoid(g)) : (2.0f * mk_sigmoid(g));
            }
            out[o0] = round_out ? mk_bf16(v) : v;
        }
        if (o0 + 1u < p.m) {
            float v = ((s_out[0][sm][sn + 1u] + s_out[1][sm][sn + 1u]) + (s_out[2][sm][sn + 1u] + s_out[3][sm][sn + 1u])) +
                      ((s_out[4][sm][sn + 1u] + s_out[5][sm][sn + 1u]) + (s_out[6][sm][sn + 1u] + s_out[7][sm][sn + 1u]));
            if (p.pad_k != 0u) {
                const float g = v / float(p.heads);
                v = (o0 + 1u < p.pad_k) ? (g * mk_sigmoid(g)) : (2.0f * mk_sigmoid(g));
            }
            out[o0 + 1u] = round_out ? mk_bf16(v) : v;
        }
    }
}

// 8-SIMD split-K BN=8 fused GLU half8x8->float8x8 MMA (rows=2..8, n%512==0).
// Reuses A[0..7] across gate and up with zero TG barriers in K-loop.
// Grid: ((m + 7) / 8) * 256, group 256. Buffers: 0=shared w/s/b, 1=arena.
kernel void mk_q4_g64_half_mma_glu_sk8_bn8(device const uchar *wb [[buffer(0)]], device float *arena [[buffer(1)]],
                                           constant MKX &mx [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                           uint simd [[simdgroup_index_in_threadgroup]],
                                           uint lane [[thread_index_in_simdgroup]]) {
    constant MK &p = mx.p;
    constant MKMat &mg = mx.mat[0];
    constant MKMat &mu = mx.mat[1];
    const uint m = mg.m;
    const uint col0 = tgid * 8u;
    if (col0 >= m) return;
    const uint rows = min(p.rows, 8u);
    const uint k_chunk = p.n >> 3u;
    const uint k_begin = simd * k_chunk;
    const uint k_end = k_begin + k_chunk;
    const bool round_in = (p.flags & MK_ROUND_BF16) != 0u;
    const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;
    const ulong row_bytes = ulong(p.n >> 1u);
    const ulong row_groups = ulong(p.n >> 6u);
    const device ulong *wp = reinterpret_cast<const device ulong *>(wb);
    const uint gw_rem = uint(mg.w & 7ul), gw_sh = gw_rem << 3u, gw_rsh = 64u - gw_sh;
    const uint uw_rem = uint(mu.w & 7ul), uw_sh = uw_rem << 3u, uw_rsh = 64u - uw_sh;

    alignas(16) threadgroup half Ws[8u][8u * 72u];
    threadgroup float s_g[8u][8u][8u];
    threadgroup float s_u[8u][8u][8u];
    threadgroup half *my_Ws = Ws[simd];

    const uint c_load = lane >> 2u;
    const uint q = lane & 3u;
    const uint col_l = col0 + c_load;
    const uint lane_base = lane & ~3u;
    const uint qid = lane >> 2u;
    const uint sm = (qid & 4u) + ((lane >> 1u) & 3u);
    const uint sn = ((qid & 2u) << 1u) + ((lane & 1u) << 1u);
    const device float *xa = (sm < rows) ? (arena + p.x + ulong(p.row0 + sm) * p.xs + sn) : nullptr;

    simdgroup_float8x8 G = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 U = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint k0 = k_begin; k0 < k_end; k0 += 64u) {
        simdgroup_half8x8 af[8];
        #pragma unroll
        for (uint it = 0u; it < 8u; ++it) {
            float2 av = float2(0.0f);
            if (sm < rows) {
                av = *reinterpret_cast<const device float2 *>(xa + k0 + it * 8u);
                if (round_in) av = float2(mk_bf16(av.x), mk_bf16(av.y));
            }
            af[it].thread_elements()[0] = half(av.x);
            af[it].thread_elements()[1] = half(av.y);
        }

        threadgroup half4 *wd = reinterpret_cast<threadgroup half4 *>(my_Ws + c_load * 72u + q * 16u);
        const bool active_col = col_l < m;
        const ulong gr = ulong(min(col_l, m - 1u)) * row_groups + ulong(k0 >> 6u);
        const ulong bo = ulong(col_l) * row_bytes + ulong(k0 >> 1u) + ulong(q) * 8ul;

        // Gate
        {
            float my_sb = 0.0f;
            if (active_col) {
                if (q == 0u) my_sb = mk_load_sb_any(wb, mg.s, mg.sdtype, gr);
                else if (q == 1u) my_sb = mk_load_sb_any(wb, mg.b, mg.bdtype, gr);
            }
            const half sc = half(simd_shuffle(my_sb, lane_base));
            const half bi = half(simd_shuffle(my_sb, lane_base + 1u));
            if (active_col) {
                const uint2 cw = mk_load_u2_hoist(wp, mg.w + bo, gw_rem, gw_sh, gw_rsh);
                mk_unpack_u32_h4(wd + 0u, cw.x, sc, bi);
                mk_unpack_u32_h4(wd + 2u, cw.y, sc, bi);
            } else {
                wd[0] = half4(0.0f); wd[1] = half4(0.0f); wd[2] = half4(0.0f); wd[3] = half4(0.0f);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint it = 0u; it < 8u; ++it) {
                simdgroup_half8x8 b0;
                simdgroup_load(b0, my_Ws + it * 8u, 72u, ulong2(0), true);
                simdgroup_multiply_accumulate(G, af[it], b0, G);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Up
        {
            float my_sb = 0.0f;
            if (active_col) {
                if (q == 0u) my_sb = mk_load_sb_any(wb, mu.s, mu.sdtype, gr);
                else if (q == 1u) my_sb = mk_load_sb_any(wb, mu.b, mu.bdtype, gr);
            }
            const half sc = half(simd_shuffle(my_sb, lane_base));
            const half bi = half(simd_shuffle(my_sb, lane_base + 1u));
            if (active_col) {
                const uint2 cw = mk_load_u2_hoist(wp, mu.w + bo, uw_rem, uw_sh, uw_rsh);
                mk_unpack_u32_h4(wd + 0u, cw.x, sc, bi);
                mk_unpack_u32_h4(wd + 2u, cw.y, sc, bi);
            } else {
                wd[0] = half4(0.0f); wd[1] = half4(0.0f); wd[2] = half4(0.0f); wd[3] = half4(0.0f);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint it = 0u; it < 8u; ++it) {
                simdgroup_half8x8 b0;
                simdgroup_load(b0, my_Ws + it * 8u, 72u, ulong2(0), true);
                simdgroup_multiply_accumulate(U, af[it], b0, U);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (sm < rows) {
        s_g[simd][sm][sn] = G.thread_elements()[0];
        s_g[simd][sm][sn + 1u] = G.thread_elements()[1];
        s_u[simd][sm][sn] = U.thread_elements()[0];
        s_u[simd][sm][sn + 1u] = U.thread_elements()[1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd == 0u && sm < rows) {
        device float *out = arena + p.y + ulong(p.row0 + sm) * p.ys;
        const uint o0 = col0 + sn;
        if (o0 < m) {
            const float gv = ((s_g[0][sm][sn] + s_g[1][sm][sn]) + (s_g[2][sm][sn] + s_g[3][sm][sn])) +
                             ((s_g[4][sm][sn] + s_g[5][sm][sn]) + (s_g[6][sm][sn] + s_g[7][sm][sn]));
            const float uv = ((s_u[0][sm][sn] + s_u[1][sm][sn]) + (s_u[2][sm][sn] + s_u[3][sm][sn])) +
                             ((s_u[4][sm][sn] + s_u[5][sm][sn]) + (s_u[6][sm][sn] + s_u[7][sm][sn]));
            const float va = mk_act(gv, mx.act_a);
            const float vb = mk_act(uv, mx.act_b);
            const float res = (mx.kind == 0u) ? (va + vb) : (va * vb);
            out[o0] = round_out ? mk_bf16(res) : res;
        }
        if (o0 + 1u < m) {
            const float gv = ((s_g[0][sm][sn + 1u] + s_g[1][sm][sn + 1u]) + (s_g[2][sm][sn + 1u] + s_g[3][sm][sn + 1u])) +
                             ((s_g[4][sm][sn + 1u] + s_g[5][sm][sn + 1u]) + (s_g[6][sm][sn + 1u] + s_g[7][sm][sn + 1u]));
            const float uv = ((s_u[0][sm][sn + 1u] + s_u[1][sm][sn + 1u]) + (s_u[2][sm][sn + 1u] + s_u[3][sm][sn + 1u])) +
                             ((s_u[4][sm][sn + 1u] + s_u[5][sm][sn + 1u]) + (s_u[6][sm][sn + 1u] + s_u[7][sm][sn + 1u]));
            const float va = mk_act(gv, mx.act_a);
            const float vb = mk_act(uv, mx.act_b);
            const float res = (mx.kind == 0u) ? (va + vb) : (va * vb);
            out[o0 + 1u] = round_out ? mk_bf16(res) : res;
        }
    }
}

// 4-SIMD stream-parallel fused w_up + hyper_mix (n==256, heads==4, rows=2..8).
// Loads x[rows, 256] once into As; 1 SIMD per stream (simd 0..3) computes 8 channels.
// Grid: ((p.m + 7) / 8) * 128, group 128. Buffers: 0=w, 1=s, 2=b, 3=arena.
kernel void mk_q4_g64_hyper_up_mix_half_4s(device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
                                           device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
                                           constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                           uint simd [[simdgroup_index_in_threadgroup]],
                                           uint lane [[thread_index_in_simdgroup]]) {
    const uint c0 = tgid * 8u;
    if (c0 >= p.m) return;
    const uint rows = min(p.rows, 8u);
    const uint tid = simd * 32u + lane;
    const bool round_in = (p.flags & MK_ROUND_BF16) != 0u;
    const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;
    const device ulong *wp = reinterpret_cast<const device ulong *>(wb);
    const uint w_rem = uint(p.w & 7ul);
    const uint w_sh = w_rem << 3u;
    const uint w_rsh = 64u - w_sh;

    alignas(16) threadgroup half As[8u * 264u];
    alignas(16) threadgroup half Ws[4u][8u * 72u];
    threadgroup float mix_out[4u][8u][8u];
    threadgroup half *my_Ws = Ws[simd];

    #pragma unroll
    for (uint u = 0u; u < 4u; ++u) {
        const uint idx4 = u * 128u + tid;
        const uint ar = idx4 >> 6u;
        const uint ac4 = idx4 & 63u;
        half4 hv = half4(0.0f);
        if (ar < rows) {
            float4 v = *reinterpret_cast<const device float4 *>(arena + p.x + ulong(p.row0 + ar) * p.xs + ac4 * 4u);
            if (round_in) v = float4(mk_bf16(v.x), mk_bf16(v.y), mk_bf16(v.z), mk_bf16(v.w));
            hv = half4(v);
        }
        *reinterpret_cast<threadgroup half4 *>(As + ar * 264u + ac4 * 4u) = hv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint c_load = lane >> 2u;
    const uint q = lane & 3u;
    const uint col_local = c0 + c_load;
    const bool active_col = col_local < p.m;
    const ulong orow = ulong(simd) * p.m + min(col_local, p.m - 1u);
    const uint lane_base = lane & ~3u;

    simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    #pragma unroll
    for (uint k0 = 0u; k0 < 256u; k0 += 64u) {
        threadgroup half4 *wd = reinterpret_cast<threadgroup half4 *>(my_Ws + c_load * 72u + q * 16u);
        const ulong gr = orow * 4ul + ulong(k0 >> 6u);
        float my_sb = 0.0f;
        if (active_col) {
            if (q == 0u) my_sb = mk_load_sb_any(sb, p.s, p.sdtype, gr);
            else if (q == 1u) my_sb = mk_load_sb_any(bb, p.b, p.bdtype, gr);
        }
        const half sc = half(simd_shuffle(my_sb, lane_base));
        const half bi = half(simd_shuffle(my_sb, lane_base + 1u));
        if (active_col) {
            const uint2 cw = mk_load_u2_hoist(
                wp, p.w + orow * 128ul + ulong(k0 >> 1u) + ulong(q) * 8ul,
                w_rem, w_sh, w_rsh);
            mk_unpack_u32_h4(wd + 0u, cw.x, sc, bi);
            mk_unpack_u32_h4(wd + 2u, cw.y, sc, bi);
        } else {
            wd[0] = half4(0.0f); wd[1] = half4(0.0f); wd[2] = half4(0.0f); wd[3] = half4(0.0f);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kf = 0u; kf < 64u; kf += 8u) {
            simdgroup_half8x8 af, b0;
            simdgroup_load(af, As + k0 + kf, 264u);
            simdgroup_load(b0, my_Ws + kf, 72u, ulong2(0), true);
            simdgroup_multiply_accumulate(C, af, b0, C);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint qid = lane >> 2u;
    const uint sm = (qid & 4u) + ((lane >> 1u) & 3u);
    const uint sn = ((qid & 2u) << 1u) + ((lane & 1u) << 1u);
    if (sm < rows) {
        const uint o0 = c0 + sn;
        const ulong n_off = p.z + ulong(p.row0 + sm) * p.zs + ulong(simd) * p.m + o0;
        if (o0 < p.m) mix_out[simd][sm][sn] = arena[n_off] * mk_sigmoid(C.thread_elements()[0]);
        if (o0 + 1u < p.m) mix_out[simd][sm][sn + 1u] = arena[n_off + 1u] * mk_sigmoid(C.thread_elements()[1]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd == 0u && sm < rows) {
        const uint o0 = c0 + sn;
        device float *yp = arena + p.y + ulong(p.row0 + sm) * p.ys;
        if (o0 < p.m) {
            const float val = ((mix_out[0][sm][sn] + mix_out[1][sm][sn]) +
                               (mix_out[2][sm][sn] + mix_out[3][sm][sn])) * 0.25f;
            yp[o0] = round_out ? mk_bf16(val) : val;
        }
        if (o0 + 1u < p.m) {
            const float val = ((mix_out[0][sm][sn + 1u] + mix_out[1][sm][sn + 1u]) +
                               (mix_out[2][sm][sn + 1u] + mix_out[3][sm][sn + 1u])) * 0.25f;
            yp[o0 + 1u] = round_out ? mk_bf16(val) : val;
        }
    }
}

// Helper for parallel 2-bucket expert split inside `group_buf` (>= 1024 uint words):
//   Bucket 1 (b_cnt == 1): [0]=c1, [1..128]=eid, [129..256]=pair
//   Bucket M (b_cnt >= 2): [258]=cm, [259..322]=eid, [323..387]=m_start(+sentinel), [388..515]=pairs
inline void mk_group_split_buckets_tg(
    uint n_pairs, uint num_experts,
    threadgroup uint *tg_eid, threadgroup uint *tg_pair,
    threadgroup atomic_uint *counts, threadgroup atomic_uint *cursors,
    threadgroup uint *b1_idx, threadgroup uint *bm_start,
    threadgroup uint3 *s_tot, device uint *group_buf,
    uint lid, uint simd, uint lane) {
    atomic_store_explicit(&counts[lid], 0u, memory_order_relaxed);
    atomic_store_explicit(&cursors[lid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lid < n_pairs) {
        const uint e = tg_eid[lid];
        if (e < num_experts) atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint cnt = (lid < num_experts) ? atomic_load_explicit(&counts[lid], memory_order_relaxed) : 0u;
    const uint is1 = (cnt == 1u) ? 1u : 0u;
    const uint ism = (cnt >= 2u) ? 1u : 0u;
    const uint mp = (cnt >= 2u) ? cnt : 0u;
    uint3 own = uint3(is1, ism, mp);
    uint3 pref = simd_prefix_exclusive_sum(own);
    if (lane == 31u) s_tot[simd] = pref + own;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint3 base = uint3(0u);
    uint3 total = uint3(0u);
    for (uint sg = 0u; sg < 8u; ++sg) {
        if (sg < simd) base += s_tot[sg];
        total += s_tot[sg];
    }
    pref += base;

    if (is1 != 0u) {
        group_buf[1u + pref.x] = lid;
        b1_idx[lid] = pref.x;
    } else if (ism != 0u) {
        group_buf[259u + pref.y] = lid;
        group_buf[323u + pref.y] = pref.z;
        bm_start[lid] = pref.z;
    }
    if (lid == 0u) {
        group_buf[0] = total.x;
        group_buf[258u] = total.y;
        group_buf[323u + total.y] = total.z;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lid < n_pairs) {
        const uint e = tg_eid[lid];
        if (e < num_experts) {
            const uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
            if (c == 1u) {
                group_buf[129u + b1_idx[e]] = tg_pair[lid];
            } else if (c >= 2u) {
                const uint pos = bm_start[e] + atomic_fetch_add_explicit(&cursors[e], 1u, memory_order_relaxed);
                group_buf[388u + pos] = tg_pair[lid];
            }
        }
    }
}

// Register-only top-k softmax routing + parallel 2-bucket split into `group_buf` (rows=2..8, n<=256, m<=16, rows*m<=128).
// Grid: 256, group 256. Buffers: 0=arena, 1=group_buf.
kernel void mk_route_topk_softmax_split(device float *arena [[buffer(0)]], device uint *group_buf [[buffer(1)]],
                                        constant MK &p [[buffer(8)]], uint lid [[thread_position_in_threadgroup]],
                                        uint simd [[simdgroup_index_in_threadgroup]],
                                        uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint tg_eid[128];
    threadgroup uint tg_pair[128];
    threadgroup atomic_uint counts[256];
    threadgroup atomic_uint cursors[256];
    threadgroup uint b1_idx[256];
    threadgroup uint bm_start[256];
    threadgroup uint3 s_tot[8];

    if (simd < p.rows) {
        const uint row = p.row0 + simd;
        const uint eid = mk_topk_softmax_simd_reg(
            arena + p.x + ulong(row) * p.xs, p.n, p.m,
            arena + p.y + ulong(row) * p.ys, lane);
        if (lane < p.m) {
            const uint pidx = simd * p.m + lane;
            if (pidx < 128u) {
                tg_eid[pidx] = (eid < p.n) ? eid : 0xffffffffu;
                tg_pair[pidx] = (simd << 8u) | lane;
            }
        }
    }
    const uint n_pairs = min(p.rows * p.m, 128u);
    mk_group_split_buckets_tg(n_pairs, p.n, tg_eid, tg_pair, counts, cursors, b1_idx, bm_start, s_tot, group_buf, lid, simd, lane);
}

// Parallel 2-bucket MoE route grouping from precomputed routes (rows=2..8, dim<=256, heads<=16, rows*heads<=128).
// Grid: 256, group 256. Buffers: 0=arena, 1=group_buf.
kernel void mk_mlx_moe_group_routes_split(device const float *arena [[buffer(0)]], device uint *group_buf [[buffer(1)]],
                                          constant MK &p [[buffer(8)]], uint lid [[thread_position_in_threadgroup]],
                                          uint simd [[simdgroup_index_in_threadgroup]],
                                          uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint tg_eid[128];
    threadgroup uint tg_pair[128];
    threadgroup atomic_uint counts[256];
    threadgroup atomic_uint cursors[256];
    threadgroup uint b1_idx[256];
    threadgroup uint bm_start[256];
    threadgroup uint3 s_tot[8];

    const uint n_pairs = min(p.rows * p.heads, 128u);
    if (lid < n_pairs) {
        const uint r = lid / p.heads;
        const uint slot = lid % p.heads;
        const uint eid = as_type<uint>(arena[p.x + ulong(p.row0 + r) * p.xs + slot]);
        tg_eid[lid] = (eid < p.dim) ? eid : 0xffffffffu;
        tg_pair[lid] = (r << 8u) | slot;
    }
    mk_group_split_buckets_tg(n_pairs, p.dim, tg_eid, tg_pair, counts, cursors, b1_idx, bm_start, s_tot, group_buf, lid, simd, lane);
}

// Lean M=1 Bucket-1 MoE gate+up+SwiGLU for n==2048, g64, bf16 s/b (hoisted ulong loads + zero b_cnt>1 branching).
// Grid: max_pairs * ((p.m + 7) / 8) * 128, group 128. Buffers: 0..5=w/s/b, 6=arena, 7=group_buf.
kernel void mk_mlx_moe_gate_up_q4_g1_lean(device const uchar *gw [[buffer(0)]], device const uchar *gs [[buffer(1)]],
                                          device const uchar *gb [[buffer(2)]], device const uchar *uw [[buffer(3)]],
                                          device const uchar *us [[buffer(4)]], device const uchar *ub [[buffer(5)]],
                                          device float *arena [[buffer(6)]], device const uint *group_buf [[buffer(7)]],
                                          constant MKX &mx [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                          uint simd [[simdgroup_index_in_threadgroup]],
                                          uint lane [[thread_index_in_simdgroup]]) {
    constant MK &p = mx.p;
    const uint tg_r_tiles = (p.m + 7u) / 8u;
    const uint uid = tgid / tg_r_tiles;
    const uint first = (tgid % tg_r_tiles) * 8u + simd * 2u;
    if (uid >= group_buf[0] || first >= p.m) return;

    const uint eid = group_buf[1u + uid];
    const uint pair = group_buf[129u + uid];
    const uint r = pair >> 8u;
    const uint slot = pair & 0xffu;
    const uint row = p.row0 + r;

    const ulong e_w_bytes = ulong(p.m) * 1024ul;
    const ulong e_sb_bytes = ulong(p.m) * 64ul;
    const ulong gw_off = mx.mat[0].w + ulong(eid) * e_w_bytes;
    const ulong gs_off = mx.mat[0].s + ulong(eid) * e_sb_bytes;
    const ulong gb_off = mx.mat[0].b + ulong(eid) * e_sb_bytes;
    const ulong uw_off = mx.mat[1].w + ulong(eid) * e_w_bytes;
    const ulong us_off = mx.mat[1].s + ulong(eid) * e_sb_bytes;
    const ulong ub_off = mx.mat[1].b + ulong(eid) * e_sb_bytes;

    const device ulong *gwp = reinterpret_cast<const device ulong *>(gw);
    const device ulong *uwp = reinterpret_cast<const device ulong *>(uw);
    const uint gw_rem = uint(gw_off & 7ul), gw_sh = gw_rem << 3u, gw_rsh = 64u - gw_sh;
    const uint uw_rem = uint(uw_off & 7ul), uw_sh = uw_rem << 3u, uw_rsh = 64u - uw_sh;
    const bool round_in = (p.flags & MK_ROUND_BF16) != 0u;
    const device float *x = arena + p.x + ulong(row) * p.xs;
    device float *out = arena + p.y + ulong(row) * p.ys + ulong(slot) * p.m;
    const bool has_r1 = (first + 1u) < p.m;

    float ga0 = 0.0f, ua0 = 0.0f, ga1 = 0.0f, ua1 = 0.0f;
    for (uint k_blk = 0u; k_blk < 2u; ++k_blk) {
        const device float4 *xp4 = reinterpret_cast<const device float4 *>(x + k_blk * 1024u + lane * 32u);
        float4 x0 = xp4[0], x1 = xp4[1], x2 = xp4[2], x3 = xp4[3];
        float4 x4 = xp4[4], x5 = xp4[5], x6 = xp4[6], x7 = xp4[7];
        if (round_in) {
            x0 = float4(mk_bf16(x0.x), mk_bf16(x0.y), mk_bf16(x0.z), mk_bf16(x0.w));
            x1 = float4(mk_bf16(x1.x), mk_bf16(x1.y), mk_bf16(x1.z), mk_bf16(x1.w));
            x2 = float4(mk_bf16(x2.x), mk_bf16(x2.y), mk_bf16(x2.z), mk_bf16(x2.w));
            x3 = float4(mk_bf16(x3.x), mk_bf16(x3.y), mk_bf16(x3.z), mk_bf16(x3.w));
            x4 = float4(mk_bf16(x4.x), mk_bf16(x4.y), mk_bf16(x4.z), mk_bf16(x4.w));
            x5 = float4(mk_bf16(x5.x), mk_bf16(x5.y), mk_bf16(x5.z), mk_bf16(x5.w));
            x6 = float4(mk_bf16(x6.x), mk_bf16(x6.y), mk_bf16(x6.z), mk_bf16(x6.w));
            x7 = float4(mk_bf16(x7.x), mk_bf16(x7.y), mk_bf16(x7.z), mk_bf16(x7.w));
        }
        const float xsum = ((x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w)) +
                           ((x2.x + x2.y + x2.z + x2.w) + (x3.x + x3.y + x3.z + x3.w)) +
                           ((x4.x + x4.y + x4.z + x4.w) + (x5.x + x5.y + x5.z + x5.w)) +
                           ((x6.x + x6.y + x6.z + x6.w) + (x7.x + x7.y + x7.z + x7.w));
        const ulong gr0 = ulong(first) * 32ul + ulong(k_blk * 16u + (lane >> 1u));
        const ulong bo0 = ulong(first) * 1024ul + ulong(k_blk) * 512ul + ulong(lane) * 16ul;

        {
            const uint4 cg = mk_load_u4_hoist(gwp, gw_off + bo0, gw_rem, gw_sh, gw_rsh);
            const uint4 cu = mk_load_u4_hoist(uwp, uw_off + bo0, uw_rem, uw_sh, uw_rsh);
            const float gsc = mk_load_bf16_any(gs, gs_off + gr0 * 2ul);
            const float gbi = mk_load_bf16_any(gb, gb_off + gr0 * 2ul);
            const float usc = mk_load_bf16_any(us, us_off + gr0 * 2ul);
            const float ubi = mk_load_bf16_any(ub, ub_off + gr0 * 2ul);
            const float gd = mk_q4_dot_cw(cg.x, x0, x1) + mk_q4_dot_cw(cg.y, x2, x3) +
                             mk_q4_dot_cw(cg.z, x4, x5) + mk_q4_dot_cw(cg.w, x6, x7);
            const float ud = mk_q4_dot_cw(cu.x, x0, x1) + mk_q4_dot_cw(cu.y, x2, x3) +
                             mk_q4_dot_cw(cu.z, x4, x5) + mk_q4_dot_cw(cu.w, x6, x7);
            ga0 += gsc * gd + xsum * gbi;
            ua0 += usc * ud + xsum * ubi;
        }
        if (has_r1) {
            const uint4 cg = mk_load_u4_hoist(gwp, gw_off + bo0 + 1024ul, gw_rem, gw_sh, gw_rsh);
            const uint4 cu = mk_load_u4_hoist(uwp, uw_off + bo0 + 1024ul, uw_rem, uw_sh, uw_rsh);
            const float gsc = mk_load_bf16_any(gs, gs_off + (gr0 + 32ul) * 2ul);
            const float gbi = mk_load_bf16_any(gb, gb_off + (gr0 + 32ul) * 2ul);
            const float usc = mk_load_bf16_any(us, us_off + (gr0 + 32ul) * 2ul);
            const float ubi = mk_load_bf16_any(ub, ub_off + (gr0 + 32ul) * 2ul);
            const float gd = mk_q4_dot_cw(cg.x, x0, x1) + mk_q4_dot_cw(cg.y, x2, x3) +
                             mk_q4_dot_cw(cg.z, x4, x5) + mk_q4_dot_cw(cg.w, x6, x7);
            const float ud = mk_q4_dot_cw(cu.x, x0, x1) + mk_q4_dot_cw(cu.y, x2, x3) +
                             mk_q4_dot_cw(cu.z, x4, x5) + mk_q4_dot_cw(cu.w, x6, x7);
            ga1 += gsc * gd + xsum * gbi;
            ua1 += usc * ud + xsum * ubi;
        }
    }
    const float gv0 = simd_sum(ga0), uv0 = simd_sum(ua0);
    if (lane == 0u) out[first] = (gv0 * mk_sigmoid(gv0)) * uv0;
    if (has_r1) {
        const float gv1 = simd_sum(ga1), uv1 = simd_sum(ua1);
        if (lane == 0u) out[first + 1u] = (gv1 * mk_sigmoid(gv1)) * uv1;
    }
}

// 1-SIMD BN=16 zero-TG-barrier half8x8->float8x8 MMA Bucket-M MoE gate+up+SwiGLU (g64, bf16 s/b).
// Grid: (max_pairs / 2) * ((p.m + 15) / 16) * 32, group 32. Buffers: 0..5=w/s/b, 6=arena, 7=group_buf.
kernel void mk_mlx_moe_gate_up_q4_gm_half(device const uchar *gw [[buffer(0)]], device const uchar *gs [[buffer(1)]],
                                          device const uchar *gb [[buffer(2)]], device const uchar *uw [[buffer(3)]],
                                          device const uchar *us [[buffer(4)]], device const uchar *ub [[buffer(5)]],
                                          device float *arena [[buffer(6)]], device const uint *group_buf [[buffer(7)]],
                                          constant MKX &mx [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                          uint lane [[thread_index_in_simdgroup]]) {
    constant MK &p = mx.p;
    const uint tg_r_tiles = (p.m + 15u) / 16u;
    const uint uid = tgid / tg_r_tiles;
    const uint col0 = (tgid % tg_r_tiles) * 16u;
    if (uid >= group_buf[258u] || col0 >= p.m) return;

    const uint eid = group_buf[259u + uid];
    const uint b_start = group_buf[323u + uid];
    const uint b_end = group_buf[323u + uid + 1u];
    const uint b_cnt = b_end - b_start;
    if (b_cnt == 0u) return;

    const ulong row_bytes = ulong(p.n >> 1u);
    const ulong row_groups = ulong(p.n >> 6u);
    const ulong e_w_bytes = ulong(p.m) * row_bytes;
    const ulong e_sb_bytes = ulong(p.m) * row_groups * 2ul;
    const ulong gw_off = mx.mat[0].w + ulong(eid) * e_w_bytes;
    const ulong gs_off = mx.mat[0].s + ulong(eid) * e_sb_bytes;
    const ulong gb_off = mx.mat[0].b + ulong(eid) * e_sb_bytes;
    const ulong uw_off = mx.mat[1].w + ulong(eid) * e_w_bytes;
    const ulong us_off = mx.mat[1].s + ulong(eid) * e_sb_bytes;
    const ulong ub_off = mx.mat[1].b + ulong(eid) * e_sb_bytes;

    const device ulong *gwp = reinterpret_cast<const device ulong *>(gw);
    const device ulong *uwp = reinterpret_cast<const device ulong *>(uw);
    const uint gw_rem = uint(gw_off & 7ul), gw_sh = gw_rem << 3u, gw_rsh = 64u - gw_sh;
    const uint uw_rem = uint(uw_off & 7ul), uw_sh = uw_rem << 3u, uw_rsh = 64u - uw_sh;
    const bool round_in = (p.flags & MK_ROUND_BF16) != 0u;

    alignas(16) threadgroup half Ws[16u * 72u];
    const uint c_load = lane >> 1u;
    const uint half_k = lane & 1u;
    const uint col_l = col0 + c_load;
    const bool active_col = col_l < p.m;
    const uint qid = lane >> 2u;
    const uint sm = (qid & 4u) + ((lane >> 1u) & 3u);
    const uint sn = ((qid & 2u) << 1u) + ((lane & 1u) << 1u);

    for (uint ch = 0u; ch < b_cnt; ch += 8u) {
        const uint cnt = min(8u, b_cnt - ch);
        uint r_sm = 0u, slot_sm = 0u;
        if (sm < cnt) {
            const uint pair = group_buf[388u + b_start + ch + sm];
            r_sm = pair >> 8u;
            slot_sm = pair & 0xffu;
        }
        const device float *xa = (sm < cnt) ? (arena + p.x + ulong(p.row0 + r_sm) * p.xs + sn) : nullptr;

        simdgroup_float8x8 G0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 G1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 U0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 U1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint k0 = 0u; k0 < p.n; k0 += 64u) {
            simdgroup_half8x8 af[8];
            #pragma unroll
            for (uint it = 0u; it < 8u; ++it) {
                float2 av = float2(0.0f);
                if (sm < cnt) {
                    av = *reinterpret_cast<const device float2 *>(xa + k0 + it * 8u);
                    if (round_in) av = float2(mk_bf16(av.x), mk_bf16(av.y));
                }
                af[it].thread_elements()[0] = half(av.x);
                af[it].thread_elements()[1] = half(av.y);
            }

            threadgroup half4 *wd = reinterpret_cast<threadgroup half4 *>(Ws + c_load * 72u + half_k * 32u);
            const ulong gr = ulong(min(col_l, p.m - 1u)) * row_groups + ulong(k0 >> 6u);
            const ulong wb_k = ulong(col_l) * row_bytes + ulong(k0 >> 1u) + ulong(half_k) * 16ul;

            // Gate
            {
                const float my_sb = active_col
                    ? ((half_k == 0u) ? mk_load_bf16_any(gs, gs_off + gr * 2ul) : mk_load_bf16_any(gb, gb_off + gr * 2ul))
                    : 0.0f;
                const float other_sb = simd_shuffle_xor(my_sb, 1u);
                if (active_col) {
                    const uint4 cw = mk_load_u4_hoist(gwp, gw_off + wb_k, gw_rem, gw_sh, gw_rsh);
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
                simdgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint it = 0u; it < 8u; ++it) {
                    simdgroup_half8x8 b0, b1;
                    simdgroup_load(b0, Ws + it * 8u, 72u, ulong2(0), true);
                    simdgroup_load(b1, Ws + 8u * 72u + it * 8u, 72u, ulong2(0), true);
                    simdgroup_multiply_accumulate(G0, af[it], b0, G0);
                    simdgroup_multiply_accumulate(G1, af[it], b1, G1);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }

            // Up
            {
                const float my_sb = active_col
                    ? ((half_k == 0u) ? mk_load_bf16_any(us, us_off + gr * 2ul) : mk_load_bf16_any(ub, ub_off + gr * 2ul))
                    : 0.0f;
                const float other_sb = simd_shuffle_xor(my_sb, 1u);
                if (active_col) {
                    const uint4 cw = mk_load_u4_hoist(uwp, uw_off + wb_k, uw_rem, uw_sh, uw_rsh);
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
                simdgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint it = 0u; it < 8u; ++it) {
                    simdgroup_half8x8 b0, b1;
                    simdgroup_load(b0, Ws + it * 8u, 72u, ulong2(0), true);
                    simdgroup_load(b1, Ws + 8u * 72u + it * 8u, 72u, ulong2(0), true);
                    simdgroup_multiply_accumulate(U0, af[it], b0, U0);
                    simdgroup_multiply_accumulate(U1, af[it], b1, U1);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        if (sm < cnt) {
            device float *out = arena + p.y + ulong(p.row0 + r_sm) * p.ys + ulong(slot_sm) * p.m + col0;
            const float g00 = G0.thread_elements()[0], g01 = G0.thread_elements()[1];
            if (col0 + sn < p.m) out[sn] = (g00 * mk_sigmoid(g00)) * U0.thread_elements()[0];
            if (col0 + sn + 1u < p.m) out[sn + 1u] = (g01 * mk_sigmoid(g01)) * U0.thread_elements()[1];
            const float g10 = G1.thread_elements()[0], g11 = G1.thread_elements()[1];
            if (col0 + 8u + sn < p.m) out[8u + sn] = (g10 * mk_sigmoid(g10)) * U1.thread_elements()[0];
            if (col0 + 8u + sn + 1u < p.m) out[8u + sn + 1u] = (g11 * mk_sigmoid(g11)) * U1.thread_elements()[1];
        }
    }
}

// Lean M=1 Bucket-1 MoE down for n==512, g64, bf16 s/b (4 rows/SIMD, hoisted ulong loads).
// Grid: max_pairs * ((p.m + 15) / 16) * 128, group 128. Buffers: 0=dw, 1=ds, 2=db, 3=arena, 4=group_buf, 5=moe_down_tmp.
kernel void mk_mlx_moe_down_q4_g1_lean(device const uchar *dw [[buffer(0)]], device const uchar *ds [[buffer(1)]],
                                       device const uchar *db [[buffer(2)]], device const float *arena [[buffer(3)]],
                                       device const uint *group_buf [[buffer(4)]], device float *moe_down_tmp [[buffer(5)]],
                                       constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                       uint simd [[simdgroup_index_in_threadgroup]],
                                       uint lane [[thread_index_in_simdgroup]]) {
    const uint tg_r_tiles = (p.m + 15u) / 16u;
    const uint uid = tgid / tg_r_tiles;
    const uint first = (tgid % tg_r_tiles) * 16u + simd * 4u;
    if (uid >= group_buf[0] || first >= p.m) return;

    const uint eid = group_buf[1u + uid];
    const uint pair = group_buf[129u + uid];
    const uint r = pair >> 8u;
    const uint slot = pair & 0xffu;
    const uint row = p.row0 + r;

    const ulong w_off = p.w + ulong(eid) * (ulong(p.m) * 256ul);
    const ulong s_off = p.s + ulong(eid) * (ulong(p.m) * 16ul);
    const ulong b_off = p.b + ulong(eid) * (ulong(p.m) * 16ul);
    const device ulong *dwp = reinterpret_cast<const device ulong *>(dw);
    const uint dw_rem = uint(w_off & 7ul), dw_sh = dw_rem << 3u, dw_rsh = 64u - dw_sh;

    const device float4 *xp4 = reinterpret_cast<const device float4 *>(
        arena + p.x + ulong(row) * p.xs + ulong(slot) * 512u + lane * 16u);
    const float4 x0 = xp4[0], x1 = xp4[1], x2 = xp4[2], x3 = xp4[3];
    const float xsum = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w) +
                       (x2.x + x2.y + x2.z + x2.w) + (x3.x + x3.y + x3.z + x3.w);
    const float rw = (lane == 0u) ? arena[p.z + ulong(row) * p.zs + p.heads + slot] : 0.0f;
    device float *dst = moe_down_tmp + (ulong(r) * p.heads + slot) * p.m;
    const uint gr_lane = lane >> 2u;

    for (uint rr = 0u; rr < 4u; ++rr) {
        const uint orow = first + rr;
        if (orow >= p.m) break;
        const ulong gr = ulong(orow) * 8ul + gr_lane;
        const ulong bo = ulong(orow) * 256ul + ulong(lane) * 8ul;
        const float sc = mk_load_bf16_any(ds, s_off + gr * 2ul);
        const float bi = mk_load_bf16_any(db, b_off + gr * 2ul);
        const uint2 cw = mk_load_u2_hoist(dwp, w_off + bo, dw_rem, dw_sh, dw_rsh);
        const float d = mk_q4_dot_cw(cw.x, x0, x1) + mk_q4_dot_cw(cw.y, x2, x3);
        const float tot = simd_sum(sc * d + xsum * bi);
        if (lane == 0u) dst[orow] = tot * rw;
    }
}

// 1-SIMD BN=16 zero-TG-barrier half8x8->float8x8 MMA Bucket-M MoE down for n==512, g64, bf16 s/b.
// Grid: (max_pairs / 2) * ((p.m + 15) / 16) * 32, group 32. Buffers: 0=dw, 1=ds, 2=db, 3=arena, 4=group_buf, 5=moe_down_tmp.
kernel void mk_mlx_moe_down_q4_gm_half(device const uchar *dw [[buffer(0)]], device const uchar *ds [[buffer(1)]],
                                       device const uchar *db [[buffer(2)]], device const float *arena [[buffer(3)]],
                                       device const uint *group_buf [[buffer(4)]], device float *moe_down_tmp [[buffer(5)]],
                                       constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                       uint lane [[thread_index_in_simdgroup]]) {
    const uint tg_r_tiles = (p.m + 15u) / 16u;
    const uint uid = tgid / tg_r_tiles;
    const uint col0 = (tgid % tg_r_tiles) * 16u;
    if (uid >= group_buf[258u] || col0 >= p.m) return;

    const uint eid = group_buf[259u + uid];
    const uint b_start = group_buf[323u + uid];
    const uint b_end = group_buf[323u + uid + 1u];
    const uint b_cnt = b_end - b_start;
    if (b_cnt == 0u) return;

    const ulong row_bytes = ulong(p.n >> 1u);
    const ulong row_groups = ulong(p.n >> 6u);
    const ulong w_off = p.w + ulong(eid) * (ulong(p.m) * row_bytes);
    const ulong s_off = p.s + ulong(eid) * (ulong(p.m) * row_groups * 2ul);
    const ulong b_off = p.b + ulong(eid) * (ulong(p.m) * row_groups * 2ul);
    const device ulong *dwp = reinterpret_cast<const device ulong *>(dw);
    const uint dw_rem = uint(w_off & 7ul), dw_sh = dw_rem << 3u, dw_rsh = 64u - dw_sh;
    const bool round_in = (p.flags & MK_ROUND_BF16) != 0u;

    alignas(16) threadgroup half Ws[16u * 72u];
    const uint c_load = lane >> 1u;
    const uint half_k = lane & 1u;
    const uint col_l = col0 + c_load;
    const bool active_col = col_l < p.m;
    const uint qid = lane >> 2u;
    const uint sm = (qid & 4u) + ((lane >> 1u) & 3u);
    const uint sn = ((qid & 2u) << 1u) + ((lane & 1u) << 1u);

    for (uint ch = 0u; ch < b_cnt; ch += 8u) {
        const uint cnt = min(8u, b_cnt - ch);
        uint r_sm = 0u, slot_sm = 0u;
        float rw = 0.0f;
        if (sm < cnt) {
            const uint pair = group_buf[388u + b_start + ch + sm];
            r_sm = pair >> 8u;
            slot_sm = pair & 0xffu;
            rw = arena[p.z + ulong(p.row0 + r_sm) * p.zs + p.heads + slot_sm];
        }
        const device float *xa = (sm < cnt) ? (arena + p.x + ulong(p.row0 + r_sm) * p.xs + ulong(slot_sm) * p.n + sn) : nullptr;

        simdgroup_float8x8 C0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 C1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint k0 = 0u; k0 < p.n; k0 += 64u) {
            threadgroup half4 *wd = reinterpret_cast<threadgroup half4 *>(Ws + c_load * 72u + half_k * 32u);
            const ulong gr = ulong(min(col_l, p.m - 1u)) * row_groups + ulong(k0 >> 6u);
            const float my_sb = active_col
                ? ((half_k == 0u) ? mk_load_bf16_any(ds, s_off + gr * 2ul) : mk_load_bf16_any(db, b_off + gr * 2ul))
                : 0.0f;
            const float other_sb = simd_shuffle_xor(my_sb, 1u);
            if (active_col) {
                const uint4 cw = mk_load_u4_hoist(
                    dwp, w_off + ulong(col_l) * row_bytes + ulong(k0 >> 1u) + ulong(half_k) * 16ul,
                    dw_rem, dw_sh, dw_rsh);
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
            simdgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kf = 0u; kf < 64u; kf += 8u) {
                simdgroup_half8x8 af, b0, b1;
                float2 av = float2(0.0f);
                if (sm < cnt) {
                    av = *reinterpret_cast<const device float2 *>(xa + k0 + kf);
                    if (round_in) av = float2(mk_bf16(av.x), mk_bf16(av.y));
                }
                af.thread_elements()[0] = half(av.x);
                af.thread_elements()[1] = half(av.y);
                simdgroup_load(b0, Ws + kf, 72u, ulong2(0), true);
                simdgroup_load(b1, Ws + 8u * 72u + kf, 72u, ulong2(0), true);
                simdgroup_multiply_accumulate(C0, af, b0, C0);
                simdgroup_multiply_accumulate(C1, af, b1, C1);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (sm < cnt) {
            device float *dst = moe_down_tmp + (ulong(r_sm) * p.heads + slot_sm) * p.m + col0;
            if (col0 + sn < p.m) dst[sn] = C0.thread_elements()[0] * rw;
            if (col0 + sn + 1u < p.m) dst[sn + 1u] = C0.thread_elements()[1] * rw;
            if (col0 + 8u + sn < p.m) dst[8u + sn] = C1.thread_elements()[0] * rw;
            if (col0 + 8u + sn + 1u < p.m) dst[8u + sn + 1u] = C1.thread_elements()[1] * rw;
        }
    }
}

// 5-op fused moe_reduce_slots + shared_gate_add + hyper_combine + per-group RMSNorm -> hc_normed.
// mx.p: taps=top_k, y/ys=inject, z/zs=streams, every/pad_k=hc_normed, n=H, heads=streams.
// mx.mat[0].y/ys=sh_out, mx.mat[1].y/ys=sh_scalar. Buffers: 0=norm_w, 1=arena, 2=moe_down_tmp.
kernel void mk_qwen4_moe_reduce_shared_combine_norm(device const uchar *w [[buffer(0)]], device float *arena [[buffer(1)]],
                                                    device const float *moe_down_tmp [[buffer(2)]],
                                                    constant MKX &mx [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
                                                    uint lid [[thread_position_in_threadgroup]], uint tg [[threads_per_threadgroup]],
                                                    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constant MK &p = mx.p;
    threadgroup float partial[33];
    const uint r = tgid / p.heads;
    const uint s = tgid % p.heads;
    if (r >= p.rows) return;
    const uint row = p.row0 + r;
    const uint n4 = p.n / 4u;
    const float sh_g = mk_sigmoid(arena[mx.mat[1].y + ulong(row) * mx.mat[1].ys]);
    const float inj = arena[p.y + ulong(row) * p.ys + s];
    device const float4 *shp = reinterpret_cast<const device float4 *>(arena + mx.mat[0].y + ulong(row) * mx.mat[0].ys);
    device float4 *sp = reinterpret_cast<device float4 *>(arena + p.z + ulong(row) * p.zs + ulong(s) * p.n);
    device float4 *yp = reinterpret_cast<device float4 *>(arena + p.every + ulong(row) * p.pad_k + ulong(s) * p.n);

    float4 xv[4];
    float acc = 0.0f;
    for (uint k = 0u; k < 4u; ++k) {
        const uint idx = lid + k * tg;
        float4 v = float4(0.0f);
        if (idx < n4) {
            float4 routed = float4(0.0f);
            for (uint slot = 0u; slot < p.taps; ++slot) {
                routed += reinterpret_cast<const device float4 *>(moe_down_tmp + (ulong(r) * p.taps + slot) * p.n)[idx];
            }
            const float4 br = routed + shp[idx] * sh_g;
            v = sp[idx] + br * inj;
            sp[idx] = v;
        }
        xv[k] = v;
        acc += dot(v, v);
    }
    const uint nsimds = (tg + 31u) / 32u;
    acc = simd_sum(acc);
    if (lane == 0u) partial[simd] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u) {
        const float tot = simd_sum(lane < nsimds ? partial[lane] : 0.0f);
        if (lane == 0u) partial[32] = metal::precise::rsqrt(tot / float(p.n) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = partial[32];
    for (uint k = 0u; k < 4u; ++k) {
        const uint idx = lid + k * tg;
        if (idx >= n4) break;
        float4 v = xv[k] * inv;
        if (p.flags & MK_ROUND_BF16) {
            for (uint j = 0; j < 4u; ++j) v[j] = mk_bf16(v[j]);
        }
        if (p.flags & MK_HAS_WEIGHT) {
            v *= mk_load4(w, p.w, p.dtype, ulong(s) * p.n + ulong(idx) * 4u);
        }
        if (p.flags & MK_ROUND_OUT) {
            for (uint j = 0; j < 4u; ++j) v[j] = mk_bf16(v[j]);
        }
        yp[idx] = v;
    }
}

// ---- Wave 5 Exact IEEE FP32 Verify, Indirect Unified MoE, and Streaming Kernels ----

inline uint4 mk_load_u4_shuf(device const uchar *base, ulong byte_off, uint lane) {
    const uint rem = uint(byte_off & 15ul);
    const device uint4 *p = reinterpret_cast<const device uint4 *>(base + (byte_off & ~15ul));
    const uint4 v0 = p[lane];
    if (rem == 0u) return v0;
    uint4 v1 = uint4(simd_shuffle_down(v0.x, 1u), simd_shuffle_down(v0.y, 1u),
                     simd_shuffle_down(v0.z, 1u), simd_shuffle_down(v0.w, 1u));
    if (lane == 31u) v1 = p[32];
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

inline uint2 mk_load_u2_shuf(device const uchar *base, ulong byte_off, uint lane) {
    const uint rem = uint(byte_off & 7ul);
    const device uint2 *p = reinterpret_cast<const device uint2 *>(base + (byte_off & ~7ul));
    const uint2 v0 = p[lane];
    if (rem == 0u) return v0;
    uint2 v1 = uint2(simd_shuffle_down(v0.x, 1u), simd_shuffle_down(v0.y, 1u));
    if (lane == 31u) v1 = p[32];
    const uint2 r = (rem & 4u) ? uint2(v0.y, v1.x) : v0;
    const uint r2 = (rem & 4u) ? v1.y : v1.x;
    const uint brem = rem & 3u;
    if (brem == 0u) return r;
    const uint sh = brem * 8u, rsh = 32u - sh;
    return uint2((r.x >> sh) | (r.y << rsh), (r.y >> sh) | (r2 << rsh));
}

inline float mk_load_sb_fast(device const uchar *base, ulong off, uint dtype, ulong idx) {
    return (dtype == 2u) ? mk_load_bf16_u(base, off + idx * 2ul) : mk_load(base, off, dtype, idx);
}

// Fast branchless 2-lane uint4 shuffle load (h_id = lane & 1u, reads 32 contiguous bytes across the pair).
inline uint4 mk_load_u4_2lane_shuf(device const uchar *base, ulong row_byte_off, uint h_id) {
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

inline uint2 mk_load_u2_4lane_shuf(device const uchar *base, ulong byte_off, uint q) {
    const uint rem = uint(byte_off & 7ul);
    const device uint2 *p = reinterpret_cast<const device uint2 *>(base + (byte_off & ~7ul));
    const uint2 v0 = p[q];
    if (rem == 0u) return v0;
    uint2 v1 = uint2(simd_shuffle_down(v0.x, 1u), simd_shuffle_down(v0.y, 1u));
    if (q == 3u) v1 = p[4];
    const uint2 r = (rem & 4u) ? uint2(v0.y, v1.x) : v0;
    const uint r2 = (rem & 4u) ? v1.y : v1.x;
    const uint brem = rem & 3u;
    if (brem == 0u) return r;
    const uint sh = brem * 8u, rsh = 32u - sh;
    return uint2((r.x >> sh) | (r.y << rsh), (r.y >> sh) | (r2 << rsh));
}

inline uint4 mk_load_u4_4lane_shuf(device const uchar *base, ulong byte_off, uint q) {
    const uint rem = uint(byte_off & 15ul);
    const device uint4 *p = reinterpret_cast<const device uint4 *>(base + (byte_off & ~15ul));
    const uint4 v0 = p[q];
    if (rem == 0u) return v0;
    uint4 v1 = uint4(simd_shuffle_down(v0.x, 1u), simd_shuffle_down(v0.y, 1u),
                     simd_shuffle_down(v0.z, 1u), simd_shuffle_down(v0.w, 1u));
    if (q == 3u) v1 = p[4];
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

inline float mk_load_sb_grp16(device const uchar *base, ulong off, uint dtype, ulong grp0, uint g_idx, uint lane) {
    const float val = (lane < 16u) ? mk_load_sb_fast(base, off, dtype, grp0 + lane) : 0.0f;
    return simd_shuffle(val, g_idx);
}

inline float mk_load_sb_grp8(device const uchar *base, ulong off, uint dtype, ulong grp0, uint g_idx, uint lane) {
    const float val = (lane < 8u) ? mk_load_sb_fast(base, off, dtype, grp0 + lane) : 0.0f;
    return simd_shuffle(val, g_idx);
}

inline void mk_load_sb_pair32(
    device const uchar *sb, ulong s_off, uint sdtype,
    device const uchar *bb, ulong b_off, uint bdtype,
    ulong grp0, uint g_idx, uint lane, thread float &sc, thread float &bi) {
    const bool hi = (lane >= 16u);
    const float v = mk_load_sb_fast(hi ? bb : sb, hi ? b_off : s_off, hi ? bdtype : sdtype, grp0 + ulong(lane & 15u));
    sc = simd_shuffle(v, g_idx);
    bi = simd_shuffle(v, 16u + g_idx);
}

inline void mk_load_sb_quad32(
    device const uchar *sb, ulong s_off, uint sdtype,
    device const uchar *bb, ulong b_off, uint bdtype,
    uint row0, uint row1, ulong ng, uint g_idx, uint lane,
    thread float &sc0, thread float &bi0, thread float &sc1, thread float &bi1) {
    const uint q_grp = lane >> 3u;
    const uint r = (q_grp >= 2u) ? row1 : row0;
    const bool is_b = (q_grp & 1u) != 0u;
    const float v = mk_load_sb_fast(is_b ? bb : sb, is_b ? b_off : s_off, is_b ? bdtype : sdtype, ulong(r) * ng + ulong(lane & 7u));
    sc0 = simd_shuffle(v, g_idx);
    bi0 = simd_shuffle(v, 8u + g_idx);
    sc1 = simd_shuffle(v, 16u + g_idx);
    bi1 = simd_shuffle(v, 24u + g_idx);
}

inline float mk_dot4_hw(uint hw, float4 xv) {
    return fma(float(hw & 0xfu), xv.x,
           fma(float(hw & 0xf0u), xv.y,
           fma(float((hw >> 8u) & 0xfu), xv.z,
               float((hw >> 8u) & 0xf0u) * xv.w)));
}

inline void mk_unpack_u32_f4(threadgroup float4 *dst, uint w, float sc, float bi) {
    const float sc16 = sc * 0.0625f;
    dst[0] = float4(fma(float(w & 0xfu), sc, bi), fma(float(w & 0xf0u), sc16, bi),
                    fma(float((w >> 8u) & 0xfu), sc, bi), fma(float((w >> 8u) & 0xf0u), sc16, bi));
    dst[1] = float4(fma(float((w >> 16u) & 0xfu), sc, bi), fma(float((w >> 16u) & 0xf0u), sc16, bi),
                    fma(float((w >> 24u) & 0xfu), sc, bi), fma(float((w >> 24u) & 0xf0u), sc16, bi));
}

inline void mk_unpack_u32_f4_trans(threadgroup float *ws, uint k0, uint stride, uint row_in_tile, uint w, float sc, float bi) {
    const float sc16 = sc * 0.0625f;
    ws[(k0 + 0u) * stride + row_in_tile] = fma(float(w & 0xfu), sc, bi);
    ws[(k0 + 1u) * stride + row_in_tile] = fma(float(w & 0xf0u), sc16, bi);
    ws[(k0 + 2u) * stride + row_in_tile] = fma(float((w >> 8u) & 0xfu), sc, bi);
    ws[(k0 + 3u) * stride + row_in_tile] = fma(float((w >> 8u) & 0xf0u), sc16, bi);
    ws[(k0 + 4u) * stride + row_in_tile] = fma(float((w >> 16u) & 0xfu), sc, bi);
    ws[(k0 + 5u) * stride + row_in_tile] = fma(float((w >> 16u) & 0xf0u), sc16, bi);
    ws[(k0 + 6u) * stride + row_in_tile] = fma(float((w >> 24u) & 0xfu), sc, bi);
    ws[(k0 + 7u) * stride + row_in_tile] = fma(float((w >> 24u) & 0xf0u), sc16, bi);
}

inline float4 mk_round_f4(float4 v, bool round_in) {
    return round_in ? float4(mk_bf16(v.x), mk_bf16(v.y), mk_bf16(v.z), mk_bf16(v.w)) : v;
}

// Hoisted-alignment unaligned-safe 2-lane, 4-lane, 8-lane, and single-lane uint4 loads.
// Callers precompute rem = (row_byte_off & 15), base_al16 = base + (row_byte_off & ~15),
// ws = rem >> 2, sh = (rem & 3) * 8, rsh = 32 - sh once outside the K loop.
template <uint N_LANES>
inline uint4 mk_load_u4_n_hoist(
    device const uchar *base_al16, ulong k_bytes, uint q, uint rem, uint ws, uint sh, uint rsh) {
    const device uint4 *p = reinterpret_cast<const device uint4 *>(base_al16 + k_bytes);
    const uint4 v0 = p[q];
    if (rem == 0u) return v0;
    uint4 v1 = uint4(simd_shuffle_down(v0.x, 1u), simd_shuffle_down(v0.y, 1u),
                     simd_shuffle_down(v0.z, 1u), simd_shuffle_down(v0.w, 1u));
    if (q == (N_LANES - 1u)) v1 = p[N_LANES];
    const uint4 a = (ws & 2u) ? uint4(v0.z, v0.w, v1.x, v1.y) : v0;
    const uint2 b = (ws & 2u) ? uint2(v1.z, v1.w) : uint2(v1.x, v1.y);
    const uint4 r = (ws & 1u) ? uint4(a.y, a.z, a.w, b.x) : a;
    const uint r4 = (ws & 1u) ? b.y : b.x;
    if (sh == 0u) return r;
    return uint4((r.x >> sh) | (r.y << rsh), (r.y >> sh) | (r.z << rsh),
                 (r.z >> sh) | (r.w << rsh), (r.w >> sh) | (r4 << rsh));
}

inline uint4 mk_load_u4_2lane_hoist(device const uchar *base_al16, ulong k_bytes, uint h_id, uint rem, uint ws, uint sh, uint rsh) {
    return mk_load_u4_n_hoist<2u>(base_al16, k_bytes, h_id, rem, ws, sh, rsh);
}
inline uint4 mk_load_u4_4lane_hoist(device const uchar *base_al16, ulong k_bytes, uint q, uint rem, uint ws, uint sh, uint rsh) {
    return mk_load_u4_n_hoist<4u>(base_al16, k_bytes, q, rem, ws, sh, rsh);
}
inline uint4 mk_load_u4_8lane_hoist(device const uchar *base_al16, ulong k_bytes, uint q, uint rem, uint ws, uint sh, uint rsh) {
    return mk_load_u4_n_hoist<8u>(base_al16, k_bytes, q, rem, ws, sh, rsh);
}

inline void mk_load_u4x2_al16(
    device const uchar *base_al16, ulong k_bytes, uint rem, uint ws, uint sh, uint rsh,
    thread uint4 &wa, thread uint4 &wd) {
    const device uint4 *p = reinterpret_cast<const device uint4 *>(base_al16 + k_bytes);
    const uint4 v0 = p[0], v1 = p[1];
    if (rem == 0u) { wa = v0; wd = v1; return; }
    const uint4 v2 = p[2];
    uint4 r0, r1;
    uint r2;
    if (ws == 0u)      { r0 = v0; r1 = v1; r2 = v2.x; }
    else if (ws == 1u) { r0 = uint4(v0.y, v0.z, v0.w, v1.x); r1 = uint4(v1.y, v1.z, v1.w, v2.x); r2 = v2.y; }
    else if (ws == 2u) { r0 = uint4(v0.z, v0.w, v1.x, v1.y); r1 = uint4(v1.z, v1.w, v2.x, v2.y); r2 = v2.z; }
    else               { r0 = uint4(v0.w, v1.x, v1.y, v1.z); r1 = uint4(v1.w, v2.x, v2.y, v2.z); r2 = v2.w; }
    if (sh == 0u) { wa = r0; wd = r1; return; }
    wa = uint4((r0.x >> sh) | (r0.y << rsh), (r0.y >> sh) | (r0.z << rsh), (r0.z >> sh) | (r0.w << rsh), (r0.w >> sh) | (r1.x << rsh));
    wd = uint4((r1.x >> sh) | (r1.y << rsh), (r1.y >> sh) | (r1.z << rsh), (r1.z >> sh) | (r1.w << rsh), (r1.w >> sh) | (r2   << rsh));
}

// Builds unified per-expert task list + indirect dispatch arguments in `group_buf` (>= 2048 words):
//   [0..2]  = { gu_ntiles, n_active, 1 }
//   [3..5]  = { dn_ntiles, n_active, 1 }
//   [6]     = n_active
//   [8 + uid * 12 ..] = { expert_id, b_cnt, pairs[0..7], 0, 0 } where pair = (r << 8) | slot
inline void mk_group_unified_tasks_tg(
    uint n_pairs, uint num_experts, uint gu_ntiles, uint dn_ntiles,
    threadgroup uint *tg_eid, threadgroup uint *tg_pair,
    threadgroup atomic_uint *counts, threadgroup atomic_uint *cursors,
    threadgroup uint *e_uid, threadgroup uint *s_tot,
    device uint *group_buf, uint lid, uint simd, uint lane) {
    atomic_store_explicit(&counts[lid], 0u, memory_order_relaxed);
    atomic_store_explicit(&cursors[lid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lid < n_pairs) {
        const uint e = tg_eid[lid];
        if (e < num_experts) atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint cnt = (lid < num_experts) ? atomic_load_explicit(&counts[lid], memory_order_relaxed) : 0u;
    const uint is_act = (cnt != 0u) ? 1u : 0u;
    uint pref = simd_prefix_exclusive_sum(is_act);
    if (lane == 31u) s_tot[simd] = pref + is_act;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint base = 0u, total = 0u;
    for (uint sg = 0u; sg < 8u; ++sg) {
        if (sg < simd) base += s_tot[sg];
        total += s_tot[sg];
    }
    pref += base;

    if (is_act != 0u) {
        const ulong tbase = 8ul + ulong(pref) * 12ul;
        group_buf[tbase + 0ul] = lid;
        group_buf[tbase + 1ul] = cnt;
        e_uid[lid] = pref;
    }
    if (lid == 0u) {
        group_buf[0] = gu_ntiles;
        group_buf[1] = total;
        group_buf[2] = 1u;
        group_buf[3] = dn_ntiles;
        group_buf[4] = total;
        group_buf[5] = 1u;
        group_buf[6] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lid < n_pairs) {
        const uint e = tg_eid[lid];
        if (e < num_experts) {
            const uint pos = atomic_fetch_add_explicit(&cursors[e], 1u, memory_order_relaxed);
            if (pos < 8u) {
                group_buf[8ul + ulong(e_uid[e]) * 12ul + 2ul + pos] = tg_pair[lid];
            }
        }
    }
}

// Fused exact Q4 [1, dim] shared-expert scalar gate + top-k softmax + unified indirect MoE task builder.
// Grid: 256, group 256. Buffers: 0=sw, 1=ss, 2=sb, 3=arena, 4=group_buf.
// mx.p: x/xs=logits, y/ys=routes, z/zs=X(mixed), every/pad_k=sh_scalar_out,
//       n=experts(<=256), m=top_k(<=16), dim=X_width(k%1024==0), pad_r=gu_ntiles, taps=dn_ntiles.
kernel void mk_qwen4_sh_scalar_route_tasks(
    device const uchar *sw [[buffer(0)]], device const uchar *ss [[buffer(1)]],
    device const uchar *sb [[buffer(2)]], device float *arena [[buffer(3)]],
    device uint *group_buf [[buffer(4)]], constant MKX &mx [[buffer(8)]],
    uint lid [[thread_position_in_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    constant MK &p = mx.p;
    constant MKMat &mt = mx.mat[0];
    threadgroup uint tg_eid[128];
    threadgroup uint tg_pair[128];
    threadgroup atomic_uint counts[256];
    threadgroup atomic_uint cursors[256];
    threadgroup uint e_uid[256];
    threadgroup uint s_tot[8];

    if (simd < p.rows) {
        const uint row = p.row0 + simd;
        const bool round_in = (p.flags & MK_ROUND_BF16) != 0u;
        const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;
        const uint g_in = lane >> 1u;
        const uint k_off = lane * 32u;
        const device float *xp_base = arena + p.z + ulong(row) * p.zs;
        const float4 odd = float4(1.0f, 0.0625f, 1.0f, 0.0625f);
        const bool al16 = ((mt.w & 15ul) == 0ul) && ((mt.s & 1ul) == 0ul) && ((mt.b & 1ul) == 0ul) && (mt.sdtype == 2u) && (mt.bdtype == 2u);
        float tot = 0.0f;
        for (uint k = 0u; k < p.dim; k += 1024u) {
            const uint4 w = al16
                ? *reinterpret_cast<const device uint4 *>(sw + mt.w + ulong(k >> 1u) + ulong(lane) * 16ul)
                : mk_load_u4_shuf(sw, mt.w + ulong(k >> 1u), lane);
            const device float4 *xp = reinterpret_cast<const device float4 *>(xp_base + k + k_off);
            float d = 0.0f, xsum = 0.0f;
            #pragma unroll
            for (uint q = 0u; q < 8u; ++q) {
                float4 xv = mk_round_f4(xp[q], round_in);
                xsum += (xv.x + xv.y) + (xv.z + xv.w);
                xv *= odd;
                const uint sh = (q & 1u) * 16u;
                d += mk_dot4_hw((w[q >> 1u] >> sh) & 0xffffu, xv);
            }
            const ulong g0 = ulong(k >> 6u);
            const float sc = al16 ? mk_load_bf16_al2(ss, mt.s + (g0 + g_in) * 2ul) : mk_load_sb_grp16(ss, mt.s, mt.sdtype, g0, g_in, lane);
            const float bi = al16 ? mk_load_bf16_al2(sb, mt.b + (g0 + g_in) * 2ul) : mk_load_sb_grp16(sb, mt.b, mt.bdtype, g0, g_in, lane);
            tot = fma(d, sc, fma(xsum, bi, tot));
        }
        const float scalar = simd_sum(tot);
        if (lane == 0u) {
            arena[p.every + ulong(row) * p.pad_k] = round_out ? mk_bf16(scalar) : scalar;
        }

        const uint eid = mk_topk_softmax_simd_reg(
            arena + p.x + ulong(row) * p.xs, p.n, p.m,
            arena + p.y + ulong(row) * p.ys, lane);
        if (lane < p.m) {
            const uint pidx = simd * p.m + lane;
            if (pidx < 128u) {
                tg_eid[pidx] = (eid < p.n) ? eid : 0xffffffffu;
                tg_pair[pidx] = (simd << 8u) | lane;
            }
        }
    }
    const uint n_pairs = min(p.rows * p.m, 128u);
    mk_group_unified_tasks_tg(n_pairs, p.n, p.pad_r, p.taps, tg_eid, tg_pair,
                              counts, cursors, e_uid, s_tot, group_buf, lid, simd, lane);
}

// Top-k softmax + unified indirect MoE task builder (rows=2..8, n<=256, m<=16, rows*m<=128).
// Grid: 256, group 256. Buffers: 0=arena, 1=group_buf. p.pad_r=gu_ntiles, p.taps=dn_ntiles.
kernel void mk_route_topk_softmax_tasks(
    device float *arena [[buffer(0)]], device uint *group_buf [[buffer(1)]],
    constant MK &p [[buffer(8)]], uint lid [[thread_position_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint tg_eid[128];
    threadgroup uint tg_pair[128];
    threadgroup atomic_uint counts[256];
    threadgroup atomic_uint cursors[256];
    threadgroup uint e_uid[256];
    threadgroup uint s_tot[8];

    if (simd < p.rows) {
        const uint row = p.row0 + simd;
        const uint eid = mk_topk_softmax_simd_reg(
            arena + p.x + ulong(row) * p.xs, p.n, p.m,
            arena + p.y + ulong(row) * p.ys, lane);
        if (lane < p.m) {
            const uint pidx = simd * p.m + lane;
            if (pidx < 128u) {
                tg_eid[pidx] = (eid < p.n) ? eid : 0xffffffffu;
                tg_pair[pidx] = (simd << 8u) | lane;
            }
        }
    }
    const uint n_pairs = min(p.rows * p.m, 128u);
    mk_group_unified_tasks_tg(n_pairs, p.n, p.pad_r, p.taps, tg_eid, tg_pair,
                              counts, cursors, e_uid, s_tot, group_buf, lid, simd, lane);
}

// Unified indirect MoE task builder from precomputed routes (rows=2..8, dim<=256, heads<=16, rows*heads<=128).
// Grid: 256, group 256. Buffers: 0=arena, 1=group_buf. p.pad_r=gu_ntiles, p.taps=dn_ntiles.
kernel void mk_mlx_moe_group_routes_tasks(
    device const float *arena [[buffer(0)]], device uint *group_buf [[buffer(1)]],
    constant MK &p [[buffer(8)]], uint lid [[thread_position_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint tg_eid[128];
    threadgroup uint tg_pair[128];
    threadgroup atomic_uint counts[256];
    threadgroup atomic_uint cursors[256];
    threadgroup uint e_uid[256];
    threadgroup uint s_tot[8];

    const uint n_pairs = min(p.rows * p.heads, 128u);
    if (lid < n_pairs) {
        const uint r = lid / p.heads;
        const uint slot = lid % p.heads;
        const uint eid = as_type<uint>(arena[p.x + ulong(p.row0 + r) * p.xs + slot]);
        tg_eid[lid] = (eid < p.dim) ? eid : 0xffffffffu;
        tg_pair[lid] = (r << 8u) | slot;
    }
    mk_group_unified_tasks_tg(n_pairs, p.dim, p.pad_r, p.taps, tg_eid, tg_pair,
                              counts, cursors, e_uid, s_tot, group_buf, lid, simd, lane);
}

template <uint M_FIX>
inline void mk_moe_gu_fac_m(
    device const uchar *gw, device const uchar *gs, device const uchar *gb,
    device const uchar *uw, device const uchar *us, device const uchar *ub,
    device float *arena, constant MKX &mx,
    ulong eg_w, ulong eg_s, ulong eg_b, ulong eu_w, ulong eu_s, ulong eu_b,
    uint row, uint lane, bool round_in, thread const uint *pair_list, uint m_off) {
    constant MK &p = mx.p;
    constant MKMat &mg = mx.mat[0];
    constant MKMat &mu = mx.mat[1];
    float tg[M_FIX], tu[M_FIX];
    #pragma unroll
    for (uint m = 0u; m < M_FIX; ++m) { tg[m] = 0.0f; tu[m] = 0.0f; }
    uint r_list[M_FIX], slot_list[M_FIX];
    #pragma unroll
    for (uint m = 0u; m < M_FIX; ++m) {
        const uint pair = pair_list[m_off + m];
        r_list[m] = pair >> 8u;
        slot_list[m] = pair & 0xffu;
    }

    const uint g_in = lane >> 1u;
    const uint k_off = lane * 32u;
    const ulong ng = ulong(p.n >> 6u);
    const ulong row_wb = ulong(p.n >> 1u);
    const ulong ew_g = eg_w + ulong(row) * row_wb;
    const ulong ew_u = eu_w + ulong(row) * row_wb;
    const ulong gr_row = ulong(row) * ng;
    const float4 odd = float4(1.0f, 0.0625f, 1.0f, 0.0625f);

    for (uint k = 0u; k < p.n; k += 1024u) {
        const ulong g0 = ulong(k >> 6u);
        const uint4 wg = mk_load_u4_shuf(gw, ew_g + ulong(k >> 1u), lane);
        const uint4 wu = mk_load_u4_shuf(uw, ew_u + ulong(k >> 1u), lane);
        float dg[M_FIX], du[M_FIX], xs[M_FIX];
        #pragma unroll
        for (uint m = 0u; m < M_FIX; ++m) { dg[m] = 0.0f; du[m] = 0.0f; xs[m] = 0.0f; }

        #pragma unroll
        for (uint q = 0u; q < 8u; ++q) {
            const uint kk = k + k_off + q * 4u;
            const uint sh = (q & 1u) * 16u, idx = q >> 1u;
            const uint ghw = (wg[idx] >> sh) & 0xffffu;
            const uint uhw = (wu[idx] >> sh) & 0xffffu;
            const float4 wgv = float4(float(ghw & 0xfu), float(ghw & 0xf0u), float((ghw >> 8u) & 0xfu), float((ghw >> 8u) & 0xf0u));
            const float4 wuv = float4(float(uhw & 0xfu), float(uhw & 0xf0u), float((uhw >> 8u) & 0xfu), float((uhw >> 8u) & 0xf0u));
            #pragma unroll
            for (uint m = 0u; m < M_FIX; ++m) {
                float4 xv = *reinterpret_cast<const device float4 *>(arena + p.x + ulong(p.row0 + r_list[m]) * p.xs + kk);
                if (round_in) xv = float4(mk_bf16(xv.x), mk_bf16(xv.y), mk_bf16(xv.z), mk_bf16(xv.w));
                xs[m] += (xv.x + xv.y) + (xv.z + xv.w);
                xv *= odd;
                dg[m] = fma(wgv.x, xv.x, fma(wgv.y, xv.y, fma(wgv.z, xv.z, fma(wgv.w, xv.w, dg[m]))));
                du[m] = fma(wuv.x, xv.x, fma(wuv.y, xv.y, fma(wuv.z, xv.z, fma(wuv.w, xv.w, du[m]))));
            }
        }
        float scg, big, scu, biu;
        mk_load_sb_pair32(gs, eg_s, mg.sdtype, gb, eg_b, mg.bdtype, gr_row + g0, g_in, lane, scg, big);
        mk_load_sb_pair32(us, eu_s, mu.sdtype, ub, eu_b, mu.bdtype, gr_row + g0, g_in, lane, scu, biu);
        #pragma unroll
        for (uint m = 0u; m < M_FIX; ++m) {
            tg[m] = fma(dg[m], scg, fma(xs[m], big, tg[m]));
            tu[m] = fma(du[m], scu, fma(xs[m], biu, tu[m]));
        }
    }
    #pragma unroll
    for (uint m = 0u; m < M_FIX; ++m) {
        const float sg = simd_sum(tg[m]), su = simd_sum(tu[m]);
        if (lane == 0u) {
            arena[p.y + ulong(p.row0 + r_list[m]) * p.ys + ulong(slot_list[m]) * p.m + row] = (sg * mk_sigmoid(sg)) * su;
        }
    }
}

// Unified 1-launch indirect exact IEEE FP32 MoE gate+up+SwiGLU for n%1024==0, g64, rows<=8.
// Indirect grid: { (p.m + 3) / 4, n_active, 1 }, group 128. Buffers: 0..5=w/s/b, 6=arena, 7=group_buf.
kernel void mk_mlx_moe_gate_up_q4_unified_fp32(
    device const uchar *gw [[buffer(0)]], device const uchar *gs [[buffer(1)]],
    device const uchar *gb [[buffer(2)]], device const uchar *uw [[buffer(3)]],
    device const uchar *us [[buffer(4)]], device const uchar *ub [[buffer(5)]],
    device float *arena [[buffer(6)]], device const uint *group_buf [[buffer(7)]],
    constant MKX &mx [[buffer(8)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constant MK &p = mx.p;
    constant MKMat &mg = mx.mat[0];
    constant MKMat &mu = mx.mat[1];
    const uint row = tgid.x * 4u + simd;
    const uint uid = tgid.y;
    if (row >= p.m || uid >= group_buf[6]) return;

    device const uint *task = group_buf + 8ul + ulong(uid) * 12ul;
    const uint eid = task[0];
    const uint bc = min(task[1], 8u);
    if (bc == 0u) return;

    uint pair_list[8];
    for (uint i = 0u; i < 8u; ++i) pair_list[i] = (i < bc) ? task[2u + i] : 0u;

    const ulong row_wb = ulong(p.n >> 1u);
    const ulong row_elems = ulong(p.m) * row_wb;
    const ulong sb_stride = ulong(p.m) * ulong(p.n >> 6u);
    const ulong gs_step = sb_stride * ((mg.sdtype == 0u) ? 4ul : 2ul);
    const ulong gb_step = sb_stride * ((mg.bdtype == 0u) ? 4ul : 2ul);
    const ulong us_step = sb_stride * ((mu.sdtype == 0u) ? 4ul : 2ul);
    const ulong ub_step = sb_stride * ((mu.bdtype == 0u) ? 4ul : 2ul);
    const ulong eg_w = mg.w + ulong(eid) * row_elems;
    const ulong eg_s = mg.s + ulong(eid) * gs_step;
    const ulong eg_b = mg.b + ulong(eid) * gb_step;
    const ulong eu_w = mu.w + ulong(eid) * row_elems;
    const ulong eu_s = mu.s + ulong(eid) * us_step;
    const ulong eu_b = mu.b + ulong(eid) * ub_step;
    const bool round_in = (p.flags & MK_ROUND_BF16) != 0u;

    if (bc == 1u)      { mk_moe_gu_fac_m<1u>(gw, gs, gb, uw, us, ub, arena, mx, eg_w, eg_s, eg_b, eu_w, eu_s, eu_b, row, lane, round_in, pair_list, 0u); }
    else if (bc == 2u) { mk_moe_gu_fac_m<2u>(gw, gs, gb, uw, us, ub, arena, mx, eg_w, eg_s, eg_b, eu_w, eu_s, eu_b, row, lane, round_in, pair_list, 0u); }
    else if (bc == 3u) { mk_moe_gu_fac_m<3u>(gw, gs, gb, uw, us, ub, arena, mx, eg_w, eg_s, eg_b, eu_w, eu_s, eu_b, row, lane, round_in, pair_list, 0u); }
    else if (bc == 4u) { mk_moe_gu_fac_m<4u>(gw, gs, gb, uw, us, ub, arena, mx, eg_w, eg_s, eg_b, eu_w, eu_s, eu_b, row, lane, round_in, pair_list, 0u); }
    else {
        for (uint m0 = 0u; m0 < bc; ) {
            const uint rem = bc - m0;
            if (rem >= 4u)      { mk_moe_gu_fac_m<4u>(gw, gs, gb, uw, us, ub, arena, mx, eg_w, eg_s, eg_b, eu_w, eu_s, eu_b, row, lane, round_in, pair_list, m0); m0 += 4u; }
            else if (rem == 3u) { mk_moe_gu_fac_m<3u>(gw, gs, gb, uw, us, ub, arena, mx, eg_w, eg_s, eg_b, eu_w, eu_s, eu_b, row, lane, round_in, pair_list, m0); m0 += 3u; }
            else if (rem == 2u) { mk_moe_gu_fac_m<2u>(gw, gs, gb, uw, us, ub, arena, mx, eg_w, eg_s, eg_b, eu_w, eu_s, eu_b, row, lane, round_in, pair_list, m0); m0 += 2u; }
            else                { mk_moe_gu_fac_m<1u>(gw, gs, gb, uw, us, ub, arena, mx, eg_w, eg_s, eg_b, eu_w, eu_s, eu_b, row, lane, round_in, pair_list, m0); m0 += 1u; }
        }
    }
}

template <uint M_FIX>
inline void mk_moe_dn_fac_m(
    device const uchar *dw, device const uchar *ds, device const uchar *db,
    device const float *arena, device float *moe_down_tmp, constant MK &p,
    ulong w_base, ulong s_base, ulong b_base, uint row0, uint lane, bool round_in,
    thread const uint *pair_list, uint m_off) {
    const uint g_in = lane >> 2u;
    const uint k_off = lane * 16u;
    const uint r1 = min(row0 + 1u, p.m - 1u);
    const uint2 w0 = mk_load_u2_shuf(dw, w_base + ulong(row0) * 256ul, lane);
    const uint2 w1 = mk_load_u2_shuf(dw, w_base + ulong(r1) * 256ul, lane);
    float sc0, bi0, sc1, bi1;
    mk_load_sb_quad32(ds, s_base, p.sdtype, db, b_base, p.bdtype, row0, r1, 8ul, g_in, lane, sc0, bi0, sc1, bi1);
    const float4 odd = float4(1.0f, 0.0625f, 1.0f, 0.0625f);

    uint r_list[M_FIX], slot_list[M_FIX];
    #pragma unroll
    for (uint m = 0u; m < M_FIX; ++m) {
        const uint pair = pair_list[m_off + m];
        r_list[m] = pair >> 8u;
        slot_list[m] = pair & 0xffu;
    }

    float d0[M_FIX], d1[M_FIX], xs[M_FIX];
    #pragma unroll
    for (uint m = 0u; m < M_FIX; ++m) { d0[m] = 0.0f; d1[m] = 0.0f; xs[m] = 0.0f; }

    #pragma unroll
    for (uint q = 0u; q < 4u; ++q) {
        const uint sh = (q & 1u) * 16u, idx = q >> 1u;
        const uint h0 = (w0[idx] >> sh) & 0xffffu;
        const uint h1 = (w1[idx] >> sh) & 0xffffu;
        const float4 v0 = float4(float(h0 & 0xfu), float(h0 & 0xf0u), float((h0 >> 8u) & 0xfu), float((h0 >> 8u) & 0xf0u));
        const float4 v1 = float4(float(h1 & 0xfu), float(h1 & 0xf0u), float((h1 >> 8u) & 0xfu), float((h1 >> 8u) & 0xf0u));
        #pragma unroll
        for (uint m = 0u; m < M_FIX; ++m) {
            float4 xv = *reinterpret_cast<const device float4 *>(
                arena + p.x + ulong(p.row0 + r_list[m]) * p.xs + ulong(slot_list[m]) * 512u + k_off + q * 4u);
            if (round_in) xv = float4(mk_bf16(xv.x), mk_bf16(xv.y), mk_bf16(xv.z), mk_bf16(xv.w));
            xs[m] += (xv.x + xv.y) + (xv.z + xv.w);
            xv *= odd;
            d0[m] = fma(v0.x, xv.x, fma(v0.y, xv.y, fma(v0.z, xv.z, fma(v0.w, xv.w, d0[m]))));
            d1[m] = fma(v1.x, xv.x, fma(v1.y, xv.y, fma(v1.z, xv.z, fma(v1.w, xv.w, d1[m]))));
        }
    }
    #pragma unroll
    for (uint m = 0u; m < M_FIX; ++m) {
        const float s0 = simd_sum(fma(d0[m], sc0, xs[m] * bi0));
        const float s1 = simd_sum(fma(d1[m], sc1, xs[m] * bi1));
        if (lane == 0u) {
            const float rw = arena[p.z + ulong(p.row0 + r_list[m]) * p.zs + p.heads + slot_list[m]];
            device float *dst = moe_down_tmp + (ulong(r_list[m]) * p.heads + slot_list[m]) * p.m;
            dst[row0] = s0 * rw;
            if (row0 + 1u < p.m) dst[row0 + 1u] = s1 * rw;
        }
    }
}

// Unified 1-launch indirect exact IEEE FP32 MoE down for n==512, g64, rows<=8.
// Indirect grid: { (p.m + 7) / 8, n_active, 1 }, group 128. Buffers: 0=dw, 1=ds, 2=db, 3=arena, 4=group_buf, 5=moe_down_tmp.
kernel void mk_mlx_moe_down_q4_unified_fp32(
    device const uchar *dw [[buffer(0)]], device const uchar *ds [[buffer(1)]],
    device const uchar *db [[buffer(2)]], device const float *arena [[buffer(3)]],
    device const uint *group_buf [[buffer(4)]], device float *moe_down_tmp [[buffer(5)]],
    constant MK &p [[buffer(8)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint row0 = (tgid.x * 4u + simd) * 2u;
    const uint uid = tgid.y;
    if (row0 >= p.m || uid >= group_buf[6]) return;

    device const uint *task = group_buf + 8ul + ulong(uid) * 12ul;
    const uint eid = task[0];
    const uint bc = min(task[1], 8u);
    if (bc == 0u) return;

    uint pair_list[8];
    for (uint i = 0u; i < 8u; ++i) pair_list[i] = (i < bc) ? task[2u + i] : 0u;

    const ulong w_base = p.w + ulong(eid) * (ulong(p.m) * 256ul);
    const ulong sb_stride = ulong(p.m) * 8ul;
    const ulong s_base = p.s + ulong(eid) * sb_stride * ((p.sdtype == 0u) ? 4ul : 2ul);
    const ulong b_base = p.b + ulong(eid) * sb_stride * ((p.bdtype == 0u) ? 4ul : 2ul);
    const bool round_in = (p.flags & MK_ROUND_BF16) != 0u;

    if (bc == 1u)      { mk_moe_dn_fac_m<1u>(dw, ds, db, arena, moe_down_tmp, p, w_base, s_base, b_base, row0, lane, round_in, pair_list, 0u); }
    else if (bc == 2u) { mk_moe_dn_fac_m<2u>(dw, ds, db, arena, moe_down_tmp, p, w_base, s_base, b_base, row0, lane, round_in, pair_list, 0u); }
    else if (bc == 3u) { mk_moe_dn_fac_m<3u>(dw, ds, db, arena, moe_down_tmp, p, w_base, s_base, b_base, row0, lane, round_in, pair_list, 0u); }
    else if (bc == 4u) { mk_moe_dn_fac_m<4u>(dw, ds, db, arena, moe_down_tmp, p, w_base, s_base, b_base, row0, lane, round_in, pair_list, 0u); }
    else {
        for (uint m0 = 0u; m0 < bc; ) {
            const uint rem = bc - m0;
            if (rem >= 4u)      { mk_moe_dn_fac_m<4u>(dw, ds, db, arena, moe_down_tmp, p, w_base, s_base, b_base, row0, lane, round_in, pair_list, m0); m0 += 4u; }
            else if (rem == 3u) { mk_moe_dn_fac_m<3u>(dw, ds, db, arena, moe_down_tmp, p, w_base, s_base, b_base, row0, lane, round_in, pair_list, m0); m0 += 3u; }
            else if (rem == 2u) { mk_moe_dn_fac_m<2u>(dw, ds, db, arena, moe_down_tmp, p, w_base, s_base, b_base, row0, lane, round_in, pair_list, m0); m0 += 2u; }
            else                { mk_moe_dn_fac_m<1u>(dw, ds, db, arena, moe_down_tmp, p, w_base, s_base, b_base, row0, lane, round_in, pair_list, m0); m0 += 1u; }
        }
    }
}

// Shared core: 1-SIMD exact IEEE FP32 BN=16 BK=32 transposed-Ws simdgroup_float8x8 MMA.
inline void mk_q4_g64_fp32_mma_1s_bn16_bk32_core(
    device const float *arena, uint x_off, uint xs, uint row0, uint rows, uint flags,
    device const uchar *wb, ulong w_off,
    device const uchar *sb, ulong s_off, uint sdtype,
    device const uchar *bb, ulong b_off, uint bdtype,
    uint n, uint m, uint col0, uint lane,
    threadgroup float *Ws,
    thread simdgroup_float8x8 &C0, thread simdgroup_float8x8 &C1) {
    const uint r_id = lane >> 1u;
    const uint h_id = lane & 1u;
    const uint base_l = lane & ~1u;
    const uint col_l = min(col0 + r_id, m - 1u);
    const ulong ng = ulong(n >> 6u);
    const ulong w_row = w_off + ulong(col_l) * ulong(n >> 1u);
    const ulong gr_row = ulong(col_l) * ng;
    const bool round_in = (flags & MK_ROUND_BF16) != 0u;
    const bool direct_a = ((flags & MK_ROWS8_PAD) != 0u) && !round_in;
    const device float *xa_row0 = arena + x_off + ulong(row0) * xs;
    const uint qid = lane >> 2u;
    const uint sm = (qid & 4u) + ((lane >> 1u) & 3u);
    const uint sn = ((qid & 2u) << 1u) + ((lane & 1u) << 1u);
    const bool sm_ok = !direct_a && (sm < rows);
    const device float *xa_elem = sm_ok ? (arena + x_off + ulong(row0 + sm) * xs + sn) : nullptr;

    C0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    C1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k = 0u; k < n; k += 64u) {
        const ulong gr = gr_row + ulong(k >> 6u);
        const float my_sb = mk_load_sb_fast((h_id == 0u ? sb : bb), (h_id == 0u ? s_off : b_off), (h_id == 0u ? sdtype : bdtype), gr);
        const float sc = simd_shuffle(my_sb, base_l);
        const float bi = simd_shuffle(my_sb, base_l + 1u);
        const uint4 w16 = mk_load_u4_2lane_shuf(wb, w_row + ulong(k >> 1u), h_id);
        const uint ox = simd_shuffle_xor(w16.x, 1u), oy = simd_shuffle_xor(w16.y, 1u);
        const uint oz = simd_shuffle_xor(w16.z, 1u), ow = simd_shuffle_xor(w16.w, 1u);

        #pragma unroll
        for (uint sub = 0u; sub < 2u; ++sub) {
            const uint k0 = h_id * 16u;
            const uint u0 = (sub == 0u) ? ((h_id == 0u) ? w16.x : oz) : ((h_id == 0u) ? ox : w16.z);
            const uint u1 = (sub == 0u) ? ((h_id == 0u) ? w16.y : ow) : ((h_id == 0u) ? oy : w16.w);
            mk_unpack_u32_f4_trans(Ws, k0, 20u, r_id, u0, sc, bi);
            mk_unpack_u32_f4_trans(Ws, k0 + 8u, 20u, r_id, u1, sc, bi);
            const uint k_sub = k + sub * 32u;
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint k8 = 0u; k8 < 32u; k8 += 8u) {
                simdgroup_float8x8 af, B0, B1;
                if (direct_a) {
                    simdgroup_load(af, xa_row0 + k_sub + k8, xs, ulong2(0), false);
                } else {
                    float2 av = float2(0.0f);
                    if (sm_ok) {
                        av = *reinterpret_cast<const device float2 *>(xa_elem + k_sub + k8);
                        if (round_in) av = float2(mk_bf16(av.x), mk_bf16(av.y));
                    }
                    af.thread_elements()[0] = av.x;
                    af.thread_elements()[1] = av.y;
                }
                simdgroup_load(B0, Ws + k8 * 20u, 20u, ulong2(0), false);
                simdgroup_load(B1, Ws + k8 * 20u + 8u, 20u, ulong2(0), false);
                simdgroup_multiply_accumulate(C0, af, B0, C0);
                simdgroup_multiply_accumulate(C1, af, B1, C1);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// 1-SIMD BN=16 BK=32 exact IEEE FP32 Q4 g64 MMA (rows=2..8, n%64==0).
// Grid: ((p.m + 15) / 16) * 32, group 32. Buffers: 0=w, 1=s, 2=b, 3=arena.
kernel void mk_q4_g64_fp32_mma_1s_bn16_bk32(
    device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
    device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
    constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float Ws[32u * 20u];
    const uint col0 = tgid * 16u;
    if (col0 >= p.m) return;
    const uint rows = min(p.rows, 8u);
    simdgroup_float8x8 C0, C1;
    mk_q4_g64_fp32_mma_1s_bn16_bk32_core(
        arena, p.x, p.xs, p.row0, rows, p.flags,
        wb, p.w, sb, p.s, p.sdtype, bb, p.b, p.bdtype,
        p.n, p.m, col0, lane, Ws, C0, C1);
    mk_q4_mma_store_tile8(arena + p.y, p.ys, p.row0, rows, p.m, col0, p.flags, lane, C0);
    if (col0 + 8u < p.m) {
        mk_q4_mma_store_tile8(arena + p.y, p.ys, p.row0, rows, p.m, col0 + 8u, p.flags, lane, C1);
    }
}

// 1-SIMD BN=32 BK=16 exact IEEE FP32 Q4 g64 MMA for large-N vocab/projections (rows=2..8, n%64==0).
// Grid: ((p.m + 31) / 32) * 32, group 32. Buffers: 0=w, 1=s, 2=b, 3=arena.
kernel void mk_q4_g64_fp32_mma_1s_bn32_bk16(
    device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
    device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
    constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float Ws[16u * 36u];
    const uint col0 = tgid * 32u;
    if (col0 >= p.m) return;

    const uint rows = min(p.rows, 8u);
    const bool round_in = (p.flags & MK_ROUND_BF16) != 0u;
    const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;
    const bool direct_a = ((p.flags & MK_ROWS8_PAD) != 0u) && !round_in;
    const uint row = min(col0 + lane, p.m - 1u);
    const ulong ng = ulong(p.n >> 6u);
    const ulong w_row = p.w + ulong(row) * ulong(p.n >> 1u);
    const ulong gr_row = ulong(row) * ng;
    const device float *xa_row0 = arena + p.x + ulong(p.row0) * p.xs;
    const uint qid = lane >> 2u;
    const uint sm = (qid & 4u) + ((lane >> 1u) & 3u);
    const uint sn = ((qid & 2u) << 1u) + ((lane & 1u) << 1u);
    const bool sm_ok = !direct_a && (sm < rows);
    const device float *xa_elem = sm_ok ? (arena + p.x + ulong(p.row0 + sm) * p.xs + sn) : nullptr;

    simdgroup_float8x8 C0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k = 0u; k < p.n; k += 64u) {
        const ulong gr = gr_row + ulong(k >> 6u);
        const float sc = mk_load_sb_fast(sb, p.s, p.sdtype, gr);
        const float bi = mk_load_sb_fast(bb, p.b, p.bdtype, gr);
        const uint4 wa = mk_load_u4_any(wb, w_row + ulong(k >> 1u));
        const uint4 wd = mk_load_u4_any(wb, w_row + ulong(k >> 1u) + 16ul);
        const uint2 subs[4] = { uint2(wa.x, wa.y), uint2(wa.z, wa.w), uint2(wd.x, wd.y), uint2(wd.z, wd.w) };
        #pragma unroll
        for (uint sub = 0u; sub < 4u; ++sub) {
            mk_unpack_u32_f4_trans(Ws, 0u, 36u, lane, subs[sub].x, sc, bi);
            mk_unpack_u32_f4_trans(Ws, 8u, 36u, lane, subs[sub].y, sc, bi);
            const uint k_sub = k + sub * 16u;
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint k8 = 0u; k8 < 16u; k8 += 8u) {
                simdgroup_float8x8 af, B0, B1, B2, B3;
                if (direct_a) {
                    simdgroup_load(af, xa_row0 + k_sub + k8, p.xs, ulong2(0), false);
                } else {
                    float2 av = float2(0.0f);
                    if (sm_ok) {
                        av = *reinterpret_cast<const device float2 *>(xa_elem + k_sub + k8);
                        if (round_in) av = float2(mk_bf16(av.x), mk_bf16(av.y));
                    }
                    af.thread_elements()[0] = av.x;
                    af.thread_elements()[1] = av.y;
                }
                simdgroup_load(B0, Ws + k8 * 36u + 0u,  36u, ulong2(0), false);
                simdgroup_load(B1, Ws + k8 * 36u + 8u,  36u, ulong2(0), false);
                simdgroup_load(B2, Ws + k8 * 36u + 16u, 36u, ulong2(0), false);
                simdgroup_load(B3, Ws + k8 * 36u + 24u, 36u, ulong2(0), false);
                simdgroup_multiply_accumulate(C0, af, B0, C0);
                simdgroup_multiply_accumulate(C1, af, B1, C1);
                simdgroup_multiply_accumulate(C2, af, B2, C2);
                simdgroup_multiply_accumulate(C3, af, B3, C3);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    simdgroup_store(C0, Ws + 0u,  32u);
    simdgroup_store(C1, Ws + 8u,  32u);
    simdgroup_store(C2, Ws + 16u, 32u);
    simdgroup_store(C3, Ws + 24u, 32u);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = lane; i < 256u; i += 32u) {
        const uint m = i >> 5u, r = i & 31u;
        if (m < rows && col0 + r < p.m) {
            const float v = Ws[i];
            arena[p.y + ulong(p.row0 + m) * p.ys + col0 + r] = round_out ? mk_bf16(v) : v;
        }
    }
}

// Fused multi-matrix 1-SIMD BN=16 BK=32 exact IEEE FP32 Q4 g64 MMA (rows=2..8, n%64==0).
// Grid: sum((mat[k].m + 15) / 16) * 32, group 32. Buffers: 0=shared w/s/b, 1=arena.
kernel void mk_q4_g64_fp32_mma_multi_1s_bn16_bk32(
    device const uchar *wb [[buffer(0)]], device float *arena [[buffer(1)]],
    constant MKX &mx [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float Ws[32u * 20u];
    uint tile = tgid;
    uint mi = 0u;
    for (; mi < mx.count; ++mi) {
        const uint nt = (mx.mat[mi].m + 15u) / 16u;
        if (tile < nt) break;
        tile -= nt;
    }
    if (mi >= mx.count) return;
    constant MKMat &mt = mx.mat[mi];
    const uint col0 = tile * 16u;
    if (col0 >= mt.m) return;
    const uint rows = min(mx.p.rows, 8u);
    simdgroup_float8x8 C0, C1;
    mk_q4_g64_fp32_mma_1s_bn16_bk32_core(
        arena, mx.p.x, mx.p.xs, mx.p.row0, rows, mx.p.flags,
        wb, mt.w, wb, mt.s, mt.sdtype, wb, mt.b, mt.bdtype,
        mx.p.n, mt.m, col0, lane, Ws, C0, C1);
    mk_q4_mma_store_tile8(arena + mt.y, mt.ys, mx.p.row0, rows, mt.m, col0, mx.p.flags, lane, C0);
    if (col0 + 8u < mt.m) {
        mk_q4_mma_store_tile8(arena + mt.y, mt.ys, mx.p.row0, rows, mt.m, col0 + 8u, mx.p.flags, lane, C1);
    }
}

// Shared helper: loads 64 Q4 weights across 4 lanes per row, unpacks 32 weights per substep into Ws[8][36],
// and accumulates into C over two BK=32 substeps using exact IEEE FP32 simdgroup_float8x8.
inline void mk_q4_g64_fp32_k64_mma_step(
    device const uchar *wb, ulong w_row,
    device const uchar *sb, ulong s_off, uint sdtype,
    device const uchar *bb, ulong b_off, uint bdtype,
    ulong gr, uint k, uint q_id, uint base_l,
    threadgroup float *dst_ws, threadgroup float *my_ws,
    const device float *xa_row0, uint xs, const device float *xa_elem,
    bool sm_ok, bool round_in, bool direct_a,
    thread simdgroup_float8x8 &C) {
    const float sb_v = (q_id < 2u)
        ? mk_load_sb_fast((q_id == 0u) ? sb : bb, (q_id == 0u) ? s_off : b_off, (q_id == 0u) ? sdtype : bdtype, gr)
        : 0.0f;
    const float sc = simd_shuffle(sb_v, base_l);
    const float bi = simd_shuffle(sb_v, base_l + 1u);
    const uint2 w8 = mk_load_u2_4lane_shuf(wb, w_row + ulong(k >> 1u), q_id);
    const uint px = simd_shuffle(w8.x, base_l + (q_id ^ 2u));
    const uint py = simd_shuffle(w8.y, base_l + (q_id ^ 2u));
    const uint s0_w = (q_id < 2u) ? w8.x : py;
    const uint s1_w = (q_id < 2u) ? px : w8.y;

    #pragma unroll
    for (uint sub = 0u; sub < 2u; ++sub) {
        mk_unpack_u32_f4(reinterpret_cast<threadgroup float4 *>(dst_ws), (sub == 0u) ? s0_w : s1_w, sc, bi);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint k8 = 0u; k8 < 32u; k8 += 8u) {
            simdgroup_float8x8 af, bm;
            if (direct_a) {
                simdgroup_load(af, xa_row0 + k + sub * 32u + k8, xs, ulong2(0), false);
            } else {
                float2 av = float2(0.0f);
                if (sm_ok) {
                    av = *reinterpret_cast<const device float2 *>(xa_elem + k + sub * 32u + k8);
                    if (round_in) av = float2(mk_bf16(av.x), mk_bf16(av.y));
                }
                af.thread_elements()[0] = av.x;
                af.thread_elements()[1] = av.y;
            }
            simdgroup_load(bm, my_ws + k8, 36u, ulong2(0), true);
            simdgroup_multiply_accumulate(C, af, bm, C);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template <uint SIMDS>
inline void mk_q4_g64_fp32_mma_intg_impl(
    device const uchar *wb, device const uchar *sb, device const uchar *bb,
    device float *arena, constant MK &p,
    threadgroup float *Ws, uint col0, uint simd, uint lane) {
    const uint rows = min(p.rows, 8u);
    const uint k_chunk = p.n / SIMDS;
    const uint ks = simd * k_chunk;
    const uint ke = ks + k_chunk;
    const bool round_in = (p.flags & MK_ROUND_BF16) != 0u;
    const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;
    const bool direct_a = ((p.flags & MK_ROWS8_PAD) != 0u) && !round_in;

    const uint r_id = lane >> 2u;
    const uint q_id = lane & 3u;
    const uint base_l = lane & ~3u;
    const uint col_l = min(col0 + r_id, p.m - 1u);
    const ulong ng = ulong(p.n >> 6u);
    const ulong w_row = p.w + ulong(col_l) * ulong(p.n >> 1u);
    const ulong gr_row = ulong(col_l) * ng;
    threadgroup float *my_ws = Ws + simd * (8u * 36u);
    const uint col_off = ((q_id & 1u) * 16u) + ((q_id >> 1u) * 8u);
    threadgroup float *dst_ws = my_ws + r_id * 36u + col_off;

    const uint qid = lane >> 2u;
    const uint sm = (qid & 4u) + ((lane >> 1u) & 3u);
    const uint sn = ((qid & 2u) << 1u) + ((lane & 1u) << 1u);
    const bool sm_ok = !direct_a && (sm < rows);
    const device float *xa_row0 = arena + p.x + ulong(p.row0) * p.xs;
    const device float *xa_elem = sm_ok ? (arena + p.x + ulong(p.row0 + sm) * p.xs + sn) : nullptr;

    simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint k = ks; k < ke; k += 64u) {
        mk_q4_g64_fp32_k64_mma_step(
            wb, w_row, sb, p.s, p.sdtype, bb, p.b, p.bdtype,
            gr_row + ulong(k >> 6u), k, q_id, base_l, dst_ws, my_ws,
            xa_row0, p.xs, xa_elem, sm_ok, round_in, direct_a, C);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_store(C, Ws + simd * 64u, 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint tid = simd * 32u + lane;
    if (tid < 64u) {
        const uint rm = tid >> 3u, rr = tid & 7u;
        const uint oc = col0 + rr;
        if (rm < rows && oc < p.m) {
            float v = 0.0f;
            #pragma unroll
            for (uint sg = 0u; sg < SIMDS; ++sg) v += Ws[sg * 64u + tid];
            if (p.pad_k != 0u) {
                const float g = v / float(p.heads);
                v = (oc < p.pad_k) ? (g * mk_sigmoid(g)) : (2.0f * mk_sigmoid(g));
            }
            arena[p.y + ulong(p.row0 + rm) * p.ys + oc] = round_out ? mk_bf16(v) : v;
        }
    }
}

// 16-SIMD in-TG split-K exact IEEE FP32 BN=8 BK=32 Q4 g64 MMA (rows=2..8, n%1024==0).
// Optional hyper_low_gate epilogue when p.pad_k != 0. Grid: ((p.m + 7) / 8) * 512, group 512.
kernel void mk_q4_g64_fp32_mma_intg_sk16_bn8(
    device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
    device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
    constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float Ws[16u * 8u * 36u];
    const uint col0 = tgid * 8u;
    if (col0 >= p.m) return;
    mk_q4_g64_fp32_mma_intg_impl<16u>(wb, sb, bb, arena, p, Ws, col0, simd, lane);
}

// 8-SIMD in-TG split-K exact IEEE FP32 BN=8 BK=32 Q4 g64 MMA (rows=2..8, n%512==0).
// Optional hyper_low_gate epilogue when p.pad_k != 0. Grid: ((p.m + 7) / 8) * 256, group 256.
kernel void mk_q4_g64_fp32_mma_intg_sk8_bn8(
    device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
    device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
    constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float Ws[8u * 8u * 36u];
    const uint col0 = tgid * 8u;
    if (col0 >= p.m) return;
    mk_q4_g64_fp32_mma_intg_impl<8u>(wb, sb, bb, arena, p, Ws, col0, simd, lane);
}

// 4-SIMD in-TG split-K exact IEEE FP32 BN=8 BK=32 Q4 g64 MMA (rows=2..8, n%256==0).
// Grid: ((p.m + 7) / 8) * 128, group 128.
kernel void mk_q4_g64_fp32_mma_intg_sk4_bn8(
    device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
    device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
    constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float Ws[4u * 8u * 36u];
    const uint col0 = tgid * 8u;
    if (col0 >= p.m) return;
    mk_q4_g64_fp32_mma_intg_impl<4u>(wb, sb, bb, arena, p, Ws, col0, simd, lane);
}

// 8-SIMD in-TG split-K exact IEEE FP32 fused GLU BN=8 BK=32 Q4 g64 MMA (rows=2..8, n%512==0).
// Grid: ((mat[0].m + 7) / 8) * 256, group 256. Buffers: 0=shared w/s/b, 1=arena.
kernel void mk_q4_g64_fp32_mma_glu_intg_sk8_bn8(
    device const uchar *wb [[buffer(0)]], device float *arena [[buffer(1)]],
    constant MKX &mx [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constant MK &p = mx.p;
    constant MKMat &mg = mx.mat[0];
    constant MKMat &mu = mx.mat[1];
    const uint m = mg.m;
    const uint col0 = tgid * 8u;
    if (col0 >= m) return;

    threadgroup float Ws[8u * 8u * 36u];
    const uint rows = min(p.rows, 8u);
    const uint k_chunk = p.n >> 3u;
    const uint ks = simd * k_chunk;
    const uint ke = ks + k_chunk;
    const bool round_in = (p.flags & MK_ROUND_BF16) != 0u;
    const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;
    const bool direct_a = ((p.flags & MK_ROWS8_PAD) != 0u) && !round_in;

    const uint r_id = lane >> 2u;
    const uint q_id = lane & 3u;
    const uint base_l = lane & ~3u;
    const uint col_l = min(col0 + r_id, m - 1u);
    const ulong ng = ulong(p.n >> 6u);
    const ulong row_bytes = ulong(p.n >> 1u);
    const ulong w_row_g = mg.w + ulong(col_l) * row_bytes;
    const ulong w_row_u = mu.w + ulong(col_l) * row_bytes;
    const ulong gr_row = ulong(col_l) * ng;
    threadgroup float *my_ws = Ws + simd * (8u * 36u);
    const uint col_off = ((q_id & 1u) * 16u) + ((q_id >> 1u) * 8u);
    threadgroup float *dst_ws = my_ws + r_id * 36u + col_off;

    const uint qid = lane >> 2u;
    const uint sm = (qid & 4u) + ((lane >> 1u) & 3u);
    const uint sn = ((qid & 2u) << 1u) + ((lane & 1u) << 1u);
    const bool sm_ok = !direct_a && (sm < rows);
    const device float *xa_row0 = arena + p.x + ulong(p.row0) * p.xs;
    const device float *xa_elem = sm_ok ? (arena + p.x + ulong(p.row0 + sm) * p.xs + sn) : nullptr;

    simdgroup_float8x8 G = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 U = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint k = ks; k < ke; k += 64u) {
        const ulong gr = gr_row + ulong(k >> 6u);
        mk_q4_g64_fp32_k64_mma_step(
            wb, w_row_g, wb, mg.s, mg.sdtype, wb, mg.b, mg.bdtype,
            gr, k, q_id, base_l, dst_ws, my_ws, xa_row0, p.xs, xa_elem, sm_ok, round_in, direct_a, G);
        mk_q4_g64_fp32_k64_mma_step(
            wb, w_row_u, wb, mu.s, mu.sdtype, wb, mu.b, mu.bdtype,
            gr, k, q_id, base_l, dst_ws, my_ws, xa_row0, p.xs, xa_elem, sm_ok, round_in, direct_a, U);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_store(G, Ws + simd * 64u, 8u);
    simdgroup_store(U, Ws + 512u + simd * 64u, 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint tid = simd * 32u + lane;
    if (tid < 64u) {
        const uint rm = tid >> 3u, rr = tid & 7u;
        const uint oc = col0 + rr;
        if (rm < rows && oc < m) {
            float gv = 0.0f, uv = 0.0f;
            #pragma unroll
            for (uint sg = 0u; sg < 8u; ++sg) {
                gv += Ws[sg * 64u + tid];
                uv += Ws[512u + sg * 64u + tid];
            }
            const float va = mk_act(gv, mx.act_a);
            const float vb = mk_act(uv, mx.act_b);
            const float res = (mx.kind == 0u) ? (va + vb) : (va * vb);
            arena[p.y + ulong(p.row0 + rm) * p.ys + oc] = round_out ? mk_bf16(res) : res;
        }
    }
}

// Stage 1 split-K exact FP32 Q4 g64 streaming kernel (4 SIMDs, 2 rows/SIMD = 8 cols/TG, BK=512).
// p.taps = sk (split count), p.n % (p.taps * 512) == 0, rows <= 8.
// Grid: p.taps * ((p.m + 7) / 8) * 128, group 128. Buffers: 0=wb, 1=sb, 2=bb, 3=arena, 4=splitk.
kernel void mk_q4_g64_fp32_c512_r2_sk(
    device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
    device const uchar *bb [[buffer(2)]], device const float *arena [[buffer(3)]],
    device float *splitk [[buffer(4)]], constant MK &p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint n_tgs = (p.m + 7u) / 8u;
    const uint sk_idx = tgid / n_tgs;
    const uint col0 = (tgid % n_tgs) * 8u + simd * 2u;
    if (col0 >= p.m || sk_idx >= p.taps) return;

    const uint rows = min(p.rows, 8u);
    const uint k_chunk = p.n / p.taps;
    const uint ks = sk_idx * k_chunk;
    const uint ke = ks + k_chunk;
    const bool round_in = (p.flags & MK_ROUND_BF16) != 0u;

    const uint g_in = lane >> 2u;
    const uint k_off = lane * 16u;
    const ulong ng = ulong(p.n >> 6u);
    const ulong row_wb = ulong(p.n >> 1u);
    const uint col1 = min(col0 + 1u, p.m - 1u);
    const bool has_r1 = (col0 + 1u) < p.m;
    const float4 odd = float4(1.0f, 0.0625f, 1.0f, 0.0625f);

    float tot0[8], tot1[8];
    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) { tot0[r] = 0.0f; tot1[r] = 0.0f; }

    for (uint k = ks; k < ke; k += 512u) {
        const ulong g0 = ulong(k >> 6u);
        const uint2 w0 = mk_load_u2_shuf(wb, p.w + ulong(col0) * row_wb + ulong(k >> 1u), lane);
        const uint2 w1 = mk_load_u2_shuf(wb, p.w + ulong(col1) * row_wb + ulong(k >> 1u), lane);
        const float sc0 = mk_load_sb_grp8(sb, p.s, p.sdtype, ulong(col0) * ng + g0, g_in, lane);
        const float bi0 = mk_load_sb_grp8(bb, p.b, p.bdtype, ulong(col0) * ng + g0, g_in, lane);
        const float sc1 = mk_load_sb_grp8(sb, p.s, p.sdtype, ulong(col1) * ng + g0, g_in, lane);
        const float bi1 = mk_load_sb_grp8(bb, p.b, p.bdtype, ulong(col1) * ng + g0, g_in, lane);

        float d0[8], d1[8], xs[8];
        #pragma unroll
        for (uint r = 0u; r < 8u; ++r) { d0[r] = 0.0f; d1[r] = 0.0f; xs[r] = 0.0f; }

        #pragma unroll
        for (uint q = 0u; q < 4u; ++q) {
            const uint kk = k + k_off + q * 4u;
            const uint sh = (q & 1u) * 16u, idx = q >> 1u;
            const uint h0 = (w0[idx] >> sh) & 0xffffu;
            const uint h1 = (w1[idx] >> sh) & 0xffffu;
            const float4 v0 = float4(float(h0 & 0xfu), float(h0 & 0xf0u), float((h0 >> 8u) & 0xfu), float((h0 >> 8u) & 0xf0u));
            const float4 v1 = float4(float(h1 & 0xfu), float(h1 & 0xf0u), float((h1 >> 8u) & 0xfu), float((h1 >> 8u) & 0xf0u));
            #pragma unroll
            for (uint r = 0u; r < 8u; ++r) {
                if (r < rows) {
                    float4 xv = mk_round_f4(*reinterpret_cast<const device float4 *>(arena + p.x + ulong(p.row0 + r) * p.xs + kk), round_in);
                    xs[r] += (xv.x + xv.y) + (xv.z + xv.w);
                    xv *= odd;
                    d0[r] = fma(v0.x, xv.x, fma(v0.y, xv.y, fma(v0.z, xv.z, fma(v0.w, xv.w, d0[r]))));
                    d1[r] = fma(v1.x, xv.x, fma(v1.y, xv.y, fma(v1.z, xv.z, fma(v1.w, xv.w, d1[r]))));
                }
            }
        }
        #pragma unroll
        for (uint r = 0u; r < 8u; ++r) {
            if (r < rows) {
                tot0[r] = fma(d0[r], sc0, fma(xs[r], bi0, tot0[r]));
                tot1[r] = fma(d1[r], sc1, fma(xs[r], bi1, tot1[r]));
            }
        }
    }

    for (uint r = 0u; r < rows; ++r) {
        const float s0 = simd_sum(tot0[r]);
        const float s1 = has_r1 ? simd_sum(tot1[r]) : 0.0f;
        if (lane == 0u) {
            const ulong dst_base = (ulong(sk_idx) * rows + r) * p.m;
            splitk[dst_base + col0] = s0;
            if (has_r1) splitk[dst_base + col1] = s1;
        }
    }
}

// Stage 2 split-K reduction with optional hyper_low_gate epilogue (when p.pad_k != 0).
// Grid: p.rows * p.m, Buffers: 0=splitk, 1=arena.
kernel void mk_q4_g64_splitk_reduce_epilogue(
    device const float *splitk [[buffer(0)]], device float *arena [[buffer(1)]],
    constant MK &p [[buffer(8)]], uint gid [[thread_position_in_grid]]) {
    const uint tot = p.rows * p.m;
    if (gid >= tot) return;
    const uint r = gid / p.m;
    const uint col = gid % p.m;
    float v = 0.0f;
    for (uint k = 0u; k < p.taps; ++k) {
        v += splitk[(ulong(k) * p.rows + r) * p.m + col];
    }
    if (p.pad_k != 0u) {
        const float g = v / float(p.heads);
        v = (col < p.pad_k) ? (g * mk_sigmoid(g)) : (2.0f * mk_sigmoid(g));
    }
    if ((p.flags & MK_ROUND_OUT) != 0u) v = mk_bf16(v);
    arena[p.y + ulong(p.row0 + r) * p.ys + col] = v;
}

// Exact IEEE FP32 4-SIMD stream-parallel fused w_up + hyper_mix (n==256, heads==4, rows=2..8).
// Grid: ((p.m + 7) / 8) * 128, group 128. Buffers: 0=wb, 1=sb, 2=bb, 3=arena.
kernel void mk_q4_g64_hyper_up_mix_fp32_4s(
    device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
    device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
    constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint c0 = tgid * 8u;
    if (c0 >= p.m) return;
    const uint rows = min(p.rows, 8u);
    const bool round_in = (p.flags & MK_ROUND_BF16) != 0u;
    const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;
    const bool direct_a = ((p.flags & MK_ROWS8_PAD) != 0u) && !round_in;

    threadgroup float Ws[4u * 8u * 36u];
    threadgroup float *my_ws = Ws + simd * (8u * 36u);

    const uint r_id = lane >> 2u;
    const uint q_id = lane & 3u;
    const uint base_l = lane & ~3u;
    const ulong orow = ulong(simd) * p.m + min(c0 + r_id, p.m - 1u);
    const ulong w_row = p.w + orow * 128ul;
    const ulong gr_row = orow * 4ul;
    const uint col_off = ((q_id & 1u) * 16u) + ((q_id >> 1u) * 8u);
    threadgroup float *dst_ws = my_ws + r_id * 36u + col_off;

    const uint qid = lane >> 2u;
    const uint sm = (qid & 4u) + ((lane >> 1u) & 3u);
    const uint sn = ((qid & 2u) << 1u) + ((lane & 1u) << 1u);
    const bool sm_ok = !direct_a && (sm < rows);
    const device float *xa_row0 = arena + p.x + ulong(p.row0) * p.xs;
    const device float *xa_elem = sm_ok ? (arena + p.x + ulong(p.row0 + sm) * p.xs + sn) : nullptr;

    simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    #pragma unroll
    for (uint k = 0u; k < 256u; k += 64u) {
        mk_q4_g64_fp32_k64_mma_step(
            wb, w_row, sb, p.s, p.sdtype, bb, p.b, p.bdtype,
            gr_row + ulong(k >> 6u), k, q_id, base_l, dst_ws, my_ws,
            xa_row0, p.xs, xa_elem, sm_ok, round_in, direct_a, C);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_store(C, Ws + simd * 64u, 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint tid = simd * 32u + lane;
    if (tid < 64u) {
        const uint rm = tid >> 3u, rn = tid & 7u;
        const uint oc = c0 + rn;
        if (rm < rows && oc < p.m) {
            const ulong n_off = p.z + ulong(p.row0 + rm) * p.zs + oc;
            const float m0 = arena[n_off + ulong(0u) * p.m] * mk_sigmoid(Ws[0u * 64u + tid]);
            const float m1 = arena[n_off + ulong(1u) * p.m] * mk_sigmoid(Ws[1u * 64u + tid]);
            const float m2 = arena[n_off + ulong(2u) * p.m] * mk_sigmoid(Ws[2u * 64u + tid]);
            const float m3 = arena[n_off + ulong(3u) * p.m] * mk_sigmoid(Ws[3u * 64u + tid]);
            const float val = ((m0 + m1) + (m2 + m3)) * 0.25f;
            arena[p.y + ulong(p.row0 + rm) * p.ys + oc] = round_out ? mk_bf16(val) : val;
        }
    }
}

template <uint SIMDS>
inline void mk_bf16_fp32_mma_intg_impl(
    device const uchar *w, device float *arena, constant MK &p,
    threadgroup float *Ws, uint col0, uint simd, uint lane) {
    const uint rows = min(p.rows, 8u);
    const uint k_chunk = p.n / SIMDS;
    const uint ks = simd * k_chunk;
    const uint ke = ks + k_chunk;
    const bool round_in = (p.flags & MK_ROUND_BF16) != 0u;
    const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;
    const bool direct_a = ((p.flags & MK_ROWS8_PAD) != 0u) && !round_in;

    const uint r_id = lane >> 2u;
    const uint q_id = lane & 3u;
    const uint col_l = min(col0 + r_id, p.m - 1u);
    const ulong w_row = p.w + ulong(col_l) * ulong(p.n) * 2ul;
    threadgroup float *my_ws = Ws + simd * (8u * 36u);
    threadgroup float4 *dst4 = reinterpret_cast<threadgroup float4 *>(my_ws + r_id * 36u + q_id * 8u);

    const uint qid = lane >> 2u;
    const uint sm = (qid & 4u) + ((lane >> 1u) & 3u);
    const uint sn = ((qid & 2u) << 1u) + ((lane & 1u) << 1u);
    const bool sm_ok = !direct_a && (sm < rows);
    const device float *xa_row0 = arena + p.x + ulong(p.row0) * p.xs;
    const device float *xa_elem = sm_ok ? (arena + p.x + ulong(p.row0 + sm) * p.xs + sn) : nullptr;

    simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint k = ks; k < ke; k += 32u) {
        const uint4 cw = mk_load_u4_4lane_shuf(w, w_row + ulong(k) * 2ul, q_id);
        dst4[0] = float4(as_type<float>((cw.x & 0xffffu) << 16u), as_type<float>(cw.x & 0xffff0000u),
                         as_type<float>((cw.y & 0xffffu) << 16u), as_type<float>(cw.y & 0xffff0000u));
        dst4[1] = float4(as_type<float>((cw.z & 0xffffu) << 16u), as_type<float>(cw.z & 0xffff0000u),
                         as_type<float>((cw.w & 0xffffu) << 16u), as_type<float>(cw.w & 0xffff0000u));
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint k8 = 0u; k8 < 32u; k8 += 8u) {
            simdgroup_float8x8 af, bm;
            if (direct_a) {
                simdgroup_load(af, xa_row0 + k + k8, p.xs, ulong2(0), false);
            } else {
                float2 av = float2(0.0f);
                if (sm_ok) {
                    av = *reinterpret_cast<const device float2 *>(xa_elem + k + k8);
                    if (round_in) av = float2(mk_bf16(av.x), mk_bf16(av.y));
                }
                af.thread_elements()[0] = av.x;
                af.thread_elements()[1] = av.y;
            }
            simdgroup_load(bm, my_ws + k8, 36u, ulong2(0), true);
            simdgroup_multiply_accumulate(C, af, bm, C);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_store(C, Ws + simd * 64u, 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint tid = simd * 32u + lane;
    if (tid < 64u) {
        const uint rm = tid >> 3u, rr = tid & 7u;
        const uint oc = col0 + rr;
        if (rm < rows && oc < p.m) {
            float v = 0.0f;
            #pragma unroll
            for (uint sg = 0u; sg < SIMDS; ++sg) v += Ws[sg * 64u + tid];
            arena[p.y + ulong(p.row0 + rm) * p.ys + oc] = round_out ? mk_bf16(v) : v;
        }
    }
}

// 4-SIMD in-TG split-K exact IEEE FP32 BN=8 BK=32 BF16 MMA (rows=2..8, n%128==0).
// Grid: ((p.m + 7) / 8) * 128, group 128. Buffers: 0=w, 1=arena.
kernel void mk_bf16_fp32_mma_intg_sk4_bn8(
    device const uchar *w [[buffer(0)]], device float *arena [[buffer(1)]],
    constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float Ws[4u * 8u * 36u];
    const uint col0 = tgid * 8u;
    if (col0 >= p.m) return;
    mk_bf16_fp32_mma_intg_impl<4u>(w, arena, p, Ws, col0, simd, lane);
}

// 8-SIMD in-TG split-K exact IEEE FP32 BN=8 BK=32 BF16 MMA (rows=2..8, n%256==0).
// Grid: ((p.m + 7) / 8) * 256, group 256. Buffers: 0=w, 1=arena.
kernel void mk_bf16_fp32_mma_intg_sk8_bn8(
    device const uchar *w [[buffer(0)]], device float *arena [[buffer(1)]],
    constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float Ws[8u * 8u * 36u];
    const uint col0 = tgid * 8u;
    if (col0 >= p.m) return;
    mk_bf16_fp32_mma_intg_impl<8u>(w, arena, p, Ws, col0, simd, lane);
}

// ---- Wave 7B Fast-Path Exact IEEE FP32 MMA Kernels ----
// Preconditions guaranteed by caller: MK_ROWS8_PAD set, !round_in, !round_out, sdtype==2 && bdtype==2.

template <bool AL16 = false>
inline void mk_q4_g64_fp32_k128_u4_fast_step(
    device const uchar *wb_al, device const uchar *sb, device const uchar *bb,
    ulong s_off, ulong b_off, ulong gr0, uint k,
    uint q_id, uint base_l, uint rem, uint ws, uint sh, uint rsh,
    threadgroup float *my_ws, threadgroup float4 *dst4,
    const device float *xa_row0, uint xs,
    thread simdgroup_float8x8 &C) {
    const float sb_v = AL16
        ? mk_load_bf16_al2(((q_id & 1u) == 0u) ? sb : bb, (((q_id & 1u) == 0u) ? s_off : b_off) + (gr0 + ulong(q_id >> 1u)) * 2ul)
        : mk_load_bf16_u(((q_id & 1u) == 0u) ? sb : bb, (((q_id & 1u) == 0u) ? s_off : b_off) + (gr0 + ulong(q_id >> 1u)) * 2ul);
    const float sc0 = simd_shuffle(sb_v, base_l + 0u), bi0 = simd_shuffle(sb_v, base_l + 1u);
    const float sc1 = simd_shuffle(sb_v, base_l + 2u), bi1 = simd_shuffle(sb_v, base_l + 3u);
    const float sc0_16 = sc0 * 0.0625f, sc1_16 = sc1 * 0.0625f;
    const uint4 w16 = AL16
        ? reinterpret_cast<const device uint4 *>(wb_al + ulong(k >> 1u))[q_id]
        : mk_load_u4_4lane_hoist(wb_al, ulong(k >> 1u), q_id, rem, ws, sh, rsh);
    const uint e_lo = (q_id & 1u) ? w16.x : w16.y;
    const uint e_hi = (q_id & 1u) ? w16.z : w16.w;
    const uint s_lo = simd_shuffle_xor(e_lo, 1u);
    const uint s_hi = simd_shuffle_xor(e_hi, 1u);
    const uint a0 = (q_id & 1u) ? s_lo : w16.x;
    const uint a1 = (q_id & 1u) ? w16.y : s_lo;
    const uint a2 = (q_id & 1u) ? s_hi : w16.z;
    const uint a3 = (q_id & 1u) ? w16.w : s_hi;
    const uint t0 = simd_shuffle_xor((q_id < 2u) ? a2 : a0, 2u);
    const uint t1 = simd_shuffle_xor((q_id < 2u) ? a3 : a1, 2u);
    const uint sub_w[4] = {
        (q_id < 2u) ? a0 : t0,
        (q_id < 2u) ? a1 : t1,
        (q_id < 2u) ? t0 : a2,
        (q_id < 2u) ? t1 : a3,
    };
    #pragma unroll
    for (uint sub = 0u; sub < 4u; ++sub) {
        const float sc = (sub < 2u) ? sc0 : sc1;
        const float sc16 = (sub < 2u) ? sc0_16 : sc1_16;
        const float bi = (sub < 2u) ? bi0 : bi1;
        mk_unpack_u32_f4_sc16(dst4, sub_w[sub], sc, sc16, bi);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint k8 = 0u; k8 < 32u; k8 += 8u) {
            simdgroup_float8x8 af, bm;
            simdgroup_load(af, xa_row0 + k + sub * 32u + k8, xs, ulong2(0), false);
            simdgroup_load(bm, my_ws + k8, 36u, ulong2(0), true);
            simdgroup_multiply_accumulate(C, af, bm, C);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template <uint SIMDS, bool AL16 = false>
inline void mk_q4_g64_fp32_mma_intg_u4_fast_impl(
    device const uchar *wb, device const uchar *sb, device const uchar *bb,
    device float *arena, constant MK &p,
    threadgroup float *Ws, uint col0, uint simd, uint lane) {
    const uint rows = min(p.rows, 8u);
    const uint k_chunk = p.n / SIMDS;
    const uint ks = simd * k_chunk;
    const uint ke = ks + k_chunk;
    const uint r_id = lane >> 2u, q_id = lane & 3u, base_l = lane & ~3u;
    const uint col_l = min(col0 + r_id, p.m - 1u);
    const ulong ng = ulong(p.n >> 6u);
    const ulong w_row = p.w + ulong(col_l) * ulong(p.n >> 1u);
    const uint rem = AL16 ? 0u : uint(w_row & 15ul), ws = rem >> 2u, sh = (rem & 3u) * 8u, rsh = 32u - sh;
    const device uchar *wb_al = wb + (AL16 ? w_row : (w_row & ~15ul));
    const ulong gr_row = ulong(col_l) * ng;
    threadgroup float *my_ws = Ws + simd * (8u * 36u);
    threadgroup float4 *dst4 = reinterpret_cast<threadgroup float4 *>(my_ws + r_id * 36u + q_id * 8u);
    const device float *xa_row0 = arena + p.x + ulong(p.row0) * p.xs;

    simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint k = ks; k < ke; k += 128u) {
        mk_q4_g64_fp32_k128_u4_fast_step<AL16>(
            wb_al, sb, bb, p.s, p.b, gr_row + ulong(k >> 6u), k,
            q_id, base_l, rem, ws, sh, rsh, my_ws, dst4, xa_row0, p.xs, C);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_store(C, Ws + simd * 64u, 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint tid = simd * 32u + lane;
    if (tid < 64u) {
        const uint rm = tid >> 3u, rr = tid & 7u;
        const uint oc = col0 + rr;
        if (rm < rows && oc < p.m) {
            float v = 0.0f;
            #pragma unroll
            for (uint sg = 0u; sg < SIMDS; ++sg) v += Ws[sg * 64u + tid];
            if (p.pad_k != 0u) {
                const float g = v / float(p.heads);
                v = (oc < p.pad_k) ? (g * mk_sigmoid(g)) : (2.0f * mk_sigmoid(g));
            }
            arena[p.y + ulong(p.row0 + rm) * p.ys + oc] = v;
        }
    }
}

kernel void mk_q4_g64_fp32_mma_intg_sk16_bn8_u4_fast(
    device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
    device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
    constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float Ws[16u * 8u * 36u];
    const uint col0 = tgid * 8u;
    if (col0 >= p.m) return;
    mk_q4_g64_fp32_mma_intg_u4_fast_impl<16u>(wb, sb, bb, arena, p, Ws, col0, simd, lane);
}

kernel void mk_q4_g64_fp32_mma_intg_sk8_bn8_u4_fast(
    device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
    device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
    constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float Ws[8u * 8u * 36u];
    const uint col0 = tgid * 8u;
    if (col0 >= p.m) return;
    mk_q4_g64_fp32_mma_intg_u4_fast_impl<8u>(wb, sb, bb, arena, p, Ws, col0, simd, lane);
}

kernel void mk_q4_g64_fp32_mma_intg_sk8_bn8_u4_fast_al16(
    device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
    device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
    constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float Ws[8u * 8u * 36u];
    const uint col0 = tgid * 8u;
    if (col0 >= p.m) return;
    mk_q4_g64_fp32_mma_intg_u4_fast_impl<8u, true>(wb, sb, bb, arena, p, Ws, col0, simd, lane);
}

kernel void mk_q4_g64_fp32_mma_intg_sk4_bn8_u4_fast(
    device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
    device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
    constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float Ws[4u * 8u * 36u];
    const uint col0 = tgid * 8u;
    if (col0 >= p.m) return;
    mk_q4_g64_fp32_mma_intg_u4_fast_impl<4u>(wb, sb, bb, arena, p, Ws, col0, simd, lane);
}

kernel void mk_q4_g64_fp32_mma_intg_sk4_bn8_u4_fast_al16(
    device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
    device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
    constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float Ws[4u * 8u * 36u];
    const uint col0 = tgid * 8u;
    if (col0 >= p.m) return;
    mk_q4_g64_fp32_mma_intg_u4_fast_impl<4u, true>(wb, sb, bb, arena, p, Ws, col0, simd, lane);
}

kernel void mk_q4_g64_fp32_mma_glu_intg_sk8_bn8_u4_fast(
    device const uchar *wb [[buffer(0)]], device float *arena [[buffer(1)]],
    constant MKX &mx [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constant MK &p = mx.p;
    constant MKMat &mg = mx.mat[0];
    constant MKMat &mu = mx.mat[1];
    const uint m = mg.m;
    const uint col0 = tgid * 8u;
    if (col0 >= m) return;

    threadgroup float Ws[8u * 8u * 36u];
    const uint rows = min(p.rows, 8u);
    const uint k_chunk = p.n >> 3u;
    const uint ks = simd * k_chunk;
    const uint ke = ks + k_chunk;
    const uint r_id = lane >> 2u, q_id = lane & 3u, base_l = lane & ~3u;
    const uint col_l = min(col0 + r_id, m - 1u);
    const ulong ng = ulong(p.n >> 6u), row_bytes = ulong(p.n >> 1u);
    const ulong wrg = mg.w + ulong(col_l) * row_bytes;
    const ulong wru = mu.w + ulong(col_l) * row_bytes;
    const uint remg = uint(wrg & 15ul), wsg = remg >> 2u, shg = (remg & 3u) * 8u, rshg = 32u - shg;
    const uint remu = uint(wru & 15ul), wsu = remu >> 2u, shu = (remu & 3u) * 8u, rshu = 32u - shu;
    const device uchar *wbg_al = wb + (wrg & ~15ul), *wbu_al = wb + (wru & ~15ul);
    const ulong gr_row = ulong(col_l) * ng;
    threadgroup float *my_ws = Ws + simd * (8u * 36u);
    threadgroup float4 *dst4 = reinterpret_cast<threadgroup float4 *>(my_ws + r_id * 36u + q_id * 8u);
    const device float *xa_row0 = arena + p.x + ulong(p.row0) * p.xs;

    simdgroup_float8x8 G = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 U = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint k = ks; k < ke; k += 128u) {
        const ulong gr0 = gr_row + ulong(k >> 6u);
        mk_q4_g64_fp32_k128_u4_fast_step(
            wbg_al, wb, wb, mg.s, mg.b, gr0, k, q_id, base_l, remg, wsg, shg, rshg, my_ws, dst4, xa_row0, p.xs, G);
        mk_q4_g64_fp32_k128_u4_fast_step(
            wbu_al, wb, wb, mu.s, mu.b, gr0, k, q_id, base_l, remu, wsu, shu, rshu, my_ws, dst4, xa_row0, p.xs, U);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_store(G, Ws + simd * 64u, 8u);
    simdgroup_store(U, Ws + 512u + simd * 64u, 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint tid = simd * 32u + lane;
    if (tid < 64u) {
        const uint rm = tid >> 3u, rr = tid & 7u;
        const uint oc = col0 + rr;
        if (rm < rows && oc < m) {
            float gv = 0.0f, uv = 0.0f;
            #pragma unroll
            for (uint sg = 0u; sg < 8u; ++sg) {
                gv += Ws[sg * 64u + tid];
                uv += Ws[512u + sg * 64u + tid];
            }
            const float va = mk_act(gv, mx.act_a);
            const float vb = mk_act(uv, mx.act_b);
            arena[p.y + ulong(p.row0 + rm) * p.ys + oc] = (mx.kind == 0u) ? (va + vb) : (va * vb);
        }
    }
}

kernel void mk_q4_g64_hyper_up_mix_fp32_4s_u4_fast(
    device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
    device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
    constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint c0 = tgid * 8u;
    if (c0 >= p.m) return;
    const uint rows = min(p.rows, 8u);
    threadgroup float Ws[4u * 8u * 36u];
    threadgroup float *my_ws = Ws + simd * (8u * 36u);
    const uint r_id = lane >> 2u, q_id = lane & 3u, base_l = lane & ~3u;
    const ulong orow = ulong(simd) * p.m + min(c0 + r_id, p.m - 1u);
    const ulong w_row = p.w + orow * 128ul;
    const uint rem = uint(w_row & 15ul), ws = rem >> 2u, sh = (rem & 3u) * 8u, rsh = 32u - sh;
    const device uchar *wb_al = wb + (w_row & ~15ul);
    const ulong gr_row = orow * 4ul;
    threadgroup float4 *dst4 = reinterpret_cast<threadgroup float4 *>(my_ws + r_id * 36u + q_id * 8u);
    const device float *xa_row0 = arena + p.x + ulong(p.row0) * p.xs;

    simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    #pragma unroll
    for (uint k = 0u; k < 256u; k += 128u) {
        mk_q4_g64_fp32_k128_u4_fast_step(
            wb_al, sb, bb, p.s, p.b, gr_row + ulong(k >> 6u), k,
            q_id, base_l, rem, ws, sh, rsh, my_ws, dst4, xa_row0, p.xs, C);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_store(C, Ws + simd * 64u, 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint tid = simd * 32u + lane;
    if (tid < 64u) {
        const uint rm = tid >> 3u, rn = tid & 7u;
        const uint oc = c0 + rn;
        if (rm < rows && oc < p.m) {
            const ulong n_off = p.z + ulong(p.row0 + rm) * p.zs + oc;
            const float m0 = arena[n_off + ulong(0u) * p.m] * mk_sigmoid(Ws[0u * 64u + tid]);
            const float m1 = arena[n_off + ulong(1u) * p.m] * mk_sigmoid(Ws[1u * 64u + tid]);
            const float m2 = arena[n_off + ulong(2u) * p.m] * mk_sigmoid(Ws[2u * 64u + tid]);
            const float m3 = arena[n_off + ulong(3u) * p.m] * mk_sigmoid(Ws[3u * 64u + tid]);
            arena[p.y + ulong(p.row0 + rm) * p.ys + oc] = ((m0 + m1) + (m2 + m3)) * 0.25f;
        }
    }
}

template <uint SIMDS, bool AL16 = false>
inline void mk_q4_g64_fp32_mma_sk_bn16_bk32_fast_core(
    device float *arena, uint x_off, uint xs, uint row0, uint rows,
    device const uchar *wb, ulong w_off,
    device const uchar *sb, ulong s_off,
    device const uchar *bb, ulong b_off,
    uint y_off, uint ys, uint n, uint m, uint col0,
    uint simd, uint lane, threadgroup float *Ws) {
    const uint k_chunk = n / SIMDS;
    const uint ks = simd * k_chunk;
    const uint ke = ks + k_chunk;
    const uint r_id = lane >> 1u, h_id = lane & 1u, base_l = lane & ~1u;
    const uint col_l = min(col0 + r_id, m - 1u);
    const ulong w_row = w_off + ulong(col_l) * ulong(n >> 1u);
    const uint rem = AL16 ? 0u : uint(w_row & 15ul), ws = rem >> 2u, sh = (rem & 3u) * 8u, rsh = 32u - sh;
    const device uchar *wb_al = wb + (AL16 ? w_row : (w_row & ~15ul));
    const ulong gr_row = ulong(col_l) * ulong(n >> 6u);
    threadgroup float *my_ws = Ws + simd * (16u * 36u);
    threadgroup float4 *dst4 = reinterpret_cast<threadgroup float4 *>(my_ws + r_id * 36u + h_id * 16u);
    const device float *xa_row0 = arena + x_off + ulong(row0) * xs;

    simdgroup_float8x8 C0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint k = ks; k < ke; k += 64u) {
        const ulong gr = gr_row + ulong(k >> 6u);
        const float my_sb = AL16
            ? mk_load_bf16_al2((h_id == 0u) ? sb : bb, ((h_id == 0u) ? s_off : b_off) + gr * 2ul)
            : mk_load_bf16_u((h_id == 0u) ? sb : bb, ((h_id == 0u) ? s_off : b_off) + gr * 2ul);
        const float sc = simd_shuffle(my_sb, base_l), bi = simd_shuffle(my_sb, base_l + 1u);
        const float sc16 = sc * 0.0625f;
        const uint4 w16 = AL16
            ? reinterpret_cast<const device uint4 *>(wb_al + ulong(k >> 1u))[h_id]
            : mk_load_u4_2lane_hoist(wb_al, ulong(k >> 1u), h_id, rem, ws, sh, rsh);
        const uint ox = simd_shuffle_xor(w16.x, 1u), oy = simd_shuffle_xor(w16.y, 1u);
        const uint oz = simd_shuffle_xor(w16.z, 1u), ow = simd_shuffle_xor(w16.w, 1u);
        #pragma unroll
        for (uint sub = 0u; sub < 2u; ++sub) {
            const uint u0 = (sub == 0u) ? ((h_id == 0u) ? w16.x : oz) : ((h_id == 0u) ? ox : w16.z);
            const uint u1 = (sub == 0u) ? ((h_id == 0u) ? w16.y : ow) : ((h_id == 0u) ? oy : w16.w);
            mk_unpack_u32_f4_sc16(dst4 + 0u, u0, sc, sc16, bi);
            mk_unpack_u32_f4_sc16(dst4 + 2u, u1, sc, sc16, bi);
            const uint k_sub = k + sub * 32u;
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint k8 = 0u; k8 < 32u; k8 += 8u) {
                simdgroup_float8x8 af, B0, B1;
                simdgroup_load(af, xa_row0 + k_sub + k8, xs, ulong2(0), false);
                simdgroup_load(B0, my_ws + 0u * 36u + k8, 36u, ulong2(0), true);
                simdgroup_load(B1, my_ws + 8u * 36u + k8, 36u, ulong2(0), true);
                simdgroup_multiply_accumulate(C0, af, B0, C0);
                simdgroup_multiply_accumulate(C1, af, B1, C1);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_store(C0, Ws + simd * 128u, 16u);
    simdgroup_store(C1, Ws + simd * 128u + 8u, 16u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint tid = simd * 32u + lane;
    for (uint i = tid; i < 128u; i += SIMDS * 32u) {
        const uint rm = i >> 4u, rr = i & 15u;
        if (rm < rows && col0 + rr < m) {
            float v = 0.0f;
            #pragma unroll
            for (uint sg = 0u; sg < SIMDS; ++sg) v += Ws[sg * 128u + i];
            arena[y_off + ulong(row0 + rm) * ys + col0 + rr] = v;
        }
    }
}

kernel void mk_q4_g64_fp32_mma_multi_sk4_bn16_bk32_fast(
    device const uchar *wb [[buffer(0)]], device float *arena [[buffer(1)]],
    constant MKX &mx [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float Ws[4u * 16u * 36u];
    uint tile = tgid;
    uint mi = 0u;
    for (; mi < mx.count; ++mi) {
        const uint nt = (mx.mat[mi].m + 15u) / 16u;
        if (tile < nt) break;
        tile -= nt;
    }
    if (mi >= mx.count) return;
    constant MKMat &mt = mx.mat[mi];
    const uint col0 = tile * 16u;
    if (col0 >= mt.m) return;
    const uint rows = min(mx.p.rows, 8u);
    mk_q4_g64_fp32_mma_sk_bn16_bk32_fast_core<4u>(
        arena, mx.p.x, mx.p.xs, mx.p.row0, rows,
        wb, mt.w, wb, mt.s, wb, mt.b, mt.y, mt.ys,
        mx.p.n, mt.m, col0, simd, lane, Ws);
}

kernel void mk_q4_g64_fp32_mma_multi_sk4_bn16_bk32_fast_al16(
    device const uchar *wb [[buffer(0)]], device float *arena [[buffer(1)]],
    constant MKX &mx [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float Ws[4u * 16u * 36u];
    uint tile = tgid;
    uint mi = 0u;
    for (; mi < mx.count; ++mi) {
        const uint nt = (mx.mat[mi].m + 15u) / 16u;
        if (tile < nt) break;
        tile -= nt;
    }
    if (mi >= mx.count) return;
    constant MKMat &mt = mx.mat[mi];
    const uint col0 = tile * 16u;
    if (col0 >= mt.m) return;
    const uint rows = min(mx.p.rows, 8u);
    mk_q4_g64_fp32_mma_sk_bn16_bk32_fast_core<4u, true>(
        arena, mx.p.x, mx.p.xs, mx.p.row0, rows,
        wb, mt.w, wb, mt.s, wb, mt.b, mt.y, mt.ys,
        mx.p.n, mt.m, col0, simd, lane, Ws);
}

kernel void mk_q4_g64_fp32_mma_sk2_bn16_bk32_fast(
    device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
    device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
    constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float Ws[2u * 16u * 36u];
    const uint col0 = tgid * 16u;
    if (col0 >= p.m) return;
    const uint rows = min(p.rows, 8u);
    mk_q4_g64_fp32_mma_sk_bn16_bk32_fast_core<2u>(
        arena, p.x, p.xs, p.row0, rows,
        wb, p.w, sb, p.s, bb, p.b, p.y, p.ys,
        p.n, p.m, col0, simd, lane, Ws);
}

kernel void mk_bf16_fp32_mma_intg_sk8_bn4_128B_fast(
    device const uchar *w [[buffer(0)]], device float *arena [[buffer(1)]],
    constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint col0 = tgid * 4u;
    if (col0 >= p.m) return;
    threadgroup float Ws[8u * 8u * 68u];
    const uint rows = min(p.rows, 8u);
    const uint k_chunk = p.n >> 3u;
    const uint ks = simd * k_chunk, ke = ks + k_chunk;
    const uint r_id = lane >> 3u, q_id = lane & 7u;
    const uint col_l = min(col0 + r_id, p.m - 1u);
    const ulong w_row = p.w + ulong(col_l) * ulong(p.n) * 2ul;
    const uint rem = uint(w_row & 15ul), ws = rem >> 2u, sh = (rem & 3u) * 8u, rsh = 32u - sh;
    const device uchar *wb_al = w + (w_row & ~15ul);
    threadgroup float *my_ws = Ws + simd * (8u * 68u);
    threadgroup float4 *dst4 = reinterpret_cast<threadgroup float4 *>(my_ws + r_id * 68u + q_id * 8u);
    threadgroup float4 *z4 = reinterpret_cast<threadgroup float4 *>(my_ws + (4u + r_id) * 68u + q_id * 8u);
    z4[0] = float4(0.0f);
    z4[1] = float4(0.0f);
    const device float *xa_row0 = arena + p.x + ulong(p.row0) * p.xs;

    simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint k = ks; k < ke; k += 64u) {
        const uint4 cw = mk_load_u4_8lane_hoist(wb_al, ulong(k) * 2ul, q_id, rem, ws, sh, rsh);
        dst4[0] = float4(as_type<float>((cw.x & 0xffffu) << 16u), as_type<float>(cw.x & 0xffff0000u),
                         as_type<float>((cw.y & 0xffffu) << 16u), as_type<float>(cw.y & 0xffff0000u));
        dst4[1] = float4(as_type<float>((cw.z & 0xffffu) << 16u), as_type<float>(cw.z & 0xffff0000u),
                         as_type<float>((cw.w & 0xffffu) << 16u), as_type<float>(cw.w & 0xffff0000u));
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint k8 = 0u; k8 < 64u; k8 += 8u) {
            simdgroup_float8x8 af, bm;
            simdgroup_load(af, xa_row0 + k + k8, p.xs, ulong2(0), false);
            simdgroup_load(bm, my_ws + k8, 68u, ulong2(0), true);
            simdgroup_multiply_accumulate(C, af, bm, C);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_store(C, Ws + simd * 64u, 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint tid = simd * 32u + lane;
    if (tid < 32u) {
        const uint rm = tid >> 2u, rr = tid & 3u;
        const uint oc = col0 + rr;
        if (rm < rows && oc < p.m) {
            const uint idx = rm * 8u + rr;
            float v = 0.0f;
            #pragma unroll
            for (uint sg = 0u; sg < 8u; ++sg) v += Ws[sg * 64u + idx];
            arena[p.y + ulong(p.row0 + rm) * p.ys + oc] = v;
        }
    }
}

// Fast T=1 streaming Q4 g64 decode linear (rows==1, n%1024==0, 4 SIMDs/TG, 4 rows/SIMD).
// Grid: ((p.m + 15) / 16) * 128, group 128. Buffers: 0=wb, 1=sb, 2=bb, 3=arena.
kernel void mk_linear_q4_t1_r4_shuf(
    device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
    device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
    constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint col0 = (tgid * 4u + simd) * 4u;
    if (col0 >= p.m) return;
    const bool round_in = (p.flags & MK_ROUND_BF16) != 0u;
    const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;
    const uint g_in = lane >> 1u;
    const uint k_off = lane * 32u;
    const ulong ng = ulong(p.n >> 6u);
    const ulong row_wb = ulong(p.n >> 1u);
    const device float *x_base = arena + p.x + ulong(p.row0) * p.xs;
    const float4 odd = float4(1.0f, 0.0625f, 1.0f, 0.0625f);

    float tot[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint k = 0u; k < p.n; k += 1024u) {
        const ulong g0 = ulong(k >> 6u);
        const uint4 w0 = mk_load_u4_shuf(wb, p.w + ulong(min(col0 + 0u, p.m - 1u)) * row_wb + ulong(k >> 1u), lane);
        const uint4 w1 = mk_load_u4_shuf(wb, p.w + ulong(min(col0 + 1u, p.m - 1u)) * row_wb + ulong(k >> 1u), lane);
        const uint4 w2 = mk_load_u4_shuf(wb, p.w + ulong(min(col0 + 2u, p.m - 1u)) * row_wb + ulong(k >> 1u), lane);
        const uint4 w3 = mk_load_u4_shuf(wb, p.w + ulong(min(col0 + 3u, p.m - 1u)) * row_wb + ulong(k >> 1u), lane);
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f, xsum = 0.0f;
        const device float4 *xp = reinterpret_cast<const device float4 *>(x_base + k + k_off);
        #pragma unroll
        for (uint q = 0u; q < 8u; ++q) {
            float4 xv = mk_round_f4(xp[q], round_in);
            xsum += (xv.x + xv.y) + (xv.z + xv.w);
            xv *= odd;
            const uint sh = (q & 1u) * 16u, idx = q >> 1u;
            d0 += mk_dot4_hw((w0[idx] >> sh) & 0xffffu, xv);
            d1 += mk_dot4_hw((w1[idx] >> sh) & 0xffffu, xv);
            d2 += mk_dot4_hw((w2[idx] >> sh) & 0xffffu, xv);
            d3 += mk_dot4_hw((w3[idx] >> sh) & 0xffffu, xv);
        }
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            const uint col = min(col0 + r, p.m - 1u);
            const ulong gr = ulong(col) * ng + g0;
            const float sc = mk_load_sb_grp16(sb, p.s, p.sdtype, gr, g_in, lane);
            const float bi = mk_load_sb_grp16(bb, p.b, p.bdtype, gr, g_in, lane);
            const float dr = (r == 0u) ? d0 : ((r == 1u) ? d1 : ((r == 2u) ? d2 : d3));
            tot[r] = fma(dr, sc, fma(xsum, bi, tot[r]));
        }
    }
    device float *yp = arena + p.y + ulong(p.row0) * p.ys;
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        if (col0 + r < p.m) {
            const float s = simd_sum(tot[r]);
            if (lane == 0u) yp[col0 + r] = round_out ? mk_bf16(s) : s;
        }
    }
}

// ---- Wave 8 4-Bucket Concurrent Indirect MoE Kernels ----

inline void mk_group_bucket4_tasks_tg(
    uint n_pairs, uint num_experts, uint gu_ntiles, uint dn_ntiles, uint b4_regmma_tgs,
    threadgroup uint *tg_eid, threadgroup uint *tg_pair,
    threadgroup atomic_uint *counts, threadgroup atomic_uint *cursors,
    threadgroup uint *e_base, threadgroup uint *sorted_pairs, threadgroup uint *s_tot,
    device uint *group_buf, uint lid, uint simd, uint lane) {
    atomic_store_explicit(&counts[lid], 0u, memory_order_relaxed);
    atomic_store_explicit(&cursors[lid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lid < n_pairs) {
        const uint e = tg_eid[lid];
        if (e < num_experts) atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint cnt = (lid < num_experts) ? atomic_load_explicit(&counts[lid], memory_order_relaxed) : 0u;
    uint e_off = simd_prefix_exclusive_sum(cnt);
    if (lane == 31u) s_tot[simd] = e_off + cnt;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint grp_base = 0u;
    for (uint sg = 0u; sg < 8u; ++sg) {
        if (sg < simd) grp_base += s_tot[sg];
    }
    e_off += grp_base;
    if (lid < num_experts) e_base[lid] = e_off;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lid < n_pairs) {
        const uint e = tg_eid[lid];
        if (e < num_experts) {
            const uint pos = e_base[e] + atomic_fetch_add_explicit(&cursors[e], 1u, memory_order_relaxed);
            if (pos < 128u) sorted_pairs[pos] = tg_pair[lid];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint full4 = cnt >> 2u;
    const uint rem = cnt & 3u;
    const uint add4 = ((rem == 1u) ? 1u : 0u)
                    | ((rem == 2u) ? (1u << 8u) : 0u)
                    | ((rem == 3u) ? (1u << 16u) : 0u)
                    | (full4 << 24u);
    uint off4 = simd_prefix_exclusive_sum(add4);
    if (lane == 31u) s_tot[simd] = off4 + add4;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint grp4 = 0u, tot4 = 0u;
    #pragma unroll
    for (uint sg = 0u; sg < 8u; ++sg) {
        if (sg < simd) grp4 += s_tot[sg];
        tot4 += s_tot[sg];
    }
    off4 += grp4;
    if (lid < 4u) {
        const uint b_tot = (tot4 >> (lid * 8u)) & 0xffu;
        group_buf[lid * 3u + 0u] = gu_ntiles;
        group_buf[lid * 3u + 1u] = b_tot;
        group_buf[lid * 3u + 2u] = 1u;
        group_buf[12u + lid * 3u + 0u] = dn_ntiles;
        group_buf[12u + lid * 3u + 1u] = b_tot;
        group_buf[12u + lid * 3u + 2u] = 1u;
        group_buf[24u + lid] = b_tot;
        if (lid == 3u) {
            group_buf[28u] = (b4_regmma_tgs != 0u) ? b4_regmma_tgs : ((gu_ntiles + 7u) >> 3u);
            group_buf[29u] = b_tot;
            group_buf[30u] = 1u;
        }
    }
    // Deterministic per-expert ordering so full4 vs rem bucket assignment never depends on atomic scheduling.
    if (lid < num_experts && full4 != 0u && rem != 0u) {
        for (uint a = 1u; a < cnt; ++a) {
            const uint key = sorted_pairs[e_off + a];
            uint b = a;
            while (b > 0u && sorted_pairs[e_off + b - 1u] > key) {
                sorted_pairs[e_off + b] = sorted_pairs[e_off + b - 1u];
                --b;
            }
            sorted_pairs[e_off + b] = key;
        }
    }
    if (full4 != 0u) {
        const uint b_off = (off4 >> 24u) & 0xffu;
        for (uint t = 0u; t < full4; ++t) {
            const ulong dst = 1472ul + ulong(b_off + t) * 6ul;
            const uint p0 = e_off + t * 4u;
            group_buf[dst + 0ul] = lid;
            group_buf[dst + 1ul] = 4u;
            group_buf[dst + 2ul] = sorted_pairs[p0 + 0u];
            group_buf[dst + 3ul] = sorted_pairs[p0 + 1u];
            group_buf[dst + 4ul] = sorted_pairs[p0 + 2u];
            group_buf[dst + 5ul] = sorted_pairs[p0 + 3u];
        }
    }
    if (rem != 0u) {
        const uint b = rem - 1u;
        const uint tb = (b == 0u) ? 32u : ((b == 1u) ? 800u : 1184u);
        const uint b_off = (off4 >> (b * 8u)) & 0xffu;
        const ulong dst = ulong(tb) + ulong(b_off) * 6ul;
        const uint p0 = e_off + full4 * 4u;
        group_buf[dst + 0ul] = lid;
        group_buf[dst + 1ul] = rem;
        group_buf[dst + 2ul] = sorted_pairs[p0];
        group_buf[dst + 3ul] = (rem >= 2u) ? sorted_pairs[p0 + 1u] : 0u;
        group_buf[dst + 4ul] = (rem >= 3u) ? sorted_pairs[p0 + 2u] : 0u;
        group_buf[dst + 5ul] = 0u;
    }
}

kernel void mk_qwen4_sh_scalar_route_tasks_b4(
    device const uchar *sw [[buffer(0)]], device const uchar *ss [[buffer(1)]],
    device const uchar *sb [[buffer(2)]], device float *arena [[buffer(3)]],
    device uint *group_buf [[buffer(4)]], constant MKX &mx [[buffer(8)]],
    uint lid [[thread_position_in_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    constant MK &p = mx.p;
    constant MKMat &mt = mx.mat[0];
    threadgroup uint tg_eid[128];
    threadgroup uint tg_pair[128];
    threadgroup atomic_uint counts[256];
    threadgroup atomic_uint cursors[256];
    threadgroup uint e_base[256];
    threadgroup uint sorted_pairs[128];
    threadgroup uint s_tot[8];

    if (simd < p.rows) {
        const uint row = p.row0 + simd;
        const bool round_in = (p.flags & MK_ROUND_BF16) != 0u;
        const bool round_out = (p.flags & MK_ROUND_OUT) != 0u;
        const uint g_in = lane >> 1u;
        const uint k_off = lane * 32u;
        const device float *xp_base = arena + p.z + ulong(row) * p.zs;
        const float4 odd = float4(1.0f, 0.0625f, 1.0f, 0.0625f);
        const bool al16 = ((mt.w & 15ul) == 0ul) && ((mt.s & 1ul) == 0ul) && ((mt.b & 1ul) == 0ul) && (mt.sdtype == 2u) && (mt.bdtype == 2u);
        float tot = 0.0f;
        for (uint k = 0u; k < p.dim; k += 1024u) {
            const uint4 w = al16
                ? *reinterpret_cast<const device uint4 *>(sw + mt.w + ulong(k >> 1u) + ulong(lane) * 16ul)
                : mk_load_u4_shuf(sw, mt.w + ulong(k >> 1u), lane);
            const device float4 *xp = reinterpret_cast<const device float4 *>(xp_base + k + k_off);
            float d = 0.0f, xsum = 0.0f;
            #pragma unroll
            for (uint q = 0u; q < 8u; ++q) {
                float4 xv = mk_round_f4(xp[q], round_in);
                xsum += (xv.x + xv.y) + (xv.z + xv.w);
                xv *= odd;
                const uint sh = (q & 1u) * 16u;
                d += mk_dot4_hw((w[q >> 1u] >> sh) & 0xffffu, xv);
            }
            const ulong g0 = ulong(k >> 6u);
            const float sc = al16 ? mk_load_bf16_al2(ss, mt.s + (g0 + g_in) * 2ul) : mk_load_sb_grp16(ss, mt.s, mt.sdtype, g0, g_in, lane);
            const float bi = al16 ? mk_load_bf16_al2(sb, mt.b + (g0 + g_in) * 2ul) : mk_load_sb_grp16(sb, mt.b, mt.bdtype, g0, g_in, lane);
            tot = fma(d, sc, fma(xsum, bi, tot));
        }
        const float scalar = simd_sum(tot);
        if (lane == 0u) {
            arena[p.every + ulong(row) * p.pad_k] = round_out ? mk_bf16(scalar) : scalar;
        }

        const uint eid = mk_topk_softmax_simd_reg(
            arena + p.x + ulong(row) * p.xs, p.n, p.m,
            arena + p.y + ulong(row) * p.ys, lane);
        if (lane < p.m) {
            const uint pidx = simd * p.m + lane;
            if (pidx < 128u) {
                tg_eid[pidx] = (eid < p.n) ? eid : 0xffffffffu;
                tg_pair[pidx] = (simd << 8u) | lane;
            }
        }
    }
    const uint n_pairs = min(p.rows * p.m, 128u);
    mk_group_bucket4_tasks_tg(n_pairs, p.n, p.pad_r, p.taps, p.kind, tg_eid, tg_pair,
                              counts, cursors, e_base, sorted_pairs, s_tot, group_buf, lid, simd, lane);
}

kernel void mk_route_topk_softmax_tasks_b4(
    device float *arena [[buffer(0)]], device uint *group_buf [[buffer(1)]],
    constant MK &p [[buffer(8)]], uint lid [[thread_position_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint tg_eid[128];
    threadgroup uint tg_pair[128];
    threadgroup atomic_uint counts[256];
    threadgroup atomic_uint cursors[256];
    threadgroup uint e_base[256];
    threadgroup uint sorted_pairs[128];
    threadgroup uint s_tot[8];

    if (simd < p.rows) {
        const uint row = p.row0 + simd;
        const uint eid = mk_topk_softmax_simd_reg(
            arena + p.x + ulong(row) * p.xs, p.n, p.m,
            arena + p.y + ulong(row) * p.ys, lane);
        if (lane < p.m) {
            const uint pidx = simd * p.m + lane;
            if (pidx < 128u) {
                tg_eid[pidx] = (eid < p.n) ? eid : 0xffffffffu;
                tg_pair[pidx] = (simd << 8u) | lane;
            }
        }
    }
    const uint n_pairs = min(p.rows * p.m, 128u);
    mk_group_bucket4_tasks_tg(n_pairs, p.n, p.pad_r, p.taps, p.kind, tg_eid, tg_pair,
                              counts, cursors, e_base, sorted_pairs, s_tot, group_buf, lid, simd, lane);
}

kernel void mk_mlx_moe_group_routes_tasks_b4(
    device const float *arena [[buffer(0)]], device uint *group_buf [[buffer(1)]],
    constant MK &p [[buffer(8)]], uint lid [[thread_position_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint tg_eid[128];
    threadgroup uint tg_pair[128];
    threadgroup atomic_uint counts[256];
    threadgroup atomic_uint cursors[256];
    threadgroup uint e_base[256];
    threadgroup uint sorted_pairs[128];
    threadgroup uint s_tot[8];

    const uint n_pairs = min(p.rows * p.heads, 128u);
    if (lid < n_pairs) {
        const uint r = lid / p.heads;
        const uint slot = lid % p.heads;
        const uint eid = as_type<uint>(arena[p.x + ulong(p.row0 + r) * p.xs + slot]);
        tg_eid[lid] = (eid < p.dim) ? eid : 0xffffffffu;
        tg_pair[lid] = (r << 8u) | slot;
    }
    mk_group_bucket4_tasks_tg(n_pairs, p.dim, p.pad_r, p.taps, p.kind, tg_eid, tg_pair,
                              counts, cursors, e_base, sorted_pairs, s_tot, group_buf, lid, simd, lane);
}

// Wide bucket-4 indirect MoE task builder for short prefill (rows <= 96, n_pairs <= 1024, E <= 256).
// Uses four independent 32-bit prefix sums so bucket counts up to 256 never overflow.
// Grid: 256, group 256. Buffers: 0=arena, 1=group_buf (>= 6400 uints).
kernel void mk_mlx_moe_group_routes_tasks_b4_wide(
    device const float *arena [[buffer(0)]], device uint *group_buf [[buffer(1)]],
    constant MK &p [[buffer(8)]], uint lid [[thread_position_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint tg_eid[1024];
    threadgroup uint tg_pair[1024];
    threadgroup uint sorted_pairs[1024];
    threadgroup atomic_uint counts[256];
    threadgroup atomic_uint cursors[256];
    threadgroup uint e_base[256];
    threadgroup uint s_tot[8];
    threadgroup uint s_tot4[4][8];

    atomic_store_explicit(&counts[lid], 0u, memory_order_relaxed);
    atomic_store_explicit(&cursors[lid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint n_pairs = min(p.rows * p.heads, 1024u);
    const uint num_experts = p.dim;
    for (uint i = lid; i < n_pairs; i += 256u) {
        const uint r = i / p.heads;
        const uint slot = i % p.heads;
        const uint eid = as_type<uint>(arena[p.x + ulong(p.row0 + r) * p.xs + slot]);
        const uint ve = (eid < num_experts) ? eid : 0xffffffffu;
        tg_eid[i] = ve;
        tg_pair[i] = (r << 8u) | slot;
        if (eid < num_experts) atomic_fetch_add_explicit(&counts[eid], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint cnt = (lid < num_experts) ? atomic_load_explicit(&counts[lid], memory_order_relaxed) : 0u;
    uint e_off = simd_prefix_exclusive_sum(cnt);
    if (lane == 31u) s_tot[simd] = e_off + cnt;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint grp_base = 0u;
    #pragma unroll
    for (uint sg = 0u; sg < 8u; ++sg) {
        if (sg < simd) grp_base += s_tot[sg];
    }
    e_off += grp_base;
    if (lid < num_experts) e_base[lid] = e_off;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = lid; i < n_pairs; i += 256u) {
        const uint e = tg_eid[i];
        if (e < num_experts) {
            const uint pos = e_base[e] + atomic_fetch_add_explicit(&cursors[e], 1u, memory_order_relaxed);
            if (pos < 1024u) sorted_pairs[pos] = tg_pair[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint full4 = cnt >> 2u;
    const uint rem = cnt & 3u;
    const uint a0 = (rem == 1u) ? 1u : 0u;
    const uint a1 = (rem == 2u) ? 1u : 0u;
    const uint a2 = (rem == 3u) ? 1u : 0u;
    const uint a3 = full4;
    uint o0 = simd_prefix_exclusive_sum(a0);
    uint o1 = simd_prefix_exclusive_sum(a1);
    uint o2 = simd_prefix_exclusive_sum(a2);
    uint o3 = simd_prefix_exclusive_sum(a3);
    if (lane == 31u) {
        s_tot4[0][simd] = o0 + a0;
        s_tot4[1][simd] = o1 + a1;
        s_tot4[2][simd] = o2 + a2;
        s_tot4[3][simd] = o3 + a3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint g0 = 0u, g1 = 0u, g2 = 0u, g3 = 0u;
    uint t0 = 0u, t1 = 0u, t2 = 0u, t3 = 0u;
    #pragma unroll
    for (uint sg = 0u; sg < 8u; ++sg) {
        if (sg < simd) {
            g0 += s_tot4[0][sg];
            g1 += s_tot4[1][sg];
            g2 += s_tot4[2][sg];
            g3 += s_tot4[3][sg];
        }
        t0 += s_tot4[0][sg];
        t1 += s_tot4[1][sg];
        t2 += s_tot4[2][sg];
        t3 += s_tot4[3][sg];
    }
    o0 += g0;
    o1 += g1;
    o2 += g2;
    o3 += g3;

    if (lid < 4u) {
        const uint b_tot = (lid == 0u) ? t0 : ((lid == 1u) ? t1 : ((lid == 2u) ? t2 : t3));
        group_buf[lid * 3u + 0u] = p.pad_r;
        group_buf[lid * 3u + 1u] = b_tot;
        group_buf[lid * 3u + 2u] = 1u;
        group_buf[12u + lid * 3u + 0u] = p.taps;
        group_buf[12u + lid * 3u + 1u] = b_tot;
        group_buf[12u + lid * 3u + 2u] = 1u;
        group_buf[24u + lid] = b_tot;
        if (lid == 3u) {
            group_buf[28u] = (p.kind != 0u) ? p.kind : ((p.pad_r + 7u) >> 3u);
            group_buf[29u] = b_tot;
            group_buf[30u] = 1u;
        }
    }
    // Deterministic per-expert ordering so full4 vs rem bucket assignment never depends on atomic scheduling.
    if (lid < num_experts && full4 != 0u && rem != 0u) {
        for (uint a = 1u; a < cnt; ++a) {
            const uint key = sorted_pairs[e_off + a];
            uint b = a;
            while (b > 0u && sorted_pairs[e_off + b - 1u] > key) {
                sorted_pairs[e_off + b] = sorted_pairs[e_off + b - 1u];
                --b;
            }
            sorted_pairs[e_off + b] = key;
        }
    }
    if (full4 != 0u) {
        for (uint t = 0u; t < full4; ++t) {
            const ulong dst = 4800ul + ulong(o3 + t) * 6ul;
            const uint p0 = e_off + t * 4u;
            group_buf[dst + 0ul] = lid;
            group_buf[dst + 1ul] = 4u;
            group_buf[dst + 2ul] = sorted_pairs[p0 + 0u];
            group_buf[dst + 3ul] = sorted_pairs[p0 + 1u];
            group_buf[dst + 4ul] = sorted_pairs[p0 + 2u];
            group_buf[dst + 5ul] = sorted_pairs[p0 + 3u];
        }
    }
    if (rem != 0u) {
        const ulong tb = (rem == 1u) ? 64ul : ((rem == 2u) ? 1600ul : 3200ul);
        const uint b_off = (rem == 1u) ? o0 : ((rem == 2u) ? o1 : o2);
        const ulong dst = tb + ulong(b_off) * 6ul;
        const uint p0 = e_off + full4 * 4u;
        group_buf[dst + 0ul] = lid;
        group_buf[dst + 1ul] = rem;
        group_buf[dst + 2ul] = sorted_pairs[p0];
        group_buf[dst + 3ul] = (rem >= 2u) ? sorted_pairs[p0 + 1u] : 0u;
        group_buf[dst + 4ul] = (rem >= 3u) ? sorted_pairs[p0 + 2u] : 0u;
        group_buf[dst + 5ul] = 0u;
    }
}

template <uint M_FIX, uint TASK_OFF, uint CNT_IDX>
kernel void mk_mlx_moe_gate_up_q4_b_fp32(
    device const uchar *gw [[buffer(0)]], device const uchar *gs [[buffer(1)]],
    device const uchar *gb [[buffer(2)]], device const uchar *uw [[buffer(3)]],
    device const uchar *us [[buffer(4)]], device const uchar *ub [[buffer(5)]],
    device float *arena [[buffer(6)]], device const uint *group_buf [[buffer(7)]],
    constant MKX &mx [[buffer(8)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constant MK &p = mx.p;
    constant MKMat &mg = mx.mat[0];
    constant MKMat &mu = mx.mat[1];
    const uint row = tgid.x * 4u + simd;
    const uint uid = tgid.y;
    if (row >= p.m || uid >= group_buf[CNT_IDX]) return;

    device const uint *task = group_buf + ulong(TASK_OFF) + ulong(uid) * 6ul;
    const uint eid = task[0];
    uint rl[M_FIX], sl[M_FIX];
    #pragma unroll
    for (uint m = 0u; m < M_FIX; ++m) {
        const uint pr = task[2u + m];
        rl[m] = pr >> 8u;
        sl[m] = pr & 0xffu;
    }

    const ulong row_wb = ulong(p.n >> 1u);
    const ulong row_elems = ulong(p.m) * row_wb;
    const ulong sb_row_off = (ulong(eid) * ulong(p.m) + ulong(row)) * ulong(p.n >> 6u) * 2ul;
    const ulong eg_w = mg.w + ulong(eid) * row_elems + ulong(row) * row_wb;
    const ulong eu_w = mu.w + ulong(eid) * row_elems + ulong(row) * row_wb;
    const uint remg = uint(eg_w & 15ul), wsg = remg >> 2u, shg = (remg & 3u) * 8u, rshg = 32u - shg;
    const uint remu = uint(eu_w & 15ul), wsu = remu >> 2u, shu = (remu & 3u) * 8u, rshu = 32u - shu;
    const device uchar *g_al = gw + (eg_w & ~15ul);
    const device uchar *u_al = uw + (eu_w & ~15ul);
    const ulong eg_s = mg.s + sb_row_off, eg_b = mg.b + sb_row_off;
    const ulong eu_s = mu.s + sb_row_off, eu_b = mu.b + sb_row_off;
    const uint g_in = lane >> 1u;
    const uint k_off = lane * 32u;
    const bool hi = (lane >= 16u);
    const float4 odd = float4(1.0f, 0.0625f, 1.0f, 0.0625f);
    const device float *xp[M_FIX];
    #pragma unroll
    for (uint m = 0u; m < M_FIX; ++m) {
        xp[m] = arena + p.x + ulong(p.row0 + rl[m]) * p.xs + k_off;
    }

    float tg[M_FIX], tu[M_FIX];
    #pragma unroll
    for (uint m = 0u; m < M_FIX; ++m) { tg[m] = 0.0f; tu[m] = 0.0f; }

    for (uint k = 0u; k < p.n; k += 1024u) {
        const ulong g_sb = (ulong(k >> 6u) + ulong(lane & 15u)) * 2ul;
        const uint4 wg = mk_load_u4_n_hoist<32u>(g_al, ulong(k >> 1u), lane, remg, wsg, shg, rshg);
        const uint4 wu = mk_load_u4_n_hoist<32u>(u_al, ulong(k >> 1u), lane, remu, wsu, shu, rshu);
        float dg[M_FIX], du[M_FIX], xs[M_FIX];
        #pragma unroll
        for (uint m = 0u; m < M_FIX; ++m) { dg[m] = 0.0f; du[m] = 0.0f; xs[m] = 0.0f; }

        #pragma unroll
        for (uint q = 0u; q < 8u; ++q) {
            const uint sh = (q & 1u) * 16u, idx = q >> 1u;
            const uint gh = (wg[idx] >> sh) & 0xffffu;
            const uint uh = (wu[idx] >> sh) & 0xffffu;
            const float4 vg = float4(float(gh & 0xfu), float(gh & 0xf0u), float((gh >> 8u) & 0xfu), float((gh >> 8u) & 0xf0u));
            const float4 vu = float4(float(uh & 0xfu), float(uh & 0xf0u), float((uh >> 8u) & 0xfu), float((uh >> 8u) & 0xf0u));
            const uint ko = k + q * 4u;
            #pragma unroll
            for (uint m = 0u; m < M_FIX; ++m) {
                float4 xv = *reinterpret_cast<const device float4 *>(xp[m] + ko);
                xs[m] += (xv.x + xv.y) + (xv.z + xv.w);
                xv *= odd;
                dg[m] = fma(vg.x, xv.x, fma(vg.y, xv.y, fma(vg.z, xv.z, fma(vg.w, xv.w, dg[m]))));
                du[m] = fma(vu.x, xv.x, fma(vu.y, xv.y, fma(vu.z, xv.z, fma(vu.w, xv.w, du[m]))));
            }
        }
        const float fg = mk_load_bf16_u(hi ? gb : gs, (hi ? eg_b : eg_s) + g_sb);
        const float fu = mk_load_bf16_u(hi ? ub : us, (hi ? eu_b : eu_s) + g_sb);
        const float scg = simd_shuffle(fg, g_in), big = simd_shuffle(fg, 16u + g_in);
        const float scu = simd_shuffle(fu, g_in), biu = simd_shuffle(fu, 16u + g_in);
        #pragma unroll
        for (uint m = 0u; m < M_FIX; ++m) {
            tg[m] = fma(dg[m], scg, fma(xs[m], big, tg[m]));
            tu[m] = fma(du[m], scu, fma(xs[m], biu, tu[m]));
        }
    }
    #pragma unroll
    for (uint m = 0u; m < M_FIX; ++m) {
        const float sg = simd_sum(tg[m]), su = simd_sum(tu[m]);
        if (lane == 0u) {
            arena[p.y + ulong(p.row0 + rl[m]) * p.ys + ulong(sl[m]) * p.m + row] = (sg * mk_sigmoid(sg)) * su;
        }
    }
}

template [[host_name("mk_mlx_moe_gate_up_q4_b1_fp32")]] kernel void mk_mlx_moe_gate_up_q4_b_fp32<1u, 32u, 24u>(
    device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*,
    device float*, device const uint*, constant MKX&, uint2, uint, uint);
template [[host_name("mk_mlx_moe_gate_up_q4_b2_fp32")]] kernel void mk_mlx_moe_gate_up_q4_b_fp32<2u, 800u, 25u>(
    device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*,
    device float*, device const uint*, constant MKX&, uint2, uint, uint);
template [[host_name("mk_mlx_moe_gate_up_q4_b3_fp32")]] kernel void mk_mlx_moe_gate_up_q4_b_fp32<3u, 1184u, 26u>(
    device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*,
    device float*, device const uint*, constant MKX&, uint2, uint, uint);
template [[host_name("mk_mlx_moe_gate_up_q4_b4_fp32")]] kernel void mk_mlx_moe_gate_up_q4_b_fp32<4u, 1472u, 27u>(
    device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*,
    device float*, device const uint*, constant MKX&, uint2, uint, uint);

// Single-pass 64-thread (2 SIMDs) SK=2 MoE gate+up+SwiGLU for n=2048 (`gu_ntiles = p.m`, group 64).
template <uint M_FIX, uint TASK_OFF, uint CNT_IDX, bool AL16 = false>
kernel void mk_mlx_moe_gate_up_q4_sk2_64_b_fp32(
    device const uchar *gw [[buffer(0)]], device const uchar *gs [[buffer(1)]],
    device const uchar *gb [[buffer(2)]], device const uchar *uw [[buffer(3)]],
    device const uchar *us [[buffer(4)]], device const uchar *ub [[buffer(5)]],
    device float *arena [[buffer(6)]], device const uint *group_buf [[buffer(7)]],
    constant MKX &mx [[buffer(8)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constant MK &p = mx.p;
    constant MKMat &mg = mx.mat[0];
    constant MKMat &mu = mx.mat[1];
    const uint row = tgid.x;
    const uint uid = tgid.y;
    if (row >= p.m || uid >= group_buf[CNT_IDX]) return;

    device const uint *task = group_buf + ulong(TASK_OFF) + ulong(uid) * 6ul;
    const uint eid = task[0];
    const uint k = simd * 1024u;
    const uint k_off = k + lane * 32u;

    const ulong row_wb = ulong(p.n >> 1u);
    const ulong row_elems = ulong(p.m) * row_wb;
    const ulong sb_row_off = (ulong(eid) * ulong(p.m) + ulong(row)) * ulong(p.n >> 6u) * 2ul;
    const ulong eg_w = mg.w + ulong(eid) * row_elems + ulong(row) * row_wb;
    const ulong eu_w = mu.w + ulong(eid) * row_elems + ulong(row) * row_wb;
    const ulong g_sb = (ulong(k >> 6u) + ulong(lane & 15u)) * 2ul;
    uint4 wg, wu;
    if constexpr (AL16) {
        wg = reinterpret_cast<const device uint4 *>(gw + eg_w + ulong(k >> 1u))[lane];
        wu = reinterpret_cast<const device uint4 *>(uw + eu_w + ulong(k >> 1u))[lane];
    } else {
        const uint remg = uint(eg_w & 15ul), wsg = remg >> 2u, shg = (remg & 3u) * 8u, rshg = 32u - shg;
        const uint remu = uint(eu_w & 15ul), wsu = remu >> 2u, shu = (remu & 3u) * 8u, rshu = 32u - shu;
        wg = mk_load_u4_n_hoist<32u>(gw + (eg_w & ~15ul), ulong(k >> 1u), lane, remg, wsg, shg, rshg);
        wu = mk_load_u4_n_hoist<32u>(uw + (eu_w & ~15ul), ulong(k >> 1u), lane, remu, wsu, shu, rshu);
    }

    const uint g_in = lane >> 1u;
    const bool hi = (lane >= 16u);
    const float4 odd = float4(1.0f, 0.0625f, 1.0f, 0.0625f);
    const device float *xp[M_FIX];
    #pragma unroll
    for (uint m = 0u; m < M_FIX; ++m) {
        const uint rl = task[2u + m] >> 8u;
        xp[m] = arena + p.x + ulong(p.row0 + rl) * p.xs + k_off;
    }

    float dg[M_FIX], du[M_FIX], xs[M_FIX];
    #pragma unroll
    for (uint m = 0u; m < M_FIX; ++m) { dg[m] = 0.0f; du[m] = 0.0f; xs[m] = 0.0f; }

    #pragma unroll
    for (uint q = 0u; q < 8u; ++q) {
        const uint sh = (q & 1u) * 16u, idx = q >> 1u;
        const uint gh = (wg[idx] >> sh) & 0xffffu;
        const uint uh = (wu[idx] >> sh) & 0xffffu;
        const float4 vg = float4(float(gh & 0xfu), float(gh & 0xf0u), float((gh >> 8u) & 0xfu), float((gh >> 8u) & 0xf0u));
        const float4 vu = float4(float(uh & 0xfu), float(uh & 0xf0u), float((uh >> 8u) & 0xfu), float((uh >> 8u) & 0xf0u));
        #pragma unroll
        for (uint m = 0u; m < M_FIX; ++m) {
            float4 xv = *reinterpret_cast<const device float4 *>(xp[m] + q * 4u);
            xs[m] += (xv.x + xv.y) + (xv.z + xv.w);
            xv *= odd;
            dg[m] = fma(vg.x, xv.x, fma(vg.y, xv.y, fma(vg.z, xv.z, fma(vg.w, xv.w, dg[m]))));
            du[m] = fma(vu.x, xv.x, fma(vu.y, xv.y, fma(vu.z, xv.z, fma(vu.w, xv.w, du[m]))));
        }
    }

    const float fg = AL16 ? mk_load_bf16_al2(hi ? gb : gs, (hi ? mg.b : mg.s) + sb_row_off + g_sb)
                          : mk_load_bf16_u(hi ? gb : gs, (hi ? mg.b : mg.s) + sb_row_off + g_sb);
    const float fu = AL16 ? mk_load_bf16_al2(hi ? ub : us, (hi ? mu.b : mu.s) + sb_row_off + g_sb)
                          : mk_load_bf16_u(hi ? ub : us, (hi ? mu.b : mu.s) + sb_row_off + g_sb);
    const float scg = simd_shuffle(fg, g_in), big = simd_shuffle(fg, 16u + g_in);
    const float scu = simd_shuffle(fu, g_in), biu = simd_shuffle(fu, 16u + g_in);

    threadgroup float pg[2u * M_FIX], pu[2u * M_FIX];
    #pragma unroll
    for (uint m = 0u; m < M_FIX; ++m) {
        const float sg = simd_sum(fma(dg[m], scg, xs[m] * big));
        const float su = simd_sum(fma(du[m], scu, xs[m] * biu));
        if (lane == 0u) {
            pg[simd * M_FIX + m] = sg;
            pu[simd * M_FIX + m] = su;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u && lane < M_FIX) {
        const uint pr = task[2u + lane];
        const uint rl = pr >> 8u, sl = pr & 0xffu;
        const float gv = pg[lane] + pg[M_FIX + lane];
        const float uv = pu[lane] + pu[M_FIX + lane];
        arena[p.y + ulong(p.row0 + rl) * p.ys + ulong(sl) * p.m + row] = (gv * mk_sigmoid(gv)) * uv;
    }
}

template [[host_name("mk_mlx_moe_gate_up_q4_sk2_64_b1_fp32")]] kernel void mk_mlx_moe_gate_up_q4_sk2_64_b_fp32<1u, 32u, 24u>(
    device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*,
    device float*, device const uint*, constant MKX&, uint2, uint, uint);
template [[host_name("mk_mlx_moe_gate_up_q4_sk2_64_b2_fp32")]] kernel void mk_mlx_moe_gate_up_q4_sk2_64_b_fp32<2u, 800u, 25u>(
    device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*,
    device float*, device const uint*, constant MKX&, uint2, uint, uint);
template [[host_name("mk_mlx_moe_gate_up_q4_sk2_64_b3_fp32")]] kernel void mk_mlx_moe_gate_up_q4_sk2_64_b_fp32<3u, 1184u, 26u>(
    device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*,
    device float*, device const uint*, constant MKX&, uint2, uint, uint);
template [[host_name("mk_mlx_moe_gate_up_q4_sk2_64_b4_fp32")]] kernel void mk_mlx_moe_gate_up_q4_sk2_64_b_fp32<4u, 1472u, 27u>(
    device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*,
    device float*, device const uint*, constant MKX&, uint2, uint, uint);
template [[host_name("mk_mlx_moe_gate_up_q4_sk2_64_wb1_fp32")]] kernel void mk_mlx_moe_gate_up_q4_sk2_64_b_fp32<1u, 64u, 24u>(
    device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*,
    device float*, device const uint*, constant MKX&, uint2, uint, uint);
template [[host_name("mk_mlx_moe_gate_up_q4_sk2_64_wb2_fp32")]] kernel void mk_mlx_moe_gate_up_q4_sk2_64_b_fp32<2u, 1600u, 25u>(
    device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*,
    device float*, device const uint*, constant MKX&, uint2, uint, uint);
template [[host_name("mk_mlx_moe_gate_up_q4_sk2_64_wb3_fp32")]] kernel void mk_mlx_moe_gate_up_q4_sk2_64_b_fp32<3u, 3200u, 26u>(
    device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*,
    device float*, device const uint*, constant MKX&, uint2, uint, uint);
template [[host_name("mk_mlx_moe_gate_up_q4_sk2_64_wb4_fp32")]] kernel void mk_mlx_moe_gate_up_q4_sk2_64_b_fp32<4u, 4800u, 27u>(
    device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*,
    device float*, device const uint*, constant MKX&, uint2, uint, uint);
template [[host_name("mk_mlx_moe_gate_up_q4_sk2_64_b1_fp32_al16")]] kernel void mk_mlx_moe_gate_up_q4_sk2_64_b_fp32<1u, 32u, 24u, true>(
    device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*,
    device float*, device const uint*, constant MKX&, uint2, uint, uint);
template [[host_name("mk_mlx_moe_gate_up_q4_sk2_64_b2_fp32_al16")]] kernel void mk_mlx_moe_gate_up_q4_sk2_64_b_fp32<2u, 800u, 25u, true>(
    device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*,
    device float*, device const uint*, constant MKX&, uint2, uint, uint);
template [[host_name("mk_mlx_moe_gate_up_q4_sk2_64_b3_fp32_al16")]] kernel void mk_mlx_moe_gate_up_q4_sk2_64_b_fp32<3u, 1184u, 26u, true>(
    device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*,
    device float*, device const uint*, constant MKX&, uint2, uint, uint);
template [[host_name("mk_mlx_moe_gate_up_q4_sk2_64_b4_fp32_al16")]] kernel void mk_mlx_moe_gate_up_q4_sk2_64_b_fp32<4u, 1472u, 27u, true>(
    device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*,
    device float*, device const uint*, constant MKX&, uint2, uint, uint);
template [[host_name("mk_mlx_moe_gate_up_q4_sk2_64_wb1_fp32_al16")]] kernel void mk_mlx_moe_gate_up_q4_sk2_64_b_fp32<1u, 64u, 24u, true>(
    device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*,
    device float*, device const uint*, constant MKX&, uint2, uint, uint);
template [[host_name("mk_mlx_moe_gate_up_q4_sk2_64_wb2_fp32_al16")]] kernel void mk_mlx_moe_gate_up_q4_sk2_64_b_fp32<2u, 1600u, 25u, true>(
    device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*,
    device float*, device const uint*, constant MKX&, uint2, uint, uint);
template [[host_name("mk_mlx_moe_gate_up_q4_sk2_64_wb3_fp32_al16")]] kernel void mk_mlx_moe_gate_up_q4_sk2_64_b_fp32<3u, 3200u, 26u, true>(
    device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*,
    device float*, device const uint*, constant MKX&, uint2, uint, uint);
template [[host_name("mk_mlx_moe_gate_up_q4_sk2_64_wb4_fp32_al16")]] kernel void mk_mlx_moe_gate_up_q4_sk2_64_b_fp32<4u, 4800u, 27u, true>(
    device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*, device const uchar*,
    device float*, device const uint*, constant MKX&, uint2, uint, uint);

template <uint M_FIX, uint TASK_OFF, uint CNT_IDX>
kernel void mk_mlx_moe_down_q4_b_fp32(
    device const uchar *dw [[buffer(0)]], device const uchar *ds [[buffer(1)]],
    device const uchar *db [[buffer(2)]], device const float *arena [[buffer(3)]],
    device const uint *group_buf [[buffer(4)]], device float *moe_down_tmp [[buffer(5)]],
    constant MK &p [[buffer(8)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint r_in_s = lane >> 4u, q = lane & 15u, base_l = lane & ~15u;
    const uint row0 = (tgid.x * 4u + simd) * 4u + r_in_s * 2u;
    const uint uid = tgid.y;
    if (row0 >= p.m || uid >= group_buf[CNT_IDX]) return;

    device const uint *task = group_buf + ulong(TASK_OFF) + ulong(uid) * 6ul;
    const uint eid = task[0];
    uint rl[M_FIX], sl[M_FIX];
    #pragma unroll
    for (uint m = 0u; m < M_FIX; ++m) {
        const uint pr = task[2u + m];
        rl[m] = pr >> 8u;
        sl[m] = pr & 0xffu;
    }

    const uint row1 = min(row0 + 1u, p.m - 1u);
    const ulong w_base = p.w + ulong(eid) * (ulong(p.m) * 256ul);
    const ulong wr0 = w_base + ulong(row0) * 256ul;
    const ulong wr1 = w_base + ulong(row1) * 256ul;
    const uint rem = uint(wr0 & 15ul), ws = rem >> 2u, sh = (rem & 3u) * 8u, rsh = 32u - sh;
    const device uchar *wa0 = dw + (wr0 & ~15ul);
    const device uchar *wa1 = dw + (wr1 & ~15ul);
    const ulong sb_off = ulong(eid) * ulong(p.m) * 16ul;
    const ulong s_base = p.s + sb_off;
    const ulong b_base = p.b + sb_off;
    const uint4 w0 = mk_load_u4_n_hoist<16u>(wa0, 0ul, q, rem, ws, sh, rsh);
    const uint4 w1 = mk_load_u4_n_hoist<16u>(wa1, 0ul, q, rem, ws, sh, rsh);
    const bool hi = (q >= 8u);
    const uint g_in = q >> 1u;
    const ulong g_sb = ulong(q & 7u) * 2ul;
    const float v0_sb = mk_load_bf16_u(hi ? db : ds, (hi ? b_base : s_base) + ulong(row0) * 16ul + g_sb);
    const float v1_sb = mk_load_bf16_u(hi ? db : ds, (hi ? b_base : s_base) + ulong(row1) * 16ul + g_sb);
    const float sc0 = simd_shuffle(v0_sb, base_l + g_in), bi0 = simd_shuffle(v0_sb, base_l + 8u + g_in);
    const float sc1 = simd_shuffle(v1_sb, base_l + g_in), bi1 = simd_shuffle(v1_sb, base_l + 8u + g_in);
    const float4 odd = float4(1.0f, 0.0625f, 1.0f, 0.0625f);
    const device float *xp[M_FIX];
    #pragma unroll
    for (uint m = 0u; m < M_FIX; ++m) {
        xp[m] = arena + p.x + ulong(p.row0 + rl[m]) * p.xs + ulong(sl[m]) * 512ul + q * 32u;
    }

    float d0[M_FIX], d1[M_FIX], xs[M_FIX];
    #pragma unroll
    for (uint m = 0u; m < M_FIX; ++m) { d0[m] = 0.0f; d1[m] = 0.0f; xs[m] = 0.0f; }

    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        const uint sft = (j & 1u) * 16u, idx = j >> 1u;
        const uint h0 = (w0[idx] >> sft) & 0xffffu, h1 = (w1[idx] >> sft) & 0xffffu;
        const float4 f0 = float4(float(h0 & 0xfu), float(h0 & 0xf0u), float((h0 >> 8u) & 0xfu), float((h0 >> 8u) & 0xf0u));
        const float4 f1 = float4(float(h1 & 0xfu), float(h1 & 0xf0u), float((h1 >> 8u) & 0xfu), float((h1 >> 8u) & 0xf0u));
        #pragma unroll
        for (uint m = 0u; m < M_FIX; ++m) {
            float4 xv = *reinterpret_cast<const device float4 *>(xp[m] + j * 4u);
            xs[m] += (xv.x + xv.y) + (xv.z + xv.w);
            xv *= odd;
            d0[m] = fma(f0.x, xv.x, fma(f0.y, xv.y, fma(f0.z, xv.z, fma(f0.w, xv.w, d0[m]))));
            d1[m] = fma(f1.x, xv.x, fma(f1.y, xv.y, fma(f1.z, xv.z, fma(f1.w, xv.w, d1[m]))));
        }
    }
    #pragma unroll
    for (uint m = 0u; m < M_FIX; ++m) {
        float s0 = fma(d0[m], sc0, xs[m] * bi0);
        float s1 = fma(d1[m], sc1, xs[m] * bi1);
        s0 += simd_shuffle_xor(s0, 1u); s0 += simd_shuffle_xor(s0, 2u);
        s0 += simd_shuffle_xor(s0, 4u); s0 += simd_shuffle_xor(s0, 8u);
        s1 += simd_shuffle_xor(s1, 1u); s1 += simd_shuffle_xor(s1, 2u);
        s1 += simd_shuffle_xor(s1, 4u); s1 += simd_shuffle_xor(s1, 8u);
        if (q == 0u) {
            const float rw = arena[p.z + ulong(p.row0 + rl[m]) * p.zs + p.heads + sl[m]];
            device float *dst = moe_down_tmp + (ulong(rl[m]) * p.heads + sl[m]) * p.m;
            dst[row0] = s0 * rw;
            if (row0 + 1u < p.m) dst[row0 + 1u] = s1 * rw;
        }
    }
}

template [[host_name("mk_mlx_moe_down_q4_b1_fp32")]] kernel void mk_mlx_moe_down_q4_b_fp32<1u, 32u, 24u>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device const uint*, device float*, constant MK&, uint2, uint, uint);
template [[host_name("mk_mlx_moe_down_q4_b2_fp32")]] kernel void mk_mlx_moe_down_q4_b_fp32<2u, 800u, 25u>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device const uint*, device float*, constant MK&, uint2, uint, uint);
template [[host_name("mk_mlx_moe_down_q4_b3_fp32")]] kernel void mk_mlx_moe_down_q4_b_fp32<3u, 1184u, 26u>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device const uint*, device float*, constant MK&, uint2, uint, uint);
template [[host_name("mk_mlx_moe_down_q4_b4_fp32")]] kernel void mk_mlx_moe_down_q4_b_fp32<4u, 1472u, 27u>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device const uint*, device float*, constant MK&, uint2, uint, uint);

// Tuned 8-rows/TG half-SIMD MoE down (`dn_ntiles = (p.m + 7) / 8`) for k_dim=512:
// s2_bn2 (64 threads) for rows <= 4, s1_bn4 (32 threads) for rows >= 5.
template <uint M_FIX, uint TASK_OFF, uint CNT_IDX, uint SIMDS_PER_TG, uint BN, bool AL16 = false>
kernel void mk_mlx_moe_down_q4_h16_b_fp32(
    device const uchar *dw [[buffer(0)]], device const uchar *ds [[buffer(1)]],
    device const uchar *db [[buffer(2)]], device const float *arena [[buffer(3)]],
    device const uint *group_buf [[buffer(4)]], device float *moe_down_tmp [[buffer(5)]],
    constant MK &p [[buffer(8)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint r_in_s = lane >> 4u, q = lane & 15u, base_l = lane & ~15u;
    const uint row0 = (tgid.x * SIMDS_PER_TG + simd) * (2u * BN) + r_in_s * BN;
    const uint uid = tgid.y;
    if (row0 >= p.m || uid >= group_buf[CNT_IDX]) return;

    device const uint *task = group_buf + ulong(TASK_OFF) + ulong(uid) * 6ul;
    const uint eid = task[0];
    uint rl[M_FIX], sl[M_FIX];
    #pragma unroll
    for (uint m = 0u; m < M_FIX; ++m) {
        const uint pr = task[2u + m];
        rl[m] = pr >> 8u;
        sl[m] = pr & 0xffu;
    }

    const ulong w_base = p.w + ulong(eid) * (ulong(p.m) * 256ul);
    const ulong sb_off = ulong(eid) * ulong(p.m) * 16ul;
    const ulong s_base = p.s + sb_off;
    const ulong b_base = p.b + sb_off;
    const bool hi = (q >= 8u);
    const uint g_in = q >> 1u;
    const ulong g_sb = ulong(q & 7u) * 2ul;

    uint4 w[BN];
    float sc[BN], bi[BN];
    if constexpr (AL16) {
        #pragma unroll
        for (uint r = 0u; r < BN; ++r) {
            const uint rr = min(row0 + r, p.m - 1u);
            const ulong wr = w_base + ulong(rr) * 256ul;
            w[r] = reinterpret_cast<const device uint4 *>(dw + wr)[q];
            const float vsb = mk_load_bf16_al2(hi ? db : ds, (hi ? b_base : s_base) + ulong(rr) * 16ul + g_sb);
            sc[r] = simd_shuffle(vsb, base_l + g_in);
            bi[r] = simd_shuffle(vsb, base_l + 8u + g_in);
        }
    } else {
        const ulong wr0 = w_base + ulong(row0) * 256ul;
        const uint rem = uint(wr0 & 15ul), ws = rem >> 2u, sh = (rem & 3u) * 8u, rsh = 32u - sh;
        #pragma unroll
        for (uint r = 0u; r < BN; ++r) {
            const uint rr = min(row0 + r, p.m - 1u);
            const ulong wr = w_base + ulong(rr) * 256ul;
            w[r] = mk_load_u4_n_hoist<16u>(dw + (wr & ~15ul), 0ul, q, rem, ws, sh, rsh);
            const float vsb = mk_load_bf16_u(hi ? db : ds, (hi ? b_base : s_base) + ulong(rr) * 16ul + g_sb);
            sc[r] = simd_shuffle(vsb, base_l + g_in);
            bi[r] = simd_shuffle(vsb, base_l + 8u + g_in);
        }
    }

    const float4 odd = float4(1.0f, 0.0625f, 1.0f, 0.0625f);
    const device float *xp[M_FIX];
    #pragma unroll
    for (uint m = 0u; m < M_FIX; ++m) {
        xp[m] = arena + p.x + ulong(p.row0 + rl[m]) * p.xs + ulong(sl[m]) * 512ul + q * 32u;
    }

    float d[BN][M_FIX], xs[M_FIX];
    #pragma unroll
    for (uint m = 0u; m < M_FIX; ++m) {
        xs[m] = 0.0f;
        #pragma unroll
        for (uint r = 0u; r < BN; ++r) d[r][m] = 0.0f;
    }

    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        const uint sft = (j & 1u) * 16u, idx = j >> 1u;
        float4 fv[BN];
        #pragma unroll
        for (uint r = 0u; r < BN; ++r) {
            const uint h = (w[r][idx] >> sft) & 0xffffu;
            fv[r] = float4(float(h & 0xfu), float(h & 0xf0u), float((h >> 8u) & 0xfu), float((h >> 8u) & 0xf0u));
        }
        #pragma unroll
        for (uint m = 0u; m < M_FIX; ++m) {
            float4 xv = *reinterpret_cast<const device float4 *>(xp[m] + j * 4u);
            xs[m] += (xv.x + xv.y) + (xv.z + xv.w);
            xv *= odd;
            #pragma unroll
            for (uint r = 0u; r < BN; ++r) {
                d[r][m] = fma(fv[r].x, xv.x, fma(fv[r].y, xv.y, fma(fv[r].z, xv.z, fma(fv[r].w, xv.w, d[r][m]))));
            }
        }
    }

    #pragma unroll
    for (uint m = 0u; m < M_FIX; ++m) {
        const float rw = (q == 0u) ? arena[p.z + ulong(p.row0 + rl[m]) * p.zs + p.heads + sl[m]] : 0.0f;
        device float *dst = moe_down_tmp + (ulong(rl[m]) * p.heads + sl[m]) * p.m;
        #pragma unroll
        for (uint r = 0u; r < BN; ++r) {
            float s = fma(d[r][m], sc[r], xs[m] * bi[r]);
            s += simd_shuffle_xor(s, 1u);
            s += simd_shuffle_xor(s, 2u);
            s += simd_shuffle_xor(s, 4u);
            s += simd_shuffle_xor(s, 8u);
            if (q == 0u && row0 + r < p.m) dst[row0 + r] = s * rw;
        }
    }
}

template [[host_name("mk_mlx_moe_down_q4_s2_bn2_b1_fp32")]] kernel void mk_mlx_moe_down_q4_h16_b_fp32<1u, 32u, 24u, 2u, 2u>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device const uint*, device float*, constant MK&, uint2, uint, uint);
template [[host_name("mk_mlx_moe_down_q4_s2_bn2_b2_fp32")]] kernel void mk_mlx_moe_down_q4_h16_b_fp32<2u, 800u, 25u, 2u, 2u>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device const uint*, device float*, constant MK&, uint2, uint, uint);
template [[host_name("mk_mlx_moe_down_q4_s2_bn2_b3_fp32")]] kernel void mk_mlx_moe_down_q4_h16_b_fp32<3u, 1184u, 26u, 2u, 2u>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device const uint*, device float*, constant MK&, uint2, uint, uint);
template [[host_name("mk_mlx_moe_down_q4_s2_bn2_b4_fp32")]] kernel void mk_mlx_moe_down_q4_h16_b_fp32<4u, 1472u, 27u, 2u, 2u>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device const uint*, device float*, constant MK&, uint2, uint, uint);
template [[host_name("mk_mlx_moe_down_q4_s1_bn4_b1_fp32")]] kernel void mk_mlx_moe_down_q4_h16_b_fp32<1u, 32u, 24u, 1u, 4u>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device const uint*, device float*, constant MK&, uint2, uint, uint);
template [[host_name("mk_mlx_moe_down_q4_s1_bn4_b2_fp32")]] kernel void mk_mlx_moe_down_q4_h16_b_fp32<2u, 800u, 25u, 1u, 4u>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device const uint*, device float*, constant MK&, uint2, uint, uint);
template [[host_name("mk_mlx_moe_down_q4_s1_bn4_b3_fp32")]] kernel void mk_mlx_moe_down_q4_h16_b_fp32<3u, 1184u, 26u, 1u, 4u>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device const uint*, device float*, constant MK&, uint2, uint, uint);
template [[host_name("mk_mlx_moe_down_q4_s1_bn4_b4_fp32")]] kernel void mk_mlx_moe_down_q4_h16_b_fp32<4u, 1472u, 27u, 1u, 4u>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device const uint*, device float*, constant MK&, uint2, uint, uint);
template [[host_name("mk_mlx_moe_down_q4_s1_bn4_wb1_fp32")]] kernel void mk_mlx_moe_down_q4_h16_b_fp32<1u, 64u, 24u, 1u, 4u>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device const uint*, device float*, constant MK&, uint2, uint, uint);
template [[host_name("mk_mlx_moe_down_q4_s1_bn4_wb2_fp32")]] kernel void mk_mlx_moe_down_q4_h16_b_fp32<2u, 1600u, 25u, 1u, 4u>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device const uint*, device float*, constant MK&, uint2, uint, uint);
template [[host_name("mk_mlx_moe_down_q4_s1_bn4_wb3_fp32")]] kernel void mk_mlx_moe_down_q4_h16_b_fp32<3u, 3200u, 26u, 1u, 4u>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device const uint*, device float*, constant MK&, uint2, uint, uint);
template [[host_name("mk_mlx_moe_down_q4_s1_bn4_wb4_fp32")]] kernel void mk_mlx_moe_down_q4_h16_b_fp32<4u, 4800u, 27u, 1u, 4u>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device const uint*, device float*, constant MK&, uint2, uint, uint);
template [[host_name("mk_mlx_moe_down_q4_s2_bn2_b1_fp32_al16")]] kernel void mk_mlx_moe_down_q4_h16_b_fp32<1u, 32u, 24u, 2u, 2u, true>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device const uint*, device float*, constant MK&, uint2, uint, uint);
template [[host_name("mk_mlx_moe_down_q4_s2_bn2_b2_fp32_al16")]] kernel void mk_mlx_moe_down_q4_h16_b_fp32<2u, 800u, 25u, 2u, 2u, true>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device const uint*, device float*, constant MK&, uint2, uint, uint);
template [[host_name("mk_mlx_moe_down_q4_s2_bn2_b3_fp32_al16")]] kernel void mk_mlx_moe_down_q4_h16_b_fp32<3u, 1184u, 26u, 2u, 2u, true>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device const uint*, device float*, constant MK&, uint2, uint, uint);
template [[host_name("mk_mlx_moe_down_q4_s2_bn2_b4_fp32_al16")]] kernel void mk_mlx_moe_down_q4_h16_b_fp32<4u, 1472u, 27u, 2u, 2u, true>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device const uint*, device float*, constant MK&, uint2, uint, uint);
template [[host_name("mk_mlx_moe_down_q4_s1_bn4_wb1_fp32_al16")]] kernel void mk_mlx_moe_down_q4_h16_b_fp32<1u, 64u, 24u, 1u, 4u, true>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device const uint*, device float*, constant MK&, uint2, uint, uint);
template [[host_name("mk_mlx_moe_down_q4_s1_bn4_wb2_fp32_al16")]] kernel void mk_mlx_moe_down_q4_h16_b_fp32<2u, 1600u, 25u, 1u, 4u, true>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device const uint*, device float*, constant MK&, uint2, uint, uint);
template [[host_name("mk_mlx_moe_down_q4_s1_bn4_wb3_fp32_al16")]] kernel void mk_mlx_moe_down_q4_h16_b_fp32<3u, 3200u, 26u, 1u, 4u, true>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device const uint*, device float*, constant MK&, uint2, uint, uint);
template [[host_name("mk_mlx_moe_down_q4_s1_bn4_wb4_fp32_al16")]] kernel void mk_mlx_moe_down_q4_h16_b_fp32<4u, 4800u, 27u, 1u, 4u, true>(
    device const uchar*, device const uchar*, device const uchar*, device const float*,
    device const uint*, device float*, constant MK&, uint2, uint, uint);

// ---- Wave 8 Register-Lean Hoisted Streaming Linears (NaN-poison-safe) ----

template <uint SIMDS, uint R_FIX>
inline void mk_q4_g64_fp32_stream_sk_r1_impl(
    device const uchar *wb, device const uchar *sb, device const uchar *bb,
    device float *arena, constant MK &p,
    threadgroup float *part, uint col, uint simd, uint lane) {
    const uint rows = min(p.rows, R_FIX);
    const uint k_chunk = p.n / SIMDS;
    const uint ks = simd * k_chunk, ke = ks + k_chunk;
    const ulong w_row = p.w + ulong(col) * ulong(p.n >> 1u);
    const uint rem = uint(w_row & 15ul), ws = rem >> 2u, sh = (rem & 3u) * 8u, rsh = 32u - sh;
    const device uchar *wa = wb + (w_row & ~15ul);
    const ulong gr_row = ulong(col) * ulong(p.n >> 6u);
    const uint g_in = lane >> 1u, k_off = lane * 32u;
    const bool hi = (lane >= 16u);
    const float4 odd = float4(1.0f, 0.0625f, 1.0f, 0.0625f);
    const device float *xr[R_FIX];
    #pragma unroll
    for (uint r = 0u; r < R_FIX; ++r) {
        xr[r] = arena + p.x + ulong(p.row0 + min(r, rows - 1u)) * p.xs + k_off;
    }

    float tot[R_FIX];
    #pragma unroll
    for (uint r = 0u; r < R_FIX; ++r) tot[r] = 0.0f;

    for (uint k = ks; k < ke; k += 1024u) {
        const ulong g0 = ulong(k >> 6u);
        const uint4 w = mk_load_u4_n_hoist<32u>(wa, ulong(k >> 1u), lane, rem, ws, sh, rsh);
        float d[R_FIX], xs[R_FIX];
        #pragma unroll
        for (uint r = 0u; r < R_FIX; ++r) { d[r] = 0.0f; xs[r] = 0.0f; }
        #pragma unroll
        for (uint q = 0u; q < 8u; ++q) {
            const uint ko = k + q * 4u;
            const uint hw = (w[q >> 1u] >> ((q & 1u) * 16u)) & 0xffffu;
            const float4 wv = float4(float(hw & 0xfu), float(hw & 0xf0u), float((hw >> 8u) & 0xfu), float((hw >> 8u) & 0xf0u));
            #pragma unroll
            for (uint r = 0u; r < R_FIX; ++r) {
                float4 xv = *reinterpret_cast<const device float4 *>(xr[r] + ko);
                xs[r] += (xv.x + xv.y) + (xv.z + xv.w);
                xv *= odd;
                d[r] = fma(wv.x, xv.x, fma(wv.y, xv.y, fma(wv.z, xv.z, fma(wv.w, xv.w, d[r]))));
            }
        }
        const float sb_v = mk_load_bf16_u(hi ? bb : sb, (hi ? p.b : p.s) + (gr_row + g0 + ulong(lane & 15u)) * 2ul);
        const float sc = simd_shuffle(sb_v, g_in), bi = simd_shuffle(sb_v, 16u + g_in);
        #pragma unroll
        for (uint r = 0u; r < R_FIX; ++r) tot[r] = fma(d[r], sc, fma(xs[r], bi, tot[r]));
    }

    #pragma unroll
    for (uint r = 0u; r < R_FIX; ++r) {
        const float s = simd_sum(tot[r]);
        if (lane == 0u) part[simd * R_FIX + r] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u && lane < rows) {
        float v = 0.0f;
        #pragma unroll
        for (uint sg = 0u; sg < SIMDS; ++sg) v += part[sg * R_FIX + lane];
        if (p.pad_k != 0u) {
            const float g = v / float(p.heads);
            v = (col < p.pad_k) ? (g * mk_sigmoid(g)) : (2.0f * mk_sigmoid(g));
        }
        arena[p.y + ulong(p.row0 + lane) * p.ys + col] = v;
    }
}

kernel void mk_q4_g64_fp32_stream_sk8_r1_r4(
    device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
    device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
    constant MK &p [[buffer(8)]], uint col [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[8u * 4u];
    if (col >= p.m) return;
    mk_q4_g64_fp32_stream_sk_r1_impl<8u, 4u>(wb, sb, bb, arena, p, part, col, simd, lane);
}

kernel void mk_q4_g64_fp32_stream_sk4_r1_r8(
    device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
    device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
    constant MK &p [[buffer(8)]], uint col [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[4u * 8u];
    if (col >= p.m) return;
    mk_q4_g64_fp32_stream_sk_r1_impl<4u, 8u>(wb, sb, bb, arena, p, part, col, simd, lane);
}

template <uint R_FIX, bool AL16 = false>
kernel void mk_q4_g64_fp32_glu_stream_sk2(
    device const uchar *wb [[buffer(0)]], device float *arena [[buffer(1)]],
    constant MKX &mx [[buffer(8)]], uint row [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constant MK &p = mx.p;
    constant MKMat &mg = mx.mat[0];
    constant MKMat &mu = mx.mat[1];
    if (row >= mg.m) return;
    const uint rows = min(p.rows, R_FIX);
    const uint ks = simd * 1024u;
    const ulong row_wb = ulong(p.n >> 1u), ng = ulong(p.n >> 6u);
    const ulong wrg = mg.w + ulong(row) * row_wb;
    const ulong wru = mu.w + ulong(row) * row_wb;
    uint4 wg, wu;
    if constexpr (AL16) {
        wg = reinterpret_cast<const device uint4 *>(wb + wrg + ulong(ks >> 1u))[lane];
        wu = reinterpret_cast<const device uint4 *>(wb + wru + ulong(ks >> 1u))[lane];
    } else {
        const uint remg = uint(wrg & 15ul), wsg = remg >> 2u, shg = (remg & 3u) * 8u, rshg = 32u - shg;
        const uint remu = uint(wru & 15ul), wsu = remu >> 2u, shu = (remu & 3u) * 8u, rshu = 32u - shu;
        const device uchar *ga = wb + (wrg & ~15ul), *ua = wb + (wru & ~15ul);
        wg = mk_load_u4_n_hoist<32u>(ga, ulong(ks >> 1u), lane, remg, wsg, shg, rshg);
        wu = mk_load_u4_n_hoist<32u>(ua, ulong(ks >> 1u), lane, remu, wsu, shu, rshu);
    }
    const float4 odd = float4(1.0f, 0.0625f, 1.0f, 0.0625f);
    const device float *xr[R_FIX];
    #pragma unroll
    for (uint r = 0u; r < R_FIX; ++r) {
        xr[r] = arena + p.x + ulong(p.row0 + min(r, rows - 1u)) * p.xs + ks + lane * 32u;
    }

    float dg[R_FIX], du[R_FIX], xs[R_FIX];
    #pragma unroll
    for (uint r = 0u; r < R_FIX; ++r) { dg[r] = 0.0f; du[r] = 0.0f; xs[r] = 0.0f; }

    #pragma unroll
    for (uint q = 0u; q < 8u; ++q) {
        const uint sh = (q & 1u) * 16u, idx = q >> 1u;
        const uint gh = (wg[idx] >> sh) & 0xffffu, uh = (wu[idx] >> sh) & 0xffffu;
        const float4 vg = float4(float(gh & 0xfu), float(gh & 0xf0u), float((gh >> 8u) & 0xfu), float((gh >> 8u) & 0xf0u));
        const float4 vu = float4(float(uh & 0xfu), float(uh & 0xf0u), float((uh >> 8u) & 0xfu), float((uh >> 8u) & 0xf0u));
        #pragma unroll
        for (uint r = 0u; r < R_FIX; ++r) {
            float4 xv = *reinterpret_cast<const device float4 *>(xr[r] + q * 4u);
            xs[r] += (xv.x + xv.y) + (xv.z + xv.w);
            xv *= odd;
            dg[r] = fma(vg.x, xv.x, fma(vg.y, xv.y, fma(vg.z, xv.z, fma(vg.w, xv.w, dg[r]))));
            du[r] = fma(vu.x, xv.x, fma(vu.y, xv.y, fma(vu.z, xv.z, fma(vu.w, xv.w, du[r]))));
        }
    }
    const bool hi = (lane >= 16u);
    const uint g_in = lane >> 1u;
    const ulong gl = ulong(row) * ng + ulong(ks >> 6u) + ulong(lane & 15u);
    const float fg = AL16 ? mk_load_bf16_al2(wb, (hi ? mg.b : mg.s) + gl * 2ul)
                          : mk_load_bf16_u(wb, (hi ? mg.b : mg.s) + gl * 2ul);
    const float fu = AL16 ? mk_load_bf16_al2(wb, (hi ? mu.b : mu.s) + gl * 2ul)
                          : mk_load_bf16_u(wb, (hi ? mu.b : mu.s) + gl * 2ul);
    const float scg = simd_shuffle(fg, g_in), big = simd_shuffle(fg, 16u + g_in);
    const float scu = simd_shuffle(fu, g_in), biu = simd_shuffle(fu, 16u + g_in);

    threadgroup float pg[2u * R_FIX], pu[2u * R_FIX];
    #pragma unroll
    for (uint r = 0u; r < R_FIX; ++r) {
        const float sg = simd_sum(fma(dg[r], scg, xs[r] * big));
        const float su = simd_sum(fma(du[r], scu, xs[r] * biu));
        if (lane == 0u) { pg[simd * R_FIX + r] = sg; pu[simd * R_FIX + r] = su; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u && lane < rows) {
        const float gv = pg[lane] + pg[R_FIX + lane];
        const float uv = pu[lane] + pu[R_FIX + lane];
        const float va = mk_act(gv, mx.act_a);
        const float vb = mk_act(uv, mx.act_b);
        arena[p.y + ulong(p.row0 + lane) * p.ys + row] = (mx.kind == 0u) ? (va + vb) : (va * vb);
    }
}

template [[host_name("mk_q4_g64_fp32_glu_stream_sk2_r4")]] kernel void mk_q4_g64_fp32_glu_stream_sk2<4u>(
    device const uchar*, device float*, constant MKX&, uint, uint, uint);
template [[host_name("mk_q4_g64_fp32_glu_stream_sk2_r8")]] kernel void mk_q4_g64_fp32_glu_stream_sk2<8u>(
    device const uchar*, device float*, constant MKX&, uint, uint, uint);
template [[host_name("mk_q4_g64_fp32_glu_stream_sk2_r4_al16")]] kernel void mk_q4_g64_fp32_glu_stream_sk2<4u, true>(
    device const uchar*, device float*, constant MKX&, uint, uint, uint);
template [[host_name("mk_q4_g64_fp32_glu_stream_sk2_r8_al16")]] kernel void mk_q4_g64_fp32_glu_stream_sk2<8u, true>(
    device const uchar*, device float*, constant MKX&, uint, uint, uint);

template <uint SIMDS, uint R_FIX, bool AL16 = false>
kernel void mk_bf16_fp32_stream_sk_r1(
    device const uchar *wb [[buffer(0)]], device float *arena [[buffer(1)]],
    constant MK &p [[buffer(8)]], uint col [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    if (col >= p.m) return;
    const uint rows = min(p.rows, R_FIX);
    const uint k_chunk = p.n / SIMDS;
    const uint ks = simd * k_chunk, ke = ks + k_chunk;
    const ulong wr = p.w + ulong(col) * ulong(p.n) * 2ul;
    const uint rem = AL16 ? 0u : uint(wr & 15ul), ws = rem >> 2u, sh = (rem & 3u) * 8u, rsh = 32u - sh;
    const device uchar *wa = wb + (AL16 ? wr : (wr & ~15ul));
    const device float *xr[R_FIX];
    #pragma unroll
    for (uint r = 0u; r < R_FIX; ++r) {
        xr[r] = arena + p.x + ulong(p.row0 + min(r, rows - 1u)) * p.xs + lane * 8u;
    }

    float acc[R_FIX];
    #pragma unroll
    for (uint r = 0u; r < R_FIX; ++r) acc[r] = 0.0f;

    for (uint k = ks; k < ke; k += 256u) {
        const uint4 cw = AL16
            ? reinterpret_cast<const device uint4 *>(wa + ulong(k) * 2ul)[lane]
            : mk_load_u4_n_hoist<32u>(wa, ulong(k) * 2ul, lane, rem, ws, sh, rsh);
        const float4 b0 = float4(as_type<float>((cw.x & 0xffffu) << 16u), as_type<float>(cw.x & 0xffff0000u),
                                 as_type<float>((cw.y & 0xffffu) << 16u), as_type<float>(cw.y & 0xffff0000u));
        const float4 b1 = float4(as_type<float>((cw.z & 0xffffu) << 16u), as_type<float>(cw.z & 0xffff0000u),
                                 as_type<float>((cw.w & 0xffffu) << 16u), as_type<float>(cw.w & 0xffff0000u));
        #pragma unroll
        for (uint r = 0u; r < R_FIX; ++r) {
            const device float4 *xp = reinterpret_cast<const device float4 *>(xr[r] + k);
            const float4 a0 = xp[0], a1 = xp[1];
            acc[r] = fma(a0.w, b0.w, fma(a0.z, b0.z, fma(a0.y, b0.y, fma(a0.x, b0.x, acc[r]))));
            acc[r] = fma(a1.w, b1.w, fma(a1.z, b1.z, fma(a1.y, b1.y, fma(a1.x, b1.x, acc[r]))));
        }
    }
    threadgroup float part[SIMDS * R_FIX];
    #pragma unroll
    for (uint r = 0u; r < R_FIX; ++r) {
        const float s = simd_sum(acc[r]);
        if (lane == 0u) part[simd * R_FIX + r] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u && lane < rows) {
        float v = 0.0f;
        #pragma unroll
        for (uint sg = 0u; sg < SIMDS; ++sg) v += part[sg * R_FIX + lane];
        arena[p.y + ulong(p.row0 + lane) * p.ys + col] = v;
    }
}

template [[host_name("mk_bf16_fp32_stream_sk8_r1_r4")]] kernel void mk_bf16_fp32_stream_sk_r1<8u, 4u>(
    device const uchar*, device float*, constant MK&, uint, uint, uint);
template [[host_name("mk_bf16_fp32_stream_sk4_r1_r8")]] kernel void mk_bf16_fp32_stream_sk_r1<4u, 8u>(
    device const uchar*, device float*, constant MK&, uint, uint, uint);
template [[host_name("mk_bf16_fp32_stream_sk4_r1_r8_al16")]] kernel void mk_bf16_fp32_stream_sk_r1<4u, 8u, true>(
    device const uchar*, device float*, constant MK&, uint, uint, uint);

template <bool AL16 = false>
kernel void mk_q4_g64_fp32_stream_k512_r4_t(
    device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
    device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
    constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint r_in_s = lane >> 4u, q = lane & 15u, base_l = lane & ~15u;
    const uint row = (tgid * 4u + simd) * 2u + r_in_s;
    if (row >= p.m) return;
    const uint rows = min(p.rows, 4u);
    const ulong wr = p.w + ulong(row) * 256ul;
    uint4 w;
    if constexpr (AL16) {
        w = reinterpret_cast<const device uint4 *>(wb + wr)[q];
    } else {
        const uint rem = uint(wr & 15ul), ws = rem >> 2u, sh = (rem & 3u) * 8u, rsh = 32u - sh;
        const device uchar *wa = wb + (wr & ~15ul);
        w = mk_load_u4_n_hoist<16u>(wa, 0ul, q, rem, ws, sh, rsh);
    }
    const bool hi = (q >= 8u);
    const uint g_in = q >> 1u;
    const ulong g_idx = ulong(row) * 8ul + ulong(q & 7u);
    const float vsb = AL16 ? mk_load_bf16_al2(hi ? bb : sb, (hi ? p.b : p.s) + g_idx * 2ul)
                           : mk_load_bf16_u(hi ? bb : sb, (hi ? p.b : p.s) + g_idx * 2ul);
    const float sc = simd_shuffle(vsb, base_l + g_in), bi = simd_shuffle(vsb, base_l + 8u + g_in);
    const float4 odd = float4(1.0f, 0.0625f, 1.0f, 0.0625f);
    const device float *xr[4];
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        xr[r] = arena + p.x + ulong(p.row0 + min(r, rows - 1u)) * p.xs + q * 32u;
    }

    float d[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float xs[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        const uint h0 = (w[j >> 1u] >> ((j & 1u) * 16u)) & 0xffffu;
        const float4 f0 = float4(float(h0 & 0xfu), float(h0 & 0xf0u), float((h0 >> 8u) & 0xfu), float((h0 >> 8u) & 0xf0u));
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            float4 xv = *reinterpret_cast<const device float4 *>(xr[r] + j * 4u);
            xs[r] += (xv.x + xv.y) + (xv.z + xv.w);
            xv *= odd;
            d[r] = fma(f0.x, xv.x, fma(f0.y, xv.y, fma(f0.z, xv.z, fma(f0.w, xv.w, d[r]))));
        }
    }
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        float s = fma(d[r], sc, xs[r] * bi);
        s += simd_shuffle_xor(s, 1u); s += simd_shuffle_xor(s, 2u);
        s += simd_shuffle_xor(s, 4u); s += simd_shuffle_xor(s, 8u);
        if (q == 0u && r < rows) arena[p.y + ulong(p.row0 + r) * p.ys + row] = s;
    }
}

template [[host_name("mk_q4_g64_fp32_stream_k512_r4")]] kernel void mk_q4_g64_fp32_stream_k512_r4_t<false>(
    device const uchar*, device const uchar*, device const uchar*, device float*, constant MK&, uint, uint, uint);
template [[host_name("mk_q4_g64_fp32_stream_k512_r4_al16")]] kernel void mk_q4_g64_fp32_stream_k512_r4_t<true>(
    device const uchar*, device const uchar*, device const uchar*, device float*, constant MK&, uint, uint, uint);

kernel void mk_q4_g64_hyper_up_mix_stream_r4(
    device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
    device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
    constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint oc = tgid * 4u + simd;
    if (oc >= p.m) return;
    const uint rows = min(p.rows, 4u);
    const uint s_id = lane >> 3u, q = lane & 7u, base_l = lane & ~7u;
    const ulong orow = ulong(s_id) * p.m + oc;
    const ulong wr = p.w + orow * 128ul;
    const uint rem = uint(wr & 15ul), ws = rem >> 2u, sh = (rem & 3u) * 8u, rsh = 32u - sh;
    const device uchar *wa = wb + (wr & ~15ul);
    const uint4 w = mk_load_u4_n_hoist<8u>(wa, 0ul, q, rem, ws, sh, rsh);
    const bool hi = (q >= 4u);
    const uint g_in = q >> 1u;
    const ulong gr = orow * 4ul + ulong(q & 3u);
    const float vsb = mk_load_bf16_u(hi ? bb : sb, (hi ? p.b : p.s) + gr * 2ul);
    const float sc = simd_shuffle(vsb, base_l + g_in), bi = simd_shuffle(vsb, base_l + 4u + g_in);
    const float4 odd = float4(1.0f, 0.0625f, 1.0f, 0.0625f);
    const device float *xr[4];
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        xr[r] = arena + p.x + ulong(p.row0 + min(r, rows - 1u)) * p.xs + q * 32u;
    }

    float d[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float xs[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        const uint h0 = (w[j >> 1u] >> ((j & 1u) * 16u)) & 0xffffu;
        const float4 f0 = float4(float(h0 & 0xfu), float(h0 & 0xf0u), float((h0 >> 8u) & 0xfu), float((h0 >> 8u) & 0xf0u));
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            float4 xv = *reinterpret_cast<const device float4 *>(xr[r] + j * 4u);
            xs[r] += (xv.x + xv.y) + (xv.z + xv.w);
            xv *= odd;
            d[r] = fma(f0.x, xv.x, fma(f0.y, xv.y, fma(f0.z, xv.z, fma(f0.w, xv.w, d[r]))));
        }
    }
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        float s = fma(d[r], sc, xs[r] * bi);
        s += simd_shuffle_xor(s, 1u); s += simd_shuffle_xor(s, 2u); s += simd_shuffle_xor(s, 4u);
        const float m_s = arena[p.z + ulong(p.row0 + min(r, rows - 1u)) * p.zs + ulong(s_id) * p.m + oc] * mk_sigmoid(s);
        const float m0 = simd_shuffle(m_s, 0u), m1 = simd_shuffle(m_s, 8u);
        const float m2 = simd_shuffle(m_s, 16u), m3 = simd_shuffle(m_s, 24u);
        if (lane == 0u && r < rows) arena[p.y + ulong(p.row0 + r) * p.ys + oc] = ((m0 + m1) + (m2 + m3)) * 0.25f;
    }
}

template <uint R_FIX>
inline void mk_q4_g64_fp32_stream_r1_core(
    device float *arena, uint x_off, uint xs, uint row0, uint rows_in,
    device const uchar *wb, ulong w_off, ulong s_off, ulong b_off,
    uint y_off, uint ys, uint n, uint col, uint lane) {
    const uint rows = min(rows_in, R_FIX);
    const ulong rb = ulong(n >> 1u), ng = ulong(n >> 6u);
    const ulong wr = w_off + ulong(col) * rb;
    const uint rem = uint(wr & 15ul), ws = rem >> 2u, sh = (rem & 3u) * 8u, rsh = 32u - sh;
    const device uchar *wa = wb + (wr & ~15ul);
    const ulong gr_row = ulong(col) * ng;
    const uint g_in = lane >> 1u, k_off = lane * 32u;
    const bool hi = (lane >= 16u);
    const float4 odd = float4(1.0f, 0.0625f, 1.0f, 0.0625f);
    const device float *xr[R_FIX];
    #pragma unroll
    for (uint r = 0u; r < R_FIX; ++r) {
        xr[r] = arena + x_off + ulong(row0 + min(r, rows - 1u)) * xs + k_off;
    }

    float tot[R_FIX];
    #pragma unroll
    for (uint r = 0u; r < R_FIX; ++r) tot[r] = 0.0f;

    for (uint k = 0u; k < n; k += 1024u) {
        const ulong g0 = ulong(k >> 6u);
        const uint4 w = mk_load_u4_n_hoist<32u>(wa, ulong(k >> 1u), lane, rem, ws, sh, rsh);
        float d[R_FIX], xs_sum[R_FIX];
        #pragma unroll
        for (uint r = 0u; r < R_FIX; ++r) { d[r] = 0.0f; xs_sum[r] = 0.0f; }
        #pragma unroll
        for (uint q = 0u; q < 8u; ++q) {
            const uint ko = k + q * 4u;
            const uint hw = (w[q >> 1u] >> ((q & 1u) * 16u)) & 0xffffu;
            const float4 wv = float4(float(hw & 0xfu), float(hw & 0xf0u), float((hw >> 8u) & 0xfu), float((hw >> 8u) & 0xf0u));
            #pragma unroll
            for (uint r = 0u; r < R_FIX; ++r) {
                float4 xv = *reinterpret_cast<const device float4 *>(xr[r] + ko);
                xs_sum[r] += (xv.x + xv.y) + (xv.z + xv.w);
                xv *= odd;
                d[r] = fma(wv.x, xv.x, fma(wv.y, xv.y, fma(wv.z, xv.z, fma(wv.w, xv.w, d[r]))));
            }
        }
        const float vsb = mk_load_bf16_u(wb, (hi ? b_off : s_off) + (gr_row + g0 + ulong(lane & 15u)) * 2ul);
        const float sc = simd_shuffle(vsb, g_in), bi = simd_shuffle(vsb, 16u + g_in);
        #pragma unroll
        for (uint r = 0u; r < R_FIX; ++r) tot[r] = fma(d[r], sc, fma(xs_sum[r], bi, tot[r]));
    }
    #pragma unroll
    for (uint r = 0u; r < R_FIX; ++r) {
        const float s = simd_sum(tot[r]);
        if (lane == 0u && r < rows) arena[y_off + ulong(row0 + r) * ys + col] = s;
    }
}

kernel void mk_q4_g64_fp32_multi_stream_r2(
    device const uchar *wb [[buffer(0)]], device float *arena [[buffer(1)]],
    constant MKX &mx [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint tile = tgid;
    uint mi = 0u;
    for (; mi < mx.count; ++mi) {
        const uint nt = (mx.mat[mi].m + 3u) / 4u;
        if (tile < nt) break;
        tile -= nt;
    }
    if (mi >= mx.count) return;
    constant MKMat &mt = mx.mat[mi];
    const uint col = tile * 4u + simd;
    if (col >= mt.m) return;
    mk_q4_g64_fp32_stream_r1_core<2u>(
        arena, mx.p.x, mx.p.xs, mx.p.row0, mx.p.rows,
        wb, mt.w, mt.s, mt.b, mt.y, mt.ys, mx.p.n, col, lane);
}

template <uint R_FIX, bool AL16 = false>
kernel void mk_q4_g64_fp32_stream_r1_dense(
    device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
    device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
    constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint col = tgid * 4u + simd;
    if (col >= p.m) return;
    // Direct separate s/b buffer helper path
    const uint rows = min(p.rows, R_FIX);
    const ulong rb = ulong(p.n >> 1u), ng = ulong(p.n >> 6u);
    const ulong wr = p.w + ulong(col) * rb;
    const uint rem = AL16 ? 0u : uint(wr & 15ul), ws = rem >> 2u, sh = (rem & 3u) * 8u, rsh = 32u - sh;
    const device uchar *wa = wb + (AL16 ? wr : (wr & ~15ul));
    const ulong gr_row = ulong(col) * ng;
    const uint g_in = lane >> 1u, k_off = lane * 32u;
    const bool hi = (lane >= 16u);
    const float4 odd = float4(1.0f, 0.0625f, 1.0f, 0.0625f);
    const device float *xr[R_FIX];
    #pragma unroll
    for (uint r = 0u; r < R_FIX; ++r) {
        xr[r] = arena + p.x + ulong(p.row0 + min(r, rows - 1u)) * p.xs + k_off;
    }

    float tot[R_FIX];
    #pragma unroll
    for (uint r = 0u; r < R_FIX; ++r) tot[r] = 0.0f;

    for (uint k = 0u; k < p.n; k += 1024u) {
        const ulong g0 = ulong(k >> 6u);
        const uint4 w = AL16
            ? reinterpret_cast<const device uint4 *>(wa + ulong(k >> 1u))[lane]
            : mk_load_u4_n_hoist<32u>(wa, ulong(k >> 1u), lane, rem, ws, sh, rsh);
        float d[R_FIX], xs_sum[R_FIX];
        #pragma unroll
        for (uint r = 0u; r < R_FIX; ++r) { d[r] = 0.0f; xs_sum[r] = 0.0f; }
        #pragma unroll
        for (uint q = 0u; q < 8u; ++q) {
            const uint ko = k + q * 4u;
            const uint hw = (w[q >> 1u] >> ((q & 1u) * 16u)) & 0xffffu;
            const float4 wv = float4(float(hw & 0xfu), float(hw & 0xf0u), float((hw >> 8u) & 0xfu), float((hw >> 8u) & 0xf0u));
            #pragma unroll
            for (uint r = 0u; r < R_FIX; ++r) {
                float4 xv = *reinterpret_cast<const device float4 *>(xr[r] + ko);
                xs_sum[r] += (xv.x + xv.y) + (xv.z + xv.w);
                xv *= odd;
                d[r] = fma(wv.x, xv.x, fma(wv.y, xv.y, fma(wv.z, xv.z, fma(wv.w, xv.w, d[r]))));
            }
        }
        const float vsb = AL16
            ? mk_load_bf16_al2(hi ? bb : sb, (hi ? p.b : p.s) + (gr_row + g0 + ulong(lane & 15u)) * 2ul)
            : mk_load_bf16_u(hi ? bb : sb, (hi ? p.b : p.s) + (gr_row + g0 + ulong(lane & 15u)) * 2ul);
        const float sc = simd_shuffle(vsb, g_in), bi = simd_shuffle(vsb, 16u + g_in);
        #pragma unroll
        for (uint r = 0u; r < R_FIX; ++r) tot[r] = fma(d[r], sc, fma(xs_sum[r], bi, tot[r]));
    }
    #pragma unroll
    for (uint r = 0u; r < R_FIX; ++r) {
        const float s = simd_sum(tot[r]);
        if (lane == 0u && r < rows) arena[p.y + ulong(p.row0 + r) * p.ys + col] = s;
    }
}

template [[host_name("mk_q4_g64_fp32_stream_r1_r2")]] kernel void mk_q4_g64_fp32_stream_r1_dense<2u>(
    device const uchar*, device const uchar*, device const uchar*, device float*, constant MK&, uint, uint, uint);
template [[host_name("mk_q4_g64_fp32_stream_r1_r3")]] kernel void mk_q4_g64_fp32_stream_r1_dense<3u>(
    device const uchar*, device const uchar*, device const uchar*, device float*, constant MK&, uint, uint, uint);
template [[host_name("mk_q4_g64_fp32_stream_r1_r2_al16")]] kernel void mk_q4_g64_fp32_stream_r1_dense<2u, true>(
    device const uchar*, device const uchar*, device const uchar*, device float*, constant MK&, uint, uint, uint);
template [[host_name("mk_q4_g64_fp32_stream_r1_r3_al16")]] kernel void mk_q4_g64_fp32_stream_r1_dense<3u, true>(
    device const uchar*, device const uchar*, device const uchar*, device float*, constant MK&, uint, uint, uint);

// ---- Wave 9 Register-Direct C^T = W * X^T MMA & BN=2 Streaming Kernels ----

inline uint4 mk_load_u4_1lane(
    device const uchar *base_al16, ulong byte_off, uint rem, uint ws, uint sh, uint rsh) {
    const device uint4 *p = reinterpret_cast<const device uint4 *>(base_al16 + byte_off);
    const uint4 v0 = p[0];
    if (rem == 0u) return v0;
    const uint4 v1 = p[1];
    const uint4 a = (ws & 2u) ? uint4(v0.z, v0.w, v1.x, v1.y) : v0;
    const uint2 b = (ws & 2u) ? uint2(v1.z, v1.w) : uint2(v1.x, v1.y);
    const uint4 r = (ws & 1u) ? uint4(a.y, a.z, a.w, b.x) : a;
    const uint r4 = (ws & 1u) ? b.y : b.x;
    if (sh == 0u) return r;
    return uint4((r.x >> sh) | (r.y << rsh), (r.y >> sh) | (r.z << rsh),
                 (r.z >> sh) | (r.w << rsh), (r.w >> sh) | (r4 << rsh));
}

template <typename AT>
inline void mk_fill_as_k128(
    const device float *x_base, uint xs, uint rows, uint k0, uint tid, uint n_threads,
    threadgroup AT *As) {
    for (uint idx = tid; idx < 256u; idx += n_threads) {
        const uint r = idx >> 5u;
        const uint q4 = idx & 31u;
        const float4 v = (r < rows)
            ? *reinterpret_cast<const device float4 *>(x_base + ulong(r) * xs + k0 + q4 * 4u)
            : float4(0.0f);
        const uint c = q4 >> 3u;
        const uint j0 = (q4 & 7u) * 2u;
        const uint k_lo = c * 2u, k_hi = k_lo + 1u;
        As[(j0 * 8u + k_lo) * 8u + r] = AT(v.x);
        As[(j0 * 8u + k_hi) * 8u + r] = AT(v.y);
        As[((j0 + 1u) * 8u + k_lo) * 8u + r] = AT(v.z);
        As[((j0 + 1u) * 8u + k_hi) * 8u + r] = AT(v.w);
    }
}

template <bool AL16>
inline void mk_q4_g64_fp32_regmma_4s_nt2_k128_db_impl(
    device const uchar *wb, device const uchar *sb,
    device const uchar *bb, device float *arena,
    constant MK &p, uint tgid, uint simd, uint lane,
    threadgroup float *As) {
    const uint tile_col0 = (tgid * 4u + simd) * 16u;
    const uint rows = min(p.rows, 8u);
    const uint tid = simd * 32u + lane;
    const uint fr = ((lane >> 2u) & 4u) + ((lane >> 1u) & 3u);
    const uint fc = (((lane >> 2u) & 2u) | (lane & 1u)) * 2u;
    const uint c = fc >> 1u;
    const ulong rb = ulong(p.n >> 1u), ng = ulong(p.n >> 6u);
    const device float *x_base = arena + p.x + ulong(p.row0) * p.xs;

    const device uchar *wa[2];
    ulong gr_row[2];
    uint rem_c[2], ws_c[2], sh_c[2], rsh_c[2];
    MK_UNROLL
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
        threadgroup float *cur_As = As + buf * 1024u;
        mk_fill_as_k128<float>(x_base, p.xs, rows, k0, tid, 128u, cur_As);
        const ulong g_off = ulong((k0 >> 6u) + (c >> 1u));
        const ulong kb = ulong((k0 >> 1u) + c * 16u);
        uint4 wv[2];
        float sc[2], bi[2];
        MK_UNROLL
        for (uint nt = 0u; nt < 2u; ++nt) {
            wv[nt] = AL16
                ? *reinterpret_cast<const device uint4 *>(wa[nt] + kb)
                : mk_load_u4_1lane(wa[nt], kb, rem_c[nt], ws_c[nt], sh_c[nt], rsh_c[nt]);
            sc[nt] = AL16
                ? mk_load_bf16_al2(sb, p.s + (gr_row[nt] + g_off) * 2ul)
                : mk_load_bf16_u(sb, p.s + (gr_row[nt] + g_off) * 2ul);
            bi[nt] = AL16
                ? mk_load_bf16_al2(bb, p.b + (gr_row[nt] + g_off) * 2ul)
                : mk_load_bf16_u(bb, p.b + (gr_row[nt] + g_off) * 2ul);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        MK_UNROLL
        for (uint j = 0u; j < 16u; ++j) {
            simdgroup_float8x8 Xm;
            simdgroup_load(Xm, cur_As + j * 64u, 8u, ulong2(0), false);
            const uint shf = (j & 3u) * 8u, widx = j >> 2u;
            MK_UNROLL
            for (uint nt = 0u; nt < 2u; ++nt) {
                const uint byte_v = (wv[nt][widx] >> shf) & 0xffu;
                simdgroup_float8x8 Wm;
                Wm.thread_elements()[0] = fma(float(byte_v & 0xfu), sc[nt], bi[nt]);
                Wm.thread_elements()[1] = fma(float(byte_v >> 4u), sc[nt], bi[nt]);
                simdgroup_multiply_accumulate(C[nt], Wm, Xm, C[nt]);
            }
        }
        buf ^= 1u;
    }

    if (tile_col0 >= p.m) return;
    MK_UNROLL
    for (uint nt = 0u; nt < 2u; ++nt) {
        const uint col = tile_col0 + nt * 8u + fr;
        if (col < p.m) {
            if (fc + 0u < rows) arena[p.y + ulong(p.row0 + fc + 0u) * p.ys + col] = C[nt].thread_elements()[0];
            if (fc + 1u < rows) arena[p.y + ulong(p.row0 + fc + 1u) * p.ys + col] = C[nt].thread_elements()[1];
        }
    }
}

kernel void mk_q4_g64_fp32_regmma_4s_nt2_k128_db(
    device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
    device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
    constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup float As[2048u];
    mk_q4_g64_fp32_regmma_4s_nt2_k128_db_impl<false>(wb, sb, bb, arena, p, tgid, simd, lane, As);
}

kernel void mk_q4_g64_fp32_regmma_4s_nt2_k128_db_al16(
    device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
    device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
    constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup float As[2048u];
    mk_q4_g64_fp32_regmma_4s_nt2_k128_db_impl<true>(wb, sb, bb, arena, p, tgid, simd, lane, As);
}

template <bool AL16 = false>
inline void mk_regmma_load_sb(
    device const uchar *sb, ulong s_off, device const uchar *bb, ulong b_off,
    ulong g_off, const thread ulong (&gr_row)[1], uint c, uint l0,
    thread float (&sc)[1], thread float (&bi)[1]) {
    const float fsb = (c < 2u)
        ? (AL16
            ? mk_load_bf16_al2((c == 0u) ? sb : bb, ((c == 0u) ? s_off : b_off) + (gr_row[0] + g_off) * 2ul)
            : mk_load_bf16_u((c == 0u) ? sb : bb, ((c == 0u) ? s_off : b_off) + (gr_row[0] + g_off) * 2ul))
        : 0.0f;
    sc[0] = simd_shuffle(fsb, l0);
    bi[0] = simd_shuffle(fsb, l0 | 1u);
}

template <bool AL16 = false>
inline void mk_regmma_load_sb(
    device const uchar *sb, ulong s_off, device const uchar *bb, ulong b_off,
    ulong g_off, const thread ulong (&gr_row)[2], uint c, uint l0,
    thread float (&sc)[2], thread float (&bi)[2]) {
    const ulong gr_l = (c < 2u) ? gr_row[0] : gr_row[1];
    const bool is_b = (c & 1u) != 0u;
    const float fsb = AL16
        ? mk_load_bf16_al2(is_b ? bb : sb, (is_b ? b_off : s_off) + (gr_l + g_off) * 2ul)
        : mk_load_bf16_u(is_b ? bb : sb, (is_b ? b_off : s_off) + (gr_l + g_off) * 2ul);
    sc[0] = simd_shuffle(fsb, l0);
    bi[0] = simd_shuffle(fsb, l0 | 1u);
    sc[1] = simd_shuffle(fsb, l0 | 8u);
    bi[1] = simd_shuffle(fsb, l0 | 9u);
}

template <uint SIMDS, uint NT, bool AL16 = false>
inline void mk_q4_g64_fp32_regmma_sk_k64_core(
    device const uchar *wb, ulong w_off,
    device const uchar *sb, ulong s_off,
    device const uchar *bb, ulong b_off,
    device float *arena, uint x_off, uint xs, uint y_off, uint ys,
    uint row0, uint rows_in, uint n, uint m, uint col0,
    uint simd, uint lane, threadgroup float *smem) {
    const uint rows = min(rows_in, 8u);
    const uint fr = ((lane >> 2u) & 4u) + ((lane >> 1u) & 3u);
    const uint fc = (((lane >> 2u) & 2u) | (lane & 1u)) * 2u;
    const uint c = fc >> 1u;
    const uint l0 = lane & ~9u;
    const uint k_chunk = n / SIMDS, ks = simd * k_chunk, ke = ks + k_chunk;
    const ulong rb = ulong(n >> 1u), ng = ulong(n >> 6u);
    const device float *x_base = arena + x_off + ulong(row0) * xs;
    threadgroup float *my_As = smem + simd * 512u;

    ulong wr_row[NT], gr_row[NT];
    #pragma unroll
    for (uint nt = 0u; nt < NT; ++nt) {
        const uint col = min(col0 + nt * 8u + fr, m - 1u);
        wr_row[nt] = w_off + ulong(col) * rb;
        gr_row[nt] = ulong(col) * ng;
    }

    simdgroup_float8x8 C[NT];
    #pragma unroll
    for (uint nt = 0u; nt < NT; ++nt) C[nt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = ks; k0 < ke; k0 += 64u) {
        #pragma unroll
        for (uint pass = 0u; pass < 4u; ++pass) {
            const uint idx = pass * 32u + lane;
            const uint r = idx >> 4u, q4 = idx & 15u;
            const float4 v = (r < rows)
                ? *reinterpret_cast<const device float4 *>(x_base + ulong(r) * xs + k0 + q4 * 4u)
                : float4(0.0f);
            const uint cc = q4 >> 2u, j0 = (q4 & 3u) * 2u;
            const uint k_lo = cc * 2u, k_hi = k_lo + 1u;
            my_As[(j0 * 8u + k_lo) * 8u + r] = v.x;
            my_As[(j0 * 8u + k_hi) * 8u + r] = v.y;
            my_As[((j0 + 1u) * 8u + k_lo) * 8u + r] = v.z;
            my_As[((j0 + 1u) * 8u + k_hi) * 8u + r] = v.w;
        }
        const ulong g_off = ulong(k0 >> 6u);
        const ulong kb = ulong((k0 >> 1u) + c * 8u);
        uint2 wv[NT];
        float sc[NT], bi[NT];
        #pragma unroll
        for (uint nt = 0u; nt < NT; ++nt) {
            wv[nt] = AL16 ? *reinterpret_cast<const device uint2 *>(wb + wr_row[nt] + kb) : mk_load_u2_any(wb, wr_row[nt] + kb);
        }
        mk_regmma_load_sb<AL16>(sb, s_off, bb, b_off, g_off, gr_row, c, l0, sc, bi);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            simdgroup_float8x8 Xm;
            simdgroup_load(Xm, my_As + j * 64u, 8u, ulong2(0), false);
            const uint shf = (j & 3u) * 8u, widx = j >> 2u;
            #pragma unroll
            for (uint nt = 0u; nt < NT; ++nt) {
                const uint byte_v = (wv[nt][widx] >> shf) & 0xffu;
                simdgroup_float8x8 Wm;
                Wm.thread_elements()[0] = fma(float(byte_v & 0xfu), sc[nt], bi[nt]);
                Wm.thread_elements()[1] = fma(float(byte_v >> 4u), sc[nt], bi[nt]);
                simdgroup_multiply_accumulate(C[nt], Wm, Xm, C[nt]);
            }
        }
        if (k0 + 64u < ke) simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint nt = 0u; nt < NT; ++nt) {
        threadgroup float *rp = smem + (simd * NT + nt) * 64u;
        rp[fr * 8u + fc + 0u] = C[nt].thread_elements()[0];
        rp[fr * 8u + fc + 1u] = C[nt].thread_elements()[1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint tid = simd * 32u + lane;
    const uint tot_out = NT * 64u;
    for (uint i = tid; i < tot_out; i += SIMDS * 32u) {
        const uint nt = i >> 6u, rem64 = i & 63u;
        const uint rr = rem64 >> 3u, rm = rem64 & 7u;
        const uint col = col0 + nt * 8u + rr;
        if (rm < rows && col < m) {
            float sum = 0.0f;
            #pragma unroll
            for (uint s = 0u; s < SIMDS; ++s) sum += smem[(s * NT + nt) * 64u + rem64];
            arena[y_off + ulong(row0 + rm) * ys + col] = sum;
        }
    }
}

kernel void mk_q4_g64_fp32_regmma_multi_sk4_nt2_k64(
    device const uchar *wb [[buffer(0)]], device float *arena [[buffer(1)]],
    constant MKX &mx [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup float smem[4u * 512u];
    uint tile = tgid;
    uint mi = 0u;
    for (; mi < mx.count; ++mi) {
        const uint nt = (mx.mat[mi].m + 15u) / 16u;
        if (tile < nt) break;
        tile -= nt;
    }
    if (mi >= mx.count) return;
    constant MKMat &mt = mx.mat[mi];
    mk_q4_g64_fp32_regmma_sk_k64_core<4u, 2u>(
        wb, mt.w, wb, mt.s, wb, mt.b,
        arena, mx.p.x, mx.p.xs, mt.y, mt.ys,
        mx.p.row0, mx.p.rows, mx.p.n, mt.m, tile * 16u, simd, lane, smem);
}

kernel void mk_q4_g64_fp32_regmma_multi_sk4_nt2_k64_al16(
    device const uchar *wb [[buffer(0)]], device float *arena [[buffer(1)]],
    constant MKX &mx [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup float smem[4u * 512u];
    uint tile = tgid;
    uint mi = 0u;
    for (; mi < mx.count; ++mi) {
        const uint nt = (mx.mat[mi].m + 15u) / 16u;
        if (tile < nt) break;
        tile -= nt;
    }
    if (mi >= mx.count) return;
    constant MKMat &mt = mx.mat[mi];
    mk_q4_g64_fp32_regmma_sk_k64_core<4u, 2u, true>(
        wb, mt.w, wb, mt.s, wb, mt.b,
        arena, mx.p.x, mx.p.xs, mt.y, mt.ys,
        mx.p.row0, mx.p.rows, mx.p.n, mt.m, tile * 16u, simd, lane, smem);
}

kernel void mk_q4_g64_fp32_regmma_sk8_nt2_k64(
    device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
    device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
    constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup float smem[8u * 512u];
    const uint col0 = tgid * 16u;
    if (col0 >= p.m) return;
    mk_q4_g64_fp32_regmma_sk_k64_core<8u, 2u>(
        wb, p.w, sb, p.s, bb, p.b,
        arena, p.x, p.xs, p.y, p.ys,
        p.row0, p.rows, p.n, p.m, col0, simd, lane, smem);
}

kernel void mk_q4_g64_fp32_regmma_sk8_nt1_k64(
    device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
    device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
    constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup float smem[8u * 512u];
    const uint col0 = tgid * 8u;
    if (col0 >= p.m) return;
    mk_q4_g64_fp32_regmma_sk_k64_core<8u, 1u>(
        wb, p.w, sb, p.s, bb, p.b,
        arena, p.x, p.xs, p.y, p.ys,
        p.row0, p.rows, p.n, p.m, col0, simd, lane, smem);
}

kernel void mk_q4_g64_fp32_regmma_sk8_nt1_k64_al16(
    device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
    device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
    constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup float smem[8u * 512u];
    const uint col0 = tgid * 8u;
    if (col0 >= p.m) return;
    mk_q4_g64_fp32_regmma_sk_k64_core<8u, 1u, true>(
        wb, p.w, sb, p.s, bb, p.b,
        arena, p.x, p.xs, p.y, p.ys,
        p.row0, p.rows, p.n, p.m, col0, simd, lane, smem);
}

template <uint NT, bool AL16 = false>
kernel void mk_q4_g64_hyper_up_mix_regmma_4s(
    device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
    device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
    constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup float As[1024u];
    alignas(16) threadgroup float red[4u * NT * 64u];
    const uint oc0 = tgid * (NT * 8u);
    if (oc0 >= p.m) return;
    const uint rows = min(p.rows, 8u);
    const uint tid = simd * 32u + lane;
    const uint fr = ((lane >> 2u) & 4u) + ((lane >> 1u) & 3u);
    const uint fc = (((lane >> 2u) & 2u) | (lane & 1u)) * 2u;
    const uint c = fc >> 1u;
    const device float *x_base = arena + p.x + ulong(p.row0) * p.xs;

    const device uchar *wa[NT];
    ulong gr_row[NT];
    uint rem_c[NT], ws_c[NT], sh_c[NT], rsh_c[NT];
    MK_UNROLL
    for (uint nt = 0u; nt < NT; ++nt) {
        const uint oc = min(oc0 + nt * 8u + fr, p.m - 1u);
        const ulong orow = ulong(simd) * p.m + oc;
        const ulong wr = p.w + orow * 128ul;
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
        gr_row[nt] = orow * 4ul;
    }

    simdgroup_float8x8 C[NT];
    MK_UNROLL
    for (uint nt = 0u; nt < NT; ++nt) C[nt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0u; k0 < 256u; k0 += 128u) {
        mk_fill_as_k128<float>(x_base, p.xs, rows, k0, tid, 128u, As);
        const ulong g_off = ulong((k0 >> 6u) + (c >> 1u));
        const ulong kb = ulong((k0 >> 1u) + c * 16u);
        uint4 wv[NT];
        float sc[NT], bi[NT];
        const bool is_b = (c & 1u) != 0u;
        const uint l_s = lane & ~1u;
        const uint l_b = lane | 1u;
        MK_UNROLL
        for (uint nt = 0u; nt < NT; ++nt) {
            wv[nt] = AL16
                ? *reinterpret_cast<const device uint4 *>(wa[nt] + kb)
                : mk_load_u4_1lane(wa[nt], kb, rem_c[nt], ws_c[nt], sh_c[nt], rsh_c[nt]);
            const float fsb = AL16
                ? mk_load_bf16_al2(is_b ? bb : sb, (is_b ? p.b : p.s) + (gr_row[nt] + g_off) * 2ul)
                : mk_load_bf16_u(is_b ? bb : sb, (is_b ? p.b : p.s) + (gr_row[nt] + g_off) * 2ul);
            sc[nt] = simd_shuffle(fsb, l_s);
            bi[nt] = simd_shuffle(fsb, l_b);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        MK_UNROLL
        for (uint j = 0u; j < 16u; ++j) {
            simdgroup_float8x8 Xm;
            simdgroup_load(Xm, As + j * 64u, 8u, ulong2(0), false);
            const uint shf = (j & 3u) * 8u, widx = j >> 2u;
            MK_UNROLL
            for (uint nt = 0u; nt < NT; ++nt) {
                const uint byte_v = (wv[nt][widx] >> shf) & 0xffu;
                simdgroup_float8x8 Wm;
                Wm.thread_elements()[0] = fma(float(byte_v & 0xfu), sc[nt], bi[nt]);
                Wm.thread_elements()[1] = fma(float(byte_v >> 4u), sc[nt], bi[nt]);
                simdgroup_multiply_accumulate(C[nt], Wm, Xm, C[nt]);
            }
        }
        if (k0 == 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    MK_UNROLL
    for (uint nt = 0u; nt < NT; ++nt) {
        const uint oc = oc0 + nt * 8u + fr;
        threadgroup float *rp = red + (simd * NT + nt) * 64u;
        float v0 = 0.0f, v1 = 0.0f;
        if (oc < p.m) {
            if (fc + 0u < rows) v0 = arena[p.z + ulong(p.row0 + fc + 0u) * p.zs + ulong(simd) * p.m + oc] * mk_sigmoid(C[nt].thread_elements()[0]);
            if (fc + 1u < rows) v1 = arena[p.z + ulong(p.row0 + fc + 1u) * p.zs + ulong(simd) * p.m + oc] * mk_sigmoid(C[nt].thread_elements()[1]);
        }
        rp[fr * 8u + fc + 0u] = v0;
        rp[fr * 8u + fc + 1u] = v1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint tot = NT * 64u;
    for (uint i = tid; i < tot; i += 128u) {
        const uint nt = i >> 6u, rem64 = i & 63u;
        const uint rr = rem64 >> 3u, rm = rem64 & 7u;
        const uint oc = oc0 + nt * 8u + rr;
        if (rm < rows && oc < p.m) {
            const float m0 = red[(0u * NT + nt) * 64u + rem64];
            const float m1 = red[(1u * NT + nt) * 64u + rem64];
            const float m2 = red[(2u * NT + nt) * 64u + rem64];
            const float m3 = red[(3u * NT + nt) * 64u + rem64];
            arena[p.y + ulong(p.row0 + rm) * p.ys + oc] = ((m0 + m1) + (m2 + m3)) * 0.25f;
        }
    }
}

template [[host_name("mk_q4_g64_hyper_up_mix_regmma_4s_nt1")]] kernel void mk_q4_g64_hyper_up_mix_regmma_4s<1u, false>(
    device const uchar*, device const uchar*, device const uchar*, device float*, constant MK&, uint, uint, uint);
template [[host_name("mk_q4_g64_hyper_up_mix_regmma_4s_nt1_al16")]] kernel void mk_q4_g64_hyper_up_mix_regmma_4s<1u, true>(
    device const uchar*, device const uchar*, device const uchar*, device float*, constant MK&, uint, uint, uint);
template [[host_name("mk_q4_g64_hyper_up_mix_regmma_4s_nt2")]] kernel void mk_q4_g64_hyper_up_mix_regmma_4s<2u, false>(
    device const uchar*, device const uchar*, device const uchar*, device float*, constant MK&, uint, uint, uint);

template <uint TASK_OFF>
kernel void mk_mlx_moe_gate_up_q4_b4_regmma_fp32_t(
    device const uchar *gw [[buffer(0)]], device const uchar *gs [[buffer(1)]],
    device const uchar *gb [[buffer(2)]], device const uchar *uw [[buffer(3)]],
    device const uchar *us [[buffer(4)]], device const uchar *ub [[buffer(5)]],
    device float *arena [[buffer(6)]], device const uint *group_buf [[buffer(7)]],
    constant MKX &mx [[buffer(8)]], uint2 tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup float As[2048u];
    constant MK &p = mx.p;
    constant MKMat &mg = mx.mat[0];
    constant MKMat &mu = mx.mat[1];
    const uint uid = tgid.y;
    if (uid >= group_buf[27u]) return;
    device const uint *task = group_buf + ulong(TASK_OFF) + ulong(uid) * 6ul;
    const uint eid = task[0];
    uint rl[4], sl[4];
    MK_UNROLL
    for (uint m = 0u; m < 4u; ++m) {
        const uint pr = task[2u + m];
        rl[m] = pr >> 8u;
        sl[m] = pr & 0xffu;
    }

    const uint tid = simd * 32u + lane;
    for (uint g = tid; g < 256u; g += 128u) {
        *reinterpret_cast<threadgroup float4 *>(As + g * 8u + 4u) = float4(0.0f);
    }

    const uint fr = ((lane >> 2u) & 4u) + ((lane >> 1u) & 3u);
    const uint fc = (((lane >> 2u) & 2u) | (lane & 1u)) * 2u;
    const uint c = fc >> 1u;
    const uint col = tgid.x * 32u + simd * 8u + fr;
    const uint col_c = min(col, p.m - 1u);

    const ulong row_wb = ulong(p.n >> 1u), row_elems = ulong(p.m) * row_wb, ng = ulong(p.n >> 6u);
    const ulong sb_off = (ulong(eid) * ulong(p.m) + ulong(col_c)) * ng * 2ul;
    const ulong eg_w = mg.w + ulong(eid) * row_elems + ulong(col_c) * row_wb;
    const ulong eu_w = mu.w + ulong(eid) * row_elems + ulong(col_c) * row_wb;
    const uint remg = uint(eg_w & 15ul), wsg = remg >> 2u, shg = (remg & 3u) * 8u, rshg = 32u - shg;
    const uint remu = uint(eu_w & 15ul), wsu = remu >> 2u, shu = (remu & 3u) * 8u, rshu = 32u - shu;
    const device uchar *ga = gw + (eg_w & ~15ul), *ua = uw + (eu_w & ~15ul);
    const ulong eg_s = mg.s + sb_off, eg_b = mg.b + sb_off;
    const ulong eu_s = mu.s + sb_off, eu_b = mu.b + sb_off;

    simdgroup_float8x8 Cg = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 Cu = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint r_load = tid >> 5u;
    const uint q4 = tid & 31u;
    const uint cc = q4 >> 3u, j0 = (q4 & 7u) * 2u;
    const uint k_lo = cc * 2u, k_hi = k_lo + 1u;
    const device float *x_load = arena + p.x + ulong(p.row0 + rl[r_load]) * p.xs + q4 * 4u;

    uint buf = 0u;
    for (uint k0 = 0u; k0 < p.n; k0 += 128u) {
        threadgroup float *cur_As = As + buf * 1024u;
        const float4 v = *reinterpret_cast<const device float4 *>(x_load + k0);
        cur_As[(j0 * 8u + k_lo) * 8u + r_load] = v.x;
        cur_As[(j0 * 8u + k_hi) * 8u + r_load] = v.y;
        cur_As[((j0 + 1u) * 8u + k_lo) * 8u + r_load] = v.z;
        cur_As[((j0 + 1u) * 8u + k_hi) * 8u + r_load] = v.w;

        const ulong g_sb = (ulong(k0 >> 6u) + ulong(c >> 1u)) * 2ul;
        const ulong kb = ulong((k0 >> 1u) + c * 16u);
        const uint4 wg = mk_load_u4_1lane(ga, kb, remg, wsg, shg, rshg);
        const uint4 wu = mk_load_u4_1lane(ua, kb, remu, wsu, shu, rshu);
        const float scg = mk_load_bf16_u(gs, eg_s + g_sb), big = mk_load_bf16_u(gb, eg_b + g_sb);
        const float scu = mk_load_bf16_u(us, eu_s + g_sb), biu = mk_load_bf16_u(ub, eu_b + g_sb);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        MK_UNROLL
        for (uint j = 0u; j < 16u; ++j) {
            simdgroup_float8x8 Xm, Wg, Wu;
            simdgroup_load(Xm, cur_As + j * 64u, 8u, ulong2(0), false);
            const uint shf = (j & 3u) * 8u, widx = j >> 2u;
            const uint bg = (wg[widx] >> shf) & 0xffu;
            const uint bu = (wu[widx] >> shf) & 0xffu;
            Wg.thread_elements()[0] = fma(float(bg & 0xfu), scg, big);
            Wg.thread_elements()[1] = fma(float(bg >> 4u), scg, big);
            Wu.thread_elements()[0] = fma(float(bu & 0xfu), scu, biu);
            Wu.thread_elements()[1] = fma(float(bu >> 4u), scu, biu);
            simdgroup_multiply_accumulate(Cg, Wg, Xm, Cg);
            simdgroup_multiply_accumulate(Cu, Wu, Xm, Cu);
        }
        buf ^= 1u;
    }

    if (col < p.m && fc < 4u) {
        {
            const float sg = Cg.thread_elements()[0], su = Cu.thread_elements()[0];
            arena[p.y + ulong(p.row0 + rl[fc + 0u]) * p.ys + ulong(sl[fc + 0u]) * p.m + col] = (sg * mk_sigmoid(sg)) * su;
        }
        {
            const float sg = Cg.thread_elements()[1], su = Cu.thread_elements()[1];
            arena[p.y + ulong(p.row0 + rl[fc + 1u]) * p.ys + ulong(sl[fc + 1u]) * p.m + col] = (sg * mk_sigmoid(sg)) * su;
        }
    }
}

template [[host_name("mk_mlx_moe_gate_up_q4_b4_regmma_fp32")]] kernel void mk_mlx_moe_gate_up_q4_b4_regmma_fp32_t<1472u>(
    device const uchar*, device const uchar*, device const uchar*, device const uchar*,
    device const uchar*, device const uchar*, device float*, device const uint*,
    constant MKX&, uint2, uint, uint);
template [[host_name("mk_mlx_moe_gate_up_q4_wb4_regmma_fp32")]] kernel void mk_mlx_moe_gate_up_q4_b4_regmma_fp32_t<4800u>(
    device const uchar*, device const uchar*, device const uchar*, device const uchar*,
    device const uchar*, device const uchar*, device float*, device const uint*,
    constant MKX&, uint2, uint, uint);

template <uint SIMDS, uint R_FIX, bool AL16 = false>
kernel void mk_q4_g64_fp32_stream_sk_bn2(
    device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
    device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
    constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[SIMDS * 2u * R_FIX];
    const uint col0 = tgid * 2u;
    if (col0 >= p.m) return;
    const uint rows = min(p.rows, R_FIX);
    const uint k_chunk = p.n / SIMDS;
    const uint ks = simd * k_chunk, ke = ks + k_chunk;
    const ulong rb = ulong(p.n >> 1u), ng = ulong(p.n >> 6u);
    const uint g_in = lane >> 1u, k_off = lane * 32u;
    const bool hi = (lane >= 16u);
    const float4 odd = float4(1.0f, 0.0625f, 1.0f, 0.0625f);
    const device float *xr[R_FIX];
    #pragma unroll
    for (uint r = 0u; r < R_FIX; ++r) {
        xr[r] = arena + p.x + ulong(p.row0 + min(r, rows - 1u)) * p.xs + k_off;
    }

    const device uchar *wa[2];
    ulong gr_row[2];
    uint rem_c[2], ws_c[2], sh_c[2], rsh_c[2];
    #pragma unroll
    for (uint b = 0u; b < 2u; ++b) {
        const uint col = min(col0 + b, p.m - 1u);
        const ulong wr = p.w + ulong(col) * rb;
        rem_c[b] = AL16 ? 0u : uint(wr & 15ul);
        ws_c[b] = rem_c[b] >> 2u;
        sh_c[b] = (rem_c[b] & 3u) * 8u;
        rsh_c[b] = 32u - sh_c[b];
        wa[b] = wb + (AL16 ? wr : (wr & ~15ul));
        gr_row[b] = ulong(col) * ng;
    }

    float tot[2][R_FIX];
    #pragma unroll
    for (uint b = 0u; b < 2u; ++b)
        for (uint r = 0u; r < R_FIX; ++r) tot[b][r] = 0.0f;

    for (uint k = ks; k < ke; k += 1024u) {
        const ulong g0 = ulong(k >> 6u) + ulong(lane & 15u);
        uint4 wv[2];
        if constexpr (AL16) {
            wv[0] = reinterpret_cast<const device uint4 *>(wa[0] + ulong(k >> 1u))[lane];
            wv[1] = reinterpret_cast<const device uint4 *>(wa[1] + ulong(k >> 1u))[lane];
        } else {
            wv[0] = mk_load_u4_n_hoist<32u>(wa[0], ulong(k >> 1u), lane, rem_c[0], ws_c[0], sh_c[0], rsh_c[0]);
            wv[1] = mk_load_u4_n_hoist<32u>(wa[1], ulong(k >> 1u), lane, rem_c[1], ws_c[1], sh_c[1], rsh_c[1]);
        }
        float d[2][R_FIX], xs[R_FIX];
        #pragma unroll
        for (uint r = 0u; r < R_FIX; ++r) { d[0][r] = 0.0f; d[1][r] = 0.0f; xs[r] = 0.0f; }

        #pragma unroll
        for (uint q = 0u; q < 8u; ++q) {
            const uint ko = k + q * 4u;
            const uint shf = (q & 1u) * 16u, idx = q >> 1u;
            float4 xm[R_FIX];
            #pragma unroll
            for (uint r = 0u; r < R_FIX; ++r) {
                float4 xv = *reinterpret_cast<const device float4 *>(xr[r] + ko);
                xs[r] += (xv.x + xv.y) + (xv.z + xv.w);
                xm[r] = xv * odd;
            }
            #pragma unroll
            for (uint b = 0u; b < 2u; ++b) {
                const uint hw = (wv[b][idx] >> shf) & 0xffffu;
                const float4 wf = float4(float(hw & 0xfu), float(hw & 0xf0u), float((hw >> 8u) & 0xfu), float((hw >> 8u) & 0xf0u));
                #pragma unroll
                for (uint r = 0u; r < R_FIX; ++r) {
                    d[b][r] = fma(wf.x, xm[r].x, fma(wf.y, xm[r].y, fma(wf.z, xm[r].z, fma(wf.w, xm[r].w, d[b][r]))));
                }
            }
        }
        #pragma unroll
        for (uint b = 0u; b < 2u; ++b) {
            const float sb_v = AL16 ? mk_load_bf16_al2(hi ? bb : sb, (hi ? p.b : p.s) + (gr_row[b] + g0) * 2ul)
                                    : mk_load_bf16_u(hi ? bb : sb, (hi ? p.b : p.s) + (gr_row[b] + g0) * 2ul);
            const float sc = simd_shuffle(sb_v, g_in), bi = simd_shuffle(sb_v, 16u + g_in);
            #pragma unroll
            for (uint r = 0u; r < R_FIX; ++r) tot[b][r] = fma(d[b][r], sc, fma(xs[r], bi, tot[b][r]));
        }
    }

    #pragma unroll
    for (uint b = 0u; b < 2u; ++b) {
        #pragma unroll
        for (uint r = 0u; r < R_FIX; ++r) {
            const float s = simd_sum(tot[b][r]);
            if (lane == 0u) part[(simd * 2u + b) * R_FIX + r] = s;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint tid = simd * 32u + lane;
    const uint n_out = 2u * R_FIX;
    if (tid < n_out) {
        const uint b = tid / R_FIX, r = tid % R_FIX;
        const uint col = col0 + b;
        if (r < rows && col < p.m) {
            float v = 0.0f;
            #pragma unroll
            for (uint sg = 0u; sg < SIMDS; ++sg) v += part[(sg * 2u + b) * R_FIX + r];
            if (p.pad_k != 0u) {
                const float g = v / float(p.heads);
                v = (col < p.pad_k) ? (g * mk_sigmoid(g)) : (2.0f * mk_sigmoid(g));
            }
            arena[p.y + ulong(p.row0 + r) * p.ys + col] = v;
        }
    }
}

template [[host_name("mk_q4_g64_fp32_stream_sk8_bn2_r4")]] kernel void mk_q4_g64_fp32_stream_sk_bn2<8u, 4u>(
    device const uchar*, device const uchar*, device const uchar*, device float*, constant MK&, uint, uint, uint);
template [[host_name("mk_q4_g64_fp32_stream_sk4_bn2_r8")]] kernel void mk_q4_g64_fp32_stream_sk_bn2<4u, 8u>(
    device const uchar*, device const uchar*, device const uchar*, device float*, constant MK&, uint, uint, uint);
template [[host_name("mk_q4_g64_fp32_stream_sk4_bn2_r8_al16")]] kernel void mk_q4_g64_fp32_stream_sk_bn2<4u, 8u, true>(
    device const uchar*, device const uchar*, device const uchar*, device float*, constant MK&, uint, uint, uint);

// Half-SIMD split-K=16 streaming GEMM for p.n == 8192, rows <= 4, BN == 1 (1 TG per column, 256 threads).
template <bool AL16 = false>
kernel void mk_q4_g64_fp32_stream_sk16_bn1_r4_t(
    device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
    device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
    constant MK &p [[buffer(8)]], uint col [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    if (col >= p.m) return;
    const uint rows = min(p.rows, 4u);
    const uint hhalf = lane >> 4u;
    const uint q = lane & 15u;
    const uint base_l = lane & ~15u;
    const uint ks = (simd * 2u + hhalf) * 512u;
    const ulong row_wb = ulong(p.n >> 1u);
    const ulong ng = ulong(p.n >> 6u);
    const ulong wr = p.w + ulong(col) * row_wb;
    uint4 w0;
    if constexpr (AL16) {
        w0 = reinterpret_cast<const device uint4 *>(wb + wr + ulong(ks >> 1u))[q];
    } else {
        const uint rem = uint(wr & 15ul), ws = rem >> 2u, sh = (rem & 3u) * 8u, rsh = 32u - sh;
        const device uchar *wa = wb + (wr & ~15ul);
        w0 = mk_load_u4_n_hoist<16u>(wa, ulong(ks >> 1u), q, rem, ws, sh, rsh);
    }
    const bool hi = (q >= 8u);
    const uint g_in = q >> 1u;
    const ulong g_sb = ulong(ks >> 6u) + ulong(q & 7u);
    const float f0 = AL16 ? mk_load_bf16_al2(hi ? bb : sb, (hi ? p.b : p.s) + (ulong(col) * ng + g_sb) * 2ul)
                          : mk_load_bf16_u(hi ? bb : sb, (hi ? p.b : p.s) + (ulong(col) * ng + g_sb) * 2ul);
    const float sc0 = simd_shuffle(f0, base_l + g_in);
    const float bi0 = simd_shuffle(f0, base_l + 8u + g_in);
    const float4 odd = float4(1.0f, 0.0625f, 1.0f, 0.0625f);
    const device float *xr[4u];
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        xr[r] = arena + p.x + ulong(p.row0 + min(r, rows - 1u)) * p.xs + ks + q * 32u;
    }

    float d0[4u], xs[4u];
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) { d0[r] = 0.0f; xs[r] = 0.0f; }

    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        const uint shf = (j & 1u) * 16u, idx = j >> 1u;
        const uint h0 = (w0[idx] >> shf) & 0xffffu;
        const float4 v0 = float4(float(h0 & 0xfu), float(h0 & 0xf0u), float((h0 >> 8u) & 0xfu), float((h0 >> 8u) & 0xf0u));
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            float4 xv = *reinterpret_cast<const device float4 *>(xr[r] + j * 4u);
            xs[r] += (xv.x + xv.y) + (xv.z + xv.w);
            xv *= odd;
            d0[r] = fma(v0.x, xv.x, fma(v0.y, xv.y, fma(v0.z, xv.z, fma(v0.w, xv.w, d0[r]))));
        }
    }

    threadgroup float p0[8u * 4u];
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        const float s0 = simd_sum(fma(d0[r], sc0, xs[r] * bi0));
        if (lane == 0u) p0[simd * 4u + r] = s0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u && lane < rows) {
        float v = 0.0f;
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) v += p0[s * 4u + lane];
        if (p.pad_k != 0u) {
            const float g = v / float(p.heads);
            v = (col < p.pad_k) ? (g * mk_sigmoid(g)) : (2.0f * mk_sigmoid(g));
        }
        arena[p.y + ulong(p.row0 + lane) * p.ys + col] = v;
    }
}

template [[host_name("mk_q4_g64_fp32_stream_sk16_bn1_r4")]] kernel void mk_q4_g64_fp32_stream_sk16_bn1_r4_t<false>(
    device const uchar*, device const uchar*, device const uchar*, device float*, constant MK&, uint, uint, uint);
template [[host_name("mk_q4_g64_fp32_stream_sk16_bn1_r4_al16")]] kernel void mk_q4_g64_fp32_stream_sk16_bn1_r4_t<true>(
    device const uchar*, device const uchar*, device const uchar*, device float*, constant MK&, uint, uint, uint);

template <bool AL16 = false>
kernel void mk_bf16_fp32_stream_sk8_bn2_r4_t(
    device const uchar *wb [[buffer(0)]], device float *arena [[buffer(1)]],
    constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[8u * 2u * 4u];
    const uint col0 = tgid * 2u;
    if (col0 >= p.m) return;
    const uint rows = min(p.rows, 4u);
    const uint k_chunk = p.n / 8u;
    const uint ks = simd * k_chunk, ke = ks + k_chunk;
    const ulong rb = ulong(p.n) * 2ul;
    const device float *xr[4];
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        xr[r] = arena + p.x + ulong(p.row0 + min(r, rows - 1u)) * p.xs + lane * 8u;
    }

    const device uchar *wa[2];
    uint rem_c[2], ws_c[2], sh_c[2], rsh_c[2];
    #pragma unroll
    for (uint b = 0u; b < 2u; ++b) {
        const uint col = min(col0 + b, p.m - 1u);
        const ulong wr = p.w + ulong(col) * rb;
        rem_c[b] = AL16 ? 0u : uint(wr & 15ul);
        ws_c[b] = rem_c[b] >> 2u;
        sh_c[b] = (rem_c[b] & 3u) * 8u;
        rsh_c[b] = 32u - sh_c[b];
        wa[b] = wb + (AL16 ? wr : (wr & ~15ul));
    }

    float acc[2][4];
    #pragma unroll
    for (uint b = 0u; b < 2u; ++b)
        for (uint r = 0u; r < 4u; ++r) acc[b][r] = 0.0f;

    for (uint k = ks; k < ke; k += 256u) {
        uint4 cw[2];
        if constexpr (AL16) {
            cw[0] = reinterpret_cast<const device uint4 *>(wa[0] + ulong(k) * 2ul)[lane];
            cw[1] = reinterpret_cast<const device uint4 *>(wa[1] + ulong(k) * 2ul)[lane];
        } else {
            cw[0] = mk_load_u4_n_hoist<32u>(wa[0], ulong(k) * 2ul, lane, rem_c[0], ws_c[0], sh_c[0], rsh_c[0]);
            cw[1] = mk_load_u4_n_hoist<32u>(wa[1], ulong(k) * 2ul, lane, rem_c[1], ws_c[1], sh_c[1], rsh_c[1]);
        }
        #pragma unroll
        for (uint b = 0u; b < 2u; ++b) {
            const float4 b0 = float4(as_type<float>((cw[b].x & 0xffffu) << 16u), as_type<float>(cw[b].x & 0xffff0000u),
                                     as_type<float>((cw[b].y & 0xffffu) << 16u), as_type<float>(cw[b].y & 0xffff0000u));
            const float4 b1 = float4(as_type<float>((cw[b].z & 0xffffu) << 16u), as_type<float>(cw[b].z & 0xffff0000u),
                                     as_type<float>((cw[b].w & 0xffffu) << 16u), as_type<float>(cw[b].w & 0xffff0000u));
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                const device float4 *xp = reinterpret_cast<const device float4 *>(xr[r] + k);
                const float4 a0 = xp[0], a1 = xp[1];
                acc[b][r] = fma(a0.w, b0.w, fma(a0.z, b0.z, fma(a0.y, b0.y, fma(a0.x, b0.x, acc[b][r]))));
                acc[b][r] = fma(a1.w, b1.w, fma(a1.z, b1.z, fma(a1.y, b1.y, fma(a1.x, b1.x, acc[b][r]))));
            }
        }
    }
    #pragma unroll
    for (uint b = 0u; b < 2u; ++b) {
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            const float s = simd_sum(acc[b][r]);
            if (lane == 0u) part[(simd * 2u + b) * 4u + r] = s;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint tid = simd * 32u + lane;
    if (tid < 8u) {
        const uint b = tid >> 2u, r = tid & 3u;
        const uint col = col0 + b;
        if (r < rows && col < p.m) {
            float v = 0.0f;
            #pragma unroll
            for (uint sg = 0u; sg < 8u; ++sg) v += part[(sg * 2u + b) * 4u + r];
            arena[p.y + ulong(p.row0 + r) * p.ys + col] = v;
        }
    }
}

template [[host_name("mk_bf16_fp32_stream_sk8_bn2_r4")]] kernel void mk_bf16_fp32_stream_sk8_bn2_r4_t<false>(
    device const uchar*, device float*, constant MK&, uint, uint, uint);
template [[host_name("mk_bf16_fp32_stream_sk8_bn2_r4_al16")]] kernel void mk_bf16_fp32_stream_sk8_bn2_r4_t<true>(
    device const uchar*, device float*, constant MK&, uint, uint, uint);

// ---- Wave 20 Bit-Exact 100% FP32 MMA Prefill Kernels ----

inline void mk_q4_g64_prefill_32x16_bk64_fp32_core(
    device const uchar *wb, device const uchar *sb, device const uchar *bb,
    device const float *X, uint xs, device float *Y, uint ys,
    ulong wo, ulong so, ulong bo, uint M, uint K, uint N,
    uint y_row, uint y_col, uint lid, uint simd, uint lane,
    threadgroup float *Ws) {
    constexpr uint BN = 16u, BK = 64u, LDW = 68u, WTILE = BN * LDW;
    const uint qid = lane / 4u, sm = (qid & 4u) + (lane / 2u) % 4u, sn = (qid & 2u) * 2u + (lane % 2u) * 2u;
    simdgroup_float8x8 C[2][2];
    MK_UNROLL for (uint i = 0u; i < 2u; ++i)
        MK_UNROLL for (uint j = 0u; j < 2u; ++j)
            C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    device const float *xa[2];
    MK_UNROLL for (uint i = 0u; i < 2u; ++i)
        xa[i] = X + ulong(min(y_row + simd * 16u + 8u * i + sm, M - 1u)) * xs + sn;

    const uint r0 = lid >> 2u, c_off = (lid & 3u) * 16u, lir = lane & 3u, r_base = lane & ~3u;
    const uint o0 = min(y_col + r0, N - 1u);
    const device uint2 *wp0 = reinterpret_cast<const device uint2 *>(wb + wo + ulong(o0) * (K / 2u) + c_off / 2u);
    const device ushort *sb0 = reinterpret_cast<const device ushort *>(((lir == 0u) ? sb : bb) + ((lir == 0u) ? so : bo) + ulong(o0) * (K / 64u) * 2ul);
    uint2 cw = uint2(0);
    float sc = 0.0f, bi = 0.0f;
    auto fetch = [&](uint k0) {
        cw = wp0[k0 / 16u];
        const float v = (lir < 2u) ? as_type<float>(uint(sb0[k0 / 64u]) << 16u) : 0.0f;
        sc = simd_shuffle(v, r_base);
        bi = simd_shuffle(v, r_base + 1u);
    };
    auto store = [&](threadgroup float *wt) {
        const float sh = sc * 0.0625f;
        threadgroup float4 *d = reinterpret_cast<threadgroup float4 *>(wt + r0 * LDW + c_off);
        const uint ws[2] = {cw.x, cw.y};
        MK_UNROLL for (uint wi = 0u; wi < 2u; ++wi) {
            const uint w = ws[wi];
            const uint b0 = w & 0xffu, b1 = (w >> 8u) & 0xffu, b2 = (w >> 16u) & 0xffu, b3 = w >> 24u;
            d[2u * wi] = float4(
                fma(sc, float(b0 & 15u), bi), fma(sh, float(b0 & 0xf0u), bi),
                fma(sc, float(b1 & 15u), bi), fma(sh, float(b1 & 0xf0u), bi));
            d[2u * wi + 1u] = float4(
                fma(sc, float(b2 & 15u), bi), fma(sh, float(b2 & 0xf0u), bi),
                fma(sc, float(b3 & 15u), bi), fma(sh, float(b3 & 0xf0u), bi));
        }
    };

    fetch(0u);
    store(Ws);
    if (BK < K) fetch(BK);
    uint buf = 0u;
    for (uint k0 = 0u; k0 < K; k0 += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const float *wt = Ws + buf * WTILE;
        MK_UNROLL for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_float8x8 A[2], B[2];
            MK_UNROLL for (uint i = 0u; i < 2u; ++i) {
                const float2 v = *reinterpret_cast<const device float2 *>(xa[i] + k0 + kk);
                A[i].thread_elements()[0] = v.x;
                A[i].thread_elements()[1] = v.y;
            }
            MK_UNROLL for (uint j = 0u; j < 2u; ++j) {
                threadgroup const float *pt = wt + (8u * j + sn) * LDW + kk + sm;
                B[j].thread_elements()[0] = pt[0];
                B[j].thread_elements()[1] = pt[LDW];
            }
            MK_UNROLL for (uint i = 0u; i < 2u; ++i)
                MK_UNROLL for (uint j = 0u; j < 2u; ++j)
                    simdgroup_multiply_accumulate(C[i][j], A[i], B[j], C[i][j]);
        }
        if (k0 + BK < K) {
            store(Ws + (1u - buf) * WTILE);
            if (k0 + 2u * BK < K) fetch(k0 + 2u * BK);
        }
        buf = 1u - buf;
    }

    MK_UNROLL for (uint i = 0u; i < 2u; ++i) {
        const uint t = y_row + simd * 16u + 8u * i + sm;
        if (t >= M) continue;
        device float *yr = Y + ulong(t) * ys;
        MK_UNROLL for (uint j = 0u; j < 2u; ++j) {
            const uint col = y_col + 8u * j + sn;
            if (col < N) yr[col] = C[i][j].thread_elements()[0];
            if (col + 1u < N) yr[col + 1u] = C[i][j].thread_elements()[1];
        }
    }
}

kernel void mk_q4_g64_prefill_32x16_bk64_fp32_al16(
    device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
    device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
    constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint lid [[thread_index_in_threadgroup]]) {
    alignas(16) threadgroup float Ws[2u * 16u * 68u];
    const uint n_tiles = (p.m + 15u) / 16u;
    const uint y_col = (tgid % n_tiles) * 16u, y_row = (tgid / n_tiles) * 32u;
    mk_q4_g64_prefill_32x16_bk64_fp32_core(
        wb, sb, bb,
        arena + p.x + ulong(p.row0) * p.xs, p.xs,
        arena + p.y + ulong(p.row0) * p.ys, p.ys,
        p.w, p.s, p.b, p.rows, p.n, p.m, y_row, y_col, lid, simd, lane, Ws);
}

kernel void mk_q4_g64_prefill_multi_32x16_bk64_fp32_al16(
    device const uchar *w [[buffer(0)]], device float *arena [[buffer(1)]],
    constant MKX &mx [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint lid [[thread_index_in_threadgroup]]) {
    alignas(16) threadgroup float Ws[2u * 16u * 68u];
    const uint m_tiles = (mx.p.rows + 31u) / 32u;
    uint t = tgid, k = 0u;
    for (; k + 1u < mx.count; ++k) {
        const uint nt = ((mx.mat[k].m + 15u) / 16u) * m_tiles;
        if (t < nt) break;
        t -= nt;
    }
    const uint N = mx.mat[k].m, n_tiles = (N + 15u) / 16u;
    const uint y_col = (t % n_tiles) * 16u, y_row = (t / n_tiles) * 32u;
    mk_q4_g64_prefill_32x16_bk64_fp32_core(
        w, w, w,
        arena + mx.p.x + ulong(mx.p.row0) * mx.p.xs, mx.p.xs,
        arena + mx.mat[k].y + ulong(mx.p.row0) * mx.mat[k].ys, mx.mat[k].ys,
        mx.mat[k].w, mx.mat[k].s, mx.mat[k].b, mx.p.rows, mx.p.n, N, y_row, y_col, lid, simd, lane, Ws);
}

kernel void mk_q4_g64_prefill_glu_16x16_bk64_fp32_al16(
    device const uchar *w [[buffer(0)]], device float *arena [[buffer(1)]],
    constant MKX &mx [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint lid [[thread_index_in_threadgroup]]) {
    constexpr uint BM = 16u, BN = 16u, BK = 64u, LDW = 68u, WTILE = BN * LDW;
    alignas(16) threadgroup float Ws[4u * WTILE];
    constant MK &p = mx.p;
    constant MKMat &mg = mx.mat[0];
    constant MKMat &mu = mx.mat[1];
    const uint N = mg.m, M = p.rows, K = p.n;
    const uint n_tiles = (N + BN - 1u) / BN;
    const uint y_col = (tgid % n_tiles) * BN, y_row = (tgid / n_tiles) * BM;
    const uint qid = lane / 4u, sm = (qid & 4u) + (lane / 2u) % 4u, sn = (qid & 2u) * 2u + (lane % 2u) * 2u;

    simdgroup_float8x8 Cg[2], Cu[2];
    MK_UNROLL for (uint j = 0u; j < 2u; ++j) {
        Cg[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        Cu[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    device const float *xa = arena + p.x + ulong(p.row0 + min(y_row + simd * 8u + sm, M - 1u)) * p.xs + sn;

    const uint row_u = lid >> 2u, col_u = (lid & 3u) * 16u, o_safe = min(y_col + row_u, N - 1u);
    const device uint2 *gwp = reinterpret_cast<const device uint2 *>(w + mg.w + ulong(o_safe) * (K / 2u) + col_u / 2u);
    const device uint2 *uwp = reinterpret_cast<const device uint2 *>(w + mu.w + ulong(o_safe) * (K / 2u) + col_u / 2u);
    const ulong sb_o = ulong(o_safe) * (K / 64u) * 2ul;
    const uint lir = lane & 3u, r_base = lane & ~3u;
    const device ushort *sbp = reinterpret_cast<const device ushort *>(
        w + ((lir == 0u) ? mg.s : ((lir == 1u) ? mg.b : ((lir == 2u) ? mu.s : mu.b))) + sb_o);

    uint2 cwg = uint2(0), cwu = uint2(0);
    float scg = 0.0f, big = 0.0f, scu = 0.0f, biu = 0.0f;
    auto fetch = [&](uint k0) {
        cwg = gwp[k0 / 16u];
        cwu = uwp[k0 / 16u];
        const float v = as_type<float>(uint(sbp[k0 / 64u]) << 16u);
        scg = simd_shuffle(v, r_base);
        big = simd_shuffle(v, r_base + 1u);
        scu = simd_shuffle(v, r_base + 2u);
        biu = simd_shuffle(v, r_base + 3u);
    };
    auto store = [&](uint b) {
        const float sgh = scg * 0.0625f, suh = scu * 0.0625f;
        threadgroup float4 *dg = reinterpret_cast<threadgroup float4 *>(Ws + (2u * b) * WTILE + row_u * LDW + col_u);
        threadgroup float4 *du = reinterpret_cast<threadgroup float4 *>(Ws + (2u * b + 1u) * WTILE + row_u * LDW + col_u);
        const uint wgs[2] = {cwg.x, cwg.y};
        const uint wus[2] = {cwu.x, cwu.y};
        MK_UNROLL for (uint wi = 0u; wi < 2u; ++wi) {
            const uint wg = wgs[wi], wu = wus[wi];
            const uint g0 = wg & 0xffu, g1 = (wg >> 8u) & 0xffu, g2 = (wg >> 16u) & 0xffu, g3 = wg >> 24u;
            const uint u0 = wu & 0xffu, u1 = (wu >> 8u) & 0xffu, u2 = (wu >> 16u) & 0xffu, u3 = wu >> 24u;
            dg[2u * wi] = float4(fma(scg, float(g0 & 15u), big), fma(sgh, float(g0 & 0xf0u), big),
                                 fma(scg, float(g1 & 15u), big), fma(sgh, float(g1 & 0xf0u), big));
            dg[2u * wi + 1u] = float4(fma(scg, float(g2 & 15u), big), fma(sgh, float(g2 & 0xf0u), big),
                                      fma(scg, float(g3 & 15u), big), fma(sgh, float(g3 & 0xf0u), big));
            du[2u * wi] = float4(fma(scu, float(u0 & 15u), biu), fma(suh, float(u0 & 0xf0u), biu),
                                 fma(scu, float(u1 & 15u), biu), fma(suh, float(u1 & 0xf0u), biu));
            du[2u * wi + 1u] = float4(fma(scu, float(u2 & 15u), biu), fma(suh, float(u2 & 0xf0u), biu),
                                      fma(scu, float(u3 & 15u), biu), fma(suh, float(u3 & 0xf0u), biu));
        }
    };

    fetch(0u);
    store(0u);
    if (BK < K) fetch(BK);
    uint buf = 0u;
    for (uint k0 = 0u; k0 < K; k0 += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const float *wg = Ws + (2u * buf) * WTILE;
        threadgroup const float *wu = wg + WTILE;
        MK_UNROLL for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_float8x8 A, Bg[2], Bu[2];
            const float2 av = *reinterpret_cast<const device float2 *>(xa + k0 + kk);
            A.thread_elements()[0] = av.x;
            A.thread_elements()[1] = av.y;
            MK_UNROLL for (uint j = 0u; j < 2u; ++j) {
                threadgroup const float *fg = wg + (8u * j + sn) * LDW + kk + sm;
                Bg[j].thread_elements()[0] = fg[0];
                Bg[j].thread_elements()[1] = fg[LDW];
                threadgroup const float *fu = wu + (8u * j + sn) * LDW + kk + sm;
                Bu[j].thread_elements()[0] = fu[0];
                Bu[j].thread_elements()[1] = fu[LDW];
            }
            MK_UNROLL for (uint j = 0u; j < 2u; ++j) {
                simdgroup_multiply_accumulate(Cg[j], A, Bg[j], Cg[j]);
                simdgroup_multiply_accumulate(Cu[j], A, Bu[j], Cu[j]);
            }
        }
        if (k0 + BK < K) {
            store(1u - buf);
            if (k0 + 2u * BK < K) fetch(k0 + 2u * BK);
        }
        buf = 1u - buf;
    }

    const uint t = y_row + simd * 8u + sm;
    if (t < M) {
        device float *yr = arena + p.y + ulong(p.row0 + t) * p.ys;
        MK_UNROLL for (uint j = 0u; j < 2u; ++j) {
            const uint col = y_col + 8u * j + sn;
            if (col < N) {
                const float a0 = mk_act(Cg[j].thread_elements()[0], mx.act_a);
                const float b0 = mk_act(Cu[j].thread_elements()[0], mx.act_b);
                yr[col] = (mx.kind == 0u) ? (a0 + b0) : (a0 * b0);
            }
            if (col + 1u < N) {
                const float a1 = mk_act(Cg[j].thread_elements()[1], mx.act_a);
                const float b1 = mk_act(Cu[j].thread_elements()[1], mx.act_b);
                yr[col + 1u] = (mx.kind == 0u) ? (a1 + b1) : (a1 * b1);
            }
        }
    }
}

kernel void mk_bf16_prefill_64x16_bk32_fp32_al16(
    device const uchar *wb [[buffer(0)]], device float *arena [[buffer(1)]],
    constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint lid [[thread_index_in_threadgroup]]) {
    constexpr uint BM = 64u, BN = 16u, BK = 32u, LDW = 36u, WTILE = BN * LDW;
    alignas(16) threadgroup float Ws[2u * WTILE];
    const uint n_tiles = (p.m + BN - 1u) / BN;
    const uint y_col = (tgid % n_tiles) * BN, y_row = (tgid / n_tiles) * BM;
    const uint qid = lane / 4u, sm = (qid & 4u) + (lane / 2u) % 4u, sn = (qid & 2u) * 2u + (lane % 2u) * 2u;

    simdgroup_float8x8 C[4][2];
    MK_UNROLL for (uint i = 0u; i < 4u; ++i)
        MK_UNROLL for (uint j = 0u; j < 2u; ++j)
            C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    device const float *xa[4];
    MK_UNROLL for (uint i = 0u; i < 4u; ++i)
        xa[i] = arena + p.x + ulong(p.row0 + min(y_row + 8u * simd + 16u * i + sm, p.rows - 1u)) * p.xs + sn;

    const uint row_u = lid >> 2u, col_u = (lid & 3u) * 8u;
    const uint o_safe = min(y_col + row_u, p.m - 1u);
    const device uint4 *wp = reinterpret_cast<const device uint4 *>(wb + p.w + (ulong(o_safe) * p.n + col_u) * 2ul);
    uint4 cw = uint4(0);
    auto fetch = [&](uint k0) { cw = wp[k0 / 8u]; };
    auto store = [&](uint b) {
        threadgroup float4 *dst = reinterpret_cast<threadgroup float4 *>(Ws + b * WTILE + row_u * LDW + col_u);
        dst[0] = float4(as_type<float>((cw.x & 0xffffu) << 16u), as_type<float>(cw.x & 0xffff0000u),
                        as_type<float>((cw.y & 0xffffu) << 16u), as_type<float>(cw.y & 0xffff0000u));
        dst[1] = float4(as_type<float>((cw.z & 0xffffu) << 16u), as_type<float>(cw.z & 0xffff0000u),
                        as_type<float>((cw.w & 0xffffu) << 16u), as_type<float>(cw.w & 0xffff0000u));
    };

    fetch(0u);
    store(0u);
    if (BK < p.n) fetch(BK);
    uint buf = 0u;
    for (uint k0 = 0u; k0 < p.n; k0 += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const float *wt = Ws + buf * WTILE;
        MK_UNROLL for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_float8x8 A[4], B[2];
            MK_UNROLL for (uint i = 0u; i < 4u; ++i) {
                const float2 v = *reinterpret_cast<const device float2 *>(xa[i] + k0 + kk);
                A[i].thread_elements()[0] = v.x;
                A[i].thread_elements()[1] = v.y;
            }
            MK_UNROLL for (uint j = 0u; j < 2u; ++j) {
                threadgroup const float *pt = wt + (8u * j + sn) * LDW + kk + sm;
                B[j].thread_elements()[0] = pt[0];
                B[j].thread_elements()[1] = pt[LDW];
            }
            MK_UNROLL for (uint i = 0u; i < 4u; ++i)
                MK_UNROLL for (uint j = 0u; j < 2u; ++j)
                    simdgroup_multiply_accumulate(C[i][j], A[i], B[j], C[i][j]);
        }
        if (k0 + BK < p.n) {
            store(1u - buf);
            if (k0 + 2u * BK < p.n) fetch(k0 + 2u * BK);
        }
        buf = 1u - buf;
    }

    MK_UNROLL for (uint i = 0u; i < 4u; ++i) {
        const uint t = y_row + 8u * simd + 16u * i + sm;
        if (t >= p.rows) continue;
        device float *yr = arena + p.y + ulong(p.row0 + t) * p.ys;
        MK_UNROLL for (uint j = 0u; j < 2u; ++j) {
            const uint o = y_col + 8u * j + sn;
            if (o < p.m) yr[o] = C[i][j].thread_elements()[0];
            if (o + 1u < p.m) yr[o + 1u] = C[i][j].thread_elements()[1];
        }
    }
}

kernel void mk_bf16_prefill_16x16_bk32_fp32_al16(
    device const uchar *wb [[buffer(0)]], device float *arena [[buffer(1)]],
    constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint BM = 16u, BN = 16u, BK = 32u, LDW = 36u, WTILE = BN * LDW;
    alignas(16) threadgroup float Ws[2u * WTILE];
    const uint n_tiles = (p.m + BN - 1u) / BN;
    const uint y_col = (tgid % n_tiles) * BN, y_row = (tgid / n_tiles) * BM;
    const uint qid = lane / 4u, sm = (qid & 4u) + (lane / 2u) % 4u, sn = (qid & 2u) * 2u + (lane % 2u) * 2u;

    simdgroup_float8x8 C[2][2];
    MK_UNROLL for (uint i = 0u; i < 2u; ++i)
        MK_UNROLL for (uint j = 0u; j < 2u; ++j)
            C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    device const float *xa[2];
    MK_UNROLL for (uint i = 0u; i < 2u; ++i)
        xa[i] = arena + p.x + ulong(p.row0 + min(y_row + 8u * i + sm, p.rows - 1u)) * p.xs + sn;

    const uint row_u = lane >> 1u, col_u = (lane & 1u) * 16u;
    const uint o_safe = min(y_col + row_u, p.m - 1u);
    const device uint4 *wp = reinterpret_cast<const device uint4 *>(wb + p.w + (ulong(o_safe) * p.n + col_u) * 2ul);
    uint4 cw0 = uint4(0), cw1 = uint4(0);
    auto fetch = [&](uint k0) {
        cw0 = wp[k0 / 8u];
        cw1 = wp[k0 / 8u + 1u];
    };
    auto store = [&](uint b) {
        threadgroup float4 *dst = reinterpret_cast<threadgroup float4 *>(Ws + b * WTILE + row_u * LDW + col_u);
        dst[0] = float4(as_type<float>((cw0.x & 0xffffu) << 16u), as_type<float>(cw0.x & 0xffff0000u),
                        as_type<float>((cw0.y & 0xffffu) << 16u), as_type<float>(cw0.y & 0xffff0000u));
        dst[1] = float4(as_type<float>((cw0.z & 0xffffu) << 16u), as_type<float>(cw0.z & 0xffff0000u),
                        as_type<float>((cw0.w & 0xffffu) << 16u), as_type<float>(cw0.w & 0xffff0000u));
        dst[2] = float4(as_type<float>((cw1.x & 0xffffu) << 16u), as_type<float>(cw1.x & 0xffff0000u),
                        as_type<float>((cw1.y & 0xffffu) << 16u), as_type<float>(cw1.y & 0xffff0000u));
        dst[3] = float4(as_type<float>((cw1.z & 0xffffu) << 16u), as_type<float>(cw1.z & 0xffff0000u),
                        as_type<float>((cw1.w & 0xffffu) << 16u), as_type<float>(cw1.w & 0xffff0000u));
    };

    fetch(0u);
    store(0u);
    if (BK < p.n) fetch(BK);
    uint buf = 0u;
    for (uint k0 = 0u; k0 < p.n; k0 += BK) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const float *wt = Ws + buf * WTILE;
        MK_UNROLL for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_float8x8 A[2], B[2];
            MK_UNROLL for (uint i = 0u; i < 2u; ++i) {
                const float2 v = *reinterpret_cast<const device float2 *>(xa[i] + k0 + kk);
                A[i].thread_elements()[0] = v.x;
                A[i].thread_elements()[1] = v.y;
            }
            MK_UNROLL for (uint j = 0u; j < 2u; ++j) {
                threadgroup const float *pt = wt + (8u * j + sn) * LDW + kk + sm;
                B[j].thread_elements()[0] = pt[0];
                B[j].thread_elements()[1] = pt[LDW];
            }
            MK_UNROLL for (uint i = 0u; i < 2u; ++i)
                MK_UNROLL for (uint j = 0u; j < 2u; ++j)
                    simdgroup_multiply_accumulate(C[i][j], A[i], B[j], C[i][j]);
        }
        if (k0 + BK < p.n) {
            store(1u - buf);
            if (k0 + 2u * BK < p.n) fetch(k0 + 2u * BK);
        }
        buf = 1u - buf;
    }

    MK_UNROLL for (uint i = 0u; i < 2u; ++i) {
        const uint t = y_row + 8u * i + sm;
        if (t >= p.rows) continue;
        device float *yr = arena + p.y + ulong(p.row0 + t) * p.ys;
        MK_UNROLL for (uint j = 0u; j < 2u; ++j) {
            const uint o = y_col + 8u * j + sn;
            if (o < p.m) yr[o] = C[i][j].thread_elements()[0];
            if (o + 1u < p.m) yr[o + 1u] = C[i][j].thread_elements()[1];
        }
    }
}

kernel void mk_mlx_moe_gate_up_q4_prefill_sorted64_fp32(
    device const uchar *g_buf [[buffer(0)]], device const uchar *u_buf [[buffer(1)]],
    device const float *x_sorted [[buffer(2)]], device const uint *group_buf [[buffer(3)]],
    device float *arena [[buffer(4)]], constant MKX &mx [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constant MK &p = mx.p;
    constant MKMat &mg = mx.mat[0];
    constant MKMat &mu = mx.mat[1];
    const uint m = mg.m;
    const uint n_tiles = (m + 15u) / 16u;
    const uint tile_id = tgid / n_tiles;
    const uint y_col = (tgid % n_tiles) * 16u;
    if (tile_id >= group_buf[0] || y_col >= m) return;

    const uint max_tiles = p.pad_k;
    const uint eid = group_buf[1u + tile_id];
    const uint t_start = group_buf[1u + max_tiles + tile_id];
    const uint t_cnt = group_buf[1u + 2u * max_tiles + tile_id];
    if (t_cnt == 0u) return;

    const bool active_sm = (simd == 0u) || (t_cnt > 16u * simd);
    const bool need_i1 = (t_cnt > 16u * simd + 8u);
    const uint qid = lane / 4u, sm = (qid & 4u) + (lane / 2u) % 4u, sn = (qid & 2u) * 2u + (lane % 2u) * 2u;

    device const float *xa[2];
    MK_UNROLL for (uint i = 0u; i < 2u; ++i)
        xa[i] = x_sorted + ulong(t_start + min(16u * simd + 8u * i + sm, t_cnt - 1u)) * p.n + sn;

    const uint row_u = lid >> 3u, col_u = (lid & 7u) * 8u;
    const uint o_safe = min(y_col + row_u, m - 1u);
    const ulong ew = ulong(m) * (p.n / 2u), esb = ulong(m) * (p.n / 64u) * 2ul;
    const device uint *gwp = reinterpret_cast<const device uint *>(g_buf + mg.w + ulong(eid) * ew + ulong(o_safe) * (p.n / 2u) + col_u / 2u);
    const device uint *uwp = reinterpret_cast<const device uint *>(u_buf + mu.w + ulong(eid) * ew + ulong(o_safe) * (p.n / 2u) + col_u / 2u);
    const ulong sb_o = ulong(eid) * esb + ulong(o_safe) * (p.n / 64u) * 2ul;
    const uint lir = lane & 7u, r_base = lane & ~7u;
    device const uchar *sb_buf = (lir < 2u) ? g_buf : u_buf;
    const device ushort *sbp = reinterpret_cast<const device ushort *>(
        sb_buf + ((lir == 0u) ? mg.s : ((lir == 1u) ? mg.b : ((lir == 2u) ? mu.s : mu.b))) + sb_o);

    constexpr uint BK = 64u, LDW = 68u, WTILE = 16u * LDW;
    alignas(16) threadgroup float Ws[4u * WTILE];

    simdgroup_float8x8 Cg[2][2], Cu[2][2];
    MK_UNROLL for (uint i = 0u; i < 2u; ++i)
        MK_UNROLL for (uint j = 0u; j < 2u; ++j) {
            Cg[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            Cu[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

    uint cwg = 0u, cwu = 0u;
    float scg = 0.0f, big = 0.0f, scu = 0.0f, biu = 0.0f;
    auto fetch = [&](uint k0) {
        cwg = gwp[k0 / 8u];
        cwu = uwp[k0 / 8u];
        const float v = (lir < 4u) ? as_type<float>(uint(sbp[k0 / 64u]) << 16u) : 0.0f;
        scg = simd_shuffle(v, r_base);
        big = simd_shuffle(v, r_base + 1u);
        scu = simd_shuffle(v, r_base + 2u);
        biu = simd_shuffle(v, r_base + 3u);
    };
    auto store = [&](uint b) {
        const float sgh = scg * 0.0625f, suh = scu * 0.0625f;
        threadgroup float4 *dg = reinterpret_cast<threadgroup float4 *>(Ws + (2u * b) * WTILE + row_u * LDW + col_u);
        threadgroup float4 *du = reinterpret_cast<threadgroup float4 *>(Ws + (2u * b + 1u) * WTILE + row_u * LDW + col_u);
        const uint bg0 = cwg & 0xffu, bg1 = (cwg >> 8u) & 0xffu, bg2 = (cwg >> 16u) & 0xffu, bg3 = cwg >> 24u;
        const uint bu0 = cwu & 0xffu, bu1 = (cwu >> 8u) & 0xffu, bu2 = (cwu >> 16u) & 0xffu, bu3 = cwu >> 24u;
        dg[0] = float4(fma(scg, float(bg0 & 15u), big), fma(sgh, float(bg0 & 0xf0u), big),
                       fma(scg, float(bg1 & 15u), big), fma(sgh, float(bg1 & 0xf0u), big));
        dg[1] = float4(fma(scg, float(bg2 & 15u), big), fma(sgh, float(bg2 & 0xf0u), big),
                       fma(scg, float(bg3 & 15u), big), fma(sgh, float(bg3 & 0xf0u), big));
        du[0] = float4(fma(scu, float(bu0 & 15u), biu), fma(suh, float(bu0 & 0xf0u), biu),
                       fma(scu, float(bu1 & 15u), biu), fma(suh, float(bu1 & 0xf0u), biu));
        du[1] = float4(fma(scu, float(bu2 & 15u), biu), fma(suh, float(bu2 & 0xf0u), biu),
                       fma(scu, float(bu3 & 15u), biu), fma(suh, float(bu3 & 0xf0u), biu));
    };

    fetch(0u);
    store(0u);
    if (BK < p.n) fetch(BK);
    uint buf = 0u;
    for (uint k0 = 0u; k0 < p.n; k0 += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const float *wg = Ws + (2u * buf) * WTILE;
        threadgroup const float *wu = wg + WTILE;
        if (active_sm) {
            if (need_i1) {
                MK_UNROLL for (uint kk = 0u; kk < BK; kk += 8u) {
                    simdgroup_float8x8 A0, A1, Bg0, Bg1, Bu0, Bu1;
                    { const float2 av = *reinterpret_cast<const device float2 *>(xa[0] + k0 + kk); A0.thread_elements()[0] = av.x; A0.thread_elements()[1] = av.y; }
                    { const float2 av = *reinterpret_cast<const device float2 *>(xa[1] + k0 + kk); A1.thread_elements()[0] = av.x; A1.thread_elements()[1] = av.y; }
                    threadgroup const float *fg0 = wg + sn * LDW + kk + sm, *fg1 = wg + (8u + sn) * LDW + kk + sm;
                    Bg0.thread_elements()[0] = fg0[0]; Bg0.thread_elements()[1] = fg0[LDW];
                    Bg1.thread_elements()[0] = fg1[0]; Bg1.thread_elements()[1] = fg1[LDW];
                    simdgroup_multiply_accumulate(Cg[0][0], A0, Bg0, Cg[0][0]);
                    simdgroup_multiply_accumulate(Cg[0][1], A0, Bg1, Cg[0][1]);
                    simdgroup_multiply_accumulate(Cg[1][0], A1, Bg0, Cg[1][0]);
                    simdgroup_multiply_accumulate(Cg[1][1], A1, Bg1, Cg[1][1]);
                    threadgroup const float *fu0 = wu + sn * LDW + kk + sm, *fu1 = wu + (8u + sn) * LDW + kk + sm;
                    Bu0.thread_elements()[0] = fu0[0]; Bu0.thread_elements()[1] = fu0[LDW];
                    Bu1.thread_elements()[0] = fu1[0]; Bu1.thread_elements()[1] = fu1[LDW];
                    simdgroup_multiply_accumulate(Cu[0][0], A0, Bu0, Cu[0][0]);
                    simdgroup_multiply_accumulate(Cu[0][1], A0, Bu1, Cu[0][1]);
                    simdgroup_multiply_accumulate(Cu[1][0], A1, Bu0, Cu[1][0]);
                    simdgroup_multiply_accumulate(Cu[1][1], A1, Bu1, Cu[1][1]);
                }
            } else {
                MK_UNROLL for (uint kk = 0u; kk < BK; kk += 8u) {
                    simdgroup_float8x8 A0, Bg0, Bg1, Bu0, Bu1;
                    { const float2 av = *reinterpret_cast<const device float2 *>(xa[0] + k0 + kk); A0.thread_elements()[0] = av.x; A0.thread_elements()[1] = av.y; }
                    threadgroup const float *fg0 = wg + sn * LDW + kk + sm, *fg1 = wg + (8u + sn) * LDW + kk + sm;
                    Bg0.thread_elements()[0] = fg0[0]; Bg0.thread_elements()[1] = fg0[LDW];
                    Bg1.thread_elements()[0] = fg1[0]; Bg1.thread_elements()[1] = fg1[LDW];
                    simdgroup_multiply_accumulate(Cg[0][0], A0, Bg0, Cg[0][0]);
                    simdgroup_multiply_accumulate(Cg[0][1], A0, Bg1, Cg[0][1]);
                    threadgroup const float *fu0 = wu + sn * LDW + kk + sm, *fu1 = wu + (8u + sn) * LDW + kk + sm;
                    Bu0.thread_elements()[0] = fu0[0]; Bu0.thread_elements()[1] = fu0[LDW];
                    Bu1.thread_elements()[0] = fu1[0]; Bu1.thread_elements()[1] = fu1[LDW];
                    simdgroup_multiply_accumulate(Cu[0][0], A0, Bu0, Cu[0][0]);
                    simdgroup_multiply_accumulate(Cu[0][1], A0, Bu1, Cu[0][1]);
                }
            }
        }
        if (k0 + BK < p.n) {
            store(1u - buf);
            if (k0 + 2u * BK < p.n) fetch(k0 + 2u * BK);
        }
        buf = 1u - buf;
    }

    if (active_sm) {
        MK_UNROLL for (uint i = 0u; i < 2u; ++i) {
            if (i == 1u && !need_i1) break;
            const uint rl = 16u * simd + 8u * i + sm;
            if (rl < t_cnt) {
                device float *out = arena + p.y + ulong(p.row0) * p.ys + ulong(t_start + rl) * m;
                MK_UNROLL for (uint j = 0u; j < 2u; ++j) {
                    const uint o = y_col + 8u * j + sn;
                    const float gx = Cg[i][j].thread_elements()[0], gy = Cg[i][j].thread_elements()[1];
                    const float ux = Cu[i][j].thread_elements()[0], uy = Cu[i][j].thread_elements()[1];
                    if (o < m) out[o] = (gx * mk_sigmoid(gx)) * ux;
                    if (o + 1u < m) out[o + 1u] = (gy * mk_sigmoid(gy)) * uy;
                }
            }
        }
    }
}

kernel void mk_mlx_moe_down_q4_prefill_sorted64_fp32(
    device const uchar *dw [[buffer(0)]], device const uchar *ds [[buffer(1)]],
    device const uchar *db [[buffer(2)]], device const float *arena [[buffer(3)]],
    device const uint *group_buf [[buffer(4)]], device float *moe_down_tmp [[buffer(5)]],
    constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint n_tiles = (p.m + 15u) / 16u;
    const uint tile_id = tgid / n_tiles;
    const uint y_col = (tgid % n_tiles) * 16u;
    if (tile_id >= group_buf[0] || y_col >= p.m) return;

    const uint max_tiles = p.pad_k;
    const uint eid = group_buf[1u + tile_id];
    const uint t_start = group_buf[1u + max_tiles + tile_id];
    const uint t_cnt = group_buf[1u + 2u * max_tiles + tile_id];
    if (t_cnt == 0u) return;

    const uint sm_id = simd;
    const bool active_sm = (sm_id == 0u) || (t_cnt > 32u);
    const uint qid = lane / 4u, sm = (qid & 4u) + (lane / 2u) % 4u, sn = (qid & 2u) * 2u + (lane % 2u) * 2u;

    device const float *xa[4];
    MK_UNROLL for (uint i = 0u; i < 4u; ++i)
        xa[i] = arena + p.x + ulong(p.row0) * p.xs + ulong(t_start + min(32u * sm_id + 8u * i + sm, t_cnt - 1u)) * p.n + sn;

    const uint row_u = lid >> 2u, col_u = (lid & 3u) * 16u;
    const uint o_safe = min(y_col + row_u, p.m - 1u);
    const ulong ew = ulong(p.m) * (p.n / 2u), esb = ulong(p.m) * (p.n / 64u) * 2ul;
    const device uint2 *dwp = reinterpret_cast<const device uint2 *>(dw + p.w + ulong(eid) * ew + ulong(o_safe) * (p.n / 2u) + col_u / 2u);
    const ulong sb_o = ulong(eid) * esb + ulong(o_safe) * (p.n / 64u) * 2ul;
    const uint lir = lane & 3u, r_base = lane & ~3u;
    const device ushort *sbp = reinterpret_cast<const device ushort *>(((lir == 0u) ? ds : db) + ((lir == 0u) ? p.s : p.b) + sb_o);

    constexpr uint BK = 64u, LDW = 68u, WTILE = 16u * LDW;
    alignas(16) threadgroup float Ws[2u * WTILE];

    simdgroup_float8x8 C[4][2];
    MK_UNROLL for (uint i = 0u; i < 4u; ++i)
        MK_UNROLL for (uint j = 0u; j < 2u; ++j)
            C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint2 cw = uint2(0);
    float sc = 0.0f, bi = 0.0f;
    auto fetch = [&](uint k0) {
        cw = dwp[k0 / 16u];
        const float v = (lir < 2u) ? as_type<float>(uint(sbp[k0 / 64u]) << 16u) : 0.0f;
        sc = simd_shuffle(v, r_base);
        bi = simd_shuffle(v, r_base + 1u);
    };
    auto store = [&](uint b) {
        const float sh = sc * 0.0625f;
        threadgroup float4 *d = reinterpret_cast<threadgroup float4 *>(Ws + b * WTILE + row_u * LDW + col_u);
        const uint ws[2] = {cw.x, cw.y};
        MK_UNROLL for (uint wi = 0u; wi < 2u; ++wi) {
            const uint w = ws[wi];
            const uint b0 = w & 0xffu, b1 = (w >> 8u) & 0xffu, b2 = (w >> 16u) & 0xffu, b3 = w >> 24u;
            d[2u * wi] = float4(fma(sc, float(b0 & 15u), bi), fma(sh, float(b0 & 0xf0u), bi),
                                fma(sc, float(b1 & 15u), bi), fma(sh, float(b1 & 0xf0u), bi));
            d[2u * wi + 1u] = float4(fma(sc, float(b2 & 15u), bi), fma(sh, float(b2 & 0xf0u), bi),
                                     fma(sc, float(b3 & 15u), bi), fma(sh, float(b3 & 0xf0u), bi));
        }
    };

    fetch(0u);
    store(0u);
    if (BK < p.n) fetch(BK);
    uint buf = 0u;
    for (uint k0 = 0u; k0 < p.n; k0 += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const float *wt = Ws + buf * WTILE;
        if (active_sm) {
            MK_UNROLL for (uint kk = 0u; kk < BK; kk += 8u) {
                simdgroup_float8x8 A[4], B[2];
                MK_UNROLL for (uint i = 0u; i < 4u; ++i) {
                    const float2 av = *reinterpret_cast<const device float2 *>(xa[i] + k0 + kk);
                    A[i].thread_elements()[0] = av.x;
                    A[i].thread_elements()[1] = av.y;
                }
                MK_UNROLL for (uint j = 0u; j < 2u; ++j) {
                    threadgroup const float *fp = wt + (8u * j + sn) * LDW + kk + sm;
                    B[j].thread_elements()[0] = fp[0];
                    B[j].thread_elements()[1] = fp[LDW];
                }
                MK_UNROLL for (uint i = 0u; i < 4u; ++i)
                    MK_UNROLL for (uint j = 0u; j < 2u; ++j)
                        simdgroup_multiply_accumulate(C[i][j], A[i], B[j], C[i][j]);
            }
        }
        if (k0 + BK < p.n) {
            store(1u - buf);
            if (k0 + 2u * BK < p.n) fetch(k0 + 2u * BK);
        }
        buf = 1u - buf;
    }

    const bool even_m = ((p.m & 1u) == 0u);
    if (active_sm) {
        MK_UNROLL for (uint i = 0u; i < 4u; ++i) {
            const uint rl = 32u * sm_id + 8u * i + sm;
            if (rl >= t_cnt) continue;
            const uint pair = group_buf[1u + 3u * max_tiles + t_start + rl];
            const uint r_i = pair >> 8u, slot_i = pair & 0xffu;
            const uint row_sm = p.row0 + r_i;
            const float rw = arena[p.z + ulong(row_sm) * p.zs + p.heads + slot_i];
            device float *dst = moe_down_tmp + (ulong(r_i) * p.heads + slot_i) * p.m;
            MK_UNROLL for (uint j = 0u; j < 2u; ++j) {
                const uint o = y_col + 8u * j + sn;
                const float2 val = float2(C[i][j].thread_elements()[0] * rw, C[i][j].thread_elements()[1] * rw);
                if (even_m && (o + 1u < p.m)) {
                    *reinterpret_cast<device float2 *>(dst + o) = val;
                } else {
                    if (o < p.m) dst[o] = val.x;
                    if (o + 1u < p.m) dst[o + 1u] = val.y;
                }
            }
        }
    }
}

// ---- Wave 21 FP16 Long-Prefill MMA Kernels ----

inline void mk_q4_g64_prefill_64x32_bk64_f16f32_core(
    device const uchar *wb, device const uchar *sb, device const uchar *bb,
    device const float *X, uint xs, device float *Y, uint ys,
    ulong wo, ulong so, ulong bo, uint M, uint K, uint N,
    uint y_row, uint y_col, uint lid, uint simd, uint lane,
    threadgroup half *Ws) {
    constexpr uint BN = 32u, BK = 64u, LDW = 68u, WTILE = BN * LDW;
    const uint qid = lane / 4u, sm = (qid & 4u) + (lane / 2u) % 4u, sn = (qid & 2u) * 2u + (lane % 2u) * 2u;
    simdgroup_float8x8 C[4][4];
    MK_UNROLL for (uint i = 0u; i < 4u; ++i)
        MK_UNROLL for (uint j = 0u; j < 4u; ++j)
            C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    device const float *xa[4];
    MK_UNROLL for (uint i = 0u; i < 4u; ++i)
        xa[i] = X + ulong(min(y_row + simd * 32u + 8u * i + sm, M - 1u)) * xs + sn;

    const uint r0 = lid >> 1u, c_off = (lid & 1u) * 32u, half_u = lane & 1u, r_base = lane & ~1u;
    const uint o0 = min(y_col + r0, N - 1u);
    const device uint4 *wp0 = reinterpret_cast<const device uint4 *>(wb + wo + ulong(o0) * (K / 2u) + c_off / 2u);
    const device ushort *sb0 = reinterpret_cast<const device ushort *>(((half_u == 0u) ? sb : bb) + ((half_u == 0u) ? so : bo) + ulong(o0) * (K / 64u) * 2ul);
    uint4 cw = uint4(0);
    float sc = 0.0f, bi = 0.0f;
    auto fetch = [&](uint k0) {
        cw = wp0[k0 / 32u];
        const float v = as_type<float>(uint(sb0[k0 / 64u]) << 16u);
        sc = simd_shuffle(v, r_base);
        bi = simd_shuffle(v, r_base + 1u);
    };
    auto store = [&](threadgroup half *wt) {
        const float sh = sc * 0.0625f;
        threadgroup half4 *d = reinterpret_cast<threadgroup half4 *>(wt + r0 * LDW + c_off);
        const uint ws[4] = {cw.x, cw.y, cw.z, cw.w};
        MK_UNROLL for (uint wi = 0u; wi < 4u; ++wi) {
            const uint w = ws[wi];
            const uint b0 = w & 0xffu, b1 = (w >> 8u) & 0xffu, b2 = (w >> 16u) & 0xffu, b3 = w >> 24u;
            d[2u * wi] = half4(
                half(fma(sc, float(b0 & 15u), bi)), half(fma(sh, float(b0 & 0xf0u), bi)),
                half(fma(sc, float(b1 & 15u), bi)), half(fma(sh, float(b1 & 0xf0u), bi)));
            d[2u * wi + 1u] = half4(
                half(fma(sc, float(b2 & 15u), bi)), half(fma(sh, float(b2 & 0xf0u), bi)),
                half(fma(sc, float(b3 & 15u), bi)), half(fma(sh, float(b3 & 0xf0u), bi)));
        }
    };

    fetch(0u);
    store(Ws);
    if (BK < K) fetch(BK);
    uint buf = 0u;
    for (uint k0 = 0u; k0 < K; k0 += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const half *wt = Ws + buf * WTILE;
        MK_UNROLL for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_half8x8 A[4], B[4];
            MK_UNROLL for (uint i = 0u; i < 4u; ++i) {
                const float2 v = *reinterpret_cast<const device float2 *>(xa[i] + k0 + kk);
                A[i].thread_elements()[0] = half(v.x);
                A[i].thread_elements()[1] = half(v.y);
            }
            MK_UNROLL for (uint j = 0u; j < 4u; ++j) {
                threadgroup const half *pt = wt + (8u * j + sn) * LDW + kk + sm;
                B[j].thread_elements()[0] = pt[0];
                B[j].thread_elements()[1] = pt[LDW];
            }
            MK_UNROLL for (uint i = 0u; i < 4u; ++i)
                MK_UNROLL for (uint j = 0u; j < 4u; ++j)
                    simdgroup_multiply_accumulate(C[i][j], A[i], B[j], C[i][j]);
        }
        if (k0 + BK < K) {
            store(Ws + (1u - buf) * WTILE);
            if (k0 + 2u * BK < K) fetch(k0 + 2u * BK);
        }
        buf = 1u - buf;
    }

    MK_UNROLL for (uint i = 0u; i < 4u; ++i) {
        const uint t = y_row + simd * 32u + 8u * i + sm;
        if (t >= M) continue;
        device float *yr = Y + ulong(t) * ys;
        MK_UNROLL for (uint j = 0u; j < 4u; ++j) {
            const uint col = y_col + 8u * j + sn;
            if (col < N) yr[col] = C[i][j].thread_elements()[0];
            if (col + 1u < N) yr[col + 1u] = C[i][j].thread_elements()[1];
        }
    }
}

kernel void mk_q4_g64_prefill_64x32_bk64_f16f32_al16(
    device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
    device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
    constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint lid [[thread_index_in_threadgroup]]) {
    alignas(16) threadgroup half Ws[2u * 32u * 68u];
    const uint n_tiles = (p.m + 31u) / 32u;
    const uint y_col = (tgid % n_tiles) * 32u, y_row = (tgid / n_tiles) * 64u;
    mk_q4_g64_prefill_64x32_bk64_f16f32_core(
        wb, sb, bb,
        arena + p.x + ulong(p.row0) * p.xs, p.xs,
        arena + p.y + ulong(p.row0) * p.ys, p.ys,
        p.w, p.s, p.b, p.rows, p.n, p.m, y_row, y_col, lid, simd, lane, Ws);
}

kernel void mk_q4_g64_prefill_multi_64x32_bk64_f16f32_al16(
    device const uchar *w [[buffer(0)]], device float *arena [[buffer(1)]],
    constant MKX &mx [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint lid [[thread_index_in_threadgroup]]) {
    alignas(16) threadgroup half Ws[2u * 32u * 68u];
    const uint m_tiles = (mx.p.rows + 63u) / 64u;
    uint t = tgid, k = 0u;
    for (; k + 1u < mx.count; ++k) {
        const uint nt = ((mx.mat[k].m + 31u) / 32u) * m_tiles;
        if (t < nt) break;
        t -= nt;
    }
    const uint N = mx.mat[k].m, n_tiles = (N + 31u) / 32u;
    const uint y_col = (t % n_tiles) * 32u, y_row = (t / n_tiles) * 64u;
    mk_q4_g64_prefill_64x32_bk64_f16f32_core(
        w, w, w,
        arena + mx.p.x + ulong(mx.p.row0) * mx.p.xs, mx.p.xs,
        arena + mx.mat[k].y + ulong(mx.p.row0) * mx.mat[k].ys, mx.mat[k].ys,
        mx.mat[k].w, mx.mat[k].s, mx.mat[k].b, mx.p.rows, mx.p.n, N, y_row, y_col, lid, simd, lane, Ws);
}

kernel void mk_q4_g64_prefill_64x32_bk64_4s_f16f32_al16(
    device const uchar *wb [[buffer(0)]], device const uchar *sb [[buffer(1)]],
    device const uchar *bb [[buffer(2)]], device float *arena [[buffer(3)]],
    constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint lid [[thread_index_in_threadgroup]]) {
    constexpr uint BM = 64u, BN = 32u, BK = 64u, LDW = 68u, WTILE = BN * LDW;
    alignas(16) threadgroup half Ws[2u * WTILE];
    const uint n_tiles = (p.m + BN - 1u) / BN;
    const uint y_col = (tgid % n_tiles) * BN, y_row = (tgid / n_tiles) * BM;
    const uint sm_id = simd >> 1u, sn_id = simd & 1u;
    const uint qid = lane / 4u, sm = (qid & 4u) + (lane / 2u) % 4u, sn = (qid & 2u) * 2u + (lane % 2u) * 2u;

    simdgroup_float8x8 C[4][2];
    MK_UNROLL for (uint i = 0u; i < 4u; ++i)
        MK_UNROLL for (uint j = 0u; j < 2u; ++j)
            C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    device const float *xa[4];
    MK_UNROLL for (uint i = 0u; i < 4u; ++i)
        xa[i] = arena + p.x + ulong(p.row0 + min(y_row + sm_id * 32u + 8u * i + sm, p.rows - 1u)) * p.xs + sn;

    const uint r0 = lid >> 2u, c_off = (lid & 3u) * 16u, lir = lane & 3u, r_base = lane & ~3u;
    const uint o0 = min(y_col + r0, p.m - 1u);
    const device uint2 *wp0 = reinterpret_cast<const device uint2 *>(wb + p.w + ulong(o0) * (p.n / 2u) + c_off / 2u);
    const device ushort *sb0 = reinterpret_cast<const device ushort *>(((lir == 0u) ? sb : bb) + ((lir == 0u) ? p.s : p.b) + ulong(o0) * (p.n / 64u) * 2ul);
    uint2 cw = uint2(0);
    float sc = 0.0f, bi = 0.0f;
    auto fetch = [&](uint k0) {
        cw = wp0[k0 / 16u];
        const float v = (lir < 2u) ? as_type<float>(uint(sb0[k0 / 64u]) << 16u) : 0.0f;
        sc = simd_shuffle(v, r_base);
        bi = simd_shuffle(v, r_base + 1u);
    };
    auto store = [&](threadgroup half *wt) {
        const float sh = sc * 0.0625f;
        threadgroup half4 *d = reinterpret_cast<threadgroup half4 *>(wt + r0 * LDW + c_off);
        const uint ws[2] = {cw.x, cw.y};
        MK_UNROLL for (uint wi = 0u; wi < 2u; ++wi) {
            const uint w = ws[wi];
            const uint b0 = w & 0xffu, b1 = (w >> 8u) & 0xffu, b2 = (w >> 16u) & 0xffu, b3 = w >> 24u;
            d[2u * wi] = half4(
                half(fma(sc, float(b0 & 15u), bi)), half(fma(sh, float(b0 & 0xf0u), bi)),
                half(fma(sc, float(b1 & 15u), bi)), half(fma(sh, float(b1 & 0xf0u), bi)));
            d[2u * wi + 1u] = half4(
                half(fma(sc, float(b2 & 15u), bi)), half(fma(sh, float(b2 & 0xf0u), bi)),
                half(fma(sc, float(b3 & 15u), bi)), half(fma(sh, float(b3 & 0xf0u), bi)));
        }
    };

    fetch(0u);
    store(Ws);
    if (BK < p.n) fetch(BK);
    uint buf = 0u;
    for (uint k0 = 0u; k0 < p.n; k0 += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const half *wt = Ws + buf * WTILE;
        MK_UNROLL for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_half8x8 A[4], B[2];
            MK_UNROLL for (uint i = 0u; i < 4u; ++i) {
                const float2 v = *reinterpret_cast<const device float2 *>(xa[i] + k0 + kk);
                A[i].thread_elements()[0] = half(v.x);
                A[i].thread_elements()[1] = half(v.y);
            }
            MK_UNROLL for (uint j = 0u; j < 2u; ++j) {
                threadgroup const half *pt = wt + (sn_id * 16u + 8u * j + sn) * LDW + kk + sm;
                B[j].thread_elements()[0] = pt[0];
                B[j].thread_elements()[1] = pt[LDW];
            }
            MK_UNROLL for (uint i = 0u; i < 4u; ++i)
                MK_UNROLL for (uint j = 0u; j < 2u; ++j)
                    simdgroup_multiply_accumulate(C[i][j], A[i], B[j], C[i][j]);
        }
        if (k0 + BK < p.n) {
            store(Ws + (1u - buf) * WTILE);
            if (k0 + 2u * BK < p.n) fetch(k0 + 2u * BK);
        }
        buf = 1u - buf;
    }

    MK_UNROLL for (uint i = 0u; i < 4u; ++i) {
        const uint t = y_row + sm_id * 32u + 8u * i + sm;
        if (t >= p.rows) continue;
        device float *yr = arena + p.y + ulong(p.row0 + t) * p.ys;
        MK_UNROLL for (uint j = 0u; j < 2u; ++j) {
            const uint o = y_col + sn_id * 16u + 8u * j + sn;
            if (o < p.m) yr[o] = C[i][j].thread_elements()[0];
            if (o + 1u < p.m) yr[o + 1u] = C[i][j].thread_elements()[1];
        }
    }
}

kernel void mk_q4_g64_prefill_glu_64x16_bk64_f16f32_al16(
    device const uchar *w [[buffer(0)]], device float *arena [[buffer(1)]],
    constant MKX &mx [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint lid [[thread_index_in_threadgroup]]) {
    constexpr uint BM = 64u, BN = 16u, BK = 64u, LDW = 68u, WTILE = BN * LDW;
    alignas(16) threadgroup half Ws[4u * WTILE];
    constant MK &p = mx.p;
    constant MKMat &mg = mx.mat[0];
    constant MKMat &mu = mx.mat[1];
    const uint N = mg.m, M = p.rows, K = p.n;
    const uint n_tiles = (N + BN - 1u) / BN;
    const uint y_col = (tgid % n_tiles) * BN, y_row = (tgid / n_tiles) * BM;
    const uint qid = lane / 4u, sm = (qid & 4u) + (lane / 2u) % 4u, sn = (qid & 2u) * 2u + (lane % 2u) * 2u;

    simdgroup_float8x8 Cg[2][2], Cu[2][2];
    MK_UNROLL for (uint i = 0u; i < 2u; ++i)
        MK_UNROLL for (uint j = 0u; j < 2u; ++j) {
            Cg[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            Cu[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

    device const float *xa[2];
    MK_UNROLL for (uint i = 0u; i < 2u; ++i)
        xa[i] = arena + p.x + ulong(p.row0 + min(y_row + simd * 16u + 8u * i + sm, M - 1u)) * p.xs + sn;

    const uint row_u = lid >> 3u, col_u = (lid & 7u) * 8u, o_safe = min(y_col + row_u, N - 1u);
    const device uint *gwp = reinterpret_cast<const device uint *>(w + mg.w + ulong(o_safe) * (K / 2u) + col_u / 2u);
    const device uint *uwp = reinterpret_cast<const device uint *>(w + mu.w + ulong(o_safe) * (K / 2u) + col_u / 2u);
    const ulong sb_o = ulong(o_safe) * (K / 64u) * 2ul;
    const uint lir = lane & 7u, r_base = lane & ~7u;
    const device ushort *sbp = reinterpret_cast<const device ushort *>(
        w + ((lir == 0u) ? mg.s : ((lir == 1u) ? mg.b : ((lir == 2u) ? mu.s : mu.b))) + sb_o);

    uint cwg = 0u, cwu = 0u;
    float scg = 0.0f, big = 0.0f, scu = 0.0f, biu = 0.0f;
    auto fetch = [&](uint k0) {
        cwg = gwp[k0 / 8u];
        cwu = uwp[k0 / 8u];
        const float v = (lir < 4u) ? as_type<float>(uint(sbp[k0 / 64u]) << 16u) : 0.0f;
        scg = simd_shuffle(v, r_base);
        big = simd_shuffle(v, r_base + 1u);
        scu = simd_shuffle(v, r_base + 2u);
        biu = simd_shuffle(v, r_base + 3u);
    };
    auto store = [&](uint b) {
        const float sgh = scg * 0.0625f, suh = scu * 0.0625f;
        threadgroup half4 *dg = reinterpret_cast<threadgroup half4 *>(Ws + (2u * b) * WTILE + row_u * LDW + col_u);
        threadgroup half4 *du = reinterpret_cast<threadgroup half4 *>(Ws + (2u * b + 1u) * WTILE + row_u * LDW + col_u);
        const uint bg0 = cwg & 0xffu, bg1 = (cwg >> 8u) & 0xffu, bg2 = (cwg >> 16u) & 0xffu, bg3 = cwg >> 24u;
        const uint bu0 = cwu & 0xffu, bu1 = (cwu >> 8u) & 0xffu, bu2 = (cwu >> 16u) & 0xffu, bu3 = cwu >> 24u;
        dg[0] = half4(half(fma(scg, float(bg0 & 15u), big)), half(fma(sgh, float(bg0 & 0xf0u), big)),
                      half(fma(scg, float(bg1 & 15u), big)), half(fma(sgh, float(bg1 & 0xf0u), big)));
        dg[1] = half4(half(fma(scg, float(bg2 & 15u), big)), half(fma(sgh, float(bg2 & 0xf0u), big)),
                      half(fma(scg, float(bg3 & 15u), big)), half(fma(sgh, float(bg3 & 0xf0u), big)));
        du[0] = half4(half(fma(scu, float(bu0 & 15u), biu)), half(fma(suh, float(bu0 & 0xf0u), biu)),
                      half(fma(scu, float(bu1 & 15u), biu)), half(fma(suh, float(bu1 & 0xf0u), biu)));
        du[1] = half4(half(fma(scu, float(bu2 & 15u), biu)), half(fma(suh, float(bu2 & 0xf0u), biu)),
                      half(fma(scu, float(bu3 & 15u), biu)), half(fma(suh, float(bu3 & 0xf0u), biu)));
    };

    fetch(0u);
    store(0u);
    if (BK < K) fetch(BK);
    uint buf = 0u;
    for (uint k0 = 0u; k0 < K; k0 += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const half *wg = Ws + (2u * buf) * WTILE;
        threadgroup const half *wu = wg + WTILE;
        MK_UNROLL for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_half8x8 A0, A1, Bg0, Bg1, Bu0, Bu1;
            { const float2 av = *reinterpret_cast<const device float2 *>(xa[0] + k0 + kk); A0.thread_elements()[0] = half(av.x); A0.thread_elements()[1] = half(av.y); }
            { const float2 av = *reinterpret_cast<const device float2 *>(xa[1] + k0 + kk); A1.thread_elements()[0] = half(av.x); A1.thread_elements()[1] = half(av.y); }
            threadgroup const half *fg0 = wg + sn * LDW + kk + sm, *fg1 = wg + (8u + sn) * LDW + kk + sm;
            Bg0.thread_elements()[0] = fg0[0]; Bg0.thread_elements()[1] = fg0[LDW];
            Bg1.thread_elements()[0] = fg1[0]; Bg1.thread_elements()[1] = fg1[LDW];
            simdgroup_multiply_accumulate(Cg[0][0], A0, Bg0, Cg[0][0]);
            simdgroup_multiply_accumulate(Cg[0][1], A0, Bg1, Cg[0][1]);
            simdgroup_multiply_accumulate(Cg[1][0], A1, Bg0, Cg[1][0]);
            simdgroup_multiply_accumulate(Cg[1][1], A1, Bg1, Cg[1][1]);
            threadgroup const half *fu0 = wu + sn * LDW + kk + sm, *fu1 = wu + (8u + sn) * LDW + kk + sm;
            Bu0.thread_elements()[0] = fu0[0]; Bu0.thread_elements()[1] = fu0[LDW];
            Bu1.thread_elements()[0] = fu1[0]; Bu1.thread_elements()[1] = fu1[LDW];
            simdgroup_multiply_accumulate(Cu[0][0], A0, Bu0, Cu[0][0]);
            simdgroup_multiply_accumulate(Cu[0][1], A0, Bu1, Cu[0][1]);
            simdgroup_multiply_accumulate(Cu[1][0], A1, Bu0, Cu[1][0]);
            simdgroup_multiply_accumulate(Cu[1][1], A1, Bu1, Cu[1][1]);
        }
        if (k0 + BK < K) {
            store(1u - buf);
            if (k0 + 2u * BK < K) fetch(k0 + 2u * BK);
        }
        buf = 1u - buf;
    }

    MK_UNROLL for (uint i = 0u; i < 2u; ++i) {
        const uint t = y_row + simd * 16u + 8u * i + sm;
        if (t >= M) continue;
        device float *yr = arena + p.y + ulong(p.row0 + t) * p.ys;
        MK_UNROLL for (uint j = 0u; j < 2u; ++j) {
            const uint col = y_col + 8u * j + sn;
            if (col < N) {
                const float a0 = mk_act(Cg[i][j].thread_elements()[0], mx.act_a);
                const float b0 = mk_act(Cu[i][j].thread_elements()[0], mx.act_b);
                yr[col] = (mx.kind == 0u) ? (a0 + b0) : (a0 * b0);
            }
            if (col + 1u < N) {
                const float a1 = mk_act(Cg[i][j].thread_elements()[1], mx.act_a);
                const float b1 = mk_act(Cu[i][j].thread_elements()[1], mx.act_b);
                yr[col + 1u] = (mx.kind == 0u) ? (a1 + b1) : (a1 * b1);
            }
        }
    }
}

kernel void mk_mlx_moe_gate_up_q4_prefill_sorted64_f16f32(
    device const uchar *g_buf [[buffer(0)]], device const uchar *u_buf [[buffer(1)]],
    device const float *x_sorted [[buffer(2)]], device const uint *group_buf [[buffer(3)]],
    device float *arena [[buffer(4)]], constant MKX &mx [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constant MK &p = mx.p;
    constant MKMat &mg = mx.mat[0];
    constant MKMat &mu = mx.mat[1];
    const uint m = mg.m;
    const uint n_tiles = (m + 15u) / 16u;
    const uint tile_id = tgid / n_tiles;
    const uint y_col = (tgid % n_tiles) * 16u;
    if (tile_id >= group_buf[0] || y_col >= m) return;

    const uint max_tiles = p.pad_k;
    const uint eid = group_buf[1u + tile_id];
    const uint t_start = group_buf[1u + max_tiles + tile_id];
    const uint t_cnt = group_buf[1u + 2u * max_tiles + tile_id];
    if (t_cnt == 0u) return;

    const bool active_sm = (simd == 0u) || (t_cnt > 16u * simd);
    const bool need_i1 = (t_cnt > 16u * simd + 8u);
    const uint qid = lane / 4u, sm = (qid & 4u) + (lane / 2u) % 4u, sn = (qid & 2u) * 2u + (lane % 2u) * 2u;

    device const float *xa[2];
    MK_UNROLL for (uint i = 0u; i < 2u; ++i)
        xa[i] = x_sorted + ulong(t_start + min(16u * simd + 8u * i + sm, t_cnt - 1u)) * p.n + sn;

    const uint row_u = lid >> 3u, col_u = (lid & 7u) * 8u;
    const uint o_safe = min(y_col + row_u, m - 1u);
    const ulong ew = ulong(m) * (p.n / 2u), esb = ulong(m) * (p.n / 64u) * 2ul;
    const device uint *gwp = reinterpret_cast<const device uint *>(g_buf + mg.w + ulong(eid) * ew + ulong(o_safe) * (p.n / 2u) + col_u / 2u);
    const device uint *uwp = reinterpret_cast<const device uint *>(u_buf + mu.w + ulong(eid) * ew + ulong(o_safe) * (p.n / 2u) + col_u / 2u);
    const ulong sb_o = ulong(eid) * esb + ulong(o_safe) * (p.n / 64u) * 2ul;
    const uint lir = lane & 7u, r_base = lane & ~7u;
    device const uchar *sb_buf = (lir < 2u) ? g_buf : u_buf;
    const device ushort *sbp = reinterpret_cast<const device ushort *>(
        sb_buf + ((lir == 0u) ? mg.s : ((lir == 1u) ? mg.b : ((lir == 2u) ? mu.s : mu.b))) + sb_o);

    constexpr uint BK = 64u, LDW = 68u, WTILE = 16u * LDW;
    alignas(16) threadgroup half Ws[4u * WTILE];

    simdgroup_float8x8 Cg[2][2], Cu[2][2];
    MK_UNROLL for (uint i = 0u; i < 2u; ++i)
        MK_UNROLL for (uint j = 0u; j < 2u; ++j) {
            Cg[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            Cu[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

    uint cwg = 0u, cwu = 0u;
    float scg = 0.0f, big = 0.0f, scu = 0.0f, biu = 0.0f;
    auto fetch = [&](uint k0) {
        cwg = gwp[k0 / 8u];
        cwu = uwp[k0 / 8u];
        const float v = (lir < 4u) ? as_type<float>(uint(sbp[k0 / 64u]) << 16u) : 0.0f;
        scg = simd_shuffle(v, r_base);
        big = simd_shuffle(v, r_base + 1u);
        scu = simd_shuffle(v, r_base + 2u);
        biu = simd_shuffle(v, r_base + 3u);
    };
    auto store = [&](uint b) {
        const float sgh = scg * 0.0625f, suh = scu * 0.0625f;
        threadgroup half4 *dg = reinterpret_cast<threadgroup half4 *>(Ws + (2u * b) * WTILE + row_u * LDW + col_u);
        threadgroup half4 *du = reinterpret_cast<threadgroup half4 *>(Ws + (2u * b + 1u) * WTILE + row_u * LDW + col_u);
        const uint bg0 = cwg & 0xffu, bg1 = (cwg >> 8u) & 0xffu, bg2 = (cwg >> 16u) & 0xffu, bg3 = cwg >> 24u;
        const uint bu0 = cwu & 0xffu, bu1 = (cwu >> 8u) & 0xffu, bu2 = (cwu >> 16u) & 0xffu, bu3 = cwu >> 24u;
        dg[0] = half4(half(fma(scg, float(bg0 & 15u), big)), half(fma(sgh, float(bg0 & 0xf0u), big)),
                      half(fma(scg, float(bg1 & 15u), big)), half(fma(sgh, float(bg1 & 0xf0u), big)));
        dg[1] = half4(half(fma(scg, float(bg2 & 15u), big)), half(fma(sgh, float(bg2 & 0xf0u), big)),
                      half(fma(scg, float(bg3 & 15u), big)), half(fma(sgh, float(bg3 & 0xf0u), big)));
        du[0] = half4(half(fma(scu, float(bu0 & 15u), biu)), half(fma(suh, float(bu0 & 0xf0u), biu)),
                      half(fma(scu, float(bu1 & 15u), biu)), half(fma(suh, float(bu1 & 0xf0u), biu)));
        du[1] = half4(half(fma(scu, float(bu2 & 15u), biu)), half(fma(suh, float(bu2 & 0xf0u), biu)),
                      half(fma(scu, float(bu3 & 15u), biu)), half(fma(suh, float(bu3 & 0xf0u), biu)));
    };

    fetch(0u);
    store(0u);
    if (BK < p.n) fetch(BK);
    uint buf = 0u;
    for (uint k0 = 0u; k0 < p.n; k0 += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const half *wg = Ws + (2u * buf) * WTILE;
        threadgroup const half *wu = wg + WTILE;
        if (active_sm) {
            if (need_i1) {
                MK_UNROLL for (uint kk = 0u; kk < BK; kk += 8u) {
                    simdgroup_half8x8 A0, A1, Bg0, Bg1, Bu0, Bu1;
                    { const float2 av = *reinterpret_cast<const device float2 *>(xa[0] + k0 + kk); A0.thread_elements()[0] = half(av.x); A0.thread_elements()[1] = half(av.y); }
                    { const float2 av = *reinterpret_cast<const device float2 *>(xa[1] + k0 + kk); A1.thread_elements()[0] = half(av.x); A1.thread_elements()[1] = half(av.y); }
                    threadgroup const half *fg0 = wg + sn * LDW + kk + sm, *fg1 = wg + (8u + sn) * LDW + kk + sm;
                    Bg0.thread_elements()[0] = fg0[0]; Bg0.thread_elements()[1] = fg0[LDW];
                    Bg1.thread_elements()[0] = fg1[0]; Bg1.thread_elements()[1] = fg1[LDW];
                    simdgroup_multiply_accumulate(Cg[0][0], A0, Bg0, Cg[0][0]);
                    simdgroup_multiply_accumulate(Cg[0][1], A0, Bg1, Cg[0][1]);
                    simdgroup_multiply_accumulate(Cg[1][0], A1, Bg0, Cg[1][0]);
                    simdgroup_multiply_accumulate(Cg[1][1], A1, Bg1, Cg[1][1]);
                    threadgroup const half *fu0 = wu + sn * LDW + kk + sm, *fu1 = wu + (8u + sn) * LDW + kk + sm;
                    Bu0.thread_elements()[0] = fu0[0]; Bu0.thread_elements()[1] = fu0[LDW];
                    Bu1.thread_elements()[0] = fu1[0]; Bu1.thread_elements()[1] = fu1[LDW];
                    simdgroup_multiply_accumulate(Cu[0][0], A0, Bu0, Cu[0][0]);
                    simdgroup_multiply_accumulate(Cu[0][1], A0, Bu1, Cu[0][1]);
                    simdgroup_multiply_accumulate(Cu[1][0], A1, Bu0, Cu[1][0]);
                    simdgroup_multiply_accumulate(Cu[1][1], A1, Bu1, Cu[1][1]);
                }
            } else {
                MK_UNROLL for (uint kk = 0u; kk < BK; kk += 8u) {
                    simdgroup_half8x8 A0, Bg0, Bg1, Bu0, Bu1;
                    { const float2 av = *reinterpret_cast<const device float2 *>(xa[0] + k0 + kk); A0.thread_elements()[0] = half(av.x); A0.thread_elements()[1] = half(av.y); }
                    threadgroup const half *fg0 = wg + sn * LDW + kk + sm, *fg1 = wg + (8u + sn) * LDW + kk + sm;
                    Bg0.thread_elements()[0] = fg0[0]; Bg0.thread_elements()[1] = fg0[LDW];
                    Bg1.thread_elements()[0] = fg1[0]; Bg1.thread_elements()[1] = fg1[LDW];
                    simdgroup_multiply_accumulate(Cg[0][0], A0, Bg0, Cg[0][0]);
                    simdgroup_multiply_accumulate(Cg[0][1], A0, Bg1, Cg[0][1]);
                    threadgroup const half *fu0 = wu + sn * LDW + kk + sm, *fu1 = wu + (8u + sn) * LDW + kk + sm;
                    Bu0.thread_elements()[0] = fu0[0]; Bu0.thread_elements()[1] = fu0[LDW];
                    Bu1.thread_elements()[0] = fu1[0]; Bu1.thread_elements()[1] = fu1[LDW];
                    simdgroup_multiply_accumulate(Cu[0][0], A0, Bu0, Cu[0][0]);
                    simdgroup_multiply_accumulate(Cu[0][1], A0, Bu1, Cu[0][1]);
                }
            }
        }
        if (k0 + BK < p.n) {
            store(1u - buf);
            if (k0 + 2u * BK < p.n) fetch(k0 + 2u * BK);
        }
        buf = 1u - buf;
    }

    if (active_sm) {
        MK_UNROLL for (uint i = 0u; i < 2u; ++i) {
            if (i == 1u && !need_i1) break;
            const uint rl = 16u * simd + 8u * i + sm;
            if (rl < t_cnt) {
                device float *out = arena + p.y + ulong(p.row0) * p.ys + ulong(t_start + rl) * m;
                MK_UNROLL for (uint j = 0u; j < 2u; ++j) {
                    const uint o = y_col + 8u * j + sn;
                    const float gx = Cg[i][j].thread_elements()[0], gy = Cg[i][j].thread_elements()[1];
                    const float ux = Cu[i][j].thread_elements()[0], uy = Cu[i][j].thread_elements()[1];
                    if (o < m) out[o] = (gx * mk_sigmoid(gx)) * ux;
                    if (o + 1u < m) out[o + 1u] = (gy * mk_sigmoid(gy)) * uy;
                }
            }
        }
    }
}

kernel void mk_mlx_moe_down_q4_prefill_sorted64_f16f32(
    device const uchar *dw [[buffer(0)]], device const uchar *ds [[buffer(1)]],
    device const uchar *db [[buffer(2)]], device const float *arena [[buffer(3)]],
    device const uint *group_buf [[buffer(4)]], device float *moe_down_tmp [[buffer(5)]],
    constant MK &p [[buffer(8)]], uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint n_tiles = (p.m + 31u) / 32u;
    const uint tile_id = tgid / n_tiles;
    const uint y_col = (tgid % n_tiles) * 32u;
    if (tile_id >= group_buf[0] || y_col >= p.m) return;

    const uint max_tiles = p.pad_k;
    const uint eid = group_buf[1u + tile_id];
    const uint t_start = group_buf[1u + max_tiles + tile_id];
    const uint t_cnt = group_buf[1u + 2u * max_tiles + tile_id];
    if (t_cnt == 0u) return;

    const uint sm_id = simd;
    const bool active_sm = (sm_id == 0u) || (t_cnt > 32u);
    const uint qid = lane / 4u, sm = (qid & 4u) + (lane / 2u) % 4u, sn = (qid & 2u) * 2u + (lane % 2u) * 2u;

    device const float *xa[4];
    MK_UNROLL for (uint i = 0u; i < 4u; ++i)
        xa[i] = arena + p.x + ulong(p.row0) * p.xs + ulong(t_start + min(32u * sm_id + 8u * i + sm, t_cnt - 1u)) * p.n + sn;

    const uint row_u = lid >> 1u, col_u = (lid & 1u) * 32u;
    const uint o_safe = min(y_col + row_u, p.m - 1u);
    const ulong ew = ulong(p.m) * (p.n / 2u), esb = ulong(p.m) * (p.n / 64u) * 2ul;
    const device uint4 *dwp = reinterpret_cast<const device uint4 *>(dw + p.w + ulong(eid) * ew + ulong(o_safe) * (p.n / 2u) + col_u / 2u);
    const ulong sb_o = ulong(eid) * esb + ulong(o_safe) * (p.n / 64u) * 2ul;
    const uint half_u = lane & 1u, r_base = lane & ~1u;
    const device ushort *sbp = reinterpret_cast<const device ushort *>(((half_u == 0u) ? ds : db) + ((half_u == 0u) ? p.s : p.b) + sb_o);

    constexpr uint BK = 64u, LDW = 68u, WTILE = 32u * LDW;
    alignas(16) threadgroup half Ws[2u * WTILE];

    simdgroup_float8x8 C[4][4];
    MK_UNROLL for (uint i = 0u; i < 4u; ++i)
        MK_UNROLL for (uint j = 0u; j < 4u; ++j)
            C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint4 cw = uint4(0);
    float sc = 0.0f, bi = 0.0f;
    auto fetch = [&](uint k0) {
        cw = dwp[k0 / 32u];
        const float v = as_type<float>(uint(sbp[k0 / 64u]) << 16u);
        sc = simd_shuffle(v, r_base);
        bi = simd_shuffle(v, r_base + 1u);
    };
    auto store = [&](uint b) {
        const float sh = sc * 0.0625f;
        threadgroup half4 *d = reinterpret_cast<threadgroup half4 *>(Ws + b * WTILE + row_u * LDW + col_u);
        const uint ws[4] = {cw.x, cw.y, cw.z, cw.w};
        MK_UNROLL for (uint wi = 0u; wi < 4u; ++wi) {
            const uint w = ws[wi];
            const uint b0 = w & 0xffu, b1 = (w >> 8u) & 0xffu, b2 = (w >> 16u) & 0xffu, b3 = w >> 24u;
            d[2u * wi] = half4(
                half(fma(sc, float(b0 & 15u), bi)), half(fma(sh, float(b0 & 0xf0u), bi)),
                half(fma(sc, float(b1 & 15u), bi)), half(fma(sh, float(b1 & 0xf0u), bi)));
            d[2u * wi + 1u] = half4(
                half(fma(sc, float(b2 & 15u), bi)), half(fma(sh, float(b2 & 0xf0u), bi)),
                half(fma(sc, float(b3 & 15u), bi)), half(fma(sh, float(b3 & 0xf0u), bi)));
        }
    };

    fetch(0u);
    store(0u);
    if (BK < p.n) fetch(BK);
    uint buf = 0u;
    for (uint k0 = 0u; k0 < p.n; k0 += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const half *wt = Ws + buf * WTILE;
        if (active_sm) {
            MK_UNROLL for (uint kk = 0u; kk < BK; kk += 8u) {
                simdgroup_half8x8 A[4], B[4];
                MK_UNROLL for (uint i = 0u; i < 4u; ++i) {
                    const float2 av = *reinterpret_cast<const device float2 *>(xa[i] + k0 + kk);
                    A[i].thread_elements()[0] = half(av.x);
                    A[i].thread_elements()[1] = half(av.y);
                }
                MK_UNROLL for (uint j = 0u; j < 4u; ++j) {
                    threadgroup const half *fp = wt + (8u * j + sn) * LDW + kk + sm;
                    B[j].thread_elements()[0] = fp[0];
                    B[j].thread_elements()[1] = fp[LDW];
                }
                MK_UNROLL for (uint i = 0u; i < 4u; ++i)
                    MK_UNROLL for (uint j = 0u; j < 4u; ++j)
                        simdgroup_multiply_accumulate(C[i][j], A[i], B[j], C[i][j]);
            }
        }
        if (k0 + BK < p.n) {
            store(1u - buf);
            if (k0 + 2u * BK < p.n) fetch(k0 + 2u * BK);
        }
        buf = 1u - buf;
    }

    const bool even_m = ((p.m & 1u) == 0u);
    if (active_sm) {
        MK_UNROLL for (uint i = 0u; i < 4u; ++i) {
            const uint rl = 32u * sm_id + 8u * i + sm;
            if (rl >= t_cnt) continue;
            const uint pair = group_buf[1u + 3u * max_tiles + t_start + rl];
            const uint r_i = pair >> 8u, slot_i = pair & 0xffu;
            const uint row_sm = p.row0 + r_i;
            const float rw = arena[p.z + ulong(row_sm) * p.zs + p.heads + slot_i];
            device float *dst = moe_down_tmp + (ulong(r_i) * p.heads + slot_i) * p.m;
            MK_UNROLL for (uint j = 0u; j < 4u; ++j) {
                const uint o = y_col + 8u * j + sn;
                const float2 val = float2(C[i][j].thread_elements()[0] * rw, C[i][j].thread_elements()[1] * rw);
                if (even_m && (o + 1u < p.m)) {
                    *reinterpret_cast<device float2 *>(dst + o) = val;
                } else {
                    if (o < p.m) dst[o] = val.x;
                    if (o + 1u < p.m) dst[o + 1u] = val.y;
                }
            }
        }
    }
}
