//! EXL3 trellis codebook, Hadamard rotation, scalar reference, and GPU LayerBank binding.
//!
//! Apache-2.0 attribution: the EXL3 `mcg` / `inst3` / `mul1` LCG codebooks,
//! circular 16-bit trellis bitstream windowing, 16x16 MMA fragment placement, and
//! 128-point Sylvester Walsh-Hadamard transform follow `turboderp-org/exllamav3`
//! and `grantoverton/TensorFold-pr` (`zig/src/core/exl3_format.zig`, Apache-2.0).
const std = @import("std");
const weights = @import("weights");
const metal = weights.metal;
const st = weights.st;

pub const Codebook = enum(u16) {
    inst3 = 0,
    mcg = 1,
    mul1 = 2,
};

pub const inst3_mul: u32 = 89226354;
pub const inst3_add: u32 = 64248484;
pub const mcg_mul: u32 = 0xCBAC1FED;
pub const mul1_mul: u32 = 0x83DCD12D;
pub const mask: u32 = 0x8FFF8FFF;
pub const flip: u32 = 0x3B603B60;
pub const mul1_scale_bits: u16 = 0x1EEE;
pub const mul1_bias_bits: u16 = 0xC931;
pub const hadamard_dim: u32 = 128;
pub const hadamard_norm: f32 = 0.08838834764831845; // 1.0 / sqrt(128.0)

pub const Placement = struct { row: u8, col: u8 };

pub fn tileWords(bits: u16) usize {
    return @as(usize, bits) * 16;
}

fn fp16FromBits(bits_pattern: u16) f64 {
    const h: f16 = @bitCast(bits_pattern);
    return @floatCast(h);
}

/// Exact f16 value for one 16-bit trellis state under `codebook`.
pub fn codebookValue(codebook: Codebook, state: u16) f16 {
    const s: u64 = state;
    const x: u32 = switch (codebook) {
        .mul1 => @truncate(s * mul1_mul),
        .mcg => @truncate(s * mcg_mul),
        .inst3 => @truncate(s * inst3_mul +% inst3_add),
    };
    if (codebook == .mul1) {
        const h: f64 = @floatFromInt(1024 + (x & 255) + ((x >> 8) & 255) + ((x >> 16) & 255) + ((x >> 24) & 255));
        return @floatCast(h * fp16FromBits(mul1_scale_bits) + fp16FromBits(mul1_bias_bits));
    }
    const masked = (x & mask) ^ flip;
    const lo: f64 = fp16FromBits(@intCast(masked & 0xFFFF));
    const hi: f64 = fp16FromBits(@intCast(masked >> 16));
    return @floatCast(lo + hi);
}

fn streamBit(words: []const i16, index: u32) u32 {
    const w32_index = index / 32;
    const within: u5 = @intCast(31 - (index % 32));
    const lo: u16 = @bitCast(words[w32_index * 2]);
    const hi: u16 = @bitCast(words[w32_index * 2 + 1]);
    const word: u32 = @as(u32, lo) | (@as(u32, hi) << 16);
    return (word >> within) & 1;
}

/// Extract all 256 16-bit states in stream order `p = 0..255` from one 16x16 trellis tile.
pub fn tileStates(bits: u16, tile: []const i16, states: *[256]u32) void {
    std.debug.assert(tile.len == tileWords(bits));
    const halves: u32 = bits * 2;
    const ring: u32 = 128 * halves;
    for (0..256) |p| {
        const end: u32 = @intCast((p + 1) * bits);
        const start = (end + ring - 16) % ring;
        var s: u32 = 0;
        for (0..16) |b| s = (s << 1) | streamBit(tile, (start + @as(u32, @intCast(b))) % ring);
        states[p] = s;
    }
}

/// Lane-parallel K=2 (`halves=4`, 16 u32 words) bitstream extractor for stream elements `p = 8*lane + 0..7`.
pub fn extractLaneK2(words_u32: *const [16]u32, lane: u32) [8]u16 {
    const bit0: u32 = (16 * lane + 498) & 511;
    const s: u32 = bit0 >> 5;
    const s1: u32 = (s + 1) & 15;
    const off0: u6 = @intCast(bit0 & 31);
    const raw: u64 = (@as(u64, words_u32[s]) << 32) | @as(u64, words_u32[s1]);
    var out: [8]u16 = undefined;
    for (0..8) |e| {
        const sh: u6 = @intCast(48 - off0 - @as(u6, @intCast(2 * e)));
        out[e] = @truncate(raw >> sh);
    }
    return out;
}

/// Lane-parallel K=3 (`halves=6`, 24 u32 words) bitstream extractor for stream elements `p = 8*lane + 0..7`.
pub fn extractLaneK3(words_u32: *const [24]u32, lane: u32) [8]u16 {
    const bit0: u32 = (24 * lane + 755) % 768;
    const s: u32 = bit0 >> 5;
    const s1: u32 = (s + 1) % 24;
    const s2: u32 = (s + 2) % 24;
    const off0: u6 = @intCast(bit0 & 31);
    const hi: u64 = (@as(u64, words_u32[s]) << 32) | @as(u64, words_u32[s1]);
    const lo: u64 = (@as(u64, words_u32[s1]) << 32) | @as(u64, words_u32[s2]);
    var out: [8]u16 = undefined;
    for (0..8) |e| {
        const b: u6 = off0 + @as(u6, @intCast(3 * e));
        if (b <= 48) {
            out[e] = @truncate(hi >> (48 - b));
        } else {
            out[e] = @truncate(lo >> @intCast(@as(u7, 80) - b));
        }
    }
    return out;
}

/// Lane-parallel K=4 (`halves=8`, 32 u32 words) bitstream extractor for stream elements `p = 8*lane + 0..7`.
pub fn extractLaneK4(words_u32: *const [32]u32, lane: u32) [8]u16 {
    const s: u32 = (lane + 31) & 31;
    const s1: u32 = lane & 31;
    const raw: u64 = (@as(u64, words_u32[s]) << 32) | @as(u64, words_u32[s1]);
    var out: [8]u16 = undefined;
    inline for (0..8) |e| {
        out[e] = @truncate(raw >> @intCast(28 - 4 * e));
    }
    return out;
}

/// Universal lane-parallel `1..8` bpw bitstream extractor for stream elements `p = 8*lane + 0..7`.
pub fn extractLaneGeneric(bits: u16, words_u32: []const u32, lane: u32) [8]u16 {
    std.debug.assert(bits >= 1 and bits <= 8);
    const b: u32 = bits;
    const ring: u32 = 256 * b;
    const words: u32 = 8 * b;
    std.debug.assert(words_u32.len >= words);
    var out: [8]u16 = undefined;
    for (0..8) |e| {
        const p: u32 = 8 * lane + @as(u32, @intCast(e));
        const end: u32 = (p + 1) * b;
        const start: u32 = (end + ring - 16) % ring;
        const w: u32 = start >> 5;
        const w1: u32 = if (w + 1 == words) 0 else w + 1;
        const off: u6 = @intCast(start & 31);
        const raw: u64 = (@as(u64, words_u32[w]) << 32) | @as(u64, words_u32[w1]);
        out[e] = @truncate(raw >> (48 - off));
    }
    return out;
}

/// Map stream index `p = 0..255` -> `(row, col)` in a `16x16` `[k, n]` tile.
pub fn tilePlacement(placement: *[256]Placement) void {
    for (0..256) |p| {
        const lane = p / 8;
        const j = p % 8;
        placement[p] = .{
            .row = @intCast(2 * (lane % 4) + (j & 1) + 8 * ((j >> 1) & 1)),
            .col = @intCast(lane / 4 + 8 * (j >> 2)),
        };
    }
}

/// Unpack `W_q [K, N]` (`K = 16*tiles_k`, `N = 16*tiles_n`) in row-major `[k, n]` order.
pub fn unpack(bits: u16, codebook: Codebook, trellis: []const i16, tiles_k: usize, tiles_n: usize, out: []f16) void {
    var placement: [256]Placement = undefined;
    tilePlacement(&placement);
    const n = tiles_n * 16;
    const words = tileWords(bits);
    for (0..tiles_k) |tk| {
        for (0..tiles_n) |tn| {
            const tile = trellis[(tk * tiles_n + tn) * words ..][0..words];
            var states: [256]u32 = undefined;
            tileStates(bits, tile, &states);
            for (0..256) |p| {
                out[(tk * 16 + placement[p].row) * n + tn * 16 + placement[p].col] =
                    codebookValue(codebook, @intCast(states[p]));
            }
        }
    }
}

fn parityOf(v: usize) usize {
    return @popCount(v) & 1;
}

/// 128-point unnormalized Sylvester Walsh-Hadamard transform (7 butterfly stages).
pub fn butterflyH128(tile: *[128]f32) void {
    var v: [32][4]f32 = undefined;
    for (0..32) |lane| {
        for (0..4) |j| v[lane][j] = tile[lane + 32 * j];
    }
    var d: usize = 1;
    while (d < 32) : (d *= 2) {
        var next: [32][4]f32 = undefined;
        for (0..32) |lane| {
            for (0..4) |j| {
                const peer = v[lane ^ d][j];
                next[lane][j] = if ((lane & d) != 0) peer - v[lane][j] else v[lane][j] + peer;
            }
        }
        v = next;
    }
    for (0..32) |lane| {
        const a = v[lane][0];
        const b = v[lane][1];
        const c = v[lane][2];
        const dv = v[lane][3];
        const e = a + b;
        const f = a - b;
        const g = c + dv;
        const h = c - dv;
        tile[lane + 0] = e + g;
        tile[lane + 32] = f + h;
        tile[lane + 64] = e - g;
        tile[lane + 96] = f - h;
    }
}

fn rotateBlockF64(x: []f64, cols: usize, base_r: usize, base_c: usize, axis: usize, inv: f64) void {
    var scratch: [hadamard_dim]f64 = undefined;
    for (0..hadamard_dim) |i| {
        var sum: f64 = 0;
        for (0..hadamard_dim) |j| {
            const h = (if (parityOf(i & j) == 1) @as(f64, -1.0) else @as(f64, 1.0)) * inv;
            const v = if (axis == 0) x[(base_r + j) * cols + base_c] else x[base_r * cols + base_c + j];
            sum += h * v;
        }
        scratch[i] = sum;
    }
    for (0..hadamard_dim) |i| {
        if (axis == 0) x[(base_r + i) * cols + base_c] = scratch[i] else x[base_r * cols + base_c + i] = scratch[i];
    }
}

pub fn rotate128(x: []f64, rows: usize, cols: usize, axis: usize) void {
    const inv = 1.0 / std.math.sqrt(@as(f64, hadamard_dim));
    if (axis == 0) {
        var c: usize = 0;
        while (c < cols) : (c += 1) {
            var b: usize = 0;
            while (b < rows / hadamard_dim) : (b += 1) rotateBlockF64(x, cols, b * hadamard_dim, c, axis, inv);
        }
    } else {
        var r: usize = 0;
        while (r < rows) : (r += 1) {
            var b: usize = 0;
            while (b < cols / hadamard_dim) : (b += 1) rotateBlockF64(x, cols, r, b * hadamard_dim, axis, inv);
        }
    }
}

/// Scalar f64 EXL3 reference decode: `W[K, N] = diag(suh) @ H_K @ W_q @ H_N @ diag(svh)`.
pub fn dequantize(
    bits: u16,
    codebook: Codebook,
    trellis: []const i16,
    tiles_k: usize,
    tiles_n: usize,
    suh: []const f16,
    svh: []const f16,
    out: []f64,
    scratch: []f64,
) void {
    const k = tiles_k * 16;
    const n = tiles_n * 16;
    const wq_f64 = scratch[0 .. k * n];
    const wq_f16: []f16 = @as([*]f16, @ptrCast(@alignCast(scratch[k * n ..].ptr)))[0 .. k * n];
    unpack(bits, codebook, trellis, tiles_k, tiles_n, wq_f16);
    for (wq_f64, wq_f16) |*d, s| d.* = @floatCast(s);
    rotate128(wq_f64, k, n, 0);
    for (wq_f64, 0..) |*v, i| v.* *= @floatCast(suh[i / n]);
    rotate128(wq_f64, k, n, 1);
    for (wq_f64, 0..) |*v, i| v.* *= @floatCast(svh[i % n]);
    @memcpy(out, wq_f64);
}

/// GPU expert descriptor (32 bytes, mirrored by `MKExl3Desc` in `inkling_exl3.metal`).
pub const ExpertDesc = extern struct {
    trellis_off: u64,
    suh_off: u64,
    svh_off: u64,
    tile_k_stride: u32,
    bits_and_cb: u32,
};

comptime {
    if (@sizeOf(ExpertDesc) != 32) @compileError("ExpertDesc must match MKExl3Desc (32 bytes) in inkling_exl3.metal");
}

pub const LayerBank = struct {
    experts: u32,
    hidden: u32,
    intermediate: u32,
    shard_buf: metal.Buffer,
    gate_descs: metal.Buffer,
    up_descs: metal.Buffer,
    down_descs: metal.Buffer,
    gate_suh_shared: bool,
    up_suh_shared: bool,
    down_suh_shared: bool,
    shared_gate_suh_off: u64,
    shared_up_suh_off: u64,
    shared_down_suh_off: u64,
    gate_bits: u16,
    up_bits: u16,
    down_bits: u16,
    codebook: Codebook,

    pub fn deinit(self: *const LayerBank) void {
        self.gate_descs.deinit();
        self.up_descs.deinit();
        self.down_descs.deinit();
    }
};

fn readScalarI32(w: weights.Weight) !i32 {
    if (w.tensor.dtype != .i32 or w.tensor.shape.len != 0 or w.tensor.len != 4) return error.InvalidExl3Codebook;
    const raw = w.buffer.structs(u8)[w.tensor.offset..][0..4];
    return std.mem.readInt(i32, raw, .little);
}

fn findRequired(store: *const weights.Store, name: []const u8) !weights.Weight {
    return (try store.find(name)) orelse error.MissingExl3Tensor;
}

const ProjInfo = struct {
    bits: u16,
    suh_shared: bool,
    shared_suh_off: u64,
    cb: Codebook,
};

fn populateProj(
    store: *const weights.Store,
    shard_handle: *anyopaque,
    layer_prefix: []const u8,
    layer: u32,
    proj: []const u8,
    experts: u32,
    k: u32,
    n: u32,
    dst: []ExpertDesc,
) !ProjInfo {
    if (k == 0 or n == 0 or k % 16 != 0 or n % 16 != 0) return error.InvalidExl3Geometry;
    const tk: usize = k / 16;
    const tn: usize = n / 16;
    var name_buf: [192]u8 = undefined;
    var ref_suh: ?[]const u8 = null;
    var suh_shared = true;
    var shared_suh_off: u64 = 0;
    var layer_bits: u16 = 0;
    var mixed_bits = false;
    var layer_cb: Codebook = .mcg;

    for (0..experts) |e| {
        const trellis_name = try std.fmt.bufPrint(&name_buf, "{s}.{d}.mlp.experts.{d}.{s}.trellis", .{ layer_prefix, layer, e, proj });
        const trellis = try findRequired(store, trellis_name);
        if (trellis.buffer.handle != shard_handle or trellis.tensor.offset % 4 != 0) return error.Exl3BufferMismatch;
        if (trellis.tensor.dtype != .i16 or trellis.tensor.shape.len != 3 or
            trellis.tensor.shape[0] != tk or trellis.tensor.shape[1] != tn)
            return error.InvalidExl3Trellis;
        const last_dim = trellis.tensor.shape[2];
        if (last_dim % 16 != 0) return error.InvalidExl3Trellis;
        const bits: u16 = std.math.cast(u16, last_dim / 16) orelse return error.UnsupportedExl3Bits;
        if (bits == 0 or bits > 8) return error.UnsupportedExl3Bits;

        var n2: [192]u8 = undefined;
        const suh_name = try std.fmt.bufPrint(&n2, "{s}.{d}.mlp.experts.{d}.{s}.suh", .{ layer_prefix, layer, e, proj });
        const suh = try findRequired(store, suh_name);
        if (suh.buffer.handle != shard_handle or suh.tensor.offset % 2 != 0) return error.Exl3BufferMismatch;
        if (suh.tensor.dtype != .f16 or !std.mem.eql(usize, suh.tensor.shape, &.{k})) return error.InvalidExl3Scale;

        var n3: [192]u8 = undefined;
        const svh_name = try std.fmt.bufPrint(&n3, "{s}.{d}.mlp.experts.{d}.{s}.svh", .{ layer_prefix, layer, e, proj });
        const svh = try findRequired(store, svh_name);
        if (svh.buffer.handle != shard_handle or svh.tensor.offset % 2 != 0) return error.Exl3BufferMismatch;
        if (svh.tensor.dtype != .f16 or !std.mem.eql(usize, svh.tensor.shape, &.{n})) return error.InvalidExl3Scale;

        var n4: [192]u8 = undefined;
        const mcg_name = try std.fmt.bufPrint(&n4, "{s}.{d}.mlp.experts.{d}.{s}.mcg", .{ layer_prefix, layer, e, proj });
        const cb: Codebook = blk: {
            if (try store.find(mcg_name)) |mcg_w| {
                if (mcg_w.buffer.handle != shard_handle) return error.Exl3BufferMismatch;
                const mcg_val: u32 = @bitCast(try readScalarI32(mcg_w));
                if (mcg_val != mcg_mul) return error.UnsupportedExl3Codebook;
                break :blk .mcg;
            }
            const inst_name = try std.fmt.bufPrint(&n4, "{s}.{d}.mlp.experts.{d}.{s}.inst3", .{ layer_prefix, layer, e, proj });
            if (try store.find(inst_name)) |inst_w| {
                if (inst_w.buffer.handle != shard_handle) return error.Exl3BufferMismatch;
                break :blk .inst3;
            }
            const mul_name = try std.fmt.bufPrint(&n4, "{s}.{d}.mlp.experts.{d}.{s}.mul1", .{ layer_prefix, layer, e, proj });
            if (try store.find(mul_name)) |mul_w| {
                if (mul_w.buffer.handle != shard_handle) return error.Exl3BufferMismatch;
                break :blk .mul1;
            }
            return error.MissingExl3Tensor;
        };
        if (e == 0) layer_cb = cb else if (cb != layer_cb) return error.UnsupportedExl3Codebook;

        if (e == 0) {
            layer_bits = bits;
        } else if (bits != layer_bits) {
            mixed_bits = true;
        }

        const suh_bytes = suh.buffer.structs(u8)[suh.tensor.offset..][0..suh.tensor.len];
        if (ref_suh) |ref| {
            if (suh_shared and !std.mem.eql(u8, ref, suh_bytes)) suh_shared = false;
        } else {
            ref_suh = suh_bytes;
            shared_suh_off = suh.tensor.offset;
        }

        const tile_k_stride: u32 = @intCast(tn * tileWords(bits) * 2);
        dst[e] = .{
            .trellis_off = trellis.tensor.offset,
            .suh_off = suh.tensor.offset,
            .svh_off = svh.tensor.offset,
            .tile_k_stride = tile_k_stride,
            .bits_and_cb = @as(u32, bits) | (@as(u32, @intFromEnum(cb)) << 16),
        };
    }

    return .{
        .bits = if (mixed_bits) 0 else layer_bits,
        .suh_shared = suh_shared,
        .shared_suh_off = shared_suh_off,
        .cb = layer_cb,
    };
}

/// Bind all EXL3 experts for one layer (`gate_proj`, `up_proj`, `down_proj`) into compact GPU descriptors.
pub fn bindLayer(
    ctx: metal.Context,
    store: *const weights.Store,
    layer: u32,
    experts: u32,
    hidden: u32,
    intermediate: u32,
) !LayerBank {
    return bindLayerWithPrefix(ctx, store, "model.llm.layers", layer, experts, hidden, intermediate);
}

pub fn bindLayerWithPrefix(
    ctx: metal.Context,
    store: *const weights.Store,
    layer_prefix: []const u8,
    layer: u32,
    experts: u32,
    hidden: u32,
    intermediate: u32,
) !LayerBank {
    if (experts == 0 or hidden % 128 != 0 or intermediate % 128 != 0) return error.InvalidExl3Geometry;
    var probe_buf: [192]u8 = undefined;
    var resolved_prefix: []const u8 = layer_prefix;
    const probe_name = try std.fmt.bufPrint(&probe_buf, "{s}.{d}.mlp.experts.0.gate_proj.trellis", .{ layer_prefix, layer });
    const first_w = (try store.find(probe_name)) orelse blk: {
        if (std.mem.eql(u8, layer_prefix, "model.llm.layers")) {
            const alt_name = try std.fmt.bufPrint(&probe_buf, "model.layers.{d}.mlp.experts.0.gate_proj.trellis", .{layer});
            if (try store.find(alt_name)) |w| {
                resolved_prefix = "model.layers";
                break :blk w;
            }
        }
        return error.MissingExl3Tensor;
    };
    const shard_buf = first_w.buffer;

    const desc_words = (@as(usize, experts) * @sizeOf(ExpertDesc)) / 4;
    const gate_buf = try ctx.alloc(desc_words);
    errdefer gate_buf.deinit();
    const up_buf = try ctx.alloc(desc_words);
    errdefer up_buf.deinit();
    const down_buf = try ctx.alloc(desc_words);
    errdefer down_buf.deinit();

    const g_info = try populateProj(store, shard_buf.handle, resolved_prefix, layer, "gate_proj", experts, hidden, intermediate, gate_buf.structs(ExpertDesc)[0..experts]);
    const u_info = try populateProj(store, shard_buf.handle, resolved_prefix, layer, "up_proj", experts, hidden, intermediate, up_buf.structs(ExpertDesc)[0..experts]);
    const d_info = try populateProj(store, shard_buf.handle, resolved_prefix, layer, "down_proj", experts, intermediate, hidden, down_buf.structs(ExpertDesc)[0..experts]);
    if (g_info.cb != u_info.cb or g_info.cb != d_info.cb) return error.UnsupportedExl3Codebook;

    return .{
        .experts = experts,
        .hidden = hidden,
        .intermediate = intermediate,
        .shard_buf = shard_buf,
        .gate_descs = gate_buf,
        .up_descs = up_buf,
        .down_descs = down_buf,
        .gate_suh_shared = g_info.suh_shared,
        .up_suh_shared = u_info.suh_shared,
        .down_suh_shared = d_info.suh_shared,
        .shared_gate_suh_off = g_info.shared_suh_off,
        .shared_up_suh_off = u_info.shared_suh_off,
        .shared_down_suh_off = d_info.shared_suh_off,
        .gate_bits = g_info.bits,
        .up_bits = u_info.bits,
        .down_bits = d_info.bits,
        .codebook = g_info.cb,
    };
}

test "EXL3 lane-parallel K=2 and K=3 extractors match scalar bitstream states on all 256 elements" {
    var prng = std.Random.DefaultPrng.init(0x5EED_E313);
    const rng = prng.random();
    inline for (.{ @as(u16, 2), @as(u16, 3) }) |bits| {
        const n_words = tileWords(bits);
        var tile_i16: [48]i16 = undefined;
        var tile_u32: [24]u32 = undefined;
        for (0..n_words) |i| tile_i16[i] = @bitCast(rng.int(u16));
        for (0..n_words / 2) |i| {
            const lo: u16 = @bitCast(tile_i16[2 * i]);
            const hi: u16 = @bitCast(tile_i16[2 * i + 1]);
            tile_u32[i] = @as(u32, lo) | (@as(u32, hi) << 16);
        }
        var states: [256]u32 = undefined;
        tileStates(bits, tile_i16[0..n_words], &states);
        for (0..32) |lane| {
            const got = if (bits == 2)
                extractLaneK2(@ptrCast(&tile_u32), @intCast(lane))
            else
                extractLaneK3(@ptrCast(&tile_u32), @intCast(lane));
            for (0..8) |e| {
                const p = 8 * lane + e;
                try std.testing.expectEqual(@as(u16, @intCast(states[p])), got[e]);
            }
        }
    }
}

test "EXL3 K=4 fast and 1..8 bpw generic extractors match scalar bitstream states on all 256 elements" {
    var prng = std.Random.DefaultPrng.init(0x5EED_E314);
    const rng = prng.random();
    for (1..9) |bits_usize| {
        const bits: u16 = @intCast(bits_usize);
        const n_words = tileWords(bits);
        var tile_i16: [128]i16 = undefined;
        var tile_u32: [64]u32 = undefined;
        for (0..n_words) |i| tile_i16[i] = @bitCast(rng.int(u16));
        for (0..n_words / 2) |i| {
            const lo: u16 = @bitCast(tile_i16[2 * i]);
            const hi: u16 = @bitCast(tile_i16[2 * i + 1]);
            tile_u32[i] = @as(u32, lo) | (@as(u32, hi) << 16);
        }
        var states: [256]u32 = undefined;
        tileStates(bits, tile_i16[0..n_words], &states);
        for (0..32) |lane| {
            const gen = extractLaneGeneric(bits, tile_u32[0 .. n_words / 2], @intCast(lane));
            const k4_got: ?[8]u16 = if (bits == 4) extractLaneK4(@ptrCast(&tile_u32), @intCast(lane)) else null;
            for (0..8) |e| {
                const p = 8 * lane + e;
                try std.testing.expectEqual(@as(u16, @intCast(states[p])), gen[e]);
                if (k4_got) |k4| {
                    try std.testing.expectEqual(@as(u16, @intCast(states[p])), k4[e]);
                }
            }
        }
    }
}

test "EXL3 mcg codebook matches half2 bit-trick and butterflyH128 matches dense H128" {
    // Check sample of mcg states against half2 arithmetic.
    const samples = [_]u16{ 0, 1, 2, 17, 255, 1024, 32767, 32768, 65534, 65535 };
    for (samples) |s| {
        const ref = codebookValue(.mcg, s);
        const x: u32 = ((@as(u32, s) *% mcg_mul) & mask) ^ flip;
        const h0: f16 = @bitCast(@as(u16, @truncate(x)));
        const h1: f16 = @bitCast(@as(u16, @truncate(x >> 16)));
        const fast: f16 = @floatCast(@as(f32, @floatCast(h0)) + @as(f32, @floatCast(h1)));
        try std.testing.expectEqual(@as(u16, @bitCast(ref)), @as(u16, @bitCast(fast)));
    }

    var prng = std.Random.DefaultPrng.init(0x128_BEEF);
    const rng = prng.random();
    var x: [128]f32 = undefined;
    var x_f64: [128]f64 = undefined;
    for (0..128) |i| {
        x[i] = rng.float(f32) * 2.0 - 1.0;
        x_f64[i] = @floatCast(x[i]);
    }
    var got = x;
    butterflyH128(&got);
    for (0..128) |i| got[i] *= hadamard_norm;
    rotate128(&x_f64, 1, 128, 1);
    for (0..128) |i| {
        try std.testing.expectApproxEqAbs(@as(f32, @floatCast(x_f64[i])), got[i], 1e-5);
    }
}
