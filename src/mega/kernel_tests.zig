//! Headless Metal tests: each megakernel against a plain CPU implementation,
//! and bit identity of batched rows against one-row dispatches.
const std = @import("std");
const gpu = @import("gpu.zig");
const metal = @import("weights").metal;
const testing = std.testing;

fn rng(seed: u64) std.Random.DefaultPrng {
    return std.Random.DefaultPrng.init(seed);
}
fn bf16(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    return @intCast((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
}
fn fromBf16(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}
fn close(expected: f64, actual: f32, rel: f64) !void {
    const err = @abs(expected - @as(f64, actual));
    if (err > rel * (1 + @abs(expected))) {
        std.debug.print("expected {d} got {d}\n", .{ expected, actual });
        return error.TestExpectedApproxEq;
    }
}

const Quant = struct { w: metal.Buffer, s: metal.Buffer, b: metal.Buffer, dense: []f32 };

/// Affine 4-bit [m, n] with bf16 scales/biases; `dense` holds decoded values.
fn quantize(ctx: metal.Context, a: std.mem.Allocator, r: *std.Random.DefaultPrng, m: usize, n: usize, group: usize) !Quant {
    const w = try ctx.alloc(m * n / 8);
    const s = try ctx.alloc((m * n / group + 1) / 2);
    const b = try ctx.alloc((m * n / group + 1) / 2);
    const dense = try a.alloc(f32, m * n);
    const words = w.structs(u32);
    @memset(words, 0);
    const scales = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(s.floats()));
    const biases = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(b.floats()));
    for (0..m * n / group) |g| {
        scales[g] = bf16(0.01 + 0.05 * r.random().float(f32));
        biases[g] = bf16(-0.3 + 0.1 * r.random().float(f32));
    }
    for (0..m * n) |i| {
        const code: u32 = r.random().uintLessThan(u32, 16);
        words[i / 8] |= code << @intCast((i % 8) * 4);
        dense[i] = @as(f32, @floatFromInt(code)) * fromBf16(scales[i / group]) + fromBf16(biases[i / group]);
    }
    return .{ .w = w, .s = s, .b = b, .dense = dense };
}

test "4-bit linear matches CPU and every row/token tile is bit-identical to one-row dispatch" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const ctx = try gpu.open();
    defer ctx.deinit();
    var r = rng(11);
    for ([_][3]usize{ .{ 13, 128, 64 }, .{ 9, 2048, 64 }, .{ 7, 96, 32 } }) |shape| {
        const m = shape[0];
        const n = shape[1];
        const q = try quantize(ctx, a, &r, m, n, shape[2]);
        defer {
            q.w.deinit();
            q.s.deinit();
            q.b.deinit();
        }
        const T = 5;
        const arena_buf = try ctx.alloc(T * n + T * m);
        defer arena_buf.deinit();
        const f = arena_buf.floats();
        for (f[0 .. T * n]) |*v| v.* = r.random().floatNorm(f32);
        var p: gpu.Params = .{ .rows = 1, .x = 0, .xs = @intCast(n), .y = @intCast(T * n), .ys = @intCast(m), .n = @intCast(n), .m = @intCast(m), .bits = 4, .group = @intCast(shape[2]), .sdtype = 2, .bdtype = 2 };
        const reference = try a.alloc(f32, T * m);
        for (0..T) |t| {
            p.row0 = @intCast(t);
            try gpu.dispatch(ctx, "mk_linear_q4_r1_t1", &.{ q.w, q.s, q.b, arena_buf }, &p, m * 32, 32);
        }
        try ctx.finish();
        @memcpy(reference, f[T * n ..][0 .. T * m]);
        for (0..T) |t| for (0..m) |row| {
            var sum: f64 = 0;
            for (0..n) |c| sum += @as(f64, q.dense[row * n + c]) * f[t * n + c];
            try close(sum, reference[t * m + row], 1e-4);
        };
        for ([_]u32{ 1, 2, 4, 8 }) |R| for ([_]u32{ 1, 2, 4 }) |TT| {
            @memset(f[T * n ..][0 .. T * m], 0);
            p.row0 = 0;
            p.rows = T;
            const name = try std.fmt.allocPrintSentinel(a, "mk_linear_q4_r{d}_t{d}", .{ R, TT }, 0);
            const simds = ((m + R - 1) / R) * ((T + TT - 1) / TT);
            try gpu.dispatch(ctx, name, &.{ q.w, q.s, q.b, arena_buf }, &p, simds * 32, 64);
            try ctx.finish();
            try testing.expectEqualSlices(u32, std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(reference)), std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(f[T * n ..][0 .. T * m])));
        };
    }
}

test "generic linear: dense bf16 and affine 8-bit" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const ctx = try gpu.open();
    defer ctx.deinit();
    var r = rng(5);
    const m = 6;
    const n = 40;
    const T = 3;
    const w = try ctx.alloc(m * n / 2);
    defer w.deinit();
    const halves = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(w.floats()));
    const dense = try a.alloc(f32, m * n);
    for (dense, 0..) |*d, i| {
        halves[i] = bf16(r.random().floatNorm(f32));
        d.* = fromBf16(halves[i]);
    }
    const buf = try ctx.alloc(T * n + T * m);
    defer buf.deinit();
    const f = buf.floats();
    for (f[0 .. T * n]) |*v| v.* = r.random().floatNorm(f32);
    var p: gpu.Params = .{ .rows = T, .xs = n, .y = T * n, .ys = m, .n = n, .m = m, .dtype = 2 };
    try gpu.dispatch(ctx, "mk_linear_generic", &.{ w, w, w, buf }, &p, m * T * 32, 64);
    try ctx.finish();
    for (0..T) |t| for (0..m) |row| {
        var sum: f64 = 0;
        for (0..n) |c| sum += @as(f64, dense[row * n + c]) * f[t * n + c];
        try close(sum, f[T * n + t * m + row], 1e-5);
    };
    // 8-bit affine, group 8, f32 scales.
    const q = try ctx.alloc(m * n / 4);
    defer q.deinit();
    const sb = try ctx.alloc(m * n / 8 * 2);
    defer sb.deinit();
    const bytes = std.mem.sliceAsBytes(q.floats());
    const sc = sb.floats();
    for (0..m * n / 8) |g| {
        sc[g] = 0.01 + 0.01 * r.random().float(f32);
        sc[m * n / 8 + g] = -0.5;
    }
    for (0..m * n) |i| {
        bytes[i] = r.random().int(u8);
        dense[i] = @as(f32, @floatFromInt(bytes[i])) * sc[i / 8] + sc[m * n / 8 + i / 8];
    }
    p = .{ .rows = T, .xs = n, .y = T * n, .ys = m, .n = n, .m = m, .bits = 8, .group = 8, .sdtype = 0, .bdtype = 0, .b = m * n / 8 * 4 };
    try gpu.dispatch(ctx, "mk_linear_generic", &.{ q, sb, sb, buf }, &p, m * T * 32, 64);
    try ctx.finish();
    for (0..T) |t| for (0..m) |row| {
        var sum: f64 = 0;
        for (0..n) |c| sum += @as(f64, dense[row * n + c]) * f[t * n + c];
        try close(sum, f[T * n + t * m + row], 1e-5);
    };
}

test "RMSNorm per head and whole vector, in place, with bf16 weight" {
    const ctx = try gpu.open();
    defer ctx.deinit();
    var r = rng(7);
    for ([_][2]u32{ .{ 128, 4 }, .{ 2048, 1 }, .{ 40, 3 } }) |shape| {
        const n = shape[0];
        const heads = shape[1];
        const T = 3;
        const width = n * heads;
        const w = try ctx.alloc(n / 2 + 1);
        defer w.deinit();
        const halves = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(w.floats()));
        for (0..n) |i| halves[i] = bf16(1 + 0.1 * r.random().floatNorm(f32));
        const buf = try ctx.alloc(T * width);
        defer buf.deinit();
        const f = buf.floats();
        for (f) |*v| v.* = r.random().floatNorm(f32) * 3;
        var copy: [3 * 2048 * 4]f32 = undefined;
        @memcpy(copy[0 .. T * width], f);
        const p: gpu.Params = .{ .rows = T, .xs = width, .ys = width, .n = n, .heads = heads, .dtype = 2, .flags = gpu.flag_has_weight, .eps = 1e-5 };
        const tg = gpu.normThreads(n);
        try gpu.dispatch(ctx, "mk_rmsnorm", &.{ w, buf }, &p, T * heads * tg, tg);
        try ctx.finish();
        for (0..T * heads) |g| {
            var ss: f64 = 0;
            for (0..n) |i| ss += @as(f64, copy[g * n + i]) * copy[g * n + i];
            const inv = 1 / @sqrt(ss / @as(f64, @floatFromInt(n)) + 1e-5);
            for (0..n) |i| try close(copy[g * n + i] * inv * fromBf16(halves[i]), f[g * n + i], 1e-5);
        }
    }
}

test "binary ops with activations and broadcast gate" {
    const ctx = try gpu.open();
    defer ctx.deinit();
    const buf = try ctx.alloc(64);
    defer buf.deinit();
    const f = buf.floats();
    for (0..8) |i| f[i] = @as(f32, @floatFromInt(i)) - 3.5;
    for (0..2) |i| f[16 + i] = @as(f32, @floatFromInt(i)) * 2 - 1;
    var p: gpu.Params = .{ .rows = 1, .x = 0, .y = 16, .z = 32, .n = 8, .every = 4, .kind = 1, .act_b = 2 };
    try gpu.dispatch(ctx, "mk_binary", &.{buf}, &p, 8, 8);
    p = .{ .rows = 1, .x = 0, .y = 0, .z = 48, .n = 8, .every = 1, .kind = 0, .act_a = 1 };
    try gpu.dispatch(ctx, "mk_binary", &.{buf}, &p, 8, 8);
    p = .{ .rows = 1, .x = 0, .y = 16, .z = 56, .n = 8, .every = 4, .kind = 2, .act_a = 3 };
    try gpu.dispatch(ctx, "mk_binary", &.{buf}, &p, 8, 8);
    try ctx.finish();
    for (0..8) |i| {
        const x: f64 = @as(f64, @floatFromInt(i)) - 3.5;
        const g: f64 = @as(f64, @floatFromInt(i / 4)) * 2 - 1;
        try close(x / (1 + @exp(-g)), f[32 + i], 1e-6);
        try close(x / (1 + @exp(-x)) + x, f[48 + i], 1e-6);
        const y: f64 = @as(f64, @floatFromInt(i / 4)) * 2 - 1;
        try close((2.0 / (1.0 + @exp(-2.0 * x)) - 1.0) - y, f[56 + i], 1e-6);
    }
}

test "concat and tanh activation match CPU reference" {
    const ctx = try gpu.open();
    defer ctx.deinit();
    const buf = try ctx.alloc(64);
    defer buf.deinit();
    const f = buf.floats();
    @memcpy(f[0..8], &[_]f32{ 1, 2, 3, 4, 5, 6, 7, 8 });
    @memcpy(f[8..12], &[_]f32{ 9, 10, 11, 12 });
    var p: gpu.Params = .{ .rows = 2, .x = 0, .xs = 4, .y = 8, .ys = 2, .z = 16, .zs = 6, .n = 4, .m = 2 };
    try gpu.dispatch(ctx, "mk_concat", &.{buf}, &p, 12, 8);
    @memcpy(f[32..37], &[_]f32{ -2, -0.5, 0, 0.5, 2 });
    p = .{ .rows = 1, .x = 32, .xs = 5, .z = 40, .zs = 5, .n = 5, .act_a = 3 };
    try gpu.dispatch(ctx, "mk_activate", &.{buf}, &p, 5, 8);
    try ctx.finish();
    try std.testing.expectEqualSlices(f32, &.{ 1, 2, 3, 4, 9, 10 }, f[16..22]);
    try std.testing.expectEqualSlices(f32, &.{ 5, 6, 7, 8, 11, 12 }, f[22..28]);
    for (f[32..37], f[40..45]) |x, y| try close((2.0 / (1.0 + @exp(-2.0 * x)) - 1.0), y, 1e-6);
}

test "Inkling softcapped SwiGLU matches the reference formula" {
    const ctx = try gpu.open();
    defer ctx.deinit();
    const buf = try ctx.alloc(32);
    defer buf.deinit();
    const f = buf.floats();
    const gates = [_]f32{ -5, 1, 12 };
    const ups = [_]f32{ -3, 10, 0.2 };
    @memcpy(f[0..3], &gates);
    @memcpy(f[8..11], &ups);
    const p: gpu.Params = .{ .rows = 1, .x = 0, .xs = 3, .y = 8, .ys = 3, .z = 16, .zs = 3, .n = 3, .eps = 4, .scale = 25 };
    try gpu.dispatch(ctx, "mk_inkling_softcapped_swiglu", &.{buf}, &p, 3, 8);
    try ctx.finish();
    for (gates, ups, f[16..19]) |gate, up, actual| {
        const gt = 2.0 / (1.0 + @exp(-2.0 * @as(f64, gate / 4.0))) - 1.0;
        const ut = 2.0 / (1.0 + @exp(-2.0 * @as(f64, up / 25.0))) - 1.0;
        const capped_gate = gt * 4.0;
        const capped_up = ut * 25.0;
        const sigmoid = 1.0 / (1.0 + @exp(-@as(f64, gate)));
        try close(capped_gate * sigmoid * capped_up, actual, 1e-6);
    }
}

test "depth attention matches CPU softmax over bank and partial state" {
    const ctx = try gpu.open();
    defer ctx.deinit();
    const arena = try ctx.alloc(64);
    defer arena.deinit();
    const qbuf = try ctx.alloc(4);
    defer qbuf.deinit();
    const f = arena.floats();
    @memcpy(f[0..16], &[_]f32{ 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1 });
    @memcpy(f[16..24], &[_]f32{ 1, 1, 0, 0, 0, 0, 1, 1 });
    @memcpy(qbuf.floats()[0..4], &[_]f32{ 1, 1, 0, 0 });
    const p: gpu.Params = .{ .rows = 2, .x = 0, .xs = 8, .y = 16, .ys = 4, .z = 24, .zs = 4, .n = 4, .m = 2, .heads = 3, .dtype = 0, .scale = 0.5 };
    try gpu.dispatch(ctx, "mk_depth_attention", &.{ arena, qbuf }, &p, 2 * 256, 256);
    try ctx.finish();
    for (0..2) |row| {
        var logits: [3]f64 = undefined;
        var maximum: f64 = -std.math.inf(f64);
        for (0..3) |candidate| {
            var dot: f64 = 0;
            for (0..4) |d| {
                const state: f32 = if (candidate < 2)
                    f[row * 8 + candidate * 4 + d]
                else
                    f[16 + row * 4 + d];
                dot += @as(f64, state) * qbuf.floats()[d];
            }
            logits[candidate] = dot * 0.5;
            maximum = @max(maximum, logits[candidate]);
        }
        var denominator: f64 = 0;
        for (&logits) |*value| {
            value.* = @exp(value.* - maximum);
            denominator += value.*;
        }
        for (0..4) |d| {
            var expected: f64 = 0;
            for (0..3) |candidate| {
                const state: f32 = if (candidate < 2)
                    f[row * 8 + candidate * 4 + d]
                else
                    f[16 + row * 4 + d];
                expected += logits[candidate] / denominator * state;
            }
            try close(expected, f[24 + row * 4 + d], 2e-6);
        }
    }
}

test "ring store and causal conv: CPU match, zero history, batch equals one-at-a-time" {
    const ctx = try gpu.open();
    defer ctx.deinit();
    const C = 5;
    const taps = 4;
    const T = 6;
    const capacity = taps - 1 + T;
    var r = rng(3);
    const w = try ctx.alloc(C * taps);
    defer w.deinit();
    for (w.floats()) |*v| v.* = r.random().floatNorm(f32);
    var inputs: [20 * C]f32 = undefined;
    for (&inputs) |*v| v.* = r.random().floatNorm(f32);
    var outs: [2][20 * C]f32 = undefined;
    for ([_]u32{ 1, T }, 0..) |feed, mode| {
        const ring = try ctx.alloc(capacity * C);
        defer ring.deinit();
        @memset(ring.floats(), std.math.nan(f32)); // never read before written
        const buf = try ctx.alloc(2 * T * C);
        defer buf.deinit();
        var pos: u32 = 0;
        while (pos < 18) : (pos += feed) {
            @memcpy(buf.floats()[0 .. feed * C], inputs[pos * C ..][0 .. feed * C]);
            var p: gpu.Params = .{ .rows = feed, .pos = pos, .x = 0, .xs = C, .n = C, .capacity = capacity };
            try gpu.dispatch(ctx, "mk_store", &.{ buf, ring }, &p, feed * C, 32);
            p = .{ .rows = feed, .pos = pos, .y = T * C, .ys = C, .n = C, .taps = taps, .capacity = capacity };
            try gpu.dispatch(ctx, "mk_conv", &.{ ring, w, buf }, &p, feed * C, 32);
            try ctx.finish();
            @memcpy(outs[mode][pos * C ..][0 .. feed * C], buf.floats()[T * C ..][0 .. feed * C]);
        }
    }
    try testing.expectEqualSlices(u32, std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(outs[0][0 .. 18 * C])), std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(outs[1][0 .. 18 * C])));
    for (0..18) |t| for (0..C) |c| {
        var sum: f64 = 0;
        for (0..taps) |k| {
            const q = @as(i64, @intCast(t)) - taps + 1 + @as(i64, @intCast(k));
            if (q >= 0) sum += @as(f64, w.floats()[c * taps + k]) * inputs[@as(usize, @intCast(q)) * C + c];
        }
        try close(sum, outs[0][t * C + c], 1e-5);
    };
}

test "rope with a zero-tail frequency table leaves the tail unrotated" {
    const ctx = try gpu.open();
    defer ctx.deinit();
    const dim = 8;
    const heads = 2;
    const buf = try ctx.alloc(2 * heads * dim);
    defer buf.deinit();
    const tables = try ctx.alloc(dim / 2);
    defer tables.deinit();
    @memcpy(tables.floats(), &[_]f32{ 1, 0.1, 0, 0 });
    const f = buf.floats();
    for (f, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 7)) - 2;
    var copy: [32]f32 = undefined;
    @memcpy(&copy, f);
    const p: gpu.Params = .{ .rows = 2, .pos = 5, .xs = heads * dim, .heads = heads, .dim = dim, .rot = dim, .z = 0 };
    try gpu.dispatch(ctx, "mk_rope", &.{ buf, tables }, &p, 2 * heads * dim / 2, 8);
    try ctx.finish();
    for (0..2) |row| for (0..heads) |h| for (0..dim / 2) |j| {
        const base = row * heads * dim + h * dim;
        const angle = @as(f64, @floatFromInt(5 + row)) * @as(f64, tables.floats()[j]);
        const x1: f64 = copy[base + j];
        const x2: f64 = copy[base + j + dim / 2];
        try close(x1 * @cos(angle) - x2 * @sin(angle), f[base + j], 1e-6);
        try close(x1 * @sin(angle) + x2 * @cos(angle), f[base + j + dim / 2], 1e-6);
        if (j >= 2) try testing.expectEqual(copy[base + j], f[base + j]);
    };
}

test "GQA attention: causal window, ring slots, CPU match, batch equals one row" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const ctx = try gpu.open();
    defer ctx.deinit();
    const heads = 4;
    const kvh = 2;
    const dim = 64;
    const T = 4;
    var r = rng(9);
    for ([_]u32{ 0, 5 }) |window| {
        const positions = 23;
        const capacity: u32 = if (window == 0) positions else window - 1 + T;
        const keys = try a.alloc(f32, positions * kvh * dim);
        const values = try a.alloc(f32, positions * kvh * dim);
        for (keys) |*v| v.* = r.random().floatNorm(f32);
        for (values) |*v| v.* = r.random().floatNorm(f32);
        const q = try a.alloc(f32, positions * heads * dim);
        for (q) |*v| v.* = r.random().floatNorm(f32);
        var results: [2][]f32 = undefined;
        for ([_]u32{ 1, T }, 0..) |feed, mode| {
            results[mode] = try a.alloc(f32, positions * heads * dim);
            const K = try ctx.alloc(capacity * kvh * dim);
            defer K.deinit();
            const V = try ctx.alloc(capacity * kvh * dim);
            defer V.deinit();
            const buf = try ctx.alloc(3 * T * heads * dim);
            defer buf.deinit();
            var pos: u32 = 0;
            while (pos + feed <= 20) : (pos += feed) {
                for (0..feed) |row| {
                    const slot = (pos + row) % capacity;
                    @memcpy(K.floats()[slot * kvh * dim ..][0 .. kvh * dim], keys[(pos + row) * kvh * dim ..][0 .. kvh * dim]);
                    @memcpy(V.floats()[slot * kvh * dim ..][0 .. kvh * dim], values[(pos + row) * kvh * dim ..][0 .. kvh * dim]);
                }
                @memcpy(buf.floats()[0 .. feed * heads * dim], q[pos * heads * dim ..][0 .. feed * heads * dim]);
                const p: gpu.Params = .{ .rows = feed, .pos = pos, .xs = heads * dim, .y = T * heads * dim, .ys = heads * dim, .heads = heads, .kv_heads = kvh, .dim = dim, .window = window, .capacity = capacity, .scale = 0.125 };
                try gpu.dispatch(ctx, "mk_attention", &.{ buf, K, V }, &p, feed * heads * 256, 256);
                try ctx.finish();
                @memcpy(results[mode][pos * heads * dim ..][0 .. feed * heads * dim], buf.floats()[T * heads * dim ..][0 .. feed * heads * dim]);
            }
        }
        const used = 20 * heads * dim;
        try testing.expectEqualSlices(u32, std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(results[0][0..used])), std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(results[1][0..used])));
        for (0..20) |pos| for (0..heads) |h| {
            const g = h / (heads / kvh);
            const start = if (window != 0 and pos + 1 > window) pos + 1 - window else 0;
            var scores: [32]f64 = undefined;
            var mx: f64 = -std.math.inf(f64);
            for (start..pos + 1) |t| {
                var d: f64 = 0;
                for (0..dim) |e| d += 0.125 * @as(f64, q[(pos * heads + h) * dim + e]) * keys[(t * kvh + g) * dim + e];
                scores[t - start] = d;
                mx = @max(mx, d);
            }
            var total: f64 = 0;
            for (start..pos + 1) |t| total += @exp(scores[t - start] - mx);
            for (0..dim) |e| {
                var o: f64 = 0;
                for (start..pos + 1) |t| o += @exp(scores[t - start] - mx) / total * values[(t * kvh + g) * dim + e];
                try close(o, results[0][(pos * heads + h) * dim + e], 1e-5);
            }
        };
    }
}

test "argmax: lowest index wins ties, non-finite gives the sentinel, embed dequantizes" {
    const ctx = try gpu.open();
    defer ctx.deinit();
    const n = 5000;
    const buf = try ctx.alloc(2 * n + 4);
    defer buf.deinit();
    const f = buf.floats();
    for (f[0 .. 2 * n], 0..) |*v, i| v.* = @floatFromInt(i % 97);
    f[3001] = 500;
    f[4000] = 500;
    f[n + 77] = std.math.nan(f32);
    const p: gpu.Params = .{ .rows = 2, .xs = n, .y = 2 * n, .ys = 1, .n = n };
    try gpu.dispatch(ctx, "mk_argmax", &.{buf}, &p, 2 * 1024, 1024);
    try ctx.finish();
    try testing.expectEqual(@as(u32, 3001), buf.structs(u32)[2 * n]);
    try testing.expectEqual(@as(u32, 0xffffffff), buf.structs(u32)[2 * n + 1]);

    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var r = rng(1);
    const q = try quantize(ctx, arena.allocator(), &r, 10, 64, 32);
    defer {
        q.w.deinit();
        q.s.deinit();
        q.b.deinit();
    }
    const e = try ctx.alloc(2 + 2 * 64);
    defer e.deinit();
    e.structs(u32)[0] = 7;
    e.structs(u32)[1] = 2;
    const ep: gpu.Params = .{ .rows = 2, .x = 0, .xs = 1, .y = 2, .ys = 64, .n = 64, .bits = 4, .group = 32, .sdtype = 2, .bdtype = 2 };
    try gpu.dispatch(ctx, "mk_embed", &.{ q.w, q.s, q.b, e }, &ep, 2 * 64, 64);
    try ctx.finish();
    for (0..64) |c| {
        try close(q.dense[7 * 64 + c], e.floats()[2 + c], 1e-6);
        try close(q.dense[2 * 64 + c], e.floats()[2 + 64 + c], 1e-6);
    }
}

test "fused sandwich norm and gated conv equal their reference dispatch sequences bit for bit" {
    const ctx = try gpu.open();
    defer ctx.deinit();
    var r = rng(21);
    const n = 2048;
    const T = 3;
    const w = try ctx.alloc(n);
    defer w.deinit();
    const halves = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(w.floats()));
    for (halves) |*h| h.* = bf16(1 + 0.2 * r.random().floatNorm(f32));
    // arena: y | r | t | out  (each T rows of n)
    var results: [2][]f32 = undefined;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const init = try arena.allocator().alloc(f32, 2 * T * n);
    for (init) |*v| v.* = r.random().floatNorm(f32) * 2;
    for (0..2) |mode| {
        const buf = try ctx.alloc(4 * T * n);
        defer buf.deinit();
        @memcpy(buf.floats()[0 .. 2 * T * n], init);
        if (mode == 0) {
            var p: gpu.Params = .{ .rows = T, .x = 0, .xs = n, .y = 2 * T * n, .ys = n, .n = n, .heads = 1, .dtype = 2, .flags = gpu.flag_has_weight, .eps = 1e-5 };
            try gpu.dispatch(ctx, "mk_rmsnorm", &.{ w, buf }, &p, T * 512, 512);
            p = .{ .rows = T, .x = T * n, .xs = n, .y = 2 * T * n, .ys = n, .z = T * n, .zs = n, .n = n, .every = 1, .kind = 0 };
            try gpu.dispatch(ctx, "mk_binary", &.{buf}, &p, T * n, 256);
            p = .{ .rows = T, .x = T * n, .xs = n, .y = 3 * T * n, .ys = n, .n = n, .heads = 1, .w = 2048, .dtype = 2, .flags = gpu.flag_has_weight, .eps = 1e-5 };
            try gpu.dispatch(ctx, "mk_rmsnorm", &.{ w, buf }, &p, T * 512, 512);
        } else {
            const p: gpu.Params = .{ .rows = T, .x = 0, .xs = n, .y = T * n, .ys = n, .z = 3 * T * n, .zs = n, .n = n, .w = 0, .dtype = 2, .s = 2048, .sdtype = 2, .eps = 1e-5 };
            try gpu.dispatch(ctx, "mk_norm_add_norm", &.{ w, buf }, &p, T * 512, 512);
        }
        try ctx.finish();
        results[mode] = try arena.allocator().dupe(f32, buf.floats()[T * n .. 2 * T * n]);
        results[mode] = try std.mem.concat(arena.allocator(), f32, &.{ results[mode], buf.floats()[3 * T * n .. 4 * T * n] });
    }
    try testing.expectEqualSlices(u32, std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(results[0])), std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(results[1])));

    // Gated conv: u = a*b -> ring -> conv -> c*v, over two batches.
    const C = 64;
    const taps = 4;
    const cap = taps - 1 + 8;
    const cw = try ctx.alloc(C * taps);
    defer cw.deinit();
    for (cw.floats()) |*v| v.* = r.random().floatNorm(f32);
    const src = try arena.allocator().alloc(f32, 3 * 8 * C);
    for (src) |*v| v.* = r.random().floatNorm(f32);
    // mode 2 (prefill-mlx, knob conv_rows): mk_gated_conv_store then mk_gated_conv_rows.
    var outs: [3][]f32 = undefined;
    for (0..3) |mode| {
        const ring = try ctx.alloc(cap * C);
        defer ring.deinit();
        const buf = try ctx.alloc(6 * 8 * C);
        defer buf.deinit();
        outs[mode] = try arena.allocator().alloc(f32, 2 * 5 * C);
        for (0..2) |batch| {
            const pos: u32 = @intCast(batch * 5);
            @memcpy(buf.floats()[0 .. 3 * 8 * C], src);
            // a | b | c | u | v | y, row stride C, 5 rows.
            if (mode == 0) {
                var p: gpu.Params = .{ .rows = 5, .pos = pos, .x = 0, .xs = C, .y = 8 * C, .ys = C, .z = 3 * 8 * C, .zs = C, .n = C, .every = 1, .kind = 1 };
                try gpu.dispatch(ctx, "mk_binary", &.{buf}, &p, 5 * C, 64);
                p = .{ .rows = 5, .pos = pos, .x = 3 * 8 * C, .xs = C, .n = C, .capacity = cap };
                try gpu.dispatch(ctx, "mk_store", &.{ buf, ring }, &p, 5 * C, 64);
                p = .{ .rows = 5, .pos = pos, .y = 4 * 8 * C, .ys = C, .n = C, .taps = taps, .capacity = cap };
                try gpu.dispatch(ctx, "mk_conv", &.{ ring, cw, buf }, &p, 5 * C, 64);
                p = .{ .rows = 5, .pos = pos, .x = 2 * 8 * C, .xs = C, .y = 4 * 8 * C, .ys = C, .z = 5 * 8 * C, .zs = C, .n = C, .every = 1, .kind = 1 };
                try gpu.dispatch(ctx, "mk_binary", &.{buf}, &p, 5 * C, 64);
            } else {
                const p: gpu.Params = .{ .rows = 5, .pos = pos, .x = 0, .xs = C, .y = 8 * C, .ys = C, .z = 2 * 8 * C, .zs = C, .m = 5 * 8 * C, .every = C, .n = C, .taps = taps, .capacity = cap, .kind = 0 };
                if (mode == 1) {
                    try gpu.dispatch(ctx, "mk_gated_conv", &.{ ring, cw, buf }, &p, C, 64);
                } else {
                    try gpu.dispatch(ctx, "mk_gated_conv_store", &.{ ring, buf }, &p, 5 * C, 256);
                    try gpu.dispatch(ctx, "mk_gated_conv_rows", &.{ ring, cw, buf }, &p, 5 * C, 256);
                }
            }
            try ctx.finish();
            @memcpy(outs[mode][batch * 5 * C ..][0 .. 5 * C], buf.floats()[5 * 8 * C ..][0 .. 5 * C]);
        }
    }
    try testing.expectEqualSlices(u32, std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(outs[0])), std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(outs[1])));
    try testing.expectEqualSlices(u32, std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(outs[0])), std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(outs[2])));
}

test "4-bit linear and GLU tiles: a weight 2 bytes off a word boundary gives the aligned results bit for bit" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const ctx = try gpu.open();
    defer ctx.deinit();
    var r = rng(31);
    const m = 12;
    const n = 256;
    const group = 64;
    const T = 3;
    const q = try quantize(ctx, a, &r, m, n, group);
    defer {
        q.w.deinit();
        q.s.deinit();
        q.b.deinit();
    }
    const wbytes = m * n / 2;
    const sbytes = m * n / group * 2;
    // One buffer, LFM3-style: [2 pad bytes][codes][scales][biases], all at offsets = 2 mod 4.
    const packed_buf = try ctx.alloc((2 + wbytes + 2 * sbytes) / 4 + 1);
    defer packed_buf.deinit();
    const bytes = std.mem.sliceAsBytes(packed_buf.floats());
    @memcpy(bytes[2..][0..wbytes], std.mem.sliceAsBytes(q.w.floats())[0..wbytes]);
    @memcpy(bytes[2 + wbytes ..][0..sbytes], std.mem.sliceAsBytes(q.s.floats())[0..sbytes]);
    @memcpy(bytes[2 + wbytes + sbytes ..][0..sbytes], std.mem.sliceAsBytes(q.b.floats())[0..sbytes]);
    const buf = try ctx.alloc(T * n + 4 * T * m);
    defer buf.deinit();
    const f = buf.floats();
    for (f[0 .. T * n]) |*v| v.* = r.random().floatNorm(f32);
    var p: gpu.Params = .{ .rows = T, .xs = n, .y = T * n, .ys = m, .n = n, .m = m, .bits = 4, .group = group, .sdtype = 2, .bdtype = 2 };
    try gpu.dispatch(ctx, "mk_linear_q4_r2_t2", &.{ q.w, q.s, q.b, buf }, &p, ((m + 1) / 2) * ((T + 1) / 2) * 32, 64);
    p.y = T * n + T * m;
    p.w = 2;
    p.s = 2 + wbytes;
    p.b = 2 + wbytes + sbytes;
    try gpu.dispatch(ctx, "mk_linear_q4_r2_t2", &.{ packed_buf, packed_buf, packed_buf, buf }, &p, ((m + 1) / 2) * ((T + 1) / 2) * 32, 64);
    try ctx.finish();
    const out = std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(f[T * n ..][0 .. 2 * T * m]));
    try testing.expectEqualSlices(u32, out[0 .. T * m], out[T * m .. 2 * T * m]);
    // GLU with the same matrix twice, misaligned, equals silu(Wx) * (Wx) from the aligned linear.
    var x: gpu.ParamsX = .{ .p = .{ .rows = T, .xs = n, .y = T * n + 2 * T * m, .ys = m, .n = n, .group = group }, .count = 2, .act_a = 1, .kind = 1 };
    x.mat[0] = .{ .w = 2, .s = 2 + wbytes, .b = 2 + wbytes + sbytes, .m = m, .sdtype = 2, .bdtype = 2 };
    x.mat[1] = x.mat[0];
    try gpu.dispatch(ctx, "mk_glu_q4_r2_t1", &.{ packed_buf, buf }, &x, ((m + 1) / 2) * T * 32, 64);
    var b: gpu.Params = .{ .rows = T, .x = T * n, .xs = m, .y = T * n, .ys = m, .z = T * n + 3 * T * m, .zs = m, .n = m, .every = 1, .kind = 1, .act_a = 1 };
    try gpu.dispatch(ctx, "mk_binary", &.{buf}, &b, T * m, 64);
    try ctx.finish();
    const g = std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(f[T * n + 2 * T * m ..][0 .. 2 * T * m]));
    try testing.expectEqualSlices(u32, g[T * m .. 2 * T * m], g[0 .. T * m]);
}

// ---- prefill objective (prefill search) ----
test "matrix-matrix 4-bit linear and GLU (prep + mm): every compiled tile equals the one-row reference bit for bit" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const ctx = try gpu.open();
    defer ctx.deinit();
    const Knobs = @import("knobs.zig").Knobs;
    var r = rng(47);
    // n = 96: a partial 32-segment step; 1536: 3 full steps; 2048 at LFM3's group 64.
    for ([_][3]usize{ .{ 7, 96, 32 }, .{ 13, 2048, 64 }, .{ 9, 1536, 64 } }) |shape| {
        const m = shape[0];
        const n = shape[1];
        const group = shape[2];
        const T = 19; // not a multiple of any token tile
        const row0 = 2; // a dispatch that starts inside the batch, as head rows do
        const rows = T - row0;
        const qs = [2]Quant{ try quantize(ctx, a, &r, m, n, group), try quantize(ctx, a, &r, m, n, group) };
        defer for (qs) |q| {
            q.w.deinit();
            q.s.deinit();
            q.b.deinit();
        };
        const wbytes = m * n / 2;
        const sbytes = m * n / group * 2;
        // Both matrices in one buffer at offsets = 2 mod 4, as in the LFM3 checkpoint.
        const mat_bytes = wbytes + 2 * sbytes;
        const packed_buf = try ctx.alloc((2 + 2 * mat_bytes) / 4 + 1);
        defer packed_buf.deinit();
        const bytes = std.mem.sliceAsBytes(packed_buf.floats());
        var mats: [2]gpu.Mat = undefined;
        for (qs, 0..) |q, k| {
            const o = 2 + k * mat_bytes;
            @memcpy(bytes[o..][0..wbytes], std.mem.sliceAsBytes(q.w.floats())[0..wbytes]);
            @memcpy(bytes[o + wbytes ..][0..sbytes], std.mem.sliceAsBytes(q.s.floats())[0..sbytes]);
            @memcpy(bytes[o + wbytes + sbytes ..][0..sbytes], std.mem.sliceAsBytes(q.b.floats())[0..sbytes]);
            mats[k] = .{ .w = o, .s = o + wbytes, .b = o + wbytes + sbytes, .m = @intCast(m), .sdtype = 2, .bdtype = 2 };
        }
        // arena: x [T, n], then outputs [T, m] each: ref0, ref1, ref glu, mm, mm glu.
        const out0 = T * n;
        const buf = try ctx.alloc(T * n + 5 * T * m);
        defer buf.deinit();
        const f = buf.floats();
        for (f[0 .. T * n]) |*v| v.* = r.random().floatNorm(f32);
        // Reference: one row per dispatch with mk_linear_q4_r1_t1, then mk_binary for silu(g) * u.
        for (0..2) |k| for (row0..T) |t| {
            var p: gpu.Params = .{ .rows = 1, .row0 = @intCast(t), .xs = @intCast(n), .y = @intCast(out0 + k * T * m), .ys = @intCast(m), .n = @intCast(n), .m = @intCast(m), .bits = 4, .group = @intCast(group), .w = mats[k].w, .s = mats[k].s, .b = mats[k].b, .sdtype = 2, .bdtype = 2 };
            try gpu.dispatch(ctx, "mk_linear_q4_r1_t1", &.{ packed_buf, packed_buf, packed_buf, buf }, &p, m * 32, 32);
        };
        var bp: gpu.Params = .{ .rows = rows, .row0 = row0, .x = @intCast(out0), .xs = @intCast(m), .y = @intCast(out0 + T * m), .ys = @intCast(m), .z = @intCast(out0 + 2 * T * m), .zs = @intCast(m), .n = @intCast(m), .every = 1, .kind = 1, .act_a = 1 };
        try gpu.dispatch(ctx, "mk_binary", &.{buf}, &bp, rows * m, 64);
        try ctx.finish();
        for (row0..T) |t| for (0..m) |row| {
            var sum: f64 = 0;
            for (0..n) |c| sum += @as(f64, qs[0].dense[row * n + c]) * f[t * n + c];
            try close(sum, f[out0 + t * m + row], 1e-4);
        };
        const segs = n / 16;
        const padded = (segs + 31) / 32 * 512;
        const prep = try ctx.alloc(rows * (padded + segs));
        defer prep.deinit();
        var pp: gpu.Params = .{ .rows = rows, .row0 = row0, .xs = @intCast(n), .n = @intCast(n), .z = @intCast(rows * padded) };
        try gpu.dispatch(ctx, "mk_q4_prep", &.{ buf, prep }, &pp, rows * segs, 64);
        for (Knobs.mm_tiles) |tile| {
            const sfx: []const u8 = if (tile[2]) "h" else "f";
            const simds = ((m + tile[0] - 1) / tile[0]) * ((rows + tile[1] - 1) / tile[1]);
            @memset(f[out0 + 3 * T * m ..][0 .. 2 * T * m], 0);
            var p: gpu.Params = .{ .rows = rows, .row0 = row0, .y = @intCast(out0 + 3 * T * m), .ys = @intCast(m), .z = @intCast(rows * padded), .n = @intCast(n), .m = @intCast(m), .bits = 4, .group = @intCast(group), .w = mats[0].w, .s = mats[0].s, .b = mats[0].b, .sdtype = 2, .bdtype = 2 };
            const name = try std.fmt.allocPrintSentinel(a, "mk_mm_q4_r{d}_t{d}_{s}", .{ tile[0], tile[1], sfx }, 0);
            try gpu.dispatch(ctx, name, &.{ packed_buf, packed_buf, packed_buf, buf, prep }, &p, simds * 32, 128);
            var x: gpu.ParamsX = .{ .p = .{ .rows = rows, .row0 = row0, .y = @intCast(out0 + 4 * T * m), .ys = @intCast(m), .z = @intCast(rows * padded), .n = @intCast(n), .group = @intCast(group) }, .count = 2, .act_a = 1, .kind = 1 };
            x.mat[0] = mats[0];
            x.mat[1] = mats[1];
            const gname = try std.fmt.allocPrintSentinel(a, "mk_mm_glu_q4_r{d}_t{d}_{s}", .{ tile[0], tile[1], sfx }, 0);
            try gpu.dispatch(ctx, gname, &.{ packed_buf, buf, prep }, &x, simds * 32, 64);
            try ctx.finish();
            const words = std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(f));
            const lo = out0 + row0 * m;
            const len = rows * m;
            try testing.expectEqualSlices(u32, words[lo..][0..len], words[lo + 3 * T * m ..][0..len]);
            try testing.expectEqualSlices(u32, words[lo + 2 * T * m ..][0..len], words[lo + 4 * T * m ..][0..len]);
        }
    }
}

// ---- decode search ----

fn bitsEqual(expected: []const f32, actual: []const f32) !void {
    try testing.expectEqualSlices(u32, std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(expected)), std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(actual)));
}

test "split decode attention (scores + block chain) equals mk_attention and mk_attention_gated bit for bit" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const ctx = try gpu.open();
    defer ctx.deinit();
    var r = rng(77);
    // (heads, kv heads, dim, window): LFM2.5 and LFM3's full, sliding, and other shapes.
    for ([_][4]u32{ .{ 16, 4, 128, 0 }, .{ 32, 8, 64, 0 }, .{ 16, 4, 128, 37 }, .{ 8, 1, 64, 0 }, .{ 4, 4, 32, 9 }, .{ 2, 1, 256, 0 }, .{ 4, 2, 16, 5 }, .{ 4, 1, 40, 0 } }) |shape| {
        const heads = shape[0];
        const kvh = shape[1];
        const dim = shape[2];
        const window = shape[3];
        const positions: u32 = if (window == 0) 700 else 140;
        const capacity: u32 = if (window == 0) positions else window - 1 + 4;
        const span: u32 = if (window == 0) capacity else window;
        const K = try ctx.alloc(capacity * kvh * dim);
        defer K.deinit();
        const V = try ctx.alloc(capacity * kvh * dim);
        defer V.deinit();
        const S = try ctx.alloc(heads * span);
        defer S.deinit();
        const qw = heads * dim;
        // arena: q | gate | ref out | split out | gated ref | gated split
        const buf = try ctx.alloc(qw + heads + 4 * qw);
        defer buf.deinit();
        const f = buf.floats();
        const E = (dim + 31) / 32;
        const G = heads / kvh;
        const name = try std.fmt.allocPrintSentinel(a, "mk_dec_scores_e{d}_g{d}", .{ E, G }, 0);
        const last = try a.alloc(f32, qw);
        var pos: u32 = 0;
        while (pos < positions) : (pos += 1) {
            const slot = pos % capacity;
            for (K.floats()[slot * kvh * dim ..][0 .. kvh * dim]) |*v| v.* = 2 * r.random().floatNorm(f32);
            for (V.floats()[slot * kvh * dim ..][0 .. kvh * dim]) |*v| v.* = r.random().floatNorm(f32);
            for (f[0 .. qw + heads]) |*v| v.* = 2 * r.random().floatNorm(f32);
            // Sparse checks keep the test quick; every position near the window edge and wrap.
            if (pos > 20 and pos % 7 != 0 and pos + 1 != positions and !(window != 0 and pos % capacity < 3)) continue;
            var p: gpu.Params = .{ .rows = 1, .pos = pos, .x = 0, .xs = qw, .ys = qw, .heads = heads, .kv_heads = kvh, .dim = dim, .window = window, .capacity = capacity, .scale = 0.088388, .z = qw, .zs = heads, .act_b = 2 };
            p.y = qw + heads;
            try gpu.dispatch(ctx, "mk_attention", &.{ buf, K, V }, &p, heads * 256, 256);
            p.y = qw + heads + 2 * qw;
            try gpu.dispatch(ctx, "mk_attention_gated", &.{ buf, K, V }, &p, heads * 256, 256);
            const start: u32 = if (window != 0 and pos + 1 > window) pos + 1 - window else 0;
            const chunks = (pos - start + 1 + 7) / 8;
            p.every = span;
            p.m = chunks;
            try gpu.dispatch(ctx, name, &.{ buf, K, S }, &p, kvh * chunks * 32, 256);
            const o = qw + heads;
            p.y = qw + heads + qw;
            try gpu.dispatch(ctx, "mk_dec_chain_block", &.{ buf, V, S }, &p, heads * E * 256, 256);
            p.flags = gpu.flag_dec_gated;
            p.y = qw + heads + 3 * qw;
            try gpu.dispatch(ctx, "mk_dec_chain_block", &.{ buf, V, S }, &p, heads * E * 256, 256);
            try ctx.finish();
            try bitsEqual(f[o..][0..qw], f[o + qw ..][0..qw]);
            try bitsEqual(f[o + 2 * qw ..][0..qw], f[o + 3 * qw ..][0..qw]);
            if (window == 0 and G == 4 and (dim == 64 or dim == 128)) {
                const linear_name = if (dim == 64) "mk_dec_scores_linear_e2_g4" else "mk_dec_scores_linear_e4_g4";
                try gpu.dispatch(ctx, linear_name, &.{ buf, K, S }, &p, kvh * chunks * 32, 256);
                p.flags = 0;
                p.y = o + qw;
                try gpu.dispatch(ctx, "mk_dec_chain_linear", &.{ buf, V, S }, &p, heads * E * 256, 256);
                p.flags = gpu.flag_dec_gated;
                p.y = o + 3 * qw;
                try gpu.dispatch(ctx, "mk_dec_chain_linear", &.{ buf, V, S }, &p, heads * E * 256, 256);
                try ctx.finish();
                try bitsEqual(f[o..][0..qw], f[o + qw ..][0..qw]);
                try bitsEqual(f[o + 2 * qw ..][0..qw], f[o + 3 * qw ..][0..qw]);
            }
            if (pos + 1 == positions) @memcpy(last, f[o + qw ..][0..qw]);
        }
        // Plain CPU softmax attention at the last position (float64).
        const lp = positions - 1;
        const start: u32 = if (window != 0 and lp + 1 > window) lp + 1 - window else 0;
        for (0..heads) |h| {
            const g = h / G;
            const scores = try a.alloc(f64, lp + 1 - start);
            var mx: f64 = -std.math.inf(f64);
            for (start..lp + 1, scores) |t, *sc| {
                var d: f64 = 0;
                for (0..dim) |e| d += @as(f64, @as(f32, 0.088388) * f[h * dim + e]) * K.floats()[((t % capacity) * kvh + g) * dim + e];
                sc.* = d;
                mx = @max(mx, d);
            }
            var total: f64 = 0;
            for (scores) |sc| total += @exp(sc - mx);
            for (0..dim) |e| {
                var o: f64 = 0;
                for (start..lp + 1, scores) |t, sc| o += @exp(sc - mx) / total * V.floats()[((t % capacity) * kvh + g) * dim + e];
                try close(o, last[h * dim + e], 1e-4);
            }
        }
    }
}

test "fused attention prep equals rmsnorm x2, rope x2, store x2 bit for bit" {
    const ctx = try gpu.open();
    defer ctx.deinit();
    var r = rng(123);
    // (heads, kv heads, dim, rotated pairs); rows 1 and 3; a ring that wraps.
    for ([_][4]u32{ .{ 16, 4, 128, 32 }, .{ 16, 4, 128, 64 }, .{ 4, 2, 16, 4 }, .{ 8, 8, 64, 16 } }) |shape| {
        const heads = shape[0];
        const kvh = shape[1];
        const dim = shape[2];
        const qw = heads * dim;
        const kw = kvh * dim;
        const capacity: u32 = 7;
        const wbuf = try ctx.alloc(dim); // two bf16 weights of dim each
        defer wbuf.deinit();
        const halves = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(wbuf.floats()));
        for (halves) |*h| h.* = bf16(0.5 + r.random().floatNorm(f32) * 0.3);
        const tables = try ctx.alloc(dim / 2);
        defer tables.deinit();
        for (tables.floats(), 0..) |*t, j| t.* = if (j < shape[3]) std.math.pow(f32, 10000, -@as(f32, @floatFromInt(2 * j)) / @as(f32, @floatFromInt(dim))) else 0;
        for ([_]u32{ 1, 3 }) |rows| {
            var caches: [2][2]metal.Buffer = undefined;
            var arenas: [2]metal.Buffer = undefined;
            for (0..2) |m| {
                caches[m][0] = try ctx.alloc(capacity * kw);
                caches[m][1] = try ctx.alloc(capacity * kw);
                @memset(caches[m][0].floats(), 0);
                @memset(caches[m][1].floats(), 0);
                arenas[m] = try ctx.alloc(rows * (qw + 2 * kw));
            }
            defer for (0..2) |m| {
                caches[m][0].deinit();
                caches[m][1].deinit();
                arenas[m].deinit();
            };
            var pos: u32 = 0;
            while (pos < 20) : (pos += rows) {
                for (arenas[0].floats()) |*v| v.* = 3 * r.random().floatNorm(f32);
                @memcpy(arenas[1].floats(), arenas[0].floats());
                const qo: u32 = 0;
                const ko: u32 = rows * qw;
                const vo: u32 = rows * (qw + kw);
                // Reference sequence on arena 0.
                var p: gpu.Params = .{ .rows = rows, .pos = pos, .eps = 1e-5, .flags = gpu.flag_has_weight, .dtype = 2 };
                p.x = qo;
                p.xs = qw;
                p.y = qo;
                p.ys = qw;
                p.n = dim;
                p.heads = heads;
                const tg = gpu.normThreads(dim);
                try gpu.dispatch(ctx, "mk_rmsnorm", &.{ wbuf, arenas[0] }, &p, rows * heads * tg, tg);
                p.x = ko;
                p.xs = kw;
                p.y = ko;
                p.ys = kw;
                p.heads = kvh;
                p.w = dim; // second weight: bf16 halves dim/2 .. dim (byte offset dim)
                try gpu.dispatch(ctx, "mk_rmsnorm", &.{ wbuf, arenas[0] }, &p, rows * kvh * tg, tg);
                var rp: gpu.Params = .{ .rows = rows, .pos = pos, .x = qo, .xs = qw, .heads = heads, .dim = dim, .rot = dim, .z = 0 };
                try gpu.dispatch(ctx, "mk_rope", &.{ arenas[0], tables }, &rp, rows * heads * (dim / 2), 64);
                rp.x = ko;
                rp.xs = kw;
                rp.heads = kvh;
                try gpu.dispatch(ctx, "mk_rope", &.{ arenas[0], tables }, &rp, rows * kvh * (dim / 2), 64);
                var sp: gpu.Params = .{ .rows = rows, .pos = pos, .x = ko, .xs = kw, .n = kw, .capacity = capacity };
                try gpu.dispatch(ctx, "mk_store", &.{ arenas[0], caches[0][0] }, &sp, rows * kw, 256);
                sp.x = vo;
                try gpu.dispatch(ctx, "mk_store", &.{ arenas[0], caches[0][1] }, &sp, rows * kw, 256);
                // Fused on arena 1.
                var fp: gpu.Params = .{ .rows = rows, .pos = pos, .x = qo, .xs = qw, .y = ko, .ys = kw, .z = vo, .zs = kw, .heads = heads, .kv_heads = kvh, .dim = dim, .rot = dim, .n = 0, .eps = 1e-5, .w = 0, .dtype = 2, .s = dim, .sdtype = 2, .capacity = capacity };
                try gpu.dispatch(ctx, "mk_dec_attn_prep", &.{ wbuf, wbuf, arenas[1], tables, caches[1][0], caches[1][1] }, &fp, rows * (heads + 2 * kvh) * tg, tg);
                try ctx.finish();
                try bitsEqual(arenas[0].floats()[0 .. rows * (qw + kw)], arenas[1].floats()[0 .. rows * (qw + kw)]);
                try bitsEqual(caches[0][0].floats(), caches[1][0].floats());
                try bitsEqual(caches[0][1].floats(), caches[1][1].floats());
            }
        }
    }
}

test "two-stage argmax equals mk_argmax: ties, signed zeros, -inf rows, non-finite sentinel" {
    const ctx = try gpu.open();
    defer ctx.deinit();
    var r = rng(31);
    const n = 128000;
    const rows = 3;
    const groups = 64;
    const buf = try ctx.alloc(rows * n + 2 * rows);
    defer buf.deinit();
    const part = try ctx.alloc(rows * groups * 3);
    defer part.deinit();
    const f = buf.floats();
    for (0..12) |case| {
        for (f[0 .. rows * n]) |*v| v.* = r.random().floatNorm(f32);
        switch (case) {
            1 => for (0..rows) |row| {
                f[row * n + 777] = 9;
                f[row * n + 100000] = 9;
                f[row * n + 5] = 9;
            },
            2 => for (f[0 .. rows * n]) |*v| {
                v.* = if (v.* > 0) @as(f32, 0) else @as(f32, -0.0);
            },
            3 => @memset(f[0 .. rows * n], -std.math.inf(f32)),
            4 => f[n + 64000] = std.math.nan(f32),
            5 => f[2 * n + 3] = std.math.inf(f32),
            6 => for (f[0 .. rows * n]) |*v| {
                v.* = @round(v.* * 2);
            },
            else => {},
        }
        var p: gpu.Params = .{ .rows = rows, .x = 0, .xs = n, .y = rows * n, .ys = 1, .n = n };
        try gpu.dispatch(ctx, "mk_argmax", &.{buf}, &p, rows * 1024, 1024);
        p.y = rows * n + rows;
        p.every = groups;
        p.m = (n + groups - 1) / groups;
        try gpu.dispatch(ctx, "mk_dec_argmax_part", &.{ buf, part }, &p, rows * groups * 256, 256);
        try gpu.dispatch(ctx, "mk_dec_argmax_final", &.{ buf, part }, &p, rows * 64, 64);
        try ctx.finish();
        try bitsEqual(f[rows * n ..][0..rows], f[rows * n + rows ..][0..rows]);
        // CPU: lowest index of the maximum, sentinel on any non-finite value.
        for (0..rows) |row| {
            var best: f32 = -std.math.inf(f32);
            var idx: u32 = 0xffffffff;
            var bad = false;
            for (f[row * n ..][0..n], 0..) |v, i| {
                if (!std.math.isFinite(v)) bad = true;
                if (v > best) {
                    best = v;
                    idx = @intCast(i);
                }
            }
            const want: u32 = if (bad) 0xffffffff else idx;
            try testing.expectEqual(want, @as(u32, @bitCast(f[rows * n + rows + row])));
        }
    }
}

// ---- prefill-mlx (mlx-arith tier) ----
// Bit identity with stock MLX is tools/nano_mlx_ops.py's (it needs MLX); here: the
// kernels compute the product (CPU, float64, loose bound: MLX's order is not the
// reference's), and the multi-matrix launch equals one launch per matrix bit for bit.
test "mlx qmm port: plain and split-K match CPU; mk_mlx_qmm_multi equals one launch per matrix bit for bit" {
    const exec = @import("exec.zig");
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const ctx = try gpu.open();
    defer ctx.deinit();
    var r = rng(77);
    const K: u32 = 256;
    const group: u32 = 64;
    const ns = [_]u32{ 96, 40, 64 };
    // One weight buffer, data 2 bytes off a word boundary like LFM3's: per matrix
    // codes [N, K/2 bytes], bf16 scales and biases [N, K/group].
    var total: usize = 2;
    for (ns) |n| total += n * K / 2 + 2 * (n * K / group) * 2;
    const wbuf = try ctx.alloc((total + 3) / 4);
    defer wbuf.deinit();
    const bytes = wbuf.structs(u8);
    var mats: [3]gpu.Mat = undefined;
    var dense: [3][]f32 = undefined;
    var off: usize = 2;
    var yoff: u32 = 0;
    const M: u32 = 70; // two full 32-row tiles and a ragged one
    for (ns, 0..) |n, j| {
        dense[j] = try a.alloc(f32, n * K);
        const w_off = off;
        const s_off = w_off + n * K / 2;
        const b_off = s_off + (n * K / group) * 2;
        off = b_off + (n * K / group) * 2;
        for (0..n * K / group) |g| {
            std.mem.writeInt(u16, bytes[s_off + 2 * g ..][0..2], bf16(0.01 + 0.05 * r.random().float(f32)), .little);
            std.mem.writeInt(u16, bytes[b_off + 2 * g ..][0..2], bf16(-0.3 + 0.1 * r.random().float(f32)), .little);
        }
        for (0..n * K / 2) |i| bytes[w_off + i] = r.random().int(u8);
        for (0..n * K) |i| {
            const code: u32 = (bytes[w_off + i / 2] >> @intCast((i % 2) * 4)) & 15;
            const g = i / group;
            dense[j][i] = @as(f32, @floatFromInt(code)) * fromBf16(std.mem.readInt(u16, bytes[s_off + 2 * g ..][0..2], .little)) +
                fromBf16(std.mem.readInt(u16, bytes[b_off + 2 * g ..][0..2], .little));
        }
        mats[j] = .{ .w = w_off, .s = s_off, .b = b_off, .m = n, .y = M * K + yoff, .ys = n, .sdtype = 2, .bdtype = 2 };
        yoff += M * n;
    }
    // arena: x [M, K] | one launch per matrix | multi-matrix launch
    const buf = try ctx.alloc(M * K + 2 * yoff);
    defer buf.deinit();
    const splitk = try ctx.alloc(exec.mlx_splitk_words);
    defer splitk.deinit();
    const f = buf.floats();
    for (f[0 .. M * K]) |*v| v.* = r.random().floatNorm(f32);
    // The unsplit kernel directly (at these small shapes MLX itself would split K).
    for (mats) |mt| {
        const p: gpu.Params = .{ .rows = M, .x = 0, .xs = K, .y = mt.y, .ys = mt.ys, .n = K, .m = mt.m, .w = mt.w, .s = mt.s, .b = mt.b, .sdtype = 2, .bdtype = 2, .bits = 4, .group = group, .kind = 1, .dim = K };
        try gpu.dispatch(ctx, "mk_mlx_qmm_t_bf16_g64", &.{ wbuf, wbuf, wbuf, buf, splitk }, &p, ((mt.m + 31) / 32) * ((M + 31) / 32) * 128, 128);
    }
    var x: gpu.ParamsX = .{ .p = .{ .rows = M, .x = 0, .xs = K, .n = K, .group = group }, .count = 3 };
    var tgs: usize = 0;
    for (mats, 0..) |mt, j| {
        x.mat[j] = mt;
        x.mat[j].y += yoff;
        tgs += ((mt.m + 31) / 32) * ((M + 31) / 32);
    }
    try gpu.dispatch(ctx, "mk_mlx_qmm_multi_bf16_g64", &.{ wbuf, buf }, &x, tgs * 128, 128);
    try ctx.finish();
    try bitsEqual(f[M * K ..][0..yoff], f[M * K + yoff ..][0..yoff]);
    for (mats, 0..) |mt, j| for (0..M) |t| for (0..mt.m) |o| {
        var acc: f64 = 0;
        for (0..K) |k| acc += @as(f64, f[t * K + k]) * dense[j][o * K + k];
        try close(acc, f[mt.y + t * mt.m + o], 1e-4);
    };
    // Split K (MLX qmm_t_splitk + gemm_splitk_accum): 40 x 40 tiles give 4 partitions of K.
    const Ms: u32 = 40;
    var p: gpu.Params = .{ .rows = Ms, .x = 0, .xs = K, .y = M * K, .ys = 40, .n = K, .m = 40, .w = mats[1].w, .s = mats[1].s, .b = mats[1].b, .sdtype = 2, .bdtype = 2, .bits = 4, .group = group };
    try testing.expectEqual(@as(u32, 4), try exec.mlxLinear(ctx, .{ wbuf, wbuf, wbuf }, buf, splitk, &p));
    try ctx.finish();
    for (0..Ms) |t| for (0..40) |o| {
        var acc: f64 = 0;
        for (0..K) |k| acc += @as(f64, f[t * K + k]) * dense[1][o * K + k];
        try close(acc, f[M * K + t * 40 + o], 1e-4);
    };
}

// ---- c2-prefill-mlx (prefill, mlx-arith tier) ----
// The restructured kernels of mlx2.metal against the kernels they replace, bit for bit,
// on random and adversarial inputs (signed zeros, subnormals, infinities, NaN, heavy
// cancellation, ragged sizes, weights 2 bytes off a word boundary). Bit identity of
// the replaced kernels with stock MLX is tools/nano_mlx_ops.py's.

/// Random normal values, or (adversarial) a mix of +-0, subnormals, +-inf, NaN,
/// cancelling +-1e30 pairs and ordinary values.
fn c2Fill(r: *std.Random.DefaultPrng, out: []f32, adversarial: bool, scale: f32) void {
    const special = [_]f32{ 0.0, -0.0, std.math.floatTrueMin(f32), -std.math.floatTrueMin(f32), 1e-39, -3e-40, std.math.inf(f32), -std.math.inf(f32), std.math.nan(f32), 1e30, -1e30, 65504.0, -1.0e-30 };
    for (out) |*v| {
        v.* = scale * r.random().floatNorm(f32);
        if (adversarial and r.random().uintLessThan(u32, 8) == 0) v.* = special[r.random().uintLessThan(usize, special.len)];
    }
}

test "c2-prefill-mlx: mk_mlx2_qmm, mk_mlx2_multi and mk_mlx2_glu equal mk_mlx_qmm_t (and mk_binary) bit for bit" {
    const ctx = try gpu.open();
    defer ctx.deinit();
    var r = rng(2026);
    const K: u32 = 256;
    const group: u32 = 64;
    const ns = [_]u32{ 96, 40, 40 }; // the last two are a GLU's gate and up (same width)
    for ([_]bool{ false, true }) |adversarial| {
        var total: usize = 2;
        for (ns) |n| total += n * K / 2 + 2 * (n * K / group) * 2;
        const wbuf = try ctx.alloc((total + 3) / 4);
        defer wbuf.deinit();
        const bytes = wbuf.structs(u8);
        var mats: [3]gpu.Mat = undefined;
        var off: usize = 2; // data 2 bytes off a word boundary, as LFM3's
        const M: u32 = 70; // a full 64-row tile and a ragged one; 40 outputs: 2.5 tiles of 16
        var yoff: u32 = M * K;
        for (ns, 0..) |n, j| {
            const w_off = off;
            const s_off = w_off + n * K / 2;
            const b_off = s_off + (n * K / group) * 2;
            off = b_off + (n * K / group) * 2;
            for (0..n * K / group) |g| {
                var s = bf16(0.01 + 0.05 * r.random().float(f32));
                var b = bf16(-0.3 + 0.1 * r.random().float(f32));
                if (adversarial) switch (g % 9) {
                    0 => {
                        s = 0;
                        b = 0x8000;
                    }, // +0 scale, -0 bias
                    1 => s = 0x0001, // subnormal scale
                    2 => s = bf16(-0.04), // negative scale
                    3 => b = bf16(1e30), // cancelling bias
                    4 => s = 0x7f80, // +inf scale
                    5 => b = 0x7fc0, // NaN bias
                    else => {},
                };
                std.mem.writeInt(u16, bytes[s_off + 2 * g ..][0..2], s, .little);
                std.mem.writeInt(u16, bytes[b_off + 2 * g ..][0..2], b, .little);
            }
            for (0..n * K / 2) |i| bytes[w_off + i] = r.random().int(u8);
            mats[j] = .{ .w = w_off, .s = s_off, .b = b_off, .m = n, .y = yoff, .ys = n, .sdtype = 2, .bdtype = 2 };
            yoff += M * n;
        }
        // arena: x | reference per matrix | mlx2 per matrix | multi | glu reference | glu
        const per = yoff - M * K;
        const buf = try ctx.alloc(M * K + 3 * per + 2 * M * ns[1]);
        defer buf.deinit();
        const splitk = try ctx.alloc(64);
        defer splitk.deinit();
        const f = buf.floats();
        c2Fill(&r, f[0 .. M * K], adversarial, 1);
        for (mats) |mt| {
            var p: gpu.Params = .{ .rows = M, .x = 0, .xs = K, .y = mt.y, .ys = mt.ys, .n = K, .m = mt.m, .w = mt.w, .s = mt.s, .b = mt.b, .sdtype = 2, .bdtype = 2, .bits = 4, .group = group, .kind = 1, .dim = K };
            try gpu.dispatch(ctx, "mk_mlx_qmm_t_bf16_g64", &.{ wbuf, wbuf, wbuf, buf, splitk }, &p, ((mt.m + 31) / 32) * ((M + 31) / 32) * 128, 128);
            p.y += per;
            try gpu.dispatch(ctx, "mk_mlx2_qmm_bf16_g64", &.{ wbuf, wbuf, wbuf, buf }, &p, ((mt.m + 15) / 16) * ((M + 63) / 64) * 64, 64);
        }
        var x: gpu.ParamsX = .{ .p = .{ .rows = M, .x = 0, .xs = K, .n = K, .group = group }, .count = 3 };
        var tgs: usize = 0;
        for (mats, 0..) |mt, j| {
            x.mat[j] = mt;
            x.mat[j].y += 2 * per;
            tgs += ((mt.m + 15) / 16) * ((M + 63) / 64);
        }
        try gpu.dispatch(ctx, "mk_mlx2_multi_bf16_g64", &.{ wbuf, buf }, &x, tgs * 64, 64);
        // GLU: silu(gate) * up through mk_binary on the reference products, and fused.
        const g0 = M * K + 3 * per;
        const bp: gpu.Params = .{ .rows = M, .x = mats[1].y, .xs = ns[1], .y = mats[2].y, .ys = ns[1], .z = g0, .zs = ns[1], .n = ns[1], .every = 1, .kind = 1, .act_a = 1, .act_b = 0 };
        try gpu.dispatch(ctx, "mk_binary", &.{buf}, &bp, M * ns[1], 256);
        var gx: gpu.ParamsX = .{ .p = .{ .rows = M, .x = 0, .xs = K, .n = K, .group = group, .y = g0 + M * ns[1], .ys = ns[1] }, .count = 2, .act_a = 1, .act_b = 0, .kind = 1 };
        gx.mat[0] = mats[1];
        gx.mat[1] = mats[2];
        try gpu.dispatch(ctx, "mk_mlx2_glu_bf16_g64", &.{ wbuf, buf }, &gx, ((ns[1] + 15) / 16) * ((M + 63) / 64) * 64, 64);
        try ctx.finish();
        try bitsEqual(f[M * K ..][0..per], f[M * K + per ..][0..per]);
        try bitsEqual(f[M * K ..][0..per], f[M * K + 2 * per ..][0..per]);
        try bitsEqual(f[g0..][0 .. M * ns[1]], f[g0 + M * ns[1] ..][0 .. M * ns[1]]);
        if (!adversarial) for (f[M * K ..][0..per]) |v| try testing.expect(std.math.isFinite(v));
    }
}

test "c2-prefill-mlx: mk_mlx2_attention[_gated] equals mk_mlx_attention[_gated] bit for bit" {
    const ctx = try gpu.open();
    defer ctx.deinit();
    var r = rng(4242);
    // (T, KL, window, capacity): ragged, a later chunk, sliding windows in stock's key layout, ring wrap.
    for ([_][4]u32{ .{ 70, 70, 0, 70 }, .{ 40, 300, 0, 300 }, .{ 9, 9, 0, 9 }, .{ 64, 64, 256, 319 }, .{ 100, 700, 256, 355 }, .{ 300, 300, 256, 555 } }) |c| {
        for ([_]bool{ false, true }) |adversarial| {
            const T = c[0];
            const KL = c[1];
            const cap = c[3];
            const qw: u32 = 16 * 128;
            const kw: u32 = 4 * 128;
            const Kc = try ctx.alloc(cap * kw);
            defer Kc.deinit();
            const Vc = try ctx.alloc(cap * kw);
            defer Vc.deinit();
            // arena: q | gate | out | out2 | gated | gated2
            const buf = try ctx.alloc(T * qw + T * 16 + 4 * T * qw);
            defer buf.deinit();
            const f = buf.floats();
            c2Fill(&r, f[0 .. T * qw + T * 16], adversarial, 2);
            for (0..KL) |t| {
                const slot = t % cap;
                c2Fill(&r, Kc.floats()[slot * kw ..][0..kw], adversarial, 2);
                c2Fill(&r, Vc.floats()[slot * kw ..][0..kw], adversarial, 1);
            }
            const o = T * qw + T * 16;
            var p: gpu.Params = .{ .rows = T, .pos = KL - T, .x = 0, .xs = qw, .ys = qw, .heads = 16, .kv_heads = 4, .dim = 128, .window = c[2], .capacity = cap, .scale = 0.08838834764831845, .z = T * qw, .zs = 16, .act_b = 2 };
            const tgs = ((T + 31) / 32) * 16 * 128;
            for ([_][:0]const u8{ "mk_mlx_attention", "mk_mlx2_attention", "mk_mlx_attention_gated", "mk_mlx2_attention_gated" }, 0..) |name, k| {
                p.y = o + @as(u32, @intCast(k)) * T * qw;
                try gpu.dispatch(ctx, name, &.{ buf, Kc, Vc }, &p, tgs, 128);
            }
            try ctx.finish();
            try bitsEqual(f[o..][0 .. T * qw], f[o + T * qw ..][0 .. T * qw]);
            try bitsEqual(f[o + 2 * T * qw ..][0 .. T * qw], f[o + 3 * T * qw ..][0 .. T * qw]);
        }
    }
}

test "c2-prefill-mlx: mk_gated_conv_rows2 equals mk_gated_conv_rows bit for bit" {
    const ctx = try gpu.open();
    defer ctx.deinit();
    var r = rng(99);
    const C = 64;
    for ([_]u32{ 4, 7 }) |taps| for ([_]bool{ false, true }) |adversarial| {
        const rows = 5;
        const cap = taps - 1 + rows;
        const cw = try ctx.alloc(C * taps / 2 + 1);
        defer cw.deinit();
        const halves = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(cw.floats()));
        for (halves) |*h| h.* = bf16(r.random().floatNorm(f32));
        if (adversarial) {
            halves[0] = 0x8000; // -0
            halves[1] = 0x0001; // subnormal
        }
        var outs: [2][]f32 = undefined;
        var arena = std.heap.ArenaAllocator.init(testing.allocator);
        defer arena.deinit();
        const src = try arena.allocator().alloc(f32, 4 * 3 * rows * C);
        c2Fill(&r, src, adversarial, 1);
        for (0..2) |mode| {
            const ring = try ctx.alloc(cap * C);
            defer ring.deinit();
            const buf = try ctx.alloc(4 * rows * C);
            defer buf.deinit();
            outs[mode] = try arena.allocator().alloc(f32, 4 * rows * C);
            // Four batches of 5 rows from position 0: the first taps - 1 positions read
            // zeros before the start, later batches wrap the ring.
            for (0..4) |batch| {
                @memcpy(buf.floats()[0 .. 3 * rows * C], src[batch * 3 * rows * C ..][0 .. 3 * rows * C]);
                const p: gpu.Params = .{ .rows = rows, .pos = @intCast(batch * rows), .x = 0, .xs = C, .y = rows * C, .ys = C, .z = 2 * rows * C, .zs = C, .m = 3 * rows * C, .every = C, .n = C, .taps = taps, .capacity = cap, .kind = 1, .act_b = 1, .dtype = 2 };
                try gpu.dispatch(ctx, "mk_gated_conv_store", &.{ ring, buf }, &p, rows * C, 256);
                try gpu.dispatch(ctx, if (mode == 0) "mk_gated_conv_rows" else "mk_gated_conv_rows2", &.{ ring, cw, buf }, &p, rows * C, 256);
                try ctx.finish();
                @memcpy(outs[mode][batch * rows * C ..][0 .. rows * C], buf.floats()[3 * rows * C ..][0 .. rows * C]);
            }
        }
        try bitsEqual(outs[0], outs[1]);
    };
}

// ---- climb 2, exact prefill ----

const exact2 = @import("exact2.zig");

/// An adversarial float: signed zeros, subnormals, tiny normals, infinities, NaN, huge.
fn c2Special(r: *std.Random.DefaultPrng) f32 {
    const v = [_]f32{ 0.0, -0.0, std.math.inf(f32), -std.math.inf(f32), std.math.nan(f32), 1e30, -1e30, 1e-40, -1e-40, 3e38, -3e38 };
    return v[r.random().uintLessThan(usize, v.len)];
}

test "exact prefill (climb 2): matrix-unit 4-bit linear (mk_x2_prep + mk_x2mm_q4) equals the one-row reference bit for bit" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const ctx = try gpu.open();
    defer ctx.deinit();
    var r = rng(2026);
    // (m, n, group, scale dtype): ragged rows and a partial 32-segment step (n 96),
    // LFM3's 2048 / group 64, group 16 and 128, all three scale dtypes.
    for ([_][4]u32{ .{ 13, 96, 32, 2 }, .{ 37, 2048, 64, 2 }, .{ 40, 512, 16, 1 }, .{ 21, 1536, 128, 0 }, .{ 70, 7680, 64, 2 } }) |shape| {
        const m = shape[0];
        const n = shape[1];
        const group = shape[2];
        const sdt = shape[3];
        const esz: usize = if (sdt == 0) 4 else 2;
        const code_bytes = @as(usize, m) * n / 2;
        const groups = @as(usize, m) * n / group;
        // Codes 2 bytes off a word boundary (as LFM3's); f32 scales word-aligned.
        const s_off: usize = if (sdt == 0) (2 + code_bytes + 3) / 4 * 4 else 2 + code_bytes;
        const b_off = s_off + groups * esz;
        const wbuf = try ctx.alloc((b_off + groups * esz + 3) / 4 + 1);
        defer wbuf.deinit();
        const bytes = std.mem.sliceAsBytes(wbuf.floats());
        r.random().bytes(bytes[2 .. 2 + code_bytes]);
        // All-zero half-words (all-zero code quads) on every fifth row, one row of zero codes.
        for (0..m) |row| {
            const rb = bytes[2 + row * n / 2 ..][0 .. n / 2];
            if (row == 3) @memset(rb, 0);
            if (row % 5 == 0) {
                var i: usize = 0;
                while (i < rb.len) : (i += 2) if (r.random().boolean()) {
                    rb[i] = 0;
                    rb[i + 1] = 0;
                };
            }
        }
        for (0..groups) |g| {
            const sv: f32 = if (g % 11 == 0) 0 else 0.01 + 0.05 * r.random().float(f32);
            const bv: f32 = switch (g % 7) {
                0 => -0.0,
                1 => 0.0,
                else => -0.3 + 0.1 * r.random().float(f32),
            };
            for ([_]f32{ sv, bv }, [_]usize{ s_off, b_off }) |v, off| switch (sdt) {
                0 => std.mem.writeInt(u32, bytes[off + g * 4 ..][0..4], @bitCast(v), .little),
                1 => std.mem.writeInt(u16, bytes[off + g * 2 ..][0..2], @bitCast(@as(f16, @floatCast(v))), .little),
                else => std.mem.writeInt(u16, bytes[off + g * 2 ..][0..2], bf16(v), .little),
            };
        }
        const T = 45; // two 32-token tiles, the second partial
        const row0 = 2;
        const rows = T - row0;
        const buf = try ctx.alloc(T * n + 2 * T * m);
        defer buf.deinit();
        const f = buf.floats();
        const prep = try ctx.alloc(exact2.prepLayout(rows, n).words);
        defer prep.deinit();
        // Pass 0: no tiny inputs (every tile on the matrix units); pass 1: tiny rows in the
        // second token tile only (it takes the scalar fallback, the first does not).
        for (0..2) |pass| {
            for (0..T) |t| {
                const kind = t % 8;
                for (f[t * n ..][0..n], 0..) |*v, c| v.* = switch (kind) {
                    1 => ([_]f32{ 0.0, -0.0, 1.0, -1.0 })[r.random().uintLessThan(usize, 4)],
                    2 => -@abs(r.random().floatNorm(f32)) - if (c % 3 == 0) @as(f32, 0) else 1e-3,
                    3 => if (pass == 1 and t >= row0 + 32)
                        (if (r.random().boolean()) @as(f32, 1) else -1) * std.math.ldexp(1 + r.random().float(f32), -100 - @as(i32, @intCast(r.random().uintLessThan(u32, 30))))
                    else
                        r.random().floatNorm(f32),
                    4 => if (r.random().uintLessThan(u32, 16) == 0) c2Special(&r) else r.random().floatNorm(f32),
                    5 => if (c % 2 == 0) 1e4 * r.random().floatNorm(f32) else -f[t * n + c - 1],
                    6 => 1e35 * r.random().floatNorm(f32),
                    else => r.random().floatNorm(f32),
                };
            }
            const ref = T * n;
            const got = T * n + T * m;
            @memset(f[ref..][0 .. 2 * T * m], 0);
            for (row0..T) |t| {
                var p: gpu.Params = .{ .rows = 1, .row0 = @intCast(t), .xs = n, .y = @intCast(ref), .ys = m, .n = n, .m = m, .bits = 4, .group = group, .w = 2, .s = s_off, .b = b_off, .sdtype = sdt, .bdtype = sdt };
                try gpu.dispatch(ctx, "mk_linear_q4_r1_t1", &.{ wbuf, wbuf, wbuf, buf }, &p, m * 32, 32);
            }
            const p: gpu.Params = .{ .rows = rows, .row0 = row0, .xs = n, .y = @intCast(got), .ys = m, .n = n, .m = m, .bits = 4, .group = group, .w = 2, .s = s_off, .b = b_off, .sdtype = sdt, .bdtype = sdt };
            for ([_]bool{ false, true }) |half_codes| {
                @memset(f[got..][0 .. T * m], 0);
                var ph = p;
                try exact2.encodeLinear(ctx, .{ wbuf, wbuf, wbuf }, buf, prep, &ph, true, half_codes);
                try ctx.finish();
                const words = std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(f));
                try testing.expectEqualSlices(u32, words[ref + row0 * m ..][0 .. rows * m], words[got + row0 * m ..][0 .. rows * m]);
            }
            // The fallback flag marks exactly the tiny rows.
            const flags = prep.structs(u32)[exact2.prepLayout(rows, n).flags..][0..rows];
            for (flags, row0..) |fl, t| try testing.expectEqual(@as(u32, @intFromBool(pass == 1 and t % 8 == 3 and t >= row0 + 32)), fl);
        }
    }
}

test "exact prefill (climb 2): batched exact attention equals mk_attention and mk_attention_gated bit for bit" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const ctx = try gpu.open();
    defer ctx.deinit();
    var r = rng(4096);
    // (heads, kv heads, dim, window, cached positions before the batch, batch rows):
    // LFM3's full and sliding shapes, every group size and head-dim class, a wrapping ring.
    for ([_][6]u32{ .{ 16, 4, 128, 0, 300, 45 }, .{ 16, 4, 128, 37, 100, 45 }, .{ 16, 4, 128, 256, 0, 300 }, .{ 4, 2, 16, 5, 0, 19 }, .{ 8, 1, 64, 0, 0, 33 }, .{ 4, 4, 32, 9, 50, 20 }, .{ 2, 1, 256, 0, 10, 9 }, .{ 4, 1, 40, 0, 3, 17 } }) |shape| {
        const heads = shape[0];
        const kvh = shape[1];
        const dim = shape[2];
        const window = shape[3];
        const pos0 = shape[4];
        const T = shape[5];
        const row0 = 1;
        const rows = T - row0;
        const capacity: u32 = if (window == 0) pos0 + T else window - 1 + T;
        const span: u32 = if (window == 0) capacity else @min(window, capacity);
        const K = try ctx.alloc(capacity * kvh * dim);
        defer K.deinit();
        const V = try ctx.alloc(capacity * kvh * dim);
        defer V.deinit();
        const qw = heads * dim;
        const gate = T * qw;
        const out = gate + T * heads;
        const buf = try ctx.alloc(out + 4 * T * qw);
        defer buf.deinit();
        const f = buf.floats();
        for ([_]u32{ 7, rows }) |chunk| {
            const S = try ctx.alloc(chunk * heads * span);
            defer S.deinit();
            const Fb = try ctx.alloc(chunk * heads * span);
            defer Fb.deinit();
            const ML = try ctx.alloc(chunk * heads * 16);
            defer ML.deinit();
            // Kinds: random; adversarial values; equal keys with zero and -0 queries.
            for (0..3) |kind| {
                const first = (pos0 + T) -| capacity;
                for (first..pos0 + T) |t| {
                    const slot = t % capacity;
                    for (K.floats()[slot * kvh * dim ..][0 .. kvh * dim], V.floats()[slot * kvh * dim ..][0 .. kvh * dim], 0..) |*k, *v, i| {
                        k.* = 2 * r.random().floatNorm(f32);
                        v.* = r.random().floatNorm(f32);
                        if (kind == 1 and r.random().uintLessThan(u32, 40) == 0) k.* = c2Special(&r);
                        if (kind == 1 and r.random().uintLessThan(u32, 40) == 0) v.* = c2Special(&r);
                        if (kind == 2) k.* = if (i % 2 == 0) 0.5 else -0.0;
                    }
                }
                for (f[0 .. T * qw + T * heads], 0..) |*v, i| {
                    v.* = 2 * r.random().floatNorm(f32);
                    if (kind == 1 and r.random().uintLessThan(u32, 60) == 0) v.* = c2Special(&r);
                    if (kind == 2 and i < T * qw and (i / qw) % 3 == 0) v.* = if (i % 2 == 0) 0.0 else -0.0;
                }
                @memset(f[out..][0 .. 4 * T * qw], 0);
                var p: gpu.Params = .{ .rows = rows, .row0 = row0, .pos = pos0, .x = 0, .xs = qw, .ys = qw, .heads = heads, .kv_heads = kvh, .dim = dim, .window = window, .capacity = capacity, .scale = 0.088388, .z = gate, .zs = heads, .act_b = 2, .every = span };
                p.y = out;
                try gpu.dispatch(ctx, "mk_attention", &.{ buf, K, V }, &p, rows * heads * 256, 256);
                p.y = out + 2 * T * qw;
                try gpu.dispatch(ctx, "mk_attention_gated", &.{ buf, K, V }, &p, rows * heads * 256, 256);
                p.y = out + T * qw;
                try exact2.encodeAttention(ctx, buf, K, V, .{ S, Fb, ML }, &p, chunk);
                p.y = out + 3 * T * qw;
                p.flags = exact2.att_gated;
                try exact2.encodeAttention(ctx, buf, K, V, .{ S, Fb, ML }, &p, chunk);
                try ctx.finish();
                const lo = out + row0 * qw;
                try bitsEqual(f[lo..][0 .. rows * qw], f[lo + T * qw ..][0 .. rows * qw]);
                try bitsEqual(f[lo + 2 * T * qw ..][0 .. rows * qw], f[lo + 3 * T * qw ..][0 .. rows * qw]);
            }
        }
    }
}

test "relative attention matches CPU with denominator sink, distance bias, and window" {
    const ctx = try gpu.open();
    defer ctx.deinit();
    const arena = try ctx.alloc(80);
    defer arena.deinit();
    const keys = try ctx.alloc(24);
    defer keys.deinit();
    const values = try ctx.alloc(24);
    defer values.deinit();
    const f = arena.floats();
    for (0..2) |row| for (0..2) |head| for (0..4) |d| {
        f[row * 8 + head * 4 + d] = @as(f32, @floatFromInt((row * 5 + head * 3 + d * 2) % 7)) * 0.25 - 0.5;
    };
    for (0..2) |row| for (0..2) |head| for (0..3) |distance| {
        const code: i32 = @intCast((row + head * 2 + distance) % 5);
        f[16 + row * 6 + head * 3 + distance] = @as(f32, @floatFromInt(code - 2)) * 0.2;
    };
    for (0..4) |i| f[32 + i] = @as(f32, @floatFromInt(i)) * 0.3 - 0.4;

    for ([_]struct { window: u32, capacity: u32 }{ .{ .window = 0, .capacity = 6 }, .{ .window = 2, .capacity = 3 } }) |case| {
        @memset(keys.floats(), 0);
        @memset(values.floats(), 0);
        const fill_start: u32 = if (case.window == 0) 0 else 3;
        for (fill_start..6) |position| {
            const slot = position % case.capacity;
            for (0..4) |d| {
                const kcode: i32 = @intCast((position * 3 + d * 2) % 9);
                const vcode: i32 = @intCast((position * 5 + d * 4) % 11);
                keys.floats()[slot * 4 + d] = @as(f32, @floatFromInt(kcode - 4)) * 0.15;
                values.floats()[slot * 4 + d] = @as(f32, @floatFromInt(vcode - 5)) * 0.2;
            }
        }
        const out: u32 = if (case.window == 0) 40 else 56;
        @memset(f[out..][0..16], 0);
        const p: gpu.Params = .{ .rows = 2, .pos = 4, .x = 0, .xs = 8, .y = out, .ys = 8, .z = 16, .zs = 6, .s = 32, .every = 2, .n = 4, .m = 3, .heads = 2, .kv_heads = 1, .dim = 4, .window = case.window, .capacity = case.capacity, .scale = 0.5 };
        try gpu.dispatch(ctx, "mk_relative_attention", &.{ arena, keys, values }, &p, 2 * 2 * 32, 32);
        try ctx.finish();
        var expected_split: [16]f32 = undefined;
        @memcpy(&expected_split, f[out..][0..16]);
        const parts = try ctx.alloc(2 * 2 * 3 * (4 + 2));
        defer parts.deinit();
        var split = p;
        split.rows = 1;
        split.row0 = 1;
        split.taps = 3; // also exercises an empty partition for the two-key window
        try gpu.dispatch(ctx, "mk_relative_split_keys", &.{ arena, keys, values, parts }, &split, 2 * 3 * 32, 32);
        try gpu.dispatch(ctx, "mk_relative_split_merge", &.{ arena, parts }, &split, 2 * 32, 32);
        try ctx.finish();
        for (expected_split[8..], f[out + 8 ..][0..8]) |expected, actual| try close(expected, actual, 1e-5);
        split.row0 = 0;
        split.rows = 2;
        try gpu.dispatch(ctx, "mk_relative_split_keys", &.{ arena, keys, values, parts }, &split, 2 * 2 * 3 * 32, 32);
        try gpu.dispatch(ctx, "mk_relative_split_merge", &.{ arena, parts }, &split, 2 * 2 * 32, 32);
        try ctx.finish();
        for (expected_split, f[out..][0..16]) |expected, actual| try close(expected, actual, 1e-5);
        for (0..2) |row| for (0..2) |head| {
            const position: u32 = 4 + @as(u32, @intCast(row));
            const first: u32 = if (case.window != 0 and position + 1 > case.window) position + 1 - case.window else 0;
            var max_logit: f64 = f[32 + row * 2 + head];
            var logits: [6]f64 = undefined;
            var count: usize = 0;
            for (first..position + 1) |t| {
                var dot: f64 = 0;
                for (0..4) |d| dot += @as(f64, f[row * 8 + head * 4 + d]) * keys.floats()[(t % case.capacity) * 4 + d];
                const distance = position - @as(u32, @intCast(t));
                const bias: f64 = if (distance < 3) f[16 + row * 6 + head * 3 + distance] else 0;
                const score = dot * 0.5 + bias;
                logits[count] = score;
                max_logit = @max(max_logit, score);
                count += 1;
            }
            var denominator = @exp(@as(f64, f[32 + row * 2 + head]) - max_logit);
            for (logits[0..count]) |score| denominator += @exp(score - max_logit);
            for (0..4) |d| {
                var expected: f64 = 0;
                count = 0;
                for (first..position + 1) |t| {
                    var dot: f64 = 0;
                    for (0..4) |j| dot += @as(f64, f[row * 8 + head * 4 + j]) * keys.floats()[(t % case.capacity) * 4 + j];
                    const distance = position - @as(u32, @intCast(t));
                    const bias: f64 = if (distance < 3) f[16 + row * 6 + head * 3 + distance] else 0;
                    expected += @exp(dot * 0.5 + bias - max_logit) * values.floats()[(t % case.capacity) * 4 + d];
                    count += 1;
                }
                try close(expected / denominator, f[out + row * 8 + head * 4 + d], 1e-5);
            }
        };
    }
}

test "tiled relative attention handles window wrap and a partial query tile" {
    const ctx = try gpu.open();
    defer ctx.deinit();
    const rows = 35;
    const row0 = 1;
    const heads = 2;
    const dim = 128;
    const stride = heads * dim;
    const pos = 38;
    const extent = 13;
    const seq_end = pos + row0 + rows;
    const bias_off = (rows + row0) * stride * 3;
    const sink_off = bias_off + (rows + row0) * heads * extent;
    const packed_off = sink_off + (rows + row0) * heads;
    const arena = try ctx.alloc(packed_off + (rows + row0) * heads * extent);
    defer arena.deinit();
    const f = arena.floats();
    for (f[0 .. (rows + row0) * stride], 0..) |*v, i| {
        v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 11)) - 5)) * 0.125;
    }
    for (f[bias_off..packed_off], 0..) |*v, i| {
        v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 17)) - 8)) * 0.0625;
    }
    // The same bias as 16-bit words, each row's at the start of its own words.
    for (0..rows + row0) |r| {
        const src = f[bias_off + r * heads * extent ..][0 .. heads * extent];
        const dst = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(f[packed_off + r * heads * extent ..][0 .. heads * extent]));
        for (src, dst[0..src.len]) |v, *h| h.* = @intCast(@as(u32, @bitCast(v)) >> 16);
    }
    for ([_]u32{ 0, 21 }) |window| {
        const capacity = if (window == 0) seq_end else window + rows - 1;
        const keys = try ctx.alloc(capacity * dim);
        defer keys.deinit();
        const values = try ctx.alloc(capacity * dim);
        defer values.deinit();
        for (seq_end - capacity..seq_end) |t| for (0..dim) |d| {
            const i = t % capacity * dim + d;
            keys.floats()[i] = @as(f32, @floatFromInt(@as(i32, @intCast((t * 7 + d * 3) % 13)) - 6)) * 0.0625;
            values.floats()[i] = @as(f32, @floatFromInt(@as(i32, @intCast((t * 5 + d * 2) % 19)) - 9)) * 0.0625;
        };
        const out_off = (rows + row0) * stride;
        var p: gpu.Params = .{
            .rows = rows,
            .row0 = row0,
            .pos = pos,
            .x = 0,
            .xs = stride,
            .y = out_off,
            .ys = stride,
            .z = bias_off,
            .zs = heads * extent,
            .s = sink_off,
            .every = heads,
            .m = extent,
            .heads = heads,
            .kv_heads = 1,
            .dim = dim,
            .window = window,
            .capacity = capacity,
            .scale = 0.0883883476,
        };
        try gpu.dispatch(ctx, "mk_relative_attention", &.{ arena, keys, values }, &p, heads * rows * 32, 32);
        p.y += out_off;
        @memset(f[p.y..][0..stride], -7);
        try gpu.dispatch(ctx, "mk_relative_attention_prefill", &.{ arena, keys, values }, &p, 2 * heads * 128, 128);
        try ctx.finish();
        for (f[p.y..][0..stride]) |v| try std.testing.expectEqual(@as(f32, -7), v);
        const first = row0 * stride;
        for (f[out_off + first ..][0 .. rows * stride], f[p.y + first ..][0 .. rows * stride]) |expected, actual| {
            try close(expected, actual, 0.0003);
        }

        // The same tiles in stripes of keys, loaded from the 16-bit mirrors (padded
        // with their first 16 rows, which the wrapped window's tiles read): one
        // stripe, uneven stripes, and more stripes than a row tile has tiles.
        const half_keys = try ctx.alloc((capacity + 16) * dim / 2);
        defer half_keys.deinit();
        const half_values = try ctx.alloc((capacity + 16) * dim / 2);
        defer half_values.deinit();
        for ([_][2]@TypeOf(keys){ .{ keys, half_keys }, .{ values, half_values } }) |pair| {
            const half = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(pair[1].floats()));
            for (pair[0].floats(), half[0 .. capacity * dim]) |v, *h| {
                try std.testing.expectEqual(@as(u32, 0), @as(u32, @bitCast(v)) & 0xffff);
                h.* = @intCast(@as(u32, @bitCast(v)) >> 16);
            }
            @memcpy(half[capacity * dim ..][0 .. 16 * dim], half[0 .. 16 * dim]);
        }
        const tiled = try std.testing.allocator.dupe(f32, f[p.y + first ..][0 .. rows * stride]);
        defer std.testing.allocator.free(tiled);
        for ([_]u32{ 1, 3, 16 }) |taps| {
            const records = try ctx.alloc(rows * heads * taps * (dim + 2));
            defer records.deinit();
            p.taps = taps;
            @memset(f[p.y..][0 .. (rows + row0) * stride], -7);
            try gpu.dispatch(ctx, "mk_relative_prefill_stripes", &.{ arena, half_keys, half_values, records }, &p, 2 * heads * taps * 128, 128);
            try gpu.dispatch(ctx, "mk_relative_prefill_merge", &.{ arena, records }, &p, rows * heads * 128, 128);
            try ctx.finish();
            for (f[p.y..][0..stride]) |v| try std.testing.expectEqual(@as(f32, -7), v);
            for (tiled, f[p.y + first ..][0 .. rows * stride]) |expected, actual| try close(expected, actual, 0.0001);
        }

        // The reference's staged tiles off the same mirrors: the tiled kernel's bits on an
        // unwindowed cache; on the wrapped window its tiles start at position 0, not at the
        // window's first key.
        @memset(f[p.y..][0 .. (rows + row0) * stride], -7);
        try gpu.dispatch(ctx, "mk_relative_prefill_tiles", &.{ arena, half_keys, half_values }, &p, 2 * heads * 128, 128);
        try ctx.finish();
        for (f[p.y..][0..stride]) |v| try std.testing.expectEqual(@as(f32, -7), v);
        if (window == 0) {
            try std.testing.expectEqualSlices(f32, tiled, f[p.y + first ..][0 .. rows * stride]);
        } else for (tiled, f[p.y + first ..][0 .. rows * stride]) |expected, actual| try close(expected, actual, 0.0001);
        // The bias read as 16-bit words gives the same bits.
        const unpacked = try std.testing.allocator.dupe(f32, f[p.y + first ..][0 .. rows * stride]);
        defer std.testing.allocator.free(unpacked);
        @memset(f[p.y..][0 .. (rows + row0) * stride], -7);
        p.z = packed_off;
        p.flags = gpu.flag_bias16;
        try gpu.dispatch(ctx, "mk_relative_prefill_tiles", &.{ arena, half_keys, half_values }, &p, 2 * heads * 128, 128);
        try ctx.finish();
        try std.testing.expectEqualSlices(f32, unpacked, f[p.y + first ..][0 .. rows * stride]);
        p.z = bias_off;
        p.flags = 0;

        const parts = try ctx.alloc(heads * 3 * (dim + 2));
        defer parts.deinit();
        p.rows = 1;
        p.row0 = 33;
        p.taps = 3;
        try gpu.dispatch(ctx, "mk_relative_split_keys", &.{ arena, keys, values, parts }, &p, heads * p.taps * 32, 32);
        try ctx.finish();
        var before: [heads * 3 * (dim + 2)]f32 = undefined;
        @memcpy(&before, parts.floats()[0..before.len]);
        try gpu.dispatch(ctx, "mk_relative_split_keys4", &.{ arena, keys, values, parts }, &p, heads * p.taps * 128, 128);
        try ctx.finish();
        try std.testing.expectEqualSlices(f32, &before, parts.floats()[0..before.len]);
    }
}

test "the packed distance bias holds the tiled projection's bfloat16 values" {
    const ctx = try gpu.open();
    defer ctx.deinit();
    const rows = 8;
    const row0 = 4;
    const heads = 3;
    const extent = 7;
    const taps = 5; // a causal prefix: distances beyond the last query position are not written
    const x_off = 0;
    const out_off = (rows + row0) * heads * 16;
    const packed_off = out_off + (rows + row0) * heads * extent;
    const arena = try ctx.alloc(packed_off + (rows + row0) * heads * extent);
    defer arena.deinit();
    const f = arena.floats();
    for (f[0..out_off], 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i * 7 % 23)) - 11)) * 0.03125;
    @memset(f[out_off..], -7);
    const weights = try ctx.alloc(16 * extent / 2 + 1);
    defer weights.deinit();
    const w16 = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(weights.floats()));
    for (w16[0 .. 16 * extent], 0..) |*h, i| {
        const v: f32 = @as(f32, @floatFromInt(@as(i32, @intCast(i * 5 % 29)) - 14)) * 0.0078125;
        h.* = @intCast(@as(u32, @bitCast(v)) >> 16);
    }
    var p: gpu.Params = .{ .rows = rows, .row0 = row0, .x = x_off, .xs = heads * 16, .y = out_off, .ys = heads * extent, .n = heads * extent, .m = extent, .dim = 16, .dtype = 2, .taps = taps, .flags = gpu.flag_round_bf16 };
    try gpu.dispatch(ctx, "mk_grouped_project_bf16x4", &.{ arena, weights }, &p, rows / 4 * heads * taps, 256);
    p.y = packed_off;
    try gpu.dispatch(ctx, "mk_grouped_project_bf16x4_pack", &.{ arena, weights }, &p, rows / 4 * heads * taps, 256);
    try ctx.finish();
    var nonzero: usize = 0;
    for (0..rows + row0) |r| {
        const plain = f[out_off + r * heads * extent ..][0 .. heads * extent];
        const halves = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(f[packed_off + r * heads * extent ..][0 .. heads * extent]));
        for (plain, 0..) |v, i| {
            const written = r >= row0 and i % extent < taps;
            if (!written) {
                try std.testing.expectEqual(@as(f32, -7), v);
                continue;
            }
            try std.testing.expectEqual(@as(u32, 0), @as(u32, @bitCast(v)) & 0xffff);
            try std.testing.expectEqual(@as(u16, @intCast(@as(u32, @bitCast(v)) >> 16)), halves[i]);
            nonzero += @intFromBool(v != 0);
        }
    }
    try std.testing.expect(nonzero > rows * heads * taps / 2);
}

test "eight distances a thread give the tiled distance bias's bits, plain and packed" {
    const ctx = try gpu.open();
    defer ctx.deinit();
    const rows = 8;
    const row0 = 2;
    const heads = 3;
    const extent = 24;
    const out_off = (rows + row0) * heads * 16;
    const region = (rows + row0) * heads * extent;
    const arena = try ctx.alloc(out_off + 4 * region);
    defer arena.deinit();
    const f = arena.floats();
    for (f[0..out_off], 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i * 7 % 23)) - 11)) * 0.03125;
    const weights = try ctx.alloc(16 * extent / 2);
    defer weights.deinit();
    const w16 = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(weights.floats()));
    for (w16[0 .. 16 * extent], 0..) |*h, i| {
        const v: f32 = @as(f32, @floatFromInt(@as(i32, @intCast(i * 5 % 29)) - 14)) * 0.0078125;
        h.* = @intCast(@as(u32, @bitCast(v)) >> 16);
    }
    // A full extent, and causal prefixes that end inside and at the end of a block of eight.
    for ([_]u32{ 24, 13, 16, 1 }) |taps| {
        @memset(f[out_off..], -7);
        var p: gpu.Params = .{ .rows = rows, .row0 = row0, .x = 0, .xs = heads * 16, .y = out_off, .ys = heads * extent, .n = heads * extent, .m = extent, .dim = 16, .dtype = 2, .taps = taps, .flags = gpu.flag_round_bf16 };
        const kernels = [_][:0]const u8{ "mk_grouped_project_bf16x4", "mk_grouped_project_bf16d8", "mk_grouped_project_bf16x4_pack", "mk_grouped_project_bf16d8_pack" };
        for (kernels, 0..) |kernel, k| {
            p.y = out_off + @as(u32, @intCast(k)) * region;
            const threads: usize = if (k % 2 == 0) rows / 4 * heads * taps else rows / 2 * heads * ((taps + 7) / 8);
            try gpu.dispatch(ctx, kernel, &.{ arena, weights }, &p, threads, 256);
        }
        try ctx.finish();
        try std.testing.expectEqualSlices(f32, f[out_off..][0..region], f[out_off + region ..][0..region]);
        try std.testing.expectEqualSlices(f32, f[out_off + 2 * region ..][0..region], f[out_off + 3 * region ..][0..region]);
        try std.testing.expect(f[out_off + row0 * heads * extent] != -7);
    }
}

test "striped relative attention matches the reference over 16-bit K and V, a wrapped window and uneven stripes" {
    const ctx = try gpu.open();
    defer ctx.deinit();
    const heads = 6;
    const kv_heads = 2;
    const dim = 128;
    const stride = heads * dim;
    const width = kv_heads * dim;
    const extent = 9;
    const row0 = 2;
    const pos = 700;
    const end = pos + row0 + 1;
    const bias_off = (row0 + 1) * stride * 3;
    const sink_off = bias_off + (row0 + 1) * heads * extent;
    const arena = try ctx.alloc(sink_off + (row0 + 1) * heads);
    defer arena.deinit();
    const f = arena.floats();
    for (f[0 .. (row0 + 1) * stride], 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i * 5 % 23)) - 11)) * 0.0625;
    for (f[bias_off..sink_off], 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 17)) - 8)) * 0.125;
    for (f[sink_off..], 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 5)) - 2)) * 0.5;
    const out_off = (row0 + 1) * stride;
    for ([_][2]u32{ .{ 0, 3 }, .{ 0, 2 }, .{ 300, 2 }, .{ 300, 7 }, .{ 1, 1 } }) |case| {
        const window = case[0];
        const capacity: u32 = if (window == 0) end else window + 40;
        const keys = try ctx.alloc(capacity * width);
        defer keys.deinit();
        const values = try ctx.alloc(capacity * width);
        defer values.deinit();
        const half_keys = try ctx.alloc((capacity + 16) * width / 2);
        defer half_keys.deinit();
        const half_values = try ctx.alloc((capacity + 16) * width / 2);
        defer half_values.deinit();
        // Stored through the engine's own kernels, a row at a time, so the mirror
        // is checked as the float cache's upper halves.
        var store: gpu.Params = .{ .rows = 1, .x = 0, .xs = width, .n = width, .capacity = capacity };
        const row = try ctx.alloc(width);
        defer row.deinit();
        for ([_][2]@TypeOf(keys){ .{ keys, half_keys }, .{ values, half_values } }, 0..) |pair, which| {
            for (end - @min(end, capacity)..end) |t| {
                for (row.floats(), 0..) |*v, d| v.* = @as(f32, @floatFromInt(@as(i32, @intCast((t * (7 - 2 * which) + d * 3) % (13 + 6 * which))) - 6)) * 0.0625;
                store.pos = @intCast(t);
                try gpu.dispatch(ctx, "mk_store", &.{ row, pair[0] }, &store, width, 256);
                try gpu.dispatch(ctx, "mk_pack_bf16", &.{ row, pair[1] }, &store, width, 256);
                try ctx.finish();
            }
            const half = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(pair[1].floats()));
            for (pair[0].floats(), half[0 .. capacity * width]) |v, h| try std.testing.expectEqual(@as(u32, @bitCast(v)), @as(u32, h) << 16);
            try std.testing.expectEqualSlices(u16, half[0 .. 16 * width], half[capacity * width ..][0 .. 16 * width]);
        }
        var p: gpu.Params = .{ .rows = 1, .row0 = row0, .pos = pos, .x = 0, .xs = stride, .y = out_off, .ys = stride, .z = bias_off, .zs = heads * extent, .s = sink_off, .every = heads, .m = extent, .heads = heads, .kv_heads = kv_heads, .dim = dim, .window = window, .capacity = capacity, .scale = 0.0883883476 };
        try gpu.dispatch(ctx, "mk_relative_attention", &.{ arena, keys, values }, &p, heads * 32, 32);
        p.y += out_off;
        p.taps = case[1];
        const parts = try ctx.alloc(heads * p.taps * 130);
        defer parts.deinit();
        @memset(f[p.y..][0 .. (row0 + 1) * stride], -7);
        try gpu.dispatch(ctx, "mk_relative_long_keys", &.{ arena, half_keys, half_values, parts }, &p, kv_heads * p.taps * 512, 512);
        try gpu.dispatch(ctx, "mk_relative_long_merge", &.{ arena, parts }, &p, heads * 128, 128);
        try ctx.finish();
        for (f[p.y..][0 .. row0 * stride]) |v| try std.testing.expectEqual(@as(f32, -7), v);
        for (f[out_off + row0 * stride ..][0..stride], f[p.y + row0 * stride ..][0..stride]) |expected, actual| try close(expected, actual, 1e-5);
    }
}

test "route top-k uses stable ties, corrected ranking, and raw-score normalization" {
    const ctx = try gpu.open();
    defer ctx.deinit();
    const arena = try ctx.alloc(256);
    defer arena.deinit();
    const correction = try ctx.alloc(128);
    defer correction.deinit();
    const f = arena.floats();
    const bias = correction.floats();
    const p: gpu.Params = .{ .rows = 1, .x = 0, .xs = 128, .y = 128, .ys = 6, .n = 128, .m = 3, .s = 0, .eps = 1e-20, .scale = 8 };

    @memset(f[0..128], -10);
    @memset(bias, 0);
    f[0] = 0;
    f[1] = 1;
    f[2] = -1;
    f[3] = -2;
    bias[0] = 1.0;
    bias[1] = 0.0;
    bias[2] = 1.3;
    try gpu.dispatch(ctx, "mk_route_topk", &.{ arena, correction }, &p, 32, 256);
    try ctx.finish();
    try std.testing.expectEqualSlices(f32, &.{ 2, 0, 1 }, f[128..131]);
    const score0: f64 = 0.5;
    const score1: f64 = 1.0 / (1.0 + @exp(-1.0));
    const score2: f64 = 1.0 / (1.0 + @exp(1.0));
    const score_sum = score0 + score1 + score2;
    try close(score2 / score_sum * 8, f[131], 1e-6);
    try close(score0 / score_sum * 8, f[132], 1e-6);
    try close(score1 / score_sum * 8, f[133], 1e-6);

    @memset(f[0..128], 0);
    @memset(bias, 0);
    try gpu.dispatch(ctx, "mk_route_topk", &.{ arena, correction }, &p, 32, 256);
    try ctx.finish();
    try std.testing.expectEqualSlices(f32, &.{ 0, 1, 2 }, f[128..131]);
    try close(8.0 / 3.0, f[131], 1e-6);
    try close(8.0 / 3.0, f[132], 1e-6);
    try close(8.0 / 3.0, f[133], 1e-6);
}

test "vector BF16 decode handles strided nonzero rows" {
    const ctx = try gpu.open();
    defer ctx.deinit();
    const n = 256;
    const m = 8;
    const xs = n + 4;
    const ys = m + 4;
    const x = 4;
    const y = x + 2 * xs;
    const arena = try ctx.alloc(y + 2 * ys);
    defer arena.deinit();
    const w = try ctx.alloc(2 + m * n / 2);
    defer w.deinit();
    const halves = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(w.floats()))[4..];
    const f = arena.floats();
    @memset(f, -9);
    var r = rng(0x18c0);
    for (f[x + xs ..][0..n]) |*v| v.* = 2 * r.random().float(f32) - 1;
    for (halves) |*v| v.* = bf16(2 * r.random().float(f32) - 1);
    const params: gpu.Params = .{ .x = x, .xs = xs, .y = y, .ys = ys, .w = 8, .row0 = 1, .rows = 1, .m = m, .n = n };
    try gpu.dispatch(ctx, "mk_bf16_linear_4x1_vec", &.{ w, arena }, &params, m / 4 * 32, 128);
    try ctx.finish();
    for (0..m) |j| {
        var expected: f64 = 0;
        for (0..n) |k| expected += @as(f64, f[x + xs + k]) * fromBf16(halves[j * n + k]);
        try testing.expect(std.math.isFinite(f[y + ys + j]));
        try close(expected, f[y + ys + j], 2e-6);
    }
    try testing.expectEqual(@as(f32, -9), f[y]);
    try testing.expectEqual(@as(f32, -9), f[y + ys + m]);
}

test "BF16 prefill matrix and vector tiles respect strides and row bounds" {
    const ctx = try gpu.open();
    defer ctx.deinit();
    const n = 128;
    const m = 64;
    const xs = n + 4;
    const ys = m + 4;
    const x = 4;
    const y = x + 37 * xs;
    const arena = try ctx.alloc(y + 37 * ys);
    defer arena.deinit();
    const w = try ctx.alloc(2 + m * n / 2);
    defer w.deinit();
    const halves = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(w.floats()))[4..];
    const f = arena.floats();
    var r = rng(0x478e);
    for (f[x..y]) |*v| v.* = @as(f32, @floatFromInt(r.random().intRangeAtMost(i32, -7, 7))) * 0.125;
    for (halves) |*v| v.* = bf16(@as(f32, @floatFromInt(r.random().intRangeAtMost(i32, -7, 7))) * 0.125);
    const cases = [_]struct { kernel: [:0]const u8, rows: u32, groups: usize }{
        .{ .kernel = "mk_bf16_prefill_matrix16", .rows = 35, .groups = 3 },
        .{ .kernel = "mk_bf16_prefill_matrix32", .rows = 35, .groups = 2 },
        .{ .kernel = "mk_bf16_linear_4x8_full_vec", .rows = 32, .groups = m / 4 },
    };
    for (cases) |case| {
        @memset(f[y..], -99);
        const params: gpu.Params = .{ .x = x, .xs = xs, .y = y, .ys = ys, .w = 8, .row0 = 1, .rows = case.rows, .m = m, .n = n };
        try gpu.dispatch(ctx, case.kernel, &.{ w, arena }, &params, case.groups * 128, 128);
        try ctx.finish();
        for (1..case.rows + 1) |t| {
            for (0..m) |j| {
                var expected: f32 = 0;
                for (0..n) |k| expected += f[x + t * xs + k] * fromBf16(halves[j * n + k]);
                try testing.expectEqual(expected, f[y + t * ys + j]);
            }
            for (f[y + t * ys + m ..][0 .. ys - m]) |value| try testing.expectEqual(@as(f32, -99), value);
        }
        for (f[y..][0..ys]) |value| try testing.expectEqual(@as(f32, -99), value);
        for (f[y + (case.rows + 1) * ys ..]) |value| try testing.expectEqual(@as(f32, -99), value);
    }
}

test "Inkling L2 clipping matches the threshold formula" {
    const ctx = try gpu.open();
    defer ctx.deinit();
    const buf = try ctx.alloc(32);
    defer buf.deinit();
    const f = buf.floats();
    @memcpy(f[0..8], &[_]f32{ 3, 4, 0, 0, 0.5, -0.5, 0.5, -0.5 });
    const p: gpu.Params = .{ .rows = 1, .x = 0, .xs = 8, .z = 16, .zs = 8, .n = 4, .heads = 2, .eps = 2.0 };
    try gpu.dispatch(ctx, "mk_l2_clip", &.{ buf, buf }, &p, 2 * 256, 256);
    try ctx.finish();
    const factor: f64 = 2.0 / (5.0 + 1e-6);
    for (0..4) |i| try close(@as(f64, f[i]) * factor, f[16 + i], 1e-6);
    for (0..4) |i| try close(f[4 + i], f[20 + i], 1e-6);
}

test "Inkling scaled L2 clipping scales before measuring the norm" {
    const ctx = try gpu.open();
    defer ctx.deinit();
    const buf = try ctx.alloc(32);
    defer buf.deinit();
    const scale = try ctx.alloc(8);
    defer scale.deinit();
    const f = buf.floats();
    @memcpy(f[0..8], &[_]f32{ 3, 4, 0, 0, 0.5, -0.5, 0.5, -0.5 });
    @memcpy(scale.floats(), &[_]f32{ 2, 1, 0.5, 1, 1, 2, 1, 0.5 });
    const p: gpu.Params = .{ .rows = 1, .x = 0, .xs = 8, .z = 16, .zs = 8, .n = 4, .heads = 2, .eps = 2.0, .w = 0, .dtype = 0, .flags = gpu.flag_has_weight };
    try gpu.dispatch(ctx, "mk_l2_clip", &.{ buf, scale }, &p, 2 * 256, 256);
    try ctx.finish();
    const factor: f64 = 2.0 / (@sqrt(@as(f64, 52)) + 1e-6);
    for (0..4) |i| try close((&[_]f64{ 6, 4, 0, 0 })[i] * factor, f[16 + i], 1e-6);
    for (0..4) |i| try close((&[_]f64{ 0.5, -1, 0.5, -0.25 })[i], f[20 + i], 1e-6);
}

test "Inkling short convolution matches causal conv plus residual normalization" {
    const ctx = try gpu.open();
    defer ctx.deinit();
    const C = 3;
    const taps = 3;
    const T = 5;
    const capacity = taps - 1 + T;
    const ring = try ctx.alloc(capacity * C);
    defer ring.deinit();
    @memset(ring.floats(), std.math.nan(f32));
    const w = try ctx.alloc(C * taps);
    defer w.deinit();
    @memcpy(w.floats(), &[_]f32{ 0.5, -0.25, 0.75, -0.5, 0.125, 0.25, 1, -1, 0.5 });
    const buf = try ctx.alloc(2 * T * C);
    defer buf.deinit();
    const f = buf.floats();
    var inputs: [T * C]f32 = undefined;
    var residual: [T * C]f32 = undefined;
    for (0..T * C) |i| {
        inputs[i] = @as(f32, @floatFromInt(i)) / 7.0 - 0.75;
        residual[i] = 0.25 - @as(f32, @floatFromInt(i)) / 19.0;
    }
    @memcpy(f[0 .. T * C], &inputs);
    @memcpy(f[T * C .. 2 * T * C], &residual);
    var p: gpu.Params = .{ .rows = T, .pos = 0, .x = 0, .xs = C, .n = C, .capacity = capacity };
    try gpu.dispatch(ctx, "mk_store", &.{ buf, ring }, &p, T * C, 32);
    p = .{ .rows = T, .pos = 0, .x = T * C, .xs = C, .z = 0, .zs = C, .n = C, .taps = taps, .capacity = capacity, .scale = 0.5 };
    try gpu.dispatch(ctx, "mk_inkling_short_conv", &.{ ring, w, buf }, &p, T * C, 32);
    try ctx.finish();
    for (0..T) |t| for (0..C) |c| {
        var sum: f64 = @floatCast(residual[t * C + c]);
        for (0..taps) |k| {
            const q = @as(i64, @intCast(t)) - taps + 1 + @as(i64, @intCast(k));
            if (q >= 0) sum += @as(f64, w.floats()[c * taps + k]) * inputs[@as(usize, @intCast(q)) * C + c];
        }
        try close(sum / 2.0, f[t * C + c], 1e-5);
    };
}

test "Inkling dynamic convolution matches per-head taps, static taps, and reversed history" {
    const ctx = try gpu.open();
    defer ctx.deinit();
    const C = 4;
    const heads = 2;
    const taps = 3;
    const T = 4;
    const capacity = taps - 1 + T;
    const ring = try ctx.alloc(capacity * C);
    defer ring.deinit();
    @memset(ring.floats(), std.math.nan(f32));
    const w = try ctx.alloc(taps * C);
    defer w.deinit();
    for (w.floats(), 0..) |*x, i| x.* = @as(f32, @floatFromInt(i + 1)) / 20.0 - 0.2;
    const buf = try ctx.alloc(2 * T * C + T * heads * taps);
    defer buf.deinit();
    const f = buf.floats();
    var inputs: [T * C]f32 = undefined;
    var dynamic: [T * heads * taps]f32 = undefined;
    var residual: [T * C]f32 = undefined;
    for (0..T * C) |i| {
        inputs[i] = @as(f32, @floatFromInt(i)) / 11.0 - 0.4;
        residual[i] = 0.1 - @as(f32, @floatFromInt(i)) / 37.0;
    }
    for (0..T * heads * taps) |i| dynamic[i] = @as(f32, @floatFromInt(i + 2)) / 29.0 - 0.3;
    @memcpy(f[0 .. T * C], &inputs);
    @memcpy(f[T * C .. T * C + T * heads * taps], &dynamic);
    @memcpy(f[T * C + T * heads * taps .. 2 * T * C + T * heads * taps], &residual);
    var p: gpu.Params = .{ .rows = T, .pos = 0, .x = 0, .xs = C, .n = C, .capacity = capacity };
    try gpu.dispatch(ctx, "mk_store", &.{ buf, ring }, &p, T * C, 32);
    p = .{ .rows = T, .pos = 0, .x = T * C, .xs = heads * taps, .y = T * C + T * heads * taps, .ys = C, .z = 0, .zs = C, .n = C, .heads = heads, .taps = taps, .capacity = capacity, .scale = 1.0 / @sqrt(7.0) };
    try gpu.dispatch(ctx, "mk_inkling_dynamic_conv", &.{ ring, w, buf }, &p, T * C, 32);
    try ctx.finish();
    for (0..T) |t| for (0..C) |c| {
        const head = c / (C / heads);
        var sum: f64 = @floatCast(residual[t * C + c]);
        for (0..taps) |k| {
            const q = @as(i64, @intCast(t)) - @as(i64, @intCast(k));
            if (q >= 0) sum += @as(f64, inputs[@as(usize, @intCast(q)) * C + c]) * (w.floats()[k * C + c] + dynamic[t * heads * taps + head * taps + k]);
        }
        try close(sum / @sqrt(7.0), f[t * C + c], 1e-5);
    };
}

test "ring-stepped short convolutions give the reference kernels' bits on a wrapped ring" {
    const ctx = try gpu.open();
    defer ctx.deinit();
    const C = 4;
    const heads = 2;
    const taps = 4;
    const rows = 6;
    const row0 = 1;
    const capacity = 8;
    const ring = try ctx.alloc(capacity * C);
    defer ring.deinit();
    for (ring.floats(), 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i * 5 % 13)) - 6)) * 0.0625;
    // Short: one weight per (channel, tap). Dynamic: one static weight per (tap, channel).
    const w = try ctx.alloc(C * taps);
    defer w.deinit();
    for (w.floats(), 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i * 3 % 11)) - 5)) * 0.125;
    const T = rows + row0;
    const residual_off = 0;
    const dynamic_off = T * C;
    const out_off = dynamic_off + T * heads * taps;
    const buf = try ctx.alloc(out_off + 2 * T * C);
    defer buf.deinit();
    const f = buf.floats();
    for (f[0..out_off], 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i * 7 % 17)) - 8)) * 0.03125;
    // Position 0 (taps before the sequence read zeros), then positions whose taps wrap the ring.
    for ([_]u32{ 0, 13 }) |pos| {
        for ([_][2][:0]const u8{ .{ "mk_inkling_short_conv", "mk_inkling_short_conv_ring" }, .{ "mk_inkling_dynamic_conv", "mk_inkling_dynamic_conv_ring" } }, 0..) |pair, kind| {
            for (pair, 0..) |kernel, which| {
                @memset(f[out_off + which * T * C ..][0 .. T * C], -7);
                var p: gpu.Params = if (kind == 0)
                    .{ .rows = rows, .row0 = row0, .pos = pos, .x = residual_off, .xs = C, .z = out_off + @as(u32, @intCast(which)) * T * C, .zs = C, .n = C, .taps = taps, .capacity = capacity, .scale = 0.4472136, .flags = 1 }
                else
                    .{ .rows = rows, .row0 = row0, .pos = pos, .x = dynamic_off, .xs = heads * taps, .y = residual_off, .ys = C, .z = out_off + @as(u32, @intCast(which)) * T * C, .zs = C, .n = C, .heads = heads, .taps = taps, .capacity = capacity, .scale = 0.3333333, .flags = 1 };
                try gpu.dispatch(ctx, kernel, &.{ ring, w, buf }, &p, rows * C, 32);
            }
            try ctx.finish();
            const reference = f[out_off..][0 .. T * C];
            for (reference[0 .. row0 * C]) |v| try std.testing.expectEqual(@as(f32, -7), v);
            for (reference[row0 * C ..]) |v| try std.testing.expect(v != -7 and std.math.isFinite(v));
            try std.testing.expectEqualSlices(f32, reference, f[out_off + T * C ..][0 .. T * C]);
        }
    }
}

test "Inkling message gate merge matches controller formula" {
    const ctx = try gpu.open();
    defer ctx.deinit();
    const H = 4;
    const buf = try ctx.alloc(5 * H);
    defer buf.deinit();
    const f = buf.floats();
    @memcpy(f[0..H], &[_]f32{ -1.0, -0.25, 0.5, 1.25 });
    @memcpy(f[H .. 2 * H], &[_]f32{ 0.5, -0.75, 1.0, -1.5 });
    @memcpy(f[2 * H .. 4 * H], &[_]f32{ -2.0, -0.5, 0.0, 0.75, 1.5, 0.25, -1.0, 2.0 });
    const p: gpu.Params = .{ .rows = 1, .x = 0, .xs = H, .y = H, .ys = H, .z = 2 * H, .zs = 2 * H, .w = 4 * H, .every = H, .n = H };
    try gpu.dispatch(ctx, "mk_inkling_message_merge", &.{buf}, &p, H, 32);
    try ctx.finish();
    for (0..H) |i| {
        const forget = 2.0 / (1.0 + @exp(-2.0 * @as(f64, f[2 * H + i]))) - 1.0;
        const gain = 2.0 / (1.0 + @exp(-2.0 * @as(f64, f[3 * H + i]))) - 1.0;
        const expected = (1.0 - forget) * @as(f64, f[i]) + gain * @as(f64, f[H + i]);
        try close(expected, f[4 * H + i], 1e-6);
    }
}

test "packed experts decode both formats and combine selected routes" {
    const ctx = try gpu.open();
    defer ctx.deinit();
    const arena = try ctx.alloc(224);
    defer arena.deinit();
    const w = try ctx.alloc(2 * 64 * 32 / 4);
    defer w.deinit();
    const scales = try ctx.alloc(2 * 64 * 2 / 4);
    defer scales.deinit();
    const amax = try ctx.alloc(2);
    defer amax.deinit();
    const denominator = try ctx.alloc(1);
    defer denominator.deinit();
    @memcpy(amax.floats(), &[_]f32{ 1, 4 });
    denominator.floats()[0] = 2;

    const f = arena.floats();
    @memset(f, 0);
    f[32] = 2;
    f[33] = 1;
    f[48] = 1;
    f[49] = 0;
    f[50] = 0.25;
    f[51] = 0.75;
    const bytes = std.mem.sliceAsBytes(w.floats());
    const sb = std.mem.sliceAsBytes(scales.floats());
    for ([_]u32{ 0, 1 }) |nv| {
        @memset(bytes, 0);
        @memset(sb, if (nv == 1) 0x38 else 128);
        for (0..2) |expert| for (0..64) |j| {
            const gate = j % 2 == 0;
            if (nv == 1) {
                // g: [1, -0.5]; u: [1.5, 2]. Scale by 0.5 / 2 per expert.
                bytes[(expert * 64 + j) * 16] = if (gate) 0x92 else 0x43;
            } else {
                // The same values after E8M0 scaling. Exercise signed and
                // subnormal E4M3 in otherwise zero input columns.
                const base = (expert * 64 + j) * 32;
                bytes[base] = if (gate) 0x30 else 0x34;
                bytes[base + 1] = if (gate) 0xa8 else 0x38;
                bytes[base + 2] = 0x81;
            }
        };
        var p: gpu.ExpertParams = .{ .rows = 1, .row0 = 1, .x = 0, .xs = 32, .routes = 44, .rs = 4, .y = 64, .ys = 64, .k = 32, .n = 32, .experts = 2, .top_k = 2, .nvfp4 = nv, .gate_cap = 4, .up_cap = 25 };
        try gpu.dispatch(ctx, "mk_expert_gate_up", &.{ arena, w, scales, amax, denominator }, &p, 64, 32);
        try ctx.finish();
        var expected: [2]f64 = undefined;
        for (0..2) |slot| {
            const factor: f64 = if (nv == 0) 1 else if (slot == 0) 2 else 0.5;
            const g = 1.5 * factor;
            const u = 5.0 * factor;
            const gate_cap = 4 * (2 / (1 + @exp(-2 * g / 4)) - 1);
            const up_cap = 25 * (2 / (1 + @exp(-2 * u / 25)) - 1);
            expected[slot] = gate_cap / (1 + @exp(-g)) * up_cap;
            for (0..32) |j| try close(expected[slot], f[128 + slot * 32 + j], 2e-5);
        }

        if (nv == 1) {
            @memset(f[128..192], 0);
            try gpu.dispatch(ctx, "mk_expert_gate_up_dot8", &.{ arena, w, scales, amax, denominator }, &p, 32 * 32, 256);
            try ctx.finish();
            for (0..2) |slot| for (0..32) |j| try close(expected[slot], f[128 + slot * 32 + j], 2e-5);
        }

        @memset(bytes, 0);
        for (0..2) |i| {
            if (nv == 1) bytes[i * 16] = 0x02 else bytes[i * 32] = 0x30;
        }
        p.x = 64;
        p.xs = 64;
        p.y = 200;
        p.ys = 1;
        p.n = 1;
        try gpu.dispatch(ctx, "mk_expert_down", &.{ arena, w, scales, amax, denominator }, &p, 1, 32);
        try ctx.finish();
        const high: f64 = if (nv == 1) 2 else 1;
        const low: f64 = if (nv == 1) 0.5 else 1;
        try close(expected[0] * high * 0.25 + expected[1] * low * 0.75, f[201], 2e-5);
        try std.testing.expectEqual(@as(f32, 0), f[200]);
        if (nv == 1) {
            p.n = 4;
            p.ys = 4;
            @memset(f[200..208], 0);
            @memset(bytes[0..128], 0);
            for (0..2) |expert| for (0..4) |column| {
                bytes[(expert * 4 + column) * 16] = @as(u8, @intCast(column)) + 2;
            };
            try gpu.dispatch(ctx, "mk_expert_down_dot8", &.{ arena, w, scales, amax, denominator }, &p, 256, 256);
            try ctx.finish();
            const combined = expected[0] * high * 0.25 + expected[1] * low * 0.75;
            for ([_]f64{ 1, 1.5, 2, 3 }, f[204..208]) |factor, actual| try close(combined * factor, actual, 8e-5);
            try std.testing.expectEqualSlices(f32, &.{ 0, 0, 0, 0 }, f[200..204]);
        }
    }
}

test "route lists built from segments equal the end-to-end scan's" {
    const ctx = try gpu.open();
    defer ctx.deinit();
    const experts = 7;
    const top_k = 3;
    const row0 = 2;
    // Segments of one block of 32, a last segment that is short, and segments past the end.
    for ([_]u32{ 300, 11, 1 }) |rows| {
        const total = rows * top_k;
        const arena = try ctx.alloc((rows + row0) * 2 * top_k);
        defer arena.deinit();
        for (0..rows + row0) |r| for (0..top_k) |s| {
            arena.floats()[r * 2 * top_k + s] = @floatFromInt((r * 5 + s * 3 + r / 7) % experts);
        };
        const words = experts * (total + 1 + 32);
        const scan = try ctx.alloc(words);
        defer scan.deinit();
        const split = try ctx.alloc(words);
        defer split.deinit();
        @memset(scan.structs(u32), 0xffffffff);
        @memset(split.structs(u32), 0xffffffff);
        var p: gpu.ExpertParams = .{ .rows = rows, .row0 = row0, .routes = 0, .rs = 2 * top_k, .experts = experts, .top_k = top_k };
        try gpu.dispatch(ctx, "mk_expert_row_lists_simd", &.{ arena, scan }, &p, experts * 32, 128);
        try gpu.dispatch(ctx, "mk_expert_row_counts", &.{ arena, split }, &p, experts * 32 * 32, 128);
        try gpu.dispatch(ctx, "mk_expert_row_fill", &.{ arena, split }, &p, experts * 32 * 32, 128);
        try ctx.finish();
        var listed: usize = 0;
        for (0..experts) |e| {
            const a = scan.structs(u32)[e * (total + 1) ..][0 .. total + 1];
            const b = split.structs(u32)[e * (total + 1) ..][0 .. total + 1];
            try std.testing.expectEqualSlices(u32, a[0 .. a[0] + 1], b[0 .. a[0] + 1]);
            listed += a[0];
        }
        try std.testing.expectEqual(@as(usize, total), listed);
    }
}

test "Inkling split expert tiles cover full blocks and tails without writing unused routes" {
    const ctx = try gpu.open();
    defer ctx.deinit();
    const rows = 192;
    const k = 64;
    const n = 32;
    const arena = try ctx.alloc((rows + 1) * k);
    defer arena.deinit();
    const weights = try ctx.alloc(n * k / 8);
    defer weights.deinit();
    const scales = try ctx.alloc(n * k / 64);
    defer scales.deinit();
    const scale = try ctx.alloc(1);
    defer scale.deinit();
    const routes = try ctx.alloc(rows + 1);
    defer routes.deinit();
    const partial = try ctx.alloc(rows * n);
    defer partial.deinit();
    scale.floats()[0] = 1;
    const bytes = std.mem.sliceAsBytes(weights.floats());
    @memset(bytes, 0);
    @memset(std.mem.sliceAsBytes(scales.floats()), 0x38);
    for (0..n) |i| bytes[i * k / 2] = if (i % 2 == 0) 0x02 else 0x0b; // 1 or -1.5
    @memset(arena.floats(), 0);
    for (0..rows) |i| arena.floats()[(i + 1) * k] = @floatFromInt(i + 1);
    const list = std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(routes.floats()));
    for (0..rows) |i| list[i + 1] = @intCast(rows - 1 - i);
    const p: gpu.ExpertParams = .{ .rows = rows, .row0 = 1, .xs = k, .k = k, .n = n, .experts = 1, .top_k = 1, .nvfp4 = 1, .round_bf16 = 1 };
    for ([_]usize{ 0, 8, 12, 20, 32, 37, 48, 63, 64, 81, 97, 128, 133, 192 }) |count| {
        list[0] = @intCast(count);
        @memset(partial.floats(), -999);
        try gpu.dispatch(ctx, "mk_expert_block_down_nv", &.{ arena, weights, scales, scale, scale, routes, partial }, &p, 4 * 128, 128);
        try ctx.finish();
        for (0..rows) |r| for (0..n) |c| {
            const x0: f32 = @floatFromInt(r + 1);
            const dot = x0 * (if (c % 2 == 0) @as(f32, 1) else -1.5);
            const expected = if (r < rows - count) -999 else fromBf16(bf16(dot));
            try testing.expectEqual(expected, partial.floats()[r * n + c]);
        };
    }
}

test "LoopCD fixed and adaptive contrast kernels match FP64 CPU oracle" {
    const ctx = try gpu.open();
    defer ctx.deinit();
    var prng = rng(42);
    const r = prng.random();

    const rows: u32 = 4;
    const row0: u32 = 1;
    const total_rows: u32 = row0 + rows + 1;
    const n: u32 = 600;
    const xs: u32 = n + 7;
    const ys: u32 = n + 11;
    const zs: u32 = n + 15;
    const strong_off: u32 = 0;
    const weak_off: u32 = total_rows * xs;
    const out_off: u32 = weak_off + total_rows * ys;
    const arena = try ctx.alloc(out_off + total_rows * zs);
    defer arena.deinit();
    const af = arena.floats();

    for (0..total_rows) |row_i| {
        for (0..n) |c| {
            af[strong_off + row_i * xs + c] = fromBf16(bf16(0.5 * r.floatNorm(f32)));
            af[weak_off + row_i * ys + c] = fromBf16(bf16(0.5 * r.floatNorm(f32)));
        }
    }
    // Row 1 (row0+0): tied top-1 max -> p1 == p2 -> w = omega.
    af[strong_off + (row0 + 0) * xs + 3] = 4.5;
    af[strong_off + (row0 + 0) * xs + 411] = 4.5;
    // Row 2 (row0+1): peaked confident distribution -> w ~ 0.
    for (0..n) |c| af[strong_off + (row0 + 1) * xs + c] = -12.0;
    af[strong_off + (row0 + 1) * xs + 17] = 10.0;
    af[strong_off + (row0 + 1) * xs + 299] = -10.0;
    // Row 3 (row0+2): non-finite logit ignored cleanly by top-2/softmax.
    af[strong_off + (row0 + 2) * xs + 5] = std.math.inf(f32);
    af[strong_off + (row0 + 2) * xs + 7] = std.math.nan(f32);

    // 1. Fixed omega=0 must be bit-exact (sentinel rows untouched).
    @memset(af[out_off..][0 .. total_rows * zs], -9.0);
    var p: gpu.Params = .{
        .rows = rows,
        .row0 = row0,
        .x = strong_off,
        .xs = xs,
        .y = weak_off,
        .ys = ys,
        .z = out_off,
        .zs = zs,
        .n = n,
        .scale = 0.0,
        .flags = gpu.flag_round_bf16,
    };
    try gpu.dispatch(ctx, "mk_loopcd_contrast_fixed", &.{arena}, &p, rows * n, 256);
    try ctx.finish();
    for (0..n) |c| {
        try testing.expectEqual(@as(f32, -9.0), af[out_off + 0 * zs + c]);
        try testing.expectEqual(@as(f32, -9.0), af[out_off + (row0 + rows) * zs + c]);
        for (row0..row0 + rows) |row_i| {
            try testing.expectEqual(@as(u32, @bitCast(af[strong_off + row_i * xs + c])), @as(u32, @bitCast(af[out_off + row_i * zs + c])));
        }
    }

    // 2. Fixed omega=0.75 without and with BF16 rounding.
    p.scale = 0.75;
    p.flags = 0;
    try gpu.dispatch(ctx, "mk_loopcd_contrast_fixed", &.{arena}, &p, rows * n, 256);
    try ctx.finish();
    for (row0..row0 + rows) |row_i| for (0..n) |c| {
        const s = af[strong_off + row_i * xs + c];
        const w = af[weak_off + row_i * ys + c];
        if (!std.math.isFinite(s)) continue;
        const expected = @as(f64, s) + 0.75 * (@as(f64, s) - @as(f64, w));
        try close(expected, af[out_off + row_i * zs + c], 1e-5);
    };

    // 3. Adaptive omega=1.2 vs FP64 CPU oracle across tied, peaked, non-finite, and random rows.
    p.scale = 1.2;
    p.flags = 0;
    @memset(af[out_off..][0 .. total_rows * zs], -9.0);
    try gpu.dispatch(ctx, "mk_loopcd_contrast_adaptive", &.{arena}, &p, rows * 256, 256);
    try ctx.finish();
    for (row0..row0 + rows) |row_i| {
        var m1: f32 = -std.math.inf(f32);
        var m2: f32 = -std.math.inf(f32);
        for (0..n) |c| {
            const v = af[strong_off + row_i * xs + c];
            if (!std.math.isFinite(v)) continue;
            if (v >= m1) {
                m2 = m1;
                m1 = v;
            } else if (v > m2) {
                m2 = v;
            }
        }
        var z: f64 = 0;
        for (0..n) |c| {
            const v = af[strong_off + row_i * xs + c];
            if (std.math.isFinite(v)) z += @exp(@as(f64, v - m1));
        }
        const p1 = 1.0 / z;
        const p2 = if (std.math.isFinite(m2)) @exp(@as(f64, m2 - m1)) / z else 0.0;
        const gap = std.math.clamp(p1 - p2, 0.0, 1.0);
        const weight = 1.2 * (1.0 - gap);
        if (row_i == row0 + 0) try testing.expectApproxEqRel(@as(f64, 1.2), weight, 1e-6);
        if (row_i == row0 + 1) try testing.expectApproxEqAbs(@as(f64, 0.0), weight, 1e-6);
        for (0..n) |c| {
            const s = af[strong_off + row_i * xs + c];
            const wk = af[weak_off + row_i * ys + c];
            if (!std.math.isFinite(s)) continue;
            const expected = @as(f64, s) + weight * (@as(f64, s) - @as(f64, wk));
            try close(expected, af[out_off + row_i * zs + c], 2e-5);
        }
    }

    // 4. n=1 adaptive edge case (gap == 1 => w == 0).
    var p1_cfg = p;
    p1_cfg.rows = 1;
    p1_cfg.row0 = 0;
    p1_cfg.n = 1;
    af[strong_off + 0] = 3.25;
    af[weak_off + 0] = -1.5;
    try gpu.dispatch(ctx, "mk_loopcd_contrast_adaptive", &.{arena}, &p1_cfg, 256, 256);
    try ctx.finish();
    try testing.expectEqual(@as(f32, 3.25), af[out_off + 0]);

    // 5. In-place out == strong matches out-of-place bit-for-bit (fixed and adaptive).
    var p_inp = p;
    p_inp.scale = 0.85;
    p_inp.flags = 0;
    p_inp.z = out_off;
    p_inp.zs = zs;
    const ref_fixed = try testing.allocator.alloc(f32, rows * n);
    defer testing.allocator.free(ref_fixed);
    const ref_adapt = try testing.allocator.alloc(f32, rows * n);
    defer testing.allocator.free(ref_adapt);
    try gpu.dispatch(ctx, "mk_loopcd_contrast_fixed", &.{arena}, &p_inp, rows * n, 256);
    try ctx.finish();
    for (0..rows) |r_i| @memcpy(ref_fixed[r_i * n ..][0..n], af[out_off + (row0 + r_i) * zs ..][0..n]);
    try gpu.dispatch(ctx, "mk_loopcd_contrast_adaptive", &.{arena}, &p_inp, rows * 256, 256);
    try ctx.finish();
    for (0..rows) |r_i| @memcpy(ref_adapt[r_i * n ..][0..n], af[out_off + (row0 + r_i) * zs ..][0..n]);

    const strong_saved = try testing.allocator.alloc(f32, rows * n);
    defer testing.allocator.free(strong_saved);
    for (0..rows) |r_i| @memcpy(strong_saved[r_i * n ..][0..n], af[strong_off + (row0 + r_i) * xs ..][0..n]);

    p_inp.z = strong_off;
    p_inp.zs = xs;
    try gpu.dispatch(ctx, "mk_loopcd_contrast_fixed", &.{arena}, &p_inp, rows * n, 256);
    try ctx.finish();
    for (0..rows) |r_i| for (0..n) |c| {
        try testing.expectEqual(@as(u32, @bitCast(ref_fixed[r_i * n + c])), @as(u32, @bitCast(af[strong_off + (row0 + r_i) * xs + c])));
        af[strong_off + (row0 + r_i) * xs + c] = strong_saved[r_i * n + c];
    };
    try gpu.dispatch(ctx, "mk_loopcd_contrast_adaptive", &.{arena}, &p_inp, rows * 256, 256);
    try ctx.finish();
    for (0..rows) |r_i| for (0..n) |c| {
        try testing.expectEqual(@as(u32, @bitCast(ref_adapt[r_i * n + c])), @as(u32, @bitCast(af[strong_off + (row0 + r_i) * xs + c])));
    };
}

test "Fused 4x2 head softcap LoopCD (fixed & dual) and parallel 2-pass adaptive contrast" {
    const ctx = try gpu.open();
    defer ctx.deinit();
    const inkling_plan = @import("inkling_plan.zig");

    var prng = rng(44);
    const r = prng.random();
    const n: u32 = 256;
    const m: u32 = 4099; // non-multiple of 4 and large enough to span 64 groups
    const rows: u32 = 2;
    const scale: f32 = 30.0;
    const groups = inkling_plan.argmax_groups;
    const span = (m + groups - 1) / groups;

    const w_buf = try ctx.alloc((@as(usize, m) * n + 1) / 2);
    defer w_buf.deinit();
    const wu = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(w_buf.floats()));
    for (wu[0 .. @as(usize, m) * n]) |*elem| elem.* = bf16(0.15 * r.floatNorm(f32));

    const xs_off: u32 = 0;
    const xw_off: u32 = xs_off + rows * n;
    const y_off: u32 = xw_off + rows * n;
    const wlogits_off: u32 = y_off + rows * m;
    const ref_s_off: u32 = wlogits_off + rows * m;
    const ref_w_off: u32 = ref_s_off + rows * m;
    const ref_out_off: u32 = ref_w_off + rows * m;
    const arena = try ctx.alloc(ref_out_off + rows * m);
    defer arena.deinit();
    const af = arena.floats();
    const partials = try ctx.alloc(@as(usize, rows) * groups * 3);
    defer partials.deinit();

    for (af[xs_off .. xs_off + rows * n]) |*v| v.* = fromBf16(bf16(0.5 * r.floatNorm(f32)));
    for (af[xw_off .. xw_off + rows * n]) |*v| v.* = fromBf16(bf16(0.5 * r.floatNorm(f32)));

    var ps_ref: gpu.Params = .{ .rows = 1, .row0 = 0, .x = xs_off, .xs = n, .y = ref_s_off, .ys = m, .n = n, .m = m, .scale = scale };
    var pw_ref: gpu.Params = .{ .rows = 1, .row0 = 0, .x = xw_off, .xs = n, .y = ref_w_off, .ys = m, .n = n, .m = m, .scale = scale };
    var p_dual: gpu.Params = .{
        .rows = 1,
        .row0 = 0,
        .x = xs_off,
        .xs = n,
        .z = xw_off,
        .zs = n,
        .y = y_off,
        .ys = m,
        .every = wlogits_off,
        .pad_k = m,
        .n = n,
        .m = m,
        .scale = scale,
        .eps = 0.75,
    };
    const Variant = struct { ref_k: [:0]const u8, dual_k: [:0]const u8, fix_k: [:0]const u8 };
    for ([_]Variant{
        .{ .ref_k = "mk_bf16_linear_4x1_softcap", .dual_k = "mk_bf16_linear_4x2_softcap_dual", .fix_k = "mk_bf16_linear_4x2_softcap_loopcd" },
        .{ .ref_k = "mk_bf16_linear_4x1_softcap_vec8", .dual_k = "mk_bf16_linear_4x2_softcap_dual_vec8", .fix_k = "mk_bf16_linear_4x2_softcap_loopcd_vec8" },
    }) |vk| {
        try gpu.dispatch(ctx, vk.ref_k, &.{ w_buf, arena }, &ps_ref, ((@as(usize, m) + 3) / 4) * 32, 128);
        try gpu.dispatch(ctx, vk.ref_k, &.{ w_buf, arena }, &pw_ref, ((@as(usize, m) + 3) / 4) * 32, 128);

        // 1. Dual 4x2 must be bit-identical to separate 4x1 softcap projections of the same vector width.
        @memset(af[y_off .. y_off + m], -1.0);
        @memset(af[wlogits_off .. wlogits_off + m], -1.0);
        try gpu.dispatch(ctx, vk.dual_k, &.{ w_buf, arena }, &p_dual, ((@as(usize, m) + 3) / 4) * 32, 128);
        try ctx.finish();
        for (0..m) |c| {
            try testing.expectEqual(@as(u32, @bitCast(af[ref_s_off + c])), @as(u32, @bitCast(af[y_off + c])));
            try testing.expectEqual(@as(u32, @bitCast(af[ref_w_off + c])), @as(u32, @bitCast(af[wlogits_off + c])));
        }

        // 2. Fixed 4x2 (omega=0 bit-exact, omega=0.75 bit-identical to reference 4x1 + fixed contrast).
        var p_fix_ref: gpu.Params = .{ .rows = 1, .row0 = 0, .x = ref_s_off, .xs = m, .y = ref_w_off, .ys = m, .z = ref_out_off, .zs = m, .n = m, .scale = 0.75 };
        try gpu.dispatch(ctx, "mk_loopcd_contrast_fixed", &.{arena}, &p_fix_ref, m, 256);

        p_dual.eps = 0.0;
        try gpu.dispatch(ctx, vk.fix_k, &.{ w_buf, arena }, &p_dual, ((@as(usize, m) + 3) / 4) * 32, 128);
        try ctx.finish();
        for (0..m) |c| try testing.expectEqual(@as(u32, @bitCast(af[ref_s_off + c])), @as(u32, @bitCast(af[y_off + c])));

        p_dual.eps = 0.75;
        try gpu.dispatch(ctx, vk.fix_k, &.{ w_buf, arena }, &p_dual, ((@as(usize, m) + 3) / 4) * 32, 128);
        try ctx.finish();
        for (0..m) |c| try testing.expectEqual(@as(u32, @bitCast(af[ref_out_off + c])), @as(u32, @bitCast(af[y_off + c])));
    }

    // 3. Parallel 2-pass adaptive contrast across rows=2 (ties in row 0, peaked in row 1, in-place out == strong).
    for (0..rows) |r_i| for (0..m) |c| {
        af[ref_s_off + r_i * m + c] = 0.25 * r.floatNorm(f32);
        af[ref_w_off + r_i * m + c] = 0.25 * r.floatNorm(f32);
    };
    af[ref_s_off + 3] = 5.0;
    af[ref_s_off + 2001] = 5.0;
    af[ref_s_off + m + 99] = 12.0;
    af[ref_s_off + m + 2500] = -10.0;
    @memcpy(af[y_off .. y_off + rows * m], af[ref_s_off .. ref_s_off + rows * m]);

    var p_ad_ref: gpu.Params = .{ .rows = rows, .row0 = 0, .x = ref_s_off, .xs = m, .y = ref_w_off, .ys = m, .z = ref_out_off, .zs = m, .n = m, .scale = 1.0 };
    var p_ad_par: gpu.Params = .{ .rows = rows, .row0 = 0, .x = y_off, .xs = m, .y = ref_w_off, .ys = m, .z = y_off, .zs = m, .n = m, .m = span, .every = groups, .scale = 1.0 };
    try gpu.dispatch(ctx, "mk_loopcd_contrast_adaptive", &.{arena}, &p_ad_ref, rows * 256, 256);
    try gpu.dispatch(ctx, "mk_loopcd_adaptive_part", &.{ arena, partials }, &p_ad_par, rows * groups * 256, 256);
    try gpu.dispatch(ctx, "mk_loopcd_adaptive_apply", &.{ arena, partials }, &p_ad_par, rows * groups * 256, 256);
    try ctx.finish();
    for (0..rows) |r_i| for (0..m) |c| {
        try close(af[ref_out_off + r_i * m + c], af[y_off + r_i * m + c], 2e-5);
    };
}

fn lsaAlign256(v: u64) u64 {
    return (v + 255) & ~@as(u64, 255);
}

test "LSA MH Q4 pooling and 1-stage / 2-stage needle recovery with learned sink" {
    const ctx = try gpu.open();
    defer ctx.deinit();

    const heads: u32 = 6;
    const kv_heads: u32 = 2;
    const dim: u32 = 128;
    const budget_blocks: u32 = 8;
    const window_blocks: u32 = 8;
    const coarse_cap: u32 = 16;
    const list_stride: u32 = 1 + budget_blocks + window_blocks;
    const meta_bytes: u32 = kv_heads * 4;
    const row_bytes: u32 = ((meta_bytes + kv_heads * (dim / 2)) + 3) & ~@as(u32, 3);
    const max_keys: u32 = 6144;
    const max_blocks: u32 = max_keys / 4;
    const score_items: u32 = max_blocks;
    const tiles_x: u32 = (max_blocks + 255) / 256;

    var cur: u64 = 0;
    const off_hs = cur;
    cur = lsaAlign256(cur + @as(u64, score_items) * heads * 2);
    const off_ts = cur;
    cur = lsaAlign256(cur + @as(u64, heads) * @max(tiles_x, 256) * 8);
    const off_hl = cur;
    cur = lsaAlign256(cur + @as(u64, heads) * 4);
    const off_sc = cur;
    cur = lsaAlign256(cur + @as(u64, score_items) * 4);
    const off_hi = cur;
    cur = lsaAlign256(cur + 512 * 4);
    const off_cc = cur;
    cur = lsaAlign256(cur + 4);
    const off_cm = cur;
    cur = lsaAlign256(cur + 4096 * 4);
    const off_cu = cur;
    cur = lsaAlign256(cur + 4096 * 4);
    const off_fc = cur;
    cur = lsaAlign256(cur + @as(u64, coarse_cap) * 4 * 4);
    const off_fn = cur;
    cur = lsaAlign256(cur + 4);

    const q_off: u32 = 0;
    const sink_off: u32 = heads * dim;
    const arena = try ctx.alloc(sink_off + heads);
    defer arena.deinit();
    const k32 = try ctx.alloc(@as(usize, max_keys) * kv_heads * dim);
    defer k32.deinit();
    const k16 = try ctx.alloc(@as(usize, max_keys) * kv_heads * dim / 2);
    defer k16.deinit();
    const fine_f32 = try ctx.alloc((@as(usize, max_blocks) * row_bytes + 3) / 4);
    defer fine_f32.deinit();
    const fine_bf16 = try ctx.alloc((@as(usize, max_blocks) * row_bytes + 3) / 4);
    defer fine_bf16.deinit();
    const coarse_buf = try ctx.alloc((@as(usize, max_blocks / 4) * row_bytes + 3) / 4);
    defer coarse_buf.deinit();
    const lsa_scratch = try ctx.alloc(@intCast((cur + 3) / 4));
    defer lsa_scratch.deinit();
    @memset(std.mem.sliceAsBytes(lsa_scratch.floats()), 0);
    const block_list = try ctx.alloc(list_stride);
    defer block_list.deinit();
    const block_count = try ctx.alloc(1);
    defer block_count.deinit();

    const af = arena.floats();
    @memset(af, 0);
    // 3 planted needle signatures mapped across heads (0,1)->band0, (2,3)->band1, (4,5)->band2.
    for (0..heads) |qh| {
        const band = qh / 2;
        for (0..32) |j| af[q_off + qh * dim + band * 32 + j] = 2.0;
    }
    for (0..heads) |qh| af[sink_off + qh] = -5.0;

    var prng = rng(99);
    const r = prng.random();
    const k32f = k32.floats();
    const k16u = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(k16.floats()));
    for (0..max_keys) |t| {
        for (0..kv_heads) |kvh| {
            for (0..dim) |d| {
                const bg = if (d >= 96) fromBf16(bf16(0.05 * r.floatNorm(f32))) else 0.0;
                const idx = (t * kv_heads + kvh) * dim + d;
                k32f[idx] = bg;
                k16u[idx] = bf16(bg);
            }
        }
    }
    // Pool F32 vs BF16 parity on needle-rich 1-stage and 2-stage configurations.
    const Case = struct { keys: u32, needles: [3]u32, two_stage: bool };
    for ([_]Case{
        .{ .keys = 512, .needles = .{ 15, 53, 91 }, .two_stage = false },
        .{ .keys = 4096, .needles = .{ 77, 412, 889 }, .two_stage = true },
        .{ .keys = 5120, .needles = .{ 77, 512, 1180 }, .two_stage = false },
    }) |tc| {
        for (tc.needles, 0..) |nb, bi| {
            for (0..4) |off| {
                const t = nb * 4 + off;
                for (0..kv_heads) |kvh| {
                    for (0..32) |j| {
                        const idx = (t * kv_heads + kvh) * dim + bi * 32 + j;
                        k32f[idx] = 2.0;
                        k16u[idx] = bf16(2.0);
                    }
                }
            }
        }
        var lp: gpu.LSAParams = .{
            .off_head_scores = off_hs,
            .off_tg_stats = off_ts,
            .off_head_lse = off_hl,
            .off_scores = off_sc,
            .off_hist = off_hi,
            .off_cand_count = off_cc,
            .off_cand_m = off_cm,
            .off_cand_u = off_cu,
            .off_fine_cand = off_fc,
            .off_fine_count = off_fn,
            .units = 1,
            .rows = 1,
            .pos0 = tc.keys - 1,
            .dim = dim,
            .heads = heads,
            .kv_heads = kv_heads,
            .capacity = max_keys,
            .q_off = q_off,
            .q_stride = heads * dim,
            .sink_off = sink_off,
            .sink_stride = heads,
            .budget_blocks = budget_blocks,
            .window_blocks = window_blocks,
            .coarse_cap = coarse_cap,
            .pooled_meta_bytes = meta_bytes,
            .pooled_row_bytes = row_bytes,
            .num_blks = tc.keys / 4,
            .list_stride = list_stride,
            .score_stride = score_items,
            .head_score_stride = score_items,
            .cand_cap = 4096,
            .score_tiles_x = tiles_x,
            .has_sink = 1,
            .scale = 1.0 / @sqrt(@as(f32, dim)),
        };
        try gpu.dispatch(ctx, "mk_lsa_pool_fine_f32", &.{ k32, fine_f32 }, &lp, @as(usize, lp.num_blks) * 128, 128);
        try gpu.dispatch(ctx, "mk_lsa_pool_fine_bf16", &.{ k16, fine_bf16 }, &lp, @as(usize, lp.num_blks) * 128, 128);
        try ctx.finish();
        const pool_bytes = @as(usize, lp.num_blks) * row_bytes;
        try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(fine_f32.floats())[0..pool_bytes], std.mem.sliceAsBytes(fine_bf16.floats())[0..pool_bytes]);

        if (!tc.two_stage) {
            lp.stage_mode = 0;
            lp.bq_tile = 1;
            lp.score_tiles_x = @max((tc.keys / 4 + 255) / 256, 1);
            try gpu.dispatch(ctx, "mk_lsa_mh_score", &.{ arena, fine_bf16, lsa_scratch }, &lp, @as(usize, lp.score_tiles_x) * 256, 256);
            try gpu.dispatch(ctx, "mk_lsa_mh_reduce_lse", &.{ arena, lsa_scratch }, &lp, heads * 32, 32);
            try gpu.dispatch(ctx, "mk_lsa_mh_agg_hist", &.{lsa_scratch}, &lp, @as(usize, lp.score_tiles_x) * 256, 256);
            try gpu.dispatch(ctx, "mk_lsa_mh_collect", &.{lsa_scratch}, &lp, @as(usize, lp.score_tiles_x) * 256, 256);
            try gpu.dispatch(ctx, "mk_lsa_mh_finalize", &.{ lsa_scratch, block_list, block_count }, &lp, 256, 256);
        } else {
            lp.num_blks = tc.keys / 16;
            try gpu.dispatch(ctx, "mk_lsa_pool_coarse", &.{ fine_bf16, coarse_buf }, &lp, @as(usize, lp.num_blks) * 128, 128);
            lp.stage_mode = 1;
            lp.bq_tile = 1;
            lp.score_tiles_x = @max((tc.keys / 16 + 255) / 256, 1);
            try gpu.dispatch(ctx, "mk_lsa_mh_score", &.{ arena, coarse_buf, lsa_scratch }, &lp, @as(usize, lp.score_tiles_x) * 256, 256);
            try gpu.dispatch(ctx, "mk_lsa_mh_reduce_lse", &.{ arena, lsa_scratch }, &lp, heads * 32, 32);
            try gpu.dispatch(ctx, "mk_lsa_mh_agg_hist", &.{lsa_scratch}, &lp, @as(usize, lp.score_tiles_x) * 256, 256);
            try gpu.dispatch(ctx, "mk_lsa_mh_collect", &.{lsa_scratch}, &lp, @as(usize, lp.score_tiles_x) * 256, 256);
            try gpu.dispatch(ctx, "mk_lsa_mh_coarse_expand", &.{lsa_scratch}, &lp, 256, 256);
            lp.stage_mode = 2;
            lp.score_tiles_x = @max((coarse_cap * 4 + 1 + window_blocks + 255) / 256, 1);
            try gpu.dispatch(ctx, "mk_lsa_mh_score", &.{ arena, fine_bf16, lsa_scratch }, &lp, @as(usize, lp.score_tiles_x) * 256, 256);
            try gpu.dispatch(ctx, "mk_lsa_mh_reduce_lse", &.{ arena, lsa_scratch }, &lp, heads * 32, 32);
            try gpu.dispatch(ctx, "mk_lsa_mh_agg_hist", &.{lsa_scratch}, &lp, @as(usize, lp.score_tiles_x) * 256, 256);
            try gpu.dispatch(ctx, "mk_lsa_mh_collect", &.{lsa_scratch}, &lp, @as(usize, lp.score_tiles_x) * 256, 256);
            try gpu.dispatch(ctx, "mk_lsa_mh_finalize", &.{ lsa_scratch, block_list, block_count }, &lp, 256, 256);
        }
        try ctx.finish();

        const cnt = block_count.structs(u32)[0];
        try testing.expectEqual(list_stride, cnt);
        const list = block_list.structs(u32)[0..cnt];
        try testing.expectEqual(@as(u32, 0), list[0]);
        for (1..cnt) |i| try testing.expect(list[i - 1] < list[i]);
        for (tc.needles) |nb| {
            var found = false;
            for (list[1 .. 1 + budget_blocks]) |b| if (b == nb) {
                found = true;
                break;
            };
            try testing.expect(found);
        }
        const total_blks = tc.keys / 4;
        for (0..window_blocks) |w| {
            try testing.expectEqual(total_blks - window_blocks + @as(u32, @intCast(w)), list[1 + budget_blocks + w]);
        }
        // Scratch counters must be zeroed after finalize.
        const sbytes = std.mem.sliceAsBytes(lsa_scratch.floats());
        for (std.mem.bytesAsSlice(u32, sbytes[@intCast(off_hi)..][0 .. 512 * 4])) |v| try testing.expectEqual(@as(u32, 0), v);
        try testing.expectEqual(@as(u32, 0), std.mem.bytesAsSlice(u32, sbytes[@intCast(off_cc)..][0..4])[0]);

        // Fast single-row decode selection (mk_lsa_mh_score_dec + dynamic tile_items) matches reference 256-item selection.
        const dec_block_list = try ctx.alloc(list_stride);
        defer dec_block_list.deinit();
        const dec_block_count = try ctx.alloc(1);
        defer dec_block_count.deinit();
        const dec_scores_ref = try testing.allocator.alloc(u16, @as(usize, max_blocks) * heads);
        defer testing.allocator.free(dec_scores_ref);
        const dec_lse_ref = try testing.allocator.alloc(f32, heads);
        defer testing.allocator.free(dec_lse_ref);
        @memcpy(dec_scores_ref, std.mem.bytesAsSlice(u16, sbytes[@intCast(off_hs)..][0 .. @as(usize, max_blocks) * heads * 2]));
        @memcpy(dec_lse_ref, std.mem.bytesAsSlice(f32, sbytes[@intCast(off_hl)..][0 .. @as(usize, heads) * 4]));
        const ref_list_copy = try testing.allocator.dupe(u32, list);
        defer testing.allocator.free(ref_list_copy);

        const exec_mod = @import("exec.zig");
        var lp_dec = lp;
        lp_dec.tile_items = 8;
        if (!tc.two_stage) {
            const items = tc.keys / 4;
            const dtile = exec_mod.Engine.lsaDecodeScoreTile(items);
            lp_dec.stage_mode = 0;
            lp_dec.bq_tile = 1;
            lp_dec.tile_items = dtile;
            lp_dec.score_tiles_x = @max((items + dtile - 1) / dtile, 1);
            try gpu.dispatch(ctx, "mk_lsa_mh_score_dec", &.{ arena, fine_bf16, lsa_scratch }, &lp_dec, @as(usize, lp_dec.score_tiles_x) * 256, 256);
            try gpu.dispatch(ctx, "mk_lsa_mh_reduce_lse", &.{ arena, lsa_scratch }, &lp_dec, heads * 32, 32);
            lp_dec.tile_items = 32;
            lp_dec.score_tiles_x = @max((items + 31) / 32, 1);
            try gpu.dispatch(ctx, "mk_lsa_mh_agg_hist", &.{lsa_scratch}, &lp_dec, @as(usize, lp_dec.score_tiles_x) * 256, 256);
            lp_dec.tile_items = 256;
            lp_dec.score_tiles_x = @max((items + 255) / 256, 1);
            try gpu.dispatch(ctx, "mk_lsa_mh_collect", &.{lsa_scratch}, &lp_dec, @as(usize, lp_dec.score_tiles_x) * 256, 256);
            try gpu.dispatch(ctx, "mk_lsa_mh_finalize", &.{ lsa_scratch, dec_block_list, dec_block_count }, &lp_dec, 256, 256);
        } else {
            const c_items = tc.keys / 16;
            const dtile1 = exec_mod.Engine.lsaDecodeScoreTile(c_items);
            lp_dec.stage_mode = 1;
            lp_dec.bq_tile = 1;
            lp_dec.tile_items = dtile1;
            lp_dec.score_tiles_x = @max((c_items + dtile1 - 1) / dtile1, 1);
            try gpu.dispatch(ctx, "mk_lsa_mh_score_dec", &.{ arena, coarse_buf, lsa_scratch }, &lp_dec, @as(usize, lp_dec.score_tiles_x) * 256, 256);
            try gpu.dispatch(ctx, "mk_lsa_mh_reduce_lse", &.{ arena, lsa_scratch }, &lp_dec, heads * 32, 32);
            lp_dec.tile_items = 32;
            lp_dec.score_tiles_x = @max((c_items + 31) / 32, 1);
            try gpu.dispatch(ctx, "mk_lsa_mh_agg_hist", &.{lsa_scratch}, &lp_dec, @as(usize, lp_dec.score_tiles_x) * 256, 256);
            lp_dec.tile_items = 256;
            lp_dec.score_tiles_x = @max((c_items + 255) / 256, 1);
            try gpu.dispatch(ctx, "mk_lsa_mh_collect", &.{lsa_scratch}, &lp_dec, @as(usize, lp_dec.score_tiles_x) * 256, 256);
            try gpu.dispatch(ctx, "mk_lsa_mh_coarse_expand", &.{lsa_scratch}, &lp_dec, 256, 256);

            const s2_items = coarse_cap * 4 + 1 + window_blocks;
            const dtile2 = exec_mod.Engine.lsaDecodeScoreTile(s2_items);
            lp_dec.stage_mode = 2;
            lp_dec.tile_items = dtile2;
            lp_dec.score_tiles_x = @max((s2_items + dtile2 - 1) / dtile2, 1);
            try gpu.dispatch(ctx, "mk_lsa_mh_score_dec", &.{ arena, fine_bf16, lsa_scratch }, &lp_dec, @as(usize, lp_dec.score_tiles_x) * 256, 256);
            try gpu.dispatch(ctx, "mk_lsa_mh_reduce_lse", &.{ arena, lsa_scratch }, &lp_dec, heads * 32, 32);
            lp_dec.tile_items = 32;
            lp_dec.score_tiles_x = @max((s2_items + 31) / 32, 1);
            try gpu.dispatch(ctx, "mk_lsa_mh_agg_hist", &.{lsa_scratch}, &lp_dec, @as(usize, lp_dec.score_tiles_x) * 256, 256);
            lp_dec.tile_items = 256;
            lp_dec.score_tiles_x = @max((s2_items + 255) / 256, 1);
            try gpu.dispatch(ctx, "mk_lsa_mh_collect", &.{lsa_scratch}, &lp_dec, @as(usize, lp_dec.score_tiles_x) * 256, 256);
            try gpu.dispatch(ctx, "mk_lsa_mh_finalize", &.{ lsa_scratch, dec_block_list, dec_block_count }, &lp_dec, 256, 256);
        }
        try ctx.finish();
        const active_items = if (!tc.two_stage) (tc.keys / 4 - 1 - window_blocks) else (coarse_cap * 4);
        const dec_scores_got = std.mem.bytesAsSlice(u16, sbytes[@intCast(off_hs)..][0 .. active_items * heads * 2]);
        for (dec_scores_ref[0 .. active_items * heads], dec_scores_got) |rv, gv| {
            try testing.expectApproxEqAbs(@as(f32, @floatCast(@as(f16, @bitCast(rv)))), @as(f32, @floatCast(@as(f16, @bitCast(gv)))), 1e-2);
        }
        const dec_lse_got = std.mem.bytesAsSlice(f32, sbytes[@intCast(off_hl)..][0 .. @as(usize, heads) * 4]);
        for (dec_lse_ref, dec_lse_got) |rl, gl| try close(@as(f64, rl), gl, 1e-4);
        try testing.expectEqual(list_stride, dec_block_count.structs(u32)[0]);
        try testing.expectEqualSlices(u32, ref_list_copy, dec_block_list.structs(u32)[0..list_stride]);

        // 3-dispatch decode selection (mk_lsa_mh_score_dec -> mk_lsa_mh_agg_hist_dec -> mk_lsa_mh_finalize_dec) matches reference bit-for-bit.
        const fused_block_list = try ctx.alloc(list_stride);
        defer fused_block_list.deinit();
        const fused_block_count = try ctx.alloc(1);
        defer fused_block_count.deinit();
        var lp_fused = lp;
        if (!tc.two_stage) {
            const items = tc.keys / 4;
            const n_mid = items - 1 - window_blocks;
            const dtile = exec_mod.Engine.lsaDecodeScoreTile(items);
            lp_fused.stage_mode = 0;
            lp_fused.bq_tile = 1;
            lp_fused.tile_items = dtile;
            lp_fused.score_tiles_x = @max((items + dtile - 1) / dtile, 1);
            try gpu.dispatch(ctx, "mk_lsa_mh_score_dec", &.{ arena, fine_bf16, lsa_scratch }, &lp_fused, @as(usize, lp_fused.score_tiles_x) * 256, 256);
            const agg0 = exec_mod.Engine.lsaDecodeAggTile(n_mid);
            lp_fused.bq_tile = agg0;
            const agg0_tiles = @max((n_mid + agg0 - 1) / agg0, 1);
            try gpu.dispatch(ctx, "mk_lsa_mh_agg_hist_dec", &.{ arena, lsa_scratch }, &lp_fused, @as(usize, agg0_tiles) * 256, 256);
            try gpu.dispatch(ctx, "mk_lsa_mh_finalize_dec", &.{ lsa_scratch, fused_block_list, fused_block_count }, &lp_fused, 256, 256);
        } else {
            const c_items = tc.keys / 16;
            const dtile1 = exec_mod.Engine.lsaDecodeScoreTile(c_items);
            lp_fused.stage_mode = 1;
            lp_fused.bq_tile = 1;
            lp_fused.tile_items = dtile1;
            lp_fused.score_tiles_x = @max((c_items + dtile1 - 1) / dtile1, 1);
            try gpu.dispatch(ctx, "mk_lsa_mh_score_dec", &.{ arena, coarse_buf, lsa_scratch }, &lp_fused, @as(usize, lp_fused.score_tiles_x) * 256, 256);
            const agg1 = exec_mod.Engine.lsaDecodeAggTile(c_items);
            lp_fused.bq_tile = agg1;
            const agg1_tiles = @max((c_items + agg1 - 1) / agg1, 1);
            try gpu.dispatch(ctx, "mk_lsa_mh_agg_hist_dec", &.{ arena, lsa_scratch }, &lp_fused, @as(usize, agg1_tiles) * 256, 256);
            try gpu.dispatch(ctx, "mk_lsa_mh_finalize_dec", &.{ lsa_scratch, fused_block_list, fused_block_count }, &lp_fused, 256, 256);

            const s2_fine = coarse_cap * 4;
            const s2_items = s2_fine + 1 + window_blocks;
            const dtile2 = exec_mod.Engine.lsaDecodeScoreTile(s2_items);
            lp_fused.stage_mode = 2;
            lp_fused.tile_items = dtile2;
            lp_fused.score_tiles_x = @max((s2_items + dtile2 - 1) / dtile2, 1);
            try gpu.dispatch(ctx, "mk_lsa_mh_score_dec", &.{ arena, fine_bf16, lsa_scratch }, &lp_fused, @as(usize, lp_fused.score_tiles_x) * 256, 256);
            const agg2 = exec_mod.Engine.lsaDecodeAggTile(s2_fine);
            lp_fused.bq_tile = agg2;
            const agg2_tiles = @max((s2_fine + agg2 - 1) / agg2, 1);
            try gpu.dispatch(ctx, "mk_lsa_mh_agg_hist_dec", &.{ arena, lsa_scratch }, &lp_fused, @as(usize, agg2_tiles) * 256, 256);
            try gpu.dispatch(ctx, "mk_lsa_mh_finalize_dec", &.{ lsa_scratch, fused_block_list, fused_block_count }, &lp_fused, 256, 256);
        }
        try ctx.finish();
        try testing.expectEqual(list_stride, fused_block_count.structs(u32)[0]);
        try testing.expectEqualSlices(u32, ref_list_copy, fused_block_list.structs(u32)[0..list_stride]);
        const hist_cleared = std.mem.bytesAsSlice(u32, sbytes[@intCast(off_hi)..][0 .. 256 * 4]);
        for (hist_cleared) |hv| try testing.expectEqual(@as(u32, 0), hv);

        if (!tc.two_stage and (tc.keys / 4 - 1 - window_blocks) > 1024) {
            const items = tc.keys / 4;
            const n_mid = items - 1 - window_blocks;
            const dtile = exec_mod.Engine.lsaDecodeScoreTile(items);
            var lp_hyb = lp;
            lp_hyb.stage_mode = 0;
            lp_hyb.bq_tile = 1;
            lp_hyb.tile_items = dtile;
            lp_hyb.score_tiles_x = @max((items + dtile - 1) / dtile, 1);
            try gpu.dispatch(ctx, "mk_lsa_mh_score_dec", &.{ arena, fine_bf16, lsa_scratch }, &lp_hyb, @as(usize, lp_hyb.score_tiles_x) * 256, 256);
            const agg0 = exec_mod.Engine.lsaDecodeAggTile(n_mid);
            lp_hyb.bq_tile = agg0;
            const agg0_tiles = @max((n_mid + agg0 - 1) / agg0, 1);
            try gpu.dispatch(ctx, "mk_lsa_mh_agg_hist_dec", &.{ arena, lsa_scratch }, &lp_hyb, @as(usize, agg0_tiles) * 256, 256);
            lp_hyb.tile_items = 256;
            lp_hyb.score_tiles_x = @max((n_mid + 255) / 256, 1);
            try gpu.dispatch(ctx, "mk_lsa_mh_collect", &.{lsa_scratch}, &lp_hyb, @as(usize, lp_hyb.score_tiles_x) * 256, 256);
            try gpu.dispatch(ctx, "mk_lsa_mh_finalize", &.{ lsa_scratch, fused_block_list, fused_block_count }, &lp_hyb, 256, 256);
            try ctx.finish();
            try testing.expectEqual(list_stride, fused_block_count.structs(u32)[0]);
            try testing.expectEqualSlices(u32, ref_list_copy, fused_block_list.structs(u32)[0..list_stride]);
            for (hist_cleared) |hv| try testing.expectEqual(@as(u32, 0), hv);
        }

        // Also test dense bypass (total_blocks <= 1 + budget + window) writes blockCount == 0.
        var lp_dense = lp;
        lp_dense.stage_mode = 0;
        lp_dense.pos0 = 63; // 16 blocks <= 17
        try gpu.dispatch(ctx, "mk_lsa_mh_finalize", &.{ lsa_scratch, block_list, block_count }, &lp_dense, 256, 256);
        try gpu.dispatch(ctx, "mk_lsa_mh_finalize_dec", &.{ lsa_scratch, fused_block_list, fused_block_count }, &lp_dense, 256, 256);
        try ctx.finish();
        try testing.expectEqual(@as(u32, 0), block_count.structs(u32)[0]);
        try testing.expectEqual(@as(u32, 0), fused_block_count.structs(u32)[0]);
        for (hist_cleared) |hv| try testing.expectEqual(@as(u32, 0), hv);

        // Restore background noise before next case so needles don't leak across cases.
        for (tc.needles) |nb| {
            for (0..4) |off| {
                const t = nb * 4 + off;
                for (0..kv_heads) |kvh| {
                    for (0..32) |j| {
                        const bi_off: usize = if (tc.needles[0] == nb) 0 else if (tc.needles[1] == nb) 32 else 64;
                        const idx = (t * kv_heads + kvh) * dim + bi_off + j;
                        k32f[idx] = 0.0;
                        k16u[idx] = 0;
                    }
                }
            }
        }
    }
}

test "LSA sparse attention ref, fast decode, inline bias, and BF16 MMA prefill match FP64 oracle" {
    const ctx = try gpu.open();
    defer ctx.deinit();
    var prng = rng(123);
    const r = prng.random();

    const heads: u32 = 6;
    const kv_heads: u32 = 2;
    const dim: u32 = 128;
    const m: u32 = 16;
    const rel_dim: u32 = 16;
    const capacity: u32 = 128;
    const rows: u32 = 40;
    const row0: u32 = 2;
    const total_rows: u32 = row0 + rows;
    const pos0: u32 = 46; // covers keys up to pos0 + rows - 1 = 85
    const list_stride: u32 = 16;
    const units: u32 = 2; // covers 40 rows under both row_step=32 (2 tiles) and ref test

    const q_off: u32 = 0;
    const bias_off: u32 = total_rows * heads * dim;
    const r_off: u32 = bias_off + total_rows * heads * m;
    const sink_off: u32 = r_off + total_rows * heads * rel_dim;
    const gate_off: u32 = sink_off + total_rows * heads;
    const out_off: u32 = gate_off + total_rows * heads * dim;
    const arena = try ctx.alloc(out_off + total_rows * heads * dim);
    defer arena.deinit();
    const af = arena.floats();

    const k32 = try ctx.alloc(@as(usize, capacity) * kv_heads * dim);
    defer k32.deinit();
    const v32 = try ctx.alloc(@as(usize, capacity) * kv_heads * dim);
    defer v32.deinit();
    const k16 = try ctx.alloc(@as(usize, capacity) * kv_heads * dim / 2);
    defer k16.deinit();
    const v16 = try ctx.alloc(@as(usize, capacity) * kv_heads * dim / 2);
    defer v16.deinit();
    const parts = try ctx.alloc(@as(usize, heads) * 64 * 130);
    defer parts.deinit();
    const rel_w_buf = try ctx.alloc((@as(usize, rel_dim) * m + 1) / 2);
    defer rel_w_buf.deinit();
    const block_list = try ctx.alloc(@as(usize, rows) * list_stride);
    defer block_list.deinit();
    const block_count = try ctx.alloc(rows);
    defer block_count.deinit();

    for (af[q_off..][0 .. total_rows * heads * dim]) |*v| v.* = fromBf16(bf16(0.4 * r.floatNorm(f32)));
    for (af[bias_off..][0 .. total_rows * heads * m]) |*v| v.* = fromBf16(bf16(0.25 * r.floatNorm(f32)));
    for (af[r_off..][0 .. total_rows * heads * rel_dim]) |*v| v.* = fromBf16(bf16(0.3 * r.floatNorm(f32)));
    for (af[sink_off..][0 .. total_rows * heads]) |*v| v.* = fromBf16(bf16(0.5 * r.floatNorm(f32)));
    for (af[gate_off..][0 .. total_rows * heads * dim]) |*v| v.* = fromBf16(bf16(r.floatNorm(f32)));

    const rel_wu = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(rel_w_buf.floats()));
    for (rel_wu[0 .. rel_dim * m]) |*w| w.* = bf16(0.25 * r.floatNorm(f32));

    for ([_][2]metal.Buffer{ .{ k32, k16 }, .{ v32, v16 } }) |pair| {
        const pf = pair[0].floats();
        const pu = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(pair[1].floats()));
        for (pf, pu) |*fv, *hv| {
            fv.* = fromBf16(bf16(0.4 * r.floatNorm(f32)));
            hv.* = bf16(fv.*);
        }
    }

    const bcnt = block_count.structs(u32);
    const blist = block_list.structs(u32);
    // Unit 0: dense bypass (cnt = 0); Unit 1: sorted sparse blocks spanning prefix + middle + recent.
    bcnt[0] = 0;
    const u1_blks = [_]u32{ 0, 2, 5, 9, 13, 16, 17, 18, 19, 20 };
    bcnt[1] = u1_blks.len;
    @memcpy(blist[1 * list_stride ..][0..u1_blks.len], &u1_blks);
    _ = units;

    const scale = 1.0 / @sqrt(@as(f32, dim));
    const expected_tile = try testing.allocator.alloc(f32, rows * heads * dim);
    defer testing.allocator.free(expected_tile);
    const k32f = k32.floats();
    const v32f = v32.floats();

    // FP64 oracle for row_step=32 across all 40 rows (mixed dense tile 0 + sparse tile 1).
    for (0..rows) |r_i| {
        const row = row0 + r_i;
        const pos = pos0 + r_i;
        const unit = r_i / 32;
        const ref_r = @min(unit * 32 + 31, rows - 1);
        const ref_pos = pos0 + @as(u32, @intCast(ref_r));
        const cnt = bcnt[unit];
        const tail0: u32 = if (cnt > 0) ((ref_pos + 1) & ~@as(u32, 3)) else 0;
        const tail_end = pos + 1;
        const tail_cnt = if (tail_end > tail0) tail_end - tail0 else 0;
        const total_keys = cnt * 4 + tail_cnt;
        for (0..heads) |h| {
            const kvh = h / (heads / kv_heads);
            var max_s: f64 = @floatCast(af[sink_off + row * heads + h]);
            var denom: f64 = 1.0;
            var acc: [dim]f64 = @splat(0);
            for (0..total_keys) |idx| {
                const t: u32 = if (cnt > 0 and idx < cnt * 4)
                    (blist[unit * list_stride + idx / 4] << 2) | @as(u32, @intCast(idx & 3))
                else
                    @intCast(tail0 + (if (cnt > 0) idx - cnt * 4 else idx));
                if (t > pos) continue;
                var dot: f64 = 0;
                for (0..dim) |d| {
                    dot += @as(f64, af[q_off + row * heads * dim + h * dim + d]) * @as(f64, k32f[(t * kv_heads + kvh) * dim + d]);
                }
                const dist = pos - t;
                const rel: f64 = if (dist < m) @floatCast(af[bias_off + row * heads * m + h * m + dist]) else 0;
                const score = dot * scale + rel;
                const next_m = @max(max_s, score);
                const prev = @exp(max_s - next_m);
                const w = @exp(score - next_m);
                denom = denom * prev + w;
                for (0..dim) |d| acc[d] = acc[d] * prev + w * @as(f64, v32f[(t * kv_heads + kvh) * dim + d]);
                max_s = next_m;
            }
            for (0..dim) |d| expected_tile[(r_i * heads + h) * dim + d] = @floatCast(acc[d] / denom);
        }
    }

    // 1. General FP32 sparse reference with row_step = 32.
    var lp: gpu.LSAParams = .{
        .rows = rows,
        .row0 = row0,
        .pos0 = pos0,
        .row_step = 32,
        .dim = dim,
        .heads = heads,
        .kv_heads = kv_heads,
        .capacity = capacity,
        .q_off = q_off,
        .q_stride = heads * dim,
        .sink_off = sink_off,
        .sink_stride = heads,
        .bias_off = bias_off,
        .bias_stride = heads * m,
        .out_off = out_off,
        .out_stride = heads * dim,
        .m = m,
        .list_stride = list_stride,
        .has_sink = 1,
        .scale = scale,
    };
    @memset(af[out_off..], -7.0);
    try gpu.dispatch(ctx, "mk_relative_lsa_ref", &.{ arena, k32, v32, block_list, block_count }, &lp, rows * heads * 32, 32);
    try ctx.finish();
    for (0..rows) |r_i| for (0..heads * dim) |c| {
        try close(expected_tile[r_i * heads * dim + c], af[out_off + (row0 + r_i) * heads * dim + c], 2e-4);
    };

    // 2. Tiled BF16 MMA sparse prefill against FP64 oracle (and ref).
    @memset(af[out_off..], -7.0);
    try gpu.dispatch(ctx, "mk_relative_lsa_prefill", &.{ arena, k16, v16, block_list, block_count }, &lp, ((rows + 31) / 32) * heads * 128, 128);
    try ctx.finish();
    for (0..rows) |r_i| for (0..heads * dim) |c| {
        try close(expected_tile[r_i * heads * dim + c], af[out_off + (row0 + r_i) * heads * dim + c], 2e-2);
    };

    // 3. Fast striped BF16 sparse decode + inline bias + gated merge on row 1 of unit 1 (pos = 85).
    const dec_row: u32 = row0 + 39;
    const dec_pos: u32 = pos0 + 39; // 85
    const dec_cnt: u32 = 8;
    const dec_blks = [_]u32{ 0, 2, 5, 9, 13, 17, 19, 20 };
    bcnt[0] = dec_cnt;
    @memcpy(blist[0..dec_cnt], &dec_blks);
    const dec_tail0 = (dec_pos + 1) & ~@as(u32, 3);
    const dec_keys_total = dec_cnt * 4 + (dec_pos + 1 - dec_tail0);

    var lp_dec = lp;
    lp_dec.rows = 1;
    lp_dec.row0 = dec_row;
    lp_dec.pos0 = dec_pos;
    lp_dec.row_step = 1;
    lp_dec.taps = 4;
    var p_merge: gpu.Params = .{
        .rows = 1,
        .row0 = dec_row,
        .heads = heads,
        .y = out_off,
        .ys = heads * dim,
        .s = sink_off,
        .every = heads,
        .taps = 4,
    };

    try gpu.dispatch(ctx, "mk_relative_lsa_decode_keys_fast", &.{ arena, k16, v16, parts, block_list, block_count }, &lp_dec, @as(usize, kv_heads) * lp_dec.taps * 256, 256);
    try gpu.dispatch(ctx, "mk_relative_long_merge_fast", &.{ arena, parts }, &p_merge, heads * 128, 128);
    try ctx.finish();

    for (0..heads) |h| {
        const kvh = h / (heads / kv_heads);
        var max_s: f64 = @floatCast(af[sink_off + dec_row * heads + h]);
        var denom: f64 = 1.0;
        var acc: [dim]f64 = @splat(0);
        for (0..dec_keys_total) |idx| {
            const t: u32 = if (idx < dec_cnt * 4) (dec_blks[idx / 4] << 2) | @as(u32, @intCast(idx & 3)) else dec_tail0 + @as(u32, @intCast(idx - dec_cnt * 4));
            var dot: f64 = 0;
            for (0..dim) |d| dot += @as(f64, af[q_off + dec_row * heads * dim + h * dim + d]) * @as(f64, k32f[(t * kv_heads + kvh) * dim + d]);
            const dist = dec_pos - t;
            const rel: f64 = if (dist < m) @floatCast(af[bias_off + dec_row * heads * m + h * m + dist]) else 0;
            const score = dot * scale + rel;
            const next_m = @max(max_s, score);
            const prev = @exp(max_s - next_m);
            const w = @exp(score - next_m);
            denom = denom * prev + w;
            for (0..dim) |d| acc[d] = acc[d] * prev + w * @as(f64, v32f[(t * kv_heads + kvh) * dim + d]);
            max_s = next_m;
        }
        for (0..dim) |d| try close(acc[d] / denom, af[out_off + dec_row * heads * dim + h * dim + d], 2e-3);
    }

    // Inline bias + gated merge variant.
    lp_dec.bias_off = r_off;
    lp_dec.bias_stride = heads * rel_dim;
    p_merge.z = gate_off;
    p_merge.zs = heads * dim;
    p_merge.flags = gpu.flag_round_bf16 | gpu.flag_round_out;
    try gpu.dispatch(ctx, "mk_relative_lsa_decode_keys_inline_fast", &.{ arena, k16, v16, parts, block_list, block_count, rel_w_buf }, &lp_dec, @as(usize, kv_heads) * lp_dec.taps * 256, 256);
    try gpu.dispatch(ctx, "mk_relative_long_merge_gated", &.{ arena, parts }, &p_merge, heads * 128, 128);
    try ctx.finish();

    for (0..heads) |h| {
        const kvh = h / (heads / kv_heads);
        var max_s: f64 = @floatCast(af[sink_off + dec_row * heads + h]);
        var denom: f64 = 1.0;
        var acc: [dim]f64 = @splat(0);
        for (0..dec_keys_total) |idx| {
            const t: u32 = if (idx < dec_cnt * 4) (dec_blks[idx / 4] << 2) | @as(u32, @intCast(idx & 3)) else dec_tail0 + @as(u32, @intCast(idx - dec_cnt * 4));
            var dot: f64 = 0;
            for (0..dim) |d| dot += @as(f64, af[q_off + dec_row * heads * dim + h * dim + d]) * @as(f64, k32f[(t * kv_heads + kvh) * dim + d]);
            const dist = dec_pos - t;
            var rel: f64 = 0;
            if (dist < m) {
                var rsum: f32 = 0;
                for (0..rel_dim) |k| rsum += af[r_off + dec_row * heads * rel_dim + h * rel_dim + k] * fromBf16(rel_wu[k * m + dist]);
                rel = @floatCast(fromBf16(bf16(rsum)));
            }
            const score = dot * scale + rel;
            const next_m = @max(max_s, score);
            const prev = @exp(max_s - next_m);
            const w = @exp(score - next_m);
            denom = denom * prev + w;
            for (0..dim) |d| acc[d] = acc[d] * prev + w * @as(f64, v32f[(t * kv_heads + kvh) * dim + d]);
            max_s = next_m;
        }
        for (0..dim) |d| {
            const g_val = @as(f64, af[gate_off + dec_row * heads * dim + h * dim + d]);
            const sig = 1.0 / (1.0 + @exp(-g_val));
            const gated = (acc[d] / denom) * sig;
            const expected_bf16 = fromBf16(bf16(@floatCast(gated)));
            try close(expected_bf16, af[out_off + dec_row * heads * dim + h * dim + d], 2e-3);
        }
    }
}

test "select_halves splits interleaved group halves into contiguous outputs" {
    const ctx = try gpu.open();
    defer ctx.deinit();
    const groups: u32 = 4;
    const half: u32 = 5;
    const width: u32 = groups * 2 * half;
    const rows: u32 = 3;
    const row0: u32 = 1;
    const arena = try ctx.alloc((rows + row0) * width * 2);
    defer arena.deinit();
    const f = arena.floats();
    @memset(f, -777);
    for (row0..row0 + rows) |r| {
        for (0..groups) |g| {
            for (0..half) |d| {
                f[r * width + g * (2 * half) + d] = @floatFromInt(r * 1000 + g * 10 + d);
                f[r * width + g * (2 * half) + half + d] = @floatFromInt(-(@as(i64, @intCast(r * 1000 + g * 10 + d)) + 1));
            }
        }
    }
    const out_off: u32 = (rows + row0) * width;
    const p: gpu.Params = .{
        .rows = rows,
        .row0 = row0,
        .x = 0,
        .xs = width,
        .y = out_off,
        .ys = width,
        .n = width,
        .m = width / 2,
        .heads = groups,
        .dim = half,
    };
    try gpu.dispatch(ctx, "mk_select_halves", &.{arena}, &p, @as(usize, rows) * width, 256);
    try ctx.finish();
    for (0..width) |c| try testing.expectEqual(@as(f32, -777), f[out_off + c]);
    for (row0..row0 + rows) |r| {
        for (0..groups) |g| {
            for (0..half) |d| {
                const base = out_off + r * width;
                try testing.expectEqual(@as(f32, @floatFromInt(r * 1000 + g * 10 + d)), f[base + g * half + d]);
                try testing.expectEqual(@as(f32, @floatFromInt(-(@as(i64, @intCast(r * 1000 + g * 10 + d)) + 1))), f[base + groups * half + g * half + d]);
            }
        }
    }
}

test "gated_delta_net matches CPU reference and batched prefill equals 1-by-1 decode" {
    const ctx = try gpu.open();
    defer ctx.deinit();
    const hk: u32 = 2;
    const hv: u32 = 4;
    const dk: u32 = 128;
    const dv: u32 = 6;
    const rows: u32 = 5;
    const key_dim = hk * dk;
    const val_dim = hv * dv;
    const qkv_w = 2 * key_dim + val_dim;
    const row_w = qkv_w + hv + hv + val_dim;
    const eps: f32 = 1e-6;

    const a_log_buf = try ctx.alloc(hv);
    defer a_log_buf.deinit();
    const dt_bias_buf = try ctx.alloc(hv);
    defer dt_bias_buf.deinit();
    const arena = try ctx.alloc(rows * row_w);
    defer arena.deinit();
    const st_batch = try ctx.alloc(hv * dv * dk);
    defer st_batch.deinit();
    const st_seq = try ctx.alloc(hv * dv * dk);
    defer st_seq.deinit();

    const a_log_u16 = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(a_log_buf.floats()))[0..hv];
    const dt_bias_u16 = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(dt_bias_buf.floats()))[0..hv];
    var a_log_f64: [4]f64 = undefined;
    var dt_bias_f64: [4]f64 = undefined;
    for (0..hv) |h| {
        const av = bf16(@as(f32, @floatFromInt(h)) * 0.35 - 0.7);
        const dv_b = bf16(@as(f32, @floatFromInt(h)) * 0.25 - 0.3);
        a_log_u16[h] = av;
        dt_bias_u16[h] = dv_b;
        a_log_f64[h] = @floatCast(fromBf16(av));
        dt_bias_f64[h] = @floatCast(fromBf16(dv_b));
    }

    var r = rng(4242);
    const rand = r.random();
    const af = arena.floats();
    for (0..rows) |t| {
        const base = t * row_w;
        for (0..qkv_w) |i| af[base + i] = (rand.float(f32) - 0.5) * 0.8;
        for (0..hv) |h| {
            af[base + qkv_w + h] = (rand.float(f32) - 0.5) * 3.0;
            af[base + qkv_w + hv + h] = (rand.float(f32) - 0.5) * 3.0;
        }
        @memset(af[base + qkv_w + 2 * hv .. base + row_w], -999);
    }

    const qkv_off: u32 = 0;
    const a_off: u32 = qkv_w;
    const b_off: u32 = qkv_w + hv;
    const out_off: u32 = qkv_w + 2 * hv;
    const total_simds = @as(usize, hv) * dv;
    const total_threads = total_simds * 32;

    @memset(st_batch.floats(), 0);
    var pb: gpu.Params = .{
        .rows = rows,
        .row0 = 0,
        .x = qkv_off,
        .xs = row_w,
        .y = a_off,
        .ys = row_w,
        .z = b_off,
        .zs = row_w,
        .every = out_off,
        .pad_k = row_w,
        .kv_heads = hk,
        .heads = hv,
        .dim = dk,
        .m = dv,
        .dtype = 2,
        .sdtype = 2,
        .eps = eps,
    };
    try gpu.dispatch(ctx, "mk_gated_delta_net", &.{ a_log_buf, dt_bias_buf, arena, st_batch }, &pb, total_threads, @min(total_threads, 128));
    try ctx.finish();

    var batch_out: [rows * val_dim]f32 = undefined;
    for (0..rows) |t| @memcpy(batch_out[t * val_dim ..][0..val_dim], af[t * row_w + out_off ..][0..val_dim]);
    for (0..rows) |t| @memset(af[t * row_w + out_off ..][0..val_dim], -999);
    @memset(st_seq.floats(), 0);

    var seq_out: [rows * val_dim]f32 = undefined;
    for (0..rows) |t| {
        var ps = pb;
        ps.rows = 1;
        ps.row0 = @intCast(t);
        try gpu.dispatch(ctx, "mk_gated_delta_net", &.{ a_log_buf, dt_bias_buf, arena, st_seq }, &ps, total_threads, @min(total_threads, 128));
        try ctx.finish();
        @memcpy(seq_out[t * val_dim ..][0..val_dim], af[t * row_w + out_off ..][0..val_dim]);
    }

    try testing.expectEqualSlices(u32, std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(&batch_out)), std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(&seq_out)));
    try testing.expectEqualSlices(u32, st_batch.structs(u32), st_seq.structs(u32));

    var cpu_state = try testing.allocator.alloc(f64, hv * dv * dk);
    defer testing.allocator.free(cpu_state);
    @memset(cpu_state, 0);
    for (0..rows) |t| {
        const base = t * row_w;
        for (0..hv) |h| {
            const h_k = h / (hv / hk);
            var q2: f64 = 0;
            var k2: f64 = 0;
            for (0..dk) |i| {
                const qv: f64 = af[base + h_k * dk + i];
                const kv: f64 = af[base + key_dim + h_k * dk + i];
                q2 += qv * qv;
                k2 += kv * kv;
            }
            const q_inv = 1.0 / (@sqrt(q2 + eps) * @sqrt(@as(f64, dk)));
            const k_inv = 1.0 / @sqrt(k2 + eps);
            const sp_in: f64 = @as(f64, af[base + a_off + h]) + dt_bias_f64[h];
            const sp: f64 = if (sp_in > 20.0) sp_in else @log(1.0 + @exp(sp_in));
            const g: f64 = @exp(-@exp(a_log_f64[h]) * sp);
            const bv: f64 = af[base + b_off + h];
            const beta: f64 = 1.0 / (1.0 + @exp(-bv));
            for (0..dv) |d| {
                const st_row = cpu_state[(h * dv + d) * dk ..][0..dk];
                var kv_mem: f64 = 0;
                for (0..dk) |i| {
                    st_row[i] *= g;
                    kv_mem += st_row[i] * (@as(f64, af[base + key_dim + h_k * dk + i]) * k_inv);
                }
                const delta = (@as(f64, af[base + 2 * key_dim + h * dv + d]) - kv_mem) * beta;
                var out_v: f64 = 0;
                for (0..dk) |i| {
                    st_row[i] += (@as(f64, af[base + key_dim + h_k * dk + i]) * k_inv) * delta;
                    out_v += st_row[i] * (@as(f64, af[base + h_k * dk + i]) * q_inv);
                }
                try close(out_v, batch_out[t * val_dim + h * dv + d], 1e-5);
            }
        }
    }
    for (cpu_state, st_batch.floats()) |exp_s, act_s| try close(exp_s, act_s, 1e-5);
}

test "odd safetensors byte offsets match aligned offsets bit for bit" {
    const ctx = try gpu.open();
    defer ctx.deinit();
    var r = rng(777);
    const rand = r.random();
    const pad: usize = 3;

    // 1. mk_load (BF16 + F32) via mk_rmsnorm
    const nw: u32 = 32;
    const nw_f32_aligned = try ctx.alloc(nw);
    defer nw_f32_aligned.deinit();
    const nw_f32_odd = try ctx.alloc(nw + 2);
    defer nw_f32_odd.deinit();
    const nw_bf16_aligned = try ctx.alloc(nw);
    defer nw_bf16_aligned.deinit();
    const nw_bf16_odd = try ctx.alloc(nw + 2);
    defer nw_bf16_odd.deinit();
    for (nw_f32_aligned.floats()) |*v| v.* = 0.5 + rand.float(f32);
    @memcpy(std.mem.sliceAsBytes(nw_f32_odd.floats())[pad..][0 .. nw * 4], std.mem.sliceAsBytes(nw_f32_aligned.floats())[0 .. nw * 4]);
    const bf_a = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(nw_bf16_aligned.floats()))[0..nw];
    for (bf_a) |*h| h.* = bf16(0.5 + rand.float(f32));
    @memcpy(std.mem.sliceAsBytes(nw_bf16_odd.floats())[pad..][0 .. nw * 2], std.mem.sliceAsBytes(nw_bf16_aligned.floats())[0 .. nw * 2]);

    const norm_arena = try ctx.alloc(3 * nw);
    defer norm_arena.deinit();
    for (norm_arena.floats()[0..nw]) |*v| v.* = rand.floatNorm(f32);
    for ([_]u32{ 0, 2 }) |dt| {
        const wa = if (dt == 0) nw_f32_aligned else nw_bf16_aligned;
        const wo = if (dt == 0) nw_f32_odd else nw_bf16_odd;
        var p0: gpu.Params = .{ .rows = 1, .x = 0, .xs = nw, .y = nw, .ys = nw, .n = nw, .heads = 1, .w = 0, .dtype = dt, .flags = gpu.flag_has_weight, .eps = 1e-5 };
        var p3 = p0;
        p3.y = 2 * nw;
        p3.w = pad;
        try gpu.dispatch(ctx, "mk_rmsnorm", &.{ wa, norm_arena }, &p0, 32, 32);
        try gpu.dispatch(ctx, "mk_rmsnorm", &.{ wo, norm_arena }, &p3, 32, 32);
        try ctx.finish();
        try testing.expectEqualSlices(u32, norm_arena.structs(u32)[nw .. 2 * nw], norm_arena.structs(u32)[2 * nw .. 3 * nw]);
    }

    // 2. mk_word + mk_load + mk_mlx_sb via mk_linear_q4_r2_t1, mk_mlx_qmm_t, mk_mlx2_qmm
    const rows: u32 = 8;
    const m: u32 = 4;
    const n: u32 = 64;
    const group: u32 = 32;
    var arena_alloc = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_alloc.deinit();
    const q = try quantize(ctx, arena_alloc.allocator(), &r, m, n, group);
    defer {
        q.w.deinit();
        q.s.deinit();
        q.b.deinit();
    }
    const w_odd = try ctx.alloc(q.w.floats().len + 2);
    defer w_odd.deinit();
    const s_odd = try ctx.alloc(q.s.floats().len + 2);
    defer s_odd.deinit();
    const b_odd = try ctx.alloc(q.b.floats().len + 2);
    defer b_odd.deinit();
    const w_bytes = m * n / 2;
    const sb_bytes = m * (n / group) * 2;
    @memcpy(std.mem.sliceAsBytes(w_odd.floats())[pad..][0..w_bytes], std.mem.sliceAsBytes(q.w.floats())[0..w_bytes]);
    @memcpy(std.mem.sliceAsBytes(s_odd.floats())[pad..][0..sb_bytes], std.mem.sliceAsBytes(q.s.floats())[0..sb_bytes]);
    @memcpy(std.mem.sliceAsBytes(b_odd.floats())[pad..][0..sb_bytes], std.mem.sliceAsBytes(q.b.floats())[0..sb_bytes]);

    const x_buf = try ctx.alloc(rows * n + 2 * rows * m);
    defer x_buf.deinit();
    const partials = try ctx.alloc(16);
    defer partials.deinit();
    for (x_buf.floats()[0 .. rows * n]) |*v| v.* = rand.floatNorm(f32);

    const out0 = rows * n;
    const out1 = rows * n + rows * m;
    // q4 fast single-row kernel (mk_word + mk_load)
    var p_ref: gpu.Params = .{ .rows = 1, .x = 0, .xs = n, .y = out0, .ys = m, .n = n, .m = m, .bits = 4, .group = group, .sdtype = 2, .bdtype = 2 };
    var p_odd = p_ref;
    p_odd.w = pad;
    p_odd.s = pad;
    p_odd.b = pad;
    p_odd.y = out1;
    try gpu.dispatch(ctx, "mk_linear_q4_r2_t1", &.{ q.w, q.s, q.b, x_buf }, &p_ref, ((m + 1) / 2) * 32, 32);
    try gpu.dispatch(ctx, "mk_linear_q4_r2_t1", &.{ w_odd, s_odd, b_odd, x_buf }, &p_odd, ((m + 1) / 2) * 32, 32);
    try ctx.finish();
    try testing.expectEqualSlices(u32, x_buf.structs(u32)[out0 .. out0 + m], x_buf.structs(u32)[out1 .. out1 + m]);

    // mlx + mlx2 multi-row kernels (mk_mlx_sb + bytewise code load)
    p_ref.rows = rows;
    p_odd.rows = rows;
    try gpu.dispatch(ctx, "mk_mlx_qmm_t_bf16_g32", &.{ q.w, q.s, q.b, x_buf, partials }, &p_ref, 128, 128);
    try gpu.dispatch(ctx, "mk_mlx_qmm_t_bf16_g32", &.{ w_odd, s_odd, b_odd, x_buf, partials }, &p_odd, 128, 128);
    try ctx.finish();
    try testing.expectEqualSlices(u32, x_buf.structs(u32)[out0 .. out0 + rows * m], x_buf.structs(u32)[out1 .. out1 + rows * m]);

    try gpu.dispatch(ctx, "mk_mlx2_qmm_bf16_g32", &.{ q.w, q.s, q.b, x_buf }, &p_ref, 64, 64);
    try gpu.dispatch(ctx, "mk_mlx2_qmm_bf16_g32", &.{ w_odd, s_odd, b_odd, x_buf }, &p_odd, 64, 64);
    try ctx.finish();
    try testing.expectEqualSlices(u32, x_buf.structs(u32)[out0 .. out0 + rows * m], x_buf.structs(u32)[out1 .. out1 + rows * m]);
}

test "dflash2 kernels match f64 CPU reference" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const ctx = try gpu.open();
    defer ctx.deinit();
    var prng = rng(9001);
    const rand = prng.random();

    // 1. df_bf16_linear (rows=7, m=13 unaligned, k=64), df_bf16_linear_tile (rows=37, m=37, k=64),
    //    hardware MMA df_bf16_matrix8 / df_bf16_matrix32 (rows=7, 37; m=130 with w_rows=192, k=64),
    //    and coalesced df_bf16_linear_2xR_vec / 2xR_vec8 / splitk_rows (rows=7, 8; m=130; k=256).
    for ([_][4]u32{ .{ 7, 13, 13, 64 }, .{ 37, 37, 37, 64 }, .{ 7, 130, 192, 64 }, .{ 37, 130, 192, 64 } }) |shape| {
        const rows = shape[0];
        const m = shape[1];
        const w_rows = shape[2];
        const k = shape[3];
        const mma = (w_rows > m);
        const pad_bytes: u32 = if (!mma and rows <= 8) 2 else 0; // test unaligned BF16 weight offset
        const x_buf = try ctx.alloc(rows * k);
        defer x_buf.deinit();
        const w_buf = try ctx.alloc((w_rows * k + 1) / 2 + 2);
        defer w_buf.deinit();
        const y_buf = try ctx.alloc(rows * m + 64);
        defer y_buf.deinit();
        @memset(y_buf.floats(), -999.0);
        for (x_buf.floats()) |*v| v.* = rand.floatNorm(f32);
        const w_u16 = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(w_buf.floats())[pad_bytes..]);
        const w_f32 = try a.alloc(f32, w_rows * k);
        for (w_f32, 0..) |*wf, idx| {
            const h = bf16(rand.floatNorm(f32) * 0.25);
            w_u16[idx] = h;
            wf.* = fromBf16(h);
        }
        var p: gpu.Params = .{ .w = pad_bytes, .dtype = 2, .rows = rows, .row0 = 0, .x = 0, .xs = k, .y = 0, .ys = m, .n = k, .m = m };
        if (mma) {
            const tiles_n = (@as(usize, m) + 63) / 64;
            if (rows <= 8) {
                try gpu.dispatch(ctx, "df_bf16_matrix8", &.{ x_buf, w_buf, y_buf }, &p, tiles_n * 128, 128);
            } else {
                const tiles_r = (@as(usize, rows) + 31) / 32;
                try gpu.dispatch(ctx, "df_bf16_matrix32", &.{ x_buf, w_buf, y_buf }, &p, tiles_n * tiles_r * 128, 128);
            }
        } else if (rows <= 8) {
            try gpu.dispatch(ctx, "df_bf16_linear", &.{ x_buf, w_buf, y_buf }, &p, ((@as(usize, m) + 15) / 16) * 128, 128);
        } else {
            const tm = (@as(usize, m) + 31) / 32;
            const tr = (@as(usize, rows) + 31) / 32;
            try gpu.dispatch(ctx, "df_bf16_linear_tile", &.{ x_buf, w_buf, y_buf }, &p, tm * tr * 128, 128);
        }
        try ctx.finish();
        const yf = y_buf.floats();
        const xf = x_buf.floats();
        const tol: f64 = if (mma) 2e-3 else 1e-4;
        for (0..rows) |r| {
            for (0..m) |j| {
                var ref_sum: f64 = 0;
                for (0..k) |kk| {
                    const xv: f64 = if (mma) fromBf16(bf16(xf[r * k + kk])) else xf[r * k + kk];
                    ref_sum += xv * w_f32[j * k + kk];
                }
                try close(ref_sum, yf[r * m + j], tol);
            }
        }
        if (mma) try testing.expectEqual(@as(f32, -999.0), yf[rows * m]);
    }

    // 2. df_grouped_dyn_conv (stage 0 prepare + stage 1 finish + residual)
    {
        const B: u32 = 5;
        const H: u32 = 16;
        const grp_sz: u32 = 4;
        const groups: u32 = H / grp_sz;
        const taps: u32 = 2;
        const dyn_w: u32 = 2 * taps * groups;
        const ab = try ctx.alloc(B * H * 4 + B * dyn_w);
        defer ab.deinit();
        const base_buf = try ctx.alloc((2 * taps * H + 1) / 2);
        defer base_buf.deinit();
        const af = ab.floats();
        const x0: u32 = 0;
        const res0: u32 = B * H;
        const y0: u32 = 2 * B * H;
        const dyn0: u32 = 4 * B * H;
        for (af[x0 .. x0 + B * H]) |*v| v.* = rand.floatNorm(f32);
        for (af[res0 .. res0 + B * H]) |*v| v.* = rand.floatNorm(f32);
        for (af[dyn0 .. dyn0 + B * dyn_w]) |*v| v.* = rand.floatNorm(f32) * 0.3;
        const bu16 = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(base_buf.floats()));
        for (0..2 * taps * H) |i| bu16[i] = bf16(rand.floatNorm(f32) * 0.5);

        for ([_]u32{ 0, 1 }) |stage| {
            var p: gpu.Params = .{
                .rows = B,
                .row0 = 0,
                .kind = stage,
                .heads = groups,
                .dim = grp_sz,
                .taps = taps,
                .n = H,
                .x = x0,
                .xs = H,
                .y = y0,
                .ys = H,
                .z = dyn0,
                .zs = dyn_w,
                .pad_r = res0,
                .pad_k = H,
                .w = 0,
                .dtype = 2,
            };
            try gpu.dispatch(ctx, "df_grouped_dyn_conv", &.{ ab, base_buf }, &p, @as(usize, B) * H, 256);
            try ctx.finish();
            for (0..B) |r| {
                for (0..H) |c| {
                    var acc: f64 = 0;
                    const g = c / grp_sz;
                    for (0..taps) |off| {
                        if (r >= off) {
                            const xv: f64 = af[x0 + (r - off) * H + c];
                            const bw: f64 = fromBf16(bu16[(stage * taps + off) * H + c]);
                            const dw: f64 = af[dyn0 + r * dyn_w + (stage * taps + off) * groups + g];
                            acc += bw * xv + dw * xv;
                        }
                    }
                    if (stage == 1) acc += af[res0 + r * H + c];
                    try close(acc, af[y0 + r * H + c], 1e-5);
                }
            }
        }
    }

    // 3. df_attention (sliding window BF16 ring wrap-around + bidirectional noise block)
    {
        const B: u32 = 4;
        const ctx_pos: u32 = 10;
        const cap: u32 = 8;
        const window: u32 = 6;
        const Hq: u32 = 4;
        const Hkv: u32 = 2;
        const D: u32 = 64;
        const q_dim = Hq * D;
        const kv_dim = Hkv * D;
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));

        const ab = try ctx.alloc(B * (2 * q_dim + 2 * kv_dim));
        defer ab.deinit();
        const k_ring = try ctx.alloc((cap * kv_dim + 1) / 2);
        defer k_ring.deinit();
        const v_ring = try ctx.alloc((cap * kv_dim + 1) / 2);
        defer v_ring.deinit();

        const af = ab.floats();
        const q_off: u32 = 0;
        const k_off: u32 = B * q_dim;
        const v_off: u32 = k_off + B * kv_dim;
        const out_off: u32 = v_off + B * kv_dim;
        for (af[0..out_off]) |*v| v.* = rand.floatNorm(f32) * 0.4;
        const kr_u16 = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(k_ring.floats()));
        const vr_u16 = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(v_ring.floats()));
        for (0..cap * kv_dim) |i| {
            kr_u16[i] = bf16(rand.floatNorm(f32) * 0.4);
            vr_u16[i] = bf16(rand.floatNorm(f32) * 0.4);
        }

        var ap: gpu.Params = .{
            .rows = B,
            .pos = ctx_pos,
            .heads = Hq,
            .kv_heads = Hkv,
            .dim = D,
            .window = window,
            .capacity = cap,
            .scale = scale,
            .x = q_off,
            .xs = q_dim,
            .y = k_off,
            .ys = kv_dim,
            .z = v_off,
            .zs = kv_dim,
            .every = out_off,
            .pad_k = q_dim,
        };
        try gpu.dispatch(ctx, "df_attention", &.{ ab, k_ring, v_ring }, &ap, @as(usize, B) * Hq * 256, 256);
        try ctx.finish();

        for (0..B) |r| {
            const q_pos = ctx_pos + r;
            const cstart = if (q_pos + 1 > window) @min(ctx_pos, q_pos + 1 - window) else 0;
            const tot = (ctx_pos - cstart) + B;
            for (0..Hq) |h| {
                const kvh = h / (Hq / Hkv);
                var scores = try a.alloc(f64, tot);
                var max_s: f64 = -std.math.inf(f64);
                for (0..tot) |j| {
                    const k_pos = cstart + j;
                    var dot: f64 = 0;
                    for (0..D) |d| {
                        const kv: f64 = if (k_pos < ctx_pos)
                            fromBf16(kr_u16[(k_pos % cap) * kv_dim + kvh * D + d])
                        else
                            af[k_off + (k_pos - ctx_pos) * kv_dim + kvh * D + d];
                        dot += @as(f64, af[q_off + r * q_dim + h * D + d]) * kv;
                    }
                    scores[j] = dot * scale;
                    max_s = @max(max_s, scores[j]);
                }
                var denom: f64 = 0;
                for (scores) |*s| {
                    s.* = @exp(s.* - max_s);
                    denom += s.*;
                }
                for (0..D) |d| {
                    var acc: f64 = 0;
                    for (0..tot) |j| {
                        const k_pos = cstart + j;
                        const vv: f64 = if (k_pos < ctx_pos)
                            fromBf16(vr_u16[(k_pos % cap) * kv_dim + kvh * D + d])
                        else
                            af[v_off + (k_pos - ctx_pos) * kv_dim + kvh * D + d];
                        acc += (scores[j] / denom) * vv;
                    }
                    try close(acc, af[out_off + r * q_dim + h * D + d], 1e-4);
                }
            }
        }
    }

    // 4. df_top16_part + df_top16_merge + df_select_path (after_correction softcap=30.0)
    {
        const rows: u32 = 3;
        const vocab: u32 = 500;
        const rank: u32 = 64;
        const top_k: u32 = 16;
        const shards: u32 = 64;
        const anchor: u32 = 17;
        const softcap: f32 = 30.0;

        const logits = try ctx.alloc(rows * vocab);
        defer logits.deinit();
        const part_v = try ctx.alloc(rows * shards * top_k);
        defer part_v.deinit();
        const part_i = try ctx.alloc(rows * shards * top_k);
        defer part_i.deinit();
        const top_v = try ctx.alloc(rows * top_k);
        defer top_v.deinit();
        const top_i = try ctx.alloc(rows * top_k);
        defer top_i.deinit();
        const h_sel = try ctx.alloc(rows * rank);
        defer h_sel.deinit();
        const pred_cb = try ctx.alloc((vocab * rank + 1) / 2);
        defer pred_cb.deinit();
        const succ_cb = try ctx.alloc((vocab * rank + 1) / 2);
        defer succ_cb.deinit();
        const out_tok = try ctx.alloc(1 + rows);
        defer out_tok.deinit();

        const lf = logits.floats();
        for (lf) |*v| v.* = rand.floatNorm(f32) * 15.0;
        const hf = h_sel.floats();
        for (hf) |*v| v.* = rand.floatNorm(f32) * 0.2;
        const pu16 = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(pred_cb.floats()));
        const su16 = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(succ_cb.floats()));
        for (0..vocab * rank) |i| {
            pu16[i] = bf16(rand.floatNorm(f32) * 0.25);
            su16[i] = bf16(rand.floatNorm(f32) * 0.25);
        }

        var p1: gpu.Params = .{ .rows = rows, .x = 0, .xs = vocab, .m = vocab, .heads = shards, .n = top_k };
        var p2: gpu.Params = .{ .rows = rows, .heads = shards, .n = top_k };
        var p3: gpu.Params = .{ .rows = rows, .n = rank, .m = top_k, .pos = anchor, .x = 0, .xs = rank, .dtype = 2, .eps = softcap };
        try gpu.dispatch(ctx, "df_top16_part", &.{ logits, part_v, part_i }, &p1, rows * shards * 256, 256);
        try gpu.dispatch(ctx, "df_top16_merge", &.{ part_v, part_i, top_v, top_i }, &p2, rows * 256, 256);
        try gpu.dispatch(ctx, "df_select_path", &.{ h_sel, pred_cb, succ_cb, top_v, top_i, out_tok }, &p3, 512, 512);
        try ctx.finish();

        const ot = out_tok.structs(u32);
        try testing.expectEqual(anchor, ot[0]);
        var prev: u32 = anchor;
        for (0..rows) |pos| {
            var used = try a.alloc(bool, vocab);
            @memset(used, false);
            var best_s: f64 = -std.math.inf(f64);
            var best_c: u32 = 0;
            for (0..top_k) |_| {
                var bv: f32 = -std.math.inf(f32);
                var bi: u32 = 0;
                for (0..vocab) |vid| {
                    if (used[vid]) continue;
                    const val = lf[pos * vocab + vid];
                    if (val > bv) {
                        bv = val;
                        bi = @intCast(vid);
                    }
                }
                used[bi] = true;
                var dot: f64 = 0;
                for (0..rank) |d| {
                    dot += @as(f64, fromBf16(pu16[prev * rank + d])) * hf[pos * rank + d] * fromBf16(su16[bi * rank + d]);
                }
                const sc = @as(f64, softcap) * std.math.tanh((@as(f64, bv) + dot) / @as(f64, softcap));
                if (sc > best_s) {
                    best_s = sc;
                    best_c = bi;
                }
            }
            prev = best_c;
            try testing.expectEqual(prev, ot[1 + pos]);
        }

        // 4b. Verify D-cut `kind = 1` exact post-selector softmax confidence matches f64 CPU reference within 1e-4.
        const part_vc = try ctx.alloc(rows * shards * (top_k + 2));
        defer part_vc.deinit();
        const part_ic = try ctx.alloc(rows * shards * top_k);
        defer part_ic.deinit();
        const top_vc = try ctx.alloc(rows * (top_k + 1));
        defer top_vc.deinit();
        const top_ic = try ctx.alloc(rows * top_k);
        defer top_ic.deinit();
        const out_tok_c = try ctx.alloc(2 * (1 + rows));
        defer out_tok_c.deinit();

        var p1c = p1;
        p1c.kind = 1;
        p1c.eps = softcap;
        var p2c = p2;
        p2c.kind = 1;
        p2c.eps = softcap;
        var p3c = p3;
        p3c.kind = 1;

        try gpu.dispatch(ctx, "df_top16_part", &.{ logits, part_vc, part_ic }, &p1c, rows * shards * 256, 256);
        try gpu.dispatch(ctx, "df_top16_merge", &.{ part_vc, part_ic, top_vc, top_ic }, &p2c, rows * 256, 256);
        try gpu.dispatch(ctx, "df_select_path", &.{ h_sel, pred_cb, succ_cb, top_vc, top_ic, out_tok_c }, &p3c, 512, 512);
        try ctx.finish();

        const otc = out_tok_c.structs(u32);
        for (0..1 + rows) |i| try testing.expectEqual(ot[i], otc[i]);

        var prev_c: u32 = anchor;
        for (0..rows) |pos| {
            var used = try a.alloc(bool, vocab);
            @memset(used, false);
            var post_scores = try a.alloc(f64, vocab);
            for (0..vocab) |vid| {
                const raw: f64 = lf[pos * vocab + vid];
                post_scores[vid] = @as(f64, softcap) * std.math.tanh(raw / @as(f64, softcap));
            }
            var best_s: f64 = -std.math.inf(f64);
            var best_vid: u32 = 0;
            for (0..top_k) |_| {
                var bv: f32 = -std.math.inf(f32);
                var bi: u32 = 0;
                for (0..vocab) |vid| {
                    if (used[vid]) continue;
                    const val = lf[pos * vocab + vid];
                    if (val > bv) {
                        bv = val;
                        bi = @intCast(vid);
                    }
                }
                used[bi] = true;
                var dot: f64 = 0;
                for (0..rank) |d| {
                    dot += @as(f64, fromBf16(pu16[prev_c * rank + d])) * hf[pos * rank + d] * fromBf16(su16[bi * rank + d]);
                }
                const sc = @as(f64, softcap) * std.math.tanh((@as(f64, bv) + dot) / @as(f64, softcap));
                post_scores[bi] = sc;
                if (sc > best_s) {
                    best_s = sc;
                    best_vid = bi;
                }
            }
            var max_all: f64 = -std.math.inf(f64);
            for (post_scores) |s| max_all = @max(max_all, s);
            var z_all: f64 = 0;
            for (post_scores) |s| z_all += @exp(s - max_all);
            const cpu_conf = @exp(best_s - max_all) / z_all;
            const gpu_conf: f32 = @bitCast(otc[1 + rows + pos]);
            try testing.expectApproxEqAbs(cpu_conf, @as(f64, gpu_conf), 1e-4);
            prev_c = best_vid;
        }
    }

    // 5. Coalesced df_bf16_linear_2xR_vec8, df_bf16_linear_2xR_vec, df_bf16_linear_splitk_rows
    //    (rows = 7, 8; m = 130 unaligned mod-4; k = 256; including round_in / round_out).
    for ([_]u32{ 7, 8 }) |rows| {
        const m: u32 = 130;
        const k: u32 = 256;
        const x_buf = try ctx.alloc(rows * k);
        defer x_buf.deinit();
        const w_buf = try ctx.alloc((m * k + 1) / 2 + 4);
        defer w_buf.deinit();
        const y_buf = try ctx.alloc(rows * m + 32);
        defer y_buf.deinit();
        for (x_buf.floats()) |*v| v.* = rand.floatNorm(f32);
        const w_u16 = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(w_buf.floats()));
        const w_f32 = try a.alloc(f32, m * k);
        for (w_f32, 0..) |*wf, idx| {
            const h = bf16(rand.floatNorm(f32) * 0.25);
            w_u16[idx] = h;
            wf.* = fromBf16(h);
        }
        const names = [_][:0]const u8{ "df_bf16_linear_2xR_vec8", "df_bf16_linear_2xR_vec", "df_bf16_linear_splitk_rows", "df_bf16_mma_m8n16" };
        for (names, 0..) |kname, ki| {
            const flags: u32 = if (ki == 0) (gpu.flag_round_bf16 | gpu.flag_round_out) else gpu.flag_round_out;
            @memset(y_buf.floats(), -999.0);
            var p: gpu.Params = .{ .w = 0, .dtype = 2, .rows = rows, .row0 = 0, .x = 0, .xs = k, .y = 0, .ys = m, .n = k, .m = m, .flags = flags };
            if (ki == 2) {
                try gpu.dispatch(ctx, kname, &.{ x_buf, w_buf, y_buf }, &p, @as(usize, m) * 256, 256);
            } else if (ki == 3) {
                try gpu.dispatch(ctx, kname, &.{ x_buf, w_buf, y_buf }, &p, ((@as(usize, m) + 15) / 16) * 64, 64);
            } else {
                try gpu.dispatch(ctx, kname, &.{ x_buf, w_buf, y_buf }, &p, ((@as(usize, m) + 1) / 2) * 32, 128);
            }
            try ctx.finish();
            const yf = y_buf.floats();
            const xf = x_buf.floats();
            const use_bf16_x = (flags & gpu.flag_round_bf16) != 0 or ki == 3;
            for (0..rows) |r| {
                for (0..m) |j| {
                    var ref_sum: f64 = 0;
                    for (0..k) |kk| {
                        const xv: f64 = if (use_bf16_x) fromBf16(bf16(xf[r * k + kk])) else xf[r * k + kk];
                        ref_sum += xv * w_f32[j * k + kk];
                    }
                    const ref_val: f64 = fromBf16(bf16(@floatCast(ref_sum)));
                    try close(ref_val, yf[r * m + j], 2e-3);
                }
            }
            try testing.expectEqual(@as(f32, -999.0), yf[rows * m]);
        }
    }

    // 6. df_bf16_mma_m8n16_direct (splits = 1 and splits = 4 + df_bf16_splitk_reduce).
    for ([_]u32{ 7, 8 }) |rows| {
        const m: u32 = 128;
        const k: u32 = 256;
        const x_buf = try ctx.alloc(rows * k);
        defer x_buf.deinit();
        const w_buf = try ctx.alloc((m * k + 1) / 2 + 4);
        defer w_buf.deinit();
        const y_buf = try ctx.alloc(rows * m + 32);
        defer y_buf.deinit();
        const splitk_buf = try ctx.alloc(4 * rows * m);
        defer splitk_buf.deinit();
        for (x_buf.floats()) |*v| v.* = rand.floatNorm(f32);
        const w_u16 = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(w_buf.floats()));
        const w_f32 = try a.alloc(f32, m * k);
        for (w_f32, 0..) |*wf, idx| {
            const h = bf16(rand.floatNorm(f32) * 0.25);
            w_u16[idx] = h;
            wf.* = fromBf16(h);
        }
        const n_tiles: usize = m / 16;
        for ([_]u32{ 1, 4 }) |splits| {
            @memset(y_buf.floats(), -999.0);
            var p: gpu.Params = .{ .w = 0, .dtype = 2, .rows = rows, .row0 = 0, .x = 0, .xs = k, .y = 0, .ys = m, .n = k, .m = m, .taps = splits, .flags = gpu.flag_round_out };
            if (splits == 1) {
                try gpu.dispatch(ctx, "df_bf16_mma_m8n16_direct", &.{ x_buf, w_buf, y_buf }, &p, n_tiles * 64, 64);
            } else {
                try gpu.dispatch(ctx, "df_bf16_mma_m8n16_direct", &.{ x_buf, w_buf, splitk_buf }, &p, @as(usize, splits) * n_tiles * 64, 64);
                try gpu.dispatch(ctx, "df_bf16_splitk_reduce", &.{ splitk_buf, y_buf }, &p, @as(usize, rows) * (m / 4), 256);
            }
            try ctx.finish();
            const yf = y_buf.floats();
            const xf = x_buf.floats();
            for (0..rows) |r| {
                for (0..m) |j| {
                    var ref_sum: f64 = 0;
                    for (0..k) |kk| {
                        const xv: f64 = fromBf16(bf16(xf[r * k + kk]));
                        ref_sum += xv * w_f32[j * k + kk];
                    }
                    const ref_val: f64 = fromBf16(bf16(@floatCast(ref_sum)));
                    try close(ref_val, yf[r * m + j], 2e-3);
                }
            }
            try testing.expectEqual(@as(f32, -999.0), yf[rows * m]);
        }
    }

    // 7. mk_bf16_mma_m8n8_intg_splitk: accuracy vs reference and 0-ULP rows=1 vs rows=7,8 parity.
    for ([_]struct { m: u32, n: u32, check_cpu: bool }{
        .{ .m = 576, .n = 256, .check_cpu = true },
        .{ .m = 1024, .n = 2304, .check_cpu = false },
        .{ .m = 2304, .n = 3072, .check_cpu = false },
    }) |shape| {
        const m = shape.m;
        const k = shape.n;
        const max_rows: u32 = 8;
        const xs: u32 = k + 4;
        const ys: u32 = m + 3;
        const x_buf = try ctx.alloc((max_rows + 2) * xs);
        defer x_buf.deinit();
        const w_buf = try ctx.alloc((m * k + 1) / 2 + 4);
        defer w_buf.deinit();
        const y_batch = try ctx.alloc((max_rows + 2) * ys);
        defer y_batch.deinit();
        const y_one = try ctx.alloc((max_rows + 2) * ys);
        defer y_one.deinit();

        const xf = x_buf.floats();
        for (xf) |*v| v.* = rand.floatNorm(f32);
        const w_u16 = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(w_buf.floats()));
        for (0..@as(usize, m) * k) |idx| w_u16[idx] = bf16(rand.floatNorm(f32) * 0.25);

        for ([_]u32{ 7, 8 }) |rows| {
            const row0: u32 = if (rows == 7) 1 else 0;
            @memset(y_batch.floats(), -999.0);
            @memset(y_one.floats(), -999.0);
            var pb: gpu.Params = .{ .w = 0, .dtype = 2, .rows = rows, .row0 = row0, .x = 0, .xs = xs, .y = 0, .ys = ys, .n = k, .m = m, .flags = gpu.flag_round_out };
            try gpu.dispatch(ctx, "mk_bf16_mma_m8n8_intg_splitk", &.{ x_buf, w_buf, y_batch }, &pb, @as(usize, m / 8) * 128, 128);
            for (0..rows) |r| {
                var p1 = pb;
                p1.rows = 1;
                p1.row0 = row0 + @as(u32, @intCast(r));
                try gpu.dispatch(ctx, "mk_bf16_mma_m8n8_intg_splitk", &.{ x_buf, w_buf, y_one }, &p1, @as(usize, m / 8) * 128, 128);
            }
            try ctx.finish();

            const bu = y_batch.structs(u32);
            const ou = y_one.structs(u32);
            for (0..rows) |r| {
                const rr = row0 + @as(u32, @intCast(r));
                try testing.expectEqualSlices(u32, ou[rr * ys ..][0..m], bu[rr * ys ..][0..m]);
            }
            if (shape.check_cpu) {
                const yf = y_batch.floats();
                for (0..rows) |r| {
                    const rr = row0 + @as(u32, @intCast(r));
                    for (0..m) |j| {
                        var ref_sum: f64 = 0;
                        for (0..k) |kk| {
                            const xv: f64 = fromBf16(bf16(xf[rr * xs + kk]));
                            ref_sum += xv * @as(f64, fromBf16(w_u16[j * k + kk]));
                        }
                        const ref_val: f64 = fromBf16(bf16(@floatCast(ref_sum)));
                        try close(ref_val, yf[rr * ys + j], 2e-3);
                    }
                }
            }
            try testing.expectEqual(@as(f32, -999.0), y_batch.floats()[(row0 + rows) * ys]);
        }
    }

    // 8. mk_bf16_controller_merge_mma: accuracy vs mk_bf16_controller_merge and 0-ULP rows=1 vs rows=7,8 parity.
    {
        const m: u32 = 256;
        const n: u32 = 64;
        const max_rows: u32 = 8;
        const row0: u32 = 1;
        const total_r = row0 + max_rows;
        const xs: u32 = n + 4;
        const hs: u32 = m + 4;
        const x_off: u32 = 0;
        const h_off: u32 = total_r * xs;
        const msg_off: u32 = h_off + total_r * hs;
        const ref_off: u32 = msg_off + total_r * hs;
        const mma_off: u32 = ref_off + total_r * hs;
        const one_off: u32 = mma_off + total_r * hs;
        const cm_buf = try ctx.alloc(one_off + total_r * hs);
        defer cm_buf.deinit();
        const wf_buf = try ctx.alloc((m * n + 1) / 2 + 8);
        defer wf_buf.deinit();
        const wg_buf = try ctx.alloc((m * n + 1) / 2 + 8);
        defer wg_buf.deinit();

        const af = cm_buf.floats();
        for (af[x_off..h_off]) |*v| v.* = fromBf16(bf16(rand.floatNorm(f32) * 0.35));
        for (af[h_off..ref_off]) |*v| v.* = rand.floatNorm(f32) * 0.35;
        const wf_u16 = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(wf_buf.floats()));
        const wg_u16 = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(wg_buf.floats()));
        for (0..@as(usize, m) * n) |idx| {
            wf_u16[idx] = bf16(rand.floatNorm(f32) * 0.2);
            wg_u16[idx] = bf16(rand.floatNorm(f32) * 0.2);
        }

        for ([_]u32{ 7, 8 }) |rows| {
            @memset(af[ref_off..], -999.0);
            var pr: gpu.Params = .{
                .w = 0,
                .s = 0,
                .rows = rows,
                .row0 = row0,
                .x = x_off,
                .xs = xs,
                .y = h_off,
                .ys = hs,
                .z = msg_off,
                .zs = hs,
                .every = ref_off,
                .pad_k = hs,
                .n = n,
                .m = m,
                .flags = gpu.flag_round_bf16,
            };
            try gpu.dispatch(ctx, "mk_bf16_controller_merge", &.{ wf_buf, wg_buf, cm_buf }, &pr, @as(usize, rows) * (m / 4) * 32, 128);
            var pm = pr;
            pm.every = mma_off;
            try gpu.dispatch(ctx, "mk_bf16_controller_merge_mma", &.{ wf_buf, wg_buf, cm_buf }, &pm, @as(usize, m / 16) * 64, 64);
            for (0..rows) |r| {
                var p1 = pm;
                p1.rows = 1;
                p1.row0 = row0 + @as(u32, @intCast(r));
                p1.every = one_off;
                try gpu.dispatch(ctx, "mk_bf16_controller_merge_mma", &.{ wf_buf, wg_buf, cm_buf }, &p1, @as(usize, m / 16) * 64, 64);
            }
            try ctx.finish();

            const au = cm_buf.structs(u32);
            for (0..rows) |r| {
                const rr = row0 + @as(u32, @intCast(r));
                try testing.expectEqualSlices(u32, au[one_off + rr * hs ..][0..m], au[mma_off + rr * hs ..][0..m]);
                for (0..m) |j| {
                    try close(af[ref_off + rr * hs + j], af[mma_off + rr * hs + j], 8e-3);
                }
            }
            try testing.expectEqual(@as(f32, -999.0), af[mma_off + (row0 + rows) * hs]);
        }
    }
}

test "inkling 1xR, 2xR, and splitk_rows bf16 kernels match T=1 kernels bit-for-bit" {
    const ctx = try gpu.open();
    defer ctx.deinit();
    var prng = rng(202604);
    const rand = prng.random();

    // 1. mk_bf16_linear_{2xR_vec8, 1xR_vec8} == mk_bf16_linear_4x1_vec8 (rows = 2, 7, 8, m = 130)
    //    and mk_bf16_linear_2xR_softcap_vec8 == mk_bf16_linear_4x1_softcap_vec8 (rows = 7, 8, m = 130 & 131).
    for ([_]u32{ 130, 131 }) |m| {
        const max_rows: u32 = 8;
        const n: u32 = 256;
        const w_buf = try ctx.alloc((m * n + 1) / 2 + 4);
        defer w_buf.deinit();
        const w_u16 = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(w_buf.floats()));
        for (0..m * n) |i| w_u16[i] = bf16(rand.floatNorm(f32) * 0.25);

        const row0: u32 = 1;
        const xs: u32 = n + 4;
        const ys: u32 = m + 3;
        const total_r = row0 + max_rows;
        const ref_off: u32 = total_r * xs;
        const got_off: u32 = ref_off + total_r * ys;
        const one_off: u32 = got_off + total_r * ys;
        const arena = try ctx.alloc(one_off + total_r * ys);
        defer arena.deinit();
        const af = arena.floats();
        for (af[0..ref_off]) |*v| v.* = rand.floatNorm(f32);

        for ([_]u32{ 2, 7, 8 }) |rows| {
            if (m == 130) {
                @memset(af[ref_off..], -777.0);
                for (0..rows) |r| {
                    var p1: gpu.Params = .{ .w = 0, .dtype = 2, .rows = 1, .row0 = row0 + @as(u32, @intCast(r)), .x = 0, .xs = xs, .y = ref_off, .ys = ys, .n = n, .m = m, .flags = gpu.flag_round_out };
                    try gpu.dispatch(ctx, "mk_bf16_linear_4x1_vec8", &.{ w_buf, arena }, &p1, ((@as(usize, m) + 3) / 4) * 32, 128);
                }
                var pr: gpu.Params = .{ .w = 0, .dtype = 2, .rows = rows, .row0 = row0, .x = 0, .xs = xs, .y = got_off, .ys = ys, .n = n, .m = m, .flags = gpu.flag_round_out };
                try gpu.dispatch(ctx, "mk_bf16_linear_2xR_vec8", &.{ w_buf, arena }, &pr, ((@as(usize, m) + 1) / 2) * 32, 128);
                var p1x = pr;
                p1x.y = one_off;
                try gpu.dispatch(ctx, "mk_bf16_linear_1xR_vec8", &.{ w_buf, arena }, &p1x, @as(usize, m) * 32, 128);
                try ctx.finish();
                for (0..rows) |r| {
                    const rr = row0 + @as(u32, @intCast(r));
                    const u = arena.structs(u32);
                    try testing.expectEqualSlices(u32, u[ref_off + rr * ys ..][0..m], u[got_off + rr * ys ..][0..m]);
                    try testing.expectEqualSlices(u32, u[ref_off + rr * ys ..][0..m], u[one_off + rr * ys ..][0..m]);
                }
            }

            if (rows >= 7) {
                @memset(af[ref_off..], -777.0);
                for (0..rows) |r| {
                    var p1: gpu.Params = .{ .w = 0, .dtype = 2, .rows = 1, .row0 = row0 + @as(u32, @intCast(r)), .x = 0, .xs = xs, .y = ref_off, .ys = ys, .n = n, .m = m, .scale = 30.0 };
                    try gpu.dispatch(ctx, "mk_bf16_linear_4x1_softcap_vec8", &.{ w_buf, arena }, &p1, ((@as(usize, m) + 3) / 4) * 32, 128);
                }
                var ps: gpu.Params = .{ .w = 0, .dtype = 2, .rows = rows, .row0 = row0, .x = 0, .xs = xs, .y = got_off, .ys = ys, .n = n, .m = m, .scale = 30.0 };
                try gpu.dispatch(ctx, "mk_bf16_linear_2xR_softcap_vec8", &.{ w_buf, arena }, &ps, ((@as(usize, m) + 1) / 2) * 32, 128);
                try ctx.finish();
                for (0..rows) |r| {
                    const rr = row0 + @as(u32, @intCast(r));
                    const u = arena.structs(u32);
                    try testing.expectEqualSlices(u32, u[ref_off + rr * ys ..][0..m], u[got_off + rr * ys ..][0..m]);
                }
            }
        }
    }

    // 2. mk_multi_bf16_{2xR_vec8, 1xR_vec8} == mk_multi_bf16_4x1_vec8 for rows = 8 across 3 projections (128, 64, 32).
    {
        const rows: u32 = 8;
        const row0: u32 = 1;
        const n: u32 = 256;
        const ms = [3]u32{ 128, 64, 32 };
        const sum_m: u32 = ms[0] + ms[1] + ms[2];
        const w_buf = try ctx.alloc((sum_m * n + 1) / 2 + 16);
        defer w_buf.deinit();
        const w_u16 = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(w_buf.floats()));
        for (w_u16) |*h| h.* = bf16(rand.floatNorm(f32) * 0.25);

        const total_r = row0 + rows;
        const ref_base: u32 = total_r * n;
        const got_base: u32 = ref_base + total_r * sum_m;
        const one_base: u32 = got_base + total_r * sum_m;
        const arena = try ctx.alloc(one_base + total_r * sum_m);
        defer arena.deinit();
        for (arena.floats()[0..ref_base]) |*v| v.* = rand.floatNorm(f32);

        var x1: gpu.ParamsX = .{ .p = .{ .rows = 1, .row0 = row0, .x = 0, .xs = n, .n = n }, .count = 3, .kind = 0b101 };
        var xr: gpu.ParamsX = .{ .p = .{ .rows = rows, .row0 = row0, .x = 0, .xs = n, .n = n }, .count = 3, .kind = 0b101 };
        var x1r = xr;
        var w_off_b: u64 = 0;
        var cur_ref: u32 = ref_base;
        var cur_got: u32 = got_base;
        var cur_one: u32 = one_base;
        var simds4: usize = 0;
        for (ms, 0..) |mk, idx| {
            x1.mat[idx] = .{ .w = w_off_b, .m = mk, .y = cur_ref, .ys = mk };
            xr.mat[idx] = .{ .w = w_off_b, .m = mk, .y = cur_got, .ys = mk };
            x1r.mat[idx] = .{ .w = w_off_b, .m = mk, .y = cur_one, .ys = mk };
            w_off_b += @as(u64, mk) * n * 2;
            cur_ref += total_r * mk;
            cur_got += total_r * mk;
            cur_one += total_r * mk;
            simds4 += mk / 4;
        }
        for (0..rows) |r| {
            x1.p.row0 = row0 + @as(u32, @intCast(r));
            try gpu.dispatch(ctx, "mk_multi_bf16_4x1_vec8", &.{ w_buf, arena }, &x1, simds4 * 32, 128);
        }
        try gpu.dispatch(ctx, "mk_multi_bf16_2xR_vec8", &.{ w_buf, arena }, &xr, (simds4 * 2) * 32, 128);
        try gpu.dispatch(ctx, "mk_multi_bf16_1xR_vec8", &.{ w_buf, arena }, &x1r, simds4 * 4 * 32, 128);
        try ctx.finish();
        const u = arena.structs(u32);
        for (0..3) |idx| {
            for (0..rows) |r| {
                const rr = row0 + @as(u32, @intCast(r));
                const r0 = x1.mat[idx].y + rr * ms[idx];
                const g0 = xr.mat[idx].y + rr * ms[idx];
                const o0 = x1r.mat[idx].y + rr * ms[idx];
                try testing.expectEqualSlices(u32, u[r0 .. r0 + ms[idx]], u[g0 .. g0 + ms[idx]]);
                try testing.expectEqualSlices(u32, u[r0 .. r0 + ms[idx]], u[o0 .. o0 + ms[idx]]);
            }
        }
    }

    // 3. 1-row-per-TG mk_bf16_linear_splitk_rows == mk_bf16_linear_splitk for rows = 7, 8, m = 64 and m = 24, n = 256.
    for ([_]u32{ 7, 8 }) |rows| {
        for ([_]u32{ 64, 24 }) |m| {
            const row0: u32 = 1;
            const n: u32 = 256;
            const xs: u32 = n + 4;
            const ys: u32 = m + 4;
            const w_buf = try ctx.alloc(m * n / 2 + 4);
            defer w_buf.deinit();
            const w_u16 = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(w_buf.floats()));
            for (w_u16) |*h| h.* = bf16(rand.floatNorm(f32) * 0.25);

            const total_r = row0 + rows;
            const ref_off: u32 = total_r * xs;
            const got_off: u32 = ref_off + total_r * ys;
            const arena = try ctx.alloc(got_off + total_r * ys);
            defer arena.deinit();
            for (arena.floats()[0..ref_off]) |*v| v.* = rand.floatNorm(f32);

            const splitk_threads: usize = @import("inkling_plan.zig").splitk_threads;
            for (0..rows) |r| {
                var p1: gpu.Params = .{ .w = 0, .dtype = 2, .rows = 1, .row0 = row0 + @as(u32, @intCast(r)), .x = 0, .xs = xs, .y = ref_off, .ys = ys, .n = n, .m = m, .flags = gpu.flag_round_out };
                try gpu.dispatch(ctx, "mk_bf16_linear_splitk", &.{ w_buf, arena }, &p1, @as(usize, m) * splitk_threads, splitk_threads);
            }
            var pr: gpu.Params = .{ .w = 0, .dtype = 2, .rows = rows, .row0 = row0, .x = 0, .xs = xs, .y = got_off, .ys = ys, .n = n, .m = m, .flags = gpu.flag_round_out };
            try gpu.dispatch(ctx, "mk_bf16_linear_splitk_rows", &.{ w_buf, arena }, &pr, @as(usize, m) * splitk_threads, splitk_threads);
            try ctx.finish();
            const u = arena.structs(u32);
            for (0..rows) |r| {
                const rr = row0 + @as(u32, @intCast(r));
                try testing.expectEqualSlices(u32, u[ref_off + rr * ys ..][0..m], u[got_off + rr * ys ..][0..m]);
            }
        }
    }
}

test "grouped MoE and multi-row striped attention match T=1 kernels bit-for-bit" {
    const ctx = try gpu.open();
    defer ctx.deinit();
    var prng = rng(202611);
    const rand = prng.random();
    const inkling_plan = @import("inkling_plan.zig");

    // 1. Grouped NVFP4 + MXFP8 MoE (count=1..8; standard E=16 + pair-tile E=64 + quad-tile E=64; round_bf16 = 0 & 1) == 8 single-row T=1 calls bit-for-bit.
    for ([_]struct { experts: u32, tile_mode: u8 }{
        .{ .experts = 16, .tile_mode = 0 },
        .{ .experts = 64, .tile_mode = 1 },
        .{ .experts = 64, .tile_mode = 2 },
    }) |cfg| {
        const rows: u32 = 8;
        const row0: u32 = 1;
        const total_r = row0 + rows;
        const experts: u32 = cfg.experts;
        const top_k: u32 = 8;
        const u_k: u32 = 256;
        const u_n: u32 = 128; // also d_k
        const d_n: u32 = 256;

        const w_up = try ctx.alloc(@as(usize, experts) * 2 * u_n * u_k / 4 + 16);
        defer w_up.deinit();
        const s_up = try ctx.alloc(@as(usize, experts) * 2 * u_n * (u_k / 16) / 4 + 16);
        defer s_up.deinit();
        const w_dn = try ctx.alloc(@as(usize, experts) * d_n * u_n / 4 + 16);
        defer w_dn.deinit();
        const s_dn = try ctx.alloc(@as(usize, experts) * d_n * (u_n / 16) / 4 + 16);
        defer s_dn.deinit();
        const amax_up = try ctx.alloc(experts);
        defer amax_up.deinit();
        const amax_dn = try ctx.alloc(experts);
        defer amax_dn.deinit();
        const denom = try ctx.alloc(1);
        defer denom.deinit();

        const lists = try ctx.alloc(2048);
        defer lists.deinit();
        const partial = try ctx.alloc(rows * top_k * d_n);
        defer partial.deinit();

        const x_off: u32 = 0;
        const r_off: u32 = total_r * u_k;
        const up_ref_off: u32 = r_off + total_r * (2 * top_k);
        const up_grp_off: u32 = up_ref_off + total_r * (top_k * u_n);
        const out_ref_off: u32 = up_grp_off + total_r * (top_k * u_n);
        const out_grp_off: u32 = out_ref_off + total_r * d_n;
        const arena = try ctx.alloc(out_grp_off + total_r * d_n);
        defer arena.deinit();
        const af = arena.floats();

        for (af[x_off..r_off]) |*v| v.* = @as(f32, @floatFromInt(rand.intRangeAtMost(i32, -8, 8))) * 0.125;
        for (amax_up.floats(), amax_dn.floats()) |*au, *ad| {
            au.* = 0.5 + rand.float(f32);
            ad.* = 0.5 + rand.float(f32);
        }
        denom.floats()[0] = 2.0;

        // Distinct top_k=8 routes per row giving every count 1..8 (0->1, 1->2, 3->3, 4->4, 2->5, 6->6, 8->7, 7->8).
        const route_table = [8][8]u32{
            .{ 0, 1, 2, 3, 4, 5, 6, 7 },
            .{ 1, 2, 3, 4, 5, 6, 7, 8 },
            .{ 2, 3, 4, 5, 6, 7, 8, 9 },
            .{ 2, 4, 5, 6, 7, 8, 9, 10 },
            .{ 2, 5, 6, 7, 8, 9, 10, 11 },
            .{ 6, 7, 8, 9, 10, 11, 12, 13 },
            .{ 7, 8, 9, 10, 11, 12, 13, 14 },
            .{ 8, 9, 10, 11, 12, 13, 14, 7 },
        };
        for (0..rows) |r| {
            const rb = r_off + (row0 + r) * (2 * top_k);
            var wsum: f32 = 0;
            for (0..top_k) |s| {
                af[rb + s] = @floatFromInt(route_table[r][s]);
                const wv = @as(f32, @floatFromInt(s + 1)) * 0.125;
                af[rb + top_k + s] = wv;
                wsum += wv;
            }
            for (0..top_k) |s| af[rb + top_k + s] /= wsum;
        }

        // Fill signed random weight bytes (avoiding FP8 e4m3 NaN 0x7f/0xff) and valid FP8 e4m3 scales cleanly.
        for ([_]metal.Buffer{ w_up, w_dn }) |wb| {
            const bytes = std.mem.sliceAsBytes(wb.floats());
            for (bytes) |*b| {
                var bv = rand.int(u8);
                if ((bv & 0x7f) == 0x7f) bv &= 0xfe;
                b.* = bv;
            }
        }
        for ([_]metal.Buffer{ s_up, s_dn }) |sb| {
            const bytes = std.mem.sliceAsBytes(sb.floats());
            for (bytes) |*b| b.* = 0x38 + (rand.int(u8) % 8);
        }

        for ([_]u32{ 0, 1 }) |round_bf16| {
            for ([_]u32{ 1, 0 }) |nvfp4| {
                @memset(af[up_ref_off..], 0);
                const up1_k: [:0]const u8 = if (nvfp4 != 0)
                    (if (round_bf16 != 0) "mk_expert_gate_up_nv16_lut_bf16" else "mk_expert_gate_up_nv16_lut")
                else
                    (if (round_bf16 != 0) "mk_expert_gate_up_mx_lut_bf16" else "mk_expert_gate_up_mx_lut");
                const dn1_k: [:0]const u8 = if (nvfp4 != 0)
                    (if (round_bf16 != 0) "mk_expert_down_nv8_lut_bf16" else "mk_expert_down_nv8_lut")
                else
                    (if (round_bf16 != 0) "mk_expert_down_mx_lut_bf16" else "mk_expert_down_mx_lut");
                const upg_k: [:0]const u8 = switch (cfg.tile_mode) {
                    2 => if (nvfp4 != 0)
                        (if (round_bf16 != 0) "mk_expert_grouped_up_nv16_quad_lut_bf16" else "mk_expert_grouped_up_nv16_quad_lut")
                    else
                        (if (round_bf16 != 0) "mk_expert_grouped_up_mx_quad_lut_bf16" else "mk_expert_grouped_up_mx_quad_lut"),
                    1 => if (nvfp4 != 0)
                        (if (round_bf16 != 0) "mk_expert_grouped_up_nv16_pair_lut_bf16" else "mk_expert_grouped_up_nv16_pair_lut")
                    else
                        (if (round_bf16 != 0) "mk_expert_grouped_up_mx_pair_lut_bf16" else "mk_expert_grouped_up_mx_pair_lut"),
                    else => if (nvfp4 != 0)
                        (if (round_bf16 != 0) "mk_expert_grouped_up_nv16_lut_bf16" else "mk_expert_grouped_up_nv16_lut")
                    else
                        (if (round_bf16 != 0) "mk_expert_grouped_up_mx_lut_bf16" else "mk_expert_grouped_up_mx_lut"),
                };
                const dng_k: [:0]const u8 = switch (cfg.tile_mode) {
                    2 => if (nvfp4 != 0)
                        (if (round_bf16 != 0) "mk_expert_grouped_down_nv8_quad_lut_bf16" else "mk_expert_grouped_down_nv8_quad_lut")
                    else
                        (if (round_bf16 != 0) "mk_expert_grouped_down_mx_quad_lut_bf16" else "mk_expert_grouped_down_mx_quad_lut"),
                    1 => if (nvfp4 != 0)
                        (if (round_bf16 != 0) "mk_expert_grouped_down_nv8_pair_lut_bf16" else "mk_expert_grouped_down_nv8_pair_lut")
                    else
                        (if (round_bf16 != 0) "mk_expert_grouped_down_mx_pair_lut_bf16" else "mk_expert_grouped_down_mx_pair_lut"),
                    else => if (nvfp4 != 0)
                        (if (round_bf16 != 0) "mk_expert_grouped_down_nv8_lut_bf16" else "mk_expert_grouped_down_nv8_lut")
                    else
                        (if (round_bf16 != 0) "mk_expert_grouped_down_mx_lut_bf16" else "mk_expert_grouped_down_mx_lut"),
                };

                for (0..rows) |r| {
                    const rr = row0 + @as(u32, @intCast(r));
                    var eu1: gpu.ExpertParams = .{ .rows = 1, .row0 = rr, .x = x_off, .xs = u_k, .routes = r_off, .rs = 2 * top_k, .y = up_ref_off, .ys = top_k * u_n, .k = u_k, .n = u_n, .experts = experts, .top_k = top_k, .nvfp4 = nvfp4, .round_bf16 = round_bf16, .gate_cap = 20.0, .up_cap = 20.0 };
                    const up_simds = @as(usize, top_k) * (if (nvfp4 != 0) (u_n / 4) else (u_n / 2));
                    try gpu.dispatch(ctx, up1_k, &.{ arena, w_up, s_up, amax_up, denom }, &eu1, up_simds * 32, if (nvfp4 != 0) 128 else 256);
                    var ed1: gpu.ExpertParams = .{ .rows = 1, .row0 = rr, .x = up_ref_off, .xs = top_k * u_n, .routes = r_off, .rs = 2 * top_k, .y = out_ref_off, .ys = d_n, .k = u_n, .n = d_n, .experts = experts, .top_k = top_k, .nvfp4 = nvfp4, .round_bf16 = round_bf16 };
                    if (nvfp4 != 0) {
                        try gpu.dispatch(ctx, dn1_k, &.{ arena, w_dn, s_dn, amax_dn, denom }, &ed1, @as(usize, d_n / 4) * 64, 64);
                    } else {
                        try gpu.dispatch(ctx, dn1_k, &.{ arena, w_dn, s_dn, amax_dn, denom }, &ed1, @as(usize, d_n / 4) * 256, 256);
                    }
                }

                var eug: gpu.ExpertParams = .{ .rows = rows, .row0 = row0, .x = x_off, .xs = u_k, .routes = r_off, .rs = 2 * top_k, .y = up_grp_off, .ys = top_k * u_n, .k = u_k, .n = u_n, .experts = experts, .top_k = top_k, .nvfp4 = nvfp4, .round_bf16 = round_bf16, .gate_cap = 20.0, .up_cap = 20.0 };
                const tb_k: [:0]const u8 = switch (cfg.tile_mode) {
                    2 => "mk_expert_group_quad_tiles",
                    1 => "mk_expert_group_pair_tiles",
                    else => "mk_expert_group_tiles",
                };
                try gpu.dispatch(ctx, tb_k, &.{ arena, lists }, &eug, 256, 256);
                const max_tiles: usize = inkling_plan.moeMaxTiles(experts, rows * top_k);
                const up_units = max_tiles * (if (nvfp4 != 0) (u_n / 4) else (u_n / 2));
                try gpu.dispatch(ctx, upg_k, &.{ arena, w_up, s_up, amax_up, denom, lists, partial }, &eug, up_units * 32, 128);

                var edg: gpu.ExpertParams = .{ .rows = rows, .row0 = row0, .x = up_grp_off, .xs = top_k * u_n, .routes = r_off, .rs = 2 * top_k, .y = out_grp_off, .ys = d_n, .k = u_n, .n = d_n, .experts = experts, .top_k = top_k, .nvfp4 = nvfp4, .round_bf16 = round_bf16 };
                const dn_threads = max_tiles * (d_n / 4) * @as(usize, if (nvfp4 != 0) 8 else 32);
                try gpu.dispatch(ctx, dng_k, &.{ arena, w_dn, s_dn, amax_dn, denom, lists, partial }, &edg, dn_threads, 128);
                try gpu.dispatch(ctx, "mk_expert_combine_sum4", &.{ arena, partial }, &edg, @as(usize, rows) * (d_n / 4), 256);
                try ctx.finish();

                const u = arena.structs(u32);
                for (0..rows) |r| {
                    const rr = row0 + @as(u32, @intCast(r));
                    try testing.expectEqualSlices(u32, u[out_ref_off + rr * d_n ..][0..d_n], u[out_grp_off + rr * d_n ..][0..d_n]);
                }
            }
        }
    }

    // 1b. mk_route_topk_quad_tiles matches mk_route_topk + mk_expert_group_quad_tiles bit-for-bit.
    {
        const rows: u32 = 8;
        const row0: u32 = 1;
        const total_r = row0 + rows;
        const experts: u32 = 128;
        const top_k: u32 = 8;
        const max_tiles = inkling_plan.moeMaxTiles(experts, rows * top_k);
        const list_words = experts + 3 + rows * top_k + 4 * max_tiles;
        const lists_ref = try ctx.alloc(list_words);
        defer lists_ref.deinit();
        const lists_fused = try ctx.alloc(list_words);
        defer lists_fused.deinit();
        const correction = try ctx.alloc(experts);
        defer correction.deinit();
        for (correction.floats()) |*v| v.* = rand.floatNorm(f32) * 0.1;

        const out_ref_off: u32 = total_r * experts;
        const out_fused_off: u32 = out_ref_off + total_r * (2 * top_k);
        const arena = try ctx.alloc(out_fused_off + total_r * (2 * top_k));
        defer arena.deinit();
        const af = arena.floats();
        @memset(af, 0);
        for (af[0..out_ref_off]) |*v| v.* = rand.floatNorm(f32);

        const p_ref: gpu.Params = .{ .rows = rows, .row0 = row0, .x = 0, .xs = experts, .y = out_ref_off, .ys = 2 * top_k, .n = experts, .m = top_k, .s = 0, .eps = 1e-20, .scale = 2.0 };
        var ep_ref: gpu.ExpertParams = .{ .rows = rows, .row0 = row0, .routes = out_ref_off, .rs = 2 * top_k, .experts = experts, .top_k = top_k };
        const p_fused: gpu.Params = .{ .rows = rows, .row0 = row0, .x = 0, .xs = experts, .y = out_fused_off, .ys = 2 * top_k, .n = experts, .m = top_k, .s = 0, .eps = 1e-20, .scale = 2.0 };
        try gpu.dispatch(ctx, "mk_route_topk", &.{ arena, correction }, &p_ref, @as(usize, rows) * 32, 256);
        try gpu.dispatch(ctx, "mk_expert_group_quad_tiles", &.{ arena, lists_ref }, &ep_ref, 256, 256);
        try gpu.dispatch(ctx, "mk_route_topk_quad_tiles", &.{ arena, correction, lists_fused }, &p_fused, 256, 256);
        try ctx.finish();

        const au = arena.structs(u32);
        try testing.expectEqualSlices(u32, au[out_ref_off..][0 .. total_r * 2 * top_k], au[out_fused_off..][0 .. total_r * 2 * top_k]);
        const lr = lists_ref.structs(u32);
        const lf = lists_fused.structs(u32);
        try testing.expectEqualSlices(u32, lr[0 .. experts + 2], lf[0 .. experts + 2]);
        const tc = lr[experts + 1];
        try testing.expect(tc > 0 and tc <= max_tiles);
        const te_off = experts + 2 + rows * top_k;
        try testing.expectEqualSlices(u32, lr[te_off..][0..tc], lf[te_off..][0..tc]);
        try testing.expectEqualSlices(u32, lr[te_off + max_tiles ..][0..tc], lf[te_off + max_tiles ..][0..tc]);
        const pair_off = te_off + 2 * max_tiles;
        const pair_tc = lr[pair_off];
        try testing.expectEqual(pair_tc, lf[pair_off]);
        try testing.expect(pair_tc >= tc and pair_tc <= max_tiles);
        try testing.expectEqualSlices(u32, lr[pair_off + 1 ..][0..pair_tc], lf[pair_off + 1 ..][0..pair_tc]);
        try testing.expectEqualSlices(u32, lr[pair_off + 1 + max_tiles ..][0..pair_tc], lf[pair_off + 1 + max_tiles ..][0..pair_tc]);
        // Verify sorted_routes within each expert holds the exact same multiset of route indices.
        const sr_off = experts + 2;
        var scratch_r: [64]u32 = undefined;
        var scratch_f: [64]u32 = undefined;
        for (0..experts) |e| {
            const s0 = lr[e];
            const s1 = lr[e + 1];
            const n = s1 - s0;
            if (n > 0) {
                @memcpy(scratch_r[0..n], lr[sr_off + s0 ..][0..n]);
                @memcpy(scratch_f[0..n], lf[sr_off + s0 ..][0..n]);
                std.sort.heap(u32, scratch_r[0..n], {}, std.sort.asc(u32));
                std.sort.heap(u32, scratch_f[0..n], {}, std.sort.asc(u32));
                try testing.expectEqualSlices(u32, scratch_r[0..n], scratch_f[0..n]);
            }
        }
    }

    // 2. Multi-row mk_relative_long_keys_inline_fast + mk_relative_long_merge_gated across 64-key stripe boundary (pos 61..68) == T=1 bit-for-bit.
    {
        const rows: u32 = 8;
        const row0: u32 = 1;
        const total_r = row0 + rows;
        const heads: u32 = 3;
        const kv_heads: u32 = 1;
        const dim: u32 = 128;
        const rel_dim: u32 = 16;
        const rel_ext: u32 = 16;
        const pos0: u32 = 60; // row0=1 -> positions 61..68 (visible=62..69, crossing 64->65 1->2 stripes)
        const capacity: u32 = 80;
        const half_keys = try ctx.alloc((capacity + 16) * dim / 2);
        defer half_keys.deinit();
        const half_vals = try ctx.alloc((capacity + 16) * dim / 2);
        defer half_vals.deinit();
        const rel_w = try ctx.alloc((rel_dim * rel_ext + 1) / 2);
        defer rel_w.deinit();

        for ([_]metal.Buffer{ half_keys, half_vals }) |b| {
            const h16 = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(b.floats()));
            for (h16) |*h| h.* = bf16(rand.floatNorm(f32) * 0.25);
        }
        const rw16 = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(rel_w.floats()));
        for (rw16) |*h| h.* = bf16(rand.floatNorm(f32) * 0.25);

        const q_w = heads * dim;
        const r_w = heads * rel_dim;
        const q_off: u32 = 0;
        const r_off: u32 = total_r * q_w;
        const g_off: u32 = r_off + total_r * r_w;
        const s_off: u32 = g_off + total_r * q_w;
        const out_ref_off: u32 = s_off + total_r * heads;
        const out_grp_off: u32 = out_ref_off + total_r * q_w;
        const arena = try ctx.alloc(out_grp_off + total_r * q_w);
        defer arena.deinit();
        for (arena.floats()[0..out_ref_off]) |*v| v.* = rand.floatNorm(f32) * 0.25;

        const max_taps: u32 = 2;
        const parts = try ctx.alloc(rows * heads * max_taps * 130);
        defer parts.deinit();

        for (0..rows) |r| {
            const rr = row0 + @as(u32, @intCast(r));
            const vis = pos0 + rr + 1;
            const taps: u32 = (vis + 63) / 64;
            var p1: gpu.Params = .{
                .rows = 1,
                .row0 = rr,
                .pos = pos0,
                .x = q_off,
                .xs = q_w,
                .z = r_off,
                .zs = r_w,
                .s = s_off,
                .every = heads,
                .w = 0,
                .heads = heads,
                .kv_heads = kv_heads,
                .dim = dim,
                .m = rel_ext,
                .window = 0,
                .capacity = capacity,
                .scale = 1.0 / @sqrt(128.0),
                .taps = taps,
            };
            try gpu.dispatch(ctx, "mk_relative_long_keys_inline_fast", &.{ arena, half_keys, half_vals, parts, rel_w }, &p1, @as(usize, kv_heads) * taps * 256, 256);
            p1.y = out_ref_off;
            p1.ys = q_w;
            p1.z = g_off;
            p1.zs = q_w;
            p1.flags = gpu.flag_round_bf16 | gpu.flag_round_out;
            try gpu.dispatch(ctx, "mk_relative_long_merge_gated", &.{ arena, parts }, &p1, @as(usize, heads) * 128, 128);
        }

        var pg: gpu.Params = .{
            .rows = rows,
            .row0 = row0,
            .pos = pos0,
            .x = q_off,
            .xs = q_w,
            .z = r_off,
            .zs = r_w,
            .s = s_off,
            .every = heads,
            .w = 0,
            .heads = heads,
            .kv_heads = kv_heads,
            .dim = dim,
            .m = rel_ext,
            .window = 0,
            .capacity = capacity,
            .scale = 1.0 / @sqrt(128.0),
            .taps = max_taps,
        };
        try gpu.dispatch(ctx, "mk_relative_long_keys_inline_fast", &.{ arena, half_keys, half_vals, parts, rel_w }, &pg, @as(usize, rows) * kv_heads * max_taps * 256, 256);
        pg.y = out_grp_off;
        pg.ys = q_w;
        pg.z = g_off;
        pg.zs = q_w;
        pg.flags = gpu.flag_round_bf16 | gpu.flag_round_out;
        try gpu.dispatch(ctx, "mk_relative_long_merge_gated", &.{ arena, parts }, &pg, @as(usize, rows) * heads * 128, 128);
        try ctx.finish();

        const u = arena.structs(u32);
        for (0..rows) |r| {
            const rr = row0 + @as(u32, @intCast(r));
            try testing.expectEqualSlices(u32, u[out_ref_off + rr * q_w ..][0..q_w], u[out_grp_off + rr * q_w ..][0..q_w]);
        }
    }
}

test "inkling 2p remap, MMA tile, router group, and DFlash GQA-4 constants match Lean specs" {
    const inkling = @import("inkling_plan.zig");
    try testing.expectEqual(@as(u32, 36), inkling.inkling_2p_visits);
    try testing.expectEqual(@as(u32, 37), inkling.dflash_2p_traces);
    try testing.expectEqual(@as(u32, 5), inkling.dflash_2p_remap_0);
    try testing.expectEqual(@as(u32, 23), inkling.dflash_2p_remap_1);
    try testing.expectEqual(@as(u32, 29), inkling.dflash_2p_remap_2);
    try testing.expectEqual(@as(u32, 16), inkling.bf16_mma_tile_n16);
    try testing.expectEqual(@as(u32, 32), inkling.bf16_mma_tile_n32);
    try testing.expectEqual(@as(u32, 200064), inkling.unembed_padded_vocab);
    try testing.expect(inkling.unembed_padded_vocab <= inkling.vocab);
    try testing.expectEqual(@as(u32, 128), inkling.route_group_max_experts);
    try testing.expectEqual(@as(u32, 64), inkling.route_group_max_pairs);
    try testing.expectEqual(@as(u32, 32), inkling.dflash_heads);
    try testing.expectEqual(@as(u32, 8), inkling.dflash_kv_heads);
    try testing.expectEqual(@as(u32, 4), inkling.dflash_gqa4_ratio);
    try testing.expectEqual(@as(u32, 128), inkling.dflash_head_dim);
    try testing.expectEqual(@as(u32, 2048), inkling.dflash_ring_cap);
}

test "BF16 MMA LoopCD fixed and dual softcap direct match CPU reference and rows=1 vs rows=8 bit-for-bit" {
    const ctx = try gpu.open();
    defer ctx.deinit();

    var prng = std.Random.DefaultPrng.init(0x7c0d_100b);
    const rand = prng.random();
    const rows: u32 = 8;
    const m: u32 = 128;
    const n: u32 = 128;
    const scale: f32 = 30.0;
    const omega: f32 = 0.6;

    const x_s_off: u32 = 0;
    const x_w_off: u32 = rows * n;
    const out_s_off: u32 = x_w_off + rows * n;
    const out_w_off: u32 = out_s_off + rows * m;
    const ref_s_off: u32 = out_w_off + rows * m;
    const ref_w_off: u32 = ref_s_off + rows * m;
    const arena = try ctx.alloc(ref_w_off + rows * m);
    defer arena.deinit();

    const weights = try ctx.alloc((@as(usize, m) * n) / 2);
    defer weights.deinit();
    const w16 = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(weights.floats()));
    for (w16) |*h| h.* = bf16(rand.floatNorm(f32) * 0.12);

    const af = arena.floats();
    for (af[0 .. rows * n], 0..) |*v, idx| {
        const vv = fromBf16(bf16(rand.floatNorm(f32) * 0.25));
        v.* = vv;
        af[x_w_off + idx] = fromBf16(bf16(rand.floatNorm(f32) * 0.25));
    }

    inline for (.{ false, true }) |adaptive| {
        @memset(af[out_s_off..], -9.0);
        const kname: [:0]const u8 = if (adaptive) "mk_bf16_mma_m8n32_softcap_dual_direct" else "mk_bf16_mma_m8n32_softcap_loopcd_direct";
        var pg: gpu.Params = .{
            .rows = rows,
            .row0 = 0,
            .x = x_s_off,
            .xs = n,
            .z = x_w_off,
            .zs = n,
            .y = out_s_off,
            .ys = m,
            .every = out_w_off,
            .pad_k = m,
            .n = n,
            .m = m,
            .scale = scale,
            .eps = omega,
        };
        try gpu.dispatch(ctx, kname, &.{ weights, arena }, &pg, ((@as(usize, m) + 31) / 32) * 128, 128);

        for (0..rows) |r| {
            var p1 = pg;
            p1.rows = 1;
            p1.row0 = @intCast(r);
            p1.y = ref_s_off;
            p1.every = ref_w_off;
            try gpu.dispatch(ctx, kname, &.{ weights, arena }, &p1, ((@as(usize, m) + 31) / 32) * 128, 128);
        }
        try ctx.finish();

        const au = arena.structs(u32);
        try testing.expectEqualSlices(u32, au[ref_s_off..][0 .. rows * m], au[out_s_off..][0 .. rows * m]);
        if (adaptive) {
            try testing.expectEqualSlices(u32, au[ref_w_off..][0 .. rows * m], au[out_w_off..][0 .. rows * m]);
        }

        // Check against CPU BF16 reference
        for (0..rows) |r| {
            for (0..m) |col| {
                var sum_s: f64 = 0;
                var sum_w: f64 = 0;
                for (0..n) |k| {
                    const wf: f64 = fromBf16(w16[col * n + k]);
                    sum_s += @as(f64, fromBf16(bf16(af[x_s_off + r * n + k]))) * wf;
                    sum_w += @as(f64, fromBf16(bf16(af[x_w_off + r * n + k]))) * wf;
                }
                const ss = std.math.tanh(@as(f32, @floatCast(sum_s)) / scale) * scale;
                const sw = std.math.tanh(@as(f32, @floatCast(sum_w)) / scale) * scale;
                const exp_s = if (adaptive) ss else ss + omega * (ss - sw);
                try close(exp_s, af[out_s_off + r * m + col], 2e-2);
                if (adaptive) try close(sw, af[out_w_off + r * m + col], 2e-2);
            }
        }
    }
}

test "BF16 verify MMA multi m8n16 direct matches reference across rows=1..8" {
    const ctx = try gpu.open();
    defer ctx.deinit();

    var prng = rng(0x2026_1129);
    const rand = prng.random();

    // 1. mk_multi_bf16_mma_m8n16_direct with mixed sizes (m = 32, 24, 64, n = 256, kind = 0b101).
    {
        const rows: u32 = 8;
        const row0: u32 = 1;
        const n: u32 = 256;
        const ms = [3]u32{ 32, 24, 64 };
        const sum_m: u32 = ms[0] + ms[1] + ms[2];
        const w_buf = try ctx.alloc((sum_m * n) / 2 + 16);
        defer w_buf.deinit();
        const w16 = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(w_buf.floats()));
        for (w16) |*h| h.* = bf16(rand.floatNorm(f32) * 0.25);

        const total_r = row0 + rows;
        const xs = n + 4;
        const vec_base = total_r * xs;
        const mma_base = vec_base + total_r * sum_m;
        const self_base = mma_base + total_r * sum_m;
        const arena = try ctx.alloc(self_base + total_r * sum_m);
        defer arena.deinit();
        const af = arena.floats();
        for (af[0..vec_base]) |*v| v.* = fromBf16(bf16(rand.floatNorm(f32) * 0.25));

        var xv: gpu.ParamsX = .{ .p = .{ .rows = 1, .row0 = row0, .x = 0, .xs = xs, .n = n }, .count = 3, .kind = 0b101 };
        var xm: gpu.ParamsX = .{ .p = .{ .rows = rows, .row0 = row0, .x = 0, .xs = xs, .n = n }, .count = 3, .kind = 0b101 };
        var xs1 = xm;
        var w_off_b: u64 = 0;
        var cur_v = vec_base;
        var cur_m = mma_base;
        var cur_s = self_base;
        var simds4: usize = 0;
        var mma_tiles: usize = 0;
        for (ms, 0..) |mk, idx| {
            xv.mat[idx] = .{ .w = w_off_b, .m = mk, .y = cur_v, .ys = mk };
            xm.mat[idx] = .{ .w = w_off_b, .m = mk, .y = cur_m, .ys = mk };
            xs1.mat[idx] = .{ .w = w_off_b, .m = mk, .y = cur_s, .ys = mk };
            w_off_b += @as(u64, mk) * n * 2;
            cur_v += total_r * mk;
            cur_m += total_r * mk;
            cur_s += total_r * mk;
            simds4 += mk / 4;
            mma_tiles += (mk + 15) / 16;
        }
        for ([_]u32{ 5, 8 }) |cur_rows| {
            @memset(af[vec_base..], -9.0);
            xm.p.rows = cur_rows;
            for (0..cur_rows) |r| {
                const rr = row0 + @as(u32, @intCast(r));
                xv.p.row0 = rr;
                try gpu.dispatch(ctx, "mk_multi_bf16_4x1_vec8", &.{ w_buf, arena }, &xv, simds4 * 32, 128);
                xs1.p.rows = 1;
                xs1.p.row0 = rr;
                try gpu.dispatch(ctx, "mk_multi_bf16_mma_m8n16_direct", &.{ w_buf, arena }, &xs1, mma_tiles * 64, 64);
            }
            try gpu.dispatch(ctx, "mk_multi_bf16_mma_m8n16_direct", &.{ w_buf, arena }, &xm, mma_tiles * 64, 64);
            try ctx.finish();

            const u = arena.structs(u32);
            var w_elem_base: usize = 0;
            for (0..3) |idx| {
                const mk = ms[idx];
                const round_out = ((xm.kind >> @intCast(idx)) & 1) != 0;
                for (0..cur_rows) |r| {
                    const rr = row0 + @as(u32, @intCast(r));
                    const v0 = xv.mat[idx].y + rr * mk;
                    const m0 = xm.mat[idx].y + rr * mk;
                    const s0 = xs1.mat[idx].y + rr * mk;
                    try testing.expectEqualSlices(u32, u[s0 .. s0 + mk], u[m0 .. m0 + mk]);
                    for (0..mk) |col| {
                        try close(af[v0 + col], af[m0 + col], 1e-2);
                        var sum: f64 = 0;
                        for (0..n) |k| sum += @as(f64, af[rr * xs + k]) * @as(f64, fromBf16(w16[w_elem_base + col * n + k]));
                        const exp: f32 = if (round_out) fromBf16(bf16(@floatCast(sum))) else @floatCast(sum);
                        try close(exp, af[m0 + col], 1e-2);
                    }
                }
                w_elem_base += mk * n;
            }
        }
    }
}

test "mk_bf16_controller_merge_rows matches mk_bf16_controller_merge bit-for-bit across rows=1..8" {
    const ctx = try gpu.open();
    defer ctx.deinit();

    var prng = rng(0x2026_1130);
    const rand = prng.random();

    const m: u32 = 2304;
    const n: u32 = 64;
    const row0: u32 = 1;
    const max_rows: u32 = 8;
    const total_r: u32 = row0 + max_rows;
    const xs: u32 = n + 4;
    const ys: u32 = m + 4;

    const wf_buf = try ctx.alloc((m * n) / 2);
    defer wf_buf.deinit();
    const wg_buf = try ctx.alloc((m * n) / 2);
    defer wg_buf.deinit();
    const wf16 = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(wf_buf.floats()));
    const wg16 = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(wg_buf.floats()));
    for (wf16) |*h| h.* = bf16(rand.floatNorm(f32) * 0.25);
    for (wg16) |*h| h.* = bf16(rand.floatNorm(f32) * 0.25);

    const x_off: u32 = 0;
    const hid_off: u32 = total_r * xs;
    const msg_off: u32 = hid_off + total_r * ys;
    const out_ref_off: u32 = msg_off + total_r * ys;
    const out_fast_off: u32 = out_ref_off + total_r * ys;
    const arena = try ctx.alloc(out_fast_off + total_r * ys);
    defer arena.deinit();
    const af = arena.floats();
    for (af[0..out_ref_off]) |*v| v.* = fromBf16(bf16(rand.floatNorm(f32) * 0.5));

    inline for (.{ false, true }) |round_bf16| {
        for ([_]u32{ 1, 5, 8 }) |rows| {
            @memset(af[out_ref_off..], -7.0);
            var p_ref: gpu.Params = .{
                .rows = rows,
                .row0 = row0,
                .x = x_off,
                .xs = xs,
                .y = hid_off,
                .ys = ys,
                .z = msg_off,
                .zs = ys,
                .every = out_ref_off,
                .pad_k = ys,
                .n = n,
                .m = m,
                .flags = if (round_bf16) gpu.flag_round_bf16 else 0,
            };
            var p_fast = p_ref;
            p_fast.every = out_fast_off;
            try gpu.dispatch(ctx, "mk_bf16_controller_merge", &.{ wf_buf, wg_buf, arena }, &p_ref, @as(usize, rows) * ((@as(usize, m) + 3) / 4) * 32, 128);
            try gpu.dispatch(ctx, "mk_bf16_controller_merge_rows", &.{ wf_buf, wg_buf, arena }, &p_fast, ((@as(usize, m) + 7) / 8) * 64, 64);
            try ctx.finish();

            const au = arena.structs(u32);
            for (0..rows) |r| {
                const rr = row0 + @as(u32, @intCast(r));
                const r_off = out_ref_off + rr * ys;
                const f_off = out_fast_off + rr * ys;
                try testing.expectEqualSlices(u32, au[r_off .. r_off + m], au[f_off .. f_off + m]);
            }
        }
    }
}

fn cpuDequantVal(q_bytes: []const u8, s_halves: []const f16, row: usize, col: usize, n: usize, is_q8: bool) f64 {
    const g = row * (n / 32) + (col / 32);
    const sc = s_halves[g];
    const c32 = col % 32;
    if (is_q8) {
        const qv: i8 = @bitCast(q_bytes[g * 32 + c32]);
        const prod: f16 = @as(f16, @floatFromInt(qv)) * sc;
        return @floatCast(prod);
    }
    const byte = q_bytes[g * 16 + (c32 / 2)];
    const nib: i32 = if ((c32 & 1) == 0) @as(i32, @intCast(byte & 0xF)) - 8 else @as(i32, @intCast(byte >> 4)) - 8;
    const prod: f16 = @as(f16, @floatFromInt(nib)) * sc;
    return @floatCast(prod);
}

test "DFlash2 GPU Q4/Q8 quantizers and MMA kernels match CPU dequant and FP32 references" {
    const ctx = try gpu.open();
    defer ctx.deinit();

    var prng = rng(0x2026_1201);
    const rand = prng.random();

    const rows: u32 = 5;
    const row0: u32 = 1;
    const total_r: u32 = row0 + rows;
    const n: u32 = 256;
    const m_single: u32 = 50;
    const pad_single: u32 = ((m_single + 31) / 32) * 32; // 64
    const ms_multi = [3]u32{ 48, 32, 32 };
    const m_glu: u32 = 64;
    const w_elems = m_single * n + (ms_multi[0] + ms_multi[1] + ms_multi[2]) * n + (2 * m_glu) * n;

    const w_buf = try ctx.alloc((w_elems + 1) / 2);
    defer w_buf.deinit();
    const w16 = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(w_buf.floats()));
    for (w16) |*h| h.* = bf16(rand.floatNorm(f32) * 0.2);

    const w_off_single: u64 = 0;
    const w_off_m0: u64 = w_off_single + @as(u64, m_single) * n * 2;
    const w_off_m1: u64 = w_off_m0 + @as(u64, ms_multi[0]) * n * 2;
    const w_off_m2: u64 = w_off_m1 + @as(u64, ms_multi[1]) * n * 2;
    const w_off_g: u64 = w_off_m2 + @as(u64, ms_multi[2]) * n * 2;
    const w_off_u: u64 = w_off_g + @as(u64, m_glu) * n * 2;

    const max_pad_rows: u64 = pad_single + ms_multi[0] + ms_multi[1] + ms_multi[2] + 2 * m_glu;
    const q_buf = try ctx.alloc(@intCast((max_pad_rows * n + 3) / 4));
    defer q_buf.deinit();
    const s_buf = try ctx.alloc(@intCast((max_pad_rows * (n / 32) * 2 + 3) / 4));
    defer s_buf.deinit();

    const xs: u32 = n + 4;
    const max_m_out: u32 = 128;
    const out_off: u32 = total_r * xs;
    const splitk_off: u32 = out_off + total_r * max_m_out;
    const arena = try ctx.alloc(splitk_off + 4 * total_r * max_m_out);
    defer arena.deinit();
    const af = arena.floats();
    for (af[0..out_off]) |*v| v.* = @floatCast(@as(f16, @floatCast(rand.floatNorm(f32) * 0.5)));

    const xs_base = splitk_off;
    _ = xs_base;

    inline for (.{ false, true }) |is_q8| {
        const q_kname: [:0]const u8 = if (is_q8) "df_quantize_bf16_to_q8" else "df_quantize_bf16_to_q4";
        const bpg: u64 = if (is_q8) 32 else 16;

        const slices = [_]struct { w_off: u64, m: u32, pad: u32 }{
            .{ .w_off = w_off_single, .m = m_single, .pad = pad_single },
            .{ .w_off = w_off_m0, .m = ms_multi[0], .pad = ms_multi[0] },
            .{ .w_off = w_off_m1, .m = ms_multi[1], .pad = ms_multi[1] },
            .{ .w_off = w_off_m2, .m = ms_multi[2], .pad = ms_multi[2] },
            .{ .w_off = w_off_g, .m = m_glu, .pad = m_glu },
            .{ .w_off = w_off_u, .m = m_glu, .pad = m_glu },
        };
        var q_offs: [slices.len]u64 = undefined;
        var s_offs: [slices.len]u64 = undefined;
        var q_cur: u64 = 0;
        var s_cur: u64 = 0;
        for (slices, 0..) |sl, idx| {
            q_offs[idx] = q_cur;
            s_offs[idx] = s_cur;
            const grps = @as(u64, sl.pad) * (n / 32);
            q_cur += ((grps * bpg + 15) / 16) * 16;
            s_cur += ((grps * 2 + 15) / 16) * 16;
            var qp: gpu.Params = .{ .w = sl.w_off, .s = q_offs[idx], .b = s_offs[idx], .m = sl.m, .pad_r = sl.pad, .n = n };
            try gpu.dispatch(ctx, q_kname, &.{ w_buf, q_buf, s_buf }, &qp, @as(usize, sl.pad) * n, 256);
        }
        try ctx.finish();

        const q_all_bytes = std.mem.sliceAsBytes(q_buf.floats());
        const s_all_h = std.mem.bytesAsSlice(f16, std.mem.sliceAsBytes(s_buf.floats()));
        const fp32_tol: f64 = if (is_q8) 5e-2 else 0.75;
        const rmse_tol: f64 = if (is_q8) 1.5e-2 else 0.22;

        // 1. Test m8n16 (splits = 1, m = 48 which is divisible by 16 and padded to 64) + m8n16 (splits = 2 + reduce).
        inline for (.{ @as(u32, 1), @as(u32, 2) }) |splits| {
            const m_test: u32 = 48;
            @memset(af[out_off..], -9.0);
            var p: gpu.Params = .{
                .w = q_offs[1],
                .s = s_offs[1],
                .rows = rows,
                .row0 = row0,
                .x = 0,
                .xs = xs,
                .y = out_off,
                .ys = m_test,
                .n = n,
                .m = m_test,
                .taps = splits,
                .flags = gpu.flag_round_out,
            };
            const mma16: [:0]const u8 = if (is_q8) "df_q8_mma_m8n16" else "df_q4_mma_m8n16";
            const n_tiles: usize = (m_test + 15) / 16;
            if (splits == 1) {
                try gpu.dispatch(ctx, mma16, &.{ arena, q_buf, s_buf, arena }, &p, n_tiles * 64, 64);
            } else {
                const partial_buf = try ctx.alloc(@as(usize, splits) * rows * m_test);
                defer partial_buf.deinit();
                try gpu.dispatch(ctx, mma16, &.{ arena, q_buf, s_buf, partial_buf }, &p, splits * n_tiles * 64, 64);
                try gpu.dispatch(ctx, "df_bf16_splitk_reduce", &.{ partial_buf, arena }, &p, @as(usize, rows) * (m_test / 4), 256);
            }
            try ctx.finish();

            const qb_sl = q_all_bytes[@intCast(q_offs[1])..];
            const sb_sl = s_all_h[@intCast(s_offs[1] / 2)..];
            const w16_sl = w16[@intCast(w_off_m0 / 2)..];
            var sq_err: f64 = 0;
            for (0..rows) |r| {
                const rr = row0 + @as(u32, @intCast(r));
                for (0..m_test) |col| {
                    var sum_fp32: f64 = 0;
                    var sum_dq: f64 = 0;
                    for (0..n) |k| {
                        const x_f32: f64 = af[rr * xs + k];
                        const x_h: f64 = @floatCast(@as(f16, @floatCast(x_f32)));
                        sum_fp32 += x_f32 * @as(f64, fromBf16(w16_sl[col * n + k]));
                        sum_dq += x_h * cpuDequantVal(qb_sl, sb_sl, col, k, n, is_q8);
                    }
                    const got = af[out_off + rr * m_test + col];
                    try close(fromBf16(bf16(@floatCast(sum_dq))), got, 1e-2);
                    try close(sum_fp32, got, fp32_tol);
                    const d = @as(f64, got) - sum_fp32;
                    sq_err += d * d;
                }
            }
            try testing.expect(@sqrt(sq_err / @as(f64, @floatFromInt(rows * m_test))) <= rmse_tol);
        }

        // 2. Test m8n32 with non-32-multiple m (m_single = 50, padded to 64).
        {
            @memset(af[out_off..], -9.0);
            var p: gpu.Params = .{
                .w = q_offs[0],
                .s = s_offs[0],
                .rows = rows,
                .row0 = row0,
                .x = 0,
                .xs = xs,
                .y = out_off,
                .ys = m_single,
                .n = n,
                .m = m_single,
            };
            const mma32: [:0]const u8 = if (is_q8) "df_q8_mma_m8n32" else "df_q4_mma_m8n32";
            try gpu.dispatch(ctx, mma32, &.{ arena, q_buf, s_buf, arena }, &p, ((@as(usize, m_single) + 31) / 32) * 128, 128);
            try ctx.finish();

            const qb_sl = q_all_bytes[@intCast(q_offs[0])..];
            const sb_sl = s_all_h[@intCast(s_offs[0] / 2)..];
            const w16_sl = w16[@intCast(w_off_single / 2)..];
            var sq_err: f64 = 0;
            for (0..rows) |r| {
                const rr = row0 + @as(u32, @intCast(r));
                for (0..m_single) |col| {
                    var sum_fp32: f64 = 0;
                    var sum_dq: f64 = 0;
                    for (0..n) |k| {
                        const x_f32: f64 = af[rr * xs + k];
                        const x_h: f64 = @floatCast(@as(f16, @floatCast(x_f32)));
                        sum_fp32 += x_f32 * @as(f64, fromBf16(w16_sl[col * n + k]));
                        sum_dq += x_h * cpuDequantVal(qb_sl, sb_sl, col, k, n, is_q8);
                    }
                    const got = af[out_off + rr * m_single + col];
                    try close(sum_dq, got, 1e-2);
                    try close(sum_fp32, got, fp32_tol);
                    const d = @as(f64, got) - sum_fp32;
                    sq_err += d * d;
                }
            }
            try testing.expect(@sqrt(sq_err / @as(f64, @floatFromInt(rows * m_single))) <= rmse_tol);
        }

        // 3. Test multi m8n16 across 3 matrices.
        {
            @memset(af[out_off..], -9.0);
            var mx: gpu.ParamsX = .{ .p = .{ .rows = rows, .row0 = row0, .x = 0, .xs = xs, .n = n }, .count = 3 };
            var cur_y = out_off;
            var total_tiles: usize = 0;
            for (ms_multi, 0..) |mk, idx| {
                mx.mat[idx] = .{ .w = q_offs[1 + idx], .s = s_offs[1 + idx], .m = mk, .y = cur_y, .ys = mk };
                cur_y += total_r * mk;
                total_tiles += (mk + 15) / 16;
            }
            const multi_k: [:0]const u8 = if (is_q8) "df_multi_q8_mma_m8n16" else "df_multi_q4_mma_m8n16";
            try gpu.dispatch(ctx, multi_k, &.{ arena, q_buf, s_buf, arena }, &mx, total_tiles * 64, 64);
            try ctx.finish();

            const src_w_offs = [3]u64{ w_off_m0, w_off_m1, w_off_m2 };
            var sq_err: f64 = 0;
            var total_cnt: usize = 0;
            for (ms_multi, 0..) |mk, idx| {
                const qb_sl = q_all_bytes[@intCast(q_offs[1 + idx])..];
                const sb_sl = s_all_h[@intCast(s_offs[1 + idx] / 2)..];
                const w16_sl = w16[@intCast(src_w_offs[idx] / 2)..];
                for (0..rows) |r| {
                    const rr = row0 + @as(u32, @intCast(r));
                    for (0..mk) |col| {
                        var sum_fp32: f64 = 0;
                        var sum_dq: f64 = 0;
                        for (0..n) |k| {
                            const x_f32: f64 = af[rr * xs + k];
                            const x_h: f64 = @floatCast(@as(f16, @floatCast(x_f32)));
                            sum_fp32 += x_f32 * @as(f64, fromBf16(w16_sl[col * n + k]));
                            sum_dq += x_h * cpuDequantVal(qb_sl, sb_sl, col, k, n, is_q8);
                        }
                        const got = af[mx.mat[idx].y + rr * mk + col];
                        try close(sum_dq, got, 1e-2);
                        try close(sum_fp32, got, fp32_tol);
                        const d = @as(f64, got) - sum_fp32;
                        sq_err += d * d;
                        total_cnt += 1;
                    }
                }
            }
            try testing.expect(@sqrt(sq_err / @as(f64, @floatFromInt(total_cnt))) <= rmse_tol);
        }

        // 4. Test fused gate+up+SwiGLU MMA.
        {
            @memset(af[out_off..], -9.0);
            var mx: gpu.ParamsX = .{ .p = .{ .rows = rows, .row0 = row0, .x = 0, .xs = xs, .n = n }, .count = 2 };
            mx.mat[0] = .{ .w = q_offs[4], .s = s_offs[4], .m = m_glu, .y = out_off, .ys = m_glu };
            mx.mat[1] = .{ .w = q_offs[5], .s = s_offs[5], .m = m_glu, .y = out_off, .ys = m_glu };
            const glu_k: [:0]const u8 = if (is_q8) "df_q8_gate_up_swiglu_mma" else "df_q4_gate_up_swiglu_mma";
            try gpu.dispatch(ctx, glu_k, &.{ arena, q_buf, s_buf, arena }, &mx, ((@as(usize, m_glu) + 15) / 16) * 64, 64);
            try ctx.finish();

            const qb_g = q_all_bytes[@intCast(q_offs[4])..];
            const sb_g = s_all_h[@intCast(s_offs[4] / 2)..];
            const qb_u = q_all_bytes[@intCast(q_offs[5])..];
            const sb_u = s_all_h[@intCast(s_offs[5] / 2)..];
            const w16_g = w16[@intCast(w_off_g / 2)..];
            const w16_u = w16[@intCast(w_off_u / 2)..];
            var sq_err: f64 = 0;
            for (0..rows) |r| {
                const rr = row0 + @as(u32, @intCast(r));
                for (0..m_glu) |col| {
                    var g_fp: f64 = 0;
                    var u_fp: f64 = 0;
                    var g_dq: f64 = 0;
                    var u_dq: f64 = 0;
                    for (0..n) |k| {
                        const x_f32: f64 = af[rr * xs + k];
                        const x_h: f64 = @floatCast(@as(f16, @floatCast(x_f32)));
                        g_fp += x_f32 * @as(f64, fromBf16(w16_g[col * n + k]));
                        u_fp += x_f32 * @as(f64, fromBf16(w16_u[col * n + k]));
                        g_dq += x_h * cpuDequantVal(qb_g, sb_g, col, k, n, is_q8);
                        u_dq += x_h * cpuDequantVal(qb_u, sb_u, col, k, n, is_q8);
                    }
                    const exp_dq = (g_dq / (1.0 + @exp(-g_dq))) * u_dq;
                    const exp_fp = (g_fp / (1.0 + @exp(-g_fp))) * u_fp;
                    const got = af[out_off + rr * m_glu + col];
                    try close(exp_dq, got, 1e-2);
                    const d = @as(f64, got) - exp_fp;
                    try testing.expect(@abs(d) <= fp32_tol * (1.0 + @abs(exp_fp) + @abs(u_fp)));
                    sq_err += d * d;
                }
            }
            const swiglu_rmse_tol: f64 = if (is_q8) 3e-2 else 0.45;
            try testing.expect(@sqrt(sq_err / @as(f64, @floatFromInt(rows * m_glu))) <= swiglu_rmse_tol);
        }
    }
}

test "Inkling mk_relative_mma_keys[_inline] match fast and reference attention across rows 1..8 with 0-ULP row invariance" {
    const ctx = try gpu.open();
    defer ctx.deinit();

    var prng = rng(0x41a2_9911);
    const rnd = prng.random();

    const heads: u32 = 6;
    const kv_heads: u32 = 2;
    const dim: u32 = 128;
    const rel_dim: u32 = 16;
    const cap_parts_fixed: u32 = 32;

    const Case = struct { pos: u32, row0: u32, rows: u32, context: u32, window: u32, capacity: u32, rel_ext: u32, cap_parts: u32 };
    const cases = [_]Case{
        .{ .pos = 37, .row0 = 0, .rows = 1, .context = 512, .window = 0, .capacity = 512, .rel_ext = 64, .cap_parts = cap_parts_fixed },
        .{ .pos = 37, .row0 = 2, .rows = 2, .context = 512, .window = 0, .capacity = 512, .rel_ext = 64, .cap_parts = cap_parts_fixed },
        .{ .pos = 37, .row0 = 1, .rows = 3, .context = 512, .window = 0, .capacity = 512, .rel_ext = 64, .cap_parts = cap_parts_fixed },
        .{ .pos = 310, .row0 = 2, .rows = 4, .context = 512, .window = 0, .capacity = 512, .rel_ext = 64, .cap_parts = cap_parts_fixed },
        .{ .pos = 140, .row0 = 2, .rows = 5, .context = 512, .window = 64, .capacity = 96, .rel_ext = 64, .cap_parts = 4 },
        .{ .pos = 140, .row0 = 1, .rows = 7, .context = 512, .window = 64, .capacity = 96, .rel_ext = 64, .cap_parts = 4 },
        .{ .pos = 310, .row0 = 2, .rows = 8, .context = 512, .window = 0, .capacity = 512, .rel_ext = 64, .cap_parts = 8 },
        .{ .pos = 200, .row0 = 2, .rows = 8, .context = 512, .window = 0, .capacity = 512, .rel_ext = 0, .cap_parts = 8 },
        // Empty stripes + crossing stripe_span boundary inside [pos .. pos + 7] for wrapped sliding window.
        .{ .pos = 189, .row0 = 0, .rows = 8, .context = 512, .window = 128, .capacity = 160, .rel_ext = 64, .cap_parts = 4 },
        .{ .pos = 189, .row0 = 0, .rows = 8, .context = 512, .window = 128, .capacity = 160, .rel_ext = 64, .cap_parts = 32 },
        // Multi-stripe shift across k=32 SIMD group boundary on window=1024, stripe_span=32 (Inkling local geometry).
        .{ .pos = 1053, .row0 = 0, .rows = 8, .context = 2048, .window = 1024, .capacity = 1280, .rel_ext = 64, .cap_parts = 64 },
        .{ .pos = 60, .row0 = 0, .rows = 8, .context = 512, .window = 0, .capacity = 512, .rel_ext = 0, .cap_parts = 8 },
        // cap_parts = 1 path and small pos.
        .{ .pos = 0, .row0 = 0, .rows = 8, .context = 64, .window = 0, .capacity = 64, .rel_ext = 16, .cap_parts = 1 },
    };

    const mmaStripeSpan = struct {
        fn call(c: Case) u32 {
            if (c.cap_parts == 1) return c.context;
            if (c.window == 0) {
                return @max(@as(u32, 32), (((c.context + c.cap_parts - 1) / c.cap_parts) + 31) & ~@as(u32, 31));
            }
            return @max(@as(u32, 32), ((((c.window + 7) + (c.cap_parts - 1) - 1) / (c.cap_parts - 1)) + 31) & ~@as(u32, 31));
        }
    }.call;

    const runMma = struct {
        fn call(
            ctx_arg: anytype,
            arena: anytype,
            k16: anytype,
            v16: anytype,
            parts_buf: anytype,
            rel_w_buf: anytype,
            c: Case,
            row0: u32,
            rows: u32,
            out_off: u32,
            q_off: u32,
            r_off: u32,
            b_off: u32,
            s_off: u32,
            g_off: u32,
            q_stride: u32,
            r_stride: u32,
            b_stride: u32,
            s_stride: u32,
            g_stride: u32,
            is_inline: bool,
        ) !void {
            const stripe_span = mmaStripeSpan(c);
            const pos0 = c.pos + row0;
            const pos_last = pos0 + rows - 1;
            const vis0: u32 = if (c.window == 0) pos0 + 1 else @min(pos0 + 1, c.window);
            const first_min: u32 = pos0 + 1 - vis0;
            const block_start: u32 = (first_min / stripe_span) * stripe_span;
            const mma_taps: u32 = ((pos_last + 1) - block_start + stripe_span - 1) / stripe_span;
            if (mma_taps > c.cap_parts) {
                std.debug.print("mma_taps overflow: pos={d} row0={d} rows={d} taps={d} cap={d}\n", .{ c.pos, row0, rows, mma_taps, c.cap_parts });
                return error.TestUnexpectedResult;
            }

            var p_mma: gpu.Params = .{
                .rows = rows,
                .row0 = row0,
                .pos = c.pos,
                .x = q_off,
                .xs = q_stride,
                .y = out_off,
                .ys = q_stride,
                .z = if (is_inline) r_off else b_off,
                .zs = if (is_inline) r_stride else b_stride,
                .s = s_off,
                .every = s_stride,
                .heads = heads,
                .kv_heads = kv_heads,
                .dim = dim,
                .m = c.rel_ext,
                .window = c.window,
                .scale = 1.0 / @sqrt(@as(f32, dim)),
                .capacity = c.capacity,
                .taps = mma_taps,
                .rot = block_start,
                .kind = stripe_span,
                .flags = gpu.flag_fixed_taps,
            };
            if (is_inline) {
                try gpu.dispatch(ctx_arg, "mk_relative_mma_keys_inline", &.{ arena, k16, v16, parts_buf, rel_w_buf }, &p_mma, @as(usize, kv_heads) * mma_taps * 96, 96);
            } else {
                try gpu.dispatch(ctx_arg, "mk_relative_mma_keys", &.{ arena, k16, v16, parts_buf }, &p_mma, @as(usize, kv_heads) * mma_taps * 96, 96);
            }
            if (c.rel_ext > 0) {
                p_mma.z = g_off;
                p_mma.zs = g_stride;
                p_mma.flags |= gpu.flag_round_bf16 | gpu.flag_round_out;
                try gpu.dispatch(ctx_arg, "mk_relative_long_merge_gated", &.{ arena, parts_buf }, &p_mma, @as(usize, rows) * heads * 128, 128);
            } else {
                try gpu.dispatch(ctx_arg, "mk_relative_long_merge_fast", &.{ arena, parts_buf }, &p_mma, @as(usize, rows) * heads * 128, 128);
            }
        }
    }.call;

    for (cases) |c| {
        const total_r: u32 = c.row0 + c.rows;
        const kv_stride: usize = kv_heads * dim;
        const k16 = try ctx.alloc((@as(usize, c.capacity + 16) * kv_stride + 1) / 2);
        defer k16.deinit();
        const v16 = try ctx.alloc((@as(usize, c.capacity + 16) * kv_stride + 1) / 2);
        defer v16.deinit();
        const k16u = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(k16.floats()));
        const v16u = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(v16.floats()));
        @memset(k16u, 0);
        @memset(v16u, 0);
        for (k16u[0 .. c.capacity * kv_stride]) |*h| h.* = bf16(0.25 * rnd.floatNorm(f32));
        for (v16u[0 .. c.capacity * kv_stride]) |*h| h.* = bf16(0.25 * rnd.floatNorm(f32));
        const mir: usize = @min(@as(usize, 16), c.capacity) * kv_stride;
        @memcpy(k16u[c.capacity * kv_stride ..][0..mir], k16u[0..mir]);
        @memcpy(v16u[c.capacity * kv_stride ..][0..mir], v16u[0..mir]);

        const q_stride: u32 = heads * dim;
        const r_stride: u32 = heads * rel_dim;
        const b_stride: u32 = heads * @max(c.rel_ext, 1);
        const s_stride: u32 = heads;
        const g_stride: u32 = heads * dim;

        const q_off: u32 = 0;
        const r_off: u32 = q_off + total_r * q_stride;
        const b_off: u32 = r_off + total_r * r_stride;
        const s_off: u32 = b_off + total_r * b_stride;
        const g_off: u32 = s_off + total_r * s_stride;
        const ref_out_off: u32 = g_off + total_r * g_stride;
        const mma_out_off: u32 = ref_out_off + total_r * q_stride;
        const one_out_off: u32 = mma_out_off + total_r * q_stride;
        const arena = try ctx.alloc(one_out_off + total_r * q_stride);
        defer arena.deinit();
        const af = arena.floats();

        for (af[q_off..ref_out_off]) |*x| x.* = fromBf16(bf16(0.25 * rnd.floatNorm(f32)));

        const rel_w_buf = try ctx.alloc(@max(@as(usize, 1), (rel_dim * @max(c.rel_ext, 1) + 1) / 2));
        defer rel_w_buf.deinit();
        const rel_w16 = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(rel_w_buf.floats()));
        for (rel_w16) |*h| h.* = bf16(0.2 * rnd.floatNorm(f32));

        var ref_taps: u32 = 1;
        for (0..c.rows) |ri| {
            const pr = c.pos + c.row0 + @as(u32, @intCast(ri));
            const vr = if (c.window == 0) pr + 1 else @min(pr + 1, c.window);
            const stripe: u32 = if (vr <= 2048) 64 else 256;
            ref_taps = @max(ref_taps, (vr + stripe - 1) / stripe);
        }
        const max_parts: usize = @max(@max(cap_parts_fixed, c.cap_parts), ref_taps);
        const parts_words: usize = @as(usize, total_r) * heads * max_parts * 130;
        const parts_ref = try ctx.alloc(parts_words);
        defer parts_ref.deinit();
        const parts_mma = try ctx.alloc(parts_words);
        defer parts_mma.deinit();

        // Run is_inline=true first so non-inline can safely test KV ring poison against its clean output.
        inline for (.{ true, false }) |is_inline| {
            @memset(af[ref_out_off..], 0);
            @memset(parts_ref.floats(), 0);
            @memset(parts_mma.floats(), 0);

            var p_ref: gpu.Params = .{
                .rows = c.rows,
                .row0 = c.row0,
                .pos = c.pos,
                .x = q_off,
                .xs = q_stride,
                .y = ref_out_off,
                .ys = q_stride,
                .z = if (is_inline) r_off else b_off,
                .zs = if (is_inline) r_stride else b_stride,
                .s = s_off,
                .every = s_stride,
                .heads = heads,
                .kv_heads = kv_heads,
                .dim = dim,
                .m = c.rel_ext,
                .window = c.window,
                .scale = 1.0 / @sqrt(@as(f32, dim)),
                .capacity = c.capacity,
                .taps = ref_taps,
            };
            if (is_inline) {
                try gpu.dispatch(ctx, "mk_relative_long_keys_inline_fast", &.{ arena, k16, v16, parts_ref, rel_w_buf }, &p_ref, @as(usize, c.rows) * kv_heads * ref_taps * 256, 256);
            } else {
                try gpu.dispatch(ctx, "mk_relative_long_keys_fast", &.{ arena, k16, v16, parts_ref }, &p_ref, @as(usize, c.rows) * kv_heads * ref_taps * 256, 256);
            }
            if (c.rel_ext > 0) {
                p_ref.z = g_off;
                p_ref.zs = g_stride;
                p_ref.flags = gpu.flag_round_bf16 | gpu.flag_round_out;
                try gpu.dispatch(ctx, "mk_relative_long_merge_gated", &.{ arena, parts_ref }, &p_ref, @as(usize, c.rows) * heads * 128, 128);
            } else {
                p_ref.flags = 0;
                try gpu.dispatch(ctx, "mk_relative_long_merge_fast", &.{ arena, parts_ref }, &p_ref, @as(usize, c.rows) * heads * 128, 128);
            }

            try runMma(ctx, arena, k16, v16, parts_mma, rel_w_buf, c, c.row0, c.rows, mma_out_off, q_off, r_off, b_off, s_off, g_off, q_stride, r_stride, b_stride, s_stride, g_stride, is_inline);
            try ctx.finish();

            for (0..c.rows) |r| {
                const rr = c.row0 + @as(u32, @intCast(r));
                for (0..q_stride) |d| {
                    const ev = af[ref_out_off + rr * q_stride + d];
                    const av = af[mma_out_off + rr * q_stride + d];
                    const tol: f32 = if (c.rel_ext > 0)
                        @max(@as(f32, 1.5e-3), (2.1 / 128.0) * @max(@abs(ev), @abs(av)) + 1e-4)
                    else
                        1e-4;
                    if (@abs(ev - av) > tol or !std.math.isFinite(av)) {
                        std.debug.print("mma mismatch: pos={d} inline={} r={d} d={d} ev={d} av={d} diff={d} tol={d}\n", .{ c.pos, is_inline, r, d, ev, av, @abs(ev - av), tol });
                        return error.TestUnexpectedResult;
                    }
                }
            }

            // 0-ULP bit-identity: rows=1 on each individual row must match batched rows=c.rows bit-for-bit.
            @memset(parts_mma.floats(), 0);
            for (0..c.rows) |r| {
                const rr = c.row0 + @as(u32, @intCast(r));
                try runMma(ctx, arena, k16, v16, parts_mma, rel_w_buf, c, rr, 1, one_out_off, q_off, r_off, b_off, s_off, g_off, q_stride, r_stride, b_stride, s_stride, g_stride, is_inline);
            }
            try ctx.finish();

            const mma_bits = std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(af[mma_out_off + c.row0 * q_stride .. mma_out_off + total_r * q_stride]));
            const one_bits = std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(af[one_out_off + c.row0 * q_stride .. one_out_off + total_r * q_stride]));
            try testing.expectEqualSlices(u32, mma_bits, one_bits);

            if (!is_inline and c.window > 0) {
                const pos_last = c.pos + total_r - 1;
                const first_min_top = if (c.pos + c.row0 + 1 > c.window) c.pos + c.row0 + 1 - c.window else 0;
                const live_slots = pos_last - first_min_top + 1;
                if (first_min_top > 0 and live_slots + 16 <= c.capacity) {
                    const writePoisonSlot = struct {
                        fn call(buf: []u16, slot: u32, cap: u32, stride: usize, val: u16) void {
                            const s = @as(usize, slot % cap);
                            @memset(buf[s * stride ..][0..stride], val);
                            if (s < 16 and s < cap) {
                                @memset(buf[(@as(usize, cap) + s) * stride ..][0..stride], val);
                            }
                        }
                    }.call;
                    writePoisonSlot(k16u, first_min_top - 1, c.capacity, kv_stride, 0x7f80);
                    writePoisonSlot(v16u, first_min_top - 1, c.capacity, kv_stride, 0x7f80);
                    for (1..16) |dt| {
                        const tail_pos = pos_last + @as(u32, @intCast(dt));
                        writePoisonSlot(k16u, tail_pos, c.capacity, kv_stride, 0x7fc0);
                        writePoisonSlot(v16u, tail_pos, c.capacity, kv_stride, 0x7fc0);
                    }

                    @memset(af[ref_out_off .. ref_out_off + total_r * q_stride], 0);
                    @memset(af[one_out_off .. one_out_off + total_r * q_stride], 0);
                    @memset(parts_mma.floats(), 0);
                    try runMma(ctx, arena, k16, v16, parts_mma, rel_w_buf, c, c.row0, c.rows, ref_out_off, q_off, r_off, b_off, s_off, g_off, q_stride, r_stride, b_stride, s_stride, g_stride, false);
                    try ctx.finish();
                    @memset(parts_mma.floats(), 0);
                    for (0..c.rows) |r| {
                        const rr = c.row0 + @as(u32, @intCast(r));
                        try runMma(ctx, arena, k16, v16, parts_mma, rel_w_buf, c, rr, 1, one_out_off, q_off, r_off, b_off, s_off, g_off, q_stride, r_stride, b_stride, s_stride, g_stride, false);
                    }
                    try ctx.finish();

                    for (af[ref_out_off + c.row0 * q_stride .. ref_out_off + total_r * q_stride], 0..) |fv, idx| {
                        if (!std.math.isFinite(fv)) {
                            std.debug.print("mma poison non-finite: pos={d} idx={d} fv={d}\n", .{ c.pos, idx, fv });
                            return error.TestUnexpectedResult;
                        }
                    }
                    const poison_batch_bits = std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(af[ref_out_off + c.row0 * q_stride .. ref_out_off + total_r * q_stride]));
                    const poison_one_bits = std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(af[one_out_off + c.row0 * q_stride .. one_out_off + total_r * q_stride]));
                    try testing.expectEqualSlices(u32, mma_bits, poison_batch_bits);
                    try testing.expectEqualSlices(u32, mma_bits, poison_one_bits);
                }
            }
        }
    }
}

test "df_attention_gqa4_mma_keys and merge match df_attention_gqa4 across short wrap poison and 4k" {
    const ctx = try gpu.open();
    defer ctx.deinit();

    var prng = rng(0xD2A4_2026);
    const rand = prng.random();

    const B: u32 = 8;
    const B_pad: u32 = 16;
    const Hq: u32 = 16;
    const Hkv: u32 = 4;
    const D: u32 = 128;
    const q_dim = Hq * D;
    const kv_dim = Hkv * D;
    const cap: u32 = 2048;
    const window: u32 = 2048;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));

    const q_off: u32 = 0;
    const k_off: u32 = B_pad * q_dim;
    const v_off: u32 = k_off + B_pad * kv_dim;
    const ref_off: u32 = v_off + B_pad * kv_dim;
    const mma_off: u32 = ref_off + B * q_dim;
    const ab = try ctx.alloc(mma_off + B * q_dim);
    defer ab.deinit();
    const k_ring = try ctx.alloc((cap * kv_dim + 1) / 2);
    defer k_ring.deinit();
    const v_ring = try ctx.alloc((cap * kv_dim + 1) / 2);
    defer v_ring.deinit();
    const att_partials = try ctx.alloc(16 * Hq * B * 132);
    defer att_partials.deinit();

    const af = ab.floats();
    const au = ab.structs(u32);
    const kr_u16 = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(k_ring.floats()));
    const vr_u16 = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(v_ring.floats()));

    for ([_]struct { ctx_pos: u32, rows: u32 }{
        .{ .ctx_pos = 128, .rows = 8 },
        .{ .ctx_pos = 2044, .rows = 8 },
        .{ .ctx_pos = 3990, .rows = 8 },
        .{ .ctx_pos = 3990, .rows = 3 },
    }) |tc| {
        const min_ctx_start: u32 = if (tc.ctx_pos + 1 > window) tc.ctx_pos + 1 - window else 0;
        const span = (tc.ctx_pos - min_ctx_start) + tc.rows;
        const stripes = @min(@as(u32, 16), @max(@as(u32, 1), (span + 15) / 16));

        for (0..cap) |s| {
            const base = s * kv_dim;
            for (0..kv_dim) |i| {
                kr_u16[base + i] = bf16(rand.floatNorm(f32) * 0.35);
                vr_u16[base + i] = bf16(rand.floatNorm(f32) * 0.35);
            }
        }
        // Poison out-of-window / future slots in k_ring/v_ring with BF16 NaN (0x7fc0).
        if (tc.ctx_pos < cap) {
            for (tc.ctx_pos..cap) |s| {
                @memset(kr_u16[s * kv_dim ..][0..kv_dim], 0x7fc0);
                @memset(vr_u16[s * kv_dim ..][0..kv_dim], 0x7fc0);
            }
        } else if (min_ctx_start > 0) {
            const evicted_slot = @as(usize, (min_ctx_start - 1) % cap);
            @memset(kr_u16[evicted_slot * kv_dim ..][0..kv_dim], 0x7fc0);
            @memset(vr_u16[evicted_slot * kv_dim ..][0..kv_dim], 0x7fc0);
        }

        for (0..tc.rows) |r| {
            for (0..q_dim) |c| af[q_off + r * q_dim + c] = rand.floatNorm(f32) * 0.35;
            for (0..kv_dim) |c| {
                af[k_off + r * kv_dim + c] = rand.floatNorm(f32) * 0.35;
                af[v_off + r * kv_dim + c] = rand.floatNorm(f32) * 0.35;
            }
        }
        // Poison padded noise rows beyond tc.rows with f32 NaN (0x7fc00000).
        for (tc.rows..B_pad) |r| {
            @memset(au[k_off + r * kv_dim ..][0..kv_dim], 0x7fc0_0000);
            @memset(au[v_off + r * kv_dim ..][0..kv_dim], 0x7fc0_0000);
        }
        @memset(af[ref_off .. mma_off + B * q_dim], 0);
        @memset(att_partials.floats(), @bitCast(@as(u32, 0x7fc0_0000)));

        var ap: gpu.Params = .{
            .rows = tc.rows,
            .pos = tc.ctx_pos,
            .heads = Hq,
            .kv_heads = Hkv,
            .dim = D,
            .window = window,
            .capacity = cap,
            .taps = stripes,
            .scale = scale,
            .x = q_off,
            .xs = q_dim,
            .y = k_off,
            .ys = kv_dim,
            .z = v_off,
            .zs = kv_dim,
            .every = ref_off,
            .pad_k = q_dim,
        };
        try gpu.dispatch(ctx, "df_attention_gqa4", &.{ ab, k_ring, v_ring }, &ap, @as(usize, tc.rows) * Hkv * 256, 256);

        var am = ap;
        am.every = mma_off;
        try gpu.dispatch(ctx, "df_attention_gqa4_mma_keys", &.{ ab, k_ring, v_ring, att_partials }, &am, @as(usize, Hkv) * stripes * 128, 128);
        try gpu.dispatch(ctx, "df_attention_gqa4_mma_merge", &.{ ab, att_partials }, &am, @as(usize, tc.rows) * Hq * 32, 128);
        try ctx.finish();

        var max_diff: f32 = 0;
        for (0..@as(usize, tc.rows) * q_dim) |i| {
            const r_v = af[ref_off + i];
            const m_v = af[mma_off + i];
            if (!std.math.isFinite(m_v)) {
                std.debug.print("df_attention_gqa4_mma non-finite: ctx={d} rows={d} i={d} v={d}\n", .{ tc.ctx_pos, tc.rows, i, m_v });
                return error.TestUnexpectedResult;
            }
            max_diff = @max(max_diff, @abs(r_v - m_v));
        }
        try testing.expect(max_diff < 3e-3);
    }
}

test "df_accept_and_prepare computes acc, kept, bonus clamping, and next block tokens" {
    const ctx = try gpu.open();
    defer ctx.deinit();

    const target_arena = try ctx.alloc(128);
    defer target_arena.deinit();
    const out_tokens = try ctx.alloc(32);
    defer out_tokens.deinit();
    const draft_arena = try ctx.alloc(64);
    defer draft_arena.deinit();
    const pipe_state = try ctx.alloc(16);
    defer pipe_state.deinit();

    const ta = target_arena.structs(u32);
    const ot = out_tokens.structs(u32);
    const da = draft_arena.structs(u32);
    const ps = pipe_state.structs(u32);

    const vocab: u32 = 1000;
    const mask_id: u32 = 999;
    const target_x: u32 = 11;
    const target_xs: u32 = 4;
    const draft_y: u32 = 5;
    const next_b: u32 = 8;

    const Case = struct {
        ctx_pos: u32,
        verify_size: u32,
        draft_toks: []const u32,
        target_toks: []const u32,
        exp_acc: u32,
        exp_bonus: u32,
    };
    const cases = [_]Case{
        .{ .ctx_pos = 100, .verify_size = 8, .draft_toks = &.{ 10, 20, 30, 40, 50, 60, 70 }, .target_toks = &.{ 99, 20, 30, 40, 50, 60, 70, 80 }, .exp_acc = 0, .exp_bonus = 99 },
        .{ .ctx_pos = 250, .verify_size = 6, .draft_toks = &.{ 11, 22, 33, 44, 55 }, .target_toks = &.{ 11, 22, 77, 44, 55, 66 }, .exp_acc = 2, .exp_bonus = 77 },
        .{ .ctx_pos = 512, .verify_size = 8, .draft_toks = &.{ 1, 2, 3, 4, 5, 6, 7 }, .target_toks = &.{ 1, 2, 3, 4, 5, 6, 7, 888 }, .exp_acc = 7, .exp_bonus = 888 },
        .{ .ctx_pos = 777, .verify_size = 1, .draft_toks = &.{}, .target_toks = &.{42}, .exp_acc = 0, .exp_bonus = 42 },
        .{ .ctx_pos = 900, .verify_size = 4, .draft_toks = &.{ 5, 6, 7 }, .target_toks = &.{ 5, 6, 1234, 8 }, .exp_acc = 2, .exp_bonus = 0 },
    };

    for (cases) |tc| {
        @memset(ta, 0xDEAD_BEEF);
        @memset(ot, 0xDEAD_BEEF);
        @memset(da, 0xDEAD_BEEF);
        @memset(ps, 0xDEAD_BEEF);

        ot[0] = 555;
        for (tc.draft_toks, 0..) |dt, idx| ot[1 + idx] = dt;
        for (tc.target_toks, 0..) |tt, idx| ta[target_x + idx * target_xs] = tt;

        var p: gpu.Params = .{
            .rows = tc.verify_size,
            .n = next_b,
            .m = vocab,
            .pos = tc.ctx_pos,
            .x = target_x,
            .xs = target_xs,
            .y = draft_y,
            .pad_k = mask_id,
        };
        try gpu.dispatch(ctx, "df_accept_and_prepare", &.{ target_arena, out_tokens, draft_arena, pipe_state }, &p, 32, 32);
        try ctx.finish();

        const exp_kept = tc.exp_acc + 1;
        try testing.expectEqual(tc.ctx_pos + exp_kept, ps[0]);
        try testing.expectEqual(tc.exp_bonus, ps[1]);
        try testing.expectEqual(tc.exp_acc, ps[2]);
        try testing.expectEqual(exp_kept, ps[3]);
        try testing.expectEqual(tc.exp_bonus, da[draft_y]);
        for (1..next_b) |i| try testing.expectEqual(mask_id, da[draft_y + i]);
    }
}

test "single-sync _dyn kernels match static kernels 0-ULP bit-for-bit" {
    const ctx = try gpu.open();
    defer ctx.deinit();

    var prng = rng(0x51C6_D701);
    const rand = prng.random();

    const pipe_state = try ctx.alloc(16);
    defer pipe_state.deinit();
    const ps = pipe_state.structs(u32);

    // 1. df_rmsnorm_rope vs df_rmsnorm_rope_dyn
    {
        const rows: u32 = 8;
        const heads: u32 = 16;
        const dim: u32 = 128;
        const width = heads * dim;

        const w_buf = try ctx.alloc(dim / 2);
        defer w_buf.deinit();
        const rope_tables = try ctx.alloc(dim / 2);
        defer rope_tables.deinit();
        const a_ref = try ctx.alloc(rows * width);
        defer a_ref.deinit();
        const a_dyn = try ctx.alloc(rows * width);
        defer a_dyn.deinit();

        const wu = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(w_buf.floats()));
        for (0..dim) |i| wu[i] = bf16(0.5 + rand.floatNorm(f32) * 0.25);
        const rt = rope_tables.floats();
        for (0..dim / 2) |j| rt[j] = @floatCast(1.0 / std.math.pow(f64, 10000.0, @as(f64, @floatFromInt(2 * j)) / 128.0));

        const rf = a_ref.floats();
        const df = a_dyn.floats();
        const ru = a_ref.structs(u32);
        const du = a_dyn.structs(u32);
        for ([_]u32{ 128, 2052, 3990 }) |ctx_pos| {
            for (0..rows * width) |i| {
                const v = rand.floatNorm(f32) * 0.5;
                rf[i] = v;
                df[i] = v;
            }
            ps[0] = ctx_pos;
            var p: gpu.Params = .{
                .w = 0,
                .dtype = 2,
                .rows = rows,
                .row0 = 0,
                .pos = ctx_pos,
                .x = 0,
                .xs = width,
                .heads = heads,
                .dim = dim,
                .rot = dim,
                .z = 0,
                .eps = 1e-6,
            };
            var pd = p;
            pd.pos = 0xDEAD_BEEF;
            try gpu.dispatch(ctx, "df_rmsnorm_rope", &.{ w_buf, a_ref, rope_tables }, &p, ((@as(usize, rows) * heads + 3) / 4) * 128, 128);
            try gpu.dispatch(ctx, "df_rmsnorm_rope_dyn", &.{ w_buf, a_dyn, rope_tables, pipe_state }, &pd, ((@as(usize, rows) * heads + 3) / 4) * 128, 128);
            try ctx.finish();
            for (0..rows * width) |i| try testing.expectEqual(ru[i], du[i]);
        }
    }

    // 2. df_attention_gqa4[_mma_keys] vs _dyn with window + block_size (non-pow2 ring_cap = 2056)
    {
        const B: u32 = 8;
        const Hq: u32 = 16;
        const Hkv: u32 = 4;
        const D: u32 = 128;
        const q_dim = Hq * D;
        const kv_dim = Hkv * D;
        const window: u32 = 2048;
        const cap: u32 = 2056;
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));

        const q_off: u32 = 0;
        const k_off: u32 = B * q_dim;
        const v_off: u32 = k_off + B * kv_dim;
        const o1_off: u32 = v_off + B * kv_dim;
        const o2_off: u32 = o1_off + B * q_dim;
        const ab = try ctx.alloc(o2_off + B * q_dim);
        defer ab.deinit();
        const k_ring = try ctx.alloc((cap * kv_dim + 1) / 2);
        defer k_ring.deinit();
        const v_ring = try ctx.alloc((cap * kv_dim + 1) / 2);
        defer v_ring.deinit();
        const p_ref = try ctx.alloc(16 * Hq * B * 132);
        defer p_ref.deinit();
        const p_dyn = try ctx.alloc(16 * Hq * B * 132);
        defer p_dyn.deinit();

        const af = ab.floats();
        const au = ab.structs(u32);
        const kr_u16 = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(k_ring.floats()));
        const vr_u16 = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(v_ring.floats()));
        for (0..@as(usize, cap) * kv_dim) |i| {
            kr_u16[i] = bf16(rand.floatNorm(f32) * 0.3);
            vr_u16[i] = bf16(rand.floatNorm(f32) * 0.3);
        }
        for (0..@as(usize, B) * q_dim) |i| af[q_off + i] = rand.floatNorm(f32) * 0.3;
        for (0..@as(usize, B) * kv_dim) |i| {
            af[k_off + i] = rand.floatNorm(f32) * 0.3;
            af[v_off + i] = rand.floatNorm(f32) * 0.3;
        }

        for ([_]u32{ 128, 2052, 3990 }) |ctx_pos| {
            const min_ctx_start: u32 = if (ctx_pos + 1 > window) ctx_pos + 1 - window else 0;
            const span = (ctx_pos - min_ctx_start) + B;
            const stripes = @min(@as(u32, 16), @max(@as(u32, 1), (span + 15) / 16));
            ps[0] = ctx_pos;

            var ap_ref: gpu.Params = .{
                .rows = B,
                .pos = ctx_pos,
                .heads = Hq,
                .kv_heads = Hkv,
                .dim = D,
                .window = window,
                .capacity = cap,
                .taps = stripes,
                .scale = scale,
                .x = q_off,
                .xs = q_dim,
                .y = k_off,
                .ys = kv_dim,
                .z = v_off,
                .zs = kv_dim,
                .every = o1_off,
                .pad_k = q_dim,
            };
            var ap_dyn = ap_ref;
            ap_dyn.pos = 0xDEAD_BEEF;
            ap_dyn.every = o2_off;
            @memset(af[o1_off .. o2_off + B * q_dim], 0);
            try gpu.dispatch(ctx, "df_attention_gqa4", &.{ ab, k_ring, v_ring }, &ap_ref, @as(usize, B) * Hkv * 256, 256);
            try gpu.dispatch(ctx, "df_attention_gqa4_dyn", &.{ ab, k_ring, v_ring, pipe_state }, &ap_dyn, @as(usize, B) * Hkv * 256, 256);
            try ctx.finish();
            for (0..@as(usize, B) * q_dim) |i| try testing.expectEqual(au[o1_off + i], au[o2_off + i]);

            if (span >= 256) {
                @memset(p_ref.floats(), 0);
                @memset(p_dyn.floats(), 0);
                try gpu.dispatch(ctx, "df_attention_gqa4_mma_keys", &.{ ab, k_ring, v_ring, p_ref }, &ap_ref, @as(usize, Hkv) * stripes * 128, 128);
                try gpu.dispatch(ctx, "df_attention_gqa4_mma_keys_dyn", &.{ ab, k_ring, v_ring, p_dyn, pipe_state }, &ap_dyn, @as(usize, Hkv) * stripes * 128, 128);
                try ctx.finish();
                const pr = p_ref.structs(u32);
                const pd = p_dyn.structs(u32);
                for (0..@as(usize, B) * Hq * stripes * 132) |i| try testing.expectEqual(pr[i], pd[i]);
            }
        }
    }

    // 3. df_select_path vs df_select_path_dyn (kind = 1)
    {
        const rows: u32 = 7;
        const vocab: u32 = 32;
        const rank: u32 = 32;
        const top_k: u32 = 8;
        const anchor: u32 = 13;
        const h_sel = try ctx.alloc(rows * rank);
        defer h_sel.deinit();
        const pred_cb = try ctx.alloc((vocab * rank + 1) / 2);
        defer pred_cb.deinit();
        const succ_cb = try ctx.alloc((vocab * rank + 1) / 2);
        defer succ_cb.deinit();
        const top_v = try ctx.alloc(rows * (top_k + 1));
        defer top_v.deinit();
        const top_i = try ctx.alloc(rows * top_k);
        defer top_i.deinit();
        const out_ref = try ctx.alloc(2 * (1 + rows));
        defer out_ref.deinit();
        const out_dyn = try ctx.alloc(2 * (1 + rows));
        defer out_dyn.deinit();

        for (h_sel.floats()) |*v| v.* = rand.floatNorm(f32) * 0.4;
        const pu = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(pred_cb.floats()));
        const su = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(succ_cb.floats()));
        for (pu) |*v| v.* = bf16(rand.floatNorm(f32) * 0.3);
        for (su) |*v| v.* = bf16(rand.floatNorm(f32) * 0.3);
        const tv = top_v.floats();
        const ti = top_i.structs(u32);
        for (0..rows) |r| {
            for (0..top_k) |k| {
                tv[r * top_k + k] = 5.0 - @as(f32, @floatFromInt(k)) * 0.4 + rand.floatNorm(f32) * 0.2;
                ti[r * top_k + k] = @intCast((r * 7 + k * 3) % vocab);
            }
            tv[rows * top_k + r] = -2.0;
        }
        ps[1] = anchor;
        const p_ref: gpu.Params = .{ .rows = rows, .n = rank, .m = top_k, .pos = anchor, .x = 0, .xs = rank, .dtype = 2, .kind = 1, .eps = 30.0 };
        var p_dyn = p_ref;
        p_dyn.pos = 0xDEAD_BEEF;
        try gpu.dispatch(ctx, "df_select_path", &.{ h_sel, pred_cb, succ_cb, top_v, top_i, out_ref }, &p_ref, 512, 512);
        try gpu.dispatch(ctx, "df_select_path_dyn", &.{ h_sel, pred_cb, succ_cb, top_v, top_i, out_dyn, pipe_state }, &p_dyn, 512, 512);
        try ctx.finish();

        const or_u = out_ref.structs(u32);
        const od_u = out_dyn.structs(u32);
        for (0..2 * (1 + rows)) |i| try testing.expectEqual(or_u[i], od_u[i]);
    }
}

test "single-sync split-wait pipeline (flushAsync + finishWaitSplit + _dyn chain) matches sync bit-for-bit" {
    const ctx = try gpu.open();
    defer ctx.deinit();

    var prng = rng(0x51A6_5917);
    const rand = prng.random();

    const B: u32 = 8;
    const P: u32 = B - 1;
    const Hq: u32 = 16;
    const Hkv: u32 = 4;
    const D: u32 = 128;
    const q_dim = Hq * D;
    const kv_dim = Hkv * D;
    const window: u32 = 2048;
    const cap: u32 = 2056;
    const old_pos: u32 = 2052;
    const exp_acc: u32 = 2;
    const exp_kept: u32 = 3;
    const exp_pos: u32 = old_pos + exp_kept; // 2055 (triggers non-pow2 ring wrap)
    const exp_bonus: u32 = 17;
    const mask_id: u32 = 1999;
    const vocab: u32 = 256;
    const top_k: u32 = 8;
    const shards: u32 = 4;
    const rank: u32 = 32;

    const target_arena = try ctx.alloc(64);
    defer target_arena.deinit();
    const draft_arena = try ctx.alloc(32);
    defer draft_arena.deinit();
    const prev_out = try ctx.alloc(2 * B);
    defer prev_out.deinit();
    const pipe_state = try ctx.alloc(16);
    defer pipe_state.deinit();
    const rope_w = try ctx.alloc(D / 2);
    defer rope_w.deinit();
    const rope_tables = try ctx.alloc(D / 2);
    defer rope_tables.deinit();

    const k_off: u32 = B * q_dim;
    const v_off: u32 = k_off + B * kv_dim;
    const o_off: u32 = v_off + B * kv_dim;
    const ab_ref = try ctx.alloc(o_off + B * q_dim);
    defer ab_ref.deinit();
    const ab_dyn = try ctx.alloc(o_off + B * q_dim);
    defer ab_dyn.deinit();
    const k_ring = try ctx.alloc((cap * kv_dim + 1) / 2);
    defer k_ring.deinit();
    const v_ring = try ctx.alloc((cap * kv_dim + 1) / 2);
    defer v_ring.deinit();
    const p_ref = try ctx.alloc(16 * Hq * B * 132);
    defer p_ref.deinit();
    const p_dyn = try ctx.alloc(16 * Hq * B * 132);
    defer p_dyn.deinit();

    const logits = try ctx.alloc(P * vocab);
    defer logits.deinit();
    const part_v = try ctx.alloc(P * shards * (top_k + 2));
    defer part_v.deinit();
    const part_i = try ctx.alloc(P * shards * top_k);
    defer part_i.deinit();
    const top_v = try ctx.alloc(P * (top_k + 1));
    defer top_v.deinit();
    const top_i = try ctx.alloc(P * top_k);
    defer top_i.deinit();
    const h_sel = try ctx.alloc(P * rank);
    defer h_sel.deinit();
    const pred_cb = try ctx.alloc((vocab * rank + 1) / 2);
    defer pred_cb.deinit();
    const succ_cb = try ctx.alloc((vocab * rank + 1) / 2);
    defer succ_cb.deinit();
    const next_out_ref = try ctx.alloc(2 * B);
    defer next_out_ref.deinit();
    const next_out_dyn = try ctx.alloc(2 * B);
    defer next_out_dyn.deinit();

    const rw_u16 = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(rope_w.floats()));
    for (0..D) |i| rw_u16[i] = bf16(0.5 + rand.floatNorm(f32) * 0.25);
    const rt = rope_tables.floats();
    for (0..D / 2) |j| rt[j] = @floatCast(1.0 / std.math.pow(f64, 10000.0, @as(f64, @floatFromInt(2 * j)) / 128.0));

    const kr_u16 = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(k_ring.floats()));
    const vr_u16 = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(v_ring.floats()));
    for (0..@as(usize, cap) * kv_dim) |i| {
        kr_u16[i] = bf16(rand.floatNorm(f32) * 0.3);
        vr_u16[i] = bf16(rand.floatNorm(f32) * 0.3);
    }

    const abr = ab_ref.floats();
    const abd = ab_dyn.floats();
    for (0..@as(usize, B) * q_dim) |i| {
        const v = rand.floatNorm(f32) * 0.4;
        abr[i] = v;
        abd[i] = v;
    }
    for (0..@as(usize, B) * kv_dim) |i| {
        const kv = rand.floatNorm(f32) * 0.3;
        const vv = rand.floatNorm(f32) * 0.3;
        abr[k_off + i] = kv;
        abd[k_off + i] = kv;
        abr[v_off + i] = vv;
        abd[v_off + i] = vv;
    }
    for (logits.floats()) |*v| v.* = rand.floatNorm(f32) * 2.0;
    for (h_sel.floats()) |*v| v.* = rand.floatNorm(f32) * 0.3;
    for (std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(pred_cb.floats()))) |*v| v.* = bf16(rand.floatNorm(f32) * 0.2);
    for (std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(succ_cb.floats()))) |*v| v.* = bf16(rand.floatNorm(f32) * 0.2);

    const ta = target_arena.structs(u32);
    const da = draft_arena.structs(u32);
    const po = prev_out.structs(u32);
    const tok_x: u32 = 4;
    const tok_xs: u32 = 2;
    po[0] = 5;
    po[1] = 11;
    po[2] = 12;
    po[3] = 13;
    ta[tok_x + 0 * tok_xs] = 11;
    ta[tok_x + 1 * tok_xs] = 12;
    ta[tok_x + 2 * tok_xs] = exp_bonus;

    const draft_tok_off: u32 = 3;
    @memset(da, 0xDEAD_BEEF);
    @memset(pipe_state.structs(u32), 0xDEAD_BEEF);
    @memset(p_ref.floats(), 0);
    @memset(p_dyn.floats(), 0);

    // Phase 1 (simulating target verify command buffer flushed async)
    var p_t1: gpu.Params = .{ .rows = P, .row0 = 0, .x = 0, .xs = vocab, .m = vocab, .heads = shards, .n = top_k, .kind = 1, .eps = 30.0 };
    var p_t2: gpu.Params = .{ .rows = P, .heads = shards, .n = top_k, .kind = 1, .eps = 30.0 };
    try gpu.dispatch(ctx, "df_top16_part", &.{ logits, part_v, part_i }, &p_t1, P * shards * 256, 256);
    try gpu.dispatch(ctx, "df_top16_merge", &.{ part_v, part_i, top_v, top_i }, &p_t2, P * 256, 256);
    try gpu.flushAsync(ctx);
    const split_count = gpu.pending(ctx);
    try testing.expectEqual(@as(usize, 1), split_count);

    // Phase 2 (queued without waiting): accept + prepare + _dyn chain, then ONE finishWaitSplit
    var mctx = ctx;
    mctx.nano_dispatch_flags = gpu.d2_concurrent;
    var p_ap: gpu.Params = .{
        .rows = 6,
        .n = B,
        .m = vocab,
        .pos = old_pos,
        .x = tok_x,
        .xs = tok_xs,
        .y = draft_tok_off,
        .pad_k = mask_id,
    };
    try gpu.dispatch(mctx, "df_accept_and_prepare", &.{ target_arena, prev_out, draft_arena, pipe_state }, &p_ap, 32, 32);
    mctx.nano_dispatch_flags = null;

    var p_rope_dyn: gpu.Params = .{ .w = 0, .dtype = 2, .rows = B, .row0 = 0, .pos = 0xDEAD_BEEF, .x = 0, .xs = q_dim, .heads = Hq, .dim = D, .rot = D, .z = 0, .eps = 1e-6 };
    try gpu.dispatch(ctx, "df_rmsnorm_rope_dyn", &.{ rope_w, ab_dyn, rope_tables, pipe_state }, &p_rope_dyn, ((@as(usize, B) * Hq + 3) / 4) * 128, 128);

    const stripes: u32 = 16;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));
    var p_att_dyn: gpu.Params = .{
        .rows = B,
        .pos = 0xDEAD_BEEF,
        .heads = Hq,
        .kv_heads = Hkv,
        .dim = D,
        .window = window,
        .capacity = cap,
        .taps = stripes,
        .scale = scale,
        .x = 0,
        .xs = q_dim,
        .y = k_off,
        .ys = kv_dim,
        .z = v_off,
        .zs = kv_dim,
        .every = o_off,
        .pad_k = q_dim,
    };
    try gpu.dispatch(ctx, "df_attention_gqa4_dyn", &.{ ab_dyn, k_ring, v_ring, pipe_state }, &p_att_dyn, @as(usize, B) * Hkv * 256, 256);
    try gpu.dispatch(ctx, "df_attention_gqa4_mma_keys_dyn", &.{ ab_dyn, k_ring, v_ring, p_dyn, pipe_state }, &p_att_dyn, @as(usize, Hkv) * stripes * 128, 128);

    var p_sel_dyn: gpu.Params = .{ .rows = P, .n = rank, .m = top_k, .pos = 0xDEAD_BEEF, .x = 0, .xs = rank, .dtype = 2, .kind = 1, .eps = 30.0 };
    try gpu.dispatch(ctx, "df_select_path_dyn", &.{ h_sel, pred_cb, succ_cb, top_v, top_i, next_out_dyn, pipe_state }, &p_sel_dyn, 512, 512);

    var v_gpu: f64 = 0;
    var d_gpu: f64 = 0;
    try gpu.finishWaitSplit(ctx, false, split_count, &v_gpu, &d_gpu);
    try testing.expectEqual(@as(usize, 0), gpu.pending(ctx));
    try testing.expect(v_gpu > 0.0 and d_gpu > 0.0);

    const ps = pipe_state.structs(u32);
    try testing.expectEqual(exp_pos, ps[0]);
    try testing.expectEqual(exp_bonus, ps[1]);
    try testing.expectEqual(exp_acc, ps[2]);
    try testing.expectEqual(exp_kept, ps[3]);
    try testing.expectEqual(exp_bonus, da[draft_tok_off]);
    for (1..B) |i| try testing.expectEqual(mask_id, da[draft_tok_off + i]);

    // Sync reference run at exact (exp_pos, exp_bonus)
    var p_rope_ref = p_rope_dyn;
    p_rope_ref.pos = exp_pos;
    try gpu.dispatch(ctx, "df_rmsnorm_rope", &.{ rope_w, ab_ref, rope_tables }, &p_rope_ref, ((@as(usize, B) * Hq + 3) / 4) * 128, 128);

    var p_att_ref = p_att_dyn;
    p_att_ref.pos = exp_pos;
    try gpu.dispatch(ctx, "df_attention_gqa4", &.{ ab_ref, k_ring, v_ring }, &p_att_ref, @as(usize, B) * Hkv * 256, 256);
    try gpu.dispatch(ctx, "df_attention_gqa4_mma_keys", &.{ ab_ref, k_ring, v_ring, p_ref }, &p_att_ref, @as(usize, Hkv) * stripes * 128, 128);

    var p_sel_ref = p_sel_dyn;
    p_sel_ref.pos = exp_bonus;
    try gpu.dispatch(ctx, "df_select_path", &.{ h_sel, pred_cb, succ_cb, top_v, top_i, next_out_ref }, &p_sel_ref, 512, 512);
    try ctx.finish();

    const abru = ab_ref.structs(u32);
    const abdu = ab_dyn.structs(u32);
    for (0..@as(usize, B) * q_dim) |i| try testing.expectEqual(abru[i], abdu[i]);
    for (0..@as(usize, B) * q_dim) |i| try testing.expectEqual(abru[o_off + i], abdu[o_off + i]);

    const pr = p_ref.structs(u32);
    const pd = p_dyn.structs(u32);
    for (0..@as(usize, B) * Hq * stripes * 132) |i| try testing.expectEqual(pr[i], pd[i]);

    const nor = next_out_ref.structs(u32);
    const nod = next_out_dyn.structs(u32);
    for (0..2 * B) |i| try testing.expectEqual(nor[i], nod[i]);
}

test "Qwen4 per-group RMSNorm, hyper-connections, and stream-mean capture match FP64 oracle" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const ctx = try gpu.open();
    defer ctx.deinit();
    var r = rng(404);

    const T: u32 = 3;
    const S: u32 = 4;
    const H: u32 = 64;
    const LR: u32 = 16;
    const hc_dim = S * H;
    const eps: f32 = 1e-6;

    // Arena slots: x_init[T, H], streams[T, S*H], normed[T, S*H], low[T, LR+S], gate[T, S*H], branch[T, H], mixed[T, H]
    const off_xi: u32 = 0;
    const off_st: u32 = T * H;
    const off_nm: u32 = off_st + T * hc_dim;
    const off_lw: u32 = off_nm + T * hc_dim;
    const off_gt: u32 = off_lw + T * (LR + S);
    const off_br: u32 = off_gt + T * hc_dim;
    const off_mx: u32 = off_br + T * H;
    const abuf = try ctx.alloc(off_mx + T * H);
    defer abuf.deinit();
    const wbuf = try ctx.alloc((hc_dim + 1) / 2);
    defer wbuf.deinit();
    const cap_buf = try ctx.alloc(T * H * 2);
    defer cap_buf.deinit();

    const af = abuf.floats();
    for (0..T * H) |i| af[off_xi + i] = r.random().floatNorm(f32);
    for (0..T * (LR + S)) |i| af[off_lw + i] = r.random().floatNorm(f32);
    for (0..T * hc_dim) |i| af[off_gt + i] = r.random().floatNorm(f32);
    for (0..T * H) |i| af[off_br + i] = r.random().floatNorm(f32);

    const wb = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(wbuf.floats()));
    for (0..hc_dim) |i| wb[i] = bf16(0.5 + 0.5 * r.random().float(f32));

    var p1: gpu.Params = .{ .rows = T, .x = off_xi, .xs = H, .y = off_st, .ys = hc_dim, .n = H, .heads = S };
    try gpu.dispatch(ctx, "mk_hyper_init", &.{abuf}, &p1, T * hc_dim, 64);

    // Perturb stream s uniquely before norm/mix/combine so per-group norm & inject weights are exercised non-trivially.
    try ctx.finish();
    for (0..T) |t| for (0..S) |s| for (0..H) |c| {
        af[off_st + t * hc_dim + s * H + c] *= @as(f32, @floatFromInt(s + 1)) * 0.5 + 0.25;
    };

    var p2: gpu.Params = .{
        .rows = T,
        .x = off_st,
        .xs = hc_dim,
        .y = off_nm,
        .ys = hc_dim,
        .n = H,
        .heads = S,
        .dtype = 2,
        .flags = gpu.flag_has_weight,
        .eps = eps,
    };
    try gpu.dispatch(ctx, "mk_rmsnorm_per_group_vec", &.{ wbuf, abuf }, &p2, @as(usize, T) * S * gpu.normThreads(H), gpu.normThreads(H));

    var p3: gpu.Params = .{ .rows = T, .x = off_lw, .xs = LR + S, .y = off_lw, .ys = LR + S, .n = LR + S, .m = LR, .heads = S };
    try gpu.dispatch(ctx, "mk_hyper_low_gate", &.{abuf}, &p3, T * (LR + S), 64);

    var p4: gpu.Params = .{ .rows = T, .x = off_nm, .xs = hc_dim, .y = off_gt, .ys = hc_dim, .z = off_mx, .zs = H, .n = H, .heads = S };
    try gpu.dispatch(ctx, "mk_hyper_mix_vec4", &.{abuf}, &p4, T * (H / 4), 64);

    var p5: gpu.Params = .{ .rows = T, .x = off_br, .xs = H, .y = off_lw + LR, .ys = LR + S, .z = off_st, .zs = hc_dim, .n = H, .heads = S };
    try gpu.dispatch(ctx, "mk_hyper_combine_vec4", &.{abuf}, &p5, T * (hc_dim / 4), 64);

    var p6: gpu.Params = .{ .rows = T, .x = off_st, .xs = hc_dim, .y = H, .ys = 2 * H, .n = H, .heads = S };
    try gpu.dispatch(ctx, "mk_stream_mean_capture", &.{ abuf, cap_buf }, &p6, T * H, 64);
    try ctx.finish();

    const ref_cap = try a.alloc(f64, T * H);
    const low_in = try a.alloc(f32, T * (LR + S));
    _ = low_in;
    for (0..T) |t| {
        for (0..H) |c| {
            var mix_acc: f64 = 0;
            var cap_acc: f64 = 0;
            for (0..S) |s| {
                // Before combine, compute expected normed & mixed
                var s2: f64 = 0;
                for (0..H) |cc| {
                    const pre_combine = af[off_xi + t * H + cc] * (@as(f32, @floatFromInt(s + 1)) * 0.5 + 0.25);
                    s2 += @as(f64, pre_combine) * pre_combine;
                }
                const inv = 1.0 / @sqrt(s2 / H + eps);
                const pre = af[off_xi + t * H + c] * (@as(f32, @floatFromInt(s + 1)) * 0.5 + 0.25);
                const nval = @as(f64, pre) * inv * fromBf16(wb[s * H + c]);
                try close(nval, af[off_nm + t * hc_dim + s * H + c], 1e-4);
                const gv = @as(f64, af[off_gt + t * hc_dim + s * H + c]);
                mix_acc += nval * (1.0 / (1.0 + @exp(-gv)));

                const post = pre + af[off_br + t * H + c] * af[off_lw + LR + t * (LR + S) + s];
                try close(post, af[off_st + t * hc_dim + s * H + c], 1e-4);
                cap_acc += post;
            }
            try close(mix_acc / S, af[off_mx + t * H + c], 1e-4);
            ref_cap[t * H + c] = cap_acc / S;
            try close(ref_cap[t * H + c], cap_buf.floats()[t * (2 * H) + H + c], 1e-4);
        }
    }
}

test "Qwen4 PLE hash (SplitMix64 + EOS cutoff) and gated dilated conv match CPU oracle & T=1 vs batched" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const ctx = try gpu.open();
    defer ctx.deinit();
    var r = rng(405);

    const T: u32 = 6;
    const cap: u32 = 32;
    const n_gram: u32 = 3;
    const hpn: u32 = 2;
    const out_heads: u32 = (n_gram - 1) * hpn;
    const eos: u32 = 99;
    const mults = [_]u64{ 1001, 2003, 3005 };
    const vocabs = [_]u32{ 10007, 10009, 10037, 10039 };
    // Include EOS at pos 2 so pos 3 checks EOS cutoff on n=3 gram.
    const toks = [_]u32{ 11, 22, eos, 33, 44, 55 };

    const meta = try ctx.alloc(16);
    defer meta.deinit();
    {
        const mb = std.mem.sliceAsBytes(meta.floats());
        var cu: usize = 0;
        for (mults) |m| {
            std.mem.writeInt(u64, mb[cu..][0..8], m, .little);
            cu += 8;
        }
        for (vocabs) |v| {
            std.mem.writeInt(u32, mb[cu..][0..4], v, .little);
            cu += 4;
        }
    }

    const hist = try ctx.alloc(cap);
    defer hist.deinit();
    @memset(hist.floats(), 0);
    const H: u32 = 16;
    const S: u32 = 2;
    const hc_dim = S * H;
    const taps: u32 = 4;
    const dil: u32 = 3;
    const ring_cap = cap;

    const abuf = try ctx.alloc(T + T * out_heads + T * hc_dim + T * H + T * hc_dim);
    defer abuf.deinit();
    const off_tok: u32 = 0;
    const off_idx: u32 = T;
    const off_key: u32 = off_idx + T * out_heads;
    const off_val: u32 = off_key + T * hc_dim;
    const off_str: u32 = off_val + T * H;

    for (0..T) |t| {
        abuf.structs(u32)[off_tok + t] = toks[t];
    }
    const af = abuf.floats();
    for (0..T * hc_dim) |i| af[off_key + i] = r.random().floatNorm(f32);
    for (0..T * H) |i| af[off_val + i] = r.random().floatNorm(f32);
    const orig_str = try a.alloc(f32, T * hc_dim);
    for (0..T * hc_dim) |i| {
        orig_str[i] = r.random().floatNorm(f32);
        af[off_str + i] = orig_str[i];
    }

    const nk = try ctx.alloc(hc_dim);
    const nq = try ctx.alloc(hc_dim);
    const nc = try ctx.alloc(hc_dim);
    const cw = try ctx.alloc(hc_dim * taps);
    const ring_seq = try ctx.alloc(ring_cap * hc_dim);
    const ring_bat = try ctx.alloc(ring_cap * hc_dim);
    defer {
        nk.deinit();
        nq.deinit();
        nc.deinit();
        cw.deinit();
        ring_seq.deinit();
        ring_bat.deinit();
    }
    @memset(ring_seq.floats(), 0);
    @memset(ring_bat.floats(), 0);
    for (nk.floats()) |*v| v.* = r.random().floatNorm(f32);
    for (nq.floats()) |*v| v.* = r.random().floatNorm(f32);
    for (nc.floats()) |*v| v.* = r.random().floatNorm(f32);
    for (cw.floats()) |*v| v.* = r.random().floatNorm(f32);

    // Batched run
    var ph: gpu.Params = .{ .rows = T, .x = off_tok, .xs = 1, .y = off_idx, .ys = out_heads, .n = n_gram, .m = hpn, .heads = out_heads, .dim = eos, .capacity = cap };
    try gpu.dispatch(ctx, "mk_ple_hash", &.{ abuf, hist, meta }, &ph, T, T);

    const tg = gpu.normThreads(H);
    var pp: gpu.Params = .{ .rows = T, .x = off_key, .xs = hc_dim, .y = off_val, .ys = H, .z = off_str, .zs = hc_dim, .heads = S, .dim = H, .capacity = ring_cap, .eps = 1e-6 };
    try gpu.dispatch(ctx, "mk_ple_gate_prep", &.{ abuf, ring_bat, nk, nq, nc }, &pp, @as(usize, T) * S * tg, tg);
    var cp: gpu.Params = .{ .rows = T, .z = off_str, .zs = hc_dim, .n = hc_dim, .taps = taps, .every = dil, .capacity = ring_cap };
    try gpu.dispatch(ctx, "mk_ple_conv_add", &.{ abuf, ring_bat, cw }, &cp, T * hc_dim, 64);
    try ctx.finish();

    const batch_idx = try a.dupe(u32, abuf.structs(u32)[off_idx..][0 .. T * out_heads]);
    const batch_str = try a.dupe(f32, af[off_str..][0 .. T * hc_dim]);

    // Check CPU hash oracle with EOS cutoff
    for (0..T) |t| {
        const t0: u64 = toks[t];
        const t1: u64 = if (t >= 1) toks[t - 1] else eos;
        const t2: u64 = if (t >= 2 and t1 != eos) toks[t - 2] else eos;
        const m1 = (t0 * mults[0]) ^ (t1 * mults[1]);
        const m2 = m1 ^ (t2 * mults[2]);
        try testing.expectEqual(@as(u32, @intCast(m1 % vocabs[0])), batch_idx[t * out_heads + 0]);
        try testing.expectEqual(@as(u32, @intCast(m1 % vocabs[1])), batch_idx[t * out_heads + 1]);
        try testing.expectEqual(@as(u32, @intCast(m2 % vocabs[2])), batch_idx[t * out_heads + 2]);
        try testing.expectEqual(@as(u32, @intCast(m2 % vocabs[3])), batch_idx[t * out_heads + 3]);
    }

    // Check 1-by-1 token parity
    @memset(hist.floats(), 0);
    @memcpy(af[off_str..][0 .. T * hc_dim], orig_str);
    for (0..T) |t| {
        ph = .{ .rows = 1, .row0 = @intCast(t), .x = off_tok, .xs = 1, .y = off_idx, .ys = out_heads, .n = n_gram, .m = hpn, .heads = out_heads, .dim = eos, .capacity = cap };
        try gpu.dispatch(ctx, "mk_ple_hash", &.{ abuf, hist, meta }, &ph, 1, 1);
        pp.rows = 1;
        pp.row0 = @intCast(t);
        cp.rows = 1;
        cp.row0 = @intCast(t);
        try gpu.dispatch(ctx, "mk_ple_gate_prep", &.{ abuf, ring_seq, nk, nq, nc }, &pp, S * tg, tg);
        try gpu.dispatch(ctx, "mk_ple_conv_add", &.{ abuf, ring_seq, cw }, &cp, hc_dim, 64);
    }
    try ctx.finish();
    try testing.expectEqualSlices(u32, batch_idx, abuf.structs(u32)[off_idx..][0 .. T * out_heads]);
    for (0..T * hc_dim) |i| try testing.expectEqual(@as(u32, @bitCast(batch_str[i])), @as(u32, @bitCast(af[off_str + i])));
}

test "Qwen4 topk softmax router, 3D MLX Q4 MoE, QSA sparse attention, and GDN tape rewind parity" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const ctx = try gpu.open();
    defer ctx.deinit();
    var r = rng(406);

    // 1. Router + 3D MLX Q4 MoE vs FP64 oracle
    {
        const T: u32 = 2;
        const E: u32 = 16;
        const K: u32 = 3;
        const H: u32 = 64;
        const I: u32 = 64;
        const group: u32 = 64;

        const qg = try quantize(ctx, a, &r, E * I, H, group);
        const qu = try quantize(ctx, a, &r, E * I, H, group);
        const qd = try quantize(ctx, a, &r, E * H, I, group);
        defer {
            qg.w.deinit(); qg.s.deinit(); qg.b.deinit();
            qu.w.deinit(); qu.s.deinit(); qu.b.deinit();
            qd.w.deinit(); qd.s.deinit(); qd.b.deinit();
        }

        const off_l: u32 = 0;
        const off_r: u32 = T * E;
        const off_x: u32 = off_r + T * 2 * K;
        const off_mid: u32 = off_x + T * H;
        const off_out: u32 = off_mid + T * K * I;
        const abuf = try ctx.alloc(off_out + T * H);
        defer abuf.deinit();
        const af = abuf.floats();
        for (0..T * E) |i| af[off_l + i] = r.random().floatNorm(f32);
        for (0..T * H) |i| af[off_x + i] = r.random().floatNorm(f32);

        var rp: gpu.Params = .{ .rows = T, .x = off_l, .xs = E, .y = off_r, .ys = 2 * K, .n = E, .m = K };
        try gpu.dispatch(ctx, "mk_route_topk_softmax", &.{abuf}, &rp, T * 256, 256);

        var mx: gpu.ParamsX = .{
            .p = .{ .rows = T, .x = off_x, .xs = H, .y = off_mid, .ys = K * I, .z = off_r, .zs = 2 * K, .n = H, .m = I, .heads = K, .dim = E, .bits = 4, .group = group },
        };
        mx.mat[0] = .{ .m = I, .sdtype = 2, .bdtype = 2 };
        mx.mat[1] = .{ .m = I, .sdtype = 2, .bdtype = 2 };
        try gpu.dispatch(ctx, "mk_mlx_moe_gate_up_q4", &.{ qg.w, qg.s, qg.b, qu.w, qu.s, qu.b, abuf }, &mx, @as(usize, T) * K * ((I + 1) / 2) * 32, 128);

        var dp: gpu.Params = .{ .rows = T, .x = off_mid, .xs = K * I, .y = off_out, .ys = H, .z = off_r, .zs = 2 * K, .n = I, .m = H, .heads = K, .dim = E, .bits = 4, .group = group, .sdtype = 2, .bdtype = 2 };
        try gpu.dispatch(ctx, "mk_mlx_moe_down_q4", &.{ qd.w, qd.s, qd.b, abuf }, &dp, @as(usize, T) * ((H + 1) / 2) * 256, 256);
        try ctx.finish();

        for (0..T) |t| {
            const rw_slice = af[off_r + t * 2 * K ..][0 .. 2 * K];
            const id_slice = abuf.structs(u32)[off_r + t * 2 * K ..][0..K];
            var expect_out: [H]f64 = @splat(0);
            for (0..K) |slot| {
                const eid = id_slice[slot];
                const w = rw_slice[K + slot];
                for (0..H) |o| {
                    var sum_d: f64 = 0;
                    for (0..I) |i| {
                        var sg: f64 = 0;
                        var su: f64 = 0;
                        for (0..H) |c| {
                            sg += qg.dense[(eid * I + i) * H + c] * af[off_x + t * H + c];
                            su += qu.dense[(eid * I + i) * H + c] * af[off_x + t * H + c];
                        }
                        const mid = (sg / (1.0 + @exp(-sg))) * su;
                        sum_d += qd.dense[(eid * H + o) * I + i] * mid;
                    }
                    expect_out[o] += sum_d * w;
                }
            }
            for (0..H) |o| try close(expect_out[o], af[off_out + t * H + o], 1e-3);
        }
    }

    // 2. QSA top-k block radix selection + sparse attention
    {
        const ctx_len: u32 = 24;
        const cr: u32 = 4;
        const n_blk: u32 = ctx_len / cr; // 6 blocks
        const top_b: u32 = 2;
        const hq: u32 = 4;
        const hkv: u32 = 1;
        const dim: u32 = 32;
        const idx_h: u32 = 2;
        const idx_d: u32 = 32;

        const iq = try ctx.alloc(idx_h * idx_d);
        const bk = try ctx.alloc(ctx_len * idx_d);
        const scores = try ctx.alloc(n_blk);
        const sel = try ctx.alloc(top_b);
        const qq = try ctx.alloc(hq * dim);
        const kc = try ctx.alloc(ctx_len * hkv * dim);
        const vc = try ctx.alloc(ctx_len * hkv * dim);
        const abuf = try ctx.alloc(hq * 2 * dim + hq * dim);
        defer {
            iq.deinit(); bk.deinit(); scores.deinit(); sel.deinit();
            qq.deinit(); kc.deinit(); vc.deinit(); abuf.deinit();
        }
        for (iq.floats()) |*v| v.* = r.random().floatNorm(f32);
        for (bk.floats()) |*v| v.* = r.random().floatNorm(f32);
        for (qq.floats()) |*v| v.* = r.random().floatNorm(f32);
        for (kc.floats()) |*v| v.* = r.random().floatNorm(f32);
        for (vc.floats()) |*v| v.* = r.random().floatNorm(f32);
        for (abuf.floats()) |*v| v.* = r.random().floatNorm(f32);

        const q_pos = ctx_len - 1; // 23 -> n_complete = 6, partial = 0
        var sp: gpu.Params = .{ .rows = 1, .pos = q_pos, .n = top_b, .m = n_blk, .heads = idx_h, .dim = idx_d, .every = cr, .capacity = ctx_len };
        try gpu.dispatch(ctx, "mk_qsa_score_blocks", &.{ iq, bk, scores }, &sp, n_blk * 32, 32);
        try gpu.dispatch(ctx, "mk_qsa_topk_blocks", &.{ scores, sel }, &sp, 256, 256);

        var ap: gpu.Params = .{ .rows = 1, .pos = q_pos, .x = 0, .xs = hq * 2 * dim, .y = hq * 2 * dim, .ys = hq * dim, .m = top_b, .heads = hq, .kv_heads = hkv, .dim = dim, .every = cr, .capacity = ctx_len, .scale = 1.0 / @sqrt(@as(f32, dim)) };
        try gpu.dispatch(ctx, "mk_qsa_attn_sparse", &.{ abuf, qq, kc, vc, sel }, &ap, hq * 256, 256);
        try ctx.finish();

        // Check selected blocks match top-2 of scores
        var blk_scores = try a.alloc(f32, n_blk);
        for (0..n_blk) |b| {
            var tot: f64 = 0;
            for (0..idx_h) |ih| {
                var dot: f64 = 0;
                for (0..idx_d) |d| dot += iq.floats()[ih * idx_d + d] * bk.floats()[(b * cr + cr - 1) * idx_d + d];
                if (dot > 0) tot += dot;
            }
            blk_scores[b] = @floatCast(tot / @sqrt(@as(f64, idx_d)));
            try close(blk_scores[b], scores.floats()[b], 1e-4);
        }
        const s0 = sel.structs(u32)[0];
        const s1 = sel.structs(u32)[1];
        try testing.expect(s0 < n_blk and s1 < n_blk and s0 != s1);
        for (0..n_blk) |b| if (b != s0 and b != s1) {
            try testing.expect(blk_scores[s0] >= blk_scores[b] - 1e-6);
            try testing.expect(blk_scores[s1] >= blk_scores[b] - 1e-6);
        };
    }

    // 3. Deferred-commit GDN tape verify + rewind matches unrewound mk_gated_delta_net bit-for-bit
    {
        const kh: u32 = 2;
        const vh: u32 = 4;
        const dim: u32 = 32;
        const vdim: u32 = 32;
        const kdim = kh * dim;
        const val_dim = vh * vdim;
        const conv_dim = 2 * kdim + val_dim;
        const tape_stride = kdim + val_dim + 2 * vh;

        const T_acc1: u32 = 3;
        const T_ver1: u32 = 5; // 3 accepted, 2 rejected
        const T_ver2: u32 = 4;
        const total_T = T_acc1 + T_ver2;

        const a_log = try ctx.alloc(vh);
        const dt_bias = try ctx.alloc(vh);
        const s_ref = try ctx.alloc(vh * vdim * dim);
        const s_tape = try ctx.alloc(vh * vdim * dim);
        const t0 = try ctx.alloc(8 * tape_stride);
        const t1 = try ctx.alloc(8 * tape_stride);
        defer {
            a_log.deinit(); dt_bias.deinit(); s_ref.deinit(); s_tape.deinit(); t0.deinit(); t1.deinit();
        }
        @memset(s_ref.floats(), 0);
        @memset(s_tape.floats(), 0);
        for (a_log.floats()) |*v| v.* = r.random().floatNorm(f32) * 0.2;
        for (dt_bias.floats()) |*v| v.* = r.random().floatNorm(f32);

        const qkv_all = try a.alloc(f32, total_T * conv_dim);
        const a_all = try a.alloc(f32, total_T * vh);
        const b_all = try a.alloc(f32, total_T * vh);
        for (qkv_all) |*v| v.* = r.random().floatNorm(f32);
        for (a_all) |*v| v.* = r.random().floatNorm(f32);
        for (b_all) |*v| v.* = r.random().floatNorm(f32);

        const abuf = try ctx.alloc(8 * (conv_dim + vh + vh + val_dim));
        defer abuf.deinit();
        const off_qkv: u32 = 0;
        const off_a: u32 = 8 * conv_dim;
        const off_b: u32 = off_a + 8 * vh;
        const off_o: u32 = off_b + 8 * vh;

        // Reference continuous run over the 7 accepted tokens (0..3, then 3..7)
        const af = abuf.floats();
        for (0..total_T) |t| {
            @memcpy(af[off_qkv + t * conv_dim ..][0..conv_dim], qkv_all[t * conv_dim ..][0..conv_dim]);
            @memcpy(af[off_a + t * vh ..][0..vh], a_all[t * vh ..][0..vh]);
            @memcpy(af[off_b + t * vh ..][0..vh], b_all[t * vh ..][0..vh]);
        }
        var gp_ref: gpu.Params = .{
            .rows = total_T,
            .x = off_qkv, .xs = conv_dim,
            .y = off_a, .ys = vh,
            .z = off_b, .zs = vh,
            .every = off_o, .pad_k = val_dim,
            .kv_heads = kh, .heads = vh, .dim = dim, .m = vdim, .eps = 1e-6,
        };
        try gpu.dispatch(ctx, "mk_gated_delta_net", &.{ a_log, dt_bias, abuf, s_ref }, &gp_ref, @as(usize, vh) * vdim * 32, 128);
        try ctx.finish();
        const ref_out = try a.dupe(f32, af[off_o + T_acc1 * val_dim ..][0 .. T_ver2 * val_dim]);

        // Tape verify 1: 3 accepted + 2 bogus tail tokens
        for (0..T_ver1) |t| {
            if (t < T_acc1) {
                @memcpy(af[off_qkv + t * conv_dim ..][0..conv_dim], qkv_all[t * conv_dim ..][0..conv_dim]);
                @memcpy(af[off_a + t * vh ..][0..vh], a_all[t * vh ..][0..vh]);
                @memcpy(af[off_b + t * vh ..][0..vh], b_all[t * vh ..][0..vh]);
            } else {
                for (0..conv_dim) |c| af[off_qkv + t * conv_dim + c] = 9.0;
                for (0..vh) |h| af[off_a + t * vh + h] = 3.0;
                for (0..vh) |h| af[off_b + t * vh + h] = 3.0;
            }
        }
        var gp_v1 = gp_ref;
        gp_v1.rows = T_ver1;
        gp_v1.taps = 0;
        gp_v1.capacity = tape_stride;
        try gpu.dispatch(ctx, "mk_gdn_verify_tape", &.{ a_log, dt_bias, abuf, s_tape, t1, t0 }, &gp_v1, @as(usize, vh) * vdim * 32, 128);
        try ctx.finish();

        // Simulated rewind to 3 accepted tokens, then verify 2 of length 4 + final flush
        for (0..T_ver2) |t| {
            const src_t = T_acc1 + t;
            @memcpy(af[off_qkv + t * conv_dim ..][0..conv_dim], qkv_all[src_t * conv_dim ..][0..conv_dim]);
            @memcpy(af[off_a + t * vh ..][0..vh], a_all[src_t * vh ..][0..vh]);
            @memcpy(af[off_b + t * vh ..][0..vh], b_all[src_t * vh ..][0..vh]);
        }
        var gp_v2 = gp_ref;
        gp_v2.rows = T_ver2;
        gp_v2.taps = T_acc1;
        gp_v2.capacity = tape_stride;
        try gpu.dispatch(ctx, "mk_gdn_verify_tape", &.{ a_log, dt_bias, abuf, s_tape, t0, t1 }, &gp_v2, @as(usize, vh) * vdim * 32, 128);

        var fp: gpu.Params = .{ .taps = T_ver2, .capacity = tape_stride, .kv_heads = kh, .heads = vh, .dim = dim, .m = vdim };
        try gpu.dispatch(ctx, "mk_gdn_flush_tape", &.{ s_tape, t1 }, &fp, @as(usize, vh) * vdim * 32, 128);
        try ctx.finish();

        // Check outputs and final S state are 100% bit-identical (0 ULP)
        const got_o_u32 = abuf.structs(u32)[off_o..][0 .. T_ver2 * val_dim];
        const ref_o_u32 = std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(ref_out));
        try testing.expectEqualSlices(u32, ref_o_u32, got_o_u32);
        try testing.expectEqualSlices(u32, s_ref.structs(u32), s_tape.structs(u32));
    }
}

test "df_mlx_q4_g64_s1_m8n16 matches CPU and mk_linear_q4_r1_t1 across rows and tail M" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const ctx = try gpu.open();
    defer ctx.deinit();
    var prng = rng(4242);
    const r = prng.random();

    for ([_][3]usize{ .{ 77, 128, 7 }, .{ 257, 256, 8 }, .{ 64, 192, 1 }, .{ 99, 128, 5 } }) |cfg| {
        const m = cfg[0];
        const n = cfg[1];
        const rows = cfg[2];
        const row0: usize = 2;
        const tot_rows = row0 + rows + 1;
        const q = try quantize(ctx, a, &prng, m, n, 64);
        defer {
            q.w.deinit();
            q.s.deinit();
            q.b.deinit();
        }
        const xs = n + 4;
        const ys = m + 3;
        const src_off: usize = 8;
        const dst_off: usize = src_off + tot_rows * xs;
        const ref_off: usize = dst_off + tot_rows * ys;
        const buf = try ctx.alloc(ref_off + tot_rows * ys);
        defer buf.deinit();

        const f = buf.floats();
        @memset(f, 0);
        for (0..tot_rows) |row| {
            for (0..n) |c| f[src_off + row * xs + c] = r.floatNorm(f32) * 0.5;
        }
        var p: gpu.Params = .{
            .rows = @intCast(rows),
            .row0 = @intCast(row0),
            .x = @intCast(src_off),
            .xs = @intCast(xs),
            .y = @intCast(dst_off),
            .ys = @intCast(ys),
            .n = @intCast(n),
            .m = @intCast(m),
            .bits = 4,
            .group = 64,
            .sdtype = 2,
            .bdtype = 2,
        };
        try gpu.dispatch(ctx, "df_mlx_q4_g64_s1_m8n16", &.{ buf, q.w, q.s, q.b, buf }, &p, ((m + 15) / 16) * 32, 32);

        var rp = p;
        rp.rows = 1;
        rp.y = @intCast(ref_off);
        for (0..rows) |dr| {
            rp.row0 = @intCast(row0 + dr);
            try gpu.dispatch(ctx, "mk_linear_q4_r1_t1", &.{ q.w, q.s, q.b, buf }, &rp, m * 32, 32);
        }
        try ctx.finish();

        var max_cpu_diff: f32 = 0;
        var max_ref_diff: f32 = 0;
        for (0..rows) |dr| {
            for (0..m) |col| {
                var acc: f64 = 0;
                for (0..n) |k| {
                    acc += @as(f64, f[src_off + (row0 + dr) * xs + k]) * @as(f64, q.dense[col * n + k]);
                }
                const got = f[dst_off + (row0 + dr) * ys + col];
                const kref = f[ref_off + (row0 + dr) * ys + col];
                try testing.expect(std.math.isFinite(got));
                max_cpu_diff = @max(max_cpu_diff, @abs(got - @as(f32, @floatCast(acc))));
                max_ref_diff = @max(max_ref_diff, @abs(got - kref));
            }
        }
        try testing.expect(max_cpu_diff < 2e-3);
        try testing.expect(max_ref_diff < 2e-3);
    }
}

test "df_attention_gqa8[_mma_keys] match df_attention across short wrap poison and 4k" {
    const ctx = try gpu.open();
    defer ctx.deinit();

    const Hq: u32 = 16;
    const Hkv: u32 = 2;
    const D: u32 = 128;
    const q_dim = Hq * D;
    const kv_dim = Hkv * D;
    const window: u32 = 2048;
    const B: u32 = 8;
    const B_pad: u32 = 12;
    const cap: u32 = window + B;
    const scale: f32 = 1.0 / @sqrt(@as(f32, D));

    const q_off: u32 = 0;
    const k_off: u32 = q_off + B_pad * q_dim;
    const v_off: u32 = k_off + B_pad * kv_dim;
    const ref_off: u32 = v_off + B_pad * kv_dim;
    const gqa8_off: u32 = ref_off + B * q_dim;
    const mma_off: u32 = gqa8_off + B * q_dim;
    const gqa8_dyn_off: u32 = mma_off + B * q_dim;
    const mma_dyn_off: u32 = gqa8_dyn_off + B * q_dim;

    const ab = try ctx.alloc(mma_dyn_off + B * q_dim);
    defer ab.deinit();
    const k_ring = try ctx.alloc((@as(usize, cap) * kv_dim + 1) / 2);
    defer k_ring.deinit();
    const v_ring = try ctx.alloc((@as(usize, cap) * kv_dim + 1) / 2);
    defer v_ring.deinit();
    const att_partials = try ctx.alloc(16 * @as(usize, Hq) * 8 * 132);
    defer att_partials.deinit();
    const pipe_state = try ctx.alloc(16);
    defer pipe_state.deinit();

    var prng = rng(9009);
    const rand = prng.random();
    const af = ab.floats();
    const au = ab.structs(u32);
    const kr_u16 = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(k_ring.floats()));
    const vr_u16 = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(v_ring.floats()));

    for ([_]struct { ctx_pos: u32, rows: u32 }{
        .{ .ctx_pos = 128, .rows = 8 },
        .{ .ctx_pos = 2044, .rows = 8 },
        .{ .ctx_pos = 3990, .rows = 8 },
        .{ .ctx_pos = 3990, .rows = 3 },
    }) |tc| {
        const min_ctx_start: u32 = if (tc.ctx_pos + 1 > window) tc.ctx_pos + 1 - window else 0;
        const span = (tc.ctx_pos - min_ctx_start) + tc.rows;
        const stripes = @min(@as(u32, 16), @max(@as(u32, 1), (span + 15) / 16));

        for (0..cap) |s| {
            const base = s * kv_dim;
            for (0..kv_dim) |i| {
                kr_u16[base + i] = bf16(rand.floatNorm(f32) * 0.35);
                vr_u16[base + i] = bf16(rand.floatNorm(f32) * 0.35);
            }
        }
        if (tc.ctx_pos < cap) {
            for (tc.ctx_pos..cap) |s| {
                @memset(kr_u16[s * kv_dim ..][0..kv_dim], 0x7fc0);
                @memset(vr_u16[s * kv_dim ..][0..kv_dim], 0x7fc0);
            }
        } else if (min_ctx_start > 0) {
            const evicted_slot = @as(usize, (min_ctx_start - 1) % cap);
            @memset(kr_u16[evicted_slot * kv_dim ..][0..kv_dim], 0x7fc0);
            @memset(vr_u16[evicted_slot * kv_dim ..][0..kv_dim], 0x7fc0);
        }

        for (0..tc.rows) |r| {
            for (0..q_dim) |c| af[q_off + r * q_dim + c] = rand.floatNorm(f32) * 0.35;
            for (0..kv_dim) |c| {
                af[k_off + r * kv_dim + c] = rand.floatNorm(f32) * 0.35;
                af[v_off + r * kv_dim + c] = rand.floatNorm(f32) * 0.35;
            }
        }
        for (tc.rows..B_pad) |r| {
            @memset(au[k_off + r * kv_dim ..][0..kv_dim], 0x7fc0_0000);
            @memset(au[v_off + r * kv_dim ..][0..kv_dim], 0x7fc0_0000);
        }
        @memset(af[ref_off .. mma_dyn_off + B * q_dim], 0);
        @memset(att_partials.floats(), @bitCast(@as(u32, 0x7fc0_0000)));
        pipe_state.structs(u32)[0] = tc.ctx_pos;

        var ap: gpu.Params = .{
            .rows = tc.rows,
            .pos = tc.ctx_pos,
            .heads = Hq,
            .kv_heads = Hkv,
            .dim = D,
            .window = window,
            .capacity = cap,
            .taps = stripes,
            .scale = scale,
            .x = q_off,
            .xs = q_dim,
            .y = k_off,
            .ys = kv_dim,
            .z = v_off,
            .zs = kv_dim,
            .every = ref_off,
            .pad_k = q_dim,
        };
        try gpu.dispatch(ctx, "df_attention", &.{ ab, k_ring, v_ring }, &ap, @as(usize, tc.rows) * Hq * 256, 256);

        var ag = ap;
        ag.every = gqa8_off;
        try gpu.dispatch(ctx, "df_attention_gqa8", &.{ ab, k_ring, v_ring }, &ag, @as(usize, tc.rows) * Hkv * 128, 128);

        var ag_dyn = ap;
        ag_dyn.pos = 0;
        ag_dyn.every = gqa8_dyn_off;
        try gpu.dispatch(ctx, "df_attention_gqa8_dyn", &.{ ab, k_ring, v_ring, pipe_state }, &ag_dyn, @as(usize, tc.rows) * Hkv * 128, 128);

        var am = ap;
        am.every = mma_off;
        try gpu.dispatch(ctx, "df_attention_gqa8_mma_keys", &.{ ab, k_ring, v_ring, att_partials }, &am, @as(usize, Hkv) * stripes * 256, 256);
        try gpu.dispatch(ctx, "df_attention_gqa4_mma_merge", &.{ ab, att_partials }, &am, @as(usize, tc.rows) * Hq * 32, 128);

        var am_dyn = ap;
        am_dyn.pos = 0;
        am_dyn.every = mma_dyn_off;
        try gpu.dispatch(ctx, "df_attention_gqa8_mma_keys_dyn", &.{ ab, k_ring, v_ring, att_partials, pipe_state }, &am_dyn, @as(usize, Hkv) * stripes * 256, 256);
        try gpu.dispatch(ctx, "df_attention_gqa4_mma_merge", &.{ ab, att_partials }, &am_dyn, @as(usize, tc.rows) * Hq * 32, 128);
        try ctx.finish();

        var max_g8: f32 = 0;
        var max_mma: f32 = 0;
        for (0..@as(usize, tc.rows) * q_dim) |i| {
            const rv = af[ref_off + i];
            const gv = af[gqa8_off + i];
            const mv = af[mma_off + i];
            try testing.expect(std.math.isFinite(gv));
            try testing.expect(std.math.isFinite(mv));
            max_g8 = @max(max_g8, @abs(rv - gv));
            max_mma = @max(max_mma, @abs(rv - mv));
            try testing.expectEqual(au[gqa8_off + i], au[gqa8_dyn_off + i]);
            try testing.expectEqual(au[mma_off + i], au[mma_dyn_off + i]);
        }
        try testing.expect(max_g8 < 2e-3);
        try testing.expect(max_mma < 3e-3);
    }
}

test "df_attention_gqa8[_mma_keys] causal flags=1 match df_attention and ignore future tokens" {
    const ctx = try gpu.open();
    defer ctx.deinit();

    const Hq: u32 = 16;
    const Hkv: u32 = 2;
    const D: u32 = 128;
    const q_dim = Hq * D;
    const kv_dim = Hkv * D;
    const window: u32 = 2048;
    const B: u32 = 8;
    const cap: u32 = window + B;
    const scale: f32 = 1.0 / @sqrt(@as(f32, D));

    const q_off: u32 = 0;
    const k_off: u32 = q_off + B * q_dim;
    const v_off: u32 = k_off + B * kv_dim;
    const ref_off: u32 = v_off + B * kv_dim;
    const gqa8_off: u32 = ref_off + B * q_dim;
    const mma_off: u32 = gqa8_off + B * q_dim;

    const ab = try ctx.alloc(mma_off + B * q_dim);
    defer ab.deinit();
    const k_ring = try ctx.alloc((@as(usize, cap) * kv_dim + 1) / 2);
    defer k_ring.deinit();
    const v_ring = try ctx.alloc((@as(usize, cap) * kv_dim + 1) / 2);
    defer v_ring.deinit();
    const att_partials = try ctx.alloc(16 * @as(usize, Hq) * 8 * 132);
    defer att_partials.deinit();

    var prng = rng(9017);
    const rand = prng.random();
    const af = ab.floats();
    const kr_u16 = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(k_ring.floats()));
    const vr_u16 = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(v_ring.floats()));

    for ([_]struct { ctx_pos: u32, rows: u32 }{
        .{ .ctx_pos = 128, .rows = 8 },
        .{ .ctx_pos = 2048, .rows = 8 },
        .{ .ctx_pos = 2048, .rows = 5 },
    }) |tc| {
        const min_ctx_start: u32 = if (tc.ctx_pos + 1 > window) tc.ctx_pos + 1 - window else 0;
        const span = (tc.ctx_pos - min_ctx_start) + tc.rows;
        const stripes = @min(@as(u32, 16), @max(@as(u32, 1), (span + 15) / 16));

        for (0..cap) |s| {
            const base = s * kv_dim;
            for (0..kv_dim) |i| {
                kr_u16[base + i] = bf16(rand.floatNorm(f32) * 0.35);
                vr_u16[base + i] = bf16(rand.floatNorm(f32) * 0.35);
            }
        }
        for (0..tc.rows) |r| {
            for (0..q_dim) |c| af[q_off + r * q_dim + c] = rand.floatNorm(f32) * 0.35;
            for (0..kv_dim) |c| {
                af[k_off + r * kv_dim + c] = rand.floatNorm(f32) * 0.35;
                af[v_off + r * kv_dim + c] = rand.floatNorm(f32) * 0.35;
            }
        }

        const runCausal = struct {
            fn call(c: anytype, buf: anytype, kr: anytype, vr: anytype, partials: anytype, rows: u32, pos: u32, st: u32, r_off: u32, g_off: u32, m_off: u32) !void {
                var ap: gpu.Params = .{
                    .rows = rows,
                    .pos = pos,
                    .heads = Hq,
                    .kv_heads = Hkv,
                    .dim = D,
                    .window = window,
                    .capacity = cap,
                    .taps = st,
                    .scale = scale,
                    .flags = 1,
                    .x = q_off,
                    .xs = q_dim,
                    .y = k_off,
                    .ys = kv_dim,
                    .z = v_off,
                    .zs = kv_dim,
                    .every = r_off,
                    .pad_k = q_dim,
                };
                try gpu.dispatch(c, "df_attention", &.{ buf, kr, vr }, &ap, @as(usize, rows) * Hq * 256, 256);
                var ag = ap;
                ag.every = g_off;
                try gpu.dispatch(c, "df_attention_gqa8", &.{ buf, kr, vr }, &ag, @as(usize, rows) * Hkv * 128, 128);
                var am = ap;
                am.every = m_off;
                try gpu.dispatch(c, "df_attention_gqa8_mma_keys", &.{ buf, kr, vr, partials }, &am, @as(usize, Hkv) * st * 256, 256);
                try gpu.dispatch(c, "df_attention_gqa4_mma_merge", &.{ buf, partials }, &am, @as(usize, rows) * Hq * 32, 128);
                try c.finish();
            }
        }.call;

        try runCausal(ctx, ab, k_ring, v_ring, att_partials, tc.rows, tc.ctx_pos, stripes, ref_off, gqa8_off, mma_off);
        var max_g8: f32 = 0;
        var max_mma: f32 = 0;
        for (0..@as(usize, tc.rows) * q_dim) |i| {
            max_g8 = @max(max_g8, @abs(af[ref_off + i] - af[gqa8_off + i]));
            max_mma = @max(max_mma, @abs(af[ref_off + i] - af[mma_off + i]));
        }
        try testing.expect(max_g8 < 2e-3);
        try testing.expect(max_mma < 3e-3);

        // Perturb row > 0 KV heavily and confirm row 0 output is unchanged by causal masking.
        const row0_ref = try testing.allocator.dupe(f32, af[gqa8_off .. gqa8_off + q_dim]);
        defer testing.allocator.free(row0_ref);
        const row0_mma = try testing.allocator.dupe(f32, af[mma_off .. mma_off + q_dim]);
        defer testing.allocator.free(row0_mma);
        for (1..tc.rows) |r| {
            for (0..kv_dim) |c| {
                af[k_off + r * kv_dim + c] = 12.5;
                af[v_off + r * kv_dim + c] = -99.0;
            }
        }
        try runCausal(ctx, ab, k_ring, v_ring, att_partials, tc.rows, tc.ctx_pos, stripes, ref_off, gqa8_off, mma_off);
        for (0..q_dim) |c| {
            try testing.expect(@abs(row0_ref[c] - af[gqa8_off + c]) < 1e-5);
            try testing.expect(@abs(row0_mma[c] - af[mma_off + c]) < 1e-5);
        }
    }
}

test "target mk_mlx_q4_g64_{s1_m8n16,verify_r1,multi_s1,glu} match FP64 CPU and mk_linear_q4_r1_t1" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const ctx = try gpu.open();
    defer ctx.deinit();
    var prng = rng(7331);
    const r = prng.random();

    const rows: usize = 7;
    const row0: usize = 1;
    const tot_rows: usize = row0 + rows + 1;
    const K: usize = 192;
    const xs: usize = K + 4;
    const m0: usize = 77;
    const m1: usize = 35;
    const m2: usize = 49;
    const glu_m: usize = 45;
    const ys: usize = 96;

    const q0 = try quantize(ctx, a, &prng, m0, K, 64);
    const q1 = try quantize(ctx, a, &prng, m1, K, 64);
    const q2 = try quantize(ctx, a, &prng, m2, K, 64);
    const qg = try quantize(ctx, a, &prng, glu_m, K, 64);
    const qu = try quantize(ctx, a, &prng, glu_m, K, 64);
    defer for ([_]Quant{ q0, q1, q2, qg, qu }) |q| {
        q.w.deinit();
        q.s.deinit();
        q.b.deinit();
    };

    // Pack all weights/scales/biases into one buffer (also exercises non-zero byte offsets).
    const pack_words = blk: {
        var bytes: usize = 0;
        for ([_]Quant{ q0, q1, q2, qg, qu }) |q| {
            bytes += std.mem.sliceAsBytes(q.w.floats()).len + std.mem.sliceAsBytes(q.s.floats()).len + std.mem.sliceAsBytes(q.b.floats()).len + 64;
        }
        break :blk (bytes + 3) / 4;
    };
    const packed_buf = try ctx.alloc(pack_words);
    defer packed_buf.deinit();
    const packed_bytes = std.mem.sliceAsBytes(packed_buf.floats());
    var cur: usize = 0;
    const PackSlice = struct { w: u64, s: u64, b: u64 };
    var ps: [5]PackSlice = undefined;
    for ([_]Quant{ q0, q1, q2, qg, qu }, 0..) |q, qi| {
        const wb = std.mem.sliceAsBytes(q.w.floats());
        const sb = std.mem.sliceAsBytes(q.s.floats());
        const bb = std.mem.sliceAsBytes(q.b.floats());
        const woff = cur;
        @memcpy(packed_bytes[woff..][0..wb.len], wb);
        cur += wb.len;
        const soff = (cur + 1) & ~@as(usize, 1);
        @memcpy(packed_bytes[soff..][0..sb.len], sb);
        cur = soff + sb.len;
        const boff = (cur + 1) & ~@as(usize, 1);
        @memcpy(packed_bytes[boff..][0..bb.len], bb);
        cur = (boff + bb.len + 15) & ~@as(usize, 15);
        ps[qi] = .{ .w = woff, .s = soff, .b = boff };
    }

    const src_off: usize = 4;
    const out32_off: usize = src_off + tot_rows * xs;
    const out16_off: usize = out32_off + tot_rows * ys;
    const out_m0: usize = out16_off + tot_rows * ys;
    const out_m1: usize = out_m0 + tot_rows * ys;
    const out_m2: usize = out_m1 + tot_rows * ys;
    const out_glu: usize = out_m2 + tot_rows * ys;
    const ab = try ctx.alloc(out_glu + tot_rows * ys);
    defer ab.deinit();
    const f = ab.floats();
    @memset(f, 0);
    for (0..tot_rows) |row| {
        for (0..K) |k| f[src_off + row * xs + k] = r.floatNorm(f32) * 0.4;
    }

    var p32: gpu.Params = .{
        .rows = rows,
        .row0 = row0,
        .x = src_off,
        .xs = xs,
        .y = out32_off,
        .ys = ys,
        .n = K,
        .m = m0,
        .bits = 4,
        .group = 64,
        .sdtype = 2,
        .bdtype = 2,
    };
    try gpu.dispatch(ctx, "mk_mlx_q4_g64_s1_m8n16", &.{ q0.w, q0.s, q0.b, ab }, &p32, ((m0 + 15) / 16) * 32, 32);
    var p16 = p32;
    p16.y = out16_off;
    try gpu.dispatch(ctx, "mk_mlx_q4_g64_verify_r1", &.{ q0.w, q0.s, q0.b, ab }, &p16, m0 * 32, 128);

    var mx: gpu.ParamsX = .{ .p = p32, .count = 3 };
    mx.mat[0] = .{ .w = ps[0].w, .s = ps[0].s, .b = ps[0].b, .m = m0, .y = out_m0, .ys = ys, .sdtype = 2, .bdtype = 2 };
    mx.mat[1] = .{ .w = ps[1].w, .s = ps[1].s, .b = ps[1].b, .m = m1, .y = out_m1, .ys = ys, .sdtype = 2, .bdtype = 2 };
    mx.mat[2] = .{ .w = ps[2].w, .s = ps[2].s, .b = ps[2].b, .m = m2, .y = out_m2, .ys = ys, .sdtype = 2, .bdtype = 2 };
    const multi_tiles = ((m0 + 15) / 16) + ((m1 + 15) / 16) + ((m2 + 15) / 16);
    try gpu.dispatch(ctx, "mk_mlx_q4_g64_multi_s1_m8n16", &.{ packed_buf, ab }, &mx, multi_tiles * 32, 32);

    var gx: gpu.ParamsX = .{ .p = p32, .count = 2 };
    gx.p.y = out_glu;
    gx.p.m = glu_m;
    gx.mat[0] = .{ .w = ps[3].w, .s = ps[3].s, .b = ps[3].b, .m = glu_m, .y = out_glu, .ys = ys, .sdtype = 2, .bdtype = 2 };
    gx.mat[1] = .{ .w = ps[4].w, .s = ps[4].s, .b = ps[4].b, .m = glu_m, .y = out_glu, .ys = ys, .sdtype = 2, .bdtype = 2 };
    try gpu.dispatch(ctx, "mk_mlx_q4_g64_glu_verify_r1", &.{ packed_buf, ab }, &gx, glu_m * 32, 128);
    try ctx.finish();

    for (0..rows) |dr| {
        const xr = f[src_off + (row0 + dr) * xs ..][0..K];
        for (0..m0) |c| {
            var acc: f64 = 0;
            for (0..K) |k| acc += @as(f64, xr[k]) * @as(f64, q0.dense[c * K + k]);
            const exp_v: f32 = @floatCast(acc);
            try testing.expect(@abs(f[out32_off + (row0 + dr) * ys + c] - exp_v) < 2e-3);
            try testing.expect(@abs(f[out16_off + (row0 + dr) * ys + c] - exp_v) < 2e-3);
            try testing.expect(@abs(f[out_m0 + (row0 + dr) * ys + c] - exp_v) < 2e-3);
        }
        for (0..m1) |c| {
            var acc: f64 = 0;
            for (0..K) |k| acc += @as(f64, xr[k]) * @as(f64, q1.dense[c * K + k]);
            try testing.expect(@abs(f[out_m1 + (row0 + dr) * ys + c] - @as(f32, @floatCast(acc))) < 2e-3);
        }
        for (0..m2) |c| {
            var acc: f64 = 0;
            for (0..K) |k| acc += @as(f64, xr[k]) * @as(f64, q2.dense[c * K + k]);
            try testing.expect(@abs(f[out_m2 + (row0 + dr) * ys + c] - @as(f32, @floatCast(acc))) < 2e-3);
        }
        for (0..glu_m) |c| {
            var ag: f64 = 0;
            var au: f64 = 0;
            for (0..K) |k| {
                ag += @as(f64, xr[k]) * @as(f64, qg.dense[c * K + k]);
                au += @as(f64, xr[k]) * @as(f64, qu.dense[c * K + k]);
            }
            const gv: f32 = @floatCast(ag);
            const exp_glu = (gv / (1.0 + @exp(-gv))) * @as(f32, @floatCast(au));
            try testing.expect(@abs(f[out_glu + (row0 + dr) * ys + c] - exp_glu) < 2e-3);
        }
    }
}

test "Qwen4 fused router BF16 topk and fast/grouped Q4 g64 MoE match references bit-tight" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const ctx = try gpu.open();
    defer ctx.deinit();
    var prng = rng(9911);
    const rand = prng.random();

    const rows: usize = 6;
    const E: usize = 32;
    const H: usize = 2048;
    const inter: usize = 512;
    const top_k: usize = 8;

    // 1. Test mk_qwen4_router_bf16_topk vs mk_linear_generic + mk_route_topk_softmax
    const rw = try ctx.alloc((E * H + 1) / 2);
    defer rw.deinit();
    const rw_u16 = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(rw.floats()));
    for (rw_u16) |*w| w.* = bf16(rand.floatNorm(f32) * 0.25);

    const x_off: usize = 0;
    const logits_off: usize = rows * H;
    const ref_r_off: usize = logits_off + rows * E;
    const fused_r_off: usize = ref_r_off + rows * (2 * top_k);
    const moe_x_off: usize = fused_r_off + rows * (2 * top_k);
    const gu_ref_off: usize = moe_x_off + rows * H;
    const gu_fast_off: usize = gu_ref_off + rows * top_k * inter;
    const gu_grp_off: usize = gu_fast_off + rows * top_k * inter;
    const dn_ref_off: usize = gu_grp_off + rows * top_k * inter;
    const dn_fast_off: usize = dn_ref_off + rows * H;
    const dn_grp_off: usize = dn_fast_off + rows * H;

    const ab = try ctx.alloc(dn_grp_off + rows * H);
    defer ab.deinit();
    const af = ab.floats();
    const au = ab.structs(u32);
    @memset(af, 0);
    for (0..rows * H) |idx| {
        af[x_off + idx] = rand.floatNorm(f32) * 0.4;
        af[moe_x_off + idx] = rand.floatNorm(f32) * 0.3;
    }

    var lp: gpu.Params = .{ .rows = rows, .x = x_off, .xs = H, .y = logits_off, .ys = E, .n = H, .m = E, .dtype = 2 };
    try gpu.dispatch(ctx, "mk_linear_generic", &.{ rw, rw, rw, ab }, &lp, rows * E * 32, 32);
    var tp: gpu.Params = .{ .rows = rows, .x = logits_off, .xs = E, .y = ref_r_off, .ys = 2 * top_k, .n = E, .m = top_k };
    try gpu.dispatch(ctx, "mk_route_topk_softmax", &.{ab}, &tp, rows * 256, 256);
    var fp: gpu.Params = .{ .rows = rows, .x = x_off, .xs = H, .y = fused_r_off, .ys = 2 * top_k, .n = H, .m = E, .heads = top_k, .dtype = 2 };
    try gpu.dispatch(ctx, "mk_qwen4_router_bf16_topk", &.{ rw, ab }, &fp, rows * 256, 256);

    // 2. Test fast & grouped MoE against mk_mlx_moe_gate_up_q4 + mk_mlx_moe_down_q4
    const qg = try quantize(ctx, a, &prng, E * inter, H, 64);
    const qu = try quantize(ctx, a, &prng, E * inter, H, 64);
    const qd = try quantize(ctx, a, &prng, E * H, inter, 64);
    defer for ([_]Quant{ qg, qu, qd }) |q| {
        q.w.deinit();
        q.s.deinit();
        q.b.deinit();
    };
    const group_buf = try ctx.alloc(512);
    defer group_buf.deinit();
    const down_tmp = try ctx.alloc(rows * top_k * H);
    defer down_tmp.deinit();

    var gu_p: gpu.ParamsX = .{
        .p = .{ .rows = rows, .x = moe_x_off, .xs = H, .y = gu_ref_off, .ys = top_k * inter, .z = fused_r_off, .zs = 2 * top_k, .n = H, .m = inter, .heads = top_k, .dim = E, .bits = 4, .group = 64 },
    };
    gu_p.mat[0] = .{ .m = inter, .sdtype = 2, .bdtype = 2 };
    gu_p.mat[1] = .{ .m = inter, .sdtype = 2, .bdtype = 2 };
    const gu_fast_p: gpu.ParamsX = blk: {
        var v = gu_p;
        v.p.y = gu_fast_off;
        break :blk v;
    };
    const gu_grp_p: gpu.ParamsX = blk: {
        var v = gu_p;
        v.p.y = gu_grp_off;
        break :blk v;
    };

    try gpu.dispatch(ctx, "mk_mlx_moe_gate_up_q4", &.{ qg.w, qg.s, qg.b, qu.w, qu.s, qu.b, ab }, &gu_p, rows * top_k * (inter / 2) * 32, 128);
    try gpu.dispatch(ctx, "mk_mlx_moe_gate_up_q4_g64_fast", &.{ qg.w, qg.s, qg.b, qu.w, qu.s, qu.b, ab }, &gu_fast_p, rows * top_k * (inter / 4) * 32, 128);
    var grp_route_p: gpu.Params = .{ .rows = rows, .x = fused_r_off, .xs = 2 * top_k, .heads = top_k, .dim = E };
    try gpu.dispatch(ctx, "mk_mlx_moe_group_routes", &.{ ab, group_buf }, &grp_route_p, 256, 256);
    try gpu.dispatch(ctx, "mk_mlx_moe_gate_up_q4_grouped", &.{ qg.w, qg.s, qg.b, qu.w, qu.s, qu.b, ab, group_buf }, &gu_grp_p, rows * top_k * (inter / 2) * 32, 128);

    const dn_p: gpu.Params = .{ .rows = rows, .x = gu_ref_off, .xs = top_k * inter, .y = dn_ref_off, .ys = H, .z = fused_r_off, .zs = 2 * top_k, .n = inter, .m = H, .heads = top_k, .dim = E, .bits = 4, .group = 64, .sdtype = 2, .bdtype = 2 };
    var dn_fast_p = dn_p;
    dn_fast_p.y = dn_fast_off;
    var dn_grp_p = dn_p;
    dn_grp_p.y = dn_grp_off;
    try gpu.dispatch(ctx, "mk_mlx_moe_down_q4", &.{ qd.w, qd.s, qd.b, ab }, &dn_p, rows * (H / 2) * 256, 256);
    try gpu.dispatch(ctx, "mk_mlx_moe_down_q4_g64_fast", &.{ qd.w, qd.s, qd.b, ab }, &dn_fast_p, rows * (H / 4) * 256, 256);
    try gpu.dispatch(ctx, "mk_mlx_moe_down_q4_grouped", &.{ qd.w, qd.s, qd.b, ab, group_buf, down_tmp }, &dn_grp_p, rows * top_k * (H / 4) * 32, 128);
    try gpu.dispatch(ctx, "mk_mlx_moe_reduce_slots", &.{ down_tmp, ab }, &dn_grp_p, rows * (H / 4), 256);
    try ctx.finish();

    for (0..rows) |r| {
        for (0..top_k) |k| {
            try testing.expectEqual(au[ref_r_off + r * (2 * top_k) + k], au[fused_r_off + r * (2 * top_k) + k]);
            try testing.expect(@abs(af[ref_r_off + r * (2 * top_k) + top_k + k] - af[fused_r_off + r * (2 * top_k) + top_k + k]) < 1e-4);
        }
        for (0..top_k * inter) |c| {
            const r_v = af[gu_ref_off + r * top_k * inter + c];
            try testing.expect(@abs(af[gu_fast_off + r * top_k * inter + c] - r_v) < 1e-3);
            try testing.expect(@abs(af[gu_grp_off + r * top_k * inter + c] - r_v) < 1e-3);
        }
        for (0..H) |c| {
            const d_v = af[dn_ref_off + r * H + c];
            try testing.expect(@abs(af[dn_fast_off + r * H + c] - d_v) < 1e-3);
            try testing.expect(@abs(af[dn_grp_off + r * H + c] - d_v) < 1e-3);
        }
    }
}

test "Qwen4 mk_rmsnorm_per_group_vec H=2048, GDN prep_conv_silu, norm_gate, and vectorized verify/flush tape match references" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const ctx = try gpu.open();
    defer ctx.deinit();
    var prng = rng(2468);
    const rand = prng.random();

    // 1. mk_rmsnorm_per_group_vec with H=2048 (tg=512) and H=8192 (tg=1024, multi-pass k=0..1), heads=4, rows=4 vs mk_rmsnorm_per_group
    for ([_]u32{ 2048, 8192 }) |n| {
        const rows: u32 = 4;
        const heads: u32 = if (n == 2048) 4 else 2;
        const total = rows * heads * n;
        const ab = try ctx.alloc(total * 3);
        const wb = try ctx.alloc((heads * n + 1) / 2);
        defer {
            ab.deinit();
            wb.deinit();
        }
        const af = ab.floats();
        for (0..total) |i| af[i] = rand.floatNorm(f32);
        const wu = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(wb.floats()));
        for (0..heads * n) |i| wu[i] = bf16(0.5 + 0.5 * rand.float(f32));

        var p_ref: gpu.Params = .{
            .rows = rows, .x = 0, .xs = heads * n, .y = total, .ys = heads * n,
            .n = n, .heads = heads, .dtype = 2, .flags = gpu.flag_has_weight, .eps = 1e-6,
        };
        var p_vec = p_ref;
        p_vec.y = 2 * total;
        const tg = gpu.normThreads(n);
        try testing.expect(n <= 16 * tg);
        try gpu.dispatch(ctx, "mk_rmsnorm_per_group", &.{ wb, ab }, &p_ref, @as(usize, rows) * heads * tg, tg);
        try gpu.dispatch(ctx, "mk_rmsnorm_per_group_vec", &.{ wb, ab }, &p_vec, @as(usize, rows) * heads * tg, tg);
        try ctx.finish();

        for (0..total) |i| {
            try close(af[total + i], af[2 * total + i], 1e-4);
        }
    }

    // 2. mk_gdn_prep_conv_silu vs mk_store + mk_conv + mk_activate(silu)
    {
        const rows: u32 = 5;
        const pos: u32 = 3;
        const n: u32 = 128;
        const taps: u32 = 4;
        const cap: u32 = 16;
        const ring_ref = try ctx.alloc(cap * n);
        const ring_fus = try ctx.alloc(cap * n);
        const cw = try ctx.alloc((taps * n + 1) / 2);
        const ab = try ctx.alloc(rows * n * 3);
        defer {
            ring_ref.deinit();
            ring_fus.deinit();
            cw.deinit();
            ab.deinit();
        }
        for (0..cap * n) |i| {
            const v = rand.floatNorm(f32) * 0.5;
            ring_ref.floats()[i] = v;
            ring_fus.floats()[i] = v;
        }
        const cwu = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(cw.floats()));
        for (0..taps * n) |i| cwu[i] = bf16(rand.floatNorm(f32) * 0.3);
        for (0..rows * n) |i| ab.floats()[i] = rand.floatNorm(f32);

        const off_ref: u32 = rows * n;
        const off_fus: u32 = 2 * rows * n;
        var ps: gpu.Params = .{ .rows = rows, .pos = pos, .x = 0, .xs = n, .n = n, .capacity = cap };
        try gpu.dispatch(ctx, "mk_store", &.{ ab, ring_ref }, &ps, rows * n, 64);
        var pc: gpu.Params = .{ .rows = rows, .pos = pos, .y = off_ref, .ys = n, .n = n, .taps = taps, .capacity = cap, .dtype = 2 };
        try gpu.dispatch(ctx, "mk_conv", &.{ ring_ref, cw, ab }, &pc, rows * n, 64);
        var pa: gpu.Params = .{ .rows = rows, .x = off_ref, .xs = n, .z = off_ref, .zs = n, .n = n, .act_a = 1 };
        try gpu.dispatch(ctx, "mk_activate", &.{ab}, &pa, rows * n, 64);

        var pf: gpu.Params = .{ .rows = rows, .pos = pos, .x = 0, .xs = n, .y = off_fus, .ys = n, .n = n, .taps = taps, .capacity = cap, .dtype = 2 };
        try gpu.dispatch(ctx, "mk_gdn_prep_conv_silu", &.{ ring_fus, cw, ab }, &pf, n, @min(n, 256));
        try ctx.finish();

        for (0..rows * n) |i| try close(ab.floats()[off_ref + i], ab.floats()[off_fus + i], 1e-4);
        try testing.expectEqualSlices(u32, ring_ref.structs(u32), ring_fus.structs(u32));
    }

    // 3. mk_gdn_norm_gate vs mk_rmsnorm(128, shared weight) + mk_binary(mul, silu b)
    {
        const rows: u32 = 4;
        const heads: u32 = 4;
        const width: u32 = heads * 128;
        const total = rows * width;
        const ab = try ctx.alloc(total * 5);
        const nw = try ctx.alloc(128 / 2);
        defer {
            ab.deinit();
            nw.deinit();
        }
        const af = ab.floats();
        for (0..2 * total) |i| af[i] = rand.floatNorm(f32);
        const nwu = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(nw.floats()));
        for (0..128) |i| nwu[i] = bf16(0.5 + 0.5 * rand.float(f32));

        const off_x: u32 = 0;
        const off_z: u32 = total;
        const off_tmp: u32 = 2 * total;
        const off_ref: u32 = 3 * total;
        const off_fus: u32 = 4 * total;

        var pr: gpu.Params = .{
            .rows = rows, .x = off_x, .xs = width, .y = off_tmp, .ys = width,
            .n = 128, .heads = heads, .dtype = 2, .flags = gpu.flag_has_weight, .eps = 1e-6,
        };
        try gpu.dispatch(ctx, "mk_rmsnorm", &.{ nw, ab }, &pr, @as(usize, rows) * heads * gpu.normThreads(128), gpu.normThreads(128));
        var pb: gpu.Params = .{
            .rows = rows, .x = off_tmp, .xs = width, .y = off_z, .ys = width, .z = off_ref, .zs = width,
            .n = width, .every = 1, .kind = 1, .act_a = 0, .act_b = 1,
        };
        try gpu.dispatch(ctx, "mk_binary", &.{ab}, &pb, total, 64);

        var pg: gpu.Params = .{
            .rows = rows, .x = off_x, .xs = width, .z = off_z, .zs = width, .y = off_fus, .ys = width,
            .heads = heads, .dtype = 2, .eps = 1e-6,
        };
        try gpu.dispatch(ctx, "mk_gdn_norm_gate", &.{ nw, ab }, &pg, @as(usize, rows) * heads * 32, @min(@as(usize, rows) * heads * 32, 256));
        try ctx.finish();

        for (0..total) |i| try close(af[off_ref + i], af[off_fus + i], 1e-4);
    }

    // 4. Vectorized dim=128 GDN fast path: mk_gdn_verify_tape + mk_gdn_flush_tape vs mk_gated_delta_net (0-ULP)
    {
        const kh: u32 = 2;
        const vh: u32 = 4;
        const dim: u32 = 128;
        const vdim: u32 = 128;
        const kdim = kh * dim;
        const val_dim = vh * vdim;
        const conv_dim = 2 * kdim + val_dim;
        const tape_stride = (kdim + val_dim + 2 * vh + 3) & ~@as(u32, 3);

        const T_acc1: u32 = 3;
        const T_ver1: u32 = 5;
        const T_ver2: u32 = 4;
        const total_T = T_acc1 + T_ver2;

        const a_log = try ctx.alloc(vh);
        const dt_bias = try ctx.alloc(vh);
        const s_ref = try ctx.alloc(vh * vdim * dim);
        const s_tape = try ctx.alloc(vh * vdim * dim);
        const t0 = try ctx.alloc(8 * tape_stride);
        const t1 = try ctx.alloc(8 * tape_stride);
        defer {
            a_log.deinit();
            dt_bias.deinit();
            s_ref.deinit();
            s_tape.deinit();
            t0.deinit();
            t1.deinit();
        }
        @memset(s_ref.floats(), 0);
        @memset(s_tape.floats(), 0);
        for (a_log.floats()) |*v| v.* = rand.floatNorm(f32) * 0.2;
        for (dt_bias.floats()) |*v| v.* = rand.floatNorm(f32);

        const qkv_all = try a.alloc(f32, total_T * conv_dim);
        const a_all = try a.alloc(f32, total_T * vh);
        const b_all = try a.alloc(f32, total_T * vh);
        for (qkv_all) |*v| v.* = rand.floatNorm(f32);
        for (a_all) |*v| v.* = rand.floatNorm(f32);
        for (b_all) |*v| v.* = rand.floatNorm(f32);

        const abuf = try ctx.alloc(8 * (conv_dim + vh + vh + val_dim));
        defer abuf.deinit();
        const off_qkv: u32 = 0;
        const off_a: u32 = 8 * conv_dim;
        const off_b: u32 = off_a + 8 * vh;
        const off_o: u32 = off_b + 8 * vh;
        const af = abuf.floats();

        for (0..total_T) |t| {
            @memcpy(af[off_qkv + t * conv_dim ..][0..conv_dim], qkv_all[t * conv_dim ..][0..conv_dim]);
            @memcpy(af[off_a + t * vh ..][0..vh], a_all[t * vh ..][0..vh]);
            @memcpy(af[off_b + t * vh ..][0..vh], b_all[t * vh ..][0..vh]);
        }
        var gp_ref: gpu.Params = .{
            .rows = total_T,
            .x = off_qkv, .xs = conv_dim,
            .y = off_a, .ys = vh,
            .z = off_b, .zs = vh,
            .every = off_o, .pad_k = val_dim,
            .kv_heads = kh, .heads = vh, .dim = dim, .m = vdim, .eps = 1e-6,
        };
        try gpu.dispatch(ctx, "mk_gated_delta_net", &.{ a_log, dt_bias, abuf, s_ref }, &gp_ref, @as(usize, vh) * vdim * 32, 128);
        try ctx.finish();
        const ref_out = try a.dupe(f32, af[off_o + T_acc1 * val_dim ..][0 .. T_ver2 * val_dim]);

        for (0..T_ver1) |t| {
            if (t < T_acc1) {
                @memcpy(af[off_qkv + t * conv_dim ..][0..conv_dim], qkv_all[t * conv_dim ..][0..conv_dim]);
                @memcpy(af[off_a + t * vh ..][0..vh], a_all[t * vh ..][0..vh]);
                @memcpy(af[off_b + t * vh ..][0..vh], b_all[t * vh ..][0..vh]);
            } else {
                for (0..conv_dim) |c| af[off_qkv + t * conv_dim + c] = 9.0;
                for (0..vh) |h| af[off_a + t * vh + h] = 3.0;
                for (0..vh) |h| af[off_b + t * vh + h] = 3.0;
            }
        }
        var gp_v1 = gp_ref;
        gp_v1.rows = T_ver1;
        gp_v1.taps = 0;
        gp_v1.capacity = tape_stride;
        try gpu.dispatch(ctx, "mk_gdn_verify_tape", &.{ a_log, dt_bias, abuf, s_tape, t1, t0 }, &gp_v1, @as(usize, vh) * vdim * 32, 128);
        try ctx.finish();

        for (0..T_ver2) |t| {
            const src_t = T_acc1 + t;
            @memcpy(af[off_qkv + t * conv_dim ..][0..conv_dim], qkv_all[src_t * conv_dim ..][0..conv_dim]);
            @memcpy(af[off_a + t * vh ..][0..vh], a_all[src_t * vh ..][0..vh]);
            @memcpy(af[off_b + t * vh ..][0..vh], b_all[src_t * vh ..][0..vh]);
        }
        var gp_v2 = gp_ref;
        gp_v2.rows = T_ver2;
        gp_v2.taps = T_acc1;
        gp_v2.capacity = tape_stride;
        try gpu.dispatch(ctx, "mk_gdn_verify_tape", &.{ a_log, dt_bias, abuf, s_tape, t0, t1 }, &gp_v2, @as(usize, vh) * vdim * 32, 128);

        var fp: gpu.Params = .{ .taps = T_ver2, .capacity = tape_stride, .kv_heads = kh, .heads = vh, .dim = dim, .m = vdim };
        try gpu.dispatch(ctx, "mk_gdn_flush_tape", &.{ s_tape, t1 }, &fp, @as(usize, vh) * vdim * 32, 128);
        try ctx.finish();

        const got_o_u32 = abuf.structs(u32)[off_o..][0 .. T_ver2 * val_dim];
        const ref_o_u32 = std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(ref_out));
        try testing.expectEqualSlices(u32, ref_o_u32, got_o_u32);
        try testing.expectEqualSlices(u32, s_ref.structs(u32), s_tape.structs(u32));
    }

    // 5. Odd byte-offset (+3B) verification for vectorized BF16 mk_linear_generic, mk_rmsnorm_per_group_vec, mk_gdn_norm_gate
    {
        const n: u32 = 128;
        const m: u32 = 32;
        const off_b: u64 = 3; // unaligned odd byte offset
        const wb = try ctx.alloc(m * n / 2 + 16);
        const ab = try ctx.alloc(n + m + n * 4);
        defer {
            wb.deinit();
            ab.deinit();
        }
        const wb_bytes = std.mem.sliceAsBytes(wb.floats());
        for (0..m * n) |i| {
            const bits = bf16(rand.floatNorm(f32) * 0.5);
            wb_bytes[@as(usize, off_b) + i * 2] = @truncate(bits);
            wb_bytes[@as(usize, off_b) + i * 2 + 1] = @truncate(bits >> 8);
        }
        for (0..n) |i| ab.floats()[i] = rand.floatNorm(f32);
        var lp: gpu.Params = .{ .w = off_b, .rows = 1, .x = 0, .xs = n, .y = n, .ys = m, .n = n, .m = m, .dtype = 2 };
        try gpu.dispatch(ctx, "mk_linear_generic", &.{ wb, wb, wb, ab }, &lp, m * 32, 32);

        // Odd-offset mk_gdn_norm_gate vs CPU BF16 reference
        const x_off = n + m;
        const z_off = x_off + n;
        const y_off = z_off + n;
        for (0..2 * n) |i| ab.floats()[x_off + i] = rand.floatNorm(f32);
        var pg: gpu.Params = .{ .w = off_b, .rows = 1, .x = x_off, .xs = n, .z = z_off, .zs = n, .y = y_off, .ys = n, .heads = 1, .dtype = 2, .eps = 1e-6 };
        try gpu.dispatch(ctx, "mk_gdn_norm_gate", &.{ wb, ab }, &pg, 32, 32);
        try ctx.finish();

        for (0..m) |r| {
            var acc: f64 = 0;
            for (0..n) |c| {
                const idx = @as(usize, off_b) + (r * n + c) * 2;
                const bval: u16 = @as(u16, wb_bytes[idx]) | (@as(u16, wb_bytes[idx + 1]) << 8);
                acc += fromBf16(bval) * ab.floats()[c];
            }
            try close(@floatCast(acc), ab.floats()[n + r], 1e-4);
        }
        var s2: f64 = 0;
        for (0..n) |c| s2 += ab.floats()[x_off + c] * ab.floats()[x_off + c];
        const inv = 1.0 / @sqrt(s2 / @as(f64, n) + 1e-6);
        for (0..n) |c| {
            const idx = @as(usize, off_b) + c * 2;
            const wval = fromBf16(@as(u16, wb_bytes[idx]) | (@as(u16, wb_bytes[idx + 1]) << 8));
            const zv = ab.floats()[z_off + c];
            const gate = zv / (1.0 + @exp(-zv));
            try close(@floatCast(ab.floats()[x_off + c] * inv * wval * gate), ab.floats()[y_off + c], 1e-4);
        }
    }
}

test "Qwen4 striped GQA-8 QSA dense/sparse + merge and vectorized score_blocks match reference" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const ctx = try gpu.open();
    defer ctx.deinit();
    var prng = rng(7357);
    const rand = prng.random();

    const rows: u32 = 4;
    const hq: u32 = 16;
    const hkv: u32 = 2;
    const dim: u32 = 256;
    const scale = 1.0 / @sqrt(@as(f32, dim));

    // 1. Dense striped QSA + merge vs mk_qsa_attn_dense
    {
        const ctx_len: u32 = 64;
        const pos: u32 = 60;
        const stripes: u32 = 8;
        const qq = try ctx.alloc(rows * hq * dim);
        const kc = try ctx.alloc(ctx_len * hkv * dim);
        const vc = try ctx.alloc(ctx_len * hkv * dim);
        const partials = try ctx.alloc(rows * hq * stripes * (dim + 2));
        const in_stride: u32 = hq * 2 * dim;
        const out_stride: u32 = hq * dim;
        const ab = try ctx.alloc(rows * (in_stride + 2 * out_stride));
        defer {
            qq.deinit(); kc.deinit(); vc.deinit(); partials.deinit(); ab.deinit();
        }
        for (qq.floats()) |*v| v.* = rand.floatNorm(f32);
        for (kc.floats()) |*v| v.* = rand.floatNorm(f32);
        for (vc.floats()) |*v| v.* = rand.floatNorm(f32);
        for (ab.floats()) |*v| v.* = rand.floatNorm(f32);

        const off_ref: u32 = rows * in_stride;
        const off_str: u32 = off_ref + rows * out_stride;
        var p_ref: gpu.Params = .{
            .rows = rows, .pos = pos, .x = 0, .xs = in_stride, .y = off_ref, .ys = out_stride,
            .heads = hq, .kv_heads = hkv, .dim = dim, .capacity = ctx_len, .scale = scale,
        };
        try gpu.dispatch(ctx, "mk_qsa_attn_dense", &.{ ab, qq, kc, vc }, &p_ref, @as(usize, rows) * hq * 256, 256);

        var p_str: gpu.Params = .{
            .rows = rows, .pos = pos, .x = 0, .xs = in_stride, .y = off_str, .ys = out_stride,
            .heads = hq, .kv_heads = hkv, .dim = dim, .taps = stripes, .capacity = ctx_len, .scale = scale,
        };
        try gpu.dispatch(ctx, "mk_qsa_attn_dense_striped", &.{ qq, kc, vc, partials }, &p_str, @as(usize, rows) * hkv * stripes * 256, 256);
        try gpu.dispatch(ctx, "mk_qsa_attn_merge", &.{ ab, partials }, &p_str, @as(usize, rows) * hq * 32, @min(@as(usize, rows) * hq * 32, 128));
        try ctx.finish();

        for (0..rows) |r| {
            for (0..out_stride) |c| {
                try close(ab.floats()[off_ref + r * out_stride + c], ab.floats()[off_str + r * out_stride + c], 1e-3);
            }
        }
    }

    // 2. Vectorized mk_qsa_score_blocks (idx_dim=64) + sparse striped QSA + merge vs mk_qsa_attn_sparse
    {
        const ctx_len: u32 = 256;
        const cr: u32 = 16;
        const top_b: u32 = 4;
        const n_blk: u32 = ctx_len / cr;
        const pos: u32 = 252;
        const stripes: u32 = 16;
        const idx_h: u32 = 4;
        const idx_d: u32 = 64;

        const iq = try ctx.alloc(rows * idx_h * idx_d);
        const bk = try ctx.alloc(ctx_len * idx_d);
        const scores = try ctx.alloc(rows * n_blk);
        const sel = try ctx.alloc(rows * top_b);
        const qq = try ctx.alloc(rows * hq * dim);
        const kc = try ctx.alloc(ctx_len * hkv * dim);
        const vc = try ctx.alloc(ctx_len * hkv * dim);
        const partials = try ctx.alloc(rows * hq * stripes * (dim + 2));
        const in_stride: u32 = hq * 2 * dim;
        const out_stride: u32 = hq * dim;
        const ab = try ctx.alloc(rows * (in_stride + 2 * out_stride));
        defer {
            iq.deinit(); bk.deinit(); scores.deinit(); sel.deinit();
            qq.deinit(); kc.deinit(); vc.deinit(); partials.deinit(); ab.deinit();
        }
        for (iq.floats()) |*v| v.* = rand.floatNorm(f32);
        for (bk.floats()) |*v| v.* = rand.floatNorm(f32);
        for (qq.floats()) |*v| v.* = rand.floatNorm(f32);
        for (kc.floats()) |*v| v.* = rand.floatNorm(f32);
        for (vc.floats()) |*v| v.* = rand.floatNorm(f32);
        for (ab.floats()) |*v| v.* = rand.floatNorm(f32);

        var sp: gpu.Params = .{
            .rows = rows, .pos = pos, .n = top_b, .m = n_blk,
            .heads = idx_h, .dim = idx_d, .every = cr, .capacity = ctx_len,
        };
        try gpu.dispatch(ctx, "mk_qsa_score_blocks", &.{ iq, bk, scores }, &sp, @as(usize, rows) * n_blk * 32, @min(@as(usize, rows) * n_blk * 32, 128));
        try gpu.dispatch(ctx, "mk_qsa_topk_blocks", &.{ scores, sel }, &sp, @as(usize, rows) * 256, 256);

        const off_ref: u32 = rows * in_stride;
        const off_str: u32 = off_ref + rows * out_stride;
        var p_ref: gpu.Params = .{
            .rows = rows, .pos = pos, .x = 0, .xs = in_stride, .y = off_ref, .ys = out_stride,
            .m = top_b, .heads = hq, .kv_heads = hkv, .dim = dim, .every = cr, .capacity = ctx_len, .scale = scale,
        };
        try gpu.dispatch(ctx, "mk_qsa_attn_sparse", &.{ ab, qq, kc, vc, sel }, &p_ref, @as(usize, rows) * hq * 256, 256);

        var p_str: gpu.Params = .{
            .rows = rows, .pos = pos, .x = 0, .xs = in_stride, .y = off_str, .ys = out_stride,
            .m = top_b, .heads = hq, .kv_heads = hkv, .dim = dim, .taps = stripes, .every = cr, .capacity = ctx_len, .scale = scale,
        };
        try gpu.dispatch(ctx, "mk_qsa_attn_sparse_striped", &.{ qq, kc, vc, partials, sel }, &p_str, @as(usize, rows) * hkv * stripes * 256, 256);
        try gpu.dispatch(ctx, "mk_qsa_attn_merge", &.{ ab, partials }, &p_str, @as(usize, rows) * hq * 32, @min(@as(usize, rows) * hq * 32, 128));
        try ctx.finish();

        // Check vectorized mk_qsa_score_blocks against CPU FP64 for row r=0..rows-1
        const r_scores = try a.alloc(f32, n_blk);
        for (0..rows) |r| {
            const n_complete = (pos + r + 1) / cr;
            for (0..n_complete) |b| {
                var tot: f64 = 0;
                for (0..idx_h) |ih| {
                    var dot: f64 = 0;
                    for (0..idx_d) |d| dot += iq.floats()[(r * idx_h + ih) * idx_d + d] * bk.floats()[(b * cr + cr - 1) * idx_d + d];
                    if (dot > 0) tot += dot;
                }
                r_scores[b] = @floatCast(tot / @sqrt(@as(f64, idx_d)));
                try close(r_scores[b], scores.floats()[r * n_blk + b], 1e-4);
            }
            for (0..out_stride) |c| {
                try close(ab.floats()[off_ref + r * out_stride + c], ab.floats()[off_str + r * out_stride + c], 1e-3);
            }
        }
    }

    // 3. Determinism & ascending tie-breaking in mk_qsa_topk_blocks (n_complete=1024, top_k=512, 100 strict + 600 tied thresh)
    {
        const n_blk: u32 = 1024;
        const top_b: u32 = 512;
        const sc = try ctx.alloc(n_blk);
        const sel_a = try ctx.alloc(top_b);
        const sel_b = try ctx.alloc(top_b);
        defer {
            sc.deinit();
            sel_a.deinit();
            sel_b.deinit();
        }
        const sf = sc.floats();
        for (0..n_blk) |i| {
            sf[i] = if (i % 10 == 3 and i < 1000) 5.0 else if (i % 5 != 0) 2.0 else 0.0;
        }
        var sp: gpu.Params = .{ .rows = 1, .pos = n_blk * 4 - 1, .n = top_b, .m = n_blk, .every = 4 };
        try gpu.dispatch(ctx, "mk_qsa_topk_blocks", &.{ sc, sel_a }, &sp, 256, 256);
        try gpu.dispatch(ctx, "mk_qsa_topk_blocks", &.{ sc, sel_b }, &sp, 256, 256);
        try ctx.finish();

        const sa = sel_a.structs(u32);
        const sb = sel_b.structs(u32);
        try testing.expectEqualSlices(u32, sa, sb);
        for (1..100) |i| try testing.expect(sa[i] > sa[i - 1]);
        for (101..top_b) |i| try testing.expect(sa[i] > sa[i - 1]);
        for (0..100) |i| try testing.expectEqual(@as(f32, 5.0), sf[sa[i]]);
        for (100..top_b) |i| try testing.expectEqual(@as(f32, 2.0), sf[sa[i]]);
    }
}

test "Phase 2 prefill kernels (MoE grouped MMA, QSA MMA/GQA8, parallel conv, GDN prefill, BF16 MMA) match references" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const ctx = try gpu.open();
    defer ctx.deinit();
    var prng = rng(4242);
    const rand = prng.random();

    // 1. Grouped MoE prefill MMA (+ unaligned weight/scale/bias byte offsets) vs mk_mlx_moe_{gate_up,down}_q4
    {
        const rows: u32 = 37;
        const row0: u32 = 3;
        const tot_rows: u32 = row0 + rows + 1;
        const H: u32 = 256;
        const inter: u32 = 128;
        const E: u32 = 128;
        const top_k: u32 = 8;
        const n_pairs = @as(usize, rows) * top_k;
        const max_tiles: usize = @min(n_pairs, n_pairs / 8 + E);

        const qg = try quantize(ctx, a, &prng, @as(usize, E) * inter, H, 64);
        const qu = try quantize(ctx, a, &prng, @as(usize, E) * inter, H, 64);
        const qd = try quantize(ctx, a, &prng, @as(usize, E) * H, inter, 64);
        defer for ([_]Quant{ qg, qu, qd }) |q| {
            q.w.deinit();
            q.s.deinit();
            q.b.deinit();
        };

        // Copy quantized weights/scales/biases to unaligned byte offsets (+3B w, +1B s/b) to test non-4B aligned safetensors offsets.
        const copyShifted = struct {
            fn make(c: anytype, src: anytype, byte_shift: usize) !metal.Buffer {
                const src_b = std.mem.sliceAsBytes(src.floats());
                const dst = try c.alloc((src_b.len + byte_shift + 7) / 4);
                const dst_b = std.mem.sliceAsBytes(dst.floats());
                @memset(dst_b, 0xaa);
                @memcpy(dst_b[byte_shift .. byte_shift + src_b.len], src_b);
                return dst;
            }
        }.make;
        const w_shift: u64 = 3;
        const sb_shift: u64 = 1;
        const gws = try copyShifted(ctx, qg.w, w_shift);
        const gss = try copyShifted(ctx, qg.s, sb_shift);
        const gbs = try copyShifted(ctx, qg.b, sb_shift);
        const uws = try copyShifted(ctx, qu.w, w_shift);
        const uss = try copyShifted(ctx, qu.s, sb_shift);
        const ubs = try copyShifted(ctx, qu.b, sb_shift);
        const dws = try copyShifted(ctx, qd.w, w_shift);
        const dss = try copyShifted(ctx, qd.s, sb_shift);
        const dbs = try copyShifted(ctx, qd.b, sb_shift);
        defer for ([_]metal.Buffer{ gws, gss, gbs, uws, uss, ubs, dws, dss, dbs }) |b| b.deinit();

        const x_off: u32 = 0;
        const r_off: u32 = tot_rows * H;
        const gu_ref_off: u32 = r_off + tot_rows * (2 * top_k);
        const gu_mma_off: u32 = gu_ref_off + tot_rows * (top_k * inter);
        const dn_ref_off: u32 = gu_mma_off + tot_rows * (top_k * inter);
        const dn_mma_off: u32 = dn_ref_off + tot_rows * H;
        const ab = try ctx.alloc(dn_mma_off + tot_rows * H);
        const group_buf = try ctx.alloc(1 + 3 * max_tiles + n_pairs + 16);
        const down_tmp = try ctx.alloc(@as(usize, rows) * top_k * H);
        defer {
            ab.deinit();
            group_buf.deinit();
            down_tmp.deinit();
        }
        const af = ab.floats();
        const au = ab.structs(u32);
        for (0..tot_rows * H) |i| af[x_off + i] = rand.floatNorm(f32) * 0.5;
        for (0..tot_rows) |r| {
            var used: [E]bool = @splat(false);
            for (0..top_k) |k| {
                var e = rand.uintLessThan(u32, E);
                while (used[e]) e = (e + 1) % E;
                used[e] = true;
                au[r_off + r * (2 * top_k) + k] = e;
                af[r_off + r * (2 * top_k) + top_k + k] = 0.05 + 0.2 * rand.float(f32);
            }
        }

        var gp: gpu.Params = .{ .rows = rows, .row0 = row0, .x = r_off, .xs = 2 * top_k, .heads = top_k, .dim = E, .pad_k = @intCast(max_tiles) };
        try gpu.dispatch(ctx, "mk_mlx_moe_group_prefill", &.{ ab, group_buf }, &gp, 256, 256);

        var gu_ref: gpu.ParamsX = .{
            .p = .{ .rows = rows, .row0 = row0, .x = x_off, .xs = H, .y = gu_ref_off, .ys = top_k * inter, .z = r_off, .zs = 2 * top_k, .n = H, .m = inter, .heads = top_k, .dim = E, .bits = 4, .group = 64 },
        };
        gu_ref.mat[0] = .{ .m = inter, .sdtype = 2, .bdtype = 2 };
        gu_ref.mat[1] = .{ .m = inter, .sdtype = 2, .bdtype = 2 };
        try gpu.dispatch(ctx, "mk_mlx_moe_gate_up_q4", &.{ qg.w, qg.s, qg.b, qu.w, qu.s, qu.b, ab }, &gu_ref, @as(usize, rows) * top_k * ((inter + 1) / 2) * 32, 128);

        var gu_mma = gu_ref;
        gu_mma.p.y = gu_mma_off;
        gu_mma.p.pad_k = @intCast(max_tiles);
        gu_mma.mat[0] = .{ .w = w_shift, .s = sb_shift, .b = sb_shift, .m = inter, .sdtype = 2, .bdtype = 2 };
        gu_mma.mat[1] = .{ .w = w_shift, .s = sb_shift, .b = sb_shift, .m = inter, .sdtype = 2, .bdtype = 2 };
        try gpu.dispatch(ctx, "mk_mlx_moe_gate_up_q4_prefill_mma", &.{ gws, gss, gbs, uws, uss, ubs, ab, group_buf }, &gu_mma, max_tiles * ((inter + 15) / 16) * 32, 32);

        const dn_ref: gpu.Params = .{
            .rows = rows, .row0 = row0, .x = gu_ref_off, .xs = top_k * inter, .y = dn_ref_off, .ys = H,
            .z = r_off, .zs = 2 * top_k, .n = inter, .m = H, .heads = top_k, .dim = E, .bits = 4, .group = 64, .sdtype = 2, .bdtype = 2,
        };
        try gpu.dispatch(ctx, "mk_mlx_moe_down_q4", &.{ qd.w, qd.s, qd.b, ab }, &dn_ref, @as(usize, rows) * ((H + 1) / 2) * 256, 256);

        var dn_mma = dn_ref;
        dn_mma.w = w_shift;
        dn_mma.s = sb_shift;
        dn_mma.b = sb_shift;
        dn_mma.x = gu_mma_off;
        dn_mma.y = dn_mma_off;
        dn_mma.pad_k = @intCast(max_tiles);
        try gpu.dispatch(ctx, "mk_mlx_moe_down_q4_prefill_mma", &.{ dws, dss, dbs, ab, group_buf, down_tmp }, &dn_mma, max_tiles * ((H + 15) / 16) * 32, 32);
        try gpu.dispatch(ctx, "mk_mlx_moe_reduce_slots", &.{ down_tmp, ab }, &dn_mma, @as(usize, rows) * (H / 4), 256);
        try ctx.finish();

        for (0..rows) |r| {
            const rr = row0 + r;
            for (0..top_k * inter) |c| try close(af[gu_ref_off + rr * top_k * inter + c], af[gu_mma_off + rr * top_k * inter + c], 2e-3);
            for (0..H) |c| try close(af[dn_ref_off + rr * H + c], af[dn_mma_off + rr * H + c], 3e-3);
        }
    }

    // 2. mk_qsa_score_blocks_mma (with pad_r > 0) vs mk_qsa_score_blocks
    {
        const rows: u32 = 45;
        const pad_r: u32 = 7;
        const cr: u32 = 4;
        const n_blk: u32 = 96;
        const cap: u32 = n_blk * cr;
        const pos: u32 = 300;
        const iq = try ctx.alloc((pad_r + rows) * 4 * 128);
        const bk = try ctx.alloc(cap * 128);
        const sc_ref = try ctx.alloc(rows * n_blk);
        const sc_mma = try ctx.alloc(rows * n_blk);
        defer {
            iq.deinit();
            bk.deinit();
            sc_ref.deinit();
            sc_mma.deinit();
        }
        for (iq.floats()) |*v| v.* = rand.floatNorm(f32) * 0.5;
        for (bk.floats()) |*v| v.* = rand.floatNorm(f32) * 0.5;
        @memset(sc_ref.floats(), -1.0);
        @memset(sc_mma.floats(), -1.0);

        var sp: gpu.Params = .{ .rows = rows, .row0 = 0, .pad_r = pad_r, .pos = pos, .n = 16, .m = n_blk, .heads = 4, .dim = 128, .every = cr, .capacity = cap };
        try gpu.dispatch(ctx, "mk_qsa_score_blocks", &.{ iq, bk, sc_ref }, &sp, @as(usize, rows) * n_blk * 32, 128);
        const tgs = ((@as(usize, rows) + 31) / 32) * ((@as(usize, n_blk) + 31) / 32);
        try gpu.dispatch(ctx, "mk_qsa_score_blocks_mma", &.{ iq, bk, sc_mma }, &sp, tgs * 128, 128);
        try ctx.finish();

        for (0..rows) |r| {
            const nc = (pos + r + 1) / cr;
            for (0..nc) |b| try close(sc_ref.floats()[r * n_blk + b], sc_mma.floats()[r * n_blk + b], 1e-4);
        }
    }

    // 3. mk_qsa_attn_{dense,sparse}_prefill_gqa8 vs mk_qsa_attn_{dense,sparse}
    {
        const rows: u32 = 19;
        const hq: u32 = 16;
        const hkv: u32 = 2;
        const dim: u32 = 256;
        const cap: u32 = 256;
        const cr: u32 = 4;
        const top_b: u32 = 8;
        const scale: f32 = 1.0 / @sqrt(@as(f32, dim));
        const in_stride = hq * 2 * dim;
        const out_stride = hq * dim;

        const qq = try ctx.alloc(rows * hq * dim);
        const kc = try ctx.alloc(cap * hkv * dim);
        const vc = try ctx.alloc(cap * hkv * dim);
        const sel = try ctx.alloc(rows * top_b);
        const ab = try ctx.alloc(rows * (in_stride + 4 * out_stride));
        defer {
            qq.deinit();
            kc.deinit();
            vc.deinit();
            sel.deinit();
            ab.deinit();
        }
        for (qq.floats()) |*v| v.* = rand.floatNorm(f32) * 0.4;
        for (kc.floats()) |*v| v.* = rand.floatNorm(f32) * 0.4;
        for (vc.floats()) |*v| v.* = rand.floatNorm(f32) * 0.4;
        for (ab.floats()) |*v| v.* = rand.floatNorm(f32) * 0.4;
        const sel_u = sel.structs(u32);
        for (0..rows) |r| {
            const nc: u32 = @intCast((220 + r + 1) / cr);
            for (0..top_b) |k| sel_u[r * top_b + k] = @intCast((k * 5 + r) % nc);
        }

        const off_dref = rows * in_stride;
        const off_dpre = off_dref + rows * out_stride;
        const off_sref = off_dpre + rows * out_stride;
        const off_spre = off_sref + rows * out_stride;
        var pd: gpu.Params = .{ .rows = rows, .pos = 7, .x = 0, .xs = in_stride, .y = off_dref, .ys = out_stride, .heads = hq, .kv_heads = hkv, .dim = dim, .capacity = cap, .scale = scale };
        try gpu.dispatch(ctx, "mk_qsa_attn_dense", &.{ ab, qq, kc, vc }, &pd, @as(usize, rows) * hq * 256, 256);
        pd.y = off_dpre;
        try gpu.dispatch(ctx, "mk_qsa_attn_dense_prefill_gqa8", &.{ ab, qq, kc, vc }, &pd, @as(usize, rows) * hkv * 256, 256);

        var ps: gpu.Params = .{ .rows = rows, .pos = 220, .x = 0, .xs = in_stride, .y = off_sref, .ys = out_stride, .m = top_b, .heads = hq, .kv_heads = hkv, .dim = dim, .every = cr, .capacity = cap, .scale = scale };
        try gpu.dispatch(ctx, "mk_qsa_attn_sparse", &.{ ab, qq, kc, vc, sel }, &ps, @as(usize, rows) * hq * 256, 256);
        ps.y = off_spre;
        try gpu.dispatch(ctx, "mk_qsa_attn_sparse_prefill_gqa8", &.{ ab, qq, kc, vc, sel }, &ps, @as(usize, rows) * hkv * 256, 256);
        try ctx.finish();

        for (0..@as(usize, rows) * out_stride) |i| {
            try close(ab.floats()[off_dref + i], ab.floats()[off_dpre + i], 1e-3);
            try close(ab.floats()[off_sref + i], ab.floats()[off_spre + i], 1e-3);
        }
    }

    // 4. mk_gdn_conv_silu_parallel + mk_gdn_ring_update_tail (cap=4 < rows=45) vs mk_gdn_prep_conv_silu
    {
        const rows: u32 = 45;
        const pos: u32 = 5;
        const n: u32 = 128;
        const taps: u32 = 4;
        const cap: u32 = 4;
        const ring_ref = try ctx.alloc(cap * n);
        const ring_par = try ctx.alloc(cap * n);
        const cw = try ctx.alloc((taps * n + 1) / 2);
        const ab = try ctx.alloc(rows * n * 3);
        defer {
            ring_ref.deinit();
            ring_par.deinit();
            cw.deinit();
            ab.deinit();
        }
        for (0..cap * n) |i| {
            const v = rand.floatNorm(f32) * 0.5;
            ring_ref.floats()[i] = v;
            ring_par.floats()[i] = v;
        }
        const cwu = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(cw.floats()));
        for (0..taps * n) |i| cwu[i] = bf16(rand.floatNorm(f32) * 0.3);
        for (0..rows * n) |i| ab.floats()[i] = rand.floatNorm(f32);

        const off_ref = rows * n;
        const off_par = 2 * rows * n;
        var p1: gpu.Params = .{ .rows = rows, .pos = pos, .x = 0, .xs = n, .y = off_ref, .ys = n, .n = n, .taps = taps, .capacity = cap, .dtype = 2 };
        try gpu.dispatch(ctx, "mk_gdn_prep_conv_silu", &.{ ring_ref, cw, ab }, &p1, n, @min(n, 256));

        var p2 = p1;
        p2.y = off_par;
        const c_threads = @as(usize, (rows + 7) / 8) * n;
        try gpu.dispatch(ctx, "mk_gdn_conv_silu_parallel", &.{ ring_par, cw, ab }, &p2, c_threads, @min(c_threads, 256));
        const tail = @min(rows, cap);
        var tp = p2;
        tp.rows = tail;
        tp.row0 = rows - tail;
        try gpu.dispatch(ctx, "mk_gdn_ring_update_tail", &.{ ring_par, ab }, &tp, @as(usize, tail) * n, @min(@as(usize, tail) * n, 256));
        try ctx.finish();

        for (0..@as(usize, rows) * n) |i| try close(ab.floats()[off_ref + i], ab.floats()[off_par + i], 1e-4);
        try testing.expectEqualSlices(u32, ring_ref.structs(u32), ring_par.structs(u32));
    }

    // 5. mk_gated_delta_net_prefill vs mk_gated_delta_net
    {
        const rows: u32 = 37;
        const kh: u32 = 2;
        const vh: u32 = 4;
        const dim: u32 = 128;
        const qkv_w = (2 * kh + vh) * dim;
        const row_w = qkv_w + 2 * vh + 2 * vh * dim;
        const out_ref = qkv_w + 2 * vh;
        const out_pre = out_ref + vh * dim;

        const a_log = try ctx.alloc(vh);
        const dt_bias = try ctx.alloc(vh);
        const ab = try ctx.alloc(rows * row_w);
        const st_ref = try ctx.alloc(vh * dim * dim);
        const st_pre = try ctx.alloc(vh * dim * dim);
        defer {
            a_log.deinit();
            dt_bias.deinit();
            ab.deinit();
            st_ref.deinit();
            st_pre.deinit();
        }
        for (0..vh) |i| {
            a_log.floats()[i] = rand.floatNorm(f32) * 0.2;
            dt_bias.floats()[i] = rand.floatNorm(f32) * 0.2;
        }
        for (0..st_ref.floats().len) |i| {
            const v = rand.floatNorm(f32) * 0.1;
            st_ref.floats()[i] = v;
            st_pre.floats()[i] = v;
        }
        for (0..rows) |r| {
            for (0..qkv_w + 2 * vh) |c| ab.floats()[r * row_w + c] = rand.floatNorm(f32) * 0.4;
        }

        var gp: gpu.Params = .{
            .rows = rows, .x = 0, .xs = row_w, .y = qkv_w, .ys = row_w, .z = qkv_w + vh, .zs = row_w,
            .every = out_ref, .pad_k = row_w, .kv_heads = kh, .heads = vh, .dim = dim, .m = dim, .eps = 1e-6, .dtype = 0, .sdtype = 0,
        };
        const total_t = @as(usize, vh) * dim * 32;
        try gpu.dispatch(ctx, "mk_gated_delta_net", &.{ a_log, dt_bias, ab, st_ref }, &gp, total_t, 128);
        var gp_pre = gp;
        gp_pre.every = out_pre;
        try gpu.dispatch(ctx, "mk_gated_delta_net_prefill", &.{ a_log, dt_bias, ab, st_pre }, &gp_pre, @as(usize, vh) * (dim / 8) * 256, 256);
        try ctx.finish();

        for (0..rows) |r| {
            for (0..vh * dim) |c| try close(ab.floats()[r * row_w + out_ref + c], ab.floats()[r * row_w + out_pre + c], 1e-4);
        }
        for (0..st_ref.floats().len) |i| try close(st_ref.floats()[i], st_pre.floats()[i], 1e-4);
    }

    // 6. mk_bf16_prefill_mma_m16n32 (+ 2B unaligned weight offset, m=80 non-32-aligned) vs mk_linear_generic
    {
        const rows: u32 = 37;
        const m: u32 = 80;
        const n: u32 = 128;
        const off_b: u64 = 2;
        const wb = try ctx.alloc(m * n / 2 + 8);
        const ab = try ctx.alloc(rows * (n + 2 * m));
        defer {
            wb.deinit();
            ab.deinit();
        }
        const wb_bytes = std.mem.sliceAsBytes(wb.floats());
        for (0..@as(usize, m) * n) |i| {
            const bits = bf16(rand.floatNorm(f32) * 0.4);
            wb_bytes[@as(usize, off_b) + i * 2] = @truncate(bits);
            wb_bytes[@as(usize, off_b) + i * 2 + 1] = @truncate(bits >> 8);
        }
        for (0..@as(usize, rows) * n) |i| ab.floats()[i] = rand.floatNorm(f32) * 0.5;
        const y_ref = rows * n;
        const y_mma = y_ref + rows * m;
        var p_ref: gpu.Params = .{ .w = off_b, .rows = rows, .x = 0, .xs = n, .y = y_ref, .ys = m, .n = n, .m = m, .dtype = 2 };
        try gpu.dispatch(ctx, "mk_linear_generic", &.{ wb, wb, wb, ab }, &p_ref, @as(usize, m) * rows * 32, 128);
        var p_mma = p_ref;
        p_mma.y = y_mma;
        const tgs = ((@as(usize, rows) + 15) / 16) * ((@as(usize, m) + 31) / 32);
        try gpu.dispatch(ctx, "mk_bf16_prefill_mma_m16n32", &.{ wb, ab }, &p_mma, tgs * 128, 128);
        try ctx.finish();

        for (0..@as(usize, rows) * m) |i| try close(ab.floats()[y_ref + i], ab.floats()[y_mma + i], 1e-3);
    }
}

test "Phase 3 decode and verify kernels (fast R1 Q4, streaming R2 MoE, splitk MMA, shared gate+add) match references" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const ctx = try gpu.open();
    defer ctx.deinit();
    var prng = rng(9911);
    const rand = prng.random();

    // 1. mk_linear_q4_fast_r1_k2048, mk_multi_q4_fast_r1_2048, mk_glu_q4_fast_r1_2048 (including unaligned offsets)
    {
        const n: u32 = 2048;
        const m0: u32 = 96;
        const m1: u32 = 64;
        const qg = try quantize(ctx, a, &prng, m0, n, 64);
        const qu = try quantize(ctx, a, &prng, m0, n, 64);
        const q2 = try quantize(ctx, a, &prng, m1, n, 64);
        defer for ([_]Quant{ qg, qu, q2 }) |q| {
            q.w.deinit();
            q.s.deinit();
            q.b.deinit();
        };

        // Pack into one shared unaligned buffer starting at +3B / +1B offsets
        const q0w = std.mem.sliceAsBytes(qg.w.floats());
        const q0s = std.mem.sliceAsBytes(qg.s.floats());
        const q0b = std.mem.sliceAsBytes(qg.b.floats());
        const q1w = std.mem.sliceAsBytes(qu.w.floats());
        const q1s = std.mem.sliceAsBytes(qu.s.floats());
        const q1b = std.mem.sliceAsBytes(qu.b.floats());
        const q2w = std.mem.sliceAsBytes(q2.w.floats());
        const q2s = std.mem.sliceAsBytes(q2.s.floats());
        const q2b = std.mem.sliceAsBytes(q2.b.floats());
        const total_b = q0w.len + q0s.len + q0b.len + q1w.len + q1s.len + q1b.len + q2w.len + q2s.len + q2b.len + 128;
        const pack = try ctx.alloc((total_b + 3) / 4);
        defer pack.deinit();
        const pb = std.mem.sliceAsBytes(pack.floats());
        @memset(pb, 0);
        var cur: usize = 3; // force unaligned!
        const append = struct {
            fn put(dst: []u8, pos: *usize, src: []const u8, bump: usize) u64 {
                const start = pos.*;
                @memcpy(dst[start .. start + src.len], src);
                pos.* += src.len + bump;
                return start;
            }
        }.put;
        const g_w = append(pb, &cur, q0w, 1);
        const g_s = append(pb, &cur, q0s, 3);
        const g_b = append(pb, &cur, q0b, 1);
        const u_w = append(pb, &cur, q1w, 3);
        const u_s = append(pb, &cur, q1s, 1);
        const u_b = append(pb, &cur, q1b, 3);
        const m_w = append(pb, &cur, q2w, 1);
        const m_s = append(pb, &cur, q2s, 3);
        const m_b = append(pb, &cur, q2b, 1);

        const ab = try ctx.alloc(n + 6 * m0 + 2 * m1);
        defer ab.deinit();
        for (0..n) |i| ab.floats()[i] = rand.floatNorm(f32) * 0.35;

        const y_lin_ref = n;
        const y_lin_fast = y_lin_ref + m0;
        const y_mul0_ref = y_lin_fast + m0;
        const y_mul1_ref = y_mul0_ref + m0;
        const y_mul0_fast = y_mul1_ref + m1;
        const y_mul1_fast = y_mul0_fast + m0;
        const y_glu_ref = y_mul1_fast + m1;
        const y_glu_fast = y_glu_ref + m0;

        var lp: gpu.Params = .{ .rows = 1, .x = 0, .xs = n, .y = y_lin_ref, .ys = m0, .n = n, .m = m0, .bits = 4, .group = 64, .sdtype = 2, .bdtype = 2 };
        try gpu.dispatch(ctx, "mk_linear_q4_r1_t1", &.{ qg.w, qg.s, qg.b, ab }, &lp, m0 * 32, 128);
        var lpf = lp;
        lpf.w = g_w;
        lpf.s = g_s;
        lpf.b = g_b;
        lpf.y = y_lin_fast;
        try gpu.dispatch(ctx, "mk_linear_q4_fast_r1_k2048", &.{ pack, pack, pack, ab }, &lpf, m0 * 32, 128);

        var mp: gpu.ParamsX = .{ .p = .{ .rows = 1, .x = 0, .xs = n, .n = n, .group = 64 }, .count = 2 };
        mp.mat[0] = .{ .w = g_w, .s = g_s, .b = g_b, .m = m0, .y = y_mul0_ref, .ys = m0, .sdtype = 2, .bdtype = 2 };
        mp.mat[1] = .{ .w = m_w, .s = m_s, .b = m_b, .m = m1, .y = y_mul1_ref, .ys = m1, .sdtype = 2, .bdtype = 2 };
        try gpu.dispatch(ctx, "mk_multi_q4_r1_t1", &.{ pack, ab }, &mp, (m0 + m1) * 32, 128);
        var mpf = mp;
        mpf.mat[0].y = y_mul0_fast;
        mpf.mat[1].y = y_mul1_fast;
        try gpu.dispatch(ctx, "mk_multi_q4_fast_r1_2048", &.{ pack, ab }, &mpf, (m0 + m1) * 32, 128);

        var gp: gpu.ParamsX = .{ .p = .{ .rows = 1, .x = 0, .xs = n, .y = y_glu_ref, .ys = m0, .n = n, .group = 64 }, .count = 2, .act_a = 1, .act_b = 0, .kind = 1 };
        gp.mat[0] = .{ .w = g_w, .s = g_s, .b = g_b, .m = m0, .sdtype = 2, .bdtype = 2 };
        gp.mat[1] = .{ .w = u_w, .s = u_s, .b = u_b, .m = m0, .sdtype = 2, .bdtype = 2 };
        try gpu.dispatch(ctx, "mk_glu_q4_r1_t1", &.{ pack, ab }, &gp, m0 * 32, 128);
        var gpf = gp;
        gpf.p.y = y_glu_fast;
        try gpu.dispatch(ctx, "mk_glu_q4_fast_r1_2048", &.{ pack, ab }, &gpf, m0 * 32, 128);
        try ctx.finish();

        for (0..m0) |c| {
            try close(ab.floats()[y_lin_ref + c], ab.floats()[y_lin_fast + c], 1e-4);
            try close(ab.floats()[y_mul0_ref + c], ab.floats()[y_mul0_fast + c], 1e-4);
            try close(ab.floats()[y_glu_ref + c], ab.floats()[y_glu_fast + c], 1e-4);
        }
        for (0..m1) |c| try close(ab.floats()[y_mul1_ref + c], ab.floats()[y_mul1_fast + c], 1e-4);
    }

    // 2. mk_mlx_moe_gate_up_q4_fast_r2 (n=2048, odd m=67, unaligned +3B/+1B) vs mk_mlx_moe_gate_up_q4
    {
        const H: u32 = 2048;
        const inter: u32 = 67;
        const E: u32 = 8;
        const top_k: u32 = 4;
        const qg = try quantize(ctx, a, &prng, E * inter, H, 64);
        const qu = try quantize(ctx, a, &prng, E * inter, H, 64);
        defer for ([_]Quant{ qg, qu }) |q| {
            q.w.deinit();
            q.s.deinit();
            q.b.deinit();
        };
        const ab = try ctx.alloc(H + 2 * top_k + 2 * top_k * inter);
        defer ab.deinit();
        const af = ab.floats();
        const au = ab.structs(u32);
        for (0..H) |i| af[i] = rand.floatNorm(f32) * 0.35;
        const r_off = H;
        for (0..top_k) |k| {
            au[r_off + k] = @intCast((k * 2 + 1) % E);
            af[r_off + top_k + k] = 0.25;
        }
        const y_ref = r_off + 2 * top_k;
        const y_fast = y_ref + top_k * inter;
        var xp: gpu.ParamsX = .{
            .p = .{ .rows = 1, .x = 0, .xs = H, .y = y_ref, .ys = top_k * inter, .z = r_off, .zs = 2 * top_k, .n = H, .m = inter, .heads = top_k, .dim = E, .bits = 4, .group = 64 },
        };
        xp.mat[0] = .{ .m = inter, .sdtype = 2, .bdtype = 2 };
        xp.mat[1] = .{ .m = inter, .sdtype = 2, .bdtype = 2 };
        const r_tiles = (inter + 1) / 2;
        try gpu.dispatch(ctx, "mk_mlx_moe_gate_up_q4", &.{ qg.w, qg.s, qg.b, qu.w, qu.s, qu.b, ab }, &xp, top_k * r_tiles * 32, 128);
        var xpf = xp;
        xpf.p.y = y_fast;
        try gpu.dispatch(ctx, "mk_mlx_moe_gate_up_q4_fast_r2", &.{ qg.w, qg.s, qg.b, qu.w, qu.s, qu.b, ab }, &xpf, top_k * r_tiles * 32, 128);
        try ctx.finish();

        for (0..top_k * inter) |c| try close(af[y_ref + c], af[y_fast + c], 1e-4);
    }

    // 3. mk_mlx_q4_g64_s1_m8n16_splitk + mk_q4_splitk_reduce (m=260, n=2048, rows=7) vs mk_mlx_q4_g64_verify_r1
    {
        const rows: u32 = 7;
        const n: u32 = 2048;
        const m: u32 = 260;
        const splits: u32 = 8;
        const q = try quantize(ctx, a, &prng, m, n, 64);
        defer {
            q.w.deinit();
            q.s.deinit();
            q.b.deinit();
        }
        const ab = try ctx.alloc(rows * (n + 2 * m));
        const sbuf = try ctx.alloc(splits * rows * m);
        defer {
            ab.deinit();
            sbuf.deinit();
        }
        for (0..rows * n) |i| ab.floats()[i] = rand.floatNorm(f32) * 0.35;
        const y_ref = rows * n;
        const y_sk = y_ref + rows * m;
        var p_ref: gpu.Params = .{ .rows = rows, .x = 0, .xs = n, .y = y_ref, .ys = m, .n = n, .m = m, .bits = 4, .group = 64, .sdtype = 2, .bdtype = 2 };
        try gpu.dispatch(ctx, "mk_mlx_q4_g64_verify_r1", &.{ q.w, q.s, q.b, ab }, &p_ref, @as(usize, m) * 32, 128);

        var p_sk = p_ref;
        p_sk.y = y_sk;
        p_sk.taps = splits;
        const n_tiles = (m + 15) / 16;
        try gpu.dispatch(ctx, "mk_mlx_q4_g64_s1_m8n16_splitk", &.{ q.w, q.s, q.b, ab, sbuf }, &p_sk, @as(usize, splits) * n_tiles * 32, 32);
        try gpu.dispatch(ctx, "mk_q4_splitk_reduce", &.{ sbuf, ab }, &p_sk, @as(usize, rows) * m, 256);
        try ctx.finish();

        for (0..@as(usize, rows) * m) |i| try close(ab.floats()[y_ref + i], ab.floats()[y_sk + i], 2e-3);
    }

    // 4. mk_qwen4_shared_gate_add vs mk_binary mul+add
    {
        const rows: u32 = 5;
        const w: u32 = 128;
        const other_off: u32 = 0;
        const sh_off: u32 = rows * w;
        const sc_off: u32 = sh_off + rows * w;
        const tmp_off: u32 = sc_off + ((rows + 3) / 4) * 4;
        const out_ref: u32 = tmp_off + rows * w;
        const out_fus: u32 = out_ref + rows * w;
        const ab = try ctx.alloc(out_fus + rows * w);
        defer ab.deinit();
        for (0..out_ref) |i| ab.floats()[i] = rand.floatNorm(f32);

        var bm: gpu.Params = .{ .rows = rows, .x = sh_off, .xs = w, .y = sc_off, .ys = 1, .z = tmp_off, .zs = w, .n = w, .every = w, .kind = 1, .act_a = 0, .act_b = 2 };
        try gpu.dispatch(ctx, "mk_binary", &.{ab}, &bm, @as(usize, rows) * w, 256);
        var ba: gpu.Params = .{ .rows = rows, .x = other_off, .xs = w, .y = tmp_off, .ys = w, .z = out_ref, .zs = w, .n = w, .every = 1, .kind = 0, .act_a = 0, .act_b = 0 };
        try gpu.dispatch(ctx, "mk_binary", &.{ab}, &ba, @as(usize, rows) * w, 256);

        var bf: gpu.Params = .{ .rows = rows, .x = other_off, .xs = w, .y = sh_off, .ys = w, .z = sc_off, .zs = 1, .every = out_fus, .pad_k = w, .n = w / 4 };
        try gpu.dispatch(ctx, "mk_qwen4_shared_gate_add", &.{ab}, &bf, @as(usize, rows) * (w / 4), @min(@as(usize, rows) * (w / 4), 256));
        try ctx.finish();

        for (0..@as(usize, rows) * w) |i| try close(ab.floats()[out_ref + i], ab.floats()[out_fus + i], 1e-5);
    }
}

test "Qwen4 prefill MMA, QSA, GDN, and Wave C decode/verify kernels match references" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const ctx = try gpu.open();
    defer ctx.deinit();
    var prng = rng(20261204);
    const rand = prng.random();

    // 1. mk_qsa_attn_dense_prefill_mma across odd/large shapes vs mk_qsa_attn_dense
    for ([_][3]u32{ .{ 19, 17, 64 }, .{ 65, 0, 128 } }) |cfg| {
        const rows = cfg[0];
        const pos = cfg[1];
        const cap = cfg[2];
        const hq: u32 = 16;
        const hkv: u32 = 2;
        const dim: u32 = 256;
        const scale: f32 = 1.0 / @sqrt(@as(f32, dim));
        const in_stride: u32 = hq * 2 * dim;
        const out_stride: u32 = hq * dim;

        const qq = try ctx.alloc(rows * hq * dim);
        const kc = try ctx.alloc(cap * hkv * dim);
        const vc = try ctx.alloc(cap * hkv * dim);
        const ab = try ctx.alloc(rows * (in_stride + 2 * out_stride));
        defer {
            qq.deinit();
            kc.deinit();
            vc.deinit();
            ab.deinit();
        }
        for (qq.floats()) |*v| v.* = rand.floatNorm(f32) * 0.4;
        for (kc.floats()) |*v| v.* = rand.floatNorm(f32) * 0.4;
        for (vc.floats()) |*v| v.* = rand.floatNorm(f32) * 0.4;
        for (ab.floats()) |*v| v.* = rand.floatNorm(f32) * 0.4;

        const off_ref: u32 = rows * in_stride;
        const off_mma: u32 = off_ref + rows * out_stride;
        var p: gpu.Params = .{
            .rows = rows,
            .pos = pos,
            .x = 0,
            .xs = in_stride,
            .y = off_ref,
            .ys = out_stride,
            .heads = hq,
            .kv_heads = hkv,
            .dim = dim,
            .capacity = cap,
            .scale = scale,
        };
        try gpu.dispatch(ctx, "mk_qsa_attn_dense", &.{ ab, qq, kc, vc }, &p, @as(usize, rows) * hq * 256, 256);
        p.y = off_mma;
        const fast_tgs = ((@as(usize, rows) + 1) / 2) * hkv;
        try gpu.dispatch(ctx, "mk_qsa_attn_dense_prefill_mma", &.{ ab, qq, kc, vc }, &p, fast_tgs * 256, 256);
        try ctx.finish();

        for (0..@as(usize, rows) * out_stride) |i| {
            try close(ab.floats()[off_ref + i], ab.floats()[off_mma + i], 1e-3);
        }
    }

    // 2. mk_qsa_attn_sparse_prefill_mma (n_sel non-multiple of 8, mixed adjacent/non-adjacent, partial_len 0..3, wraparound)
    {
        const rows: u32 = 19;
        const pos: u32 = 120;
        const cap: u32 = 128; // pos + rows > cap exercises ring wraparound
        const hq: u32 = 16;
        const hkv: u32 = 2;
        const dim: u32 = 256;
        const cr: u32 = 4;
        const top_b: u32 = 11; // 1 full 8-block iter + 3 tail blocks
        const scale: f32 = 1.0 / @sqrt(@as(f32, dim));
        const in_stride: u32 = hq * 2 * dim;
        const out_stride: u32 = hq * dim;

        const qq = try ctx.alloc(rows * hq * dim);
        const kc = try ctx.alloc(cap * hkv * dim);
        const vc = try ctx.alloc(cap * hkv * dim);
        const sel = try ctx.alloc(rows * top_b);
        const ab = try ctx.alloc(rows * (in_stride + 2 * out_stride));
        defer {
            qq.deinit();
            kc.deinit();
            vc.deinit();
            sel.deinit();
            ab.deinit();
        }
        for (qq.floats()) |*v| v.* = rand.floatNorm(f32) * 0.4;
        for (kc.floats()) |*v| v.* = rand.floatNorm(f32) * 0.4;
        for (vc.floats()) |*v| v.* = rand.floatNorm(f32) * 0.4;
        for (ab.floats()) |*v| v.* = rand.floatNorm(f32) * 0.4;

        const sel_u = sel.structs(u32);
        for (0..rows) |r| {
            const nc: u32 = @intCast((pos + r + 1) / cr);
            // Alternate adjacent pairs (0,1, 4,5, 8,9, ...) and strided/wrap blocks
            sel_u[r * top_b + 0] = 0;
            sel_u[r * top_b + 1] = 1;
            sel_u[r * top_b + 2] = 4;
            sel_u[r * top_b + 3] = 7;
            sel_u[r * top_b + 4] = nc - 4;
            sel_u[r * top_b + 5] = nc - 3;
            for (6..top_b) |k| sel_u[r * top_b + k] = @intCast((k * 3 + r) % nc);
        }

        const off_ref: u32 = rows * in_stride;
        const off_mma: u32 = off_ref + rows * out_stride;
        var p: gpu.Params = .{
            .rows = rows,
            .pos = pos,
            .x = 0,
            .xs = in_stride,
            .y = off_ref,
            .ys = out_stride,
            .m = top_b,
            .heads = hq,
            .kv_heads = hkv,
            .dim = dim,
            .every = cr,
            .capacity = cap,
            .scale = scale,
        };
        try gpu.dispatch(ctx, "mk_qsa_attn_sparse", &.{ ab, qq, kc, vc, sel }, &p, @as(usize, rows) * hq * 256, 256);
        p.y = off_mma;
        try gpu.dispatch(ctx, "mk_qsa_attn_sparse_prefill_mma", &.{ ab, qq, kc, vc, sel }, &p, @as(usize, rows) * hkv * 256, 256);
        try ctx.finish();

        for (0..@as(usize, rows) * out_stride) |i| {
            try close(ab.floats()[off_ref + i], ab.floats()[off_mma + i], 1e-3);
        }
    }

    // 3. mk_qsa_pool_blocks_packed vs mk_qsa_pool_blocks
    {
        const rows: u32 = 17;
        const row0: u32 = 2;
        const pos: u32 = 5;
        const cr: u32 = 4;
        const dim: u32 = 128;
        const rot: u32 = 64;
        const cap: u32 = 64;
        const raw = try ctx.alloc(cap * dim);
        const bk_ref = try ctx.alloc(cap * dim);
        const bk_pak = try ctx.alloc(cap * dim);
        const nw = try ctx.alloc(dim);
        const freqs = try ctx.alloc(cap * (rot / 2));
        defer {
            raw.deinit();
            bk_ref.deinit();
            bk_pak.deinit();
            nw.deinit();
            freqs.deinit();
        }
        for (raw.floats()) |*v| v.* = rand.floatNorm(f32);
        for (nw.floats()) |*v| v.* = 0.5 + rand.float(f32);
        for (freqs.floats()) |*v| v.* = rand.float(f32) * 3.14;
        @memset(bk_ref.floats(), -99.0);
        @memset(bk_pak.floats(), -99.0);

        var pp: gpu.Params = .{
            .rows = rows,
            .row0 = row0,
            .pos = pos,
            .z = 0,
            .w = 0,
            .dtype = 0,
            .dim = dim,
            .rot = rot,
            .every = cr,
            .capacity = cap,
            .eps = 1e-6,
        };
        try gpu.dispatch(ctx, "mk_qsa_pool_blocks", &.{ raw, bk_ref, nw, freqs }, &pp, ((@as(usize, rows) + 3) / 4) * 128, 128);
        const abs0 = pos + row0;
        const first_r = (cr - 1 - (abs0 % cr)) % cr;
        const n_out = (rows - first_r + cr - 1) / cr;
        try gpu.dispatch(ctx, "mk_qsa_pool_blocks_packed", &.{ raw, bk_pak, nw, freqs }, &pp, ((@as(usize, n_out) + 3) / 4) * 128, 128);
        try ctx.finish();

        for (0..@as(usize, cap) * dim) |i| try close(bk_ref.floats()[i], bk_pak.floats()[i], 1e-5);
    }

    // 4. mk_gdn_norm_gate (sigmoid act_b=2 AND silu act_b=1) vs CPU
    {
        const rows: u32 = 5;
        const heads: u32 = 8;
        const dim: u32 = 128;
        const width = heads * dim;
        const nw = try ctx.alloc(dim / 2);
        const ab = try ctx.alloc(rows * width * 3);
        defer {
            nw.deinit();
            ab.deinit();
        }
        const nwu = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(nw.floats()));
        for (0..dim) |i| nwu[i] = bf16(0.5 + rand.float(f32));
        const af = ab.floats();
        for (0..rows * width * 2) |i| af[i] = rand.floatNorm(f32);

        for ([_]u32{ 1, 2 }) |act_b| {
            const z_off = rows * width;
            const y_off = 2 * rows * width;
            var gp: gpu.Params = .{
                .rows = rows,
                .x = 0,
                .xs = width,
                .z = z_off,
                .zs = width,
                .y = y_off,
                .ys = width,
                .dtype = 2,
                .eps = 1e-6,
                .heads = heads,
                .act_b = act_b,
            };
            try gpu.dispatch(ctx, "mk_gdn_norm_gate", &.{ nw, ab }, &gp, @as(usize, rows) * heads * 32, @min(@as(usize, rows) * heads * 32, 256));
            try ctx.finish();

            for (0..rows) |r| {
                for (0..heads) |h| {
                    var s2: f64 = 0;
                    for (0..dim) |d| {
                        const xv = af[r * width + h * dim + d];
                        s2 += @as(f64, xv) * @as(f64, xv);
                    }
                    const inv: f32 = @floatCast(1.0 / @sqrt(s2 / @as(f64, dim) + 1e-6));
                    for (0..dim) |d| {
                        const xv = af[r * width + h * dim + d];
                        const zv = af[z_off + r * width + h * dim + d];
                        const sig: f32 = 1.0 / (1.0 + @exp(-zv));
                        const gate: f32 = if (act_b == 2) sig else zv * sig;
                        const wv: f32 = @bitCast(@as(u32, nwu[d]) << 16);
                        const exp_v = (xv * inv * wv) * gate;
                        try close(exp_v, af[y_off + r * width + h * dim + d], 1e-4);
                    }
                }
            }
        }
    }

    // 5. mk_gated_delta_net_prefill_c8 vs mk_gated_delta_net & mk_gdn_conv_silu_parallel32 vs mk_gdn_prep_conv_silu
    {
        const rows: u32 = 45;
        const kh: u32 = 2;
        const vh: u32 = 4;
        const dim: u32 = 128;
        const qkv_w = (2 * kh + vh) * dim;
        const row_w = qkv_w + 2 * vh + 2 * vh * dim;
        const out_ref = qkv_w + 2 * vh;
        const out_c8 = out_ref + vh * dim;

        const a_log = try ctx.alloc(vh);
        const dt_bias = try ctx.alloc(vh);
        const ab = try ctx.alloc(rows * row_w);
        const st_ref = try ctx.alloc(vh * dim * dim);
        const st_c8 = try ctx.alloc(vh * dim * dim);
        defer {
            a_log.deinit();
            dt_bias.deinit();
            ab.deinit();
            st_ref.deinit();
            st_c8.deinit();
        }
        for (0..vh) |i| {
            a_log.floats()[i] = rand.floatNorm(f32) * 0.2;
            dt_bias.floats()[i] = rand.floatNorm(f32) * 0.2;
        }
        for (0..st_ref.floats().len) |i| {
            const v = rand.floatNorm(f32) * 0.1;
            st_ref.floats()[i] = v;
            st_c8.floats()[i] = v;
        }
        for (0..rows) |r| {
            for (0..qkv_w + 2 * vh) |c| ab.floats()[r * row_w + c] = rand.floatNorm(f32) * 0.4;
        }
        var gp: gpu.Params = .{
            .rows = rows,
            .x = 0,
            .xs = row_w,
            .y = qkv_w,
            .ys = row_w,
            .z = qkv_w + vh,
            .zs = row_w,
            .every = out_ref,
            .pad_k = row_w,
            .kv_heads = kh,
            .heads = vh,
            .dim = dim,
            .m = dim,
            .eps = 1e-6,
            .dtype = 0,
            .sdtype = 0,
        };
        try gpu.dispatch(ctx, "mk_gated_delta_net", &.{ a_log, dt_bias, ab, st_ref }, &gp, @as(usize, vh) * dim * 32, 128);
        var gp_c8 = gp;
        gp_c8.every = out_c8;
        try gpu.dispatch(ctx, "mk_gated_delta_net_prefill_c8", &.{ a_log, dt_bias, ab, st_c8 }, &gp_c8, @as(usize, vh) * (dim / 2) * 128, 128);

        // Parallel32 conv + ring tail (cap=8 < rows=45)
        const cn: u32 = 128;
        const taps: u32 = 4;
        const cap: u32 = 8;
        const ring_ref = try ctx.alloc(cap * cn);
        const ring_par = try ctx.alloc(cap * cn);
        const cw = try ctx.alloc((taps * cn + 1) / 2);
        const cab = try ctx.alloc(rows * cn * 3);
        defer {
            ring_ref.deinit();
            ring_par.deinit();
            cw.deinit();
            cab.deinit();
        }
        for (0..cap * cn) |i| {
            const v = rand.floatNorm(f32) * 0.5;
            ring_ref.floats()[i] = v;
            ring_par.floats()[i] = v;
        }
        const cwu = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(cw.floats()));
        for (0..taps * cn) |i| cwu[i] = bf16(rand.floatNorm(f32) * 0.3);
        for (0..rows * cn) |i| cab.floats()[i] = rand.floatNorm(f32);

        var cp1: gpu.Params = .{ .rows = rows, .pos = 3, .x = 0, .xs = cn, .y = rows * cn, .ys = cn, .n = cn, .taps = taps, .capacity = cap, .dtype = 2 };
        try gpu.dispatch(ctx, "mk_gdn_prep_conv_silu", &.{ ring_ref, cw, cab }, &cp1, cn, @min(cn, 256));
        var cp2 = cp1;
        cp2.y = 2 * rows * cn;
        const c_threads = @as(usize, (rows + 31) / 32) * cn;
        try gpu.dispatch(ctx, "mk_gdn_conv_silu_parallel32", &.{ ring_par, cw, cab }, &cp2, c_threads, @min(c_threads, 256));
        const tail = @min(rows, @max(taps - 1, 1));
        var tp = cp2;
        tp.rows = tail;
        tp.row0 = rows - tail;
        try gpu.dispatch(ctx, "mk_gdn_ring_update_tail", &.{ ring_par, cab }, &tp, @as(usize, tail) * cn, @min(@as(usize, tail) * cn, 256));
        try ctx.finish();

        for (0..rows) |r| {
            for (0..vh * dim) |c| try close(ab.floats()[r * row_w + out_ref + c], ab.floats()[r * row_w + out_c8 + c], 2e-4);
        }
        for (0..st_ref.floats().len) |i| try close(st_ref.floats()[i], st_c8.floats()[i], 2e-4);
        for (0..@as(usize, rows) * cn) |i| try close(cab.floats()[rows * cn + i], cab.floats()[2 * rows * cn + i], 1e-4);
        // Check last (taps - 1) ring slots written identically
        for (0..tail) |dt| {
            const slot: usize = @intCast((3 + rows - tail + dt) % cap);
            for (0..cn) |d| try close(ring_ref.floats()[slot * cn + d], ring_par.floats()[slot * cn + d], 1e-5);
        }
    }

    // 6. Sorted BM=32 4-SIMD MoE pipeline (gather_x + gate_up_q4_prefill_sorted_4s + down_q4_prefill_sorted_bn32 + reduce_slots)
    //    exercising non-multiple inter=70 (sorted 4s) and non-multiple out=260 (down bn32 + reduce_slots)
    {
        const rows: u32 = 39;
        const H_in: u32 = 256;
        const inter_odd: u32 = 70; // not multiple of 16!
        const inter_64: u32 = 128; // % 64 == 0 input width for down
        const H_out: u32 = 260; // not multiple of 32!
        const E: u32 = 8;
        const top_k: u32 = 4;
        const n_pairs = @as(usize, rows) * top_k;
        const max_tiles: usize = @min(n_pairs, n_pairs / 32 + E);

        const qg = try quantize(ctx, a, &prng, @as(usize, E) * inter_odd, H_in, 64);
        const qu = try quantize(ctx, a, &prng, @as(usize, E) * inter_odd, H_in, 64);
        const qg64 = try quantize(ctx, a, &prng, @as(usize, E) * inter_64, H_in, 64);
        const qu64 = try quantize(ctx, a, &prng, @as(usize, E) * inter_64, H_in, 64);
        const qd = try quantize(ctx, a, &prng, @as(usize, E) * H_out, inter_64, 64);
        defer for ([_]Quant{ qg, qu, qg64, qu64, qd }) |q| {
            q.w.deinit();
            q.s.deinit();
            q.b.deinit();
        };

        const packQ4 = struct {
            w_off: u64,
            s_off: u64,
            b_off: u64,
            buf: metal.Buffer,
            fn make(c: anytype, q: Quant) !@This() {
                const wb = std.mem.sliceAsBytes(q.w.floats());
                const sb = std.mem.sliceAsBytes(q.s.floats());
                const bb = std.mem.sliceAsBytes(q.b.floats());
                const s_off: u64 = (wb.len + 15) & ~@as(usize, 15);
                const b_off: u64 = (s_off + sb.len + 15) & ~@as(usize, 15);
                const buf = try c.alloc((b_off + bb.len + 15) / 4);
                const dst = std.mem.sliceAsBytes(buf.floats());
                @memset(dst, 0);
                @memcpy(dst[0..wb.len], wb);
                @memcpy(dst[@intCast(s_off)..][0..sb.len], sb);
                @memcpy(dst[@intCast(b_off)..][0..bb.len], bb);
                return .{ .w_off = 0, .s_off = s_off, .b_off = b_off, .buf = buf };
            }
        };
        const pg = try packQ4.make(ctx, qg);
        const pu = try packQ4.make(ctx, qu);
        const pg64 = try packQ4.make(ctx, qg64);
        const pu64 = try packQ4.make(ctx, qu64);
        defer for ([_]metal.Buffer{ pg.buf, pu.buf, pg64.buf, pu64.buf }) |b| b.deinit();

        const x_off: u32 = 0;
        const r_off: u32 = rows * H_in;
        const gu_ref_off: u32 = r_off + rows * (2 * top_k);
        const gu_srt_off: u32 = gu_ref_off + rows * (top_k * inter_64);
        const dn_ref_off: u32 = gu_srt_off + rows * (top_k * inter_64);
        const dn_srt_off: u32 = dn_ref_off + rows * H_out;
        const ab = try ctx.alloc(dn_srt_off + rows * H_out);
        const gb = try ctx.alloc(1 + 3 * max_tiles + n_pairs + 16);
        const tmp = try ctx.alloc(n_pairs * @max(H_in, H_out));
        defer {
            ab.deinit();
            gb.deinit();
            tmp.deinit();
        }
        const af = ab.floats();
        const au = ab.structs(u32);
        for (0..rows * H_in) |i| af[x_off + i] = rand.floatNorm(f32) * 0.4;
        for (0..rows) |r| {
            var used: [E]bool = @splat(false);
            for (0..top_k) |k| {
                var e = rand.uintLessThan(u32, E);
                while (used[e]) e = (e + 1) % E;
                used[e] = true;
                au[r_off + r * (2 * top_k) + k] = e;
                af[r_off + r * (2 * top_k) + top_k + k] = 0.08 + 0.15 * rand.float(f32);
            }
        }

        // Grouping & gather
        var grp_p: gpu.Params = .{ .rows = rows, .x = r_off, .xs = 2 * top_k, .heads = top_k, .dim = E, .pad_k = @intCast(max_tiles) };
        try gpu.dispatch(ctx, "mk_mlx_moe_group_prefill32", &.{ ab, gb }, &grp_p, 256, 256);
        var gx_p: gpu.Params = .{ .rows = rows, .x = x_off, .xs = H_in, .n = H_in, .heads = top_k, .pad_k = @intCast(max_tiles) };
        try gpu.dispatch(ctx, "mk_mlx_moe_gather_x", &.{ ab, gb, tmp }, &gx_p, n_pairs * (H_in / 4), @min(n_pairs * (H_in / 4), 256));

        // 6a. Non-multiple inter=70 sorted gate_up_4s vs slot-order mk_mlx_moe_gate_up_q4
        var gu_odd_ref: gpu.ParamsX = .{
            .p = .{ .rows = rows, .x = x_off, .xs = H_in, .y = gu_ref_off, .ys = top_k * inter_odd, .z = r_off, .zs = 2 * top_k, .n = H_in, .m = inter_odd, .heads = top_k, .dim = E, .bits = 4, .group = 64 },
        };
        gu_odd_ref.mat[0] = .{ .m = inter_odd, .sdtype = 2, .bdtype = 2 };
        gu_odd_ref.mat[1] = .{ .m = inter_odd, .sdtype = 2, .bdtype = 2 };
        try gpu.dispatch(ctx, "mk_mlx_moe_gate_up_q4", &.{ qg.w, qg.s, qg.b, qu.w, qu.s, qu.b, ab }, &gu_odd_ref, @as(usize, rows) * top_k * ((inter_odd + 1) / 2) * 32, 128);
        var gu_odd_srt: gpu.ParamsX = .{
            .p = .{ .rows = rows, .x = x_off, .xs = H_in, .y = gu_srt_off, .ys = top_k * inter_odd, .z = r_off, .zs = 2 * top_k, .n = H_in, .m = inter_odd, .heads = top_k, .dim = E, .bits = 4, .group = 64, .pad_k = @intCast(max_tiles) },
        };
        gu_odd_srt.mat[0] = .{ .w = pg.w_off, .s = pg.s_off, .b = pg.b_off, .m = inter_odd, .sdtype = 2, .bdtype = 2 };
        gu_odd_srt.mat[1] = .{ .w = pu.w_off, .s = pu.s_off, .b = pu.b_off, .m = inter_odd, .sdtype = 2, .bdtype = 2 };
        try gpu.dispatch(ctx, "mk_mlx_moe_gate_up_q4_prefill_sorted_4s", &.{ pg.buf, pu.buf, tmp, gb, ab }, &gu_odd_srt, max_tiles * ((inter_odd + 15) / 16) * 128, 128);
        try ctx.finish();

        const gbu = gb.structs(u32);
        for (0..n_pairs) |s| {
            const pair = gbu[1 + 3 * max_tiles + s];
            const ri: usize = @intCast(pair >> 8);
            const si: usize = @intCast(pair & 0xff);
            for (0..inter_odd) |c| {
                const exp_v = af[gu_ref_off + (ri * top_k + si) * inter_odd + c];
                const got_v = af[gu_srt_off + s * inter_odd + c];
                try close(exp_v, got_v, 2e-3);
            }
        }

        // 6b. End-to-end inter=128 -> H_out=260 (non-multiple of 32) gate_up_4s + down_bn32 + reduce_slots
        var gu_ref: gpu.ParamsX = .{
            .p = .{ .rows = rows, .x = x_off, .xs = H_in, .y = gu_ref_off, .ys = top_k * inter_64, .z = r_off, .zs = 2 * top_k, .n = H_in, .m = inter_64, .heads = top_k, .dim = E, .bits = 4, .group = 64 },
        };
        gu_ref.mat[0] = .{ .m = inter_64, .sdtype = 2, .bdtype = 2 };
        gu_ref.mat[1] = .{ .m = inter_64, .sdtype = 2, .bdtype = 2 };
        try gpu.dispatch(ctx, "mk_mlx_moe_gate_up_q4", &.{ qg64.w, qg64.s, qg64.b, qu64.w, qu64.s, qu64.b, ab }, &gu_ref, @as(usize, rows) * top_k * ((inter_64 + 1) / 2) * 32, 128);
        const dn_ref: gpu.Params = .{
            .rows = rows, .x = gu_ref_off, .xs = top_k * inter_64, .y = dn_ref_off, .ys = H_out,
            .z = r_off, .zs = 2 * top_k, .n = inter_64, .m = H_out, .heads = top_k, .dim = E, .bits = 4, .group = 64, .sdtype = 2, .bdtype = 2,
        };
        try gpu.dispatch(ctx, "mk_mlx_moe_down_q4", &.{ qd.w, qd.s, qd.b, ab }, &dn_ref, @as(usize, rows) * ((H_out + 1) / 2) * 256, 256);

        var gu_srt: gpu.ParamsX = .{
            .p = .{ .rows = rows, .x = x_off, .xs = H_in, .y = gu_srt_off, .ys = top_k * inter_64, .z = r_off, .zs = 2 * top_k, .n = H_in, .m = inter_64, .heads = top_k, .dim = E, .bits = 4, .group = 64, .pad_k = @intCast(max_tiles) },
        };
        gu_srt.mat[0] = .{ .w = pg64.w_off, .s = pg64.s_off, .b = pg64.b_off, .m = inter_64, .sdtype = 2, .bdtype = 2 };
        gu_srt.mat[1] = .{ .w = pu64.w_off, .s = pu64.s_off, .b = pu64.b_off, .m = inter_64, .sdtype = 2, .bdtype = 2 };
        try gpu.dispatch(ctx, "mk_mlx_moe_gate_up_q4_prefill_sorted_4s", &.{ pg64.buf, pu64.buf, tmp, gb, ab }, &gu_srt, max_tiles * ((inter_64 + 15) / 16) * 128, 128);

        var dn_srt = dn_ref;
        dn_srt.x = gu_srt_off;
        dn_srt.y = dn_srt_off;
        dn_srt.pad_k = @intCast(max_tiles);
        try gpu.dispatch(ctx, "mk_mlx_moe_down_q4_prefill_sorted_bn32", &.{ qd.w, qd.s, qd.b, ab, gb, tmp }, &dn_srt, max_tiles * ((H_out + 31) / 32) * 128, 128);
        try gpu.dispatch(ctx, "mk_mlx_moe_reduce_slots", &.{ tmp, ab }, &dn_srt, @as(usize, rows) * (H_out / 4), 256);
        try ctx.finish();

        for (0..@as(usize, rows) * H_out) |i| try close(af[dn_ref_off + i], af[dn_srt_off + i], 4e-3);
    }

    // 7. Prefill Q4 split-K (`mk_q4_mlx2_qmm_splitk_bf16_g64`) and 1-col (`mk_q4_prefill_col1_g64`) vs mk_linear_q4_r1_t1
    {
        const rows: u32 = 17;
        const n: u32 = 256;
        const m_sk: u32 = 19;
        const splits: u32 = 4;
        const qsk = try quantize(ctx, a, &prng, m_sk, n, 64);
        const q1 = try quantize(ctx, a, &prng, 1, n, 64);
        defer for ([_]Quant{ qsk, q1 }) |q| {
            q.w.deinit();
            q.s.deinit();
            q.b.deinit();
        };
        const ab = try ctx.alloc(rows * (n + 2 * m_sk + 2));
        const sbuf = try ctx.alloc(splits * rows * m_sk);
        defer {
            ab.deinit();
            sbuf.deinit();
        }
        for (0..rows * n) |i| ab.floats()[i] = rand.floatNorm(f32) * 0.4;

        const y_sk_ref = rows * n;
        const y_sk = y_sk_ref + rows * m_sk;
        const y_c1_ref = y_sk + rows * m_sk;
        const y_c1 = y_c1_ref + rows;

        var pr: gpu.Params = .{ .rows = 1, .x = 0, .xs = n, .y = y_sk_ref, .ys = m_sk, .n = n, .m = m_sk, .bits = 4, .group = 64, .sdtype = 2, .bdtype = 2 };
        for (0..rows) |r| {
            pr.row0 = @intCast(r);
            try gpu.dispatch(ctx, "mk_linear_q4_r1_t1", &.{ qsk.w, qsk.s, qsk.b, ab }, &pr, m_sk * 32, 32);
        }
        var psk: gpu.Params = .{ .rows = rows, .x = 0, .xs = n, .y = y_sk, .ys = m_sk, .n = n, .m = m_sk, .bits = 4, .group = 64, .sdtype = 2, .bdtype = 2, .kind = splits, .dim = n / splits };
        const sk_tgs = ((m_sk + 15) / 16) * ((rows + 63) / 64) * splits;
        try gpu.dispatch(ctx, "mk_q4_mlx2_qmm_splitk_bf16_g64", &.{ qsk.w, qsk.s, qsk.b, ab, sbuf }, &psk, sk_tgs * 64, 64);
        try gpu.dispatch(ctx, "mk_mlx_splitk_accum", &.{ sbuf, ab }, &psk, @as(usize, rows) * m_sk, 256);

        var pc1r: gpu.Params = .{ .rows = 1, .x = 0, .xs = n, .y = y_c1_ref, .ys = 1, .n = n, .m = 1, .bits = 4, .group = 64, .sdtype = 2, .bdtype = 2 };
        for (0..rows) |r| {
            pc1r.row0 = @intCast(r);
            try gpu.dispatch(ctx, "mk_linear_q4_r1_t1", &.{ q1.w, q1.s, q1.b, ab }, &pc1r, 32, 32);
        }
        var pc1 = pc1r;
        pc1.rows = rows;
        pc1.row0 = 0;
        pc1.y = y_c1;
        try gpu.dispatch(ctx, "mk_q4_prefill_col1_g64", &.{ q1.w, q1.s, q1.b, ab }, &pc1, @as(usize, rows) * 32, @min(@as(usize, rows) * 32, 128));
        try ctx.finish();

        for (0..@as(usize, rows) * m_sk) |i| try close(ab.floats()[y_sk_ref + i], ab.floats()[y_sk + i], 2e-3);
        for (0..rows) |r| try close(ab.floats()[y_c1_ref + r], ab.floats()[y_c1 + r], 2e-4);
    }

    // 8. Wave C Q4 fast R1 kernels: mk_linear_q4_fast_r1_k8192_sk4, mk_linear_q4_fast_r2_k256 (odd m), mk_linear_q4_fast_r4_k2048 (non-4 m)
    {
        for ([_][3]u32{ .{ 8192, 17, 0 }, .{ 256, 35, 1 }, .{ 2048, 37, 2 } }) |cfg| {
            const n = cfg[0];
            const m = cfg[1];
            const kind = cfg[2];
            const q = try quantize(ctx, a, &prng, m, n, 64);
            defer {
                q.w.deinit();
                q.s.deinit();
                q.b.deinit();
            }
            const ab = try ctx.alloc(n + 2 * m);
            defer ab.deinit();
            for (0..n) |i| ab.floats()[i] = rand.floatNorm(f32) * 0.3;

            const y_ref = n;
            const y_fast = n + m;
            var p_ref: gpu.Params = .{ .rows = 1, .x = 0, .xs = n, .y = y_ref, .ys = m, .n = n, .m = m, .bits = 4, .group = 64, .sdtype = 2, .bdtype = 2 };
            try gpu.dispatch(ctx, "mk_linear_q4_r1_t1", &.{ q.w, q.s, q.b, ab }, &p_ref, m * 32, 32);

            var p_f = p_ref;
            p_f.y = y_fast;
            if (kind == 0) {
                try gpu.dispatch(ctx, "mk_linear_q4_fast_r1_k8192_sk4", &.{ q.w, q.s, q.b, ab }, &p_f, @as(usize, m) * 128, 128);
            } else if (kind == 1) {
                const th = ((@as(usize, m) + 1) / 2) * 32;
                try gpu.dispatch(ctx, "mk_linear_q4_fast_r2_k256", &.{ q.w, q.s, q.b, ab }, &p_f, th, @min(th, 128));
            } else {
                const th = ((@as(usize, m) + 3) / 4) * 32;
                try gpu.dispatch(ctx, "mk_linear_q4_fast_r4_k2048", &.{ q.w, q.s, q.b, ab }, &p_f, th, @min(th, 128));
            }
            try ctx.finish();

            for (0..m) |c| try close(ab.floats()[y_ref + c], ab.floats()[y_fast + c], 2e-4);
        }
    }

    // 9. Wave C BF16 kernels: mk_bf16_decode_r1_sk2, mk_bf16_verify_r1, mk_bf16_verify_r1_sk4 (with +2B unaligned w & rounding flags)
    {
        const n: u32 = 544; // non-power-of-2 multiple of 32 (n4 = 136)
        const m: u32 = 19;
        const rows: u32 = 7;
        const off_b: u64 = 2;
        const wb = try ctx.alloc(m * n / 2 + 8);
        const ab = try ctx.alloc(rows * (n + 4 * m));
        defer {
            wb.deinit();
            ab.deinit();
        }
        const wb_bytes = std.mem.sliceAsBytes(wb.floats());
        for (0..@as(usize, m) * n) |i| {
            const bits = bf16(rand.floatNorm(f32) * 0.4);
            wb_bytes[@as(usize, off_b) + i * 2] = @truncate(bits);
            wb_bytes[@as(usize, off_b) + i * 2 + 1] = @truncate(bits >> 8);
        }
        for (0..@as(usize, rows) * n) |i| ab.floats()[i] = rand.floatNorm(f32) * 0.5;

        const y_ref = rows * n;
        const y_v1 = y_ref + rows * m;
        const y_sk4 = y_v1 + rows * m;
        const y_sk2 = y_sk4 + rows * m;

        // Check without and with MK_ROUND_BF16 | MK_ROUND_OUT
        var p_ref: gpu.Params = .{ .w = off_b, .rows = rows, .x = 0, .xs = n, .y = y_ref, .ys = m, .n = n, .m = m, .dtype = 2 };
        try gpu.dispatch(ctx, "mk_linear_generic", &.{ wb, wb, wb, ab }, &p_ref, @as(usize, m) * rows * 32, 128);
        var p_v1 = p_ref;
        p_v1.y = y_v1;
        try gpu.dispatch(ctx, "mk_bf16_verify_r1", &.{ wb, ab }, &p_v1, @as(usize, m) * 32, @min(@as(usize, m) * 32, 128));
        var p_sk4 = p_ref;
        p_sk4.y = y_sk4;
        try gpu.dispatch(ctx, "mk_bf16_verify_r1_sk4", &.{ wb, ab }, &p_sk4, @as(usize, m) * 128, 128);

        var p_sk2 = p_ref;
        p_sk2.rows = 1;
        p_sk2.y = y_sk2;
        try gpu.dispatch(ctx, "mk_bf16_decode_r1_sk2", &.{ wb, ab }, &p_sk2, @as(usize, m) * 64, 64);

        // Also test MK_ROUND_BF16 | MK_ROUND_OUT parity between verify_r1, sk4, and sk2
        var p_rnd = p_ref;
        p_rnd.flags = gpu.flag_round_bf16 | gpu.flag_round_out;
        p_rnd.y = y_v1;
        var p_rnd_sk4 = p_rnd;
        p_rnd_sk4.y = y_sk4;
        var p_rnd_sk2 = p_rnd;
        p_rnd_sk2.rows = 1;
        p_rnd_sk2.y = y_sk2;
        try ctx.finish();

        for (0..@as(usize, rows) * m) |i| {
            try close(ab.floats()[y_ref + i], ab.floats()[y_v1 + i], 1e-4);
            try close(ab.floats()[y_ref + i], ab.floats()[y_sk4 + i], 1e-4);
        }
        for (0..m) |c| try close(ab.floats()[y_ref + c], ab.floats()[y_sk2 + c], 1e-4);

        try gpu.dispatch(ctx, "mk_bf16_verify_r1", &.{ wb, ab }, &p_rnd, @as(usize, m) * 32, @min(@as(usize, m) * 32, 128));
        try gpu.dispatch(ctx, "mk_bf16_verify_r1_sk4", &.{ wb, ab }, &p_rnd_sk4, @as(usize, m) * 128, 128);
        try gpu.dispatch(ctx, "mk_bf16_decode_r1_sk2", &.{ wb, ab }, &p_rnd_sk2, @as(usize, m) * 64, 64);
        try ctx.finish();

        for (0..@as(usize, rows) * m) |i| try close(ab.floats()[y_v1 + i], ab.floats()[y_sk4 + i], 1e-4);
        for (0..m) |c| try close(ab.floats()[y_v1 + c], ab.floats()[y_sk2 + c], 1e-4);
    }
}

test "Wave 3 universal-aligned TG-MMA, GLU/K512/SK8, SharedCombineNorm, Router+Group, MoE v2, and Draft BF16 MMA match references" {
    const a = testing.allocator;
    const ctx = try gpu.open();
    defer ctx.deinit();
    var prng = std.Random.DefaultPrng.init(0x7157_9203);
    const rand = prng.random();

    // 1. Target TG-MMA / GLU / K512 / SK8 / SK4_fast & Draft df_mlx_q4_g64_bf16_mma_bn64 (aligned + odd +13B/+15B offsets)
    {
        const Spec = struct { name: [:0]const u8, ref_name: [:0]const u8, n: u32, m: u32, rows: u32, grid_tg: usize, tg: usize, is_df: bool, shift_b: u64, bf16_mma: bool };
        const specs = [_]Spec{
            .{ .name = "mk_q4_g64_tg_mma_bn32", .ref_name = "mk_mlx_q4_g64_verify_r1", .n = 256, .m = 259, .rows = 6, .grid_tg = (259 + 31) / 32, .tg = 128, .is_df = false, .shift_b = 16, .bf16_mma = false },
            .{ .name = "mk_q4_g64_tg_mma_bn32", .ref_name = "mk_mlx_q4_g64_verify_r1", .n = 192, .m = 259, .rows = 5, .grid_tg = (259 + 31) / 32, .tg = 128, .is_df = false, .shift_b = 13, .bf16_mma = false },
            .{ .name = "mk_q4_g64_tg_mma_sk4", .ref_name = "mk_mlx_q4_g64_verify_r1", .n = 2048, .m = 515, .rows = 7, .grid_tg = (515 + 7) / 8, .tg = 128, .is_df = false, .shift_b = 16, .bf16_mma = false },
            .{ .name = "mk_q4_g64_tg_mma_sk4", .ref_name = "mk_mlx_q4_g64_verify_r1", .n = 512, .m = 261, .rows = 2, .grid_tg = (261 + 7) / 8, .tg = 128, .is_df = false, .shift_b = 15, .bf16_mma = false },
            .{ .name = "mk_q4_g64_verify_k512_r2", .ref_name = "mk_mlx_q4_g64_verify_r1", .n = 512, .m = 530, .rows = 6, .grid_tg = (530 + 7) / 8, .tg = 128, .is_df = false, .shift_b = 15, .bf16_mma = false },
            .{ .name = "mk_q4_g64_verify_sk8_k8192", .ref_name = "mk_mlx_q4_g64_verify_r1", .n = 8192, .m = 37, .rows = 6, .grid_tg = 37, .tg = 256, .is_df = false, .shift_b = 15, .bf16_mma = false },
            .{ .name = "mk_q4_g64_verify_sk4_fast", .ref_name = "mk_mlx_q4_g64_verify_r1", .n = 512, .m = 259, .rows = 6, .grid_tg = 259, .tg = 128, .is_df = false, .shift_b = 13, .bf16_mma = false },
            .{ .name = "df_mlx_q4_g64_bf16_mma_bn64", .ref_name = "df_mlx_q4_g64_s1_m8n16", .n = 512, .m = 260, .rows = 6, .grid_tg = (260 + 63) / 64, .tg = 128, .is_df = true, .shift_b = 16, .bf16_mma = true },
            .{ .name = "df_mlx_q4_g64_bf16_mma_bn64", .ref_name = "df_mlx_q4_g64_s1_m8n16", .n = 192, .m = 259, .rows = 1, .grid_tg = (259 + 63) / 64, .tg = 128, .is_df = true, .shift_b = 13, .bf16_mma = true },
            .{ .name = "df_mlx_q4_g64_bf16_mma_bn64", .ref_name = "df_mlx_q4_g64_s1_m8n16", .n = 256, .m = 259, .rows = 7, .grid_tg = (259 + 63) / 64, .tg = 128, .is_df = true, .shift_b = 15, .bf16_mma = true },
        };
        for (specs) |sp| {
            const q = try quantize(ctx, a, &prng, sp.m, sp.n, 64);
            defer {
                a.free(q.dense);
                q.w.deinit();
                q.s.deinit();
                q.b.deinit();
            }
            const w_bytes = std.mem.sliceAsBytes(q.w.floats()).len;
            const s_bytes = std.mem.sliceAsBytes(q.s.floats()).len;
            const packed_q = try ctx.alloc((w_bytes + s_bytes * 2 + 128) / 4);
            defer packed_q.deinit();
            const pb = std.mem.sliceAsBytes(packed_q.floats());
            @memset(pb, 0);
            const w_off: u64 = sp.shift_b;
            const s_off: u64 = w_off + w_bytes + sp.shift_b;
            const b_off: u64 = s_off + s_bytes + sp.shift_b;
            @memcpy(pb[w_off..][0..w_bytes], std.mem.sliceAsBytes(q.w.floats()));
            @memcpy(pb[s_off..][0..s_bytes], std.mem.sliceAsBytes(q.s.floats()));
            @memcpy(pb[b_off..][0..s_bytes], std.mem.sliceAsBytes(q.b.floats()));

            const xs = sp.n + 4;
            const ys = sp.m + 4;
            const src_buf = try ctx.alloc(sp.rows * xs);
            const dst_ref = try ctx.alloc(sp.rows * ys);
            const dst_new = try ctx.alloc(sp.rows * ys);
            defer {
                src_buf.deinit();
                dst_ref.deinit();
                dst_new.deinit();
            }
            @memset(src_buf.floats(), 0);
            for (0..sp.rows) |r| {
                for (0..sp.n) |c| src_buf.floats()[r * xs + c] = rand.floatNorm(f32) * 0.35;
            }

            const flags_list = [_]u32{ 0, gpu.flag_round_bf16, gpu.flag_round_bf16 | gpu.flag_round_out };
            for (flags_list) |fl| {
                const tol: f32 = if (sp.bf16_mma) 0.0 else if ((fl & gpu.flag_round_out) != 0) 0.0 else 2e-4;
                @memset(dst_ref.floats(), -99.0);
                @memset(dst_new.floats(), -99.0);
                var p: gpu.Params = .{
                    .w = w_off, .s = s_off, .b = b_off,
                    .rows = sp.rows, .x = 0, .xs = xs, .y = 0, .ys = ys,
                    .n = sp.n, .m = sp.m, .bits = 4, .group = 64, .sdtype = 2, .bdtype = 2, .flags = fl,
                };
                if (sp.is_df) {
                    const ref_tiles = (sp.m + 15) / 16;
                    try gpu.dispatch(ctx, sp.ref_name, &.{ src_buf, packed_q, packed_q, packed_q, dst_ref }, &p, ref_tiles * 32, 32);
                    try gpu.dispatch(ctx, sp.name, &.{ src_buf, packed_q, packed_q, packed_q, dst_new }, &p, sp.grid_tg * sp.tg, sp.tg);
                    try ctx.finish();
                } else {
                    const ab = try ctx.alloc(sp.rows * xs + 2 * sp.rows * ys);
                    defer ab.deinit();
                    @memcpy(ab.floats()[0 .. sp.rows * xs], src_buf.floats());
                    var p_r = p;
                    p_r.y = sp.rows * xs;
                    var p_n = p;
                    p_n.y = p_r.y + sp.rows * ys;
                    try gpu.dispatch(ctx, sp.ref_name, &.{ packed_q, packed_q, packed_q, ab }, &p_r, @as(usize, sp.m) * 32, 128);
                    try gpu.dispatch(ctx, sp.name, &.{ packed_q, packed_q, packed_q, ab }, &p_n, sp.grid_tg * sp.tg, sp.tg);
                    try ctx.finish();
                    @memcpy(dst_ref.floats(), ab.floats()[p_r.y .. p_r.y + sp.rows * ys]);
                    @memcpy(dst_new.floats(), ab.floats()[p_n.y .. p_n.y + sp.rows * ys]);
                }
                for (0..sp.rows) |r| {
                    for (0..sp.m) |c| {
                        const rv = dst_ref.floats()[r * ys + c];
                        const nv = dst_new.floats()[r * ys + c];
                        if ((fl & gpu.flag_round_out) != 0) {
                            try testing.expectEqual(@as(u16, 0), @as(u16, @truncate(@as(u32, @bitCast(nv)))));
                        }
                        const allowed = if (sp.bf16_mma) @max(@as(f32, 2e-2), @abs(rv) / 32.0) else if (tol > 0) tol else @max(@as(f32, 2e-4), @abs(rv) / 64.0);
                        try close(rv, nv, allowed);
                    }
                }
            }
        }
    }

    // 2. mk_q4_g64_tg_mma_multi_bn32 & mk_q4_g64_glu_verify_u4 (+15B unaligned shared buffer, MK_ROUND_BF16|MK_ROUND_OUT)
    {
        const n: u32 = 1024;
        const rows: u32 = 6;
        const m0: u32 = 17;
        const m1: u32 = 261;
        const glu_m: u32 = 260;
        const q0 = try quantize(ctx, a, &prng, m0, n, 64);
        const q1 = try quantize(ctx, a, &prng, m1, n, 64);
        const qg = try quantize(ctx, a, &prng, glu_m, n, 64);
        const qu = try quantize(ctx, a, &prng, glu_m, n, 64);
        defer for ([_]Quant{ q0, q1, qg, qu }) |q| {
            a.free(q.dense);
            q.w.deinit();
            q.s.deinit();
            q.b.deinit();
        };

        var total_bytes: usize = 256;
        for ([_]Quant{ q0, q1, qg, qu }) |q| {
            total_bytes += std.mem.sliceAsBytes(q.w.floats()).len + std.mem.sliceAsBytes(q.s.floats()).len * 2 + 64;
        }
        const shared_q = try ctx.alloc((total_bytes + 3) / 4);
        defer shared_q.deinit();
        const sb_bytes = std.mem.sliceAsBytes(shared_q.floats());
        @memset(sb_bytes, 0);
        const Slice = struct { w: u64, s: u64, b: u64 };
        var slices: [4]Slice = undefined;
        var cursor: u64 = 15;
        for ([_]Quant{ q0, q1, qg, qu }, 0..) |q, idx| {
            const wb = std.mem.sliceAsBytes(q.w.floats());
            const sbb = std.mem.sliceAsBytes(q.s.floats());
            const bbb = std.mem.sliceAsBytes(q.b.floats());
            slices[idx].w = cursor;
            @memcpy(sb_bytes[cursor..][0..wb.len], wb);
            cursor += wb.len + 13;
            slices[idx].s = cursor;
            @memcpy(sb_bytes[cursor..][0..sbb.len], sbb);
            cursor += sbb.len + 11;
            slices[idx].b = cursor;
            @memcpy(sb_bytes[cursor..][0..bbb.len], bbb);
            cursor += bbb.len + 15;
        }

        const xs = n;
        const ys = 264;
        const y_m0_ref = rows * xs;
        const y_m1_ref = y_m0_ref + rows * ys;
        const y_m0_new = y_m1_ref + rows * ys;
        const y_m1_new = y_m0_new + rows * ys;
        const y_glu_ref = y_m1_new + rows * ys;
        const y_glu_new = y_glu_ref + rows * ys;
        const ab = try ctx.alloc(y_glu_new + rows * ys);
        defer ab.deinit();
        for (0..rows * xs) |i| ab.floats()[i] = rand.floatNorm(f32) * 0.4;

        const flags = gpu.flag_round_bf16 | gpu.flag_round_out;
        var mx_ref: gpu.ParamsX = .{ .p = .{ .rows = rows, .x = 0, .xs = xs, .n = n, .group = 64, .flags = flags }, .count = 2 };
        mx_ref.mat[0] = .{ .w = slices[0].w, .s = slices[0].s, .b = slices[0].b, .m = m0, .y = y_m0_ref, .ys = ys, .sdtype = 2, .bdtype = 2 };
        mx_ref.mat[1] = .{ .w = slices[1].w, .s = slices[1].s, .b = slices[1].b, .m = m1, .y = y_m1_ref, .ys = ys, .sdtype = 2, .bdtype = 2 };
        var mx_new = mx_ref;
        mx_new.mat[0].y = y_m0_new;
        mx_new.mat[1].y = y_m1_new;

        try gpu.dispatch(ctx, "mk_mlx_q4_g64_multi_s1_m8n16", &.{ shared_q, ab }, &mx_ref, (((m0 + 15) / 16) + ((m1 + 15) / 16)) * 32, 32);
        try gpu.dispatch(ctx, "mk_q4_g64_tg_mma_multi_bn32", &.{ shared_q, ab }, &mx_new, (((m0 + 31) / 32) + ((m1 + 31) / 32)) * 128, 128);

        var gx_ref: gpu.ParamsX = .{ .p = .{ .rows = rows, .x = 0, .xs = xs, .y = y_glu_ref, .ys = ys, .n = n, .m = glu_m, .group = 64, .flags = flags }, .count = 2, .act_a = 1, .act_b = 0, .kind = 1 };
        gx_ref.mat[0] = .{ .w = slices[2].w, .s = slices[2].s, .b = slices[2].b, .m = glu_m, .y = y_glu_ref, .ys = ys, .sdtype = 2, .bdtype = 2 };
        gx_ref.mat[1] = .{ .w = slices[3].w, .s = slices[3].s, .b = slices[3].b, .m = glu_m, .y = y_glu_ref, .ys = ys, .sdtype = 2, .bdtype = 2 };
        var gx_new = gx_ref;
        gx_new.p.y = y_glu_new;
        try gpu.dispatch(ctx, "mk_mlx_q4_g64_glu_verify_r1", &.{ shared_q, ab }, &gx_ref, @as(usize, glu_m) * 32, 128);
        try gpu.dispatch(ctx, "mk_q4_g64_glu_verify_u4", &.{ shared_q, ab }, &gx_new, ((@as(usize, glu_m) + 3) / 4) * 128, 128);
        try ctx.finish();

        for (0..rows) |r| {
            for (0..m0) |c| {
                const rv = ab.floats()[y_m0_ref + r * ys + c];
                const nv = ab.floats()[y_m0_new + r * ys + c];
                try testing.expectEqual(@as(u16, 0), @as(u16, @truncate(@as(u32, @bitCast(nv)))));
                try close(rv, nv, @max(@as(f32, 2e-4), @abs(rv) / 64.0));
            }
            for (0..m1) |c| {
                const rv = ab.floats()[y_m1_ref + r * ys + c];
                const nv = ab.floats()[y_m1_new + r * ys + c];
                try testing.expectEqual(@as(u16, 0), @as(u16, @truncate(@as(u32, @bitCast(nv)))));
                try close(rv, nv, @max(@as(f32, 2e-4), @abs(rv) / 64.0));
            }
            for (0..glu_m) |c| {
                const rv = ab.floats()[y_glu_ref + r * ys + c];
                const nv = ab.floats()[y_glu_new + r * ys + c];
                try testing.expectEqual(@as(u16, 0), @as(u16, @truncate(@as(u32, @bitCast(nv)))));
                try close(rv, nv, @max(@as(f32, 2e-4), @abs(rv) / 64.0));
            }
        }
    }

    // 3. Hyper-connection fused kernels: down+gate (512 & 8192 SK8, +15B), up+mix (T=1 & T=6, +15B), combine+rmsnorm_per_group, and 4-op shared_combine_rmsnorm_vec (+3B unaligned weight)
    {
        const rows: u32 = 6;
        const streams: u32 = 4;
        const H: u32 = 260;
        const low_w: u32 = 256;
        const down_m: u32 = low_w + streams;
        const hc_dim = streams * H;

        const q_dn = try quantize(ctx, a, &prng, down_m, 512, 64);
        const q_dn8k = try quantize(ctx, a, &prng, down_m, 8192, 64);
        const q_up = try quantize(ctx, a, &prng, hc_dim, low_w, 64);
        defer {
            a.free(q_dn.dense); q_dn.w.deinit(); q_dn.s.deinit(); q_dn.b.deinit();
            a.free(q_dn8k.dense); q_dn8k.w.deinit(); q_dn8k.s.deinit(); q_dn8k.b.deinit();
            a.free(q_up.dense); q_up.w.deinit(); q_up.s.deinit(); q_up.b.deinit();
        }
        const PackU = struct { buf: metal.Buffer, w: u64, s: u64, b: u64 };
        const packOdd = struct {
            fn make(mctx: metal.Context, q: Quant, sh: u64) !PackU {
                const wb = std.mem.sliceAsBytes(q.w.floats());
                const sb = std.mem.sliceAsBytes(q.s.floats());
                const bb = std.mem.sliceAsBytes(q.b.floats());
                const buf = try mctx.alloc((wb.len + sb.len + bb.len + 128) / 4);
                const dst = std.mem.sliceAsBytes(buf.floats());
                @memset(dst, 0);
                const wo = sh;
                const so = wo + wb.len + sh;
                const bo = so + sb.len + sh;
                @memcpy(dst[wo..][0..wb.len], wb);
                @memcpy(dst[so..][0..sb.len], sb);
                @memcpy(dst[bo..][0..bb.len], bb);
                return .{ .buf = buf, .w = wo, .s = so, .b = bo };
            }
        }.make;
        const u_dn = try packOdd(ctx, q_dn, 15);
        const u_dn8k = try packOdd(ctx, q_dn8k, 15);
        const u_up = try packOdd(ctx, q_up, 15);
        defer for ([_]PackU{ u_dn, u_dn8k, u_up }) |u| u.buf.deinit();

        const nw_buf = try ctx.alloc((hc_dim + 8) / 2);
        defer nw_buf.deinit();
        const nw_bytes = std.mem.sliceAsBytes(nw_buf.floats());
        @memset(nw_bytes, 0);
        for (0..hc_dim) |i| {
            const hbits = bf16(0.5 + 0.5 * rand.float(f32));
            nw_bytes[3 + i * 2] = @truncate(hbits);
            nw_bytes[3 + i * 2 + 1] = @truncate(hbits >> 8);
        }

        const off_x_dn: usize = 0;
        const off_x_dn8k: usize = off_x_dn + rows * 512;
        const off_dn_ref: usize = off_x_dn8k + rows * 8192;
        const off_dn_fus1: usize = off_dn_ref + rows * down_m;
        const off_dn_fusN: usize = off_dn_fus1 + rows * down_m;
        const off_dn8k_ref: usize = off_dn_fusN + rows * down_m;
        const off_dn8k_sk8: usize = off_dn8k_ref + rows * down_m;
        const off_x_up: usize = off_dn8k_sk8 + rows * down_m;
        const off_hcn: usize = off_x_up + rows * low_w;
        const off_gate: usize = off_hcn + rows * hc_dim;
        const off_mix_ref: usize = off_gate + rows * hc_dim;
        const off_mix_r1: usize = off_mix_ref + rows * H;
        const off_mix_mma: usize = off_mix_r1 + rows * H;
        const off_br: usize = off_mix_mma + rows * H;
        const off_inj: usize = off_br + rows * H;
        const off_st_ref: usize = off_inj + rows * streams;
        const off_st_fus: usize = off_st_ref + rows * hc_dim;
        const off_hcn_ref: usize = off_st_fus + rows * hc_dim;
        const off_hcn_fus: usize = off_hcn_ref + rows * hc_dim;
        const off_other: usize = off_hcn_fus + rows * hc_dim;
        const off_sh_out: usize = off_other + rows * H;
        const off_sh_scalar: usize = off_sh_out + rows * H;
        const off_sc_br: usize = off_sh_scalar + rows;
        const off_st_sc_ref: usize = off_sc_br + rows * H;
        const off_st_sc_fus: usize = off_st_sc_ref + rows * hc_dim;
        const off_hcn_sc_ref: usize = off_st_sc_fus + rows * hc_dim;
        const off_hcn_sc_fus: usize = off_hcn_sc_ref + rows * hc_dim;
        const ab = try ctx.alloc(off_hcn_sc_fus + rows * hc_dim);
        defer ab.deinit();
        const af = ab.floats();
        for (0..rows * 512) |i| af[off_x_dn + i] = rand.floatNorm(f32) * 0.25;
        for (0..rows * 8192) |i| af[off_x_dn8k + i] = rand.floatNorm(f32) * 0.12;
        for (0..rows * low_w) |i| af[off_x_up + i] = rand.floatNorm(f32) * 0.25;
        for (0..rows * hc_dim) |i| af[off_hcn + i] = rand.floatNorm(f32) * 0.4;
        for (0..rows * H) |i| {
            af[off_br + i] = rand.floatNorm(f32) * 0.3;
            af[off_other + i] = rand.floatNorm(f32) * 0.35;
            af[off_sh_out + i] = rand.floatNorm(f32) * 0.35;
        }
        for (0..rows) |i| af[off_sh_scalar + i] = rand.floatNorm(f32) * 0.8;
        for (0..rows * streams) |i| af[off_inj + i] = rand.float(f32) * 2.0;
        for (0..rows * hc_dim) |i| {
            const v = rand.floatNorm(f32) * 0.5;
            af[off_st_ref + i] = v;
            af[off_st_fus + i] = v;
            af[off_st_sc_ref + i] = v;
            af[off_st_sc_fus + i] = v;
        }

        // down + gate (K=512 T=1 & T=rows, and K=8192 SK8)
        var pd_lin: gpu.Params = .{ .w = u_dn.w, .s = u_dn.s, .b = u_dn.b, .rows = rows, .x = off_x_dn, .xs = 512, .y = off_dn_ref, .ys = down_m, .n = 512, .m = down_m, .bits = 4, .group = 64, .sdtype = 2, .bdtype = 2 };
        try gpu.dispatch(ctx, "mk_mlx_q4_g64_verify_r1", &.{ u_dn.buf, u_dn.buf, u_dn.buf, ab }, &pd_lin, @as(usize, down_m) * 32, 128);
        var pd_g: gpu.Params = .{ .rows = rows, .x = off_dn_ref, .xs = down_m, .y = off_dn_ref, .ys = down_m, .n = down_m, .m = low_w, .heads = streams };
        try gpu.dispatch(ctx, "mk_hyper_low_gate", &.{ab}, &pd_g, @as(usize, rows) * down_m, 256);

        var pd_f1 = pd_lin;
        pd_f1.rows = 1;
        pd_f1.y = off_dn_fus1;
        pd_f1.pad_k = low_w;
        pd_f1.heads = streams;
        try gpu.dispatch(ctx, "mk_q4_g64_hyper_down_gate_r1", &.{ u_dn.buf, u_dn.buf, u_dn.buf, ab }, &pd_f1, @as(usize, down_m) * 128, 128);

        var pd_fn = pd_lin;
        pd_fn.y = off_dn_fusN;
        pd_fn.pad_k = low_w;
        pd_fn.heads = streams;
        try gpu.dispatch(ctx, "mk_q4_g64_verify_sk4_fast", &.{ u_dn.buf, u_dn.buf, u_dn.buf, ab }, &pd_fn, @as(usize, down_m) * 128, 128);

        var pd8k_lin: gpu.Params = .{ .w = u_dn8k.w, .s = u_dn8k.s, .b = u_dn8k.b, .rows = rows, .x = off_x_dn8k, .xs = 8192, .y = off_dn8k_ref, .ys = down_m, .n = 8192, .m = down_m, .bits = 4, .group = 64, .sdtype = 2, .bdtype = 2 };
        try gpu.dispatch(ctx, "mk_mlx_q4_g64_verify_r1", &.{ u_dn8k.buf, u_dn8k.buf, u_dn8k.buf, ab }, &pd8k_lin, @as(usize, down_m) * 32, 128);
        var pd8k_g: gpu.Params = .{ .rows = rows, .x = off_dn8k_ref, .xs = down_m, .y = off_dn8k_ref, .ys = down_m, .n = down_m, .m = low_w, .heads = streams };
        try gpu.dispatch(ctx, "mk_hyper_low_gate", &.{ab}, &pd8k_g, @as(usize, rows) * down_m, 256);

        var pd8k_sk8 = pd8k_lin;
        pd8k_sk8.y = off_dn8k_sk8;
        pd8k_sk8.pad_k = low_w;
        pd8k_sk8.heads = streams;
        try gpu.dispatch(ctx, "mk_q4_g64_verify_sk8_k8192", &.{ u_dn8k.buf, u_dn8k.buf, u_dn8k.buf, ab }, &pd8k_sk8, @as(usize, down_m) * 256, 256);

        // up + mix (T=1 & T=rows)
        var pu_lin: gpu.Params = .{ .w = u_up.w, .s = u_up.s, .b = u_up.b, .rows = rows, .x = off_x_up, .xs = low_w, .y = off_gate, .ys = hc_dim, .n = low_w, .m = hc_dim, .bits = 4, .group = 64, .sdtype = 2, .bdtype = 2 };
        try gpu.dispatch(ctx, "mk_mlx_q4_g64_verify_r1", &.{ u_up.buf, u_up.buf, u_up.buf, ab }, &pu_lin, @as(usize, hc_dim) * 32, 128);
        var pu_mix: gpu.Params = .{ .rows = rows, .x = off_hcn, .xs = hc_dim, .y = off_gate, .ys = hc_dim, .z = off_mix_ref, .zs = H, .n = H, .heads = streams };
        try gpu.dispatch(ctx, "mk_hyper_mix_vec4", &.{ab}, &pu_mix, @as(usize, rows) * (H / 4), 256);

        var pu_r1: gpu.Params = .{ .w = u_up.w, .s = u_up.s, .b = u_up.b, .rows = 1, .x = off_x_up, .xs = low_w, .z = off_hcn, .zs = hc_dim, .y = off_mix_r1, .ys = H, .n = low_w, .m = H, .heads = streams, .bits = 4, .group = 64, .sdtype = 2, .bdtype = 2 };
        try gpu.dispatch(ctx, "mk_q4_g64_hyper_up_mix_r1", &.{ u_up.buf, u_up.buf, u_up.buf, ab }, &pu_r1, ((@as(usize, H) + 3) / 4) * 128, 128);
        var pu_mma = pu_r1;
        pu_mma.rows = rows;
        pu_mma.y = off_mix_mma;
        try gpu.dispatch(ctx, "mk_q4_g64_hyper_up_mix_mma", &.{ u_up.buf, u_up.buf, u_up.buf, ab }, &pu_mma, ((@as(usize, H) + 15) / 16) * 128, 128);

        // combine + rmsnorm_per_group (+3B odd weight + MK_ROUND_BF16 | MK_ROUND_OUT)
        const tg = gpu.normThreads(H);
        var pc_ref: gpu.Params = .{ .rows = rows, .x = off_br, .xs = H, .y = off_inj, .ys = streams, .z = off_st_ref, .zs = hc_dim, .n = H, .heads = streams };
        try gpu.dispatch(ctx, "mk_hyper_combine_vec4", &.{ab}, &pc_ref, @as(usize, rows) * (hc_dim / 4), 256);
        const rn_flags = gpu.flag_has_weight | gpu.flag_round_bf16 | gpu.flag_round_out;
        var pn_ref: gpu.Params = .{ .w = 3, .dtype = 2, .rows = rows, .x = off_st_ref, .xs = hc_dim, .y = off_hcn_ref, .ys = hc_dim, .n = H, .heads = streams, .eps = 1e-6, .flags = rn_flags };
        try gpu.dispatch(ctx, "mk_rmsnorm_per_group_vec", &.{ nw_buf, ab }, &pn_ref, @as(usize, rows) * streams * tg, tg);

        var pcn: gpu.Params = .{ .w = 3, .dtype = 2, .rows = rows, .x = off_br, .xs = H, .y = off_inj, .ys = streams, .z = off_st_fus, .zs = hc_dim, .every = off_hcn_fus, .pad_k = hc_dim, .n = H, .heads = streams, .eps = 1e-6, .flags = rn_flags };
        try gpu.dispatch(ctx, "mk_hyper_combine_rmsnorm_vec", &.{ nw_buf, ab }, &pcn, @as(usize, rows) * streams * tg, tg);

        // 4-op shared_gate_add + hyper_combine + rmsnorm_per_group -> mk_qwen4_shared_combine_rmsnorm_vec
        var psg_ref: gpu.Params = .{ .rows = rows, .x = off_other, .xs = H, .y = off_sh_out, .ys = H, .z = off_sh_scalar, .zs = 1, .every = off_sc_br, .pad_k = H, .n = H / 4 };
        try gpu.dispatch(ctx, "mk_qwen4_shared_gate_add", &.{ab}, &psg_ref, @as(usize, rows) * (H / 4), @min(@as(usize, rows) * (H / 4), 256));
        var psc_ref = pc_ref;
        psc_ref.x = off_sc_br;
        psc_ref.z = off_st_sc_ref;
        try gpu.dispatch(ctx, "mk_hyper_combine_vec4", &.{ab}, &psc_ref, @as(usize, rows) * (hc_dim / 4), 256);
        var psn_ref = pn_ref;
        psn_ref.x = off_st_sc_ref;
        psn_ref.y = off_hcn_sc_ref;
        try gpu.dispatch(ctx, "mk_rmsnorm_per_group_vec", &.{ nw_buf, ab }, &psn_ref, @as(usize, rows) * streams * tg, tg);

        var pscx: gpu.ParamsX = .{
            .p = .{ .w = 3, .dtype = 2, .rows = rows, .x = off_other, .xs = H, .y = off_inj, .ys = streams, .z = off_st_sc_fus, .zs = hc_dim, .every = off_hcn_sc_fus, .pad_k = hc_dim, .n = H, .heads = streams, .eps = 1e-6, .flags = rn_flags },
            .count = 2,
        };
        pscx.mat[0].y = off_sh_out;
        pscx.mat[0].ys = H;
        pscx.mat[1].y = off_sh_scalar;
        pscx.mat[1].ys = 1;
        try gpu.dispatch(ctx, "mk_qwen4_shared_combine_rmsnorm_vec", &.{ nw_buf, ab }, &pscx, @as(usize, rows) * streams * tg, tg);
        try ctx.finish();

        for (0..down_m) |c| try close(af[off_dn_ref + c], af[off_dn_fus1 + c], 2e-4);
        for (0..rows * down_m) |i| {
            try close(af[off_dn_ref + i], af[off_dn_fusN + i], 2e-4);
            try close(af[off_dn8k_ref + i], af[off_dn8k_sk8 + i], 3e-4);
        }
        for (0..H) |c| try close(af[off_mix_ref + c], af[off_mix_r1 + c], 2e-4);
        for (0..rows * H) |i| try close(af[off_mix_ref + i], af[off_mix_mma + i], 2e-4);
        for (0..rows * hc_dim) |i| {
            try close(af[off_st_ref + i], af[off_st_fus + i], 1e-6);
            try close(af[off_hcn_ref + i], af[off_hcn_fus + i], 1e-5);
            try close(af[off_st_sc_ref + i], af[off_st_sc_fus + i], 1e-6);
            try close(af[off_hcn_sc_ref + i], af[off_hcn_sc_fus + i], 1e-5);
        }
    }

    // 4. mk_bf16_verify_r1_sk4 (16B-aligned & +3B odd unaligned) + register topk softmax & group_routes
    {
        const rows: u32 = 6;
        const E: u32 = 256;
        const top_k: u32 = 8;
        const K_rt: u32 = 512;
        const M_rt: u32 = 259;

        const bw = try ctx.alloc((M_rt * K_rt) / 2 + 16);
        defer bw.deinit();
        const bw_bytes = std.mem.sliceAsBytes(bw.floats());
        @memset(bw_bytes, 0);
        for (0..M_rt * K_rt) |i| {
            const hbits = bf16(rand.floatNorm(f32) * 0.25);
            bw_bytes[3 + i * 2] = @truncate(hbits);
            bw_bytes[3 + i * 2 + 1] = @truncate(hbits >> 8);
        }

        const off_bx: usize = 0;
        const off_bref: usize = off_bx + rows * K_rt;
        const off_bsk: usize = off_bref + rows * M_rt;
        const off_rt_in: usize = off_bsk + rows * M_rt;
        const off_rt_ref: usize = off_rt_in + rows * E;
        const off_rt_grp: usize = off_rt_ref + rows * 2 * top_k;
        const ab_bf = try ctx.alloc(off_rt_grp + rows * 2 * top_k);
        defer ab_bf.deinit();
        const aff = ab_bf.floats();
        for (0..rows * K_rt) |i| aff[off_bx + i] = rand.floatNorm(f32) * 0.3;
        // Include exact ties to stress deterministic tie-break
        for (0..rows) |r| {
            for (0..E) |e| {
                aff[off_rt_in + r * E + e] = @as(f32, @floatFromInt((r * 37 + e) % 19)) * 0.1;
            }
        }

        // Write raw weight twice: once at offset 0 and once at +3B odd offset
        const gb_ref = try ctx.alloc(512);
        const gb_fus = try ctx.alloc(512);
        defer { gb_ref.deinit(); gb_fus.deinit(); }
        @memset(gb_ref.structs(u32), 0xaaaaaaaa);
        @memset(gb_fus.structs(u32), 0xaaaaaaaa);
        const bw_al = try ctx.alloc((M_rt * K_rt) / 2 + 16);
        defer bw_al.deinit();
        @memcpy(std.mem.sliceAsBytes(bw_al.floats())[0 .. M_rt * K_rt * 2], bw_bytes[3 .. 3 + M_rt * K_rt * 2]);
        for ([_]struct { buf: metal.Buffer, wo: u64 }{ .{ .buf = bw_al, .wo = 0 }, .{ .buf = bw, .wo = 3 } }) |tc| {
            const p_b: gpu.Params = .{ .w = tc.wo, .dtype = 2, .rows = rows, .x = off_bx, .xs = K_rt, .y = off_bref, .ys = M_rt, .n = K_rt, .m = M_rt, .flags = gpu.flag_round_bf16 };
            var p_bs = p_b;
            p_bs.y = off_bsk;
            try gpu.dispatch(ctx, "mk_bf16_verify_r1", &.{ tc.buf, ab_bf }, &p_b, @as(usize, M_rt) * 32, 128);
            try gpu.dispatch(ctx, "mk_bf16_verify_r1_sk4", &.{ tc.buf, ab_bf }, &p_bs, @as(usize, M_rt) * 128, 128);
            try ctx.finish();
            for (0..rows * M_rt) |i| try close(aff[off_bref + i], aff[off_bsk + i], 2e-4);
        }

        const p_r1: gpu.Params = .{ .rows = rows, .x = off_rt_in, .xs = E, .y = off_rt_ref, .ys = 2 * top_k, .n = E, .m = top_k };
        const p_g1: gpu.Params = .{ .rows = rows, .x = off_rt_ref, .xs = 2 * top_k, .heads = top_k, .dim = E };
        try gpu.dispatch(ctx, "mk_route_topk_softmax", &.{ab_bf}, &p_r1, @as(usize, rows) * 256, 256);
        try gpu.dispatch(ctx, "mk_mlx_moe_group_routes", &.{ ab_bf, gb_ref }, &p_g1, 256, 256);

        var p_rf = p_r1;
        p_rf.y = off_rt_grp;
        try gpu.dispatch(ctx, "mk_route_topk_softmax_group", &.{ ab_bf, gb_fus }, &p_rf, 256, 256);
        try ctx.finish();

        const au_bf = ab_bf.structs(u32);
        for (0..rows) |r| {
            // CPU exact tie-breaking reference verification
            var used: [E]bool = @splat(false);
            var cpu_v: [top_k]f32 = undefined;
            var cpu_i: [top_k]u32 = undefined;
            var mx: f32 = -std.math.inf(f32);
            for (0..top_k) |k| {
                var best_v: f32 = -std.math.inf(f32);
                var best_e: u32 = 0;
                for (0..E) |e| {
                    if (used[e]) continue;
                    const v = aff[off_rt_in + r * E + e];
                    if (v > best_v or (v == best_v and e < best_e)) {
                        best_v = v;
                        best_e = @intCast(e);
                    }
                }
                used[best_e] = true;
                cpu_v[k] = best_v;
                cpu_i[k] = best_e;
                mx = @max(mx, best_v);
            }
            var sum: f32 = 0;
            for (0..top_k) |k| sum += @exp(cpu_v[k] - mx);
            for (0..top_k) |k| {
                const cpu_w = @exp(cpu_v[k] - mx) / sum;
                try testing.expectEqual(cpu_i[k], au_bf[off_rt_ref + r * 2 * top_k + k]);
                try testing.expectEqual(cpu_i[k], au_bf[off_rt_grp + r * 2 * top_k + k]);
                try close(cpu_w, aff[off_rt_ref + r * 2 * top_k + top_k + k], 1e-6);
                try close(cpu_w, aff[off_rt_grp + r * 2 * top_k + top_k + k], 1e-6);
            }
        }
        const uc = gb_ref.structs(u32)[0];
        try testing.expectEqual(uc, gb_fus.structs(u32)[0]);
        for (0..uc) |i| {
            try testing.expectEqual(gb_ref.structs(u32)[1 + i], gb_fus.structs(u32)[1 + i]);
            try testing.expectEqual(gb_ref.structs(u32)[129 + i], gb_fus.structs(u32)[129 + i]);
        }
        try testing.expectEqual(gb_ref.structs(u32)[129 + uc], gb_fus.structs(u32)[129 + uc]);
        const valid = gb_ref.structs(u32)[129 + uc];
        for (0..valid) |i| try testing.expectEqual(gb_ref.structs(u32)[258 + i], gb_fus.structs(u32)[258 + i]);
    }

    // 5. mk_mlx_moe_gate_up_q4_fast_r2 (T=1), grouped_v2 & down_grouped_v2 (b_cnt=1,2,3,5,6; +15B odd unaligned)
    {
        const E: u32 = 6;
        const top_k: u32 = 4;
        const rows: u32 = 6;
        const H_in: u32 = 2048;
        const inter_g: u32 = 70;
        const k_dn: u32 = 512;
        const H_out: u32 = 260;

        const qg = try quantize(ctx, a, &prng, E * inter_g, H_in, 64);
        const qu = try quantize(ctx, a, &prng, E * inter_g, H_in, 64);
        const qd = try quantize(ctx, a, &prng, E * H_out, k_dn, 64);
        defer for ([_]Quant{ qg, qu, qd }) |q| {
            a.free(q.dense); q.w.deinit(); q.s.deinit(); q.b.deinit();
        };

        const Unal = struct { buf: metal.Buffer, w: u64, s: u64, b: u64 };
        const makeUnaligned = struct {
            fn make(mctx: metal.Context, q: Quant) !Unal {
                const wb = std.mem.sliceAsBytes(q.w.floats());
                const sb = std.mem.sliceAsBytes(q.s.floats());
                const bb = std.mem.sliceAsBytes(q.b.floats());
                const buf = try mctx.alloc((wb.len + sb.len + bb.len + 64) / 4);
                const dst = std.mem.sliceAsBytes(buf.floats());
                @memset(dst, 0);
                const wo: u64 = 15;
                const so: u64 = wo + wb.len + 13;
                const bo: u64 = so + sb.len + 11;
                @memcpy(dst[wo..][0..wb.len], wb);
                @memcpy(dst[so..][0..sb.len], sb);
                @memcpy(dst[bo..][0..bb.len], bb);
                return .{ .buf = buf, .w = wo, .s = so, .b = bo };
            }
        }.make;
        const ug = try makeUnaligned(ctx, qg);
        const uu = try makeUnaligned(ctx, qu);
        const ud = try makeUnaligned(ctx, qd);
        defer for ([_]Unal{ ug, uu, ud }) |u| u.buf.deinit();

        const x_off: usize = 0;
        const r_off: usize = rows * H_in;
        const gu_ref: usize = r_off + rows * 2 * top_k;
        const gu_v2: usize = gu_ref + rows * top_k * inter_g;
        const gu_r1: usize = gu_v2 + rows * top_k * inter_g;
        const dn_in: usize = gu_r1 + top_k * inter_g;
        const ab = try ctx.alloc(dn_in + rows * top_k * k_dn);
        defer ab.deinit();
        const af = ab.floats();
        const au = ab.structs(u32);
        for (0..rows * H_in) |i| af[x_off + i] = rand.floatNorm(f32) * 0.25;
        for (0..rows * top_k * k_dn) |i| af[dn_in + i] = rand.floatNorm(f32) * 0.25;

        const pat2 = [rows][top_k]u32{
            .{ 0, 2, 4, 5 },
            .{ 0, 1, 2, 5 },
            .{ 0, 2, 3, 4 },
            .{ 1, 2, 4, 5 },
            .{ 2, 4, 5, 0 },
            .{ 2, 4, 5, 0 },
        };
        for (0..rows) |r| {
            for (0..top_k) |k| {
                au[r_off + r * 2 * top_k + k] = pat2[r][k];
                af[r_off + r * 2 * top_k + top_k + k] = 0.25;
            }
        }

        const gb = try ctx.alloc(512);
        const tmp_ref = try ctx.alloc(rows * top_k * H_out);
        const tmp_v2 = try ctx.alloc(rows * top_k * H_out);
        defer { gb.deinit(); tmp_ref.deinit(); tmp_v2.deinit(); }
        var gp: gpu.Params = .{ .rows = rows, .x = r_off, .xs = 2 * top_k, .heads = top_k, .dim = E };
        try gpu.dispatch(ctx, "mk_mlx_moe_group_routes", &.{ ab, gb }, &gp, 256, 256);

        var gux_ref: gpu.ParamsX = .{
            .p = .{ .rows = rows, .x = x_off, .xs = H_in, .y = gu_ref, .ys = top_k * inter_g, .z = r_off, .zs = 2 * top_k, .n = H_in, .m = inter_g, .heads = top_k, .dim = E, .bits = 4, .group = 64 },
        };
        gux_ref.mat[0] = .{ .w = ug.w, .s = ug.s, .b = ug.b, .m = inter_g, .sdtype = 2, .bdtype = 2 };
        gux_ref.mat[1] = .{ .w = uu.w, .s = uu.s, .b = uu.b, .m = inter_g, .sdtype = 2, .bdtype = 2 };
        var gux_v2 = gux_ref;
        gux_v2.p.y = gu_v2;
        var gux_r1 = gux_ref;
        gux_r1.p.rows = 1;
        gux_r1.p.y = gu_r1;
        try gpu.dispatch(ctx, "mk_mlx_moe_gate_up_q4_grouped", &.{ ug.buf, ug.buf, ug.buf, uu.buf, uu.buf, uu.buf, ab, gb }, &gux_ref, rows * top_k * ((inter_g + 1) / 2) * 32, 128);
        try gpu.dispatch(ctx, "mk_mlx_moe_gate_up_q4_grouped_v2", &.{ ug.buf, ug.buf, ug.buf, uu.buf, uu.buf, uu.buf, ab, gb }, &gux_v2, rows * top_k * ((inter_g + 7) / 8) * 128, 128);
        try gpu.dispatch(ctx, "mk_mlx_moe_gate_up_q4_fast_r2", &.{ ug.buf, ug.buf, ug.buf, uu.buf, uu.buf, uu.buf, ab }, &gux_r1, top_k * ((inter_g + 1) / 2) * 32, 128);

        const dnp: gpu.Params = .{
            .w = ud.w, .s = ud.s, .b = ud.b,
            .rows = rows, .x = dn_in, .xs = top_k * k_dn, .z = r_off, .zs = 2 * top_k,
            .n = k_dn, .m = H_out, .heads = top_k, .dim = E, .bits = 4, .group = 64, .sdtype = 2, .bdtype = 2,
        };
        try gpu.dispatch(ctx, "mk_mlx_moe_down_q4_grouped", &.{ ud.buf, ud.buf, ud.buf, ab, gb, tmp_ref }, &dnp, rows * top_k * ((H_out + 3) / 4) * 32, 128);
        try gpu.dispatch(ctx, "mk_mlx_moe_down_q4_grouped_v2", &.{ ud.buf, ud.buf, ud.buf, ab, gb, tmp_v2 }, &dnp, rows * top_k * ((H_out + 15) / 16) * 128, 128);
        try ctx.finish();

        for (0..rows * top_k * inter_g) |i| try close(af[gu_ref + i], af[gu_v2 + i], 2e-4);
        for (0..top_k * inter_g) |i| try close(af[gu_ref + i], af[gu_r1 + i], 2e-4);
        for (0..rows * top_k * H_out) |i| try close(tmp_ref.floats()[i], tmp_v2.floats()[i], 2e-4);
    }

    // 6. mk_gdn_verify_tape_v2 vs mk_gdn_verify_tape (state, tape_curr, and arena out)
    {
        const kh: u32 = 4;
        const vh: u32 = 8;
        const dim: u32 = 128;
        const vdim: u32 = 32;
        const kdim = kh * dim;
        const val_dim = vh * vdim;
        const conv_dim = 2 * kdim + val_dim;
        const rows: u32 = 6;
        const taps: u32 = 3;
        const tape_stride: u32 = ((kdim + val_dim + 2 * vh + 3) / 4) * 4;

        const a_log = try ctx.alloc(vh);
        const dt_bias = try ctx.alloc(vh);
        const s_ref = try ctx.alloc(vh * vdim * dim);
        const s_v2 = try ctx.alloc(vh * vdim * dim);
        const t_prev = try ctx.alloc(taps * tape_stride);
        const t_ref = try ctx.alloc(rows * tape_stride);
        const t_v2 = try ctx.alloc(rows * tape_stride);
        defer for ([_]metal.Buffer{ a_log, dt_bias, s_ref, s_v2, t_prev, t_ref, t_v2 }) |b| b.deinit();

        for (0..vh) |i| {
            a_log.floats()[i] = -1.0 + 0.5 * rand.float(f32);
            dt_bias.floats()[i] = 0.2 * rand.floatNorm(f32);
        }
        for (0..vh * vdim * dim) |i| {
            const v = rand.floatNorm(f32) * 0.2;
            s_ref.floats()[i] = v;
            s_v2.floats()[i] = v;
        }
        for (0..taps * tape_stride) |i| t_prev.floats()[i] = rand.floatNorm(f32) * 0.15;
        @memset(t_ref.floats(), 0);
        @memset(t_v2.floats(), 0);

        const off_qkv: usize = 0;
        const off_a: usize = off_qkv + rows * conv_dim;
        const off_b: usize = off_a + rows * vh;
        const off_o_ref: usize = off_b + rows * vh;
        const off_o_v2: usize = off_o_ref + rows * val_dim;
        const ab = try ctx.alloc(off_o_v2 + rows * val_dim);
        defer ab.deinit();
        const af = ab.floats();
        for (0..rows * conv_dim) |i| af[off_qkv + i] = rand.floatNorm(f32) * 0.3;
        for (0..rows * vh) |i| {
            af[off_a + i] = rand.floatNorm(f32) * 0.5;
            af[off_b + i] = rand.floatNorm(f32) * 0.5;
        }

        const p1: gpu.Params = .{
            .dtype = 0, .sdtype = 0, .rows = rows, .taps = taps, .capacity = tape_stride,
            .x = off_qkv, .xs = conv_dim, .y = off_a, .ys = vh, .z = off_b, .zs = vh,
            .every = off_o_ref, .pad_k = val_dim,
            .kv_heads = kh, .heads = vh, .dim = dim, .m = vdim, .eps = 1e-6,
        };
        var p2 = p1;
        p2.every = off_o_v2;
        try gpu.dispatch(ctx, "mk_gdn_verify_tape", &.{ a_log, dt_bias, ab, s_ref, t_prev, t_ref }, &p1, @as(usize, vh) * vdim * 32, 128);
        try gpu.dispatch(ctx, "mk_gdn_verify_tape_v2", &.{ a_log, dt_bias, ab, s_v2, t_prev, t_v2 }, &p2, @as(usize, vh) * (vdim / 4) * 32, 128);
        try ctx.finish();

        for (0..rows * val_dim) |i| try close(af[off_o_ref + i], af[off_o_v2 + i], 1e-5);
        for (0..vh * vdim * dim) |i| try close(s_ref.floats()[i], s_v2.floats()[i], 1e-5);
        for (0..rows * tape_stride) |i| try close(t_ref.floats()[i], t_v2.floats()[i], 1e-5);
    }
}

test "Wave 4 half-MMA, split-bucket MoE, 5-op MoE reduce+shared+combine+norm, and draft half-MMA match references" {
    const a = testing.allocator;
    const ctx = try gpu.open();
    defer ctx.deinit();
    var prng = std.Random.DefaultPrng.init(0x77A4_E401);
    const rand = prng.random();

    // 1. Half-MMA single linear (bn64, sk8_bn8 plain, sk8_bn8 hyper_low_gate, draft half_mma_bn64; aligned & odd +13B/+15B)
    {
        const Spec = struct { name: [:0]const u8, ref_name: [:0]const u8, n: u32, m: u32, rows: u32, grid_tg: usize, tg: usize, is_df: bool, shift_b: u64, pad_k: u32 = 0, heads: u32 = 0 };
        const specs = [_]Spec{
            .{ .name = "mk_q4_g64_half_mma_bn64", .ref_name = "mk_mlx_q4_g64_verify_r1", .n = 512, .m = 259, .rows = 6, .grid_tg = (259 + 63) / 64, .tg = 128, .is_df = false, .shift_b = 0 },
            .{ .name = "mk_q4_g64_half_mma_bn64", .ref_name = "mk_mlx_q4_g64_verify_r1", .n = 512, .m = 259, .rows = 8, .grid_tg = (259 + 63) / 64, .tg = 128, .is_df = false, .shift_b = 13 },
            .{ .name = "mk_q4_g64_half_mma_sk8_bn8", .ref_name = "mk_mlx_q4_g64_verify_r1", .n = 512, .m = 259, .rows = 6, .grid_tg = (259 + 7) / 8, .tg = 256, .is_df = false, .shift_b = 0 },
            .{ .name = "mk_q4_g64_half_mma_sk8_bn8", .ref_name = "mk_mlx_q4_g64_verify_r1", .n = 512, .m = 259, .rows = 6, .grid_tg = (259 + 7) / 8, .tg = 256, .is_df = false, .shift_b = 13 },
            .{ .name = "mk_q4_g64_half_mma_sk8_bn8", .ref_name = "mk_mlx_q4_g64_verify_r1", .n = 8192, .m = 260, .rows = 6, .grid_tg = (260 + 7) / 8, .tg = 256, .is_df = false, .shift_b = 15, .pad_k = 256, .heads = 4 },
            .{ .name = "df_mlx_q4_g64_half_mma_bn64", .ref_name = "df_mlx_q4_g64_s1_m8n16", .n = 512, .m = 259, .rows = 6, .grid_tg = (259 + 63) / 64, .tg = 128, .is_df = true, .shift_b = 0 },
            .{ .name = "df_mlx_q4_g64_half_mma_bn64", .ref_name = "df_mlx_q4_g64_s1_m8n16", .n = 512, .m = 259, .rows = 6, .grid_tg = (259 + 63) / 64, .tg = 128, .is_df = true, .shift_b = 13 },
        };
        for (specs) |sp| {
            const q = try quantize(ctx, a, &prng, sp.m, sp.n, 64);
            defer {
                a.free(q.dense);
                q.w.deinit();
                q.s.deinit();
                q.b.deinit();
            }
            const w_bytes = std.mem.sliceAsBytes(q.w.floats()).len;
            const s_bytes = std.mem.sliceAsBytes(q.s.floats()).len;
            const packed_q = try ctx.alloc((w_bytes + s_bytes * 2 + 128) / 4);
            defer packed_q.deinit();
            const pb = std.mem.sliceAsBytes(packed_q.floats());
            @memset(pb, 0);
            const w_off: u64 = sp.shift_b;
            const s_off: u64 = w_off + w_bytes + sp.shift_b;
            const b_off: u64 = s_off + s_bytes + sp.shift_b;
            @memcpy(pb[w_off..][0..w_bytes], std.mem.sliceAsBytes(q.w.floats()));
            @memcpy(pb[s_off..][0..s_bytes], std.mem.sliceAsBytes(q.s.floats()));
            @memcpy(pb[b_off..][0..s_bytes], std.mem.sliceAsBytes(q.b.floats()));

            const xs = sp.n + 4;
            const ys = sp.m + 4;
            const src_buf = try ctx.alloc(sp.rows * xs);
            const dst_ref = try ctx.alloc(sp.rows * ys);
            const dst_new = try ctx.alloc(sp.rows * ys);
            defer {
                src_buf.deinit();
                dst_ref.deinit();
                dst_new.deinit();
            }
            @memset(src_buf.floats(), 0);
            const x_scale: f32 = if (sp.n >= 4096) 0.12 else 0.30;
            for (0..sp.rows) |r| {
                for (0..sp.n) |c| src_buf.floats()[r * xs + c] = rand.floatNorm(f32) * x_scale;
            }

            const flags_list = [_]u32{ 0, gpu.flag_round_bf16, gpu.flag_round_bf16 | gpu.flag_round_out };
            for (flags_list) |fl| {
                @memset(dst_ref.floats(), -99.0);
                @memset(dst_new.floats(), -99.0);
                const p_ref: gpu.Params = .{
                    .w = w_off, .s = s_off, .b = b_off,
                    .rows = sp.rows, .x = 0, .xs = xs, .y = 0, .ys = ys,
                    .n = sp.n, .m = sp.m, .bits = 4, .group = 64, .sdtype = 2, .bdtype = 2, .flags = if (sp.pad_k != 0) (fl & ~gpu.flag_round_out) else fl,
                };
                var p_new = p_ref;
                p_new.pad_k = sp.pad_k;
                p_new.heads = sp.heads;
                p_new.flags = fl;
                if (sp.is_df) {
                    const ref_tiles = (sp.m + 15) / 16;
                    try gpu.dispatch(ctx, sp.ref_name, &.{ src_buf, packed_q, packed_q, packed_q, dst_ref }, &p_ref, ref_tiles * 32, 32);
                    try gpu.dispatch(ctx, sp.name, &.{ src_buf, packed_q, packed_q, packed_q, dst_new }, &p_new, sp.grid_tg * sp.tg, sp.tg);
                    try ctx.finish();
                } else {
                    const ab = try ctx.alloc(sp.rows * xs + 2 * sp.rows * ys);
                    defer ab.deinit();
                    @memcpy(ab.floats()[0 .. sp.rows * xs], src_buf.floats());
                    var p_r = p_ref;
                    p_r.y = sp.rows * xs;
                    var p_n = p_new;
                    p_n.y = p_r.y + sp.rows * ys;
                    try gpu.dispatch(ctx, sp.ref_name, &.{ packed_q, packed_q, packed_q, ab }, &p_r, @as(usize, sp.m) * 32, 128);
                    if (sp.pad_k != 0) {
                        var p_g: gpu.Params = .{ .rows = sp.rows, .x = p_r.y, .xs = ys, .y = p_r.y, .ys = ys, .n = sp.m, .m = sp.pad_k, .heads = sp.heads, .flags = (fl & gpu.flag_round_out) };
                        try gpu.dispatch(ctx, "mk_hyper_low_gate", &.{ab}, &p_g, @as(usize, sp.rows) * sp.m, 256);
                    }
                    try gpu.dispatch(ctx, sp.name, &.{ packed_q, packed_q, packed_q, ab }, &p_n, sp.grid_tg * sp.tg, sp.tg);
                    try ctx.finish();
                    @memcpy(dst_ref.floats(), ab.floats()[p_r.y .. p_r.y + sp.rows * ys]);
                    @memcpy(dst_new.floats(), ab.floats()[p_n.y .. p_n.y + sp.rows * ys]);
                }
                for (0..sp.rows) |r| {
                    for (0..sp.m) |c| {
                        const rv = dst_ref.floats()[r * ys + c];
                        const nv = dst_new.floats()[r * ys + c];
                        if ((fl & gpu.flag_round_out) != 0) {
                            try testing.expectEqual(@as(u16, 0), @as(u16, @truncate(@as(u32, @bitCast(nv)))));
                        }
                        const allowed = @max(@as(f32, 2.5e-2), @abs(rv) * 3.0e-2);
                        try close(rv, nv, allowed);
                    }
                }
            }
        }
    }

    // 2. mk_q4_g64_half_mma_multi_bn64, mk_q4_g64_half_mma_glu_sk8_bn8, and mk_q4_g64_hyper_up_mix_half_4s (+15B/+0B)
    {
        const n: u32 = 512;
        const rows: u32 = 6;
        const m0: u32 = 17;
        const m1: u32 = 261;
        const glu_m: u32 = 260;
        const streams: u32 = 4;
        const low_w: u32 = 256;
        const H_mix: u32 = 260;
        const hc_dim: u32 = streams * H_mix;

        const q0 = try quantize(ctx, a, &prng, m0, n, 64);
        const q1 = try quantize(ctx, a, &prng, m1, n, 64);
        const qg = try quantize(ctx, a, &prng, glu_m, n, 64);
        const qu = try quantize(ctx, a, &prng, glu_m, n, 64);
        const qup = try quantize(ctx, a, &prng, hc_dim, low_w, 64);
        defer for ([_]Quant{ q0, q1, qg, qu, qup }) |q| {
            a.free(q.dense);
            q.w.deinit();
            q.s.deinit();
            q.b.deinit();
        };

        var total_bytes: usize = 512;
        for ([_]Quant{ q0, q1, qg, qu, qup }) |q| {
            total_bytes += std.mem.sliceAsBytes(q.w.floats()).len + std.mem.sliceAsBytes(q.s.floats()).len * 2 + 64;
        }
        const shared_q = try ctx.alloc((total_bytes + 3) / 4);
        defer shared_q.deinit();
        const sb_bytes = std.mem.sliceAsBytes(shared_q.floats());
        @memset(sb_bytes, 0);
        const Slice = struct { w: u64, s: u64, b: u64 };
        var slices: [5]Slice = undefined;
        var cursor: u64 = 15;
        for ([_]Quant{ q0, q1, qg, qu, qup }, 0..) |q, idx| {
            const wb = std.mem.sliceAsBytes(q.w.floats());
            const sbb = std.mem.sliceAsBytes(q.s.floats());
            const bbb = std.mem.sliceAsBytes(q.b.floats());
            slices[idx].w = cursor;
            @memcpy(sb_bytes[cursor..][0..wb.len], wb);
            cursor += wb.len + 13;
            slices[idx].s = cursor;
            @memcpy(sb_bytes[cursor..][0..sbb.len], sbb);
            cursor += sbb.len + 11;
            slices[idx].b = cursor;
            @memcpy(sb_bytes[cursor..][0..bbb.len], bbb);
            cursor += bbb.len + 15;
        }

        const xs = n;
        const ys = 264;
        const y_m0_ref = rows * xs;
        const y_m1_ref = y_m0_ref + rows * ys;
        const y_m0_new = y_m1_ref + rows * ys;
        const y_m1_new = y_m0_new + rows * ys;
        const y_glu_ref = y_m1_new + rows * ys;
        const y_glu_new = y_glu_ref + rows * ys;
        const x_up_off = y_glu_new + rows * ys;
        const hcn_off = x_up_off + rows * low_w;
        const gate_off = hcn_off + rows * hc_dim;
        const mix_ref = gate_off + rows * hc_dim;
        const mix_new = mix_ref + rows * H_mix;
        const ab = try ctx.alloc(mix_new + rows * H_mix);
        defer ab.deinit();
        const af = ab.floats();
        for (0..rows * xs) |i| af[i] = rand.floatNorm(f32) * 0.3;
        for (0..rows * low_w) |i| af[x_up_off + i] = rand.floatNorm(f32) * 0.25;
        for (0..rows * hc_dim) |i| af[hcn_off + i] = rand.floatNorm(f32) * 0.4;

        const flags = gpu.flag_round_bf16 | gpu.flag_round_out;
        var mx_ref: gpu.ParamsX = .{ .p = .{ .rows = rows, .x = 0, .xs = xs, .n = n, .group = 64, .flags = flags }, .count = 2 };
        mx_ref.mat[0] = .{ .w = slices[0].w, .s = slices[0].s, .b = slices[0].b, .m = m0, .y = y_m0_ref, .ys = ys, .sdtype = 2, .bdtype = 2 };
        mx_ref.mat[1] = .{ .w = slices[1].w, .s = slices[1].s, .b = slices[1].b, .m = m1, .y = y_m1_ref, .ys = ys, .sdtype = 2, .bdtype = 2 };
        var mx_new = mx_ref;
        mx_new.mat[0].y = y_m0_new;
        mx_new.mat[1].y = y_m1_new;
        try gpu.dispatch(ctx, "mk_mlx_q4_g64_multi_s1_m8n16", &.{ shared_q, ab }, &mx_ref, (((m0 + 15) / 16) + ((m1 + 15) / 16)) * 32, 32);
        try gpu.dispatch(ctx, "mk_q4_g64_half_mma_multi_bn64", &.{ shared_q, ab }, &mx_new, (((m0 + 63) / 64) + ((m1 + 63) / 64)) * 128, 128);

        var gx_ref: gpu.ParamsX = .{ .p = .{ .rows = rows, .x = 0, .xs = xs, .y = y_glu_ref, .ys = ys, .n = n, .m = glu_m, .group = 64, .flags = flags }, .count = 2, .act_a = 1, .act_b = 0, .kind = 1 };
        gx_ref.mat[0] = .{ .w = slices[2].w, .s = slices[2].s, .b = slices[2].b, .m = glu_m, .y = y_glu_ref, .ys = ys, .sdtype = 2, .bdtype = 2 };
        gx_ref.mat[1] = .{ .w = slices[3].w, .s = slices[3].s, .b = slices[3].b, .m = glu_m, .y = y_glu_ref, .ys = ys, .sdtype = 2, .bdtype = 2 };
        var gx_new = gx_ref;
        gx_new.p.y = y_glu_new;
        try gpu.dispatch(ctx, "mk_mlx_q4_g64_glu_verify_r1", &.{ shared_q, ab }, &gx_ref, @as(usize, glu_m) * 32, 128);
        try gpu.dispatch(ctx, "mk_q4_g64_half_mma_glu_sk8_bn8", &.{ shared_q, ab }, &gx_new, ((@as(usize, glu_m) + 7) / 8) * 256, 256);

        var pu_lin: gpu.Params = .{ .w = slices[4].w, .s = slices[4].s, .b = slices[4].b, .rows = rows, .x = x_up_off, .xs = low_w, .y = gate_off, .ys = hc_dim, .n = low_w, .m = hc_dim, .bits = 4, .group = 64, .sdtype = 2, .bdtype = 2, .flags = gpu.flag_round_bf16 };
        try gpu.dispatch(ctx, "mk_mlx_q4_g64_verify_r1", &.{ shared_q, shared_q, shared_q, ab }, &pu_lin, @as(usize, hc_dim) * 32, 128);
        var pu_mix: gpu.Params = .{ .rows = rows, .x = hcn_off, .xs = hc_dim, .y = gate_off, .ys = hc_dim, .z = mix_ref, .zs = H_mix, .n = H_mix, .heads = streams, .flags = gpu.flag_round_out };
        try gpu.dispatch(ctx, "mk_hyper_mix_vec4", &.{ab}, &pu_mix, @as(usize, rows) * (H_mix / 4), 256);
        var pu_4s: gpu.Params = .{ .w = slices[4].w, .s = slices[4].s, .b = slices[4].b, .rows = rows, .x = x_up_off, .xs = low_w, .z = hcn_off, .zs = hc_dim, .y = mix_new, .ys = H_mix, .n = low_w, .m = H_mix, .heads = streams, .bits = 4, .group = 64, .sdtype = 2, .bdtype = 2, .flags = flags };
        try gpu.dispatch(ctx, "mk_q4_g64_hyper_up_mix_half_4s", &.{ shared_q, shared_q, shared_q, ab }, &pu_4s, ((@as(usize, H_mix) + 7) / 8) * 128, 128);
        try ctx.finish();

        for (0..rows) |r| {
            for (0..m0) |c| {
                const rv = af[y_m0_ref + r * ys + c];
                const nv = af[y_m0_new + r * ys + c];
                try testing.expectEqual(@as(u16, 0), @as(u16, @truncate(@as(u32, @bitCast(nv)))));
                try close(rv, nv, @max(@as(f32, 2.5e-2), @abs(rv) * 3.0e-2));
            }
            for (0..m1) |c| {
                const rv = af[y_m1_ref + r * ys + c];
                const nv = af[y_m1_new + r * ys + c];
                try testing.expectEqual(@as(u16, 0), @as(u16, @truncate(@as(u32, @bitCast(nv)))));
                try close(rv, nv, @max(@as(f32, 2.5e-2), @abs(rv) * 3.0e-2));
            }
            for (0..glu_m) |c| {
                const rv = af[y_glu_ref + r * ys + c];
                const nv = af[y_glu_new + r * ys + c];
                try testing.expectEqual(@as(u16, 0), @as(u16, @truncate(@as(u32, @bitCast(nv)))));
                try close(rv, nv, @max(@as(f32, 2.5e-2), @abs(rv) * 3.0e-2));
            }
            for (0..H_mix) |c| {
                const rv = af[mix_ref + r * H_mix + c];
                const nv = af[mix_new + r * H_mix + c];
                try testing.expectEqual(@as(u16, 0), @as(u16, @truncate(@as(u32, @bitCast(nv)))));
                try close(rv, nv, @max(@as(f32, 2.5e-2), @abs(rv) * 3.0e-2));
            }
        }
    }

    // 3. Parallel 2-bucket router + grouping + split MoE (g1_lean + gm_half) + 5-op fused moe_reduce_shared_combine_norm
    {
        const rows: u32 = 6;
        const E_rt: u32 = 256;
        const top_k: u32 = 8;
        const off_rt_in: usize = 0;
        const off_rt_ref: usize = off_rt_in + rows * E_rt;
        const off_rt_sp: usize = off_rt_ref + rows * 2 * top_k;
        const ab_rt = try ctx.alloc(off_rt_sp + rows * 2 * top_k);
        const gb_rt = try ctx.alloc(1024);
        const gb_gr = try ctx.alloc(1024);
        defer {
            ab_rt.deinit();
            gb_rt.deinit();
            gb_gr.deinit();
        }
        const afr = ab_rt.floats();
        const aur = ab_rt.structs(u32);
        for (0..rows) |r| {
            for (0..E_rt) |e| afr[off_rt_in + r * E_rt + e] = @as(f32, @floatFromInt((r * 23 + e) % 17)) * 0.12;
            // Ensure a mix of shared experts across rows (Bucket M) and unique per-row experts (Bucket 1)
            afr[off_rt_in + r * E_rt + 7] = 9.0;
            afr[off_rt_in + r * E_rt + 250 + r] = 8.5;
        }
        const p_rref: gpu.Params = .{ .rows = rows, .x = off_rt_in, .xs = E_rt, .y = off_rt_ref, .ys = 2 * top_k, .n = E_rt, .m = top_k };
        var p_rsp = p_rref;
        p_rsp.y = off_rt_sp;
        const p_rgrp: gpu.Params = .{ .rows = rows, .x = off_rt_ref, .xs = 2 * top_k, .heads = top_k, .dim = E_rt };
        try gpu.dispatch(ctx, "mk_route_topk_softmax", &.{ab_rt}, &p_rref, @as(usize, rows) * 256, 256);
        try gpu.dispatch(ctx, "mk_route_topk_softmax_split", &.{ ab_rt, gb_rt }, &p_rsp, 256, 256);
        try gpu.dispatch(ctx, "mk_mlx_moe_group_routes_split", &.{ ab_rt, gb_gr }, &p_rgrp, 256, 256);
        try ctx.finish();

        for (0..rows) |r| {
            for (0..top_k) |k| {
                try testing.expectEqual(aur[off_rt_ref + r * 2 * top_k + k], aur[off_rt_sp + r * 2 * top_k + k]);
                try close(afr[off_rt_ref + r * 2 * top_k + top_k + k], afr[off_rt_sp + r * 2 * top_k + top_k + k], 1e-6);
            }
        }
        const gr = gb_rt.structs(u32);
        const gg = gb_gr.structs(u32);
        const c1 = gr[0];
        const cm = gr[258];
        try testing.expect(c1 > 0 and cm > 0);
        try testing.expectEqual(c1, gg[0]);
        try testing.expectEqual(cm, gg[258]);
        var counts_cpu: [E_rt]u32 = @splat(0);
        for (0..rows) |r| for (0..top_k) |k| {
            counts_cpu[aur[off_rt_ref + r * 2 * top_k + k]] += 1;
        };
        var total_pairs: usize = 0;
        var prev_e: i32 = -1;
        for (0..c1) |ui| {
            const eid = gr[1 + ui];
            try testing.expect(eid < E_rt and @as(i32, @intCast(eid)) > prev_e);
            try testing.expectEqual(@as(u32, 1), counts_cpu[eid]);
            prev_e = @intCast(eid);
            total_pairs += 1;
        }
        prev_e = -1;
        for (0..cm) |ui| {
            const eid = gr[259 + ui];
            const b_s = gr[323 + ui];
            const b_e = gr[323 + ui + 1];
            try testing.expect(eid < E_rt and @as(i32, @intCast(eid)) > prev_e);
            try testing.expect(b_e - b_s >= 2 and b_e - b_s == counts_cpu[eid]);
            prev_e = @intCast(eid);
            total_pairs += b_e - b_s;
        }
        try testing.expectEqual(@as(usize, rows) * top_k, total_pairs);

        // MoE gate_up & down split vs grouped, plus 5-op mk_qwen4_moe_reduce_shared_combine_norm (+3B weight & no weight)
        const E: u32 = 16;
        const m_top: u32 = 4;
        const H_in: u32 = 2048;
        const inter_g: u32 = 132;
        const k_dn: u32 = 512;
        const H_out: u32 = 260;
        const streams: u32 = 4;
        const qg = try quantize(ctx, a, &prng, E * inter_g, H_in, 64);
        const qu = try quantize(ctx, a, &prng, E * inter_g, H_in, 64);
        const qd = try quantize(ctx, a, &prng, E * H_out, k_dn, 64);
        defer for ([_]Quant{ qg, qu, qd }) |q| {
            a.free(q.dense);
            q.w.deinit();
            q.s.deinit();
            q.b.deinit();
        };
        const Unal = struct { buf: metal.Buffer, w: u64, s: u64, b: u64 };
        const makeUnaligned = struct {
            fn make(mctx: metal.Context, q: Quant) !Unal {
                const wb = std.mem.sliceAsBytes(q.w.floats());
                const sb = std.mem.sliceAsBytes(q.s.floats());
                const bb = std.mem.sliceAsBytes(q.b.floats());
                const buf = try mctx.alloc((wb.len + sb.len + bb.len + 64) / 4);
                const dst = std.mem.sliceAsBytes(buf.floats());
                @memset(dst, 0);
                const wo: u64 = 15;
                const so: u64 = wo + wb.len + 13;
                const bo: u64 = so + sb.len + 11;
                @memcpy(dst[wo..][0..wb.len], wb);
                @memcpy(dst[so..][0..sb.len], sb);
                @memcpy(dst[bo..][0..bb.len], bb);
                return .{ .buf = buf, .w = wo, .s = so, .b = bo };
            }
        }.make;
        const ug = try makeUnaligned(ctx, qg);
        const uu = try makeUnaligned(ctx, qu);
        const ud = try makeUnaligned(ctx, qd);
        defer for ([_]Unal{ ug, uu, ud }) |u| u.buf.deinit();

        const hc_dim = streams * H_out;
        const nw_buf = try ctx.alloc((hc_dim + 8) / 2);
        defer nw_buf.deinit();
        const nw_bytes = std.mem.sliceAsBytes(nw_buf.floats());
        @memset(nw_bytes, 0);
        for (0..hc_dim) |i| {
            const hbits = bf16(0.5 + 0.5 * rand.float(f32));
            nw_bytes[3 + i * 2] = @truncate(hbits);
            nw_bytes[3 + i * 2 + 1] = @truncate(hbits >> 8);
        }

        const x_off: usize = 0;
        const r_off: usize = x_off + rows * H_in;
        const gu_ref: usize = r_off + rows * 2 * m_top;
        const gu_sp: usize = gu_ref + rows * m_top * inter_g;
        const dn_in: usize = gu_sp + rows * m_top * inter_g;
        const routed_ref: usize = dn_in + rows * m_top * k_dn;
        const sh_out_off: usize = routed_ref + rows * H_out;
        const sh_sc_off: usize = sh_out_off + rows * H_out;
        const br_off: usize = sh_sc_off + rows;
        const inj_off: usize = br_off + rows * H_out;
        const st_ref: usize = inj_off + rows * streams;
        const st_fus: usize = st_ref + rows * hc_dim;
        const hcn_ref: usize = st_fus + rows * hc_dim;
        const hcn_fus: usize = hcn_ref + rows * hc_dim;
        const st_nw_ref: usize = hcn_fus + rows * hc_dim;
        const st_nw_fus: usize = st_nw_ref + rows * hc_dim;
        const hcn_nw_ref: usize = st_nw_fus + rows * hc_dim;
        const hcn_nw_fus: usize = hcn_nw_ref + rows * hc_dim;
        const ab = try ctx.alloc(hcn_nw_fus + rows * hc_dim);
        defer ab.deinit();
        const af = ab.floats();
        const au = ab.structs(u32);
        for (0..rows * H_in) |i| af[x_off + i] = rand.floatNorm(f32) * 0.25;
        for (0..rows * m_top * k_dn) |i| af[dn_in + i] = rand.floatNorm(f32) * 0.25;
        for (0..rows * H_out) |i| af[sh_out_off + i] = rand.floatNorm(f32) * 0.35;
        for (0..rows) |i| af[sh_sc_off + i] = rand.floatNorm(f32) * 0.8;
        for (0..rows * streams) |i| af[inj_off + i] = rand.float(f32) * 2.0;
        for (0..rows * hc_dim) |i| {
            const v = rand.floatNorm(f32) * 0.5;
            af[st_ref + i] = v;
            af[st_fus + i] = v;
            af[st_nw_ref + i] = v;
            af[st_nw_fus + i] = v;
        }
        // Experts 0,2,4,5 in Bucket M (0 hits all 6 rows); experts 1,3 in Bucket 1 (freq 1)
        const pat = [rows][m_top]u32{
            .{ 0, 1, 4, 5 },
            .{ 0, 2, 3, 5 },
            .{ 0, 2, 4, 7 },
            .{ 0, 2, 4, 5 },
            .{ 0, 2, 4, 5 },
            .{ 0, 6, 8, 9 },
        };
        for (0..rows) |r| {
            for (0..m_top) |k| {
                au[r_off + r * 2 * m_top + k] = pat[r][k];
                af[r_off + r * 2 * m_top + m_top + k] = 0.25;
            }
        }

        const gb_old = try ctx.alloc(512);
        const gb_sp = try ctx.alloc(1024);
        const tmp_ref = try ctx.alloc(rows * m_top * H_out);
        const tmp_sp = try ctx.alloc(rows * m_top * H_out);
        defer {
            gb_old.deinit();
            gb_sp.deinit();
            tmp_ref.deinit();
            tmp_sp.deinit();
        }
        @memset(tmp_sp.floats(), -77.0);
        const p_grp_m: gpu.Params = .{ .rows = rows, .x = r_off, .xs = 2 * m_top, .heads = m_top, .dim = E };
        try gpu.dispatch(ctx, "mk_mlx_moe_group_routes", &.{ ab, gb_old }, &p_grp_m, 256, 256);
        try gpu.dispatch(ctx, "mk_mlx_moe_group_routes_split", &.{ ab, gb_sp }, &p_grp_m, 256, 256);

        var gux_ref: gpu.ParamsX = .{
            .p = .{ .rows = rows, .x = x_off, .xs = H_in, .y = gu_ref, .ys = m_top * inter_g, .z = r_off, .zs = 2 * m_top, .n = H_in, .m = inter_g, .heads = m_top, .dim = E, .bits = 4, .group = 64 },
        };
        gux_ref.mat[0] = .{ .w = ug.w, .s = ug.s, .b = ug.b, .m = inter_g, .sdtype = 2, .bdtype = 2 };
        gux_ref.mat[1] = .{ .w = uu.w, .s = uu.s, .b = uu.b, .m = inter_g, .sdtype = 2, .bdtype = 2 };
        var gux_sp = gux_ref;
        gux_sp.p.y = gu_sp;
        try gpu.dispatch(ctx, "mk_mlx_moe_gate_up_q4_grouped", &.{ ug.buf, ug.buf, ug.buf, uu.buf, uu.buf, uu.buf, ab, gb_old }, &gux_ref, rows * m_top * ((inter_g + 1) / 2) * 32, 128);
        try gpu.dispatch(ctx, "mk_mlx_moe_gate_up_q4_g1_lean", &.{ ug.buf, ug.buf, ug.buf, uu.buf, uu.buf, uu.buf, ab, gb_sp }, &gux_sp, rows * m_top * ((inter_g + 7) / 8) * 128, 128);
        try gpu.dispatch(ctx, "mk_mlx_moe_gate_up_q4_gm_half", &.{ ug.buf, ug.buf, ug.buf, uu.buf, uu.buf, uu.buf, ab, gb_sp }, &gux_sp, ((rows * m_top) / 2) * ((inter_g + 15) / 16) * 32, 32);

        const dnp: gpu.Params = .{
            .w = ud.w, .s = ud.s, .b = ud.b,
            .rows = rows, .x = dn_in, .xs = m_top * k_dn, .y = routed_ref, .ys = H_out, .z = r_off, .zs = 2 * m_top,
            .n = k_dn, .m = H_out, .heads = m_top, .dim = E, .bits = 4, .group = 64, .sdtype = 2, .bdtype = 2,
        };
        try gpu.dispatch(ctx, "mk_mlx_moe_down_q4_grouped", &.{ ud.buf, ud.buf, ud.buf, ab, gb_old, tmp_ref }, &dnp, rows * m_top * ((H_out + 3) / 4) * 32, 128);
        try gpu.dispatch(ctx, "mk_mlx_moe_down_q4_g1_lean", &.{ ud.buf, ud.buf, ud.buf, ab, gb_sp, tmp_sp }, &dnp, rows * m_top * ((H_out + 15) / 16) * 128, 128);
        try gpu.dispatch(ctx, "mk_mlx_moe_down_q4_gm_half", &.{ ud.buf, ud.buf, ud.buf, ab, gb_sp, tmp_sp }, &dnp, ((rows * m_top) / 2) * ((H_out + 15) / 16) * 32, 32);

        // Reference chain: reduce_slots -> shared_gate_add -> hyper_combine -> rmsnorm_per_group
        const tg = gpu.normThreads(H_out);
        const rn_flags = gpu.flag_round_bf16 | gpu.flag_round_out;
        const red_threads = @as(usize, rows) * (H_out / 4);
        try gpu.dispatch(ctx, "mk_mlx_moe_reduce_slots", &.{ tmp_sp, ab }, &dnp, red_threads, @min(red_threads, 256));
        const p_sga: gpu.Params = .{ .rows = rows, .x = routed_ref, .xs = H_out, .y = sh_out_off, .ys = H_out, .z = sh_sc_off, .zs = 1, .every = br_off, .pad_k = H_out, .n = H_out / 4 };
        try gpu.dispatch(ctx, "mk_qwen4_shared_gate_add", &.{ab}, &p_sga, @as(usize, rows) * (H_out / 4), @min(@as(usize, rows) * (H_out / 4), 256));
        const p_hc_w: gpu.Params = .{ .rows = rows, .x = br_off, .xs = H_out, .y = inj_off, .ys = streams, .z = st_ref, .zs = hc_dim, .n = H_out, .heads = streams };
        const p_rn_w: gpu.Params = .{ .w = 3, .dtype = 2, .rows = rows, .x = st_ref, .xs = hc_dim, .y = hcn_ref, .ys = hc_dim, .n = H_out, .heads = streams, .eps = 1e-6, .flags = rn_flags | gpu.flag_has_weight };
        const p_hc_nw: gpu.Params = .{ .rows = rows, .x = br_off, .xs = H_out, .y = inj_off, .ys = streams, .z = st_nw_ref, .zs = hc_dim, .n = H_out, .heads = streams };
        const p_rn_nw: gpu.Params = .{ .dtype = 0, .rows = rows, .x = st_nw_ref, .xs = hc_dim, .y = hcn_nw_ref, .ys = hc_dim, .n = H_out, .heads = streams, .eps = 1e-6, .flags = rn_flags };
        try gpu.dispatch(ctx, "mk_hyper_combine_vec4", &.{ab}, &p_hc_w, @as(usize, rows) * (hc_dim / 4), 256);
        try gpu.dispatch(ctx, "mk_rmsnorm_per_group_vec", &.{ nw_buf, ab }, &p_rn_w, @as(usize, rows) * streams * tg, tg);
        try gpu.dispatch(ctx, "mk_hyper_combine_vec4", &.{ab}, &p_hc_nw, @as(usize, rows) * (hc_dim / 4), 256);
        try gpu.dispatch(ctx, "mk_rmsnorm_per_group_vec", &.{ nw_buf, ab }, &p_rn_nw, @as(usize, rows) * streams * tg, tg);

        // 5-op fused kernel (with weight + without weight)
        var fx: gpu.ParamsX = .{
            .p = .{ .w = 3, .dtype = 2, .rows = rows, .taps = m_top, .y = inj_off, .ys = streams, .z = st_fus, .zs = hc_dim, .every = hcn_fus, .pad_k = hc_dim, .n = H_out, .heads = streams, .eps = 1e-6, .flags = rn_flags | gpu.flag_has_weight },
            .count = 2,
        };
        fx.mat[0].y = sh_out_off;
        fx.mat[0].ys = H_out;
        fx.mat[1].y = sh_sc_off;
        fx.mat[1].ys = 1;
        try gpu.dispatch(ctx, "mk_qwen4_moe_reduce_shared_combine_norm", &.{ nw_buf, ab, tmp_sp }, &fx, @as(usize, rows) * streams * tg, tg);
        fx.p.flags = rn_flags;
        fx.p.z = st_nw_fus;
        fx.p.every = hcn_nw_fus;
        try gpu.dispatch(ctx, "mk_qwen4_moe_reduce_shared_combine_norm", &.{ nw_buf, ab, tmp_sp }, &fx, @as(usize, rows) * streams * tg, tg);
        try ctx.finish();

        for (0..rows * m_top * inter_g) |i| {
            const rv = af[gu_ref + i];
            try close(rv, af[gu_sp + i], @max(@as(f32, 2.5e-2), @abs(rv) * 3.0e-2));
        }
        for (0..rows * m_top * H_out) |i| {
            const rv = tmp_ref.floats()[i];
            try close(rv, tmp_sp.floats()[i], @max(@as(f32, 2.5e-2), @abs(rv) * 3.0e-2));
        }
        for (0..rows * hc_dim) |i| {
            try close(af[st_ref + i], af[st_fus + i], 1e-6);
            try close(af[hcn_ref + i], af[hcn_fus + i], 1e-5);
            try close(af[st_nw_ref + i], af[st_nw_fus + i], 1e-6);
            try close(af[hcn_nw_ref + i], af[hcn_nw_fus + i], 1e-5);
        }
    }
}

test "Wave 5: exact IEEE FP32 verify, split-K, T=1 Q4, BF16, indirect unified MoE, and draft kernels" {
    const a = testing.allocator;
    const ctx = try gpu.open();
    defer ctx.deinit();
    var prng = std.Random.DefaultPrng.init(0x57617665_35303031);
    const rand = prng.random();

    // 1. Exact IEEE FP32 Q4 linear + split-K + draft 1-SIMD bn16_bk32 (aligned +0B & unaligned +13B/+14B/+15B)
    {
        const Spec = struct {
            name: [:0]const u8,
            ref_name: [:0]const u8,
            n: u32,
            m: u32,
            rows: u32,
            grid_tg: usize,
            tg: usize,
            is_df: bool,
            is_sk: bool = false,
            sk: u32 = 8,
            shift_b: u64,
            pad_k: u32 = 0,
            heads: u32 = 0,
        };
        const specs = [_]Spec{
            .{ .name = "mk_q4_g64_fp32_mma_1s_bn16_bk32", .ref_name = "mk_mlx_q4_g64_verify_r1", .n = 512, .m = 259, .rows = 6, .grid_tg = (259 + 15) / 16, .tg = 32, .is_df = false, .shift_b = 0 },
            .{ .name = "mk_q4_g64_fp32_mma_1s_bn16_bk32", .ref_name = "mk_mlx_q4_g64_verify_r1", .n = 512, .m = 259, .rows = 8, .grid_tg = (259 + 15) / 16, .tg = 32, .is_df = false, .shift_b = 13 },
            .{ .name = "mk_q4_g64_fp32_mma_intg_sk8_bn8", .ref_name = "mk_mlx_q4_g64_verify_r1", .n = 512, .m = 259, .rows = 6, .grid_tg = (259 + 7) / 8, .tg = 256, .is_df = false, .shift_b = 14 },
            .{ .name = "mk_q4_g64_fp32_mma_intg_sk8_bn8", .ref_name = "mk_mlx_q4_g64_verify_r1", .n = 8192, .m = 260, .rows = 6, .grid_tg = (260 + 7) / 8, .tg = 256, .is_df = false, .shift_b = 15, .pad_k = 256, .heads = 4 },
            .{ .name = "mk_q4_g64_fp32_mma_intg_sk4_bn8", .ref_name = "mk_mlx_q4_g64_verify_r1", .n = 512, .m = 259, .rows = 6, .grid_tg = (259 + 7) / 8, .tg = 128, .is_df = false, .shift_b = 14 },
            .{ .name = "mk_q4_g64_fp32_c512_r2_sk", .ref_name = "mk_mlx_q4_g64_verify_r1", .n = 8192, .m = 260, .rows = 6, .grid_tg = 8 * ((260 + 7) / 8), .tg = 128, .is_df = false, .is_sk = true, .shift_b = 0 },
            .{ .name = "mk_q4_g64_fp32_c512_r2_sk", .ref_name = "mk_mlx_q4_g64_verify_r1", .n = 8192, .m = 260, .rows = 7, .grid_tg = 8 * ((260 + 7) / 8), .tg = 128, .is_df = false, .is_sk = true, .shift_b = 14, .pad_k = 256, .heads = 4 },
            .{ .name = "mk_linear_q4_t1_r4_shuf", .ref_name = "mk_mlx_q4_g64_verify_r1", .n = 2048, .m = 2051, .rows = 1, .grid_tg = (2051 + 15) / 16, .tg = 128, .is_df = false, .shift_b = 0 },
            .{ .name = "mk_linear_q4_t1_r4_shuf", .ref_name = "mk_mlx_q4_g64_verify_r1", .n = 2048, .m = 2051, .rows = 1, .grid_tg = (2051 + 15) / 16, .tg = 128, .is_df = false, .shift_b = 13 },
            .{ .name = "df_mlx_q4_g64_half_mma_1s_bn16_bk32", .ref_name = "df_mlx_q4_g64_s1_m8n16", .n = 512, .m = 259, .rows = 7, .grid_tg = (259 + 15) / 16, .tg = 32, .is_df = true, .shift_b = 0 },
            .{ .name = "df_mlx_q4_g64_half_mma_1s_bn16_bk32", .ref_name = "df_mlx_q4_g64_s1_m8n16", .n = 512, .m = 259, .rows = 7, .grid_tg = (259 + 15) / 16, .tg = 32, .is_df = true, .shift_b = 13 },
        };
        for (specs) |sp| {
            const q = try quantize(ctx, a, &prng, sp.m, sp.n, 64);
            defer {
                a.free(q.dense);
                q.w.deinit();
                q.s.deinit();
                q.b.deinit();
            }
            const w_bytes = std.mem.sliceAsBytes(q.w.floats()).len;
            const s_bytes = std.mem.sliceAsBytes(q.s.floats()).len;
            const packed_q = try ctx.alloc((w_bytes + s_bytes * 2 + 512) / 4);
            defer packed_q.deinit();
            const pb = std.mem.sliceAsBytes(packed_q.floats());
            @memset(pb, 0);
            const w_off: u64 = sp.shift_b;
            const s_off: u64 = w_off + w_bytes + sp.shift_b;
            const b_off: u64 = s_off + s_bytes + sp.shift_b;
            @memcpy(pb[w_off..][0..w_bytes], std.mem.sliceAsBytes(q.w.floats()));
            @memcpy(pb[s_off..][0..s_bytes], std.mem.sliceAsBytes(q.s.floats()));
            @memcpy(pb[b_off..][0..s_bytes], std.mem.sliceAsBytes(q.b.floats()));

            const xs = sp.n + 4;
            const ys = sp.m + 4;
            const src_buf = try ctx.alloc(sp.rows * xs);
            const dst_ref = try ctx.alloc(sp.rows * ys);
            const dst_new = try ctx.alloc(sp.rows * ys);
            const sk_buf = if (sp.is_sk) try ctx.alloc(sp.sk * sp.rows * sp.m) else null;
            defer {
                if (sk_buf) |sb| sb.deinit();
                src_buf.deinit();
                dst_ref.deinit();
                dst_new.deinit();
            }
            @memset(src_buf.floats(), 0);
            const x_scale: f32 = if (sp.n >= 4096) 0.12 else 0.30;
            for (0..sp.rows) |r| {
                for (0..sp.n) |c| src_buf.floats()[r * xs + c] = rand.floatNorm(f32) * x_scale;
            }

            const flags_list = [_]u32{ 0, gpu.flag_round_bf16, gpu.flag_round_bf16 | gpu.flag_round_out };
            for (flags_list) |fl| {
                @memset(dst_ref.floats(), -99.0);
                @memset(dst_new.floats(), -99.0);
                const p_ref: gpu.Params = .{
                    .w = w_off, .s = s_off, .b = b_off,
                    .rows = sp.rows, .x = 0, .xs = xs, .y = 0, .ys = ys,
                    .n = sp.n, .m = sp.m, .bits = 4, .group = 64, .sdtype = 2, .bdtype = 2,
                    .flags = if (sp.pad_k != 0) (fl & ~gpu.flag_round_out) else fl,
                };
                var p_new = p_ref;
                p_new.pad_k = sp.pad_k;
                p_new.heads = sp.heads;
                p_new.flags = fl;
                if (sp.is_df) {
                    const ref_tiles = (sp.m + 15) / 16;
                    try gpu.dispatch(ctx, sp.ref_name, &.{ src_buf, packed_q, packed_q, packed_q, dst_ref }, &p_ref, ref_tiles * 32, 32);
                    try gpu.dispatch(ctx, sp.name, &.{ src_buf, packed_q, packed_q, packed_q, dst_new }, &p_new, sp.grid_tg * sp.tg, sp.tg);
                    try ctx.finish();
                } else {
                    const ab = try ctx.alloc(sp.rows * xs + 2 * sp.rows * ys);
                    defer ab.deinit();
                    @memcpy(ab.floats()[0 .. sp.rows * xs], src_buf.floats());
                    var p_r = p_ref;
                    p_r.y = sp.rows * xs;
                    var p_n = p_new;
                    p_n.y = p_r.y + sp.rows * ys;
                    try gpu.dispatch(ctx, sp.ref_name, &.{ packed_q, packed_q, packed_q, ab }, &p_r, @as(usize, sp.m) * 32, 128);
                    if (sp.pad_k != 0) {
                        var p_g: gpu.Params = .{ .rows = sp.rows, .x = p_r.y, .xs = ys, .y = p_r.y, .ys = ys, .n = sp.m, .m = sp.pad_k, .heads = sp.heads, .flags = (fl & gpu.flag_round_out) };
                        try gpu.dispatch(ctx, "mk_hyper_low_gate", &.{ab}, &p_g, @as(usize, sp.rows) * sp.m, 256);
                    }
                    if (sp.is_sk) {
                        p_n.taps = sp.sk;
                        try gpu.dispatch(ctx, sp.name, &.{ packed_q, packed_q, packed_q, ab, sk_buf.? }, &p_n, sp.grid_tg * sp.tg, sp.tg);
                        const red_threads = @as(usize, sp.rows) * sp.m;
                        try gpu.dispatch(ctx, "mk_q4_g64_splitk_reduce_epilogue", &.{ sk_buf.?, ab }, &p_n, red_threads, @min(red_threads, 256));
                    } else {
                        try gpu.dispatch(ctx, sp.name, &.{ packed_q, packed_q, packed_q, ab }, &p_n, sp.grid_tg * sp.tg, sp.tg);
                    }
                    try ctx.finish();
                    @memcpy(dst_ref.floats(), ab.floats()[p_r.y .. p_r.y + sp.rows * ys]);
                    @memcpy(dst_new.floats(), ab.floats()[p_n.y .. p_n.y + sp.rows * ys]);
                }
                for (0..sp.rows) |r| {
                    for (0..sp.m) |c| {
                        const rv_raw = dst_ref.floats()[r * ys + c];
                        const rv = if (!sp.is_df and sp.pad_k != 0 and (fl & gpu.flag_round_out) != 0) fromBf16(bf16(rv_raw)) else rv_raw;
                        const nv = dst_new.floats()[r * ys + c];
                        if ((fl & gpu.flag_round_out) != 0) {
                            try testing.expectEqual(@as(u16, 0), @as(u16, @truncate(@as(u32, @bitCast(nv)))));
                        }
                        const allowed = if (sp.is_df)
                            @max(@as(f32, 2.0e-2), @abs(rv) * 3.0e-2)
                        else if ((fl & gpu.flag_round_out) != 0)
                            @max(@as(f32, 2.0e-4), @abs(rv) * 1.0e-2)
                        else
                            @max(@as(f32, 1.0e-4), @abs(rv) * 1.0e-4);
                        try close(rv, nv, allowed);
                    }
                }
            }
        }
    }

    // 2. Exact FP32 multi_1s_bn16_bk32, glu_intg_sk8_bn8, hyper_up_mix_fp32_4s, and bf16_fp32_mma_intg_sk4_bn8
    {
        const n: u32 = 512;
        const rows: u32 = 6;
        const m0: u32 = 17;
        const m1: u32 = 261;
        const glu_m: u32 = 260;
        const streams: u32 = 4;
        const low_w: u32 = 256;
        const H_mix: u32 = 260;
        const hc_dim: u32 = streams * H_mix;

        const q0 = try quantize(ctx, a, &prng, m0, n, 64);
        const q1 = try quantize(ctx, a, &prng, m1, n, 64);
        const qg = try quantize(ctx, a, &prng, glu_m, n, 64);
        const qu = try quantize(ctx, a, &prng, glu_m, n, 64);
        const qup = try quantize(ctx, a, &prng, hc_dim, low_w, 64);
        defer for ([_]Quant{ q0, q1, qg, qu, qup }) |q| {
            a.free(q.dense);
            q.w.deinit();
            q.s.deinit();
            q.b.deinit();
        };

        var total_bytes: usize = 512;
        for ([_]Quant{ q0, q1, qg, qu, qup }) |q| {
            total_bytes += std.mem.sliceAsBytes(q.w.floats()).len + std.mem.sliceAsBytes(q.s.floats()).len * 2 + 64;
        }
        const shared_q = try ctx.alloc((total_bytes + 512) / 4);
        defer shared_q.deinit();
        const sb_bytes = std.mem.sliceAsBytes(shared_q.floats());
        @memset(sb_bytes, 0);
        const Slice = struct { w: u64, s: u64, b: u64 };
        var slices: [5]Slice = undefined;
        var cursor: u64 = 15;
        for ([_]Quant{ q0, q1, qg, qu, qup }, 0..) |q, idx| {
            const wb = std.mem.sliceAsBytes(q.w.floats());
            const sbb = std.mem.sliceAsBytes(q.s.floats());
            const bbb = std.mem.sliceAsBytes(q.b.floats());
            slices[idx].w = cursor;
            @memcpy(sb_bytes[cursor..][0..wb.len], wb);
            cursor += wb.len + 13;
            slices[idx].s = cursor;
            @memcpy(sb_bytes[cursor..][0..sbb.len], sbb);
            cursor += sbb.len + 11;
            slices[idx].b = cursor;
            @memcpy(sb_bytes[cursor..][0..bbb.len], bbb);
            cursor += bbb.len + 15;
        }

        // BF16 weights with arbitrary +2B offset for mk_bf16_fp32_mma_intg_sk4_bn8
        const bf_m: u32 = 260;
        const bf_n: u32 = 512;
        const bf_w_bytes: usize = bf_m * bf_n * 2;
        const bf_buf = try ctx.alloc((bf_w_bytes + 128) / 4);
        defer bf_buf.deinit();
        const bf_bytes = std.mem.sliceAsBytes(bf_buf.floats());
        @memset(bf_bytes, 0);
        const bf_off: u64 = 2;
        const bf_u16 = std.mem.bytesAsSlice(u16, bf_bytes[bf_off..][0..bf_w_bytes]);
        for (0..bf_m * bf_n) |i| bf_u16[i] = bf16(rand.floatNorm(f32) * 0.25);

        const xs = n;
        const ys = 264;
        const y_m0_ref = rows * xs;
        const y_m1_ref = y_m0_ref + rows * ys;
        const y_m0_new = y_m1_ref + rows * ys;
        const y_m1_new = y_m0_new + rows * ys;
        const y_glu_ref = y_m1_new + rows * ys;
        const y_glu_new = y_glu_ref + rows * ys;
        const x_up_off = y_glu_new + rows * ys;
        const hcn_off = x_up_off + rows * low_w;
        const gate_off = hcn_off + rows * hc_dim;
        const mix_ref = gate_off + rows * hc_dim;
        const mix_new = mix_ref + rows * H_mix;
        const bf_ref = mix_new + rows * H_mix;
        const bf_new = bf_ref + rows * ys;
        const ab = try ctx.alloc(bf_new + rows * ys);
        defer ab.deinit();
        const af = ab.floats();
        for (0..rows * xs) |i| af[i] = rand.floatNorm(f32) * 0.3;
        for (0..rows * low_w) |i| af[x_up_off + i] = rand.floatNorm(f32) * 0.25;
        for (0..rows * hc_dim) |i| af[hcn_off + i] = rand.floatNorm(f32) * 0.4;

        const flags = gpu.flag_round_bf16;
        var mx_ref: gpu.ParamsX = .{ .p = .{ .rows = rows, .x = 0, .xs = xs, .n = n, .group = 64, .flags = flags }, .count = 2 };
        mx_ref.mat[0] = .{ .w = slices[0].w, .s = slices[0].s, .b = slices[0].b, .m = m0, .y = y_m0_ref, .ys = ys, .sdtype = 2, .bdtype = 2 };
        mx_ref.mat[1] = .{ .w = slices[1].w, .s = slices[1].s, .b = slices[1].b, .m = m1, .y = y_m1_ref, .ys = ys, .sdtype = 2, .bdtype = 2 };
        var mx_new = mx_ref;
        mx_new.mat[0].y = y_m0_new;
        mx_new.mat[1].y = y_m1_new;
        try gpu.dispatch(ctx, "mk_mlx_q4_g64_multi_s1_m8n16", &.{ shared_q, ab }, &mx_ref, (((m0 + 15) / 16) + ((m1 + 15) / 16)) * 32, 32);
        try gpu.dispatch(ctx, "mk_q4_g64_fp32_mma_multi_1s_bn16_bk32", &.{ shared_q, ab }, &mx_new, (((m0 + 15) / 16) + ((m1 + 15) / 16)) * 32, 32);

        var gx_ref: gpu.ParamsX = .{ .p = .{ .rows = rows, .x = 0, .xs = xs, .y = y_glu_ref, .ys = ys, .n = n, .m = glu_m, .group = 64, .flags = flags }, .count = 2, .act_a = 1, .act_b = 0, .kind = 1 };
        gx_ref.mat[0] = .{ .w = slices[2].w, .s = slices[2].s, .b = slices[2].b, .m = glu_m, .y = y_glu_ref, .ys = ys, .sdtype = 2, .bdtype = 2 };
        gx_ref.mat[1] = .{ .w = slices[3].w, .s = slices[3].s, .b = slices[3].b, .m = glu_m, .y = y_glu_ref, .ys = ys, .sdtype = 2, .bdtype = 2 };
        var gx_new = gx_ref;
        gx_new.p.y = y_glu_new;
        gx_new.mat[0].y = y_glu_new;
        gx_new.mat[1].y = y_glu_new;
        try gpu.dispatch(ctx, "mk_mlx_q4_g64_glu_verify_r1", &.{ shared_q, ab }, &gx_ref, @as(usize, glu_m) * 32, 128);
        try gpu.dispatch(ctx, "mk_q4_g64_fp32_mma_glu_intg_sk8_bn8", &.{ shared_q, ab }, &gx_new, ((glu_m + 7) / 8) * 256, 256);

        const p_up: gpu.Params = .{ .w = slices[4].w, .s = slices[4].s, .b = slices[4].b, .rows = rows, .x = x_up_off, .xs = low_w, .y = gate_off, .ys = hc_dim, .n = low_w, .m = hc_dim, .bits = 4, .group = 64, .sdtype = 2, .bdtype = 2, .flags = gpu.flag_round_bf16 };
        const p_mix: gpu.Params = .{ .rows = rows, .x = hcn_off, .xs = hc_dim, .y = gate_off, .ys = hc_dim, .z = mix_ref, .zs = H_mix, .n = H_mix, .heads = streams };
        const p_hup_new: gpu.Params = .{ .w = slices[4].w, .s = slices[4].s, .b = slices[4].b, .rows = rows, .x = x_up_off, .xs = low_w, .z = hcn_off, .zs = hc_dim, .y = mix_new, .ys = H_mix, .n = low_w, .m = H_mix, .heads = streams, .bits = 4, .group = 64, .sdtype = 2, .bdtype = 2, .flags = gpu.flag_round_bf16 };
        try gpu.dispatch(ctx, "mk_mlx_q4_g64_verify_r1", &.{ shared_q, shared_q, shared_q, ab }, &p_up, @as(usize, hc_dim) * 32, 128);
        try gpu.dispatch(ctx, "mk_hyper_mix", &.{ab}, &p_mix, @as(usize, rows) * H_mix, 256);
        try gpu.dispatch(ctx, "mk_q4_g64_hyper_up_mix_fp32_4s", &.{ shared_q, shared_q, shared_q, ab }, &p_hup_new, ((H_mix + 7) / 8) * 128, 128);

        const p_bf_ref: gpu.Params = .{ .w = bf_off, .dtype = 2, .rows = rows, .x = 0, .xs = xs, .y = bf_ref, .ys = ys, .n = bf_n, .m = bf_m, .flags = flags };
        var p_bf_new = p_bf_ref;
        p_bf_new.y = bf_new;
        try gpu.dispatch(ctx, "mk_bf16_verify_r1", &.{ bf_buf, ab }, &p_bf_ref, @as(usize, bf_m) * 32, 128);
        try gpu.dispatch(ctx, "mk_bf16_fp32_mma_intg_sk4_bn8", &.{ bf_buf, ab }, &p_bf_new, ((bf_m + 7) / 8) * 128, 128);
        try ctx.finish();

        for (0..rows) |r| {
            for (0..m0) |c| try close(af[y_m0_ref + r * ys + c], af[y_m0_new + r * ys + c], @max(@as(f32, 1.0e-4), @abs(af[y_m0_ref + r * ys + c]) * 1.0e-4));
            for (0..m1) |c| try close(af[y_m1_ref + r * ys + c], af[y_m1_new + r * ys + c], @max(@as(f32, 1.0e-4), @abs(af[y_m1_ref + r * ys + c]) * 1.0e-4));
            for (0..glu_m) |c| try close(af[y_glu_ref + r * ys + c], af[y_glu_new + r * ys + c], @max(@as(f32, 1.0e-4), @abs(af[y_glu_ref + r * ys + c]) * 1.0e-4));
            for (0..H_mix) |c| try close(af[mix_ref + r * H_mix + c], af[mix_new + r * H_mix + c], @max(@as(f32, 1.0e-4), @abs(af[mix_ref + r * H_mix + c]) * 1.0e-4));
            for (0..bf_m) |c| try close(af[bf_ref + r * ys + c], af[bf_new + r * ys + c], @max(@as(f32, 1.0e-4), @abs(af[bf_ref + r * ys + c]) * 1.0e-4));
        }
    }

    // 3. Fused sh_scalar_route_tasks + indirect unified FP32 MoE (mixed b_cnt=1..5, odd +14B offsets) + Qwen4 df_top16_part fast path
    {
        const rows: u32 = 6;
        const E: u32 = 16;
        const m_top: u32 = 4;
        const H_in: u32 = 2048;
        const inter_g: u32 = 512;
        const k_dn: u32 = 512;
        const H_out: u32 = 260;

        const q_sc = try quantize(ctx, a, &prng, 1, H_in, 64);
        const qg = try quantize(ctx, a, &prng, E * inter_g, H_in, 64);
        const qu = try quantize(ctx, a, &prng, E * inter_g, H_in, 64);
        const qd = try quantize(ctx, a, &prng, E * H_out, k_dn, 64);
        defer for ([_]Quant{ q_sc, qg, qu, qd }) |q| {
            a.free(q.dense);
            q.w.deinit();
            q.s.deinit();
            q.b.deinit();
        };
        const Unal = struct { buf: metal.Buffer, w: u64, s: u64, b: u64 };
        const makeUnaligned = struct {
            fn make(mctx: metal.Context, q: Quant) !Unal {
                const wb = std.mem.sliceAsBytes(q.w.floats());
                const sb = std.mem.sliceAsBytes(q.s.floats());
                const bb = std.mem.sliceAsBytes(q.b.floats());
                const buf = try mctx.alloc((wb.len + sb.len + bb.len + 256) / 4);
                const dst = std.mem.sliceAsBytes(buf.floats());
                @memset(dst, 0);
                const wo: u64 = 14;
                const so: u64 = wo + wb.len + 14;
                const bo: u64 = so + sb.len + 14;
                @memcpy(dst[wo..][0..wb.len], wb);
                @memcpy(dst[so..][0..sb.len], sb);
                @memcpy(dst[bo..][0..bb.len], bb);
                return .{ .buf = buf, .w = wo, .s = so, .b = bo };
            }
        }.make;
        const u_sc = try makeUnaligned(ctx, q_sc);
        const ug = try makeUnaligned(ctx, qg);
        const uu = try makeUnaligned(ctx, qu);
        const ud = try makeUnaligned(ctx, qd);
        defer for ([_]Unal{ u_sc, ug, uu, ud }) |u| u.buf.deinit();

        const x_off: usize = 0;
        const lg_off: usize = x_off + rows * H_in;
        const sc_ref: usize = lg_off + rows * E;
        const sc_uni: usize = sc_ref + rows;
        const rt_ref: usize = sc_uni + rows;
        const rt_uni: usize = rt_ref + rows * 2 * m_top;
        const gu_ref: usize = rt_uni + rows * 2 * m_top;
        const gu_uni: usize = gu_ref + rows * m_top * inter_g;
        const dn_ref: usize = gu_uni + rows * m_top * inter_g;
        const dn_uni: usize = dn_ref + rows * H_out;
        const ab = try ctx.alloc(dn_uni + rows * H_out);
        defer ab.deinit();
        const af = ab.floats();
        const au = ab.structs(u32);
        for (0..rows * H_in) |i| af[x_off + i] = rand.floatNorm(f32) * 0.25;
        // Craft router logits yielding mixed expert counts: b_cnt = 5, 3, 2, 1 across rows 0..5
        for (0..rows) |r| {
            for (0..E) |e| af[lg_off + r * E + e] = @as(f32, @floatFromInt((r * 7 + e) % 13)) * 0.05;
        }
        // Expert 0 -> rows 0..4 (bc=5); Expert 1 -> rows 0,2,4 (bc=3); Expert 2 -> rows 1,3 (bc=2); unique >=6 per row
        for (0..5) |r| af[lg_off + r * E + 0] = 10.0;
        af[lg_off + 0 * E + 1] = 9.0;
        af[lg_off + 2 * E + 1] = 9.0;
        af[lg_off + 4 * E + 1] = 9.0;
        af[lg_off + 1 * E + 2] = 9.0;
        af[lg_off + 3 * E + 2] = 9.0;
        const uniq = [rows][4]usize{
            .{ 6, 7, 15, 15 },
            .{ 8, 9, 15, 15 },
            .{ 10, 11, 15, 15 },
            .{ 12, 13, 15, 15 },
            .{ 14, 5, 15, 15 },
            .{ 3, 4, 14, 15 },
        };
        for (0..rows) |r| {
            af[lg_off + r * E + uniq[r][0]] = 8.5;
            af[lg_off + r * E + uniq[r][1]] = 8.0;
            af[lg_off + r * E + uniq[r][2]] = 7.5;
            af[lg_off + r * E + uniq[r][3]] = 7.0;
        }

        const gb_uni = try ctx.alloc(2048);
        const tmp_uni = try ctx.alloc(rows * m_top * H_out);
        defer {
            gb_uni.deinit();
            tmp_uni.deinit();
        }
        @memset(tmp_uni.floats(), -88.0);

        const gu_ntiles = (inter_g + 3) / 4;
        const dn_ntiles = (H_out + 7) / 8;

        // Reference chain: mk_mlx_q4_g64_verify_r1 + mk_route_topk_softmax + mk_mlx_moe_gate_up_q4 + mk_mlx_moe_down_q4
        const p_sc_ref: gpu.Params = .{
            .w = u_sc.w, .s = u_sc.s, .b = u_sc.b, .rows = rows, .x = x_off, .xs = H_in, .y = sc_ref, .ys = 1,
            .n = H_in, .m = 1, .bits = 4, .group = 64, .sdtype = 2, .bdtype = 2, .flags = gpu.flag_round_bf16,
        };
        try gpu.dispatch(ctx, "mk_mlx_q4_g64_verify_r1", &.{ u_sc.buf, u_sc.buf, u_sc.buf, ab }, &p_sc_ref, 32, 128);
        const p_rt_ref: gpu.Params = .{ .rows = rows, .x = lg_off, .xs = E, .y = rt_ref, .ys = 2 * m_top, .n = E, .m = m_top };
        try gpu.dispatch(ctx, "mk_route_topk_softmax", &.{ab}, &p_rt_ref, @as(usize, rows) * 256, 256);

        var gux_ref: gpu.ParamsX = .{
            .p = .{ .rows = rows, .x = x_off, .xs = H_in, .y = gu_ref, .ys = m_top * inter_g, .z = rt_ref, .zs = 2 * m_top, .n = H_in, .m = inter_g, .heads = m_top, .dim = E, .bits = 4, .group = 64 },
        };
        gux_ref.mat[0] = .{ .w = ug.w, .s = ug.s, .b = ug.b, .m = inter_g, .sdtype = 2, .bdtype = 2 };
        gux_ref.mat[1] = .{ .w = uu.w, .s = uu.s, .b = uu.b, .m = inter_g, .sdtype = 2, .bdtype = 2 };
        const gu_ref_simds = rows * m_top * ((inter_g + 1) / 2);
        try gpu.dispatch(ctx, "mk_mlx_moe_gate_up_q4", &.{ ug.buf, ug.buf, ug.buf, uu.buf, uu.buf, uu.buf, ab }, &gux_ref, gu_ref_simds * 32, @min(gu_ref_simds * 32, 128));

        const dn_ref_p: gpu.Params = .{
            .w = ud.w, .s = ud.s, .b = ud.b,
            .rows = rows, .x = gu_ref, .xs = m_top * k_dn, .y = dn_ref, .ys = H_out, .z = rt_ref, .zs = 2 * m_top,
            .n = k_dn, .m = H_out, .heads = m_top, .dim = E, .bits = 4, .group = 64, .sdtype = 2, .bdtype = 2,
        };
        try gpu.dispatch(ctx, "mk_mlx_moe_down_q4", &.{ ud.buf, ud.buf, ud.buf, ab }, &dn_ref_p, @as(usize, rows) * ((H_out + 1) / 2) * 256, 256);

        // Unified indirect path
        var shx: gpu.ParamsX = .{
            .p = .{
                .rows = rows, .x = lg_off, .xs = E, .y = rt_uni, .ys = 2 * m_top, .z = x_off, .zs = H_in,
                .every = sc_uni, .pad_k = 1, .n = E, .m = m_top, .dim = H_in, .pad_r = gu_ntiles, .taps = dn_ntiles,
                .flags = gpu.flag_round_bf16,
            },
            .count = 1,
        };
        shx.mat[0] = .{ .w = u_sc.w, .s = u_sc.s, .b = u_sc.b, .m = 1, .sdtype = 2, .bdtype = 2 };
        try gpu.dispatch(ctx, "mk_qwen4_sh_scalar_route_tasks", &.{ u_sc.buf, u_sc.buf, u_sc.buf, ab, gb_uni }, &shx, 256, 256);

        var gux_uni = gux_ref;
        gux_uni.p.y = gu_uni;
        gux_uni.p.z = rt_uni;
        try gpu.dispatchIndirect(ctx, "mk_mlx_moe_gate_up_q4_unified_fp32", &.{ ug.buf, ug.buf, ug.buf, uu.buf, uu.buf, uu.buf, ab, gb_uni }, &gux_uni, gb_uni, 0, 128);

        var dn_uni_p = dn_ref_p;
        dn_uni_p.x = gu_uni;
        dn_uni_p.z = rt_uni;
        dn_uni_p.y = dn_uni;
        try gpu.dispatchIndirect(ctx, "mk_mlx_moe_down_q4_unified_fp32", &.{ ud.buf, ud.buf, ud.buf, ab, gb_uni, tmp_uni }, &dn_uni_p, gb_uni, 12, 128);
        const red_threads = @as(usize, rows) * (H_out / 4);
        try gpu.dispatch(ctx, "mk_mlx_moe_reduce_slots", &.{ tmp_uni, ab }, &dn_uni_p, red_threads, @min(red_threads, 256));
        try ctx.finish();

        for (0..rows) |r| {
            try close(af[sc_ref + r], af[sc_uni + r], @max(@as(f32, 1.0e-4), @abs(af[sc_ref + r]) * 1.0e-4));
            for (0..m_top) |k| {
                try testing.expectEqual(au[rt_ref + r * 2 * m_top + k], au[rt_uni + r * 2 * m_top + k]);
                try close(af[rt_ref + r * 2 * m_top + m_top + k], af[rt_uni + r * 2 * m_top + m_top + k], 1e-6);
            }
        }
        for (0..rows * m_top * inter_g) |i| {
            const rv = af[gu_ref + i];
            try close(rv, af[gu_uni + i], @max(@as(f32, 1.0e-4), @abs(rv) * 1.0e-4));
        }
        for (0..rows * H_out) |i| {
            const rv = af[dn_ref + i];
            try close(rv, af[dn_uni + i], @max(@as(f32, 1.0e-4), @abs(rv) * 1.0e-4));
        }

        // Qwen4-sized df_top16_part (vocab=248320, shards=64 -> hi-lo=3880 <= 4096)
        const vq: u32 = 248320;
        const sh_q: u32 = 64;
        const r_q: u32 = 2;
        const tk: u32 = 16;
        const lg_q = try ctx.alloc(r_q * vq);
        const pv_q = try ctx.alloc(r_q * sh_q * (tk + 2));
        const pi_q = try ctx.alloc(r_q * sh_q * tk);
        const tv_q = try ctx.alloc(r_q * (tk + 1));
        const ti_q = try ctx.alloc(r_q * tk);
        defer {
            lg_q.deinit();
            pv_q.deinit();
            pi_q.deinit();
            tv_q.deinit();
            ti_q.deinit();
        }
        const lf_q = lg_q.floats();
        for (lf_q, 0..) |*v, idx| v.* = @as(f32, @floatFromInt((idx * 17) % 199)) * 0.05 - 5.0;
        for (0..r_q) |r| {
            for (0..tk) |k| {
                const win_idx = r * vq + ((k * 15000 + r * 313 + 7) % vq);
                lf_q[win_idx] = 25.0 - @as(f32, @floatFromInt(k)) * 0.25;
            }
        }
        const p1q: gpu.Params = .{ .rows = r_q, .x = 0, .xs = vq, .m = vq, .heads = sh_q, .n = tk, .kind = 1, .eps = 0.0 };
        const p2q: gpu.Params = .{ .rows = r_q, .heads = sh_q, .n = tk, .kind = 1, .eps = 0.0 };
        try gpu.dispatch(ctx, "df_top16_part", &.{ lg_q, pv_q, pi_q }, &p1q, r_q * sh_q * 256, 256);
        try gpu.dispatch(ctx, "df_top16_merge", &.{ pv_q, pi_q, tv_q, ti_q }, &p2q, r_q * 256, 256);
        try ctx.finish();
        const ti_u = ti_q.structs(u32);
        const tv_f = tv_q.floats();
        for (0..r_q) |r| {
            for (0..tk) |k| {
                const expected_idx: u32 = @intCast((k * 15000 + r * 313 + 7) % vq);
                try testing.expectEqual(expected_idx, ti_u[r * tk + k]);
                try close(25.0 - @as(f32, @floatFromInt(k)) * 0.25, tv_f[r * tk + k], 1e-4);
            }
        }
    }
}

test "Wave 6: bn32_bk16, sk16_bn8, bf16_sk8_bn8, MK_ROWS8_PAD poison/parity, sb32 MoE, and draft 2-lane u4" {
    const a = testing.allocator;
    const ctx = try gpu.open();
    defer ctx.deinit();
    var prng = std.Random.DefaultPrng.init(0x57617665_36303032);
    const rand = prng.random();

    // 1. Q4 bn32_bk16, sk16_bn8 (with & without hyper_low_gate), bn16_bk32, and draft 2-lane u4 + MK_ROWS8_PAD poison tests
    {
        const Spec = struct {
            name: [:0]const u8,
            ref_name: [:0]const u8,
            n: u32,
            m: u32,
            rows: u32,
            grid_tg: usize,
            tg: usize,
            is_df: bool,
            shift_b: u64,
            pad_k: u32 = 0,
            heads: u32 = 0,
            test_rows8_pad: bool = true,
        };
        const specs = [_]Spec{
            .{ .name = "mk_q4_g64_fp32_mma_1s_bn32_bk16", .ref_name = "mk_mlx_q4_g64_verify_r1", .n = 512, .m = 71, .rows = 5, .grid_tg = (71 + 31) / 32, .tg = 32, .is_df = false, .shift_b = 13 },
            .{ .name = "mk_q4_g64_fp32_mma_1s_bn32_bk16", .ref_name = "mk_mlx_q4_g64_verify_r1", .n = 256, .m = 99, .rows = 8, .grid_tg = (99 + 31) / 32, .tg = 32, .is_df = false, .shift_b = 13 },
            .{ .name = "mk_q4_g64_fp32_mma_intg_sk16_bn8", .ref_name = "mk_mlx_q4_g64_verify_r1", .n = 2048, .m = 28, .rows = 5, .grid_tg = (28 + 7) / 8, .tg = 512, .is_df = false, .shift_b = 14 },
            .{ .name = "mk_q4_g64_fp32_mma_intg_sk16_bn8", .ref_name = "mk_mlx_q4_g64_verify_r1", .n = 8192, .m = 260, .rows = 6, .grid_tg = (260 + 7) / 8, .tg = 512, .is_df = false, .shift_b = 14, .pad_k = 256, .heads = 4 },
            .{ .name = "mk_q4_g64_fp32_mma_1s_bn16_bk32", .ref_name = "mk_mlx_q4_g64_verify_r1", .n = 512, .m = 37, .rows = 5, .grid_tg = (37 + 15) / 16, .tg = 32, .is_df = false, .shift_b = 13 },
            .{ .name = "df_mlx_q4_g64_half_mma_1s_bn16_bk32", .ref_name = "df_mlx_q4_g64_s1_m8n16", .n = 512, .m = 259, .rows = 6, .grid_tg = (259 + 15) / 16, .tg = 32, .is_df = true, .shift_b = 13, .test_rows8_pad = false },
        };
        for (specs) |sp| {
            const q = try quantize(ctx, a, &prng, sp.m, sp.n, 64);
            defer {
                a.free(q.dense);
                q.w.deinit();
                q.s.deinit();
                q.b.deinit();
            }
            const w_bytes = std.mem.sliceAsBytes(q.w.floats()).len;
            const s_bytes = std.mem.sliceAsBytes(q.s.floats()).len;
            const packed_q = try ctx.alloc((w_bytes + s_bytes * 2 + 512) / 4);
            defer packed_q.deinit();
            const pb = std.mem.sliceAsBytes(packed_q.floats());
            @memset(pb, 0);
            const w_off: u64 = sp.shift_b;
            const s_off: u64 = w_off + w_bytes + sp.shift_b;
            const b_off: u64 = s_off + s_bytes + sp.shift_b;
            @memcpy(pb[w_off..][0..w_bytes], std.mem.sliceAsBytes(q.w.floats()));
            @memcpy(pb[s_off..][0..s_bytes], std.mem.sliceAsBytes(q.s.floats()));
            @memcpy(pb[b_off..][0..s_bytes], std.mem.sliceAsBytes(q.b.floats()));

            const xs = sp.n + 4;
            const ys = sp.m + 4;
            const x_cap_rows: u32 = 8;
            const src_buf = try ctx.alloc(x_cap_rows * xs);
            const dst_ref = try ctx.alloc(x_cap_rows * ys);
            const dst_new = try ctx.alloc(x_cap_rows * ys);
            defer {
                src_buf.deinit();
                dst_ref.deinit();
                dst_new.deinit();
            }
            @memset(src_buf.floats(), 9876.5);
            const x_scale: f32 = if (sp.n >= 4096) 0.12 else 0.30;
            for (0..sp.rows) |r| {
                for (0..sp.n) |c| src_buf.floats()[r * xs + c] = rand.floatNorm(f32) * x_scale;
            }

            const flags_non_pad = [_]u32{ 0, gpu.flag_round_bf16, gpu.flag_round_out, gpu.flag_round_bf16 | gpu.flag_round_out };
            const flags_with_pad = [_]u32{
                0,
                gpu.flag_rows8_pad,
                gpu.flag_round_out,
                gpu.flag_rows8_pad | gpu.flag_round_out,
                gpu.flag_round_bf16,
                gpu.flag_round_bf16 | gpu.flag_rows8_pad,
                gpu.flag_round_bf16 | gpu.flag_round_out,
            };
            const flag_set: []const u32 = if (sp.test_rows8_pad) &flags_with_pad else &flags_non_pad;
            for (flag_set) |fl| {
                @memset(dst_ref.floats(), -99.0);
                @memset(dst_new.floats(), -99.0);
                const ref_fl = fl & ~gpu.flag_rows8_pad;
                const p_ref: gpu.Params = .{
                    .w = w_off, .s = s_off, .b = b_off,
                    .rows = sp.rows, .x = 0, .xs = xs, .y = 0, .ys = ys,
                    .n = sp.n, .m = sp.m, .bits = 4, .group = 64, .sdtype = 2, .bdtype = 2,
                    .flags = if (sp.pad_k != 0) (ref_fl & ~gpu.flag_round_out) else ref_fl,
                };
                var p_new = p_ref;
                p_new.pad_k = sp.pad_k;
                p_new.heads = sp.heads;
                p_new.flags = fl;
                if (sp.is_df) {
                    const ref_tiles = (sp.m + 15) / 16;
                    try gpu.dispatch(ctx, sp.ref_name, &.{ src_buf, packed_q, packed_q, packed_q, dst_ref }, &p_ref, ref_tiles * 32, 32);
                    try gpu.dispatch(ctx, sp.name, &.{ src_buf, packed_q, packed_q, packed_q, dst_new }, &p_new, sp.grid_tg * sp.tg, sp.tg);
                    try ctx.finish();
                } else {
                    const ab = try ctx.alloc(x_cap_rows * xs + 2 * x_cap_rows * ys);
                    defer ab.deinit();
                    @memcpy(ab.floats()[0 .. x_cap_rows * xs], src_buf.floats());
                    var p_r = p_ref;
                    p_r.y = x_cap_rows * xs;
                    var p_n = p_new;
                    p_n.y = p_r.y + x_cap_rows * ys;
                    try gpu.dispatch(ctx, sp.ref_name, &.{ packed_q, packed_q, packed_q, ab }, &p_r, @as(usize, sp.m) * 32, 128);
                    if (sp.pad_k != 0) {
                        const p_g: gpu.Params = .{ .rows = sp.rows, .x = p_r.y, .xs = ys, .y = p_r.y, .ys = ys, .n = sp.m, .m = sp.pad_k, .heads = sp.heads, .flags = (ref_fl & gpu.flag_round_out) };
                        try gpu.dispatch(ctx, "mk_hyper_low_gate", &.{ab}, &p_g, @as(usize, sp.rows) * sp.m, 256);
                    }
                    try gpu.dispatch(ctx, sp.name, &.{ packed_q, packed_q, packed_q, ab }, &p_n, sp.grid_tg * sp.tg, sp.tg);
                    try ctx.finish();
                    @memcpy(dst_ref.floats(), ab.floats()[p_r.y .. p_r.y + x_cap_rows * ys]);
                    @memcpy(dst_new.floats(), ab.floats()[p_n.y .. p_n.y + x_cap_rows * ys]);
                }
                for (0..sp.rows) |r| {
                    for (0..sp.m) |c| {
                        const rv_raw = dst_ref.floats()[r * ys + c];
                        const rv = if (!sp.is_df and sp.pad_k != 0 and (fl & gpu.flag_round_out) != 0) fromBf16(bf16(rv_raw)) else rv_raw;
                        const nv = dst_new.floats()[r * ys + c];
                        if ((fl & gpu.flag_round_out) != 0) {
                            try testing.expectEqual(@as(u16, 0), @as(u16, @truncate(@as(u32, @bitCast(nv)))));
                        }
                        const allowed = if (sp.is_df)
                            @max(@as(f32, 2.0e-2), @abs(rv) * 3.0e-2)
                        else if ((fl & gpu.flag_round_out) != 0)
                            @max(@as(f32, 2.0e-4), @abs(rv) * 1.0e-2)
                        else
                            @max(@as(f32, 1.0e-4), @abs(rv) * 1.0e-4);
                        try close(rv, nv, allowed);
                    }
                }
            }
        }
    }

    // 2. MK_ROWS8_PAD ON vs OFF + poison rows for multi_1s_bn16_bk32, glu_intg_sk8_bn8, hyper_up_mix_fp32_4s, bf16_sk8_bn8
    {
        const rows: u32 = 5;
        const x_cap_rows: u32 = 8;
        const n: u32 = 512;
        const m0: u32 = 17;
        const m1: u32 = 35;
        const glu_m: u32 = 28;
        const streams: u32 = 4;
        const low_w: u32 = 256;
        const H_mix: u32 = 36;
        const hc_dim: u32 = streams * H_mix;

        const q0 = try quantize(ctx, a, &prng, m0, n, 64);
        const q1 = try quantize(ctx, a, &prng, m1, n, 64);
        const qg = try quantize(ctx, a, &prng, glu_m, n, 64);
        const qu = try quantize(ctx, a, &prng, glu_m, n, 64);
        const qup = try quantize(ctx, a, &prng, hc_dim, low_w, 64);
        defer for ([_]Quant{ q0, q1, qg, qu, qup }) |q| {
            a.free(q.dense);
            q.w.deinit();
            q.s.deinit();
            q.b.deinit();
        };

        var total_bytes: usize = 512;
        for ([_]Quant{ q0, q1, qg, qu, qup }) |q| {
            total_bytes += std.mem.sliceAsBytes(q.w.floats()).len + std.mem.sliceAsBytes(q.s.floats()).len * 2 + 64;
        }
        const shared_q = try ctx.alloc((total_bytes + 512) / 4);
        defer shared_q.deinit();
        const sb_bytes = std.mem.sliceAsBytes(shared_q.floats());
        @memset(sb_bytes, 0);
        const Slice = struct { w: u64, s: u64, b: u64 };
        var slices: [5]Slice = undefined;
        var cursor: u64 = 13;
        for ([_]Quant{ q0, q1, qg, qu, qup }, 0..) |q, idx| {
            const wb = std.mem.sliceAsBytes(q.w.floats());
            const sbb = std.mem.sliceAsBytes(q.s.floats());
            const bbb = std.mem.sliceAsBytes(q.b.floats());
            slices[idx].w = cursor;
            @memcpy(sb_bytes[cursor..][0..wb.len], wb);
            cursor += wb.len + 13;
            slices[idx].s = cursor;
            @memcpy(sb_bytes[cursor..][0..sbb.len], sbb);
            cursor += sbb.len + 11;
            slices[idx].b = cursor;
            @memcpy(sb_bytes[cursor..][0..bbb.len], bbb);
            cursor += bbb.len + 13;
        }

        const bf_m: u32 = 36;
        const bf_n: u32 = 1024;
        const bf_w_bytes: usize = bf_m * bf_n * 2;
        const bf_buf = try ctx.alloc((bf_w_bytes + 128) / 4);
        defer bf_buf.deinit();
        const bf_bytes = std.mem.sliceAsBytes(bf_buf.floats());
        @memset(bf_bytes, 0);
        const bf_off: u64 = 2;
        const bf_u16 = std.mem.bytesAsSlice(u16, bf_bytes[bf_off..][0..bf_w_bytes]);
        for (0..bf_m * bf_n) |i| bf_u16[i] = bf16(rand.floatNorm(f32) * 0.25);

        const xs: u32 = bf_n;
        const ys: u32 = 40;
        const y_m0_ref = x_cap_rows * xs;
        const y_m1_ref = y_m0_ref + rows * ys;
        const y_m0_new = y_m1_ref + rows * ys;
        const y_m1_new = y_m0_new + rows * ys;
        const y_glu_ref = y_m1_new + rows * ys;
        const y_glu_new = y_glu_ref + rows * ys;
        const x_up_off = y_glu_new + rows * ys;
        const hcn_off = x_up_off + x_cap_rows * low_w;
        const gate_off = hcn_off + rows * hc_dim;
        const mix_ref = gate_off + rows * hc_dim;
        const mix_new = mix_ref + rows * H_mix;
        const bf_ref = mix_new + rows * H_mix;
        const bf_new = bf_ref + rows * ys;
        const ab = try ctx.alloc(bf_new + rows * ys);
        defer ab.deinit();
        const af = ab.floats();
        @memset(af[0 .. x_cap_rows * xs], 9876.5);
        for (0..rows) |r| {
            for (0..xs) |c| af[r * xs + c] = rand.floatNorm(f32) * 0.25;
        }
        @memset(af[x_up_off .. x_up_off + x_cap_rows * low_w], 9876.5);
        for (0..rows * low_w) |i| af[x_up_off + i] = rand.floatNorm(f32) * 0.25;
        for (0..rows * hc_dim) |i| af[hcn_off + i] = rand.floatNorm(f32) * 0.4;

        for ([_]u32{ 0, gpu.flag_rows8_pad, gpu.flag_round_bf16, gpu.flag_rows8_pad | gpu.flag_round_out }) |fl| {
            const ref_fl = fl & ~gpu.flag_rows8_pad;
            var mx_ref: gpu.ParamsX = .{ .p = .{ .rows = rows, .x = 0, .xs = xs, .n = n, .group = 64, .flags = ref_fl }, .count = 2 };
            mx_ref.mat[0] = .{ .w = slices[0].w, .s = slices[0].s, .b = slices[0].b, .m = m0, .y = y_m0_ref, .ys = ys, .sdtype = 2, .bdtype = 2 };
            mx_ref.mat[1] = .{ .w = slices[1].w, .s = slices[1].s, .b = slices[1].b, .m = m1, .y = y_m1_ref, .ys = ys, .sdtype = 2, .bdtype = 2 };
            var mx_new = mx_ref;
            mx_new.p.flags = fl;
            mx_new.mat[0].y = y_m0_new;
            mx_new.mat[1].y = y_m1_new;
            try gpu.dispatch(ctx, "mk_mlx_q4_g64_multi_s1_m8n16", &.{ shared_q, ab }, &mx_ref, (((m0 + 15) / 16) + ((m1 + 15) / 16)) * 32, 32);
            try gpu.dispatch(ctx, "mk_q4_g64_fp32_mma_multi_1s_bn16_bk32", &.{ shared_q, ab }, &mx_new, (((m0 + 15) / 16) + ((m1 + 15) / 16)) * 32, 32);

            var gx_ref: gpu.ParamsX = .{ .p = .{ .rows = rows, .x = 0, .xs = xs, .y = y_glu_ref, .ys = ys, .n = n, .m = glu_m, .group = 64, .flags = ref_fl }, .count = 2, .act_a = 1, .act_b = 0, .kind = 1 };
            gx_ref.mat[0] = .{ .w = slices[2].w, .s = slices[2].s, .b = slices[2].b, .m = glu_m, .y = y_glu_ref, .ys = ys, .sdtype = 2, .bdtype = 2 };
            gx_ref.mat[1] = .{ .w = slices[3].w, .s = slices[3].s, .b = slices[3].b, .m = glu_m, .y = y_glu_ref, .ys = ys, .sdtype = 2, .bdtype = 2 };
            var gx_new = gx_ref;
            gx_new.p.flags = fl;
            gx_new.p.y = y_glu_new;
            gx_new.mat[0].y = y_glu_new;
            gx_new.mat[1].y = y_glu_new;
            try gpu.dispatch(ctx, "mk_mlx_q4_g64_glu_verify_r1", &.{ shared_q, ab }, &gx_ref, @as(usize, glu_m) * 32, 128);
            try gpu.dispatch(ctx, "mk_q4_g64_fp32_mma_glu_intg_sk8_bn8", &.{ shared_q, ab }, &gx_new, ((glu_m + 7) / 8) * 256, 256);

            const p_up: gpu.Params = .{ .w = slices[4].w, .s = slices[4].s, .b = slices[4].b, .rows = rows, .x = x_up_off, .xs = low_w, .y = gate_off, .ys = hc_dim, .n = low_w, .m = hc_dim, .bits = 4, .group = 64, .sdtype = 2, .bdtype = 2, .flags = (ref_fl & ~gpu.flag_round_out) };
            const p_mix: gpu.Params = .{ .rows = rows, .x = hcn_off, .xs = hc_dim, .y = gate_off, .ys = hc_dim, .z = mix_ref, .zs = H_mix, .n = H_mix, .heads = streams, .flags = (ref_fl & gpu.flag_round_out) };
            const p_hup_new: gpu.Params = .{ .w = slices[4].w, .s = slices[4].s, .b = slices[4].b, .rows = rows, .x = x_up_off, .xs = low_w, .z = hcn_off, .zs = hc_dim, .y = mix_new, .ys = H_mix, .n = low_w, .m = H_mix, .heads = streams, .bits = 4, .group = 64, .sdtype = 2, .bdtype = 2, .flags = fl };
            try gpu.dispatch(ctx, "mk_mlx_q4_g64_verify_r1", &.{ shared_q, shared_q, shared_q, ab }, &p_up, @as(usize, hc_dim) * 32, 128);
            try gpu.dispatch(ctx, "mk_hyper_mix", &.{ab}, &p_mix, @as(usize, rows) * H_mix, 256);
            try gpu.dispatch(ctx, "mk_q4_g64_hyper_up_mix_fp32_4s", &.{ shared_q, shared_q, shared_q, ab }, &p_hup_new, ((H_mix + 7) / 8) * 128, 128);

            const p_bf_ref: gpu.Params = .{ .w = bf_off, .dtype = 2, .rows = rows, .x = 0, .xs = xs, .y = bf_ref, .ys = ys, .n = bf_n, .m = bf_m, .flags = ref_fl };
            var p_bf_new = p_bf_ref;
            p_bf_new.y = bf_new;
            p_bf_new.flags = fl;
            try gpu.dispatch(ctx, "mk_bf16_verify_r1", &.{ bf_buf, ab }, &p_bf_ref, @as(usize, bf_m) * 32, 128);
            try gpu.dispatch(ctx, "mk_bf16_fp32_mma_intg_sk8_bn8", &.{ bf_buf, ab }, &p_bf_new, ((bf_m + 7) / 8) * 256, 256);
            try ctx.finish();

            const tol_fn = struct {
                fn tol(rv: f32, f: u32) f32 {
                    return if ((f & gpu.flag_round_out) != 0) @max(@as(f32, 2.0e-4), @abs(rv) * 1.0e-2) else @max(@as(f32, 1.0e-4), @abs(rv) * 1.0e-4);
                }
            }.tol;
            for (0..rows) |r| {
                for (0..m0) |c| try close(af[y_m0_ref + r * ys + c], af[y_m0_new + r * ys + c], tol_fn(af[y_m0_ref + r * ys + c], fl));
                for (0..m1) |c| try close(af[y_m1_ref + r * ys + c], af[y_m1_new + r * ys + c], tol_fn(af[y_m1_ref + r * ys + c], fl));
                for (0..glu_m) |c| try close(af[y_glu_ref + r * ys + c], af[y_glu_new + r * ys + c], tol_fn(af[y_glu_ref + r * ys + c], fl));
                for (0..H_mix) |c| try close(af[mix_ref + r * H_mix + c], af[mix_new + r * H_mix + c], tol_fn(af[mix_ref + r * H_mix + c], fl));
                for (0..bf_m) |c| try close(af[bf_ref + r * ys + c], af[bf_new + r * ys + c], tol_fn(af[bf_ref + r * ys + c], fl));
            }
        }
    }

    // 3. Wave 6 sb32 unified MoE (GU + DN, b_cnt = 1..4 & chunked bc=6, round_in OFF & ON, rem=14)
    {
        const rows: u32 = 8;
        const E: u32 = 16;
        const m_top: u32 = 4;
        const H_in: u32 = 1024;
        const inter_g: u32 = 512;
        const k_dn: u32 = 512;
        const H_out: u32 = 128;

        const qg = try quantize(ctx, a, &prng, E * inter_g, H_in, 64);
        const qu = try quantize(ctx, a, &prng, E * inter_g, H_in, 64);
        const qd = try quantize(ctx, a, &prng, E * H_out, k_dn, 64);
        defer for ([_]Quant{ qg, qu, qd }) |q| {
            a.free(q.dense);
            q.w.deinit();
            q.s.deinit();
            q.b.deinit();
        };
        const Unal = struct { buf: metal.Buffer, w: u64, s: u64, b: u64 };
        const makeUnaligned = struct {
            fn make(mctx: metal.Context, q: Quant) !Unal {
                const wb = std.mem.sliceAsBytes(q.w.floats());
                const sb = std.mem.sliceAsBytes(q.s.floats());
                const bb = std.mem.sliceAsBytes(q.b.floats());
                const buf = try mctx.alloc((wb.len + sb.len + bb.len + 256) / 4);
                const dst = std.mem.sliceAsBytes(buf.floats());
                @memset(dst, 0);
                const wo: u64 = 14;
                const so: u64 = wo + wb.len + 14;
                const bo: u64 = so + sb.len + 14;
                @memcpy(dst[wo..][0..wb.len], wb);
                @memcpy(dst[so..][0..sb.len], sb);
                @memcpy(dst[bo..][0..bb.len], bb);
                return .{ .buf = buf, .w = wo, .s = so, .b = bo };
            }
        }.make;
        const ug = try makeUnaligned(ctx, qg);
        const uu = try makeUnaligned(ctx, qu);
        const ud = try makeUnaligned(ctx, qd);
        defer for ([_]Unal{ ug, uu, ud }) |u| u.buf.deinit();

        const x_off: usize = 0;
        const lg_off: usize = x_off + rows * H_in;
        const rt_off: usize = lg_off + rows * E;
        const gu_ref: usize = rt_off + rows * 2 * m_top;
        const gu_uni: usize = gu_ref + rows * m_top * inter_g;
        const dn_ref: usize = gu_uni + rows * m_top * inter_g;
        const dn_uni: usize = dn_ref + rows * H_out;
        const x_bf16_off: usize = dn_uni + rows * H_out;
        const ab = try ctx.alloc(x_bf16_off + rows * H_in);
        defer ab.deinit();
        const af = ab.floats();
        for (0..rows * H_in) |i| {
            const v = rand.floatNorm(f32) * 0.25;
            af[x_off + i] = v;
            af[x_bf16_off + i] = fromBf16(bf16(v));
        }
        // Craft router logits yielding b_cnt = 6 (expert 0 across rows 0..5), 3, 2, 1
        for (0..rows) |r| {
            for (0..E) |e| af[lg_off + r * E + e] = @as(f32, @floatFromInt((r * 7 + e) % 13)) * 0.05;
        }
        for (0..6) |r| af[lg_off + r * E + 0] = 10.0;
        af[lg_off + 0 * E + 1] = 9.0;
        af[lg_off + 2 * E + 1] = 9.0;
        af[lg_off + 4 * E + 1] = 9.0;
        af[lg_off + 1 * E + 2] = 9.0;
        af[lg_off + 3 * E + 2] = 9.0;
        for (0..rows) |r| {
            af[lg_off + r * E + ((r + 4) % 12 + 4)] = 8.5;
            af[lg_off + r * E + ((r + 7) % 12 + 4)] = 8.0;
            af[lg_off + r * E + 15] = 7.5;
        }

        const gb_uni = try ctx.alloc(2048);
        const tmp_uni = try ctx.alloc(rows * m_top * H_out);
        defer {
            gb_uni.deinit();
            tmp_uni.deinit();
        }
        const gu_ntiles = (inter_g + 3) / 4;
        const dn_ntiles = (H_out + 7) / 8;

        for ([_]u32{ 0, gpu.flag_round_bf16 }) |fl| {
            @memset(tmp_uni.floats(), -88.0);
            const p_rt: gpu.Params = .{
                .rows = rows, .x = lg_off, .xs = E, .y = rt_off, .ys = 2 * m_top,
                .n = E, .m = m_top,
            };
            const p_grp: gpu.Params = .{
                .rows = rows, .x = rt_off, .xs = 2 * m_top,
                .heads = m_top, .dim = E, .pad_r = gu_ntiles, .taps = dn_ntiles,
            };
            try gpu.dispatch(ctx, "mk_route_topk_softmax", &.{ab}, &p_rt, @as(usize, rows) * 256, 256);
            try gpu.dispatch(ctx, "mk_mlx_moe_group_routes_tasks", &.{ ab, gb_uni }, &p_grp, 256, 256);

            var gux_ref: gpu.ParamsX = .{
                .p = .{ .rows = rows, .x = if (fl == 0) x_off else x_bf16_off, .xs = H_in, .y = gu_ref, .ys = m_top * inter_g, .z = rt_off, .zs = 2 * m_top, .n = H_in, .m = inter_g, .heads = m_top, .dim = E, .bits = 4, .group = 64 },
                .count = 2, .act_a = 1, .act_b = 0, .kind = 1,
            };
            gux_ref.mat[0] = .{ .w = ug.w, .s = ug.s, .b = ug.b, .m = inter_g, .sdtype = 2, .bdtype = 2 };
            gux_ref.mat[1] = .{ .w = uu.w, .s = uu.s, .b = uu.b, .m = inter_g, .sdtype = 2, .bdtype = 2 };
            const gu_ref_simds = rows * m_top * ((inter_g + 1) / 2);
            try gpu.dispatch(ctx, "mk_mlx_moe_gate_up_q4", &.{ ug.buf, ug.buf, ug.buf, uu.buf, uu.buf, uu.buf, ab }, &gux_ref, gu_ref_simds * 32, @min(gu_ref_simds * 32, 128));

            var gux_uni = gux_ref;
            gux_uni.p.x = x_off;
            gux_uni.p.y = gu_uni;
            gux_uni.p.flags = fl;
            try gpu.dispatchIndirect(ctx, "mk_mlx_moe_gate_up_q4_unified_fp32", &.{ ug.buf, ug.buf, ug.buf, uu.buf, uu.buf, uu.buf, ab, gb_uni }, &gux_uni, gb_uni, 0, 128);
            try ctx.finish();

            for (0..rows * m_top * inter_g) |i| {
                const rv = af[gu_ref + i];
                try close(rv, af[gu_uni + i], @max(@as(f32, 1.0e-4), @abs(rv) * 1.0e-4));
                if (fl != 0) af[gu_uni + i] = rv;
                if (fl != 0) af[gu_ref + i] = fromBf16(bf16(rv));
            }

            const dn_ref_p: gpu.Params = .{
                .w = ud.w, .s = ud.s, .b = ud.b,
                .rows = rows, .x = gu_ref, .xs = m_top * k_dn, .y = dn_ref, .ys = H_out, .z = rt_off, .zs = 2 * m_top,
                .n = k_dn, .m = H_out, .heads = m_top, .dim = E, .bits = 4, .group = 64, .sdtype = 2, .bdtype = 2,
            };
            try gpu.dispatch(ctx, "mk_mlx_moe_down_q4", &.{ ud.buf, ud.buf, ud.buf, ab }, &dn_ref_p, @as(usize, rows) * ((H_out + 1) / 2) * 256, 256);

            var dn_uni_p = dn_ref_p;
            dn_uni_p.x = gu_uni;
            dn_uni_p.y = dn_uni;
            dn_uni_p.flags = fl;
            try gpu.dispatchIndirect(ctx, "mk_mlx_moe_down_q4_unified_fp32", &.{ ud.buf, ud.buf, ud.buf, ab, gb_uni, tmp_uni }, &dn_uni_p, gb_uni, 12, 128);
            const red_threads = @as(usize, rows) * (H_out / 4);
            try gpu.dispatch(ctx, "mk_mlx_moe_reduce_slots", &.{ tmp_uni, ab }, &dn_uni_p, red_threads, @min(red_threads, 256));
            try ctx.finish();

            for (0..rows * H_out) |i| {
                const rv = af[dn_ref + i];
                try close(rv, af[dn_uni + i], @max(@as(f32, 1.0e-4), @abs(rv) * 1.0e-4));
            }
        }
    }
}

test "Wave 7B: fast-path unaligned Q4/BF16 MMA, multi_sk4, sk2_bn16, sk8_bn4_128B, and draft coal_sk4 + bn32_bk32_half" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const ctx = try gpu.open();
    defer ctx.deinit();
    var prng = rng(707);
    const rand = prng.random();

    // 1. Single-matrix Wave 7B Q4 fast-path kernels with odd byte offsets (w_off=7, s_off+=3, b_off+=1) and NaN poison in rows..7
    {
        const Spec = struct {
            name: [:0]const u8,
            n: u32,
            m: u32,
            grid_tg: u32,
            tg: u32,
            pad_k: u32 = 0,
            heads: u32 = 0,
        };
        const specs = [_]Spec{
            .{ .name = "mk_q4_g64_fp32_mma_intg_sk16_bn8_u4_fast", .n = 2048, .m = 27, .grid_tg = (27 + 7) / 8, .tg = 512 },
            .{ .name = "mk_q4_g64_fp32_mma_intg_sk16_bn8_u4_fast", .n = 2048, .m = 36, .grid_tg = (36 + 7) / 8, .tg = 512, .pad_k = 16, .heads = 4 },
            .{ .name = "mk_q4_g64_fp32_mma_intg_sk8_bn8_u4_fast", .n = 1024, .m = 35, .grid_tg = (35 + 7) / 8, .tg = 256 },
            .{ .name = "mk_q4_g64_fp32_mma_intg_sk4_bn8_u4_fast", .n = 512, .m = 29, .grid_tg = (29 + 7) / 8, .tg = 128 },
            .{ .name = "mk_q4_g64_fp32_mma_sk2_bn16_bk32_fast", .n = 512, .m = 51, .grid_tg = (51 + 15) / 16, .tg = 64 },
        };
        for (specs) |sp| {
            const q = try quantize(ctx, a, &prng, sp.m, sp.n, 64);
            defer {
                a.free(q.dense);
                q.w.deinit();
                q.s.deinit();
                q.b.deinit();
            }
            const w_bytes = std.mem.sliceAsBytes(q.w.floats()).len;
            const s_bytes = std.mem.sliceAsBytes(q.s.floats()).len;
            const packed_q = try ctx.alloc((w_bytes + s_bytes * 2 + 512) / 4);
            defer packed_q.deinit();
            const pb = std.mem.sliceAsBytes(packed_q.floats());
            @memset(pb, 0);
            const w_off: u64 = 7;
            const s_off: u64 = w_off + w_bytes + 3;
            const b_off: u64 = s_off + s_bytes + 1;
            @memcpy(pb[w_off..][0..w_bytes], std.mem.sliceAsBytes(q.w.floats()));
            @memcpy(pb[s_off..][0..s_bytes], std.mem.sliceAsBytes(q.s.floats()));
            @memcpy(pb[b_off..][0..s_bytes], std.mem.sliceAsBytes(q.b.floats()));

            const xs = sp.n + 4;
            const ys = sp.m + 4;
            const x_cap_rows: u32 = 8;
            for ([_]u32{ 3, 7, 8 }) |rows| {
                const ab = try ctx.alloc(x_cap_rows * xs + 2 * x_cap_rows * ys);
                defer ab.deinit();
                const af = ab.floats();
                @memset(af[0 .. x_cap_rows * xs], std.math.nan(f32));
                const x_scale: f32 = if (sp.n >= 2048) 0.15 else 0.30;
                for (0..rows) |r| {
                    for (0..sp.n) |c| af[r * xs + c] = rand.floatNorm(f32) * x_scale;
                }
                const y_ref_off = x_cap_rows * xs;
                const y_new_off = y_ref_off + x_cap_rows * ys;
                @memset(af[y_ref_off..], -99.0);

                const p_ref: gpu.Params = .{
                    .w = w_off, .s = s_off, .b = b_off,
                    .rows = rows, .x = 0, .xs = xs, .y = y_ref_off, .ys = ys,
                    .n = sp.n, .m = sp.m, .bits = 4, .group = 64, .sdtype = 2, .bdtype = 2,
                    .flags = 0,
                };
                var p_new = p_ref;
                p_new.y = y_new_off;
                p_new.pad_k = sp.pad_k;
                p_new.heads = sp.heads;
                p_new.flags = gpu.flag_rows8_pad;

                try gpu.dispatch(ctx, "mk_mlx_q4_g64_verify_r1", &.{ packed_q, packed_q, packed_q, ab }, &p_ref, @as(usize, sp.m) * 32, 128);
                if (sp.pad_k != 0) {
                    const p_g: gpu.Params = .{ .rows = rows, .x = y_ref_off, .xs = ys, .y = y_ref_off, .ys = ys, .n = sp.m, .m = sp.pad_k, .heads = sp.heads };
                    try gpu.dispatch(ctx, "mk_hyper_low_gate", &.{ab}, &p_g, @as(usize, rows) * sp.m, 256);
                }
                try gpu.dispatch(ctx, sp.name, &.{ packed_q, packed_q, packed_q, ab }, &p_new, sp.grid_tg * sp.tg, sp.tg);
                try ctx.finish();

                for (0..rows) |r| {
                    for (0..sp.m) |c| {
                        const rv = af[y_ref_off + r * ys + c];
                        const nv = af[y_new_off + r * ys + c];
                        try close(rv, nv, @max(@as(f32, 1.0e-4), @abs(rv) * 1.0e-4));
                    }
                }
            }
        }
    }

    // 2. Multi-matrix, GLU, hyper_up_mix, and sk8_bn4_128B fast-path kernels with NaN poison and odd byte offsets
    {
        const x_cap_rows: u32 = 8;
        const n: u32 = 1024;
        const m0: u32 = 19;
        const m1: u32 = 32;
        const m2: u32 = 13;
        const glu_m: u32 = 29;
        const streams: u32 = 4;
        const low_w: u32 = 256;
        const H_mix: u32 = 35;
        const hc_dim: u32 = streams * H_mix;

        const q0 = try quantize(ctx, a, &prng, m0, n, 64);
        const q1 = try quantize(ctx, a, &prng, m1, n, 64);
        const q2 = try quantize(ctx, a, &prng, m2, n, 64);
        const qg = try quantize(ctx, a, &prng, glu_m, n, 64);
        const qu = try quantize(ctx, a, &prng, glu_m, n, 64);
        const qup = try quantize(ctx, a, &prng, hc_dim, low_w, 64);
        defer for ([_]Quant{ q0, q1, q2, qg, qu, qup }) |q| {
            a.free(q.dense);
            q.w.deinit();
            q.s.deinit();
            q.b.deinit();
        };

        var total_bytes: usize = 512;
        for ([_]Quant{ q0, q1, q2, qg, qu, qup }) |q| {
            total_bytes += std.mem.sliceAsBytes(q.w.floats()).len + std.mem.sliceAsBytes(q.s.floats()).len * 2 + 64;
        }
        const shared_q = try ctx.alloc((total_bytes + 512) / 4);
        defer shared_q.deinit();
        const sb_bytes = std.mem.sliceAsBytes(shared_q.floats());
        @memset(sb_bytes, 0);
        const Slice = struct { w: u64, s: u64, b: u64 };
        var slices: [6]Slice = undefined;
        var cursor: u64 = 7;
        for ([_]Quant{ q0, q1, q2, qg, qu, qup }, 0..) |q, idx| {
            const wb = std.mem.sliceAsBytes(q.w.floats());
            const sbb = std.mem.sliceAsBytes(q.s.floats());
            const bbb = std.mem.sliceAsBytes(q.b.floats());
            slices[idx].w = cursor;
            @memcpy(sb_bytes[cursor..][0..wb.len], wb);
            cursor += wb.len + 11;
            slices[idx].s = cursor;
            @memcpy(sb_bytes[cursor..][0..sbb.len], sbb);
            cursor += sbb.len + 7;
            slices[idx].b = cursor;
            @memcpy(sb_bytes[cursor..][0..bbb.len], bbb);
            cursor += bbb.len + 13;
        }

        const bf_m: u32 = 19;
        const bf_n: u32 = 1024;
        const bf_w_bytes: usize = bf_m * bf_n * 2;
        const bf_buf = try ctx.alloc((bf_w_bytes + 256) / 4);
        defer bf_buf.deinit();
        const bf_bytes = std.mem.sliceAsBytes(bf_buf.floats());
        @memset(bf_bytes, 0);
        const bf_off: u64 = 7;
        const bf_u16 = std.mem.bytesAsSlice(u16, bf_bytes[bf_off..][0..bf_w_bytes]);
        for (0..bf_m * bf_n) |i| bf_u16[i] = bf16(rand.floatNorm(f32) * 0.25);

        const xs: u32 = n;
        const ys: u32 = 40;
        for ([_]u32{ 3, 7, 8 }) |rows| {
            const y_m0_ref = x_cap_rows * xs;
            const y_m1_ref = y_m0_ref + rows * ys;
            const y_m2_ref = y_m1_ref + rows * ys;
            const y_m0_new = y_m2_ref + rows * ys;
            const y_m1_new = y_m0_new + rows * ys;
            const y_m2_new = y_m1_new + rows * ys;
            const y_glu_ref = y_m2_new + rows * ys;
            const y_glu_new = y_glu_ref + rows * ys;
            const x_up_off = y_glu_new + rows * ys;
            const hcn_off = x_up_off + x_cap_rows * low_w;
            const gate_off = hcn_off + rows * hc_dim;
            const mix_ref = gate_off + rows * hc_dim;
            const mix_new = mix_ref + rows * H_mix;
            const bf_ref = mix_new + rows * H_mix;
            const bf_new = bf_ref + rows * ys;
            const ab = try ctx.alloc(bf_new + rows * ys);
            defer ab.deinit();
            const af = ab.floats();
            @memset(af[0 .. x_cap_rows * xs], std.math.nan(f32));
            for (0..rows) |r| {
                for (0..xs) |c| af[r * xs + c] = rand.floatNorm(f32) * 0.20;
            }
            @memset(af[x_up_off .. x_up_off + x_cap_rows * low_w], std.math.nan(f32));
            for (0..rows * low_w) |i| af[x_up_off + i] = rand.floatNorm(f32) * 0.25;
            for (0..rows * hc_dim) |i| af[hcn_off + i] = rand.floatNorm(f32) * 0.4;

            var mx_ref: gpu.ParamsX = .{ .p = .{ .rows = rows, .x = 0, .xs = xs, .n = n, .group = 64, .flags = 0 }, .count = 3 };
            mx_ref.mat[0] = .{ .w = slices[0].w, .s = slices[0].s, .b = slices[0].b, .m = m0, .y = y_m0_ref, .ys = ys, .sdtype = 2, .bdtype = 2 };
            mx_ref.mat[1] = .{ .w = slices[1].w, .s = slices[1].s, .b = slices[1].b, .m = m1, .y = y_m1_ref, .ys = ys, .sdtype = 2, .bdtype = 2 };
            mx_ref.mat[2] = .{ .w = slices[2].w, .s = slices[2].s, .b = slices[2].b, .m = m2, .y = y_m2_ref, .ys = ys, .sdtype = 2, .bdtype = 2 };
            var mx_new = mx_ref;
            mx_new.p.flags = gpu.flag_rows8_pad;
            mx_new.mat[0].y = y_m0_new;
            mx_new.mat[1].y = y_m1_new;
            mx_new.mat[2].y = y_m2_new;
            const m_tiles: usize = ((m0 + 15) / 16) + ((m1 + 15) / 16) + ((m2 + 15) / 16);
            try gpu.dispatch(ctx, "mk_mlx_q4_g64_multi_s1_m8n16", &.{ shared_q, ab }, &mx_ref, m_tiles * 32, 32);
            try gpu.dispatch(ctx, "mk_q4_g64_fp32_mma_multi_sk4_bn16_bk32_fast", &.{ shared_q, ab }, &mx_new, m_tiles * 128, 128);

            var gx_ref: gpu.ParamsX = .{ .p = .{ .rows = rows, .x = 0, .xs = xs, .y = y_glu_ref, .ys = ys, .n = n, .m = glu_m, .group = 64, .flags = 0 }, .count = 2, .act_a = 1, .act_b = 0, .kind = 1 };
            gx_ref.mat[0] = .{ .w = slices[3].w, .s = slices[3].s, .b = slices[3].b, .m = glu_m, .y = y_glu_ref, .ys = ys, .sdtype = 2, .bdtype = 2 };
            gx_ref.mat[1] = .{ .w = slices[4].w, .s = slices[4].s, .b = slices[4].b, .m = glu_m, .y = y_glu_ref, .ys = ys, .sdtype = 2, .bdtype = 2 };
            var gx_new = gx_ref;
            gx_new.p.flags = gpu.flag_rows8_pad;
            gx_new.p.y = y_glu_new;
            gx_new.mat[0].y = y_glu_new;
            gx_new.mat[1].y = y_glu_new;
            try gpu.dispatch(ctx, "mk_mlx_q4_g64_glu_verify_r1", &.{ shared_q, ab }, &gx_ref, @as(usize, glu_m) * 32, 128);
            try gpu.dispatch(ctx, "mk_q4_g64_fp32_mma_glu_intg_sk8_bn8_u4_fast", &.{ shared_q, ab }, &gx_new, ((glu_m + 7) / 8) * 256, 256);

            const p_up: gpu.Params = .{ .w = slices[5].w, .s = slices[5].s, .b = slices[5].b, .rows = rows, .x = x_up_off, .xs = low_w, .y = gate_off, .ys = hc_dim, .n = low_w, .m = hc_dim, .bits = 4, .group = 64, .sdtype = 2, .bdtype = 2 };
            const p_mix: gpu.Params = .{ .rows = rows, .x = hcn_off, .xs = hc_dim, .y = gate_off, .ys = hc_dim, .z = mix_ref, .zs = H_mix, .n = H_mix, .heads = streams };
            const p_hup_new: gpu.Params = .{ .w = slices[5].w, .s = slices[5].s, .b = slices[5].b, .rows = rows, .x = x_up_off, .xs = low_w, .z = hcn_off, .zs = hc_dim, .y = mix_new, .ys = H_mix, .n = low_w, .m = H_mix, .heads = streams, .bits = 4, .group = 64, .sdtype = 2, .bdtype = 2, .flags = gpu.flag_rows8_pad };
            try gpu.dispatch(ctx, "mk_mlx_q4_g64_verify_r1", &.{ shared_q, shared_q, shared_q, ab }, &p_up, @as(usize, hc_dim) * 32, 128);
            try gpu.dispatch(ctx, "mk_hyper_mix", &.{ab}, &p_mix, @as(usize, rows) * H_mix, 256);
            try gpu.dispatch(ctx, "mk_q4_g64_hyper_up_mix_fp32_4s_u4_fast", &.{ shared_q, shared_q, shared_q, ab }, &p_hup_new, ((H_mix + 7) / 8) * 128, 128);

            const p_bf_ref: gpu.Params = .{ .w = bf_off, .dtype = 2, .rows = rows, .x = 0, .xs = xs, .y = bf_ref, .ys = ys, .n = bf_n, .m = bf_m, .flags = 0 };
            var p_bf_new = p_bf_ref;
            p_bf_new.y = bf_new;
            p_bf_new.flags = gpu.flag_rows8_pad;
            try gpu.dispatch(ctx, "mk_bf16_verify_r1", &.{ bf_buf, ab }, &p_bf_ref, @as(usize, bf_m) * 32, 128);
            try gpu.dispatch(ctx, "mk_bf16_fp32_mma_intg_sk8_bn4_128B_fast", &.{ bf_buf, ab }, &p_bf_new, ((bf_m + 3) / 4) * 256, 256);
            try ctx.finish();

            for (0..rows) |r| {
                for (0..m0) |c| try close(af[y_m0_ref + r * ys + c], af[y_m0_new + r * ys + c], @max(@as(f32, 1.0e-4), @abs(af[y_m0_ref + r * ys + c]) * 1.0e-4));
                for (0..m1) |c| try close(af[y_m1_ref + r * ys + c], af[y_m1_new + r * ys + c], @max(@as(f32, 1.0e-4), @abs(af[y_m1_ref + r * ys + c]) * 1.0e-4));
                for (0..m2) |c| try close(af[y_m2_ref + r * ys + c], af[y_m2_new + r * ys + c], @max(@as(f32, 1.0e-4), @abs(af[y_m2_ref + r * ys + c]) * 1.0e-4));
                for (0..glu_m) |c| try close(af[y_glu_ref + r * ys + c], af[y_glu_new + r * ys + c], @max(@as(f32, 1.0e-4), @abs(af[y_glu_ref + r * ys + c]) * 1.0e-4));
                for (0..H_mix) |c| try close(af[mix_ref + r * H_mix + c], af[mix_new + r * H_mix + c], @max(@as(f32, 1.0e-4), @abs(af[mix_ref + r * H_mix + c]) * 1.0e-4));
                for (0..bf_m) |c| try close(af[bf_ref + r * ys + c], af[bf_new + r * ys + c], @max(@as(f32, 1.0e-4), @abs(af[bf_ref + r * ys + c]) * 1.0e-4));
            }
        }
    }

    // 3. Draft kernels: df_multi_bf16_mma_m8n8_coal_sk4 (accuracy + 0-ULP rows=1 vs rows=5,8) & df_mlx_q4_g64_half_mma_1s_bn32_bk32_notrans
    {
        const k: u32 = 512;
        const m0: u32 = 64;
        const m1: u32 = 40;
        const m2: u32 = 32;
        const xs: u32 = k + 4;
        const ys: u32 = 72;
        const w0_words = (m0 * k + 1) / 2;
        const w1_words = (m1 * k + 1) / 2;
        const w2_words = (m2 * k + 1) / 2;
        const w_buf = try ctx.alloc(w0_words + w1_words + w2_words + 64);
        defer w_buf.deinit();
        const wb_bytes = std.mem.sliceAsBytes(w_buf.floats());
        @memset(wb_bytes, 0);
        const w0_off: u64 = 0;
        const w1_off: u64 = std.mem.alignForward(u64, @as(u64, w0_words) * 4, 16);
        const w2_off: u64 = std.mem.alignForward(u64, w1_off + @as(u64, w1_words) * 4, 16);
        const w0_u16 = std.mem.bytesAsSlice(u16, wb_bytes[w0_off..][0 .. m0 * k * 2]);
        const w1_u16 = std.mem.bytesAsSlice(u16, wb_bytes[w1_off..][0 .. m1 * k * 2]);
        const w2_u16 = std.mem.bytesAsSlice(u16, wb_bytes[w2_off..][0 .. m2 * k * 2]);
        for (w0_u16) |*v| v.* = bf16(rand.floatNorm(f32) * 0.25);
        for (w1_u16) |*v| v.* = bf16(rand.floatNorm(f32) * 0.25);
        for (w2_u16) |*v| v.* = bf16(rand.floatNorm(f32) * 0.25);

        const max_rows: u32 = 8;
        const x_buf = try ctx.alloc(max_rows * xs);
        const y_batch = try ctx.alloc(3 * max_rows * ys);
        const y_one = try ctx.alloc(3 * max_rows * ys);
        defer {
            x_buf.deinit();
            y_batch.deinit();
            y_one.deinit();
        }
        const xf = x_buf.floats();
        for (xf) |*v| v.* = rand.floatNorm(f32);

        const n_tiles: usize = (m0 / 8) + (m1 / 8) + (m2 / 8);
        for ([_]u32{ 5, 8 }) |rows| {
            @memset(y_batch.floats(), -999.0);
            @memset(y_one.floats(), -999.0);
            var mx: gpu.ParamsX = .{ .p = .{ .rows = rows, .x = 0, .xs = xs, .n = k, .flags = gpu.flag_round_out }, .count = 3 };
            mx.mat[0] = .{ .w = w0_off, .m = m0, .y = 0, .ys = ys };
            mx.mat[1] = .{ .w = w1_off, .m = m1, .y = max_rows * ys, .ys = ys };
            mx.mat[2] = .{ .w = w2_off, .m = m2, .y = 2 * max_rows * ys, .ys = ys };
            try gpu.dispatch(ctx, "df_multi_bf16_mma_m8n8_coal_sk4", &.{ x_buf, w_buf, y_batch }, &mx, n_tiles * 128, 128);
            for (0..rows) |r| {
                var m1x = mx;
                m1x.p.rows = 1;
                m1x.p.row0 = @intCast(r);
                try gpu.dispatch(ctx, "df_multi_bf16_mma_m8n8_coal_sk4", &.{ x_buf, w_buf, y_one }, &m1x, n_tiles * 128, 128);
            }
            try ctx.finish();

            const bu = y_batch.structs(u32);
            const ou = y_one.structs(u32);
            const mats_m = [_]u32{ m0, m1, m2 };
            const mats_u16 = [_][]align(1) const u16{ w0_u16, w1_u16, w2_u16 };
            for (0..3) |mi| {
                const y_base = @as(usize, mi) * max_rows * ys;
                for (0..rows) |r| {
                    try testing.expectEqualSlices(u32, ou[y_base + r * ys ..][0..mats_m[mi]], bu[y_base + r * ys ..][0..mats_m[mi]]);
                    for (0..mats_m[mi]) |j| {
                        var ref_sum: f64 = 0.0;
                        for (0..k) |kk| ref_sum += fromBf16(bf16(xf[r * xs + kk])) * fromBf16(mats_u16[mi][j * k + kk]);
                        const ref_v = fromBf16(bf16(@floatCast(ref_sum)));
                        try close(ref_v, y_batch.floats()[y_base + r * ys + j], @max(@as(f32, 2.0e-2), @abs(ref_v) * 2.0e-2));
                    }
                }
            }
        }
    }

    // df_mlx_q4_g64_half_mma_1s_bn32_bk32_notrans with odd byte offsets and exact rows buffer (rows = 1, 5, 8)
    {
        const n: u32 = 512;
        const m: u32 = 51;
        const xs = n + 4;
        const ys = m + 4;
        const q = try quantize(ctx, a, &prng, m, n, 64);
        defer {
            a.free(q.dense);
            q.w.deinit();
            q.s.deinit();
            q.b.deinit();
        }
        const w_bytes = std.mem.sliceAsBytes(q.w.floats()).len;
        const s_bytes = std.mem.sliceAsBytes(q.s.floats()).len;
        const packed_q = try ctx.alloc((w_bytes + s_bytes * 2 + 512) / 4);
        defer packed_q.deinit();
        const pb = std.mem.sliceAsBytes(packed_q.floats());
        @memset(pb, 0);
        const w_off: u64 = 7;
        const s_off: u64 = w_off + w_bytes + 3;
        const b_off: u64 = s_off + s_bytes + 1;
        @memcpy(pb[w_off..][0..w_bytes], std.mem.sliceAsBytes(q.w.floats()));
        @memcpy(pb[s_off..][0..s_bytes], std.mem.sliceAsBytes(q.s.floats()));
        @memcpy(pb[b_off..][0..s_bytes], std.mem.sliceAsBytes(q.b.floats()));

        for ([_]u32{ 1, 5, 8 }) |rows| {
            const src_buf = try ctx.alloc(rows * xs);
            const dst_ref = try ctx.alloc(rows * ys);
            const dst_new = try ctx.alloc(rows * ys);
            defer {
                src_buf.deinit();
                dst_ref.deinit();
                dst_new.deinit();
            }
            for (src_buf.floats()) |*v| v.* = rand.floatNorm(f32) * 0.25;
            @memset(dst_ref.floats(), -99.0);
            @memset(dst_new.floats(), -99.0);
            const p: gpu.Params = .{
                .w = w_off, .s = s_off, .b = b_off,
                .rows = rows, .x = 0, .xs = xs, .y = 0, .ys = ys,
                .n = n, .m = m, .bits = 4, .group = 64, .sdtype = 2, .bdtype = 2,
                .flags = 0,
            };
            try gpu.dispatch(ctx, "df_mlx_q4_g64_half_mma_1s_bn16_bk32", &.{ src_buf, packed_q, packed_q, packed_q, dst_ref }, &p, ((@as(usize, m) + 15) / 16) * 32, 32);
            try gpu.dispatch(ctx, "df_mlx_q4_g64_half_mma_1s_bn32_bk32_notrans", &.{ src_buf, packed_q, packed_q, packed_q, dst_new }, &p, ((@as(usize, m) + 31) / 32) * 32, 32);
            try ctx.finish();
            for (0..rows) |r| {
                for (0..m) |c| {
                    const rv = dst_ref.floats()[r * ys + c];
                    const nv = dst_new.floats()[r * ys + c];
                    try close(rv, nv, @max(@as(f32, 2.0e-2), @abs(rv) * 3.0e-2));
                }
            }
        }
    }
}

test "Wave 8: 4-bucket concurrent indirect MoE, hoisted streaming linears, draft 4s_bn64_bk64, and register top16 shards=128" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const ctx = try gpu.open();
    defer ctx.deinit();
    var prng = rng(808);
    const rand = prng.random();

    // 1. 4-bucket MoE task builder + concurrent indirect Gate+Up & Down (including bc=1..8 and empty buckets grid.y=0)
    {
        const E: u32 = 16;
        const m_top: u32 = 8;
        const H_in: u32 = 1024;
        const inter_g: u32 = 512;
        const H_out: u32 = 64;

        const qg = try quantize(ctx, a, &prng, E * inter_g, H_in, 64);
        const qu = try quantize(ctx, a, &prng, E * inter_g, H_in, 64);
        const qd = try quantize(ctx, a, &prng, E * H_out, inter_g, 64);
        const qsh = try quantize(ctx, a, &prng, 1, H_in, 64);
        defer for ([_]Quant{ qg, qu, qd, qsh }) |q| {
            a.free(q.dense);
            q.w.deinit();
            q.s.deinit();
            q.b.deinit();
        };
        const Unal = struct { buf: metal.Buffer, w: u64, s: u64, b: u64 };
        const makeUnaligned = struct {
            fn make(mctx: metal.Context, q: Quant, off: u64) !Unal {
                const wb = std.mem.sliceAsBytes(q.w.floats());
                const sb = std.mem.sliceAsBytes(q.s.floats());
                const bb = std.mem.sliceAsBytes(q.b.floats());
                const buf = try mctx.alloc((wb.len + sb.len + bb.len + 256) / 4);
                const dst = std.mem.sliceAsBytes(buf.floats());
                @memset(dst, 0);
                const wo: u64 = off;
                const so: u64 = wo + wb.len + off;
                const bo: u64 = so + sb.len + off;
                @memcpy(dst[wo..][0..wb.len], wb);
                @memcpy(dst[so..][0..sb.len], sb);
                @memcpy(dst[bo..][0..bb.len], bb);
                return .{ .buf = buf, .w = wo, .s = so, .b = bo };
            }
        }.make;
        const ug = try makeUnaligned(ctx, qg, 15);
        const uu = try makeUnaligned(ctx, qu, 13);
        const ud = try makeUnaligned(ctx, qd, 15);
        const ush = try makeUnaligned(ctx, qsh, 7);
        defer for ([_]Unal{ ug, uu, ud, ush }) |u| u.buf.deinit();

        const max_rows: u32 = 8;
        const x_off: usize = 0;
        const lg_off: usize = x_off + max_rows * H_in;
        const rt_off: usize = lg_off + max_rows * E;
        const sc_ref: usize = rt_off + max_rows * 2 * m_top;
        const sc_b4: usize = sc_ref + max_rows;
        const gu_ref: usize = sc_b4 + max_rows;
        const gu_b4: usize = gu_ref + max_rows * m_top * inter_g;
        const dn_ref: usize = gu_b4 + max_rows * m_top * inter_g;
        const dn_b4: usize = dn_ref + max_rows * H_out;
        const ab = try ctx.alloc(dn_b4 + max_rows * H_out);
        defer ab.deinit();
        const af = ab.floats();

        const gb_uni = try ctx.alloc(4096);
        const gb_b4 = try ctx.alloc(4096);
        const tmp_uni = try ctx.alloc(max_rows * m_top * H_out);
        const tmp_b4 = try ctx.alloc(max_rows * m_top * H_out);
        defer {
            gb_uni.deinit();
            gb_b4.deinit();
            tmp_uni.deinit();
            tmp_b4.deinit();
        }

        // Case A: rows=8 (expert 0 appears 8 times -> 2 b4 chunks; expert 1 appears 6 times -> b4+b2; expert 2=3 times; expert 3=2 times; others=1)
        // Case B: rows=2 (distinct top-k experts per row except 1 shared pair -> b3 and b4 buckets EMPTY, grid.y=0)
        for ([_]u32{ 8, 2 }) |rows| {
            @memset(af, 0.0);
            for (0..rows * H_in) |i| af[x_off + i] = rand.floatNorm(f32) * 0.25;
            for (0..rows) |r| {
                for (0..E) |e| af[lg_off + r * E + e] = @as(f32, @floatFromInt((r * 7 + e) % 13)) * 0.01;
            }
            if (rows == 8) {
                for (0..8) |r| af[lg_off + r * E + 0] = 12.0; // bc=8 -> b4 x 2
                for (0..6) |r| af[lg_off + r * E + 1] = 11.0; // bc=6 -> b4 + b2
                for (0..3) |r| af[lg_off + r * E + 2] = 10.0; // bc=3 -> b3
                for (0..2) |r| af[lg_off + r * E + 3] = 9.0;  // bc=2 -> b2
                for (0..rows) |r| {
                    af[lg_off + r * E + ((r + 4) % 12 + 4)] = 8.5;
                    af[lg_off + r * E + ((r + 7) % 12 + 4)] = 8.0;
                    af[lg_off + r * E + ((r + 9) % 12 + 4)] = 7.5;
                    af[lg_off + r * E + 15] = 7.0;
                }
            } else {
                // Only b1 and b2 non-empty; b3 and b4 strictly 0
                af[lg_off + 0 * E + 0] = 12.0;
                af[lg_off + 1 * E + 0] = 12.0;
                for (1..m_top) |k| {
                    af[lg_off + 0 * E + k] = 10.0;
                    af[lg_off + 1 * E + (k + m_top)] = 10.0;
                }
            }
            @memset(tmp_uni.floats(), -88.0);
            @memset(tmp_b4.floats(), -77.0);
            @memset(gb_uni.structs(u32), 0);
            @memset(gb_b4.structs(u32), 0);

            const gu_ntiles = (inter_g + 3) / 4;
            const dn_ntiles_uni = (H_out + 7) / 8;
            const dn_ntiles_b4 = (H_out + 15) / 16;

            var shx_ref: gpu.ParamsX = .{
                .p = .{ .rows = rows, .x = lg_off, .xs = E, .y = rt_off, .ys = 2 * m_top, .z = x_off, .zs = H_in, .every = sc_ref, .pad_k = 1, .n = E, .m = m_top, .dim = H_in, .pad_r = gu_ntiles, .taps = dn_ntiles_uni },
                .count = 1,
            };
            shx_ref.mat[0] = .{ .w = ush.w, .s = ush.s, .b = ush.b, .m = 1, .sdtype = 2, .bdtype = 2 };
            try gpu.dispatch(ctx, "mk_qwen4_sh_scalar_route_tasks", &.{ ush.buf, ush.buf, ush.buf, ab, gb_uni }, &shx_ref, 256, 256);

            var shx_b4 = shx_ref;
            shx_b4.p.every = sc_b4;
            shx_b4.p.taps = dn_ntiles_b4;
            try gpu.dispatch(ctx, "mk_qwen4_sh_scalar_route_tasks_b4", &.{ ush.buf, ush.buf, ush.buf, ab, gb_b4 }, &shx_b4, 256, 256);

            var gux_ref: gpu.ParamsX = .{
                .p = .{ .rows = rows, .x = x_off, .xs = H_in, .y = gu_ref, .ys = m_top * inter_g, .z = rt_off, .zs = 2 * m_top, .n = H_in, .m = inter_g, .heads = m_top, .dim = E, .bits = 4, .group = 64, .flags = 0 },
                .count = 2, .act_a = 1, .act_b = 0, .kind = 1,
            };
            gux_ref.mat[0] = .{ .w = ug.w, .s = ug.s, .b = ug.b, .m = inter_g, .sdtype = 2, .bdtype = 2 };
            gux_ref.mat[1] = .{ .w = uu.w, .s = uu.s, .b = uu.b, .m = inter_g, .sdtype = 2, .bdtype = 2 };
            try gpu.dispatchIndirect(ctx, "mk_mlx_moe_gate_up_q4_unified_fp32", &.{ ug.buf, ug.buf, ug.buf, uu.buf, uu.buf, uu.buf, ab, gb_uni }, &gux_ref, gb_uni, 0, 128);

            var gux_b4 = gux_ref;
            gux_b4.p.y = gu_b4;
            const gu_bufs = [_]metal.Buffer{ ug.buf, ug.buf, ug.buf, uu.buf, uu.buf, uu.buf, ab, gb_b4 };
            var cctx = ctx;
            try gpu.dispatchIndirect(cctx, "mk_mlx_moe_gate_up_q4_b1_fp32", &gu_bufs, &gux_b4, gb_b4, 0, 128);
            cctx.nano_dispatch_flags = gpu.d2_concurrent;
            try gpu.dispatchIndirect(cctx, "mk_mlx_moe_gate_up_q4_b2_fp32", &gu_bufs, &gux_b4, gb_b4, 12, 128);
            try gpu.dispatchIndirect(cctx, "mk_mlx_moe_gate_up_q4_b3_fp32", &gu_bufs, &gux_b4, gb_b4, 24, 128);
            try gpu.dispatchIndirect(cctx, "mk_mlx_moe_gate_up_q4_b4_fp32", &gu_bufs, &gux_b4, gb_b4, 36, 128);

            const dn_ref_p: gpu.Params = .{
                .w = ud.w, .s = ud.s, .b = ud.b,
                .rows = rows, .x = gu_ref, .xs = m_top * inter_g, .y = dn_ref, .ys = H_out, .z = rt_off, .zs = 2 * m_top,
                .n = inter_g, .m = H_out, .heads = m_top, .dim = E, .bits = 4, .group = 64, .sdtype = 2, .bdtype = 2,
            };
            try gpu.dispatchIndirect(ctx, "mk_mlx_moe_down_q4_unified_fp32", &.{ ud.buf, ud.buf, ud.buf, ab, gb_uni, tmp_uni }, &dn_ref_p, gb_uni, 12, 128);
            const red_threads = @as(usize, rows) * (H_out / 4);
            try gpu.dispatch(ctx, "mk_mlx_moe_reduce_slots", &.{ tmp_uni, ab }, &dn_ref_p, red_threads, @min(red_threads, 256));

            var dn_b4_p = dn_ref_p;
            dn_b4_p.x = gu_b4;
            dn_b4_p.y = dn_b4;
            const dn_bufs = [_]metal.Buffer{ ud.buf, ud.buf, ud.buf, ab, gb_b4, tmp_b4 };
            try gpu.dispatchIndirect(ctx, "mk_mlx_moe_down_q4_b1_fp32", &dn_bufs, &dn_b4_p, gb_b4, 48, 128);
            cctx.nano_dispatch_flags = gpu.d2_concurrent;
            try gpu.dispatchIndirect(cctx, "mk_mlx_moe_down_q4_b2_fp32", &dn_bufs, &dn_b4_p, gb_b4, 60, 128);
            try gpu.dispatchIndirect(cctx, "mk_mlx_moe_down_q4_b3_fp32", &dn_bufs, &dn_b4_p, gb_b4, 72, 128);
            try gpu.dispatchIndirect(cctx, "mk_mlx_moe_down_q4_b4_fp32", &dn_bufs, &dn_b4_p, gb_b4, 84, 128);
            try gpu.dispatch(ctx, "mk_mlx_moe_reduce_slots", &.{ tmp_b4, ab }, &dn_b4_p, red_threads, @min(red_threads, 256));
            try ctx.finish();

            if (rows == 2) {
                const gb4 = gb_b4.structs(u32);
                try testing.expectEqual(@as(u32, 0), gb4[26]);
                try testing.expectEqual(@as(u32, 0), gb4[27]);
            }
            for (0..rows) |r| try close(af[sc_ref + r], af[sc_b4 + r], 1.0e-5);
            for (0..rows * m_top * inter_g) |i| {
                const rv = af[gu_ref + i];
                try close(rv, af[gu_b4 + i], @max(@as(f32, 1.0e-4), @abs(rv) * 1.0e-4));
            }
            for (0..rows * H_out) |i| {
                const rv = af[dn_ref + i];
                try close(rv, af[dn_b4 + i], @max(@as(f32, 1.0e-4), @abs(rv) * 1.0e-4));
            }
        }
    }

    // 2. Hoisted streaming linear kernels with odd byte offsets and NaN poison rows
    {
        const Spec = struct {
            name: [:0]const u8,
            ref_name: [:0]const u8,
            ref_tg: u32,
            ref_div: u32,
            n: u32,
            m: u32,
            grid_tg: u32,
            tg: u32,
            rows_list: [2]u32,
            pad_k: u32 = 0,
            heads: u32 = 0,
        };
        const specs = [_]Spec{
            .{ .name = "mk_q4_g64_fp32_stream_sk8_r1_r4", .ref_name = "mk_q4_g64_fp32_mma_intg_sk16_bn8", .ref_tg = 512, .ref_div = 8, .n = 8192, .m = 29, .grid_tg = 29, .tg = 256, .rows_list = .{ 2, 4 } },
            .{ .name = "mk_q4_g64_fp32_stream_sk8_r1_r4", .ref_name = "mk_q4_g64_fp32_mma_intg_sk16_bn8", .ref_tg = 512, .ref_div = 8, .n = 8192, .m = 36, .grid_tg = 36, .tg = 256, .rows_list = .{ 2, 4 }, .pad_k = 16, .heads = 4 },
            .{ .name = "mk_q4_g64_fp32_stream_sk4_r1_r8", .ref_name = "mk_q4_g64_fp32_mma_intg_sk8_bn8", .ref_tg = 256, .ref_div = 8, .n = 4096, .m = 36, .grid_tg = 36, .tg = 128, .rows_list = .{ 5, 8 }, .pad_k = 16, .heads = 4 },
            .{ .name = "mk_q4_g64_fp32_stream_k512_r4", .ref_name = "mk_q4_g64_fp32_mma_intg_sk4_bn8", .ref_tg = 128, .ref_div = 8, .n = 512, .m = 35, .grid_tg = (35 + 7) / 8, .tg = 128, .rows_list = .{ 2, 4 } },
            .{ .name = "mk_q4_g64_fp32_stream_r1_r2", .ref_name = "mk_q4_g64_fp32_mma_intg_sk8_bn8", .ref_tg = 256, .ref_div = 8, .n = 1024, .m = 35, .grid_tg = (35 + 3) / 4, .tg = 128, .rows_list = .{ 2, 2 } },
            .{ .name = "mk_q4_g64_fp32_stream_r1_r3", .ref_name = "mk_q4_g64_fp32_mma_intg_sk8_bn8", .ref_tg = 256, .ref_div = 8, .n = 1024, .m = 35, .grid_tg = (35 + 3) / 4, .tg = 128, .rows_list = .{ 3, 3 } },
        };
        for (specs) |sp| {
            const q = try quantize(ctx, a, &prng, sp.m, sp.n, 64);
            defer {
                a.free(q.dense);
                q.w.deinit();
                q.s.deinit();
                q.b.deinit();
            }
            const w_bytes = std.mem.sliceAsBytes(q.w.floats()).len;
            const s_bytes = std.mem.sliceAsBytes(q.s.floats()).len;
            const packed_q = try ctx.alloc((w_bytes + s_bytes * 2 + 512) / 4);
            defer packed_q.deinit();
            const pb = std.mem.sliceAsBytes(packed_q.floats());
            @memset(pb, 0);
            const w_off: u64 = 13;
            const s_off: u64 = w_off + w_bytes + 5;
            const b_off: u64 = s_off + s_bytes + 3;
            @memcpy(pb[w_off..][0..w_bytes], std.mem.sliceAsBytes(q.w.floats()));
            @memcpy(pb[s_off..][0..s_bytes], std.mem.sliceAsBytes(q.s.floats()));
            @memcpy(pb[b_off..][0..s_bytes], std.mem.sliceAsBytes(q.b.floats()));

            const xs = sp.n + 4;
            const ys = sp.m + 4;
            const x_cap_rows: u32 = 8;
            for (sp.rows_list) |rows| {
                const ab = try ctx.alloc(x_cap_rows * xs + 2 * x_cap_rows * ys);
                defer ab.deinit();
                const af = ab.floats();
                @memset(af[0 .. x_cap_rows * xs], std.math.nan(f32));
                const x_scale: f32 = if (sp.n >= 4096) 0.12 else 0.25;
                for (0..rows) |r| {
                    for (0..sp.n) |c| af[r * xs + c] = rand.floatNorm(f32) * x_scale;
                }
                const y_ref_off = x_cap_rows * xs;
                const y_new_off = y_ref_off + x_cap_rows * ys;
                @memset(af[y_ref_off..], -99.0);

                var p_ref: gpu.Params = .{
                    .w = w_off, .s = s_off, .b = b_off,
                    .rows = rows, .x = 0, .xs = xs, .y = y_ref_off, .ys = ys,
                    .n = sp.n, .m = sp.m, .bits = 4, .group = 64, .sdtype = 2, .bdtype = 2,
                    .pad_k = sp.pad_k, .heads = sp.heads, .flags = 0,
                };
                var p_new = p_ref;
                p_new.y = y_new_off;
                try gpu.dispatch(ctx, sp.ref_name, &.{ packed_q, packed_q, packed_q, ab }, &p_ref, ((@as(usize, sp.m) + sp.ref_div - 1) / sp.ref_div) * sp.ref_tg, sp.ref_tg);
                try gpu.dispatch(ctx, sp.name, &.{ packed_q, packed_q, packed_q, ab }, &p_new, @as(usize, sp.grid_tg) * sp.tg, sp.tg);
                try ctx.finish();

                for (0..rows) |r| {
                    for (0..sp.m) |c| {
                        const rv = af[y_ref_off + r * ys + c];
                        try close(rv, af[y_new_off + r * ys + c], @max(@as(f32, 1.0e-4), @abs(rv) * 1.0e-4));
                    }
                }
            }
        }
    }

    // glu_stream_sk2_r4/r8 + bf16_stream_sk8_r1_r4/sk4_r1_r8 + hyper_up_mix_stream_r4 + multi_stream_r2
    {
        const gn: u32 = 2048;
        const gm: u32 = 35;
        const qg = try quantize(ctx, a, &prng, gm, gn, 64);
        const qu = try quantize(ctx, a, &prng, gm, gn, 64);
        defer for ([_]Quant{ qg, qu }) |q| {
            a.free(q.dense);
            q.w.deinit();
            q.s.deinit();
            q.b.deinit();
        };
        const wb_g = std.mem.sliceAsBytes(qg.w.floats());
        const sb_g = std.mem.sliceAsBytes(qg.s.floats());
        const bb_g = std.mem.sliceAsBytes(qg.b.floats());
        const pbuf = try ctx.alloc((wb_g.len * 2 + sb_g.len * 4 + 512) / 4);
        defer pbuf.deinit();
        const pb = std.mem.sliceAsBytes(pbuf.floats());
        @memset(pb, 0);
        const gw_o: u64 = 11;
        const gs_o: u64 = gw_o + wb_g.len + 3;
        const gb_o: u64 = gs_o + sb_g.len + 5;
        const uw_o: u64 = gb_o + bb_g.len + 7;
        const us_o: u64 = uw_o + wb_g.len + 1;
        const ub_o: u64 = us_o + sb_g.len + 3;
        @memcpy(pb[gw_o..][0..wb_g.len], wb_g);
        @memcpy(pb[gs_o..][0..sb_g.len], sb_g);
        @memcpy(pb[gb_o..][0..bb_g.len], bb_g);
        @memcpy(pb[uw_o..][0..wb_g.len], std.mem.sliceAsBytes(qu.w.floats()));
        @memcpy(pb[us_o..][0..sb_g.len], std.mem.sliceAsBytes(qu.s.floats()));
        @memcpy(pb[ub_o..][0..bb_g.len], std.mem.sliceAsBytes(qu.b.floats()));

        const xs = gn + 4;
        const ys = gm + 4;
        const ab = try ctx.alloc(8 * xs + 2 * 8 * ys);
        defer ab.deinit();
        const af = ab.floats();
        for ([_]struct { rows: u32, name: [:0]const u8 }{
            .{ .rows = 3, .name = "mk_q4_g64_fp32_glu_stream_sk2_r4" },
            .{ .rows = 7, .name = "mk_q4_g64_fp32_glu_stream_sk2_r8" },
        }) |tc| {
            @memset(af[0 .. 8 * xs], std.math.nan(f32));
            for (0..tc.rows) |r| for (0..gn) |c| { af[r * xs + c] = rand.floatNorm(f32) * 0.2; };
            var x_ref: gpu.ParamsX = .{
                .p = .{ .rows = tc.rows, .x = 0, .xs = xs, .y = 8 * xs, .ys = ys, .n = gn, .group = 64 },
                .count = 2, .act_a = 1, .act_b = 0, .kind = 1,
            };
            x_ref.mat[0] = .{ .w = gw_o, .s = gs_o, .b = gb_o, .m = gm, .sdtype = 2, .bdtype = 2 };
            x_ref.mat[1] = .{ .w = uw_o, .s = us_o, .b = ub_o, .m = gm, .sdtype = 2, .bdtype = 2 };
            var x_new = x_ref;
            x_new.p.y = 8 * xs + 8 * ys;
            try gpu.dispatch(ctx, "mk_q4_g64_fp32_mma_glu_intg_sk8_bn8", &.{ pbuf, ab }, &x_ref, ((@as(usize, gm) + 7) / 8) * 256, 256);
            try gpu.dispatch(ctx, tc.name, &.{ pbuf, ab }, &x_new, @as(usize, gm) * 64, 64);
            try ctx.finish();
            for (0..tc.rows) |r| {
                for (0..gm) |c| {
                    const rv = af[8 * xs + r * ys + c];
                    try close(rv, af[8 * xs + 8 * ys + r * ys + c], @max(@as(f32, 1.0e-4), @abs(rv) * 1.0e-4));
                }
            }
        }
    }

    // bf16 router stream sk8_r1_r4 & sk4_r1_r8 + hyper_up_mix_stream_r4 + multi_stream_r2
    {
        const bn: u32 = 2048;
        const bm: u32 = 29;
        const w_off_b: u64 = 6;
        const w_buf = try ctx.alloc((bm * bn + 16) / 2);
        defer w_buf.deinit();
        const wb = std.mem.sliceAsBytes(w_buf.floats());
        @memset(wb, 0);
        const wu16 = std.mem.bytesAsSlice(u16, wb[w_off_b..][0 .. bm * bn * 2]);
        for (wu16) |*v| v.* = bf16(rand.floatNorm(f32) * 0.25);

        const xs = bn + 4;
        const ys = bm + 4;
        const ab = try ctx.alloc(8 * xs + 2 * 8 * ys);
        defer ab.deinit();
        const af = ab.floats();
        for ([_]struct { rows: u32, name: [:0]const u8, tg: u32 }{
            .{ .rows = 4, .name = "mk_bf16_fp32_stream_sk8_r1_r4", .tg = 256 },
            .{ .rows = 7, .name = "mk_bf16_fp32_stream_sk4_r1_r8", .tg = 128 },
        }) |tc| {
            @memset(af[0 .. 8 * xs], std.math.nan(f32));
            for (0..tc.rows) |r| for (0..bn) |c| { af[r * xs + c] = rand.floatNorm(f32) * 0.2; };
            var p_ref: gpu.Params = .{ .w = w_off_b, .rows = tc.rows, .x = 0, .xs = xs, .y = 8 * xs, .ys = ys, .n = bn, .m = bm };
            var p_new = p_ref;
            p_new.y = 8 * xs + 8 * ys;
            try gpu.dispatch(ctx, "mk_bf16_fp32_mma_intg_sk8_bn8", &.{ w_buf, ab }, &p_ref, ((@as(usize, bm) + 7) / 8) * 256, 256);
            try gpu.dispatch(ctx, tc.name, &.{ w_buf, ab }, &p_new, @as(usize, bm) * tc.tg, tc.tg);
            try ctx.finish();
            for (0..tc.rows) |r| {
                for (0..bm) |c| {
                    const rv = af[8 * xs + r * ys + c];
                    try close(rv, af[8 * xs + 8 * ys + r * ys + c], @max(@as(f32, 1.0e-4), @abs(rv) * 1.0e-4));
                }
            }
        }
    }

    {
        // hyper_up_mix_stream_r4 (rows=2,4, n=256, m=35, heads=4)
        const hm_m: u32 = 35;
        const hm_s: u32 = 4;
        const q = try quantize(ctx, a, &prng, hm_s * hm_m, 256, 64);
        defer {
            a.free(q.dense);
            q.w.deinit();
            q.s.deinit();
            q.b.deinit();
        }
        const wb = std.mem.sliceAsBytes(q.w.floats());
        const sb = std.mem.sliceAsBytes(q.s.floats());
        const pbuf = try ctx.alloc((wb.len + sb.len * 2 + 256) / 4);
        defer pbuf.deinit();
        const pb = std.mem.sliceAsBytes(pbuf.floats());
        @memset(pb, 0);
        const w_o: u64 = 15;
        const s_o: u64 = w_o + wb.len + 1;
        const b_o: u64 = s_o + sb.len + 3;
        @memcpy(pb[w_o..][0..wb.len], wb);
        @memcpy(pb[s_o..][0..sb.len], sb);
        @memcpy(pb[b_o..][0..sb.len], std.mem.sliceAsBytes(q.b.floats()));

        const xs: u32 = 260;
        const zs: u32 = hm_s * hm_m + 4;
        const ys: u32 = hm_m + 4;
        for ([_]u32{ 2, 4 }) |rows| {
            const ab = try ctx.alloc(8 * xs + 8 * zs + 2 * 8 * ys);
            defer ab.deinit();
            const af = ab.floats();
            @memset(af[0 .. 8 * xs + 8 * zs], std.math.nan(f32));
            const z_off = 8 * xs;
            const y_ref = z_off + 8 * zs;
            const y_new = y_ref + 8 * ys;
            for (0..rows) |r| {
                for (0..256) |c| af[r * xs + c] = rand.floatNorm(f32) * 0.25;
                for (0..hm_s * hm_m) |c| af[z_off + r * zs + c] = rand.floatNorm(f32) * 0.5;
            }
            var p_ref: gpu.Params = .{
                .w = w_o, .s = s_o, .b = b_o, .rows = rows, .x = 0, .xs = xs, .z = z_off, .zs = zs, .y = y_ref, .ys = ys,
                .n = 256, .m = hm_m, .heads = hm_s, .bits = 4, .group = 64, .sdtype = 2, .bdtype = 2,
            };
            var p_new = p_ref;
            p_new.y = y_new;
            try gpu.dispatch(ctx, "mk_q4_g64_hyper_up_mix_fp32_4s", &.{ pbuf, pbuf, pbuf, ab }, &p_ref, ((@as(usize, hm_m) + 7) / 8) * 128, 128);
            try gpu.dispatch(ctx, "mk_q4_g64_hyper_up_mix_stream_r4", &.{ pbuf, pbuf, pbuf, ab }, &p_new, ((@as(usize, hm_m) + 3) / 4) * 128, 128);
            try ctx.finish();
            for (0..rows) |r| {
                for (0..hm_m) |c| {
                    const rv = af[y_ref + r * ys + c];
                    try close(rv, af[y_new + r * ys + c], @max(@as(f32, 1.0e-4), @abs(rv) * 1.0e-4));
                }
            }
        }
    }

    {
        // mk_q4_g64_fp32_multi_stream_r2 (rows=2, n=1024, m={35,17,9}, odd offsets)
        const n: u32 = 1024;
        const ms = [_]u32{ 35, 17, 9 };
        var qs: [3]Quant = undefined;
        var total_bytes: usize = 512;
        for (0..3) |mi| {
            qs[mi] = try quantize(ctx, a, &prng, ms[mi], n, 64);
            total_bytes += std.mem.sliceAsBytes(qs[mi].w.floats()).len + std.mem.sliceAsBytes(qs[mi].s.floats()).len * 2 + 64;
        }
        defer for (qs) |q| {
            a.free(q.dense);
            q.w.deinit();
            q.s.deinit();
            q.b.deinit();
        };
        const pbuf = try ctx.alloc(total_bytes / 4);
        defer pbuf.deinit();
        const pb = std.mem.sliceAsBytes(pbuf.floats());
        @memset(pb, 0);
        var w_offs: [3]u64 = undefined;
        var s_offs: [3]u64 = undefined;
        var b_offs: [3]u64 = undefined;
        var cur: u64 = 7;
        for (0..3) |mi| {
            const wb = std.mem.sliceAsBytes(qs[mi].w.floats());
            const sb = std.mem.sliceAsBytes(qs[mi].s.floats());
            const bb = std.mem.sliceAsBytes(qs[mi].b.floats());
            w_offs[mi] = cur;
            @memcpy(pb[cur..][0..wb.len], wb);
            cur += wb.len + 3;
            s_offs[mi] = cur;
            @memcpy(pb[cur..][0..sb.len], sb);
            cur += sb.len + 5;
            b_offs[mi] = cur;
            @memcpy(pb[cur..][0..bb.len], bb);
            cur += bb.len + 7;
        }
        const xs = n + 4;
        const ys: u32 = 40;
        const ab = try ctx.alloc(8 * xs + 2 * 3 * 8 * ys);
        defer ab.deinit();
        const af = ab.floats();
        @memset(af[0 .. 8 * xs], std.math.nan(f32));
        for (0..2) |r| for (0..n) |c| { af[r * xs + c] = rand.floatNorm(f32) * 0.2; };
        var mx_ref: gpu.ParamsX = .{ .p = .{ .rows = 2, .x = 0, .xs = xs, .n = n, .group = 64 }, .count = 3 };
        var mx_new = mx_ref;
        var tiles_ref: usize = 0;
        var tiles_new: usize = 0;
        for (0..3) |mi| {
            mx_ref.mat[mi] = .{ .w = w_offs[mi], .s = s_offs[mi], .b = b_offs[mi], .m = ms[mi], .y = @intCast(8 * xs + mi * 8 * ys), .ys = ys, .sdtype = 2, .bdtype = 2 };
            mx_new.mat[mi] = .{ .w = w_offs[mi], .s = s_offs[mi], .b = b_offs[mi], .m = ms[mi], .y = @intCast(8 * xs + (3 + mi) * 8 * ys), .ys = ys, .sdtype = 2, .bdtype = 2 };
            tiles_ref += (ms[mi] + 15) / 16;
            tiles_new += (ms[mi] + 3) / 4;
        }
        try gpu.dispatch(ctx, "mk_q4_g64_fp32_mma_multi_1s_bn16_bk32", &.{ pbuf, ab }, &mx_ref, tiles_ref * 32, 32);
        try gpu.dispatch(ctx, "mk_q4_g64_fp32_multi_stream_r2", &.{ pbuf, ab }, &mx_new, tiles_new * 128, 128);
        try ctx.finish();
        for (0..3) |mi| {
            for (0..2) |r| {
                for (0..ms[mi]) |c| {
                    const rv = af[mx_ref.mat[mi].y + r * ys + c];
                    try close(rv, af[mx_new.mat[mi].y + r * ys + c], @max(@as(f32, 1.0e-4), @abs(rv) * 1.0e-4));
                }
            }
        }
    }

    // 3. df_mlx_q4_g64_half_mma_4s_bn64_bk64_fast (odd +13B, partial last tile m=147, NaN poison in rows..7)
    {
        const n: u32 = 512;
        const m: u32 = 147;
        const xs = n + 4;
        const ys = m + 4;
        const q = try quantize(ctx, a, &prng, m, n, 64);
        defer {
            a.free(q.dense);
            q.w.deinit();
            q.s.deinit();
            q.b.deinit();
        }
        const w_bytes = std.mem.sliceAsBytes(q.w.floats()).len;
        const s_bytes = std.mem.sliceAsBytes(q.s.floats()).len;
        const packed_q = try ctx.alloc((w_bytes + s_bytes * 2 + 512) / 4);
        defer packed_q.deinit();
        const pb = std.mem.sliceAsBytes(packed_q.floats());
        @memset(pb, 0);
        const w_off: u64 = 13;
        const s_off: u64 = w_off + w_bytes + 5;
        const b_off: u64 = s_off + s_bytes + 3;
        @memcpy(pb[w_off..][0..w_bytes], std.mem.sliceAsBytes(q.w.floats()));
        @memcpy(pb[s_off..][0..s_bytes], std.mem.sliceAsBytes(q.s.floats()));
        @memcpy(pb[b_off..][0..s_bytes], std.mem.sliceAsBytes(q.b.floats()));

        for ([_]u32{ 1, 5, 7 }) |rows| {
            const src_buf = try ctx.alloc(8 * xs);
            const dst_ref = try ctx.alloc(8 * ys);
            const dst_new = try ctx.alloc(8 * ys);
            defer {
                src_buf.deinit();
                dst_ref.deinit();
                dst_new.deinit();
            }
            @memset(src_buf.floats(), std.math.nan(f32));
            for (0..rows) |r| for (0..n) |c| { src_buf.floats()[r * xs + c] = rand.floatNorm(f32) * 0.25; };
            @memset(dst_ref.floats(), -99.0);
            @memset(dst_new.floats(), -99.0);
            const p: gpu.Params = .{
                .w = w_off, .s = s_off, .b = b_off,
                .rows = rows, .x = 0, .xs = xs, .y = 0, .ys = ys,
                .n = n, .m = m, .bits = 4, .group = 64, .sdtype = 2, .bdtype = 2,
            };
            try gpu.dispatch(ctx, "df_mlx_q4_g64_half_mma_1s_bn16_bk32", &.{ src_buf, packed_q, packed_q, packed_q, dst_ref }, &p, ((@as(usize, m) + 15) / 16) * 32, 32);
            try gpu.dispatch(ctx, "df_mlx_q4_g64_half_mma_4s_bn64_bk64_fast", &.{ src_buf, packed_q, packed_q, packed_q, dst_new }, &p, ((@as(usize, m) + 63) / 64) * 128, 128);
            try ctx.finish();
            for (0..rows) |r| {
                for (0..m) |c| {
                    const rv = dst_ref.floats()[r * ys + c];
                    const nv = dst_new.floats()[r * ys + c];
                    try close(rv, nv, @max(@as(f32, 2.0e-2), @abs(rv) * 3.0e-2));
                }
            }
        }
    }

    // 4. Register-resident df_top16_part (shards=128, n_shard=1940<=2048) + df_top16_merge (kind=0 & kind=1, ties across shards)
    {
        const rows: u32 = 4;
        const vocab: u32 = 248320;
        const shards: u32 = 128;
        const top_k: u32 = 16;
        const logits_b = try ctx.alloc(@as(usize, rows) * vocab);
        const pv = try ctx.alloc(@as(usize, rows) * shards * (top_k + 2));
        const pi = try ctx.alloc(@as(usize, rows) * shards * top_k);
        const tv = try ctx.alloc(@as(usize, rows) * top_k);
        const ti = try ctx.alloc(@as(usize, rows) * top_k);
        defer {
            logits_b.deinit();
            pv.deinit();
            pi.deinit();
            tv.deinit();
            ti.deinit();
        }
        const lf = logits_b.floats();
        for (lf) |*v| v.* = rand.floatNorm(f32) * 3.0;
        // Inject exact equal peaks across shard boundaries (1940 cols per shard) to check deterministic lowest-id tie-break
        const chunk: u32 = (vocab + shards - 1) / shards;
        for (0..rows) |r| {
            lf[r * vocab + chunk + 17] = 25.0;
            lf[r * vocab + 3 * chunk + 5] = 25.0;
            lf[r * vocab + 127 * chunk + 1900] = 24.5;
        }
        for ([_]u32{ 0, 1 }) |kind| {
            const p1: gpu.Params = .{ .rows = rows, .x = 0, .xs = vocab, .m = vocab, .heads = shards, .n = top_k, .kind = kind, .eps = 30.0 };
            const p2: gpu.Params = .{ .rows = rows, .heads = shards, .n = top_k, .kind = kind, .eps = 30.0 };
            try gpu.dispatch(ctx, "df_top16_part", &.{ logits_b, pv, pi }, &p1, @as(usize, rows) * shards * 256, 256);
            try gpu.dispatch(ctx, "df_top16_merge", &.{ pv, pi, tv, ti }, &p2, @as(usize, rows) * 256, 256);
            try ctx.finish();

            const got_v = tv.floats();
            const got_i = ti.structs(u32);
            for (0..rows) |r| {
                // Verify exact lowest-index tie-break at top-2 and monotonically non-increasing scores over top-16
                try testing.expectEqual(@as(u32, chunk + 17), got_i[r * top_k + 0]);
                try testing.expectEqual(@as(u32, 3 * chunk + 5), got_i[r * top_k + 1]);
                try testing.expectEqual(@as(u32, 127 * chunk + 1900), got_i[r * top_k + 2]);
                try close(25.0, got_v[r * top_k + 0], 1.0e-5);
                try close(24.5, got_v[r * top_k + 2], 1.0e-5);
                for (1..top_k) |k| {
                    try testing.expect(got_v[r * top_k + k - 1] > got_v[r * top_k + k] or
                        (got_v[r * top_k + k - 1] == got_v[r * top_k + k] and got_i[r * top_k + k - 1] < got_i[r * top_k + k]));
                }
            }
        }
    }
}

test "Wave 9: register-direct MMA, BN=2 streaming, MoE b4 regmma, and vec4 GDN conv" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const ctx = try gpu.open();
    defer ctx.deinit();
    var prng = rng(909);
    const rand = prng.random();

    const PackQ = struct {
        buf: metal.Buffer,
        w: u64,
        s: u64,
        b: u64,

        fn init(mctx: metal.Context, q: Quant, w_off: u64, pad_s: u64, pad_b: u64) !@This() {
            const wb = std.mem.sliceAsBytes(q.w.floats());
            const sb = std.mem.sliceAsBytes(q.s.floats());
            const bb = std.mem.sliceAsBytes(q.b.floats());
            const s_off = w_off + wb.len + pad_s;
            const b_off = s_off + sb.len + pad_b;
            const buf = try mctx.alloc((b_off + bb.len + 512) / 4);
            const pb = std.mem.sliceAsBytes(buf.floats());
            @memset(pb, 0);
            @memcpy(pb[w_off..][0..wb.len], wb);
            @memcpy(pb[s_off..][0..sb.len], sb);
            @memcpy(pb[b_off..][0..bb.len], bb);
            return .{ .buf = buf, .w = w_off, .s = s_off, .b = b_off };
        }
    };

    // 1. mk_q4_g64_fp32_regmma_4s_nt2_k128_db (m=197 non-multiple of 64, n=256, rows=2,4,7, odd off, NaN poison)
    {
        const m: u32 = 197;
        const n: u32 = 256;
        const q = try quantize(ctx, a, &prng, m, n, 64);
        defer {
            a.free(q.dense);
            q.w.deinit();
            q.s.deinit();
            q.b.deinit();
        }
        const pk = try PackQ.init(ctx, q, 13, 3, 5);
        defer pk.buf.deinit();
        const xs: u32 = n + 4;
        const ys: u32 = m + 5;
        const ab = try ctx.alloc(8 * xs + 2 * 8 * ys);
        defer ab.deinit();
        const af = ab.floats();
        for ([_]u32{ 2, 4, 7 }) |rows| {
            @memset(af[0 .. 8 * xs], std.math.nan(f32));
            for (0..rows) |r| for (0..n) |c| {
                af[r * xs + c] = rand.floatNorm(f32) * 0.2;
            };
            const y_ref: u32 = 8 * xs;
            const y_new: u32 = y_ref + 8 * ys;
            @memset(af[y_ref..], -99.0);
            var p_ref: gpu.Params = .{
                .w = pk.w, .s = pk.s, .b = pk.b, .rows = rows, .x = 0, .xs = xs, .y = y_ref, .ys = ys,
                .n = n, .m = m, .bits = 4, .group = 64, .sdtype = 2, .bdtype = 2,
            };
            var p_new = p_ref;
            p_new.y = y_new;
            try gpu.dispatch(ctx, "mk_q4_g64_fp32_mma_1s_bn32_bk16", &.{ pk.buf, pk.buf, pk.buf, ab }, &p_ref, ((@as(usize, m) + 31) / 32) * 32, 32);
            try gpu.dispatch(ctx, "mk_q4_g64_fp32_regmma_4s_nt2_k128_db", &.{ pk.buf, pk.buf, pk.buf, ab }, &p_new, ((@as(usize, m) + 63) / 64) * 128, 128);
            try ctx.finish();
            for (0..rows) |r| for (0..m) |c| {
                const rv = af[y_ref + r * ys + c];
                try close(rv, af[y_new + r * ys + c], @max(@as(f32, 1.0e-4), @abs(rv) * 1.0e-4));
            };
        }
    }

    // 2. mk_q4_g64_fp32_regmma_multi_sk4_nt2_k64 (3 matrices m={19,35,64}, n=512, rows=3,7, odd off, NaN poison)
    {
        const n: u32 = 512;
        const ms = [_]u32{ 19, 35, 64 };
        var qs: [3]Quant = undefined;
        var tot_bytes: usize = 1024;
        for (0..3) |mi| {
            qs[mi] = try quantize(ctx, a, &prng, ms[mi], n, 64);
            tot_bytes += std.mem.sliceAsBytes(qs[mi].w.floats()).len + std.mem.sliceAsBytes(qs[mi].s.floats()).len * 2 + 64;
        }
        defer for (qs) |q| {
            a.free(q.dense);
            q.w.deinit();
            q.s.deinit();
            q.b.deinit();
        };
        const pbuf = try ctx.alloc(tot_bytes / 4);
        defer pbuf.deinit();
        const pb = std.mem.sliceAsBytes(pbuf.floats());
        @memset(pb, 0);
        var w_offs: [3]u64 = undefined;
        var s_offs: [3]u64 = undefined;
        var b_offs: [3]u64 = undefined;
        var cur: u64 = 11;
        for (0..3) |mi| {
            const wb = std.mem.sliceAsBytes(qs[mi].w.floats());
            const sb = std.mem.sliceAsBytes(qs[mi].s.floats());
            const bb = std.mem.sliceAsBytes(qs[mi].b.floats());
            w_offs[mi] = cur;
            @memcpy(pb[cur..][0..wb.len], wb);
            cur += wb.len + 3;
            s_offs[mi] = cur;
            @memcpy(pb[cur..][0..sb.len], sb);
            cur += sb.len + 5;
            b_offs[mi] = cur;
            @memcpy(pb[cur..][0..bb.len], bb);
            cur += bb.len + 7;
        }
        const xs: u32 = n + 4;
        const ys: u32 = 68;
        const ab = try ctx.alloc(8 * xs + 2 * 3 * 8 * ys);
        defer ab.deinit();
        const af = ab.floats();
        for ([_]u32{ 3, 7 }) |rows| {
            @memset(af[0 .. 8 * xs], std.math.nan(f32));
            for (0..rows) |r| for (0..n) |c| {
                af[r * xs + c] = rand.floatNorm(f32) * 0.2;
            };
            var mx_ref: gpu.ParamsX = .{ .p = .{ .rows = rows, .x = 0, .xs = xs, .n = n, .group = 64 }, .count = 3 };
            var mx_new = mx_ref;
            var tiles_tot: usize = 0;
            for (0..3) |mi| {
                mx_ref.mat[mi] = .{ .w = w_offs[mi], .s = s_offs[mi], .b = b_offs[mi], .m = ms[mi], .y = @intCast(8 * xs + mi * 8 * ys), .ys = ys, .sdtype = 2, .bdtype = 2 };
                mx_new.mat[mi] = .{ .w = w_offs[mi], .s = s_offs[mi], .b = b_offs[mi], .m = ms[mi], .y = @intCast(8 * xs + (3 + mi) * 8 * ys), .ys = ys, .sdtype = 2, .bdtype = 2 };
                tiles_tot += (ms[mi] + 15) / 16;
            }
            try gpu.dispatch(ctx, "mk_q4_g64_fp32_mma_multi_1s_bn16_bk32", &.{ pbuf, ab }, &mx_ref, tiles_tot * 32, 32);
            try gpu.dispatch(ctx, "mk_q4_g64_fp32_regmma_multi_sk4_nt2_k64", &.{ pbuf, ab }, &mx_new, tiles_tot * 128, 128);
            try ctx.finish();
            for (0..3) |mi| for (0..rows) |r| for (0..ms[mi]) |c| {
                const rv = af[mx_ref.mat[mi].y + r * ys + c];
                try close(rv, af[mx_new.mat[mi].y + r * ys + c], @max(@as(f32, 1.0e-4), @abs(rv) * 1.0e-4));
            };
        }
    }

    // 3. mk_q4_g64_fp32_regmma_sk8_nt2_k64 (m=53, n=1024, rows=5,7, odd off, NaN poison)
    {
        const m: u32 = 53;
        const n: u32 = 1024;
        const q = try quantize(ctx, a, &prng, m, n, 64);
        defer {
            a.free(q.dense);
            q.w.deinit();
            q.s.deinit();
            q.b.deinit();
        }
        const pk = try PackQ.init(ctx, q, 9, 5, 3);
        defer pk.buf.deinit();
        const xs: u32 = n + 4;
        const ys: u32 = m + 4;
        const ab = try ctx.alloc(8 * xs + 2 * 8 * ys);
        defer ab.deinit();
        const af = ab.floats();
        for ([_]u32{ 5, 7 }) |rows| {
            @memset(af[0 .. 8 * xs], std.math.nan(f32));
            for (0..rows) |r| for (0..n) |c| {
                af[r * xs + c] = rand.floatNorm(f32) * 0.2;
            };
            const y_ref: u32 = 8 * xs;
            const y_new: u32 = y_ref + 8 * ys;
            var p_ref: gpu.Params = .{
                .w = pk.w, .s = pk.s, .b = pk.b, .rows = rows, .x = 0, .xs = xs, .y = y_ref, .ys = ys,
                .n = n, .m = m, .bits = 4, .group = 64, .sdtype = 2, .bdtype = 2,
            };
            var p_new = p_ref;
            p_new.y = y_new;
            try gpu.dispatch(ctx, "mk_q4_g64_fp32_mma_intg_sk8_bn8", &.{ pk.buf, pk.buf, pk.buf, ab }, &p_ref, ((@as(usize, m) + 7) / 8) * 256, 256);
            try gpu.dispatch(ctx, "mk_q4_g64_fp32_regmma_sk8_nt2_k64", &.{ pk.buf, pk.buf, pk.buf, ab }, &p_new, ((@as(usize, m) + 15) / 16) * 256, 256);
            try ctx.finish();
            for (0..rows) |r| for (0..m) |c| {
                const rv = af[y_ref + r * ys + c];
                try close(rv, af[y_new + r * ys + c], @max(@as(f32, 1.0e-4), @abs(rv) * 1.0e-4));
            };
        }
    }

    // 4. mk_q4_g64_hyper_up_mix_regmma_4s_nt1 (rows=2,4) & nt2 (rows=5,8) (m=37, n=256, streams=4, odd off, NaN poison)
    {
        const hm_m: u32 = 37;
        const hm_s: u32 = 4;
        const q = try quantize(ctx, a, &prng, hm_s * hm_m, 256, 64);
        defer {
            a.free(q.dense);
            q.w.deinit();
            q.s.deinit();
            q.b.deinit();
        }
        const pk = try PackQ.init(ctx, q, 15, 1, 3);
        defer pk.buf.deinit();
        const xs: u32 = 260;
        const zs: u32 = hm_s * hm_m + 4;
        const ys: u32 = hm_m + 4;
        const ab = try ctx.alloc(8 * xs + 8 * zs + 2 * 8 * ys);
        defer ab.deinit();
        const af = ab.floats();
        for ([_]struct { rows: u32, name: [:0]const u8, nt: u32 }{
            .{ .rows = 2, .name = "mk_q4_g64_hyper_up_mix_regmma_4s_nt1", .nt = 8 },
            .{ .rows = 4, .name = "mk_q4_g64_hyper_up_mix_regmma_4s_nt1", .nt = 8 },
            .{ .rows = 5, .name = "mk_q4_g64_hyper_up_mix_regmma_4s_nt2", .nt = 16 },
            .{ .rows = 8, .name = "mk_q4_g64_hyper_up_mix_regmma_4s_nt2", .nt = 16 },
        }) |tc| {
            @memset(af[0 .. 8 * xs + 8 * zs], std.math.nan(f32));
            const z_off = 8 * xs;
            const y_ref = z_off + 8 * zs;
            const y_new = y_ref + 8 * ys;
            for (0..tc.rows) |r| {
                for (0..256) |c| af[r * xs + c] = rand.floatNorm(f32) * 0.25;
                for (0..hm_s * hm_m) |c| af[z_off + r * zs + c] = rand.floatNorm(f32) * 0.5;
            }
            var p_ref: gpu.Params = .{
                .w = pk.w, .s = pk.s, .b = pk.b, .rows = tc.rows, .x = 0, .xs = xs, .z = z_off, .zs = zs, .y = y_ref, .ys = ys,
                .n = 256, .m = hm_m, .heads = hm_s, .bits = 4, .group = 64, .sdtype = 2, .bdtype = 2,
            };
            var p_new = p_ref;
            p_new.y = y_new;
            try gpu.dispatch(ctx, "mk_q4_g64_hyper_up_mix_fp32_4s", &.{ pk.buf, pk.buf, pk.buf, ab }, &p_ref, ((@as(usize, hm_m) + 7) / 8) * 128, 128);
            try gpu.dispatch(ctx, tc.name, &.{ pk.buf, pk.buf, pk.buf, ab }, &p_new, ((@as(usize, hm_m) + tc.nt - 1) / tc.nt) * 128, 128);
            try ctx.finish();
            for (0..tc.rows) |r| for (0..hm_m) |c| {
                const rv = af[y_ref + r * ys + c];
                try close(rv, af[y_new + r * ys + c], @max(@as(f32, 1.0e-4), @abs(rv) * 1.0e-4));
            };
        }
    }

    // 5. mk_mlx_moe_gate_up_q4_b4_regmma_fp32 via indirect offset 112 (inter=70 & inter=512, n=2048, odd off)
    {
        const E: u32 = 16;
        const m_top: u32 = 8;
        const H_in: u32 = 2048;
        const qsh = try quantize(ctx, a, &prng, 1, H_in, 64);
        defer {
            a.free(qsh.dense);
            qsh.w.deinit();
            qsh.s.deinit();
            qsh.b.deinit();
        }
        const psh = try PackQ.init(ctx, qsh, 7, 7, 7);
        defer psh.buf.deinit();

        for ([_]u32{ 70, 512 }) |inter_g| {
            const qg = try quantize(ctx, a, &prng, E * inter_g, H_in, 64);
            const qu = try quantize(ctx, a, &prng, E * inter_g, H_in, 64);
            defer for ([_]Quant{ qg, qu }) |q| {
                a.free(q.dense);
                q.w.deinit();
                q.s.deinit();
                q.b.deinit();
            };
            const pg = try PackQ.init(ctx, qg, 15, 15, 15);
            const pu = try PackQ.init(ctx, qu, 13, 13, 13);
            defer {
                pg.buf.deinit();
                pu.buf.deinit();
            }
            const rows: u32 = 8;
            const x_off: u32 = 0;
            const lg_off: u32 = rows * H_in;
            const rt_off: u32 = lg_off + rows * E;
            const sc_off: u32 = rt_off + rows * 2 * m_top;
            const gu_ref: u32 = sc_off + rows;
            const gu_b4: u32 = gu_ref + rows * m_top * inter_g;
            const ab = try ctx.alloc(gu_b4 + rows * m_top * inter_g);
            defer ab.deinit();
            const af = ab.floats();
            const gb_uni = try ctx.alloc(4096);
            const gb_b4 = try ctx.alloc(4096);
            defer {
                gb_uni.deinit();
                gb_b4.deinit();
            }

            @memset(af, 0.0);
            for (0..rows * H_in) |i| af[x_off + i] = rand.floatNorm(f32) * 0.2;
            for (0..rows) |r| {
                for (0..E) |e| af[lg_off + r * E + e] = @as(f32, @floatFromInt((r * 7 + e) % 13)) * 0.01;
                af[lg_off + r * E + 0] = 12.0; // expert 0 -> 8 tokens (2x b4 chunks)
                if (r < 5) af[lg_off + r * E + 1] = 11.0; // expert 1 -> 5 tokens (b4 + b1)
            }
            @memset(gb_uni.structs(u32), 0);
            @memset(gb_b4.structs(u32), 0);

            const gu_ntiles = (inter_g + 3) / 4;
            var shx: gpu.ParamsX = .{
                .p = .{ .rows = rows, .x = lg_off, .xs = E, .y = rt_off, .ys = 2 * m_top, .z = x_off, .zs = H_in, .every = sc_off, .pad_k = 1, .n = E, .m = m_top, .dim = H_in, .pad_r = gu_ntiles, .taps = 1 },
                .count = 1,
            };
            shx.mat[0] = .{ .w = psh.w, .s = psh.s, .b = psh.b, .m = 1, .sdtype = 2, .bdtype = 2 };
            try gpu.dispatch(ctx, "mk_qwen4_sh_scalar_route_tasks", &.{ psh.buf, psh.buf, psh.buf, ab, gb_uni }, &shx, 256, 256);
            try gpu.dispatch(ctx, "mk_qwen4_sh_scalar_route_tasks_b4", &.{ psh.buf, psh.buf, psh.buf, ab, gb_b4 }, &shx, 256, 256);

            var gux_ref: gpu.ParamsX = .{
                .p = .{ .rows = rows, .x = x_off, .xs = H_in, .y = gu_ref, .ys = m_top * inter_g, .z = rt_off, .zs = 2 * m_top, .n = H_in, .m = inter_g, .heads = m_top, .dim = E, .bits = 4, .group = 64 },
                .count = 2, .act_a = 1, .act_b = 0, .kind = 1,
            };
            gux_ref.mat[0] = .{ .w = pg.w, .s = pg.s, .b = pg.b, .m = inter_g, .sdtype = 2, .bdtype = 2 };
            gux_ref.mat[1] = .{ .w = pu.w, .s = pu.s, .b = pu.b, .m = inter_g, .sdtype = 2, .bdtype = 2 };
            try gpu.dispatchIndirect(ctx, "mk_mlx_moe_gate_up_q4_unified_fp32", &.{ pg.buf, pg.buf, pg.buf, pu.buf, pu.buf, pu.buf, ab, gb_uni }, &gux_ref, gb_uni, 0, 128);

            var gux_b4 = gux_ref;
            gux_b4.p.y = gu_b4;
            const gu_bufs = [_]metal.Buffer{ pg.buf, pg.buf, pg.buf, pu.buf, pu.buf, pu.buf, ab, gb_b4 };
            var cctx = ctx;
            try gpu.dispatchIndirect(cctx, "mk_mlx_moe_gate_up_q4_b1_fp32", &gu_bufs, &gux_b4, gb_b4, 0, 128);
            cctx.nano_dispatch_flags = gpu.d2_concurrent;
            try gpu.dispatchIndirect(cctx, "mk_mlx_moe_gate_up_q4_b2_fp32", &gu_bufs, &gux_b4, gb_b4, 12, 128);
            try gpu.dispatchIndirect(cctx, "mk_mlx_moe_gate_up_q4_b3_fp32", &gu_bufs, &gux_b4, gb_b4, 24, 128);
            try gpu.dispatchIndirect(cctx, "mk_mlx_moe_gate_up_q4_b4_regmma_fp32", &gu_bufs, &gux_b4, gb_b4, 112, 128);
            try ctx.finish();

            const gb4 = gb_b4.structs(u32);
            try testing.expect(gb4[27] >= 3);
            try testing.expectEqual((inter_g + 31) / 32, gb4[28]);
            try testing.expectEqual(gb4[27], gb4[29]);
            for (0..rows * m_top * inter_g) |i| {
                const rv = af[gu_ref + i];
                try close(rv, af[gu_b4 + i], @max(@as(f32, 1.0e-4), @abs(rv) * 1.0e-4));
            }
        }
    }

    // 6. mk_q4_g64_fp32_stream_sk8_bn2_r4 & sk4_bn2_r8 (m=259 odd, n=8192, pad_k=0 and pad_k=256, odd off)
    {
        const m: u32 = 259;
        const n: u32 = 8192;
        const q = try quantize(ctx, a, &prng, m, n, 64);
        defer {
            a.free(q.dense);
            q.w.deinit();
            q.s.deinit();
            q.b.deinit();
        }
        const pk = try PackQ.init(ctx, q, 7, 3, 5);
        defer pk.buf.deinit();
        const xs: u32 = n + 4;
        const ys: u32 = m + 5;
        const ab = try ctx.alloc(8 * xs + 2 * 8 * ys);
        defer ab.deinit();
        const af = ab.floats();
        for ([_]struct { rows: u32, ref: [:0]const u8, new: [:0]const u8, tg: u32 }{
            .{ .rows = 2, .ref = "mk_q4_g64_fp32_stream_sk8_r1_r4", .new = "mk_q4_g64_fp32_stream_sk8_bn2_r4", .tg = 256 },
            .{ .rows = 4, .ref = "mk_q4_g64_fp32_stream_sk8_r1_r4", .new = "mk_q4_g64_fp32_stream_sk8_bn2_r4", .tg = 256 },
            .{ .rows = 5, .ref = "mk_q4_g64_fp32_stream_sk4_r1_r8", .new = "mk_q4_g64_fp32_stream_sk4_bn2_r8", .tg = 128 },
            .{ .rows = 7, .ref = "mk_q4_g64_fp32_stream_sk4_r1_r8", .new = "mk_q4_g64_fp32_stream_sk4_bn2_r8", .tg = 128 },
        }) |tc| {
            @memset(af[0 .. 8 * xs], std.math.nan(f32));
            for (0..tc.rows) |r| for (0..n) |c| {
                af[r * xs + c] = rand.floatNorm(f32) * 0.15;
            };
            const y_ref: u32 = 8 * xs;
            const y_new: u32 = y_ref + 8 * ys;
            for ([_]struct { pad_k: u32, heads: u32 }{ .{ .pad_k = 0, .heads = 0 }, .{ .pad_k = 256, .heads = 4 } }) |ep| {
                var p_ref: gpu.Params = .{
                    .w = pk.w, .s = pk.s, .b = pk.b, .rows = tc.rows, .x = 0, .xs = xs, .y = y_ref, .ys = ys,
                    .n = n, .m = m, .bits = 4, .group = 64, .sdtype = 2, .bdtype = 2, .pad_k = ep.pad_k, .heads = ep.heads,
                };
                var p_new = p_ref;
                p_new.y = y_new;
                try gpu.dispatch(ctx, tc.ref, &.{ pk.buf, pk.buf, pk.buf, ab }, &p_ref, @as(usize, m) * tc.tg, tc.tg);
                try gpu.dispatch(ctx, tc.new, &.{ pk.buf, pk.buf, pk.buf, ab }, &p_new, ((@as(usize, m) + 1) / 2) * tc.tg, tc.tg);
                try ctx.finish();
                for (0..tc.rows) |r| for (0..m) |c| {
                    const rv = af[y_ref + r * ys + c];
                    try close(rv, af[y_new + r * ys + c], @max(@as(f32, 1.0e-4), @abs(rv) * 1.0e-4));
                };
            }
        }
    }

    // 7. mk_bf16_fp32_stream_sk8_bn2_r4 (rows=2,4, m=257 odd, n=2048, odd off)
    {
        const bm: u32 = 257;
        const bn: u32 = 2048;
        const w_off_b: u64 = 6;
        const w_buf = try ctx.alloc((bm * bn * 2 + 256) / 4);
        defer w_buf.deinit();
        const wb = std.mem.sliceAsBytes(w_buf.floats());
        @memset(wb, 0);
        const wu16 = std.mem.bytesAsSlice(u16, wb[w_off_b..][0 .. bm * bn * 2]);
        for (wu16) |*v| v.* = bf16(rand.floatNorm(f32) * 0.25);
        const xs: u32 = bn + 4;
        const ys: u32 = bm + 3;
        const ab = try ctx.alloc(8 * xs + 2 * 8 * ys);
        defer ab.deinit();
        const af = ab.floats();
        for ([_]u32{ 2, 4 }) |rows| {
            @memset(af[0 .. 8 * xs], std.math.nan(f32));
            for (0..rows) |r| for (0..bn) |c| {
                af[r * xs + c] = rand.floatNorm(f32) * 0.2;
            };
            const y_ref: u32 = 8 * xs;
            const y_new: u32 = y_ref + 8 * ys;
            var p_ref: gpu.Params = .{ .w = w_off_b, .rows = rows, .x = 0, .xs = xs, .y = y_ref, .ys = ys, .n = bn, .m = bm };
            var p_new = p_ref;
            p_new.y = y_new;
            try gpu.dispatch(ctx, "mk_bf16_fp32_stream_sk8_r1_r4", &.{ w_buf, ab }, &p_ref, @as(usize, bm) * 256, 256);
            try gpu.dispatch(ctx, "mk_bf16_fp32_stream_sk8_bn2_r4", &.{ w_buf, ab }, &p_new, ((@as(usize, bm) + 1) / 2) * 256, 256);
            try ctx.finish();
            for (0..rows) |r| for (0..bm) |c| {
                const rv = af[y_ref + r * ys + c];
                try close(rv, af[y_new + r * ys + c], @max(@as(f32, 1.0e-4), @abs(rv) * 1.0e-4));
            };
        }
    }

    // 8. mk_gdn_prep_conv_silu_vec4_t4 (n=256, taps=4, cap=4, pos={0,1,2,3,10}, rows={1,4,7}, bf16 & f32 weights)
    {
        const cn: u32 = 256;
        const cap: u32 = 4;
        const xs: u32 = cn + 4;
        const ys: u32 = cn + 4;
        const ring_ref = try ctx.alloc(cap * cn);
        const ring_vec = try ctx.alloc(cap * cn);
        const cw_bf16 = try ctx.alloc((4 * cn + 1) / 2 + 16);
        const cw_f32 = try ctx.alloc(4 * cn + 16);
        const ab = try ctx.alloc(8 * xs + 2 * 8 * ys);
        defer {
            ring_ref.deinit();
            ring_vec.deinit();
            cw_bf16.deinit();
            cw_f32.deinit();
            ab.deinit();
        }
        const cw16 = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(cw_bf16.floats()));
        for (0..4 * cn) |i| {
            const wv = rand.floatNorm(f32) * 0.3;
            cw16[i] = bf16(wv);
            cw_f32.floats()[i] = wv;
        }
        for ([_]struct { buf: metal.Buffer, dtype: u32 }{
            .{ .buf = cw_bf16, .dtype = 2 },
            .{ .buf = cw_f32, .dtype = 0 },
        }) |wt_case| {
            for ([_]u32{ 0, 1, 2, 3, 10 }) |pos| {
                for ([_]u32{ 1, 4, 7 }) |rows| {
                    for (0..cap * cn) |i| {
                        const v = rand.floatNorm(f32) * 0.4;
                        ring_ref.floats()[i] = v;
                        ring_vec.floats()[i] = v;
                    }
                    const af = ab.floats();
                    @memset(af, 0.0);
                    for (0..rows) |r| for (0..cn) |c| {
                        af[r * xs + c] = rand.floatNorm(f32) * 0.5;
                    };
                    const y_ref: u32 = 8 * xs;
                    const y_vec: u32 = y_ref + 8 * ys;
                    var p_ref: gpu.Params = .{
                        .rows = rows, .pos = pos, .x = 0, .xs = xs, .y = y_ref, .ys = ys,
                        .n = cn, .taps = 4, .capacity = cap, .dtype = wt_case.dtype,
                    };
                    var p_vec = p_ref;
                    p_vec.y = y_vec;
                    try gpu.dispatch(ctx, "mk_gdn_prep_conv_silu", &.{ ring_ref, wt_case.buf, ab }, &p_ref, cn, @min(cn, 256));
                    try gpu.dispatch(ctx, "mk_gdn_prep_conv_silu_vec4_t4", &.{ ring_vec, wt_case.buf, ab }, &p_vec, cn / 4, @min(cn / 4, 32));
                    try ctx.finish();
                    for (0..rows) |r| for (0..cn) |c| {
                        try close(af[y_ref + r * ys + c], af[y_vec + r * ys + c], 1.0e-5);
                    };
                    try testing.expectEqualSlices(u32, ring_ref.structs(u32), ring_vec.structs(u32));
                }
            }
        }
    }

    // 9. df_mlx_q4_g64_regmma_half_4s_nt2_k128_db (m=197, n=256, rows=1,4,8, odd off, NaN poison)
    {
        const m: u32 = 197;
        const n: u32 = 256;
        const xs: u32 = n + 4;
        const ys: u32 = m + 4;
        const q = try quantize(ctx, a, &prng, m, n, 64);
        defer {
            a.free(q.dense);
            q.w.deinit();
            q.s.deinit();
            q.b.deinit();
        }
        const pk = try PackQ.init(ctx, q, 13, 5, 3);
        defer pk.buf.deinit();
        const src_buf = try ctx.alloc(8 * xs);
        const dst_ref = try ctx.alloc(8 * ys);
        const dst_new = try ctx.alloc(8 * ys);
        defer {
            src_buf.deinit();
            dst_ref.deinit();
            dst_new.deinit();
        }
        for ([_]u32{ 1, 4, 8 }) |rows| {
            @memset(src_buf.floats(), std.math.nan(f32));
            for (0..rows) |r| for (0..n) |c| {
                src_buf.floats()[r * xs + c] = rand.floatNorm(f32) * 0.15;
            };
            @memset(dst_ref.floats(), -99.0);
            @memset(dst_new.floats(), -99.0);
            const p: gpu.Params = .{
                .w = pk.w, .s = pk.s, .b = pk.b, .rows = rows, .x = 0, .xs = xs, .y = 0, .ys = ys,
                .n = n, .m = m, .bits = 4, .group = 64, .sdtype = 2, .bdtype = 2,
            };
            try gpu.dispatch(ctx, "df_mlx_q4_g64_half_mma_1s_bn16_bk32", &.{ src_buf, pk.buf, pk.buf, pk.buf, dst_ref }, &p, ((@as(usize, m) + 15) / 16) * 32, 32);
            try gpu.dispatch(ctx, "df_mlx_q4_g64_regmma_half_4s_nt2_k128_db", &.{ src_buf, pk.buf, pk.buf, pk.buf, dst_new }, &p, ((@as(usize, m) + 63) / 64) * 128, 128);
            try ctx.finish();
            for (0..rows) |r| for (0..m) |c| {
                const rv = dst_ref.floats()[r * ys + c];
                const nv = dst_new.floats()[r * ys + c];
                try close(rv, nv, 1.0e-2);
            };
        }
    }
}

test "Wave 10: striped MMA QSA, aligned bf16 scales, packed bucket4 scan, and 1-barrier df_top16_part" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const ctx = try gpu.open();
    defer ctx.deinit();
    var prng = rng(1010);
    const rand = prng.random();

    // 1. mk_qsa_attn_sparse_striped_mma + mk_qsa_attn_merge vs mk_qsa_attn_sparse
    {
        const hq: u32 = 16;
        const hkv: u32 = 2;
        const dim: u32 = 256;
        const cr: u32 = 4;
        const scale: f32 = 1.0 / @sqrt(@as(f32, dim));
        const in_stride: u32 = hq * 2 * dim;
        const out_stride: u32 = hq * dim;

        const cases = [_]struct { rows: u32, pos: u32, cap: u32, top_b: u32, stripes: u32 }{
            .{ .rows = 1, .pos = 22, .cap = 128, .top_b = 5, .stripes = 4 },
            .{ .rows = 4, .pos = 46, .cap = 128, .top_b = 11, .stripes = 8 },
            .{ .rows = 7, .pos = 124, .cap = 128, .top_b = 20, .stripes = 1 },
            .{ .rows = 4, .pos = 120, .cap = 128, .top_b = 20, .stripes = 16 },
        };

        for (cases) |c| {
            const qq = try ctx.alloc(c.rows * hq * dim);
            const kc = try ctx.alloc(c.cap * hkv * dim);
            const vc = try ctx.alloc(c.cap * hkv * dim);
            const sel = try ctx.alloc(c.rows * c.top_b);
            const partials = try ctx.alloc(c.rows * hq * c.stripes * (dim + 2));
            const ab = try ctx.alloc((c.rows + 1) * (in_stride + 2 * out_stride));
            defer {
                qq.deinit();
                kc.deinit();
                vc.deinit();
                sel.deinit();
                partials.deinit();
                ab.deinit();
            }
            for (qq.floats()) |*v| v.* = rand.floatNorm(f32) * 0.35;
            for (kc.floats()) |*v| v.* = rand.floatNorm(f32) * 0.35;
            for (vc.floats()) |*v| v.* = rand.floatNorm(f32) * 0.35;
            for (ab.floats()) |*v| v.* = rand.floatNorm(f32) * 0.35;
            @memset(partials.floats(), std.math.nan(f32));

            const sel_u = sel.structs(u32);
            for (0..c.rows) |r| {
                const nc: u32 = @intCast((c.pos + r + 1) / cr);
                var idx: u32 = 0;
                for (0..c.top_b) |k| {
                    if (k % 3 == 0 and idx + 1 < nc and k + 1 < c.top_b) {
                        sel_u[r * c.top_b + k] = idx;
                    } else if (k % 3 == 1 and k > 0 and sel_u[r * c.top_b + k - 1] + 1 < nc) {
                        sel_u[r * c.top_b + k] = sel_u[r * c.top_b + k - 1] + 1;
                        idx = (sel_u[r * c.top_b + k] + 3) % nc;
                    } else {
                        sel_u[r * c.top_b + k] = idx;
                        idx = (idx + 3 + @as(u32, @intCast(r))) % nc;
                    }
                }
            }

            const off_ref: u32 = c.rows * in_stride;
            const off_mma: u32 = off_ref + c.rows * out_stride;
            @memset(ab.floats()[off_mma..][0 .. c.rows * out_stride], std.math.nan(f32));
            const p_ref: gpu.Params = .{
                .rows = c.rows, .pos = c.pos, .x = 0, .xs = in_stride, .y = off_ref, .ys = out_stride,
                .m = c.top_b, .heads = hq, .kv_heads = hkv, .dim = dim, .every = cr, .capacity = c.cap, .scale = scale,
            };
            try gpu.dispatch(ctx, "mk_qsa_attn_sparse", &.{ ab, qq, kc, vc, sel }, &p_ref, @as(usize, c.rows) * hq * 256, 256);

            const p_mma: gpu.Params = .{
                .rows = c.rows, .pos = c.pos, .x = 0, .xs = in_stride, .y = off_mma, .ys = out_stride,
                .m = c.top_b, .heads = hq, .kv_heads = hkv, .dim = dim, .taps = c.stripes, .every = cr, .capacity = c.cap, .scale = scale,
            };
            try gpu.dispatch(ctx, "mk_qsa_attn_sparse_striped_mma", &.{ qq, kc, vc, partials, sel }, &p_mma, @as(usize, c.rows) * hkv * c.stripes * 256, 256);
            try gpu.dispatch(ctx, "mk_qsa_attn_merge", &.{ ab, partials }, &p_mma, @as(usize, c.rows) * hq * 32, @min(@as(usize, c.rows) * hq * 32, 128));
            try ctx.finish();

            for (0..@as(usize, c.rows) * out_stride) |i| {
                const got = ab.floats()[off_mma + i];
                try testing.expect(!std.math.isNan(got) and !std.math.isInf(got));
                try close(ab.floats()[off_ref + i], got, 1.0e-4);
            }
        }
    }

    // 2. mk_qsa_attn_dense_striped_mma + mk_qsa_attn_merge vs mk_qsa_attn_dense
    {
        const hq: u32 = 16;
        const hkv: u32 = 2;
        const dim: u32 = 256;
        const scale: f32 = 1.0 / @sqrt(@as(f32, dim));
        const in_stride: u32 = hq * 2 * dim;
        const out_stride: u32 = hq * dim;

        const cases = [_]struct { rows: u32, pos: u32, cap: u32, stripes: u32 }{
            .{ .rows = 1, .pos = 30, .cap = 128, .stripes = 4 },
            .{ .rows = 4, .pos = 60, .cap = 128, .stripes = 8 },
            .{ .rows = 7, .pos = 66, .cap = 128, .stripes = 4 },
            .{ .rows = 4, .pos = 125, .cap = 128, .stripes = 1 },
            .{ .rows = 4, .pos = 191, .cap = 256, .stripes = 8 },
        };

        for (cases) |c| {
            const qq = try ctx.alloc(c.rows * hq * dim);
            const kc = try ctx.alloc(c.cap * hkv * dim);
            const vc = try ctx.alloc(c.cap * hkv * dim);
            const partials = try ctx.alloc(c.rows * hq * c.stripes * (dim + 2));
            const ab = try ctx.alloc((c.rows + 1) * (in_stride + 2 * out_stride));
            defer {
                qq.deinit();
                kc.deinit();
                vc.deinit();
                partials.deinit();
                ab.deinit();
            }
            for (qq.floats()) |*v| v.* = rand.floatNorm(f32) * 0.35;
            for (kc.floats()) |*v| v.* = rand.floatNorm(f32) * 0.35;
            for (vc.floats()) |*v| v.* = rand.floatNorm(f32) * 0.35;
            for (ab.floats()) |*v| v.* = rand.floatNorm(f32) * 0.35;
            @memset(partials.floats(), std.math.nan(f32));

            const off_ref: u32 = c.rows * in_stride;
            const off_mma: u32 = off_ref + c.rows * out_stride;
            @memset(ab.floats()[off_mma..][0 .. c.rows * out_stride], std.math.nan(f32));
            const p_ref: gpu.Params = .{
                .rows = c.rows, .pos = c.pos, .x = 0, .xs = in_stride, .y = off_ref, .ys = out_stride,
                .heads = hq, .kv_heads = hkv, .dim = dim, .capacity = c.cap, .scale = scale,
            };
            try gpu.dispatch(ctx, "mk_qsa_attn_dense", &.{ ab, qq, kc, vc }, &p_ref, @as(usize, c.rows) * hq * 256, 256);

            const p_mma: gpu.Params = .{
                .rows = c.rows, .pos = c.pos, .x = 0, .xs = in_stride, .y = off_mma, .ys = out_stride,
                .heads = hq, .kv_heads = hkv, .dim = dim, .taps = c.stripes, .capacity = c.cap, .scale = scale,
            };
            try gpu.dispatch(ctx, "mk_qsa_attn_dense_striped_mma", &.{ qq, kc, vc, partials }, &p_mma, @as(usize, c.rows) * hkv * c.stripes * 256, 256);
            try gpu.dispatch(ctx, "mk_qsa_attn_merge", &.{ ab, partials }, &p_mma, @as(usize, c.rows) * hq * 32, @min(@as(usize, c.rows) * hq * 32, 128));
            try ctx.finish();

            for (0..@as(usize, c.rows) * out_stride) |i| {
                const got = ab.floats()[off_mma + i];
                try testing.expect(!std.math.isNan(got) and !std.math.isInf(got));
                try close(ab.floats()[off_ref + i], got, 1.0e-4);
            }
        }
    }

    // 3. Aligned & odd-offset mk_load_bf16_u + single-pass packed mk_group_bucket4_tasks_tg
    {
        const m: u32 = 32;
        const n: u32 = 256;
        const rows: u32 = 4;
        const q = try quantize(ctx, a, &prng, m, n, 64);
        defer {
            a.free(q.dense);
            q.w.deinit();
            q.s.deinit();
            q.b.deinit();
        }
        const ab = try ctx.alloc(rows * n + rows * m);
        defer ab.deinit();
        const af = ab.floats();
        for (0..rows * n) |i| af[i] = rand.floatNorm(f32) * 0.25;

        for ([_]struct { wo: u64, so: u64, bo: u64 }{
            .{ .wo = 0, .so = 0, .bo = 0 },
            .{ .wo = 13, .so = 3, .bo = 5 },
        }) |al| {
            const wb = std.mem.sliceAsBytes(q.w.floats());
            const sb = std.mem.sliceAsBytes(q.s.floats());
            const bb = std.mem.sliceAsBytes(q.b.floats());
            const s_off = al.wo + wb.len + al.so;
            const b_off = s_off + sb.len + al.bo;
            const pbuf = try ctx.alloc((b_off + bb.len + 256) / 4);
            defer pbuf.deinit();
            const dst = std.mem.sliceAsBytes(pbuf.floats());
            @memset(dst, 0);
            @memcpy(dst[al.wo..][0..wb.len], wb);
            @memcpy(dst[s_off..][0..sb.len], sb);
            @memcpy(dst[b_off..][0..bb.len], bb);
            const p: gpu.Params = .{
                .w = al.wo, .s = s_off, .b = b_off, .rows = rows, .x = 0, .xs = n, .y = rows * n, .ys = m,
                .n = n, .m = m, .bits = 4, .group = 64, .sdtype = 2, .bdtype = 2,
            };
            try gpu.dispatch(ctx, "mk_q4_g64_fp32_mma_sk2_bn16_bk32_fast", &.{ pbuf, pbuf, pbuf, ab }, &p, ((m + 15) / 16) * 64, 64);
            try ctx.finish();
            for (0..rows) |r| for (0..m) |c| {
                var acc: f64 = 0.0;
                for (0..n) |k| acc += af[r * n + k] * q.dense[c * n + k];
                try close(@floatCast(acc), af[rows * n + r * m + c], 2.0e-3);
            };
        }

        const b_rows: u32 = 8;
        const b_topk: u32 = 8;
        const E: u32 = 32;
        const gu_ntiles: u32 = 128;
        const dn_ntiles: u32 = 128;
        const routes = try ctx.alloc(b_rows * 2 * b_topk);
        const gb = try ctx.alloc(2048);
        defer {
            routes.deinit();
            gb.deinit();
        }
        @memset(gb.structs(u32), 0xdeadbeef);
        const ru = routes.structs(u32);
        const seq = [_]u32{
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, // cnt=11 (2*4 + rem 3)
            1, 1, 1, 1, 1, 1, 1, 1, // cnt=8 (2*4)
            2, 2, 2, 2, 2, // cnt=5 (1*4 + rem 1)
            3, 3, 3, 3, // cnt=4 (1*4)
            4, 4, 4, // cnt=3
            5, 5, // cnt=2
            6, // cnt=1
        };
        var ptr: usize = 0;
        var extra_e: u32 = 7;
        for (0..b_rows) |r| {
            for (0..b_topk) |slot| {
                const eid: u32 = if (ptr < seq.len) seq[ptr] else blk: {
                    const v = extra_e;
                    extra_e += 1;
                    break :blk v % E;
                };
                ptr += 1;
                ru[r * 2 * b_topk + slot] = eid;
            }
        }
        var counts: [E]u32 = @splat(0);
        for (0..b_rows) |r| for (0..b_topk) |slot| {
            counts[ru[r * 2 * b_topk + slot]] += 1;
        };
        var exp_b_tot = [_]u32{ 0, 0, 0, 0 };
        for (counts) |cnt| {
            exp_b_tot[3] += cnt >> 2;
            const rem = cnt & 3;
            if (rem > 0) exp_b_tot[rem - 1] += 1;
        }
        const gp: gpu.Params = .{ .rows = b_rows, .x = 0, .xs = 2 * b_topk, .heads = b_topk, .dim = E, .pad_r = gu_ntiles, .taps = dn_ntiles };
        try gpu.dispatch(ctx, "mk_mlx_moe_group_routes_tasks_b4", &.{ routes, gb }, &gp, 256, 256);
        try ctx.finish();

        const gbu = gb.structs(u32);
        for (0..4) |b| {
            try testing.expectEqual(gu_ntiles, gbu[b * 3 + 0]);
            try testing.expectEqual(exp_b_tot[b], gbu[b * 3 + 1]);
            try testing.expectEqual(@as(u32, 1), gbu[b * 3 + 2]);
            try testing.expectEqual(dn_ntiles, gbu[12 + b * 3 + 0]);
            try testing.expectEqual(exp_b_tot[b], gbu[12 + b * 3 + 1]);
            try testing.expectEqual(@as(u32, 1), gbu[12 + b * 3 + 2]);
            try testing.expectEqual(exp_b_tot[b], gbu[24 + b]);
        }
        try testing.expectEqual((gu_ntiles + 7) >> 3, gbu[28]);
        try testing.expectEqual(exp_b_tot[3], gbu[29]);
        try testing.expectEqual(@as(u32, 1), gbu[30]);

        const task_bases = [_]usize{ 32, 800, 1184, 1472 };
        var seen: [b_rows * b_topk]bool = @splat(false);
        var seen_cnt: usize = 0;
        for (0..4) |b| {
            const tb = task_bases[b];
            for (0..exp_b_tot[b]) |t| {
                const eid = gbu[tb + t * 6 + 0];
                const bcnt = gbu[tb + t * 6 + 1];
                try testing.expect(eid < E);
                if (b == 3) try testing.expectEqual(@as(u32, 4), bcnt) else try testing.expectEqual(@as(u32, @intCast(b + 1)), bcnt);
                for (0..bcnt) |j| {
                    const pair = gbu[tb + t * 6 + 2 + j];
                    const pr = pair >> 8;
                    const pslot = pair & 0xff;
                    try testing.expectEqual(eid, ru[pr * 2 * b_topk + pslot]);
                    const flat = pr * b_topk + pslot;
                    try testing.expect(!seen[flat]);
                    seen[flat] = true;
                    seen_cnt += 1;
                }
            }
        }
        try testing.expectEqual(@as(usize, b_rows * b_topk), seen_cnt);
    }

    // 4. 1-barrier df_top16_part adversarial single-SIMD top-16 + cross-lane tie-breaks (kind=0 & kind=1)
    {
        const rows: u32 = 3;
        const vocab: u32 = 248320;
        const shards: u32 = 128;
        const top_k: u32 = 16;
        const chunk: u32 = (vocab + shards - 1) / shards;
        const lg = try ctx.alloc(rows * vocab);
        const pv = try ctx.alloc(rows * shards * (top_k + 2));
        const pi = try ctx.alloc(rows * shards * top_k);
        const tv = try ctx.alloc(rows * top_k);
        const ti = try ctx.alloc(rows * top_k);
        defer {
            lg.deinit();
            pv.deinit();
            pi.deinit();
            tv.deinit();
            ti.deinit();
        }
        const lf = lg.floats();
        for (lf) |*v| v.* = rand.floatNorm(f32) * 2.0 - 10.0;

        const lo5: u32 = 5 * chunk;
        var expected_ids: [rows][top_k]u32 = undefined;
        var expected_vals: [rows][top_k]f32 = undefined;
        for (0..rows) |r| {
            for (0..8) |k| {
                const lane = 16 + @as(u32, @intCast(k)) * 2;
                const tid_off = 3 * 32 + lane;
                const idx = lo5 + tid_off;
                lf[r * vocab + idx] = 30.0;
                expected_ids[r][k] = idx;
                expected_vals[r][k] = 30.0;
            }
            for (0..8) |k| {
                const lane = 1 + @as(u32, @intCast(k)) * 2;
                const tid_off = 3 * 32 + lane + 256;
                const idx = lo5 + tid_off;
                const val: f32 = 29.0 - @as(f32, @floatFromInt(k));
                lf[r * vocab + idx] = val;
                expected_ids[r][8 + k] = idx;
                expected_vals[r][8 + k] = val;
            }
        }
        for ([_]u32{ 0, 1 }) |kind| {
            const p1: gpu.Params = .{ .rows = rows, .x = 0, .xs = vocab, .m = vocab, .heads = shards, .n = top_k, .kind = kind, .eps = 30.0 };
            const p2: gpu.Params = .{ .rows = rows, .heads = shards, .n = top_k, .kind = kind, .eps = 30.0 };
            try gpu.dispatch(ctx, "df_top16_part", &.{ lg, pv, pi }, &p1, @as(usize, rows) * shards * 256, 256);
            try gpu.dispatch(ctx, "df_top16_merge", &.{ pv, pi, tv, ti }, &p2, @as(usize, rows) * 256, 256);
            try ctx.finish();

            const got_v = tv.floats();
            const got_i = ti.structs(u32);
            for (0..rows) |r| {
                for (0..top_k) |k| {
                    try testing.expectEqual(expected_ids[r][k], got_i[r * top_k + k]);
                    try close(expected_vals[r][k], got_v[r * top_k + k], 1.0e-5);
                }
            }
        }
    }
}

test "Wave 11 cold-DRAM verified kernels match references" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const ctx = try gpu.open();
    defer ctx.deinit();
    var prng = rng(1111);
    const rand = prng.random();

    const PackQ = struct {
        buf: metal.Buffer,
        w: u64,
        s: u64,
        b: u64,

        fn init(mctx: metal.Context, q: Quant, w_off: u64, pad_s: u64, pad_b: u64) !@This() {
            const wb = std.mem.sliceAsBytes(q.w.floats());
            const sb = std.mem.sliceAsBytes(q.s.floats());
            const bb = std.mem.sliceAsBytes(q.b.floats());
            const s_off = w_off + wb.len + pad_s;
            const b_off = s_off + sb.len + pad_b;
            const buf = try mctx.alloc((b_off + bb.len + 512) / 4);
            const pb = std.mem.sliceAsBytes(buf.floats());
            @memset(pb, 0);
            @memcpy(pb[w_off..][0..wb.len], wb);
            @memcpy(pb[s_off..][0..sb.len], sb);
            @memcpy(pb[b_off..][0..bb.len], bb);
            return .{ .buf = buf, .w = w_off, .s = s_off, .b = b_off };
        }
    };

    // 1a. mk_q4_g64_fp32_regmma_sk8_nt1_k64 (m=133 odd, n=1024, rows=4, odd off, NaN poison)
    {
        const m: u32 = 133;
        const n: u32 = 1024;
        const q = try quantize(ctx, a, &prng, m, n, 64);
        defer {
            a.free(q.dense);
            q.w.deinit();
            q.s.deinit();
            q.b.deinit();
        }
        const pk = try PackQ.init(ctx, q, 11, 5, 3);
        defer pk.buf.deinit();
        const xs: u32 = n + 4;
        const ys: u32 = m + 4;
        const ab = try ctx.alloc(8 * xs + 2 * 8 * ys);
        defer ab.deinit();
        const af = ab.floats();
        const rows: u32 = 4;
        @memset(af[0 .. 8 * xs], std.math.nan(f32));
        for (0..rows) |r| for (0..n) |c| {
            af[r * xs + c] = rand.floatNorm(f32) * 0.2;
        };
        const y_ref: u32 = 8 * xs;
        const y_new: u32 = y_ref + 8 * ys;
        const p_ref: gpu.Params = .{
            .w = pk.w, .s = pk.s, .b = pk.b, .rows = rows, .x = 0, .xs = xs, .y = y_ref, .ys = ys,
            .n = n, .m = m, .bits = 4, .group = 64, .sdtype = 2, .bdtype = 2,
        };
        var p_new = p_ref;
        p_new.y = y_new;
        try gpu.dispatch(ctx, "mk_q4_g64_fp32_mma_intg_sk8_bn8", &.{ pk.buf, pk.buf, pk.buf, ab }, &p_ref, ((@as(usize, m) + 7) / 8) * 256, 256);
        try gpu.dispatch(ctx, "mk_q4_g64_fp32_regmma_sk8_nt1_k64", &.{ pk.buf, pk.buf, pk.buf, ab }, &p_new, ((@as(usize, m) + 7) / 8) * 256, 256);
        try ctx.finish();
        for (0..rows) |r| for (0..m) |c| {
            const rv = af[y_ref + r * ys + c];
            try close(rv, af[y_new + r * ys + c], @max(@as(f32, 1.0e-4), @abs(rv) * 1.0e-4));
        };
    }

    // 1b. mk_q4_g64_fp32_regmma_multi_sk4_nt2_k64 (2 matrices m={37,29}, n=512, rows=3,4, odd off, NaN poison)
    {
        const n: u32 = 512;
        const ms = [_]u32{ 37, 29 };
        var qs: [2]Quant = undefined;
        var tot_bytes: usize = 1024;
        for (0..2) |mi| {
            qs[mi] = try quantize(ctx, a, &prng, ms[mi], n, 64);
            tot_bytes += std.mem.sliceAsBytes(qs[mi].w.floats()).len + std.mem.sliceAsBytes(qs[mi].s.floats()).len * 2 + 64;
        }
        defer for (qs) |q| {
            a.free(q.dense);
            q.w.deinit();
            q.s.deinit();
            q.b.deinit();
        };
        const pbuf = try ctx.alloc(tot_bytes / 4);
        defer pbuf.deinit();
        const pb = std.mem.sliceAsBytes(pbuf.floats());
        @memset(pb, 0);
        var w_offs: [2]u64 = undefined;
        var s_offs: [2]u64 = undefined;
        var b_offs: [2]u64 = undefined;
        var cur: u64 = 13;
        for (0..2) |mi| {
            const wb = std.mem.sliceAsBytes(qs[mi].w.floats());
            const sb = std.mem.sliceAsBytes(qs[mi].s.floats());
            const bb = std.mem.sliceAsBytes(qs[mi].b.floats());
            w_offs[mi] = cur;
            @memcpy(pb[cur..][0..wb.len], wb);
            cur += wb.len + 3;
            s_offs[mi] = cur;
            @memcpy(pb[cur..][0..sb.len], sb);
            cur += sb.len + 5;
            b_offs[mi] = cur;
            @memcpy(pb[cur..][0..bb.len], bb);
            cur += bb.len + 7;
        }
        const xs: u32 = n + 4;
        const ys: u32 = 44;
        const ab = try ctx.alloc(8 * xs + 2 * 2 * 8 * ys);
        defer ab.deinit();
        const af = ab.floats();
        for ([_]u32{ 3, 4 }) |rows| {
            @memset(af[0 .. 8 * xs], std.math.nan(f32));
            for (0..rows) |r| for (0..n) |c| {
                af[r * xs + c] = rand.floatNorm(f32) * 0.2;
            };
            var mx_ref: gpu.ParamsX = .{ .p = .{ .rows = rows, .x = 0, .xs = xs, .n = n, .group = 64 }, .count = 2 };
            var mx_new = mx_ref;
            var tiles_tot: usize = 0;
            for (0..2) |mi| {
                mx_ref.mat[mi] = .{ .w = w_offs[mi], .s = s_offs[mi], .b = b_offs[mi], .m = ms[mi], .y = @intCast(8 * xs + mi * 8 * ys), .ys = ys, .sdtype = 2, .bdtype = 2 };
                mx_new.mat[mi] = .{ .w = w_offs[mi], .s = s_offs[mi], .b = b_offs[mi], .m = ms[mi], .y = @intCast(8 * xs + (2 + mi) * 8 * ys), .ys = ys, .sdtype = 2, .bdtype = 2 };
                tiles_tot += (ms[mi] + 15) / 16;
            }
            try gpu.dispatch(ctx, "mk_q4_g64_fp32_mma_multi_1s_bn16_bk32", &.{ pbuf, ab }, &mx_ref, tiles_tot * 32, 32);
            try gpu.dispatch(ctx, "mk_q4_g64_fp32_regmma_multi_sk4_nt2_k64", &.{ pbuf, ab }, &mx_new, tiles_tot * 128, 128);
            try ctx.finish();
            for (0..2) |mi| for (0..rows) |r| for (0..ms[mi]) |c| {
                const rv = af[mx_ref.mat[mi].y + r * ys + c];
                try close(rv, af[mx_new.mat[mi].y + r * ys + c], @max(@as(f32, 1.0e-4), @abs(rv) * 1.0e-4));
            };
        }
    }

    // 2. mk_q4_g64_hyper_up_mix_regmma_4s_nt1 with 2-way simd_shuffle (m=37, n=256, streams=4, rows=2,4,7, odd off, NaN poison)
    {
        const hm_m: u32 = 37;
        const hm_s: u32 = 4;
        const q = try quantize(ctx, a, &prng, hm_s * hm_m, 256, 64);
        defer {
            a.free(q.dense);
            q.w.deinit();
            q.s.deinit();
            q.b.deinit();
        }
        const pk = try PackQ.init(ctx, q, 15, 1, 3);
        defer pk.buf.deinit();
        const xs: u32 = 260;
        const zs: u32 = hm_s * hm_m + 4;
        const ys: u32 = hm_m + 4;
        const ab = try ctx.alloc(8 * xs + 8 * zs + 2 * 8 * ys);
        defer ab.deinit();
        const af = ab.floats();
        for ([_]u32{ 2, 4, 7 }) |rows| {
            @memset(af[0 .. 8 * xs + 8 * zs], std.math.nan(f32));
            const z_off = 8 * xs;
            const y_ref = z_off + 8 * zs;
            const y_new = y_ref + 8 * ys;
            for (0..rows) |r| {
                for (0..256) |c| af[r * xs + c] = rand.floatNorm(f32) * 0.25;
                for (0..hm_s * hm_m) |c| af[z_off + r * zs + c] = rand.floatNorm(f32) * 0.5;
            }
            var p_ref: gpu.Params = .{
                .w = pk.w, .s = pk.s, .b = pk.b, .rows = rows, .x = 0, .xs = xs, .z = z_off, .zs = zs, .y = y_ref, .ys = ys,
                .n = 256, .m = hm_m, .heads = hm_s, .bits = 4, .group = 64, .sdtype = 2, .bdtype = 2,
            };
            var p_new = p_ref;
            p_new.y = y_new;
            try gpu.dispatch(ctx, "mk_q4_g64_hyper_up_mix_fp32_4s", &.{ pk.buf, pk.buf, pk.buf, ab }, &p_ref, ((@as(usize, hm_m) + 7) / 8) * 128, 128);
            try gpu.dispatch(ctx, "mk_q4_g64_hyper_up_mix_regmma_4s_nt1", &.{ pk.buf, pk.buf, pk.buf, ab }, &p_new, ((@as(usize, hm_m) + 7) / 8) * 128, 128);
            try ctx.finish();
            for (0..rows) |r| for (0..hm_m) |c| {
                const rv = af[y_ref + r * ys + c];
                try close(rv, af[y_new + r * ys + c], @max(@as(f32, 1.0e-4), @abs(rv) * 1.0e-4));
            };
        }
    }

    // 3. mk_q4_g64_fp32_stream_sk16_bn1_r4 (m=21 odd, n=8192, rows=2,4, pad_k=0 and pad_k=13, odd off, NaN poison)
    {
        const m: u32 = 21;
        const n: u32 = 8192;
        const q = try quantize(ctx, a, &prng, m, n, 64);
        defer {
            a.free(q.dense);
            q.w.deinit();
            q.s.deinit();
            q.b.deinit();
        }
        const pk = try PackQ.init(ctx, q, 9, 3, 5);
        defer pk.buf.deinit();
        const xs: u32 = n + 4;
        const ys: u32 = m + 3;
        const ab = try ctx.alloc(8 * xs + 2 * 8 * ys);
        defer ab.deinit();
        const af = ab.floats();
        for ([_]u32{ 2, 4 }) |rows| {
            @memset(af[0 .. 8 * xs], std.math.nan(f32));
            for (0..rows) |r| for (0..n) |c| {
                af[r * xs + c] = rand.floatNorm(f32) * 0.15;
            };
            const y_ref: u32 = 8 * xs;
            const y_new: u32 = y_ref + 8 * ys;
            for ([_]struct { pad_k: u32, heads: u32 }{ .{ .pad_k = 0, .heads = 0 }, .{ .pad_k = 13, .heads = 4 } }) |ep| {
                var p_ref: gpu.Params = .{
                    .w = pk.w, .s = pk.s, .b = pk.b, .rows = rows, .x = 0, .xs = xs, .y = y_ref, .ys = ys,
                    .n = n, .m = m, .bits = 4, .group = 64, .sdtype = 2, .bdtype = 2, .pad_k = ep.pad_k, .heads = ep.heads,
                };
                var p_new = p_ref;
                p_new.y = y_new;
                try gpu.dispatch(ctx, "mk_q4_g64_fp32_stream_sk8_bn2_r4", &.{ pk.buf, pk.buf, pk.buf, ab }, &p_ref, ((@as(usize, m) + 1) / 2) * 256, 256);
                try gpu.dispatch(ctx, "mk_q4_g64_fp32_stream_sk16_bn1_r4", &.{ pk.buf, pk.buf, pk.buf, ab }, &p_new, @as(usize, m) * 256, 256);
                try ctx.finish();
                for (0..rows) |r| for (0..m) |c| {
                    const rv = af[y_ref + r * ys + c];
                    try close(rv, af[y_new + r * ys + c], @max(@as(f32, 1.0e-4), @abs(rv) * 1.0e-4));
                };
            }
        }
    }

    // 4. mk_qsa_topk_blocks 12-bit 2-pass + fallback
    {
        // (a) Unaligned p.m=2053, tail n_complete=2051..2052, zeros/neg/NaN/ties vs exact CPU reference
        const rows_a: u32 = 3;
        const m_a: u32 = 2053;
        const k_sel: u32 = 512;
        const pos_a: u32 = 2051 * 4 - 1;
        const sc_a = try ctx.alloc(rows_a * m_a);
        const sel_a = try ctx.alloc(rows_a * k_sel);
        defer {
            sc_a.deinit();
            sel_a.deinit();
        }
        const saf = sc_a.floats();
        for (0..rows_a) |r| {
            for (0..m_a) |b| {
                const modv = (b + r * 7) % 19;
                if (modv == 0) {
                    saf[r * m_a + b] = 0.0;
                } else if (modv == 1) {
                    saf[r * m_a + b] = -1.0;
                } else if (modv == 2) {
                    saf[r * m_a + b] = std.math.nan(f32);
                } else if (modv == 3 or modv == 4) {
                    saf[r * m_a + b] = 3.25;
                } else {
                    saf[r * m_a + b] = @abs(rand.floatNorm(f32)) * 4.0;
                }
            }
        }
        const sp_a: gpu.Params = .{ .rows = rows_a, .pos = pos_a, .n = k_sel, .m = m_a, .every = 4 };
        try gpu.dispatch(ctx, "mk_qsa_topk_blocks", &.{ sc_a, sel_a }, &sp_a, @as(usize, rows_a) * 256, 256);
        try ctx.finish();

        const bits_buf = try a.alloc(u32, m_a);
        const sorted_buf = try a.alloc(u32, m_a);
        const exp_ids = try a.alloc(u32, k_sel);
        defer {
            a.free(bits_buf);
            a.free(sorted_buf);
            a.free(exp_ids);
        }
        const got_a = sel_a.structs(u32);
        for (0..rows_a) |r| {
            const nc = (pos_a + @as(u32, @intCast(r)) + 1) / 4;
            for (0..nc) |b| {
                const fv = saf[r * m_a + b];
                bits_buf[b] = if (fv > 0.0 and std.math.isFinite(fv)) @bitCast(fv) else 0;
            }
            @memcpy(sorted_buf[0..nc], bits_buf[0..nc]);
            std.mem.sort(u32, sorted_buf[0..nc], {}, std.sort.desc(u32));
            const thresh = sorted_buf[k_sel - 1];
            var wp: usize = 0;
            for (0..nc) |b| {
                if (bits_buf[b] > thresh) {
                    exp_ids[wp] = @intCast(b);
                    wp += 1;
                }
            }
            for (0..nc) |b| {
                if (wp >= k_sel) break;
                if (bits_buf[b] == thresh) {
                    exp_ids[wp] = @intCast(b);
                    wp += 1;
                }
            }
            try testing.expectEqual(@as(usize, k_sel), wp);
            try testing.expectEqualSlices(u32, exp_ids, got_a[r * k_sel ..][0..k_sel]);
        }

        // (b) Fallback when tot_cand > 2048: 100 blocks @ 5.0, 3000 blocks @ 2.0
        const n_blk_b: u32 = 4096;
        const sc_b = try ctx.alloc(n_blk_b);
        const sel_b = try ctx.alloc(k_sel);
        defer {
            sc_b.deinit();
            sel_b.deinit();
        }
        const sbf = sc_b.floats();
        @memset(sbf, 0.0);
        var exp_five: [100]u32 = @splat(0);
        var exp_two: [412]u32 = @splat(0);
        var f_i: usize = 0;
        var t_i: usize = 0;
        for (0..n_blk_b) |b| {
            if (b >= 50 and b < 350 and (b - 50) % 3 == 0 and f_i < 100) {
                sbf[b] = 5.0;
                exp_five[f_i] = @intCast(b);
                f_i += 1;
            } else if (b < 3300 and (b % 20 == 0 or b >= 200)) {
                if (b < 3100) {
                    sbf[b] = 2.0;
                    if (t_i < 412) {
                        exp_two[t_i] = @intCast(b);
                        t_i += 1;
                    }
                }
            }
        }
        // Top up exact 3000 entries at 2.0 if needed
        var tw_cnt: usize = t_i;
        for (0..n_blk_b) |b| {
            if (tw_cnt >= 3000) break;
            if (sbf[b] == 0.0) {
                sbf[b] = 2.0;
                tw_cnt += 1;
            }
        }
        // Re-collect expected ascending indices for exact check
        f_i = 0;
        t_i = 0;
        for (0..n_blk_b) |b| {
            if (sbf[b] == 5.0) {
                exp_five[f_i] = @intCast(b);
                f_i += 1;
            } else if (sbf[b] == 2.0 and t_i < 412) {
                exp_two[t_i] = @intCast(b);
                t_i += 1;
            }
        }
        try testing.expectEqual(@as(usize, 100), f_i);
        try testing.expectEqual(@as(usize, 412), t_i);
        const sp_b: gpu.Params = .{ .rows = 1, .pos = n_blk_b * 4 - 1, .n = k_sel, .m = n_blk_b, .every = 4 };
        try gpu.dispatch(ctx, "mk_qsa_topk_blocks", &.{ sc_b, sel_b }, &sp_b, 256, 256);
        try ctx.finish();
        const got_b = sel_b.structs(u32);
        try testing.expectEqualSlices(u32, &exp_five, got_b[0..100]);
        try testing.expectEqualSlices(u32, &exp_two, got_b[100..k_sel]);
    }

    // 5. mk_qsa_score_blocks_verify_mma vs mk_qsa_score_blocks (normal + tail + wraparound)
    {
        const cases = [_]struct { rows: u32, pad_r: u32, n_blk: u32, cap: u32, pos: u32 }{
            .{ .rows = 1, .pad_r = 2, .n_blk = 75, .cap = 320, .pos = 295 },
            .{ .rows = 4, .pad_r = 2, .n_blk = 75, .cap = 320, .pos = 295 },
            .{ .rows = 7, .pad_r = 2, .n_blk = 75, .cap = 320, .pos = 295 },
            .{ .rows = 4, .pad_r = 2, .n_blk = 51, .cap = 96, .pos = 200 },
        };
        for (cases) |c| {
            const iq = try ctx.alloc((c.pad_r + c.rows) * 4 * 128);
            const bk = try ctx.alloc(c.cap * 128);
            const sc_ref = try ctx.alloc(c.rows * c.n_blk);
            const sc_ver = try ctx.alloc(c.rows * c.n_blk);
            defer {
                iq.deinit();
                bk.deinit();
                sc_ref.deinit();
                sc_ver.deinit();
            }
            for (iq.floats()) |*v| v.* = rand.floatNorm(f32) * 0.5;
            for (bk.floats()) |*v| v.* = rand.floatNorm(f32) * 0.5;
            @memset(sc_ref.floats(), -1.0);
            @memset(sc_ver.floats(), -1.0);

            const sp: gpu.Params = .{
                .rows = c.rows, .row0 = 0, .pad_r = c.pad_r, .pos = c.pos,
                .n = 16, .m = c.n_blk, .heads = 4, .dim = 128, .every = 4, .capacity = c.cap,
            };
            try gpu.dispatch(ctx, "mk_qsa_score_blocks", &.{ iq, bk, sc_ref }, &sp, @as(usize, c.rows) * c.n_blk * 32, 128);
            const tgs = (@as(usize, c.n_blk) + 31) / 32;
            try gpu.dispatch(ctx, "mk_qsa_score_blocks_verify_mma", &.{ iq, bk, sc_ver }, &sp, tgs * 128, 128);
            try ctx.finish();

            for (0..c.rows) |r| {
                const nc = (c.pos + r + 1) / 4;
                for (0..nc) |b| {
                    try close(sc_ref.floats()[r * c.n_blk + b], sc_ver.floats()[r * c.n_blk + b], 1.0e-4);
                }
            }
        }
    }
}

test "Wave 12 MoE decode and prefill kernels match references" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const ctx = try gpu.open();
    defer ctx.deinit();
    var prng = rng(1212);
    const rand = prng.random();

    const PackQ = struct {
        buf: metal.Buffer,
        w: u64,
        s: u64,
        b: u64,

        fn init(mctx: metal.Context, q: Quant, w_off: u64, pad_s: u64, pad_b: u64) !@This() {
            const wb = std.mem.sliceAsBytes(q.w.floats());
            const sb = std.mem.sliceAsBytes(q.s.floats());
            const bb = std.mem.sliceAsBytes(q.b.floats());
            const s_off = w_off + wb.len + pad_s;
            const b_off = s_off + sb.len + pad_b;
            const buf = try mctx.alloc((b_off + bb.len + 512) / 4);
            const pb = std.mem.sliceAsBytes(buf.floats());
            @memset(pb, 0);
            @memcpy(pb[w_off..][0..wb.len], wb);
            @memcpy(pb[s_off..][0..sb.len], sb);
            @memcpy(pb[b_off..][0..bb.len], bb);
            return .{ .buf = buf, .w = w_off, .s = s_off, .b = b_off };
        }
    };

    // 1. Decode MoE gate_up sk2_64 b1..b4 (`n=2048`, inter={71, 512}, odd byte offsets, rows=8 all 4 buckets)
    {
        const E: u32 = 8;
        const top_k: u32 = 4;
        const n: u32 = 2048;
        const rows: u32 = 8;
        // Expert layout guarantees all 4 buckets (1, 2, 3, 4) are populated.
        const routes_tbl = [8][4]u32{
            .{ 0, 1, 4, 5 },
            .{ 0, 1, 4, 5 },
            .{ 0, 1, 6, 7 },
            .{ 0, 2, 4, 6 },
            .{ 0, 2, 5, 7 },
            .{ 0, 3, 4, 5 },
            .{ 0, 6, 4, 7 },
            .{ 0, 7, 5, 6 },
        };
        for ([_]u32{ 71, 512 }) |inter| {
            const qg = try quantize(ctx, a, &prng, E * inter, n, 64);
            const qu = try quantize(ctx, a, &prng, E * inter, n, 64);
            a.free(qg.dense);
            a.free(qu.dense);
            defer {
                qg.w.deinit();
                qg.s.deinit();
                qg.b.deinit();
                qu.w.deinit();
                qu.s.deinit();
                qu.b.deinit();
            }
            const pg = try PackQ.init(ctx, qg, 13, 5, 3);
            const pu = try PackQ.init(ctx, qu, 9, 3, 7);
            defer {
                pg.buf.deinit();
                pu.buf.deinit();
            }

            const xs: u32 = n + 4;
            const rs: u32 = 2 * top_k;
            const ys: u32 = top_k * inter;
            const x_off: u32 = 0;
            const r_off: u32 = rows * xs;
            const y_ref: u32 = r_off + rows * rs;
            const y_new: u32 = y_ref + rows * ys;
            const ab = try ctx.alloc(y_new + rows * ys);
            const gb_ref = try ctx.alloc(4096);
            const gb_new = try ctx.alloc(4096);
            defer {
                ab.deinit();
                gb_ref.deinit();
                gb_new.deinit();
            }
            const af = ab.floats();
            const au = ab.structs(u32);
            @memset(af, 0);
            for (0..rows) |r| {
                for (0..n) |c| af[x_off + r * xs + c] = rand.floatNorm(f32) * 0.25;
                for (0..top_k) |s| {
                    au[r_off + r * rs + s] = routes_tbl[r][s];
                    af[r_off + r * rs + top_k + s] = 0.25;
                }
            }

            var gp_ref: gpu.Params = .{ .rows = rows, .x = r_off, .xs = rs, .heads = top_k, .dim = E, .pad_r = (inter + 3) / 4, .taps = 1 };
            var gp_new = gp_ref;
            gp_new.pad_r = inter;
            try gpu.dispatch(ctx, "mk_mlx_moe_group_routes_tasks_b4", &.{ ab, gb_ref }, &gp_ref, 256, 256);
            try gpu.dispatch(ctx, "mk_mlx_moe_group_routes_tasks_b4", &.{ ab, gb_new }, &gp_new, 256, 256);

            var gux_ref: gpu.ParamsX = .{
                .p = .{ .rows = rows, .x = x_off, .xs = xs, .y = y_ref, .ys = ys, .z = r_off, .zs = rs, .n = n, .m = inter, .heads = top_k, .dim = E, .bits = 4, .group = 64 },
                .count = 2,
            };
            gux_ref.mat[0] = .{ .w = pg.w, .s = pg.s, .b = pg.b, .m = inter, .sdtype = 2, .bdtype = 2 };
            gux_ref.mat[1] = .{ .w = pu.w, .s = pu.s, .b = pu.b, .m = inter, .sdtype = 2, .bdtype = 2 };
            const gu_bufs_ref = [_]metal.Buffer{ pg.buf, pg.buf, pg.buf, pu.buf, pu.buf, pu.buf, ab, gb_ref };
            try gpu.dispatchIndirect(ctx, "mk_mlx_moe_gate_up_q4_b1_fp32", &gu_bufs_ref, &gux_ref, gb_ref, 0, 128);
            try gpu.dispatchIndirect(ctx, "mk_mlx_moe_gate_up_q4_b2_fp32", &gu_bufs_ref, &gux_ref, gb_ref, 12, 128);
            try gpu.dispatchIndirect(ctx, "mk_mlx_moe_gate_up_q4_b3_fp32", &gu_bufs_ref, &gux_ref, gb_ref, 24, 128);
            try gpu.dispatchIndirect(ctx, "mk_mlx_moe_gate_up_q4_b4_fp32", &gu_bufs_ref, &gux_ref, gb_ref, 36, 128);

            var gux_new = gux_ref;
            gux_new.p.y = y_new;
            const gu_bufs_new = [_]metal.Buffer{ pg.buf, pg.buf, pg.buf, pu.buf, pu.buf, pu.buf, ab, gb_new };
            try gpu.dispatchIndirect(ctx, "mk_mlx_moe_gate_up_q4_sk2_64_b1_fp32", &gu_bufs_new, &gux_new, gb_new, 0, 64);
            try gpu.dispatchIndirect(ctx, "mk_mlx_moe_gate_up_q4_sk2_64_b2_fp32", &gu_bufs_new, &gux_new, gb_new, 12, 64);
            try gpu.dispatchIndirect(ctx, "mk_mlx_moe_gate_up_q4_sk2_64_b3_fp32", &gu_bufs_new, &gux_new, gb_new, 24, 64);
            try gpu.dispatchIndirect(ctx, "mk_mlx_moe_gate_up_q4_sk2_64_b4_fp32", &gu_bufs_new, &gux_new, gb_new, 36, 64);
            try ctx.finish();

            const gb_u = gb_new.structs(u32);
            for (0..4) |b| try testing.expect(gb_u[24 + b] > 0);
            for (0..rows * ys) |i| {
                const rv = af[y_ref + i];
                try close(rv, af[y_new + i], @max(@as(f32, 1.0e-4), @abs(rv) * 1.0e-4));
            }
        }
    }

    // 2. Decode MoE down s2_bn2 (group=64) & s1_bn4 (group=32) b1..b4 (`n=512`, m={131, 2048}, odd byte offsets)
    {
        const E: u32 = 8;
        const top_k: u32 = 4;
        const n: u32 = 512;
        const rows: u32 = 8;
        const routes_tbl = [8][4]u32{
            .{ 0, 1, 4, 5 },
            .{ 0, 1, 4, 5 },
            .{ 0, 1, 6, 7 },
            .{ 0, 2, 4, 6 },
            .{ 0, 2, 5, 7 },
            .{ 0, 3, 4, 5 },
            .{ 0, 6, 4, 7 },
            .{ 0, 7, 5, 6 },
        };
        for ([_]u32{ 131, 2048 }) |m| {
            const qd = try quantize(ctx, a, &prng, E * m, n, 64);
            a.free(qd.dense);
            defer {
                qd.w.deinit();
                qd.s.deinit();
                qd.b.deinit();
            }
            const pd = try PackQ.init(ctx, qd, 11, 7, 5);
            defer pd.buf.deinit();

            const xs: u32 = top_k * n + 4;
            const rs: u32 = 2 * top_k;
            const x_off: u32 = 0;
            const r_off: u32 = rows * xs;
            const ab = try ctx.alloc(r_off + rows * rs);
            const gb_ref = try ctx.alloc(4096);
            const gb_new = try ctx.alloc(4096);
            const tmp_ref = try ctx.alloc(rows * top_k * m);
            const tmp_s2 = try ctx.alloc(rows * top_k * m);
            const tmp_s1 = try ctx.alloc(rows * top_k * m);
            defer {
                ab.deinit();
                gb_ref.deinit();
                gb_new.deinit();
                tmp_ref.deinit();
                tmp_s2.deinit();
                tmp_s1.deinit();
            }
            const af = ab.floats();
            const au = ab.structs(u32);
            @memset(af, 0);
            for (0..rows) |r| {
                for (0..top_k * n) |c| af[x_off + r * xs + c] = rand.floatNorm(f32) * 0.25;
                for (0..top_k) |s| {
                    au[r_off + r * rs + s] = routes_tbl[r][s];
                    af[r_off + r * rs + top_k + s] = 0.1 + 0.2 * rand.float(f32);
                }
            }

            var gp_ref: gpu.Params = .{ .rows = rows, .x = r_off, .xs = rs, .heads = top_k, .dim = E, .pad_r = 1, .taps = (m + 15) / 16 };
            var gp_new = gp_ref;
            gp_new.taps = (m + 7) / 8;
            try gpu.dispatch(ctx, "mk_mlx_moe_group_routes_tasks_b4", &.{ ab, gb_ref }, &gp_ref, 256, 256);
            try gpu.dispatch(ctx, "mk_mlx_moe_group_routes_tasks_b4", &.{ ab, gb_new }, &gp_new, 256, 256);

            const dp: gpu.Params = .{
                .w = pd.w, .s = pd.s, .b = pd.b, .rows = rows, .x = x_off, .xs = xs, .z = r_off, .zs = rs,
                .n = n, .m = m, .heads = top_k, .dim = E, .bits = 4, .group = 64, .sdtype = 2, .bdtype = 2,
            };
            const bufs_ref = [_]metal.Buffer{ pd.buf, pd.buf, pd.buf, ab, gb_ref, tmp_ref };
            try gpu.dispatchIndirect(ctx, "mk_mlx_moe_down_q4_b1_fp32", &bufs_ref, &dp, gb_ref, 48, 128);
            try gpu.dispatchIndirect(ctx, "mk_mlx_moe_down_q4_b2_fp32", &bufs_ref, &dp, gb_ref, 60, 128);
            try gpu.dispatchIndirect(ctx, "mk_mlx_moe_down_q4_b3_fp32", &bufs_ref, &dp, gb_ref, 72, 128);
            try gpu.dispatchIndirect(ctx, "mk_mlx_moe_down_q4_b4_fp32", &bufs_ref, &dp, gb_ref, 84, 128);

            const bufs_s2 = [_]metal.Buffer{ pd.buf, pd.buf, pd.buf, ab, gb_new, tmp_s2 };
            try gpu.dispatchIndirect(ctx, "mk_mlx_moe_down_q4_s2_bn2_b1_fp32", &bufs_s2, &dp, gb_new, 48, 64);
            try gpu.dispatchIndirect(ctx, "mk_mlx_moe_down_q4_s2_bn2_b2_fp32", &bufs_s2, &dp, gb_new, 60, 64);
            try gpu.dispatchIndirect(ctx, "mk_mlx_moe_down_q4_s2_bn2_b3_fp32", &bufs_s2, &dp, gb_new, 72, 64);
            try gpu.dispatchIndirect(ctx, "mk_mlx_moe_down_q4_s2_bn2_b4_fp32", &bufs_s2, &dp, gb_new, 84, 64);

            const bufs_s1 = [_]metal.Buffer{ pd.buf, pd.buf, pd.buf, ab, gb_new, tmp_s1 };
            try gpu.dispatchIndirect(ctx, "mk_mlx_moe_down_q4_s1_bn4_b1_fp32", &bufs_s1, &dp, gb_new, 48, 32);
            try gpu.dispatchIndirect(ctx, "mk_mlx_moe_down_q4_s1_bn4_b2_fp32", &bufs_s1, &dp, gb_new, 60, 32);
            try gpu.dispatchIndirect(ctx, "mk_mlx_moe_down_q4_s1_bn4_b3_fp32", &bufs_s1, &dp, gb_new, 72, 32);
            try gpu.dispatchIndirect(ctx, "mk_mlx_moe_down_q4_s1_bn4_b4_fp32", &bufs_s1, &dp, gb_new, 84, 32);
            try ctx.finish();

            const rf = tmp_ref.floats();
            const f2 = tmp_s2.floats();
            const f1 = tmp_s1.floats();
            for (0..@as(usize, rows) * top_k * m) |i| {
                try close(rf[i], f2[i], @max(@as(f32, 1.0e-4), @abs(rf[i]) * 1.0e-4));
                try close(rf[i], f1[i], @max(@as(f32, 1.0e-4), @abs(rf[i]) * 1.0e-4));
            }
        }
    }

    // 3. Prefill MoE sorted gate_up_bn32 (rows=24 exercising t_cnt <= 8, 9..16, > 16; inter={71, 512}; round_out={false,true})
    {
        const E: u32 = 6;
        const top_k: u32 = 4;
        const rows: u32 = 24;
        const H_in: u32 = 128;
        const n_pairs: u32 = rows * top_k;
        const max_tiles: u32 = n_pairs / 8 + E;

        // Pattern gives exact tile counts per expert: E0=24 (>16), E1=12 (9..16), E2=12 (9..16), E3=6 (<=8), E4=18 (>16), E5=24 (>16).
        for ([_]u32{ 71, 512 }) |inter| {
            const qg = try quantize(ctx, a, &prng, E * inter, H_in, 64);
            const qu = try quantize(ctx, a, &prng, E * inter, H_in, 64);
            a.free(qg.dense);
            a.free(qu.dense);
            defer {
                qg.w.deinit();
                qg.s.deinit();
                qg.b.deinit();
                qu.w.deinit();
                qu.s.deinit();
                qu.b.deinit();
            }
            const pg = try PackQ.init(ctx, qg, 13, 5, 7);
            const pu = try PackQ.init(ctx, qu, 9, 7, 3);
            defer {
                pg.buf.deinit();
                pu.buf.deinit();
            }

            const x_off: u32 = 0;
            const r_off: u32 = rows * H_in;
            const gu_ref_off: u32 = r_off + rows * (2 * top_k);
            const gu_new_off: u32 = gu_ref_off + rows * (top_k * inter);
            const ab = try ctx.alloc(gu_new_off + rows * (top_k * inter));
            const gb = try ctx.alloc(1 + 3 * max_tiles + n_pairs + 16);
            const tmp = try ctx.alloc(n_pairs * H_in);
            defer {
                ab.deinit();
                gb.deinit();
                tmp.deinit();
            }
            const af = ab.floats();
            const au = ab.structs(u32);
            @memset(af, 0);
            for (0..rows * H_in) |i| af[x_off + i] = rand.floatNorm(f32) * 0.2;
            for (0..rows) |r| {
                au[r_off + r * (2 * top_k) + 0] = 0;
                au[r_off + r * (2 * top_k) + 1] = if (r < 12) 1 else 2;
                au[r_off + r * (2 * top_k) + 2] = if (r < 6) 3 else 4;
                au[r_off + r * (2 * top_k) + 3] = 5;
                for (0..top_k) |s| af[r_off + r * (2 * top_k) + top_k + s] = 0.1 + 0.15 * rand.float(f32);
            }

            var gp: gpu.Params = .{ .rows = rows, .x = r_off, .xs = 2 * top_k, .heads = top_k, .dim = E, .pad_k = max_tiles };
            try gpu.dispatch(ctx, "mk_mlx_moe_group_prefill32", &.{ ab, gb }, &gp, 256, 256);
            var gxp: gpu.Params = .{ .rows = rows, .x = x_off, .xs = H_in, .n = H_in, .heads = top_k, .pad_k = max_tiles };
            try gpu.dispatch(ctx, "mk_mlx_moe_gather_x", &.{ ab, gb, tmp }, &gxp, n_pairs * (H_in / 4), @min(n_pairs * (H_in / 4), 256));

            const dispatch_tiles = @min(n_pairs, n_pairs / 32 + E);
            for ([_]u32{ 0, gpu.flag_round_out }) |flags| {
                var gu_ref: gpu.ParamsX = .{
                    .p = .{ .rows = rows, .x = x_off, .xs = H_in, .y = gu_ref_off, .ys = top_k * inter, .z = r_off, .zs = 2 * top_k, .n = H_in, .m = inter, .heads = top_k, .dim = E, .bits = 4, .group = 64, .flags = flags, .pad_k = max_tiles },
                };
                gu_ref.mat[0] = .{ .w = pg.w, .s = pg.s, .b = pg.b, .m = inter, .sdtype = 2, .bdtype = 2 };
                gu_ref.mat[1] = .{ .w = pu.w, .s = pu.s, .b = pu.b, .m = inter, .sdtype = 2, .bdtype = 2 };
                var gu_new = gu_ref;
                gu_new.p.y = gu_new_off;
                try gpu.dispatch(ctx, "mk_mlx_moe_gate_up_q4_prefill_sorted_4s", &.{ pg.buf, pu.buf, tmp, gb, ab }, &gu_ref, dispatch_tiles * ((inter + 15) / 16) * 128, 128);
                try gpu.dispatch(ctx, "mk_mlx_moe_gate_up_q4_prefill_sorted_bn32", &.{ pg.buf, pu.buf, tmp, gb, ab }, &gu_new, dispatch_tiles * ((inter + 31) / 32) * 128, 128);
                try ctx.finish();

                for (0..n_pairs * inter) |i| {
                    const rv = af[gu_ref_off + i];
                    try close(rv, af[gu_new_off + i], @max(@as(f32, 1.0e-4), @abs(rv) * 1.0e-4));
                }
            }
        }
    }

    // 4. Prefill MoE upgraded sorted down_bn32 vs mk_mlx_moe_down_q4 (rows=24 hitting t_cnt <= 8, 9..16, > 16; m={131, 2048})
    {
        const E: u32 = 6;
        const top_k: u32 = 4;
        const rows: u32 = 24;
        const n_pairs: u32 = rows * top_k;
        const max_tiles: u32 = n_pairs / 8 + E;

        for ([_]struct { dn_k: u32, m_out: u32 }{
            .{ .dn_k = 128, .m_out = 131 },
            .{ .dn_k = 512, .m_out = 2048 },
        }) |dims| {
            const qd = try quantize(ctx, a, &prng, E * dims.m_out, dims.dn_k, 64);
            a.free(qd.dense);
            defer {
                qd.w.deinit();
                qd.s.deinit();
                qd.b.deinit();
            }
            const pd = try PackQ.init(ctx, qd, 11, 3, 5);
            defer pd.buf.deinit();

            const x_slot_off: u32 = 0;
            const x_srt_off: u32 = n_pairs * dims.dn_k;
            const r_off: u32 = x_srt_off + n_pairs * dims.dn_k;
            const dn_ref_off: u32 = r_off + rows * (2 * top_k);
            const dn_new_off: u32 = dn_ref_off + rows * dims.m_out;
            const ab = try ctx.alloc(dn_new_off + rows * dims.m_out);
            const gb = try ctx.alloc(1 + 3 * max_tiles + n_pairs + 16);
            const tmp = try ctx.alloc(n_pairs * dims.m_out);
            defer {
                ab.deinit();
                gb.deinit();
                tmp.deinit();
            }
            const af = ab.floats();
            const au = ab.structs(u32);
            @memset(af, 0);
            for (0..n_pairs * dims.dn_k) |i| af[x_slot_off + i] = rand.floatNorm(f32) * 0.2;
            for (0..rows) |r| {
                au[r_off + r * (2 * top_k) + 0] = 0;
                au[r_off + r * (2 * top_k) + 1] = if (r < 12) 1 else 2;
                au[r_off + r * (2 * top_k) + 2] = if (r < 6) 3 else 4;
                au[r_off + r * (2 * top_k) + 3] = 5;
                for (0..top_k) |s| af[r_off + r * (2 * top_k) + top_k + s] = 0.1 + 0.15 * rand.float(f32);
            }

            var gp: gpu.Params = .{ .rows = rows, .x = r_off, .xs = 2 * top_k, .heads = top_k, .dim = E, .pad_k = max_tiles };
            try gpu.dispatch(ctx, "mk_mlx_moe_group_prefill32", &.{ ab, gb }, &gp, 256, 256);
            try ctx.finish();

            const gbu = gb.structs(u32);
            for (0..n_pairs) |s| {
                const pair = gbu[1 + 3 * max_tiles + s];
                const ri: usize = @intCast(pair >> 8);
                const si: usize = @intCast(pair & 0xff);
                @memcpy(
                    af[x_srt_off + s * dims.dn_k ..][0..dims.dn_k],
                    af[x_slot_off + (ri * top_k + si) * dims.dn_k ..][0..dims.dn_k],
                );
            }

            const dn_ref_p: gpu.Params = .{
                .w = pd.w, .s = pd.s, .b = pd.b, .rows = rows, .x = x_slot_off, .xs = top_k * dims.dn_k,
                .y = dn_ref_off, .ys = dims.m_out, .z = r_off, .zs = 2 * top_k,
                .n = dims.dn_k, .m = dims.m_out, .heads = top_k, .dim = E, .bits = 4, .group = 64, .sdtype = 2, .bdtype = 2,
            };
            try gpu.dispatch(ctx, "mk_mlx_moe_down_q4", &.{ pd.buf, pd.buf, pd.buf, ab }, &dn_ref_p, @as(usize, rows) * ((dims.m_out + 1) / 2) * 256, 256);

            const dispatch_tiles = @min(n_pairs, n_pairs / 32 + E);
            var dn_new_p = dn_ref_p;
            dn_new_p.x = x_srt_off;
            dn_new_p.y = dn_new_off;
            dn_new_p.pad_k = max_tiles;
            try gpu.dispatch(ctx, "mk_mlx_moe_down_q4_prefill_sorted_bn32", &.{ pd.buf, pd.buf, pd.buf, ab, gb, tmp }, &dn_new_p, dispatch_tiles * ((dims.m_out + 31) / 32) * 128, 128);
            if (dims.m_out % 4 == 0) {
                const red_t = @as(usize, rows) * (dims.m_out / 4);
                try gpu.dispatch(ctx, "mk_mlx_moe_reduce_slots", &.{ tmp, ab }, &dn_new_p, red_t, @min(red_t, 256));
                try ctx.finish();
                for (0..rows * dims.m_out) |i| {
                    const rv = af[dn_ref_off + i];
                    try close(rv, af[dn_new_off + i], @max(@as(f32, 1.0e-4), @abs(rv) * 1.0e-4));
                }
            } else {
                try ctx.finish();
                const tf = tmp.floats();
                for (0..rows) |r| for (0..dims.m_out) |c| {
                    var sum: f32 = 0.0;
                    for (0..top_k) |s| sum += tf[(r * top_k + s) * dims.m_out + c];
                    const rv = af[dn_ref_off + r * dims.m_out + c];
                    try close(rv, sum, @max(@as(f32, 1.0e-4), @abs(rv) * 1.0e-4));
                };
            }
        }
    }
}

test "Wave 13 wide streaming MoE matches references" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const ctx = try gpu.open();
    defer ctx.deinit();
    var prng = rng(1313);
    const rand = prng.random();

    const PackQ = struct {
        buf: metal.Buffer,
        w: u64,
        s: u64,
        b: u64,

        fn init(mctx: metal.Context, q: Quant, w_off: u64, pad_s: u64, pad_b: u64) !@This() {
            const wb = std.mem.sliceAsBytes(q.w.floats());
            const sb = std.mem.sliceAsBytes(q.s.floats());
            const bb = std.mem.sliceAsBytes(q.b.floats());
            const s_off = w_off + wb.len + pad_s;
            const b_off = s_off + sb.len + pad_b;
            const buf = try mctx.alloc((b_off + bb.len + 512) / 4);
            const pb = std.mem.sliceAsBytes(buf.floats());
            @memset(pb, 0);
            @memcpy(pb[w_off..][0..wb.len], wb);
            @memcpy(pb[s_off..][0..sb.len], sb);
            @memcpy(pb[b_off..][0..bb.len], bb);
            return .{ .buf = buf, .w = w_off, .s = s_off, .b = b_off };
        }
    };

    // 4A. Wide streaming MoE (tasks_b4_wide + sk2_64_wb1..wb3 + wb4/wb4_regmma + s1_bn4_wb1..wb4) rows=47, top_k=8, E=64, hidden=131
    {
        const E: u32 = 64;
        const top_k: u32 = 8;
        const rows: u32 = 47;
        const k_gu: u32 = 2048;
        const inter: u32 = 512;
        const hidden: u32 = 131;

        const qg = try quantize(ctx, a, &prng, E * inter, k_gu, 64);
        const qu = try quantize(ctx, a, &prng, E * inter, k_gu, 64);
        const qd = try quantize(ctx, a, &prng, E * hidden, inter, 64);
        a.free(qg.dense);
        a.free(qu.dense);
        a.free(qd.dense);
        defer {
            qg.w.deinit();
            qg.s.deinit();
            qg.b.deinit();
            qu.w.deinit();
            qu.s.deinit();
            qu.b.deinit();
            qd.w.deinit();
            qd.s.deinit();
            qd.b.deinit();
        }
        const pg = try PackQ.init(ctx, qg, 13, 5, 7);
        const pu = try PackQ.init(ctx, qu, 9, 3, 5);
        const pd = try PackQ.init(ctx, qd, 11, 7, 3);
        defer {
            pg.buf.deinit();
            pu.buf.deinit();
            pd.buf.deinit();
        }

        const xs: u32 = k_gu + 4;
        const rs: u32 = 2 * top_k;
        const ys_gu: u32 = top_k * inter;
        const x_off: u32 = 0;
        const r_off: u32 = rows * xs;
        const gu_ref: u32 = r_off + rows * rs;
        const gu_new: u32 = gu_ref + rows * ys_gu;
        const gu_reg: u32 = gu_new + rows * ys_gu;
        const dn_ref: u32 = gu_reg + rows * ys_gu;
        const ab = try ctx.alloc(dn_ref + rows * hidden);
        const gb = try ctx.alloc(6400);
        const tmp_dn = try ctx.alloc(rows * top_k * hidden);
        defer {
            ab.deinit();
            gb.deinit();
            tmp_dn.deinit();
        }
        const af = ab.floats();
        const au = ab.structs(u32);
        @memset(af, 0);
        for (0..rows) |r| {
            for (0..k_gu) |c| af[x_off + r * xs + c] = rand.floatNorm(f32) * 0.2;
            // Construct routes to populate buckets 1, 2, 3, and 4 simultaneously across 47 rows.
            au[r_off + r * rs + 0] = 0; // freq 47 -> b4 + b3
            au[r_off + r * rs + 1] = 1; // freq 47 -> b4 + b3
            au[r_off + r * rs + 2] = if (r < 2) 2 else if (r < 5) 3 else 4; // E2=2 (b2), E3=3 (b3), E4=42
            au[r_off + r * rs + 3] = 5 + @as(u32, @intCast(r % 59)); // mostly 1 each -> b1!
            for (4..top_k) |s| {
                au[r_off + r * rs + s] = 10 + @as(u32, @intCast((r * 7 + s * 11) % 54));
            }
            // Deduplicate per row just in case, keeping unique expert IDs cleanly within E
            for (0..top_k) |s| {
                var cand = au[r_off + r * rs + s];
                var dup = true;
                while (dup) {
                    dup = false;
                    for (0..s) |p_i| {
                        if (au[r_off + r * rs + p_i] == cand) {
                            cand = (cand + 1) % E;
                            dup = true;
                            break;
                        }
                    }
                }
                au[r_off + r * rs + s] = cand;
                af[r_off + r * rs + top_k + s] = 0.08 + 0.12 * rand.float(f32);
            }
        }

        var gp: gpu.Params = .{ .rows = rows, .x = r_off, .xs = rs, .heads = top_k, .dim = E, .pad_r = inter, .taps = (hidden + 7) / 8, .kind = (inter + 31) / 32 };
        try gpu.dispatch(ctx, "mk_mlx_moe_group_routes_tasks_b4_wide", &.{ ab, gb }, &gp, 256, 256);

        var gux_ref: gpu.ParamsX = .{
            .p = .{ .rows = rows, .x = x_off, .xs = xs, .y = gu_ref, .ys = ys_gu, .z = r_off, .zs = rs, .n = k_gu, .m = inter, .heads = top_k, .dim = E, .bits = 4, .group = 64 },
            .count = 2,
        };
        gux_ref.mat[0] = .{ .w = pg.w, .s = pg.s, .b = pg.b, .m = inter, .sdtype = 2, .bdtype = 2 };
        gux_ref.mat[1] = .{ .w = pu.w, .s = pu.s, .b = pu.b, .m = inter, .sdtype = 2, .bdtype = 2 };
        const gu_simds = @as(usize, rows) * top_k * ((inter + 1) / 2);
        try gpu.dispatch(ctx, "mk_mlx_moe_gate_up_q4", &.{ pg.buf, pg.buf, pg.buf, pu.buf, pu.buf, pu.buf, ab }, &gux_ref, gu_simds * 32, 128);

        var gux_new = gux_ref;
        gux_new.p.y = gu_new;
        const gu_wbufs = [_]metal.Buffer{ pg.buf, pg.buf, pg.buf, pu.buf, pu.buf, pu.buf, ab, gb };
        try gpu.dispatchIndirect(ctx, "mk_mlx_moe_gate_up_q4_sk2_64_wb1_fp32", &gu_wbufs, &gux_new, gb, 0, 64);
        try gpu.dispatchIndirect(ctx, "mk_mlx_moe_gate_up_q4_sk2_64_wb2_fp32", &gu_wbufs, &gux_new, gb, 12, 64);
        try gpu.dispatchIndirect(ctx, "mk_mlx_moe_gate_up_q4_sk2_64_wb3_fp32", &gu_wbufs, &gux_new, gb, 24, 64);
        try gpu.dispatchIndirect(ctx, "mk_mlx_moe_gate_up_q4_sk2_64_wb4_fp32", &gu_wbufs, &gux_new, gb, 36, 64);

        var gux_reg = gux_ref;
        gux_reg.p.y = gu_reg;
        try gpu.dispatchIndirect(ctx, "mk_mlx_moe_gate_up_q4_sk2_64_wb1_fp32", &gu_wbufs, &gux_reg, gb, 0, 64);
        try gpu.dispatchIndirect(ctx, "mk_mlx_moe_gate_up_q4_sk2_64_wb2_fp32", &gu_wbufs, &gux_reg, gb, 12, 64);
        try gpu.dispatchIndirect(ctx, "mk_mlx_moe_gate_up_q4_sk2_64_wb3_fp32", &gu_wbufs, &gux_reg, gb, 24, 64);
        try gpu.dispatchIndirect(ctx, "mk_mlx_moe_gate_up_q4_wb4_regmma_fp32", &gu_wbufs, &gux_reg, gb, 112, 128);

        const dp_ref: gpu.Params = .{
            .w = pd.w, .s = pd.s, .b = pd.b, .rows = rows, .x = gu_ref, .xs = ys_gu,
            .y = dn_ref, .ys = hidden, .z = r_off, .zs = rs,
            .n = inter, .m = hidden, .heads = top_k, .dim = E, .bits = 4, .group = 64, .sdtype = 2, .bdtype = 2,
        };
        try gpu.dispatch(ctx, "mk_mlx_moe_down_q4", &.{ pd.buf, pd.buf, pd.buf, ab }, &dp_ref, @as(usize, rows) * ((hidden + 1) / 2) * 256, 256);

        var dp_new = dp_ref;
        dp_new.x = gu_new;
        const dn_wbufs = [_]metal.Buffer{ pd.buf, pd.buf, pd.buf, ab, gb, tmp_dn };
        try gpu.dispatchIndirect(ctx, "mk_mlx_moe_down_q4_s1_bn4_wb1_fp32", &dn_wbufs, &dp_new, gb, 48, 32);
        try gpu.dispatchIndirect(ctx, "mk_mlx_moe_down_q4_s1_bn4_wb2_fp32", &dn_wbufs, &dp_new, gb, 60, 32);
        try gpu.dispatchIndirect(ctx, "mk_mlx_moe_down_q4_s1_bn4_wb3_fp32", &dn_wbufs, &dp_new, gb, 72, 32);
        try gpu.dispatchIndirect(ctx, "mk_mlx_moe_down_q4_s1_bn4_wb4_fp32", &dn_wbufs, &dp_new, gb, 84, 32);
        try ctx.finish();

        const gbu = gb.structs(u32);
        try testing.expect(gbu[24] > 0);
        try testing.expect(gbu[26] > 0);
        try testing.expect(gbu[27] > 0);
        try testing.expectEqual((inter + 31) / 32, gbu[28]);
        try testing.expectEqual(gbu[27], gbu[29]);
        for (0..rows * ys_gu) |i| {
            const rv = af[gu_ref + i];
            try close(rv, af[gu_new + i], @max(@as(f32, 1.0e-4), @abs(rv) * 1.0e-4));
            try close(rv, af[gu_reg + i], @max(@as(f32, 1.0e-4), @abs(rv) * 1.0e-4));
        }
        const tf = tmp_dn.floats();
        for (0..rows) |r| for (0..hidden) |c| {
            var sum: f32 = 0.0;
            for (0..top_k) |s| sum += tf[(r * top_k + s) * hidden + c];
            const rv = af[dn_ref + r * hidden + c];
            try close(rv, sum, @max(@as(f32, 1.0e-4), @abs(rv) * 1.0e-4));
        };
    }

    // 4B. 256-task overflow regression: 256 experts x 1 pair each => bucket 1 count == 256 (must not wrap 8-bit)
    {
        const E: u32 = 256;
        const top_k: u32 = 8;
        const rows: u32 = 32; // 32 * 8 = 256 distinct pairs
        const k_gu: u32 = 2048;
        const inter: u32 = 37;
        const hidden: u32 = 512;

        const qg = try quantize(ctx, a, &prng, E * inter, k_gu, 64);
        const qu = try quantize(ctx, a, &prng, E * inter, k_gu, 64);
        a.free(qg.dense);
        a.free(qu.dense);
        defer {
            qg.w.deinit();
            qg.s.deinit();
            qg.b.deinit();
            qu.w.deinit();
            qu.s.deinit();
            qu.b.deinit();
        }
        const pg = try PackQ.init(ctx, qg, 7, 3, 5);
        const pu = try PackQ.init(ctx, qu, 5, 7, 3);
        defer {
            pg.buf.deinit();
            pu.buf.deinit();
        }

        const xs: u32 = k_gu;
        const rs: u32 = 2 * top_k;
        const ys_gu: u32 = top_k * inter;
        const r_off: u32 = rows * xs;
        const gu_ref: u32 = r_off + rows * rs;
        const gu_new: u32 = gu_ref + rows * ys_gu;
        const ab = try ctx.alloc(gu_new + rows * ys_gu);
        const gb = try ctx.alloc(6400);
        defer {
            ab.deinit();
            gb.deinit();
        }
        const af = ab.floats();
        const au = ab.structs(u32);
        @memset(af, 0);
        for (0..rows) |r| {
            for (0..k_gu) |c| af[r * xs + c] = rand.floatNorm(f32) * 0.2;
            for (0..top_k) |s| {
                au[r_off + r * rs + s] = @intCast(r * top_k + s);
                af[r_off + r * rs + top_k + s] = 0.25;
            }
        }

        var gp: gpu.Params = .{ .rows = rows, .x = r_off, .xs = rs, .heads = top_k, .dim = E, .pad_r = inter, .taps = (hidden + 7) / 8, .kind = (inter + 31) / 32 };
        try gpu.dispatch(ctx, "mk_mlx_moe_group_routes_tasks_b4_wide", &.{ ab, gb }, &gp, 256, 256);

        var gux_ref: gpu.ParamsX = .{
            .p = .{ .rows = rows, .x = 0, .xs = xs, .y = gu_ref, .ys = ys_gu, .z = r_off, .zs = rs, .n = k_gu, .m = inter, .heads = top_k, .dim = E, .bits = 4, .group = 64 },
            .count = 2,
        };
        gux_ref.mat[0] = .{ .w = pg.w, .s = pg.s, .b = pg.b, .m = inter, .sdtype = 2, .bdtype = 2 };
        gux_ref.mat[1] = .{ .w = pu.w, .s = pu.s, .b = pu.b, .m = inter, .sdtype = 2, .bdtype = 2 };
        const gu_simds = @as(usize, rows) * top_k * ((inter + 1) / 2);
        try gpu.dispatch(ctx, "mk_mlx_moe_gate_up_q4", &.{ pg.buf, pg.buf, pg.buf, pu.buf, pu.buf, pu.buf, ab }, &gux_ref, gu_simds * 32, 128);

        var gux_new = gux_ref;
        gux_new.p.y = gu_new;
        const gu_wbufs = [_]metal.Buffer{ pg.buf, pg.buf, pg.buf, pu.buf, pu.buf, pu.buf, ab, gb };
        try gpu.dispatchIndirect(ctx, "mk_mlx_moe_gate_up_q4_sk2_64_wb1_fp32", &gu_wbufs, &gux_new, gb, 0, 64);
        try ctx.finish();

        const gbu = gb.structs(u32);
        try testing.expectEqual(@as(u32, 256), gbu[24]);
        try testing.expectEqual(@as(u32, 256), gbu[1]);
        try testing.expectEqual(@as(u32, 256), gbu[13]);
        try testing.expectEqual(@as(u32, 0), gbu[25]);
        try testing.expectEqual(@as(u32, 0), gbu[26]);
        try testing.expectEqual(@as(u32, 0), gbu[27]);
        for (0..rows * ys_gu) |i| {
            const rv = af[gu_ref + i];
            try close(rv, af[gu_new + i], @max(@as(f32, 1.0e-4), @abs(rv) * 1.0e-4));
        }
    }
}

test "Wave 14 2-SIMD MoE down, 4-SIMD QSA sparse, 4dv GDN, and b4 regmma match references" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const ctx = try gpu.open();
    defer ctx.deinit();
    var prng = rng(1414);
    const rand = prng.random();

    const PackQ = struct {
        buf: metal.Buffer,
        w: u64,
        s: u64,
        b: u64,

        fn init(mctx: metal.Context, q: Quant, w_off: u64, pad_s: u64, pad_b: u64) !@This() {
            const wb = std.mem.sliceAsBytes(q.w.floats());
            const sb = std.mem.sliceAsBytes(q.s.floats());
            const bb = std.mem.sliceAsBytes(q.b.floats());
            const s_off = w_off + wb.len + pad_s;
            const b_off = s_off + sb.len + pad_b;
            const buf = try mctx.alloc((b_off + bb.len + 512) / 4);
            const pb = std.mem.sliceAsBytes(buf.floats());
            @memset(pb, 0);
            @memcpy(pb[w_off..][0..wb.len], wb);
            @memcpy(pb[s_off..][0..sb.len], sb);
            @memcpy(pb[b_off..][0..bb.len], bb);
            return .{ .buf = buf, .w = w_off, .s = s_off, .b = b_off };
        }
    };

    // 1. mk_mlx_moe_down_q4_prefill_sorted_2s_bn16_db vs mk_mlx_moe_down_q4_prefill_sorted_bn32
    //    (m_out=131 & 256, k=128, rows=47, row0=3, odd offsets 13,5,7)
    {
        const rows: u32 = 47;
        const row0: u32 = 3;
        const tot_rows = row0 + rows;
        const dn_k: u32 = 128;
        const E: u32 = 8;
        const top_k: u32 = 4;
        const n_pairs = @as(usize, rows) * top_k;
        const max_tiles: u32 = @intCast(@min(n_pairs, n_pairs / 32 + E));
        const dispatch_tiles = max_tiles;

        for ([_]u32{ 131, 256 }) |m_out| {
            const qd = try quantize(ctx, a, &prng, @as(usize, E) * m_out, dn_k, 64);
            a.free(qd.dense);
            defer {
                qd.w.deinit();
                qd.s.deinit();
                qd.b.deinit();
            }
            const pd = try PackQ.init(ctx, qd, 13, 5, 7);
            defer pd.buf.deinit();

            const r_off: u32 = 0;
            const x_srt_off: u32 = tot_rows * (2 * top_k);
            const ab = try ctx.alloc(x_srt_off + n_pairs * dn_k);
            const gb = try ctx.alloc(1 + 3 * max_tiles + n_pairs);
            const tmp_ref = try ctx.alloc(n_pairs * m_out);
            const tmp_new = try ctx.alloc(n_pairs * m_out);
            defer {
                ab.deinit();
                gb.deinit();
                tmp_ref.deinit();
                tmp_new.deinit();
            }

            const af = ab.floats();
            const au = ab.structs(u32);
            @memset(af, 0);
            for (0..rows) |r| {
                au[r_off + (row0 + r) * (2 * top_k) + 0] = 0;
                au[r_off + (row0 + r) * (2 * top_k) + 1] = if (r < 12) 1 else 2;
                au[r_off + (row0 + r) * (2 * top_k) + 2] = if (r < 6) 3 else 4;
                au[r_off + (row0 + r) * (2 * top_k) + 3] = 5;
                for (0..top_k) |s| af[r_off + (row0 + r) * (2 * top_k) + top_k + s] = 0.1 + 0.15 * rand.float(f32);
            }
            for (0..n_pairs * dn_k) |i| af[x_srt_off + i] = rand.floatNorm(f32) * 0.2;

            var gp: gpu.Params = .{ .rows = rows, .row0 = row0, .x = r_off, .xs = 2 * top_k, .heads = top_k, .dim = E, .pad_k = max_tiles };
            try gpu.dispatch(ctx, "mk_mlx_moe_group_prefill32", &.{ ab, gb }, &gp, 256, 256);

            const dn_p: gpu.Params = .{
                .w = pd.w, .s = pd.s, .b = pd.b, .rows = rows, .row0 = row0,
                .x = x_srt_off, .xs = 0, .y = 0, .ys = m_out, .z = r_off, .zs = 2 * top_k,
                .n = dn_k, .m = m_out, .heads = top_k, .dim = E, .bits = 4, .group = 64,
                .sdtype = 2, .bdtype = 2, .pad_k = max_tiles,
            };
            try gpu.dispatch(ctx, "mk_mlx_moe_down_q4_prefill_sorted_bn32", &.{ pd.buf, pd.buf, pd.buf, ab, gb, tmp_ref }, &dn_p, dispatch_tiles * ((m_out + 31) / 32) * 128, 128);
            try gpu.dispatch(ctx, "mk_mlx_moe_down_q4_prefill_sorted_2s_bn16_db", &.{ pd.buf, pd.buf, pd.buf, ab, gb, tmp_new }, &dn_p, dispatch_tiles * ((m_out + 15) / 16) * 64, 64);
            try ctx.finish();

            for (0..n_pairs * m_out) |i| {
                const rv = tmp_ref.floats()[i];
                try close(rv, tmp_new.floats()[i], @max(@as(f32, 1.0e-4), @abs(rv) * 1.0e-4));
            }
        }
    }

    // 2. mk_qsa_attn_sparse_prefill_4s_mma vs mk_qsa_attn_sparse and mk_qsa_attn_sparse_prefill_mma
    //    (rows=11, hq=16, hkv=2, D=256, n_sel=13, mixed contiguous/scattered, partial_len 0..3, ring wrap)
    {
        const rows: u32 = 11;
        const pos: u32 = 120;
        const cap: u32 = 128; // pos + rows > cap exercises ring wraparound
        const hq: u32 = 16;
        const hkv: u32 = 2;
        const dim: u32 = 256;
        const cr: u32 = 4;
        const top_b: u32 = 13;
        const scale: f32 = 1.0 / @sqrt(@as(f32, dim));
        const in_stride: u32 = hq * 2 * dim;
        const out_stride: u32 = hq * dim;

        const qq = try ctx.alloc(rows * hq * dim);
        const kc = try ctx.alloc(cap * hkv * dim);
        const vc = try ctx.alloc(cap * hkv * dim);
        const sel = try ctx.alloc(rows * top_b);
        const ab = try ctx.alloc(rows * (in_stride + 3 * out_stride));
        defer {
            qq.deinit();
            kc.deinit();
            vc.deinit();
            sel.deinit();
            ab.deinit();
        }
        for (qq.floats()) |*v| v.* = rand.floatNorm(f32) * 0.4;
        for (kc.floats()) |*v| v.* = rand.floatNorm(f32) * 0.4;
        for (vc.floats()) |*v| v.* = rand.floatNorm(f32) * 0.4;
        for (ab.floats()) |*v| v.* = rand.floatNorm(f32) * 0.4;

        const sel_u = sel.structs(u32);
        for (0..rows) |r| {
            const nc: u32 = @intCast((pos + r + 1) / cr);
            sel_u[r * top_b + 0] = 0;
            sel_u[r * top_b + 1] = 1;
            sel_u[r * top_b + 2] = 4;
            sel_u[r * top_b + 3] = 5;
            sel_u[r * top_b + 4] = 8;
            sel_u[r * top_b + 5] = nc - 4;
            sel_u[r * top_b + 6] = nc - 3;
            for (7..top_b) |k| sel_u[r * top_b + k] = @intCast((k * 3 + r) % nc);
        }

        const off_ref: u32 = rows * in_stride;
        const off_mma: u32 = off_ref + rows * out_stride;
        const off_4s: u32 = off_mma + rows * out_stride;
        var p: gpu.Params = .{
            .rows = rows, .pos = pos, .x = 0, .xs = in_stride, .y = off_ref, .ys = out_stride,
            .m = top_b, .heads = hq, .kv_heads = hkv, .dim = dim, .every = cr, .capacity = cap, .scale = scale,
        };
        try gpu.dispatch(ctx, "mk_qsa_attn_sparse", &.{ ab, qq, kc, vc, sel }, &p, @as(usize, rows) * hq * 256, 256);
        p.y = off_mma;
        try gpu.dispatch(ctx, "mk_qsa_attn_sparse_prefill_mma", &.{ ab, qq, kc, vc, sel }, &p, @as(usize, rows) * hkv * 256, 256);
        p.y = off_4s;
        try gpu.dispatch(ctx, "mk_qsa_attn_sparse_prefill_4s_mma", &.{ ab, qq, kc, vc, sel }, &p, @as(usize, rows) * hkv * 128, 128);
        try ctx.finish();

        for (0..@as(usize, rows) * out_stride) |i| {
            try close(ab.floats()[off_ref + i], ab.floats()[off_4s + i], 1e-3);
            try close(ab.floats()[off_mma + i], ab.floats()[off_4s + i], 1e-4);
        }
    }

    // 3. mk_gated_delta_net_prefill_c8_4dv vs mk_gated_delta_net_prefill_c8
    //    (rows=19 & rows=32, row0=3, heads=4, kv_heads=2, m=128, dim=128, exact 0.0 diff on output & state)
    {
        const kh: u32 = 2;
        const vh: u32 = 4;
        const dim: u32 = 128;
        const row0: u32 = 3;
        const qkv_w = (2 * kh + vh) * dim;
        const row_w = qkv_w + 2 * vh + 2 * vh * dim;
        const out_c8 = qkv_w + 2 * vh;
        const out_4dv = out_c8 + vh * dim;

        for ([_]u32{ 19, 32 }) |rows| {
            const tot_rows = row0 + rows;
            const a_log = try ctx.alloc(vh);
            const dt_bias = try ctx.alloc(vh);
            const ab = try ctx.alloc(tot_rows * row_w);
            const st_c8 = try ctx.alloc(vh * dim * dim);
            const st_4dv = try ctx.alloc(vh * dim * dim);
            defer {
                a_log.deinit();
                dt_bias.deinit();
                ab.deinit();
                st_c8.deinit();
                st_4dv.deinit();
            }
            for (0..vh) |i| {
                a_log.floats()[i] = rand.floatNorm(f32) * 0.2;
                dt_bias.floats()[i] = rand.floatNorm(f32) * 0.2;
            }
            for (0..st_c8.floats().len) |i| {
                const v = rand.floatNorm(f32) * 0.1;
                st_c8.floats()[i] = v;
                st_4dv.floats()[i] = v;
            }
            @memset(ab.floats(), 0);
            for (0..rows) |r| {
                for (0..qkv_w + 2 * vh) |c| ab.floats()[(row0 + r) * row_w + c] = rand.floatNorm(f32) * 0.4;
            }

            var gp: gpu.Params = .{
                .rows = rows, .row0 = row0, .x = 0, .xs = row_w, .y = qkv_w, .ys = row_w, .z = qkv_w + vh, .zs = row_w,
                .every = out_c8, .pad_k = row_w, .kv_heads = kh, .heads = vh, .dim = dim, .m = dim, .eps = 1e-6,
            };
            try gpu.dispatch(ctx, "mk_gated_delta_net_prefill_c8", &.{ a_log, dt_bias, ab, st_c8 }, &gp, @as(usize, vh) * (dim / 8) * 128, 128);
            var gp_4dv = gp;
            gp_4dv.every = out_4dv;
            try gpu.dispatch(ctx, "mk_gated_delta_net_prefill_c8_4dv", &.{ a_log, dt_bias, ab, st_4dv }, &gp_4dv, @as(usize, vh) * (dim / 16) * 128, 128);
            try ctx.finish();

            for (0..rows) |r| for (0..vh * dim) |c| {
                try testing.expectEqual(ab.floats()[(row0 + r) * row_w + out_c8 + c], ab.floats()[(row0 + r) * row_w + out_4dv + c]);
            };
            for (0..st_c8.floats().len) |i| {
                try testing.expectEqual(st_c8.floats()[i], st_4dv.floats()[i]);
            }
        }
    }

    // 3b. mk_gated_delta_net_prefill_wy16_fp32 vs mk_gated_delta_net_prefill_c8_4dv
    //     (rows=16,47,64, strong decay & normal decay, output & state tol=5e-4)
    {
        const kh: u32 = 2;
        const vh: u32 = 4;
        const dim: u32 = 128;
        const row0: u32 = 3;
        const qkv_w = (2 * kh + vh) * dim;
        const row_w = qkv_w + 2 * vh + 2 * vh * dim;
        const out_ref = qkv_w + 2 * vh;
        const out_wy = out_ref + vh * dim;

        for ([_]bool{ false, true }) |strong_decay| {
            for ([_]u32{ 16, 47, 64 }) |rows| {
                const tot_rows = row0 + rows;
                const a_log = try ctx.alloc(vh);
                const dt_bias = try ctx.alloc(vh);
                const ab = try ctx.alloc(tot_rows * row_w);
                const st_ref = try ctx.alloc(vh * dim * dim);
                const st_wy = try ctx.alloc(vh * dim * dim);
                defer {
                    a_log.deinit();
                    dt_bias.deinit();
                    ab.deinit();
                    st_ref.deinit();
                    st_wy.deinit();
                }
                for (0..vh) |i| {
                    a_log.floats()[i] = if (strong_decay) (1.2 + rand.float(f32) * 0.8) else (rand.floatNorm(f32) * 0.25);
                    dt_bias.floats()[i] = if (strong_decay) (0.8 + rand.float(f32) * 1.0) else (rand.floatNorm(f32) * 0.25);
                }
                for (0..st_ref.floats().len) |i| {
                    const v = rand.floatNorm(f32) * 0.1;
                    st_ref.floats()[i] = v;
                    st_wy.floats()[i] = v;
                }
                @memset(ab.floats(), 0);
                for (0..rows) |r| {
                    for (0..qkv_w + 2 * vh) |c| {
                        ab.floats()[(row0 + r) * row_w + c] = if (strong_decay and c >= qkv_w and c < qkv_w + vh)
                            (1.0 + rand.float(f32) * 1.5)
                        else
                            (rand.floatNorm(f32) * 0.4);
                    }
                }

                var gp_ref: gpu.Params = .{
                    .rows = rows, .row0 = row0, .x = 0, .xs = row_w, .y = qkv_w, .ys = row_w, .z = qkv_w + vh, .zs = row_w,
                    .every = out_ref, .pad_k = row_w, .kv_heads = kh, .heads = vh, .dim = dim, .m = dim, .eps = 1e-6,
                };
                var gp_wy = gp_ref;
                gp_wy.every = out_wy;
                try gpu.dispatch(ctx, "mk_gated_delta_net_prefill_c8_4dv", &.{ a_log, dt_bias, ab, st_ref }, &gp_ref, @as(usize, vh) * (dim / 16) * 128, 128);
                try gpu.dispatch(ctx, "mk_gated_delta_net_prefill_wy16_fp32", &.{ a_log, dt_bias, ab, st_wy }, &gp_wy, @as(usize, vh) * (dim / 32) * 128, 128);
                try ctx.finish();

                for (0..rows) |r| for (0..vh * dim) |c| {
                    const rv = ab.floats()[(row0 + r) * row_w + out_ref + c];
                    const wv = ab.floats()[(row0 + r) * row_w + out_wy + c];
                    try close(rv, wv, @max(@as(f32, 5.0e-4), @abs(rv) * 5.0e-4));
                };
                for (0..st_ref.floats().len) |i| {
                    const rv = st_ref.floats()[i];
                    const wv = st_wy.floats()[i];
                    try close(rv, wv, @max(@as(f32, 5.0e-4), @abs(rv) * 5.0e-4));
                }
            }
        }
    }

    // 4. mk_mlx_moe_gate_up_q4_b4_regmma_fp32 (gu_ntiles=512, kind=16, indirect 112, 128) vs sk2_64_b4 (36, 64)
    {
        const E: u32 = 16;
        const top_k: u32 = 8;
        const rows: u32 = 8;
        const H_in: u32 = 2048;
        const inter: u32 = 512;

        const qg = try quantize(ctx, a, &prng, @as(usize, E) * inter, H_in, 64);
        const qu = try quantize(ctx, a, &prng, @as(usize, E) * inter, H_in, 64);
        a.free(qg.dense);
        a.free(qu.dense);
        defer {
            qg.w.deinit();
            qg.s.deinit();
            qg.b.deinit();
            qu.w.deinit();
            qu.s.deinit();
            qu.b.deinit();
        }
        const pg = try PackQ.init(ctx, qg, 15, 5, 7);
        const pu = try PackQ.init(ctx, qu, 13, 3, 9);
        defer {
            pg.buf.deinit();
            pu.buf.deinit();
        }

        const xs: u32 = H_in;
        const rs: u32 = 2 * top_k;
        const ys_gu: u32 = top_k * inter;
        const r_off: u32 = rows * xs;
        const gu_ref: u32 = r_off + rows * rs;
        const gu_reg: u32 = gu_ref + rows * ys_gu;
        const ab = try ctx.alloc(gu_reg + rows * ys_gu);
        const gb = try ctx.alloc(4096);
        defer {
            ab.deinit();
            gb.deinit();
        }
        const af = ab.floats();
        const au = ab.structs(u32);
        @memset(af, 0);
        for (0..rows) |r| {
            for (0..H_in) |c| af[r * xs + c] = rand.floatNorm(f32) * 0.2;
            au[r_off + r * rs + 0] = 0; // freq 8 -> 2 b4 chunks
            au[r_off + r * rs + 1] = 1; // freq 8 -> 2 b4 chunks
            au[r_off + r * rs + 2] = if (r < 4) 2 else 3; // E2=4 (b4), E3=4 (b4)
            au[r_off + r * rs + 3] = 4 + @as(u32, @intCast(r % 12)); // b1/b2 mix
            for (4..top_k) |s| {
                au[r_off + r * rs + s] = 5 + @as(u32, @intCast((r * 3 + s) % 11));
            }
            for (0..top_k) |s| {
                var cand = au[r_off + r * rs + s];
                var dup = true;
                while (dup) {
                    dup = false;
                    for (0..s) |p_i| {
                        if (au[r_off + r * rs + p_i] == cand) {
                            cand = (cand + 1) % E;
                            dup = true;
                            break;
                        }
                    }
                }
                au[r_off + r * rs + s] = cand;
                af[r_off + r * rs + top_k + s] = 0.2;
            }
        }
        @memset(gb.structs(u32), 0);

        const gp: gpu.Params = .{ .rows = rows, .x = r_off, .xs = rs, .heads = top_k, .dim = E, .pad_r = inter, .taps = 1, .kind = 16 };
        try gpu.dispatch(ctx, "mk_mlx_moe_group_routes_tasks_b4", &.{ ab, gb }, &gp, 256, 256);

        var gux_ref: gpu.ParamsX = .{
            .p = .{ .rows = rows, .x = 0, .xs = xs, .y = gu_ref, .ys = ys_gu, .z = r_off, .zs = rs, .n = H_in, .m = inter, .heads = top_k, .dim = E, .bits = 4, .group = 64 },
            .count = 2,
        };
        gux_ref.mat[0] = .{ .w = pg.w, .s = pg.s, .b = pg.b, .m = inter, .sdtype = 2, .bdtype = 2 };
        gux_ref.mat[1] = .{ .w = pu.w, .s = pu.s, .b = pu.b, .m = inter, .sdtype = 2, .bdtype = 2 };
        const bufs = [_]metal.Buffer{ pg.buf, pg.buf, pg.buf, pu.buf, pu.buf, pu.buf, ab, gb };
        try gpu.dispatchIndirect(ctx, "mk_mlx_moe_gate_up_q4_sk2_64_b1_fp32", &bufs, &gux_ref, gb, 0, 64);
        try gpu.dispatchIndirect(ctx, "mk_mlx_moe_gate_up_q4_sk2_64_b2_fp32", &bufs, &gux_ref, gb, 12, 64);
        try gpu.dispatchIndirect(ctx, "mk_mlx_moe_gate_up_q4_sk2_64_b3_fp32", &bufs, &gux_ref, gb, 24, 64);
        try gpu.dispatchIndirect(ctx, "mk_mlx_moe_gate_up_q4_sk2_64_b4_fp32", &bufs, &gux_ref, gb, 36, 64);

        var gux_reg = gux_ref;
        gux_reg.p.y = gu_reg;
        try gpu.dispatchIndirect(ctx, "mk_mlx_moe_gate_up_q4_sk2_64_b1_fp32", &bufs, &gux_reg, gb, 0, 64);
        try gpu.dispatchIndirect(ctx, "mk_mlx_moe_gate_up_q4_sk2_64_b2_fp32", &bufs, &gux_reg, gb, 12, 64);
        try gpu.dispatchIndirect(ctx, "mk_mlx_moe_gate_up_q4_sk2_64_b3_fp32", &bufs, &gux_reg, gb, 24, 64);
        try gpu.dispatchIndirect(ctx, "mk_mlx_moe_gate_up_q4_b4_regmma_fp32", &bufs, &gux_reg, gb, 112, 128);
        try ctx.finish();

        const gbu = gb.structs(u32);
        try testing.expect(gbu[27] > 0);
        try testing.expectEqual(@as(u32, 16), gbu[28]);
        try testing.expectEqual(gbu[27], gbu[29]);
        for (0..rows * ys_gu) |i| {
            const rv = af[gu_ref + i];
            try close(rv, af[gu_reg + i], @max(@as(f32, 1.0e-4), @abs(rv) * 1.0e-4));
        }
    }
}

test "Wave 16: gqa8 stripes=32, df_top16_merge fast path, df_select_path_fast, and compact idx_block_k" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const ctx = try gpu.open();
    defer ctx.deinit();
    var prng = rng(1616);
    const rand = prng.random();

    // 1. df_attention_gqa8_mma_keys[_dyn] stripes=32 vs df_attention (wrap + 2K window)
    {
        const Hq: u32 = 16;
        const Hkv: u32 = 2;
        const D: u32 = 128;
        const B: u32 = 8;
        const window: u32 = 2048;
        const cap: u32 = 2056;
        const q_dim = Hq * D;
        const kv_dim = Hkv * D;
        const scale: f32 = 1.0 / @sqrt(@as(f32, D));

        const q_off: u32 = 0;
        const k_off: u32 = q_off + B * q_dim;
        const v_off: u32 = k_off + B * kv_dim;
        const ref_off: u32 = v_off + B * kv_dim;
        const mma_off: u32 = ref_off + B * q_dim;
        const mma_dyn_off: u32 = mma_off + B * q_dim;
        const ab = try ctx.alloc(mma_dyn_off + B * q_dim);
        defer ab.deinit();
        const k_ring = try ctx.alloc((@as(usize, cap) * kv_dim + 1) / 2);
        defer k_ring.deinit();
        const v_ring = try ctx.alloc((@as(usize, cap) * kv_dim + 1) / 2);
        defer v_ring.deinit();
        const att_partials = try ctx.alloc(32 * @as(usize, Hq) * 8 * 132);
        defer att_partials.deinit();
        const pipe_state = try ctx.alloc(16);
        defer pipe_state.deinit();

        const af = ab.floats();
        const au = ab.structs(u32);
        const kr_u16 = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(k_ring.floats()));
        const vr_u16 = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(v_ring.floats()));
        for ([_]struct { ctx_pos: u32, rows: u32 }{
            .{ .ctx_pos = 3990, .rows = 8 },
            .{ .ctx_pos = 3990, .rows = 3 },
        }) |tc| {
            const min_ctx_start: u32 = tc.ctx_pos + 1 - window;
            const stripes: u32 = 32;
            for (0..cap) |s| {
                for (0..kv_dim) |i| {
                    kr_u16[s * kv_dim + i] = bf16(rand.floatNorm(f32) * 0.35);
                    vr_u16[s * kv_dim + i] = bf16(rand.floatNorm(f32) * 0.35);
                }
            }
            const evicted_slot = @as(usize, (min_ctx_start - 1) % cap);
            @memset(kr_u16[evicted_slot * kv_dim ..][0..kv_dim], 0x7fc0);
            @memset(vr_u16[evicted_slot * kv_dim ..][0..kv_dim], 0x7fc0);
            for (0..tc.rows) |r| {
                for (0..q_dim) |c| af[q_off + r * q_dim + c] = rand.floatNorm(f32) * 0.35;
                for (0..kv_dim) |c| {
                    af[k_off + r * kv_dim + c] = rand.floatNorm(f32) * 0.35;
                    af[v_off + r * kv_dim + c] = rand.floatNorm(f32) * 0.35;
                }
            }
            @memset(af[ref_off .. mma_dyn_off + B * q_dim], 0);
            pipe_state.structs(u32)[0] = tc.ctx_pos;
            var ap: gpu.Params = .{
                .rows = tc.rows,
                .pos = tc.ctx_pos,
                .heads = Hq,
                .kv_heads = Hkv,
                .dim = D,
                .window = window,
                .capacity = cap,
                .taps = stripes,
                .scale = scale,
                .x = q_off,
                .xs = q_dim,
                .y = k_off,
                .ys = kv_dim,
                .z = v_off,
                .zs = kv_dim,
                .every = ref_off,
                .pad_k = q_dim,
            };
            try gpu.dispatch(ctx, "df_attention", &.{ ab, k_ring, v_ring }, &ap, @as(usize, tc.rows) * Hq * 256, 256);
            var am = ap;
            am.every = mma_off;
            try gpu.dispatch(ctx, "df_attention_gqa8_mma_keys", &.{ ab, k_ring, v_ring, att_partials }, &am, @as(usize, Hkv) * stripes * 256, 256);
            try gpu.dispatch(ctx, "df_attention_gqa4_mma_merge", &.{ ab, att_partials }, &am, @as(usize, tc.rows) * Hq * 32, 128);
            var am_dyn = ap;
            am_dyn.pos = 0;
            am_dyn.every = mma_dyn_off;
            try gpu.dispatch(ctx, "df_attention_gqa8_mma_keys_dyn", &.{ ab, k_ring, v_ring, att_partials, pipe_state }, &am_dyn, @as(usize, Hkv) * stripes * 256, 256);
            try gpu.dispatch(ctx, "df_attention_gqa4_mma_merge", &.{ ab, att_partials }, &am_dyn, @as(usize, tc.rows) * Hq * 32, 128);
            try ctx.finish();
            for (0..@as(usize, tc.rows) * q_dim) |i| {
                try close(af[ref_off + i], af[mma_off + i], 3e-3);
                try testing.expectEqual(au[mma_off + i], au[mma_dyn_off + i]);
            }
        }
    }

    // 2. df_top16_merge fast path (shards = 128 & 4, top_k = 16, kind = 0 & 1, ties + -INFINITY padding) vs CPU reference
    {
        const rows: u32 = 3;
        const top_k: u32 = 16;
        const eps: f32 = 30.0;
        for ([_]u32{ 128, 4 }) |shards| {
            const total = shards * top_k;
            const pv = try ctx.alloc(@as(usize, rows) * shards * (top_k + 2));
            const pi = try ctx.alloc(@as(usize, rows) * shards * top_k);
            const tv = try ctx.alloc(@as(usize, rows) * (top_k + 1));
            const ti = try ctx.alloc(@as(usize, rows) * top_k);
            defer {
                pv.deinit();
                pi.deinit();
                tv.deinit();
                ti.deinit();
            }
            const pvf = pv.floats();
            const piu = pi.structs(u32);
            for (0..rows) |r| {
                for (0..shards) |s| {
                    for (0..top_k) |k| {
                        const idx = (r * shards + s) * top_k + k;
                        if (shards == 4 and s == 3 and k >= 8) {
                            pvf[idx] = -std.math.inf(f32);
                            piu[idx] = 0xffffffff;
                        } else {
                            pvf[idx] = rand.floatNorm(f32) * 3.0;
                            piu[idx] = @intCast(s * 1000 + k * 13 + r);
                        }
                    }
                    const sb = rows * shards * top_k + (r * shards + s) * 2;
                    pvf[sb + 0] = 22.0 + rand.float(f32);
                    pvf[sb + 1] = 50.0 + @as(f32, @floatFromInt(s));
                }
                // Deterministic cross-shard ties
                pvf[(r * shards + 1) * top_k + 2] = 25.0;
                piu[(r * shards + 1) * top_k + 2] = 50;
                pvf[(r * shards + 0) * top_k + 4] = 25.0;
                piu[(r * shards + 0) * top_k + 4] = 10;
            }
            for ([_]u32{ 0, 1 }) |kind| {
                const p2: gpu.Params = .{ .rows = rows, .heads = shards, .n = top_k, .kind = kind, .eps = eps };
                try gpu.dispatch(ctx, "df_top16_merge", &.{ pv, pi, tv, ti }, &p2, @as(usize, rows) * 256, 256);
                try ctx.finish();
                const got_v = tv.floats();
                const got_i = ti.structs(u32);
                for (0..rows) |r| {
                    var used = try a.alloc(bool, total);
                    @memset(used, false);
                    var exp_top = try a.alloc(f64, top_k);
                    for (0..top_k) |k| {
                        var bv: f32 = -std.math.inf(f32);
                        var bi: u32 = 0xffffffff;
                        var bj: usize = 0;
                        for (0..total) |j| {
                            if (used[j]) continue;
                            const v = pvf[r * total + j];
                            const id = piu[r * total + j];
                            if (v > bv or (v == bv and id < bi)) {
                                bv = v;
                                bi = id;
                                bj = j;
                            }
                        }
                        used[bj] = true;
                        exp_top[k] = bv;
                        try close(bv, got_v[r * top_k + k], 1.0e-5);
                        try testing.expectEqual(bi, got_i[r * top_k + k]);
                    }
                    if (kind == 1) {
                        var mmax: f64 = -std.math.inf(f64);
                        for (0..shards) |s| {
                            const sb = rows * shards * top_k + (r * shards + s) * 2;
                            if (pvf[sb + 1] > 0) mmax = @max(mmax, pvf[sb + 0]);
                        }
                        var ztot: f64 = 0;
                        for (0..shards) |s| {
                            const sb = rows * shards * top_k + (r * shards + s) * 2;
                            if (pvf[sb + 1] > 0) ztot += @as(f64, pvf[sb + 1]) * @exp(@as(f64, pvf[sb + 0]) - mmax);
                        }
                        var ztop: f64 = 0;
                        for (exp_top) |tv_k| {
                            const cap_v = eps * std.math.tanh(tv_k / eps);
                            ztop += @exp(cap_v - mmax);
                        }
                        const tail_lse: f32 = @floatCast(mmax + @log(@max(ztot - ztop, 1e-30)));
                        try close(tail_lse, got_v[rows * top_k + r], 1.0e-4);
                    }
                }
            }
        }
    }

    // 3. df_select_path_prep[_dyn] + df_select_path_fast[_dyn] (P=7 & P=1, kind=0 & 1, eps=30) vs df_select_path[_dyn]
    {
        const vocab: u32 = 256;
        const rank: u32 = 256;
        const top_k: u32 = 16;
        const anchor: u32 = 77;
        const eps: f32 = 30.0;
        for ([_]u32{ 7, 1 }) |P| {
            const pred_cb = try ctx.alloc((vocab * rank + 1) / 2);
            const succ_cb = try ctx.alloc((vocab * rank + 1) / 2);
            const top_vals = try ctx.alloc(P * (top_k + 1));
            const top_ids = try ctx.alloc(P * top_k);
            const out_ref = try ctx.alloc(2 * (P + 1));
            const out_fast = try ctx.alloc(2 * (P + 1));
            const out_dyn = try ctx.alloc(2 * (P + 1));
            const pipe_state = try ctx.alloc(16);
            const sel_rows: u32 = 1 + (2 * P - 1) * top_k;
            const hsel_words: u32 = ((P * rank + 3) / 4) * 4;
            const scr_words: u32 = ((sel_rows * rank + 1) / 2);
            const arena_b = try ctx.alloc(hsel_words + scr_words);
            defer {
                pred_cb.deinit();
                succ_cb.deinit();
                top_vals.deinit();
                top_ids.deinit();
                out_ref.deinit();
                out_fast.deinit();
                out_dyn.deinit();
                pipe_state.deinit();
                arena_b.deinit();
            }
            const pu16 = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(pred_cb.floats()));
            const su16 = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(succ_cb.floats()));
            for (0..vocab * rank) |i| {
                pu16[i] = bf16(rand.floatNorm(f32) * 0.25);
                su16[i] = bf16(rand.floatNorm(f32) * 0.25);
            }
            for (0..P) |r| {
                for (0..top_k) |k| {
                    top_vals.floats()[r * top_k + k] = 10.0 - @as(f32, @floatFromInt(k)) * 0.3 + rand.floatNorm(f32) * 0.1;
                    top_ids.structs(u32)[r * top_k + k] = @intCast((r * 23 + k * 11 + 5) % vocab);
                }
                top_vals.floats()[P * top_k + r] = -1.5 + @as(f32, @floatFromInt(r)) * 0.1;
            }
            for (0..P * rank) |i| arena_b.floats()[i] = rand.floatNorm(f32) * 0.3;
            pipe_state.structs(u32)[1] = anchor;

            for ([_]u32{ 0, 1 }) |kind| {
                const sp: gpu.Params = .{
                    .rows = P,
                    .n = rank,
                    .m = top_k,
                    .pos = anchor,
                    .x = 0,
                    .xs = rank,
                    .y = hsel_words,
                    .dtype = 2,
                    .kind = kind,
                    .eps = eps,
                };
                try gpu.dispatch(ctx, "df_select_path", &.{ arena_b, pred_cb, succ_cb, top_vals, top_ids, out_ref }, &sp, 512, 512);
                try gpu.dispatch(ctx, "df_select_path_prep", &.{ pred_cb, succ_cb, top_ids, arena_b }, &sp, sel_rows * 32, 32);
                try gpu.dispatch(ctx, "df_select_path_fast", &.{ arena_b, top_vals, top_ids, out_fast }, &sp, 512, 512);
                var sp_dyn = sp;
                sp_dyn.pos = 999999;
                try gpu.dispatch(ctx, "df_select_path_prep_dyn", &.{ pred_cb, succ_cb, top_ids, arena_b, pipe_state }, &sp_dyn, sel_rows * 32, 32);
                try gpu.dispatch(ctx, "df_select_path_fast_dyn", &.{ arena_b, top_vals, top_ids, out_dyn, pipe_state }, &sp_dyn, 512, 512);
                try ctx.finish();

                const rr = out_ref.structs(u32);
                const rf = out_fast.structs(u32);
                const rd = out_dyn.structs(u32);
                for (0..P + 1) |i| {
                    try testing.expectEqual(rr[i], rf[i]);
                    try testing.expectEqual(rr[i], rd[i]);
                }
                if (kind == 1) {
                    for (0..P) |i| {
                        const c_ref: f32 = @bitCast(rr[P + 1 + i]);
                        const c_fast: f32 = @bitCast(rf[P + 1 + i]);
                        const c_dyn: f32 = @bitCast(rd[P + 1 + i]);
                        try close(c_ref, c_fast, 1.0e-6);
                        try close(c_ref, c_dyn, 1.0e-6);
                    }
                }
            }
        }
    }

    // 4. Compact idx_block_k (flags = 1) pool + score_verify_mma + score_mma vs legacy (flags = 0)
    {
        const cr: u32 = 4;
        const dim: u32 = 128;
        const rot: u32 = 64;
        const n_blk: u32 = 75;
        const raw_cap: u32 = 1000;
        const blk_cap: u32 = raw_cap;
        const raw = try ctx.alloc(raw_cap * dim);
        const bk_leg = try ctx.alloc(blk_cap * dim);
        const bk_cmp = try ctx.alloc(blk_cap * dim);
        const nw = try ctx.alloc(dim);
        const freqs = try ctx.alloc(raw_cap * (rot / 2));
        defer {
            raw.deinit();
            bk_leg.deinit();
            bk_cmp.deinit();
            nw.deinit();
            freqs.deinit();
        }
        for (raw.floats()) |*v| v.* = rand.floatNorm(f32);
        for (nw.floats()) |*v| v.* = 0.5 + rand.float(f32);
        for (freqs.floats()) |*v| v.* = rand.float(f32) * 3.14;
        @memset(bk_leg.floats(), 0);
        @memset(bk_cmp.floats(), 0);

        const total_toks: u32 = n_blk * cr;
        const n_out = total_toks / cr;
        var pp_leg: gpu.Params = .{ .rows = total_toks, .pos = 0, .dim = dim, .rot = rot, .every = cr, .capacity = blk_cap, .eps = 1e-6, .flags = 0 };
        var pp_cmp = pp_leg;
        pp_cmp.flags = 1;
        try gpu.dispatch(ctx, "mk_qsa_pool_blocks_packed", &.{ raw, bk_leg, nw, freqs }, &pp_leg, ((n_out + 3) / 4) * 128, 128);
        try gpu.dispatch(ctx, "mk_qsa_pool_blocks_packed", &.{ raw, bk_cmp, nw, freqs }, &pp_cmp, ((n_out + 3) / 4) * 128, 128);

        for ([_]struct { rows: u32, pad_r: u32, pos: u32 }{
            .{ .rows = 4, .pad_r = 2, .pos = total_toks - 5 },
            .{ .rows = 12, .pad_r = 0, .pos = total_toks - 12 },
        }) |tc| {
            const iq = try ctx.alloc((tc.pad_r + tc.rows) * 4 * dim);
            const sc_leg = try ctx.alloc(tc.rows * n_blk);
            const sc_cmp = try ctx.alloc(tc.rows * n_blk);
            defer {
                iq.deinit();
                sc_leg.deinit();
                sc_cmp.deinit();
            }
            for (iq.floats()) |*v| v.* = rand.floatNorm(f32) * 0.5;
            @memset(sc_leg.floats(), -1.0);
            @memset(sc_cmp.floats(), -1.0);
            const sp_leg: gpu.Params = .{ .rows = tc.rows, .pad_r = tc.pad_r, .pos = tc.pos, .n = 16, .m = n_blk, .heads = 4, .dim = dim, .every = cr, .capacity = blk_cap, .flags = 0 };
            var sp_cmp = sp_leg;
            sp_cmp.flags = 1;
            const sc_kname: [:0]const u8 = if (tc.rows <= 8) "mk_qsa_score_blocks_verify_mma" else "mk_qsa_score_blocks_mma";
            const sc_tgs: usize = if (tc.rows <= 8) ((n_blk + 31) / 32) else (((tc.rows + 31) / 32) * ((n_blk + 31) / 32));
            try gpu.dispatch(ctx, sc_kname, &.{ iq, bk_leg, sc_leg }, &sp_leg, sc_tgs * 128, 128);
            try gpu.dispatch(ctx, sc_kname, &.{ iq, bk_cmp, sc_cmp }, &sp_cmp, sc_tgs * 128, 128);
            try ctx.finish();
            for (0..tc.rows) |r| {
                const nc = (tc.pos + r + 1) / cr;
                for (0..nc) |b| try close(sc_leg.floats()[r * n_blk + b], sc_cmp.floats()[r * n_blk + b], 1.0e-5);
            }
        }
    }
}

test "Wave 17: aligned Q4 al16 kernels, fused GDN conv+verify, QSA prep_idx_pool + fast topk, and fast route_tasks_b4" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const ctx = try gpu.open();
    defer ctx.deinit();
    var prng = rng(17017);
    const rand = prng.random();

    const PackQ = struct {
        buf: metal.Buffer,
        w: u64,
        s: u64,
        b: u64,

        fn initAligned16(mctx: metal.Context, q: Quant) !@This() {
            const wb = std.mem.sliceAsBytes(q.w.floats());
            const sb = std.mem.sliceAsBytes(q.s.floats());
            const bb = std.mem.sliceAsBytes(q.b.floats());
            const w_off: u64 = 0;
            const s_off: u64 = (w_off + wb.len + 15) & ~@as(u64, 15);
            const b_off: u64 = (s_off + sb.len + 15) & ~@as(u64, 15);
            const buf = try mctx.alloc((b_off + bb.len + 512) / 4);
            const pb = std.mem.sliceAsBytes(buf.floats());
            @memset(pb, 0);
            @memcpy(pb[w_off..][0..wb.len], wb);
            @memcpy(pb[s_off..][0..sb.len], sb);
            @memcpy(pb[b_off..][0..bb.len], bb);
            return .{ .buf = buf, .w = w_off, .s = s_off, .b = b_off };
        }

        fn initUnaligned(mctx: metal.Context, q: Quant, w_off: u64, pad_s: u64, pad_b: u64) !@This() {
            const wb = std.mem.sliceAsBytes(q.w.floats());
            const sb = std.mem.sliceAsBytes(q.s.floats());
            const bb = std.mem.sliceAsBytes(q.b.floats());
            const s_off = w_off + wb.len + pad_s;
            const b_off = s_off + sb.len + pad_b;
            const buf = try mctx.alloc((b_off + bb.len + 512) / 4);
            const pb = std.mem.sliceAsBytes(buf.floats());
            @memset(pb, 0);
            @memcpy(pb[w_off..][0..wb.len], wb);
            @memcpy(pb[s_off..][0..sb.len], sb);
            @memcpy(pb[b_off..][0..bb.len], bb);
            return .{ .buf = buf, .w = w_off, .s = s_off, .b = b_off };
        }
    };

    // 1. All 7 *_al16 Q4 kernels vs their unaligned counterparts on 16B-aligned buffers.
    // 1a. Single-matrix FP32 Q4 kernels (intg_sk8_bn8_u4_fast, regmma_4s_nt2_k128_db, regmma_sk8_nt1_k64)
    {
        const SingleSpec = struct {
            ref: [:0]const u8,
            al16: [:0]const u8,
            m: u32,
            n: u32,
            rows: u32,
            grid: usize,
            tg: usize,
            flags: u32 = 0,
        };
        const specs = [_]SingleSpec{
            .{ .ref = "mk_q4_g64_fp32_mma_intg_sk8_bn8_u4_fast", .al16 = "mk_q4_g64_fp32_mma_intg_sk8_bn8_u4_fast_al16", .m = 35, .n = 1024, .rows = 4, .grid = ((35 + 7) / 8) * 256, .tg = 256, .flags = gpu.flag_rows8_pad },
            .{ .ref = "mk_q4_g64_fp32_regmma_4s_nt2_k128_db", .al16 = "mk_q4_g64_fp32_regmma_4s_nt2_k128_db_al16", .m = 197, .n = 256, .rows = 4, .grid = ((197 + 63) / 64) * 128, .tg = 128 },
            .{ .ref = "mk_q4_g64_fp32_regmma_sk8_nt1_k64", .al16 = "mk_q4_g64_fp32_regmma_sk8_nt1_k64_al16", .m = 37, .n = 1024, .rows = 4, .grid = ((37 + 7) / 8) * 256, .tg = 256 },
        };
        for (specs) |sp| {
            const q = try quantize(ctx, a, &prng, sp.m, sp.n, 64);
            defer {
                a.free(q.dense);
                q.w.deinit();
                q.s.deinit();
                q.b.deinit();
            }
            const pk = try PackQ.initAligned16(ctx, q);
            defer pk.buf.deinit();
            const xs: u32 = sp.n + 4;
            const ys: u32 = sp.m + 4;
            const y_ref: u32 = 8 * xs;
            const y_al16: u32 = y_ref + 8 * ys;
            const ab = try ctx.alloc(y_al16 + 8 * ys);
            defer ab.deinit();
            const af = ab.floats();
            @memset(af, 0);
            for (0..sp.rows) |r| for (0..sp.n) |c| {
                af[r * xs + c] = rand.floatNorm(f32) * 0.25;
            };
            const p_ref: gpu.Params = .{ .w = pk.w, .s = pk.s, .b = pk.b, .rows = sp.rows, .x = 0, .xs = xs, .y = y_ref, .ys = ys, .n = sp.n, .m = sp.m, .bits = 4, .group = 64, .sdtype = 2, .bdtype = 2, .flags = sp.flags };
            var p_al16 = p_ref;
            p_al16.y = y_al16;
            try gpu.dispatch(ctx, sp.ref, &.{ pk.buf, pk.buf, pk.buf, ab }, &p_ref, sp.grid, sp.tg);
            try gpu.dispatch(ctx, sp.al16, &.{ pk.buf, pk.buf, pk.buf, ab }, &p_al16, sp.grid, sp.tg);
            try ctx.finish();
            for (0..sp.rows) |r| for (0..sp.m) |c| {
                try testing.expectEqual(af[y_ref + r * ys + c], af[y_al16 + r * ys + c]);
            };
        }
    }

    // 1b. Multi-matrix FP32 Q4 kernels (mma_multi_sk4_bn16_bk32_fast, regmma_multi_sk4_nt2_k64)
    {
        const n: u32 = 512;
        const ms = [_]u32{ 19, 35, 64 };
        var qs: [3]Quant = undefined;
        var tot_bytes: usize = 0;
        for (0..3) |mi| {
            qs[mi] = try quantize(ctx, a, &prng, ms[mi], n, 64);
            tot_bytes = ((tot_bytes + 15) & ~@as(usize, 15)) + std.mem.sliceAsBytes(qs[mi].w.floats()).len;
            tot_bytes = ((tot_bytes + 15) & ~@as(usize, 15)) + std.mem.sliceAsBytes(qs[mi].s.floats()).len;
            tot_bytes = ((tot_bytes + 15) & ~@as(usize, 15)) + std.mem.sliceAsBytes(qs[mi].b.floats()).len;
        }
        defer for (0..3) |mi| {
            a.free(qs[mi].dense);
            qs[mi].w.deinit();
            qs[mi].s.deinit();
            qs[mi].b.deinit();
        };
        const pbuf = try ctx.alloc((tot_bytes + 512) / 4);
        defer pbuf.deinit();
        const pb = std.mem.sliceAsBytes(pbuf.floats());
        @memset(pb, 0);
        var w_offs: [3]u64 = undefined;
        var s_offs: [3]u64 = undefined;
        var b_offs: [3]u64 = undefined;
        var cur: usize = 0;
        for (0..3) |mi| {
            const wb = std.mem.sliceAsBytes(qs[mi].w.floats());
            const sb = std.mem.sliceAsBytes(qs[mi].s.floats());
            const bb = std.mem.sliceAsBytes(qs[mi].b.floats());
            w_offs[mi] = cur;
            @memcpy(pb[cur..][0..wb.len], wb);
            cur = (cur + wb.len + 15) & ~@as(usize, 15);
            s_offs[mi] = cur;
            @memcpy(pb[cur..][0..sb.len], sb);
            cur = (cur + sb.len + 15) & ~@as(usize, 15);
            b_offs[mi] = cur;
            @memcpy(pb[cur..][0..bb.len], bb);
            cur = (cur + bb.len + 15) & ~@as(usize, 15);
        }
        const rows: u32 = 4;
        const xs: u32 = n + 4;
        const ys: u32 = 68;
        const ab = try ctx.alloc(8 * xs + 6 * 8 * ys);
        defer ab.deinit();
        const af = ab.floats();
        @memset(af, 0);
        for (0..rows) |r| for (0..n) |c| {
            af[r * xs + c] = rand.floatNorm(f32) * 0.25;
        };
        const MultiSpec = struct { ref: [:0]const u8, al16: [:0]const u8, flags: u32 };
        for ([_]MultiSpec{
            .{ .ref = "mk_q4_g64_fp32_mma_multi_sk4_bn16_bk32_fast", .al16 = "mk_q4_g64_fp32_mma_multi_sk4_bn16_bk32_fast_al16", .flags = gpu.flag_rows8_pad },
            .{ .ref = "mk_q4_g64_fp32_regmma_multi_sk4_nt2_k64", .al16 = "mk_q4_g64_fp32_regmma_multi_sk4_nt2_k64_al16", .flags = 0 },
        }) |msp| {
            var mx_ref: gpu.ParamsX = .{ .p = .{ .rows = rows, .x = 0, .xs = xs, .n = n, .group = 64, .flags = msp.flags }, .count = 3 };
            var mx_al16 = mx_ref;
            var tiles_tot: usize = 0;
            for (0..3) |mi| {
                mx_ref.mat[mi] = .{ .w = w_offs[mi], .s = s_offs[mi], .b = b_offs[mi], .m = ms[mi], .y = @intCast(8 * xs + mi * 8 * ys), .ys = ys, .sdtype = 2, .bdtype = 2 };
                mx_al16.mat[mi] = .{ .w = w_offs[mi], .s = s_offs[mi], .b = b_offs[mi], .m = ms[mi], .y = @intCast(8 * xs + (3 + mi) * 8 * ys), .ys = ys, .sdtype = 2, .bdtype = 2 };
                tiles_tot += (ms[mi] + 15) / 16;
            }
            try gpu.dispatch(ctx, msp.ref, &.{ pbuf, ab }, &mx_ref, tiles_tot * 128, 128);
            try gpu.dispatch(ctx, msp.al16, &.{ pbuf, ab }, &mx_al16, tiles_tot * 128, 128);
            try ctx.finish();
            for (0..3) |mi| for (0..rows) |r| for (0..ms[mi]) |c| {
                try testing.expectEqual(af[mx_ref.mat[mi].y + r * ys + c], af[mx_al16.mat[mi].y + r * ys + c]);
            };
        }
    }

    // 1c. hyper_up_mix_regmma_4s_nt1_al16 and Draft half_4s_nt2_k128_db_al16
    {
        const hm_m: u32 = 37;
        const hm_s: u32 = 4;
        const q = try quantize(ctx, a, &prng, hm_s * hm_m, 256, 64);
        defer {
            a.free(q.dense);
            q.w.deinit();
            q.s.deinit();
            q.b.deinit();
        }
        const pk = try PackQ.initAligned16(ctx, q);
        defer pk.buf.deinit();
        const rows: u32 = 4;
        const xs: u32 = 260;
        const zs: u32 = hm_s * hm_m + 4;
        const ys: u32 = hm_m + 4;
        const ab = try ctx.alloc(8 * xs + 8 * zs + 2 * 8 * ys);
        defer ab.deinit();
        const af = ab.floats();
        @memset(af, 0);
        const z_off: u32 = 8 * xs;
        const y_ref: u32 = z_off + 8 * zs;
        const y_al16: u32 = y_ref + 8 * ys;
        for (0..rows) |r| {
            for (0..256) |c| af[r * xs + c] = rand.floatNorm(f32) * 0.25;
            for (0..hm_s * hm_m) |c| af[z_off + r * zs + c] = rand.floatNorm(f32) * 0.5;
        }
        const p_ref: gpu.Params = .{ .w = pk.w, .s = pk.s, .b = pk.b, .rows = rows, .x = 0, .xs = xs, .z = z_off, .zs = zs, .y = y_ref, .ys = ys, .n = 256, .m = hm_m, .heads = hm_s, .bits = 4, .group = 64, .sdtype = 2, .bdtype = 2 };
        var p_al16 = p_ref;
        p_al16.y = y_al16;
        try gpu.dispatch(ctx, "mk_q4_g64_hyper_up_mix_regmma_4s_nt1", &.{ pk.buf, pk.buf, pk.buf, ab }, &p_ref, ((@as(usize, hm_m) + 7) / 8) * 128, 128);
        try gpu.dispatch(ctx, "mk_q4_g64_hyper_up_mix_regmma_4s_nt1_al16", &.{ pk.buf, pk.buf, pk.buf, ab }, &p_al16, ((@as(usize, hm_m) + 7) / 8) * 128, 128);
        try ctx.finish();
        for (0..rows) |r| for (0..hm_m) |c| {
            try testing.expectEqual(af[y_ref + r * ys + c], af[y_al16 + r * ys + c]);
        };
    }
    {
        const dm: u32 = 197;
        const dn: u32 = 256;
        const drows: u32 = 4;
        const xs: u32 = dn + 4;
        const ys: u32 = dm + 4;
        const q = try quantize(ctx, a, &prng, dm, dn, 64);
        defer {
            a.free(q.dense);
            q.w.deinit();
            q.s.deinit();
            q.b.deinit();
        }
        const pk = try PackQ.initAligned16(ctx, q);
        defer pk.buf.deinit();
        const src_buf = try ctx.alloc(8 * xs);
        const dst_ref = try ctx.alloc(8 * ys);
        const dst_al16 = try ctx.alloc(8 * ys);
        defer {
            src_buf.deinit();
            dst_ref.deinit();
            dst_al16.deinit();
        }
        @memset(src_buf.floats(), 0);
        for (0..drows) |r| for (0..dn) |c| {
            src_buf.floats()[r * xs + c] = rand.floatNorm(f32) * 0.15;
        };
        const dp: gpu.Params = .{ .w = pk.w, .s = pk.s, .b = pk.b, .rows = drows, .x = 0, .xs = xs, .y = 0, .ys = ys, .n = dn, .m = dm, .bits = 4, .group = 64, .sdtype = 2, .bdtype = 2 };
        try gpu.dispatch(ctx, "df_mlx_q4_g64_regmma_half_4s_nt2_k128_db", &.{ src_buf, pk.buf, pk.buf, pk.buf, dst_ref }, &dp, ((@as(usize, dm) + 63) / 64) * 128, 128);
        try gpu.dispatch(ctx, "df_mlx_q4_g64_regmma_half_4s_nt2_k128_db_al16", &.{ src_buf, pk.buf, pk.buf, pk.buf, dst_al16 }, &dp, ((@as(usize, dm) + 63) / 64) * 128, 128);
        try ctx.finish();
        for (0..drows) |r| for (0..dm) |c| {
            try testing.expectEqual(dst_ref.floats()[r * ys + c], dst_al16.floats()[r * ys + c]);
        };
    }

    // 2. mk_gdn_conv_verify_tape_r4 & _r8 vs separate mk_gdn_prep_conv_silu + mk_gdn_verify_tape_v2.
    {
        const kh: u32 = 2;
        const vh: u32 = 4;
        const dim: u32 = 128;
        const vdim: u32 = 32;
        const kdim = kh * dim;
        const val_dim = vh * vdim;
        const conv_dim = 2 * kdim + val_dim;
        const ring_cap: u32 = 11;
        const tape_stride: u32 = ((kdim + val_dim + 2 * vh + 3) / 4) * 4;
        const max_rows: u32 = 8;

        const a_log = try ctx.alloc(vh);
        const dt_bias = try ctx.alloc(vh);
        const cw = try ctx.alloc((4 * conv_dim + 1) / 2 + 8);
        const ring_ref = try ctx.alloc(ring_cap * conv_dim);
        const ring_fus = try ctx.alloc(ring_cap * conv_dim);
        const s_ref = try ctx.alloc(vh * vdim * dim);
        const s_fus = try ctx.alloc(vh * vdim * dim);
        const t_prev = try ctx.alloc(4 * tape_stride);
        const t_ref = try ctx.alloc(max_rows * tape_stride);
        const t_fus = try ctx.alloc(max_rows * tape_stride);
        defer for ([_]metal.Buffer{ a_log, dt_bias, cw, ring_ref, ring_fus, s_ref, s_fus, t_prev, t_ref, t_fus }) |b| b.deinit();

        for (0..vh) |i| {
            a_log.floats()[i] = -1.0 + 0.5 * rand.float(f32);
            dt_bias.floats()[i] = 0.2 * rand.floatNorm(f32);
        }
        const cw16 = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(cw.floats()));
        for (0..4 * conv_dim) |i| cw16[i] = bf16(rand.floatNorm(f32) * 0.25);

        const qkv_s: u32 = conv_dim + 4;
        const act_s: u32 = conv_dim + 4;
        const a_s: u32 = vh + 4;
        const o_s: u32 = val_dim + 4;
        const off_qkv: u32 = 0;
        const off_act: u32 = off_qkv + max_rows * qkv_s;
        const off_a: u32 = off_act + max_rows * act_s;
        const off_b: u32 = off_a + max_rows * a_s;
        const off_o_ref: u32 = off_b + max_rows * a_s;
        const off_o_fus: u32 = off_o_ref + max_rows * o_s;
        const ab = try ctx.alloc(off_o_fus + max_rows * o_s);
        defer ab.deinit();
        const af = ab.floats();

        const GdnCase = struct { rows: u32, taps: u32, pos: u32, kname: [:0]const u8 };
        for ([_]GdnCase{
            .{ .rows = 4, .taps = 0, .pos = 0, .kname = "mk_gdn_conv_verify_tape_r4" },
            .{ .rows = 4, .taps = 3, .pos = 2, .kname = "mk_gdn_conv_verify_tape_r4" },
            .{ .rows = 4, .taps = 3, .pos = 10, .kname = "mk_gdn_conv_verify_tape_r4" },
            .{ .rows = 7, .taps = 4, .pos = 2, .kname = "mk_gdn_conv_verify_tape_r8" },
        }) |gc| {
            for (0..ring_cap * conv_dim) |i| {
                const v = rand.floatNorm(f32) * 0.35;
                ring_ref.floats()[i] = v;
                ring_fus.floats()[i] = v;
            }
            for (0..vh * vdim * dim) |i| {
                const v = rand.floatNorm(f32) * 0.2;
                s_ref.floats()[i] = v;
                s_fus.floats()[i] = v;
            }
            for (0..4 * tape_stride) |i| t_prev.floats()[i] = rand.floatNorm(f32) * 0.15;
            @memset(t_ref.floats(), 0);
            @memset(t_fus.floats(), 0);
            @memset(af, 0);
            for (0..gc.rows) |r| {
                for (0..conv_dim) |c| af[off_qkv + r * qkv_s + c] = rand.floatNorm(f32) * 0.4;
                for (0..vh) |h| {
                    af[off_a + r * a_s + h] = rand.floatNorm(f32) * 0.5;
                    af[off_b + r * a_s + h] = rand.floatNorm(f32) * 0.5;
                }
            }

            const cp_ref: gpu.Params = .{
                .rows = gc.rows, .pos = gc.pos, .x = off_qkv, .xs = qkv_s, .y = off_act, .ys = act_s,
                .n = conv_dim, .taps = 4, .capacity = ring_cap, .dtype = 2,
            };
            const vp_ref: gpu.Params = .{
                .dtype = 0, .sdtype = 0, .rows = gc.rows, .pos = gc.pos, .taps = gc.taps, .capacity = tape_stride,
                .x = off_act, .xs = act_s, .y = off_a, .ys = a_s, .z = off_b, .zs = a_s,
                .every = off_o_ref, .pad_k = o_s, .kv_heads = kh, .heads = vh, .dim = dim, .m = vdim, .eps = 1e-6,
            };
            try gpu.dispatch(ctx, "mk_gdn_prep_conv_silu", &.{ ring_ref, cw, ab }, &cp_ref, conv_dim, @min(conv_dim, 256));
            try gpu.dispatch(ctx, "mk_gdn_verify_tape_v2", &.{ a_log, dt_bias, ab, s_ref, t_prev, t_ref }, &vp_ref, @as(usize, vh) * (vdim / 4) * 32, 128);

            var fx: gpu.ParamsX = .{ .p = vp_ref, .count = 1 };
            fx.p.x = off_qkv;
            fx.p.xs = qkv_s;
            fx.p.every = off_o_fus;
            fx.p.pad_k = o_s;
            fx.mat[0].m = ring_cap;
            fx.mat[0].y = conv_dim;
            fx.mat[0].sdtype = 2;
            try gpu.dispatch(ctx, gc.kname, &.{ a_log, dt_bias, ab, s_fus, t_prev, t_fus, ring_fus, cw }, &fx, @as(usize, vh) * (vdim / 4) * 32, 128);
            try ctx.finish();

            for (0..gc.rows) |r| {
                for (0..val_dim) |c| try close(af[off_o_ref + r * o_s + c], af[off_o_fus + r * o_s + c], 1e-5);
                for (0..tape_stride) |c| try close(t_ref.floats()[r * tape_stride + c], t_fus.floats()[r * tape_stride + c], 1e-5);
            }
            for (0..vh * vdim * dim) |i| try close(s_ref.floats()[i], s_fus.floats()[i], 1e-5);
            try testing.expectEqualSlices(u32, ring_ref.structs(u32), ring_fus.structs(u32));
        }
    }

    // 3. mk_qsa_prep_qkv_r64, mk_qsa_prep_idx_pool, and mk_qsa_topk_blocks (n_complete=1024,2048,4096)
    {
        const q_heads: u32 = 8;
        const kv_heads: u32 = 2;
        const dim: u32 = 256;
        const rot: u32 = 64;
        const rows: u32 = 4;
        const pos: u32 = 17;
        const k_cap: u32 = 16;
        const q_dim = q_heads * dim;
        const kv_dim = kv_heads * dim;
        const in_stride: u32 = 2 * q_dim + 2 * kv_dim + 8;

        const qn_w = try ctx.alloc(dim);
        const kn_w = try ctx.alloc(dim);
        const freqs = try ctx.alloc(64 * (rot / 2));
        const q_ref = try ctx.alloc(rows * q_dim);
        const q_fast = try ctx.alloc(rows * q_dim);
        const kc_ref = try ctx.alloc(k_cap * kv_dim);
        const kc_fast = try ctx.alloc(k_cap * kv_dim);
        const vc_ref = try ctx.alloc(k_cap * kv_dim);
        const vc_fast = try ctx.alloc(k_cap * kv_dim);
        const ab = try ctx.alloc(rows * in_stride);
        defer for ([_]metal.Buffer{ qn_w, kn_w, freqs, q_ref, q_fast, kc_ref, kc_fast, vc_ref, vc_fast, ab }) |b| b.deinit();

        for (qn_w.floats()) |*v| v.* = 0.5 + rand.float(f32);
        for (kn_w.floats()) |*v| v.* = 0.5 + rand.float(f32);
        for (freqs.floats()) |*v| v.* = rand.float(f32) * 0.5;
        for (ab.floats()) |*v| v.* = rand.floatNorm(f32) * 0.5;
        @memset(q_ref.floats(), 0);
        @memset(q_fast.floats(), 0);
        @memset(kc_ref.floats(), 0);
        @memset(kc_fast.floats(), 0);
        @memset(vc_ref.floats(), 0);
        @memset(vc_fast.floats(), 0);

        const qp: gpu.Params = .{
            .rows = rows, .pos = pos, .x = 0, .xs = in_stride, .z = 0, .w = 0, .dtype = 0, .s = 0, .sdtype = 0,
            .heads = q_heads, .kv_heads = kv_heads, .dim = dim, .rot = rot, .capacity = k_cap, .eps = 1e-6,
        };
        const q_units: usize = @as(usize, rows) * (q_heads + kv_heads);
        try gpu.dispatch(ctx, "mk_qsa_prep_qkv", &.{ ab, q_ref, qn_w, kn_w, freqs, kc_ref, vc_ref }, &qp, ((q_units + 3) / 4) * 128, 128);
        try gpu.dispatch(ctx, "mk_qsa_prep_qkv_r64", &.{ ab, q_fast, qn_w, kn_w, freqs, kc_fast, vc_fast }, &qp, q_units * 32, 32);
        try ctx.finish();
        for (0..rows * q_dim) |i| try close(q_ref.floats()[i], q_fast.floats()[i], 1e-5);
        for (0..k_cap * kv_dim) |i| {
            try close(kc_ref.floats()[i], kc_fast.floats()[i], 1e-5);
            try close(vc_ref.floats()[i], vc_fast.floats()[i], 1e-5);
        }
    }
    {
        const i_heads: u32 = 4;
        const i_dim: u32 = 128;
        const i_rot: u32 = 64;
        const cr: u32 = 4;
        const rk_cap: u32 = 16;
        const bk_cap: u32 = 16;
        const max_r: u32 = 6;
        const in_off: u32 = 128;
        const in_s: u32 = in_off + (i_heads + 1) * i_dim + 4;

        const iqn = try ctx.alloc(i_dim);
        const ikn = try ctx.alloc(i_dim);
        const freqs = try ctx.alloc(64 * (i_rot / 2));
        const iq_ref = try ctx.alloc(max_r * i_heads * i_dim);
        const iq_fus = try ctx.alloc(max_r * i_heads * i_dim);
        const rk_ref = try ctx.alloc(rk_cap * i_dim);
        const rk_fus = try ctx.alloc(rk_cap * i_dim);
        const bk_ref = try ctx.alloc(bk_cap * i_dim);
        const bk_fus = try ctx.alloc(bk_cap * i_dim);
        const ab = try ctx.alloc(max_r * in_s);
        defer for ([_]metal.Buffer{ iqn, ikn, freqs, iq_ref, iq_fus, rk_ref, rk_fus, bk_ref, bk_fus, ab }) |b| b.deinit();

        for (iqn.floats()) |*v| v.* = 0.5 + rand.float(f32);
        for (ikn.floats()) |*v| v.* = 0.5 + rand.float(f32);
        for (freqs.floats()) |*v| v.* = rand.float(f32) * 0.5;

        for ([_]struct { pos: u32, rows: u32 }{
            .{ .pos = 9, .rows = 6 },
            .{ .pos = 11, .rows = 4 },
            .{ .pos = 17, .rows = 6 },
        }) |tc| {
            for (ab.floats()) |*v| v.* = rand.floatNorm(f32) * 0.5;
            for (0..rk_cap * i_dim) |i| {
                const v = rand.floatNorm(f32) * 0.4;
                rk_ref.floats()[i] = v;
                rk_fus.floats()[i] = v;
            }
            for (0..bk_cap * i_dim) |i| {
                const v = rand.floatNorm(f32) * 0.4;
                bk_ref.floats()[i] = v;
                bk_fus.floats()[i] = v;
            }
            @memset(iq_ref.floats(), 0);
            @memset(iq_fus.floats(), 0);

            const first_r = (cr - 1 - (tc.pos % cr)) % cr;
            const n_out: u32 = if (tc.rows > first_r) (tc.rows - first_r + cr - 1) / cr else 0;
            const ip_ref: gpu.Params = .{
                .rows = tc.rows, .pos = tc.pos, .x = 0, .xs = in_s, .y = in_off, .z = 0, .dtype = 0,
                .heads = i_heads, .dim = i_dim, .rot = i_rot, .capacity = rk_cap, .eps = 1e-6, .kind = 1,
            };
            const ip_units: usize = @as(usize, tc.rows) * (i_heads + 1);
            try gpu.dispatch(ctx, "mk_qsa_prep_idx", &.{ ab, iq_ref, iqn, freqs, rk_ref }, &ip_ref, ((ip_units + 3) / 4) * 128, 128);
            if (n_out > 0) {
                const pp: gpu.Params = .{ .rows = tc.rows, .pos = tc.pos, .z = 0, .dtype = 0, .dim = i_dim, .rot = i_rot, .every = cr, .capacity = bk_cap, .eps = 1e-6, .flags = 1 };
                try gpu.dispatch(ctx, "mk_qsa_pool_blocks_packed", &.{ rk_ref, bk_ref, ikn, freqs }, &pp, ((@as(usize, n_out) + 3) / 4) * 128, 128);
            }

            var ip_fus = ip_ref;
            ip_fus.sdtype = 0;
            ip_fus.every = cr;
            ip_fus.pad_k = bk_cap;
            ip_fus.pad_r = n_out;
            ip_fus.flags = 1;
            const fus_units: usize = @as(usize, tc.rows) * i_heads + tc.rows + n_out;
            try gpu.dispatch(ctx, "mk_qsa_prep_idx_pool", &.{ ab, iq_fus, iqn, ikn, freqs, rk_fus, bk_fus }, &ip_fus, fus_units * 32, 32);
            try ctx.finish();

            for (0..tc.rows * i_heads * i_dim) |i| try close(iq_ref.floats()[i], iq_fus.floats()[i], 1e-5);
            for (0..rk_cap * i_dim) |i| try close(rk_ref.floats()[i], rk_fus.floats()[i], 1e-5);
            for (0..bk_cap * i_dim) |i| try close(bk_ref.floats()[i], bk_fus.floats()[i], 1e-5);
        }
    }
    {
        const Item = struct { bits: u32, id: u32 };
        const top_k: u32 = 512;
        for ([_]u32{ 1024, 2048, 4096 }) |n_comp| {
            const m_stride = n_comp + 3; // deliberate non-multiple-of-4
            const sc = try ctx.alloc(m_stride);
            const sel = try ctx.alloc(top_k);
            defer {
                sc.deinit();
                sel.deinit();
            }
            const ref_items = try a.alloc(Item, n_comp);
            defer a.free(ref_items);
            for (0..n_comp) |b| {
                const v: f32 = if (b % 29 == 0)
                    -1.0
                else if (b % 31 == 0)
                    0.0
                else if (b % 37 == 0)
                    std.math.inf(f32)
                else if (b % 41 == 0)
                    std.math.nan(f32)
                else if (b % 5 == 0)
                    3.25 // heavy tie cluster
                else
                    0.1 + rand.float(f32) * 8.0;
                sc.floats()[b] = v;
                const bits: u32 = if (v > 0.0 and std.math.isFinite(v)) @bitCast(v) else 0;
                ref_items[b] = .{ .bits = bits, .id = @intCast(b) };
            }
            sc.floats()[n_comp] = 999.0;
            std.mem.sort(Item, ref_items, {}, struct {
                fn lessThan(_: void, lhs: Item, rhs: Item) bool {
                    if (lhs.bits != rhs.bits) return lhs.bits > rhs.bits;
                    return lhs.id < rhs.id;
                }
            }.lessThan);
            const sp: gpu.Params = .{
                .rows = 1, .pos = n_comp * 4 - 1, .n = top_k, .m = m_stride, .every = 4, .flags = 1,
            };
            try gpu.dispatch(ctx, "mk_qsa_topk_blocks", &.{ sc, sel }, &sp, 256, 256);
            try ctx.finish();
            const got = sel.structs(u32)[0..top_k];
            const got_sorted = try a.alloc(Item, top_k);
            defer a.free(got_sorted);
            for (got, 0..) |id, idx| {
                try testing.expect(id < n_comp);
                const v = sc.floats()[id];
                const bits: u32 = if (v > 0.0 and std.math.isFinite(v)) @bitCast(v) else 0;
                got_sorted[idx] = .{ .bits = bits, .id = id };
            }
            std.mem.sort(Item, got_sorted, {}, struct {
                fn lessThan(_: void, lhs: Item, rhs: Item) bool {
                    if (lhs.bits != rhs.bits) return lhs.bits > rhs.bits;
                    return lhs.id < rhs.id;
                }
            }.lessThan);
            for (0..top_k) |idx| {
                try testing.expectEqual(ref_items[idx].bits, got_sorted[idx].bits);
                try testing.expectEqual(ref_items[idx].id, got_sorted[idx].id);
            }
        }
    }

    // 4. df_select_path_fast_dyn sentinel store & mk_qwen4_sh_scalar_route_tasks_b4 aligned vs unaligned
    {
        const P: u32 = 4;
        const rank: u32 = 64;
        const top_k: u32 = 4;
        const vocab: u32 = 32;
        const hsel_words = P * rank;
        const n_pred = 1 + (P - 1) * top_k;
        const n_succ = P * top_k;
        const sel_rows = n_pred + n_succ;
        const pred_cb = try ctx.alloc((vocab * rank) / 2);
        const succ_cb = try ctx.alloc((vocab * rank) / 2);
        const top_vals = try ctx.alloc((P + 1) * top_k);
        const top_ids = try ctx.alloc(P * top_k);
        const out_dyn = try ctx.alloc(2 * P + 16);
        const pipe_state = try ctx.alloc(8);
        const arena_b = try ctx.alloc(hsel_words + sel_rows * (rank / 2));
        defer for ([_]metal.Buffer{ pred_cb, succ_cb, top_vals, top_ids, out_dyn, pipe_state, arena_b }) |b| b.deinit();

        for (std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(pred_cb.floats()))) |*v| v.* = bf16(rand.floatNorm(f32) * 0.25);
        for (std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(succ_cb.floats()))) |*v| v.* = bf16(rand.floatNorm(f32) * 0.25);
        for (0..P) |r| {
            for (0..top_k) |k| {
                top_vals.floats()[r * top_k + k] = 5.0 - @as(f32, @floatFromInt(k));
                top_ids.structs(u32)[r * top_k + k] = @intCast((r * 5 + k) % vocab);
            }
            top_vals.floats()[P * top_k + r] = -1.0;
        }
        for (0..P * rank) |i| arena_b.floats()[i] = rand.floatNorm(f32) * 0.2;
        pipe_state.structs(u32)[1] = 3;
        @memset(out_dyn.structs(u32), 0);
        const sp_dyn: gpu.Params = .{
            .rows = P, .n = rank, .m = top_k, .pos = 999999, .x = 0, .xs = rank, .y = hsel_words,
            .dtype = 2, .kind = 1, .eps = 10.0, .pad_k = 2 * P, .pad_r = 42,
        };
        try gpu.dispatch(ctx, "df_select_path_prep_dyn", &.{ pred_cb, succ_cb, top_ids, arena_b, pipe_state }, &sp_dyn, sel_rows * 32, 32);
        try gpu.dispatch(ctx, "df_select_path_fast_dyn", &.{ arena_b, top_vals, top_ids, out_dyn, pipe_state }, &sp_dyn, 512, 512);
        try ctx.finish();
        try testing.expectEqual(@as(u32, 42), out_dyn.structs(u32)[2 * P]);
    }
    {
        const E: u32 = 256;
        const top_k: u32 = 8;
        const rows: u32 = 4;
        const H_in: u32 = 2048;
        const qsh = try quantize(ctx, a, &prng, 1, H_in, 64);
        defer {
            a.free(qsh.dense);
            qsh.w.deinit();
            qsh.s.deinit();
            qsh.b.deinit();
        }
        const pk_al = try PackQ.initAligned16(ctx, qsh);
        const pk_un = try PackQ.initUnaligned(ctx, qsh, 13, 5, 3);
        defer pk_al.buf.deinit();
        defer pk_un.buf.deinit();

        const x_off: u32 = 0;
        const lg_off: u32 = x_off + rows * H_in;
        const rt_un: u32 = lg_off + rows * E;
        const rt_al: u32 = rt_un + rows * (2 * top_k);
        const sc_un: u32 = rt_al + rows * (2 * top_k);
        const sc_al: u32 = sc_un + rows;
        const ab = try ctx.alloc(sc_al + rows);
        const gb_un = try ctx.alloc(4096);
        const gb_al = try ctx.alloc(4096);
        defer for ([_]metal.Buffer{ ab, gb_un, gb_al }) |b| b.deinit();

        const af = ab.floats();
        for (0..rows * H_in) |i| af[x_off + i] = rand.floatNorm(f32) * 0.25;
        for (0..rows * E) |i| af[lg_off + i] = rand.floatNorm(f32) * 2.0;
        @memset(gb_un.structs(u32), 0);
        @memset(gb_al.structs(u32), 0);

        var shx_un: gpu.ParamsX = .{
            .p = .{ .rows = rows, .x = lg_off, .xs = E, .y = rt_un, .ys = 2 * top_k, .z = x_off, .zs = H_in, .every = sc_un, .pad_k = 1, .n = E, .m = top_k, .dim = H_in, .pad_r = 4, .taps = 16, .kind = 4 },
            .count = 1,
        };
        shx_un.mat[0] = .{ .w = pk_un.w, .s = pk_un.s, .b = pk_un.b, .m = 1, .sdtype = 2, .bdtype = 2 };
        var shx_al = shx_un;
        shx_al.p.y = rt_al;
        shx_al.p.every = sc_al;
        shx_al.mat[0] = .{ .w = pk_al.w, .s = pk_al.s, .b = pk_al.b, .m = 1, .sdtype = 2, .bdtype = 2 };
        try gpu.dispatch(ctx, "mk_qwen4_sh_scalar_route_tasks_b4", &.{ pk_un.buf, pk_un.buf, pk_un.buf, ab, gb_un }, &shx_un, 256, 256);
        try gpu.dispatch(ctx, "mk_qwen4_sh_scalar_route_tasks_b4", &.{ pk_al.buf, pk_al.buf, pk_al.buf, ab, gb_al }, &shx_al, 256, 256);
        try ctx.finish();

        for (0..rows) |r| {
            try testing.expectEqual(af[sc_un + r], af[sc_al + r]);
            for (0..2 * top_k) |k| try testing.expectEqual(af[rt_un + r * 2 * top_k + k], af[rt_al + r * 2 * top_k + k]);
        }
        try testing.expectEqualSlices(u32, gb_un.structs(u32)[0..32], gb_al.structs(u32)[0..32]);
    }
}

test "qwen4 wave18 prefill mma, al16 decode/moe, and blit" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const ctx = try gpu.open();
    defer ctx.deinit();
    var prng = rng(18018);
    const rand = prng.random();

    const Pack16 = struct {
        buf: metal.Buffer,
        w: u64,
        s: u64,
        b: u64,

        fn init(mctx: metal.Context, q: Quant) !@This() {
            const wb = std.mem.sliceAsBytes(q.w.floats());
            const sb = std.mem.sliceAsBytes(q.s.floats());
            const bb = std.mem.sliceAsBytes(q.b.floats());
            const w_off: u64 = 0;
            const s_off: u64 = (w_off + wb.len + 15) & ~@as(u64, 15);
            const b_off: u64 = (s_off + sb.len + 15) & ~@as(u64, 15);
            const buf = try mctx.allocBytes(@intCast(b_off + bb.len + 512));
            const pb = buf.structs(u8);
            @memset(pb, 0);
            @memcpy(pb[w_off..][0..wb.len], wb);
            @memcpy(pb[s_off..][0..sb.len], sb);
            @memcpy(pb[b_off..][0..bb.len], bb);
            return .{ .buf = buf, .w = w_off, .s = s_off, .b = b_off };
        }
    };

    const packMany16 = struct {
        fn call(mctx: metal.Context, qs: []const Quant, out_w: []u64, out_s: []u64, out_b: []u64) !metal.Buffer {
            var total: u64 = 0;
            for (qs) |q| {
                const wb_len = std.mem.sliceAsBytes(q.w.floats()).len;
                const sb_len = std.mem.sliceAsBytes(q.s.floats()).len;
                const bb_len = std.mem.sliceAsBytes(q.b.floats()).len;
                total = ((total + 15) & ~@as(u64, 15)) + wb_len;
                total = ((total + 15) & ~@as(u64, 15)) + sb_len;
                total = ((total + 15) & ~@as(u64, 15)) + bb_len;
            }
            const buf = try mctx.allocBytes(@intCast(total + 512));
            const pb = buf.structs(u8);
            @memset(pb, 0);
            var cursor: u64 = 0;
            for (qs, 0..) |q, idx| {
                const wb = std.mem.sliceAsBytes(q.w.floats());
                const sb = std.mem.sliceAsBytes(q.s.floats());
                const bb = std.mem.sliceAsBytes(q.b.floats());
                const w_off = (cursor + 15) & ~@as(u64, 15);
                @memcpy(pb[w_off..][0..wb.len], wb);
                cursor = w_off + wb.len;
                const s_off = (cursor + 15) & ~@as(u64, 15);
                @memcpy(pb[s_off..][0..sb.len], sb);
                cursor = s_off + sb.len;
                const b_off = (cursor + 15) & ~@as(u64, 15);
                @memcpy(pb[b_off..][0..bb.len], bb);
                cursor = b_off + bb.len;
                out_w[idx] = w_off;
                out_s[idx] = s_off;
                out_b[idx] = b_off;
            }
            return buf;
        }
    }.call;

    // 1. recommendedWorkingSetSize & blitCopy
    {
        try testing.expect(ctx.recommendedWorkingSetSize() > 0);
        const src = try ctx.allocBytes(256);
        const dst = try ctx.allocBytes(256);
        defer {
            src.deinit();
            dst.deinit();
        }
        const sb = src.structs(u8);
        const db = dst.structs(u8);
        for (0..256) |i| sb[i] = @intCast((i * 13 + 7) & 0xff);
        @memset(db, 0xA5);
        try ctx.blitCopy(src, 16, dst, 48, 96);
        try ctx.finish();
        for (db[0..48]) |v| try testing.expectEqual(@as(u8, 0xA5), v);
        try testing.expectEqualSlices(u8, sb[16..112], db[48..144]);
        for (db[144..256]) |v| try testing.expectEqual(@as(u8, 0xA5), v);
    }

    // 2. Wave 20 100% FP32 MMA prefill kernels (dense 32x16, multi 32x16, GLU 16x16, BF16 16x16 & 64x16, BM=64 sorted MoE)
    // 2a. Single matrix: 32x16_bk64_fp32_al16 (M=47), N=132, K=128 vs mk_mlx2_qmm_bf16_g64
    {
        const n_out: u32 = 132;
        const k_in: u32 = 128;
        const q = try quantize(ctx, a, &prng, n_out, k_in, 64);
        defer {
            a.free(q.dense);
            q.w.deinit();
            q.s.deinit();
            q.b.deinit();
        }
        const pk = try Pack16.init(ctx, q);
        defer pk.buf.deinit();

        const rows: u32 = 47;
        const xs: u32 = k_in + 4;
        const ys: u32 = n_out + 5;
        const y_ref: u32 = rows * xs + 16;
        const y_new: u32 = y_ref + rows * ys + 16;
        const ab = try ctx.alloc(y_new + rows * ys);
        defer ab.deinit();
        const af = ab.floats();
        @memset(af, 0);
        for (0..rows) |r| for (0..k_in) |c| {
            af[r * xs + c] = rand.floatNorm(f32) * 0.25;
        };
        const p_ref: gpu.Params = .{
            .w = pk.w, .s = pk.s, .b = pk.b, .rows = rows, .x = 0, .xs = xs,
            .y = y_ref, .ys = ys, .n = k_in, .m = n_out, .bits = 4, .group = 64, .sdtype = 2, .bdtype = 2,
        };
        var p_new = p_ref;
        p_new.y = y_new;
        const ref_tgs = ((@as(usize, n_out) + 15) / 16) * ((@as(usize, rows) + 63) / 64);
        const new_tgs = ((@as(usize, n_out) + 15) / 16) * ((@as(usize, rows) + 31) / 32);
        try gpu.dispatch(ctx, "mk_mlx2_qmm_bf16_g64", &.{ pk.buf, pk.buf, pk.buf, ab }, &p_ref, ref_tgs * 64, 64);
        try gpu.dispatch(ctx, "mk_q4_g64_prefill_32x16_bk64_fp32_al16", &.{ pk.buf, pk.buf, pk.buf, ab }, &p_new, new_tgs * 64, 64);
        try ctx.finish();
        for (0..rows) |r| for (0..n_out) |c| {
            const rv = af[y_ref + r * ys + c];
            try close(rv, af[y_new + r * ys + c], @max(@as(f32, 1.0e-4), @abs(rv) * 1.0e-4));
        };
    }

    // 2b. Multi-matrix prefill: 32x16_bk64_fp32_al16 (M=47) across ms={19,67}, K=128
    {
        const k_in: u32 = 128;
        const ms = [_]u32{ 19, 67 };
        var qs: [2]Quant = undefined;
        for (ms, 0..) |m_val, idx| qs[idx] = try quantize(ctx, a, &prng, m_val, k_in, 64);
        defer for (qs) |q| {
            a.free(q.dense);
            q.w.deinit();
            q.s.deinit();
            q.b.deinit();
        };
        var wo: [2]u64 = undefined;
        var so: [2]u64 = undefined;
        var bo: [2]u64 = undefined;
        const wbuf = try packMany16(ctx, &qs, &wo, &so, &bo);
        defer wbuf.deinit();

        const rows: u32 = 47;
        const xs: u32 = k_in + 4;
        var per_y: u32 = 0;
        var ys_arr: [2]u32 = undefined;
        var yoff_arr: [2]u32 = undefined;
        for (ms, 0..) |m_val, idx| {
            ys_arr[idx] = m_val + 4;
            yoff_arr[idx] = per_y;
            per_y += rows * ys_arr[idx];
        }
        const x_len = rows * xs + 16;
        const ab = try ctx.alloc(x_len + 2 * per_y);
        defer ab.deinit();
        const af = ab.floats();
        @memset(af, 0);
        for (0..rows) |r| for (0..k_in) |c| {
            af[r * xs + c] = rand.floatNorm(f32) * 0.25;
        };
        var mx_ref: gpu.ParamsX = .{ .p = .{ .rows = rows, .x = 0, .xs = xs, .n = k_in, .group = 64 }, .count = 2 };
        var mx_new = mx_ref;
        var ref_tgs: usize = 0;
        var new_tgs: usize = 0;
        const m_tiles64 = (@as(usize, rows) + 63) / 64;
        const m_tiles32 = (@as(usize, rows) + 31) / 32;
        for (0..2) |idx| {
            mx_ref.mat[idx] = .{ .w = wo[idx], .s = so[idx], .b = bo[idx], .m = ms[idx], .y = x_len + yoff_arr[idx], .ys = ys_arr[idx], .sdtype = 2, .bdtype = 2 };
            mx_new.mat[idx] = mx_ref.mat[idx];
            mx_new.mat[idx].y += per_y;
            ref_tgs += ((@as(usize, ms[idx]) + 15) / 16) * m_tiles64;
            new_tgs += ((@as(usize, ms[idx]) + 15) / 16) * m_tiles32;
        }
        try gpu.dispatch(ctx, "mk_mlx2_multi_bf16_g64", &.{ wbuf, ab }, &mx_ref, ref_tgs * 64, 64);
        try gpu.dispatch(ctx, "mk_q4_g64_prefill_multi_32x16_bk64_fp32_al16", &.{ wbuf, ab }, &mx_new, new_tgs * 64, 64);
        try ctx.finish();
        for (0..2) |idx| {
            for (0..rows) |r| for (0..ms[idx]) |c| {
                const rv = af[mx_ref.mat[idx].y + r * ys_arr[idx] + c];
                const gv = af[mx_new.mat[idx].y + r * ys_arr[idx] + c];
                try close(rv, gv, @max(@as(f32, 1.0e-4), @abs(rv) * 1.0e-4));
            };
        }
    }

    // 2c. GLU prefill: 16x16_bk64_fp32_al16 (M=47), N=70 non-multiple, K=128
    {
        const n_glu: u32 = 70;
        const k_in: u32 = 128;
        const qg = try quantize(ctx, a, &prng, n_glu, k_in, 64);
        const qu = try quantize(ctx, a, &prng, n_glu, k_in, 64);
        defer {
            a.free(qg.dense);
            a.free(qu.dense);
            qg.w.deinit();
            qg.s.deinit();
            qg.b.deinit();
            qu.w.deinit();
            qu.s.deinit();
            qu.b.deinit();
        }
        var wo: [2]u64 = undefined;
        var so: [2]u64 = undefined;
        var bo: [2]u64 = undefined;
        const wbuf = try packMany16(ctx, &.{ qg, qu }, &wo, &so, &bo);
        defer wbuf.deinit();

        const rows: u32 = 47;
        const xs: u32 = k_in + 4;
        const ys: u32 = n_glu + 5;
        const y_ref: u32 = rows * xs + 16;
        const y_new: u32 = y_ref + rows * ys + 16;
        const ab = try ctx.alloc(y_new + rows * ys);
        defer ab.deinit();
        const af = ab.floats();
        @memset(af, 0);
        for (0..rows) |r| for (0..k_in) |c| {
            af[r * xs + c] = rand.floatNorm(f32) * 0.2;
        };
        var gx_ref: gpu.ParamsX = .{
            .p = .{ .rows = rows, .x = 0, .xs = xs, .y = y_ref, .ys = ys, .n = k_in, .group = 64 },
            .count = 2, .act_a = 1, .act_b = 0, .kind = 1,
        };
        gx_ref.mat[0] = .{ .w = wo[0], .s = so[0], .b = bo[0], .m = n_glu, .sdtype = 2, .bdtype = 2 };
        gx_ref.mat[1] = .{ .w = wo[1], .s = so[1], .b = bo[1], .m = n_glu, .sdtype = 2, .bdtype = 2 };
        var gx_new = gx_ref;
        gx_new.p.y = y_new;
        const ref_tgs = ((@as(usize, n_glu) + 15) / 16) * ((@as(usize, rows) + 63) / 64);
        const new_tgs = ((@as(usize, n_glu) + 15) / 16) * ((@as(usize, rows) + 15) / 16);
        try gpu.dispatch(ctx, "mk_mlx2_glu_bf16_g64", &.{ wbuf, ab }, &gx_ref, ref_tgs * 64, 64);
        try gpu.dispatch(ctx, "mk_q4_g64_prefill_glu_16x16_bk64_fp32_al16", &.{ wbuf, ab }, &gx_new, new_tgs * 64, 64);
        try ctx.finish();
        for (0..rows) |r| for (0..n_glu) |c| {
            const rv = af[y_ref + r * ys + c];
            try close(rv, af[y_new + r * ys + c], @max(@as(f32, 1.0e-4), @abs(rv) * 1.0e-4));
        };
    }

    // 2d. BF16 prefill: 16x16_bk32_fp32_al16 (rows=47) and 64x16_bk32_fp32_al16 (rows=70), m=70, n=128 vs mk_bf16_prefill_mma_m16n32
    {
        const bm: u32 = 70;
        const bn: u32 = 128;
        const w_off: u64 = 64;
        const wbuf = try ctx.allocBytes(w_off + bm * bn * 2 + 256);
        defer wbuf.deinit();
        const wb = wbuf.structs(u8);
        @memset(wb, 0);
        for (std.mem.bytesAsSlice(u16, wb[w_off..][0 .. bm * bn * 2])) |*v| v.* = bf16(rand.floatNorm(f32) * 0.25);

        for ([_]u32{ 47, 70 }) |rows| {
            const xs: u32 = bn + 4;
            const ys: u32 = bm + 4;
            const y_ref: u32 = rows * xs + 16;
            const y_new: u32 = y_ref + rows * ys + 16;
            const ab = try ctx.alloc(y_new + rows * ys);
            defer ab.deinit();
            const af = ab.floats();
            @memset(af, 0);
            for (0..rows) |r| for (0..bn) |c| {
                af[r * xs + c] = rand.floatNorm(f32) * 0.2;
            };
            const p_ref: gpu.Params = .{ .w = w_off, .rows = rows, .x = 0, .xs = xs, .y = y_ref, .ys = ys, .n = bn, .m = bm };
            var p_new = p_ref;
            p_new.y = y_new;
            const ref_tgs = ((@as(usize, rows) + 15) / 16) * ((@as(usize, bm) + 31) / 32);
            try gpu.dispatch(ctx, "mk_bf16_prefill_mma_m16n32", &.{ wbuf, ab }, &p_ref, ref_tgs * 128, 128);
            if (rows <= 64) {
                const new_tgs = ((@as(usize, bm) + 15) / 16) * ((@as(usize, rows) + 15) / 16);
                try gpu.dispatch(ctx, "mk_bf16_prefill_16x16_bk32_fp32_al16", &.{ wbuf, ab }, &p_new, new_tgs * 32, 32);
            } else {
                const new_tgs = ((@as(usize, bm) + 15) / 16) * ((@as(usize, rows) + 63) / 64);
                try gpu.dispatch(ctx, "mk_bf16_prefill_64x16_bk32_fp32_al16", &.{ wbuf, ab }, &p_new, new_tgs * 64, 64);
            }
            try ctx.finish();
            for (0..rows) |r| for (0..bm) |c| {
                const rv = af[y_ref + r * ys + c];
                try close(rv, af[y_new + r * ys + c], @max(@as(f32, 1.0e-4), @abs(rv) * 1.0e-4));
            };
        }
    }

    // 2e. BM=64 sorted FP32 MoE prefill: group_prefill64 + gate_up_q4_prefill_sorted64_fp32 (inter=70 & 128) + down_q4_prefill_sorted64_fp32 (hidden=132)
    {
        const rows: u32 = 96;
        const k_in: u32 = 256;
        const inter_odd: u32 = 70;
        const inter_64: u32 = 128;
        const hidden: u32 = 132;
        const E: u32 = 4;
        const top_k: u32 = 2;
        const n_pairs: usize = @as(usize, rows) * top_k;
        const max_tiles32: usize = @min(n_pairs, n_pairs / 32 + E);
        const max_tiles64: usize = @min(n_pairs, n_pairs / 64 + E);

        const qg_odd = try quantize(ctx, a, &prng, @as(usize, E) * inter_odd, k_in, 64);
        const qu_odd = try quantize(ctx, a, &prng, @as(usize, E) * inter_odd, k_in, 64);
        const qg64 = try quantize(ctx, a, &prng, @as(usize, E) * inter_64, k_in, 64);
        const qu64 = try quantize(ctx, a, &prng, @as(usize, E) * inter_64, k_in, 64);
        const qd = try quantize(ctx, a, &prng, @as(usize, E) * hidden, inter_64, 64);
        defer for ([_]Quant{ qg_odd, qu_odd, qg64, qu64, qd }) |q| {
            a.free(q.dense);
            q.w.deinit();
            q.s.deinit();
            q.b.deinit();
        };
        const pg_odd = try Pack16.init(ctx, qg_odd);
        const pu_odd = try Pack16.init(ctx, qu_odd);
        const pg64 = try Pack16.init(ctx, qg64);
        const pu64 = try Pack16.init(ctx, qu64);
        const pd = try Pack16.init(ctx, qd);
        defer for ([_]Pack16{ pg_odd, pu_odd, pg64, pu64, pd }) |pk| pk.buf.deinit();

        const x_off: u32 = 0;
        const r_off: u32 = rows * k_in;
        const gu_odd_ref: u32 = r_off + rows * (2 * top_k);
        const gu_odd_s64: u32 = gu_odd_ref + rows * (top_k * inter_odd);
        const gu_ref_off: u32 = gu_odd_s64 + rows * (top_k * inter_odd);
        const gu_s64_off: u32 = gu_ref_off + rows * (top_k * inter_64);
        const dn_ref_off: u32 = gu_s64_off + rows * (top_k * inter_64);
        const dn_s64_off: u32 = dn_ref_off + rows * hidden;
        const ab = try ctx.alloc(dn_s64_off + rows * hidden);
        const gb32 = try ctx.alloc(1 + 3 * max_tiles32 + n_pairs + 16);
        const gb64 = try ctx.alloc(1 + 3 * max_tiles64 + n_pairs + 16);
        const tmp32 = try ctx.alloc(n_pairs * @max(k_in, hidden));
        const tmp64 = try ctx.alloc(n_pairs * @max(k_in, hidden));
        defer for ([_]metal.Buffer{ ab, gb32, gb64, tmp32, tmp64 }) |b| b.deinit();

        const af = ab.floats();
        const au = ab.structs(u32);
        @memset(af, 0);
        for (0..rows * k_in) |i| af[x_off + i] = rand.floatNorm(f32) * 0.25;
        for (0..rows) |r| {
            const e0: u32 = if (r < 50) 0 else @intCast((r * 3) % E);
            const e1: u32 = (e0 + 1 + @as(u32, @intCast(r % (E - 1)))) % E;
            au[r_off + r * 4 + 0] = e0;
            au[r_off + r * 4 + 1] = e1;
            af[r_off + r * 4 + 2] = 0.2 + 0.1 * rand.float(f32);
            af[r_off + r * 4 + 3] = 0.15 + 0.1 * rand.float(f32);
        }

        const grp32: gpu.Params = .{ .rows = rows, .x = r_off, .xs = 4, .heads = top_k, .dim = E, .pad_k = @intCast(max_tiles32) };
        const grp64: gpu.Params = .{ .rows = rows, .x = r_off, .xs = 4, .heads = top_k, .dim = E, .pad_k = @intCast(max_tiles64) };
        try gpu.dispatch(ctx, "mk_mlx_moe_group_prefill32", &.{ ab, gb32 }, &grp32, 256, 256);
        try gpu.dispatch(ctx, "mk_mlx_moe_group_prefill64", &.{ ab, gb64 }, &grp64, 256, 256);
        const gx32: gpu.Params = .{ .rows = rows, .x = x_off, .xs = k_in, .n = k_in, .heads = top_k, .pad_k = @intCast(max_tiles32) };
        const gx64: gpu.Params = .{ .rows = rows, .x = x_off, .xs = k_in, .n = k_in, .heads = top_k, .pad_k = @intCast(max_tiles64) };
        try gpu.dispatch(ctx, "mk_mlx_moe_gather_x", &.{ ab, gb32, tmp32 }, &gx32, n_pairs * (k_in / 4), @min(n_pairs * (k_in / 4), 256));
        try gpu.dispatch(ctx, "mk_mlx_moe_gather_x", &.{ ab, gb64, tmp64 }, &gx64, n_pairs * (k_in / 4), @min(n_pairs * (k_in / 4), 256));

        // Non-multiple inter=70 gate_up
        var gu_odd_p32: gpu.ParamsX = .{
            .p = .{ .rows = rows, .x = x_off, .xs = k_in, .y = gu_odd_ref, .ys = top_k * inter_odd, .z = r_off, .zs = 4, .n = k_in, .m = inter_odd, .heads = top_k, .dim = E, .bits = 4, .group = 64, .pad_k = @intCast(max_tiles32) },
        };
        gu_odd_p32.mat[0] = .{ .w = pg_odd.w, .s = pg_odd.s, .b = pg_odd.b, .m = inter_odd, .sdtype = 2, .bdtype = 2 };
        gu_odd_p32.mat[1] = .{ .w = pu_odd.w, .s = pu_odd.s, .b = pu_odd.b, .m = inter_odd, .sdtype = 2, .bdtype = 2 };
        var gu_odd_p64 = gu_odd_p32;
        gu_odd_p64.p.y = gu_odd_s64;
        gu_odd_p64.p.pad_k = @intCast(max_tiles64);
        try gpu.dispatch(ctx, "mk_mlx_moe_gate_up_q4_prefill_sorted_bn32", &.{ pg_odd.buf, pu_odd.buf, tmp32, gb32, ab }, &gu_odd_p32, max_tiles32 * ((inter_odd + 31) / 32) * 128, 128);
        try gpu.dispatch(ctx, "mk_mlx_moe_gate_up_q4_prefill_sorted64_fp32", &.{ pg_odd.buf, pu_odd.buf, tmp64, gb64, ab }, &gu_odd_p64, max_tiles64 * ((inter_odd + 15) / 16) * 128, 128);

        // End-to-end gate_up (inter=128) + down (hidden=132) + reduce_slots
        var gu_p32: gpu.ParamsX = .{
            .p = .{ .rows = rows, .x = x_off, .xs = k_in, .y = gu_ref_off, .ys = top_k * inter_64, .z = r_off, .zs = 4, .n = k_in, .m = inter_64, .heads = top_k, .dim = E, .bits = 4, .group = 64, .pad_k = @intCast(max_tiles32) },
        };
        gu_p32.mat[0] = .{ .w = pg64.w, .s = pg64.s, .b = pg64.b, .m = inter_64, .sdtype = 2, .bdtype = 2 };
        gu_p32.mat[1] = .{ .w = pu64.w, .s = pu64.s, .b = pu64.b, .m = inter_64, .sdtype = 2, .bdtype = 2 };
        var gu_p64 = gu_p32;
        gu_p64.p.y = gu_s64_off;
        gu_p64.p.pad_k = @intCast(max_tiles64);
        try gpu.dispatch(ctx, "mk_mlx_moe_gate_up_q4_prefill_sorted_bn32", &.{ pg64.buf, pu64.buf, tmp32, gb32, ab }, &gu_p32, max_tiles32 * ((inter_64 + 31) / 32) * 128, 128);
        try gpu.dispatch(ctx, "mk_mlx_moe_gate_up_q4_prefill_sorted64_fp32", &.{ pg64.buf, pu64.buf, tmp64, gb64, ab }, &gu_p64, max_tiles64 * ((inter_64 + 15) / 16) * 128, 128);

        const dn_p32: gpu.Params = .{
            .w = pd.w, .s = pd.s, .b = pd.b, .rows = rows, .x = gu_ref_off, .xs = top_k * inter_64,
            .y = dn_ref_off, .ys = hidden, .z = r_off, .zs = 4, .n = inter_64, .m = hidden,
            .heads = top_k, .dim = E, .bits = 4, .group = 64, .sdtype = 2, .bdtype = 2, .pad_k = @intCast(max_tiles32),
        };
        var dn_p64 = dn_p32;
        dn_p64.x = gu_s64_off;
        dn_p64.y = dn_s64_off;
        dn_p64.pad_k = @intCast(max_tiles64);
        const red_threads: usize = @as(usize, rows) * (hidden / 4);
        try gpu.dispatch(ctx, "mk_mlx_moe_down_q4_prefill_sorted_2s_bn16_db", &.{ pd.buf, pd.buf, pd.buf, ab, gb32, tmp32 }, &dn_p32, max_tiles32 * ((hidden + 15) / 16) * 64, 64);
        try gpu.dispatch(ctx, "mk_mlx_moe_reduce_slots", &.{ tmp32, ab }, &dn_p32, red_threads, @min(red_threads, 256));
        try gpu.dispatch(ctx, "mk_mlx_moe_down_q4_prefill_sorted64_fp32", &.{ pd.buf, pd.buf, pd.buf, ab, gb64, tmp64 }, &dn_p64, max_tiles64 * ((hidden + 15) / 16) * 64, 64);
        try gpu.dispatch(ctx, "mk_mlx_moe_reduce_slots", &.{ tmp64, ab }, &dn_p64, red_threads, @min(red_threads, 256));
        try ctx.finish();

        // Verify odd inter=70 sorted gate_up mapped back via pair indices
        const g32 = gb32.structs(u32);
        const g64 = gb64.structs(u32);
        var map32 = try a.alloc(u32, n_pairs);
        defer a.free(map32);
        for (0..n_pairs) |s| {
            const pair = g32[1 + 3 * max_tiles32 + s];
            const slot_id = @as(usize, pair >> 8) * top_k + (pair & 0xff);
            map32[slot_id] = @intCast(s);
        }
        for (0..n_pairs) |s64| {
            const pair = g64[1 + 3 * max_tiles64 + s64];
            const slot_id = @as(usize, pair >> 8) * top_k + (pair & 0xff);
            const s32 = map32[slot_id];
            for (0..inter_odd) |c| {
                const rv = af[gu_odd_ref + s32 * inter_odd + c];
                const gv = af[gu_odd_s64 + s64 * inter_odd + c];
                try close(rv, gv, @max(@as(f32, 1.0e-4), @abs(rv) * 1.0e-4));
            }
        }
        for (0..@as(usize, rows) * hidden) |i| {
            const rv = af[dn_ref_off + i];
            try close(rv, af[dn_s64_off + i], @max(@as(f32, 1.0e-4), @abs(rv) * 1.0e-4));
        }
    }

    // 3. Wave 18 dense Q4, GLU, and BF16 *_al16 decode kernels vs unaligned counterparts (bit-exact)
    // 3a. Dense Q4 single-matrix *_al16
    {
        const Spec = struct {
            ref: [:0]const u8,
            al16: [:0]const u8,
            m: u32,
            n: u32,
            rows: u32,
            grid: usize,
            tg: usize,
            flags: u32 = 0,
        };
        const specs = [_]Spec{
            .{ .ref = "mk_q4_g64_fp32_stream_sk16_bn1_r4", .al16 = "mk_q4_g64_fp32_stream_sk16_bn1_r4_al16", .m = 21, .n = 8192, .rows = 4, .grid = 21 * 256, .tg = 256 },
            .{ .ref = "mk_q4_g64_fp32_stream_sk4_bn2_r8", .al16 = "mk_q4_g64_fp32_stream_sk4_bn2_r8_al16", .m = 21, .n = 8192, .rows = 7, .grid = ((21 + 1) / 2) * 128, .tg = 128 },
            .{ .ref = "mk_q4_g64_fp32_stream_k512_r4", .al16 = "mk_q4_g64_fp32_stream_k512_r4_al16", .m = 520, .n = 512, .rows = 4, .grid = ((520 + 7) / 8) * 128, .tg = 128 },
            .{ .ref = "mk_q4_g64_fp32_mma_intg_sk4_bn8_u4_fast", .al16 = "mk_q4_g64_fp32_mma_intg_sk4_bn8_u4_fast_al16", .m = 520, .n = 512, .rows = 6, .grid = ((520 + 7) / 8) * 128, .tg = 128, .flags = gpu.flag_rows8_pad },
            .{ .ref = "mk_q4_g64_fp32_stream_r1_r2", .al16 = "mk_q4_g64_fp32_stream_r1_r2_al16", .m = 520, .n = 1024, .rows = 2, .grid = ((520 + 3) / 4) * 128, .tg = 128 },
            .{ .ref = "mk_q4_g64_fp32_stream_r1_r3", .al16 = "mk_q4_g64_fp32_stream_r1_r3_al16", .m = 520, .n = 1024, .rows = 3, .grid = ((520 + 3) / 4) * 128, .tg = 128 },
        };
        for (specs) |sp| {
            const q = try quantize(ctx, a, &prng, sp.m, sp.n, 64);
            defer {
                a.free(q.dense);
                q.w.deinit();
                q.s.deinit();
                q.b.deinit();
            }
            const pk = try Pack16.init(ctx, q);
            defer pk.buf.deinit();
            const xs: u32 = sp.n + 4;
            const ys: u32 = sp.m + 4;
            const y_ref: u32 = 8 * xs;
            const y_al16: u32 = y_ref + 8 * ys;
            const ab = try ctx.alloc(y_al16 + 8 * ys);
            defer ab.deinit();
            const af = ab.floats();
            @memset(af, 0);
            for (0..sp.rows) |r| for (0..sp.n) |c| {
                af[r * xs + c] = rand.floatNorm(f32) * 0.25;
            };
            const p_ref: gpu.Params = .{ .w = pk.w, .s = pk.s, .b = pk.b, .rows = sp.rows, .x = 0, .xs = xs, .y = y_ref, .ys = ys, .n = sp.n, .m = sp.m, .bits = 4, .group = 64, .sdtype = 2, .bdtype = 2, .flags = sp.flags };
            var p_al16 = p_ref;
            p_al16.y = y_al16;
            try gpu.dispatch(ctx, sp.ref, &.{ pk.buf, pk.buf, pk.buf, ab }, &p_ref, sp.grid, sp.tg);
            try gpu.dispatch(ctx, sp.al16, &.{ pk.buf, pk.buf, pk.buf, ab }, &p_al16, sp.grid, sp.tg);
            try ctx.finish();
            for (0..sp.rows) |r| for (0..sp.m) |c| {
                try testing.expectEqual(af[y_ref + r * ys + c], af[y_al16 + r * ys + c]);
            };
        }
    }

    // 3b. GLU stream *_al16
    {
        const gm: u32 = 64;
        const gn: u32 = 2048;
        const qg = try quantize(ctx, a, &prng, gm, gn, 64);
        const qu = try quantize(ctx, a, &prng, gm, gn, 64);
        defer {
            a.free(qg.dense);
            a.free(qu.dense);
            qg.w.deinit();
            qg.s.deinit();
            qg.b.deinit();
            qu.w.deinit();
            qu.s.deinit();
            qu.b.deinit();
        }
        var wo: [2]u64 = undefined;
        var so: [2]u64 = undefined;
        var bo: [2]u64 = undefined;
        const pbuf = try packMany16(ctx, &.{ qg, qu }, &wo, &so, &bo);
        defer pbuf.deinit();

        const xs: u32 = gn + 4;
        const ys: u32 = gm + 4;
        const ab = try ctx.alloc(8 * xs + 2 * 8 * ys);
        defer ab.deinit();
        const af = ab.floats();
        for ([_]struct { rows: u32, ref: [:0]const u8, al16: [:0]const u8 }{
            .{ .rows = 3, .ref = "mk_q4_g64_fp32_glu_stream_sk2_r4", .al16 = "mk_q4_g64_fp32_glu_stream_sk2_r4_al16" },
            .{ .rows = 7, .ref = "mk_q4_g64_fp32_glu_stream_sk2_r8", .al16 = "mk_q4_g64_fp32_glu_stream_sk2_r8_al16" },
        }) |tc| {
            @memset(af, 0);
            for (0..tc.rows) |r| for (0..gn) |c| {
                af[r * xs + c] = rand.floatNorm(f32) * 0.2;
            };
            var gx_ref: gpu.ParamsX = .{
                .p = .{ .rows = tc.rows, .x = 0, .xs = xs, .y = 8 * xs, .ys = ys, .n = gn, .group = 64 },
                .count = 2, .act_a = 1, .act_b = 0, .kind = 1,
            };
            gx_ref.mat[0] = .{ .w = wo[0], .s = so[0], .b = bo[0], .m = gm, .sdtype = 2, .bdtype = 2 };
            gx_ref.mat[1] = .{ .w = wo[1], .s = so[1], .b = bo[1], .m = gm, .sdtype = 2, .bdtype = 2 };
            var gx_al = gx_ref;
            gx_al.p.y = 8 * xs + 8 * ys;
            try gpu.dispatch(ctx, tc.ref, &.{ pbuf, ab }, &gx_ref, @as(usize, gm) * 64, 64);
            try gpu.dispatch(ctx, tc.al16, &.{ pbuf, ab }, &gx_al, @as(usize, gm) * 64, 64);
            try ctx.finish();
            for (0..tc.rows) |r| for (0..gm) |c| {
                try testing.expectEqual(af[8 * xs + r * ys + c], af[8 * xs + 8 * ys + r * ys + c]);
            };
        }
    }

    // 3c. BF16 stream *_al16
    {
        const bm: u32 = 65;
        const bn: u32 = 2048;
        const w_off: u64 = 64;
        const w_buf = try ctx.allocBytes(w_off + bm * bn * 2 + 256);
        defer w_buf.deinit();
        const wb = w_buf.structs(u8);
        @memset(wb, 0);
        const wu16 = std.mem.bytesAsSlice(u16, wb[w_off..][0 .. bm * bn * 2]);
        for (wu16) |*v| v.* = bf16(rand.floatNorm(f32) * 0.25);

        const xs: u32 = bn + 4;
        const ys: u32 = bm + 4;
        const ab = try ctx.alloc(8 * xs + 2 * 8 * ys);
        defer ab.deinit();
        const af = ab.floats();
        for ([_]struct { rows: u32, ref: [:0]const u8, al16: [:0]const u8, grid: usize, tg: usize }{
            .{ .rows = 4, .ref = "mk_bf16_fp32_stream_sk8_bn2_r4", .al16 = "mk_bf16_fp32_stream_sk8_bn2_r4_al16", .grid = ((bm + 1) / 2) * 256, .tg = 256 },
            .{ .rows = 7, .ref = "mk_bf16_fp32_stream_sk4_r1_r8", .al16 = "mk_bf16_fp32_stream_sk4_r1_r8_al16", .grid = bm * 128, .tg = 128 },
        }) |tc| {
            @memset(af, 0);
            for (0..tc.rows) |r| for (0..bn) |c| {
                af[r * xs + c] = rand.floatNorm(f32) * 0.2;
            };
            const p_ref: gpu.Params = .{ .w = w_off, .rows = tc.rows, .x = 0, .xs = xs, .y = 8 * xs, .ys = ys, .n = bn, .m = bm };
            var p_al = p_ref;
            p_al.y = 8 * xs + 8 * ys;
            try gpu.dispatch(ctx, tc.ref, &.{ w_buf, ab }, &p_ref, tc.grid, tc.tg);
            try gpu.dispatch(ctx, tc.al16, &.{ w_buf, ab }, &p_al, tc.grid, tc.tg);
            try ctx.finish();
            for (0..tc.rows) |r| for (0..bm) |c| {
                try testing.expectEqual(af[8 * xs + r * ys + c], af[8 * xs + 8 * ys + r * ys + c]);
            };
        }
    }

    // 4. Wave 18 MoE *_al16 decode kernels (b1..b4 & wb1..wb4) vs non-al16 counterparts (bit-exact)
    // 4a. Narrow rows=8 (b1..b4 gate_up & s2_bn2 down)
    {
        const E: u32 = 8;
        const top_k: u32 = 4;
        const n: u32 = 512;
        const inter: u32 = 64;
        const hidden: u32 = 128;
        const rows: u32 = 8;
        const routes_tbl = [8][4]u32{
            .{ 0, 1, 4, 5 }, .{ 0, 1, 4, 5 }, .{ 0, 1, 6, 7 }, .{ 0, 2, 4, 6 },
            .{ 0, 2, 5, 7 }, .{ 0, 3, 4, 5 }, .{ 0, 6, 4, 7 }, .{ 0, 7, 5, 6 },
        };
        const qg = try quantize(ctx, a, &prng, E * inter, n, 64);
        const qu = try quantize(ctx, a, &prng, E * inter, n, 64);
        const qd = try quantize(ctx, a, &prng, E * hidden, inter, 64);
        defer {
            a.free(qg.dense);
            a.free(qu.dense);
            a.free(qd.dense);
            qg.w.deinit();
            qg.s.deinit();
            qg.b.deinit();
            qu.w.deinit();
            qu.s.deinit();
            qu.b.deinit();
            qd.w.deinit();
            qd.s.deinit();
            qd.b.deinit();
        }
        const pg = try Pack16.init(ctx, qg);
        const pu = try Pack16.init(ctx, qu);
        const pd = try Pack16.init(ctx, qd);
        defer {
            pg.buf.deinit();
            pu.buf.deinit();
            pd.buf.deinit();
        }

        const xs: u32 = n + 4;
        const xs_dn: u32 = top_k * inter + 4;
        const rs: u32 = 2 * top_k;
        const ys_gu: u32 = top_k * inter;
        const x_off: u32 = 0;
        const x_dn_off: u32 = rows * xs;
        const r_off: u32 = x_dn_off + rows * xs_dn;
        const y_ref: u32 = r_off + rows * rs;
        const y_al: u32 = y_ref + rows * ys_gu;
        const ab = try ctx.alloc(y_al + rows * ys_gu);
        const gb = try ctx.alloc(4096);
        const tmp_ref = try ctx.alloc(rows * top_k * hidden);
        const tmp_al = try ctx.alloc(rows * top_k * hidden);
        defer {
            ab.deinit();
            gb.deinit();
            tmp_ref.deinit();
            tmp_al.deinit();
        }
        const af = ab.floats();
        const au = ab.structs(u32);
        @memset(af, 0);
        for (0..rows) |r| {
            for (0..n) |c| af[x_off + r * xs + c] = rand.floatNorm(f32) * 0.25;
            for (0..top_k * inter) |c| af[x_dn_off + r * xs_dn + c] = rand.floatNorm(f32) * 0.25;
            for (0..top_k) |s| {
                au[r_off + r * rs + s] = routes_tbl[r][s];
                af[r_off + r * rs + top_k + s] = 0.25;
            }
        }
        var gp: gpu.Params = .{ .rows = rows, .x = r_off, .xs = rs, .heads = top_k, .dim = E, .pad_r = inter, .taps = (hidden + 7) / 8 };
        try gpu.dispatch(ctx, "mk_mlx_moe_group_routes_tasks_b4", &.{ ab, gb }, &gp, 256, 256);

        var gux_ref: gpu.ParamsX = .{
            .p = .{ .rows = rows, .x = x_off, .xs = xs, .y = y_ref, .ys = ys_gu, .z = r_off, .zs = rs, .n = n, .m = inter, .heads = top_k, .dim = E, .bits = 4, .group = 64 },
            .count = 2,
        };
        gux_ref.mat[0] = .{ .w = pg.w, .s = pg.s, .b = pg.b, .m = inter, .sdtype = 2, .bdtype = 2 };
        gux_ref.mat[1] = .{ .w = pu.w, .s = pu.s, .b = pu.b, .m = inter, .sdtype = 2, .bdtype = 2 };
        var gux_al = gux_ref;
        gux_al.p.y = y_al;
        const gu_bufs = [_]metal.Buffer{ pg.buf, pg.buf, pg.buf, pu.buf, pu.buf, pu.buf, ab, gb };
        const gu_ref_k = [_][:0]const u8{ "mk_mlx_moe_gate_up_q4_sk2_64_b1_fp32", "mk_mlx_moe_gate_up_q4_sk2_64_b2_fp32", "mk_mlx_moe_gate_up_q4_sk2_64_b3_fp32", "mk_mlx_moe_gate_up_q4_sk2_64_b4_fp32" };
        const gu_al_k = [_][:0]const u8{ "mk_mlx_moe_gate_up_q4_sk2_64_b1_fp32_al16", "mk_mlx_moe_gate_up_q4_sk2_64_b2_fp32_al16", "mk_mlx_moe_gate_up_q4_sk2_64_b3_fp32_al16", "mk_mlx_moe_gate_up_q4_sk2_64_b4_fp32_al16" };
        for (0..4) |bi| {
            try gpu.dispatchIndirect(ctx, gu_ref_k[bi], &gu_bufs, &gux_ref, gb, bi * 12, 64);
            try gpu.dispatchIndirect(ctx, gu_al_k[bi], &gu_bufs, &gux_al, gb, bi * 12, 64);
        }

        const dp: gpu.Params = .{
            .w = pd.w, .s = pd.s, .b = pd.b, .rows = rows, .x = x_dn_off, .xs = xs_dn, .z = r_off, .zs = rs,
            .n = inter, .m = hidden, .heads = top_k, .dim = E, .bits = 4, .group = 64, .sdtype = 2, .bdtype = 2,
        };
        const dn_ref_bufs = [_]metal.Buffer{ pd.buf, pd.buf, pd.buf, ab, gb, tmp_ref };
        const dn_al_bufs = [_]metal.Buffer{ pd.buf, pd.buf, pd.buf, ab, gb, tmp_al };
        const dn_ref_k = [_][:0]const u8{ "mk_mlx_moe_down_q4_s2_bn2_b1_fp32", "mk_mlx_moe_down_q4_s2_bn2_b2_fp32", "mk_mlx_moe_down_q4_s2_bn2_b3_fp32", "mk_mlx_moe_down_q4_s2_bn2_b4_fp32" };
        const dn_al_k = [_][:0]const u8{ "mk_mlx_moe_down_q4_s2_bn2_b1_fp32_al16", "mk_mlx_moe_down_q4_s2_bn2_b2_fp32_al16", "mk_mlx_moe_down_q4_s2_bn2_b3_fp32_al16", "mk_mlx_moe_down_q4_s2_bn2_b4_fp32_al16" };
        for (0..4) |bi| {
            try gpu.dispatchIndirect(ctx, dn_ref_k[bi], &dn_ref_bufs, &dp, gb, 48 + bi * 12, 64);
            try gpu.dispatchIndirect(ctx, dn_al_k[bi], &dn_al_bufs, &dp, gb, 48 + bi * 12, 64);
        }
        try ctx.finish();
        for (0..4) |bi| try testing.expect(gb.structs(u32)[24 + bi] > 0);
        for (0..rows * ys_gu) |i| try testing.expectEqual(af[y_ref + i], af[y_al + i]);
        for (0..rows * top_k * hidden) |i| try testing.expectEqual(tmp_ref.floats()[i], tmp_al.floats()[i]);
    }

    // 4b. Wide rows=47 (wb1..wb4 gate_up & s1_bn4 down)
    {
        const E: u32 = 64;
        const top_k: u32 = 4;
        const n: u32 = 512;
        const inter: u32 = 64;
        const hidden: u32 = 64;
        const rows: u32 = 47;
        const qg = try quantize(ctx, a, &prng, E * inter, n, 64);
        const qu = try quantize(ctx, a, &prng, E * inter, n, 64);
        const qd = try quantize(ctx, a, &prng, E * hidden, inter, 64);
        defer {
            a.free(qg.dense);
            a.free(qu.dense);
            a.free(qd.dense);
            qg.w.deinit();
            qg.s.deinit();
            qg.b.deinit();
            qu.w.deinit();
            qu.s.deinit();
            qu.b.deinit();
            qd.w.deinit();
            qd.s.deinit();
            qd.b.deinit();
        }
        const pg = try Pack16.init(ctx, qg);
        const pu = try Pack16.init(ctx, qu);
        const pd = try Pack16.init(ctx, qd);
        defer {
            pg.buf.deinit();
            pu.buf.deinit();
            pd.buf.deinit();
        }

        const xs: u32 = n + 4;
        const xs_dn: u32 = top_k * inter + 4;
        const rs: u32 = 2 * top_k;
        const ys_gu: u32 = top_k * inter;
        const x_off: u32 = 0;
        const x_dn_off: u32 = rows * xs;
        const r_off: u32 = x_dn_off + rows * xs_dn;
        const y_ref: u32 = r_off + rows * rs;
        const y_al: u32 = y_ref + rows * ys_gu;
        const ab = try ctx.alloc(y_al + rows * ys_gu);
        const gb = try ctx.alloc(6400);
        const tmp_ref = try ctx.alloc(rows * top_k * hidden);
        const tmp_al = try ctx.alloc(rows * top_k * hidden);
        defer {
            ab.deinit();
            gb.deinit();
            tmp_ref.deinit();
            tmp_al.deinit();
        }
        const af = ab.floats();
        const au = ab.structs(u32);
        @memset(af, 0);
        for (0..rows) |r| {
            for (0..n) |c| af[x_off + r * xs + c] = rand.floatNorm(f32) * 0.2;
            for (0..top_k * inter) |c| af[x_dn_off + r * xs_dn + c] = rand.floatNorm(f32) * 0.2;
            au[r_off + r * rs + 0] = 0;
            au[r_off + r * rs + 1] = 1;
            au[r_off + r * rs + 2] = if (r < 2) 2 else if (r < 5) 3 else 4;
            au[r_off + r * rs + 3] = 5 + @as(u32, @intCast(r % 59));
            for (0..top_k) |s| {
                var cand = au[r_off + r * rs + s];
                var dup = true;
                while (dup) {
                    dup = false;
                    for (0..s) |pi| {
                        if (au[r_off + r * rs + pi] == cand) {
                            cand = (cand + 1) % E;
                            dup = true;
                            break;
                        }
                    }
                }
                au[r_off + r * rs + s] = cand;
                af[r_off + r * rs + top_k + s] = 0.25;
            }
        }
        var gp: gpu.Params = .{ .rows = rows, .x = r_off, .xs = rs, .heads = top_k, .dim = E, .pad_r = inter, .taps = (hidden + 7) / 8, .kind = (inter + 31) / 32 };
        try gpu.dispatch(ctx, "mk_mlx_moe_group_routes_tasks_b4_wide", &.{ ab, gb }, &gp, 256, 256);

        var gux_ref: gpu.ParamsX = .{
            .p = .{ .rows = rows, .x = x_off, .xs = xs, .y = y_ref, .ys = ys_gu, .z = r_off, .zs = rs, .n = n, .m = inter, .heads = top_k, .dim = E, .bits = 4, .group = 64 },
            .count = 2,
        };
        gux_ref.mat[0] = .{ .w = pg.w, .s = pg.s, .b = pg.b, .m = inter, .sdtype = 2, .bdtype = 2 };
        gux_ref.mat[1] = .{ .w = pu.w, .s = pu.s, .b = pu.b, .m = inter, .sdtype = 2, .bdtype = 2 };
        var gux_al = gux_ref;
        gux_al.p.y = y_al;
        const gu_bufs = [_]metal.Buffer{ pg.buf, pg.buf, pg.buf, pu.buf, pu.buf, pu.buf, ab, gb };
        const gu_ref_k = [_][:0]const u8{ "mk_mlx_moe_gate_up_q4_sk2_64_wb1_fp32", "mk_mlx_moe_gate_up_q4_sk2_64_wb2_fp32", "mk_mlx_moe_gate_up_q4_sk2_64_wb3_fp32", "mk_mlx_moe_gate_up_q4_sk2_64_wb4_fp32" };
        const gu_al_k = [_][:0]const u8{ "mk_mlx_moe_gate_up_q4_sk2_64_wb1_fp32_al16", "mk_mlx_moe_gate_up_q4_sk2_64_wb2_fp32_al16", "mk_mlx_moe_gate_up_q4_sk2_64_wb3_fp32_al16", "mk_mlx_moe_gate_up_q4_sk2_64_wb4_fp32_al16" };
        for (0..4) |bi| {
            try gpu.dispatchIndirect(ctx, gu_ref_k[bi], &gu_bufs, &gux_ref, gb, bi * 12, 64);
            try gpu.dispatchIndirect(ctx, gu_al_k[bi], &gu_bufs, &gux_al, gb, bi * 12, 64);
        }

        const dp: gpu.Params = .{
            .w = pd.w, .s = pd.s, .b = pd.b, .rows = rows, .x = x_dn_off, .xs = xs_dn, .z = r_off, .zs = rs,
            .n = inter, .m = hidden, .heads = top_k, .dim = E, .bits = 4, .group = 64, .sdtype = 2, .bdtype = 2,
        };
        const dn_ref_bufs = [_]metal.Buffer{ pd.buf, pd.buf, pd.buf, ab, gb, tmp_ref };
        const dn_al_bufs = [_]metal.Buffer{ pd.buf, pd.buf, pd.buf, ab, gb, tmp_al };
        const dn_ref_k = [_][:0]const u8{ "mk_mlx_moe_down_q4_s1_bn4_wb1_fp32", "mk_mlx_moe_down_q4_s1_bn4_wb2_fp32", "mk_mlx_moe_down_q4_s1_bn4_wb3_fp32", "mk_mlx_moe_down_q4_s1_bn4_wb4_fp32" };
        const dn_al_k = [_][:0]const u8{ "mk_mlx_moe_down_q4_s1_bn4_wb1_fp32_al16", "mk_mlx_moe_down_q4_s1_bn4_wb2_fp32_al16", "mk_mlx_moe_down_q4_s1_bn4_wb3_fp32_al16", "mk_mlx_moe_down_q4_s1_bn4_wb4_fp32_al16" };
        for (0..4) |bi| {
            try gpu.dispatchIndirect(ctx, dn_ref_k[bi], &dn_ref_bufs, &dp, gb, 48 + bi * 12, 32);
            try gpu.dispatchIndirect(ctx, dn_al_k[bi], &dn_al_bufs, &dp, gb, 48 + bi * 12, 32);
        }
        try ctx.finish();
        for (0..4) |bi| try testing.expect(gb.structs(u32)[24 + bi] > 0);
        for (0..rows * ys_gu) |i| try testing.expectEqual(af[y_ref + i], af[y_al + i]);
        for (0..rows * top_k * hidden) |i| try testing.expectEqual(tmp_ref.floats()[i], tmp_al.floats()[i]);
    }

    // 4. Wave 21 FP16-input FP32-acc long-prefill MMA kernels (64x32 2S & 4S single, multi, 64x16 GLU, sorted64 gate-up & down)
    // 4a. Single matrix: 64x32_bk64_f16f32_al16 (2S) & 64x32_bk64_4s_f16f32_al16 (4S) (rows=133, N=132, K=128) vs mk_mlx2_qmm_bf16_g64
    {
        const n_out: u32 = 132;
        const k_in: u32 = 128;
        const q = try quantize(ctx, a, &prng, n_out, k_in, 64);
        defer {
            a.free(q.dense);
            q.w.deinit();
            q.s.deinit();
            q.b.deinit();
        }
        const pk = try Pack16.init(ctx, q);
        defer pk.buf.deinit();

        const rows: u32 = 133;
        const xs: u32 = k_in + 4;
        const ys: u32 = n_out + 5;
        const y_ref: u32 = rows * xs + 16;
        const y_2s: u32 = y_ref + rows * ys + 16;
        const y_4s: u32 = y_2s + rows * ys + 16;
        const ab = try ctx.alloc(y_4s + rows * ys);
        defer ab.deinit();
        const af = ab.floats();
        @memset(af, 0);
        for (0..rows) |r| for (0..k_in) |c| {
            af[r * xs + c] = rand.floatNorm(f32) * 0.2;
        };
        const p_ref: gpu.Params = .{
            .w = pk.w, .s = pk.s, .b = pk.b, .rows = rows, .x = 0, .xs = xs,
            .y = y_ref, .ys = ys, .n = k_in, .m = n_out, .bits = 4, .group = 64, .sdtype = 2, .bdtype = 2,
        };
        var p_2s = p_ref;
        p_2s.y = y_2s;
        var p_4s = p_ref;
        p_4s.y = y_4s;
        const ref_tgs = ((@as(usize, n_out) + 15) / 16) * ((@as(usize, rows) + 63) / 64);
        const new_tgs = ((@as(usize, n_out) + 31) / 32) * ((@as(usize, rows) + 63) / 64);
        try gpu.dispatch(ctx, "mk_mlx2_qmm_bf16_g64", &.{ pk.buf, pk.buf, pk.buf, ab }, &p_ref, ref_tgs * 64, 64);
        try gpu.dispatch(ctx, "mk_q4_g64_prefill_64x32_bk64_f16f32_al16", &.{ pk.buf, pk.buf, pk.buf, ab }, &p_2s, new_tgs * 64, 64);
        try gpu.dispatch(ctx, "mk_q4_g64_prefill_64x32_bk64_4s_f16f32_al16", &.{ pk.buf, pk.buf, pk.buf, ab }, &p_4s, new_tgs * 128, 128);
        try ctx.finish();
        for (0..rows) |r| for (0..n_out) |c| {
            const rv = af[y_ref + r * ys + c];
            const g2 = af[y_2s + r * ys + c];
            const g4 = af[y_4s + r * ys + c];
            try testing.expect(std.math.isFinite(g2));
            try testing.expect(std.math.isFinite(g4));
            try close(rv, g2, @max(@as(f32, 5.0e-3), @abs(rv) * 5.0e-3));
            try close(rv, g4, @max(@as(f32, 5.0e-3), @abs(rv) * 5.0e-3));
        };
    }

    // 4b. Multi-matrix prefill: 64x32_bk64_f16f32_al16 (rows=133, ms={19, 67}, K=128) vs mk_mlx2_multi_bf16_g64
    {
        const k_in: u32 = 128;
        const ms = [_]u32{ 19, 67 };
        var qs: [2]Quant = undefined;
        for (ms, 0..) |m_val, idx| qs[idx] = try quantize(ctx, a, &prng, m_val, k_in, 64);
        defer for (qs) |q| {
            a.free(q.dense);
            q.w.deinit();
            q.s.deinit();
            q.b.deinit();
        };
        var wo: [2]u64 = undefined;
        var so: [2]u64 = undefined;
        var bo: [2]u64 = undefined;
        const wbuf = try packMany16(ctx, &qs, &wo, &so, &bo);
        defer wbuf.deinit();

        const rows: u32 = 133;
        const xs: u32 = k_in + 4;
        var per_y: u32 = 0;
        var ys_arr: [2]u32 = undefined;
        var yoff_arr: [2]u32 = undefined;
        for (ms, 0..) |m_val, idx| {
            ys_arr[idx] = m_val + 4;
            yoff_arr[idx] = per_y;
            per_y += rows * ys_arr[idx];
        }
        const x_len = rows * xs + 16;
        const ab = try ctx.alloc(x_len + 2 * per_y);
        defer ab.deinit();
        const af = ab.floats();
        @memset(af, 0);
        for (0..rows) |r| for (0..k_in) |c| {
            af[r * xs + c] = rand.floatNorm(f32) * 0.2;
        };
        var mx_ref: gpu.ParamsX = .{ .p = .{ .rows = rows, .x = 0, .xs = xs, .n = k_in, .group = 64 }, .count = 2 };
        var mx_new = mx_ref;
        var ref_tgs: usize = 0;
        var new_tgs: usize = 0;
        const m_tiles64 = (@as(usize, rows) + 63) / 64;
        for (0..2) |idx| {
            mx_ref.mat[idx] = .{ .w = wo[idx], .s = so[idx], .b = bo[idx], .m = ms[idx], .y = x_len + yoff_arr[idx], .ys = ys_arr[idx], .sdtype = 2, .bdtype = 2 };
            mx_new.mat[idx] = mx_ref.mat[idx];
            mx_new.mat[idx].y += per_y;
            ref_tgs += ((@as(usize, ms[idx]) + 15) / 16) * m_tiles64;
            new_tgs += ((@as(usize, ms[idx]) + 31) / 32) * m_tiles64;
        }
        try gpu.dispatch(ctx, "mk_mlx2_multi_bf16_g64", &.{ wbuf, ab }, &mx_ref, ref_tgs * 64, 64);
        try gpu.dispatch(ctx, "mk_q4_g64_prefill_multi_64x32_bk64_f16f32_al16", &.{ wbuf, ab }, &mx_new, new_tgs * 64, 64);
        try ctx.finish();
        for (0..2) |idx| {
            for (0..rows) |r| for (0..ms[idx]) |c| {
                const rv = af[mx_ref.mat[idx].y + r * ys_arr[idx] + c];
                const gv = af[mx_new.mat[idx].y + r * ys_arr[idx] + c];
                try testing.expect(std.math.isFinite(gv));
                try close(rv, gv, @max(@as(f32, 5.0e-3), @abs(rv) * 5.0e-3));
            };
        }
    }

    // 4c. GLU prefill: 64x16_bk64_f16f32_al16 (rows=133, N=70, K=128) vs mk_mlx2_glu_bf16_g64
    {
        const n_glu: u32 = 70;
        const k_in: u32 = 128;
        const qg = try quantize(ctx, a, &prng, n_glu, k_in, 64);
        const qu = try quantize(ctx, a, &prng, n_glu, k_in, 64);
        defer {
            a.free(qg.dense);
            a.free(qu.dense);
            qg.w.deinit();
            qg.s.deinit();
            qg.b.deinit();
            qu.w.deinit();
            qu.s.deinit();
            qu.b.deinit();
        }
        var wo: [2]u64 = undefined;
        var so: [2]u64 = undefined;
        var bo: [2]u64 = undefined;
        const wbuf = try packMany16(ctx, &.{ qg, qu }, &wo, &so, &bo);
        defer wbuf.deinit();

        const rows: u32 = 133;
        const xs: u32 = k_in + 4;
        const ys: u32 = n_glu + 5;
        const y_ref: u32 = rows * xs + 16;
        const y_new: u32 = y_ref + rows * ys + 16;
        const ab = try ctx.alloc(y_new + rows * ys);
        defer ab.deinit();
        const af = ab.floats();
        @memset(af, 0);
        for (0..rows) |r| for (0..k_in) |c| {
            af[r * xs + c] = rand.floatNorm(f32) * 0.2;
        };
        var gx_ref: gpu.ParamsX = .{
            .p = .{ .rows = rows, .x = 0, .xs = xs, .y = y_ref, .ys = ys, .n = k_in, .group = 64 },
            .count = 2, .act_a = 1, .act_b = 0, .kind = 1,
        };
        gx_ref.mat[0] = .{ .w = wo[0], .s = so[0], .b = bo[0], .m = n_glu, .sdtype = 2, .bdtype = 2 };
        gx_ref.mat[1] = .{ .w = wo[1], .s = so[1], .b = bo[1], .m = n_glu, .sdtype = 2, .bdtype = 2 };
        var gx_new = gx_ref;
        gx_new.p.y = y_new;
        const tgs = ((@as(usize, n_glu) + 15) / 16) * ((@as(usize, rows) + 63) / 64);
        try gpu.dispatch(ctx, "mk_mlx2_glu_bf16_g64", &.{ wbuf, ab }, &gx_ref, tgs * 64, 64);
        try gpu.dispatch(ctx, "mk_q4_g64_prefill_glu_64x16_bk64_f16f32_al16", &.{ wbuf, ab }, &gx_new, tgs * 128, 128);
        try ctx.finish();
        for (0..rows) |r| for (0..n_glu) |c| {
            const rv = af[y_ref + r * ys + c];
            const gv = af[y_new + r * ys + c];
            try testing.expect(std.math.isFinite(gv));
            try close(rv, gv, @max(@as(f32, 5.0e-3), @abs(rv) * 5.0e-3));
        };
    }

    // 4d. BM=64 sorted FP16 MoE prefill: gate_up_q4_prefill_sorted64_f16f32 (inter=70 & 128) + down_q4_prefill_sorted64_f16 (hidden=132) vs FP32 sorted64
    {
        const rows: u32 = 135;
        const k_in: u32 = 256;
        const inter_odd: u32 = 70;
        const inter_64: u32 = 128;
        const hidden: u32 = 132;
        const E: u32 = 4;
        const top_k: u32 = 2;
        const n_pairs: usize = @as(usize, rows) * top_k;
        const max_tiles64: usize = @min(n_pairs, n_pairs / 64 + E);

        const qg_odd = try quantize(ctx, a, &prng, @as(usize, E) * inter_odd, k_in, 64);
        const qu_odd = try quantize(ctx, a, &prng, @as(usize, E) * inter_odd, k_in, 64);
        const qg64 = try quantize(ctx, a, &prng, @as(usize, E) * inter_64, k_in, 64);
        const qu64 = try quantize(ctx, a, &prng, @as(usize, E) * inter_64, k_in, 64);
        const qd = try quantize(ctx, a, &prng, @as(usize, E) * hidden, inter_64, 64);
        defer for ([_]Quant{ qg_odd, qu_odd, qg64, qu64, qd }) |q| {
            a.free(q.dense);
            q.w.deinit();
            q.s.deinit();
            q.b.deinit();
        };
        const pg_odd = try Pack16.init(ctx, qg_odd);
        const pu_odd = try Pack16.init(ctx, qu_odd);
        const pg64 = try Pack16.init(ctx, qg64);
        const pu64 = try Pack16.init(ctx, qu64);
        const pd = try Pack16.init(ctx, qd);
        defer for ([_]Pack16{ pg_odd, pu_odd, pg64, pu64, pd }) |pk| pk.buf.deinit();

        const x_off: u32 = 0;
        const r_off: u32 = rows * k_in;
        const gu_odd_ref: u32 = r_off + rows * (2 * top_k);
        const gu_odd_new: u32 = gu_odd_ref + rows * (top_k * inter_odd);
        const gu_ref_off: u32 = gu_odd_new + rows * (top_k * inter_odd);
        const gu_new_off: u32 = gu_ref_off + rows * (top_k * inter_64);
        const dn_ref_off: u32 = gu_new_off + rows * (top_k * inter_64);
        const dn_new_off: u32 = dn_ref_off + rows * hidden;
        const ab = try ctx.alloc(dn_new_off + rows * hidden);
        const gb64 = try ctx.alloc(1 + 3 * max_tiles64 + n_pairs + 16);
        const x_sorted = try ctx.alloc(n_pairs * @max(k_in, hidden));
        const tmp_ref = try ctx.alloc(n_pairs * hidden);
        const tmp_new = try ctx.alloc(n_pairs * hidden);
        defer for ([_]metal.Buffer{ ab, gb64, x_sorted, tmp_ref, tmp_new }) |b| b.deinit();

        const af = ab.floats();
        const au = ab.structs(u32);
        @memset(af, 0);
        for (0..rows * k_in) |i| af[x_off + i] = rand.floatNorm(f32) * 0.2;
        for (0..rows) |r| {
            const e0: u32 = if (r < 70) 0 else @intCast((r * 3) % E);
            const e1: u32 = (e0 + 1 + @as(u32, @intCast(r % (E - 1)))) % E;
            au[r_off + r * 4 + 0] = e0;
            au[r_off + r * 4 + 1] = e1;
            af[r_off + r * 4 + 2] = 0.2 + 0.1 * rand.float(f32);
            af[r_off + r * 4 + 3] = 0.15 + 0.1 * rand.float(f32);
        }

        const grp64: gpu.Params = .{ .rows = rows, .x = r_off, .xs = 4, .heads = top_k, .dim = E, .pad_k = @intCast(max_tiles64) };
        try gpu.dispatch(ctx, "mk_mlx_moe_group_prefill64", &.{ ab, gb64 }, &grp64, 256, 256);
        const gx64: gpu.Params = .{ .rows = rows, .x = x_off, .xs = k_in, .n = k_in, .heads = top_k, .pad_k = @intCast(max_tiles64) };
        try gpu.dispatch(ctx, "mk_mlx_moe_gather_x", &.{ ab, gb64, x_sorted }, &gx64, n_pairs * (k_in / 4), @min(n_pairs * (k_in / 4), 256));

        var gu_odd_ref_p: gpu.ParamsX = .{
            .p = .{ .rows = rows, .x = x_off, .xs = k_in, .y = gu_odd_ref, .ys = top_k * inter_odd, .z = r_off, .zs = 4, .n = k_in, .m = inter_odd, .heads = top_k, .dim = E, .bits = 4, .group = 64, .pad_k = @intCast(max_tiles64) },
        };
        gu_odd_ref_p.mat[0] = .{ .w = pg_odd.w, .s = pg_odd.s, .b = pg_odd.b, .m = inter_odd, .sdtype = 2, .bdtype = 2 };
        gu_odd_ref_p.mat[1] = .{ .w = pu_odd.w, .s = pu_odd.s, .b = pu_odd.b, .m = inter_odd, .sdtype = 2, .bdtype = 2 };
        var gu_odd_new_p = gu_odd_ref_p;
        gu_odd_new_p.p.y = gu_odd_new;
        try gpu.dispatch(ctx, "mk_mlx_moe_gate_up_q4_prefill_sorted64_fp32", &.{ pg_odd.buf, pu_odd.buf, x_sorted, gb64, ab }, &gu_odd_ref_p, max_tiles64 * ((inter_odd + 15) / 16) * 128, 128);
        try gpu.dispatch(ctx, "mk_mlx_moe_gate_up_q4_prefill_sorted64_f16f32", &.{ pg_odd.buf, pu_odd.buf, x_sorted, gb64, ab }, &gu_odd_new_p, max_tiles64 * ((inter_odd + 15) / 16) * 128, 128);

        var gu_ref_p: gpu.ParamsX = .{
            .p = .{ .rows = rows, .x = x_off, .xs = k_in, .y = gu_ref_off, .ys = top_k * inter_64, .z = r_off, .zs = 4, .n = k_in, .m = inter_64, .heads = top_k, .dim = E, .bits = 4, .group = 64, .pad_k = @intCast(max_tiles64) },
        };
        gu_ref_p.mat[0] = .{ .w = pg64.w, .s = pg64.s, .b = pg64.b, .m = inter_64, .sdtype = 2, .bdtype = 2 };
        gu_ref_p.mat[1] = .{ .w = pu64.w, .s = pu64.s, .b = pu64.b, .m = inter_64, .sdtype = 2, .bdtype = 2 };
        var gu_new_p = gu_ref_p;
        gu_new_p.p.y = gu_new_off;
        try gpu.dispatch(ctx, "mk_mlx_moe_gate_up_q4_prefill_sorted64_fp32", &.{ pg64.buf, pu64.buf, x_sorted, gb64, ab }, &gu_ref_p, max_tiles64 * ((inter_64 + 15) / 16) * 128, 128);
        try gpu.dispatch(ctx, "mk_mlx_moe_gate_up_q4_prefill_sorted64_f16f32", &.{ pg64.buf, pu64.buf, x_sorted, gb64, ab }, &gu_new_p, max_tiles64 * ((inter_64 + 15) / 16) * 128, 128);

        const dn_ref_p: gpu.Params = .{
            .w = pd.w, .s = pd.s, .b = pd.b, .rows = rows, .x = gu_ref_off, .xs = top_k * inter_64,
            .y = dn_ref_off, .ys = hidden, .z = r_off, .zs = 4, .n = inter_64, .m = hidden,
            .heads = top_k, .dim = E, .bits = 4, .group = 64, .sdtype = 2, .bdtype = 2, .pad_k = @intCast(max_tiles64),
        };
        var dn_new_p = dn_ref_p;
        dn_new_p.x = gu_new_off;
        dn_new_p.y = dn_new_off;
        const red_threads: usize = @as(usize, rows) * (hidden / 4);
        try gpu.dispatch(ctx, "mk_mlx_moe_down_q4_prefill_sorted64_fp32", &.{ pd.buf, pd.buf, pd.buf, ab, gb64, tmp_ref }, &dn_ref_p, max_tiles64 * ((hidden + 15) / 16) * 64, 64);
        try gpu.dispatch(ctx, "mk_mlx_moe_reduce_slots", &.{ tmp_ref, ab }, &dn_ref_p, red_threads, @min(red_threads, 256));
        try gpu.dispatch(ctx, "mk_mlx_moe_down_q4_prefill_sorted64_f16f32", &.{ pd.buf, pd.buf, pd.buf, ab, gb64, tmp_new }, &dn_new_p, max_tiles64 * ((hidden + 31) / 32) * 64, 64);
        try gpu.dispatch(ctx, "mk_mlx_moe_reduce_slots", &.{ tmp_new, ab }, &dn_new_p, red_threads, @min(red_threads, 256));
        try ctx.finish();

        for (0..n_pairs * inter_odd) |i| {
            const rv = af[gu_odd_ref + i];
            const gv = af[gu_odd_new + i];
            try testing.expect(std.math.isFinite(gv));
            try close(rv, gv, @max(@as(f32, 5.0e-3), @abs(rv) * 5.0e-3));
        }
        for (0..@as(usize, rows) * hidden) |i| {
            const rv = af[dn_ref_off + i];
            const gv = af[dn_new_off + i];
            try testing.expect(std.math.isFinite(gv));
            try close(rv, gv, @max(@as(f32, 5.0e-3), @abs(rv) * 5.0e-3));
        }
    }
}

