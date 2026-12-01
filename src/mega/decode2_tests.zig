//! decode climb 2: headless tests of the decode2.metal kernels against the
//! kernels they replace, bit for bit, on random and adversarial inputs.
const std = @import("std");
const gpu = @import("gpu.zig");
const metal = @import("weights").metal;
const testing = std.testing;

fn bitsEqual(expected: []const f32, actual: []const f32) !void {
    try testing.expectEqualSlices(u32, std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(expected)), std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(actual)));
}

/// Signed zeros, subnormals, infinities, NaN, extremes and ordinary values.
fn adversarial(r: std.Random, i: usize) f32 {
    const specials = [_]f32{ 0.0, -0.0, std.math.floatTrueMin(f32), -std.math.floatTrueMin(f32), 1e-40, -3e-39, std.math.inf(f32), -std.math.inf(f32), std.math.nan(f32), std.math.floatMax(f32), -std.math.floatMax(f32), 1.0, -1.0 };
    if (i % 3 == 0) return specials[r.uintLessThan(usize, specials.len)];
    return (r.float(f32) - 0.5) * std.math.pow(f32, 2, @floatFromInt(r.intRangeAtMost(i32, -20, 20)));
}

test "decode climb 2: gated embedding equals mk_embed bit for bit; a stale generation gives NaN and the flag" {
    const ctx = try gpu.open();
    defer ctx.deinit();
    var prng = std.Random.DefaultPrng.init(2020);
    const r = prng.random();
    const vocab = 300;
    const n = 192;
    // One table buffer, 2 bytes off a word boundary like the checkpoint: dense
    // f32 / f16 / bf16 rows, or 4- and 8-bit codes with bf16 or f32 scales and biases.
    const bytes_len = 2 + vocab * n * 4 + 2 * vocab * n * 4 + 64;
    const tbuf = try ctx.alloc(bytes_len / 4 + 1);
    defer tbuf.deinit();
    const tb = std.mem.sliceAsBytes(tbuf.floats());
    const arena = try ctx.alloc(4 * n);
    defer arena.deinit();
    const gate = try ctx.alloc(16);
    defer gate.deinit();
    const Case = struct { bits: u32, dtype: u32, sdtype: u32, group: u32, round: bool, off: u64 };
    const cases = [_]Case{
        .{ .bits = 0, .dtype = 0, .sdtype = 0, .group = 0, .round = false, .off = 4 },
        .{ .bits = 0, .dtype = 1, .sdtype = 0, .group = 0, .round = false, .off = 2 },
        .{ .bits = 0, .dtype = 2, .sdtype = 0, .group = 0, .round = true, .off = 2 },
        .{ .bits = 4, .dtype = 0, .sdtype = 2, .group = 64, .round = false, .off = 2 },
        .{ .bits = 4, .dtype = 0, .sdtype = 2, .group = 32, .round = true, .off = 2 },
        .{ .bits = 4, .dtype = 0, .sdtype = 0, .group = 64, .round = false, .off = 4 },
        .{ .bits = 8, .dtype = 0, .sdtype = 2, .group = 32, .round = false, .off = 2 },
    };
    for (cases, 0..) |c, ci| {
        // Random bytes everywhere: codes, and dense values or scale/bias words that
        // include every class of special value.
        r.bytes(tb);
        const elem: u64 = if (c.bits != 0) 0 else if (c.dtype == 0) 4 else 2;
        const code_bytes: u64 = if (c.bits != 0) vocab * n * c.bits / 8 else vocab * n * elem;
        const sb_off = (c.off + code_bytes + 3) / 4 * 4 + 2 * @as(u64, @intFromBool(c.sdtype != 0));
        const groups: u64 = if (c.group != 0) vocab * n / c.group else 0;
        const ssz: u64 = if (c.sdtype == 0) 4 else 2;
        const bb_off = sb_off + groups * ssz + 4;
        const fill = struct {
            fn f(bytes: []u8, off: u64, count: u64, dt: u32, rr: std.Random) void {
                for (0..count) |i| {
                    const v = adversarial(rr, i);
                    const at = off + i * (if (dt == 0) @as(u64, 4) else 2);
                    switch (dt) {
                        0 => std.mem.writeInt(u32, bytes[at..][0..4], @bitCast(v), .little),
                        1 => std.mem.writeInt(u16, bytes[at..][0..2], @bitCast(@as(f16, @floatCast(v))), .little),
                        else => std.mem.writeInt(u16, bytes[at..][0..2], @intCast(@as(u32, @bitCast(v)) >> 16), .little),
                    }
                }
            }
        }.f;
        if (c.bits == 0) fill(tb, c.off, vocab * n, c.dtype, r) else {
            fill(tb, sb_off, groups, c.sdtype, r);
            fill(tb, bb_off, groups, c.sdtype, r);
        }
        for (0..12) |k| {
            const token: u32 = switch (k) {
                0 => 0,
                1 => vocab - 1,
                else => r.uintLessThan(u32, vocab),
            };
            const gen: u32 = @intCast((ci * 37 + k * 11) & 0xfff);
            arena.structs(u32)[0] = token;
            var p: gpu.Params = .{ .rows = 1, .x = 0, .xs = 1, .y = 4, .ys = n, .n = n, .w = c.off, .dtype = c.dtype, .bits = c.bits, .group = c.group, .s = sb_off, .b = bb_off, .sdtype = c.sdtype, .bdtype = c.sdtype };
            if (c.round) p.flags |= gpu.flag_round_bf16;
            try gpu.dispatch(ctx, "mk_embed", &.{ tbuf, tbuf, tbuf, arena }, &p, n, 64);
            try ctx.finish();
            const expected = try testing.allocator.dupe(f32, arena.floats()[4..][0..n]);
            defer testing.allocator.free(expected);
            @memset(arena.floats()[4..][0..n], 12345);
            @memset(gate.structs(u32), 0);
            gate.structs(u32)[0] = gen << 20 | token;
            p.every = gen;
            try gpu.dispatch(ctx, "mk_d2_embed_gated", &.{ tbuf, tbuf, tbuf, arena, gate }, &p, n, 64);
            try ctx.finish();
            try bitsEqual(expected, arena.floats()[4..][0..n]);
            try testing.expectEqual(@as(u32, 0), gate.structs(u32)[1]);
            // Stale generation: NaN everywhere, flag set.
            p.every = (gen + 1) & 0xfff;
            try gpu.dispatch(ctx, "mk_d2_embed_gated", &.{ tbuf, tbuf, tbuf, arena, gate }, &p, n, 64);
            try ctx.finish();
            for (arena.floats()[4..][0..n]) |v| try testing.expect(std.math.isNan(v));
            try testing.expectEqual(@as(u32, 1), gate.structs(u32)[1]);
        }
    }
}

test "decode climb 2: the gate passes on its generation and gives up after its bound otherwise" {
    const ctx = try gpu.open();
    defer ctx.deinit();
    const gate = try ctx.alloc(16);
    defer gate.deinit();
    const arena = try ctx.alloc(4);
    defer arena.deinit();
    arena.structs(u32)[0] = 0;
    for ([_][:0]const u8{"mk_d2_gate_packed"}) |kernel| {
        @memset(gate.structs(u32), 0);
        gate.structs(u32)[0] = 5 << 20 | 1234;
        var p: gpu.Params = .{ .every = 5, .n = 1000 };
        try gpu.dispatch(ctx, kernel, &.{ gate, arena }, &p, 32, 32);
        try ctx.finish();
        try testing.expectEqual(@as(u32, 0), gate.structs(u32)[2]);
        try testing.expectEqual(@as(u32, 5 << 20 | 1234), gate.structs(u32)[0]);
        p.every = 6;
        try gpu.dispatch(ctx, kernel, &.{ gate, arena }, &p, 32, 32);
        try ctx.finish();
        try testing.expectEqual(@as(u32, 1000), gate.structs(u32)[2]);
        try testing.expectEqual(@as(u32, 5 << 20 | 1234), gate.structs(u32)[0]);
    }
}

test "decode climb 2: register-resident sandwich norm equals mk_norm_add_norm bit for bit, adversarial inputs" {
    const ctx = try gpu.open();
    defer ctx.deinit();
    var prng = std.Random.DefaultPrng.init(4242);
    const r = prng.random();
    // (n, weight dtype, kind): LFM3's 2048, ragged widths, the 4096 limit, both operand orders.
    const cases = [_]struct { n: u32, dt: u32, kind: u32 }{
        .{ .n = 2048, .dt = 2, .kind = 0 }, .{ .n = 2048, .dt = 2, .kind = 1 }, .{ .n = 2040, .dt = 0, .kind = 0 },
        .{ .n = 100, .dt = 1, .kind = 1 },  .{ .n = 4096, .dt = 2, .kind = 0 }, .{ .n = 33, .dt = 0, .kind = 1 },
        .{ .n = 4, .dt = 2, .kind = 0 },
    };
    const rows = 3;
    for (cases, 0..) |c, ci| {
        const n = c.n;
        const wbuf = try ctx.alloc(2 * n + 4);
        defer wbuf.deinit();
        const wb = std.mem.sliceAsBytes(wbuf.floats());
        const esz: usize = if (c.dt == 0) 4 else 2;
        const w0off: usize = 2 * @as(usize, @intFromBool(c.dt != 0)); // 2 mod 4 for 16-bit weights
        const w1off = w0off + n * esz;
        for (0..2 * n) |i| {
            // Mostly ordinary weights, some specials (but finite-most rows stay informative).
            const v: f32 = if (i % 97 == 5) adversarial(r, 0) else 1 + 0.2 * r.floatNorm(f32);
            const at = w0off + i * esz;
            switch (c.dt) {
                0 => std.mem.writeInt(u32, wb[at..][0..4], @bitCast(v), .little),
                1 => std.mem.writeInt(u16, wb[at..][0..2], @bitCast(@as(f16, @floatCast(v))), .little),
                else => std.mem.writeInt(u16, wb[at..][0..2], @intCast(@as(u32, @bitCast(v)) >> 16), .little),
            }
        }
        // arena: y | r | out, rows x n each. Row 0 ordinary, row 1 adversarial
        // (signed zeros, subnormals, inf, NaN, extremes), row 2 heavy cancellation.
        var init = try testing.allocator.alloc(f32, 2 * rows * n);
        defer testing.allocator.free(init);
        for (0..n) |i| {
            init[i] = r.floatNorm(f32);
            init[rows * n + i] = r.floatNorm(f32) * 3;
            init[n + i] = adversarial(r, i);
            init[rows * n + n + i] = adversarial(r, i + 1);
            const big = 1e30 * (r.float(f32) + 0.5);
            init[2 * n + i] = if (i % 2 == 0) big else -big;
            init[rows * n + 2 * n + i] = if (i % 2 == 0) -1e30 else 1e30;
        }
        var outs: [2][]f32 = undefined;
        for ([_][:0]const u8{ "mk_norm_add_norm", "mk_d2_norm_add_norm" }, 0..) |kernel, k| {
            const buf = try ctx.alloc(3 * rows * n);
            defer buf.deinit();
            @memcpy(buf.floats()[0 .. 2 * rows * n], init);
            @memset(buf.floats()[2 * rows * n ..], 7);
            const p: gpu.Params = .{ .rows = rows, .x = 0, .xs = n, .y = rows * n, .ys = n, .z = 2 * rows * n, .zs = n, .n = n, .w = w0off, .dtype = c.dt, .s = w1off, .sdtype = c.dt, .eps = 1e-5, .kind = c.kind };
            const tg = gpu.normThreads(n);
            try gpu.dispatch(ctx, kernel, &.{ wbuf, buf }, &p, rows * tg, tg);
            try ctx.finish();
            outs[k] = try testing.allocator.dupe(f32, buf.floats()[rows * n ..]);
        }
        defer for (outs) |o| testing.allocator.free(o);
        bitsEqual(outs[0], outs[1]) catch |e| {
            std.debug.print("case {d} (n {d}) differs\n", .{ ci, n });
            return e;
        };
    }
}

fn closeVal(expected: f32, actual: f32, tol: f32) !void {
    if (std.math.isNan(expected) or std.math.isNan(actual)) return error.UnexpectedNaN;
    if (@abs(expected - actual) > tol) return error.ToleranceExceeded;
}

fn fillRandomQ4(r: std.Random, wb: []u8, w_off: usize, s_off: usize, b_off: usize, m: usize, k: usize, group: usize, scale: f32) void {
    const w_bytes = m * (k / 2);
    r.bytes(wb[w_off..][0..w_bytes]);
    const n_groups = m * (k / group);
    for (0..n_groups) |g| {
        const sv: f32 = (r.float(f32) * 0.1 + 0.05) * scale;
        const bv: f32 = (r.float(f32) - 0.5) * 0.2 * scale;
        const sb: u16 = @intCast(@as(u32, @bitCast(sv)) >> 16);
        const bb: u16 = @intCast(@as(u32, @bitCast(bv)) >> 16);
        std.mem.writeInt(u16, wb[s_off + g * 2 ..][0..2], sb, .little);
        std.mem.writeInt(u16, wb[b_off + g * 2 ..][0..2], bb, .little);
    }
}

fn toBf16U16(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    const rounded = if ((bits & 0x7f800000) == 0x7f800000) bits else bits +% 0x7fff +% ((bits >> 16) & 1);
    return @truncate(rounded >> 16);
}

test "decode2: mk_linear_q4_static_2048_r4_argmax equals mk_linear_q4_r2_t1 + mk_argmax bit for bit" {
    const ctx = try gpu.open();
    defer ctx.deinit();
    var prng = std.Random.DefaultPrng.init(777);
    const r = prng.random();
    const m: u32 = 195; // spans 7 threadgroups with partial tail TG
    const k: u32 = 2048;
    const group: u32 = 64;
    const w_bytes = m * (k / 2);
    const sb_bytes = m * (k / group) * 2;
    const wbuf = try ctx.alloc((2 + w_bytes + 2 * sb_bytes) / 4 + 2);
    defer wbuf.deinit();
    const wb = std.mem.sliceAsBytes(wbuf.floats());
    fillRandomQ4(r, wb, 2, 2 + w_bytes, 2 + w_bytes + sb_bytes, m, k, group, 0.2);

    const x_off: u32 = 0;
    const y_ref: u32 = k;
    const y_new: u32 = k + m + 4;
    const arg_ref: u32 = y_new + m + 4;
    const arg_new: u32 = arg_ref + 4;
    const y_r2: u32 = arg_new + 4;
    const arg_r2: u32 = y_r2 + m + 4;
    const arena_ref = try ctx.alloc(arg_r2 + 8);
    defer arena_ref.deinit();
    const groups = (m + 31) / 32;
    const groups_r2 = (m + 15) / 16;
    const parts = try ctx.alloc(@as(usize, @max(groups, groups_r2)) * 3);
    defer parts.deinit();

    const af = arena_ref.floats();
    for (af[0..k]) |*v| v.* = r.floatNorm(f32) * 0.5;
    @memset(af[k..], 0);

    var p_ref: gpu.Params = .{ .w = 2, .s = 2 + w_bytes, .b = 2 + w_bytes + sb_bytes, .rows = 1, .x = x_off, .xs = k, .y = y_ref, .ys = m, .n = k, .m = m, .bits = 4, .group = group, .sdtype = 2, .bdtype = 2 };
    try gpu.dispatch(ctx, "mk_linear_q4_r2_t1", &.{ wbuf, wbuf, wbuf, arena_ref }, &p_ref, ((m + 1) / 2) * 32, 64);
    var ap: gpu.Params = .{ .rows = 1, .x = y_ref, .xs = m, .y = arg_ref, .ys = 1, .n = m };
    try gpu.dispatch(ctx, "mk_argmax", &.{arena_ref}, &ap, 1024, 1024);

    var p_new: gpu.Params = .{ .w = 2, .s = 2 + w_bytes, .b = 2 + w_bytes + sb_bytes, .rows = 1, .x = x_off, .xs = k, .y = y_new, .ys = m, .n = k, .m = m, .bits = 4, .group = group, .sdtype = 2, .bdtype = 2, .every = groups };
    try gpu.dispatch(ctx, "mk_linear_q4_static_2048_r4_argmax", &.{ wbuf, wbuf, wbuf, arena_ref, parts }, &p_new, groups * 256, 256);
    var fp: gpu.Params = .{ .rows = 1, .y = arg_new, .ys = 1, .n = m, .every = groups };
    try gpu.dispatch(ctx, "mk_dec_argmax_final", &.{ arena_ref, parts }, &fp, 256, 256);
    try ctx.finish();

    try bitsEqual(af[y_ref..][0..m], af[y_new..][0..m]);
    try testing.expectEqual(arena_ref.structs(u32)[arg_ref], arena_ref.structs(u32)[arg_new]);

    var p_r2 = p_new;
    p_r2.y = y_r2;
    p_r2.every = groups_r2;
    try gpu.dispatch(ctx, "mk_linear_q4_static_2048_r2_argmax", &.{ wbuf, wbuf, wbuf, arena_ref, parts }, &p_r2, groups_r2 * 256, 256);
    var fp_r2: gpu.Params = .{ .rows = 1, .y = arg_r2, .ys = 1, .n = m, .every = groups_r2 };
    try gpu.dispatch(ctx, "mk_dec_argmax_final", &.{ arena_ref, parts }, &fp_r2, 256, 256);
    try ctx.finish();

    try bitsEqual(af[y_ref..][0..m], af[y_r2..][0..m]);
    try testing.expectEqual(arena_ref.structs(u32)[arg_ref], arena_ref.structs(u32)[arg_r2]);

    // Also test mk_linear_q4_static_2048_r4 standalone
    const y_r4: u32 = y_ref;
    @memset(af[y_r4..][0..m], -7);
    try gpu.dispatch(ctx, "mk_linear_q4_static_2048_r4", &.{ wbuf, wbuf, wbuf, arena_ref }, &p_ref, ((m + 3) / 4) * 32, 64);
    try ctx.finish();
    try bitsEqual(af[y_new..][0..m], af[y_r4..][0..m]);
}

test "lfm_fast: split-K Q4 decode linear, multi and GLU match reference within float32 tolerance" {
    const ctx = try gpu.open();
    defer ctx.deinit();
    var prng = std.Random.DefaultPrng.init(9001);
    const r = prng.random();

    // 1. Plain linear K=2048 and K=7680 with ragged M=19 and offset % 4 == 2
    for ([_]u32{ 2048, 7680 }) |k| {
        const m: u32 = 19;
        const group: u32 = 64;
        const w_bytes = m * (k / 2);
        const sb_bytes = m * (k / group) * 2;
        const wbuf = try ctx.alloc((2 + w_bytes + 2 * sb_bytes) / 4 + 2);
        defer wbuf.deinit();
        fillRandomQ4(r, std.mem.sliceAsBytes(wbuf.floats()), 2, 2 + w_bytes, 2 + w_bytes + sb_bytes, m, k, group, 0.15);

        const arena = try ctx.alloc(k + 2 * (m + 4));
        defer arena.deinit();
        const af = arena.floats();
        for (af[0..k]) |*v| v.* = r.floatNorm(f32) * 0.25;
        @memset(af[k..], 0);

        var p_ref: gpu.Params = .{ .w = 2, .s = 2 + w_bytes, .b = 2 + w_bytes + sb_bytes, .rows = 1, .x = 0, .xs = k, .y = k, .ys = m, .n = k, .m = m, .bits = 4, .group = group, .sdtype = 2, .bdtype = 2 };
        try gpu.dispatch(ctx, "mk_linear_q4_r2_t1", &.{ wbuf, wbuf, wbuf, arena }, &p_ref, ((m + 1) / 2) * 32, 64);
        var p_new = p_ref;
        p_new.y = k + m + 4;
        if (k == 2048) {
            try gpu.dispatch(ctx, "mk_lfm_q4_splitk_2048", &.{ wbuf, wbuf, wbuf, arena }, &p_new, ((m + 1) / 2) * 128, 128);
        } else {
            try gpu.dispatch(ctx, "mk_lfm_q4_splitk_7680", &.{ wbuf, wbuf, wbuf, arena }, &p_new, ((m + 1) / 2) * 480, 480);
        }
        try ctx.finish();
        for (af[k..][0..m], af[p_new.y..][0..m]) |ev, av| try closeVal(ev, av, 2e-4 * @max(@as(f32, 1.0), @abs(ev)));
    }

    // 2. Multi-projection and GLU K=2048, offset % 4 == 2
    {
        const k: u32 = 2048;
        const group: u32 = 64;
        const m0: u32 = 17;
        const m1: u32 = 17;
        const wb0 = m0 * (k / 2);
        const sb0 = m0 * (k / group) * 2;
        const mat0_len = wb0 + 2 * sb0;
        const wb1 = m1 * (k / 2);
        const sb1 = m1 * (k / group) * 2;
        const wbuf = try ctx.alloc((6 + mat0_len + wb1 + 2 * sb1) / 4 + 4);
        defer wbuf.deinit();
        const bytes = std.mem.sliceAsBytes(wbuf.floats());
        const off1 = 2 + mat0_len + 2; // both off0=2 and off1 = 2 or 0 mod 2
        fillRandomQ4(r, bytes, 2, 2 + wb0, 2 + wb0 + sb0, m0, k, group, 0.15);
        fillRandomQ4(r, bytes, off1, off1 + wb1, off1 + wb1 + sb1, m1, k, group, 0.15);

        const arena = try ctx.alloc(k + 8 * 32);
        defer arena.deinit();
        const af = arena.floats();
        for (af[0..k]) |*v| v.* = r.floatNorm(f32) * 0.25;

        var x: gpu.ParamsX = .{ .p = .{ .rows = 1, .x = 0, .xs = k, .n = k, .group = group }, .count = 2 };
        x.mat[0] = .{ .w = 2, .s = 2 + wb0, .b = 2 + wb0 + sb0, .m = m0, .y = k, .ys = m0, .sdtype = 2, .bdtype = 2 };
        x.mat[1] = .{ .w = off1, .s = off1 + wb1, .b = off1 + wb1 + sb1, .m = m1, .y = k + 32, .ys = m1, .sdtype = 2, .bdtype = 2 };
        try gpu.dispatch(ctx, "mk_multi_q4_r2_t1", &.{ wbuf, arena }, &x, (((m0 + 1) / 2) + ((m1 + 1) / 2)) * 32, 64);
        var x2 = x;
        x2.mat[0].y = k + 64;
        x2.mat[1].y = k + 96;
        try gpu.dispatch(ctx, "mk_lfm_multi_q4_splitk_2048", &.{ wbuf, arena }, &x2, (((m0 + 1) / 2) + ((m1 + 1) / 2)) * 128, 128);

        var g_ref: gpu.ParamsX = .{ .p = .{ .rows = 1, .x = 0, .xs = k, .y = k + 128, .ys = m0, .n = k, .group = group }, .count = 2, .act_a = 1, .act_b = 0, .kind = 1 };
        g_ref.mat[0] = x.mat[0];
        g_ref.mat[1] = x.mat[1];
        try gpu.dispatch(ctx, "mk_glu_q4_r2_t1", &.{ wbuf, arena }, &g_ref, ((m0 + 1) / 2) * 32, 64);
        var g_new = g_ref;
        g_new.p.y = k + 160;
        try gpu.dispatch(ctx, "mk_lfm_glu_q4_splitk_2048", &.{ wbuf, arena }, &g_new, ((m0 + 1) / 2) * 128, 128);
        var g_r1 = g_ref;
        g_r1.p.y = k + 192;
        try gpu.dispatch(ctx, "mk_glu_q4_static_2048_r1", &.{ wbuf, arena }, &g_r1, m0 * 32, 64);
        try ctx.finish();

        for (af[k..][0..m0], af[k + 64 ..][0..m0]) |ev, av| try closeVal(ev, av, 2e-4 * @max(@as(f32, 1.0), @abs(ev)));
        for (af[k + 32 ..][0..m1], af[k + 96 ..][0..m1]) |ev, av| try closeVal(ev, av, 2e-4 * @max(@as(f32, 1.0), @abs(ev)));
        for (af[k + 128 ..][0..m0], af[k + 160 ..][0..m0]) |ev, av| try closeVal(ev, av, 5e-4 * @max(@as(f32, 1.0), @abs(ev)));
        try bitsEqual(af[k + 128 ..][0..m0], af[k + 192 ..][0..m0]);
    }
}

test "lfm_fast: mk_dec_attn_prep_bf16 and GQA-4 Flash-Decode match reference attention (f32 and bf16 KV)" {
    const ctx = try gpu.open();
    defer ctx.deinit();
    var prng = std.Random.DefaultPrng.init(31415);
    const r = prng.random();
    const heads: u32 = 8;
    const kvh: u32 = 2;
    const dim: u32 = 128;
    const capacity: u32 = 1024;
    const kw = kvh * dim;
    const qw = heads * dim;

    const wbuf = try ctx.alloc(dim);
    defer wbuf.deinit();
    const wb = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(wbuf.floats()));
    for (wb) |*h| h.* = toBf16U16(0.8 + r.floatNorm(f32) * 0.2);

    const tables = try ctx.alloc(dim / 2);
    defer tables.deinit();
    for (tables.floats(), 0..) |*t, j| t.* = std.math.pow(f32, 10000.0, -@as(f32, @floatFromInt(2 * j)) / @as(f32, @floatFromInt(dim)));

    const k32 = try ctx.alloc(capacity * kw);
    defer k32.deinit();
    const v32 = try ctx.alloc(capacity * kw);
    defer v32.deinit();
    const k16 = try ctx.alloc((capacity * kw) / 2);
    defer k16.deinit();
    const v16 = try ctx.alloc((capacity * kw) / 2);
    defer v16.deinit();
    for (k32.floats(), v32.floats(), 0..) |*kf, *vf, i| {
        kf.* = r.floatNorm(f32) * 0.35;
        vf.* = r.floatNorm(f32) * 0.35;
        std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(k16.floats()))[i] = toBf16U16(kf.*);
        std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(v16.floats()))[i] = toBf16U16(vf.*);
    }

    const parts = try ctx.alloc(heads * 64 * 132);
    defer parts.deinit();
    const arena = try ctx.alloc(qw + 2 * kw + 4 * qw + heads + 16);
    defer arena.deinit();
    const af = arena.floats();

    // Check mk_dec_attn_prep_bf16 vs mk_dec_attn_prep on pos = 7
    const k32_ref = try ctx.alloc(capacity * kw);
    defer k32_ref.deinit();
    const v32_ref = try ctx.alloc(capacity * kw);
    defer v32_ref.deinit();
    @memcpy(k32_ref.floats(), k32.floats());
    @memcpy(v32_ref.floats(), v32.floats());

    for (af[0 .. qw + 2 * kw]) |*x| x.* = r.floatNorm(f32) * 0.5;
    const arena2 = try ctx.alloc(qw + 2 * kw);
    defer arena2.deinit();
    @memcpy(arena2.floats(), af[0 .. qw + 2 * kw]);

    var fp: gpu.Params = .{ .rows = 1, .pos = 7, .x = 0, .xs = qw, .y = qw, .ys = kw, .z = qw + kw, .zs = kw, .heads = heads, .kv_heads = kvh, .dim = dim, .rot = dim, .n = 0, .eps = 1e-5, .w = 0, .dtype = 2, .s = dim, .sdtype = 2, .capacity = capacity };
    try gpu.dispatch(ctx, "mk_dec_attn_prep", &.{ wbuf, wbuf, arena2, tables, k32_ref, v32_ref }, &fp, (heads + 2 * kvh) * 32, 32);
    try gpu.dispatch(ctx, "mk_dec_attn_prep_bf16", &.{ wbuf, wbuf, arena, tables, k32, v32, k16, v16 }, &fp, (heads + 2 * kvh) * 32, 32);
    try ctx.finish();
    try bitsEqual(arena2.floats(), af[0 .. qw + 2 * kw]);
    try bitsEqual(k32_ref.floats()[7 * kw ..][0..kw], k32.floats()[7 * kw ..][0..kw]);
    try bitsEqual(v32_ref.floats()[7 * kw ..][0..kw], v32.floats()[7 * kw ..][0..kw]);
    for (0..kw) |i| {
        try testing.expectEqual(toBf16U16(k32.floats()[7 * kw + i]), std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(k16.floats()))[7 * kw + i]);
        try testing.expectEqual(toBf16U16(v32.floats()[7 * kw + i]), std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(v16.floats()))[7 * kw + i]);
    }

    // Flash decode tests across short/medium/long, linear + sliding wrap, gated + ungated
    const Case = struct { pos: u32, window: u32, gated: bool };
    for ([_]Case{
        .{ .pos = 0, .window = 0, .gated = false },
        .{ .pos = 16, .window = 0, .gated = true },
        .{ .pos = 31, .window = 256, .gated = true },
        .{ .pos = 99, .window = 0, .gated = false },
        .{ .pos = 300, .window = 256, .gated = true },
        .{ .pos = 511, .window = 0, .gated = false },
        .{ .pos = 1010, .window = 0, .gated = true },
    }) |cs| {
        const q_off: u32 = 0;
        const g_off: u32 = qw;
        const o_ref: u32 = qw + heads;
        const o_f32: u32 = o_ref + qw;
        const o_bf16: u32 = o_f32 + qw;
        for (af[q_off..][0..qw]) |*v| v.* = r.floatNorm(f32) * 0.35;
        for (af[g_off..][0..heads]) |*v| v.* = r.floatNorm(f32) * 0.5;

        var pr: gpu.Params = .{ .rows = 1, .pos = cs.pos, .x = q_off, .xs = qw, .y = o_ref, .ys = qw, .z = g_off, .zs = heads, .act_b = 2, .heads = heads, .kv_heads = kvh, .dim = dim, .window = cs.window, .capacity = capacity, .scale = 1.0 / @sqrt(@as(f32, dim)) };
        try gpu.dispatch(ctx, if (cs.gated) "mk_attention_gated" else "mk_attention", &.{ arena, k32, v32 }, &pr, heads * 256, 256);

        const start: u32 = if (cs.window != 0 and cs.pos + 1 > cs.window) cs.pos + 1 - cs.window else 0;
        const span = cs.pos - start + 1;
        var pf = pr;
        pf.flags = if (cs.gated) gpu.flag_dec_gated else 0;
        const lin = cs.window == 0;
        if (span <= 512) {
            pf.y = o_f32;
            try gpu.dispatch(ctx, if (lin) "mk_dec_flash_single_f32_linear" else "mk_dec_flash_single_f32", &.{ arena, k32, v32 }, &pf, heads * 512, 512);
            pf.y = o_bf16;
            try gpu.dispatch(ctx, if (lin) "mk_dec_flash_single_bf16_linear" else "mk_dec_flash_single_bf16", &.{ arena, k16, v16 }, &pf, heads * 512, 512);
        } else {
            var p_cnt: u32 = if (span <= 1024) 16 else @min(@as(u32, 64), @max(@as(u32, 16), (span + 63) / 64));
            const chunk = (span + p_cnt - 1) / p_cnt;
            p_cnt = (span + chunk - 1) / chunk;
            pf.m = p_cnt;
            pf.taps = chunk;
            pf.every = p_cnt;
            pf.y = o_f32;
            try gpu.dispatch(ctx, if (lin) "mk_dec_flash_part_f32_linear" else "mk_dec_flash_part_f32", &.{ arena, k32, v32, parts }, &pf, kvh * p_cnt * 128, 128);
            if (p_cnt > 1) try gpu.dispatch(ctx, "mk_dec_flash_merge", &.{ arena, parts }, &pf, heads * 4 * 128, 128);

            pf.y = o_bf16;
            try gpu.dispatch(ctx, if (lin) "mk_dec_flash_part_bf16_linear" else "mk_dec_flash_part_bf16", &.{ arena, k16, v16, parts }, &pf, kvh * p_cnt * 128, 128);
            if (p_cnt > 1) try gpu.dispatch(ctx, "mk_dec_flash_merge", &.{ arena, parts }, &pf, heads * 4 * 128, 128);
        }
        try ctx.finish();

        for (af[o_ref..][0..qw], af[o_f32..][0..qw]) |ev, av| try closeVal(ev, av, 1e-4);
        for (af[o_ref..][0..qw], af[o_bf16..][0..qw]) |ev, av| try closeVal(ev, av, 2e-2);
    }
}

test "lfm_fast: BF16 MMA prefill kernels match mk_mlx2 within BF16 tolerance (ragged M/N, offset % 4 == 2)" {
    const ctx = try gpu.open();
    defer ctx.deinit();
    var prng = std.Random.DefaultPrng.init(555);
    const r = prng.random();
    const M: u32 = 67;
    const K: u32 = 128;
    const group: u32 = 64;
    const n0: u32 = 70;
    const n1: u32 = 35;

    const wb0 = n0 * (K / 2);
    const sb0 = n0 * (K / group) * 2;
    const wb1 = n1 * (K / 2);
    const sb1 = n1 * (K / group) * 2;
    const len0 = wb0 + 2 * sb0;
    const off1 = 2 + len0 + 2;
    const len1 = wb1 + 2 * sb1;
    const off2 = off1 + len1 + 2;
    const wbuf = try ctx.alloc((off2 + len1 + 8) / 4);
    defer wbuf.deinit();
    const wbytes = std.mem.sliceAsBytes(wbuf.floats());
    fillRandomQ4(r, wbytes, 2, 2 + wb0, 2 + wb0 + sb0, n0, K, group, 0.15);
    fillRandomQ4(r, wbytes, off1, off1 + wb1, off1 + wb1 + sb1, n1, K, group, 0.15);
    fillRandomQ4(r, wbytes, off2, off2 + wb1, off2 + wb1 + sb1, n1, K, group, 0.15);

    const xs: u32 = K;
    const y0_off = M * xs;
    const yn0 = n0;
    const yn1 = n1;
    const yn1_16 = (yn1 + 1) & ~@as(u32, 1);
    const y_qmm_ref = y0_off;
    const y_qmm_new = y_qmm_ref + M * yn0;
    const y_multi_a_ref = y_qmm_new + M * yn0;
    const y_multi_b_ref = y_multi_a_ref + M * yn0;
    const y_multi_a_new = y_multi_b_ref + M * yn1;
    const y_multi_b_new = y_multi_a_new + M * yn0;
    const y_glu_ref = y_multi_b_new + M * yn1;
    const y_glu_new = y_glu_ref + M * yn1;
    const x16_off = (y_glu_new + M * yn1 + 3) & ~@as(u32, 3);
    const y_qmm_x16 = x16_off + (M * xs + 1) / 2;
    const y_multi_a_x16 = y_qmm_x16 + M * yn0;
    const y_multi_b_x16 = y_multi_a_x16 + M * yn0;
    const y_glu_x16_out16 = y_multi_b_x16 + M * yn1;
    const arena = try ctx.alloc(y_glu_x16_out16 + (M * yn1_16 + 1) / 2);
    defer arena.deinit();
    const af = arena.floats();
    for (af[0 .. M * xs]) |*v| v.* = r.floatNorm(f32) * 0.25;
    const x16_u16 = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(af[x16_off..]));
    for (0 .. M * xs) |i| x16_u16[i] = toBf16U16(af[i]);

    var pq: gpu.Params = .{ .w = 2, .s = 2 + wb0, .b = 2 + wb0 + sb0, .rows = M, .x = 0, .xs = xs, .y = y_qmm_ref, .ys = yn0, .n = K, .m = n0, .bits = 4, .group = group, .sdtype = 2, .bdtype = 2 };
    try gpu.dispatch(ctx, "mk_mlx2_qmm_bf16_g64", &.{ wbuf, wbuf, wbuf, arena }, &pq, ((n0 + 15) / 16) * ((M + 63) / 64) * 64, 64);
    pq.y = y_qmm_new;
    try gpu.dispatch(ctx, "mk_lfm_qmm_bf16_g64", &.{ wbuf, wbuf, wbuf, arena }, &pq, ((n0 + 15) / 16) * ((M + 63) / 64) * 64, 64);
    pq.x = x16_off;
    pq.y = y_qmm_x16;
    try gpu.dispatch(ctx, "mk_lfm_qmm_bf16_g64_x16", &.{ wbuf, wbuf, wbuf, arena }, &pq, ((n0 + 15) / 16) * ((M + 63) / 64) * 64, 64);

    var xm: gpu.ParamsX = .{ .p = .{ .rows = M, .x = 0, .xs = xs, .n = K, .group = group }, .count = 2 };
    xm.mat[0] = .{ .w = 2, .s = 2 + wb0, .b = 2 + wb0 + sb0, .m = n0, .y = y_multi_a_ref, .ys = yn0, .sdtype = 2, .bdtype = 2 };
    xm.mat[1] = .{ .w = off1, .s = off1 + wb1, .b = off1 + wb1 + sb1, .m = n1, .y = y_multi_b_ref, .ys = yn1, .sdtype = 2, .bdtype = 2 };
    const tgs_mlx = (((n0 + 15) / 16) + ((n1 + 15) / 16)) * ((M + 63) / 64);
    try gpu.dispatch(ctx, "mk_mlx2_multi_bf16_g64", &.{ wbuf, arena }, &xm, tgs_mlx * 64, 64);
    xm.mat[0].y = y_multi_a_new;
    xm.mat[1].y = y_multi_b_new;
    try gpu.dispatch(ctx, "mk_lfm_multi_bf16_g64", &.{ wbuf, arena }, &xm, tgs_mlx * 64, 64);
    xm.p.x = x16_off;
    xm.mat[0].y = y_multi_a_x16;
    xm.mat[1].y = y_multi_b_x16;
    try gpu.dispatch(ctx, "mk_lfm_multi_bf16_g64_x16", &.{ wbuf, arena }, &xm, tgs_mlx * 64, 64);

    var xg: gpu.ParamsX = .{ .p = .{ .rows = M, .x = 0, .xs = xs, .y = y_glu_ref, .ys = yn1, .n = K, .group = group }, .count = 2, .act_a = 1, .act_b = 0, .kind = 1 };
    xg.mat[0] = .{ .w = off1, .s = off1 + wb1, .b = off1 + wb1 + sb1, .m = n1, .sdtype = 2, .bdtype = 2 };
    xg.mat[1] = .{ .w = off2, .s = off2 + wb1, .b = off2 + wb1 + sb1, .m = n1, .sdtype = 2, .bdtype = 2 };
    try gpu.dispatch(ctx, "mk_mlx2_glu_bf16_g64", &.{ wbuf, arena }, &xg, ((n1 + 15) / 16) * ((M + 63) / 64) * 64, 64);
    xg.p.y = y_glu_new;
    try gpu.dispatch(ctx, "mk_lfm_glu_bf16_g64", &.{ wbuf, arena }, &xg, ((n1 + 15) / 16) * ((M + 63) / 64) * 64, 64);
    xg.p.x = x16_off;
    xg.p.y = y_glu_x16_out16;
    xg.p.ys = yn1_16;
    try gpu.dispatch(ctx, "mk_lfm_glu_bf16_g64_x16_out16", &.{ wbuf, arena }, &xg, ((n1 + 15) / 16) * ((M + 63) / 64) * 64, 64);
    try ctx.finish();

    for (af[y_qmm_ref..][0 .. M * yn0], af[y_qmm_new..][0 .. M * yn0]) |ev, av| try closeVal(ev, av, 3e-2 * @max(@as(f32, 1.0), @abs(ev)));
    for (af[y_qmm_ref..][0 .. M * yn0], af[y_qmm_x16..][0 .. M * yn0]) |ev, av| try closeVal(ev, av, 3e-2 * @max(@as(f32, 1.0), @abs(ev)));
    for (af[y_multi_a_ref..][0 .. M * yn0], af[y_multi_a_new..][0 .. M * yn0]) |ev, av| try closeVal(ev, av, 3e-2 * @max(@as(f32, 1.0), @abs(ev)));
    for (af[y_multi_a_ref..][0 .. M * yn0], af[y_multi_a_x16..][0 .. M * yn0]) |ev, av| try closeVal(ev, av, 3e-2 * @max(@as(f32, 1.0), @abs(ev)));
    for (af[y_multi_b_ref..][0 .. M * yn1], af[y_multi_b_new..][0 .. M * yn1]) |ev, av| try closeVal(ev, av, 3e-2 * @max(@as(f32, 1.0), @abs(ev)));
    for (af[y_multi_b_ref..][0 .. M * yn1], af[y_multi_b_x16..][0 .. M * yn1]) |ev, av| try closeVal(ev, av, 3e-2 * @max(@as(f32, 1.0), @abs(ev)));
    for (af[y_glu_ref..][0 .. M * yn1], af[y_glu_new..][0 .. M * yn1]) |ev, av| try closeVal(ev, av, 3e-2 * @max(@as(f32, 1.0), @abs(ev)));
    const glu16_u16 = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(af[y_glu_x16_out16..]));
    for (0..M) |rm| {
        for (0..yn1) |cn| {
            const ev = af[y_glu_ref + rm * yn1 + cn];
            const av: f32 = @bitCast(@as(u32, glu16_u16[rm * yn1_16 + cn]) << 16);
            try closeVal(ev, av, 3e-2 * @max(@as(f32, 1.0), @abs(ev)));
        }
    }
}

test "lfm_fast: mk_lfm_conv_inproj_2048 matches mk_linear_q4_r2_t1 + mk_gated_conv across positions" {
    const ctx = try gpu.open();
    defer ctx.deinit();
    var prng = std.Random.DefaultPrng.init(4242);
    const r = prng.random();
    const k: u32 = 2048;
    const h: u32 = 2048;
    const m: u32 = 3 * h;
    const group: u32 = 64;
    for ([_]struct { taps: u32, cap: u32, steps: u32 }{
        .{ .taps = 3, .cap = 4, .steps = 8 },
        .{ .taps = 7, .cap = 8, .steps = 16 },
    }) |cfg| {
        const taps = cfg.taps;
        const cap = cfg.cap;

        const w_bytes = m * (k / 2);
        const sb_bytes = m * (k / group) * 2;
        const wbuf = try ctx.alloc((2 + w_bytes + 2 * sb_bytes) / 4 + 2);
        defer wbuf.deinit();
        fillRandomQ4(r, std.mem.sliceAsBytes(wbuf.floats()), 2, 2 + w_bytes, 2 + w_bytes + sb_bytes, m, k, group, 0.15);

        const cwbuf = try ctx.alloc((2 + h * taps * 2) / 4 + 2);
        defer cwbuf.deinit();
        const cwb = std.mem.sliceAsBytes(cwbuf.floats());
        for (0 .. h * taps) |i| {
            const v = r.floatNorm(f32) * 0.4;
            std.mem.writeInt(u16, cwb[2 + i * 2 ..][0..2], @intCast(@as(u32, @bitCast(v)) >> 16), .little);
        }

        const ring_ref = try ctx.alloc(cap * h);
        defer ring_ref.deinit();
        const ring_new = try ctx.alloc(cap * h);
        defer ring_new.deinit();
        @memset(ring_ref.floats(), -1.0);
        @memset(ring_new.floats(), -1.0);

        // x(2048) | bcx(6144) | u(2048) | cv(2048) | y_ref(2048) | y_new(2048)
        const x_off: u32 = 0;
        const bcx_off: u32 = h;
        const u_off: u32 = bcx_off + 3 * h;
        const cv_off: u32 = u_off + h;
        const y_ref_off: u32 = cv_off + h;
        const y_new_off: u32 = y_ref_off + h;
        const arena = try ctx.alloc(y_new_off + h);
        defer arena.deinit();
        const af = arena.floats();

        for (0..cfg.steps) |step_idx| {
            const pos: u32 = @intCast(step_idx);
            for (af[x_off..][0..h]) |*v| v.* = r.floatNorm(f32) * 0.25;
            @memset(af[y_ref_off..][0..h], 0);
            @memset(af[y_new_off..][0..h], 0);

            var pl: gpu.Params = .{ .w = 2, .s = 2 + w_bytes, .b = 2 + w_bytes + sb_bytes, .rows = 1, .x = x_off, .xs = k, .y = bcx_off, .ys = m, .n = k, .m = m, .bits = 4, .group = group, .sdtype = 2, .bdtype = 2 };
            try gpu.dispatch(ctx, "mk_linear_q4_r2_t1", &.{ wbuf, wbuf, wbuf, arena }, &pl, (m / 2) * 32, 64);
            var pg: gpu.Params = .{ .rows = 1, .pos = pos, .x = bcx_off, .xs = m, .y = bcx_off + 2 * h, .ys = m, .z = bcx_off + h, .zs = m, .n = h, .m = y_ref_off, .every = h, .capacity = cap, .taps = taps, .w = 2, .dtype = 2, .kind = 1 };
            try gpu.dispatch(ctx, "mk_gated_conv", &.{ ring_ref, cwbuf, arena }, &pg, h, 256);

            var px: gpu.ParamsX = .{
                .p = .{ .w = 2, .s = 2 + w_bytes, .b = 2 + w_bytes + sb_bytes, .pos = pos, .x = x_off, .xs = k, .y = y_new_off, .ys = h, .z = bcx_off, .n = k, .m = m, .bits = 4, .group = group, .sdtype = 2, .bdtype = 2, .capacity = cap, .taps = taps },
                .count = 1,
            };
            px.mat[0] = .{ .w = 2, .sdtype = 2 };
            try gpu.dispatch(ctx, "mk_lfm_conv_inproj_2048", &.{ wbuf, wbuf, wbuf, cwbuf, ring_new, arena }, &px, 2048 * 128, 128);
            try ctx.finish();

            if (pos == 0 or pos == 1 or pos == taps - 1 or pos == cap or pos == cfg.steps - 1) {
                const slot = (pos % cap) * h;
                for (ring_ref.floats()[slot..][0..h], ring_new.floats()[slot..][0..h]) |ev, av| try closeVal(ev, av, 2e-4 * @max(@as(f32, 1.0), @abs(ev)));
                for (af[y_ref_off..][0..h], af[y_new_off..][0..h]) |ev, av| try closeVal(ev, av, 2e-4 * @max(@as(f32, 1.0), @abs(ev)));
            }
        }
    }
}

test "lfm_fast: mk_lfm_attention_bf16[_gated] matches mk_mlx2_attention[_gated]" {
    const ctx = try gpu.open();
    defer ctx.deinit();
    var prng = std.Random.DefaultPrng.init(6789);
    const r = prng.random();
    const heads: u32 = 16;
    const kvh: u32 = 4;
    const dim: u32 = 128;
    const kw = kvh * dim;
    const qw = heads * dim;
    const rows: u32 = 67;

    const Case = struct { pos: u32, window: u32, capacity: u32, gated: bool };
    for ([_]Case{
        .{ .pos = 0, .window = 0, .capacity = 128, .gated = false },
        .{ .pos = 0, .window = 0, .capacity = 128, .gated = true },
        .{ .pos = 20, .window = 32, .capacity = 48, .gated = true },
        .{ .pos = 40, .window = 32, .capacity = 48, .gated = true },
    }) |cs| {
        const k32 = try ctx.alloc(cs.capacity * kw);
        defer k32.deinit();
        const v32 = try ctx.alloc(cs.capacity * kw);
        defer v32.deinit();
        const k16 = try ctx.alloc((cs.capacity * kw + 1) / 2);
        defer k16.deinit();
        const v16 = try ctx.alloc((cs.capacity * kw + 1) / 2);
        defer v16.deinit();

        const k16_u16 = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(k16.floats()));
        const v16_u16 = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(v16.floats()));
        for (0 .. cs.pos + rows) |tok| {
            const slot = (tok % cs.capacity) * kw;
            for (0..kw) |c| {
                const kf = r.floatNorm(f32) * 0.35;
                const vf = r.floatNorm(f32) * 0.35;
                k32.floats()[slot + c] = kf;
                v32.floats()[slot + c] = vf;
                k16_u16[slot + c] = toBf16U16(kf);
                v16_u16[slot + c] = toBf16U16(vf);
            }
        }

        const q_off: u32 = 0;
        const g_off: u32 = rows * qw;
        const o_ref_off: u32 = g_off + rows * heads;
        const o_new_off: u32 = o_ref_off + rows * qw;
        const o_new16_off: u32 = o_new_off + rows * qw;
        const arena = try ctx.alloc(o_new16_off + (rows * qw + 1) / 2);
        defer arena.deinit();
        const af = arena.floats();
        for (af[q_off..][0 .. rows * qw]) |*v| v.* = r.floatNorm(f32) * 0.35;
        for (af[g_off..][0 .. rows * heads]) |*v| v.* = r.floatNorm(f32) * 0.5;

        var pr: gpu.Params = .{
            .rows = rows,
            .row0 = 0,
            .pos = cs.pos,
            .x = q_off,
            .xs = qw,
            .y = o_ref_off,
            .ys = qw,
            .z = g_off,
            .zs = heads,
            .act_b = 2,
            .heads = heads,
            .kv_heads = kvh,
            .dim = dim,
            .window = cs.window,
            .capacity = cs.capacity,
            .scale = 1.0 / @sqrt(@as(f32, dim)),
        };
        const tgs = ((rows + 31) / 32) * heads;
        try gpu.dispatch(ctx, if (cs.gated) "mk_mlx2_attention_gated" else "mk_mlx2_attention", &.{ arena, k32, v32 }, &pr, tgs * 128, 128);
        pr.y = o_new_off;
        try gpu.dispatch(ctx, if (cs.gated) "mk_lfm_attention_bf16_gated" else "mk_lfm_attention_bf16", &.{ arena, k16, v16 }, &pr, tgs * 128, 128);
        pr.y = o_new16_off;
        try gpu.dispatch(ctx, if (cs.gated) "mk_lfm_attention_bf16_gated_out16" else "mk_lfm_attention_bf16_out16", &.{ arena, k16, v16 }, &pr, tgs * 128, 128);
        try ctx.finish();

        for (af[o_ref_off..][0 .. rows * qw], af[o_new_off..][0 .. rows * qw]) |ev, av| {
            try testing.expect(!std.math.isNan(av) and !std.math.isInf(av));
            try closeVal(ev, av, 3e-2 * @max(@as(f32, 1.0), @abs(ev)));
        }
        const o16_u16 = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(af[o_new16_off..]));
        for (af[o_ref_off..][0 .. rows * qw], 0..) |ev, i| {
            const av: f32 = @bitCast(@as(u32, o16_u16[i]) << 16);
            try testing.expect(!std.math.isNan(av) and !std.math.isInf(av));
            try closeVal(ev, av, 3e-2 * @max(@as(f32, 1.0), @abs(ev)));
        }
    }
}

test "lfm_fast: mk_lfm_norm_add_norm_512[_out16] matches mk_norm_add_norm" {
    const ctx = try gpu.open();
    defer ctx.deinit();
    var prng = std.Random.DefaultPrng.init(9090);
    const r = prng.random();
    const width: u32 = 2048;

    const wbuf = try ctx.alloc((2 + 2 * width * 2) / 4 + 2);
    defer wbuf.deinit();
    const wb = std.mem.sliceAsBytes(wbuf.floats());
    const w1_off: u32 = 2;
    const w2_off: u32 = w1_off + width * 2;
    for (0 .. 2 * width) |i| {
        const wv = 0.5 + r.floatNorm(f32) * 0.25;
        std.mem.writeInt(u16, wb[w1_off + i * 2 ..][0..2], toBf16U16(wv), .little);
    }

    const tg_ref = gpu.normThreads(width);
    for ([_]struct { rows: u32, kind: u32 }{
        .{ .rows = 1, .kind = 0 },
        .{ .rows = 1, .kind = 1 },
        .{ .rows = 67, .kind = 0 },
        .{ .rows = 67, .kind = 1 },
    }) |cs| {
        const elems = cs.rows * width;
        const y_off: u32 = 0;
        const r_ref_off: u32 = y_off + elems;
        const r_new_off: u32 = r_ref_off + elems;
        const r_out16_off: u32 = r_new_off + elems;
        const o_ref_off: u32 = r_out16_off + elems;
        const o_new_off: u32 = o_ref_off + elems;
        const o_out16_off: u32 = o_new_off + elems;
        const arena = try ctx.alloc(o_out16_off + (elems + 1) / 2);
        defer arena.deinit();
        const af = arena.floats();
        for (af[y_off..][0..elems]) |*v| v.* = r.floatNorm(f32) * 0.5;
        for (af[r_ref_off..][0..elems]) |*v| v.* = r.floatNorm(f32) * 0.5;
        @memcpy(af[r_new_off..][0..elems], af[r_ref_off..][0..elems]);
        @memcpy(af[r_out16_off..][0..elems], af[r_ref_off..][0..elems]);

        var p_ref: gpu.Params = .{
            .rows = cs.rows,
            .x = y_off,
            .xs = width,
            .y = r_ref_off,
            .ys = width,
            .z = o_ref_off,
            .zs = width,
            .n = width,
            .w = w1_off,
            .dtype = 2,
            .s = w2_off,
            .sdtype = 2,
            .kind = cs.kind,
            .eps = 1e-5,
        };
        try gpu.dispatch(ctx, "mk_norm_add_norm", &.{ wbuf, arena }, &p_ref, cs.rows * tg_ref, tg_ref);
        var p_new = p_ref;
        p_new.y = r_new_off;
        p_new.z = o_new_off;
        try gpu.dispatch(ctx, "mk_lfm_norm_add_norm_512", &.{ wbuf, arena }, &p_new, cs.rows * 512, 512);
        var p_out16 = p_ref;
        p_out16.y = r_out16_off;
        p_out16.z = o_out16_off;
        try gpu.dispatch(ctx, "mk_lfm_norm_add_norm_512_out16", &.{ wbuf, arena }, &p_out16, cs.rows * 512, 512);
        try ctx.finish();

        for (af[r_ref_off..][0..elems], af[r_new_off..][0..elems]) |ev, av| try closeVal(ev, av, 1e-4);
        for (af[r_ref_off..][0..elems], af[r_out16_off..][0..elems]) |ev, av| try closeVal(ev, av, 1e-4);
        for (af[o_ref_off..][0..elems], af[o_new_off..][0..elems]) |ev, av| try closeVal(ev, av, 1e-4);
        const o16_u16 = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(af[o_out16_off..]));
        for (af[o_ref_off..][0..elems], 0..) |ev, i| {
            const av: f32 = @bitCast(@as(u32, o16_u16[i]) << 16);
            try closeVal(ev, av, 2e-2);
        }
    }
}
