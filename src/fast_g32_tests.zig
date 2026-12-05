const std = @import("std");
const metal = @import("metal.zig");
const plan = @import("resident_plan.zig");

fn writeBf16(buf: metal.Buffer, byte_offset: usize, count: usize, seed: u32, scale: f32) void {
    var rng = std.Random.DefaultPrng.init(seed);
    const r = rng.random();
    const base = buf.structs(u16)[byte_offset / 2 ..];
    for (0..count) |i| {
        const val: f32 = (r.float(f32) * 2.0 - 1.0) * scale;
        const bits: u32 = @bitCast(val);
        base[i] = @truncate(bits >> 16);
    }
}

fn fillFloats(buf: metal.Buffer, seed: u32, scale: f32) void {
    var rng = std.Random.DefaultPrng.init(seed);
    const r = rng.random();
    for (buf.floats()) |*v| v.* = (r.float(f32) * 2.0 - 1.0) * scale;
}

fn fillPacked4(buf: metal.Buffer, byte_offset: usize, byte_len: usize, seed: u32) void {
    var rng = std.Random.DefaultPrng.init(seed);
    const r = rng.random();
    r.bytes(buf.structs(u8)[byte_offset..][0..byte_len]);
}

fn expectClose(expected: []const f32, actual: []const f32, tol: f32, label: []const u8) !void {
    return expectCloseRel(expected, actual, tol, 0.0, label);
}

fn expectCloseRel(expected: []const f32, actual: []const f32, atol: f32, rtol: f32, label: []const u8) !void {
    try std.testing.expectEqual(expected.len, actual.len);
    for (expected, actual, 0..) |e, a, idx| {
        if (!std.math.isFinite(a)) {
            std.debug.print("{s}: non-finite at [{d}]: expected={d}, actual={d}\n", .{ label, idx, e, a });
            return error.NonFiniteOutput;
        }
        const diff = @abs(e - a);
        const bound = atol + rtol * @abs(e);
        if (diff > bound) {
            std.debug.print("{s}: diff={d} (expected={d}, actual={d}) exceeded bound={d}\n", .{ label, diff, e, a, bound });
            return error.ToleranceExceeded;
        }
    }
}

const QuantBuffers = struct {
    w: metal.Buffer,
    scales: metal.Buffer,
    biases: metal.Buffer,

    fn alloc(ctx: metal.Context, rows: u32, cols: u32, w_byte_off: usize, seed: u32) !QuantBuffers {
        const w_bytes = @as(usize, rows) * (cols / 2);
        const groups = @as(usize, rows) * (cols / 32);
        const w = try ctx.alloc((w_byte_off + w_bytes + 3) / 4);
        errdefer w.deinit();
        const scales = try ctx.alloc((groups * 2 + 3) / 4);
        errdefer scales.deinit();
        const biases = try ctx.alloc((groups * 2 + 3) / 4);
        errdefer biases.deinit();
        fillPacked4(w, w_byte_off, w_bytes, seed);
        writeBf16(scales, 0, groups, seed +% 1, 0.25);
        writeBf16(biases, 0, groups, seed +% 2, 0.25);
        return .{ .w = w, .scales = scales, .biases = biases };
    }

    fn matrix(self: QuantBuffers, rows: u32, cols: u32, w_byte_off: usize) metal.Matrix {
        return .{
            .weight = self.w.address() + w_byte_off,
            .scales = self.scales.address(),
            .biases = self.biases.address(),
            .rows = rows,
            .cols = cols,
            .dtype = 2,
            .bits = 4,
            .group_size = 32,
            .scale_dtype = 2,
            .bias_dtype = 2,
            .reserved = 1,
        };
    }

    fn deinit(self: QuantBuffers) void {
        self.w.deinit();
        self.scales.deinit();
        self.biases.deinit();
    }
};

test "fast g32 qmatvec matches affine baseline across Flint widths and unaligned fallback" {
    const ctx = try metal.Context.initMatched(true);
    defer ctx.deinit();

    const Case = struct { rows: u32, cols: u32, offset: usize };
    const cases = [_]Case{
        .{ .rows = 11, .cols = 512, .offset = 0 },
        .{ .rows = 11, .cols = 512, .offset = 8 },
        .{ .rows = 9, .cols = 1024, .offset = 0 },
        .{ .rows = 13, .cols = 2048, .offset = 8 },
        .{ .rows = 7, .cols = 128, .offset = 0 },
        .{ .rows = 7, .cols = 512, .offset = 4 }, // falls back cleanly to affine path
    };
    const tiles = [_]u32{ 1, 2, 4 };
    const affine_names = [_][:0]const u8{ "staged_qmatvec_affine_t1", "staged_qmatvec_affine_t2", "staged_qmatvec_affine_t4" };
    const fast_names = [_][:0]const u8{ "staged_qmatvec_g32_t1", "staged_qmatvec_g32_t2", "staged_qmatvec_g32_t4" };

    for (cases, 0..) |c, ci| {
        const q = try QuantBuffers.alloc(ctx, c.rows, c.cols, c.offset, @intCast(100 + ci * 10));
        defer q.deinit();
        const x = try ctx.alloc(c.cols);
        defer x.deinit();
        fillFloats(x, @intCast(200 + ci), 0.75);
        const out_ref = try ctx.alloc(c.rows);
        defer out_ref.deinit();
        const out_fast = try ctx.alloc(c.rows);
        defer out_fast.deinit();

        for (tiles, 0..) |tile, ti| {
            @memset(out_ref.floats(), 0);
            @memset(out_fast.floats(), 0);
            const p: metal.Params = .{
                .offset = c.offset,
                .n = c.cols,
                .m = c.rows,
                .k = 32,
                .dtype = 2,
                .bits = 4,
                .scale_dtype = 2,
                .bias_dtype = 2,
            };
            const threads = ((@as(usize, c.rows) + tile - 1) / tile) * 32;
            try ctx.dispatch(affine_names[ti], &.{ q.w, q.scales, q.biases, x, out_ref }, p, threads, 128);
            try ctx.dispatch(fast_names[ti], &.{ q.w, q.scales, q.biases, x, out_fast }, p, threads, 128);
            try ctx.finish();
            try expectClose(out_ref.floats(), out_fast.floats(), 1e-4, "staged_qmatvec_g32");
        }
    }
}

test "fast g32 tight MoE gate_up matches affine reference for MoE and dense shapes" {
    const ctx = try metal.Context.initMatched(true);
    defer ctx.deinit();

    const cols: u32 = 2048;
    const routed: u32 = 6;
    const routed_rows: u32 = 512;
    const shared_rows: u32 = 1024;
    const stride: u32 = 1024;

    const x = try ctx.alloc(cols);
    defer x.deinit();
    fillFloats(x, 301, 0.5);

    const ids = try ctx.alloc(routed);
    defer ids.deinit();
    for (0..routed) |i| ids.structs(u32)[i] = @intCast(i);

    const act_ref = try ctx.alloc((routed + 1) * stride);
    defer act_ref.deinit();
    const act_fast = try ctx.alloc((routed + 1) * stride);
    defer act_fast.deinit();

    var qlist = std.ArrayList(QuantBuffers).empty;
    defer {
        for (qlist.items) |q| q.deinit();
        qlist.deinit(std.testing.allocator);
    }
    const experts = try ctx.alloc((routed + 1) * @sizeOf(metal.MLP) / 4);
    defer experts.deinit();
    const mlp_slice = experts.structs(metal.MLP);

    for (0..routed + 1) |i| {
        const r_rows: u32 = if (i < routed) routed_rows else shared_rows;
        const g = try QuantBuffers.alloc(ctx, r_rows, cols, 8, @intCast(400 + i * 3));
        try qlist.append(std.testing.allocator, g);
        const u = try QuantBuffers.alloc(ctx, r_rows, cols, 8, @intCast(500 + i * 3));
        try qlist.append(std.testing.allocator, u);
        mlp_slice[i] = .{
            .gate = g.matrix(r_rows, cols, 8),
            .up = u.matrix(r_rows, cols, 8),
            .down = std.mem.zeroes(metal.Matrix),
        };
    }

    try ctx.resident(x);
    for (qlist.items) |q| {
        try ctx.resident(q.w);
        try ctx.resident(q.scales);
        try ctx.resident(q.biases);
    }

    const tiles = [_]u32{ 1, 2, 4 };
    const ref_names = [_][:0]const u8{ "staged_gate_up_affine_t1", "staged_gate_up_affine_t2", "staged_gate_up_affine_t4" };
    const fast_names = [_][:0]const u8{ "staged_gate_up_g32_t1", "staged_gate_up_g32_t2", "staged_gate_up_g32_t4" };

    for (tiles, 0..) |tile, ti| {
        @memset(act_ref.floats(), -99.0);
        @memset(act_fast.floats(), -99.0);
        try ctx.dispatch(ref_names[ti], &.{ experts, x, ids, act_ref }, .{ .n = routed, .m = routed, .k = stride }, (@as(usize, routed) + 1) * ((stride + tile - 1) / tile) * 32, 128);
        const r_tiles = @as(usize, routed) * ((routed_rows + tile - 1) / tile);
        const s_tiles = (shared_rows + tile - 1) / tile;
        try ctx.dispatch(fast_names[ti], &.{ experts, x, ids, act_fast }, .{ .n = routed, .m = routed, .k = stride, .heads = routed_rows, .kv_heads = shared_rows }, (r_tiles + s_tiles) * 32, 128);
        try ctx.finish();

        for (0..routed + 1) |route| {
            const valid_rows = if (route < routed) routed_rows else shared_rows;
            const off = route * stride;
            try expectCloseRel(act_ref.floats()[off..][0..valid_rows], act_fast.floats()[off..][0..valid_rows], 5e-4, 1e-5, "staged_gate_up_g32");
        }
    }

    // Dense layer case: n = 0, m = 0, heads = 0, kv_heads = 256, k = 256.
    @memset(act_ref.floats(), 0);
    @memset(act_fast.floats(), 0);
    const dense_rows: u32 = 256;
    const gd = try QuantBuffers.alloc(ctx, dense_rows, cols, 0, 701);
    defer gd.deinit();
    const ud = try QuantBuffers.alloc(ctx, dense_rows, cols, 0, 702);
    defer ud.deinit();
    try ctx.resident(gd.w);
    try ctx.resident(gd.scales);
    try ctx.resident(gd.biases);
    try ctx.resident(ud.w);
    try ctx.resident(ud.scales);
    try ctx.resident(ud.biases);
    mlp_slice[0] = .{ .gate = gd.matrix(dense_rows, cols, 0), .up = ud.matrix(dense_rows, cols, 0), .down = std.mem.zeroes(metal.Matrix) };
    try ctx.dispatch("staged_gate_up_affine_t2", &.{ experts, x, ids, act_ref }, .{ .n = 0, .m = 0, .k = dense_rows }, ((dense_rows + 1) / 2) * 32, 128);
    try ctx.dispatch("staged_gate_up_g32_t2", &.{ experts, x, ids, act_fast }, .{ .n = 0, .m = 0, .k = dense_rows, .heads = 0, .kv_heads = dense_rows }, ((dense_rows + 1) / 2) * 32, 128);
    try ctx.finish();
    try expectCloseRel(act_ref.floats()[0..dense_rows], act_fast.floats()[0..dense_rows], 5e-4, 1e-5, "staged_gate_up_g32_dense");
}

test "fast g32 down_parallel + fused merge_rmsnorm, residual_norm_aligned_fast, and vec4 router match reference" {
    const ctx = try metal.Context.initMatched(true);
    defer ctx.deinit();

    const dim: u32 = 2048;
    const routed: u32 = 6;
    const stride: u32 = 1024;

    const act = try ctx.alloc((routed + 1) * stride);
    defer act.deinit();
    fillFloats(act, 801, 0.5);
    const ids = try ctx.alloc(routed);
    defer ids.deinit();
    for (0..routed) |i| ids.structs(u32)[i] = @intCast(i);
    const weights = try ctx.alloc(routed);
    defer weights.deinit();
    fillFloats(weights, 802, 0.25);

    const tmp_ref = try ctx.alloc((routed + 1) * dim);
    defer tmp_ref.deinit();
    const tmp_fast = try ctx.alloc((routed + 1) * dim);
    defer tmp_fast.deinit();

    const res_ref = try ctx.alloc(dim);
    defer res_ref.deinit();
    const res_fast = try ctx.alloc(dim);
    defer res_fast.deinit();
    fillFloats(res_ref, 803, 0.5);
    @memcpy(res_fast.floats(), res_ref.floats());

    const norm_w = try ctx.alloc(dim / 2);
    defer norm_w.deinit();
    writeBf16(norm_w, 0, dim, 804, 1.0);
    const out_ref = try ctx.alloc(dim);
    defer out_ref.deinit();
    const out_fast = try ctx.alloc(dim);
    defer out_fast.deinit();

    var qlist = std.ArrayList(QuantBuffers).empty;
    defer {
        for (qlist.items) |q| q.deinit();
        qlist.deinit(std.testing.allocator);
    }
    const experts = try ctx.alloc((routed + 1) * @sizeOf(metal.MLP) / 4);
    defer experts.deinit();
    const mlp_slice = experts.structs(metal.MLP);
    for (0..routed + 1) |i| {
        const d_cols: u32 = if (i < routed) 512 else 1024;
        const d = try QuantBuffers.alloc(ctx, dim, d_cols, 8, @intCast(900 + i));
        try qlist.append(std.testing.allocator, d);
        mlp_slice[i] = .{ .gate = std.mem.zeroes(metal.Matrix), .up = std.mem.zeroes(metal.Matrix), .down = d.matrix(dim, d_cols, 8) };
        try ctx.resident(d.w);
        try ctx.resident(d.scales);
        try ctx.resident(d.biases);
    }

    const down_threads = (@as(usize, routed) + 1) * (dim / 2) * 32;
    try ctx.dispatch("staged_down_parallel_t2", &.{ experts, act, ids, weights, tmp_ref }, .{ .n = routed, .m = routed, .k = stride, .dim = dim }, down_threads, 128);
    try ctx.dispatch("staged_down_merge", &.{ tmp_ref, weights, res_ref }, .{ .n = routed, .m = routed, .k = stride, .dim = dim }, dim, 128);
    try ctx.dispatch("rmsnorm_aligned", &.{ norm_w, res_ref, out_ref }, .{ .n = dim, .m = 1, .dtype = 2, .eps = 1e-6 }, 512, 512);

    try ctx.dispatch("staged_down_parallel_g32_t2", &.{ experts, act, ids, weights, tmp_fast }, .{ .n = routed, .m = routed, .k = stride, .dim = dim }, down_threads, 128);
    try ctx.dispatch("staged_down_merge_rmsnorm", &.{ tmp_fast, weights, res_fast, norm_w, out_fast }, .{ .n = routed, .dim = dim, .dtype = 2, .eps = 1e-6 }, 512, 512);
    try ctx.finish();

    try expectClose(res_ref.floats(), res_fast.floats(), 1e-4, "staged_down_merge_rmsnorm residual");
    try expectClose(out_ref.floats(), out_fast.floats(), 1e-4, "staged_down_merge_rmsnorm norm_out");

    // residual_norm_aligned_fast vs residual_norm_aligned
    const proj = try ctx.alloc(dim);
    defer proj.deinit();
    fillFloats(proj, 805, 0.5);
    fillFloats(res_ref, 806, 0.5);
    @memcpy(res_fast.floats(), res_ref.floats());
    try ctx.dispatch("residual_norm_aligned", &.{ norm_w, res_ref, proj, out_ref }, .{ .n = dim, .dtype = 2, .eps = 1e-6 }, 512, 512);
    try ctx.dispatch("residual_norm_aligned_fast", &.{ norm_w, res_fast, proj, out_fast }, .{ .n = dim, .dtype = 2, .eps = 1e-6 }, 512, 512);
    try ctx.finish();
    try expectClose(res_ref.floats(), res_fast.floats(), 1e-5, "residual_norm_aligned_fast residual");
    try expectClose(out_ref.floats(), out_fast.floats(), 1e-5, "residual_norm_aligned_fast out");

    // dense_matvec_router_bf16_vec4 (aligned + unaligned fallback)
    const router_m: u32 = 256;
    const router_n: u32 = 2048;
    const rw = try ctx.alloc((8 + @as(usize, router_m) * router_n * 2) / 4);
    defer rw.deinit();
    writeBf16(rw, 0, @as(usize, router_m) * router_n, 807, 0.25);
    const rx = try ctx.alloc(router_n);
    defer rx.deinit();
    fillFloats(rx, 808, 0.5);
    const rout_ref = try ctx.alloc(router_m);
    defer rout_ref.deinit();
    const rout_fast = try ctx.alloc(router_m);
    defer rout_fast.deinit();
    try ctx.dispatch("dense_matvec_router_bf16", &.{ rw, rx, rout_ref }, .{ .offset = 0, .m = router_m, .n = router_n, .dtype = 2 }, router_m * 32, 128);
    try ctx.dispatch("dense_matvec_router_bf16_vec4", &.{ rw, rx, rout_fast }, .{ .offset = 0, .m = router_m, .n = router_n, .dtype = 2 }, router_m * 32, 128);
    try ctx.finish();
    try expectClose(rout_ref.floats(), rout_fast.floats(), 1e-5, "dense_matvec_router_bf16_vec4");

    writeBf16(rw, 2, @as(usize, router_m) * router_n, 809, 0.25);
    try ctx.dispatch("dense_matvec_router_bf16", &.{ rw, rx, rout_ref }, .{ .offset = 2, .m = router_m, .n = router_n, .dtype = 2 }, router_m * 32, 128);
    try ctx.dispatch("dense_matvec_router_bf16_vec4", &.{ rw, rx, rout_fast }, .{ .offset = 2, .m = router_m, .n = router_n, .dtype = 2 }, router_m * 32, 128);
    try ctx.finish();
    try expectClose(rout_ref.floats(), rout_fast.floats(), 1e-5, "dense_matvec_router_bf16_vec4 fallback");
}

test "fast single-read GQA8 and GQA4 FP32 attention match MLX reference" {
    const ctx = try metal.Context.initMatched(true);
    defer ctx.deinit();

    const heads: u32 = 32;
    const kv_heads: u32 = 4;
    const dim: u32 = 128;

    const Case = struct { pos: u32, window: u32, capacity: u32, blocks: u32 };
    const cases = [_]Case{
        .{ .pos = 19, .window = 0, .capacity = 32, .blocks = 16 },
        .{ .pos = 600, .window = 513, .capacity = 513, .blocks = 16 },
        .{ .pos = 600, .window = 513, .capacity = 513, .blocks = 32 },
        .{ .pos = 1050, .window = 0, .capacity = 1200, .blocks = 64 },
        .{ .pos = 1050, .window = 0, .capacity = 1200, .blocks = 128 },
    };

    const q = try ctx.alloc(heads * dim);
    defer q.deinit();
    fillFloats(q, 1001, 0.5);
    const sink = try ctx.alloc(heads);
    defer sink.deinit();
    fillFloats(sink, 1002, 0.5);
    const out_ref = try ctx.alloc(heads * dim);
    defer out_ref.deinit();
    const out_fast = try ctx.alloc(heads * dim);
    defer out_fast.deinit();
    const states = try ctx.alloc(heads * 128 * plan.mlx_attention_state_stride);
    defer states.deinit();

    for (cases, 0..) |c, ci| {
        const keys = try ctx.alloc(@as(usize, c.capacity) * kv_heads * dim);
        defer keys.deinit();
        const values = try ctx.alloc(@as(usize, c.capacity) * kv_heads * dim);
        defer values.deinit();
        fillFloats(keys, @intCast(1100 + ci * 2), 0.35);
        fillFloats(values, @intCast(1101 + ci * 2), 0.35);

        const base_p: metal.Params = .{
            .pos = c.pos,
            .capacity = c.capacity,
            .heads = heads,
            .kv_heads = kv_heads,
            .dim = dim,
            .window = c.window,
            .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(dim))),
        };
        const len = if (c.window == 0) c.pos + 1 else @min(c.pos + 1, c.window);
        if (len >= 1024) {
            var sp = base_p;
            sp.k = 128;
            try ctx.dispatch("attention_mlx_split", &.{ q, keys, values, sink, states }, sp, @as(usize, kv_heads) * 128 * 256, 256);
            try ctx.dispatch("attention_mlx_merge", &.{ states, out_ref }, sp, @as(usize, heads) * 1024, 1024);
        } else {
            try ctx.dispatch("attention_mlx_single", &.{ q, keys, values, sink, out_ref }, base_p, @as(usize, heads) * 1024, 1024);
        }

        var fp = base_p;
        fp.k = c.blocks;
        try ctx.dispatch("attention_gqa8_split_fp32", &.{ q, keys, values, sink, states }, fp, @as(usize, kv_heads) * c.blocks * 32, 32);
        try ctx.dispatch("attention_gqa_merge_fast", &.{ states, out_fast }, fp, @as(usize, heads) * 128, 128);
        try ctx.finish();
        try expectClose(out_ref.floats(), out_fast.floats(), 1e-4, "attention_gqa8_split_fp32");

        try ctx.dispatch("attention_gqa4_split_fp32", &.{ q, keys, values, sink, states }, fp, @as(usize, kv_heads) * c.blocks * 64, 64);
        try ctx.dispatch("attention_gqa_merge_fast", &.{ states, out_fast }, fp, @as(usize, heads) * 128, 128);
        try ctx.finish();
        try expectClose(out_ref.floats(), out_fast.floats(), 1e-4, "attention_gqa4_split_fp32");

        try ctx.dispatch("attention_gqa2_split_fp32", &.{ q, keys, values, sink, states }, fp, @as(usize, kv_heads) * c.blocks * 128, 128);
        try ctx.dispatch("attention_gqa_merge_fast", &.{ states, out_fast }, fp, @as(usize, heads) * 128, 128);
        try ctx.finish();
        try expectClose(out_ref.floats(), out_fast.floats(), 1e-4, "attention_gqa2_split_fp32");
    }
}

test "concurrent split shared/routed MoE kernels and qk_rope_cache_aligned_fast match reference" {
    const ctx = try metal.Context.initMatched(true);
    defer ctx.deinit();

    // 1. qk_rope_cache_aligned_fast vs qk_rope_cache_aligned
    const heads: u32 = 32;
    const kv_heads: u32 = 4;
    const head_dim: u32 = 128;
    const cap: u32 = 64;
    const q_ref = try ctx.alloc(heads * head_dim);
    defer q_ref.deinit();
    const q_fast = try ctx.alloc(heads * head_dim);
    defer q_fast.deinit();
    fillFloats(q_ref, 1301, 0.5);
    @memcpy(q_fast.floats(), q_ref.floats());
    const k_ref = try ctx.alloc(kv_heads * head_dim);
    defer k_ref.deinit();
    const k_fast = try ctx.alloc(kv_heads * head_dim);
    defer k_fast.deinit();
    fillFloats(k_ref, 1302, 0.5);
    @memcpy(k_fast.floats(), k_ref.floats());
    const v = try ctx.alloc(kv_heads * head_dim);
    defer v.deinit();
    fillFloats(v, 1303, 0.5);
    const qw = try ctx.alloc(head_dim / 2);
    defer qw.deinit();
    writeBf16(qw, 0, head_dim, 1304, 1.0);
    const kw = try ctx.alloc(head_dim / 2);
    defer kw.deinit();
    writeBf16(kw, 0, head_dim, 1305, 1.0);
    const keys_ref = try ctx.alloc(cap * kv_heads * head_dim);
    defer keys_ref.deinit();
    const keys_fast = try ctx.alloc(cap * kv_heads * head_dim);
    defer keys_fast.deinit();
    @memset(keys_ref.floats(), 0);
    @memset(keys_fast.floats(), 0);
    const vals_ref = try ctx.alloc(cap * kv_heads * head_dim);
    defer vals_ref.deinit();
    const vals_fast = try ctx.alloc(cap * kv_heads * head_dim);
    defer vals_fast.deinit();
    @memset(vals_ref.floats(), 0);
    @memset(vals_fast.floats(), 0);

    const qp: metal.Params = .{
        .dtype = 2,
        .scale_dtype = 2,
        .heads = heads,
        .kv_heads = kv_heads,
        .dim = head_dim,
        .pos = 17,
        .capacity = cap,
        .eps = 1e-6,
        .theta = @log2(@as(f32, 1000000.0)),
        .bits = 1,
    };
    try ctx.dispatch("qk_rope_cache_aligned", &.{ q_ref, k_ref, v, qw, kw, keys_ref, vals_ref }, qp, @as(usize, heads + kv_heads) * 32, 32);
    try ctx.dispatch("qk_rope_cache_aligned_fast", &.{ q_fast, k_fast, v, qw, kw, keys_fast, vals_fast }, qp, @as(usize, heads + kv_heads) * 32, 128);
    try ctx.finish();
    try expectClose(q_ref.floats(), q_fast.floats(), 1e-5, "qk_rope_cache_aligned_fast q");
    try expectClose(k_ref.floats(), k_fast.floats(), 1e-5, "qk_rope_cache_aligned_fast k");
    try expectClose(keys_ref.floats(), keys_fast.floats(), 1e-5, "qk_rope_cache_aligned_fast keys");
    try expectClose(vals_ref.floats(), vals_fast.floats(), 1e-5, "qk_rope_cache_aligned_fast values");

    // 2. route_topk_fast (256 threads / 8 SIMDs) vs route_topk_cached reference
    const routed: u32 = 6;
    const experts: u32 = 256;
    const rlogits = try ctx.alloc(experts);
    defer rlogits.deinit();
    const bias = try ctx.alloc(experts);
    defer bias.deinit();
    fillFloats(rlogits, 1401, 1.5);
    fillFloats(bias, 1402, 0.05);
    const ids_ref = try ctx.alloc(routed);
    defer ids_ref.deinit();
    const ids_fast = try ctx.alloc(routed);
    defer ids_fast.deinit();
    const w_ref = try ctx.alloc(routed);
    defer w_ref.deinit();
    const w_fast = try ctx.alloc(routed);
    defer w_fast.deinit();
    const rerr_ref = try ctx.alloc(1);
    defer rerr_ref.deinit();
    const rerr_fast = try ctx.alloc(1);
    defer rerr_fast.deinit();
    rerr_ref.structs(u32)[0] = 0;
    rerr_fast.structs(u32)[0] = 0;

    try ctx.dispatch("route_topk_cached", &.{ rlogits, bias, ids_ref, w_ref, rerr_ref }, .{ .n = routed, .m = experts }, 32, 32);
    try ctx.dispatch("route_topk_fast", &.{ rlogits, bias, ids_fast, w_fast, rerr_fast }, .{ .n = routed, .m = experts }, 256, 256);
    try ctx.finish();
    try std.testing.expectEqual(@as(u32, 0), rerr_ref.structs(u32)[0]);
    try std.testing.expectEqual(@as(u32, 0), rerr_fast.structs(u32)[0]);
    try std.testing.expectEqualSlices(u32, ids_ref.structs(u32), ids_fast.structs(u32));
    try expectClose(w_ref.floats(), w_fast.floats(), 1e-6, "route_topk_fast random weights");

    // Cross-SIMD exact tie-breaks (experts across SIMDs 0, 1, 3, 4, 6, 7 tie at highest score).
    const rl = rlogits.floats();
    const bs = bias.floats();
    for (0..experts) |idx| {
        rl[idx] = -2.0;
        bs[idx] = 0.0;
    }
    const tied_ids = [_]usize{ 3, 35, 99, 131, 195, 227, 250 };
    for (tied_ids) |eid| {
        rl[eid] = 1.25;
        bs[eid] = 0.02;
    }
    try ctx.dispatch("route_topk_cached", &.{ rlogits, bias, ids_ref, w_ref, rerr_ref }, .{ .n = routed, .m = experts }, 32, 32);
    try ctx.dispatch("route_topk_fast", &.{ rlogits, bias, ids_fast, w_fast, rerr_fast }, .{ .n = routed, .m = experts }, 256, 256);
    try ctx.finish();
    try std.testing.expectEqual(@as(u32, 0), rerr_fast.structs(u32)[0]);
    try std.testing.expectEqualSlices(u32, ids_ref.structs(u32), ids_fast.structs(u32));
    try expectClose(w_ref.floats(), w_fast.floats(), 1e-6, "route_topk_fast tie weights");

    // Non-finite input flags error bit without crashing.
    rl[173] = std.math.nan(f32);
    rerr_fast.structs(u32)[0] = 0;
    try ctx.dispatch("route_topk_fast", &.{ rlogits, bias, ids_fast, w_fast, rerr_fast }, .{ .n = routed, .m = experts }, 256, 256);
    try ctx.finish();
    try std.testing.expect(rerr_fast.structs(u32)[0] != 0);
}
