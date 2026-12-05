const std = @import("std");
const metal = @import("metal.zig");

test "packed INT4 group-64 vector matvec matches scalar affine reference with offsets" {
    try checkPacked(false, 64);
}

test "MLX-grouped packed INT4 matvec matches scalar affine reference" {
    try checkPacked(true, 64);
}

test "packed INT4 group-32 vector matvec matches scalar affine reference with offsets" {
    try checkPacked(false, 32);
}

test "MLX-grouped packed INT4 group-32 matvec matches scalar affine reference" {
    try checkPacked(true, 32);
}

fn checkPacked(matched: bool, group_size: u32) !void {
    const ctx = try metal.Context.initMatched(matched);
    defer ctx.deinit();
    const groups = 256 / group_size;
    const storage = try ctx.alloc(33); // 4-byte offset plus two 128-value INT4 rows.
    defer storage.deinit();
    const scales = try ctx.alloc(1 + groups);
    defer scales.deinit();
    const biases = try ctx.alloc(2 + groups);
    defer biases.deinit();
    const x = try ctx.alloc(128);
    defer x.deinit();
    const generic = try ctx.alloc(2);
    defer generic.deinit();
    const vector = try ctx.alloc(2);
    defer vector.deinit();
    @memset(storage.structs(u8), 0);
    for (scales.floats(), 0..) |*v, i| v.* = if (i == 0) 0 else @as(f32, @floatFromInt(i)) * 0.125;
    for (biases.floats(), 0..) |*v, i| v.* = if (i < 2) 0 else @as(f32, @floatFromInt(i % 5)) * 0.25 - 0.5;
    for (x.floats(), 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 11)) / 4 - 1;
    var expected: [2]f32 = .{ 0, 0 };
    for (0..256) |i| {
        const code: u8 = @intCast((i * 7 + 3) % 16);
        storage.structs(u8)[4 + i / 2] |= code << @as(u3, @intCast((i % 2) * 4));
        expected[i / 128] += (@as(f32, @floatFromInt(code)) * scales.floats()[1 + i / group_size] + biases.floats()[2 + i / group_size]) * x.floats()[i % 128];
    }
    const p: metal.Params = .{ .offset = 4, .scale_offset = 4, .bias_offset = 8, .n = 128, .m = 2, .k = group_size, .bits = 4, .dtype = 3 };
    try ctx.dispatch("qmatvec", &.{ storage, scales, biases, x, generic }, p, 64, 32);
    try ctx.dispatch(if (group_size == 32) "qmatvec4_g32" else "qmatvec4_g64", &.{ storage, scales, biases, x, vector }, p, 64, 32);
    try ctx.finish();
    for (expected, generic.floats(), vector.floats()) |ref, scalar, fast| {
        try std.testing.expectApproxEqAbs(ref, scalar, 2e-4);
        try std.testing.expectApproxEqAbs(ref, fast, 2e-4);
    }
}
