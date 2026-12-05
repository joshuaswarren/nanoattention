//! Parakeet's use of the shared headless Metal bridge (src/metal.m,
//! unchanged): this file compiles the Parakeet kernel library and passes
//! its own parameter block. `metal.Context` methods (alloc, wrap, finish,
//! stats) apply to the context it opens.
const std = @import("std");
const builtin = @import("builtin");
const metal = @import("weights").metal;

fn libPath(env_name: [:0]const u8, fallback: [:0]const u8) [*:0]const u8 {
    return std.c.getenv(env_name.ptr) orelse fallback.ptr;
}

extern fn fm_open([*:0]const u8) ?*anyopaque;
extern fn fm_error() [*:0]const u8;
extern fn fm_dispatch(*anyopaque, [*:0]const u8, [*]const *anyopaque, usize, *const anyopaque, usize, usize, usize) c_int;

const source = @embedFile("kernels.metal");

/// Mirror of PK in kernels.metal.
pub const Params = extern struct {
    w: u64 = 0,
    s: u64 = 0,
    b: u64 = 0,
    bias: u64 = 0,
    beta: u64 = 0,
    rows: u32 = 0,
    x: u32 = 0,
    xs: u32 = 0,
    y: u32 = 0,
    ys: u32 = 0,
    n: u32 = 0,
    m: u32 = 0,
    flags: u32 = 0,
    z: u32 = 0,
    zs: u32 = 0,
    v: u32 = 0,
    vs: u32 = 0,
    heads: u32 = 0,
    dim: u32 = 0,
    scale: f32 = 0,
    eps: f32 = 0,
};

pub const flag_bias: u32 = 1;
pub const flag_silu: u32 = 2;
pub const flag_add: u32 = 4;
pub const flag_relu: u32 = 8;
pub const flag_scale: u32 = 16;

/// Dense linear tile dimensions. All linear kernels launch 128 threads.
pub const tile_rows = 32;
pub const tile_outputs = 64;
pub const tile_threads = 128;

/// Number of 8-row by 32-output register tiles for an affine Q8 projection.
pub fn q8Tiles(rows: u32, outputs: u32) usize {
    return @as(usize, (rows + 7) / 8) * (outputs / 32);
}

fn failure() error{MetalFailure} {
    std.debug.print("Metal: {s}\n", .{std.mem.span(fm_error())});
    return error.MetalFailure;
}

/// A context whose library is the Parakeet kernels.
pub fn open() !metal.Context {
    // Linux: fm_open takes the translated .m2vlib path, not MSL text.
    const handle = if (builtin.os.tag == .linux)
        fm_open(libPath("NANO_PARAKEET_M2VLIB", "./nano-parakeet.m2vlib"))
    else
        fm_open(source);
    return .{ .handle = handle orelse return failure() };
}

/// One launch of `threads` threads in groups of `group`; `buffers` are
/// bound at indices 0.., the parameter block at 8.
pub fn dispatch(ctx: metal.Context, kernel: [:0]const u8, buffers: []const metal.Buffer, p: *const Params, threads: usize, group: usize) !void {
    if (buffers.len > 8 or threads == 0) return error.InvalidDispatch;
    var handles: [8]*anyopaque = undefined;
    for (buffers, 0..) |buf, i| handles[i] = buf.handle;
    if (fm_dispatch(ctx.handle, kernel, &handles, buffers.len, p, @sizeOf(Params), threads, group) == 0) return failure();
}

test "the kernel library compiles and a launch writes the arena" {
    const ctx = try open();
    defer ctx.deinit();
    const arena = try ctx.alloc(64);
    defer arena.deinit();
    @memset(arena.floats(), -1);
    try dispatch(ctx, "pk_probe", &.{arena}, &.{ .rows = 8, .y = 16, .scale = 0.5 }, 32, 32);
    try ctx.finish();
    try std.testing.expectEqual(@as(f32, 3.5), arena.floats()[16 + 7]);
    try std.testing.expectEqual(@as(f32, -1), arena.floats()[16 + 8]);
}
