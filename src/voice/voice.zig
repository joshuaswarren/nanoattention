//! Whose voice this is: a speaker-embedding network (CAM++, 3D-Speaker's
//! `speech_campplus_sv_zh_en_16k-common_advanced`) on the host. A clip of
//! speech in, 192 numbers of length one out; two clips of one voice point
//! the same way (`cosine` near 1), two voices do not.
//!
//!   const voice = @import("voice");
//!   try voice.convert(gpa, io, "campplus.onnx", "checkpoint/");   // once
//!   const e = try voice.Embedder.load(gpa, io, "checkpoint/");
//!   defer e.deinit();
//!   const a = try e.embed(gpa, clip_a);   // 16 kHz, one channel, half a second or more
//!   const b = try e.embed(gpa, clip_b);
//!   if (voice.cosine(&a, &b) > 0.5) ... // probably the same person
//!
//! The network is small (7 million weights) and runs on the CPU: its
//! convolutions as matrix products (Accelerate), a few tens of
//! milliseconds a clip. The checkpoint is `config.json` (the graph) and
//! `model.safetensors`, converted once from the published ONNX file.
const std = @import("std");
const graph = @import("graph.zig");
const onnx = @import("onnx.zig");
const fbank = @import("fbank.zig");

pub const sample_rate = fbank.sample_rate;
/// The numbers in an embedding.
pub const dim = 192;
pub const Embedding = [dim]f32;

/// The least a clip can be, and how much of a longer one is listened to at
/// once: three seconds, at the start, the middle and the end.
pub const min_samples = sample_rate / 2;
const window_frames = 300;

/// Re-containers the published ONNX file as a checkpoint folder.
pub fn convert(gpa: std.mem.Allocator, io: std.Io, onnx_path: []const u8, out_dir: []const u8) !void {
    return onnx.convert(gpa, io, onnx_path, out_dir, "campplus");
}

pub const Embedder = struct {
    gpa: std.mem.Allocator,
    program: graph.Program,
    bank: fbank.Bank,

    pub fn load(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !*Embedder {
        const e = try gpa.create(Embedder);
        errdefer gpa.destroy(e);
        e.* = .{ .gpa = gpa, .program = try graph.Program.load(gpa, io, dir), .bank = fbank.Bank.init() };
        return e;
    }

    pub fn deinit(e: *Embedder) void {
        const gpa = e.gpa;
        e.program.deinit(gpa);
        gpa.destroy(e);
    }

    /// The voice in `pcm` (16 kHz, one channel, `min_samples` or more).
    pub fn embed(e: *const Embedder, gpa: std.mem.Allocator, pcm: []const f32) !Embedding {
        if (pcm.len < min_samples) return error.TooShort;
        const features = try e.bank.compute(gpa, pcm);
        defer gpa.free(features);
        const frames = features.len / fbank.bins;
        var sum: [dim]f64 = @splat(0);
        const crops: usize = if (frames <= window_frames) 1 else 3;
        for (0..crops) |k| {
            const from = if (crops == 1) 0 else (frames - window_frames) * k / (crops - 1);
            const count: usize = @min(frames, window_frames);
            const out = try e.program.run(gpa, &.{ 1, count, fbank.bins }, features[from * fbank.bins ..][0 .. count * fbank.bins]);
            defer gpa.free(out);
            if (out.len != dim) return error.BadCheckpoint;
            var norm: f64 = 0;
            for (out) |x| norm += @as(f64, x) * x;
            norm = @sqrt(@max(norm, 1e-12));
            for (&sum, out) |*s, x| s.* += x / norm;
        }
        var norm: f64 = 0;
        for (sum) |x| norm += x * x;
        norm = @sqrt(@max(norm, 1e-12));
        var result: Embedding = undefined;
        for (&result, sum) |*r, x| r.* = @floatCast(x / norm);
        return result;
    }

    /// The network on features already made (`frames` rows of 80): for tests.
    pub fn forward(e: *const Embedder, gpa: std.mem.Allocator, frames: usize, features: []const f32) ![]f32 {
        return e.program.run(gpa, &.{ 1, frames, fbank.bins }, features);
    }
};

/// How alike two voices are, -1 to 1.
pub fn cosine(a: *const Embedding, b: *const Embedding) f32 {
    var dot: f64 = 0;
    for (a, b) |x, y| dot += @as(f64, x) * y;
    return @floatCast(dot);
}

test {
    _ = graph;
    _ = onnx;
    _ = fbank;
}

test "the network agrees with a reference run of the published graph (VOICE_TEST_ONNX, VOICE_TEST_REF)" {
    // VOICE_TEST_ONNX: the published .onnx. VOICE_TEST_REF: a folder with
    // x200.f32 (features, a frame a row of 80) and e200.f32 (the embedding a
    // reference implementation of the same graph gave), and likewise x347, e347.
    const model = std.c.getenv("VOICE_TEST_ONNX") orelse return error.SkipZigTest;
    const ref = std.c.getenv("VOICE_TEST_REF") orelse return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(dir);
    try convert(gpa, io, std.mem.span(model), dir);
    const e = try Embedder.load(gpa, io, dir);
    defer e.deinit();
    for ([_]usize{ 200, 347 }) |frames| {
        var buf: [1024]u8 = undefined;
        const x_bytes = try std.Io.Dir.cwd().readFileAlloc(io, try std.fmt.bufPrint(&buf, "{s}/x{d}.f32", .{ std.mem.span(ref), frames }), gpa, .limited(1 << 24));
        defer gpa.free(x_bytes);
        const want_bytes = try std.Io.Dir.cwd().readFileAlloc(io, try std.fmt.bufPrint(&buf, "{s}/e{d}.f32", .{ std.mem.span(ref), frames }), gpa, .limited(1 << 20));
        defer gpa.free(want_bytes);
        const x = try gpa.alloc(f32, x_bytes.len / 4);
        defer gpa.free(x);
        @memcpy(std.mem.sliceAsBytes(x), x_bytes);
        const want = try gpa.alloc(f32, want_bytes.len / 4);
        defer gpa.free(want);
        @memcpy(std.mem.sliceAsBytes(want), want_bytes);
        const got = try e.forward(gpa, x.len / fbank.bins, x);
        defer gpa.free(got);
        try std.testing.expectEqual(want.len, got.len);
        var worst: f32 = 0;
        for (want, got) |a, b| worst = @max(worst, @abs(a - b));
        if (std.c.getenv("VOICE_TEST_SHOW") != null) std.debug.print("{d} frames: largest difference {e}\n", .{ x.len / fbank.bins, worst });
        try std.testing.expect(worst < 2e-3);
    }
    // A clip longer than one window (three are listened to), and one too short.
    const pcm = try gpa.alloc(f32, sample_rate * 5);
    defer gpa.free(pcm);
    var seed: u32 = 7;
    for (pcm, 0..) |*s, i| {
        seed = seed *% 1664525 +% 1013904223;
        const t = @as(f32, @floatFromInt(i)) / sample_rate;
        s.* = (@as(f32, @floatFromInt(seed >> 8)) / (1 << 24) - 0.5) * 0.2 * (1 + @sin(2 * std.math.pi * 4 * t));
    }
    const whole = try e.embed(gpa, pcm);
    try std.testing.expectApproxEqAbs(@as(f32, 1), cosine(&whole, &whole), 1e-4);
    const again = try e.embed(gpa, pcm[0 .. sample_rate * 2]);
    try std.testing.expect(cosine(&whole, &again) > 0.5);
    try std.testing.expectError(error.TooShort, e.embed(gpa, pcm[0 .. min_samples - 1]));
}
