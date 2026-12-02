//! voice: the speaker-embedding engine from the command line.
//!
//!   voice convert MODEL.onnx CHECKPOINT      once: config.json + model.safetensors
//!   voice compare CHECKPOINT A.wav B.wav...  how alike the voices in the clips are
const std = @import("std");
const voice = @import("voice");
const wav = @import("parakeet").wav;

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len == 4 and std.mem.eql(u8, args[1], "convert")) {
        return voice.convert(gpa, io, args[2], args[3]);
    }
    if (args.len >= 5 and std.mem.eql(u8, args[1], "compare")) {
        const e = try voice.Embedder.load(gpa, io, args[2]);
        defer e.deinit();
        const clips = args[3..];
        const found = try gpa.alloc(voice.Embedding, clips.len);
        defer gpa.free(found);
        var seconds: f64 = 0;
        for (clips, found) |path, *slot| {
            const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(1 << 30));
            defer gpa.free(bytes);
            const pcm = try wav.decode(gpa, bytes);
            defer gpa.free(pcm);
            const began = std.Io.Clock.awake.now(io);
            slot.* = try e.embed(gpa, pcm);
            seconds += @as(f64, @floatFromInt(began.durationTo(std.Io.Clock.awake.now(io)).toMilliseconds())) / 1000;
        }
        var buf: [4096]u8 = undefined;
        var stdout = std.Io.File.stdout().writerStreaming(io, &buf);
        const o = &stdout.interface;
        for (clips, 0..) |a, i| for (clips[i + 1 ..], i + 1..) |b, j| {
            try o.print("{d:.3}  {s}  {s}\n", .{ voice.cosine(&found[i], &found[j]), std.fs.path.basename(a), std.fs.path.basename(b) });
        };
        try o.print("{d} clips embedded in {d:.2} s\n", .{ clips.len, seconds });
        return o.flush();
    }
    std.debug.print("usage: voice convert MODEL.onnx CHECKPOINT\n       voice compare CHECKPOINT A.wav B.wav [C.wav...]\n", .{});
    std.process.exit(2);
}
