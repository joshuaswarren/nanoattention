//! Reading an ONNX file, as far as a checkpoint needs: the graph's nodes
//! with their attributes, and the tensors stored in it. ONNX is protobuf;
//! this reads the wire format directly (varints, length-delimited fields)
//! and only the fields used here. `convert` re-containers a model as this
//! repository keeps them: `config.json` with the graph, `model.safetensors`
//! with the weights.
const std = @import("std");

pub const Tensor = struct {
    name: []const u8 = "",
    /// ONNX's data types: 1 is float32, 7 is int64.
    dtype: u32 = 0,
    dims: []const i64 = &.{},
    /// Little-endian values, when stored raw; else `floats` or `ints`.
    raw: []const u8 = "",
    floats: []const f32 = &.{},
    ints: []const i64 = &.{},
};

pub const Attribute = struct {
    name: []const u8 = "",
    i: ?i64 = null,
    f: ?f32 = null,
    ints: []const i64 = &.{},
    tensor: ?Tensor = null,
};

pub const Node = struct {
    op: []const u8 = "",
    inputs: []const []const u8 = &.{},
    outputs: []const []const u8 = &.{},
    attributes: []const Attribute = &.{},
};

pub const Graph = struct {
    nodes: []const Node,
    initializers: []const Tensor,
    inputs: []const []const u8,
    outputs: []const []const u8,
};

const Field = struct { number: u32, wire: u3, value: u64 = 0, bytes: []const u8 = "" };

const Reader = struct {
    bytes: []const u8,
    at: usize = 0,

    fn varint(r: *Reader) !u64 {
        var value: u64 = 0;
        var shift: u7 = 0;
        while (true) {
            if (r.at >= r.bytes.len or shift > 63) return error.BadOnnx;
            const b = r.bytes[r.at];
            r.at += 1;
            value |= @as(u64, b & 0x7f) << @intCast(shift);
            if (b < 0x80) return value;
            shift += 7;
        }
    }

    fn next(r: *Reader) !?Field {
        if (r.at >= r.bytes.len) return null;
        const key = try r.varint();
        var f: Field = .{ .number = @intCast(key >> 3), .wire = @intCast(key & 7) };
        switch (f.wire) {
            0 => f.value = try r.varint(),
            1, 5 => {
                const n: usize = if (f.wire == 1) 8 else 4;
                if (r.at + n > r.bytes.len) return error.BadOnnx;
                f.bytes = r.bytes[r.at..][0..n];
                r.at += n;
            },
            2 => {
                const n = std.math.cast(usize, try r.varint()) orelse return error.BadOnnx;
                if (n > r.bytes.len - r.at) return error.BadOnnx;
                f.bytes = r.bytes[r.at..][0..n];
                r.at += n;
            },
            else => return error.BadOnnx,
        }
        return f;
    }
};

/// Integers of a repeated field: one a field, or packed into one.
fn addInts(a: std.mem.Allocator, list: *std.ArrayList(i64), f: Field) !void {
    if (f.wire == 0) return list.append(a, @bitCast(f.value));
    var r: Reader = .{ .bytes = f.bytes };
    while (r.at < r.bytes.len) try list.append(a, @bitCast(try r.varint()));
}

fn addFloats(a: std.mem.Allocator, list: *std.ArrayList(f32), f: Field) !void {
    var at: usize = 0;
    while (at + 4 <= f.bytes.len) : (at += 4) try list.append(a, @bitCast(std.mem.readInt(u32, f.bytes[at..][0..4], .little)));
}

fn tensor(a: std.mem.Allocator, bytes: []const u8) !Tensor {
    var t: Tensor = .{};
    var dims: std.ArrayList(i64) = .empty;
    var floats: std.ArrayList(f32) = .empty;
    var ints: std.ArrayList(i64) = .empty;
    var r: Reader = .{ .bytes = bytes };
    while (try r.next()) |f| switch (f.number) {
        1 => try addInts(a, &dims, f),
        2 => t.dtype = @intCast(f.value),
        4 => try addFloats(a, &floats, f),
        7 => try addInts(a, &ints, f),
        8 => t.name = f.bytes,
        9 => t.raw = f.bytes,
        else => {},
    };
    t.dims = dims.items;
    t.floats = floats.items;
    t.ints = ints.items;
    return t;
}

fn attribute(a: std.mem.Allocator, bytes: []const u8) !Attribute {
    var x: Attribute = .{};
    var ints: std.ArrayList(i64) = .empty;
    var r: Reader = .{ .bytes = bytes };
    while (try r.next()) |f| switch (f.number) {
        1 => x.name = f.bytes,
        2 => x.f = @bitCast(std.mem.readInt(u32, f.bytes[0..4], .little)),
        3 => x.i = @bitCast(f.value),
        5 => x.tensor = try tensor(a, f.bytes),
        8 => try addInts(a, &ints, f),
        else => {},
    };
    x.ints = ints.items;
    return x;
}

fn node(a: std.mem.Allocator, bytes: []const u8) !Node {
    var n: Node = .{};
    var inputs: std.ArrayList([]const u8) = .empty;
    var outputs: std.ArrayList([]const u8) = .empty;
    var attributes: std.ArrayList(Attribute) = .empty;
    var r: Reader = .{ .bytes = bytes };
    while (try r.next()) |f| switch (f.number) {
        1 => try inputs.append(a, f.bytes),
        2 => try outputs.append(a, f.bytes),
        4 => n.op = f.bytes,
        5 => try attributes.append(a, try attribute(a, f.bytes)),
        else => {},
    };
    n.inputs = inputs.items;
    n.outputs = outputs.items;
    n.attributes = attributes.items;
    return n;
}

/// A value's name (ValueInfoProto.name).
fn named(bytes: []const u8) ![]const u8 {
    var r: Reader = .{ .bytes = bytes };
    while (try r.next()) |f| if (f.number == 1) return f.bytes;
    return "";
}

/// The graph in `file` (a whole .onnx). Everything points into `file` or
/// is allocated in `a`, an arena.
pub fn parse(a: std.mem.Allocator, file: []const u8) !Graph {
    var model: Reader = .{ .bytes = file };
    const graph = while (try model.next()) |f| {
        if (f.number == 7 and f.wire == 2) break f.bytes;
    } else return error.BadOnnx;
    var nodes: std.ArrayList(Node) = .empty;
    var initializers: std.ArrayList(Tensor) = .empty;
    var inputs: std.ArrayList([]const u8) = .empty;
    var outputs: std.ArrayList([]const u8) = .empty;
    var r: Reader = .{ .bytes = graph };
    while (try r.next()) |f| switch (f.number) {
        1 => try nodes.append(a, try node(a, f.bytes)),
        5 => try initializers.append(a, try tensor(a, f.bytes)),
        11 => try inputs.append(a, try named(f.bytes)),
        12 => try outputs.append(a, try named(f.bytes)),
        else => {},
    };
    return .{ .nodes = nodes.items, .initializers = initializers.items, .inputs = inputs.items, .outputs = outputs.items };
}

/// A float tensor's values as bytes, however the file stores them.
fn floatBytes(a: std.mem.Allocator, t: Tensor) ![]const u8 {
    if (t.raw.len > 0 or t.floats.len == 0) return t.raw;
    const out = try a.alloc(u8, t.floats.len * 4);
    for (t.floats, 0..) |v, i| std.mem.writeInt(u32, out[i * 4 ..][0..4], @bitCast(v), .little);
    return out;
}

fn intValues(a: std.mem.Allocator, t: Tensor) ![]const i64 {
    if (t.ints.len > 0 or t.raw.len == 0) return t.ints;
    const out = try a.alloc(i64, t.raw.len / 8);
    for (out, 0..) |*v, i| v.* = @bitCast(std.mem.readInt(u64, t.raw[i * 8 ..][0..8], .little));
    return out;
}

/// Writes OUT_DIR/config.json (the graph: every node, its inputs, output
/// and attributes; whole-number constants in place) and
/// OUT_DIR/model.safetensors (every float tensor, by the name the graph
/// uses) from the ONNX file at `onnx_path`. `kind` is recorded as the
/// config's model_type.
pub fn convert(gpa: std.mem.Allocator, io: std.Io, onnx_path: []const u8, out_dir: []const u8, kind: []const u8) !void {
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const file = try std.Io.Dir.cwd().readFileAlloc(io, onnx_path, a, .limited(1 << 30));
    const g = try parse(a, file);
    if (g.inputs.len == 0 or g.outputs.len != 1) return error.UnsupportedGraph;

    const Stored = struct { name: []const u8, dims: []const i64, bytes: []const u8 };
    var stored: std.ArrayList(Stored) = .empty;
    var seen: std.StringHashMapUnmanaged(void) = .empty;
    for (g.initializers) |t| {
        if (t.dtype != 1) return error.UnsupportedTensor;
        try seen.put(a, t.name, {});
        try stored.append(a, .{ .name = t.name, .dims = t.dims, .bytes = try floatBytes(a, t) });
    }
    // The input the caller feeds: the one that is not a stored tensor.
    const input = for (g.inputs) |name| {
        if (!seen.contains(name)) break name;
    } else return error.UnsupportedGraph;

    var config: std.Io.Writer.Allocating = .init(a);
    const c = &config.writer;
    try c.print("{{\"model_type\":{f},\"input\":{f},\"output\":{f},\"nodes\":[\n", .{ std.json.fmt(kind, .{}), std.json.fmt(input, .{}), std.json.fmt(g.outputs[0], .{}) });
    for (g.nodes, 0..) |n, index| {
        if (n.outputs.len != 1) return error.UnsupportedGraph;
        if (index > 0) try c.writeAll(",\n");
        try c.print("{{\"op\":{f},\"out\":{f},\"in\":[", .{ std.json.fmt(n.op, .{}), std.json.fmt(n.outputs[0], .{}) });
        for (n.inputs, 0..) |name, i| try c.print("{s}{f}", .{ if (i == 0) "" else ",", std.json.fmt(name, .{}) });
        try c.writeByte(']');
        for (n.attributes) |x| {
            if (x.tensor) |t| {
                // A constant: whole numbers stay here, floats go with the weights.
                try c.writeAll(",\"shape\":[");
                for (t.dims, 0..) |d, i| try c.print("{s}{d}", .{ if (i == 0) "" else ",", d });
                try c.writeByte(']');
                if (t.dtype == 7) {
                    try c.writeAll(",\"value\":[");
                    for (try intValues(a, t), 0..) |v, i| try c.print("{s}{d}", .{ if (i == 0) "" else ",", v });
                    try c.writeByte(']');
                } else if (t.dtype == 1) {
                    try c.writeAll(",\"stored\":true");
                    try stored.append(a, .{ .name = n.outputs[0], .dims = t.dims, .bytes = try floatBytes(a, t) });
                } else return error.UnsupportedTensor;
            } else if (x.ints.len > 0) {
                try c.print(",{f}:[", .{std.json.fmt(x.name, .{})});
                for (x.ints, 0..) |v, i| try c.print("{s}{d}", .{ if (i == 0) "" else ",", v });
                try c.writeByte(']');
            } else if (x.i) |v| {
                try c.print(",{f}:{d}", .{ std.json.fmt(x.name, .{}), v });
            } else if (x.f) |v| {
                try c.print(",{f}:{e}", .{ std.json.fmt(x.name, .{}), v });
            }
        }
        try c.writeByte('}');
    }
    try c.writeAll("\n]}\n");

    // The safetensors header: every tensor on a word boundary.
    var header: std.Io.Writer.Allocating = .init(a);
    const h = &header.writer;
    try h.writeByte('{');
    var at: u64 = 0;
    for (stored.items) |t| {
        var count: u64 = 1;
        for (t.dims) |d| count *= @intCast(d);
        if (count * 4 != t.bytes.len) return error.UnsupportedTensor;
        try h.print("{f}:{{\"dtype\":\"F32\",\"shape\":[", .{std.json.fmt(t.name, .{})});
        for (t.dims, 0..) |d, i| try h.print("{s}{d}", .{ if (i == 0) "" else ",", d });
        try h.print("],\"data_offsets\":[{d},{d}]}},", .{ at, at + t.bytes.len });
        at += t.bytes.len;
    }
    try h.print("\"__metadata__\":{{\"format\":\"pt\",\"converter\":\"nanoattention src/voice/onnx.zig\"}}}}", .{});
    while ((8 + header.written().len) % 64 != 0) try h.writeByte(' ');

    try std.Io.Dir.cwd().createDirPath(io, out_dir);
    const weights = try std.fs.path.join(a, &.{ out_dir, "model.safetensors" });
    {
        const out = try std.Io.Dir.cwd().createFile(io, weights, .{});
        defer out.close(io);
        const buf = try a.alloc(u8, 1 << 20);
        var fw = out.writer(io, buf);
        const o = &fw.interface;
        try o.writeInt(u64, header.written().len, .little);
        try o.writeAll(header.written());
        for (stored.items) |t| try o.writeAll(t.bytes);
        try o.flush();
    }
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = try std.fs.path.join(a, &.{ out_dir, "config.json" }), .data = config.written() });
}

test "a varint, a packed field and a tensor are read from the wire" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    // TensorProto { dims: [2, 3] (packed), data_type: 7, name: "k", int64_data: [300, -1] }
    const bytes = [_]u8{ 0x0a, 0x02, 0x02, 0x03, 0x10, 0x07, 0x42, 0x01, 'k', 0x3a, 0x0c, 0xac, 0x02, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x01 };
    const t = try tensor(a, &bytes);
    try std.testing.expectEqualSlices(i64, &.{ 2, 3 }, t.dims);
    try std.testing.expectEqual(@as(u32, 7), t.dtype);
    try std.testing.expectEqualStrings("k", t.name);
    try std.testing.expectEqualSlices(i64, &.{ 300, -1 }, t.ints);
    try std.testing.expectError(error.BadOnnx, tensor(a, &.{ 0x0a, 0x05, 0x01 }));
}
