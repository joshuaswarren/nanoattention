//! Running a converted ONNX graph on the host: the handful of operations a
//! speaker-embedding network is made of (convolutions, batch norms, the
//! arithmetic between them) and the shape arithmetic an exporter leaves
//! around them. Convolutions are a matrix product over gathered columns
//! (Accelerate's sgemm); everything else is a loop. A value lives until
//! the last node that reads it has run.
const std = @import("std");
const st = @import("weights").st;

extern fn cblas_sgemm(order: c_int, ta: c_int, tb: c_int, m: c_int, n: c_int, k: c_int, alpha: f32, a: [*]const f32, lda: c_int, b: [*]const f32, ldb: c_int, beta: f32, c: [*]f32, ldc: c_int) void;

/// A tensor: floats, or whole numbers (shapes, indices, truth as 0 and 1).
pub const Value = struct {
    shape: []const usize = &.{},
    f: []f32 = &.{},
    i: []i64 = &.{},
    whole: bool = false,
    /// A constant of the program's: not freed with the values of a run.
    kept: bool = false,

    fn count(v: Value) usize {
        var n: usize = 1;
        for (v.shape) |d| n *= d;
        return n;
    }

    fn free(v: Value, gpa: std.mem.Allocator) void {
        if (v.kept) return;
        gpa.free(v.shape);
        gpa.free(v.f);
        gpa.free(v.i);
    }
};

const Op = enum { Constant, Transpose, Unsqueeze, Squeeze, Reshape, Conv, Relu, Sigmoid, Sqrt, Add, Sub, Mul, Div, Shape, Gather, Concat, BatchNormalization, ReduceMean, ReduceProd, AveragePool, ConstantOfShape, Equal, Where, Expand, Slice, Cast };

const none = std.math.maxInt(u32);

const Node = struct {
    op: Op,
    inputs: []const u32,
    output: u32,
    axis: i64 = 0,
    keepdims: bool = true,
    ceil: bool = false,
    epsilon: f32 = 1e-5,
    ints: []const i64 = &.{}, // perm, or axes
    strides: []const i64 = &.{},
    pads: []const i64 = &.{},
    dilations: []const i64 = &.{},
    kernel: []const i64 = &.{},
    fill: i64 = 0,
};

pub const Program = struct {
    arena: std.heap.ArenaAllocator,
    /// The weights' file, whole: stored tensors point into it.
    file: []align(64) u8,
    nodes: []Node,
    /// By value: what is known before a run (weights, constants).
    constants: []?Value,
    /// By value: the last node to read it.
    last_use: []u32,
    input: u32,
    output: u32,

    pub fn deinit(p: *Program, gpa: std.mem.Allocator) void {
        gpa.free(p.file);
        p.arena.deinit();
    }

    /// Reads DIR/config.json and DIR/model.safetensors.
    pub fn load(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !Program {
        var arena: std.heap.ArenaAllocator = .init(gpa);
        errdefer arena.deinit();
        const a = arena.allocator();
        const weights_path = try std.fs.path.join(a, &.{ dir, "model.safetensors" });
        const file = try std.Io.Dir.cwd().readFileAllocOptions(io, weights_path, gpa, .limited(1 << 30), .@"64", null);
        errdefer gpa.free(file);
        var header = try st.Header.parse(gpa, file);
        defer header.deinit();

        const config_bytes = try std.Io.Dir.cwd().readFileAlloc(io, try std.fs.path.join(a, &.{ dir, "config.json" }), a, .limited(64 << 20));
        const config = (try std.json.parseFromSliceLeaky(std.json.Value, a, config_bytes, .{})).object;
        const listed = (config.get("nodes") orelse return error.BadConfig).array.items;

        var ids: std.StringHashMapUnmanaged(u32) = .empty;
        var constants: std.ArrayList(?Value) = .empty;
        const Names = struct {
            fn id(names: *std.StringHashMapUnmanaged(u32), list: *std.ArrayList(?Value), al: std.mem.Allocator, name: []const u8) !u32 {
                if (name.len == 0) return none;
                const got = try names.getOrPut(al, name);
                if (!got.found_existing) {
                    got.value_ptr.* = @intCast(list.items.len);
                    try list.append(al, null);
                }
                return got.value_ptr.*;
            }
        };
        const stored = struct {
            fn get(h: *const st.Header, bytes: []align(64) u8, al: std.mem.Allocator, name: []const u8) !Value {
                const t = h.get(name) orelse return error.MissingTensor;
                if (t.dtype != .f32 or t.offset % 4 != 0) return error.UnsupportedTensor;
                const data: []f32 = @alignCast(std.mem.bytesAsSlice(f32, bytes[t.offset..][0..t.len]));
                return .{ .shape = try al.dupe(usize, t.shape), .f = data, .kept = true };
            }
        }.get;

        var nodes: std.ArrayList(Node) = .empty;
        for (listed) |item| {
            const o = item.object;
            const op = std.meta.stringToEnum(Op, o.get("op").?.string) orelse return error.UnsupportedOperation;
            var n: Node = .{ .op = op, .inputs = &.{}, .output = try Names.id(&ids, &constants, a, o.get("out").?.string) };
            const ins = o.get("in").?.array.items;
            const inputs = try a.alloc(u32, ins.len);
            for (ins, inputs) |name, *slot| {
                slot.* = try Names.id(&ids, &constants, a, name.string);
                // A weight: read once, by the first node that names it.
                if (slot.* != none and constants.items[slot.*] == null and header.get(name.string) != null)
                    constants.items[slot.*] = try stored(&header, file, a, name.string);
            }
            n.inputs = inputs;
            if (o.get("axis")) |v| n.axis = v.integer;
            if (o.get("keepdims")) |v| n.keepdims = v.integer != 0;
            if (o.get("ceil_mode")) |v| n.ceil = v.integer != 0;
            if (o.get("epsilon")) |v| n.epsilon = switch (v) {
                .float => |x| @floatCast(x),
                .integer => |x| @floatFromInt(x),
                else => return error.BadConfig,
            };
            inline for (.{ "perm", "axes", "strides", "pads", "dilations", "kernel_shape" }, .{ "ints", "ints", "strides", "pads", "dilations", "kernel" }) |key, field| {
                if (o.get(key)) |v| {
                    const list = try a.alloc(i64, v.array.items.len);
                    for (v.array.items, list) |x, *slot| slot.* = x.integer;
                    @field(n, field) = list;
                }
            }
            if (op == .Constant or op == .ConstantOfShape) {
                const shape_json = (o.get("shape") orelse return error.BadConfig).array.items;
                const shape = try a.alloc(usize, shape_json.len);
                for (shape_json, shape) |x, *slot| slot.* = @intCast(x.integer);
                if (o.get("value")) |v| {
                    const values = try a.alloc(i64, v.array.items.len);
                    for (v.array.items, values) |x, *slot| slot.* = x.integer;
                    if (op == .Constant) constants.items[n.output] = .{ .shape = shape, .i = values, .whole = true, .kept = true } else n.fill = values[0];
                } else if (op == .Constant) {
                    constants.items[n.output] = try stored(&header, file, a, o.get("out").?.string);
                } else return error.UnsupportedOperation;
                if (op == .Constant) continue;
            }
            try nodes.append(a, n);
        }
        const last_use = try a.alloc(u32, constants.items.len);
        @memset(last_use, 0);
        for (nodes.items, 0..) |n, at| for (n.inputs) |id| {
            if (id != none) last_use[id] = @intCast(at);
        };
        const input = ids.get(config.get("input").?.string) orelse return error.BadConfig;
        const output = ids.get(config.get("output").?.string) orelse return error.BadConfig;
        last_use[output] = none;
        return .{ .arena = arena, .file = file, .nodes = nodes.items, .constants = constants.items, .last_use = last_use, .input = input, .output = output };
    }

    /// The graph's output for `input` (floats of `shape`). The caller frees it.
    pub fn run(p: *const Program, gpa: std.mem.Allocator, shape: []const usize, input: []const f32) ![]f32 {
        const values = try gpa.alloc(?Value, p.constants.len);
        defer gpa.free(values);
        @memcpy(values, p.constants);
        defer for (values) |v| if (v) |x| x.free(gpa);
        values[p.input] = .{ .shape = try gpa.dupe(usize, shape), .f = try gpa.dupe(f32, input) };
        for (p.nodes, 0..) |n, at| {
            var in: [8]Value = undefined;
            for (n.inputs, 0..) |id, k| in[k] = if (id == none) .{} else values[id] orelse return error.MissingValue;
            const out = try apply(gpa, n, in[0..n.inputs.len]);
            if (values[n.output]) |old| old.free(gpa);
            values[n.output] = out;
            for (n.inputs) |id| {
                if (id != none and p.last_use[id] == at) if (values[id]) |v| {
                    v.free(gpa);
                    values[id] = null;
                };
            }
        }
        const out = values[p.output] orelse return error.MissingValue;
        return gpa.dupe(f32, out.f);
    }
};

fn floats(gpa: std.mem.Allocator, shape: []const usize) !Value {
    var v: Value = .{ .shape = try gpa.dupe(usize, shape) };
    errdefer gpa.free(v.shape);
    v.f = try gpa.alloc(f32, v.count());
    return v;
}

fn wholes(gpa: std.mem.Allocator, shape: []const usize) !Value {
    var v: Value = .{ .shape = try gpa.dupe(usize, shape), .whole = true };
    errdefer gpa.free(v.shape);
    v.i = try gpa.alloc(i64, v.count());
    return v;
}

/// The same values under another shape.
fn reshaped(gpa: std.mem.Allocator, x: Value, shape: []const usize) !Value {
    var v: Value = .{ .shape = try gpa.dupe(usize, shape), .whole = x.whole };
    errdefer gpa.free(v.shape);
    if (v.count() != x.count()) return error.BadShape;
    if (x.whole) v.i = try gpa.dupe(i64, x.i) else v.f = try gpa.dupe(f32, x.f);
    return v;
}

fn axisOf(axis: i64, rank: usize) !usize {
    const at = if (axis < 0) axis + @as(i64, @intCast(rank)) else axis;
    if (at < 0 or at >= rank) return error.BadShape;
    return @intCast(at);
}

fn apply(gpa: std.mem.Allocator, n: Node, in: []const Value) !Value {
    switch (n.op) {
        .Constant => unreachable,
        .Relu, .Sigmoid, .Sqrt => {
            const out = try floats(gpa, in[0].shape);
            for (out.f, in[0].f) |*y, x| y.* = switch (n.op) {
                .Relu => @max(x, 0),
                .Sigmoid => 1 / (1 + @exp(-x)),
                else => @sqrt(x),
            };
            return out;
        },
        .Add, .Sub, .Mul, .Div, .Equal => return binary(gpa, n.op, in[0], in[1]),
        .Shape => {
            const out = try wholes(gpa, &.{in[0].shape.len});
            for (out.i, in[0].shape) |*y, d| y.* = @intCast(d);
            return out;
        },
        .Cast => {
            const out = try floats(gpa, in[0].shape);
            for (out.f, in[0].i) |*y, x| y.* = @floatFromInt(x);
            return out;
        },
        .Gather => {
            // Along the first axis of a vector: shape arithmetic.
            const x = in[0];
            if (x.shape.len != 1 or !x.whole) return error.UnsupportedOperation;
            const out = try wholes(gpa, in[1].shape);
            for (out.i, in[1].i) |*y, index| y.* = x.i[try axisOf(index, x.i.len)];
            return out;
        },
        .ReduceProd => {
            const out = try wholes(gpa, &.{});
            out.i[0] = 1;
            for (in[0].i) |x| out.i[0] *= x;
            return out;
        },
        .ConstantOfShape => {
            var shape: [8]usize = undefined;
            for (in[0].i, 0..) |d, k| shape[k] = @intCast(d);
            const out = try wholes(gpa, shape[0..in[0].i.len]);
            @memset(out.i, n.fill);
            return out;
        },
        .Where => {
            const out = try wholes(gpa, in[0].shape);
            for (out.i, in[0].i, 0..) |*y, c, k| y.* = if (c != 0) pick(in[1], k) else pick(in[2], k);
            return out;
        },
        .Unsqueeze, .Squeeze => {
            const x = in[0];
            var shape: [8]usize = undefined;
            var rank: usize = 0;
            if (n.op == .Squeeze) {
                for (x.shape, 0..) |d, k| {
                    var gone = false;
                    for (in[1].i) |axis| gone = gone or (try axisOf(axis, x.shape.len)) == k;
                    if (!gone) {
                        shape[rank] = d;
                        rank += 1;
                    }
                }
            } else {
                rank = x.shape.len + in[1].i.len;
                var from: usize = 0;
                for (0..rank) |k| {
                    var added = false;
                    for (in[1].i) |axis| added = added or (try axisOf(axis, rank)) == k;
                    shape[k] = if (added) 1 else x.shape[from];
                    if (!added) from += 1;
                }
            }
            return reshaped(gpa, x, shape[0..rank]);
        },
        .Reshape => {
            const x = in[0];
            var shape: [8]usize = undefined;
            var known: usize = 1;
            var free_at: ?usize = null;
            for (in[1].i, 0..) |d, k| {
                if (d == -1) {
                    free_at = k;
                    continue;
                }
                shape[k] = if (d == 0) x.shape[k] else @intCast(d);
                known *= shape[k];
            }
            if (free_at) |k| shape[k] = x.count() / @max(known, 1);
            return reshaped(gpa, x, shape[0..in[1].i.len]);
        },
        .Expand => {
            // To a shape with the same number of values along each axis, or one.
            const x = in[0];
            var shape: [8]usize = undefined;
            const rank = @max(x.shape.len, in[1].i.len);
            for (0..rank) |k| {
                const mine: usize = if (k + x.shape.len >= rank) x.shape[k + x.shape.len - rank] else 1;
                const asked: usize = if (k + in[1].i.len >= rank) @intCast(in[1].i[k + in[1].i.len - rank]) else 1;
                shape[k] = @max(mine, asked);
            }
            var out = if (x.whole) try wholes(gpa, shape[0..rank]) else try floats(gpa, shape[0..rank]);
            errdefer out.free(gpa);
            var index: [8]usize = @splat(0);
            for (0..out.count()) |flat| {
                var at: usize = 0;
                for (x.shape, 0..) |d, k| at = at * d + (if (d == 1) 0 else index[k + rank - x.shape.len]);
                if (x.whole) out.i[flat] = x.i[at] else out.f[flat] = x.f[at];
                step(&index, shape[0..rank]);
            }
            return out;
        },
        .Transpose => {
            const x = in[0];
            const rank = x.shape.len;
            var shape: [8]usize = undefined;
            for (n.ints, 0..) |from, k| shape[k] = x.shape[@intCast(from)];
            const out = try floats(gpa, shape[0..rank]);
            var index: [8]usize = @splat(0);
            for (out.f) |*y| {
                var at: usize = 0;
                for (0..rank) |k| {
                    // Axis k of the input is axis j of the output, where perm[j] == k.
                    var j: usize = 0;
                    while (n.ints[j] != k) j += 1;
                    at = at * x.shape[k] + index[j];
                }
                y.* = x.f[at];
                step(&index, shape[0..rank]);
            }
            return out;
        },
        .Concat => {
            const first = in[0];
            const axis = try axisOf(n.axis, @max(first.shape.len, 1));
            var shape: [8]usize = undefined;
            @memcpy(shape[0..first.shape.len], first.shape);
            var along: usize = 0;
            for (in) |x| along += x.shape[axis];
            shape[axis] = along;
            var out = if (first.whole) try wholes(gpa, shape[0..first.shape.len]) else try floats(gpa, shape[0..first.shape.len]);
            errdefer out.free(gpa);
            // Everything before the axis is repeated; everything from it on is one run.
            var outer: usize = 1;
            for (first.shape[0..axis]) |d| outer *= d;
            var at: usize = 0;
            for (0..outer) |o| for (in) |x| {
                const run = x.count() / outer;
                if (x.whole) @memcpy(out.i[at..][0..run], x.i[o * run ..][0..run]) else @memcpy(out.f[at..][0..run], x.f[o * run ..][0..run]);
                at += run;
            };
            return out;
        },
        .Slice => {
            // One axis, forward, a step of one.
            const x = in[0];
            if (in[1].i.len != 1 or (in.len > 4 and in[4].i.len > 0 and in[4].i[0] != 1)) return error.UnsupportedOperation;
            const axis = try axisOf(if (in.len > 3 and in[3].i.len > 0) in[3].i[0] else 0, x.shape.len);
            const size: i64 = @intCast(x.shape[axis]);
            const from: usize = @intCast(std.math.clamp(if (in[1].i[0] < 0) in[1].i[0] + size else in[1].i[0], 0, size));
            const to: usize = @intCast(std.math.clamp(if (in[2].i[0] < 0) in[2].i[0] + size else in[2].i[0], 0, size));
            var shape: [8]usize = undefined;
            @memcpy(shape[0..x.shape.len], x.shape);
            shape[axis] = to -| from;
            var out = if (x.whole) try wholes(gpa, shape[0..x.shape.len]) else try floats(gpa, shape[0..x.shape.len]);
            errdefer out.free(gpa);
            var inner: usize = 1;
            for (x.shape[axis + 1 ..]) |d| inner *= d;
            const outer = x.count() / (x.shape[axis] * inner);
            const run = shape[axis] * inner;
            for (0..outer) |o| {
                const src = o * x.shape[axis] * inner + from * inner;
                if (x.whole) @memcpy(out.i[o * run ..][0..run], x.i[src..][0..run]) else @memcpy(out.f[o * run ..][0..run], x.f[src..][0..run]);
            }
            return out;
        },
        .ReduceMean => {
            // Over the last axis.
            const x = in[0];
            if (n.ints.len != 1 or (try axisOf(n.ints[0], x.shape.len)) != x.shape.len - 1) return error.UnsupportedOperation;
            const last = x.shape[x.shape.len - 1];
            var shape: [8]usize = undefined;
            @memcpy(shape[0..x.shape.len], x.shape);
            shape[x.shape.len - 1] = 1;
            const out = try floats(gpa, shape[0 .. x.shape.len - @intFromBool(!n.keepdims)]);
            for (out.f, 0..) |*y, k| {
                var sum: f64 = 0;
                for (x.f[k * last ..][0..last]) |v| sum += v;
                y.* = @floatCast(sum / @as(f64, @floatFromInt(last)));
            }
            return out;
        },
        .AveragePool => {
            // Along the last axis; a window that runs off the end averages what it has.
            const x = in[0];
            const last = x.shape[x.shape.len - 1];
            const kernel: usize = @intCast(n.kernel[0]);
            const stride: usize = @intCast(n.strides[0]);
            const windows = if (last <= kernel) 1 else (if (n.ceil) (last - kernel + stride - 1) / stride else (last - kernel) / stride) + 1;
            var shape: [8]usize = undefined;
            @memcpy(shape[0..x.shape.len], x.shape);
            shape[x.shape.len - 1] = windows;
            const out = try floats(gpa, shape[0..x.shape.len]);
            for (0..x.count() / last) |row| for (0..windows) |w| {
                const from = w * stride;
                const to = @min(last, from + kernel);
                var sum: f64 = 0;
                for (x.f[row * last + from .. row * last + to]) |v| sum += v;
                out.f[row * windows + w] = @floatCast(sum / @as(f64, @floatFromInt(to - from)));
            };
            return out;
        },
        .BatchNormalization => {
            const x = in[0];
            const out = try floats(gpa, x.shape);
            const channels = x.shape[1];
            const per = x.count() / (x.shape[0] * channels);
            for (0..x.shape[0]) |b| for (0..channels) |c| {
                const scale = in[1].f[c] / @sqrt(in[4].f[c] + n.epsilon);
                const shift = in[2].f[c] - in[3].f[c] * scale;
                const at = (b * channels + c) * per;
                for (out.f[at..][0..per], x.f[at..][0..per]) |*y, v| y.* = v * scale + shift;
            };
            return out;
        },
        .Conv => return conv(gpa, n, in),
    }
}

fn pick(v: Value, k: usize) i64 {
    return v.i[if (v.i.len == 1) 0 else k];
}

/// The next index in row-major order.
fn step(index: *[8]usize, shape: []const usize) void {
    var k = shape.len;
    while (k > 0) {
        k -= 1;
        index[k] += 1;
        if (index[k] < shape[k]) return;
        index[k] = 0;
    }
}

/// Element by element, a size of one stretched to the other's.
fn binary(gpa: std.mem.Allocator, op: Op, a: Value, b: Value) !Value {
    const rank = @max(a.shape.len, b.shape.len);
    var shape: [8]usize = undefined;
    for (0..rank) |k| {
        const da: usize = if (k + a.shape.len >= rank) a.shape[k + a.shape.len - rank] else 1;
        const db: usize = if (k + b.shape.len >= rank) b.shape[k + b.shape.len - rank] else 1;
        if (da != db and da != 1 and db != 1) return error.BadShape;
        shape[k] = @max(da, db);
    }
    const whole = a.whole;
    if (whole != b.whole) return error.BadShape;
    var out = if (whole) try wholes(gpa, shape[0..rank]) else try floats(gpa, shape[0..rank]);
    errdefer out.free(gpa);
    const same = a.count() == out.count() and b.count() == out.count();
    var index: [8]usize = @splat(0);
    for (0..out.count()) |flat| {
        var ia = flat;
        var ib = flat;
        if (!same) {
            ia = 0;
            ib = 0;
            for (a.shape, 0..) |d, k| ia = ia * d + (if (d == 1) 0 else index[k + rank - a.shape.len]);
            for (b.shape, 0..) |d, k| ib = ib * d + (if (d == 1) 0 else index[k + rank - b.shape.len]);
            step(&index, shape[0..rank]);
        }
        if (whole) {
            const x = a.i[ia];
            const y = b.i[ib];
            out.i[flat] = switch (op) {
                .Add => x + y,
                .Sub => x - y,
                .Mul => x * y,
                .Div => @divTrunc(x, y),
                else => @intFromBool(x == y),
            };
        } else {
            const x = a.f[ia];
            const y = b.f[ib];
            out.f[flat] = switch (op) {
                .Add => x + y,
                .Sub => x - y,
                .Mul => x * y,
                .Div => x / y,
                else => return error.UnsupportedOperation,
            };
        }
    }
    return out;
}

/// A convolution over one or two axes, one group: the input's patches as
/// columns, times the weights.
fn conv(gpa: std.mem.Allocator, n: Node, in: []const Value) !Value {
    const x = in[0];
    const w = in[1];
    const two = w.shape.len == 4;
    if (x.shape[0] != 1 or (w.shape.len != 3 and !two)) return error.UnsupportedOperation;
    const channels = x.shape[1];
    const height: usize = if (two) x.shape[2] else 1;
    const width = x.shape[x.shape.len - 1];
    const kh: usize = if (two) w.shape[2] else 1;
    const kw = w.shape[w.shape.len - 1];
    const sh: usize = if (two) @intCast(n.strides[0]) else 1;
    const sw: usize = @intCast(n.strides[n.strides.len - 1]);
    const dh: usize = if (two) @intCast(n.dilations[0]) else 1;
    const dw: usize = @intCast(n.dilations[n.dilations.len - 1]);
    // pads: every axis's start, then every axis's end.
    const pt: usize = if (two) @intCast(n.pads[0]) else 0;
    const pb: usize = if (two) @intCast(n.pads[2]) else 0;
    const pl: usize = @intCast(n.pads[if (two) 1 else 0]);
    const pr: usize = @intCast(n.pads[if (two) 3 else 1]);
    const oh = (height + pt + pb - (dh * (kh - 1) + 1)) / sh + 1;
    const ow = (width + pl + pr - (dw * (kw - 1) + 1)) / sw + 1;
    const outs = w.shape[0];
    const taps = channels * kh * kw;
    if (w.shape[1] != channels) return error.BadShape;

    const out = if (two) try floats(gpa, &.{ 1, outs, oh, ow }) else try floats(gpa, &.{ 1, outs, ow });
    errdefer out.free(gpa);
    const plain = kh == 1 and kw == 1 and sh == 1 and sw == 1 and pt + pb + pl + pr == 0;
    const columns = if (plain) x.f else try gpa.alloc(f32, taps * oh * ow);
    defer if (!plain) gpa.free(columns);
    if (!plain) {
        var row: usize = 0;
        for (0..channels) |c| for (0..kh) |i| for (0..kw) |j| {
            const dst = columns[row * oh * ow ..][0 .. oh * ow];
            row += 1;
            for (0..oh) |y| {
                const sy = y * sh + i * dh;
                const line = dst[y * ow ..][0..ow];
                if (sy < pt or sy - pt >= height) {
                    @memset(line, 0);
                    continue;
                }
                const src = x.f[(c * height + sy - pt) * width ..][0..width];
                for (line, 0..) |*v, xo| {
                    const sx = xo * sw + j * dw;
                    v.* = if (sx < pl or sx - pl >= width) 0 else src[sx - pl];
                }
            }
        };
    }
    cblas_sgemm(101, 111, 111, @intCast(outs), @intCast(oh * ow), @intCast(taps), 1, w.f.ptr, @intCast(taps), columns.ptr, @intCast(oh * ow), 0, out.f.ptr, @intCast(oh * ow));
    if (in.len > 2 and in[2].f.len == outs) {
        for (0..outs) |o| for (out.f[o * oh * ow ..][0 .. oh * ow]) |*v| {
            v.* += in[2].f[o];
        };
    }
    return out;
}

const testing = std.testing;

fn value(shape: []const usize, data: []const f32) Value {
    return .{ .shape = shape, .f = @constCast(data), .kept = true };
}

test "a convolution over two axes, strided and padded, and one over one axis, dilated" {
    const gpa = testing.allocator;
    // 1 channel, 3x4, a 3x3 box of ones, pad 1, stride (2, 1): sums of neighbourhoods.
    const x = [_]f32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
    const ones: [9]f32 = @splat(1);
    const a = try conv(gpa, .{ .op = .Conv, .inputs = &.{}, .output = 0, .strides = &.{ 2, 1 }, .pads = &.{ 1, 1, 1, 1 }, .dilations = &.{ 1, 1 } }, &.{ value(&.{ 1, 1, 3, 4 }, &x), value(&.{ 1, 1, 3, 3 }, &ones), value(&.{1}, &.{0.5}) });
    defer a.free(gpa);
    try testing.expectEqualSlices(usize, &.{ 1, 1, 2, 4 }, a.shape);
    try testing.expectEqualSlices(f32, &.{ 14.5, 24.5, 30.5, 22.5, 30.5, 48.5, 54.5, 38.5 }, a.f);
    // One axis, taps two apart: x[t] - x[t + 2].
    const line = [_]f32{ 1, 4, 9, 16, 25, 36 };
    const b = try conv(gpa, .{ .op = .Conv, .inputs = &.{}, .output = 0, .strides = &.{1}, .pads = &.{ 0, 0 }, .dilations = &.{2} }, &.{ value(&.{ 1, 1, 6 }, &line), value(&.{ 1, 1, 2 }, &.{ 1, -1 }) });
    defer b.free(gpa);
    try testing.expectEqualSlices(f32, &.{ -8, -12, -16, -20 }, b.f);
}

test "arithmetic stretches a size of one; pooling averages what a last window has" {
    const gpa = testing.allocator;
    const a = try binary(gpa, .Mul, value(&.{ 1, 2, 3 }, &.{ 1, 2, 3, 4, 5, 6 }), value(&.{ 1, 2, 1 }, &.{ 10, 100 }));
    defer a.free(gpa);
    try testing.expectEqualSlices(f32, &.{ 10, 20, 30, 400, 500, 600 }, a.f);
    const p = try apply(gpa, .{ .op = .AveragePool, .inputs = &.{}, .output = 0, .kernel = &.{2}, .strides = &.{2}, .ceil = true }, &.{value(&.{ 1, 1, 5 }, &.{ 1, 3, 5, 7, 9 })});
    defer p.free(gpa);
    try testing.expectEqualSlices(f32, &.{ 2, 6, 9 }, p.f);
    const t = try apply(gpa, .{ .op = .Transpose, .inputs = &.{}, .output = 0, .ints = &.{ 0, 2, 1 } }, &.{value(&.{ 1, 2, 3 }, &.{ 1, 2, 3, 4, 5, 6 })});
    defer t.free(gpa);
    try testing.expectEqualSlices(f32, &.{ 1, 4, 2, 5, 3, 6 }, t.f);
}
