const std = @import("std");
pub const metal = @import("metal.zig");
pub const st = @import("safetensors.zig");

pub const Quant = struct {
    scales: metal.Buffer,
    biases: metal.Buffer,
    scale_offset: u64,
    bias_offset: u64,
    scale_dtype: u32,
    bias_dtype: u32,
    bits: u32,
    group_size: u32,
};
pub const BlockFp8 = struct {
    scales: metal.Buffer,
    scale_offset: u64,
    scale_dtype: u32,
    row_block: u32,
    col_block: u32,
    scale_cols: u32,
};
pub const ModelOptNvfp4 = struct {
    scales: metal.Buffer,
    scale_offset: u64,
    scale2: f32,
    cols: u32,
};
pub const Exl3Matrix = struct {
    suh: metal.Buffer,
    svh: metal.Buffer,
    trellis_offset: u64,
    suh_offset: u64,
    svh_offset: u64,
    tile_k_stride: u32,
    bits: u16,
    codebook: u16,
    k: u32,
    n: u32,
};
pub const Weight = struct {
    buffer: metal.Buffer,
    tensor: st.Tensor,
    quant: ?Quant = null,
    block_fp8: ?BlockFp8 = null,
    nvfp4: ?ModelOptNvfp4 = null,
    exl3: ?Exl3Matrix = null,

    pub fn params(self: Weight) metal.Params {
        var p: metal.Params = .{ .offset = self.tensor.offset, .dtype = @backingInt(self.tensor.dtype) };
        if (self.quant) |q| {
            p.scale_offset = q.scale_offset;
            p.bias_offset = q.bias_offset;
            p.scale_dtype = q.scale_dtype;
            p.bias_dtype = q.bias_dtype;
            p.bits = q.bits;
            p.k = q.group_size;
        }
        return p;
    }
    pub fn matrix(self: Weight) metal.Matrix {
        var m: metal.Matrix = .{
            .weight = self.buffer.address() + self.tensor.offset,
            .rows = @intCast(self.tensor.shape[0]),
            .cols = @intCast(self.tensor.shape[1]),
            .dtype = @backingInt(self.tensor.dtype),
        };
        if (self.quant) |q| {
            m.scales = q.scales.address() + q.scale_offset;
            m.biases = q.biases.address() + q.bias_offset;
            m.bits = q.bits;
            m.group_size = q.group_size;
            m.scale_dtype = q.scale_dtype;
            m.bias_dtype = q.bias_dtype;
            m.reserved = @intFromBool(q.bits == 4 and q.group_size == 64 and m.cols % 64 == 0 and m.weight % 4 == 0);
        }
        return m;
    }
    pub fn scalar(self: Weight, i: usize) f32 {
        const bytes: [*]const u8 = @ptrCast(self.buffer.floats().ptr);
        const p = bytes + self.tensor.offset;
        return switch (self.tensor.dtype) {
            .f32 => @bitCast(std.mem.readInt(u32, p[i * 4 ..][0..4], .little)),
            .f16 => @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, p[i * 2 ..][0..2], .little)))),
            .bf16 => @bitCast(@as(u32, std.mem.readInt(u16, p[i * 2 ..][0..2], .little)) << 16),
            .u8, .u32, .f8_e4m3, .i16, .i32 => unreachable,
        };
    }
    pub fn expert(self: Weight, index: usize) Weight {
        var w = self;
        const elements = self.tensor.shape[1] * self.tensor.shape[2];
        w.tensor.shape = self.tensor.shape[1..];
        if (w.quant) |*q| {
            w.tensor.offset += index * elements * q.bits / 8;
            const groups = elements / q.group_size;
            q.scale_offset += index * groups * floatBytes(q.scale_dtype);
            q.bias_offset += index * groups * floatBytes(q.bias_dtype);
        } else {
            w.tensor.offset += index * elements * floatBytes(@backingInt(w.tensor.dtype));
        }
        return w;
    }
};
/// Decode an OCP FP8 E4M3FN byte to f32 (exact for all finite values; 0x7F/0xFF -> NaN).
pub fn decodeE4M3(code: u8) f32 {
    const mag: u16 = code & 0x7F;
    if (mag == 0x7F) return std.math.nan(f32);
    const v: f32 = @floatCast(@as(f16, @bitCast(mag << 7)));
    const scaled = v * 256.0;
    return if ((code & 0x80) != 0) -scaled else scaled;
}

fn floatBytes(dtype: u32) usize {
    return if (dtype == 0) 4 else 2;
}
fn floating(w: Weight) bool {
    return w.tensor.dtype == .f32 or w.tensor.dtype == .f16 or w.tensor.dtype == .bf16;
}

const Shard = struct {
    mapping: metal.Mapping,
    buffer: metal.Buffer,
    header: st.Header,
    fn deinit(self: *Shard) void {
        self.header.deinit();
        self.buffer.deinit();
        self.mapping.deinit();
    }
};

pub const Store = struct {
    allocator: std.mem.Allocator,
    shards: std.ArrayList(Shard) = .empty,
    bytes: usize = 0,
    group_size: u32,

    pub fn init(allocator: std.mem.Allocator, ctx: metal.Context, directory: []const u8, group_size: u32) !Store {
        var self: Store = .{ .allocator = allocator, .group_size = group_size };
        errdefer self.deinit();
        const index_path = try std.fs.path.join(allocator, &.{ directory, "model.safetensors.index.json" });
        defer allocator.free(index_path);
        const index = metal.Mapping.open(allocator, index_path) catch {
            self.add(ctx, directory, "model.safetensors") catch |err| {
                if (err != error.FileMappingFailed) return err;
                // Official MLX export uses contiguous model-00000.safetensors shards without an index.
                var i: usize = 0;
                while (i < 1024) : (i += 1) {
                    var name_buf: [64]u8 = undefined;
                    const name = try std.fmt.bufPrint(&name_buf, "model-{d:0>5}.safetensors", .{i});
                    self.add(ctx, directory, name) catch |shard_error| {
                        if (shard_error == error.FileMappingFailed and i > 0) break;
                        return shard_error;
                    };
                }
            };
            return self;
        };
        defer index.deinit();
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, index.bytes, .{});
        defer parsed.deinit();
        if (parsed.value != .object) return error.InvalidWeightIndex;
        const map = parsed.value.object.get("weight_map") orelse return error.InvalidWeightIndex;
        if (map != .object or map.object.count() == 0) return error.InvalidWeightIndex;
        var names: std.StringHashMap(void) = .init(allocator);
        defer names.deinit();
        var iter = map.object.iterator();
        while (iter.next()) |entry| {
            if (entry.value_ptr.* != .string) return error.InvalidWeightIndex;
            const name = entry.value_ptr.string;
            if (name.len == 0 or std.mem.indexOfAny(u8, name, "/\\") != null or
                std.mem.eql(u8, name, ".") or std.mem.eql(u8, name, "..")) return error.UnsafeShardPath;
            const result = try names.getOrPut(name);
            if (!result.found_existing) try self.add(ctx, directory, name);
        }
        return self;
    }
    fn add(self: *Store, ctx: metal.Context, directory: []const u8, name: []const u8) !void {
        const path = try std.fs.path.join(self.allocator, &.{ directory, name });
        defer self.allocator.free(path);
        const mapping = try metal.Mapping.open(self.allocator, path);
        errdefer mapping.deinit();
        var header = try st.Header.parse(self.allocator, mapping.bytes);
        errdefer header.deinit();
        const buffer = try ctx.wrap(mapping);
        errdefer buffer.deinit();
        try self.shards.append(self.allocator, .{ .mapping = mapping, .header = header, .buffer = buffer });
        self.bytes += mapping.bytes.len;
    }
    pub fn resident(self: *const Store, ctx: metal.Context) !void {
        for (self.shards.items) |shard| try ctx.resident(shard.buffer);
    }
    pub fn deinit(self: *Store) void {
        for (self.shards.items) |*shard| shard.deinit();
        self.shards.deinit(self.allocator);
    }
    pub fn find(self: *const Store, name: []const u8) !?Weight {
        var result: ?Weight = null;
        for (self.shards.items) |*shard| {
            if (shard.header.get(name)) |tensor| {
                if (result != null) return error.DuplicateWeight;
                result = .{ .buffer = shard.buffer, .tensor = tensor };
            }
        }
        return result;
    }
    /// Bind a tensor as already-packed storage, with no affine-quant interpretation.
    pub fn getRaw(self: *const Store, name: []const u8, shape: []const usize, dtype: st.DType) !Weight {
        const w = (try self.find(name)) orelse {
            std.debug.print("Missing checkpoint tensor: {s}\n", .{name});
            return error.MissingWeight;
        };
        if (w.tensor.dtype != dtype) return error.WeightDTypeMismatch;
        if (!std.mem.eql(usize, shape, w.tensor.shape)) return error.WeightShapeMismatch;
        return w;
    }
    fn findExl3Weight(self: *const Store, name: []const u8, shape: []const usize) !?Weight {
        if (shape.len != 2 or !std.mem.endsWith(u8, name, ".weight")) return null;
        const n_out = shape[0];
        const k_in = shape[1];
        if (k_in == 0 or n_out == 0 or k_in % 128 != 0 or n_out % 128 != 0) return null;
        const prefix = name[0 .. name.len - ".weight".len];
        var tbuf: [512]u8 = undefined;
        const tname = std.fmt.bufPrint(&tbuf, "{s}.trellis", .{prefix}) catch return null;
        const trellis = (try self.find(tname)) orelse return null;

        var ubuf: [512]u8 = undefined;
        const uname = std.fmt.bufPrint(&ubuf, "{s}.suh", .{prefix}) catch return error.InvalidExl3Scale;
        const suh = (try self.find(uname)) orelse return error.InvalidExl3Scale;

        var vbuf: [512]u8 = undefined;
        const vname = std.fmt.bufPrint(&vbuf, "{s}.svh", .{prefix}) catch return error.InvalidExl3Scale;
        const svh = (try self.find(vname)) orelse return error.InvalidExl3Scale;

        const tk = k_in / 16;
        const tn = n_out / 16;
        if (trellis.tensor.dtype != .i16 or trellis.tensor.shape.len != 3 or
            trellis.tensor.shape[0] != tk or trellis.tensor.shape[1] != tn or
            trellis.tensor.shape[2] == 0 or trellis.tensor.shape[2] % 16 != 0 or trellis.tensor.offset % 4 != 0)
            return error.InvalidExl3Trellis;
        const bits: u16 = std.math.cast(u16, trellis.tensor.shape[2] / 16) orelse return error.UnsupportedExl3Bits;
        if (bits == 0 or bits > 8) return error.UnsupportedExl3Bits;
        if (suh.tensor.dtype != .f16 or !std.mem.eql(usize, suh.tensor.shape, &.{k_in}) or suh.tensor.offset % 2 != 0)
            return error.InvalidExl3Scale;
        if (svh.tensor.dtype != .f16 or !std.mem.eql(usize, svh.tensor.shape, &.{n_out}) or svh.tensor.offset % 2 != 0)
            return error.InvalidExl3Scale;

        var cb: u16 = 1; // default mcg if scalar marker omitted; otherwise auto-detect mcg/inst3/mul1
        var cbuf: [512]u8 = undefined;
        if (std.fmt.bufPrint(&cbuf, "{s}.mcg", .{prefix}) catch null) |cname| {
            if (try self.find(cname)) |_| cb = 1 else if (std.fmt.bufPrint(&cbuf, "{s}.inst3", .{prefix}) catch null) |iname| {
                if (try self.find(iname)) |_| cb = 0 else if (std.fmt.bufPrint(&cbuf, "{s}.mul1", .{prefix}) catch null) |mname| {
                    if (try self.find(mname)) |_| cb = 2;
                }
            }
        }

        var w = trellis;
        w.exl3 = .{
            .suh = suh.buffer,
            .svh = svh.buffer,
            .trellis_offset = trellis.tensor.offset,
            .suh_offset = suh.tensor.offset,
            .svh_offset = svh.tensor.offset,
            .tile_k_stride = @intCast(tn * @as(usize, bits) * 32),
            .bits = bits,
            .codebook = cb,
            .k = @intCast(k_in),
            .n = @intCast(n_out),
        };
        return w;
    }

    pub fn get(self: *const Store, name: []const u8, shape: []const usize) !Weight {
        var w = (try self.find(name)) orelse (try self.findExl3Weight(name, shape)) orelse {
            std.debug.print("Missing checkpoint tensor: {s}\n", .{name});
            return error.MissingWeight;
        };
        if (w.exl3 != null) return w;
        if (w.tensor.dtype == .f8_e4m3) {
            var sbuf: [512]u8 = undefined;
            const scale_name = std.fmt.bufPrint(&sbuf, "{s}_scale_inv", .{name}) catch return error.InvalidQuantizationScales;
            const scales = (try self.find(scale_name)) orelse return error.PackedFormatRequiresSpecializedBinding;
            if (shape.len != 2 or !std.mem.eql(usize, shape, w.tensor.shape)) return error.WeightShapeMismatch;
            const want_k_blocks = (shape[1] + 127) / 128;
            const want_m_blocks = (shape[0] + 127) / 128;
            if (!floating(scales) or scales.tensor.shape.len != 2 or scales.tensor.shape[1] != want_k_blocks) return error.InvalidQuantizationScales;
            const row_block: u32 = if (scales.tensor.shape[0] == want_m_blocks)
                128
            else if (scales.tensor.shape[0] == shape[0])
                1
            else
                return error.InvalidQuantizationScales;
            w.block_fp8 = .{
                .scales = scales.buffer,
                .scale_offset = scales.tensor.offset,
                .scale_dtype = @backingInt(scales.tensor.dtype),
                .row_block = row_block,
                .col_block = 128,
                .scale_cols = @intCast(want_k_blocks),
            };
            return w;
        }
        if (w.tensor.dtype == .u8) {
            var sbuf: [512]u8 = undefined;
            var s2buf: [512]u8 = undefined;
            const sname = std.fmt.bufPrint(&sbuf, "{s}_scale", .{name}) catch return error.InvalidQuantizationScales;
            const s2name = std.fmt.bufPrint(&s2buf, "{s}_scale_2", .{name}) catch return error.InvalidQuantizationScales;
            if (try self.find(sname)) |scales| {
                const scale2_w = (try self.find(s2name)) orelse return error.MissingQuantizationScales;
                if (shape.len != 2 or w.tensor.shape.len != 2 or shape[1] % 16 != 0 or
                    w.tensor.shape[0] != shape[0] or w.tensor.shape[1] * 2 != shape[1]) return error.WeightShapeMismatch;
                if (scales.tensor.dtype != .f8_e4m3 or scales.tensor.shape.len != 2 or
                    scales.tensor.shape[0] != shape[0] or scales.tensor.shape[1] != shape[1] / 16) return error.InvalidQuantizationScales;
                if (scale2_w.tensor.dtype != .f32 or scale2_w.tensor.shape.len != 1 or scale2_w.tensor.shape[0] != 1) return error.InvalidQuantizationScales;
                w.nvfp4 = .{
                    .scales = scales.buffer,
                    .scale_offset = scales.tensor.offset,
                    .scale2 = scale2_w.scalar(0),
                    .cols = @intCast(shape[1]),
                };
                return w;
            }
        }
        if (floating(w)) {
            if (!std.mem.eql(usize, shape, w.tensor.shape)) return error.WeightShapeMismatch;
            return w;
        }
        if (self.group_size == 0 or shape.len < 2 or shape.len != w.tensor.shape.len or !std.mem.endsWith(u8, name, ".weight") or
            (w.tensor.dtype != .u8 and w.tensor.dtype != .u32)) return error.InvalidQuantizedWeight;
        const last = shape.len - 1;
        if (!std.mem.eql(usize, shape[0..last], w.tensor.shape[0..last])) return error.WeightShapeMismatch;
        const row_bytes = w.tensor.shape[last] * @as(usize, if (w.tensor.dtype == .u8) 1 else 4);
        const bits = row_bytes * 8 / shape[last];
        if ((bits != 4 and bits != 8) or row_bytes * 8 != shape[last] * bits or shape[last] % self.group_size != 0) return error.InvalidQuantizedWeight;
        var buf: [512]u8 = undefined;
        const prefix = name[0 .. name.len - ".weight".len];
        const scales = (try self.find(try std.fmt.bufPrint(&buf, "{s}.scales", .{prefix}))) orelse return error.MissingQuantizationScales;
        const biases = (try self.find(try std.fmt.bufPrint(&buf, "{s}.biases", .{prefix}))) orelse return error.MissingQuantizationBiases;
        if (!floating(scales) or !floating(biases) or scales.tensor.shape.len != shape.len or !std.mem.eql(usize, scales.tensor.shape, biases.tensor.shape) or
            !std.mem.eql(usize, shape[0..last], scales.tensor.shape[0..last]) or scales.tensor.shape[last] != shape[last] / self.group_size) return error.InvalidQuantizationScales;
        w.quant = .{
            .scales = scales.buffer,
            .biases = biases.buffer,
            .scale_offset = scales.tensor.offset,
            .bias_offset = biases.tensor.offset,
            .scale_dtype = @backingInt(scales.tensor.dtype),
            .bias_dtype = @backingInt(biases.tensor.dtype),
            .bits = @intCast(bits),
            .group_size = self.group_size,
        };
        w.tensor.shape = try self.allocator.dupe(usize, shape);
        return w;
    }
};

test "decodeE4M3 and BlockFp8 binding distinguish 1x128, 128x128, and missing scales" {
    try std.testing.expectEqual(@as(f32, 0.0), decodeE4M3(0x00));
    try std.testing.expectEqual(@as(f32, 1.0), decodeE4M3(0x38));
    try std.testing.expectEqual(@as(f32, -1.5), decodeE4M3(0xBC));
    try std.testing.expectEqual(@as(f32, 448.0), decodeE4M3(0x7E));
    try std.testing.expect(std.math.isNan(decodeE4M3(0x7F)));
    try std.testing.expect(std.math.isNan(decodeE4M3(0xFF)));

    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const header_json =
        \\{"emb.weight":{"dtype":"F8_E4M3","shape":[129,256],"data_offsets":[0,33024]},
        \\"emb.weight_scale_inv":{"dtype":"F32","shape":[129,2],"data_offsets":[33024,34056]},
        \\"lin.weight":{"dtype":"F8_E4M3","shape":[129,256],"data_offsets":[34056,67080]},
        \\"lin.weight_scale_inv":{"dtype":"F32","shape":[2,2],"data_offsets":[67080,67096]},
        \\"raw.weight":{"dtype":"F8_E4M3","shape":[4,4],"data_offsets":[67096,67112]}}
    ;
    var hdr_len_bytes: [8]u8 = undefined;
    std.mem.writeInt(u64, &hdr_len_bytes, header_json.len, .little);
    const total = 8 + header_json.len + 67112;
    const raw = try a.alloc(u8, total);
    @memset(raw, 0);
    @memcpy(raw[0..8], &hdr_len_bytes);
    @memcpy(raw[8..][0..header_json.len], header_json);
    var parsed = try st.Header.parse(std.testing.allocator, raw);
    defer parsed.deinit();

    const ctx = try metal.Context.init();
    defer ctx.deinit();
    const buf = try ctx.alloc(16);
    defer buf.deinit();

    var store: Store = .{ .allocator = a, .group_size = 64 };
    try store.shards.append(a, .{
        .mapping = .{ .bytes = raw, .mapped_length = raw.len },
        .buffer = buf,
        .header = parsed,
    });
    const emb = try store.get("emb.weight", &.{ 129, 256 });
    try std.testing.expectEqual(@as(u32, 1), emb.block_fp8.?.row_block);
    try std.testing.expectEqual(@as(u32, 2), emb.block_fp8.?.scale_cols);
    const lin = try store.get("lin.weight", &.{ 129, 256 });
    try std.testing.expectEqual(@as(u32, 128), lin.block_fp8.?.row_block);
    try std.testing.expectError(error.PackedFormatRequiresSpecializedBinding, store.get("raw.weight", &.{ 4, 4 }));
    try std.testing.expectError(error.WeightShapeMismatch, store.get("lin.weight", &.{ 128, 256 }));
}

test "ModelOptNvfp4 binds U8 weight, F8_E4M3 scales, and F32 scale_2 with group_size=0" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const header_json =
        \\{"fc.weight":{"dtype":"U8","shape":[4,16],"data_offsets":[0,64]},
        \\"fc.weight_scale":{"dtype":"F8_E4M3","shape":[4,2],"data_offsets":[64,72]},
        \\"fc.weight_scale_2":{"dtype":"F32","shape":[1],"data_offsets":[72,76]}}
    ;
    var hdr_len_bytes: [8]u8 = undefined;
    std.mem.writeInt(u64, &hdr_len_bytes, header_json.len, .little);
    const data_start = 8 + header_json.len;
    const raw = try a.alloc(u8, data_start + 76);
    @memset(raw, 0);
    @memcpy(raw[0..8], &hdr_len_bytes);
    @memcpy(raw[8..][0..header_json.len], header_json);
    const scale2_bits: u32 = @bitCast(@as(f32, 0.25));
    std.mem.writeInt(u32, raw[data_start + 72 ..][0..4], scale2_bits, .little);

    var parsed = try st.Header.parse(std.testing.allocator, raw);
    defer parsed.deinit();

    const ctx = try metal.Context.init();
    defer ctx.deinit();
    const buf = try ctx.alloc(@max(@as(usize, 32), (raw.len + 3) / 4));
    defer buf.deinit();
    const dst: [*]u8 = @ptrCast(buf.floats().ptr);
    @memcpy(dst[0..raw.len], raw);

    var store: Store = .{ .allocator = a, .group_size = 0 };
    try store.shards.append(a, .{
        .mapping = .{ .bytes = dst[0..raw.len], .mapped_length = raw.len },
        .buffer = buf,
        .header = parsed,
    });
    const w = try store.get("fc.weight", &.{ 4, 32 });
    try std.testing.expect(w.nvfp4 != null);
    try std.testing.expectEqual(@as(u32, 32), w.nvfp4.?.cols);
    try std.testing.expectEqual(@as(f32, 0.25), w.nvfp4.?.scale2);
    try std.testing.expectEqual(@as(u64, data_start + 64), w.nvfp4.?.scale_offset);
    try std.testing.expectError(error.WeightShapeMismatch, store.get("fc.weight", &.{ 4, 48 }));
}

test "EXL3 dense Store.get binds trellis, suh, svh, and codebooks and validates shapes" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    // k_in = 128 (tk=8), n_out = 128 (tn=8): 2-bit [8,8,32], 3-bit [8,8,48], 4-bit [8,8,64], 6-bit [8,8,96], invalid 9-bit [8,8,144].
    const k_in: usize = 128;
    const n_out: usize = 128;
    const tr2_bytes = 8 * 8 * 32 * 2;
    const tr3_bytes = 8 * 8 * 48 * 2;
    const tr4_bytes = 8 * 8 * 64 * 2;
    const tr6_bytes = 8 * 8 * 96 * 2;
    const tr9_bytes = 8 * 8 * 144 * 2;
    const suh_bytes = k_in * 2;
    const svh_bytes = n_out * 2;
    const off0: usize = 0;
    const off1: usize = off0 + tr2_bytes;
    const off2: usize = off1 + suh_bytes;
    const off3: usize = off2 + svh_bytes;
    const off4: usize = off3 + tr3_bytes;
    const off5: usize = off4 + suh_bytes;
    const off6: usize = off5 + svh_bytes;
    const off7: usize = off6 + tr4_bytes;
    const off8: usize = off7 + suh_bytes;
    const off9: usize = off8 + svh_bytes;
    const off10: usize = off9 + tr6_bytes;
    const off11: usize = off10 + suh_bytes;
    const off12: usize = off11 + svh_bytes;
    const off13: usize = off12 + tr9_bytes;
    const off14: usize = off13 + suh_bytes;
    const off15: usize = off14 + svh_bytes;
    const off16: usize = off15 + 1;
    const off17: usize = off16 + 1;
    const total_data: usize = off17 + 1;

    const hdr_part1 = try std.fmt.allocPrint(a,
        \\{{"m2.trellis":{{"dtype":"I16","shape":[8,8,32],"data_offsets":[{d},{d}]}},
        \\"m2.suh":{{"dtype":"F16","shape":[128],"data_offsets":[{d},{d}]}},
        \\"m2.svh":{{"dtype":"F16","shape":[128],"data_offsets":[{d},{d}]}},
        \\"m3.trellis":{{"dtype":"I16","shape":[8,8,48],"data_offsets":[{d},{d}]}},
        \\"m3.suh":{{"dtype":"F16","shape":[128],"data_offsets":[{d},{d}]}},
        \\"m3.svh":{{"dtype":"F16","shape":[128],"data_offsets":[{d},{d}]}},
        \\"m4.trellis":{{"dtype":"I16","shape":[8,8,64],"data_offsets":[{d},{d}]}},
        \\"m4.suh":{{"dtype":"F16","shape":[128],"data_offsets":[{d},{d}]}},
        \\"m4.svh":{{"dtype":"F16","shape":[128],"data_offsets":[{d},{d}]}},
    , .{
        off0, off1, off1, off2, off2, off3,
        off3, off4, off4, off5, off5, off6,
        off6, off7, off7, off8, off8, off9,
    });
    const hdr_part2 = try std.fmt.allocPrint(a,
        \\"m6.trellis":{{"dtype":"I16","shape":[8,8,96],"data_offsets":[{d},{d}]}},
        \\"m6.suh":{{"dtype":"F16","shape":[128],"data_offsets":[{d},{d}]}},
        \\"m6.svh":{{"dtype":"F16","shape":[128],"data_offsets":[{d},{d}]}},
        \\"m9.trellis":{{"dtype":"I16","shape":[8,8,144],"data_offsets":[{d},{d}]}},
        \\"m9.suh":{{"dtype":"F16","shape":[128],"data_offsets":[{d},{d}]}},
        \\"m9.svh":{{"dtype":"F16","shape":[128],"data_offsets":[{d},{d}]}},
        \\"m2.mul1":{{"dtype":"U8","shape":[1],"data_offsets":[{d},{d}]}},
        \\"m3.inst3":{{"dtype":"U8","shape":[1],"data_offsets":[{d},{d}]}},
        \\"m6.inst3":{{"dtype":"U8","shape":[1],"data_offsets":[{d},{d}]}}}}
    , .{
        off9,  off10, off10, off11, off11, off12,
        off12, off13, off13, off14, off14, off15,
        off15, off16, off16, off17, off17, total_data,
    });
    const header_raw = try std.mem.concat(a, u8, &.{ hdr_part1, hdr_part2 });
    const hdr_padded_len = ((header_raw.len + 7) / 8) * 8;
    const header_json = try a.alloc(u8, hdr_padded_len);
    @memcpy(header_json[0..header_raw.len], header_raw);
    @memset(header_json[header_raw.len..], ' ');

    var hdr_len_bytes: [8]u8 = undefined;
    std.mem.writeInt(u64, &hdr_len_bytes, header_json.len, .little);
    const data_start = 8 + header_json.len;
    const raw = try a.alloc(u8, data_start + total_data);
    @memset(raw, 0);
    @memcpy(raw[0..8], &hdr_len_bytes);
    @memcpy(raw[8..][0..header_json.len], header_json);

    var parsed = try st.Header.parse(std.testing.allocator, raw);
    defer parsed.deinit();

    const ctx = try metal.Context.init();
    defer ctx.deinit();
    const buf = try ctx.alloc(@max(@as(usize, 32), (raw.len + 3) / 4));
    defer buf.deinit();
    const dst: [*]u8 = @ptrCast(buf.floats().ptr);
    @memcpy(dst[0..raw.len], raw);

    var store: Store = .{ .allocator = a, .group_size = 0 };
    try store.shards.append(a, .{
        .mapping = .{ .bytes = dst[0..raw.len], .mapped_length = raw.len },
        .buffer = buf,
        .header = parsed,
    });

    const w2 = try store.get("m2.weight", &.{ n_out, k_in });
    try std.testing.expect(w2.exl3 != null);
    try std.testing.expectEqual(@as(u16, 2), w2.exl3.?.bits);
    try std.testing.expectEqual(@as(u16, 2), w2.exl3.?.codebook);
    try std.testing.expectEqual(@as(u32, 128), w2.exl3.?.k);
    try std.testing.expectEqual(@as(u32, 128), w2.exl3.?.n);
    try std.testing.expectEqual(@as(u32, 8 * 2 * 32), w2.exl3.?.tile_k_stride);

    const w3 = try store.get("m3.weight", &.{ n_out, k_in });
    try std.testing.expect(w3.exl3 != null);
    try std.testing.expectEqual(@as(u16, 3), w3.exl3.?.bits);
    try std.testing.expectEqual(@as(u16, 0), w3.exl3.?.codebook);

    const w4 = try store.get("m4.weight", &.{ n_out, k_in });
    try std.testing.expect(w4.exl3 != null);
    try std.testing.expectEqual(@as(u16, 4), w4.exl3.?.bits);
    try std.testing.expectEqual(@as(u16, 1), w4.exl3.?.codebook);
    try std.testing.expectEqual(@as(u32, 8 * 128), w4.exl3.?.tile_k_stride);

    const w6 = try store.get("m6.weight", &.{ n_out, k_in });
    try std.testing.expect(w6.exl3 != null);
    try std.testing.expectEqual(@as(u16, 6), w6.exl3.?.bits);
    try std.testing.expectEqual(@as(u16, 0), w6.exl3.?.codebook);
    try std.testing.expectEqual(@as(u32, 8 * 192), w6.exl3.?.tile_k_stride);

    try std.testing.expectError(error.UnsupportedExl3Bits, store.get("m9.weight", &.{ n_out, k_in }));
    try std.testing.expectError(error.InvalidExl3Trellis, store.get("m2.weight", &.{ n_out * 2, k_in }));
    try std.testing.expectError(error.MissingWeight, store.get("m2.weight", &.{ 64, 128 }));
}
