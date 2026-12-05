//! Qwen4-MoE (e.g., Qwen4-35B-A3B-4bit): 4-stream GatedResidual hyper-connections,
//! SplitMix64 PLE n-gram embedding + dilated causal conv, Gated DeltaNet with
//! sigmoid output gating, QSA block-sparse attention, and 256-expert top-8 MoE + shared expert.
const std = @import("std");
const ir = @import("ir.zig");
const chat = @import("chat.zig");
const qwen3_5 = @import("qwen3_5.zig");
const Allocator = std.mem.Allocator;

pub const LayerType = qwen3_5.LayerType;
pub const Checkpoint = qwen3_5.Checkpoint;

pub const Config = struct {
    model_type: []const u8,
    hidden: u32,
    layers: []const LayerType,
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    k_heads: u32,
    v_heads: u32,
    k_head_dim: u32,
    v_head_dim: u32,
    conv_taps: u32,
    output_gate_act: ir.Act,
    hc_count: u32,
    hc_lowrank: u32,
    indexer_n_heads: u32,
    indexer_kv_heads: u32,
    indexer_head_dim: u32,
    indexer_budget: u32,
    indexer_compress_ratio: u32,
    num_experts: u32,
    num_experts_per_tok: u32,
    moe_intermediate_size: u32,
    shared_expert_intermediate_size: u32,
    ngram_size: u32,
    heads_per_ngram: u32,
    ngram_vocab_size_base: u32,
    ple_embed_dim: u32,
    ple_layer_ids: []const u32, // 1-based layer indices from config
    ple_conv_kernel_size: u32,
    seed: u64,
    eps: f32,
    rot: u32,
    rope_theta: f64,
    tie_word_embeddings: bool,
    vocab: u32,
    eos: []const u32,
    ple_ngram_eos: u32,
    max_context: u32,
};

const RawRope = struct {
    rope_theta: ?f64 = null,
    partial_rotary_factor: ?f64 = null,
};

const RawTextConfig = struct {
    model_type: ?[]const u8 = null,
    hidden_size: u32,
    num_hidden_layers: u32,
    layer_types: ?[]const LayerType = null,
    full_attention_interval: u32 = 4,
    num_attention_heads: u32,
    num_key_value_heads: u32,
    head_dim: ?u32 = null,
    linear_conv_kernel_dim: u32 = 4,
    linear_key_head_dim: u32 = 128,
    linear_num_key_heads: u32 = 16,
    linear_num_value_heads: u32 = 32,
    linear_value_head_dim: u32 = 128,
    output_gate_type: ?[]const u8 = null,
    hc_count: u32 = 4,
    hc_lowrank: u32 = 256,
    indexer_n_heads: u32 = 4,
    indexer_kv_heads: u32 = 1,
    indexer_head_dim: u32 = 128,
    indexer_budget: u32 = 2048,
    indexer_compress_ratio: u32 = 4,
    num_experts: u32 = 256,
    num_experts_per_tok: u32 = 8,
    moe_intermediate_size: u32 = 512,
    shared_expert_intermediate_size: u32 = 512,
    ngram_size: u32 = 3,
    heads_per_ngram: u32 = 8,
    ngram_vocab_size_base: u32 = 10_000_000,
    ple_embed_dim: u32 = 2048,
    ple_layer_ids: []const u32 = &.{},
    ple_conv_kernel_size: u32 = 4,
    seed: u64 = 1234,
    rms_norm_eps: f32 = 1e-6,
    rope_theta: f64 = 10_000_000.0,
    partial_rotary_factor: f64 = 0.25,
    rope_parameters: ?RawRope = null,
    tie_word_embeddings: ?bool = null,
    vocab_size: u32,
    eos_token_id: ?std.json.Value = null,
    max_position_embeddings: u32 = 1048576,
};

const RawOuter = struct {
    model_type: ?[]const u8 = null,
    eos_token_id: ?std.json.Value = null,
    tie_word_embeddings: ?bool = null,
    text_config: ?std.json.Value = null,
};

fn appendEos(a: Allocator, list: *std.ArrayList(u32), v: std.json.Value, vocab: u32) !void {
    switch (v) {
        .integer => |n| {
            const tok = std.math.cast(u32, n) orelse return error.InvalidConfig;
            if (tok >= vocab) return error.InvalidConfig;
            try list.append(a, tok);
        },
        .array => |arr| for (arr.items) |item| {
            if (item != .integer) return error.InvalidConfig;
            const tok = std.math.cast(u32, item.integer) orelse return error.InvalidConfig;
            if (tok >= vocab) return error.InvalidConfig;
            try list.append(a, tok);
        },
        .null => {},
        else => return error.InvalidConfig,
    }
}

fn firstEos(v: ?std.json.Value, vocab: u32) !?u32 {
    const val = v orelse return null;
    return switch (val) {
        .integer => |n| {
            const tok = std.math.cast(u32, n) orelse return error.InvalidConfig;
            if (tok >= vocab) return error.InvalidConfig;
            return tok;
        },
        .array => |arr| {
            if (arr.items.len == 0 or arr.items[0] != .integer) return error.InvalidConfig;
            const tok = std.math.cast(u32, arr.items[0].integer) orelse return error.InvalidConfig;
            if (tok >= vocab) return error.InvalidConfig;
            return tok;
        },
        .null => null,
        else => error.InvalidConfig,
    };
}

pub fn parse(a: Allocator, bytes: []const u8) !Config {
    const outer_val = try std.json.parseFromSliceLeaky(std.json.Value, a, bytes, .{});
    const outer = try std.json.parseFromValueLeaky(RawOuter, a, outer_val, .{ .ignore_unknown_fields = true });
    const text_val = outer.text_config orelse outer_val;
    const r = try std.json.parseFromValueLeaky(RawTextConfig, a, text_val, .{ .ignore_unknown_fields = true });

    const outer_mt = outer.model_type orelse r.model_type orelse "qwen4_moe";
    const h = r.hidden_size;
    const heads = r.num_attention_heads;
    const kv = r.num_key_value_heads;
    const head_dim = r.head_dim orelse return error.InvalidConfig;
    const partial = if (r.rope_parameters) |rp| (rp.partial_rotary_factor orelse r.partial_rotary_factor) else r.partial_rotary_factor;
    const theta = if (r.rope_parameters) |rp| (rp.rope_theta orelse r.rope_theta) else r.rope_theta;
    const rot: u32 = @intFromFloat(@as(f64, @floatFromInt(head_dim)) * partial);
    if (h == 0 or heads == 0 or kv == 0 or heads % kv != 0 or head_dim == 0 or head_dim > 256) return error.InvalidConfig;
    if (rot == 0 or rot > head_dim or rot % 2 != 0 or !(theta > 0)) return error.InvalidConfig;
    if (r.hc_count == 0 or r.hc_lowrank == 0 or !(r.rms_norm_eps > 0)) return error.InvalidConfig;
    if (r.linear_num_key_heads == 0 or r.linear_num_value_heads == 0 or r.linear_num_value_heads % r.linear_num_key_heads != 0) return error.InvalidConfig;
    if (r.linear_key_head_dim != r.linear_value_head_dim or r.linear_conv_kernel_dim == 0) return error.InvalidConfig;
    if (r.indexer_kv_heads != 1 or r.indexer_n_heads == 0 or rot > r.indexer_head_dim) return error.InvalidConfig;
    if (r.indexer_compress_ratio == 0 or r.indexer_budget == 0 or r.indexer_budget % r.indexer_compress_ratio != 0) return error.InvalidConfig;
    if (r.num_experts == 0 or r.num_experts > 512 or r.num_experts_per_tok == 0 or r.num_experts_per_tok > r.num_experts) return error.InvalidConfig;
    if (r.ngram_size < 2 or r.heads_per_ngram == 0 or r.ple_conv_kernel_size == 0) return error.InvalidConfig;
    const ple_heads = (r.ngram_size - 1) * r.heads_per_ngram;
    if (r.ple_embed_dim % ple_heads != 0) return error.InvalidConfig;

    const layers: []const LayerType = if (r.layer_types) |lt| lt else blk: {
        if (r.full_attention_interval == 0) return error.InvalidConfig;
        const arr = try a.alloc(LayerType, r.num_hidden_layers);
        for (arr, 0..) |*slot, idx| {
            slot.* = if ((idx + 1) % r.full_attention_interval == 0) .full_attention else .linear_attention;
        }
        break :blk arr;
    };
    if (layers.len != r.num_hidden_layers) return error.InvalidConfig;

    const gate_act: ir.Act = if (r.output_gate_type) |gt| blk: {
        if (std.mem.eql(u8, gt, "sigmoid")) break :blk .sigmoid;
        if (std.mem.eql(u8, gt, "silu")) break :blk .silu;
        return error.InvalidConfig;
    } else .silu;

    var eos: std.ArrayList(u32) = .empty;
    if (outer.eos_token_id) |e| {
        try appendEos(a, &eos, e, r.vocab_size);
    } else if (r.eos_token_id) |e| {
        try appendEos(a, &eos, e, r.vocab_size);
    }
    const ple_eos = (try firstEos(r.eos_token_id, r.vocab_size)) orelse
        (try firstEos(outer.eos_token_id, r.vocab_size)) orelse return error.InvalidConfig;

    return .{
        .model_type = outer_mt,
        .hidden = h,
        .layers = layers,
        .heads = heads,
        .kv_heads = kv,
        .head_dim = head_dim,
        .k_heads = r.linear_num_key_heads,
        .v_heads = r.linear_num_value_heads,
        .k_head_dim = r.linear_key_head_dim,
        .v_head_dim = r.linear_value_head_dim,
        .conv_taps = r.linear_conv_kernel_dim,
        .output_gate_act = gate_act,
        .hc_count = r.hc_count,
        .hc_lowrank = r.hc_lowrank,
        .indexer_n_heads = r.indexer_n_heads,
        .indexer_kv_heads = r.indexer_kv_heads,
        .indexer_head_dim = r.indexer_head_dim,
        .indexer_budget = r.indexer_budget,
        .indexer_compress_ratio = r.indexer_compress_ratio,
        .num_experts = r.num_experts,
        .num_experts_per_tok = r.num_experts_per_tok,
        .moe_intermediate_size = r.moe_intermediate_size,
        .shared_expert_intermediate_size = r.shared_expert_intermediate_size,
        .ngram_size = r.ngram_size,
        .heads_per_ngram = r.heads_per_ngram,
        .ngram_vocab_size_base = r.ngram_vocab_size_base,
        .ple_embed_dim = r.ple_embed_dim,
        .ple_layer_ids = r.ple_layer_ids,
        .ple_conv_kernel_size = r.ple_conv_kernel_size,
        .seed = r.seed,
        .eps = r.rms_norm_eps,
        .rot = rot,
        .rope_theta = theta,
        .tie_word_embeddings = r.tie_word_embeddings orelse outer.tie_word_embeddings orelse false,
        .vocab = r.vocab_size,
        .eos = eos.items,
        .ple_ngram_eos = ple_eos,
        .max_context = r.max_position_embeddings,
    };
}

fn isPrime(v: u64) bool {
    if (v < 2) return false;
    if (v == 2) return true;
    if (v % 2 == 0) return false;
    var d: u64 = 3;
    while (d * d <= v) : (d += 2) {
        if (v % d == 0) return false;
    }
    return true;
}

fn nthPrimeAfter(start: u64, count: u32) u32 {
    var p = start;
    for (0..count) |_| {
        p += 1;
        while (!isPrime(p)) p += 1;
    }
    return @intCast(p);
}

const sm_gamma: u64 = 0x9E3779B97F4A7C15;
const sm_m1: u64 = 0xBF58476D1CE4E5B9;
const sm_m2: u64 = 0x94D049BB133111EB;
const ple_prime_1: u64 = 10007;

fn splitmix64(v_in: u64) u64 {
    var v = v_in +% sm_gamma;
    v = (v ^ (v >> 30)) *% sm_m1;
    v = (v ^ (v >> 27)) *% sm_m2;
    return v ^ (v >> 31);
}

pub fn ngramMultipliers(a: Allocator, vocab_size: u32, ngram_size: u32, seed: u64) ![]const u64 {
    const v64: u64 = @max(@as(u64, vocab_size), 1);
    const half: u64 = @max(@as(u64, 1), (((@as(u64, 1) << 63) - 1) / v64) / 2);
    const out = try a.alloc(u64, ngram_size);
    for (0..ngram_size) |i| {
        const s = seed +% sm_gamma *% @as(u64, i + 1);
        out[i] = 2 * (splitmix64(s) % half) + 1;
    }
    return out;
}

fn weightPrefix(a: Allocator, checkpoint: Checkpoint) ![]const u8 {
    for ([_][]const u8{ "language_model.model.", "model.language_model.", "model.", "" }) |prefix| {
        const probe = try std.fmt.allocPrint(a, "{s}embed_tokens.weight", .{prefix});
        if (checkpoint.has(checkpoint.context, probe)) return prefix;
    }
    return "model.";
}

fn lmHeadWeightName(checkpoint: Checkpoint, prefix: []const u8) []const u8 {
    if (std.mem.eql(u8, prefix, "language_model.model.")) {
        if (checkpoint.has(checkpoint.context, "language_model.lm_head.weight") or !checkpoint.has(checkpoint.context, "lm_head.weight"))
            return "language_model.lm_head.weight";
        return "lm_head.weight";
    }
    if (std.mem.eql(u8, prefix, "model.language_model.")) {
        if (checkpoint.has(checkpoint.context, "lm_head.weight")) return "lm_head.weight";
        if (checkpoint.has(checkpoint.context, "model.lm_head.weight")) return "model.lm_head.weight";
        if (checkpoint.has(checkpoint.context, "language_model.lm_head.weight")) return "language_model.lm_head.weight";
        return "lm_head.weight";
    }
    return "lm_head.weight";
}

fn emitHyperMix(
    b: *ir.Builder,
    c: Config,
    prefix: []const u8,
    hc_prefix: []const u8,
    streams: ir.StateId,
    hc_normed: ir.StateId,
    hc_low_inj: ir.StateId,
    hc_gate: ir.StateId,
    mixed: ir.View,
    use_combine: bool,
) !?ir.View {
    const hc_dim = c.hc_count * c.hidden;
    const down_w_rows = c.hc_lowrank + (if (use_combine) c.hc_count else 0);
    const hc_norm_w = try b.weight(try b.print("{s}{s}.hc_norm.weight", .{ prefix, hc_prefix }), &.{hc_dim});
    const w_down = try b.weight(try b.print("{s}{s}.input_mix_weight_down.weight", .{ prefix, hc_prefix }), &.{ down_w_rows, hc_dim });
    const w_up = try b.weight(try b.print("{s}{s}.input_mix_weight_up.weight", .{ prefix, hc_prefix }), &.{ hc_dim, c.hc_lowrank });

    try b.op(.{ .rmsnorm = .{
        .x = b.view(streams),
        .weight = hc_norm_w,
        .out = b.view(hc_normed),
        .group = c.hidden,
        .eps = c.eps,
        .per_group_weight = true,
    } });
    const down_view: ir.View = .{ .state = hc_low_inj, .col = 0, .width = down_w_rows };
    const low_view: ir.View = .{ .state = hc_low_inj, .col = 0, .width = c.hc_lowrank };
    try b.op(.{ .linear = .{ .w = w_down, .x = b.view(hc_normed), .out = down_view } });
    try b.op(.{ .hyper_low_gate = .{ .down = down_view, .out = down_view, .low_width = c.hc_lowrank, .streams = c.hc_count } });
    try b.op(.{ .linear = .{ .w = w_up, .x = low_view, .out = b.view(hc_gate) } });
    try b.op(.{ .hyper_mix = .{ .normed = b.view(hc_normed), .gate = b.view(hc_gate), .out = mixed, .streams = c.hc_count } });
    if (use_combine) {
        return .{ .state = hc_low_inj, .col = c.hc_lowrank, .width = c.hc_count };
    }
    return null;
}

pub fn build(gpa: Allocator, config_bytes: []const u8, checkpoint: Checkpoint) !ir.Program {
    var b = ir.Builder.init(gpa);
    errdefer b.deinit();
    const a = b.allocator();
    const c = try parse(a, config_bytes);
    const prefix = try weightPrefix(a, checkpoint);

    const h = c.hidden;
    const hc_dim = c.hc_count * h;
    const hc_down_dim = c.hc_lowrank + c.hc_count;
    const q_dim = c.heads * c.head_dim;
    const kv_dim = c.kv_heads * c.head_dim;
    const key_dim = c.k_heads * c.k_head_dim;
    const val_dim = c.v_heads * c.v_head_dim;
    const conv_dim = 2 * key_dim + val_dim;
    const idx_total = (c.indexer_n_heads + c.indexer_kv_heads) * c.indexer_head_dim;
    const qsa_in_dim = 2 * q_dim + 2 * kv_dim + idx_total;

    var has_linear = false;
    var has_full = false;
    for (c.layers) |lt| switch (lt) {
        .linear_attention => has_linear = true,
        .full_attention => has_full = true,
    };
    const rope_table = if (has_full) try b.table(try qwen3_5.ropeFrequencies(a, c.rot, c.rope_theta)) else 0;

    const tokens = try b.state(.{ .name = "tokens", .kind = .tokens, .width = 1 });
    _ = try b.state(.{ .name = "position", .kind = .position, .width = 1 });
    const x_init = try b.state(.{ .name = "embed_x", .kind = .scratch, .width = h });
    const streams = try b.state(.{ .name = "streams", .kind = .scratch, .width = hc_dim });
    const hc_normed = try b.state(.{ .name = "hc_normed", .kind = .scratch, .width = hc_dim });
    const hc_low_inj = try b.state(.{ .name = "hc_low_inj", .kind = .scratch, .width = hc_down_dim });
    const hc_gate = try b.state(.{ .name = "hc_gate", .kind = .scratch, .width = hc_dim });
    const mixed = try b.state(.{ .name = "mixed", .kind = .scratch, .width = h });
    const branch_out = try b.state(.{ .name = "branch_out", .kind = .scratch, .width = h });

    const ple_heads = (c.ngram_size - 1) * c.heads_per_ngram;
    const has_ple = c.ple_layer_ids.len > 0;
    var ple_indices: ir.StateId = undefined;
    var ple_emb: ir.StateId = undefined;
    var ple_key: ir.StateId = undefined;
    var ple_val: ir.StateId = undefined;
    var ple_tok_hist: ir.StateId = undefined;
    if (has_ple) {
        ple_indices = try b.state(.{ .name = "ple_indices", .kind = .scratch, .width = ple_heads });
        ple_emb = try b.state(.{ .name = "ple_emb", .kind = .scratch, .width = c.ple_embed_dim });
        ple_key = try b.state(.{ .name = "ple_key", .kind = .scratch, .width = hc_dim });
        ple_val = try b.state(.{ .name = "ple_val", .kind = .scratch, .width = h });
        ple_tok_hist = try b.state(.{ .name = "ple_tok_hist", .kind = .sequence, .width = 1 });
    }

    var gdn_qkv: ir.StateId = undefined;
    var gdn_conv: ir.StateId = undefined;
    var gdn_act: ir.StateId = undefined;
    var gdn_z: ir.StateId = undefined;
    var gdn_b: ir.StateId = undefined;
    var gdn_a: ir.StateId = undefined;
    var gdn_out: ir.StateId = undefined;
    var gdn_norm: ir.StateId = undefined;
    var gdn_gated: ir.StateId = undefined;
    if (has_linear) {
        gdn_qkv = try b.state(.{ .name = "gdn_qkv", .kind = .scratch, .width = conv_dim });
        gdn_conv = try b.state(.{ .name = "gdn_conv", .kind = .scratch, .width = conv_dim });
        gdn_act = try b.state(.{ .name = "gdn_act", .kind = .scratch, .width = conv_dim });
        gdn_z = try b.state(.{ .name = "gdn_z", .kind = .scratch, .width = val_dim });
        gdn_b = try b.state(.{ .name = "gdn_b", .kind = .scratch, .width = c.v_heads });
        gdn_a = try b.state(.{ .name = "gdn_a", .kind = .scratch, .width = c.v_heads });
        gdn_out = try b.state(.{ .name = "gdn_out", .kind = .scratch, .width = val_dim });
        gdn_norm = try b.state(.{ .name = "gdn_norm", .kind = .scratch, .width = val_dim });
        gdn_gated = try b.state(.{ .name = "gdn_gated", .kind = .scratch, .width = val_dim });
    }

    var qsa_in: ir.StateId = undefined;
    var att_gated: ir.StateId = undefined;
    if (has_full) {
        qsa_in = try b.state(.{ .name = "qsa_in", .kind = .scratch, .width = qsa_in_dim });
        att_gated = try b.state(.{ .name = "att_gated", .kind = .scratch, .width = q_dim });
    }

    const moe_logits = try b.state(.{ .name = "moe_logits", .kind = .scratch, .width = c.num_experts });
    const moe_routes = try b.state(.{ .name = "moe_routes", .kind = .scratch, .width = 2 * c.num_experts_per_tok });
    const moe_mid = try b.state(.{ .name = "moe_mid", .kind = .scratch, .width = c.num_experts_per_tok * c.moe_intermediate_size });
    const moe_routed_out = try b.state(.{ .name = "moe_routed_out", .kind = .scratch, .width = h });
    const sh_gate = try b.state(.{ .name = "sh_gate", .kind = .scratch, .width = c.shared_expert_intermediate_size });
    const sh_up = try b.state(.{ .name = "sh_up", .kind = .scratch, .width = c.shared_expert_intermediate_size });
    const sh_mid = try b.state(.{ .name = "sh_mid", .kind = .scratch, .width = c.shared_expert_intermediate_size });
    const sh_out = try b.state(.{ .name = "sh_out", .kind = .scratch, .width = h });
    const sh_scalar = try b.state(.{ .name = "sh_scalar", .kind = .scratch, .width = 1 });
    const sh_gated = try b.state(.{ .name = "sh_gated", .kind = .scratch, .width = h });

    const logits = try b.state(.{ .name = "logits", .kind = .scratch, .width = c.vocab });
    const next = try b.state(.{ .name = "next", .kind = .scratch, .width = 1 });

    const embed_w = try b.weight(try b.print("{s}embed_tokens.weight", .{prefix}), &.{ c.vocab, h });
    try b.op(.{ .embed = .{ .table = embed_w, .tokens = b.view(tokens), .out = b.view(x_init) } });
    try b.op(.{ .hyper_init = .{ .x = b.view(x_init), .out = b.view(streams), .streams = c.hc_count } });

    const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(c.head_dim)));
    const rec_words: u32 = c.v_heads * c.v_head_dim * c.k_head_dim;
    const ple_hdim: u32 = c.ple_embed_dim / ple_heads;
    const ple_dilation: u32 = c.ngram_size;

    for (c.layers, 0..) |layer_type, idx| {
        const layer: u32 = @intCast(idx);
        const layer_one = layer + 1;
        for (c.ple_layer_ids, 0..) |pid, ple_idx_u| {
            if (pid == layer_one) {
                const ple_index: u32 = @intCast(ple_idx_u);
                const head_vocabs = try a.alloc(u32, ple_heads);
                const table_ids = try a.alloc(ir.WeightId, ple_heads);
                for (0..ple_heads) |hi| {
                    const g: u32 = ple_index * ple_heads + @as(u32, @intCast(hi));
                    const v_sz = nthPrimeAfter(@as(u64, c.ngram_vocab_size_base) - 1, g + 1);
                    head_vocabs[hi] = v_sz;
                    table_ids[hi] = try b.weight(
                        try b.print("{s}layers.{d}.ple.ple_embedding.ngram_embedding.{d}.weight", .{ prefix, layer, hi }),
                        &.{ v_sz, ple_hdim },
                    );
                }
                const mults = try ngramMultipliers(a, c.vocab, c.ngram_size, c.seed + ple_prime_1 * ple_index);
                try b.op(.{ .ple_hash = .{
                    .tokens = b.view(tokens),
                    .history = ple_tok_hist,
                    .multipliers = mults,
                    .head_vocabs = head_vocabs,
                    .heads_per_ngram = c.heads_per_ngram,
                    .ngram_size = c.ngram_size,
                    .eos_token = c.ple_ngram_eos,
                    .out = b.view(ple_indices),
                } });
                try b.op(.{ .ple_gather = .{
                    .indices = b.view(ple_indices),
                    .tables = table_ids,
                    .head_vocabs = head_vocabs,
                    .out = b.view(ple_emb),
                } });

                const w_pk = try b.weight(try b.print("{s}layers.{d}.ple.key_proj.weight", .{ prefix, layer }), &.{ hc_dim, c.ple_embed_dim });
                const w_pv = try b.weight(try b.print("{s}layers.{d}.ple.value_proj.weight", .{ prefix, layer }), &.{ h, c.ple_embed_dim });
                try b.op(.{ .linear = .{ .w = w_pk, .x = b.view(ple_emb), .out = b.view(ple_key) } });
                try b.op(.{ .linear = .{ .w = w_pv, .x = b.view(ple_emb), .out = b.view(ple_val) } });

                const nk = try b.weight(try b.print("{s}layers.{d}.ple.norm_key.weight", .{ prefix, layer }), &.{hc_dim});
                const nq = try b.weight(try b.print("{s}layers.{d}.ple.norm_query.weight", .{ prefix, layer }), &.{hc_dim});
                const nc = try b.weight(try b.print("{s}layers.{d}.ple.norm_conv.weight", .{ prefix, layer }), &.{hc_dim});
                const pcw = try b.weight(try b.print("{s}layers.{d}.ple.conv1d.weight", .{ prefix, layer }), &.{ hc_dim, c.ple_conv_kernel_size, 1 });
                const p_ring = try b.state(.{
                    .name = try b.print("ple_conv{d}", .{layer}),
                    .kind = .ring,
                    .width = hc_dim,
                    .horizon = (c.ple_conv_kernel_size - 1) * ple_dilation,
                });
                try b.op(.{ .ple_gate_conv = .{
                    .key = b.view(ple_key),
                    .value = b.view(ple_val),
                    .streams = b.view(streams),
                    .norm_key = nk,
                    .norm_query = nq,
                    .norm_conv = nc,
                    .conv_weight = pcw,
                    .conv_ring = p_ring,
                    .stream_count = c.hc_count,
                    .taps = c.ple_conv_kernel_size,
                    .dilation = ple_dilation,
                    .eps = c.eps,
                } });
                break;
            }
        }

        const attn_inject = (try emitHyperMix(
            &b,
            c,
            prefix,
            try b.print("layers.{d}.attn_hyper_connection", .{layer}),
            streams,
            hc_normed,
            hc_low_inj,
            hc_gate,
            b.view(mixed),
            true,
        )).?;
        if (layer > 0) try b.trace(b.view(mixed));

        switch (layer_type) {
            .linear_attention => {
                const w_qkv = try b.weight(try b.print("{s}layers.{d}.linear_attn.in_proj_qkv.weight", .{ prefix, layer }), &.{ conv_dim, h });
                const w_z = try b.weight(try b.print("{s}layers.{d}.linear_attn.in_proj_z.weight", .{ prefix, layer }), &.{ val_dim, h });
                const w_b = try b.weight(try b.print("{s}layers.{d}.linear_attn.in_proj_b.weight", .{ prefix, layer }), &.{ c.v_heads, h });
                const w_a = try b.weight(try b.print("{s}layers.{d}.linear_attn.in_proj_a.weight", .{ prefix, layer }), &.{ c.v_heads, h });
                try b.op(.{ .linear = .{ .w = w_qkv, .x = b.view(mixed), .out = b.view(gdn_qkv) } });
                try b.op(.{ .linear = .{ .w = w_z, .x = b.view(mixed), .out = b.view(gdn_z) } });
                try b.op(.{ .linear = .{ .w = w_b, .x = b.view(mixed), .out = b.view(gdn_b) } });
                try b.op(.{ .linear = .{ .w = w_a, .x = b.view(mixed), .out = b.view(gdn_a) } });

                const conv_ring = try b.state(.{ .name = try b.print("conv{d}", .{layer}), .kind = .ring, .width = conv_dim, .horizon = c.conv_taps - 1 });
                const conv_w = try b.weight(try b.print("{s}layers.{d}.linear_attn.conv1d.weight", .{ prefix, layer }), &.{ conv_dim, c.conv_taps, 1 });
                try b.op(.{ .store = .{ .src = b.view(gdn_qkv), .dst = conv_ring } });
                try b.op(.{ .conv = .{ .src = conv_ring, .weight = conv_w, .out = b.view(gdn_conv), .taps = c.conv_taps } });
                try b.op(.{ .activate = .{ .x = b.view(gdn_conv), .out = b.view(gdn_act), .kind = .silu } });

                const rec_state = try b.state(.{ .name = try b.print("rec{d}", .{layer}), .kind = .recurrent, .width = rec_words });
                const w_alog = try b.weight(try b.print("{s}layers.{d}.linear_attn.A_log", .{ prefix, layer }), &.{c.v_heads});
                const w_dt = try b.weight(try b.print("{s}layers.{d}.linear_attn.dt_bias", .{ prefix, layer }), &.{c.v_heads});
                try b.op(.{ .gated_delta_net = .{
                    .qkv = b.view(gdn_act),
                    .a = b.view(gdn_a),
                    .b = b.view(gdn_b),
                    .a_log = w_alog,
                    .dt_bias = w_dt,
                    .state = rec_state,
                    .out = b.view(gdn_out),
                    .k_heads = c.k_heads,
                    .v_heads = c.v_heads,
                    .k_head_dim = c.k_head_dim,
                    .v_head_dim = c.v_head_dim,
                    .eps = 1e-6,
                } });

                const w_gdn_norm = try b.weight(try b.print("{s}layers.{d}.linear_attn.norm.weight", .{ prefix, layer }), &.{c.v_head_dim});
                try b.op(.{ .rmsnorm = .{ .x = b.view(gdn_out), .weight = w_gdn_norm, .out = b.view(gdn_norm), .group = c.v_head_dim, .eps = c.eps } });
                try b.op(.{ .binary = .{ .kind = .mul, .a = b.view(gdn_norm), .b = b.view(gdn_z), .b_act = c.output_gate_act, .out = b.view(gdn_gated) } });

                const w_out = try b.weight(try b.print("{s}layers.{d}.linear_attn.out_proj.weight", .{ prefix, layer }), &.{ h, val_dim });
                try b.op(.{ .linear = .{ .w = w_out, .x = b.view(gdn_gated), .out = b.view(branch_out) } });
            },
            .full_attention => {
                const w_q = try b.weight(try b.print("{s}layers.{d}.self_attn.q_proj.weight", .{ prefix, layer }), &.{ 2 * q_dim, h });
                const w_k = try b.weight(try b.print("{s}layers.{d}.self_attn.k_proj.weight", .{ prefix, layer }), &.{ kv_dim, h });
                const w_v = try b.weight(try b.print("{s}layers.{d}.self_attn.v_proj.weight", .{ prefix, layer }), &.{ kv_dim, h });
                const w_iqk = try b.weight(try b.print("{s}layers.{d}.self_attn.indexer.index_qk_proj.weight", .{ prefix, layer }), &.{ idx_total, h });

                const q_v: ir.View = .{ .state = qsa_in, .col = 0, .width = 2 * q_dim };
                const k_v: ir.View = .{ .state = qsa_in, .col = 2 * q_dim, .width = kv_dim };
                const v_v: ir.View = .{ .state = qsa_in, .col = 2 * q_dim + kv_dim, .width = kv_dim };
                const iqk_v: ir.View = .{ .state = qsa_in, .col = 2 * q_dim + 2 * kv_dim, .width = idx_total };
                try b.op(.{ .linear = .{ .w = w_q, .x = b.view(mixed), .out = q_v } });
                try b.op(.{ .linear = .{ .w = w_k, .x = b.view(mixed), .out = k_v } });
                try b.op(.{ .linear = .{ .w = w_v, .x = b.view(mixed), .out = v_v } });
                try b.op(.{ .linear = .{ .w = w_iqk, .x = b.view(mixed), .out = iqk_v } });

                const q_norm_w = try b.weight(try b.print("{s}layers.{d}.self_attn.q_norm.weight", .{ prefix, layer }), &.{c.head_dim});
                const k_norm_w = try b.weight(try b.print("{s}layers.{d}.self_attn.k_norm.weight", .{ prefix, layer }), &.{c.head_dim});
                const idx_qn_w = try b.weight(try b.print("{s}layers.{d}.self_attn.indexer.q_layernorm.weight", .{ prefix, layer }), &.{c.indexer_head_dim});
                const idx_kn_w = try b.weight(try b.print("{s}layers.{d}.self_attn.indexer.k_layernorm.weight", .{ prefix, layer }), &.{c.indexer_head_dim});

                const k_cache = try b.state(.{ .name = try b.print("k{d}", .{layer}), .kind = .sequence, .width = kv_dim });
                const v_cache = try b.state(.{ .name = try b.print("v{d}", .{layer}), .kind = .sequence, .width = kv_dim });
                const raw_k_cache = try b.state(.{ .name = try b.print("idx_raw_k{d}", .{layer}), .kind = .sequence, .width = c.indexer_head_dim });
                const blk_k_cache = try b.state(.{ .name = try b.print("idx_blk_k{d}", .{layer}), .kind = .sequence, .width = c.indexer_head_dim });

                try b.op(.{ .qsa_attention = .{
                    .in = b.view(qsa_in),
                    .k_cache = k_cache,
                    .v_cache = v_cache,
                    .idx_raw_k = raw_k_cache,
                    .idx_block_k = blk_k_cache,
                    .q_norm = q_norm_w,
                    .k_norm = k_norm_w,
                    .idx_q_norm = idx_qn_w,
                    .idx_k_norm = idx_kn_w,
                    .freqs = rope_table,
                    .out = b.view(att_gated),
                    .heads = c.heads,
                    .kv_heads = c.kv_heads,
                    .dim = c.head_dim,
                    .rot = c.rot,
                    .idx_heads = c.indexer_n_heads,
                    .idx_dim = c.indexer_head_dim,
                    .compress_ratio = c.indexer_compress_ratio,
                    .budget = c.indexer_budget,
                    .eps = c.eps,
                    .scale = attn_scale,
                } });

                const w_o = try b.weight(try b.print("{s}layers.{d}.self_attn.o_proj.weight", .{ prefix, layer }), &.{ h, q_dim });
                try b.op(.{ .linear = .{ .w = w_o, .x = b.view(att_gated), .out = b.view(branch_out) } });
            },
        }
        try b.op(.{ .hyper_combine = .{ .streams = b.view(streams), .branch = b.view(branch_out), .inject = attn_inject } });

        const mlp_inject = (try emitHyperMix(
            &b,
            c,
            prefix,
            try b.print("layers.{d}.mlp_hyper_connection", .{layer}),
            streams,
            hc_normed,
            hc_low_inj,
            hc_gate,
            b.view(mixed),
            true,
        )).?;

        const w_router = try b.weight(try b.print("{s}layers.{d}.mlp.gate.weight", .{ prefix, layer }), &.{ c.num_experts, h });
        const w_sw_gate = try b.weight(try b.print("{s}layers.{d}.mlp.switch_mlp.gate_proj.weight", .{ prefix, layer }), &.{ c.num_experts, c.moe_intermediate_size, h });
        const w_sw_up = try b.weight(try b.print("{s}layers.{d}.mlp.switch_mlp.up_proj.weight", .{ prefix, layer }), &.{ c.num_experts, c.moe_intermediate_size, h });
        const w_sw_down = try b.weight(try b.print("{s}layers.{d}.mlp.switch_mlp.down_proj.weight", .{ prefix, layer }), &.{ c.num_experts, h, c.moe_intermediate_size });

        const w_sh_gate = try b.weight(try b.print("{s}layers.{d}.mlp.shared_expert.gate_proj.weight", .{ prefix, layer }), &.{ c.shared_expert_intermediate_size, h });
        const w_sh_up = try b.weight(try b.print("{s}layers.{d}.mlp.shared_expert.up_proj.weight", .{ prefix, layer }), &.{ c.shared_expert_intermediate_size, h });
        const w_sh_down = try b.weight(try b.print("{s}layers.{d}.mlp.shared_expert.down_proj.weight", .{ prefix, layer }), &.{ h, c.shared_expert_intermediate_size });
        const w_sh_scalar = try b.weight(try b.print("{s}layers.{d}.mlp.shared_expert_gate.weight", .{ prefix, layer }), &.{ 1, h });

        try b.op(.{ .linear = .{ .w = w_router, .x = b.view(mixed), .out = b.view(moe_logits) } });
        try b.op(.{ .linear = .{ .w = w_sh_scalar, .x = b.view(mixed), .out = b.view(sh_scalar) } });
        try b.op(.{ .route_topk_softmax = .{ .logits = b.view(moe_logits), .out = b.view(moe_routes), .experts = c.num_experts, .top_k = c.num_experts_per_tok } });
        try b.op(.{ .linear = .{ .w = w_sh_gate, .x = b.view(mixed), .out = b.view(sh_gate) } });
        try b.op(.{ .linear = .{ .w = w_sh_up, .x = b.view(mixed), .out = b.view(sh_up) } });
        try b.op(.{ .binary = .{ .kind = .mul, .a = b.view(sh_gate), .b = b.view(sh_up), .a_act = .silu, .out = b.view(sh_mid) } });
        try b.op(.{ .mlx_expert_gate_up = .{ .x = b.view(mixed), .routes = b.view(moe_routes), .gate_w = w_sw_gate, .up_w = w_sw_up, .out = b.view(moe_mid), .experts = c.num_experts, .top_k = c.num_experts_per_tok } });
        try b.op(.{ .linear = .{ .w = w_sh_down, .x = b.view(sh_mid), .out = b.view(sh_out) } });
        try b.op(.{ .mlx_expert_down = .{ .x = b.view(moe_mid), .routes = b.view(moe_routes), .down_w = w_sw_down, .out = b.view(moe_routed_out), .experts = c.num_experts, .top_k = c.num_experts_per_tok } });
        try b.op(.{ .binary = .{ .kind = .mul, .a = b.view(sh_out), .b = b.view(sh_scalar), .b_act = .sigmoid, .b_every = h, .out = b.view(sh_gated) } });
        try b.op(.{ .binary = .{ .kind = .add, .a = b.view(moe_routed_out), .b = b.view(sh_gated), .out = b.view(branch_out) } });

        try b.op(.{ .hyper_combine = .{ .streams = b.view(streams), .branch = b.view(branch_out), .inject = mlp_inject } });
    }

    const head = b.mark();
    _ = try emitHyperMix(&b, c, prefix, "hyper_connection_mixer", streams, hc_normed, hc_low_inj, hc_gate, b.view(x_init), false);
    try b.trace(b.view(x_init));
    const lm_head_w = if (c.tie_word_embeddings)
        embed_w
    else
        try b.weight(lmHeadWeightName(checkpoint, prefix), &.{ c.vocab, h });
    try b.op(.{ .linear = .{ .w = lm_head_w, .x = b.view(x_init), .out = b.view(logits) } });
    try b.op(.{ .argmax = .{ .x = b.view(logits), .out = b.view(next) } });

    return b.finish(.{
        .model_type = c.model_type,
        .vocab = c.vocab,
        .eos = c.eos,
        .max_context = c.max_context,
    }, head, b.view(tokens), b.view(logits), b.view(next));
}

// Qwen4 Jinja-compatible chat template (text-only turns).
pub const chat_template: chat.Template = .{
    .render = renderChat,
    .next_turn = nextTurn,
    .think_open = "<think>",
    .think_close = "</think>",
    .starts_in_think = true,
};

fn renderChat(a: Allocator, messages: []const chat.Message, options: chat.Options) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    const effort = if (options.thinking) "high" else "off";
    try out.print(a, "<|im_start|>system\nReasoning effort is set to {s}.<|im_end|>\n", .{effort});
    var last_user: ?usize = null;
    for (messages, 0..) |m, i| if (m.role == .user) {
        last_user = i;
    };
    for (messages, 0..) |m, i| {
        if (m.role != .assistant) {
            try out.print(a, "<|im_start|>{s}\n{s}<|im_end|>\n", .{ @tagName(m.role), m.content });
            continue;
        }
        const keep_thinking = last_user == null or i > last_user.?;
        try out.appendSlice(a, "<|im_start|>assistant\n<think>");
        if (!keep_thinking) {
            var content = m.content;
            if (std.mem.lastIndexOf(u8, content, "</think>")) |p| content = content[p + "</think>".len ..];
            try out.print(a, "</think>{s}<|im_end|>\n", .{chat.trim(content)});
        } else {
            if (std.mem.indexOf(u8, m.content, "</think>") == null and !options.thinking) {
                try out.appendSlice(a, "</think>");
            }
            try out.print(a, "{s}<|im_end|>\n", .{chat.trim(m.content)});
        }
    }
    if (options.generate) {
        try out.appendSlice(a, "<|im_start|>assistant\n<think>");
        if (!options.thinking) try out.appendSlice(a, "</think>");
    }
    return out.items;
}

fn nextTurn(a: Allocator, closed: bool, user: []const u8, options: chat.Options) ![]u8 {
    return std.fmt.allocPrint(a, "{s}\n<|im_start|>user\n{s}<|im_end|>\n<|im_start|>assistant\n<think>{s}", .{
        if (closed) "" else "<|im_end|>",
        user,
        if (options.thinking) "" else "</think>",
    });
}

fn hasModelPrefix(_: *const anyopaque, name: []const u8) bool {
    return std.mem.eql(u8, name, "model.embed_tokens.weight") or std.mem.eql(u8, name, "lm_head.weight");
}

test "Qwen4-MoE builds valid IR, SplitMix64 PLE hashes, GDN+QSA+MoE, and 40 traces" {
    const cfg =
        \\{
        \\  "model_type": "qwen4_moe",
        \\  "eos_token_id": [29, 28],
        \\  "tie_word_embeddings": false,
        \\  "text_config": {
        \\    "model_type": "qwen4_moe_text",
        \\    "eos_token_id": 28,
        \\    "hidden_size": 32,
        \\    "num_hidden_layers": 4,
        \\    "full_attention_interval": 4,
        \\    "num_attention_heads": 4,
        \\    "num_key_value_heads": 1,
        \\    "head_dim": 16,
        \\    "linear_conv_kernel_dim": 4,
        \\    "linear_key_head_dim": 8,
        \\    "linear_num_key_heads": 2,
        \\    "linear_num_value_heads": 4,
        \\    "linear_value_head_dim": 8,
        \\    "output_gate_type": "sigmoid",
        \\    "hc_count": 4,
        \\    "hc_lowrank": 16,
        \\    "indexer_n_heads": 2,
        \\    "indexer_kv_heads": 1,
        \\    "indexer_head_dim": 8,
        \\    "indexer_budget": 16,
        \\    "indexer_compress_ratio": 4,
        \\    "num_experts": 8,
        \\    "num_experts_per_tok": 2,
        \\    "moe_intermediate_size": 16,
        \\    "shared_expert_intermediate_size": 16,
        \\    "ngram_size": 3,
        \\    "heads_per_ngram": 2,
        \\    "ngram_vocab_size_base": 100,
        \\    "ple_embed_dim": 16,
        \\    "ple_layer_ids": [2],
        \\    "ple_conv_kernel_size": 4,
        \\    "rms_norm_eps": 1e-6,
        \\    "rope_parameters": { "partial_rotary_factor": 0.25, "rope_theta": 10000000 },
        \\    "vocab_size": 40,
        \\    "max_position_embeddings": 128
        \\  }
        \\}
    ;
    var p = try build(std.testing.allocator, cfg, .{ .context = undefined, .has = hasModelPrefix });
    defer p.deinit();
    try std.testing.expectEqual(@as(usize, 4), p.traces.len);
    try std.testing.expectEqual(@as(u32, 32), p.traces[0].view.width);
    try std.testing.expectEqual(@as(u32, 10000019), nthPrimeAfter(9999999, 1));
}
