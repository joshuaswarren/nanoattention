//! The language engine for an app: a checkpoint folder in, a reply out.
//! What `nano run MODEL "prompt"` does, without the terminal: the model's
//! chat template around a system and a user message, the prompt prefilled,
//! tokens decoded greedily until the model stops, the reply as text.
//!
//!   const nano = @import("nano");
//!   const model = try nano.Model.load(gpa, "/path/to/LFM3-1.7B-MLX-4bit", .{});
//!   defer model.deinit();
//!   const reply = try model.generate(gpa, "Answer briefly.", "Why is the sky blue?", .{ .max_tokens = 128 });
//!
//! One model at a time, used from one thread, and loaded and freed on that
//! same thread: the Metal bridge keeps an autorelease pool from `load` to
//! `deinit`, and pools belong to the thread that made them. Not the main
//! thread, whose run loop empties its pools.
const std = @import("std");
const chat = @import("chat.zig");
const exec = @import("exec.zig");
const frontend = @import("frontend.zig");
const loader = @import("loader.zig");
const tokenizer = @import("tokenizer.zig");
const Knobs = @import("knobs.zig").Knobs;
const metal = @import("weights").metal;

const preset = @embedFile("presets/exact.json");
const qwen4_preset = @embedFile("presets/qwen4.json");

/// One turn of a conversation: `.system`, `.user` or `.assistant`, and its text.
pub const Message = chat.Message;

pub const Options = struct {
    /// The longest prompt and reply together, in tokens.
    context: u32 = 2048,
    /// Tokens prefilled at once. The engine's scratch is this many rows
    /// (about 0.7 MB each for LFM3): the CLI's 1024 is for long prompts.
    batch: u32 = 256,
    /// Knob d2_gate: the next token's forward waits on the GPU while the
    /// host reads this one. Faster, and it keeps the GPU spinning meanwhile:
    /// off by default for an app that shares the GPU with something else.
    gate: bool = false,
};

/// When a reply ends, besides the model stopping by itself.
pub const Limits = struct {
    max_tokens: u32 = 256,
    /// The reply ends once it contains this (which stays in it): the close
    /// of a format asked for, when the model would go on to repeat itself.
    until: ?[]const u8 = null,
    /// Set from another thread, ends the reply where it is.
    stop: ?*const std.atomic.Value(bool) = null,
};

pub const Model = struct {
    gpa: std.mem.Allocator,
    /// What the weight store and the program's setup were allocated from.
    arena: std.heap.ArenaAllocator,
    loaded: *loader.Loaded,
    tok: tokenizer.Tokenizer,
    template: chat.Template,
    /// The ids that open and close a reasoning segment, when the tokenizer has them.
    think_open: ?u32,
    think_close: ?u32,
    /// The tokens the engine's state holds, from position 0: a prompt that
    /// begins the same way (the same system message and examples) is only
    /// read from where it differs.
    held: std.ArrayList(u32) = .empty,

    pub fn load(gpa: std.mem.Allocator, directory: []const u8, options: Options) !*Model {
        const m = try gpa.create(Model);
        errdefer gpa.destroy(m);
        m.gpa = gpa;
        m.arena = .init(gpa);
        errdefer m.arena.deinit();
        const a = m.arena.allocator();

        const config = try loader.readFile(a, try std.fs.path.join(a, &.{ directory, "config.json" }));
        const model_type = try exec.modelType(a, config);
        m.template = frontend.chatTemplate(model_type) orelse return error.NoChatTemplate;

        const is_qwen4 = std.mem.eql(u8, model_type, "qwen4_moe") or std.mem.eql(u8, model_type, "qwen4_moe_text");
        var knobs = try Knobs.parseJson(a, if (is_qwen4) qwen4_preset else preset);
        knobs.batch = options.batch;
        knobs.scratch_reuse = true;
        knobs.d2_gate = options.gate;
        if (!options.gate) knobs.d2_spin = false;
        try knobs.validate();
        m.loaded = try loader.load(gpa, a, directory, knobs, options.context, .{});
        errdefer {
            m.loaded.deinit();
            gpa.destroy(m.loaded);
        }

        const map = try metal.Mapping.open(a, try std.fs.path.join(a, &.{ directory, "tokenizer.json" }));
        defer map.deinit();
        var diag: tokenizer.Diagnostic = .{};
        m.tok = try tokenizer.Tokenizer.init(gpa, map.bytes, &diag);
        m.think_open = m.tok.addedId(m.template.think_open);
        m.think_close = m.tok.addedId(m.template.think_close);
        m.held = .empty;
        return m;
    }

    pub fn deinit(m: *Model) void {
        const gpa = m.gpa;
        m.held.deinit(gpa);
        m.tok.deinit();
        m.loaded.deinit();
        gpa.destroy(m.loaded);
        m.arena.deinit();
        gpa.destroy(m);
    }

    /// The model's reply to `user` (after `system`, if given): `reply` for a
    /// conversation of one turn.
    pub fn generate(m: *Model, gpa: std.mem.Allocator, system: ?[]const u8, user: []const u8, limits: Limits) ![]u8 {
        var messages: [2]Message = undefined;
        var count: usize = 0;
        if (system) |s| {
            messages[count] = .{ .role = .system, .content = s };
            count += 1;
        }
        messages[count] = .{ .role = .user, .content = user };
        return m.reply(gpa, messages[0 .. count + 1], limits);
    }

    /// The model's next turn in `messages` (a system message first, if any;
    /// then user and assistant turns, the last one the user's), decoded
    /// greedily: the same reply every time. Earlier assistant turns are
    /// examples of how to answer as much as they are history. Nothing of
    /// one call shows in the next; a prompt that starts as the last one did
    /// is only quicker to read. The caller frees the reply.
    pub fn reply(m: *Model, gpa: std.mem.Allocator, messages: []const Message, limits: Limits) ![]u8 {
        var arena: std.heap.ArenaAllocator = .init(gpa);
        defer arena.deinit();
        const a = arena.allocator();
        const engine = &m.loaded.engine;

        const clean = try a.alloc(Message, messages.len);
        for (clean, messages) |*c, msg| c.* = .{ .role = msg.role, .content = try sanitized(a, msg.content) };
        const text = try m.template.render(a, clean, .{ .thinking = false, .generate = true });
        var prompt: std.ArrayList(u32) = .empty;
        try m.tok.encode(a, text, &prompt);
        if (prompt.items.len == 0) return error.EmptyPrompt;
        if (prompt.items.len >= engine.context) return error.PromptTooLong;

        // What the state already holds of this prompt stays: back to where
        // the two part (not all the way: the last token is read again, for
        // its logits), or from nothing when that cannot be done.
        var at: usize = 0;
        while (at < m.held.items.len and at + 1 < prompt.items.len and m.held.items[at] == prompt.items[at]) at += 1;
        if (at == 0 or engine.failed) at = 0 else engine.rewind(@intCast(at)) catch {
            at = 0;
        };
        if (at == 0) engine.reset();
        m.held.clearRetainingCapacity();
        errdefer m.held.clearRetainingCapacity();
        try m.held.appendSlice(m.gpa, prompt.items);

        // The prompt, a batch at a time; logits only for its last token.
        var row: u32 = 0;
        while (at < prompt.items.len) {
            const n = @min(engine.batch, prompt.items.len - at);
            const last = at + n == prompt.items.len;
            try engine.forward(prompt.items[at..][0..n], if (last) @intCast(n - 1) else @intCast(n));
            row = @intCast(n - 1);
            at += n;
        }

        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(gpa);
        var stream: tokenizer.Stream = .{};
        defer stream.deinit(gpa);
        var thinking = false;
        var made: u32 = 0;
        while (made < limits.max_tokens) {
            if (limits.stop) |flag| if (flag.load(.acquire)) break;
            const id = try engine.next(row);
            made += 1;
            if (std.mem.indexOfScalar(u32, m.loaded.program.meta.eos, id) != null) break;
            if (m.think_open != null and id == m.think_open.?) {
                thinking = true;
            } else if (m.think_close != null and id == m.think_close.?) {
                thinking = false;
            } else if (!thinking) try stream.push(gpa, &m.tok, id, true, &out);
            if (limits.until) |end| if (std.mem.indexOf(u8, out.items, end) != null) break;
            // The last token is not fed back: nothing follows it.
            if (made == limits.max_tokens or engine.position >= engine.context) break;
            try engine.forward(&.{id}, 0);
            row = 0;
        }
        try stream.finish(gpa, &out);
        return out.toOwnedSlice(gpa);
    }
};

/// Invalid UTF-8 becomes U+FFFD, as the tokenizer would make it.
fn sanitized(a: std.mem.Allocator, text: []const u8) ![]const u8 {
    var out: std.ArrayList(u8) = .empty;
    _ = try tokenizer.appendLossy(a, &out, text, true);
    return out.items;
}

test "a checkpoint answers, the same way twice (NANO_TEST_MODEL)" {
    const directory = std.c.getenv("NANO_TEST_MODEL") orelse return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const model = try Model.load(gpa, std.mem.span(directory), .{});
    defer model.deinit();
    const first = try model.generate(gpa, "Reply with the user's sentence, corrected. Nothing else.", "the quick brown fox jump over the lazy dog", .{ .max_tokens = 48 });
    defer gpa.free(first);
    const again = try model.generate(gpa, "Reply with the user's sentence, corrected. Nothing else.", "the quick brown fox jump over the lazy dog", .{ .max_tokens = 48 });
    defer gpa.free(again);
    try std.testing.expect(first.len > 0);
    try std.testing.expectEqualStrings(first, again);
    if (std.c.getenv("NANO_TEST_SHOW") != null) std.debug.print("reply: {s}\n", .{first});
}

test "turns given as examples are followed (NANO_TEST_MODEL, NANO_TEST_TURNS=FILE)" {
    // FILE: a system message on the first line, then lines "U: ..." and
    // "A: ..." as examples, then "?: ..." lines, each asked after the examples.
    const directory = std.c.getenv("NANO_TEST_MODEL") orelse return error.SkipZigTest;
    const file = std.c.getenv("NANO_TEST_TURNS") orelse return error.SkipZigTest;
    const gpa = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const bytes = try loader.readFile(a, std.mem.span(file));
    var turns: std.ArrayList(Message) = .empty;
    var asks: std.ArrayList([]const u8) = .empty;
    var lines = std.mem.splitScalar(u8, bytes, '\n');
    try turns.append(a, .{ .role = .system, .content = lines.first() });
    while (lines.next()) |line| {
        if (std.mem.startsWith(u8, line, "U: ")) try turns.append(a, .{ .role = .user, .content = line[3..] });
        if (std.mem.startsWith(u8, line, "A: ")) try turns.append(a, .{ .role = .assistant, .content = line[3..] });
        if (std.mem.startsWith(u8, line, "?: ")) try asks.append(a, line[3..]);
    }
    const model = try Model.load(gpa, std.mem.span(directory), .{});
    defer model.deinit();
    for (asks.items) |ask| {
        try turns.append(a, .{ .role = .user, .content = ask });
        defer _ = turns.pop();
        const t0 = try @import("io.zig").now();
        const out = try model.reply(gpa, turns.items, .{ .max_tokens = 200, .until = if (std.c.getenv("NANO_TEST_UNTIL")) |u| std.mem.span(u) else null });
        defer gpa.free(out);
        std.debug.print("{d:.2} s | {s}\n  -> {s}\n", .{ try @import("io.zig").now() - t0, ask, out });
    }
}
