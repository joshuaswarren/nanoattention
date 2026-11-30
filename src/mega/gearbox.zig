//! Adaptive runtime gearbox for megakernel execution.
//! Selects bucketed attention horizons, batch execution regimes, and an online
//! speculative-vs-AR bypass controller without changing token arithmetic.
const std = @import("std");
const weights = @import("weights");
const metal = weights.metal;

pub fn envDisabled() bool {
    const raw = std.c.getenv("NANO_GEARBOX_DISABLE") orelse return false;
    const s = std.mem.trim(u8, std.mem.span(raw), " \t");
    return std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true");
}

pub fn envAneDisabled() bool {
    const raw = std.c.getenv("NANO_ANE_DISABLE") orelse return false;
    const s = std.mem.trim(u8, std.mem.span(raw), " \t");
    return std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true");
}

pub const HardwareProfile = struct {
    gpu_family: u32 = 0,
    gpu_cores: u32 = 0,
    cpu_cores: u32 = 0,
    has_nax: bool = false,
    has_ane: bool = false,
    unified_memory_bytes: u64 = 0,
    working_set_bytes: u64 = 0,
    ane_prefill_min_rows: u32 = 512,

    pub fn fromDeviceInfo(info: metal.DeviceInfo) HardwareProfile {
        const has_nax = info.has_nax != 0;
        const has_ane = info.has_ane != 0;
        const min_rows: u32 = if (has_nax or !has_ane)
            std.math.maxInt(u32)
        else if (info.gpu_cores > 0 and info.gpu_cores <= 24)
            128
        else if (info.gpu_cores > 0 and info.gpu_cores <= 40)
            256
        else
            512;
        return .{
            .gpu_family = info.gpu_family,
            .gpu_cores = info.gpu_cores,
            .cpu_cores = info.cpu_cores,
            .has_nax = has_nax,
            .has_ane = has_ane,
            .unified_memory_bytes = info.unified_memory_bytes,
            .working_set_bytes = info.working_set_bytes,
            .ane_prefill_min_rows = min_rows,
        };
    }
};

pub const BackendGear = struct {
    pub const Backend = enum { metal_gpu, ane_coreml };

    /// Select between Metal GPU and CoreML/ANE for compute-bound dense linear blocks.
    /// Small batches (`rows < ane_prefill_min_rows`), low-bit custom formats (EXL3/NVFP4/FP8),
    /// or NAX-equipped M5 GPUs stay on Metal GPU to avoid shared-bus/sync overhead.
    pub fn selectDenseBackend(hw: HardwareProfile, rows: u32, m: u32, n: u32, is_float_or_int8: bool) Backend {
        if (!is_float_or_int8 or hw.has_nax or !hw.has_ane or envAneDisabled()) return .metal_gpu;
        if (rows < hw.ane_prefill_min_rows) return .metal_gpu;
        if (m < 512 or n < 512) return .metal_gpu;
        return .ane_coreml;
    }
};

pub const AttentionGear = struct {
    pub const RelativePlan = struct {
        use_mma: bool,
        stripe_span: u32,
        block_start: u32,
        taps: u32,
    };

    /// Smallest power of two >= max(256, live_len), clamped to max_context.
    pub fn bucketHorizon(live_len: u32, max_context: u32) u32 {
        if (max_context <= 256) return max_context;
        const target: u64 = @min(@as(u64, max_context), @max(@as(u64, 256), live_len));
        var bucket: u64 = 256;
        while (bucket < target) bucket <<= 1;
        return @intCast(@min(bucket, max_context));
    }

    fn computeSpan(horizon: u32, window: u32, cap_parts_fixed: u32, max_context: u32) u32 {
        if (cap_parts_fixed == 1) return max_context;
        if (window == 0) {
            return @max(@as(u32, 32), (((horizon + cap_parts_fixed - 1) / cap_parts_fixed) + 31) & ~@as(u32, 31));
        }
        const eff_win = @min(horizon, window + 7);
        if (eff_win == 0) return 32;
        return @max(@as(u32, 32), (((eff_win + (cap_parts_fixed - 1) - 1) / (cap_parts_fixed - 1)) + 31) & ~@as(u32, 31));
    }

    fn trySpan(first_min: u32, pos_last: u32, cap_parts_fixed: u32, stripe_span: u32) ?RelativePlan {
        if (stripe_span == 0) return null;
        const block_start: u32 = (first_min / stripe_span) * stripe_span;
        const fixed_taps: u32 = ((pos_last + 1) - block_start + stripe_span - 1) / stripe_span;
        if (fixed_taps <= cap_parts_fixed) {
            return .{ .use_mma = true, .stripe_span = stripe_span, .block_start = block_start, .taps = fixed_taps };
        }
        return null;
    }

    pub fn selectRelativeAttention(
        pos0: u32,
        rows: u32,
        context: u32,
        window: u32,
        cap_parts_fixed: u32,
    ) RelativePlan {
        if (cap_parts_fixed == 0 or rows == 0) {
            return .{ .use_mma = false, .stripe_span = 0, .block_start = 0, .taps = 0 };
        }
        const pos_last = pos0 + rows - 1;
        const vis0: u32 = if (window == 0) pos0 + 1 else @min(pos0 + 1, window);
        const first_min: u32 = pos0 + 1 - vis0;
        const live_horizon = bucketHorizon(pos_last + 1, context);
        const bucket_span = computeSpan(live_horizon, window, cap_parts_fixed, context);
        if (trySpan(first_min, pos_last, cap_parts_fixed, bucket_span)) |plan| return plan;

        // Fall back to full-context span if bucketed span would exceed stripe scratch capacity.
        const fallback_span: u32 = if (cap_parts_fixed == 1)
            context
        else if (window == 0)
            @max(@as(u32, 32), (((context + cap_parts_fixed - 1) / cap_parts_fixed) + 31) & ~@as(u32, 31))
        else
            @max(@as(u32, 32), ((((window + 7) + (cap_parts_fixed - 1) - 1) / (cap_parts_fixed - 1)) + 31) & ~@as(u32, 31));
        return trySpan(first_min, pos_last, cap_parts_fixed, fallback_span) orelse .{
            .use_mma = false,
            .stripe_span = 0,
            .block_start = 0,
            .taps = 0,
        };
    }

    pub const StandardPlan = struct {
        live_horizon: u32,
        prefer_split_decode: bool,
        prefer_tiled_prefill: bool,
    };

    pub fn selectStandardAttention(pos0: u32, rows: u32, context: u32, window: u32) StandardPlan {
        const end = pos0 + rows;
        const vis = if (window == 0) end else @min(end, window);
        const horizon = bucketHorizon(vis, if (window == 0) context else @min(context, window));
        return .{
            .live_horizon = horizon,
            .prefer_split_decode = rows == 1 and horizon >= 256,
            .prefer_tiled_prefill = rows >= 8,
        };
    }
};

pub const BatchGear = struct {
    pub const Regime = enum { decode_t1, verify_small, prefill_large };

    pub fn classify(rows: u32) Regime {
        return if (rows <= 1) .decode_t1 else if (rows <= 8) .verify_small else .prefill_large;
    }

    pub fn fp8DecodeSplitK(rows: u32, m: u32) bool {
        return rows == 1 and m <= 256;
    }

    /// Pick intra-TG Split-K SIMD factor (4 or 6) based on K-block divisibility and GPU core count.
    pub fn fp8SplitKSimds(k_blocks: u32, m: u32, hw: HardwareProfile) u32 {
        if (m <= 4096 and k_blocks >= 6 and k_blocks % 6 == 0 and (hw.gpu_cores == 0 or hw.gpu_cores >= 16)) {
            return 6;
        }
        return 4;
    }
};

pub const SpecGear = struct {
    pub const Mode = enum { full_spec, ar_bypass, probe_spec };

    pub const ema_alpha: f64 = 0.30;
    pub const min_samples_before_bypass: u32 = 4;
    pub const bypass_streak_threshold: u32 = 12;
    pub const hard_miss_weight: u32 = 3; // verify_size > 1 rejected (4 consecutive after warmup -> step 7)
    pub const soft_trunc_weight: u32 = 1; // verify_size <= 1 (DCut already shrank to rows=1; 12 consecutive -> step 15)
    pub const bypass_margin: f64 = 1.06;
    pub const min_probe_interval: u32 = 16;
    pub const max_probe_interval: u32 = 64;

    mode: Mode = .full_spec,
    ema_draft_ms: f64 = 0,
    ema_verify_ms: f64 = 0,
    ema_ar_ms: f64 = 0,
    ema_step_tokens: f64 = 0,
    spec_samples: u32 = 0,
    low_streak: u32 = 0,
    ar_steps_in_bypass: u32 = 0,
    probe_interval: u32 = min_probe_interval,
    gear_shifts: u32 = 0,
    ar_bypass_tokens: usize = 0,

    pub fn reset(self: *SpecGear) void {
        self.* = .{};
    }

    pub fn shouldBypass(self: *const SpecGear) bool {
        return self.mode == .ar_bypass;
    }

    pub fn observeSpec(self: *SpecGear, draft_ms: f64, verify_ms: f64, verify_size: u32, accepted: u32) void {
        const step_tokens = @as(f64, @floatFromInt(1 + accepted));
        if (self.ema_step_tokens == 0) {
            self.ema_draft_ms = draft_ms;
            self.ema_verify_ms = verify_ms;
            self.ema_step_tokens = step_tokens;
        } else {
            self.ema_draft_ms = ema_alpha * draft_ms + (1.0 - ema_alpha) * self.ema_draft_ms;
            self.ema_verify_ms = ema_alpha * verify_ms + (1.0 - ema_alpha) * self.ema_verify_ms;
            self.ema_step_tokens = ema_alpha * step_tokens + (1.0 - ema_alpha) * self.ema_step_tokens;
        }

        const ar_est_ms: f64 = if (self.ema_ar_ms > 0)
            self.ema_ar_ms
        else if (verify_size <= 1)
            verify_ms
        else
            verify_ms * (if (verify_size >= 6) @as(f64, 0.76) else @as(f64, 0.86));
        const spec_ms_per_tok = (self.ema_draft_ms + self.ema_verify_ms) / @max(1.0, self.ema_step_tokens);
        const inst_ms_per_tok = (draft_ms + verify_ms) / step_tokens;

        if (self.mode == .probe_spec) {
            if (inst_ms_per_tok <= ar_est_ms * 1.02) {
                self.mode = .full_spec;
                self.gear_shifts += 1;
                self.spec_samples = 1;
                self.low_streak = 0;
                self.probe_interval = min_probe_interval;
                self.ema_draft_ms = draft_ms;
                self.ema_verify_ms = verify_ms;
                self.ema_step_tokens = step_tokens;
            } else {
                self.mode = .ar_bypass;
                self.gear_shifts += 1;
                self.ar_steps_in_bypass = 0;
                self.probe_interval = @min(max_probe_interval, self.probe_interval * 2);
            }
            return;
        }

        self.spec_samples += 1;
        if (self.spec_samples >= min_samples_before_bypass and
            spec_ms_per_tok > ar_est_ms * bypass_margin and
            inst_ms_per_tok > ar_est_ms * bypass_margin)
        {
            const weight: u32 = if (verify_size > 1) hard_miss_weight else soft_trunc_weight;
            self.low_streak += weight;
            if (self.low_streak >= bypass_streak_threshold) {
                self.mode = .ar_bypass;
                self.gear_shifts += 1;
                self.ar_steps_in_bypass = 0;
                self.low_streak = 0;
            }
        } else {
            self.low_streak = 0;
        }
    }

    pub fn observeAr(self: *SpecGear, ar_ms: f64) void {
        if (self.ema_ar_ms == 0) {
            self.ema_ar_ms = ar_ms;
        } else {
            self.ema_ar_ms = ema_alpha * ar_ms + (1.0 - ema_alpha) * self.ema_ar_ms;
        }
        self.ar_bypass_tokens += 1;
        self.ar_steps_in_bypass += 1;
        if (self.mode == .ar_bypass and self.ar_steps_in_bypass >= self.probe_interval) {
            self.mode = .probe_spec;
            self.gear_shifts += 1;
            self.ar_steps_in_bypass = 0;
        }
    }
};

test "AttentionGear buckets context horizon and keeps 0..2047 stripe span invariant" {
    try std.testing.expectEqual(@as(u32, 256), AttentionGear.bucketHorizon(1, 32768));
    try std.testing.expectEqual(@as(u32, 256), AttentionGear.bucketHorizon(256, 32768));
    try std.testing.expectEqual(@as(u32, 512), AttentionGear.bucketHorizon(257, 32768));
    try std.testing.expectEqual(@as(u32, 2048), AttentionGear.bucketHorizon(2048, 32768));
    try std.testing.expectEqual(@as(u32, 32768), AttentionGear.bucketHorizon(16385, 32768));

    const cap: u32 = 64;
    const ctx32k: u32 = 32768;

    // 32K context at pos=256 uses dense 32-token stripes (9 taps) instead of coarse 512-token single stripe.
    const p256 = AttentionGear.selectRelativeAttention(256, 1, ctx32k, 0, cap);
    try std.testing.expect(p256.use_mma);
    try std.testing.expectEqual(@as(u32, 32), p256.stripe_span);
    try std.testing.expectEqual(@as(u32, 0), p256.block_start);
    try std.testing.expectEqual(@as(u32, 9), p256.taps);

    // Constant stripe_span=32 across 0..2047 preserves 0-ULP parity across T=1 and T=8.
    for ([_]u32{ 0, 128, 1023, 1500, 2040 }) |pos| {
        const p1 = AttentionGear.selectRelativeAttention(pos, 1, ctx32k, 0, cap);
        const p8 = AttentionGear.selectRelativeAttention(pos, 8, ctx32k, 0, cap);
        try std.testing.expect(p1.use_mma and p8.use_mma);
        try std.testing.expectEqual(@as(u32, 32), p1.stripe_span);
        try std.testing.expectEqual(@as(u32, 32), p8.stripe_span);
    }

    // Horizon stepping across 4K, 8K, 16K, 32K.
    try std.testing.expectEqual(@as(u32, 64), AttentionGear.selectRelativeAttention(4095, 1, ctx32k, 0, cap).stripe_span);
    try std.testing.expectEqual(@as(u32, 128), AttentionGear.selectRelativeAttention(8191, 1, ctx32k, 0, cap).stripe_span);
    try std.testing.expectEqual(@as(u32, 256), AttentionGear.selectRelativeAttention(16383, 1, ctx32k, 0, cap).stripe_span);
    try std.testing.expectEqual(@as(u32, 512), AttentionGear.selectRelativeAttention(32767, 1, ctx32k, 0, cap).stripe_span);

    // Sliding window keeps taps bounded <= cap across long contexts.
    for ([_]u32{ 1024, 4096 }) |win| {
        for ([_]u32{ 256, 2048, 8192, 30000 }) |pos| {
            const pw = AttentionGear.selectRelativeAttention(pos, 8, ctx32k, win, cap);
            try std.testing.expect(pw.use_mma);
            try std.testing.expect(pw.taps <= cap);
        }
    }
}

test "HardwareProfile, BackendGear, and BatchGear adapt across M3 Ultra, M4 Pro, and M5" {
    const m3_ultra = HardwareProfile.fromDeviceInfo(.{ .gpu_family = 8, .gpu_cores = 60, .cpu_cores = 24, .has_nax = 0, .has_ane = 1 });
    try std.testing.expectEqual(@as(u32, 512), m3_ultra.ane_prefill_min_rows);
    try std.testing.expectEqual(BackendGear.Backend.metal_gpu, BackendGear.selectDenseBackend(m3_ultra, 256, 2304, 2304, true));
    try std.testing.expectEqual(@as(u32, 6), BatchGear.fp8SplitKSimds(18, 2304, m3_ultra));
    try std.testing.expectEqual(@as(u32, 4), BatchGear.fp8SplitKSimds(16, 2304, m3_ultra));

    const m4_pro = HardwareProfile.fromDeviceInfo(.{ .gpu_family = 9, .gpu_cores = 20, .cpu_cores = 14, .has_nax = 0, .has_ane = 1 });
    try std.testing.expectEqual(@as(u32, 128), m4_pro.ane_prefill_min_rows);
    try std.testing.expectEqual(BackendGear.Backend.ane_coreml, BackendGear.selectDenseBackend(m4_pro, 256, 2048, 2048, true));
    try std.testing.expectEqual(BackendGear.Backend.metal_gpu, BackendGear.selectDenseBackend(m4_pro, 256, 2048, 2048, false));

    const m5_ultra = HardwareProfile.fromDeviceInfo(.{ .gpu_family = 9, .gpu_cores = 64, .cpu_cores = 24, .has_nax = 1, .has_ane = 1 });
    try std.testing.expectEqual(BackendGear.Backend.metal_gpu, BackendGear.selectDenseBackend(m5_ultra, 1024, 2048, 2048, true));

    const std_att = AttentionGear.selectStandardAttention(512, 1, 32768, 0);
    try std.testing.expect(std_att.prefer_split_decode);
    try std.testing.expect(!std_att.prefer_tiled_prefill);
    try std.testing.expectEqual(@as(u32, 1024), std_att.live_horizon);
}

test "BatchGear classifies regimes cleanly" {
    try std.testing.expectEqual(BatchGear.Regime.decode_t1, BatchGear.classify(1));
    try std.testing.expectEqual(BatchGear.Regime.verify_small, BatchGear.classify(5));
    try std.testing.expectEqual(BatchGear.Regime.prefill_large, BatchGear.classify(64));
    try std.testing.expect(BatchGear.fp8DecodeSplitK(1, 256));
    try std.testing.expect(!BatchGear.fp8DecodeSplitK(1, 512));
    try std.testing.expect(!BatchGear.fp8DecodeSplitK(2, 128));
}

test "SpecGear stays in full_spec on high acceptance and bypasses/probes/recovers on low acceptance" {
    // 1. High acceptance keeps full_spec with zero gear shifts.
    var g: SpecGear = .{};
    for (0..12) |_| {
        g.observeSpec(3.0, 33.0, 8, 4);
        try std.testing.expectEqual(SpecGear.Mode.full_spec, g.mode);
        try std.testing.expect(!g.shouldBypass());
    }
    try std.testing.expectEqual(@as(u32, 0), g.gear_shifts);

    // 1b. Transient 3-step zero-acceptance dip after warmup does NOT trigger false bypass.
    g.reset();
    for (0..3) |_| g.observeSpec(3.0, 33.0, 8, 4);
    for (0..3) |_| {
        g.observeSpec(3.0, 35.0, 8, 0);
        try std.testing.expectEqual(SpecGear.Mode.full_spec, g.mode);
        try std.testing.expect(!g.shouldBypass());
    }
    g.observeSpec(3.0, 33.0, 8, 4);
    try std.testing.expectEqual(SpecGear.Mode.full_spec, g.mode);
    try std.testing.expectEqual(@as(u32, 0), g.gear_shifts);
    try std.testing.expectEqual(@as(u32, 0), g.low_streak);

    // 1c. Transient 10-step soft DCut truncation (verify_size=1) stays in full_spec,
    // while sustained 15-step soft truncation enters ar_bypass.
    g.reset();
    for (0..10) |_| {
        g.observeSpec(2.8, 17.5, 1, 0);
        try std.testing.expectEqual(SpecGear.Mode.full_spec, g.mode);
        try std.testing.expect(!g.shouldBypass());
    }
    try std.testing.expectEqual(@as(u32, 0), g.gear_shifts);
    g.reset();
    for (0..15) |_| g.observeSpec(2.8, 17.5, 1, 0);
    try std.testing.expectEqual(SpecGear.Mode.ar_bypass, g.mode);
    try std.testing.expectEqual(@as(u32, 1), g.gear_shifts);

    // 2. Sustained low acceptance enters ar_bypass, exponentially backs off probes (16->32->64), then recovers.
    g.reset();
    for (0..7) |_| g.observeSpec(3.0, 35.0, 8, 0);
    try std.testing.expectEqual(SpecGear.Mode.ar_bypass, g.mode);
    try std.testing.expect(g.shouldBypass());
    try std.testing.expectEqual(@as(u32, 1), g.gear_shifts);
    try std.testing.expectEqual(@as(u32, 16), g.probe_interval);

    // 16 AR tokens trigger first probe (interval=16).
    for (0..15) |_| {
        g.observeAr(19.5);
        try std.testing.expectEqual(SpecGear.Mode.ar_bypass, g.mode);
    }
    g.observeAr(19.5);
    try std.testing.expectEqual(SpecGear.Mode.probe_spec, g.mode);
    try std.testing.expectEqual(@as(usize, 16), g.ar_bypass_tokens);

    // Failed probe backs off to interval=32.
    g.observeSpec(3.0, 35.0, 8, 0);
    try std.testing.expectEqual(SpecGear.Mode.ar_bypass, g.mode);
    try std.testing.expectEqual(@as(u32, 32), g.probe_interval);

    for (0..32) |_| g.observeAr(19.5);
    try std.testing.expectEqual(SpecGear.Mode.probe_spec, g.mode);

    // Second failed probe backs off to cap=64.
    g.observeSpec(3.0, 35.0, 8, 0);
    try std.testing.expectEqual(SpecGear.Mode.ar_bypass, g.mode);
    try std.testing.expectEqual(@as(u32, 64), g.probe_interval);

    for (0..64) |_| g.observeAr(19.5);
    try std.testing.expectEqual(SpecGear.Mode.probe_spec, g.mode);

    // Probe with high acceptance (36 / 4 = 9ms <= 19.5ms * 1.02) recovers cleanly to full_spec and resets interval=16.
    g.observeSpec(3.0, 33.0, 8, 3);
    try std.testing.expectEqual(SpecGear.Mode.full_spec, g.mode);
    try std.testing.expect(!g.shouldBypass());
    try std.testing.expectEqual(@as(u32, 16), g.probe_interval);
    try std.testing.expectEqual(@as(usize, 112), g.ar_bypass_tokens);
}
