//! The features a speaker-embedding network hears: Kaldi's log mel filter
//! bank energies. 25 ms frames every 10 ms; each frame with its mean taken
//! out, pre-emphasised (0.97), under a Povey window, its power spectrum
//! (512 points) through 80 triangular filters even on the mel scale from
//! 20 Hz to 8 kHz, the log of each; and, over the whole clip, each
//! filter's mean taken out, so that a louder recording is the same voice.
const std = @import("std");

pub const sample_rate = 16000;
pub const bins = 80;
const frame = 400;
const shift = 160;
const fft_len = 512;
const spectrum = fft_len / 2 + 1;

pub const Bank = struct {
    window: [frame]f32,
    /// Each filter's weights over the spectrum, and where they are not zero.
    weights: [bins][spectrum]f32,
    first: [bins]u16,
    last: [bins]u16,

    pub fn init() Bank {
        var b: Bank = undefined;
        for (&b.window, 0..) |*w, i| {
            const hann = 0.5 - 0.5 * @cos(2 * std.math.pi * @as(f64, @floatFromInt(i)) / (frame - 1));
            w.* = @floatCast(std.math.pow(f64, hann, 0.85));
        }
        const low = mel(20);
        const high = mel(sample_rate / 2);
        for (0..bins) |m| {
            const left = low + (high - low) * @as(f64, @floatFromInt(m)) / (bins + 1);
            const centre = low + (high - low) * @as(f64, @floatFromInt(m + 1)) / (bins + 1);
            const right = low + (high - low) * @as(f64, @floatFromInt(m + 2)) / (bins + 1);
            b.first[m] = spectrum;
            b.last[m] = 0;
            for (0..spectrum) |k| {
                const at = mel(@as(f64, @floatFromInt(k)) * sample_rate / fft_len);
                const weight = @max(0, @min((at - left) / (centre - left), (right - at) / (right - centre)));
                b.weights[m][k] = @floatCast(weight);
                if (weight > 0) {
                    b.first[m] = @min(b.first[m], @as(u16, @intCast(k)));
                    b.last[m] = @intCast(k + 1);
                }
            }
            if (b.first[m] > b.last[m]) b.first[m] = b.last[m];
        }
        return b;
    }

    /// How many frames `samples` samples make.
    pub fn frames(samples: usize) usize {
        return if (samples < frame) 0 else 1 + (samples - frame) / shift;
    }

    /// The features of `pcm` (16 kHz, one channel), a frame a row of `bins`.
    /// The caller frees them.
    pub fn compute(b: *const Bank, gpa: std.mem.Allocator, pcm: []const f32) ![]f32 {
        const count = frames(pcm.len);
        const out = try gpa.alloc(f32, count * bins);
        errdefer gpa.free(out);
        var re: [fft_len]f32 = undefined;
        var im: [fft_len]f32 = undefined;
        for (0..count) |t| {
            const heard = pcm[t * shift ..][0..frame];
            var mean: f64 = 0;
            for (heard) |x| mean += x;
            mean /= frame;
            @memset(&re, 0);
            @memset(&im, 0);
            var before: f32 = @floatCast(heard[0] - mean);
            for (heard, 0..) |x, i| {
                const now: f32 = @floatCast(x - mean);
                re[i] = (now - 0.97 * before) * b.window[i];
                before = now;
            }
            fft(&re, &im);
            for (0..bins) |m| {
                var energy: f64 = 0;
                for (b.first[m]..b.last[m]) |k| energy += @as(f64, b.weights[m][k]) * (@as(f64, re[k]) * re[k] + @as(f64, im[k]) * im[k]);
                out[t * bins + m] = @floatCast(@log(@max(energy, std.math.floatEps(f32))));
            }
        }
        // Each filter's mean over the clip, out.
        for (0..bins) |m| {
            var mean: f64 = 0;
            for (0..count) |t| mean += out[t * bins + m];
            mean /= @floatFromInt(@max(count, 1));
            for (0..count) |t| out[t * bins + m] -= @floatCast(mean);
        }
        return out;
    }
};

fn mel(hz: f64) f64 {
    return 1127.0 * @log(1.0 + hz / 700.0);
}

/// In place, 512 points: bit reversal, then the butterflies.
fn fft(re: *[fft_len]f32, im: *[fft_len]f32) void {
    var j: usize = 0;
    for (0..fft_len) |i| {
        if (i < j) {
            std.mem.swap(f32, &re[i], &re[j]);
            std.mem.swap(f32, &im[i], &im[j]);
        }
        var bit: usize = fft_len >> 1;
        while (bit != 0 and j & bit != 0) : (bit >>= 1) j ^= bit;
        j |= bit;
    }
    var len: usize = 2;
    while (len <= fft_len) : (len <<= 1) {
        const angle = -2 * std.math.pi / @as(f64, @floatFromInt(len));
        for (0..len / 2) |k| {
            const wr: f32 = @floatCast(@cos(angle * @as(f64, @floatFromInt(k))));
            const wi: f32 = @floatCast(@sin(angle * @as(f64, @floatFromInt(k))));
            var start: usize = 0;
            while (start < fft_len) : (start += len) {
                const a = start + k;
                const b = a + len / 2;
                const tr = re[b] * wr - im[b] * wi;
                const ti = re[b] * wi + im[b] * wr;
                re[b] = re[a] - tr;
                im[b] = im[a] - ti;
                re[a] += tr;
                im[a] += ti;
            }
        }
    }
}

test "a second of sound is 98 frames of 80, and a louder clip has the same features" {
    const gpa = std.testing.allocator;
    const bank = Bank.init();
    var pcm: [sample_rate]f32 = undefined;
    // 1 kHz, wavering in loudness so that the mean taken out leaves something,
    // over a faint hiss, so that every filter has something to measure.
    var seed: u32 = 1;
    for (&pcm, 0..) |*x, i| {
        const t = @as(f32, @floatFromInt(i)) / sample_rate;
        seed = seed *% 1664525 +% 1013904223;
        const hiss = (@as(f32, @floatFromInt(seed >> 8)) / (1 << 24) - 0.5) * 0.04;
        x.* = 0.1 * (1 + 0.5 * @sin(2 * std.math.pi * 3 * t)) * @sin(2 * std.math.pi * 1000 * t) + hiss;
    }
    const quiet = try bank.compute(gpa, &pcm);
    defer gpa.free(quiet);
    try std.testing.expectEqual(@as(usize, 98 * bins), quiet.len);
    for (&pcm) |*x| x.* *= 4;
    const loud = try bank.compute(gpa, &pcm);
    defer gpa.free(loud);
    for (quiet, loud) |a, b| try std.testing.expectApproxEqAbs(a, b, 2e-3);
    try std.testing.expectEqual(@as(usize, 0), Bank.frames(399));
}
