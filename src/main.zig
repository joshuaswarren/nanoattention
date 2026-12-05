const std = @import("std");

pub fn main(init: std.process.Init) !void {
    var args = std.process.Args.Iterator.init(init.minimal.args);
    _ = args.skip();
    return @import("flint_cli.zig").run(init, args, "flint");
}

test {
    _ = @import("speculative.zig");
    _ = @import("token_batch_tests.zig");
    _ = @import("token_batch_attention_tests.zig");
    _ = @import("attention_gqa_stream_tests.zig");
    _ = @import("attention_mlx_wide_tests.zig");
    _ = @import("prepared_input_tests.zig");
    _ = @import("normalization_prepared_tests.zig");
    _ = @import("prepared_gate_fused_tests.zig");
    _ = @import("token_batch_weight_reuse_tests.zig");
    _ = @import("token_batch_greedy_tests.zig");
    _ = @import("token_batch_mlp_weight_reuse_tests.zig");
    _ = @import("config.zig");
    _ = @import("safetensors.zig");
    _ = @import("sampling.zig");
    _ = @import("metal.zig");
    _ = @import("optimized_tests.zig");
    _ = @import("resident.zig");
    _ = @import("tiling_tests.zig");
    _ = @import("model.zig");
    _ = @import("session.zig");
    _ = @import("attention_parallel_tests.zig");
    _ = @import("attention_split_tests.zig");
    _ = @import("attention_mlx_tests.zig");
    _ = @import("normalization_tests.zig");
    _ = @import("normalization_aligned_tests.zig");
    _ = @import("routing_tests.zig");
    _ = @import("dense_matvec_tests.zig");
    _ = @import("down_parallel_tests.zig");
    _ = @import("fixed_loop_tests.zig");
    _ = @import("attention_fixed_tests.zig");
    _ = @import("attention_gqa_reuse_tests.zig");
    _ = @import("kv_bf16_tests.zig");
    _ = @import("bf16_model_tests.zig");
    _ = @import("affine_load_tests.zig");
    _ = @import("router_bf16_tests.zig");
    _ = @import("replay_tests.zig");
    _ = @import("fast_g32_tests.zig");
}
