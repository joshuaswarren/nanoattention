const std = @import("std");

fn addMetalSdk(b: *std.Build, module: *std.Build.Module, sdk: ?[]const u8) void {
    const flags: []const []const u8 = if (sdk) |dir|
        b.allocator.dupe([]const u8, &.{ "-std=c11", "-fno-objc-arc", "-isysroot", dir }) catch @panic("OOM")
    else
        &.{ "-std=c11", "-fno-objc-arc" };
    module.addCSourceFile(.{ .file = b.path("src/metal.m"), .flags = flags });
    module.addCSourceFile(.{ .file = b.path("src/image.m"), .flags = flags });
    if (sdk) |dir| {
        module.addSystemFrameworkPath(.{ .cwd_relative = b.pathJoin(&.{ dir, "System/Library/Frameworks" }) });
        module.addLibraryPath(.{ .cwd_relative = b.pathJoin(&.{ dir, "usr/lib" }) });
        module.addSystemIncludePath(.{ .cwd_relative = b.pathJoin(&.{ dir, "usr/include" }) });
    }
    module.linkFramework("Foundation", .{});
    module.linkFramework("Metal", .{});
    module.linkFramework("CoreGraphics", .{});
    module.linkFramework("ImageIO", .{});
}

/// Linux bridge: metal_linux.c on metal2vk (m2v_*) + image_linux.c on stb.
/// `m2v` is the metal2vk checkout's host/m2v-host dir (include/, target/).
fn addVulkanBridge(b: *std.Build, module: *std.Build.Module, m2v: []const u8) void {
    const flags: []const []const u8 = &.{ "-std=c11", "-Wall", "-Wextra" };
    module.addCSourceFile(.{ .file = b.path("src/metal_linux.c"), .flags = flags });
    module.addCSourceFile(.{ .file = b.path("src/image_linux.c"), .flags = flags });
    module.addCSourceFile(.{ .file = b.path("src/vv_linux.c"), .flags = flags });
    module.addIncludePath(.{ .cwd_relative = b.pathJoin(&.{ m2v, "include" }) });
    module.addIncludePath(b.path("src")); // vendored stb_image.h
    // Cargo workspace layout: target/ sits at the workspace root, one up from m2v-host.
    module.addLibraryPath(.{ .cwd_relative = b.pathJoin(&.{ m2v, "..", "target", "release" }) });
    module.addLibraryPath(.{ .cwd_relative = b.pathJoin(&.{ m2v, "..", "target", "debug" }) });
    module.linkSystemLibrary("metal2vk", .{});
    module.linkSystemLibrary("vulkan", .{});
}

/// Host-side GEMM: Accelerate's cblas on Apple, OpenBLAS on Linux.
fn addBlas(module: *std.Build.Module, target: std.Build.ResolvedTarget) void {
    if (target.result.os.tag == .linux) {
        module.linkSystemLibrary("openblas", .{});
    } else {
        module.linkFramework("Accelerate", .{});
    }
}

/// The GPU bridge per platform: Metal+ImageIO on Apple, metal2vk+stb on Linux.
fn addBridge(b: *std.Build, module: *std.Build.Module, sdk: ?[]const u8, m2v: []const u8, linux: bool) void {
    if (linux) addVulkanBridge(b, module, m2v) else addMetalSdk(b, module, sdk);
}

fn addSmokeExe(
    b: *std.Build,
    name: []const u8,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    sdk: ?[]const u8,
    nano_lib: *std.Build.Step.Compile,
    m2v: []const u8,
) *std.Build.Step.Compile {
    const smoke_mod = b.createModule(.{
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    const flags: []const []const u8 = if (sdk) |dir|
        b.allocator.dupe([]const u8, &.{ "-std=c99", "-Wall", "-Wextra", "-isysroot", dir }) catch @panic("OOM")
    else
        &.{ "-std=c99", "-Wall", "-Wextra" };
    smoke_mod.addCSourceFile(.{ .file = b.path("tools/ios_c_api_smoke.c"), .flags = flags });
    smoke_mod.addIncludePath(b.path("include"));
    smoke_mod.linkLibrary(nano_lib);
    if (target.result.os.tag == .linux) {
        smoke_mod.addIncludePath(.{ .cwd_relative = b.pathJoin(&.{ m2v, "include" }) });
        smoke_mod.addLibraryPath(.{ .cwd_relative = b.pathJoin(&.{ m2v, "..", "target", "release" }) });
        smoke_mod.addLibraryPath(.{ .cwd_relative = b.pathJoin(&.{ m2v, "..", "target", "debug" }) });
        smoke_mod.linkSystemLibrary("metal2vk", .{});
        smoke_mod.linkSystemLibrary("vulkan", .{});
        addBlas(smoke_mod, target);
    } else {
        if (sdk) |dir| {
            smoke_mod.addSystemFrameworkPath(.{ .cwd_relative = b.pathJoin(&.{ dir, "System/Library/Frameworks" }) });
            smoke_mod.addLibraryPath(.{ .cwd_relative = b.pathJoin(&.{ dir, "usr/lib" }) });
            smoke_mod.addSystemIncludePath(.{ .cwd_relative = b.pathJoin(&.{ dir, "usr/include" }) });
        }
        smoke_mod.linkFramework("Foundation", .{});
        smoke_mod.linkFramework("Metal", .{});
        smoke_mod.linkFramework("CoreGraphics", .{});
        smoke_mod.linkFramework("ImageIO", .{});
    }
    return b.addExecutable(.{ .name = name, .root_module = smoke_mod });
}

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const is_apple = target.result.os.tag == .macos or target.result.os.tag == .ios;
    const is_linux_gpu = target.result.os.tag == .linux and target.result.cpu.arch == .aarch64;
    if ((!is_apple and !is_linux_gpu) or target.result.cpu.arch != .aarch64)
        @panic("nanoattention requires Apple Silicon macOS/iOS, or aarch64 Linux with the metal2vk bridge (-Dm2v=)");
    // metal2vk checkout (host/m2v-host: include/ + target/{debug,release});
    // needed on Linux for src/metal_linux.c.
    const m2v = b.option([]const u8, "m2v", "metal2vk m2v-host dir (Linux)") orelse
        (b.graph.environ_map.get("M2V_HOST") orelse
            b.pathJoin(&.{ b.graph.environ_map.get("HOME") orelse "/tmp", "src/metal2vk/host/m2v-host" }));
    const sdk: ?[]const u8 = if (b.option([]const u8, "sdk", "Apple SDK path for non-native target builds")) |s|
        s
    else if (!target.query.isNative())
        std.zig.system.darwin.getSdk(b.allocator, b.graph.io, &target.result)
    else
        null;
    const proofs = b.addSystemCommand(&.{"python3"});
    proofs.addFileArg(b.path("tools/check_resident_proofs.py"));
    b.step("proofs", "Build Lean proofs and check exact Zig/Metal plan bindings").dependOn(&proofs.step);
    // Lean proofs are a macOS dev gate; Linux targets skip it (no lake).
    const noop_proofs = b.step("proofs-noop", "proofs placeholder for Linux builds");
    const proofs_step: *std.Build.Step = if (is_linux_gpu) noop_proofs else &proofs.step;

    // nano: the model-agnostic megakernel. Shares the weights/metal/safetensors
    // files through one module so their types are identical to Flint's.
    const shared = b.createModule(.{
        .root_source_file = b.path("src/weights.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    // The Metal bridge (src/metal.m) is compiled into this one module, which
    // every engine below imports: a program that links two of them (an app
    // with both the `parakeet` and the `nano` module) gets it once.
    addBridge(b, shared, sdk, m2v, is_linux_gpu);
    const nano_lib_module = b.createModule(.{
        .root_source_file = b.path("src/mega/c_api.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "weights", .module = shared }},
    });
    const nano_lib = b.addLibrary(.{ .linkage = .static, .name = "nano", .root_module = nano_lib_module });
    nano_lib.step.dependOn(proofs_step);
    b.installArtifact(nano_lib);
    b.getInstallStep().dependOn(&b.addInstallFile(b.path("include/nano.h"), "include/nano.h").step);

    const nano_module = b.createModule(.{
        .root_source_file = b.path("src/mega/main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "weights", .module = shared }},
    });

    if (target.result.os.tag == .ios) {
        if (target.result.abi == .simulator) {
            const nano_sim = b.addExecutable(.{ .name = "nano", .root_module = nano_module });
            nano_sim.step.dependOn(proofs_step);
            b.installArtifact(nano_sim);
            const smoke_sim = addSmokeExe(b, "nano-ios-smoke", target, optimize, sdk, nano_lib, m2v);
            smoke_sim.step.dependOn(proofs_step);
            b.installArtifact(smoke_sim);
        }
        return;
    }

    // The imported speech commands use the same bridge, through `weights`.
    const parakeet_cli = b.createModule(.{
        .root_source_file = b.path("src/parakeet/main.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "weights", .module = shared }},
    });
    nano_module.addImport("parakeet_cli", parakeet_cli);
    addBlas(nano_module, target);

    const module = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    addBridge(b, module, sdk, m2v, is_linux_gpu);
    const exe = b.addExecutable(.{ .name = "flint", .root_module = module });
    exe.step.dependOn(proofs_step);
    b.installArtifact(exe);
    const bench_module = b.createModule(.{
        .root_source_file = b.path("src/benchmark.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    addBridge(b, bench_module, sdk, m2v, is_linux_gpu);
    const bench = b.addExecutable(.{ .name = "flint-bench", .root_module = bench_module });
    bench.step.dependOn(proofs_step);
    b.installArtifact(bench);
    const speculative_module = b.createModule(.{
        .root_source_file = b.path("src/speculative_bench.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    addBridge(b, speculative_module, sdk, m2v, is_linux_gpu);
    const speculative_bench = b.addExecutable(.{ .name = "flint-speculative-bench", .root_module = speculative_module });
    speculative_bench.step.dependOn(proofs_step);
    b.installArtifact(speculative_bench);
    const nano = b.addExecutable(.{ .name = "nano", .root_module = nano_module });
    nano.step.dependOn(proofs_step);
    const install_nano = b.addInstallArtifact(nano, .{});
    b.getInstallStep().dependOn(&install_nano.step);
    b.step("nano", "Build only zig-out/bin/nano").dependOn(&install_nano.step);
    const smoke_mac = addSmokeExe(b, "nano-c-smoke", target, optimize, sdk, nano_lib, m2v);
    smoke_mac.step.dependOn(proofs_step);
    b.step("c-smoke", "Build native macOS C API smoke test").dependOn(&b.addInstallArtifact(smoke_mac, .{}).step);
    const test_filters = b.option([]const []const u8, "test-filter", "Run only the megakernel tests whose names contain this") orelse &.{};
    const nano_tests = b.addTest(.{ .root_module = nano_module, .filters = test_filters });
    nano_tests.step.dependOn(proofs_step);
    const run_nano_tests = b.addRunArtifact(nano_tests);
    b.step("test-mega", "Run megakernel IR, front-end, state and headless Metal kernel tests").dependOn(&run_nano_tests.step);
    // parakeet: speech to text (src/parakeet). Its own kernel library over the
    // shared bridge and weight store; it uses none of the Lean-generated
    // bindings, so it builds and tests without them (`zig build parakeet`).
    const parakeet_module = b.createModule(.{
        .root_source_file = b.path("src/parakeet/main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "weights", .module = shared }},
    });
    addBlas(parakeet_module, target);
    // The same engine as a module for other packages: `b.dependency("nanoattention", ...)
    // .module("parakeet")` is src/parakeet/asr.zig with the bridge compiled in.
    const parakeet_lib = b.addModule("parakeet", .{
        .root_source_file = b.path("src/parakeet/asr.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "weights", .module = shared }},
    });
    addBlas(parakeet_lib, target);
    // And the language engine: `.module("nano")` is src/mega/api.zig, a
    // checkpoint folder in and a reply out. It needs none of the proofs'
    // tools to build: what they check is already in the tree.
    const nano_api = b.addModule("nano", .{
        .root_source_file = b.path("src/mega/api.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "weights", .module = shared }},
    });
    // Its own tests only: the engine's, in the files it imports, are test-mega's.
    const api_tests = b.addTest(.{ .root_module = nano_api, .filters = &.{"api.test."} });
    b.step("test-api", "Run the app-facing language API's tests (NANO_TEST_MODEL=CHECKPOINT for a real one)").dependOn(&b.addRunArtifact(api_tests).step);
    // And whose voice a clip is: `.module("voice")` is src/voice/voice.zig, a
    // speaker-embedding network on the host (its convolutions through Accelerate).
    const voice = b.addModule("voice", .{
        .root_source_file = b.path("src/voice/voice.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "weights", .module = shared }},
    });
    addBlas(voice, target);
    const voice_cli = b.addExecutable(.{ .name = "voice", .root_module = b.createModule(.{
        .root_source_file = b.path("src/voice/main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{ .{ .name = "voice", .module = voice }, .{ .name = "parakeet", .module = parakeet_lib } },
    }) });
    b.step("voice", "Build only zig-out/bin/voice").dependOn(&b.addInstallArtifact(voice_cli, .{}).step);
    const voice_tests = b.addTest(.{ .root_module = voice });
    b.step("test-voice", "Run the speaker-embedding engine's tests (VOICE_TEST_ONNX and VOICE_TEST_REF for the real network)").dependOn(&b.addRunArtifact(voice_tests).step);
    const parakeet = b.addExecutable(.{ .name = "parakeet", .root_module = parakeet_module });
    b.installArtifact(parakeet);
    b.step("parakeet", "Build only zig-out/bin/parakeet").dependOn(&b.addInstallArtifact(parakeet, .{}).step);
    const parakeet_tests = b.addTest(.{ .root_module = parakeet_module });
    const run_parakeet_tests = b.addRunArtifact(parakeet_tests);
    b.step("test-parakeet", "Run the Parakeet front end, decoder and headless Metal kernel tests").dependOn(&run_parakeet_tests.step);
    const tests = b.addTest(.{ .root_module = module });
    tests.step.dependOn(proofs_step);
    const run_tests = b.addRunArtifact(tests);
    const test_step = b.step("test", "Run checkpoint and headless Metal kernel tests");
    test_step.dependOn(&run_tests.step);
    test_step.dependOn(&run_nano_tests.step);
    test_step.dependOn(&run_parakeet_tests.step);
    const parity = b.addSystemCommand(&.{"python3"});
    parity.addFileArg(b.path("tools/verify.py"));
    parity.addArtifactArg(exe);
    const verify = b.step("verify", "Run unit tests and synthetic Flint Metal/NumPy parity (requires numpy)");
    verify.dependOn(&run_tests.step);
    verify.dependOn(&parity.step);
    const resident_one = b.addSystemCommand(&.{"python3"});
    resident_one.addFileArg(b.path("tools/verify.py"));
    resident_one.addArtifactArg(exe);
    resident_one.addArgs(&.{ "--resident-workers", "1" });
    resident_one.step.dependOn(&run_tests.step);
    const resident_four = b.addSystemCommand(&.{"python3"});
    resident_four.addFileArg(b.path("tools/verify.py"));
    resident_four.addArtifactArg(exe);
    resident_four.addArgs(&.{ "--resident-workers", "4" });
    resident_four.step.dependOn(&resident_one.step);
    b.step("verify-resident", "Check one-dispatch certified resident execution with one and four workers").dependOn(&resident_four.step);
}
