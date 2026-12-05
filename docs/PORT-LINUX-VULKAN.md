# Linux / Vulkan (Honeykrisp) portability audit — v0.3.7

Audit of the Metal surface against the metal2vk translation stack
(clang + clspv + SPIRV-Tools → `.m2vlib`, run on Apple silicon's open
Vulkan driver) and its `m2v_*` host API. Scope: `src/metal.m`,
`src/metal.zig`, `src/mega/gpu.zig`, and the kernel set the mega engine
embeds (`qwen4.metal`, `dflash2.metal`, `inkling_*.metal`, `exact2.metal`,
`kernels/fused/decode/prefill/mlx/mlx2/decode2.metal`).

## Architecture delta (the one structural change)

nanoattention compiles MSL **at runtime**: `fm_open(source)` calls
`newLibraryWithSource:` on a concatenation of `@embedFile`'d `.metal`
files, with `MTLMathModeSafe` + MSL 3.2. Under metal2vk the library is
built **offline**: the same concatenated source goes through the m2v
pipeline into one `.m2vlib` blob (JSON + aligned SPIR-V), which the
binary `@embedFile`s instead. Kernel names are preserved 1:1, so every
`fm_dispatch(ctx, "mk_*", ...)` call site is unchanged. `fm_open`'s
`source` argument becomes the `.m2vlib` byte blob — same ABI, different
payload. `build.zig` gains a translation step and drops the macOS/aarch64
panic at line 56.

## Host API map — `fm_*` → `m2v_*`

| fm_* (metal.m) | Metal primitive | m2v equivalent | Status |
| --- | --- | --- | --- |
| `fm_open` | `MTLCreateSystemDefaultDevice` + `newLibraryWithSource` + `newCommandQueue` | `m2v_device_new` + `m2v_library_from_bytes` + `m2v_device_create_queue` | MAPS (offline lib) |
| `fm_alloc` | `newBufferWithLength` shared | `m2v_device_create_buffer` | MAPS |
| `fm_wrap` | `newBufferWithBytesNoCopy` over `MAP_PRIVATE` mmap | none — fallback is create+copy | **GAP** (see below) |
| `fm_contents` | `MTLBuffer.contents` | `m2v_buffer_contents` | MAPS |
| `fm_address` | `MTLBuffer.gpuAddress` (BDA into `Matrix`/`MK` structs) | `m2v_buffer_gpu_address` | MAPS |
| `fm_resident`/`_write` | `useResource:usage:` | no-op (no sparse residency) | DROP |
| `fm_dispatch` | pipeline by name, `setBuffer:i` (0–7), `setBytes` @8, `dispatchThreads` 1-D | `m2v_device_create_pipeline`, `m2v_encoder_set_address`, `m2v_encoder_set_bytes`, `m2v_encoder_dispatch_threads` | MAPS |
| `fm_dispatch_indirect` | `dispatchThreadgroupsWithIndirectBuffer` | `m2v_encoder_dispatch_indirect` | MAPS |
| inter-dispatch hazard | `memoryBarrierWithScope:MTLBarrierScopeBuffers` | `m2v_encoder_barrier` | MAPS |
| `MTLDispatchTypeConcurrent` | concurrent encoder | barrier-managed (explicit) | MAPS |
| `fm_blit_copy` | blit `copyFromBuffer` | `m2v_encoder_copy` | MAPS |
| `fm_finish` | commit + `waitUntilCompleted` | `m2v_cmdbuf_end` + `m2v_queue_submit` + wait | MAPS |
| `GPUStartTime`/`GPUEndTime` | cmdbuf timestamps | `m2v_queue_submit` on_complete (start,end) + `m2v_timestamp_pool` | MAPS |
| `fm_d2_commit/drain/reap` | async commits, pending list | pending `m2v_cmdbuf` list + submit + completion cb | MAPS |
| `fm_d2_spin` | spin on status + volatile u32 | spin on mapped u32 + `m2v_event` | MAPS |
| `fm_d2_gate`/pending wait | `encodeWaitForEvent:` | `m2v_queue_wait_event` | MAPS |
| `fm_d2_signal` | `MTLSharedEvent.signaledValue =` (host-side signal) | **no host-side `vkSignalSemaphore` exposure** | **GAP** (one-function m2v add) |
| `fm_d2_commit_and_spin` done event | `encodeSignalEvent:` + spin | `m2v_queue_signal_event` + spin | MAPS |
| `fm_profile_*` | `MTLCounterSampleBuffer` per-dispatch counters | none on this driver | **GAP** (diagnostic only; use timestamp pool) |
| `fm_replay_*` | `MTLIndirectCommandBuffer` + `executeCommandsInBuffer` | none (no `VK_EXT_device_generated_commands` on Honeykrisp) | **GAP** — Flint only, see below |
| `fm_recommended_working_set_size` | `recommendedMaxWorkingSetSize` | `m2v_device_get_info().total_memory` | MAPS |
| `fm_is_m3_ultra`/`fm_device_name` | `MTLDevice.name` | `m2v_device_name` | MAPS |
| `fm_map`/`fm_unmap` | POSIX mmap | unchanged (host code) | MAPS |
| `hasUnifiedMemory` gate | unified-memory check | Honeykrisp device is unified | MAPS |

## Shader-language features used → translation status

Surveyed all 48 `.metal` files; counts from the five largest engines:

- **`bfloat` storage+arithmetic** (dflash2: ~65 uses; inkling_fast: ~134;
  mlx.metal, kernels.metal, inkling_*): MSL bf16 with float-promoted
  arithmetic and RNE narrowing. **Handled**: m2v's `metal_stdlib` provides
  `typedef __bf16 bfloat` and `sweep/bfloat_to_i16.py` retypes the module
  to i16 before clspv (clspv rejects LLVM bfloat). Same semantics.
- **MPP matrix ops** (`simdgroup_float8x8`, `simdgroup_load/store`,
  `simdgroup_multiply_accumulate`, `make_filled_simdgroup_matrix`):
  used in `mlx.metal` (QMM + attention) and `exact2.metal` (exact
  prefill). **Handled**: metal2vk ships
  `include/MetalPerformancePrimitives/MetalPerformancePrimitives.h`,
  a shim onto `VK_KHR_cooperative_matrix` (`coopmat-info.sh` reports
  driver support; Honeykrisp exposes it).
- **simdgroup ops** (`simd_sum`, `simd_shuffle*` incl. xor/down/up,
  `simd_prefix_*`, `simd_min/max`, `simd_ballot/vote/any`,
  `simd_broadcast_first`, 32-lane simdgroup assumed): → SPIR-V subgroup
  ops; m2v's measured corpus (610 uzu/TensorFold kernels, 31/31
  run-verified on M1) already exercises these.
- **Atomics**: `threadgroup/device atomic_uint`,
  `atomic_fetch_add_explicit`, `atomic_load/store_explicit`,
  `atomic_thread_fence` → SPIR-V atomics + memory scopes. Standard.
- **`threadgroup` storage + `threadgroup_barrier(mem_flags)`** →
  workgroup memory + control/memory barriers. Standard.
- **`metal::precise::*` / `metal::fast::*`** math qualifiers → the m2v
  prelude maps MSL math modes.
- **GPU-address dereference**: kernels walk `device` pointers packed into
  `Matrix`/`MK`/`MKX`/`MKLSA` param blocks (BDA). →
  `VK_KHR_buffer_device_address`; `m2v_buffer_gpu_address` fills the
  same u64 slots. The Zig comptime size checks (`Params==160`,
  `ExpertParams==96`, `ParamsX`, `LSAParams==240`, `Matrix==56`) pin the
  ABI; Vulkan binding limits are fine (≤8 buffers + params blob).
- **`setBytes` params at index 8** → `m2v_encoder_set_bytes(8, ...)`.
  The translator emits a matching binding; no push-constant needed.
- **1-D dispatches only** — no 2-D/3-D grids, no `MTLTexture`, no
  `[[stage_in]]`, no render/mesh/object shaders, no dynamic threadgroup
  memory (`setThreadgroupMemoryLength` never called), no
  `MTLArgumentBuffer`. Verified by grep over all `.metal` sources.

## Gap list (exact blockers)

1. **`fm_wrap` zero-copy weight mapping** — the largest host gap. Metal
   wraps the `MAP_PRIVATE` mmap'd checkpoint directly (weights page in,
   no copy). `m2v` has no host-pointer import in the public API.
   Fallback in `metal_linux.c`: allocate + `memcpy` into a device
   buffer, then `munmap`. Correct, costs one load-time copy (~20 GB for
   Qwen4-35B-A3B-4bit — transient 2× footprint on unified memory).
   Better fix later: `VK_EXT_external_memory_host` if the driver has it,
   or a native `m2v_device_import_host_ptr`.
2. **ICB replay** (`fm_replay_prepare/enable/clear` →
   `MTLIndirectCommandBuffer`): no Vulkan equivalent on Honeykrisp
   (`VK_EXT_device_generated_commands` is absent). **Blast radius:
   Flint-only** — `prepareReplay`/`setReplay`/`clearReplay` appear only
   in `model.zig`, `benchmark.zig`, `replay_tests.zig`, `metal.zig`. The
   mega engine (`src/mega/*`: Qwen4, DFlash2, Inkling, LFM) and Parakeet
   never call them. Stub returns a clean failure; port unaffected.
3. **Host-side event signal** for `fm_d2_signal` (MTLSharedEvent
   `.signaledValue` setter): m2v exposes event create/query/host-wait +
   queue signal/wait, but no host-side signal. Needs a ~10-line m2v
   addition (`m2v_event_signal` → `vkSignalSemaphore`). Until then the
   gated-decode path (`exec.d2GatedForward` + `d2-probe`) compiles but
   the gate can't be host-released.
4. **Per-dispatch counter sampling** (`FLINT_PROFILE`,
   `MTLCounterSampleBuffer`): no `VK_KHR_performance_query` class of
   counters on this driver. Diagnostics-only feature; fall back to
   command-buffer timestamps or leave `fm_profile_begin` failing
   cleanly. Not a blocker.
5. **`image.m`** — ImageIO/CoreGraphics decoder (PNG/JPEG/WebP/HEIC/
   TIFF/GIF/BMP + remote fetch + EXIF orientation). Pure CPU, but Apple
   frameworks: needs a Linux replacement (stb_image or
   libspng+libjpeg-turbo + an EXIF-orientation table — the orientation
   math in `image.m` ports verbatim). Only affects `nano run --image`
   (Inkling vision).
6. **`build.zig` platform gate** — `@panic` on non-macOS/iOS/aarch64 at
   line 56; `addMetalSdk` links Foundation/Metal/CoreGraphics/ImageIO/
   Accelerate. Linux build swaps `metal.m`→`metal_linux.c`, links
   `libm2v` + `vulkan`, and adds the `.m2vlib` translation step for the
   two kernel blobs (`metal.zig`'s Flint set, `gpu.zig`'s mega `source`
   / `lfm_source` / parakeet set).
7. **Accelerate framework** — linked by the nano module, parakeet,
   voice (speaker-embedding convolutions + mel front-end host math).
   Needs BLAS/vDSP equivalents (Accelerate→OpenBLAS/BLIS or plain
   loops — the usage is small; check `voice/graph.zig` call sites).

## Verification plan

- Compile gate: all mega `.metal` blobs through `sweep/` translate +
  `bfloat_to_i16` + clspv, land in one `.m2vlib` per engine.
- Route gate: `m2v_route_kernel` per kernel; CHECKED routes need a
  reference (python model or golden Metal output) before first run —
  reuse nanoattention's own `_tests.zig` expectations as the reference
  corpus where practical.
- Host gate: `metal_linux.c` maps the full `fm_*` surface the Zig side
  declares (48 externs), preserving error-string semantics through
  `fm_error`/`m2v_last_error`.
- Run gate (on the M1 Ultra / M1 Max Linux boxes): `zig build test-mega`
  headless kernel tests against Honeykrisp, then
  `nano run LFM3-checkpoint` smoke, then the Qwen4/DFlash2 bench.

## Bottom line

The kernel side is a **compile-and-verify** job, not a rewrite: every
shader feature these kernels use (bf16, MPP 8×8 matrix, simdgroups,
atomics, BDA) is already in metal2vk's proven corpus. The host side is
one translation unit (`metal_linux.c`, this tree) implementing `fm_*`
on `m2v_*`. Real work is three items: host-pointer import (or the copy
fallback), a one-function m2v event-signal addition, and small host
deps (image decode, Accelerate). ICB replay and counter profiling are
Flint/diagnostic-only and can stay stubbed.
