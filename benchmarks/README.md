# Benchmark evidence

[`local-flint-int4.json`](local-flint-int4.json) and [`local-flint-v1.1-int4.json`](local-flint-v1.1-int4.json) record local builds and runs without model weights, raw local logs, or machine paths.

## Flint 1.1 (`group_size=32` INT4)

Apple M3 Ultra, 60 GPU cores, 256 GB unified memory; Zig 0.17.0 ReleaseFast, Lean 4.36.0; `RecursiveSI/flint-v1.1-int4` (25.05 GB affine-INT4 checkpoint, `group_size=32`, 5 shards) with FP32 native activations and KV cache:

| Engine | Median decode tokens/s |
| --- | ---: |
| nanoattention / Zig FP32 (`--fast-decode`) | **153.68** |
| nanoattention / Zig FP32 (`--mlx-attention --staged-row-tile 2`) | **134.70** |
| nanoattention / Zig FP32 (staged default, `--staged-row-tile 2`) | **113.51** |
| Stock MLX FP32 | 90.86–91.54 |
| Stock MLX BF16 | 81.63–87.76 |

With `--fast-decode`, short-context (`21` prompt / `64` decode) runs hit **154.77 / 153.68 / 152.50 tok/s** (1.69× over paired Stock MLX FP32 `90.86`, 1.75× over BF16 `87.76`; both `zig_fp32` and `mlx_fp32` matched greedy checksum `182381`). Earlier `--staged-row-tile 2` runs hit **113.35 / 113.51 / 114.78 tok/s** (staged) and **120.97 / 134.70 / 135.84 tok/s** (`--mlx-attention`). Full-model numerical parity against unsteered FP32 MLX passed with `16/16` greedy agreement across `--fast-decode` short (`27/27` top-1, max abs error `1.98e-4`), `--fast-decode` 1K sequential (`16/16` top-1, max abs error `1.83e-4`), `--mlx-attention` (`27/27` top-1, max abs error `1.98e-4`), default staged (`27/27` top-1, max abs error `1.98e-4`), and coding staged (`36/36` top-1, max abs error `2.37e-4`).

### Context scaling (`1K / 4K / 8K`, FP32 KV cache)

Measured with `--fast-decode --decode-tokens 64 --repeats 3 --reuse-prefill` on Apple M3 Ultra (`256 GB`) against same-machine Stock MLX (`512`-token chunked prefill baseline):

| Context | nanoattention (`--fast-decode`) | Stock MLX FP32 | Stock MLX BF16 | Speedup vs MLX best |
| --- | ---: | ---: | ---: | ---: |
| `1K` (`1,024` prompt) | **134.32 tok/s** | 79.75 tok/s | 81.73 tok/s | **1.64×** |
| `4K` (`4,096` prompt) | **131.48 tok/s** | 78.88 tok/s | 81.27 tok/s | **1.62×** |
| `8K` (`8,192` prompt) | **125.58 tok/s** | 70.12 tok/s | 79.77 tok/s | **1.57×** |

## Flint 1.0 standalone rerun (`group_size=64` INT4)

Apple M3 Ultra, 60 GPU cores, 256 GB unified memory; Zig 0.17.0 ReleaseSafe, Lean 4.35.0; the existing 22.57 GB affine-INT4 Flint export with FP32 native activations and KV cache.

| Engine | Median decode tokens/s |
| --- | ---: |
| nanoattention / Zig FP32 | **120.40** |
| Stock MLX FP32 | 96.84 |
| Stock MLX BF16 | 91.96 |

Native runs: **120.18 / 120.40 / 121.12 tok/s**. Each processes the same 21-token coding prompt and 64 teacher-forced decode inputs, with three warmed repetitions. The runner waits for GPU completion and reads a greedy prediction on the CPU at each decode step. Loading, cache reset/creation, dtype conversion, and warmup are excluded. Native execution uses one submission and 489 dispatches per token. Prefill is serial natively but batched in MLX; it is not an equivalent-operation prefill comparison.

The standalone build passed 42 unit/kernel tests, six generated-binding tests, six proof-verifier tests, and seven independent NumPy synthetic checkpoint cases. All native source and Lean proof files are byte-identical to the pre-extraction version whose full-model, all-vocabulary-logit parity checks are summarized in the JSON. Those parity checks were not rerun for the extraction; the native build, tests, synthetic parity, and performance comparison were rerun in this folder.

## Recursive's published numbers

The [`rec` README](https://github.com/recursive-oss/rec) and [throughput chart](https://github.com/recursive-oss/rec/blob/main/.github/assets/throughput.svg) report Flint on **M4 Pro / 48 GB / 4-bit weights** at **131.2 tok/s (`1K`)**, **123.0 tok/s (`4K`)**, **113.7 tok/s (`8K`)**, down to **22.6 tok/s (`252K`)**, using five runs and 1,024 output steps with prefill excluded (`rec` restricts execution to M4/M5 chips and does not run on M3 Ultra). On M3 Ultra (`256 GB`) with FP32 activations and KV cache, `nanoattention --fast-decode` measures **134.32 tok/s (`1K`)**, **131.48 tok/s (`4K`)**, and **125.58 tok/s (`8K`)** under the 64-step reused-prefill teacher-forced benchmark above — higher raw decode throughput than `rec`'s published M4 Pro chart at `1K`–`8K`, though measured on different Apple Silicon hardware (M3 Ultra vs M4 Pro) and 64 vs 1,024 output steps.

The local MLX comparison establishes this measured workload only. It does not establish long-context or server throughput, broad task quality, bitwise equality, or overall MLX feature/performance parity. The runtime still lacks batched prefill, and MLX prefills substantially faster here. Reproduction commands are in the main [README](../README.md).
