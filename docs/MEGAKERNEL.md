# The megakernel: a model-agnostic execution core

`nano` runs a model described as a **program**: a weight table, a state table and a flat list of generic operations with explicit shapes. A per-architecture **front end** turns `config.json` into that program. Nothing below the front end (planner, executor, kernels, sessions, benchmark) knows which model it runs, so a new architecture built from the existing operations needs no new Metal code. The Liquid front ends support LFM3-1.7B (specified in `docs/LFM3.md`) and the tested LFM2.5-1.2B-Instruct MLX 4-bit checkpoint. Inkling 2 Mini also has an experimental native token-ID path; see its [verification status](#inkling-2-mini-experimental).

"Megakernel" names the design goal (one generic execution core for every model), not a single monolithic GPU kernel: the reference executor issues one dispatch per operation into one command buffer per forward.

| file | role |
| --- | --- |
| `src/mega/ir.zig` | the IR: state kinds, operations, `Program`, `Builder`, structural validation |
| `src/mega/lfm3.zig`, `src/mega/lfm2.zig` | Liquid configuration parsers and shared program builder |
| `src/mega/frontend.zig` | registry: `model_type` -> front end |
| `src/mega/plan.zig` | schedules: the op list grouped into launch steps (reference = one step per op; fusion patterns) |
| `src/mega/exec.zig` | binds a program to a checkpoint and Metal buffers; encodes and runs forwards |
| `src/mega/kernels.metal` | the reference kernels, one generic kernel per operation |
| `src/mega/fused.metal` | fused variants, each behind a knob |
| `src/mega/decode.metal` | single-row variants (split attention, attention prep, two-stage argmax), each behind a knob |
| `src/mega/inkling_long.metal`, `attnbench.zig` | Inkling's striped relative attention over 16-bit K and V mirrors (decode and prefill), behind `relative_stripes`; `nano attnbench` times it on synthetic caches |
| `src/mega/prefill.metal` | exact multi-row variants (matrix-matrix 4-bit linear, gated conv over rows), each behind a knob |
| `src/mega/decode2.metal` | decode climb 2: the gated pre-encoded decode (gate and gated embedding) and a register-resident sandwich norm, each behind a knob; `mk_d2_empty` for `nano d2-probe` |
| `src/mega/decode2_probe.zig`, `decode2_tests.zig` | `nano d2-probe` (launch, barrier, submission and wake latency, matvec bandwidth); the headless bit tests of `decode2.metal` |
| `src/mega/exact2.metal`, `exact2.zig` | exact multi-row variants on the matrix units (4-bit linear as simdgroup 8 x 8 x 8 steps, batched attention), each behind a knob; `nano exact2-bench` |
| `src/mega/mlx.metal` | the `mlx-arith` tier: ports of stock MLX's batched kernels (`affine_qmm_t`, split K, steel attention), bit-identical to MLX, not to the reference (`docs/MLX-PREFILL.md`) |
| `src/mega/mlxop.zig` | `nano mlx-op`: one MLX-arithmetic operation on given inputs, for `tools/nano_mlx_ops.py` |
| `src/mega/knobs.zig` | the run-time knobs |
| `src/mega/gpu.zig` | the parameter blocks and dispatch over the shared bridge (`src/metal.m`, unchanged) |
| `src/mega/session.zig`, `bench.zig`, `main.zig` | `nano session` (Flint's JSONL protocol), `nano bench`, the CLI |
| `src/mega/kernel_tests.zig` | headless Metal tests of every kernel against plain CPU code |
| `src/mega/candidates/*.json` | the QD seed candidates |
| `tools/nano_verify.py`, `nano_sessions.py`, `nano_bench.py`, `nano_qd.py` | golden checks, session checks, benchmark driver, quality-diversity trials |
| `tools/nano_gate_check.py` | decode climb 2: every admission case at feed 1 with batch 64, so single-row forwards run gated (`d2_gate`), against the pin |
| `tools/nano_mlx_ops.py` | the `mlx-arith` kernels against stock MLX bit for bit (`check`), MLX's and the port's per-operation times (`speed`, `time`) |

## 1. The IR

Everything the GPU touches is 32-bit words. A **state** is a named 2-D array of `width` words per row; its **kind** fixes addressing and lifetime:

| kind | rows allocated | addressed by | lifetime |
| --- | --- | --- | --- |
| `tokens` | batch | batch row | one forward (host-written u32 ids) |
| `scratch` | batch (or a fixed `rows`) | batch row | one forward; undefined between forwards |
| `sequence` | context | absolute position | the session (full-attention K and V) |
| `ring` | `min(horizon + batch, context)` | position mod capacity | the session (sliding K and V, conv windows) |
| `position` | 1 | | host-held count of cached positions; exactly one per program |

A ring's `horizon` is how far back any reader looks before the row being computed (window - 1 for sliding attention, taps - 1 for a causal conv). Capacity `horizon + batch` guarantees that the rows a batch writes never overwrite a row an earlier row of the same batch still has to read, so a batch of T rows sees exactly what T single-row forwards would see. Persistent state is the `sequence` and `ring` buffers plus the position, so a snapshot is those buffers' first `validRows(position)` rows (`ir.State.validRows`) and one integer.

A **view** is a column window `(state, col, width)` of a state's rows. Every operation reads and writes views; row stride is always the state's width. An operation processes `rows` consecutive token rows; row `r` of a forward is absolute position `position + r`.

### Operations

| op | semantics (per row) |
| --- | --- |
| `embed` | `out = table[token]`, dense or affine-quantized; optional bf16 output rounding |
| `rmsnorm` | `out = w * x / sqrt(mean(x^2) + eps)` over consecutive groups of `group` words (whole vector or per head); weight optional; in place allowed |
| `linear` | `out = W x`, `W` [out, in] dense (F32/F16/BF16) or MLX affine-quantized (any bits, any group) |
| `binary` | `out = act_a(a) (+ or *) act_b(b[i / b_every])`; acts identity, silu, sigmoid; `b_every` broadcasts a per-head gate |
| `store` | write the row to its position's slot of a `sequence` or `ring` state |
| `conv` | depthwise causal conv over a ring of past inputs, weight [channels, taps], tap `taps-1` = current position, zeros before position 0 |
| `rope` | rotate-half RoPE on pairs (i, i + rot/2) of each head with a per-pair frequency table; zero frequencies leave pairs unrotated, so partial (zero-tail) rotation is just a table |
| `attention` | grouped-query causal softmax attention over cached K/V of positions `[max(0, p - window + 1), p]` (window 0 = unbounded), fixed scale |
| `argmax` | lowest index of the row maximum; an all-ones sentinel on any non-finite value |

Two program-level fields complete it: `head_start` (ops from here on, the final norm, vocabulary projection and argmax, run only on the rows whose logits are wanted, so prefill skips the 128,000-wide head for all but the last row), and `traces` (views recorded after given ops: the residual stream after the embedding and after each layer, for golden comparison).

`Program.validate` checks every id, that each view lies inside its state, every shape (weight shapes against views, head dims, ring horizons against windows and taps), aliasing that a kernel cannot do in place (`linear`, `attention`), and that there is one position state. The binder then checks every weight's shape and dtype against the checkpoint header (`weights.Store.get`).

### What LFM3 compiles to

465 ops for 24 layers: 1 embed; per conv layer 16 (operator norm, in_proj, `B*X`, store, conv, `C*v`, out_proj, then 9 shared: post norm, add, ffn norm, w1, w3, silu-mul, w2, post norm, add); per attention layer 23 (operator norm, q/k/v/gate projections, q and k per-head norms, two ropes, two stores, attention, sigmoid-gate mul, o_proj, then the same 9); 3 head ops. 57 states: 20 scratch, 12 sequence (6 full layers x K, V), 23 rings (13 conv windows, 5 sliding layers x K, V), tokens, position. `nano inspect CHECKPOINT` prints this.

## 2. The executor

`exec.Engine.init` allocates all `tokens` and `scratch` states in one shared Metal buffer (the arena), one buffer per persistent state, one buffer of RoPE tables, and binds every weight by name and shape to the memory-mapped checkpoint. `forward(tokens, out_first)` writes the ids, encodes one step after another into one command buffer (the shared bridge puts a buffer barrier between consecutive dispatches), runs head steps only for rows `[out_first, T)`, waits, and advances the position. Logits and the GPU argmax of a row are then read straight from the arena. A failed forward poisons the engine until `reset`. `reset` is logical: every slot at a non-negative position is written before it is read and conv reads before position 0 are zeros, so stale rows are never observed.

### Exactness rule

Every reference kernel computes each token row with an expression tree that depends only on that row's data and absolute position, never on the batch size, the row's index in the batch, or how rows are grouped into threads. Reductions have a fixed order: RMSNorm uses a threadgroup size that is a function of the group length alone; the 4-bit linear is MLX's `qmv_fast` structure (lane L owns 16-input segments L, L+32, ...; per segment the inputs are prescaled by powers of two and summed, codes masked in place, and the row accumulates `scale * dot + sum * bias`; one `simd_sum` at the end), and its row and token tiles only choose which SIMD group computes a row; attention is an eight-SIMD online softmax whose visit order is a function of the row's own position range; conv sums taps in ascending order. This is why batched ingestion is bit-identical to one token at a time, and why every variant must keep each row's expression tree (section 4).

## 3. Correctness, as verified

Commands and the numbers they produced are in `reports/megakernel.md`. In short:

- `tools/nano_verify.py` runs `nano eval` on a golden case and compares per-layer residual streams, all-vocabulary logits at the stored positions, top-1 at every stored position and the greedy continuation. The gate is fixed: largest absolute error at most `2 x float32_noise_floor + reference_error` (the golden producer's own distance from float64), top-1 equal everywhere, greedy identical. With several `--feeds` every feed must also be bit-identical to the first. `--f64` additionally compares with the independent NumPy float64 model.
- `tools/nano_sessions.py` checks `nano session` on the tiny checkpoints (against the float64 reference, every turn) and on the real checkpoint (continued session equals a fresh replay bit for bit, batch 1/64/256 bit-identical, EOS, byte accounting).
- `zig build test` runs the IR, front-end, planner, knob and session unit tests and the headless kernel tests.

## 4. Knobs and variants

A **knob** selects among compiled-in variants at run time: `nano ... --knobs FILE.json` and/or `--knob name=value` (flags apply after the file). Unknown names and invalid values fail closed. The defaults are the **reference executor**: one dispatch per op, no fusion. It is always available and is what everything is checked against.

| knob | values | effect |
| --- | --- | --- |
| `batch` | 1..4096 (default 64) | token rows per prefill forward; decode is always 1 row |
| `decode_rows`, `prefill_rows` | 1, 2, 4, 8 | output rows per SIMD group of the 4-bit linear (single-row and multi-row forwards) |
| `decode_tokens`, `prefill_tokens` | 1, 2, 4 | token rows per SIMD group of the 4-bit linear |
| `linear_group` | 32..1024, multiple of 32 | threads per threadgroup of the 4-bit linear |
| `fuse_projections` | bool | up to 4 consecutive 4-bit linears sharing one input in one launch (q/k/v/gate) |
| `fuse_glu` | bool | linear, linear, binary (gate, up, silu-mul) in one launch; intermediates never stored |
| `fuse_norms` | bool | rmsnorm, residual add, rmsnorm (sandwich post-norm + next pre-norm) in one launch |
| `fuse_conv` | bool | mul, store, conv, mul (the gated short conv) in one launch |
| `fuse_gate` | bool | attention with the per-head sigmoid gate as epilogue |
| `decode_attention` | 0, 2 | single-row attention: reference, or split into a parallel scores launch and a block chain over the stored scores (decode.metal) |
| `fuse_attn_prep` | bool | q/k per-head norms, both ropes and the K/V stores of an attention layer in one launch |
| `decode_argmax` | 0, 1 | argmax: one threadgroup per row, or two-stage (64 slices) |
| `prefill_mm` | bool | multi-row 4-bit linears through `mk_q4_prep` plus the exact matrix-matrix kernels (prefill.metal); tile `mm_rows` x `mm_tokens` = 2 x 8, `mm_half`, `mm_group` threads |
| `conv_rows` | bool | multi-row fused gated conv as two launches (store every row, then every (row, channel) in parallel); needs `fuse_conv` |
| `head_trim` | bool | rows without logits stop after the program's last store to a persistent state (`exec.trimmedHead`); traced forwards keep the program's head |
| `mlx_linear` | bool | **mlx-arith tier**: multi-row 4-bit linears at or above MLX's vector limit through the port of MLX's `affine_qmm_t` / split K |
| `mlx_attention` | bool | **mlx-arith tier**: attention of more than 8 rows (head dim 128) through the port of MLX's steel attention |
| `mlx_multi` | bool | with `mlx_linear`: unsplit MLX products sharing an input in one launch |
| `mlx_qmm2` | bool | (c2-prefill-mlx) with `mlx_linear`: the products stock MLX runs unsplit (plain and `mlx_multi`) through `mk_mlx2_qmm` / `mk_mlx2_multi` (mlx2.metal): stock's output bits in 64 x 16 tiles, x read from device memory, double-buffered dequantized weights |
| `mlx_glu2` | bool | (c2-prefill-mlx) with `mlx_linear` and `fuse_glu`: gate, up and the GLU product in one `mk_mlx2_glu` launch, equal bit for bit to the two products then `mk_binary` |
| `mlx_attention2` | bool | (c2-prefill-mlx) with `mlx_attention`: `mk_mlx2_attention[_gated]`, the port's arithmetic rescheduled (heaviest query blocks first, queries in registers, two barriers per key block) |
| `conv_rows2` | bool | (c2-prefill-mlx) with `conv_rows`: `mk_gated_conv_rows2`, the same arithmetic without a 64-bit modulo per tap |
| `d2_gate` | bool | single-row forwards with logits: while token k runs, the forward for k + 1 is encoded and committed behind a one-thread GPU gate that the host opens only after it has read token k and written token k + 1 (section 4a); needs `batch` >= 2 (else ungated) |
| `d2_gate_spins` | 1.. (default 200,000) | the gate's bound in atomic loads; a gate that gives up first costs a synchronous recomputation, never a wrong token |
| `d2_norm_regs` | bool | single-row forwards: the fused sandwich norm keeps y, r and both weights in registers (`mk_d2_norm_add_norm`) instead of storing r and reading it back |
| `x2_linear` | bool | multi-row 4-bit linears through `mk_x2_prep` + `mk_x2mm_q4` (exact2.metal): each quad chain of the reference tree is one simdgroup 8 x 8 x 8 step; projections and GLU run as their separate linears and the reference binary op |
| `x2_half` | bool | with `x2_linear`: the unpacked codes staged as half in threadgroup memory (exact for masked 4-bit codes) |
| `x2_attention` | bool | multi-row attention (head dim up to 256, 1 to 8 query heads per KV head) as scores, softmax scalars and value chains over all rows (exact2.metal) |

None of these changes any row's arithmetic except the `mlx_*` knobs, which replace it by stock MLX's (section 5, "Two tiers"); QD admission (below) checks that bit for bit rather than trusting it. Fusion is a planner pass (`plan.build`) over structural patterns (op kinds, views, activations, weight formats and liveness of intermediates via `plan.deadAfter`), so it applies to any program with the pattern, not to LFM3 by name.

### 4a. Gated pre-encoded decode (`d2_gate`)

Measured with `nano bench --decode-detail 1` (split-attn, 64-token prompt): of 4,146 us a token, 59 us is host encoding, 3,281 us command-buffer GPU time, and about 800 us is neither: about 580 us from `commit` to the GPU starting the buffer and about 200 us from the GPU finishing it to `waitUntilCompleted` returning. Spinning on the status or on a completion handler does not shorten the wake; back-to-back command buffers start 0.6 us apart; a host `MTLSharedEvent` signal takes about 620 us to start a waiting buffer (`nano d2-probe`).

With `d2_gate`, `exec.d2GatedForward` commits the forward for position k + 1 while token k runs, as one command buffer whose first launch is `mk_d2_gate_packed`: one thread spins (bounded) until the gate word carries the forward's generation. The host spins on token k's argmax word (written about 2 us before the GPU end time, after every other launch of the forward), returns it, and when called with token k + 1 writes `generation << 20 | token` into the gate word and encodes k + 2 behind a new gate. `mk_d2_embed_gated` is `mk_embed` with the token read from that word; every other launch is the ordinary one, so the arithmetic is the reference's. The host still reads every token before the next forward starts and chooses the next input, as in the synchronous protocol; only the command encoding and submission are done ahead.

If the gate gives up before the host opens it, the embedding sees a stale generation, writes NaN, the argmax returns the non-finite sentinel and the host recomputes that token synchronously (`d2_redos`). A forward run past the last token (at a stop, or when the host settles before any other forward) writes only rows of positions not yet committed; the next forward at that position rewrites them before reading, provided every wrapping ring keeps a row beyond its horizon plus the current one (`exec.d2GateSafe`: capacity >= horizon + 2, so `batch` >= 2). `Engine.d2Settle` opens a waiting gate and drains; every non-gated forward, `logits` and `deinit` go through it or wait for the current buffer. One extra launch a token (198). `nano_qd.py trial` admits with `batch` = feed, so at feed 1 the engine runs ungated; `tools/nano_gate_check.py` re-runs every admission case at feed 1 with batch 64 (every token gated), and with `--spins 1` forces every gate to give up so the recomputation path runs too.

### Adding a variant

1. Write the kernel (in `fused.metal` or a new `.metal` file appended to `gpu.source`). It must reproduce, for every token row, the reference kernels' expression trees: same lane ownership of reduction inputs, same accumulation order, same formulas; only launches, stores of dead intermediates and redundant loads may go. Reassociating a floating-point sum is a different reference, not a variant, and is not admitted (QD.md).
2. Add a knob value (a new field in `knobs.zig` with a default that keeps the reference, or a new allowed value of an existing knob) and, for a fusion, a pattern in `plan.zig` (`Fusion`, `Step`, a `match*` function) plus its encoder in `exec.encodeFused`. Never change a default to make a variant run.
3. Add a headless test in `kernel_tests.zig` that the variant equals its reference dispatch sequence bit for bit on random data, and a planner test that the steps cover every op exactly once.
4. Run it through `tools/nano_qd.py trial` (section 5).

## 5. The quality-diversity loop (`docs/QD.md`)

**Two tiers.** The exact tier admits a candidate only if its logits are bit-identical to the pinned reference executor's (decode and batched ingestion). The `mlx-arith` tier (`docs/QD.md`) admits prefill candidates whose kernels are bit-identical ports of stock MLX's batched kernels (checked against MLX by `tools/nano_mlx_ops.py check`) and which meet the goldens' float32 gate end to end with identical greedy tokens; they live in their own cells (families `mlx-*`). Decode is exact in both. Exact stays the default; `docs/MLX-PREFILL.md` describes what stock MLX does and what the ports match.

`nano bench CHECKPOINT --prompt-tokens N --decode-tokens 256 --repeats 3 [--bench-tokens F]` reports, as one JSON line, the active `"preset"`, prefill and decode tokens a second (one untimed warm-up run, then the repeats from a reset state; medians; loading excluded; decode is teacher-forced with the GPU argmax read back every token), the per-repeat seconds, forwards, dispatches per prefill forward and per decode token, and a prediction checksum that must be equal across repeats. When `--knobs` is omitted, `nano bench` auto-selects each model's tuned preset (`inkling` for `inkling2_loop`, `exact` / `lfm-ios` for `lfm3`/`lfm2`, `qwen38` for `qwen3_5*`); `--knobs` accepts either a preset name (`reference`, `exact`, `mlx-prefill`, `inkling`, `qwen38`, `lfm-ios`) or a JSON file path (`--knobs reference` runs the unoptimized reference executor, which `eval`/`session`/`generate`/`encode` still use by default). Add `--decode-mode greedy` to feed each argmax back as the next input; it runs a fixed step count without stopping at EOS. `tools/nano_bench.py tokens` writes the stock-MLX baseline's exact workload (BOS + `tools/benchmark.py`'s code continuation, and its 256 decode ids) and checks it against `benchmarks/lfm3-mlx-baseline.json`; `nano_bench.py run` runs one guarded process per length.

`tools/nano_qd.py` maintains the archive in `$NANO_WORK/qd/lfm3/` (a copy of the LFM3 search's archive is in `benchmarks/lfm3-qd/`):

- `pin-reference BINARY --why ...`: runs the reference executor (default knobs, one token at a time) of a verified binary on every admission case, checks it against the goldens with `nano_verify`'s gate, and stores the fingerprints (sha256 of the all-vocabulary logits at the stored positions, top-1, greedy) in `reference.json`. A binary whose own reference executor no longer reproduces the pin admits nothing: that catches a mutation that edits the reference kernels. Re-pinning needs `--replace --why` and keeps the old pin in `reference-history.jsonl`.
- `trial BINARY CANDIDATE.json --proposer NAME --why ...`: **admission** (the binary's reference reproduces the pin; then the candidate's fingerprints equal the pin on the 7 tiny checkpoints at feeds 1, 7 and its batch, and on `short` and `window` at feeds 1 and its batch, `--long` adds `long`; an optional `--certify-cmd` such as the Lean checker records `certified` on exit 0, otherwise `empirical`), then **quality** under the inference lock (`nano bench` at 64, 1,024 and 4,096 tokens; the candidate's cell per objective and length is objective x bucket x dispatches-per-token bin x family; an occupied cell is contested by interleaving elite and challenger runs, at least three rounds each, and the challenger wins only if its median beats the elite's by more than max(1%, 2 x the elite's own spread)), then the **record** (`trials.jsonl` appended; `archive.json` rewritten atomically under an exclusive `flock` on `archive.lock`; `elites.md` regenerated). Rejected and losing trials stay in `trials.jsonl`.
- `baseline` records the stock-MLX numbers beside the cells; `parents` prints the occupied cells (where mutations start); `render` regenerates `elites.md`.
- Every `nano eval` and `nano bench` on the real checkpoint goes through `tools/guarded_run.py` and the inference lock (`nano_bench.guarded`, which waits while the lock is held or the guard reports too little memory headroom); tiny-checkpoint evaluations do not. A feed longer than the prompt is clamped to the prompt (one forward), since the engine clamps its batch to the context.
- `trial --admission mlx-arith` admits in the second tier (`admit_mlx`: the binary's reference still reproduces the pin; on every tiny checkpoint and on `short`, `window` and `long` the candidate meets the goldens' gate with identical greedy tokens; the largest difference from the exact batched path is recorded; `target/nano-mlx-ops.json` is attached). `--extra-feeds` adds feeds on the real goldens. `--compare CANDIDATE.json` (repeatable) times other candidates interleaved beside the challenger, recorded, contesting no cell.
- `screen BINARY NAME=knobs.json ...` interleaves knob sets at one length (`--metric prefill|decode`) for a quick, locked comparison; results go to `target/screens.jsonl`.
- `tools/nano_bench.py versus BINARY CKPT NAME=cand.json ... --mlx mlx_f32,mlx_bf16` interleaves candidates with stock MLX (`tools/lfm3_benchmark.py` under `$NANO_MLX_PYTHON`) per length and round, each process under the lock.
- `--objectives decode` (or `prefill`) contests and writes only that objective's cells (each bench run still measures both); `--lengths` restricts the prompt lengths; `--rounds` (default 3) sets the interleaved rounds. For screening an idea cheaply, `tools/nano_bench.py run ... --lengths 1024` is one locked process.
- Certificates: `--certify-cmd "python3 tools/lean_certify.py {candidate}"` (the Lean checker, developed on a separate branch) (exit 0 certified, 1 differs, 2 undecided). The Lean port mirrors a snapshot of these sources and answers undecided (recorded `empirical`) when they differ from it.

A candidate file: `{"name", "knobs", "family" (optional; default per-op / fused-partial / fused-layer from the fusion knobs), "hypothesis", "expected": {"decode": percent, "prefill": percent}}`. The trial records whether the measurement agreed with the hypothesis.

## 6. Adding a model

Write `src/mega/<model>.zig` with `build(gpa, config_bytes, checkpoint, options) !ir.Program`: parse `config.json` (fail closed on every field or feature you do not implement), declare states and weights by checkpoint name and logical shape, emit the ops, mark the head, add traces after the embedding and each layer, and register it by `model_type` in `frontend.zig`. Add a CPU test that the program validates and has the expected states and op counts from a config alone (see `lfm3.zig`). Then produce goldens (a NumPy float64 reference written from the specification, tiny synthetic checkpoints with the same tensor names) and run `nano_verify.py`. If the model needs an operation the IR does not have, add it to `ir.zig` (with validation), a reference kernel to `kernels.metal` (with the exactness rule above), its encoder to `exec.encode`, its reads and writes to `plan.access`, and a headless test against CPU code.

## 7. What Flint would need

Flint (the INT4 checkpoint's `config.json`, `model_type` `flint`): 49 layers, hidden 2048, 32 query and 4 KV heads of 128, layers 0 and 1 dense MLP (6,144) and 47 MoE layers (256 experts of 512, 6 routed per token by a sigmoid router with `norm_topk_prob`, plus an ungated shared expert of 1,024), 14 full-attention layers with **no RoPE** and 35 sliding layers (window 513) with RoPE theta 10,000, learned **attention sinks** (denominator only), RMSNorm eps 1e-6, untied 8-bit output head and 8-bit embedding, 4-bit group-64 elsewhere, 4 EOS ids, 22.6 GB in 5 shards.

Already covered by today's operations: the dense layers, GQA attention, sliding rings, RMSNorm, SwiGLU, the shared expert (linears plus an add), untied head (a different weight), 8-bit embedding and head (`embed` and `mk_linear_generic` handle any bit width, slowly), several EOS ids, multi-shard checkpoints (`weights.Store`). **NoPE global layers need nothing**: the front end simply emits no `rope` op for those layers.

New operations, each with a reference kernel, validation, planner access entry and a headless CPU test:

1. **Router top-k** (`topk`): per row, select k of N scores (sigmoid scores, deterministic lowest-index ties, finite check), optionally add a selection-only bias (Flint's config says `router_expert_bias: false`), renormalise the selected weights (`norm_topk_prob`), write k u32 indices and k float weights to scratch views. A unary activation is also needed (today's `binary` always has two operands): a small `unary` op or an `act` field on `linear`. About 150 lines of Zig and Metal plus tests.
2. **Expert linear** (`expert_linear`): `out[j] = W[idx[j]] x` for the k selected experts of each row, from a stacked quantized weight [E, out, in]; the binder needs 3-D weight shapes and per-expert offsets. For exactness each (row, expert) product must use the same per-row expression tree as `linear`; batched prefill then gathers different experts per row, which the reference can do row by row and a variant can regroup by expert. About 250 lines plus tests; this is where all the performance work for Flint would go.
3. **Mixture** (`mixture`): `out = sum_j w[j] * y[j]` in a fixed j order, plus the shared expert through the existing add. About 60 lines.
4. **Attention sinks**: an optional per-head sink weight on `attention`, added to the softmax denominator only (`exp(sink - m)` merged into the total). The merge order must be fixed and documented; to match the existing Flint path bit for bit it would have to follow `attention_parallel.metal`'s order. About 40 lines.

Honest estimate: the front end (`flint.zig`, about 300 lines) plus these four operations is two to four days of work to correct-against-goldens, given goldens (Flint has MLX references in this repository's tools, but no NumPy float64 model like `lfm3_reference.py`, and one would have to be written). It would be correct long before it is fast: the per-op reference would issue about 49 x 25 = 1,200+ dispatches per decode token, against the hand-fused Flint path's 489, and the expert linears need their own variants (grouping rows by expert in prefill, fusing gate/up across the 6 experts) before the megakernel could compete with `flint`. Bit identity with the existing `flint` binary is not expected: its kernels use different reduction orders (`README.md`, "Execution architecture").

## 8. Limits

- One sequence at a time; no multi-row padded batches.
- Activations, caches and accumulation are float32 (KV bytes are 4 per element). No bf16 activation mode, so outputs differ from stock MLX's default bf16 run by up to 0.5 in logits, as the golden documents for MLX itself; they match MLX float32 at the float32 noise floor.
- Every op is a separate dispatch in the reference schedule (465 per LFM3 decode token); there is no persistent single-dispatch interpreter for the megakernel. With `d2_gate` the gate is a bounded one-thread spin on a host-written word, not threadgroups waiting on each other. The bridge puts a barrier between every two dispatches; stock MLX overlaps independent kernels (its encoder is concurrent), which `mlx_multi` recovers only for products sharing an input.
- Exact prefill is about a third of the `mlx-arith` tier's rate at 1,024 and 4,096 tokens: the exact tree (MLX's `qmv_fast` per row) uses the matrix units only for its 4-input quad chains (`x2_linear`), so half of every 8 x 8 x 8 step is zeros and the quad sums, scale and bias terms, per-lane sums and the pair tree over the 32 lane sums are element-wise work. The `mlx-arith` tier is float32 only; with the restructured kernels (`mlx_qmm2`, `mlx_glu2`, `mlx_attention2`) it is ahead of stock MLX float32 at every length and level with or slightly ahead of stock's bf16 prefill at 1,024 and 4,096 tokens (`benchmarks/lfm3-prefill-search.md`).
- `mlxVectorLimit` encodes MLX's `get_qmv_batch_limit` for Ultra GPUs (architecture size `d`, every generation; this machine is `applegpu_g15d`) only; base, Pro and Max GPUs need their rows of that table before `mlx_linear` reproduces MLX's kernel choice.
- `eval --hidden-out` synchronises the GPU after every traced layer; it is for correctness runs only and is slow fed one token at a time.
- Greedy decoding only; no sampling, repetition penalty or speculative decoding. No rewind and no prefix cache in `nano session` (state is easy to snapshot: the persistent buffers' valid rows and the position).
- The 4-bit fast linear needs `group % 16 == 0`, `in % 16 == 0` and even byte offsets (4-byte for float32 scales or biases); anything else takes `mk_linear_generic` (correct, but about 40 times slower on LFM3). LFM3's safetensors data section starts at byte 75,002, so every tensor sits 2 bytes off a word boundary; `mk_word` reads such a code word as two halves (the same word, so the same arithmetic). An earlier version required 4-byte alignment and silently ran every real-model linear through the generic kernel at 7.9 decode tokens a second. Use `FLINT_PROFILE=1` (the shared bridge's per-dispatch profiler) to see which kernels a program actually runs. Fused projections and GLU additionally need all matrices in one buffer with one group size, else the planner leaves them unfused.
- Contexts beyond 4,096 tokens are not covered by any golden.
- Bit identity of a variant with the reference is established empirically (admission), not proved: the library is compiled with `MTLMathModeSafe` (no reassociation), but whether the Metal compiler contracts a multiply-add into an FMA can differ between a fused kernel and its reference sequence. A Lean certificate covers the expression tree, not the compiler.


## Inkling 2 Mini (experimental)

`src/mega/inkling2_loop.zig` lowers the released `inkling2_loop` text graph into
48 visits over 24 physical layers. Each visit has separate KV and convolution
state; repeated core visits share weights. The executor reads the original
NVFP4/MXFP8 expert weights in place and auto-detects both the official
`thinkingmachines/Inkling-2-Mini` layout (`model.llm.*`) and `mlx-lm` exports
such as `mlx-community/Inkling-2-Mini-4bit` (`model.language_model.*` with
affine 4/8-bit dense weights and `U32`-packed NVFP4/MXFP8 experts using
`global_scale`), while rejecting split-MLP `language_model.model.*` exports with
a diagnostic error. `nano` has no MLX dependency; MLX is the independent
reference used by `tools/nano_inkling_verify.py`.

Verified with the original `thinkingmachines/Inkling-2-Mini` checkpoint at
`ed40e7da625f594fc9c4990f5f66be24873c22d7`: `nano inspect` bound all 822 text
weights, and `eval`, `generate`, and `session` ran with token IDs. For the
four-token fixture below, native feeds 1 and 4 yielded byte-identical logits
and traces, and a continued session matched a fresh replay. The synthetic
fixture also checks batching and replay across a sliding-window boundary.

**MLX parity is not established.** With `mlx==0.32.4` and `mlx-lm` at
`0c4c99192230f1943dd468d297f0b8a64ae7b7c2` from `jundot/mlx-lm`, the four
prompt argmax IDs matched, but the third generated token differed and the
maximum logit difference was 0.429, outside the fixed `atol=0.125`,
`rtol=0.005` gate. The reference comparison should therefore return nonzero.

```sh
printf '[1,1234,42,1003]\n' > tokens.json
python3 tools/guarded_run.py --lock "$NANO_LOCK" --timeout 240 -- \
  zig-out/bin/nano eval "$CHECKPOINT" --context 32 --tokens-file tokens.json \
  --feed 1 --positions all --logits-out native.f32 --hidden-out native-hidden.f32 \
  --greedy 16 > native.json
python3 tools/guarded_run.py --lock "$NANO_LOCK" --timeout 180 -- \
  "$MLX_PYTHON" tools/nano_inkling_verify.py reference "$CHECKPOINT" \
  --tokens-file tokens.json --feed 1 --logits-out mlx.f32 \
  --hidden-out mlx-hidden.f32 --greedy 16 > mlx.json
python3 tools/nano_inkling_verify.py --reference-summary mlx.json \
  --candidate-summary native.json --reference-logits mlx.f32 \
  --candidate-logits native.f32 --reference-hidden mlx-hidden.f32 \
  --candidate-hidden native-hidden.f32 --atol 0.125 --rtol 0.005
```

Use the shared inference lock for both processes. This is the unfused text
reference path. No Inkling chat template, vision, DSpark, or full 1M-context
verification is included. Existing Lean certificates do not cover the Inkling
kernels.

### Throughput experiment

`tools/nano_inkling_bench.py` runs separate processes under the shared
inference lock, rotating their order across rounds. It uses the same
checkpoint, seeded token IDs and batch size; weights are loaded and a warmup
run happens before timing. Decode uses 24 teacher-forced tokens and MLX
queues the next step before reading back the previous argmax. The benchmark
records each prediction, not just their sum. Step 0 is the prompt's last row.

| Prompt tokens | Batch | Native prefill / decode | Pinned MLX prefill / decode | Matching predictions |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 64 | 547.0 / 37.9 | 509.4 / 31.0 | 24/25 |
| 1,024 | 128 | 723.9 / 33.4 | 700.5 / 29.8 | 24/25 |

These are medians of five interleaved rounds in tokens/s on an M3 Ultra.
Native prefill was 7.4% / 3.3% faster and decode was 22.3% / 12.3% faster at
64 / 1,024 tokens. Median combined prefill and 24-step forced-decode times
were 0.750 s vs 0.900 s at 64, and 2.132 s vs 2.265 s at 1,024. One
prediction differed in each workload in every round: step 18 for the short
prompt and step 7 for the long prompt. On the four-token fixture, the optimized
path matched all four prompt argmax IDs with either feed size. With feed 1 it
matched all 16 greedy IDs but failed the unchanged logit tolerance (maximum
absolute difference 0.625). With feed 4 it diverged at generated token 14.
These are performance measurements, not a parity claim.

The same five-round benchmark with `--decode-mode greedy` feeds each argmax
back into the model. MLX keeps the next input on the GPU. Both engines generated
all 25 identical token IDs in every round (the first from prefill, plus 24
decode steps). These are seeded prompts and fixed-length runs, not a general
claim of output or logit parity.

| Prompt tokens | Batch | Native decode (tokens/s) | Pinned MLX decode (tokens/s) | Native speedup |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 64 | 38.0 | 28.9 | 32% |
| 1,024 | 128 | 33.2 | 28.6 | 16% |

On identical first-layer inputs, the sampled expert preactivations matched
MLX exactly, as did down projection with the same gate-up inputs and routing
weights. The fused gate activation differed in 42 of 36,864 BF16 values;
using precise `tanh` matched MLX on those isolated inputs, but the full model
still failed the logits gate. On the four-token fixture, replaying MLX's
router on the native inputs matched the ordered expert IDs at all 48 layer
visits for both feed sizes. The first batched attention layer already differed
before routing. Matching MLX's single-row projection reduction order reduced
the feed-1 count of out-of-tolerance logits from 51,175 to 100, but increased
hidden-state differences and changed the generated sequence. Enabling tiled
attention for short batches recovered the feed-4 greedy sequence but increased
logit error. These experimental changes are not in the throughput path.

The optional path splits expert tiles across workgroups, selects a smaller tile
for partial tails, and shares SIMD route lists. It also uses vector packed-weight
decode, BF16 matrix tiles that read weights directly into SIMD fragments, BF16
vector tiles, and tiled relative attention.
It uses the original packed weights and leaves the reference defaults unchanged.

```sh
python3 tools/nano_inkling_bench.py zig-out/bin/nano "$CHECKPOINT" \
  --mlx-python "$MLX_PYTHON" --lock "$NANO_LOCK" --prompt 1024 --batch 128 --decode 24 --rounds 5 \
  --knob expert_simd=true --knob expert_wide_dot=true --knob expert_gate_pair=true \
  --knob expert_prefill=true --knob expert_wide_k=true --knob expert_bf16_tiles=true \
  --knob expert_mlx_scale=true --knob bf16_linear_tile=true --knob bf16_prefill_tile=8 \
  --knob bf16_prefill_matrix=true --knob bf16_decode_vec=true --knob fuse_bf16_cast=true --knob concurrent_scratch=true \
  --knob relative_split=true --knob relative_split_4=true --knob relative_tile_prefill=true
```

### Long context and large batches

Nine more knobs, added to those above, for 4K to 32K prompts:

- `relative_stripes=true` mirrors every stored K and V row as its upper 16 bits
  (the rows are bfloat16 values, so nothing is lost) and reads relative
  attention from the mirrors (`src/mega/inkling_long.metal`). Single rows run in
  stripes of 128 to 512 keys, one threadgroup per KV head and stripe, the three
  query heads of a KV head sharing each load. Batched rows under 512 run
  `mk_relative_attention_prefill`'s tiles in two or four stripes of keys; from
  512 rows they run the staged tiles of `src/mega/inkling_tiles.metal`, adapted
  from mlx-lm's kernel. It needs head size 128 and three query heads per KV
  head; anything else keeps the existing kernels. The mirrors add 50% to K and
  V memory.
- `scratch_reuse=true` packs scratch states whose lifetimes do not meet into
  the same arena words (`exec.packScratch`). Without it an Inkling batch above
  512 rows fails with `ArenaTooLarge`. No arithmetic changes.
- `expert_tile_rows=4096` lists and multiplies the expert routes of that many
  token rows together, which fills the 32-row expert tiles. Per-row arithmetic
  is unchanged.
- `bf16_matrix_small=true` sends the small relative, router and controller
  projections through the BF16 matrix tiles. The sums are associated
  differently, so the bits differ.
- `tail_trim=512` runs every op on the rows something still reads
  (`exec.rowNeeds`): the last layer's attention output and feed-forward, of
  which the caches keep three rows and the head the rows with logits, run on a
  chunk's last 512 rows. Bit-identical at 512 with these knobs; a smaller tail
  selects the smaller-batch kernels and is not.
- `relative_bias16=true` writes and reads a layer's distance bias as 16-bit
  words, and `relative_bias_d8=true` projects it eight distances a thread.
- `conv_ring=true` steps the short convolutions' ring slot from tap to tap.
- `expert_lists_split=true` builds each expert's route list from 32 segments
  at once.

The last five change no bits (checked together on real logits and by their own
tests).

On twelve distinct real prompts at 4K to 32K, each from an empty cache on the M3
Ultra, native decodes at 36.4 to 39.6 tokens a second against 27.6 to 29.5 for
the pinned mlx-lm reference and 22.3 to 25.6 for exo's MLX adapter. Native
reaches the first token 29 to 31% sooner than the adapter, 7.6 to 9.6% sooner
than mlx-lm at its default 2,048-token prefill chunk and 2.7 to 4.6% sooner than
mlx-lm set to 4,096-token chunks, its best size; that last lead narrows with
context and nothing past 32K was measured. Method, per-task rows and limits are in
[benchmarks/inkling-long-context.md](../benchmarks/inkling-long-context.md);
`tools/nano_inkling_tasks.py` is the runner.

**Head tap.** `nano eval --heads-out PATH [--heads-from POS]` records, from
position `POS` on, one forward a row with `Engine.tap` set (`exec.Tap`): per
attention visit the L2 norm of each head's output over its 128 values (before the
output gate), and per router the 8 chosen experts and their weights
(`PATH.routes`). The tap finishes the command buffer after each attention and
router and disables `tail_trim` and concurrent launches for the forward; it
changes no arithmetic (tapped and untapped all-vocabulary logits of a real
5,500-token sequence were compared with `cmp`, same chunking: identical, and
the fixture test checks the same). `--attention-out PATH` (with `--heads-out`) also records where the attention looks:
per forward, visit and row the weight every key position gets, averaged over the
24 heads (`PATH`, `[forward][visit][row][context]` floats) and the share the sink
takes (`PATH.sink`), recomputed on the host in f64 from the engine's own queries,
distance bias, sink and cached keys. `tap_attention_worst` in the summary is the
largest difference between the host's weighted sum of values and the engine's
output. `--heads-from` alone gives the same
chunking with the tap off. Every head's norm is at most 11.31, the norm of one
unit-RMS value vector. `video/agent/make_heads.py` turns it into the data of the
video's heads shot.

`relative_stripes` and `bf16_matrix_small` are not bit-identical to the paths
they replace. On a 420-token transcript the striped kernels' all-vocabulary
logits differ from `relative_split` and `relative_tile_prefill` by up to 3.5
(RMS 0.4) with the same top token at every checked position, which is also how
far those paths are from each other and from the reference kernel
(`tools/nano_inkling_attention_check.py`). `bf16_matrix_small` moved logits on a
4,096-token prompt by up to 13.6 (RMS 2.5) with the same top token at the five
checked positions; changing only the feed size moves them as far. A real greedy
reply can change wording after a few dozen tokens. `nano attnbench [repeats]
[keys...] [rows=N]` times one layer's attention, each variant against the
reference kernel, on synthetic caches.

### Decode and prefill megakernel climb

Opt-in kernels in `src/mega/inkling_fast.metal`, planner fusions in `src/mega/plan.zig` / `src/mega/exec.zig`, and formal integer/bit-decode helpers in `proofs/Inkling.lean` (`src/mega/inkling_plan.zig` and `src/mega/inkling_plan.metal`) accelerate both decode and batched prefill — incorporating six optimization designs adapted from [`qwegnai/qwegn`](https://github.com/qwegnai/qwegn) ([`@Andrei-cloud`](https://github.com/Andrei-cloud) / QwegnAI, Apache-2.0; see [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md)) — bundled as [`src/mega/presets/inkling.json`](../src/mega/presets/inkling.json) with QD exploration in [`benchmarks/inkling-qd/elites.md`](../benchmarks/inkling-qd/elites.md) while keeping all reference `Knobs` defaults unchanged (`false` / `0`):

- **Speculative decode gating & concurrency (`d2_gate`, `decode_argmax=1`, `concurrent_scratch`):** overlaps host token dispatch behind `mk_d2_gate_packed` + `mk_d2_embed_gated` (verified safe for wrapping conv rings via `d2_gate_ring_disjoint` and `d2_token_pack_roundtrip` with `d2GenShift = 20`) and issues single-launch independent ops (`LaunchAccess` in `src/mega/plan.zig`, 6 reads / 6 writes, `op_span <= 36`) without inter-dispatch barriers.
- **Dense BF16 & controller decode (`fuse_bf16_projections`, `bf16_decode_wide`, `bf16_decode_splitk`, `fuse_controller_merge`, `fuse_head_softcap`):** `mk_multi_bf16_4x1_vec8` / `vec` pack up to 6 projections with Lean `inkling_multi_proj_*`, `mk_bf16_linear_splitk` parallelizes narrow-output layers (`<= 64`) over `K`, `mk_bf16_controller_merge` fuses forget/gain projections with message merge, and `mk_bf16_linear_4x1_softcap_vec8` / `mk_bf16_linear_4x1_softcap` fold the 201K-row LM head softcap.
- **Depth, norm & state decode (`depth_attention_fast`, `fuse_depth_norm`, `rmsnorm_fast`, `fuse_add_norm`, `store_pack_bf16`, `fuse_inkling_conv`, `relative_bias_decode`):** register-resident `mk_depth_attention_reg`, `mk_depth_norm_2304`, and `mk_controller_depth_norms_2304` (`576` threads = `18` SIMDs × `32` lanes across `hidden = 2304`), `mk_rmsnorm_vec`, `mk_add_norm_vec`, fused KV store+BF16 mirror pack (`mk_store_pack_bf16`), ring-stepped conv store (`mk_store_inkling_short_conv_ring`), and `mk_grouped_project_bf16d8_row1`.
- **Sub-SIMD MoE decode (`expert_nvfp4_fast`):** `16`-lane sub-SIMD NVFP4 gate+up (`mk_expert_gate_up_nv16`, using branchless `inkling_nvfp4_decode4`), `8`-lane sub-SIMD down (`mk_expert_down_nv8`), and vectorized MXFP8 (`mk_expert_gate_up_mx_vec`, `mk_expert_down_mx_vec`).
- **Striped decode & prefill relative attention (`relative_long_fast`, `fuse_relative_gate`, `relative_prefill_fast`):** single-pass `fast::exp2` online softmax `mk_relative_long_keys_fast` (64-key stripes up to 2,048 keys, 8 SIMDs, 3 query heads/KV head) with gated merge (`mk_relative_long_merge_gated`), and batched half-precision `mk_relative_prefill_fast` with reversed query tile scheduling, contiguous `half4` staging, and Lean `inkling_far_band_end` branchless far-band loops (`Window == 0`).
- **Batched MoE prefill (`expert_block_m64n64`):** `mk_pack_rows_bf16` packs layer activations into `18.8 MB` SLC-resident BF16 (`tile[1]`) before `M=64, N=64, B=32` `simdgroup_bfloat8x8` tiles (`mk_expert_block_{up,down}_{nv,mx}64_m64`, `parts=8` for `rows >= 2048`), keeping bit-for-bit equality with `mk_expert_block`.
- **Constant LUT dequantization & sparse/BF16 MoE (`expert_fp_lut`, `expert_compact_tiles`, `expert_bf16_io`):** constant-cache FP8 E4M3FN and FP4 pair LUTs (`e4m3_bit_decode_*`, `fp4_pair_lut_exact`), single-TG compact MoE tile building and `M=16/32/64` sparse expert tiles (`moe_tile_pack_roundtrip`, `moe_tile_count_bound` via `inkling_moe_tile_block` / `inkling_moe_pack_tile_r` / `inkling_moe_unpack_*` / `inkling_moe_max_tiles`), and packed BF16 intermediates through `expert_gate_up -> expert_down -> combine`.
- **Fused QKVR prep, inline relative bias, and controller merge+norm (`fuse_qkvr_prep`, `relative_inline_bias`, `fuse_merge_norm`):** fuses sliding sconv / global QKV + relative prep chains (`rows >= 1`, verified ring-safe by `sconv_batch_ring_disjoint`), folds single-row relative bias projection directly into striped key/value attention (`simd_sum` + `stripe_has_rel`, `inline_rel_skip_far`), and fuses controller message merge + following RMSNorm/BF16 cast on batched forwards (`mk_inkling_merge_norm_vec` + shared `encodeControllerMerge` + `LaunchAccess` overlap). Pruned candidates (`relative_wave_splits`, `bf16_prefill_m64n64`) showed no win and were removed.

Matched 3-repeat `nano bench` measurements on an **Apple M3 Ultra (60 GPU cores, 256 GB)** (`--decode-tokens 64 --repeats 3 --decode-detail 1`, `0` gate redos) comparing the prior long-context baseline (`base`), pre-Qwegn `megakernel-v1`, and [`src/mega/presets/inkling.json`](../src/mega/presets/inkling.json):

| Prompt (context) | Long-Context Base (Pre / Dec) | Pre-Qwegn `megakernel-v1` (Pre / Dec) | `inkling.json` (Pre / Dec) | Speedup vs Base (Pre / Dec) | Decode GPU us & Dispatches (Pre-Qwegn -> `inkling.json`) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 (`4,200`) | `1,263.44` / `39.82` tok/s | `1,403.25` / `54.60` tok/s | **`1,570.07` / `64.49` tok/s** | **+24.3% / +62.0% (`1.62×`)** | `18,070 -> 15,292` us (`2,434/1,643 -> 1,874/1,259` disp) |
| 16,384 (`16,512`) | `1,197.98` / `38.37` tok/s | `1,330.69` / `51.83` tok/s | **`1,477.74` / `61.24` tok/s** | **+23.4% / +59.6% (`1.60×`)** | `18,922 -> 16,006` us (`2,430/1,643 -> 1,870/1,259` disp) |
| 32,768 (`32,900`) | `1,069.70` / `36.72` tok/s | `1,249.00` / `48.74` tok/s | **`1,376.23` / `58.06` tok/s** | **+28.7% / +58.1% (`1.58×`)** | `20,157 -> 17,033` us (`2,429/1,643 -> 1,869/1,259` disp) |

Relative to `ml-explore/mlx-lm#2086` ([`ml-explore/mlx-lm#2086`](https://github.com/ml-explore/mlx-lm/pull/2086), authored by Jun Kim [`@jundot`](https://github.com/jundot) with contributions from Pedro Cuenca and Lucas Gelfond; whose PR benchmarks ran on an **80-core M3 Ultra / 512 GB**, reporting `1,516.3` prefill / `32.07` decode tok/s at 4K and `1,472.3` / `32.50` tok/s at 16K), `nano` with `inkling.json` on this **60-core M3 Ultra / 256 GB** achieves **2.01×** higher decode throughput at 4K (`64.49` vs `32.07` tok/s) and **1.88×** at 16K (`61.24` vs `32.50` tok/s), while prefill exceeds even MLX's raw 80-core throughput (**`1,570.07` vs `1,516.3`** at 4K, **`1,477.74` vs `1,472.3`** at 16K; **+38.1%** at 4K and **+33.8%** at 16K against `1,137.2` / `1,104.2` 60-core-scaled).

**Accuracy & parity notes:** The 6 Qwegn optimizations (`inkling.json`) are bit-for-bit identical (`max_abs = 0.0`, `rms = 0.0`) to pre-Qwegn `megakernel-v1` across batched and short-prompt `nano eval` checks (`cake_toks` `feed=1` and `feed=8` with `8/8` top-1 and `64/64` greedy match; `real_512` `feed=512` with `560/560` top-1 and `32/32` greedy; `long_real` `feed=512` with `568/568` top-1 and `32/32` greedy), while reducing dispatches (`13,143 -> 10,071`, `2,436 -> 1,924`, `4,872 -> 3,800`). On 560 real tokens at `feed=1` (`d2_gate=false` to avoid host copy stalls over 448 MB logit dumps), `nan_count = 0`, `top1 = 547/560` (`first_diff = 40`, `greedy_prefix = 5/32`, `rms = 0.399`, `max_abs = 11.71`, `disp = 919,520 -> 704,480`). Against the stock baseline, switching decode depth attention from 8 SIMDs (`mk_depth_attention`) to 18 SIMDs (`mk_depth_attention_reg` / `mk_depth_norm_2304`) flips a `1`-ULP BF16 rounding tie at trace 3, while `cake_toks` matches `64/64` greedy tokens (`max_abs = 1.55`) and `tools/nano_inkling_attention_check.py` passes with `24/24` top-1 agreement across all six arm pairs.

### Opt-in Inkling Full-Slice Multi-Head Q4 LSA & LoopCD

Both extensions are opt-in and leave all default `Knobs` and `frontend.Options` unchanged:

- **Full-Slice Multi-Head Q4 LSA (`lsa=true`, `src/mega/inkling_lsa.metal`):** Adapts `qwegnai/qwegn`'s full-slice Multi-Head Q4 Latent Sparse Attention for Inkling global attention layers (`window == 0`). Completed 4-token key blocks (`mk_lsa_pool_fine_*`) and 16-token coarse blocks (`mk_lsa_pool_coarse`) are quantized per KV head into `(scale, min)` + uint4 nibbles. Queries within the dense bypass (`totalBlocks <= 1 + lsa_budget/4 + lsa_window/4`, default `1 + 64 + 256 = 321` blocks / ~1,284 tokens) run unchanged dense kernels; longer sequences run 1-stage or 2-stage multi-head Q4 scoring + learned-sink LSE + softmax-mass radix top-K block selection (`mk_lsa_mh_*`, with dedicated decode path `mk_lsa_mh_score_dec`, `mk_lsa_mh_agg_hist_dec`, and `mk_lsa_mh_finalize_dec` for `<= 1024` items), retaining block `0`, top `lsa_budget` middle tokens (`lsa_budget=256`), trailing `lsa_window` tokens (`lsa_window=1024`), and incomplete tail tokens. Pairs with FP32 sparse reference attention (`mk_relative_lsa_ref`), fast striped BF16 sparse decode (`mk_relative_lsa_decode_keys_{fast,inline_fast}`), and tiled `BK=16` `simdgroup_half8x8` sparse prefill (`mk_relative_lsa_prefill`).
  - `lsa` (bool, default `false`): enable Multi-Head Q4 LSA on Inkling global layers.
  - `lsa_budget` (u32, default `256`, multiple of 4 in `4..16384`): middle-context tokens retained.
  - `lsa_window` (u32, default `1024`, multiple of 4 in `0..65536`): trailing dense window tokens retained.
  - `lsa_coarse_threshold` (u32, default `8192`, `0` or multiple of 16): middle-token threshold above which 2-stage coarse-to-fine selection activates (`0` forces 1-stage).
- **LoopCD & `--loop-passes` (`src/mega/inkling2_loop.zig`, `src/mega/inkling_fast.metal`, `src/mega/inkling_ops.metal`):** Implements training-free Loop Contrastive Decoding (`arXiv:2610.02185` / `tchayintr/apple-loopcd-off-the-shelf`) on Inkling 2 Mini's core loop (`--loop-passes 1..3`, default `3`):
  - `--loopcd off|hidden|logits|logits-adaptive` (default `off`)
  - `--loopcd-omega W` (default `1.0`, `>= 0`): fixed weight or max adaptive contrast weight (`omega == 0` is bit-identical to `--loopcd off`).
  - `--loopcd-weak-pass N` (default `1`, 1-based pass `< loop-passes`): earlier loop pass captured as the weak contrastive baseline.
  - `hidden` contrasts the post-core residual stream (`round = bf16`) before entering coda layer 18; `logits` contrasts unembedded vocab logits (`head_start` only) against the weak pass's head projection (fusing strong/weak unembed weight reads via `head_softcap_loopcd`: `mk_bf16_linear_4x2_softcap_loopcd[_vec8]`, with fallback `mk_loopcd_contrast_fixed`); `logits-adaptive` gates the per-row contrast weight by `omega * (1 - (p1 - p2))` from the strong top-2 softmax probabilities (`mk_bf16_linear_4x2_softcap_dual[_vec8]` + 64-TG 2-pass `mk_loopcd_adaptive_part` / `mk_loopcd_adaptive_apply`, or single-TG fallback `mk_loopcd_contrast_adaptive`).
