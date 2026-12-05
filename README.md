# nanoattention

nanoattention runs language, vision, and speech models locally on Apple Silicon through one Mac executable, `nano`. [Download the macOS CLI](https://github.com/justrach/nanoattention/releases/latest/download/nano-aarch64-macos.tar.gz), extract it into its own directory, and run `./nano --help`. The prebuilt CLI requires macOS 15 or later.

| Command | What you can run |
| --- | --- |
| `./nano run`, `./nano chat` | Chat with Qwen4-35B-A3B (`--draft` with DFlash2), Liquid AI LFM3, or Thinking Machines Inkling 2 Mini. Inkling also accepts image prompts. LFM2.5 and supported Qwen checkpoints have token-level inference. |
| `./nano flint` | Generate tokens with Recursive Flint (1.0 and 1.1) or reuse its KV cache in a persistent session. |
| `./nano transcribe` | Transcribe an English WAV file into punctuated text with NVIDIA Parakeet Unified English 0.6B. |

## Transcribe a WAV file

Download the [Parakeet Q8_0 GGUF](https://huggingface.co/handy-computer/parakeet-unified-en-0.6b-gguf) into the directory containing `nano`. Convert the weights once, then transcribe a clip.

```sh
./nano convert parakeet-unified-en-0.6b-Q8_0.gguf checkpoint/
./nano transcribe clip.wav
```

To keep the checkpoint elsewhere, pass its path before the WAV or set `NANO_PARAKEET_MODEL`. Parakeet processes one clip at a time, up to about two minutes. [Parakeet guide and benchmarks](docs/PARAKEET.md)

## Generate text

Download the [LFM3 4-bit checkpoint](https://huggingface.co/LiquidAI/LFM3-1.7B-MLX-4bit) and point `nano` at the directory containing its weights and tokenizer.

```sh
./nano run /path/to/LFM3-1.7B-MLX-4bit "Why is the sky blue?"
```

Use `./nano chat` with the same directory for an interactive session. For Qwen4-35B-A3B with DFlash2 speculative decoding:

```sh
./nano run /path/to/Qwen4-35B-A3B-MLX-4bit --draft /path/to/Qwen4-35B-A3B-Dflash2 "Write an LRU cache in Python"
```

For image prompts, use the [Inkling 2 Mini checkpoint](https://huggingface.co/thinkingmachines/Inkling-2-Mini) and pass `--image photo.jpg` to `./nano run`. For Recursive Flint, provide a JSON array of input token IDs with either [Flint 1.1](https://huggingface.co/RecursiveSI/flint-v1.1-int4) (`group_size=32` INT4) or the [tested Flint 1.0 INT4 checkpoint](https://codegraff.com/flint) (`group_size=64` INT4).

```sh
./nano flint generate /path/to/flint-v1.1-int4 --tokens-file prompt.json --max-tokens 32
```

For a text prompt, the repository includes `tools/chat.py --nano /path/to/nano CHECKPOINT "prompt"`. This adapter uses the checkpoint's chat template and requires Python's `transformers` and `tokenizers` packages.

## Documentation

- To build the Mac CLI from source, run `zig build nano -Doptimize=ReleaseFast` with Zig 0.17.0, the macOS SDK, Lean/Lake 4.35.0 and Python 3.9+. The executable is `zig-out/bin/nano`.
- [LFM3 command-line guide](docs/CLI.md) and [CodeGraff local provider setup](docs/CODEGRAFF.md)
- [Engine design](docs/MEGAKERNEL.md) and [C API for embedding the engine](include/nano.h)
- [Inkling evaluation results](benchmarks/inkling-eval-v034.md), [Liquid AI benchmarks](benchmarks/liquid-attention.md), and [Flint benchmarks](benchmarks/README.md)
- [Lean proofs](proofs/README.md) for scheduling, indexing, and kernel launch geometry

To link the engines into a Zig app, the package exports three modules: `parakeet` ([guide](docs/PARAKEET.md)), `nano` ([guide](docs/API.md)) and `voice`, which tells speakers apart ([guide](docs/VOICE.md)).

Original code is [MIT licensed](LICENSE). Adapted components and model weights retain their upstream licenses. See the [third-party notices](THIRD_PARTY_NOTICES.md) and [source provenance](PROVENANCE.md).
