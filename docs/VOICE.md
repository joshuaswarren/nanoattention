# Whose voice a clip is

The `voice` module (`src/voice`) runs a speaker-embedding network on the host: a clip of speech in, 192 numbers of length one out. Two clips of one voice point the same way; two voices do not. It is what an app needs to tell the people in a recording apart.

```zig
// build.zig
const voice = b.dependency("nanoattention", .{ .target = target, .optimize = .ReleaseFast }).module("voice");
```

```zig
const voice = @import("voice");

try voice.convert(gpa, io, "campplus.onnx", "checkpoint/"); // once
const e = try voice.Embedder.load(gpa, io, "checkpoint/");
defer e.deinit();
const a = try e.embed(gpa, clip_a); // 16 kHz, one channel, half a second or more
const b = try e.embed(gpa, clip_b);
const alike = voice.cosine(&a, &b); // near 1: the same voice
```

Or from the command line: `zig build voice -Doptimize=ReleaseFast`, then `zig-out/bin/voice convert MODEL.onnx CHECKPOINT` and `zig-out/bin/voice compare CHECKPOINT A.wav B.wav ...`.

## The model

CAM++ from 3D-Speaker (`speech_campplus_sv_zh_en_16k-common_advanced`, Alibaba DAMO Academy, Apache-2.0): 6.9 million weights, trained on Chinese and English. The file read is the ONNX export published with sherpa-onnx (k2-fsa, Apache-2.0), 28 MB:
`https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx` (SHA-256 `53cab20ba8f2eb2f6e2d89ecc18e88ef3222169b61b4419cbc13666744a4574b`). Weights are not in this repository.

## How it is run

- **Conversion** (`onnx.zig`): the ONNX file is protobuf; its wire format is read directly, and the model is re-contained as `config.json` (the graph: every node, its inputs and attributes, whole-number constants in place) and `model.safetensors` (the float tensors, by the names the graph uses).
- **Features** (`fbank.zig`): Kaldi's log mel filter bank energies: 25 ms frames every 10 ms, mean removed and pre-emphasised per frame, Povey window, 512-point power spectrum, 80 triangular filters from 20 Hz to 8 kHz, each filter's mean over the clip taken out.
- **The network** (`graph.zig`): the graph's 26 kinds of operation, run in order on the host. Convolutions are a matrix product over gathered columns (Accelerate's `sgemm`); the rest are loops, including the shape arithmetic the exporter left in the graph. A value is freed after the last node that reads it.
- **A clip** (`voice.zig`): up to three seconds are run as they are; of a longer clip, three seconds at the start, the middle and the end, and the three embeddings averaged.

## Checked

- Against a reference run of the same graph in numpy, on random features and on real speech (200, 300 and 347 frames): the largest difference in any of the 192 outputs is 3e-6. `zig build test-voice` repeats this with `VOICE_TEST_ONNX` (the published file) and `VOICE_TEST_REF` (a folder of `x*.f32` features and `e*.f32` reference embeddings).
- On fifteen clips of five synthetic voices (macOS `say`, three sentences each): same-voice pairs score 0.77 or more (mean 0.89), different-voice pairs 0.62 at most (mean 0.31). Real voices in a room will sit closer together than synthetic ones.
- M4 Pro, `ReleaseFast`: about 95 ms for a clip of three windows (30 ms a window).

## Limits

One voice per clip is assumed: two people talking at once give an embedding of neither. No voice-activity detection is done here; give it speech. Nothing is clustered or remembered: that is the caller's.
