# Roadmap

## Open checks

- Linux on CPU with PyPI's torch (the CUDA build, default since 0.2.0): output byte-identical to
  0.1.0 with the CPU-only torch.
- The six mBERT models (German GSD and HDT, Greek, Spanish, Estonian, Norwegian) against local
  UDPipe 2 on CPU; so far they are verified against LINDAT only (see verification.md).
- The cross-built Windows wheel (`scripts/build_windows_wheel.sh`, MinGW target) run on Windows.
  The native MSVC build is verified: tokenizer identical to `ufal.udpipe` on Windows.

## UD -> SUD

- Compare the rules that never fire on the test sets with Grew, e.g. on randomly generated or
  mutated sentences (see sud.md).
- SUD -> UD with the same engine (`grs/SUD_to_UD.grs`).

## Speed

- UDPipe 1 CoNLL-U reader: 1.4x slower than `ufal.udpipe` (per-line and per-field allocations);
  optimise, or use `ufal.udpipe` for it.
- Overlap the CPU work (Rust batching) with torch inference on CPU.
- Transformer on long sentences: 35 % slower than TensorFlow on CLTT (72-258 words).
- GPU: the character-level GRU is a Python loop over characters (18 % of GPU time on PDT-C).

## Integrated GPU (Radeon 780M)

For machines without an NVIDIA GPU (CUDA is supported since 0.2.0).
- Expected: transformer (75 % of the CPU time) maybe 4-8x faster (780M ~4 TFLOPS fp32 / ~8 fp16
  vs CPU ~1 TFLOPS fp32). Not measured.
- Routes: (a) ONNX Runtime + DirectML on Windows (transformer exported to ONNX; Microsoft-signed,
  so Smart App Control allows it); (b) torch-directml in WSL: last release 0.2.5 (2024-09) pins
  torch 2.4.1, unmaintained; (c) ROCm on native Linux: the 780M (gfx1103) is unsupported and
  needs `HSA_OVERRIDE_GFX_VERSION`; no ROCm for integrated GPUs in WSL. Docker on Windows cannot
  reach an AMD GPU.
- As on NVIDIA, output will differ from CPU in near-ties: measure the count and score gaps.

## Recursive folder annotation

`annotate(folder, output=out_folder)` (and `annotate <folder> -o <out>`) reads only the files
directly in the folder. Wanted: also subfolders, mirrored in the output
(`texts/2024/a.txt` -> `annotated/2024/a.conllu`). To settle:
- Opt-in (`recursive=True`, `--recursive`) or the default.
- An output folder inside the input tree must not be read as input.
- Hidden folders and symlinks/junctions: probably skipped and not followed.
- Keep the guarantees: sorted order (by relative path), never overwrite an input, files of all
  subfolders batched together for the workers.
