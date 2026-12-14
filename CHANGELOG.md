# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.4.3] - 2026-12-14

The first release on PyPI; the code is the same as in 0.4.2.

### Changed
- README: for CUDA torch in a uv project, a ready `pyproject.toml` snippet (the PyTorch index
  as an explicit index for torch only, on Windows) and the reason why `torch` must be passed to
  `uv add` too; the same for the cu126 builds (GPUs of compute capability 6.x), with pip and uv.

## [0.4.2] - 2026-12-14

Not uploaded to PyPI; 0.4.3 is the same with a better README.

### Added
- Packaging for PyPI: `pip install rustypipe` / `uv add rustypipe`, with project links,
  keywords and classifiers; a source distribution for systems without a ready-made wheel.
- `tests/reference/release_check.py`: checks an installed rustypipe on a new system against the
  original UDPipe 2's and Grew's outputs (downloads the test sets; standard library only).

### Changed
- README: installation from PyPI first (pip or uv; CUDA torch on Windows), then from source;
  links are absolute, so that they also work on PyPI.

## [0.4.1] - 2026-12-14

First public release: UDPipe 2 inference with the UD 2.17 models, with a Rust core and PyTorch,
on CPU and NVIDIA GPUs, and UD -> SUD conversion.

### Added
- `annotate()` for a text, a file, a folder or a list of files, from raw text or CoNLL-U, with the
  options of the UDPipe 2 REST service (`tokenizer=`, `tagger=`, `parser=`); `Pipeline` to reuse a
  loaded model; command line `python -m rustypipe annotate|sud|models|download`.
- The UDPipe 2 server's processing: tokenizer and CoNLL-U reading and writing (Rust), the tagger,
  lemmatizer and parser networks and the BERT/RoBERTa encoders (PyTorch), Chu-Liu-Edmonds tree
  decoding (Rust), batches of 32 sentences.
- Model names and aliases resolved as by the UDPipe 2 service; the models are downloaded from
  LINDAT and their encoders from HuggingFace, and converted once into a local cache.
- Parallel worker processes on CPU; on an NVIDIA GPU (`device="cuda"`, `--device cuda`) one shared
  model, 16-20x faster than a 16-thread CPU. Extras `gpu` (CUDA torch on Windows) and `cucc-61`
  (GPUs of compute capability 6.x).
- UD -> SUD conversion (`to_sud`, `annotate(..., sud=True)`, the `sud` command): rustypipe's own
  implementation of Grew's rewriting, running the official conversion rules, which are
  downloaded at first use from a pinned commit.
- Docker image, a pure-Python wheel running it from Windows, and a Windows wheel.
- The wheels and the Docker image include the licences of the bundled Rust libraries.

### Verified
- Output identical to the original UDPipe 2 (TensorFlow) on CPU for the Czech CAC, FicTree and
  CLTT test sets, from CoNLL-U and from raw text.
- GPU against CPU on the Czech CAC, FicTree and PDT-C test sets: 8 values differ in 333,375
  words, all near-ties in the CPU scores (see `docs/verification.md`).
- UD -> SUD byte-identical to Grew 1.21.0 on the 15 UD 2.17 test sets of Czech, German, Spanish,
  Estonian, Norwegian and Greek (52,820 sentences).

[Unreleased]: https://github.com/nogolovam/rustypipe/compare/v0.4.3...HEAD
[0.4.3]: https://github.com/nogolovam/rustypipe/compare/v0.4.2...v0.4.3
[0.4.2]: https://github.com/nogolovam/rustypipe/compare/v0.4.1...v0.4.2
[0.4.1]: https://github.com/nogolovam/rustypipe/releases/tag/v0.4.1
