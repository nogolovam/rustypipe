# rustypipe

A reimplementation of [UDPipe 2](https://github.com/ufal/udpipe/tree/udpipe-2) inference
with a Python interface, a Rust core for all CPU processing (tokenization, CoNLL-U I/O,
tree decoding, lemma rules) and PyTorch with GPU support for the neural networks.

On CPU, its annotations are identical to the original UDPipe 2 with the official UD 2.17
models; on an NVIDIA GPU it is 16-20x faster than on a 16-thread CPU and differs only in
near-ties (see [docs/verification.md](https://github.com/nogolovam/rustypipe/blob/main/docs/verification.md)).

## Install

From [PyPI](https://pypi.org/project/rustypipe/), for Python 3.11 or newer (ready-made wheels for
Linux and Windows on x86-64; elsewhere pip builds rustypipe from source, which needs Rust):

    pip install rustypipe

Or in a [uv](https://docs.astral.sh/uv/) project:

    uv init my-project && cd my-project      # a new project (skip this in an existing one)
    uv add rustypipe                         # adds the dependency and installs it into .venv
    uv sync                                  # later, e.g. on another machine: recreate .venv

On Linux, PyPI's torch runs on both CPU and NVIDIA GPUs. **On Windows it is CPU-only by default**.

**For an NVIDIA GPU on Windows**, first install torch with CUDA from the PyTorch index, then rustypipe:

    pip install torch --index-url https://download.pytorch.org/whl/cu132
    pip install rustypipe

In a uv project, add this to the project's `pyproject.toml`:

    [tool.uv.sources]
    torch = { index = "pytorch-cu132", marker = "sys_platform == 'win32'" }

    [[tool.uv.index]]
    name = "pytorch-cu132"
    url = "https://download.pytorch.org/whl/cu132"
    explicit = true

then run `uv add rustypipe torch`, or `uv add torch` if rustypipe is already in the project. uv
takes torch from the PyTorch index only when torch is a direct dependency of the project.
Without `torch` in `uv add`, Windows gets PyPI's CPU-only torch. `explicit = true` keeps every
other package on PyPI. Linux keeps PyPI's torch, which has CUDA (see uv's
[PyTorch guide](https://docs.astral.sh/uv/guides/integration/pytorch/) for other setups).

**For GPUs of compute capability 6.x** (e.g. GTX 1080 Ti), on any OS, use torch 2.14.1 from
`https://download.pytorch.org/whl/cu126`, the last builds supporting them. With pip:
`pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126`, then rustypipe.

In a uv project: the snippet above with `cu126` in place of `cu132` and without the `marker`
part, then `uv add rustypipe "torch==2.14.1"`.

Annotate on the GPU with `device="cuda"` (`annotate`, `Pipeline.load`; CLI `--device cuda`).
On Windows with Smart App Control, which blocks rustypipe's native extension, rustypipe runs
through Docker instead: see [docs/windows.md](https://github.com/nogolovam/rustypipe/blob/main/docs/windows.md).

### From source

Needs [uv](https://docs.astral.sh/uv/) and a Rust toolchain to build the core. Once, on Linux
(with a C compiler, e.g. Debian/Ubuntu's `build-essential`):

    curl -LsSf https://astral.sh/uv/install.sh | sh
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y

On Windows: Visual Studio Build Tools with the "Desktop development with C++" workload, then uv
(`powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`) and Rust
(`rustup-init.exe` from <https://rustup.rs>, default options).

Then, in a new shell:

    git clone https://github.com/nogolovam/rustypipe.git && cd rustypipe
    uv sync                      # creates .venv
    uv sync --extra gpu          # Windows with an NVIDIA GPU: CUDA torch
    uv sync --extra cucc-61      # NVIDIA GPU of compute capability 6.x (e.g. GTX 1080 Ti), any OS

## Quick start

    from rustypipe import annotate

    conllu = annotate(text="Děti pily mléko.", model="czech")       # string in, CoNLL-U string out
    annotate("in.txt", model="czech-cac", output="out.conllu")        # file to file
    annotate("texts/", model="german", output="annotated/")           # every texts/*.txt -> annotated/*.conllu
    annotate("parsed/", model="cs", input="conllu", output="out/")    # tokenized CoNLL-U input

The same from the command line:

    python -m rustypipe annotate in.txt -m czech -o out.conllu
    python -m rustypipe models czech            # list model names and aliases

Model names are those of the UDPipe 2 service and resolve the same way: full names
(`czech-pdtc-ud-2.17-251125`), their prefixes (`czech-pdtc`, `czech`), treebank names
(`cs_cac`) and ISO codes (`cs`, `ces`). Other options, as in the REST API:
`tokenizer="presegmented"` (also `normalized_spaces`, `ranges`; joined by `;`),
`tagger=False`, `parser=False`. To annotate many inputs with one loaded model:

    from rustypipe import Pipeline, annotate

    with Pipeline.load("czech") as pipeline:
        for name in ["a.txt", "b.txt"]:
            annotate(name, model=pipeline, output=name[:-4] + ".conllu")

## SUD

`to_sud` converts UD CoNLL-U to [SUD](https://surfacesyntacticud.github.io/), with output
identical to `grew transform` with the official conversion rules:

    from rustypipe import to_sud

    to_sud("annotated/", output="sud/")                               # every annotated/*.conllu -> sud/*.conllu
    annotate("in.txt", model="czech", output="out.conllu", sud=True)  # annotate and convert

    python -m rustypipe sud in.conllu -o out.conllu
    python -m rustypipe annotate in.txt -m czech --sud -o out.conllu

The rules ([surfacesyntacticud/conversions](https://github.com/surfacesyntacticud/conversions))
are not part of rustypipe: they are downloaded once, at a pinned commit, into the model cache
(or used from `rules_dir=...`).

## Models

On first use, a model is downloaded and converted once into `~/.cache/rustypipe`
(or `$RUSTYPIPE_HOME`, or `models_dir=...`): the original UDPipe 2 model is extracted
from the UD 2.17 model archive at LINDAT (<http://hdl.handle.net/11234/1-6046>; one 9.5 GB
archive, streamed only up to the requested model, so later languages in the alphabet take
longer) and its encoder (RoBERTa/BERT) comes from HuggingFace at a pinned revision.
`python -m rustypipe download czech german` does this ahead of time. An already
downloaded archive can be used with `RUSTYPIPE_ARCHIVE=/path/udpipe2-ud-2.17-251125.tar.gz`.

By default all CPU threads are used (worker processes of 4 threads each, about 1.5-2 GB
of memory per worker; `workers=` and `threads=` override this). On a GPU there is one copy of
the model, and the workers are threads sharing it.

## Documentation

- [CHANGELOG.md](https://github.com/nogolovam/rustypipe/blob/main/CHANGELOG.md): releases.
- [docs/windows.md](https://github.com/nogolovam/rustypipe/blob/main/docs/windows.md): Docker image and Windows wheel.
- [docs/verification.md](https://github.com/nogolovam/rustypipe/blob/main/docs/verification.md): comparisons with UDPipe 2, LINDAT and CPU vs GPU.
- [docs/sud.md](https://github.com/nogolovam/rustypipe/blob/main/docs/sud.md): the UD -> SUD conversion, its verification against Grew and Grew's behaviour.
- [docs/development.md](https://github.com/nogolovam/rustypipe/blob/main/docs/development.md): building, tests, layout, design decisions, releases.
- [docs/roadmap.md](https://github.com/nogolovam/rustypipe/blob/main/docs/roadmap.md): open checks and planned work.

## Authors

Michaela Nogolová and Lennert De Smet.

## Licence

Copyright 2026 Michaela Nogolová and Lennert De Smet. The code is licensed under the
[Mozilla Public License 2.0](https://github.com/nogolovam/rustypipe/blob/main/LICENSE). Some files are based on UDPipe 1 and UDPipe 2 by ÚFAL,
Charles University (also MPL-2.0); the header of each such file names the original and its
copyright holder. The wheels and the Docker image also contain Rust libraries under the MIT
licence, listed in [THIRD_PARTY_LICENSES.txt](https://github.com/nogolovam/rustypipe/blob/main/THIRD_PARTY_LICENSES.txt).

The models are not part of rustypipe and have their own licences, which every use must respect:

- The UDPipe 2 models are licensed [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/):
  non-commercial use only, with attribution; some carry further conditions from their training
  treebanks (see the model [documentation](https://ufal.mff.cuni.cz/udpipe/2/models#universal_dependencies_217_models)
  and the acknowledgements printed when a model is downloaded).
- The Czech models use the RobeCzech encoder, also CC BY-NC-SA 4.0; the other models use
  multilingual BERT (Apache-2.0).
- The converted models in the model cache are adaptations of these models: share them only
  under the same licence, with attribution.

In practice, then, rustypipe can only be used non-commercially, e.g. for research, teaching
and personal use. rustypipe is an independent project, not affiliated with or endorsed by
ÚFAL; "UDPipe" refers to their software.

## Acknowledgements

rustypipe would not exist without the work of others:

- **UDPipe 2** (Milan Straka, ÚFAL, Charles University): the network, the model format and the
  server's processing, which rustypipe reimplements. Straka, Milan and Straková, Jana (2022),
  *UDPipe 2*, LINDAT/CLARIAH-CZ, <http://hdl.handle.net/11234/1-4816>.
- **UDPipe 1** (Milan Straka and Jana Straková, ÚFAL), including MorphoDiTa and UniLib: the
  tokenizer and the CoNLL-U reading and writing are based on it.
- **The UD 2.17 models**: Straka, Milan (2025), *Universal Dependencies 2.17 models for UDPipe 2
  (2025-11-25)*, LINDAT/CLARIAH-CZ, <http://hdl.handle.net/11234/1-6046>; the list of models
  (`python/rustypipe/data/udpipe2-ud-2.17-251125.MODELS.txt`) comes from this release.
- **Universal Dependencies 2.17**: the treebanks the models were trained on, by their many
  authors (<https://universaldependencies.org>).
- **RobeCzech** (ÚFAL) and **multilingual BERT** (Google): the encoders, downloaded from
  HuggingFace.
- **SUD** (Kim Gerdes, Bruno Guillaume, Sylvain Kahane, Guy Perrier) and **Grew** (Bruno Guillaume):
  rustypipe's UD -> SUD conversion runs the official conversion rules
  ([surfacesyntacticud/conversions](https://github.com/surfacesyntacticud/conversions)) with its own
  implementation of Grew's rewriting; Grew served as the reference in testing. The rules are not
  part of rustypipe: they are downloaded from that repository, at a pinned commit, on first use.

## Citing

If you use rustypipe in research, please cite rustypipe ([CITATION.cff](https://github.com/nogolovam/rustypipe/blob/main/CITATION.cff); GitHub's
"Cite this repository") together with the works whose models and methods produce the annotations:

- Milan Straka. 2018. UDPipe 2.0 Prototype at CoNLL 2018 UD Shared Task. In *Proceedings of the
  CoNLL 2018 Shared Task: Multilingual Parsing from Raw Text to Universal Dependencies*, pp. 197-207.
- Milan Straka, Jana Straková, Jan Hajič. 2019. Evaluating Contextualized Embeddings on 54 Languages
  in POS Tagging, Lemmatization and Dependency Parsing. arXiv:1908.07448.
- Milan Straka and Jana Straková. 2017. Tokenizing, POS Tagging, Lemmatizing and Parsing UD 2.0 with
  UDPipe. In *Proceedings of the CoNLL 2017 Shared Task*, pp. 88-99.
- The model release: Straka, Milan (2025), *Universal Dependencies 2.17 models for UDPipe 2
  (2025-11-25)*, <http://hdl.handle.net/11234/1-6046>.
- For the Czech models: Milan Straka, Jakub Náplava, Jana Straková, David Samuel. 2021. RobeCzech:
  Czech RoBERTa, a Monolingual Contextualized Language Representation Model. In *Text, Speech, and
  Dialogue (TSD 2021)*.
- For SUD output: Kim Gerdes, Bruno Guillaume, Sylvain Kahane, Guy Perrier. 2018. SUD or
  Surface-Syntactic Universal Dependencies: An annotation scheme near-isomorphic to UD. In
  *Proceedings of the Second Workshop on Universal Dependencies (UDW 2018)*, pp. 66-74.
