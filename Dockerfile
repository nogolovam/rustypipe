# rustypipe: UDPipe 2 annotation in a Linux container (CPU only).
#
# Build:  docker build -t rustypipe .
# Run:    docker run --rm -v rustypipe-models:/models -v "$PWD:/data" rustypipe \
#             annotate input.txt -m czech -o output.conllu
#
# Models are NOT in the image: they are downloaded and converted on first use into /models
# (RUSTYPIPE_HOME), which should be a named volume or a bind-mounted folder so that this
# happens only once. The current folder is mounted at /data (the working directory).
# See docs/windows.md for Docker Desktop on Windows.

ARG PYTHON_VERSION=3.12

# ---- Stage 1: build the wheel (Rust extension, abi3) -----------------------------------------
FROM python:${PYTHON_VERSION}-slim AS build

ARG RUST_VERSION=1.100.1
# pipefail: a failed download must fail the build (curl ... | sh).
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
# gcc: the linker for Rust; curl + ca-certificates: rustup.
RUN apt-get update \
 && apt-get install -y --no-install-recommends gcc libc6-dev curl ca-certificates \
 && rm -rf /var/lib/apt/lists/*

ENV RUSTUP_HOME=/opt/rustup CARGO_HOME=/opt/cargo PATH=/opt/cargo/bin:$PATH
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
    | sh -s -- -y --no-modify-path --profile minimal --default-toolchain ${RUST_VERSION}

RUN pip install --no-cache-dir "maturin>=1.9,<2"

WORKDIR /src
# Only what the build needs (see .dockerignore): the Rust crate and the Python package.
COPY Cargo.toml Cargo.lock pyproject.toml README.md LICENSE THIRD_PARTY_LICENSES.txt ./
COPY src ./src
COPY python ./python
# --locked: the exact crate versions of Cargo.lock. Features come from [tool.maturin].
RUN maturin build --release --locked --out /wheels \
 && ls -l /wheels

# ---- Stage 2: runtime --------------------------------------------------------------------------
FROM python:${PYTHON_VERSION}-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    RUSTYPIPE_HOME=/models

# CPU-only torch first (PyPI's Linux torch is the much larger CUDA build), then the package.
# Pinned to the versions the output was verified with (identical to UDPipe 2): another torch
# version may change the numerics. Change only after re-running the reference comparisons.
ARG TORCH_VERSION=2.15.0
ARG TOKENIZERS_VERSION=0.23.3
RUN pip install --index-url https://download.pytorch.org/whl/cpu "torch==${TORCH_VERSION}" \
 && pip install "tokenizers==${TOKENIZERS_VERSION}"
COPY --from=build /wheels /wheels
RUN pip install /wheels/*.whl && rm -rf /wheels \
 && python -c "import rustypipe._core, torch, tokenizers; print('rustypipe OK, torch', torch.__version__, 'tokenizers', tokenizers.__version__)"

# An unprivileged user; /models (model cache) and /data (the user's files) are mount points.
RUN useradd --create-home --uid 1000 rustypipe \
 && mkdir -p /models /data \
 && chown rustypipe:rustypipe /models /data
USER rustypipe
VOLUME ["/models"]
WORKDIR /data

ENTRYPOINT ["python", "-m", "rustypipe"]
CMD ["--help"]
