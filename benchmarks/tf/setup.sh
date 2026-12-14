#!/usr/bin/env bash
# Create the WSL venv for the original UDPipe 2 (TensorFlow, CPU): ~/build/udpipe2-tf/venv.
# Run from the repo root: wsl -d Ubuntu -- bash benchmarks/tf/setup.sh
set -euo pipefail
cd "$(dirname "$0")"
export PATH="$HOME/.local/bin:$PATH" UV_NO_CACHE=1 UV_LINK_MODE=copy
mkdir -p "$HOME/build/udpipe2-tf"
uv venv --python 3.11 "$HOME/build/udpipe2-tf/venv"
VIRTUAL_ENV="$HOME/build/udpipe2-tf/venv" uv pip install -r requirements.txt
