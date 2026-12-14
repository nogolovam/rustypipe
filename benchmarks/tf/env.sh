#!/usr/bin/env bash
# Run a command in the original UDPipe 2 (TF) environment, from the repo root:
#   wsl -d Ubuntu -- bash benchmarks/tf/env.sh python benchmarks/tf/run_udpipe2_tf.py ...
set -euo pipefail
cd "$(dirname "$0")/../.."
export PATH="$HOME/build/udpipe2-tf/venv/bin:$HOME/.local/bin:$PATH"
export HF_HOME="$HOME/build/udpipe2-tf/hf"
export TF_CPP_MIN_LOG_LEVEL="${TF_CPP_MIN_LOG_LEVEL:-1}"
export UDPIPE2_SOURCE="${UDPIPE2_SOURCE:-$(cd .. && pwd)/udpipe}"
exec "$@"
