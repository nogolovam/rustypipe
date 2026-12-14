#!/usr/bin/env bash
# Run a command inside WSL with the project's development environment.
#
# The sources stay in the Windows checkout (this directory, under /mnt/c); build
# artifacts and the Python environment live in the WSL home directory, because
# the Windows-side .venv must not be touched and /mnt/c is slow for builds.
#
# From Windows:  wsl -d Ubuntu -- bash scripts/wsl.sh cargo test
set -euo pipefail

cd "$(dirname "$0")/.."
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"
export UV_NO_CACHE=1
export CARGO_TARGET_DIR="$HOME/build/rustypipe/target"
export UV_PROJECT_ENVIRONMENT="$HOME/build/rustypipe/venv"
export UV_LINK_MODE=copy
exec "$@"
