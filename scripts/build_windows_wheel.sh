#!/usr/bin/env bash
# Cross-compile the Windows wheel (x86_64, abi3 for CPython >= 3.11) inside WSL.
#
# No admin rights, no Windows SDK and no Microsoft licence needed: the target is
# x86_64-pc-windows-gnu, compiled by Rust and linked by zig (via maturin's bundled
# cargo-zigbuild, `maturin zig cc`); PyO3 generates the python3.dll import library
# itself (feature pyo3/generate-import-lib), so no Windows Python is needed either.
#
# From Windows:  wsl -d Ubuntu -- bash scripts/build_windows_wheel.sh
# Result:        dist/rustypipe-<version>-cp311-abi3-win_amd64.whl (+ static checks)
#
# One-time setup (user level, done here if missing):
#   rustup target add x86_64-pc-windows-gnu
#   uv tool install 'maturin[zig]>=1.16,<2'
#
# Why not simply `maturin build --zig`: maturin 1.15-1.16 then writes a .def file exporting
# `PyInit_rustypipe._core` (the full dotted module name) and linking fails; older maturin
# versions do not understand PyO3 0.30's config. So zig is wired in by hand below, exactly as
# cargo-zigbuild does it (linker wrapper + dlltool/ar links to the maturin multi-call binary).
set -euo pipefail

cd "$(dirname "$0")/.."
# Drop the Windows PATH entries WSL appends: maturin would otherwise probe the Windows
# python.exe (which fails under WSL); an abi3 cross build needs no interpreter at all.
PATH="$(printf '%s' "$PATH" | tr ':' '\n' | grep -v '^/mnt/' | paste -sd: -)"
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"
export UV_NO_CACHE=1
# A separate target dir: the Linux dev builds (scripts/wsl.sh) stay untouched.
export CARGO_TARGET_DIR="$HOME/build/rustypipe/target-windows"

TARGET=x86_64-pc-windows-gnu
rustup target list --installed | grep -qx "$TARGET" || rustup target add "$TARGET"
command -v maturin >/dev/null || uv tool install 'maturin[zig]>=1.16,<2'
MATURIN="$(readlink -f "$(command -v maturin)")"
# zig is the `ziglang` package in maturin's tool environment.
TOOL_PYTHON="$(uv tool dir)/maturin/bin/python3"
"$TOOL_PYTHON" -m ziglang version >/dev/null

WRAP="$CARGO_TARGET_DIR/zig-wrappers"
mkdir -p "$WRAP"
cat > "$WRAP/zigcc" <<EOF
#!/bin/sh
export CARGO_ZIGBUILD_ZIG_COMMAND="$TOOL_PYTHON" CARGO_ZIGBUILD_ZIG_COMMAND_ARGS="-m ziglang"
exec "$MATURIN" zig cc -- -g -fno-sanitize=all -target x86_64-windows-gnu "\$@"
EOF
chmod +x "$WRAP/zigcc"
ln -sf "$MATURIN" "$WRAP/x86_64-w64-mingw32-dlltool"   # used by pyo3 generate-import-lib
ln -sf "$MATURIN" "$WRAP/ar"
export PATH="$WRAP:$PATH"
export CARGO_TARGET_X86_64_PC_WINDOWS_GNU_LINKER="$WRAP/zigcc"
export CC_x86_64_pc_windows_gnu="$WRAP/zigcc"
export AR_x86_64_pc_windows_gnu="$WRAP/ar"
export CARGO_ZIGBUILD_ZIG_COMMAND="$TOOL_PYTHON" CARGO_ZIGBUILD_ZIG_COMMAND_ARGS="-m ziglang"

# A stale Linux extension in the source tree (python/rustypipe/_core.abi3.so, from editable
# installs) is git-ignored, so maturin leaves it out; check_windows_wheel.py verifies that.
VERSION="$(tr -d '\r' < pyproject.toml | sed -n 's/^version = "\(.*\)"/\1/p' | head -1)"  # tr: CRLF checkouts
rm -f "dist/rustypipe-$VERSION-"*-win_amd64.whl
maturin build --release --target "$TARGET" \
    --features python,pyo3/generate-import-lib \
    --out dist "$@"

python3 scripts/check_windows_wheel.py "dist/rustypipe-$VERSION-cp311-abi3-win_amd64.whl"
