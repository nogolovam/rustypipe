#!/usr/bin/env bash
# Find the first step of UD_to_SUD_main where our engine and Grew disagree on a CoNLL-U file.
#
# Usage (Git Bash on Windows or Linux): bash benchmarks/sud/compare_steps.sh <input.conllu> [step ...]
# Needs the image (docker build -t rustypipe-grew benchmarks/sud) and the rules in
# reference/sud/conversions (git clone of surfacesyntacticud/conversions at the pinned commit).
# Runs both on each prefix of the steps (default: those of UD_to_SUD_main); stops at the first
# difference and prints the diff.
set -euo pipefail

export PATH="/c/Program Files/Docker/Docker/resources/bin:${LOCALAPPDATA:+$(cygpath -u "$LOCALAPPDATA")/Programs/DockerDesktop/resources/bin:}$PATH"
export MSYS_NO_PATHCONV=1

STEPS=(
  "Onf(eud_to_ud)" "Onf(idioms)" "specific_expr_init" "Onf(sub_relations)" "Onf(rel_extensions)"
  "Onf(relations)" "reverse_relations.reverse_relations" "Onf(minimize_right_conj-dep)"
  "Onf(add_conj_emb)" "Onf(chained_relations)" "specific_expr_close" "Onf(shared_left_conj-dep)"
  "Onf(unshared_left_conj-dep)" "Onf(unshared_right_conj-dep)" "Onf(extpos)" "Onf(normalize)"
)

[ $# -gt 1 ] && STEPS=("${@:2}")

repo="$(cd "$(dirname "$0")/../.." && pwd)"
input="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
# A fixed folder under reference/ (git-ignored), so Docker is not asked to share a new one each run.
work="$repo/reference/sud/work/compare_steps"
rm -rf "$work" && mkdir -p "$work"
cp "$input" "$work/in.conllu"
host="$work"; command -v cygpath >/dev/null && host="$(cygpath -w "$work")"

(cd "$repo" && PATH="$HOME/.cargo/bin:$PATH" cargo build -q --release --example grs)

prefix=""
for step in "${STEPS[@]}"; do
  prefix="${prefix:+$prefix, }$step"
  strategy="Seq($prefix)"

  docker run --rm -v "$host:/w" --entrypoint bash rustypipe-grew -c \
    "opam exec -- grew transform -grs /home/opam/conversions/grs/UD_to_SUD.grs -strat '$strategy' -config sud -i /w/in.conllu -o /w/grew.conllu" > /dev/null 2>&1
  env -u MSYS_NO_PATHCONV "$repo/target/release/examples/grs" "$repo/reference/sud/conversions/grs/UD_to_SUD.grs" "$strategy" \
    "$work/in.conllu" "$work/ours.conllu" 2> /dev/null

  if cmp -s "$work/grew.conllu" "$work/ours.conllu"; then
    echo "same after $step"
  else
    echo "DIFFERENT after $step (< ours, > grew)"
    diff "$work/ours.conllu" "$work/grew.conllu" || true
    exit 1
  fi
done
