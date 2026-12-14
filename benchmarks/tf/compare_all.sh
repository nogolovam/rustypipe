#!/usr/bin/env bash
# Compare local TF outputs with LINDAT and ours: bash benchmarks/tf/compare_all.sh <dataset...>
# Ours names rustypipe as the generator, so its header is left out of every comparison with it.
cd "$(dirname "$0")/../../tests/reference"
R=../../reference
for d in "$@"; do
  for pair in "tf-local-raw lindat-raw" "tf-local-raw ours-raw --strip-header" "tf-local lindat --strip-header" "tf-local ours-conllu --strip-header" "ours-conllu lindat --strip-header"; do
    set -- $pair
    [ -f "$R/$1/$d.conllu" ] && [ -f "$R/$2/$d.conllu" ] || continue
    echo "== $d: $1 vs $2"
    python3 compare_outputs.py "$R/$1/$d.conllu" "$R/$2/$d.conllu" $3 | head -${LINES_MAX:-12}
  done
done
