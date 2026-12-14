#!/usr/bin/env bash
# Generate src/grs/ud_feats.txt: the feature names Grew (-config sud) writes to FEATS, not MISC.
#
# Usage (Git Bash on Windows or Linux): bash benchmarks/sud/ud_feats.sh
# Needs the image: docker build -t rustypipe-grew benchmarks/sud
# Candidates: every feature registered with the UD validator, the universal features, and the
# features the conversion rules set. Grew keeps a candidate in FEATS iff it is on its list.
set -euo pipefail

export PATH="/c/Program Files/Docker/Docker/resources/bin:${LOCALAPPDATA:+$(cygpath -u "$LOCALAPPDATA")/Programs/DockerDesktop/resources/bin:}$PATH"
export MSYS_NO_PATHCONV=1

TOOLS=37b0edd6862d51d1d74954fa3543fb9714b4b2d7  # UniversalDependencies/tools, 2026-12-12
repo="$(cd "$(dirname "$0")/../.." && pwd)"
# A fixed folder under reference/ (git-ignored), so Docker is not asked to share a new one each run.
work="$repo/reference/sud/work/ud_feats"
rm -rf "$work" && mkdir -p "$work"

curl -sSfL "https://raw.githubusercontent.com/UniversalDependencies/tools/$TOOLS/data/feats.json" \
  | grep -oE '^"[^"]+": \{"type"' | sed -E 's/^"([^"]+)".*/\1/' > "$work/names"
curl -sSfL https://universaldependencies.org/u/feat/index.html \
  | grep -oE 'href="[A-Za-z]+\.html"' | sed -E 's/href="//; s/\.html"//' >> "$work/names"
printf '%s\n' Shared Subject Idiom InIdiom InitPos Title InTitle NounType ExtPos >> "$work/names"

# One node carrying every candidate in FEATS, through a rule that never applies.
feats=$(LC_ALL=C sort -u "$work/names" | sed 's/$/=Yes/' | paste -sd'|')
printf '# sent_id = f\n1\ta\ta\tNOUN\t_\t%s\t0\troot\t_\t_\n\n' "$feats" > "$work/in.conllu"
printf 'rule r { pattern { X[upos=NONE] } commands { del_feat X.upos } }\nstrat main { Onf(r) }\n' > "$work/noop.grs"

host="$work"; command -v cygpath >/dev/null && host="$(cygpath -w "$work")"
docker run --rm -v "$host:/w" --entrypoint bash rustypipe-grew -c \
  "opam exec -- grew transform -grs /w/noop.grs -strat main -config sud -i /w/in.conllu -o /w/out.conllu" > /dev/null 2>&1

grep -v '^#' "$work/out.conllu" | head -1 | cut -f6 | tr '|' '\n' | cut -d= -f1 | LC_ALL=C sort > "$repo/src/grs/ud_feats.txt"
echo "$(wc -l < "$repo/src/grs/ud_feats.txt") of $(LC_ALL=C sort -u "$work/names" | wc -l) names kept in FEATS"
