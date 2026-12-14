#!/usr/bin/env bash
# Reference outputs of the UD -> SUD conversion with Grew (the oracle), with single-thread timing.
#
# Usage (Git Bash on Windows or Linux, from any checkout/worktree of the repo):
#   bash benchmarks/sud/make_reference.sh [treebank ...]     # default: all of reference/ud-2.17
#   STRAT='Onf(eud_to_ud)' OUT=eud bash benchmarks/sud/make_reference.sh   # a prefix of the conversion
# Needs the image: docker build -t rustypipe-grew benchmarks/sud
# Writes reference/sud/$OUT/<treebank>.sud.conllu and .log (OUT default grew; the log ends with the timing).
# reference/ is the main checkout's (shared by all worktrees; git-ignored).
set -euo pipefail

# docker + credential helper: machine-wide or per-user Docker Desktop install
export PATH="/c/Program Files/Docker/Docker/resources/bin:${LOCALAPPDATA:+$(cygpath -u "$LOCALAPPDATA")/Programs/DockerDesktop/resources/bin:}$PATH"
export MSYS_NO_PATHCONV=1                                         # keep container paths intact

STRAT="${STRAT:-UD_to_SUD_main}"
OUT="${OUT:-grew}"

R="$(cd "$(git rev-parse --git-common-dir)/.." && pwd)/reference"
[ -d "$R/ud-2.17" ] || { echo "missing $R/ud-2.17" >&2; exit 1; }
mkdir -p "$R/sud/$OUT"
host_r="$R"; command -v cygpath >/dev/null && host_r="$(cygpath -w "$R")"

if [ $# -eq 0 ]; then
  set -- $(cd "$R/ud-2.17" && ls *-ud-test.conllu | sed 's/-ud-test\.conllu$//')
fi

docker run --rm --entrypoint opam rustypipe-grew exec -- grew version > "$R/sud/$OUT/VERSION" 2>&1 || true

for tb in "$@"; do
  echo "== $tb"
  # One container per treebank; the time is measured inside it (container start-up excluded).
  docker run --rm -v "$host_r:/ref" --entrypoint bash rustypipe-grew -c "
    TIMEFORMAT='TIME real=%R user=%U sys=%S'
    time opam exec -- grew transform -grs /home/opam/conversions/grs/UD_to_SUD.grs -strat '$STRAT' -config sud \
      -i /ref/ud-2.17/$tb-ud-test.conllu -o /ref/sud/$OUT/$tb.sud.conllu
  " > "$R/sud/$OUT/$tb.log" 2>&1 || { echo "FAILED, see $R/sud/$OUT/$tb.log" >&2; continue; }
  tail -1 "$R/sud/$OUT/$tb.log"
done
