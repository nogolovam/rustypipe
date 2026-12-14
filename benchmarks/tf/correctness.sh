#!/usr/bin/env bash
# Correctness runs: original UDPipe 2 (TF, local) on raw text and CoNLL-U, ours on CoNLL-U.
# From the repo root: wsl -d Ubuntu -- bash benchmarks/tf/correctness.sh
set -u
cd "$(dirname "$0")/../.."
R=reference
for t in cac:cac fictree:fictree cltt:cltt; do
  v=cs_${t%%:*}; d=$v-ud-test; n=czech-${t%%:*}-ud-2.17-251125
  if [ ! -s $R/tf-local-raw/$d.conllu ]; then
    bash benchmarks/tf/env.sh python benchmarks/tf/run_udpipe2_tf.py $R/raw/$d.txt $v $n $R/tf-local-raw/$d.conllu --embeddings check 2>$R/tf-local-raw/$d.log
  fi
  bash benchmarks/tf/env.sh python benchmarks/tf/run_udpipe2_tf.py $R/ud-2.17/$d.conllu $v $n $R/tf-local/$d.conllu --input conllu --embeddings check 2>$R/tf-local/$d.log
  bash scripts/wsl.sh uv run --no-sync python benchmarks/bench_pipeline.py $R/ud-2.17/$d.conllu $v $n $R/ours-conllu/$d.conllu --input conllu --threads 8
done
echo CORRECTNESS-DONE
