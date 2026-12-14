#!/usr/bin/env bash
# Timed runs, original UDPipe 2 (TF) vs rustypipe, on an idle machine.
# From the repo root:  wsl -d Ubuntu -- bash benchmarks/tf/timing.sh <log dir> <job>...
# A job is "side:dataset:input:threads", e.g. "tf:cs_cac:text:8" or "ours:cs_cltt:conllu:16"
# (side tf|ours, input text|conllu, threads 0 = library default).
# Before each run waits until the machine is idle (WSL load and Windows CPU load);
# during the run samples other WSL processes every 5 s and repeats the run (up to 3
# times) if any other process used > 25 % of a core. Each run times the data twice
# (`--repeat 2` / two runs) after a warm-up.
set -u
cd "$(dirname "$0")/../.."
LOGDIR=$1; shift
mkdir -p "$LOGDIR"
R=reference

windows_load() {
  powershell.exe -NoProfile -Command "(Get-CimInstance Win32_Processor | Measure-Object -Property LoadPercentage -Average).Average" 2>/dev/null | tr -d '\r' | cut -d. -f1
}

wait_idle() {
  local waited=0
  while true; do
    local load1 win
    load1=$(cut -d' ' -f1 /proc/loadavg)
    win=$(windows_load); win=${win:-100}
    if awk -v l="$load1" 'BEGIN{exit !(l < 1.5)}' && { [ "$win" -lt 15 ] || [ $waited -ge 60 ]; }; then
      echo "idle: load1 $load1, windows cpu $win % (waited ${waited}s)"; return
    fi
    sleep 30; waited=$((waited + 30))
  done
}

# Other processes' CPU (instantaneous, from top) above 25 %, excluding the run's process tree.
foreign_cpu() {
  # The process tree is read after top, so processes started meanwhile count as the run's own.
  local busy own
  busy=$(top -b -n 2 -d 2 -w 200 | awk '/^top -/ {block++} block == 2 && $1 ~ /^[0-9]+$/ && $9 + 0 > 25 && $12 != "top" {print $1, $9, $12}')
  own=" $(pstree -p "$1" 2>/dev/null | grep -o '([0-9]*)' | tr -d '()' | tr '\n' ' ') "
  [ -n "$busy" ] && echo "$busy" | awk -v own="$own" 'index(own, " " $1 " ") == 0'
  return 0
}

for job in "$@"; do
  IFS=: read -r side dataset input threads <<< "$job"
  variant=$dataset; name="czech-${dataset#cs_}-ud-2.17-251125"
  if [ "$input" = text ]; then src=$R/raw/$dataset-ud-test.txt; else src=$R/ud-2.17/$dataset-ud-test.conllu; fi
  out=$R/timing-out/$side-$input-t$threads-$dataset.conllu
  log=$LOGDIR/$side-$dataset-$input-t$threads.log
  mkdir -p $R/timing-out
  for attempt in 1 2 3; do
    wait_idle > "$log"
    if [ "$side" = tf ]; then
      bash benchmarks/tf/env.sh python benchmarks/tf/run_udpipe2_tf.py "$src" $variant $name "$out" \
        --input $input --threads $threads --embeddings split --repeat 2 >> "$log" 2> "$log.stderr" &
    else
      targs=(); [ "$threads" != 0 ] && targs=(--threads $threads)
      ( for rep in 1 2; do
          bash scripts/wsl.sh uv run --no-sync python benchmarks/bench_pipeline.py "$src" $variant $name "$out" \
            --input $input "${targs[@]}"
        done ) >> "$log" 2> "$log.stderr" &
    fi
    pid=$!
    : > "$log.foreign"
    while kill -0 $pid 2>/dev/null; do
      foreign_cpu $pid >> "$log.foreign"
      sleep 3
    done
    wait $pid; status=$?
    echo "exit $status" >> "$log"
    if [ ! -s "$log.foreign" ]; then echo "clean run" >> "$log"; break; fi
    echo "CONTAMINATED (attempt $attempt): $(sort -u -k3,3 "$log.foreign" | head -5 | tr '\n' ';')" >> "$log"
    cp "$log" "$log.attempt$attempt"
  done
  echo "$job done: $(grep -c TOTAL "$log") totals, $(tail -1 "$log")"
done
echo TIMING-DONE
