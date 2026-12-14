"""Per-stage table (Markdown) from the logs of benchmarks/tf/timing.sh, TF vs ours.

Usage: python3 benchmarks/tf/summarize.py <log dir> [dataset...]

Each log holds two timed runs; the table shows their mean (and the spread of the
totals). Steps are grouped into stages comparable on both sides.
"""

import re
import sys
from pathlib import Path

STAGES = [
    ("NFC", ["NFC normalization"]),
    ("tokenizer (UDPipe 1)", ["tokenizer (UDPipe 1, ufal)", "tokenizer (UDPipe 1, Rust)"]),
    ("UDPipe 1 CoNLL-U read/write (input, batches, output)",
     ["UDPipe 1 CoNLL-U read (ufal)", "UDPipe 1 CoNLL-U write (ufal)", "output: UDPipe 1 CoNLL-U read (ufal)",
      "output: UDPipe 1 CoNLL-U write (ufal)", "UDPipe 1 CoNLL-U read (Rust)", "UDPipe 1 CoNLL-U write (Rust)"]),
    ("UDPipe2Dataset (read + batches)",
     ["UDPipe 2 dataset: construction (Python)", "UDPipe 2 dataset: next_batch (Python)",
      "UDPipe 2 dataset read (Rust)", "network inputs (Rust)"]),
    ("emb: subword tokenization", ["embeddings: subword tokenization", "embeddings: forms"]),
    ("emb: transformer (+ mean of 4 layers)", ["embeddings: transformer"]),
    ("emb: pooling", ["embeddings: pooling"]),
    ("network: tagger + parser", ["network: tagger + parser (TF)", "predictions to buffers"]),  # + ours' network: *
    ("tree decoding", ["tree decoding (ufal.chu_liu_edmonds)", "tree decoding (Rust)"]),
    ("network: deprels", ["network: deprels (TF)", "network: deprels"]),
    ("UDPipe 2 dataset write", ["UDPipe 2 dataset write (Python)", "UDPipe 2 dataset write (Rust)"]),
    ("other (Python glue)", ["other (Python glue)"]),
]
LINE = re.compile(r"^  (.+?)\s+([0-9.]+) s(?:\s|$)")


def parse(path):
    """List of runs: dict step -> seconds, plus 'TOTAL', 'words', 'load'."""
    runs, load = [], 0.0
    for line in path.read_text().split("\n"):
        if re.match(r"^run \d+:", line) or "process(es)" in line:  # TF run / ours run
            runs.append({"words": int(re.search(r"(\d+) words", line).group(1))})
        match = LINE.match(line)
        if not match:
            continue
        name, seconds = match.group(1).strip(), float(match.group(2))
        if "not in total" in name:
            if runs:
                runs[-1]["load"] = seconds  # ours: loading + warm-up, per process
            else:
                load += seconds  # TF: loading, then warm-up
            continue
        if name.startswith("TOTAL"):
            runs[-1]["TOTAL"] = seconds
        else:
            runs[-1][name] = runs[-1].get(name, 0.0) + seconds
    return [run for run in runs if "TOTAL" in run], load


def stages(run):
    result, used = {}, {"words", "TOTAL", "load"}
    for stage, names in STAGES:
        result[stage] = sum(run.get(name, 0.0) for name in names)
        used.update(names)
    for name, seconds in run.items():
        if name not in used:
            assert name.startswith("network: "), name
            result["network: tagger + parser"] += seconds
    return result


def mean(values):
    return sum(values) / len(values)


def main():
    logdir = Path(sys.argv[1])
    datasets = sys.argv[2:] or ["cs_cac", "cs_fictree", "cs_cltt"]
    for dataset in datasets:
        for path_tf in sorted(logdir.glob(f"tf-{dataset}-*.log")):
            suffix = path_tf.name[len(f"tf-{dataset}-"):]
            path_ours = logdir / f"ours-{dataset}-{suffix}"
            if not path_ours.exists():
                continue
            (tf_runs, tf_load), (ours_runs, _) = parse(path_tf), parse(path_ours)
            if not tf_runs or not ours_runs:
                continue
            input_format, threads = suffix[:-4].split("-t")
            words = tf_runs[0]["words"]
            print(f"\n{dataset}, {input_format} input, {words} words, threads {threads or 'default'} "
                  f"(mean of {len(tf_runs)} TF / {len(ours_runs)} ours runs):\n")
            print("| stage | TF (s) | ours (s) | ours/TF |")
            print("|---|---:|---:|---:|")
            tf_stages = [stages(run) for run in tf_runs]
            ours_stages = [stages(run) for run in ours_runs]
            for stage, _ in STAGES:
                a, b = mean([s[stage] for s in tf_stages]), mean([s[stage] for s in ours_stages])
                ratio = f"{b / a:.2f}" if a >= 0.05 else ""
                print(f"| {stage} | {a:.2f} | {b:.2f} | {ratio} |")
            a, b = [run["TOTAL"] for run in tf_runs], [run["TOTAL"] for run in ours_runs]
            print(f"| **total** (runs) | **{mean(a):.2f}** ({' / '.join(f'{x:.1f}' for x in a)}) "
                  f"| **{mean(b):.2f}** ({' / '.join(f'{x:.1f}' for x in b)}) | {mean(b) / mean(a):.2f} |")
            print(f"| words/s | {words / mean(a):.0f} | {ours_runs[0]['words'] / mean(b):.0f} | |")
            load_ours = mean([run.get("load", 0.0) for run in ours_runs])
            print(f"| not in total: model loading + warm-up | {tf_load:.1f} | {load_ours:.1f} | |")


if __name__ == "__main__":
    main()
