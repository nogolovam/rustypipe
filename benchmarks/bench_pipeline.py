"""Full pipeline from raw text to CoNLL-U, with the time spent in every step.

Usage: python benchmarks/bench_pipeline.py <input.txt|input.conllu> <variant> <name> <output.conllu>
           [--input conllu] [--threads N] [--workers N] [--device cuda] [--model_dir DIR] [--embeddings_root DIR]

A `.conllu` input is turned into raw text (`tests/reference/raw_text.py`) unless
`--input conllu` is given, in which case it is read as CoNLL-U, as with the
REST API's input=conllu. Model loading and a short warm-up run are reported
separately from processing. On a GPU the per-step times are approximate (CUDA runs
asynchronously); TOTAL is exact. With `--workers N`, the per-step times are summed
over the workers (CPU-side work, more than the elapsed time); TOTAL is elapsed.
"""

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests/reference"))

from raw_text import raw_text  # noqa: E402

WARM_UP_CHARACTERS = 20_000


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("variant", help="treebank variant, e.g. cs_cac")
    parser.add_argument("name", help="served model name, e.g. czech-cac-ud-2.17-251125")
    parser.add_argument("output", type=Path)
    parser.add_argument("--input", dest="input_format", choices=["text", "conllu"], default="text")
    parser.add_argument("--threads", type=int, default=None, help="torch threads per process")
    parser.add_argument("--workers", type=int, default=1, help="processes annotating batches in parallel")
    parser.add_argument("--device", default="cpu", help="torch device, e.g. cuda")
    parser.add_argument("--model_dir", type=Path, default=ROOT / "models/converted/cs_all-ud-2.17-251125")
    parser.add_argument("--embeddings_root", type=Path, default=ROOT / "models/hf")
    args = parser.parse_args()

    import torch

    from rustypipe.pipeline import Pipeline
    from rustypipe.timing import Timings

    data = args.input.read_text(encoding="utf-8")
    tokenizer = None
    if args.input_format == "text":
        tokenizer = ""
        if args.input.suffix == ".conllu":
            data = raw_text(data)
    warm_up = data[:data.find("\n\n", WARM_UP_CHARACTERS) + 2] if len(data) > WARM_UP_CHARACTERS else data

    start = time.perf_counter()
    pipeline = Pipeline(str(args.model_dir), str(args.embeddings_root), args.variant, args.name,
                        device=args.device, threads=args.threads, workers=args.workers)
    pipeline.process(warm_up, tokenizer=tokenizer)
    load_seconds = time.perf_counter() - start

    timings = Timings()
    start = time.perf_counter()
    output = pipeline.process(data, tokenizer=tokenizer, timings=timings)
    total = time.perf_counter() - start
    pipeline.close()
    args.output.write_text(output, encoding="utf-8", newline="\n")

    words = sum(1 for line in output.split("\n") if line[:1].isdigit() and line.split("\t", 1)[0].isdigit())
    sentences = output.count("\n\n")
    threads = args.threads or torch.get_num_threads()
    print(f"{args.input.name} ({args.input_format}, {args.variant}): {sentences} sentences, {words} words, "
          f"{args.workers} process(es) x {threads} torch threads")
    print(f"  {'model loading + warm-up (not in total)':<40} {load_seconds:9.2f} s")
    rows = sorted(timings.seconds.items(), key=lambda item: -item[1])
    if args.workers == 1:
        rows.append(("other (Python glue)", total - sum(timings.seconds.values())))
    reference = total if args.workers == 1 else sum(seconds for _, seconds in rows)
    for name, seconds in rows:
        print(f"  {name:<40} {seconds:9.2f} s {100 * seconds / reference:6.1f} %")
    print(f"  {'TOTAL (elapsed)':<40} {total:9.2f} s  {words / total:,.0f} words/s")


if __name__ == "__main__":
    main()
