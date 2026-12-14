"""Annotate CoNLL-U files with rustypipe and compare them with reference annotations.

Usage: python compare.py <model_dir> <embeddings_root> <variant> <input.conllu> <reference.conllu> <output.conllu>

Reports, per annotation column, the number of words that differ from the
reference, and lists the first differences. The pass criterion is zero
differences in every column.
"""

import argparse
import sys
import time

COLUMNS = ["ID", "FORM", "LEMMA", "UPOS", "XPOS", "FEATS", "HEAD", "DEPREL", "DEPS", "MISC"]


def word_lines(text):
    """Return (sentence index, columns) for every syntactic word line."""
    words, sentence = [], 0
    for line in text.split("\n"):
        if not line:
            if words and words[-1][0] == sentence:
                sentence += 1
            continue
        if line.startswith("#"):
            continue
        columns = line.split("\t")
        if "-" in columns[0] or "." in columns[0]:
            continue
        words.append((sentence, columns))
    return words


def compare(output, reference, max_examples=20):
    ours, theirs = word_lines(output), word_lines(reference)
    if len(ours) != len(theirs):
        print(f"Different number of words: {len(ours)} vs {len(theirs)}")
        return False
    differences = {column: 0 for column in COLUMNS}
    examples = []
    for (sentence, a), (_, b) in zip(ours, theirs):
        for i, column in enumerate(COLUMNS):
            if a[i] != b[i]:
                differences[column] += 1
                if len(examples) < max_examples:
                    examples.append(f"sentence {sentence} word {a[0]} {a[1]!r} {column}: ours {a[i]!r} reference {b[i]!r}")
    print(f"words: {len(ours)}, sentences: {ours[-1][0] + 1 if ours else 0}")
    print("differences per column:", ", ".join(f"{column} {count}" for column, count in differences.items()))
    for example in examples:
        print("  " + example)
    return not any(differences.values())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model_dir")
    parser.add_argument("embeddings_root")
    parser.add_argument("variant")
    parser.add_argument("input")
    parser.add_argument("reference")
    parser.add_argument("output")
    parser.add_argument("--threads", type=int, default=None)
    args = parser.parse_args()

    from rustypipe.model import Model

    model = Model(args.model_dir, args.embeddings_root, threads=args.threads)
    with open(args.input, encoding="utf-8") as input_file:
        text = input_file.read()
    start = time.time()
    output = model.annotate_conllu(text, variant=args.variant)
    print(f"{args.input}: annotated in {time.time() - start:.1f}s")
    with open(args.output, "w", encoding="utf-8", newline="\n") as output_file:
        output_file.write(output)
    with open(args.reference, encoding="utf-8") as reference_file:
        reference = reference_file.read()
    identical = compare(output, reference)
    print("IDENTICAL" if identical else "DIFFERENT")
    sys.exit(0 if identical else 1)


if __name__ == "__main__":
    main()
