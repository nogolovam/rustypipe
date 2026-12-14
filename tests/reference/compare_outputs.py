"""Compare two annotated CoNLL-U files (ours vs reference) line by line.

Usage: python compare_outputs.py <ours.conllu> <reference.conllu> [--strip-header]

Reports whether the files are byte-identical; if not, whether the structure
(comments, token and word lines, IDs and forms) is the same, the number of
differing values per column, and the sentences (numbered from 0) to pass to
diagnose.py. `--strip-header` drops the generator/model header of both files
(LINDAT references fetched from CoNLL-U input do not have it).
"""

import argparse
import sys

from compare import COLUMNS
from lindat_reference import HEADER_PREFIXES


def lines_with_sentences(text, strip_header):
    lines = text.split("\n")
    if strip_header:
        while lines and lines[0].startswith(HEADER_PREFIXES):
            lines.pop(0)
    sentence, result = 0, []
    for line in lines:
        result.append((sentence, line))
        if not line:
            sentence += 1
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("ours")
    parser.add_argument("reference")
    parser.add_argument("--strip-header", action="store_true")
    args = parser.parse_args()

    with open(args.ours, encoding="utf-8") as file:
        ours = lines_with_sentences(file.read(), args.strip_header)
    with open(args.reference, encoding="utf-8") as file:
        reference = lines_with_sentences(file.read(), args.strip_header)
    if ours == reference:
        print("IDENTICAL")
        return

    structure_differs = len(ours) != len(reference)
    differences, sentences = {column: 0 for column in COLUMNS}, []
    for (sentence, a), (_, b) in zip(ours, reference):
        if a == b:
            continue
        a_columns, b_columns = a.split("\t"), b.split("\t")
        if a.startswith("#") or b.startswith("#") or len(a_columns) != 10 or len(b_columns) != 10 \
                or a_columns[:2] != b_columns[:2]:
            structure_differs = True
            print(f"structure differs in sentence {sentence}:\n  ours      {a!r}\n  reference {b!r}")
            break
        for i, column in enumerate(COLUMNS):
            differences[column] += a_columns[i] != b_columns[i]
        if not sentences or sentences[-1] != sentence:
            sentences.append(sentence)
    words = sum(1 for _, line in reference if line[:1].isdigit() and line.split("\t", 1)[0].isdigit())
    print(f"structure {'DIFFERS' if structure_differs else 'identical'}; {words} words in the reference")
    print("differing values per column:", ", ".join(f"{c} {n}" for c, n in differences.items() if n) or "none")
    print("sentences with differences:", " ".join(map(str, sentences)))
    sys.exit(1)


if __name__ == "__main__":
    main()
