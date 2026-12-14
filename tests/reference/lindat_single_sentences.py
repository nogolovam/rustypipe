"""Annotate chosen sentences of a tokenized CoNLL-U file one per LINDAT request (server batch of 1).

Usage: python lindat_single_sentences.py <tokenized.conllu> <model> <output.conllu> <sentence>...
Sentences are numbered from 0; the output holds their annotations in the given order, without headers.
"""

import argparse
import time

from lindat_reference import HEADER_PREFIXES, PAUSE, post


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input")
    parser.add_argument("model")
    parser.add_argument("output")
    parser.add_argument("sentences", type=int, nargs="+")
    args = parser.parse_args()

    with open(args.input, encoding="utf-8") as input_file:
        blocks = [block + "\n\n" for block in input_file.read().strip("\n").split("\n\n")]
    fields = {"model": args.model, "input": "conllu", "tagger": "", "parser": "", "output": "conllu"}
    results = []
    for index in args.sentences:
        lines = post(fields, blocks[index])["result"].split("\n")
        while lines and lines[0].startswith(HEADER_PREFIXES):
            lines.pop(0)
        results.append("\n".join(lines))
        time.sleep(PAUSE)
    with open(args.output, "w", encoding="utf-8", newline="\n") as output_file:
        output_file.write("".join(results))


if __name__ == "__main__":
    main()
