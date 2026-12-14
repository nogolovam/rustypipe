"""Reference annotation of raw text (tokenizer + tagger + parser) by the LINDAT UDPipe 2 service.

The text is sent in one request: it cannot be split into chunks, because UDPipe 1's
tokenizer decides sentence boundaries with context reaching across paragraphs
(e.g. on PDT-C, tokenizing in chunks changes a sentence split far from any chunk
boundary). So use this only for texts of moderate size (the small UD test sets).

Usage: python lindat_raw_reference.py <input.txt> <model name> <output.conllu>
"""

import argparse
import sys

from lindat_reference import post


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input")
    parser.add_argument("model")
    parser.add_argument("output")
    args = parser.parse_args()

    with open(args.input, encoding="utf-8") as input_file:
        text = input_file.read()
    fields = {"model": args.model, "tokenizer": "", "tagger": "", "parser": "", "output": "conllu"}
    response = post(fields, text)
    print(f"{args.input}: done ({response['model']})", file=sys.stderr, flush=True)
    with open(args.output, "w", encoding="utf-8", newline="\n") as output_file:
        output_file.write(response["result"])


if __name__ == "__main__":
    main()
