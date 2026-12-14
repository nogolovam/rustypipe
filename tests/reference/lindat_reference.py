"""Produce reference annotations with the official UDPipe 2 REST service at LINDAT.

Splits a CoNLL-U file into chunks of whole multiples of the server batch size
(32 sentences), so that the server's batches are the same as when processing
the whole file at once, sends them sequentially, and concatenates the results.

Usage: python lindat_reference.py <input.conllu> <model> <output.conllu> [--tokenize]
"""

import argparse
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid

URL = "https://lindat.mff.cuni.cz/services/udpipe/api/process"
BATCH = 32
MAX_CHUNK_BYTES = 1_000_000
PAUSE = 1.0
HEADER_PREFIXES = ("# generator = ", "# udpipe_model = ", "# udpipe_model_licence = ")


def post(fields, data):
    boundary = uuid.uuid4().hex
    body = []
    for name, value in fields.items():
        body.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n')
    body.append(f'--{boundary}\r\nContent-Disposition: form-data; name="data"; filename="data.txt"\r\n'
                'Content-Type: text/plain; charset=utf-8\r\n\r\n')
    payload = "".join(body).encode("utf-8") + data.encode("utf-8") + f"\r\n--{boundary}--\r\n".encode("utf-8")
    request = urllib.request.Request(URL, data=payload, headers={
        "Content-Type": f"multipart/form-data; boundary={boundary}", "User-Agent": "rustypipe-test"})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(request, timeout=900) as response:
                return json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError) as error:
            print(f"  attempt {attempt + 1} failed: {error}", file=sys.stderr, flush=True)
            time.sleep(10 * (attempt + 1))
    raise RuntimeError("LINDAT request failed")


def chunks_of_sentences(text):
    sentences = [block + "\n\n" for block in text.strip("\n").split("\n\n")]
    chunk, chunk_bytes = [], 0
    for start in range(0, len(sentences), BATCH):
        batch = "".join(sentences[start:start + BATCH])
        if chunk and chunk_bytes + len(batch.encode("utf-8")) > MAX_CHUNK_BYTES:
            yield "".join(chunk)
            chunk, chunk_bytes = [], 0
        chunk.append(batch)
        chunk_bytes += len(batch.encode("utf-8"))
    if chunk:
        yield "".join(chunk)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input")
    parser.add_argument("model")
    parser.add_argument("output")
    args = parser.parse_args()

    with open(args.input, encoding="utf-8") as input_file:
        text = input_file.read()
    fields = {"model": args.model, "input": "conllu", "tagger": "", "parser": "", "output": "conllu"}
    results = []
    chunks = list(chunks_of_sentences(text))
    for i, chunk in enumerate(chunks):
        response = post(fields, chunk)
        result = response["result"]
        lines = result.split("\n")
        while lines and lines[0].startswith(HEADER_PREFIXES):
            lines.pop(0)
        results.append("\n".join(lines))
        print(f"{args.input}: chunk {i + 1}/{len(chunks)} done ({response['model']})", file=sys.stderr, flush=True)
        time.sleep(PAUSE)
    with open(args.output, "w", encoding="utf-8", newline="\n") as output_file:
        output_file.write("".join(results))


if __name__ == "__main__":
    main()
