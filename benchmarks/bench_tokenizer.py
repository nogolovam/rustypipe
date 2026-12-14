"""Speed of the UDPipe 1 parts of the UDPipe 2 server vs rustypipe.

Measures, on a UD CoNLL-U file (default: the PDT-C test set, ~306k words):
- tokenization of its raw text (built from the `# text` comments, paragraphs from `# newpar`),
- CoNLL-U reading + writing (UDPipe 1 input/output formats vs the Rust core).

Usage: python benchmarks/bench_tokenizer.py [conllu] [tokenizer_model]
Needs ufal.udpipe (Linux/WSL; dev only) for the UDPipe 1 side.
"""

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONLLU = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "reference/ud-2.17/cs_pdtc-ud-test.conllu"
TOKENIZER = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "models/converted/cs_all-ud-2.17-251125/cs_pdtc.tokenizer"
sys.path.insert(0, str(ROOT / "tests/reference"))

from raw_text import raw_text  # noqa: E402


def best_of(function, repeat=3):
    times = []
    for _ in range(repeat):
        start = time.perf_counter()
        result = function()
        times.append(time.perf_counter() - start)
    return min(times), result


def original_read(reader, text):
    import ufal.udpipe as udpipe

    sentences, sentence, error = [], udpipe.Sentence(), udpipe.ProcessingError()
    reader.setText(text)
    while reader.nextSentence(sentence, error):
        sentences.append(sentence)
        sentence = udpipe.Sentence()
    assert not error.occurred(), error.message
    return sentences


def main():
    conllu = CONLLU.read_text(encoding="utf-8")
    text = raw_text(conllu)
    words = sum(1 for line in conllu.split("\n") if line[:1].isdigit() and line.split("\t", 1)[0].isdigit())
    print(f"{CONLLU.name}: {words} words, raw text {len(text)} characters")

    def report(name, seconds, count=words):
        print(f"  {name:<40} {seconds:8.3f} s  {count / seconds:12,.0f} words/s")

    try:
        import ufal.udpipe as udpipe
    except ImportError:
        udpipe = None
        print("ufal.udpipe not installed: UDPipe 1 side skipped")

    if udpipe is not None:
        model = udpipe.Model.load(str(TOKENIZER))
        seconds, sentences = best_of(lambda: original_read(model.newTokenizer(""), text), repeat=1)
        tokenized = sum(len(s.words) - 1 for s in sentences)
        report(f"UDPipe 1 tokenizer ({tokenized} words)", seconds, tokenized)

        reader, writer = udpipe.InputFormat.newConlluInputFormat(), udpipe.OutputFormat.newConlluOutputFormat()
        seconds, sentences = best_of(lambda: original_read(reader, conllu))
        report("UDPipe 1 CoNLL-U read", seconds)
        seconds, _ = best_of(lambda: "".join(writer.writeSentence(s) for s in sentences))
        report("UDPipe 1 CoNLL-U write", seconds)

    from rustypipe.core import Document, Tokenizer, Vocabulary, read_conllu
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    seconds, sentences = best_of(lambda: tokenizer.tokenize(text), repeat=1)
    report(f"rustypipe tokenizer ({sentences.words()} words)", seconds, sentences.words())
    seconds, sentences = best_of(lambda: read_conllu(conllu))
    report("rustypipe UDPipe 1 CoNLL-U read", seconds)
    seconds, _ = best_of(lambda: sentences.write_conllu())
    report("rustypipe UDPipe 1 CoNLL-U write", seconds)

    vocabulary = Vocabulary.from_file(str(TOKENIZER.parent / "mappings.json"))
    seconds, document = best_of(lambda: Document.from_conllu(conllu))
    report("rustypipe UDPipe 2 dataset read", seconds)
    seconds, _ = best_of(lambda: document.write(vocabulary, 0, len(document)))
    report("rustypipe UDPipe 2 dataset write", seconds)


if __name__ == "__main__":
    main()
