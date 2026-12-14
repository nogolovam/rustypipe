"""The Rust port of UDPipe 1's tokenizer and CoNLL-U I/O against ufal.udpipe as oracle.

Needs ufal.udpipe (installable on Linux/WSL; a dev-only dependency), the
converted model directory (for the .tokenizer files) and the UD test sets.
"""

import random
from pathlib import Path

import pytest

from rustypipe.core import Tokenizer, read_conllu

udpipe = pytest.importorskip("ufal.udpipe")

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "converted" / "cs_all-ud-2.17-251125"
TOKENIZERS = sorted(MODEL.glob("*.tokenizer"))
TEST_SETS = sorted((ROOT / "reference" / "ud-2.17").glob("*.conllu"))
OPTIONS = ["", "presegmented", "normalized_spaces", "ranges", "ranges;normalized_spaces", "presegmented;ranges"]

if not TOKENIZERS:
    pytest.skip("no .tokenizer models", allow_module_level=True)


def raw_text(conllu, limit=None):
    paragraphs, current = [], []
    for line in conllu.split("\n"):
        if line.startswith(("# newpar", "# newdoc")) and current:
            paragraphs.append(" ".join(current))
            current = []
        elif line.startswith("# text = "):
            current.append(line[len("# text = "):])
    if current:
        paragraphs.append(" ".join(current))
    return "\n\n".join(paragraphs[:limit]) + "\n"


def original_read(reader, text):
    sentences, sentence, error = [], udpipe.Sentence(), udpipe.ProcessingError()
    reader.setText(text)
    while reader.nextSentence(sentence, error):
        sentences.append(sentence)
        sentence = udpipe.Sentence()
    if error.occurred():
        raise ValueError(error.message)
    return sentences


def original_write(sentences):
    writer = udpipe.OutputFormat.newConlluOutputFormat()
    return "".join(writer.writeSentence(s) for s in sentences)


_original_models = {}


def original_tokenize(path, text, options):
    if path not in _original_models:
        _original_models[path] = udpipe.Model.load(str(path))
    return original_write(original_read(_original_models[path].newTokenizer(options), text))


_our_models = {}


def our_tokenize(path, text, options):
    if path not in _our_models:
        _our_models[path] = Tokenizer.from_file(str(path))
    return _our_models[path].tokenize(text, options).write_conllu()


TRICKY = [
    "",
    "   \n\n  \t ",
    "Ahoj.",
    "Toto je věta. A tohle další!  Třetí?\n\nNový odstavec…\r\n\r\nWindows odstavec.\r\nŘádek.",
    "Napište na jan.novak@example.com nebo https://www.example.com/cesta/(x)?a=1&b=2, děkujeme.",
    "Viz http://cs.wikipedia.org/wiki/Praha_(město). Také ftp://192.168.0.1:21/soubor.txt!",
    "Tab\tseparated\twords and nbsp em-space　ideographic、comma。stop",
    "Emoji 😀👍🏽 a čínština 你好世界。 Arabština مرحبا بالعالم. Řečtina ΟΔΟΣ. Ǆungla İstanbul ﬁx.",
    "Zkratky: např. s.r.o., tj. P. Novák, a.s., atd. Konec.",
    "„Uvozovky“ ‚jednoduché‘ «francouzské» — pomlčka – spojovník ‐ tečky … konec",
    "Byl jsem tam, abych viděl, kdybychom šli. Aby ne! Zač? Nač? Oč?",
    " ".join(["slovo"] * 1200) + ".",
    " ".join(["slovo,"] * 700),
    "A" * 500 + " B",
    "\n".join(f"Řádek {i} bez tečky" for i in range(40)),
    "Text\x00with\x01control\x7fchars​zero-width﻿bom",
    "line1\rline2\r\rline3\n\r\nline4",
]


def fuzz_texts(count, seed):
    generator = random.Random(seed)
    alphabet = list("abcdeěščřžýáíéúůABCŽŘ0123456789 .,!?;:-()[]\"'/@_\n\t\r") + \
        [" ", "…", "’", "‘", "‐", "。", "😀", "www.", "http://", ".cz", "@", "  ", "\n\n"]
    for _ in range(count):
        yield "".join(generator.choice(alphabet) for _ in range(generator.randint(0, 300)))


@pytest.mark.parametrize("tokenizer", TOKENIZERS, ids=lambda p: p.stem)
@pytest.mark.parametrize("options", OPTIONS)
def test_tricky_texts(tokenizer, options):
    for text in TRICKY:
        assert our_tokenize(tokenizer, text, options) == original_tokenize(tokenizer, text, options), repr(text[:80])


@pytest.mark.parametrize("tokenizer", TOKENIZERS, ids=lambda p: p.stem)
@pytest.mark.parametrize("options", ["", "presegmented;ranges"])
def test_fuzzed_texts(tokenizer, options):
    for text in fuzz_texts(300, seed=hash(tokenizer.stem) % 1000):
        assert our_tokenize(tokenizer, text, options) == original_tokenize(tokenizer, text, options), repr(text)


@pytest.mark.parametrize("tokenizer", TOKENIZERS, ids=lambda p: p.stem)
@pytest.mark.parametrize("options", OPTIONS)
def test_ud_raw_texts(tokenizer, options):
    for path in TEST_SETS:
        text = raw_text(path.read_text(encoding="utf-8"), limit=None if "pdtc" not in path.name else 400)
        assert our_tokenize(tokenizer, text, options) == original_tokenize(tokenizer, text, options), path.name


INVALID_CONLLU = [
    "1\ta\n",
    "1\ta\t_\t_\t_\t_\t0\troot\t_\n",
    "2\ta\t_\t_\t_\t_\t0\troot\t_\t_\n",
    "1\ta\t_\t_\t_\t_\t5\troot\t_\t_\n",
    "1\ta\t_\t_\t_\t_\t-1\troot\t_\t_\n",
    "1-3\tab\t_\t_\t_\t_\t_\t_\t_\t_\n1\ta\t_\t_\t_\t_\t_\t_\t_\t_\n",
    "1\ta b\t_\tNO UN\t_\t_\t_\t_\t_\t_\n",
    "1\t\t_\t_\t_\t_\t_\t_\t_\t_\n",
    "1.2\tx\t_\t_\t_\t_\t_\t_\t_\t_\n",
    "1\tx\t_\t_\t_\t_\t99999999999\t_\t_\t_\n",
]

VALID_CONLLU = [
    "",
    "# only comment\n",
    "# c1\n\n# c2\n1\ta\t_\t_\t_\t_\t_\t_\t_\t_\n# inner\n2\tb c\tb c\t_\t_\t_\t1\tdep\t_\tSpaceAfter=No\n\n\n",
    "1-2\tab\t_\t_\t_\tTypo=Yes\t_\t_\t_\tX=1\n1\ta\t_\t_\t_\t_\t_\t_\t_\t_\n2\tb\t_\t_\t_\t_\t_\t_\t_\t_\n"
    "2.1\te\t_\t_\t_\t_\t_\t_\t1:dep\t_\n0.1\tz\tz\t_\t_\t_\t_\t_\t_\t_\n",
    "1\ta\t_\t_\t_\t_\t +1 \t_\t_\t_\r\n\r\n1\tb\t_\t_\t_\t_\t_\t_\t_\t_\rx\n",
]


@pytest.mark.parametrize("text", VALID_CONLLU + INVALID_CONLLU)
def test_conllu_small(text):
    reader = udpipe.InputFormat.newConlluInputFormat()
    try:
        expected = original_write(original_read(reader, text))
    except ValueError as error:
        with pytest.raises(ValueError):
            read_conllu(text)
        print("both fail:", error)
        return
    assert read_conllu(text).write_conllu() == expected


@pytest.mark.parametrize("path", TEST_SETS, ids=lambda p: p.name)
def test_conllu_ud_test_sets(path):
    text = path.read_text(encoding="utf-8")
    reader = udpipe.InputFormat.newConlluInputFormat()
    assert read_conllu(text).write_conllu() == original_write(original_read(reader, text))
