"""The Rust core against the original UDPipe 2 code (`udpipe2_dataset.py`) as oracle.

Needs the UDPipe 2 sources (env UDPIPE2_SOURCE, default ../udpipe next to this
repository), numpy (dev extra), a converted model and the UD test sets
(models/converted/, reference/ud-2.17/). Missing pieces skip the tests.
"""

import io
import json
import math
import os
import random
import sys
from pathlib import Path

import pytest
import torch

from rustypipe import decoding
from rustypipe.core import Document, Vocabulary, apply_lemma_rule, decode_heads, to_buffer, to_tensor

ROOT = Path(__file__).resolve().parents[1]
UDPIPE2_SOURCE = Path(os.environ.get("UDPIPE2_SOURCE", ROOT.parent / "udpipe"))
MODEL = ROOT / "models" / "converted" / "cs_all-ud-2.17-251125"
TEST_SETS = sorted((ROOT / "reference" / "ud-2.17").glob("*.conllu"))
SMALL_TEST_SETS = [path for path in TEST_SETS if path.stat().st_size < 5_000_000]
FACTOR_NAMES = ["FORMS", "LEMMAS", "UPOS", "XPOS", "FEATS", "HEAD", "DEPREL", "DEPS", "MISC"]
BATCH_SIZE = 32

if not (UDPIPE2_SOURCE / "udpipe2_dataset.py").exists():
    pytest.skip(f"UDPipe 2 sources not found in {UDPIPE2_SOURCE}", allow_module_level=True)
np = pytest.importorskip("numpy")
sys.path.insert(0, str(UDPIPE2_SOURCE))
from udpipe2_dataset import UDPipe2Dataset  # noqa: E402

needs_model = pytest.mark.skipif(not (MODEL / "mappings.json").exists(), reason="converted model missing")


@pytest.fixture(scope="module")
def mappings():
    with open(MODEL / "mappings.json", encoding="utf-8") as mappings_file:
        return json.load(mappings_file)


@pytest.fixture(scope="module")
def vocabulary():
    return Vocabulary.from_file(str(MODEL / "mappings.json"))


@pytest.fixture(scope="module")
def train(mappings):
    """The original's `train` object (normally unpickled from mappings.pickle)."""
    train = UDPipe2Dataset.__new__(UDPipe2Dataset)
    train._factors = []
    for name in FACTOR_NAMES:
        factor = UDPipe2Dataset._Factor(name == "FORMS", name == "FORMS")
        factor.words = mappings["factors"][name]["words"]
        factor.words_map = {word: i for i, word in enumerate(factor.words)}
        if factor.characters:
            factor.alphabet = mappings["factors"][name]["alphabet"]
            factor.alphabet_map = {c: i for i, c in enumerate(factor.alphabet)}
        train._factors.append(factor)
    train._lr_allow_copy = True  # only affects the gold LEMMAS ids, which prediction ignores
    train._variant_map = {variant: i for i, variant in enumerate(mappings["variants"])}
    train._embeddings_size = 0
    return train


def original_dataset(text, train, variant=None):
    return UDPipe2Dataset(text=text, train=train, shuffle_batches=False, override_variant=variant)


def original_write(dataset, overrides_per_sentence):
    output = io.StringIO()
    for i, overrides in enumerate(overrides_per_sentence):
        dataset.write_sentence(output, i, overrides)
    return output.getvalue()


# Unusual but valid input: CR line ends, comments inside and after sentences, Python
# whitespace (\x1c) and Unicode digits (Arabic-Indic) in extras, forms "<unk>"/"<root>",
# a 70-character form, characters outside the alphabet, an empty comment block at the end.
TRICKY = (
    "# variant = cs_fictree\r\n# sent_id = a\n1\t<unk>\t_\t_\t_\t_\t_\t_\t_\t_\n"
    "١-٢\tab\t_\t_\t_\t_\t_\t_\t_\t_\n2\t<root>\t_\t_\t_\t_\t_\t_\t_\tx\r\r\n"
    "# inside\n3\t" + "ž" * 70 + "\t_\t_\t_\t_\t_\t_\t_\t_\n\n"
    "#\x1cvariant=\x1fcs_cac\n1\t☃\U0001F600Ωmega\t_\t_\t_\t_\t_\t_\t_\t_\n# after\n\n\n# lost\n"
)


def corpora():
    yield "tricky", TRICKY
    for path in SMALL_TEST_SETS:
        yield path.name, path.read_text(encoding="utf-8")


@needs_model
@pytest.mark.parametrize("name,text", list(corpora()), ids=lambda value: value if len(value) < 40 else "")
def test_round_trip_without_overrides(name, text, train, vocabulary):
    dataset = original_dataset(text, train)
    document = Document.from_conllu(text)
    assert len(document) == len(dataset.sentence_lens)
    assert document.sentence_lens() == dataset.sentence_lens.tolist()
    assert document.write(vocabulary, 0, len(document)) == original_write(dataset, [None] * len(document))


@needs_model
@pytest.mark.parametrize("name,text", list(corpora()), ids=lambda value: value if len(value) < 40 else "")
def test_write_with_random_overrides(name, text, train, mappings, vocabulary):
    generator = np.random.default_rng(len(text))
    dataset = original_dataset(text, train)
    document = Document.from_conllu(text)
    lens = dataset.sentence_lens.tolist()
    sizes = {f: len(mappings["factors"][FACTOR_NAMES[f]]["words"]) for f in (1, 2, 3, 4, 6)}

    our_output, original_overrides = [], []
    for start in range(0, len(lens), BATCH_SIZE):
        end = min(start + BATCH_SIZE, len(lens))
        width = max(lens[start:end])
        arrays = {f: generator.integers(0, size, (end - start, width)) for f, size in sizes.items()}
        arrays[5] = generator.integers(-1, width + 1, (end - start, width))
        for i in range(end - start):
            overrides = [None] * 9
            for f, array in arrays.items():
                overrides[f] = array[i]
            original_overrides.append(overrides)
        buffers = {FACTOR_NAMES[f]: to_buffer(torch.tensor(array), torch.int64) for f, array in arrays.items()}
        our_output.append(document.write(vocabulary, start, end, buffers))
    assert "".join(our_output) == original_write(dataset, original_overrides)


@needs_model
@pytest.mark.parametrize("variant", [None, "cs_cac", "unknown"])
@pytest.mark.parametrize("name,text", list(corpora()), ids=lambda value: value if len(value) < 40 else "")
def test_batches(name, text, variant, train, vocabulary):
    dataset = original_dataset(text, train, variant)
    document = Document.from_conllu(text)
    for start in range(0, len(document), BATCH_SIZE):
        end = min(start + BATCH_SIZE, len(document))
        lens, word_ids, charseq_ids, charseqs, charseq_lens = dataset.next_batch(BATCH_SIZE)
        ours = {key: to_tensor(value) for key, value in document.batch(vocabulary, start, end, variant).items()}
        assert ours["sentence_lens"].tolist() == lens.tolist()
        assert ours["word_ids"].tolist() == word_ids[0].tolist()
        assert ours["variants"].tolist() == word_ids[UDPipe2Dataset.VARIANT].tolist()
        assert ours["charseq_ids"].tolist() == charseq_ids[0].tolist()
        assert ours["charseqs"].tolist() == charseqs[0].tolist()
        assert ours["charseq_lens"].tolist() == charseq_lens[0].tolist()
    assert dataset.epoch_finished()


def original_lemma(form, rule):
    try:
        return UDPipe2Dataset._apply_lemma_rule(form, rule)
    except Exception:
        return None


EDGE_FORMS = ["", "a", "A", "ß", "İstanbul", "ΟΔΟΣ", "Σ", "ǅ", "ﬁ", "123", "x" * 70, "\U0001F600", "Ǆungla"]


@needs_model
def test_lemma_rules_of_the_model(mappings):
    rules = mappings["factors"]["LEMMAS"]["words"][3:]
    forms = sorted({line.split("\t")[1] for path in SMALL_TEST_SETS
                    for line in path.read_text(encoding="utf-8").split("\n") if line[:1].isdigit() and "\t" in line})
    generator = random.Random(1)
    checked = 0
    for rule in rules:
        for form in EDGE_FORMS + generator.sample(forms, 50):
            assert apply_lemma_rule(form, rule) == original_lemma(form, rule), (form, rule)
            checked += 1
    for form in forms:
        for rule in generator.sample(rules, 3):
            assert apply_lemma_rule(form, rule) == original_lemma(form, rule), (form, rule)
            checked += 1
    assert checked > 50_000


def test_lemma_rules_fuzzed():
    generator = random.Random(2)
    alphabet = ["→", "-", "+", "¦", ";", "a", "d", "↑", "↓", "0", "1", "2", "-1", "x", "Σ", "ß", "_", " "]
    for _ in range(200_000):
        rule = "".join(generator.choice(alphabet) for _ in range(generator.randint(0, 12)))
        form = generator.choice(EDGE_FORMS + ["Praze", "dělali", "AbC"])
        assert apply_lemma_rule(form, rule) == original_lemma(form, rule), (form, rule)


@pytest.mark.parametrize("single_root", [False, True])
def test_decode_heads_matches_python(single_root):
    generator = torch.Generator().manual_seed(3)
    for trial in range(300):
        batch, rows = 4, int(torch.randint(1, 30, (1,), generator=generator))
        logs = torch.randn(batch, rows, rows + 1, generator=generator).log_softmax(-1)
        if trial % 3 == 0:  # create ties
            logs = (logs * 2).round() / 2
        lens = [int(x) for x in torch.randint(1, rows + 1, (batch,), generator=generator)]
        lens[0] = rows
        heads = to_tensor(decode_heads(to_buffer(logs, torch.float64), lens, single_root))
        assert list(heads.shape) == [batch, rows]
        for i, length in enumerate(lens):
            assert heads[i, :length].tolist() == decoding.decode_heads(logs[i], length, single_root)
            assert heads[i, length:].eq(0).all()


def test_decode_heads_rejects_bad_shapes():
    logs = to_buffer(torch.zeros(2, 3, 4), torch.float64)
    with pytest.raises(ValueError):
        decode_heads(logs, [1], True)
    with pytest.raises(ValueError):
        decode_heads(logs, [4, 1], True)
    assert not math.isnan(to_tensor(decode_heads(logs, [3, 0], False)).sum())
