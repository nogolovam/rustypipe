"""The user-facing API: model names (vs the UDPipe 2 server's own code), input/output handling,
default parallelism, the command line, and one end-to-end run with the local Czech model."""

import ast
import os
import sys
import types
from pathlib import Path

import pytest
import torch

import rustypipe
from rustypipe import Pipeline, annotate
from rustypipe.__main__ import main
from rustypipe.models import catalog, expand_names, resolve
from rustypipe.pipeline import GIB, _main_not_reimported, default_parallelism

ROOT = Path(__file__).resolve().parents[1]
UDPIPE2_SOURCE = Path(os.environ.get("UDPIPE2_SOURCE", ROOT.parent / "udpipe"))
MODELS_DIR = ROOT / "models"
MODEL = MODELS_DIR / "converted" / "cs_all-ud-2.17-251125"
EMBEDDINGS = MODELS_DIR / "hf"


# Model names.

def _server_models(models_txt):
    """Run the server's own `Models.__init__` (udpipe2_server.py) on a MODELS.txt, with stub models."""
    source = (UDPIPE2_SOURCE / "udpipe2_server.py").read_text(encoding="utf-8")
    models_class = next(node for node in ast.parse(source).body if isinstance(node, ast.ClassDef) and node.name == "Models")
    init = next(node for node in models_class.body if isinstance(node, ast.FunctionDef) and node.name == "__init__")
    namespace = {}
    exec(compile(ast.Module(body=[init], type_ignores=[]), "udpipe2_server.py", "exec"), namespace)

    class Model:
        class Network:
            def __init__(self, path, server_args):
                pass

        def __init__(self, names, path, network, variant, acknowledgements, server_args):
            self.names, self.path, self.variant = names, path, variant

    # The server gets the list as shell words (models_list.sh output).
    server_args = types.SimpleNamespace(default_model="czech", models=models_txt.split())
    server = types.SimpleNamespace(Model=Model)
    namespace["__init__"](server, server_args)
    return server


@pytest.mark.skipif(not (UDPIPE2_SOURCE / "udpipe2_server.py").exists(), reason="UDPipe 2 sources not found")
def test_names_resolve_as_in_the_server():
    from importlib.resources import files
    text = files("rustypipe").joinpath("data", "udpipe2-ud-2.17-251125.MODELS.txt").read_text("utf-8")
    server = _server_models(text)
    models, by_name = catalog()
    assert [(m.names, m.path, m.variant) for m in server.models_list] == \
        [(list(m.names), m.file, m.variant) for m in models]
    assert {name: model.names[0] for name, model in server.models_by_names.items()} == \
        {name: model.name for name, model in by_name.items()}
    assert len(by_name) > 600


def test_shipped_models_list_matches_the_release():
    release = MODELS_DIR / "udpipe2-ud-2.17-251125" / "MODELS.txt"
    if not release.exists():
        pytest.skip("the original MODELS.txt is not in models/")
    from importlib.resources import files
    assert files("rustypipe").joinpath("data", "udpipe2-ud-2.17-251125.MODELS.txt").read_bytes() == release.read_bytes()


@pytest.mark.parametrize("name, expected, file, variant", [
    ("czech", "czech-pdtc-ud-2.17-251125", "cs_all-ud-2.17-251125.model", "cs_pdtc"),
    ("cs", "czech-pdtc-ud-2.17-251125", "cs_all-ud-2.17-251125.model", "cs_pdtc"),
    ("ces", "czech-pdtc-ud-2.17-251125", "cs_all-ud-2.17-251125.model", "cs_pdtc"),
    ("czech-cac", "czech-cac-ud-2.17-251125", "cs_all-ud-2.17-251125.model", "cs_cac"),
    ("cs_fictree-ud-2.17", "czech-fictree-ud-2.17-251125", "cs_all-ud-2.17-251125.model", "cs_fictree"),
    ("czech-pdtc-ud-2.17-251125", "czech-pdtc-ud-2.17-251125", "cs_all-ud-2.17-251125.model", "cs_pdtc"),
    ("english", "english-ewt-ud-2.17-251125", "en_all-ud-2.17-251125.model", "en_ewt"),
    ("en", "english-ewt-ud-2.17-251125", "en_all-ud-2.17-251125.model", "en_ewt"),
])
def test_resolve(name, expected, file, variant):
    info = resolve(name)
    assert (info.name, info.file, info.variant) == (expected, file, variant)


def test_resolve_german():
    # The first German line of MODELS.txt wins, as in the server.
    first = next(model for model in catalog()[0] if model.name.startswith("german-"))
    assert resolve("german") is first and resolve("de") is first


def test_resolve_unknown():
    with pytest.raises(ValueError, match="does not exist.*Did you mean.*czech"):
        resolve("czeck")
    with pytest.raises(ValueError):
        resolve("Czech")  # names are case-sensitive, as in the server


def test_expand_names():
    assert expand_names("czech-cac-ud-2.17-251125:cs_cac-ud-2.17-251125") == [
        "czech-cac-ud-2.17-251125", "czech-cac-ud-2.17", "czech-cac-ud", "czech-cac", "czech",
        "cs_cac-ud-2.17-251125", "cs_cac-ud-2.17", "cs_cac-ud", "cs_cac"]


# Parallelism defaults.

def test_default_parallelism():
    assert default_parallelism(cpus=16, memory=13 * GIB) == (4, 4)  # the measured best on 8 cores/16 threads
    assert default_parallelism(cpus=16, memory=3.5 * GIB) == (2, 8)  # memory-bound
    assert default_parallelism(cpus=16, memory=GIB) == (1, 16)
    assert default_parallelism(input_size=5_000, cpus=16, memory=13 * GIB) == (1, 16)  # small input
    assert default_parallelism(cpus=4, memory=13 * GIB) == (1, 4)
    assert default_parallelism(cpus=1, memory=13 * GIB) == (1, 1)


def test_main_not_reimported_restores_main():
    main_module = sys.modules["__main__"]
    before = (main_module.__dict__.get("__file__"), main_module.__spec__)
    with _main_not_reimported():
        assert "__file__" not in main_module.__dict__ and main_module.__spec__ is None
    assert (main_module.__dict__.get("__file__"), main_module.__spec__) == before


# Input/output handling, with a stand-in pipeline.

class FakePipeline(Pipeline):
    """Splits the input into "batches" by lines; annotation upper-cases them."""

    def __init__(self, workers=1):
        self.name, self.workers, self.pool, self.calls = "fake-model", workers, None, []

    def prepare(self, data, tokenizer=None, timings=None):
        return [f"{tokenizer!r}:{line}\n" for line in data.split("\n") if line]

    def annotate_batches(self, batches, tagger=True, parser=True, timings=None):
        self.calls.append(len(batches))
        return [batch.upper() if tagger else batch for batch in batches]


HEADER = (f"# generator = rustypipe {rustypipe.__version__}, https://github.com/nogolovam/rustypipe\n"
          "# udpipe_model = fake-model\n"
          "# udpipe_model_licence = CC BY-NC-SA\n")


def test_text_in_string_out():
    assert annotate(text="a\nb", model=FakePipeline()) == HEADER + "'':A\n'':B\n"
    assert annotate(text="a", model=FakePipeline(), tagger=False, tokenizer="presegmented") == \
        HEADER + "'presegmented':a\n"
    assert annotate(text="a", model=FakePipeline(), input="conllu") == HEADER + "NONE:A\n"


def test_file_in_file_out(tmp_path):
    source = tmp_path / "in.txt"
    source.write_bytes("﻿jedna\r\ndvě".encode("utf-8"))  # BOM dropped, CRLF kept (as the official client)
    assert annotate(source, model=FakePipeline()) == HEADER + "'':JEDNA\r\n'':DVĚ\n"
    target = tmp_path / "sub" / "out.conllu"
    assert annotate(str(source), model=FakePipeline(), output=str(target)) == str(target)
    assert target.read_bytes() == (HEADER + "'':JEDNA\r\n'':DVĚ\n").encode("utf-8")
    # An existing folder as output: <name>.conllu in it.
    assert annotate(source, model=FakePipeline(), output=tmp_path) == os.path.join(tmp_path, "in.conllu")
    assert (tmp_path / "in.conllu").exists()


def test_folder(tmp_path):
    texts = tmp_path / "texts"
    texts.mkdir()
    for name, content in [("b.txt", "x\ny"), ("a.txt", "z"), ("c.conllu", "w"), ("d.TXT.bak", "v")]:
        (texts / name).write_text(content, encoding="utf-8", newline="\n")
    (texts / "sub.txt").mkdir()  # folders are skipped
    result = annotate(texts, model=FakePipeline())
    assert result == {str(texts / "a.txt"): HEADER + "'':Z\n", str(texts / "b.txt"): HEADER + "'':X\n'':Y\n"}
    assert list(result) == sorted(result)

    written = annotate(str(texts), model=FakePipeline(), output=str(tmp_path / "out"))
    assert written == [str(tmp_path / "out" / "a.conllu"), str(tmp_path / "out" / "b.conllu")]
    assert (tmp_path / "out" / "b.conllu").read_text(encoding="utf-8") == HEADER + "'':X\n'':Y\n"

    assert annotate(texts, model=FakePipeline(), input="conllu") == {str(texts / "c.conllu"): HEADER + "NONE:W\n"}
    with pytest.raises(ValueError, match="overwrite"):
        annotate(texts, model=FakePipeline(), input="conllu", output=texts)
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError, match="No \\*.conllu"):
        annotate(tmp_path / "empty", model=FakePipeline(), input="conllu", output=tmp_path / "x")


def test_list_of_files(tmp_path):
    (tmp_path / "one").mkdir()
    (tmp_path / "two").mkdir()
    b, a = tmp_path / "one" / "b.txt", tmp_path / "two" / "a.txt"
    b.write_text("x\ny", encoding="utf-8", newline="\n")
    a.write_text("z", encoding="utf-8", newline="\n")
    # Order as given (not sorted); results per file as for a folder.
    assert annotate([b, str(a)], model=FakePipeline()) == {str(b): HEADER + "'':X\n'':Y\n", str(a): HEADER + "'':Z\n"}
    assert annotate([b], model=FakePipeline(), output=tmp_path / "out") == [str(tmp_path / "out" / "b.conllu")]
    (tmp_path / "two" / "b.txt").write_text("q", encoding="utf-8", newline="\n")
    with pytest.raises(ValueError, match="same name"):
        annotate([b, tmp_path / "two" / "b.txt"], model=FakePipeline())
    with pytest.raises(FileNotFoundError):
        annotate([b, tmp_path / "missing.txt"], model=FakePipeline())
    with pytest.raises(ValueError, match="empty"):
        annotate([], model=FakePipeline())
    with pytest.raises(ValueError, match="must be a folder"):
        annotate([b], model=FakePipeline(), output=a)


def test_folder_batches_grouped_across_files(tmp_path):
    for i in range(10):
        (tmp_path / f"{i}.txt").write_text("\n".join(f"s{i}-{j}" for j in range(i + 1)), encoding="utf-8", newline="\n")
    pipeline = FakePipeline(workers=2)
    result = annotate(tmp_path, model=pipeline)
    for i in range(10):
        assert result[str(tmp_path / f"{i}.txt")] == HEADER + "".join(f"'':S{i}-{j}\n" for j in range(i + 1))
    assert len(pipeline.calls) < 10 and sum(pipeline.calls) == 55  # several files per annotate_batches call


def test_argument_errors(tmp_path):
    with pytest.raises(ValueError, match="exactly one"):
        annotate(model=FakePipeline())
    with pytest.raises(ValueError, match="exactly one"):
        annotate(tmp_path, text="x", model=FakePipeline())
    with pytest.raises(ValueError, match="input format"):
        annotate(text="x", input="vertical", model=FakePipeline())
    with pytest.raises(ValueError, match="Tokenizer options"):
        annotate(text="x", input="conllu", tokenizer="presegmented", model=FakePipeline())
    with pytest.raises(FileNotFoundError):
        annotate(tmp_path / "missing.txt", model=FakePipeline())
    with pytest.raises(ValueError, match="does not exist"):
        annotate(text="x", model="czeck")


def test_cli_models(capsys):
    assert main(["models", "czech-c"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert [line.split("\t")[0] for line in lines] == ["czech-cac-ud-2.17-251125", "czech-cltt-ud-2.17-251125"]
    assert main(["annotate", "-", "--model", "czeck"]) == 1


def test_missing_model_without_download(tmp_path):
    with pytest.raises(FileNotFoundError, match="downloading is disabled"):
        annotate(text="x", model="cs", models_dir=tmp_path, download=False)


# End to end with the local Czech model.

TEXT = ("Děti pily mléko a v neděli 12. 3. 2023 šly do ZOO.\n"
        "Viz https://www.example.com/a?b=c, nebo napište na jan.novak@example.cz!\n\n"
        "Druhý odstavec. Má dvě věty.")

needs_model = pytest.mark.skipif(not (MODEL / "weights.safetensors").exists(), reason="converted model missing")


@pytest.fixture(scope="module")
def reference_pipeline():
    with Pipeline(str(MODEL), str(EMBEDDINGS), "cs_cac", "czech-cac-ud-2.17-251125", threads=4) as pipeline:
        yield pipeline


@needs_model
def test_end_to_end(reference_pipeline, tmp_path):
    expected = reference_pipeline.process(TEXT, tokenizer="")
    assert "# udpipe_model = czech-cac-ud-2.17-251125" in expected and "\tmléko\t" in expected
    # A model name resolved in a models directory with the cache layout (this repository's models/).
    assert annotate(text=TEXT, model="czech-cac", models_dir=MODELS_DIR, download=False, workers=1, threads=4) == expected
    # Explicit paths; a file; a loaded pipeline reused for a folder.
    source = tmp_path / "in.txt"
    source.write_text(TEXT, encoding="utf-8", newline="\n")
    assert annotate(source, model="czech-cac", model_path=MODEL, embeddings_path=EMBEDDINGS, download=False,
                    workers=1, threads=4) == expected
    (tmp_path / "second.txt").write_text("Jen jedna věta", encoding="utf-8", newline="\n")
    result = annotate(tmp_path, model=reference_pipeline, output=tmp_path / "out")
    assert Path(result[0]).read_text(encoding="utf-8") == expected
    assert Path(result[1]).read_text(encoding="utf-8") == reference_pipeline.process("Jen jedna věta", tokenizer="")
    # CoNLL-U input, tagger only.
    assert annotate(text=expected, input="conllu", parser=False, model=reference_pipeline) == \
        reference_pipeline.process(expected, parser=False)


@needs_model
@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
def test_gpu_workers_share_one_model():
    text = "\n\n".join([TEXT] * 30)  # several server batches of 32 sentences
    args = (str(MODEL), str(EMBEDDINGS), "cs_cac", "czech-cac-ud-2.17-251125")
    with Pipeline(*args, device="cuda") as single, Pipeline(*args, device="cuda", workers=3) as threaded:
        assert threaded.model is not None and threaded.pool is not None
        assert threaded.process(text, tokenizer="") == single.process(text, tokenizer="")
