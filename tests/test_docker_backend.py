"""The Docker backend (rustypipe.docker) with a fake `docker` executable: mounts, arguments and
result delivery, without Docker. The real image is checked end-to-end by hand on Windows."""

import json
import os
import stat
import sys
import textwrap

import pytest

import rustypipe
from rustypipe import docker as rp_docker

# Fake docker: `info` and `image inspect` succeed; `run` logs its arguments and writes, for each
# input the CLI would annotate, "<stem>.conllu" with a recognisable content into the /out mount.
FAKE_DOCKER = textwrap.dedent("""\
    #!{python}
    import json, os, sys
    args = sys.argv[1:]
    if args[0] == "info":
        print(os.environ.get("FAKE_OSTYPE", "linux")); sys.exit(0)
    if args[:2] == ["image", "inspect"]:
        sys.exit(int(os.environ.get("FAKE_NO_IMAGE", "0")))
    assert args[0] == "run", args
    with open(os.environ["FAKE_LOG"], "a", encoding="utf-8") as log:
        log.write(json.dumps(args) + "\\n")
    mounts = {{}}
    i = 1
    while args[i].startswith("--"):
        if args[i] == "--mount":
            spec = dict(part.split("=", 1) if "=" in part else (part, True) for part in args[i + 1].split(","))
            mounts[spec["dst"]] = spec
            i += 2
        else:
            i += 1
    image, command = args[i], args[i + 1:]
    if os.environ.get("FAKE_FAIL"):
        print("model loading failed", file=sys.stderr); sys.exit(3)
    def host(path):
        top = "/" + path.split("/")[1]
        return mounts[top]["src"] + path[len(top):]
    source, output = command[1], command[command.index("-o") + 1]
    if os.path.isdir(host(source)):
        suffix = ".txt" if "--input" in command and command[command.index("--input") + 1] == "text" else ".conllu"
        names = sorted(n for n in os.listdir(host(source))
                       if n.endswith(suffix) and os.path.isfile(os.path.join(host(source), n)))
        outputs = [(os.path.join(host(source), n), os.path.join(host(output), n[:-len(suffix)] + ".conllu"))
                   for n in names]
    else:
        outputs = [(host(source), host(output))]
    for src, dst in outputs:
        with open(src, encoding="utf-8-sig", newline="") as f:
            data = f.read()
        with open(dst, "w", encoding="utf-8", newline="\\n") as f:
            f.write("# fake " + image + "\\n" + data)
        print(dst.replace(mounts["/out"]["src"], "/out"), file=sys.stderr)
""")


@pytest.fixture
def fake_docker(tmp_path, monkeypatch):
    script = tmp_path / "docker"
    script.write_text(FAKE_DOCKER.format(python=sys.executable), encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    log = tmp_path / "docker-calls.jsonl"
    monkeypatch.setenv("RUSTYPIPE_DOCKER", str(script))
    monkeypatch.setenv("FAKE_LOG", str(log))
    monkeypatch.delenv("RUSTYPIPE_IMAGE", raising=False)
    monkeypatch.delenv("RUSTYPIPE_DOCKER_VOLUME", raising=False)

    def calls():
        return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()] if log.exists() else []
    return calls


pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="the fake docker is a script with a shebang")


def mounts_of(call):
    return {spec.split("dst=")[1].split(",")[0]: spec for flag, spec in zip(call, call[1:]) if flag == "--mount"}


def test_text_returns_string(fake_docker):
    text = "Ahoj.\r\nSvěte\n"
    assert rp_docker.annotate(text=text, model="czech") == "# fake rustypipe\n" + text
    (call,) = fake_docker()
    mounts = mounts_of(call)
    assert "type=volume,src=rustypipe-models" in mounts["/models"]
    assert mounts["/in"].endswith(",readonly") and not mounts["/out"].endswith(",readonly")
    command = call[call.index("rustypipe") + 1:]
    assert command == ["annotate", "/in/text.txt", "-m", "czech", "-o", "/out/text.conllu", "--input", "text"]


def test_file_to_file_and_options(fake_docker, tmp_path):
    source = tmp_path / "data" / "clanek.txt"
    source.parent.mkdir()
    source.write_text("Text.", encoding="utf-8")
    target = tmp_path / "out" / "x.conllu"
    result = rp_docker.annotate(source, model="czech", output=target, tokenizer="presegmented", tagger=False,
                                workers=2, threads=3, download=False, models_dir=tmp_path / "models")
    assert result == str(target) and target.read_text(encoding="utf-8") == "# fake rustypipe\nText."
    (call,) = fake_docker()
    command = call[call.index("rustypipe") + 1:]
    assert command[:6] == ["annotate", "/in/clanek.txt", "-m", "czech", "-o", "/out/clanek.conllu"]
    for option in (["--tokenizer", "presegmented"], ["--no-tagger"], ["--workers", "2"], ["--threads", "3"],
                   ["--no-download"]):
        assert any(command[i:i + len(option)] == option for i in range(len(command)))
    assert "--no-parser" not in command
    assert mounts_of(call)["/models"].startswith(f"type=bind,src={tmp_path / 'models'},")


def test_folder_to_folder(fake_docker, tmp_path):
    texts = tmp_path / "texts"
    texts.mkdir()
    for name in ("b.txt", "a.txt", "notes.md"):
        (texts / name).write_text(name, encoding="utf-8")
    (texts / "sub.txt").mkdir()
    out = tmp_path / "annotated"
    result = rp_docker.annotate(texts, model="czech", output=out)
    assert result == [str(out / "a.conllu"), str(out / "b.conllu")]
    assert (out / "b.conllu").read_text(encoding="utf-8") == "# fake rustypipe\nb.txt"
    # Without output: a dict, as the native API.
    assert rp_docker.annotate(texts, model="czech") == {str(texts / "a.txt"): "# fake rustypipe\na.txt",
                                                       str(texts / "b.txt"): "# fake rustypipe\nb.txt"}


def test_list_of_files(fake_docker, tmp_path):
    (tmp_path / "one").mkdir()
    (tmp_path / "two").mkdir()
    b, a = tmp_path / "one" / "b.txt", tmp_path / "two" / "a.txt"
    b.write_bytes("﻿x\r\ny".encode("utf-8"))  # copied unchanged: BOM and CRLF are handled in the container
    a.write_text("z", encoding="utf-8")
    out = tmp_path / "out"
    assert rp_docker.annotate([b, a], model="czech", output=out) == [str(out / "b.conllu"), str(out / "a.conllu")]
    assert (out / "b.conllu").read_bytes() == "# fake rustypipe\nx\r\ny".encode("utf-8")
    (call,) = fake_docker()
    assert call[call.index("rustypipe") + 1:][:2] == ["annotate", "/in"]


def test_refuses_to_overwrite_input(fake_docker, tmp_path):
    source = tmp_path / "x.conllu"
    source.write_text("1\tx\n", encoding="utf-8")
    with pytest.raises(ValueError, match="overwrite"):
        rp_docker.annotate(source, model="czech", input="conllu", output=source)
    assert fake_docker() == []


def test_errors(fake_docker, tmp_path, monkeypatch):
    with pytest.raises(ValueError):
        rp_docker.annotate(text="x", model="no-such-model")
    with pytest.raises(ValueError, match="model name"):
        rp_docker.annotate(text="x", model=object())
    monkeypatch.setenv("FAKE_FAIL", "1")
    with pytest.raises(rp_docker.DockerError, match="exit code 3"):
        rp_docker.annotate(text="x", model="czech")
    monkeypatch.delenv("FAKE_FAIL")
    monkeypatch.setenv("FAKE_NO_IMAGE", "1")
    with pytest.raises(rp_docker.DockerError, match="docker build -t rustypipe"):
        rp_docker.annotate(text="x", model="czech")
    monkeypatch.delenv("FAKE_NO_IMAGE")
    monkeypatch.setenv("FAKE_OSTYPE", "windows")
    with pytest.raises(rp_docker.DockerError, match="Linux containers"):
        rp_docker.annotate(text="x", model="czech")
    monkeypatch.setenv("RUSTYPIPE_DOCKER", str(tmp_path / "missing-docker"))
    with pytest.raises(rp_docker.DockerError, match="could not be started"):
        rp_docker.annotate(text="x", model="czech")


def test_backend_selection(fake_docker, monkeypatch):
    monkeypatch.setattr(rustypipe, "_backend", None)
    monkeypatch.setenv("RUSTYPIPE_BACKEND", "docker")
    assert rustypipe.backend() == "docker"
    assert rustypipe.annotate(text="Ahoj.", model="czech") == "# fake rustypipe\nAhoj."
    with pytest.raises(ImportError, match="native core"):
        rustypipe.Pipeline
    monkeypatch.setattr(rustypipe, "_backend", None)
    monkeypatch.setenv("RUSTYPIPE_BACKEND", "auto")
    assert rustypipe.backend() == "native"  # the core is built in this environment
    monkeypatch.setattr(rustypipe, "_backend", None)
    monkeypatch.setenv("RUSTYPIPE_BACKEND", "bogus")
    with pytest.raises(ValueError):
        rustypipe.backend()


def test_to_sud(fake_docker, tmp_path):
    rules = tmp_path / "rules"
    rules.mkdir()
    assert rp_docker.to_sud(text="x", threads=2, rules_dir=rules, download=False) == "# fake rustypipe\nx"
    (call,) = fake_docker()
    command = call[call.index("rustypipe") + 1:]
    assert command == ["sud", "/in/text.conllu", "-o", "/out/text.conllu", "--threads", "2", "--no-download",
                       "--rules-dir", "/opt/rustypipe/sud-rules"]
    assert mounts_of(call)["/opt/rustypipe/sud-rules"].endswith(",readonly")


def test_annotate_sud(fake_docker):
    rp_docker.annotate(text="x", model="czech", sud=True)
    (call,) = fake_docker()
    assert "--sud" in call
    with pytest.raises(ValueError):
        rp_docker.annotate(text="x", model="czech", sud=True, parser=False)
