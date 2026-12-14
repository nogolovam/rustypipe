"""`annotate()` through the rustypipe Docker image, for systems where the native core cannot run.

On Windows with Smart App Control, the Rust extension (unsigned native code) is blocked. This
backend needs neither the extension nor torch: it runs `python -m rustypipe annotate` in the
Linux image (built with `docker build -t rustypipe .` from the repository) and exchanges files
through bind mounts. The output is that of the image, i.e. of the verified Linux build.

Input files and folders are mounted read-only; the container writes into a temporary folder, and
the results are written to their targets here, with the same names and checks as the native API
(`api._output_paths`). Models live in the named volume `rustypipe-models` (fast; the first use of
a model downloads and converts it there), or in a host folder given as `models_dir`.

Settings (environment): RUSTYPIPE_DOCKER (the docker executable), RUSTYPIPE_IMAGE (default
"rustypipe"), RUSTYPIPE_DOCKER_VOLUME (default "rustypipe-models").
"""

import collections
import os
import shutil
import subprocess
import sys
import tempfile

from .api import INPUT_SUFFIXES, OUTPUT_SUFFIX, _output_paths, input_files, write_output

DEFAULT_IMAGE = "rustypipe"
DEFAULT_VOLUME = "rustypipe-models"
_WINDOWS_DOCKER = r"C:\Program Files\Docker\Docker\resources\bin\docker.exe"


class DockerError(RuntimeError):
    """Docker is missing, not running, lacks the image, or the annotation in the container failed."""


def docker_executable():
    configured = os.environ.get("RUSTYPIPE_DOCKER")
    if configured:
        return configured
    found = shutil.which("docker")
    if found:
        return found
    if sys.platform == "win32" and os.path.isfile(_WINDOWS_DOCKER):
        return _WINDOWS_DOCKER
    raise DockerError("Docker was not found. Install Docker Desktop (see docs/windows.md) and start it.")


def image_name():
    return os.environ.get("RUSTYPIPE_IMAGE", DEFAULT_IMAGE)


def check_docker():
    """Raise DockerError with a readable message unless Docker runs and has the image."""
    docker = docker_executable()
    try:
        info = subprocess.run([docker, "info", "--format", "{{.OSType}}"], capture_output=True, text=True)
    except OSError as error:
        raise DockerError(f"Docker could not be started ({docker}: {error}). Install Docker Desktop "
                          "(see docs/windows.md) and start it.") from None
    if info.returncode != 0:
        raise DockerError("Docker is installed but not running: start Docker Desktop and wait until it is ready.")
    if info.stdout.strip() != "linux":
        raise DockerError("Docker runs Windows containers; switch Docker Desktop to Linux containers.")
    image = subprocess.run([docker, "image", "inspect", image_name()], capture_output=True, text=True)
    if image.returncode != 0:
        raise DockerError(f"The Docker image {image_name()!r} is missing. Build it once from the rustypipe "
                          f"repository: docker build -t {image_name()} .")
    return docker


def annotate(path=None, *, model, output=None, text=None, input="text", tokenizer="", tagger=True, parser=True,
             workers=None, threads=None, models_dir=None, model_path=None, embeddings_path=None, device="cpu",
             download=True, sud=False):
    """`rustypipe.annotate` (same arguments and results) run in the Docker image."""
    if (path is None) == (text is None):
        raise ValueError("Give exactly one of `path` (a file or folder) and `text`")
    if input not in INPUT_SUFFIXES:
        raise ValueError(f"Unknown input format {input!r}; use 'text' or 'conllu'")
    if input == "conllu" and tokenizer:
        raise ValueError("Tokenizer options apply only to input='text'")
    if not isinstance(model, str):
        raise ValueError("With the Docker backend, `model` must be a model name (a loaded Pipeline needs the "
                         "native core)")
    if device != "cpu":
        raise ValueError("The Docker image runs on the CPU only")
    if sud and not parser:
        raise ValueError("The SUD conversion needs the parser")
    from .models import resolve
    resolve(model)  # an unknown name fails here, before Docker starts

    mounts = []
    options = []
    if input == "text" and tokenizer:
        options += ["--tokenizer", tokenizer]
    if not tagger:
        options.append("--no-tagger")
    if not parser:
        options.append("--no-parser")
    if workers is not None:
        options += ["--workers", str(workers)]
    if threads is not None:
        options += ["--threads", str(threads)]
    if not download:
        options.append("--no-download")
    if sud:
        options.append("--sud")
    if model_path is not None:
        mounts.append((os.path.abspath(model_path), "/opt/rustypipe/model", True))
        options += ["--model-path", "/opt/rustypipe/model"]
    if embeddings_path is not None:
        mounts.append((os.path.abspath(embeddings_path), "/opt/rustypipe/embeddings", True))
        options += ["--embeddings-path", "/opt/rustypipe/embeddings"]

    def command(source, target):
        return ["annotate", source, "-m", model, "-o", target, "--input", input, *options]
    return _in_container(path, text, input, output, models_dir, mounts, command)


def to_sud(path=None, *, text=None, output=None, threads=None, models_dir=None, rules_dir=None, download=True):
    """`rustypipe.to_sud` (same arguments and results) run in the Docker image."""
    if (path is None) == (text is None):
        raise ValueError("Give exactly one of `path` (a file or folder) and `text`")

    mounts = []
    options = []
    if threads is not None:
        options += ["--threads", str(threads)]
    if not download:
        options.append("--no-download")
    if rules_dir is not None:
        mounts.append((os.path.abspath(rules_dir), "/opt/rustypipe/sud-rules", True))
        options += ["--rules-dir", "/opt/rustypipe/sud-rules"]

    def command(source, target):
        return ["sud", source, "-o", target, *options]
    return _in_container(path, text, "conllu", output, models_dir, mounts, command)


def _in_container(path, text, input, output, models_dir, mounts, command):
    """Run `command(container_input, container_output)` on the inputs; deliver the results as the native API."""
    if text is not None:
        jobs, many = [None], False
    else:
        jobs, many = input_files(path, input)
    is_list = isinstance(path, (list, tuple))
    targets = _output_paths(many, jobs, output)
    docker = check_docker()

    with tempfile.TemporaryDirectory(prefix="rustypipe-") as work:
        out_dir = os.path.join(work, "out")
        os.mkdir(out_dir)
        mounts = [(out_dir, "/out", False), *mounts]
        if text is not None:
            in_dir = os.path.join(work, "in")
            os.mkdir(in_dir)
            # Written as read back by the CLI (UTF-8, line ends kept), so the text arrives unchanged.
            with open(os.path.join(in_dir, "text" + INPUT_SUFFIXES[input]), "w", encoding="utf-8",
                      newline="") as file:
                file.write(text)
            mounts.append((in_dir, "/in", True))
            container_path = "/in/text" + INPUT_SUFFIXES[input]
            container_output = "/out/text" + OUTPUT_SUFFIX
        elif is_list:
            # Copied (bytes unchanged) into one folder, processed as a folder: the files may come from
            # several folders, and thousands of names would not fit on a Windows command line.
            in_dir = os.path.join(work, "in")
            os.mkdir(in_dir)
            for file in jobs:
                shutil.copyfile(file, os.path.join(in_dir, _stem(file) + INPUT_SUFFIXES[input]))
            mounts.append((in_dir, "/in", True))
            container_path, container_output = "/in", "/out"
        elif many:
            mounts.append((os.path.abspath(path), "/in", True))
            container_path, container_output = "/in", "/out"
        else:
            mounts.append((os.path.dirname(os.path.abspath(path)), "/in", True))
            container_path = "/in/" + os.path.basename(path)
            container_output = "/out/" + _stem(path) + OUTPUT_SUFFIX

        if models_dir is not None:
            os.makedirs(models_dir, exist_ok=True)
            mounts.append((os.path.abspath(models_dir), "/models", False))

        _run(docker, mounts, command(container_path, container_output))

        # The container wrote <stem>.conllu per input; deliver them as the native API does.
        results = {}
        for job in jobs:
            name = _stem(job) + OUTPUT_SUFFIX if job is not None else "text" + OUTPUT_SUFFIX
            produced = os.path.join(out_dir, name)
            if not os.path.isfile(produced):
                raise DockerError(f"The container produced no output for {job or 'the text'}")
            with open(produced, encoding="utf-8", newline="") as file:
                conllu = file.read()
            if targets is None:
                results[job] = conllu
            else:
                write_output(targets[job], conllu)

    if targets is None:
        return results if many else results[jobs[0]]
    return list(targets.values()) if many else targets[jobs[0]]


def _stem(file):
    return os.path.splitext(os.path.basename(file))[0]


def _run(docker, mounts, command):
    args = [docker, "run", "--rm", "--init"]
    if not any(target == "/models" for _, target, _ in mounts):
        args += ["--mount", f"type=volume,src={os.environ.get('RUSTYPIPE_DOCKER_VOLUME', DEFAULT_VOLUME)},dst=/models"]
    for source, target, readonly in mounts:
        if "," in source:
            raise ValueError(f"Docker cannot mount a path containing a comma: {source}")
        args += ["--mount", f"type=bind,src={source},dst={target}" + (",readonly" if readonly else "")]
    args += [image_name(), *command]
    # The container's messages (model download, licence notice, errors) are shown as they come;
    # the last lines are kept for the error message.
    tail = collections.deque(maxlen=20)
    with subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, encoding="utf-8",
                          errors="replace") as process:
        for line in process.stderr:
            if not line.startswith("/out/"):  # the CLI lists the written files; ours are reported instead
                sys.stderr.write(line)
            tail.append(line)
        returncode = process.wait()
    if returncode != 0:
        raise DockerError(f"Annotation in Docker failed (exit code {returncode}):\n" + "".join(tail))
