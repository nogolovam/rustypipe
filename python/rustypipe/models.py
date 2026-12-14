"""Model names, the model cache, and the one-time download + conversion of models.

Model names resolve exactly as in the UDPipe 2 server (`udpipe2_server.py`, `Models.__init__`):
every line of MODELS.txt has colon-separated names (e.g. `czech-pdtc-ud-2.17-251125:cs_pdtc-ud-2.17-251125:cs:ces:cze`),
each name also stands for all its prefixes ending before a `-` (`czech-pdtc-ud-2.17`, `czech-pdtc`,
`czech`, ...), and the first line using a name wins (so `czech` and `cs` are PDT-C).

The cache directory (`models_dir`; default `$RUSTYPIPE_HOME`, else `~/.cache/rustypipe`) has
the layout of this repository's `models/` directory, which can therefore be used directly:
- `converted/<model>/`: converted models (`cs_all-ud-2.17-251125/`, ...),
- `hf/<owner>--<name>/<revision>/`: the HuggingFace encoders at the pinned revisions,
- `udpipe2-ud-2.17-251125/<model>.model/`: original UDPipe 2 models (optional; used for
  conversion when present, otherwise the needed model is extracted from the LINDAT archive).
"""

import dataclasses
import difflib
import functools
import http.client
import importlib.resources
import os
import shutil
import sys
import tarfile
import time
import urllib.error
import urllib.request

RELEASE = "udpipe2-ud-2.17-251125"
RELEASE_HANDLE = "http://hdl.handle.net/11234/1-6046"
# The release is a single archive in the LINDAT/CLARIN repository (no per-model files); gzip is not
# seekable, so a model is extracted while streaming the archive, stopping right after the model.
# The archive is ordered alphabetically by model file name.
ARCHIVE_URL = "https://lindat.mff.cuni.cz/repository/server/api/core/bitstreams/9c99c44d-b482-4099-897b-f5d3e54cd67d/content"
ARCHIVE_SIZE = 9_469_655_042
HF_URL = "https://huggingface.co/{repository}/resolve/{revision}/{file}"
HF_FILES = ("config.json", "model.safetensors", "tokenizer.json")
USER_AGENT = "rustypipe"
CONVERTED_FILES = ("config.json", "mappings.json", "weights.safetensors")

LICENCE_NOTICE = """\
rustypipe: downloading the UDPipe 2 model {model} (Universal Dependencies 2.17 models,
  Milan Straka, UFAL, Charles University; {handle}).
  The models are licensed CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/):
  non-commercial use only, with attribution; the annotations are derived from them.
  Acknowledgements: {acknowledgements}
"""


@dataclasses.dataclass(frozen=True)
class ModelInfo:
    """One served model: a treebank variant of a model file (as one line of MODELS.txt)."""
    names: tuple  # all names it can be requested by (unless taken by an earlier line); names[0] is its name
    file: str  # the original model, e.g. "cs_all-ud-2.17-251125.model"
    variant: str  # the treebank, e.g. "cs_pdtc"
    acknowledgements: str

    @property
    def name(self):
        return self.names[0]

    @property
    def directory(self):
        """Name of the converted model directory, e.g. "cs_all-ud-2.17-251125"."""
        return self.file[:-len(".model")] if self.file.endswith(".model") else self.file


def expand_names(names):
    """The names a MODELS.txt names column serves, in the server's order (the code of `udpipe2_server.py`)."""
    names = names.split(":")
    names = [name.split("-") for name in names]
    return ["-".join(parts[:None if not i else -i]) for parts in names for i in range(len(parts))]


def parse_models_list(text):
    """Parse MODELS.txt: returns (list of ModelInfo, dict name -> ModelInfo) as the server builds them."""
    models, by_name = [], {}
    for line in text.splitlines():
        columns = line.split()
        if not columns:
            continue
        if len(columns) != 4:
            raise ValueError(f"Expected 4 columns in a models list line: {line!r}")
        names, path, variant, acknowledgements = columns
        model = ModelInfo(tuple(expand_names(names)), os.path.basename(path), variant, acknowledgements)
        models.append(model)
        for name in model.names:
            by_name.setdefault(name, model)
    return models, by_name


@functools.cache
def catalog():
    """The UD 2.17 models shipped with the package: (list of ModelInfo, dict name -> ModelInfo)."""
    text = importlib.resources.files(__package__).joinpath("data", f"{RELEASE}.MODELS.txt").read_text("utf-8")
    return parse_models_list(text)


def resolve(model):
    """The ModelInfo of a model name or alias (e.g. "czech", "cs", "czech-cac", "cs_fictree-ud-2.17-251125")."""
    models, by_name = catalog()
    if model in by_name:
        return by_name[model]
    close = difflib.get_close_matches(str(model), [m.name for m in models] + list(by_name), n=5, cutoff=0.6)
    hint = f" Did you mean: {', '.join(dict.fromkeys(close))}?" if close else ""
    raise ValueError(f"The requested model '{model}' does not exist.{hint} "
                     "List the models with `python -m rustypipe models`.")


def encoder_name(config):
    """The contextualized-embeddings encoder named in a converted model's config.json (None if none).

    Models converted by rustypipe 0.4.0 and earlier store it under the key `wembedding_model`.
    """
    return config.get("encoder", config.get("wembedding_model"))


def default_models_dir():
    if os.environ.get("RUSTYPIPE_HOME"):
        return os.environ["RUSTYPIPE_HOME"]
    cache = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(cache, "rustypipe")


def _log(message):
    print(message, file=sys.stderr, flush=True)


def _is_converted(directory, variant=None):
    return (all(os.path.isfile(os.path.join(directory, name)) for name in CONVERTED_FILES)
            and (variant is None or os.path.isfile(os.path.join(directory, f"{variant}.tokenizer"))))


def ensure_model(info, models_dir=None, download=True):
    """Path of the converted model of `info` in `models_dir`, converting/downloading it first if needed."""
    models_dir = models_dir or default_models_dir()
    target = os.path.join(models_dir, "converted", info.directory)
    if _is_converted(target, info.variant):
        return target
    if os.path.isdir(target) and _is_converted(target):
        raise FileNotFoundError(f"{target} has no tokenizer {info.variant}.tokenizer")

    original = os.path.join(models_dir, RELEASE, info.file)
    staging = os.path.join(models_dir, f".tmp-{os.getpid()}-{info.directory}")
    try:
        if not os.path.isfile(os.path.join(original, "options.json")):
            if not download:
                raise FileNotFoundError(f"Model {info.name} is not in {models_dir} (converted/{info.directory}) "
                                        "and downloading is disabled")
            _log(LICENCE_NOTICE.format(model=info.name, handle=RELEASE_HANDLE, acknowledgements=info.acknowledgements))
            original = os.path.join(staging, "original")
            extract_model(info.file, original)
        _log(f"rustypipe: converting {info.file} (one time) ...")
        from .convert.convert_model import convert

        converted = os.path.join(staging, "converted")
        convert(original, converted)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        try:
            os.rename(converted, target)
        except OSError:
            if not _is_converted(target, info.variant):  # not a concurrent conversion of the same model
                raise
        _log(f"rustypipe: model saved to {target}")
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return target


def ensure_embeddings(name, embeddings_dir, download=True):
    """Make sure the encoder `name` (embeddings.MODELS) is in `embeddings_dir`; download it if not."""
    from .embeddings import MODELS, model_directory

    target = model_directory(embeddings_dir, name)
    if all(os.path.isfile(os.path.join(target, file)) for file in HF_FILES):
        return target
    if not download:
        raise FileNotFoundError(f"Embeddings model {name} not found in {target} and downloading is disabled")
    repository, revision, _, _ = MODELS[name]
    staging = f"{target}.tmp-{os.getpid()}"
    try:
        os.makedirs(staging, exist_ok=True)
        for file in HF_FILES:
            url = HF_URL.format(repository=repository, revision=revision, file=file)
            _log(f"rustypipe: downloading {repository}@{revision[:10]} {file}")
            with open(os.path.join(staging, file), "wb") as output:
                stream = ResumableStream(url)
                while chunk := stream.read(1 << 20):
                    output.write(chunk)
        try:
            os.rename(staging, target)
        except OSError:
            if not all(os.path.isfile(os.path.join(target, file)) for file in HF_FILES):
                raise
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return target


class ResumableStream:
    """A readable HTTP(S) download that reconnects with a Range request after a network error.

    `url` may also be a local file path. Reports progress to stderr when `total` is given.
    """

    def __init__(self, url, total=None, label=None, retries=10):
        self.url, self.total, self.label, self.retries = url, total, label, retries
        self.position, self.response = 0, None
        self._last_report, self._started = 0.0, time.monotonic()
        self._open()

    def _open(self):
        if self.response is not None:
            self.response.close()
        if "://" not in self.url:
            self.response = open(self.url, "rb")
            self.response.seek(self.position)
            return
        headers = {"User-Agent": USER_AGENT}
        if self.position:
            headers["Range"] = f"bytes={self.position}-"
        self.response = urllib.request.urlopen(urllib.request.Request(self.url, headers=headers), timeout=60)
        if self.position and self.response.status != 206:
            raise OSError(f"{self.url}: the server cannot resume the download")
        if self.total is None and not self.position:
            length = self.response.headers.get("Content-Length")
            self.total = int(length) if length and length.isdigit() else None

    def read(self, size=-1):
        for attempt in range(self.retries + 1):
            try:
                data = self.response.read(size)
                if data or size == 0 or self.total is None or self.position >= self.total:
                    break
                raise http.client.IncompleteRead(b"")  # premature end of the stream
            except (OSError, http.client.HTTPException) as error:
                if attempt == self.retries or isinstance(error, urllib.error.HTTPError):
                    raise
                _log(f"rustypipe: download interrupted ({error}); resuming at byte {self.position}")
                time.sleep(min(60, 2 ** attempt))
                self._open()
        self.position += len(data)
        self._report()
        return data

    def _report(self, force=False):
        if self.label is None:
            return
        now = time.monotonic()
        if force or now - self._last_report >= 10:
            self._last_report = now
            total = f" of {self.total / 1e6:.0f}" if self.total else ""
            speed = self.position / max(now - self._started, 1e-9) / 1e6
            _log(f"rustypipe: {self.label}: {self.position / 1e6:.0f}{total} MB read ({speed:.1f} MB/s)")

    def close(self):
        if self.response is not None:
            self.response.close()
            self.response = None


def extract_model(model_file, output_dir, archive=None):
    """Extract `<RELEASE>/<model_file>/` from the release archive (URL or path) into `output_dir`.

    The archive is streamed and read only up to the end of the model (at worst all ~9.5 GB);
    `archive` defaults to `$RUSTYPIPE_ARCHIVE` (e.g. a downloaded copy) or the LINDAT URL.
    """
    archive = archive or os.environ.get("RUSTYPIPE_ARCHIVE") or ARCHIVE_URL
    prefix = f"{RELEASE}/{model_file}/"
    _log(f"rustypipe: extracting {model_file} from {archive} (streamed; the archive has "
         f"{ARCHIVE_SIZE / 1e9:.1f} GB in alphabetical order, reading stops after the model)")
    stream = ResumableStream(archive, total=ARCHIVE_SIZE if archive == ARCHIVE_URL else None, label=model_file)
    found = False
    try:
        with tarfile.open(fileobj=stream, mode="r|gz") as tar:
            for member in tar:
                if not member.name.startswith(prefix):
                    if found:
                        break  # past the model
                    continue
                found = True
                relative = member.name[len(prefix):]
                parts = relative.split("/")
                if not member.isfile() or not relative or any(part in ("", ".", "..") for part in parts):
                    continue
                path = os.path.join(output_dir, *parts)
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with tar.extractfile(member) as source, open(path, "wb") as target:
                    shutil.copyfileobj(source, target, 1 << 20)
    finally:
        stream._report(force=True)
        stream.close()
    if not found or not os.path.isfile(os.path.join(output_dir, "options.json")):
        raise FileNotFoundError(f"{prefix} not found in the archive {archive}")
    return output_dir
