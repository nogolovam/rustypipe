# This file is part of rustypipe <https://github.com/nogolovam/rustypipe>.
#
# Copyright 2026 Michaela Nogolová and Lennert De Smet.
# Based on the request processing of the UDPipe 2 <https://github.com/ufal/udpipe/tree/udpipe-2> server (udpipe2_server.py),
# Copyright 2020 Institute of Formal and Applied Linguistics, Faculty of
# Mathematics and Physics, Charles University in Prague, Czech Republic.
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.

"""The UDPipe 2 server's processing of a request (`/process`), from raw text or CoNLL-U to CoNLL-U.

Mirrors `udpipe2_server.py` step by step, because every step can influence the
output: NFC normalization, UDPipe 1 tokenization (or UDPipe 1 CoNLL-U reading),
the 1000-word limit, batches of 32 sentences, each written with UDPipe 1's
CoNLL-U writer, read as a UDPipe 2 dataset, annotated, written, and read and
written once more with UDPipe 1; the output starts with three header comments.

The batches are independent of each other, so with `workers > 1` they are
annotated in parallel by worker processes (each with its own copy of the model
and `threads` torch threads); the output is the same as with one process. On a
GPU there is one copy of the model and the workers are threads sharing it, which
overlap the batches' CPU work (the Rust core releases the GIL).
"""

import contextlib
import json
import multiprocessing
import multiprocessing.pool
import os
import sys
import unicodedata

import torch

from . import __version__
from .core import Document, Tokenizer, read_conllu
from .model import SERVER_BATCH_SIZE, Model
from .timing import Timings, timer

# As the UDPipe 2 server's header, but naming rustypipe as the generator; the model lines stay
# (the model is UDPipe's, and so is its licence).
HEADER = (f"# generator = rustypipe {__version__}, https://github.com/nogolovam/rustypipe\n"
          "# udpipe_model = {}\n"
          "# udpipe_model_licence = CC BY-NC-SA\n")


class TooLongError(ValueError):
    pass


@torch.inference_mode()
def annotate_conllu(model, variant, conllu, tag, parse, timings=None):
    """The server's `predict` for one batch, given as UDPipe 1 CoNLL-U; returns UDPipe 1 CoNLL-U."""
    time = timer(timings)
    with time("UDPipe 2 dataset read (Rust)"):
        document = Document.from_conllu(conllu)
    predicted = model.annotate_batch(document, 0, len(document), variant, tag, parse, timings)
    with time("UDPipe 1 CoNLL-U read (Rust)"):
        predicted = read_conllu(predicted)
    with time("UDPipe 1 CoNLL-U write (Rust)"):
        return predicted.write_conllu()


# State of a worker process: (model, variant).
_worker = None


def _init_worker(model_dir, embeddings_root, variant, device, threads):
    global _worker
    _worker = (Model(model_dir, embeddings_root, device, threads), variant)


def _annotate_in_worker(conllu, tag, parse, timed, worker=None):
    timings = Timings() if timed else None
    output = annotate_conllu(*(worker or _worker), conllu, tag, parse, timings)
    return output, timings.seconds if timed else None


@contextlib.contextmanager
def _main_not_reimported():
    """Start worker processes without re-running the user's main script in them.

    "spawn" normally imports the parent's `__main__` in every worker, so a script calling
    `annotate()` without an `if __name__ == "__main__":` guard would start workers recursively.
    The workers only need this package's functions, so `__main__` is hidden while they start.
    """
    main = sys.modules.get("__main__")
    if main is None:
        yield
        return
    saved = {key: main.__dict__[key] for key in ("__file__", "__spec__") if key in main.__dict__}
    try:
        main.__dict__.pop("__file__", None)
        main.__spec__ = None
        yield
    finally:
        main.__dict__.pop("__spec__", None)
        main.__dict__.update(saved)


class Pipeline:
    """A UDPipe 2 model with one of its treebank variants (e.g. `cs_cac`), as served under `name`.

    `workers`: number of processes annotating batches in parallel (1: in this process; on a GPU:
    threads sharing one copy of the model); `threads`: torch threads per process.
    Call `close()` (or use `with`) to stop the workers.
    `Pipeline.load("czech")` creates one from a model name (downloading the model if needed).
    """

    def __init__(self, model_dir, embeddings_root, variant, name, device="cpu", threads=None, workers=1):
        self.tokenizer = Tokenizer.from_file(os.path.join(model_dir, f"{variant}.tokenizer"))
        self.variant = variant
        self.name = name
        self.model, self.pool = None, None
        if workers > 1 and device == "cpu":
            # "spawn": forking a process that already uses torch threads is unsafe.
            context = multiprocessing.get_context("spawn")
            with _main_not_reimported():
                self.pool = context.Pool(workers, _init_worker, (model_dir, embeddings_root, variant, device, threads))
        else:
            self.model = Model(model_dir, embeddings_root, device, threads)
            if workers > 1:
                self.pool = multiprocessing.pool.ThreadPool(workers)
        self.workers = workers
        self.threads = threads

    @classmethod
    def load(cls, model, *, models_dir=None, model_path=None, embeddings_path=None, workers=None, threads=None,
             device="cpu", download=True):
        """The pipeline of a model name or alias as the UDPipe 2 server resolves it (e.g. "czech", "cs",
        "czech-cac", "german-gsd-ud-2.17-251125").

        The converted model is taken from `model_path` if given, else from `models_dir` (default
        `$RUSTYPIPE_HOME` or `~/.cache/rustypipe`), where it is downloaded and converted once if
        missing (unless `download=False`). The HuggingFace encoder likewise comes from
        `embeddings_path` or `<models_dir>/hf`. `workers`/`threads` default to `default_parallelism()`.
        `device`: the torch device of the networks, e.g. "cuda".
        """
        from . import models

        info = models.resolve(model)
        models_dir = models_dir or models.default_models_dir()
        if model_path is None:
            model_path = models.ensure_model(info, models_dir, download)
        embeddings_path = embeddings_path or os.path.join(models_dir, "hf")
        with open(os.path.join(model_path, "config.json"), encoding="utf-8") as config_file:
            embeddings_name = models.encoder_name(json.load(config_file))
        if embeddings_name:
            models.ensure_embeddings(embeddings_name, embeddings_path, download)
        if workers is None:
            workers, _ = default_parallelism()
        if threads is None:
            threads = max(1, _cpu_count() // workers)
        pipeline = cls(model_path, embeddings_path, info.variant, info.name, device, threads, workers)
        pipeline.info = info
        return pipeline

    def close(self):
        if self.pool is not None:
            self.pool.close()
            self.pool.join()
            self.pool = None

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self.close()

    def process(self, data, tokenizer=None, tagger=True, parser=True, timings=None):
        """Annotate `data` as the REST API's /process with output=conllu.

        `tokenizer`: None to read CoNLL-U input, else the tokenizer options
        ("" for raw text; "presegmented", "normalized_spaces", "ranges", joined by ";").
        `timings`: an optional `Timings` collecting the seconds spent per step
        (with workers: summed over the workers, so more than the elapsed time).
        """
        batches = self.prepare(data, tokenizer, timings)
        return HEADER.format(self.name) + "".join(self.annotate_batches(batches, tagger, parser, timings))

    def prepare(self, data, tokenizer=None, timings=None):
        """The first part of `process`: the input as server batches (UDPipe 1 CoNLL-U, 32 sentences each)."""
        time = timer(timings)
        with time("NFC normalization"):
            data = unicodedata.normalize("NFC", data)
        if tokenizer is not None:
            with time("tokenizer (UDPipe 1, Rust)"):
                sentences = self.tokenizer.tokenize(data, tokenizer)
            too_long = ("During tokenization, sentence longer than 1000 words was found, aborting.\n"
                        "That should only happen with presegmented input.\n"
                        "Please make sure you do not generate such long sentences.\n")
        else:
            with time("UDPipe 1 CoNLL-U read (Rust)"):
                sentences = read_conllu(data)
            too_long = ("Sentence longer than 1000 words was found on input, aborting.\n"
                        "Please make sure the input sentences have at most 1000 words.\n")
        try:
            sentences.check_length()
        except ValueError:
            raise TooLongError(too_long) from None

        with time("UDPipe 1 CoNLL-U write (Rust)"):
            return [sentences.write_conllu(start, min(start + SERVER_BATCH_SIZE, len(sentences)))
                    for start in range(0, len(sentences), SERVER_BATCH_SIZE)]

    def annotate_batches(self, batches, tagger=True, parser=True, timings=None):
        """The second part of `process`: the annotated batches (without the header).

        Batches of several inputs may be passed together (to keep all workers busy)."""
        if not tagger and not parser:
            return list(batches)

        output = []
        if self.pool is None:
            output.extend(annotate_conllu(self.model, self.variant, batch, tagger, parser, timings)
                          for batch in batches)
        else:
            worker = None if self.model is None else (self.model, self.variant)
            arguments = [(batch, tagger, parser, timings is not None, worker) for batch in batches]
            for batch_output, batch_seconds in self.pool.starmap(_annotate_in_worker, arguments, chunksize=1):
                output.append(batch_output)
                for name, seconds in (batch_seconds or {}).items():
                    timings.seconds[name] = timings.seconds.get(name, 0.0) + seconds
        return output


GIB = 1 << 30
# Measured on 8 cores / 16 threads: 4 processes x 4 torch threads is fastest; a worker
# needs ~1.5-2 GB RAM. Inputs below SMALL_INPUT characters (~20 batches) are faster in one process,
# as every worker loads its own copy of the model first.
THREADS_PER_WORKER = 4
MEMORY_PER_WORKER = 1.5 * GIB
SMALL_INPUT = 100_000


def _cpu_count():
    if hasattr(os, "process_cpu_count"):
        return os.process_cpu_count() or 1
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0)) or 1
    return os.cpu_count() or 1


def available_memory():
    """Available physical memory in bytes, or None if unknown."""
    try:
        if sys.platform.startswith("linux"):
            with open("/proc/meminfo", encoding="ascii") as meminfo:
                for line in meminfo:
                    if line.startswith("MemAvailable:"):
                        return int(line.split()[1]) * 1024
        elif sys.platform == "win32":
            import ctypes

            class MemoryStatus(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

            status = MemoryStatus()
            status.dwLength = ctypes.sizeof(status)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return status.ullAvailPhys
    except (OSError, ValueError, AttributeError):
        pass
    return None


def default_parallelism(input_size=None, cpus=None, memory=None):
    """Default (workers, threads): ~4 torch threads per worker process, all hardware threads used,
    at most one worker per MEMORY_PER_WORKER of available memory; one process for small inputs
    (`input_size` in characters, if known)."""
    cpus = cpus or _cpu_count()
    memory = available_memory() if memory is None else memory
    workers = max(1, cpus // THREADS_PER_WORKER)
    if memory is not None:
        workers = min(workers, max(1, int(memory // MEMORY_PER_WORKER)))
    if input_size is not None and input_size < SMALL_INPUT:
        workers = 1
    return workers, max(1, cpus // workers)
