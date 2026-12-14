"""UD -> SUD conversion, identical to `grew transform` with the SUD project's rules.

The rules (github.com/surfacesyntacticud/conversions) are not part of rustypipe: they are
downloaded once, from a pinned commit, into the model cache.
"""

import concurrent.futures
import functools
import os
import shutil
import urllib.request

from .api import _output_paths, _read, input_files, write_output
from .models import USER_AGENT, _log, default_models_dir

RULES_COMMIT = "df5aca2a25e71dff30e41f457b3cb4620e442804"
RULES_URL = "https://raw.githubusercontent.com/surfacesyntacticud/conversions/{commit}/grs/{file}"
RULE_FILES = ("UD_to_SUD.grs", "utils/irregular_expr.grs", "utils/UD_flatten_idioms.grs")


def ensure_rules(models_dir=None, download=True):
    """Return the folder with the conversion rules, downloading them first if needed."""
    target = os.path.join(models_dir or default_models_dir(), "sud", RULES_COMMIT[:7])
    if all(os.path.isfile(os.path.join(target, file)) for file in RULE_FILES):
        return target
    if not download:
        raise FileNotFoundError(f"The SUD conversion rules are not in {target} and downloading is disabled")

    _log(f"rustypipe: downloading the SUD conversion rules (surfacesyntacticud/conversions @ {RULES_COMMIT[:7]})")
    staging = f"{target}.tmp-{os.getpid()}"
    try:
        for file in RULE_FILES:
            path = os.path.join(staging, file)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            request = urllib.request.Request(RULES_URL.format(commit=RULES_COMMIT, file=file),
                                             headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=60) as response, open(path, "wb") as output:
                shutil.copyfileobj(response, output)
        try:
            os.rename(staging, target)
        except OSError:
            if not os.path.isfile(os.path.join(target, RULE_FILES[0])):  # not a concurrent download
                raise
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return target


@functools.cache
def _grs(rules_dir):
    from ._core import Grs

    return Grs.from_file(os.path.join(rules_dir, "UD_to_SUD.grs"), "UD_to_SUD_main")


def convert(conllu, threads=None, models_dir=None, rules_dir=None, download=True):
    """Convert a CoNLL-U string from UD to SUD."""
    rules_dir = rules_dir or ensure_rules(models_dir, download)
    return _grs(os.path.abspath(rules_dir)).transform(conllu, threads or os.cpu_count() or 1)


def to_sud(path=None, *, text=None, output=None, threads=None, models_dir=None, rules_dir=None, download=True):
    """Convert UD CoNLL-U to SUD: a text, a file, a folder of `*.conllu` files or a list of files.

    Input and output as in `rustypipe.annotate` with `input="conllu"`. `threads`: default all CPUs;
    several files are converted in parallel.
    `rules_dir`: a folder with the rule files (default: downloaded into `models_dir`).
    """
    if (path is None) == (text is None):
        raise ValueError("Give exactly one of `path` (a file or folder) and `text`")

    if text is not None:
        files, many = [None], False
    else:
        files, many = input_files(path, "conllu")
    targets = _output_paths(many, files, output)

    threads = threads or os.cpu_count() or 1
    rules_dir = rules_dir or ensure_rules(models_dir, download)

    def run(file):
        conllu = convert(text if file is None else _read(file), threads, rules_dir=rules_dir)
        if targets is None:
            return conllu
        write_output(targets[file], conllu)

    with concurrent.futures.ThreadPoolExecutor(threads if many else 1) as pool:
        results = dict(zip(files, pool.map(run, files)))

    if targets is None:
        return results if many else results[files[0]]
    return list(targets.values()) if many else targets[files[0]]

