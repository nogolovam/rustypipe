"""UDPipe 2 inference with a Rust core and PyTorch models.

    import rustypipe as rp
    conllu = rp.annotate(text="Děti pily mléko.", model="czech")
    rp.annotate("texts/", model="german", output="annotated/")
    rp.to_sud("annotated/", output="sud/")  # or annotate(..., sud=True)

`Pipeline.load(model)` keeps a model loaded for repeated `annotate(..., model=pipeline)` calls.

Backends: `annotate` runs natively (Rust core + torch) when they can be loaded. Otherwise, e.g.
on Windows with Smart App Control, or with the pure-Python wheel, it runs the `rustypipe` Docker
image (see `rustypipe.docker`); the results are the same. `backend()` tells which one is used;
the environment variable RUSTYPIPE_BACKEND=native|docker forces one.
"""

import os
import warnings

# torch warns on import when numpy is not installed; this package does not use numpy.
warnings.filterwarnings("ignore", message="Failed to initialize NumPy", category=UserWarning)

__version__ = "0.4.3"
__all__ = ["annotate", "to_sud", "Pipeline", "backend"]

_backend = None


def backend():
    """'native' or 'docker': where `annotate` runs (decided once, at the first call)."""
    global _backend
    if _backend is None:
        choice = os.environ.get("RUSTYPIPE_BACKEND", "auto").lower()
        if choice not in ("auto", "native", "docker"):
            raise ValueError(f"RUSTYPIPE_BACKEND must be native, docker or auto, not {choice!r}")
        if choice == "docker":
            _backend = "docker"
        else:
            try:
                # Importing torch takes seconds; it is needed for annotating anyway.
                from . import _core  # noqa: F401  (blocked or missing: ImportError)
                import torch  # noqa: F401
                _backend = "native"
            except (ImportError, OSError):
                if choice == "native":
                    raise
                _backend = "docker"
    return _backend


def annotate(*args, **kwargs):
    if backend() == "native":
        from .api import annotate as native_annotate
        return native_annotate(*args, **kwargs)
    from .docker import annotate as docker_annotate
    return docker_annotate(*args, **kwargs)


annotate.__doc__ = """Annotate a text, a file or a folder; see `rustypipe.api.annotate` for the arguments.

With the Docker backend, `model` must be a model name (not a loaded Pipeline)."""


def to_sud(*args, **kwargs):
    if backend() == "native":
        from .sud import to_sud as native_to_sud
        return native_to_sud(*args, **kwargs)
    from .docker import to_sud as docker_to_sud
    return docker_to_sud(*args, **kwargs)


to_sud.__doc__ = """Convert UD CoNLL-U to SUD; see `rustypipe.sud.to_sud` for the arguments."""


def __getattr__(name):
    # Imported lazily: importing torch takes seconds, and e.g. the converter does not need the API.
    if name == "Pipeline":
        if backend() != "native":
            raise ImportError("rustypipe.Pipeline needs the native core (Rust extension + torch), which is not "
                              "available here; use rustypipe.annotate(..., model='<name>') (Docker backend)")
        from .pipeline import Pipeline
        return Pipeline
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
