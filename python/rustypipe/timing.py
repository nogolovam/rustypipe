"""Optional accumulation of wall-clock time per processing step."""

import contextlib
import time


class Timings:
    """Seconds spent per named step, summed over calls (`with timings("step"): ...`)."""

    def __init__(self):
        self.seconds = {}

    @contextlib.contextmanager
    def __call__(self, name):
        start = time.perf_counter()
        try:
            yield
        finally:
            self.seconds[name] = self.seconds.get(name, 0.0) + time.perf_counter() - start


def _no_timing(name):
    return contextlib.nullcontext()


def timer(timings):
    """`timings` itself, or a no-op timer when it is None."""
    return timings if timings is not None else _no_timing
