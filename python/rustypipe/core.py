"""Bridge between the Rust core (`rustypipe._core`) and torch tensors, without numpy."""

import torch

from ._core import (  # noqa: F401
    Document,
    Sentences,
    Tokenizer,
    Vocabulary,
    apply_lemma_rule,
    decode_heads,
    read_conllu,
)

_FORMATS = {torch.int64: "q", torch.float64: "d", torch.float32: "f"}


def to_tensor(array):
    """`(bytearray, shape)` from the core -> int64 tensor sharing its memory."""
    data, shape = array
    if not data:
        return torch.zeros(shape, dtype=torch.int64)
    return torch.frombuffer(data, dtype=torch.int64).view(shape)


def to_buffer(tensor, dtype):
    """Tensor -> C-contiguous memoryview of `dtype`, as the core reads it."""
    tensor = tensor.detach().to("cpu", dtype)
    data = bytearray(tensor.numel() * tensor.element_size())
    if data:
        torch.frombuffer(data, dtype=dtype).copy_(tensor.reshape(-1))
    return memoryview(data).cast(_FORMATS[dtype], tuple(tensor.shape))
