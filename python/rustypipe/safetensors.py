"""Minimal reader and writer of the safetensors format, using only torch.

Format: 8-byte little-endian header length N, N bytes of JSON header mapping
tensor names to {"dtype", "shape", "data_offsets"}, then the raw tensor bytes.
"""

import ctypes
import json
import os
import struct

import torch

_DTYPES = {
    "F64": torch.float64, "F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16,
    "I64": torch.int64, "I32": torch.int32, "I16": torch.int16, "I8": torch.int8, "U8": torch.uint8,
}
_NAMES = {dtype: name for name, dtype in _DTYPES.items()}


def load_file(path, device="cpu"):
    with open(path, "rb") as file:
        header_size = struct.unpack("<Q", file.read(8))[0]
        header = json.loads(file.read(header_size))
        # Read straight into one buffer (bytearray(file.read()) would hold the data twice).
        data = bytearray(os.fstat(file.fileno()).st_size - 8 - header_size)
        if file.readinto(data) != len(data):
            raise ValueError(f"Truncated safetensors file {path}")

    tensors = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        start, end = info["data_offsets"]
        dtype = _DTYPES[info["dtype"]]
        if end > start:
            tensor = torch.frombuffer(data, dtype=dtype, offset=start, count=(end - start) // dtype.itemsize)
        else:
            tensor = torch.empty(0, dtype=dtype)
        tensors[name] = tensor.reshape(info["shape"]).clone().to(device)
    return tensors


def _tensor_bytes(tensor):
    """Raw little-endian bytes of a tensor, without numpy."""
    tensor = tensor.detach().cpu().contiguous().clone()
    return ctypes.string_at(tensor.data_ptr(), tensor.numel() * tensor.element_size())


def save_file(tensors, path, metadata=None):
    header, offset, chunks = {}, 0, []
    for name in sorted(tensors):
        tensor = tensors[name]
        raw = _tensor_bytes(tensor)
        header[name] = {"dtype": _NAMES[tensor.dtype], "shape": list(tensor.shape), "data_offsets": [offset, offset + len(raw)]}
        offset += len(raw)
        chunks.append(raw)
    if metadata:
        header["__metadata__"] = {str(key): str(value) for key, value in metadata.items()}
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    header_bytes += b" " * (-len(header_bytes) % 8)
    with open(path, "wb") as file:
        file.write(struct.pack("<Q", len(header_bytes)))
        file.write(header_bytes)
        for chunk in chunks:
            file.write(chunk)
