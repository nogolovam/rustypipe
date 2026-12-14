"""Reader for TensorFlow V2 checkpoints (tensor bundles) without TensorFlow.

A checkpoint consists of `<prefix>.index`, an SSTable (LevelDB table format)
mapping tensor names to serialized `BundleEntryProto` messages, and
`<prefix>.data-00000-of-00001` holding the raw little-endian tensor bytes.
"""

import struct

import torch

_TABLE_MAGIC = 0xDB4775248B80FB57
_FOOTER_SIZE = 48
_BLOCK_TRAILER_SIZE = 5

# TensorFlow DataType enum values we may encounter.
_DTYPES = {
    1: (torch.float32, 4),   # DT_FLOAT
    2: (torch.float64, 8),   # DT_DOUBLE
    3: (torch.int32, 4),     # DT_INT32
    9: (torch.int64, 8),     # DT_INT64
    19: (torch.float16, 2),  # DT_HALF
}


def _varint(buffer, offset):
    result, shift = 0, 0
    while True:
        byte = buffer[offset]
        offset += 1
        result |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return result, offset
        shift += 7


def _protobuf_fields(buffer):
    """Yield (field_number, wire_type, value) of a serialized protobuf message."""
    offset = 0
    while offset < len(buffer):
        key, offset = _varint(buffer, offset)
        field, wire_type = key >> 3, key & 7
        if wire_type == 0:
            value, offset = _varint(buffer, offset)
        elif wire_type == 1:
            value, offset = buffer[offset:offset + 8], offset + 8
        elif wire_type == 2:
            length, offset = _varint(buffer, offset)
            value, offset = buffer[offset:offset + length], offset + length
        elif wire_type == 5:
            value, offset = buffer[offset:offset + 4], offset + 4
        else:
            raise ValueError(f"Unsupported protobuf wire type {wire_type}")
        yield field, wire_type, value


def _read_block(data, offset, size):
    block = data[offset:offset + size]
    compression = data[offset + size]
    if compression != 0:
        raise ValueError(f"Compressed SSTable blocks (type {compression}) are not supported")
    return block


def _block_entries(block):
    """Yield (key, value) pairs of an SSTable block, undoing prefix compression."""
    num_restarts = struct.unpack_from("<I", block, len(block) - 4)[0]
    end = len(block) - 4 - 4 * num_restarts
    offset, key = 0, b""
    while offset < end:
        shared, offset = _varint(block, offset)
        non_shared, offset = _varint(block, offset)
        value_length, offset = _varint(block, offset)
        key = key[:shared] + block[offset:offset + non_shared]
        offset += non_shared
        yield key, block[offset:offset + value_length]
        offset += value_length


def _parse_entry(value):
    entry = {"dtype": None, "shape": [], "shard_id": 0, "offset": 0, "size": 0, "slices": False}
    for field, _, field_value in _protobuf_fields(value):
        if field == 1:
            entry["dtype"] = field_value
        elif field == 2:
            for dim_field, _, dim_value in _protobuf_fields(field_value):
                if dim_field == 2:
                    size = 0
                    for size_field, _, size_value in _protobuf_fields(dim_value):
                        if size_field == 1:
                            size = size_value
                    entry["shape"].append(size)
                elif dim_field == 3 and dim_value:
                    raise ValueError("Tensors of unknown rank are not supported")
        elif field == 3:
            entry["shard_id"] = field_value
        elif field == 4:
            entry["offset"] = field_value
        elif field == 5:
            entry["size"] = field_value
        elif field == 7:
            entry["slices"] = True
    return entry


def read_index(index_path):
    """Return a dict mapping tensor names to their BundleEntryProto fields."""
    with open(index_path, "rb") as index_file:
        data = index_file.read()

    footer = data[-_FOOTER_SIZE:]
    if struct.unpack_from("<Q", footer, _FOOTER_SIZE - 8)[0] != _TABLE_MAGIC:
        raise ValueError(f"{index_path} is not a TensorFlow checkpoint index")
    offset = 0
    _, offset = _varint(footer, offset)  # metaindex offset
    _, offset = _varint(footer, offset)  # metaindex size
    index_offset, offset = _varint(footer, offset)
    index_size, offset = _varint(footer, offset)

    entries = {}
    for _, handle in _block_entries(_read_block(data, index_offset, index_size)):
        block_offset, position = _varint(handle, 0)
        block_size, _ = _varint(handle, position)
        for key, value in _block_entries(_read_block(data, block_offset, block_size)):
            if key == b"":
                continue  # BundleHeaderProto
            entries[key.decode("utf-8")] = _parse_entry(value)
    return entries


def load_checkpoint(prefix):
    """Load all float tensors of a single-shard checkpoint as a dict of torch tensors."""
    entries = read_index(prefix + ".index")
    tensors = {}
    with open(prefix + ".data-00000-of-00001", "rb") as data_file:
        for name, entry in sorted(entries.items()):
            if entry["shard_id"] != 0 or entry["slices"]:
                raise ValueError(f"Tensor {name}: sharded or sliced tensors are not supported")
            if entry["dtype"] not in _DTYPES:
                continue  # e.g., strings; never needed for inference
            dtype, item_size = _DTYPES[entry["dtype"]]
            numel = 1
            for dim in entry["shape"]:
                numel *= dim
            if numel * item_size != entry["size"]:
                raise ValueError(f"Tensor {name}: size {entry['size']} does not match shape {entry['shape']}")
            data_file.seek(entry["offset"])
            buffer = bytearray(data_file.read(entry["size"]))
            tensor = torch.frombuffer(buffer, dtype=dtype) if numel else torch.empty(0, dtype=dtype)
            tensors[name] = tensor.reshape(entry["shape"]).clone()
    return tensors
