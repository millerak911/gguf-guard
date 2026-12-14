"""GGUF file parser (stdlib only).

Implements the GGUF container format as specified by ggml:
https://github.com/ggml-org/ggml/blob/master/docs/gguf.md

The parser works over a random-access "reader" so the same code can scan
a local file or a remote Hugging Face file fetched with HTTP Range
requests (header only, before download).
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field

GGUF_MAGIC = b"GGUF"
DEFAULT_ALIGNMENT = 32

# GGUF metadata value types
VT_UINT8, VT_INT8, VT_UINT16, VT_INT16 = 0, 1, 2, 3
VT_UINT32, VT_INT32, VT_FLOAT32, VT_BOOL = 4, 5, 6, 7
VT_STRING, VT_ARRAY = 8, 9
VT_UINT64, VT_INT64, VT_FLOAT64 = 10, 11, 12

_SCALAR_FORMATS = {
    VT_UINT8: ("<B", 1),
    VT_INT8: ("<b", 1),
    VT_UINT16: ("<H", 2),
    VT_INT16: ("<h", 2),
    VT_UINT32: ("<I", 4),
    VT_INT32: ("<i", 4),
    VT_FLOAT32: ("<f", 4),
    VT_BOOL: ("<B", 1),
    VT_UINT64: ("<Q", 8),
    VT_INT64: ("<q", 8),
    VT_FLOAT64: ("<d", 8),
}

# ggml tensor types: id -> (name, block_size_elements, bytes_per_block)
GGML_TYPES = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    4: ("Q4_2", 32, 18),   # deprecated
    5: ("Q4_3", 32, 22),   # deprecated
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 50),
    19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1),
    25: ("I16", 1, 2),
    26: ("I32", 1, 4),
    27: ("I64", 1, 8),
    28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2),
    31: ("TQ1_0", 256, 54),
    32: ("TQ2_0", 256, 66),
    33: ("MXFP4", 32, 17),
}


class GGUFError(Exception):
    """Raised when a file cannot be parsed as GGUF."""


@dataclass
class TensorInfo:
    name: str
    dimensions: list
    type_id: int
    offset: int  # relative to start of tensor data section

    @property
    def type_name(self) -> str:
        return GGML_TYPES.get(self.type_id, (f"UNKNOWN({self.type_id})", 1, 1))[0]

    @property
    def n_elements(self) -> int:
        n = 1
        for d in self.dimensions:
            n *= d
        return n

    @property
    def byte_size(self):
        """Size in bytes, or None if the ggml type is unknown."""
        info = GGML_TYPES.get(self.type_id)
        if info is None:
            return None
        _, block_elems, block_bytes = info
        if self.n_elements % block_elems != 0:
            # Should not happen in valid files; round up defensively.
            blocks = (self.n_elements + block_elems - 1) // block_elems
        else:
            blocks = self.n_elements // block_elems
        return blocks * block_bytes


@dataclass
class GGUFFile:
    version: int
    metadata: dict = field(default_factory=dict)
    metadata_raw_sizes: dict = field(default_factory=dict)  # key -> value byte size
    tensors: list = field(default_factory=list)
    alignment: int = DEFAULT_ALIGNMENT
    data_offset: int = 0  # absolute offset where tensor data begins
    header_end: int = 0   # absolute offset where header/metadata/tensor table ends
    file_size: int = 0

    @property
    def chat_template(self):
        v = self.metadata.get("tokenizer.chat_template")
        return v if isinstance(v, str) else None

    def tensor_data_end(self):
        """Absolute offset just past the last tensor's data.

        Returns None if any tensor has an unknown ggml type (size unknown).
        """
        end = self.data_offset
        for t in self.tensors:
            size = t.byte_size
            if size is None:
                return None
            end = max(end, self.data_offset + t.offset + size)
        return end


class _Cursor:
    """Sequential reader over a random-access reader with a local buffer."""

    def __init__(self, reader):
        self.reader = reader
        self.pos = 0
        self._buf = b""
        self._buf_start = 0

    def read(self, n: int) -> bytes:
        if n < 0:
            raise GGUFError(f"negative read at {self.pos}")
        end = self.pos + n
        if self._buf_start <= self.pos and end <= self._buf_start + len(self._buf):
            out = self._buf[self.pos - self._buf_start:end - self._buf_start]
            self.pos = end
            return out
        # Fetch a chunk starting at pos (at least n, usually more).
        chunk = self.reader.read_at(self.pos, max(n, 1 << 20))
        if len(chunk) < n:
            raise GGUFError(
                f"unexpected end of file at offset {self.pos} "
                f"(wanted {n} bytes, got {len(chunk)})"
            )
        self._buf = chunk
        self._buf_start = self.pos
        out = chunk[:n]
        self.pos = end
        return out

    def unpack(self, fmt: str):
        size = struct.calcsize(fmt)
        return struct.unpack(fmt, self.read(size))

    def u32(self) -> int:
        return self.unpack("<I")[0]

    def u64(self) -> int:
        return self.unpack("<Q")[0]

    def string(self, max_len: int = 1 << 28) -> str:
        length = self.u64()
        if length > max_len:
            raise GGUFError(f"string length {length} at {self.pos - 8} is implausible")
        raw = self.read(length)
        return raw.decode("utf-8", errors="replace")


def _read_value(cur: _Cursor, value_type: int, depth: int = 0):
    if depth > 8:
        raise GGUFError("metadata array nesting too deep")
    if value_type in _SCALAR_FORMATS:
        fmt, _ = _SCALAR_FORMATS[value_type]
        val = cur.unpack(fmt)[0]
        return bool(val) if value_type == VT_BOOL else val
    if value_type == VT_STRING:
        return cur.string()
    if value_type == VT_ARRAY:
        elem_type = cur.u32()
        count = cur.u64()
        if count > (1 << 26):
            raise GGUFError(f"metadata array count {count} is implausible")
        if elem_type in _SCALAR_FORMATS:
            fmt, size = _SCALAR_FORMATS[elem_type]
            raw = cur.read(count * size)
            return list(struct.unpack(f"<{count}{fmt[1]}", raw)) if count else []
        return [_read_value(cur, elem_type, depth + 1) for _ in range(count)]
    raise GGUFError(f"unknown metadata value type {value_type}")


def parse_gguf(reader) -> GGUFFile:
    """Parse header, metadata and tensor table from a reader.

    `reader` must provide `size` (total bytes) and `read_at(offset, n)`.
    Tensor *data* is never read.
    """
    cur = _Cursor(reader)
    magic = cur.read(4)
    if magic != GGUF_MAGIC:
        raise GGUFError(f"bad magic {magic!r}: not a GGUF file")
    version = cur.u32()
    if version not in (1, 2, 3):
        raise GGUFError(f"unsupported GGUF version {version}")
    if version == 1:
        # v1 used 32-bit counts; rare and not produced by current tooling.
        tensor_count = cur.u32()
        kv_count = cur.u32()
    else:
        tensor_count = cur.u64()
        kv_count = cur.u64()
    if tensor_count > (1 << 22) or kv_count > (1 << 22):
        raise GGUFError(
            f"implausible counts (tensors={tensor_count}, metadata={kv_count})"
        )

    gguf = GGUFFile(version=version, file_size=reader.size)

    for _ in range(kv_count):
        key = cur.string(max_len=1 << 20)
        value_type = cur.u32()
        start = cur.pos
        value = _read_value(cur, value_type)
        gguf.metadata[key] = value
        gguf.metadata_raw_sizes[key] = cur.pos - start

    for _ in range(tensor_count):
        name = cur.string(max_len=1 << 20)
        n_dims = cur.u32()
        if n_dims > 8:
            raise GGUFError(f"tensor {name!r} has {n_dims} dimensions")
        dims = [cur.u64() for _ in range(n_dims)]
        type_id = cur.u32()
        offset = cur.u64()
        gguf.tensors.append(TensorInfo(name, dims, type_id, offset))

    gguf.header_end = cur.pos
    alignment = gguf.metadata.get("general.alignment", DEFAULT_ALIGNMENT)
    if not isinstance(alignment, int) or alignment <= 0 or alignment > (1 << 20):
        alignment = DEFAULT_ALIGNMENT
    gguf.alignment = alignment
    gguf.data_offset = (cur.pos + alignment - 1) // alignment * alignment
    return gguf
