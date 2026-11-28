# infra/decision/gguf_meta.py
"""Read the metadata of a GGUF file - how a decision head is detected.
#
# ## Why this module exists
#
# A model that answers typed decisions carries the marker in its own weight
# file: the metadata key ``<arch>.decision.type``. For H2O-Lightning-4B it is
# ``qwen35.decision.type = "h2o-lightning"``; llama.cpp reads that key when
# it loads the model and then serves the typed decision itself, on
# ``POST /v1/systemone``.
#
# So the question "does this model have a decision head?" has an exact
# answer, and the answer does not depend on the registry name, on the
# directory the weights live in, or on a hard coded list of model families.
# Before this module the answer was "is the file one of the JEV files found
# under ~/qwen_weights" - a *path* heuristic. It answered "no" for a
# perfectly good decision model that simply lives somewhere else, and it
# answered "yes" for any file that happens to sit in that directory.
#
# ## Why the header is read by hand
#
# The GGUF header is a simple, documented format:
#
#     magic "GGUF" | u32 version | u64 tensor count | u64 kv count
#     then, for every kv:
#         key   : u64 length + bytes
#         type  : u32
#         value : depends on the type (u8..f64, string, array)
#
# The metadata sits at the **front** of the file, so reading it costs a few
# megabytes of I/O: no need to load the 4.5GB of weights and no need for
# llama.cpp to be installed. The reader is dependency free on purpose - the
# detection runs inside the request path of the UI, where every extra
# package is one more thing to install.
#
# ## The two details that make it fast
#
# 1. **mmap, not read.** The header of a 4B model is ~11MB, mostly the
#    vocabulary (250k token strings). Mapping the file and walking it with
#    ``struct.unpack_from`` costs ~50ms; reading it element by element from
#    the file object costs ~230ms, because every value becomes a syscall.
# 2. **The huge arrays are skipped, not built.** The vocabulary is nobody's
#    business here, and materialising it would cost tens of megabytes of
#    RAM per weight file. The reader walks over the payload and records
#    only its size (see :class:`SkippedArray`).
#
# ## Caching
#
# The result is cached by (path, mtime, size). The metadata of a weight file
# does not change while the service runs, and the capabilities endpoint is
# polled by the frontend, so re-reading the header on every probe would be
# pure waste.
#
# ## Layering
#
# This module is pure file format reading: it knows about GGUF and about the
# decision marker, nothing about HTTP, prompts or the decision contract.
"""

from __future__ import annotations

import logging
import mmap
import os
import struct
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Optional

logger = logging.getLogger("DecisionGgufMeta")

#: The magic bytes every GGUF file starts with.
GGUF_MAGIC = b"GGUF"

# The GGUF value types (ggml/src/gguf.cpp). The order is part of the format.
(
    _UINT8, _INT8, _UINT16, _INT16, _UINT32, _INT32, _FLOAT32,
    _BOOL, _STRING, _ARRAY, _UINT64, _INT64, _FLOAT64,
) = range(13)

#: The size of every fixed size value type.
_SCALAR_SIZES = {
    _UINT8: 1, _INT8: 1, _UINT16: 2, _INT16: 2,
    _UINT32: 4, _INT32: 4, _FLOAT32: 4, _BOOL: 1,
    _UINT64: 8, _INT64: 8, _FLOAT64: 8,
}

#: The struct format of every scalar type.
_SCALAR_FORMATS = {
    _UINT8: "<B", _INT8: "<b", _UINT16: "<H", _INT16: "<h",
    _UINT32: "<I", _INT32: "<i", _FLOAT32: "<f", _BOOL: "<B",
    _UINT64: "<Q", _INT64: "<q", _FLOAT64: "<d",
}

#: The suffix of the metadata key that marks a decision head.
DECISION_KEY_SUFFIX = ".decision.type"

#: Arrays with more items than this are skipped instead of materialised.
#: The vocabulary of a 4B model has 250k strings; nobody reads them here.
MATERIALIZE_LIMIT = 4096

#: Sanity limits: a weight file with a huge string or array is not a file
#: we want to walk into because of a corrupted length field.
_MAX_STRING_BYTES = 64 * 1024 * 1024
_MAX_ARRAY_ITEMS = 64 * 1024 * 1024


class GgufError(ValueError):
    """The file is not a GGUF file, or its header cannot be read."""


@dataclass(frozen=True)
class SkippedArray:
    """An array whose payload was not materialised.

    The reader records the size of the array and moves on: the vocabulary
    of a model has a quarter of a million strings, and building them would
    cost hundreds of milliseconds and tens of megabytes for a value that
    nobody asks for.
    """

    count: int
    elem_type: int


# ── the header ──

def _unpack(buf, pos: int, fmt: str):
    """Unpack one value at pos, or fail when the buffer ends."""
    size = struct.calcsize(fmt)
    if pos + size > len(buf):
        raise GgufError("the file ends inside the header")
    return struct.unpack_from(fmt, buf, pos), pos + size


def _read_string(buf, pos: int) -> tuple[str, int]:
    """Read a length prefixed string (u64 length + the bytes)."""
    (length,), pos = _unpack(buf, pos, "<Q")
    if length > _MAX_STRING_BYTES:
        raise GgufError(f"the header declares an absurd string length: {length}")
    if pos + length > len(buf):
        raise GgufError("the file ends inside the header")
    return buf[pos:pos + length].decode("utf-8", "replace"), pos + length


def _skip_array(buf, pos: int, elem_type: int, count: int) -> int:
    """Walk over the payload of an array without building it."""
    if elem_type == _STRING:
        # The hot loop of the whole reader (the vocabulary is 250k strings),
        # so it is written out instead of calling _unpack every time.
        unpack = struct.Struct("<Q").unpack_from
        for _ in range(count):
            (length,) = unpack(buf, pos)
            if length > _MAX_STRING_BYTES:
                raise GgufError(f"the header declares an absurd string length: {length}")
            pos += 8 + length
        return pos
    size = _SCALAR_SIZES.get(elem_type)
    if size is None:
        raise GgufError(f"unknown GGUF array element type: {elem_type}")
    pos += size * count
    if pos > len(buf):
        raise GgufError("the file ends inside the header")
    return pos


def _read_array(buf, pos: int) -> tuple[Any, int]:
    """Read an array (u32 element type + u64 count + the elements)."""
    (elem_type,), pos = _unpack(buf, pos, "<I")
    (count,), pos = _unpack(buf, pos, "<Q")
    if count > _MAX_ARRAY_ITEMS:
        raise GgufError(f"the header declares an absurd array length: {count}")
    if count > MATERIALIZE_LIMIT:
        return SkippedArray(count=count, elem_type=elem_type), _skip_array(
            buf, pos, elem_type, count)
    values = []
    for _ in range(count):
        value, pos = _read_value(buf, pos, elem_type)
        values.append(value)
    return values, pos


def _read_value(buf, pos: int, vtype: int) -> tuple[Any, int]:
    """Read one metadata value of the given type."""
    if vtype == _STRING:
        return _read_string(buf, pos)
    if vtype == _ARRAY:
        return _read_array(buf, pos)
    fmt = _SCALAR_FORMATS.get(vtype)
    if fmt is None:
        raise GgufError(f"unknown GGUF value type: {vtype}")
    (value,), pos = _unpack(buf, pos, fmt)
    return (bool(value) if vtype == _BOOL else value), pos


def _parse_metadata(buf) -> dict[str, Any]:
    """Parse the header of a GGUF file (the buffer is the mapped file)."""
    if len(buf) < 24:
        raise GgufError("the file is too short to be a GGUF file")
    if bytes(buf[:4]) != GGUF_MAGIC:
        raise GgufError("not a GGUF file")
    (version,), pos = _unpack(buf, 4, "<I")
    if version == 1:
        # GGUF v1 counted with u32, v2 and v3 with u64.
        (tensor_count,), pos = _unpack(buf, pos, "<I")
        (kv_count,), pos = _unpack(buf, pos, "<I")
    elif version in (2, 3):
        (tensor_count,), pos = _unpack(buf, pos, "<Q")
        (kv_count,), pos = _unpack(buf, pos, "<Q")
    else:
        raise GgufError(f"unsupported GGUF version: {version}")

    values: dict[str, Any] = {}
    for _ in range(kv_count):
        key, pos = _read_string(buf, pos)
        (vtype,), pos = _unpack(buf, pos, "<I")
        value, pos = _read_value(buf, pos, vtype)
        values[key] = value
    logger.debug("GGUF header: version %d, %d tensors, %d metadata keys",
                 version, tensor_count, kv_count)
    return values


def _read_metadata(path: str) -> dict[str, Any]:
    """Read the metadata of a GGUF file (no cache, no error handling)."""
    with open(path, "rb") as f:
        try:
            buf = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        except (ValueError, OSError):
            # An empty file, or a file that cannot be mapped: read it.
            buf = f.read()
        try:
            return _parse_metadata(buf)
        finally:
            if isinstance(buf, mmap.mmap):
                buf.close()


@lru_cache(maxsize=32)
def _metadata_cached(path: str, mtime_ns: int, size: int) -> dict[str, Any]:
    """Read the metadata, cached by (path, mtime, size)."""
    return _read_metadata(path)


# ── the public API ──

def read_metadata(path: str) -> dict[str, Any]:
    """Read the metadata of a GGUF file.

    An unreadable file (missing, not a GGUF, truncated) gives an empty
    dict: the caller asks a yes/no question about a decision head, and a
    file that cannot be read has no decision head.

    :param path: the path of the GGUF file.
    :return: the metadata key -> value map. The huge arrays (the
        vocabulary) come back as :class:`SkippedArray`.
    """
    if not path:
        return {}
    full = os.path.abspath(os.path.expanduser(str(path)))
    try:
        st = os.stat(full)
    except OSError:
        return {}
    try:
        return dict(_metadata_cached(full, st.st_mtime_ns, st.st_size))
    except (GgufError, OSError, struct.error, MemoryError, ValueError) as e:
        logger.debug("the GGUF header of %s cannot be read: %s", full, e)
        return {}


def decision_type(path: str) -> Optional[str]:
    """The decision type of a GGUF file, or None when it has no decision head.

    A model with a decision head carries the metadata key
    ``<arch>.decision.type`` - the architecture is the one named by
    ``general.architecture``. For H2O-Lightning-4B the key is
    ``qwen35.decision.type`` and the value is ``"h2o-lightning"``.

    :param path: the path of the GGUF file.
    :return: the decision type, or None when the file carries no decision
        head (an ordinary model, an unreadable file, a missing file).
    """
    meta = read_metadata(path)
    if not meta:
        return None

    # The architecture first (this is the key llama.cpp reads), then any
    # "<something>.decision.type" as a fallback for a file that does not
    # declare its architecture.
    keys: list[str] = []
    arch = meta.get("general.architecture")
    if isinstance(arch, str) and arch:
        keys.append(f"{arch}{DECISION_KEY_SUFFIX}")
    keys.extend(k for k in meta if k.endswith(DECISION_KEY_SUFFIX))

    for key in keys:
        value = meta.get(key)
        if isinstance(value, str) and value:
            return value
    return None


def has_decision_head(path: str) -> bool:
    """Whether the GGUF file carries a decision head.

    This is the principled test: it looks at the weights, not at the
    registry name and not at the directory the weights live in.
    """
    return decision_type(path) is not None
