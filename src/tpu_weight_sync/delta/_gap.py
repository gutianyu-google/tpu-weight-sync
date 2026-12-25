"""Encode changes as exact BF16 bit patterns, never floating point arithmetic."""

from dataclasses import dataclass
from struct import Struct

import numpy as np
import zstandard as zstd

_GAP = Struct("<IB")
U32_MAX = 2**32 - 1


class DecodeError(ValueError):
    """Invalid TBD1 input. Stop processing the affected stream."""


@dataclass(frozen=True)
class Unchanged:
    """Omit this shard from the stream."""


@dataclass(frozen=True)
class Raw:
    body: memoryview


@dataclass(frozen=True)
class Gap:
    body: bytes


@dataclass(frozen=True)
class DecodedGap:
    nbytes: int
    positions: np.ndarray
    values: np.ndarray


def byte_view(data) -> memoryview:
    view = memoryview(data)
    if view.itemsize != 1 or not view.c_contiguous:
        raise ValueError("expected contiguous bytes")
    if not view.nbytes:
        return memoryview(np.asarray(view).reshape(-1).view("u1"))
    return view.cast("B")


def _rows(data) -> np.ndarray:
    view = np.asarray(memoryview(data))
    if view.ndim == 1:
        view = view.reshape(1, -1)
    if view.dtype != np.uint8 or view.ndim != 2:
        raise ValueError("expected uint8 rows")
    if view.size and (view.strides[1] != 1 or view.strides[0] < view.shape[1]):
        raise ValueError("rows must be contiguous and disjoint with positive stride")
    return view


def encode_change(old, new, *, dtype: str, level: int) -> Unchanged | Raw | Gap:
    current = byte_view(new).toreadonly()
    if old is None:
        return Raw(current)
    previous = byte_view(old)
    if len(previous) != len(current):
        raise ValueError("snapshot size changed")
    if dtype.removeprefix("torch.") != "bfloat16" or len(current) % 2:
        return Unchanged() if np.array_equal(previous, current) else Raw(current)
    if len(current) // 2 > U32_MAX:
        raise ValueError("shard exceeds the TBD1 element limit")
    words = np.frombuffer(current, "<u2")
    indices = np.flatnonzero(words != np.frombuffer(previous, "<u2"))
    if not indices.size:
        return Unchanged()
    # First gap is absolute. Subsequent gaps are positive offsets from the previous change.
    gaps = np.diff(indices, prepend=0).astype("<u4")
    width = max(1, (int(gaps.max()).bit_length() + 7) // 8)
    planes = gaps.view("u1").reshape(-1, 4)[:, :width].T
    packed = _GAP.pack(indices.size, width) + planes.tobytes() + words[indices].tobytes()
    body = zstd.ZstdCompressor(level=level).compress(packed)
    return Gap(body) if len(body) < len(current) else Raw(current)


def encode_and_update(snapshot, rows, *, level: int) -> Unchanged | Raw | Gap:
    """Portable BF16 path. Caller exclusively owns snapshot through the last send."""
    old = byte_view(snapshot)
    source = _rows(rows)
    if old.readonly or source.shape[1] % 2 or np.shares_memory(np.asarray(old), source):
        raise ValueError("need writable snapshot and independent whole BF16 rows")
    current = np.ascontiguousarray(source).reshape(-1)
    change = encode_change(old, current, dtype="bfloat16", level=level)
    if isinstance(change, Unchanged):
        return change
    old[:] = current
    return Raw(old.toreadonly()) if isinstance(change, Raw) else change


def unpack_gap(body, nbytes: int) -> DecodedGap:
    elements = nbytes // 2
    if nbytes % 2 or not 0 < elements <= U32_MAX:
        raise DecodeError("invalid BF16 target size")
    try:
        size = zstd.get_frame_parameters(body).content_size
        if not _GAP.size <= size <= _GAP.size + 6 * elements:
            raise DecodeError("missing or excessive decompressed size")
        raw = zstd.ZstdDecompressor().decompress(body, allow_extra_data=False)
    except zstd.ZstdError as error:
        raise DecodeError("invalid Zstandard stream") from error
    count, width = _GAP.unpack_from(raw)
    if not 0 < count <= elements or not 1 <= width <= 4 or len(raw) != _GAP.size + count * (width + 2):
        raise DecodeError("invalid gap header or length")
    planes = np.frombuffer(raw, "u1", count * width, _GAP.size).reshape(width, count)
    gaps = np.zeros(count, dtype="<u4")
    gaps.view("u1").reshape(-1, 4)[:, :width] = planes.T
    positions = np.cumsum(gaps, dtype=np.uint64)
    if positions[-1] >= elements or not gaps[1:].all():
        raise DecodeError("duplicate or out-of-range position")
    values = np.frombuffer(raw, "<u2", count, _GAP.size + width * count)
    return DecodedGap(nbytes, positions, values)


def apply_into(dst, change: memoryview | DecodedGap) -> None:
    """Only write validated changes into a caller-locked destination."""
    target = _rows(dst)
    if not target.flags.writeable or target.nbytes != change.nbytes:
        raise ValueError("destination is read-only or has the wrong length")
    if isinstance(change, memoryview):
        target[:] = np.frombuffer(change, "u1").reshape(target.shape)
    else:
        if target.shape[1] % 2:
            raise ValueError("BF16 words cannot straddle rows")
        target.view("<u2").flat[change.positions.astype(np.intp, copy=False)] = change.values
