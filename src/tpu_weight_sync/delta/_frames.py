"""TBD1 framing. A relay envelope with zero hops still carries a two-byte prefix."""

import json
import zlib
from dataclasses import dataclass
from struct import Struct

from ._gap import U32_MAX, DecodeError, Gap, Raw, byte_view

_HEADER = Struct("<4sB16sIIQ")
_DONE = Struct("<II")
_HOPS = Struct("<H")
_LENGTH = Struct("<I")
_MAX_META = 1 << 20
HEADER_BYTES = _HEADER.size
FULL_BASE = U32_MAX
FrameParts = tuple[bytes, ...] | tuple[bytes, memoryview]


def _uint(value, limit=U32_MAX):
    if type(value) is not int or not 0 <= value <= limit:
        raise ValueError(f"expected integer between 0 and {limit}")
    return value


@dataclass(frozen=True)
class WireKey:
    stream_id: bytes
    base: int
    target: int

    def __post_init__(self):
        if not isinstance(self.stream_id, bytes) or len(self.stream_id) != 16:
            raise ValueError("stream ID must be 16 bytes")
        _uint(self.base)
        _uint(self.target)


@dataclass(frozen=True)
class Shard:
    name: str
    dtype: str
    global_shape: tuple[int, ...]
    slice: tuple[int, int, int] | None = None

    def __post_init__(self):
        if not all(isinstance(s, str) and s for s in (self.name, self.dtype)):
            raise ValueError("missing tensor name or dtype")
        for dim in self.global_shape:
            _uint(dim, 2**63 - 1)
        if self.slice is not None:
            axis, start, length = self.slice
            _uint(axis, len(self.global_shape) - 1)
            if not _uint(length, 2**63 - 1) or _uint(start, 2**63 - 1) + length > self.global_shape[axis]:
                raise ValueError("invalid tensor slice")


@dataclass(frozen=True)
class Header:
    key: WireKey
    kind: int
    payload_bytes: int


@dataclass(frozen=True)
class ShardFrame:
    spec: Shard
    encoding: int
    body: memoryview
    relay_hops: int | None


@dataclass(frozen=True)
class DoneFrame:
    sender: int
    count: int
    relay_hops: int | None


def _header(key, kind, hops, size):
    prefix = b""
    if hops is not None:
        if key.base != FULL_BASE:
            raise ValueError("relay requires a full refresh")
        kind += 2
        prefix = _HOPS.pack(_uint(hops, 65535))
    return _HEADER.pack(b"TBD1", kind, key.stream_id, key.base, key.target, size + len(prefix)) + prefix


def pack_shard(key: WireKey, spec: Shard, change: Raw | Gap, *, relay_hops: int | None = None) -> FrameParts:
    if not isinstance(change, (Raw, Gap)):
        raise TypeError("only raw or gap changes have frames")
    if isinstance(change, Gap) and (key.base == FULL_BASE or spec.dtype.removeprefix("torch.") != "bfloat16"):
        raise ValueError("gaps require an incremental BF16 update")
    body = byte_view(change.body).toreadonly()
    meta = {
        "name": spec.name,
        "dtype": spec.dtype,
        "global_shape": spec.global_shape,
        "slice": spec.slice,
        "encoding": 1 if isinstance(change, Raw) else 2,
        "adler32": zlib.adler32(body),
    }
    data = json.dumps(meta, separators=(",", ":")).encode()
    if len(data) > _MAX_META:
        raise ValueError("metadata exceeds 1 MiB")
    prefix = _LENGTH.pack(len(data)) + data
    return _header(key, 1, relay_hops, len(prefix) + len(body)) + prefix, body


def pack_done(key: WireKey, *, sender: int, count: int, relay_hops: int | None = None) -> FrameParts:
    return (_header(key, 2, relay_hops, _DONE.size) + _DONE.pack(_uint(sender), _uint(count)),)


def parse_header(data, *, max_payload_bytes: int) -> Header:
    data = byte_view(data)
    if len(data) != HEADER_BYTES:
        raise DecodeError("wrong header length")
    magic, kind, stream, base, target, size = _HEADER.unpack(data)
    if magic != b"TBD1" or kind not in (1, 2, 3, 4) or size > _uint(max_payload_bytes, 2**64 - 1):
        raise DecodeError("bad magic, type or payload size")
    if kind > 2 and base != FULL_BASE:
        raise DecodeError("unexpected incremental relay")
    inner = size - (_HOPS.size if kind > 2 else 0)
    if (kind % 2 and inner < _LENGTH.size) or (kind % 2 == 0 and inner != _DONE.size):
        raise DecodeError("invalid payload length")
    return Header(WireKey(stream, base, target), kind, size)


def decode_frame(header: Header, payload) -> ShardFrame | DoneFrame:
    view = byte_view(payload).toreadonly()
    if len(view) != header.payload_bytes:
        raise DecodeError("payload size mismatch")
    hops = None
    if header.kind > 2:
        (hops,) = _HOPS.unpack_from(view)
        view = view[_HOPS.size :]
    if header.kind in (2, 4):
        return DoneFrame(*_DONE.unpack(view), hops)
    (length,) = _LENGTH.unpack_from(view)
    end = _LENGTH.size + length
    if length > _MAX_META or end > len(view):
        raise DecodeError("invalid metadata size")
    try:
        meta = json.loads(bytes(view[_LENGTH.size : end]).decode("utf-8"))
        shape, extent = meta["global_shape"], meta["slice"]
        if not isinstance(shape, list) or (extent is not None and not isinstance(extent, list)):
            raise ValueError("expected array dimensions")
        spec = Shard(meta["name"], meta["dtype"], tuple(shape), None if extent is None else tuple(extent))
        encoding, checksum = _uint(meta["encoding"]), _uint(meta["adler32"])
    except (ValueError, KeyError, TypeError, RecursionError) as error:
        raise DecodeError("invalid shard metadata") from error
    if encoding not in (1, 2) or (encoding == 2 and header.key.base == FULL_BASE):
        raise DecodeError("unexpected encoding")
    body = view[end:]
    if zlib.adler32(body) != checksum:
        raise DecodeError("shard checksum mismatch")
    return ShardFrame(spec, encoding, body, hops)
