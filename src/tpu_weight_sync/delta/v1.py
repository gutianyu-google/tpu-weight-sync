"""Public TBD1 API. Retain borrowed buffers until all readers have completed."""

from ._frames import (
    FULL_BASE,
    HEADER_BYTES,
    DoneFrame,
    FrameParts,
    Header,
    Shard,
    ShardFrame,
    WireKey,
    decode_frame,
    pack_done,
    pack_shard,
    parse_header,
)
from ._gap import (
    DecodedGap,
    DecodeError,
    Gap,
    Raw,
    Unchanged,
    apply_into,
    encode_and_update,
    encode_change,
    unpack_gap,
)

__all__ = [
    "FULL_BASE",
    "HEADER_BYTES",
    "DecodeError",
    "DecodedGap",
    "DoneFrame",
    "FrameParts",
    "Gap",
    "Header",
    "Raw",
    "Shard",
    "ShardFrame",
    "Unchanged",
    "WireKey",
    "apply_into",
    "decode_change",
    "decode_frame",
    "encode_and_update",
    "encode_change",
    "pack_done",
    "pack_shard",
    "parse_header",
]


def decode_change(frame: ShardFrame, *, expected_bytes: int, dtype: str) -> memoryview | DecodedGap:
    """Use the receiver's trusted target size, independent of remote metadata."""
    name = dtype.removeprefix("torch.")
    if name != frame.spec.dtype.removeprefix("torch."):
        raise DecodeError("target dtype mismatch")
    if frame.encoding == 1 and len(frame.body) == expected_bytes:
        return frame.body
    if frame.encoding == 2 and name == "bfloat16":
        return unpack_gap(frame.body, expected_bytes)
    raise DecodeError("invalid encoding, length or dtype")
