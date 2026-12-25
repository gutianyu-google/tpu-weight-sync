import json
import struct
from pathlib import Path

import numpy as np
import pytest
import zstandard as zstd

from tpu_weight_sync.delta import v1

FRAMES = json.loads((Path(__file__).parent / "fixtures/tbd1/frames.json").read_text())["frames"]
KEY = v1.WireKey(bytes(range(16)), 7, 8)
FULL = v1.WireKey(KEY.stream_id, v1.FULL_BASE, 1)
BF = "bfloat16"


def read(wire):
    head = v1.parse_header(wire[:37], max_payload_bytes=1 << 20)
    return v1.decode_frame(head, wire[37:])


@pytest.mark.parametrize("case", FRAMES)
def test_existing_peers(case):
    wire = bytes.fromhex(FRAMES[case])
    frame = read(wire)
    key = KEY if case in ("empty", "delta", "base_delta") else FULL
    hops = {"relay": 2, "last": 0, "relay_done": 2}.get(case)
    assert frame.relay_hops == hops
    if case in ("empty", "done", "relay_done"):
        count = int(case != "empty")
        assert frame == v1.DoneFrame(3, count, hops)
        parts = v1.pack_done(key, sender=3, count=count, relay_hops=hops)
    else:
        target = bytearray(1024 if key == KEY else 8)
        assert frame.spec == v1.Shard("w", BF, (2, len(target) // 2), (0, 1, 1))
        v1.apply_into(target, v1.decode_change(frame, expected_bytes=len(target), dtype=BF))
        assert target == b"\x00\x80" + bytes(len(target) - 4) + b"\xc1\x7f"
        change = v1.Gap(bytes(frame.body)) if key == KEY else v1.Raw(frame.body)
        parts = v1.pack_shard(key, frame.spec, change, relay_hops=hops)
    assert b"".join(parts) == wire


@pytest.mark.parametrize("position", [0, 255, 256, 65535, 65536, 1 << 24])
def test_all_widths(position):
    buf = np.zeros(max(512, position + 1), "<u2")
    new = buf.copy()
    new[position] = 0x7F81
    change = v1.encode_change(buf.view("u1"), new.view("u1"), dtype=BF, level=1)
    assert isinstance(change, v1.Gap)
    parts = v1.pack_shard(KEY, v1.Shard("w", BF, buf.shape), change)
    decoded = v1.decode_change(read(b"".join(parts)), expected_bytes=buf.nbytes, dtype=BF)
    assert buf[position] == 0
    v1.apply_into(buf.view("u1"), decoded)
    np.testing.assert_array_equal(buf, new)


@pytest.mark.parametrize("size", [4, 256])
def test_snapshot_and_padding(size):
    prev = bytearray(2 * size)
    rows = np.zeros((2, size + 4), "u1")
    rows[1, size - 1] = 254
    change = v1.encode_and_update(prev, rows[:, :size], level=-5)
    assert prev == rows[:, :size].tobytes()
    assert isinstance(change, v1.Raw if size == 4 else v1.Gap)
    assert isinstance(v1.encode_and_update(prev, rows[:, :size], level=-5), v1.Unchanged)
    parts = v1.pack_shard(KEY, v1.Shard("w", BF, (2, size // 2)), change)
    dst = np.full_like(rows, 123)
    dst[:, :size] = 0
    v1.apply_into(dst[:, :size], v1.decode_change(read(b"".join(parts)), expected_bytes=len(prev), dtype=BF))
    np.testing.assert_array_equal(dst[:, :size], rows[:, :size])
    assert (dst[:, size:] == 123).all()


def test_ownership_and_fallback():
    buf = bytearray(4)
    assert isinstance(v1.encode_change(None, buf, dtype=BF, level=1), v1.Raw)
    assert isinstance(v1.encode_change(buf, buf, dtype="float32", level=1), v1.Unchanged)
    raw = v1.encode_change(b"abcd", buf, dtype="float32", level=1)
    assert raw.body.readonly and raw.body.obj is buf
    with pytest.raises(ValueError):
        v1.encode_and_update(buf, buf, level=1)
    with pytest.raises(ValueError):
        v1.pack_done(KEY, sender=1, count=0, relay_hops=0)
    with pytest.raises(ValueError):
        v1.Shard("w", BF, (3,), (0, 2, 2))


@pytest.mark.parametrize("i", [0, 4, 36, 40, 41, -1])
def test_corruption(i):
    wire = bytearray.fromhex(FRAMES["raw"])
    wire[i] ^= 128
    with pytest.raises(v1.DecodeError):
        read(wire)


@pytest.mark.parametrize("payload", [b"", b"ab", b"\x00\x00", b"\x01\xff"])
def test_bad_gaps(payload):
    packed = struct.pack("<IB", 2, 1) + payload + bytes(4)
    gap = v1.Gap(zstd.ZstdCompressor().compress(packed))
    frame = read(b"".join(v1.pack_shard(KEY, v1.Shard("w", BF, (8,)), gap)))
    with pytest.raises(v1.DecodeError):
        v1.decode_change(frame, expected_bytes=16, dtype=BF)


def test_truncated_or_unbounded():
    wire = bytes.fromhex(FRAMES["delta"])
    with pytest.raises(v1.DecodeError):
        read(wire[:-1])
    with pytest.raises(v1.DecodeError):
        v1.parse_header(wire[:37], max_payload_bytes=1)
    frame = read(wire)
    with pytest.raises(v1.DecodeError):
        v1.decode_change(frame, expected_bytes=1024, dtype="float32")
    for body in (
        bytes(frame.body) + b"x",
        bytes(frame.body[:-1]),
        zstd.ZstdCompressor(write_content_size=False).compress(bytes(20)),
    ):
        with pytest.raises(v1.DecodeError):
            bad = v1.ShardFrame(frame.spec, 2, memoryview(body), None)
            v1.decode_change(bad, expected_bytes=1024, dtype=BF)


def test_empty_rows():
    empty = np.empty((2, 0), "u1")
    assert isinstance(v1.encode_change(empty, empty, dtype=BF, level=-5), v1.Unchanged)
    raw = v1.encode_change(None, empty, dtype=BF, level=-5)
    v1.apply_into(empty, raw.body)
