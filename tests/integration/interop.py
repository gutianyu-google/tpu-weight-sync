"""Run with a trusted copy of one pinned peer's gap_byteplane.py as argv[1]."""

import io
import runpy
import sys

import numpy as np

from tpu_weight_sync.delta import v1


def verify(peer, level, size, density, dtype):
    rng = np.random.default_rng(size)
    old = rng.integers(0, 256, size, dtype="u1")
    new = old.copy()
    new[::density] ^= 0x80
    key = v1.WireKey(bytes(range(16)), 7, 8)
    spec = v1.Shard("w", dtype, (size // (4 if dtype == "float32" else 2),))
    enc, body = peer["encode_gap_byteplane_zstd"](old, new, dtype_name=dtype, zstd_level=level)
    meta = {
        "name": "w",
        "dtype": dtype,
        "global_shape": list(spec.global_shape),
        "slice": None,
        "encoding": enc,
        "adler32": peer["adler32_u32"](body),
    }
    payload = peer["encode_shard_payload"](meta, body)
    header, tail = peer["pack_frame_prefix"](
        msg_type=1, stream_id_bytes=key.stream_id, base_version=7, target_version=8, payload=payload
    )
    wire = header + bytes(tail or b"")
    head = v1.parse_header(wire[:37], max_payload_bytes=size + 4096)
    frame = v1.decode_frame(head, wire[37:])
    assert head.key == key and frame.spec == spec
    decoded = old.copy()
    v1.apply_into(decoded, v1.decode_change(frame, expected_bytes=size, dtype=dtype))
    np.testing.assert_array_equal(decoded, new)

    change = v1.encode_change(old, new, dtype=dtype, level=level)
    outbound = b"".join(v1.pack_shard(key, spec, change))
    reader = io.BytesIO(outbound)
    reader.recv_into = reader.readinto
    kind, stream, base, target, data = peer["read_frame"](reader)
    assert (kind, stream, base, target) == (1, key.stream_id.hex(), 7, 8)
    metadata, received = peer["decode_shard_payload"](data)
    assert metadata["adler32"] == peer["adler32_u32"](received)
    if metadata["encoding"] == 1:
        assert received == new.tobytes()
    else:
        restored = old.copy()
        peer["apply_gap_byteplane_zstd"](restored, received, dtype_name=dtype)
        np.testing.assert_array_equal(restored, new)


if __name__ == "__main__":
    module = runpy.run_path(sys.argv[1])
    native = module["prewarm_c_codec"]()
    for level in (1, -5):
        for size in (8, 2048, 262144):
            for stride in (1, 71, 65537):
                for dtype in ("torch.bfloat16", "float32"):
                    verify(module, level, size, stride, dtype)
    print(f"{sys.argv[1]} native={native} passed 36 cases in both directions")
