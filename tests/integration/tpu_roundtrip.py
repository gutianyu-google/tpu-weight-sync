"""Single-host torchrun smoke test. Each lower rank sends to one upper rank over TCP."""

import socket

import numpy as np
import torch
import torch.distributed as dist
import torch_tpu  # noqa: F401

from tpu_weight_sync.delta import v1

SHAPE = (1024, 1024)
SPEC = v1.Shard("probe", "bfloat16", SHAPE)


def transmit(conn, key, rank, host, snapshot):
    change = v1.encode_change(snapshot, host, dtype=SPEC.dtype, level=-5)
    sent = int(not isinstance(change, v1.Unchanged))
    if sent:
        for part in v1.pack_shard(key, SPEC, change):
            conn.sendall(part)
    conn.sendall(b"".join(v1.pack_done(key, sender=rank, count=sent)))
    return type(change).__name__


def receive(reader, key, peer, mirror):
    kind = "Unchanged"
    while True:
        head = v1.parse_header(reader.read(v1.HEADER_BYTES), max_payload_bytes=mirror.nbytes + 4096)
        assert head.key == key
        frame = v1.decode_frame(head, reader.read(head.payload_bytes))
        if isinstance(frame, v1.DoneFrame):
            assert frame == v1.DoneFrame(peer, int(kind != "Unchanged"), None)
            return kind
        assert frame.spec == SPEC and kind == "Unchanged"
        decoded = v1.decode_change(frame, expected_bytes=mirror.nbytes, dtype=SPEC.dtype)
        v1.apply_into(mirror, decoded)
        kind = "Raw" if frame.encoding == 1 else "Gap"


def probe(conn, peer, sending):
    expected = np.random.default_rng(peer).integers(0, 65536, SHAPE, dtype="<u2")
    mirror = np.zeros_like(expected).view("u1")
    destination = torch.zeros(SHAPE, dtype=torch.bfloat16, device="tpu")
    snapshot = None
    with conn.makefile("rb") as reader:
        for step, mode in enumerate(("Raw", "Gap", "Gap", "Unchanged", "Raw")):
            if step != 3:
                expected.flat[step::997] ^= 0x8001
            refresh = step in (0, 4)
            key = v1.WireKey(
                bytes([step == 4]) * 16, v1.FULL_BASE if refresh else step, 1 if refresh else step + 1
            )
            if sending:
                source = torch.from_numpy(expected.view("i2")).view(torch.bfloat16).to("tpu")
                host = source.cpu().view(torch.uint8).numpy()
                np.testing.assert_array_equal(host, expected.view("u1"))
                actual = transmit(conn, key, peer, host, None if refresh else snapshot)
                snapshot = host
                assert reader.read(1) == b"K"
            else:
                actual = receive(reader, key, peer, mirror)
                destination.copy_(torch.from_numpy(mirror).view(torch.bfloat16))
                installed = destination.cpu().view(torch.uint8).numpy()
                np.testing.assert_array_equal(installed, expected.view("u1"))
                conn.sendall(b"K")
            assert mode == actual
            print(f"PASS rank={dist.get_rank()} step={step} mode={actual} bytes={mirror.nbytes}", flush=True)


def main():
    dist.init_process_group("tpu_dist")
    try:
        rank, size = dist.get_rank(), dist.get_world_size()
        assert size >= 2 and size % 2 == 0
        peer = rank % (size // 2)
        sending = rank < size // 2
        address = ("127.0.0.1", 29100 + peer)
        with socket.socket() as listener:
            if not sending:
                listener.bind(address)
                listener.listen()
                listener.settimeout(120)
            dist.barrier()
            with socket.create_connection(address, timeout=120) if sending else listener.accept()[0] as conn:
                conn.settimeout(120)
                probe(conn, peer, sending)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
