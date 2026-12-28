"""Exercise the pre-install batch all-gather agreement with two actual Gloo processes."""

import os
import socket
from datetime import timedelta
from unittest.mock import patch

import pytest

torch = pytest.importorskip("torch")
dist = torch.distributed

from tpu_weight_sync.delta import Receiver, ReceiveSpec, v1  # noqa: E402


def agree(group, *, tp_size, local_error, state, **kwargs):
    peers = [None] * tp_size
    dist.all_gather_object(peers, (state, str(local_error) if local_error else None), group=group)
    if local_error is not None:
        assert all(error == str(local_error) for _, error in peers), peers
        raise local_error
    assert all(error is None for _, error in peers), peers
    return [value for value, _ in peers]


def worker(rank, rendezvous, flag):
    dist.init_process_group(
        "gloo", rank=rank, world_size=2, init_method=rendezvous, timeout=timedelta(seconds=30)
    )
    try:
        os.environ[flag] = str(rank)
        key = v1.WireKey(bytes(range(16)), v1.FULL_BASE, 1)
        stream = key.stream_id.hex()
        rx = Receiver(
            device=torch.device("cpu"),
            specs={"w": ReceiveSpec("w", [8], [4], torch.bfloat16, gather_on_tp=True)},
            controller_address="127.0.0.1:1",
            job_name="gloo",
            stream_id=stream,
            bind_ip="127.0.0.1",
            register_with_controller=False,
            tp_size=2,
            tp_rank=rank,
            tp_shard_non_expert=True,
            tp_device_group=dist.group.WORLD,
            tp_cpu_group=dist.group.WORLD,
            agree_across_tp=agree,
        )
        try:
            rx.begin_receive(
                stream_id=stream, base_version=key.base, target_version=1, is_full=True, expected_senders=[0]
            )
            host, port = rx.data_addr.rsplit(":", 1)
            shard = v1.Shard("w", "bfloat16", (8,))
            with socket.create_connection((host, int(port)), timeout=10) as conn:
                conn.sendall(b"".join(v1.pack_shard(key, shard, v1.Raw(memoryview(bytes(8))))))
                conn.sendall(b"".join(v1.pack_done(key, sender=0, count=1)))
                with patch.object(
                    rx, "_gather_chunk", side_effect=AssertionError("unexpected gather")
                ) as gather:
                    with pytest.raises(ValueError, match="TP ranks disagreed on batch all-gather"):
                        rx.install(stream_id=stream, target_version=1, timeout_s=10)
                    gather.assert_not_called()
                assert rx.committed_version is None
        finally:
            rx.shutdown()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("flag", ["TPU_DELTA_BATCH_AG", "TPU_DELTA_PACKED_NONEXPERT"])
def test_divergent_gather_settings_stop_both_ranks(tmp_path, flag):
    torch.multiprocessing.spawn(worker, args=((tmp_path / "rendezvous").as_uri(), flag), nprocs=2)
