"""Verify stable ownership across updates and count actual trainer shard payloads."""

import socket
from collections import defaultdict
from contextlib import ExitStack, closing
from datetime import timedelta
from unittest.mock import patch

import pytest

torch = pytest.importorskip("torch")

from tpu_weight_sync.delta import Sender, ShardBlock  # noqa: E402
from tpu_weight_sync.delta import _compat as wire  # noqa: E402
from tpu_weight_sync.delta.adapters import route_shard  # noqa: E402
from tpu_weight_sync.delta.manifest import ManifestCache, _validate, gather_manifest  # noqa: E402


def _plan(version, *, world=1, cells="a", skipped=(), relay=False):
    return {
        "stream_id": "cd" * 16,
        "world_size": world,
        "is_full": version == 1,
        "base_version": wire.FULL_BASE_VERSION if version == 1 else version - 1,
        "target_version": version,
        "endpoints": {
            cell: [
                {
                    "data_addr": cell,
                    "tp_size": 1,
                    "tp_rank": 0,
                    "ep_size": 1,
                    "ep_rank": 0,
                    "tp_shard_non_expert": True,
                }
            ]
            for cell in cells
        },
        "relay_root_cell_ids": list(cells) if relay else None,
        "skipped_weights": skipped,
    }


def _sender(stack, rank=0, world=1, cells="a"):
    sender = stack.enter_context(closing(Sender(rank=rank, world_size=world, timeout_s=5)))
    sockets, peers = {}, {}
    for cell in cells:
        out, peer = socket.socketpair()
        for sock in (out, peer):
            stack.enter_context(sock)
            sock.settimeout(5)
        sockets[cell], peers[cell] = out, peer
    stack.enter_context(patch.object(sender, "_get_conn", sockets.__getitem__))
    return sender, peers


def _swap(rank, init):
    dist = torch.distributed
    dist.init_process_group("gloo", init_method=init, rank=rank, world_size=2, timeout=timedelta(seconds=30))
    try:
        with ExitStack() as stack:
            sender, _ = _sender(stack, rank, 2)
            shard = torch.full((8, 4), rank + 1, dtype=torch.bfloat16)
            local = [("w", shard, ShardBlock(0, 2, rank))]
            anchor = gather_manifest(local, group=None, include_placement=True)
            assert gather_manifest(local, group=None) == anchor[:2]
            cache = ManifestCache()

            def gather(weights):
                return gather_manifest(weights, group=None, include_placement=True, cache=cache)

            with patch.object(dist, "all_gather_object", wraps=dist.all_gather_object) as exchange:
                with_tower = local + [("tower", shard, None)]
                gather(with_tower)
                assert gather(local) == anchor
                assert exchange.call_count == 2
                gather(local)[0]["w"][0] = 999
                assert gather(local) == anchor
                assert exchange.call_count == 2
                if rank == 1:
                    cache.clear()
                assert gather(local) == anchor
                assert exchange.call_count == 3
                drift = [("w", shard.to("meta"), local[0][2])] if rank == 1 else local
                with pytest.raises(ValueError, match="shard coverage"):
                    gather(drift)
                assert exchange.call_count == 4
                assert gather(local) == anchor
                assert exchange.call_count == 5
            plan = _plan(1, world=2)
            result = sender.send(local, plan)
            assert result[3] == 1
            sender.commit(plan, result)
            swapped = [("w", shard, ShardBlock(0, 2, 1 - rank))]
            current = gather(swapped)
            assert current[:2] == anchor[:2]
            assert current[2]["w"] == ((0, 2), ((1, True), (0, True)))
            assert current[2] != anchor[2]
            with patch.object(sender, "_encode_and_send_no_gloo") as encode:
                with pytest.raises(ValueError, match="source placement"):
                    sender.send(swapped, _plan(2, world=2))
                encode.assert_not_called()
            assert sender.committed_version is None
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="requires CPU Gloo")
def test_swap_with_identical_local_bytes(tmp_path):
    torch.multiprocessing.spawn(_swap, args=((tmp_path / "init").as_uri(),), nprocs=2)


def test_single_rank_cache_respects_group_and_order(monkeypatch):
    dist = torch.distributed
    monkeypatch.setattr(dist, "get_world_size", lambda group: 1)
    monkeypatch.setattr(dist, "get_rank", lambda: 0)
    cache = ManifestCache()
    local = [(name, torch.ones(2), None) for name in ("a", "b")]
    group = object()
    with patch.object(dist, "all_reduce") as vote, patch.object(dist, "all_gather_object") as exchange:
        exchange.side_effect = lambda out, entry, group: out.__setitem__(0, entry)
        gather_manifest(local, group=group, cache=cache)
        gather_manifest(local, group=group, cache=cache)
        assert exchange.call_count == 1
        gather_manifest(local[::-1], group=group, cache=cache)
        gather_manifest(local[::-1], group=object(), cache=cache)
        assert exchange.call_count == 3
        vote.assert_not_called()


@pytest.mark.parametrize("name,axis", [("mlp.experts.down_proj_bias", "ep"), ("embed_tokens.weight", "tp")])
def test_middle_shard_overlaps_two_receivers(name, axis):
    endpoints = [lanes[0] for lanes in _plan(1, cells="ab")["endpoints"].values()]
    for rank, endpoint in enumerate(endpoints):
        endpoint[f"{axis}_size"] = 2
        endpoint[f"{axis}_rank"] = rank

    # Trainer rows [4, 8) straddle the receiver boundary at row 6.
    assert route_shard(
        name=name,
        local_tensor=torch.empty(4, 65536, dtype=torch.bfloat16),
        block=ShardBlock(0, 3, 1),
        global_shape=[12, 65536],
        rank=1,
        world_size=3,
        endpoints=endpoints,
    ) == [("a", (0, 0, 2), (0, 4, 2)), ("b", (0, 2, 2), (0, 0, 2))]


def test_meta_indices_and_owners():
    def placement(indices):
        rows = [[("w", (4,), "bfloat16", (0, 2), i, owner)] for i, owner in indices]
        return _validate(rows, include_placement=True)[2]

    original = placement([(0, True), (1, True), (0, False)])
    assert placement([(0, False), (1, True), (0, True)]) != original
    with pytest.raises(ValueError, match="meta placement"):
        placement([(0, True), (1, True), (2, False)])


def test_skip_preserves_snapshot_and_original_layout():
    with ExitStack() as stack:
        sender, _ = _sender(stack)
        tensor = torch.ones((8, 4), dtype=torch.bfloat16)
        frozen = ("tower", tensor, ShardBlock(0, 1, 0))
        active = ("w", tensor.clone(), None)
        for version in (1, 2, 3):
            plan = _plan(version, skipped=["tower"] if version == 2 else [])
            local = [active] if version == 2 else [active, frozen]
            result = sender.send(local, plan)
            assert result[3] == (2 if version == 1 else 0)
            sender.commit(plan, result)
        with pytest.raises(ValueError, match="source placement"):
            sender.send([active, ("tower", tensor, ShardBlock(1, 1, 0))], _plan(4))


@pytest.mark.parametrize("change", ["missing", "meta", "lane", "address", "return"])
def test_unauthorized_drift(change):
    with ExitStack() as stack:
        sender, _ = _sender(stack, cells="ab")
        local = [("w", torch.ones(8, dtype=torch.bfloat16), None)]
        full = _plan(1, cells="ab")
        sender.commit(full, sender.send(local, full))
        plan = _plan(2, cells="ab")
        if change == "missing":
            local = []
        elif change == "meta":
            local = [("w", local[0][1].to("meta"), None)]
        elif change == "lane":
            plan["endpoints"]["a"][0]["tp_shard_non_expert"] = False
        elif change == "address":
            plan["endpoints"]["a"][0]["data_addr"] = "other"
        else:
            shrunk = _plan(2)
            sender.commit(shrunk, sender.send(local, shrunk))
            plan = _plan(3, cells="ab")
        with pytest.raises(ValueError, match="placement changed"):
            sender.send(local, plan)


@pytest.mark.parametrize("threads", ["0", "2"])
@pytest.mark.parametrize("relay", [False, True])
def test_egress_is_shard_payload_per_destination(monkeypatch, threads, relay):
    monkeypatch.setenv("TPU_DELTA_SENDER_THREADS", threads)
    with ExitStack() as stack:
        sender, peers = _sender(stack, cells="ab")
        tensor = torch.zeros(1024, dtype=torch.bfloat16)
        for version in (1, 2, 3):
            if version == 2:
                tensor[42] = 1
            forward = relay and version == 1
            plan = _plan(version, cells="ab", relay=forward)
            profile = defaultdict(float)
            result = sender.send([("w", tensor, None)], plan, prof_out=profile)
            sender.commit(plan, result)
            observed = {}
            for cell in "a" if forward else "ab":
                observed[cell] = 0
                if version != 3:
                    kind, _, _, _, payload = wire.read_frame(peers[cell])
                    assert kind == (wire.MSG_RELAY_SHARD if forward else wire.MSG_SHARD)
                    observed[cell] = len(payload)
                done = wire.read_frame(peers[cell])
                assert done[0] == (wire.MSG_RELAY_DONE if forward else wire.MSG_SYNC_DONE)
            assert sender.egress_bytes_by_addr == observed
            assert profile["egress_bytes"] == sum(observed.values()) == len(observed) * result[2]
