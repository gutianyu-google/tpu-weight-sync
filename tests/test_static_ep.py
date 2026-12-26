"""Verify physical routing independently of the trainer and receiver implementations."""

import pytest

torch = pytest.importorskip("torch")

from tpu_weight_sync.delta import Sender, ShardBlock  # noqa: E402
from tpu_weight_sync.delta.placement import ExpertPlacement  # noqa: E402


def test_paired_round_trip():
    name = "model.layers.0.mlp.experts.down_proj"
    order = [(i + 10) % 256 for i in range(256)]
    layout = ExpertPlacement(tuple(order))
    logical = torch.arange(256).reshape(256, 1, 1)
    physical = logical[order]
    assert torch.equal(physical[layout.inverse()], logical)
    lanes = [
        {"ep_size": 16, "ep_rank": i, "tp_size": 1, "data_addr": (replica, i)}
        for replica in range(2)
        for i in range(16)
    ]
    received = torch.full((2, 16, 16, 1, 1), -1)
    for rank, shard in enumerate(physical.chunk(32)):
        sender = Sender(rank=rank, world_size=32, timeout_s=5, expert_placements={name: layout})
        jobs, _, targets = sender._collect_encode_jobs(
            [(name, shard, ShardBlock(0, 32, rank))], rank=rank, all_endpoints=lanes
        )
        assert len(jobs) == 4
        for key, (_, _, _, tensor, src, dst) in jobs.items():
            for dest in targets[key]:
                view = received[dest].narrow(*dst)
                assert (view == -1).all()
                view.copy_(tensor.narrow(*src))
    assert torch.equal(received.reshape(2, 256, 1, 1), logical.expand(2, -1, -1, -1))


@pytest.mark.parametrize("order", [(), (0, 0), (1, 0), (0, 2, 1, 3), (0, 1, 2)])
def test_invalid_order(order):
    with pytest.raises(ValueError):
        ExpertPlacement(order)


def test_reject_split_groups():
    layout = ExpertPlacement((2, 3, 0, 1))
    with pytest.raises(ValueError, match="trainer"):
        list(layout.routes(ShardBlock(0, 4, 0), []))
    with pytest.raises(ValueError, match="receiver"):
        list(layout.routes(ShardBlock(0, 2, 0), [{"ep_size": 4}]))


def test_mapping_must_match_full_transfer():
    name = "model.layers.0.mlp.experts.gate_up_proj"
    placements = {name: ExpertPlacement((2, 3, 0, 1))}
    sender = Sender(rank=0, world_size=1, timeout_s=5, expert_placements=placements)
    placements.clear()
    lane = {"ep_size": 1, "ep_rank": 0, "tp_size": 1, "data_addr": "local"}
    with pytest.raises(ValueError, match="Missing mapped"):
        sender._check_placement([], {"is_full": True}, {"engine": [lane]})
    with pytest.raises(ValueError, match="Invalid expert placement"):
        sender._collect_encode_jobs(
            [(name, torch.ones(8, 1, 1), ShardBlock(0, 1, 0))], rank=0, all_endpoints=[lane]
        )
