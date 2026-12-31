"""Route whole experts from a trainer whose FSDP shards experts by rows (more trainer ranks than experts)."""

import pytest

torch = pytest.importorskip("torch")

from tpu_weight_sync.delta import Sender, ShardBlock  # noqa: E402
from tpu_weight_sync.delta.manifest import _validate  # noqa: E402

EXPERTS, WORLD = 4, 8
NAMES = ("model.layers.0.mlp.experts.gate_up_proj", "model.layers.0.mlp.experts.down_proj")

# trainer rank -> the whole expert it keeps after the regroup; the other ranks keep none
OWNERS = {
    # mesh (edp_shard=4, ep=2): rank j of a row-shard group keeps expert j of the group's two experts. Experts
    # 1 and 2 swap owners, so this mapping is its own inverse and would hide a rank/expert mix-up
    "swap": {0: 0, 1: 2, 2: 1, 3: 3},
    # owners spread over the ranks with no rank keeping the expert of its own index, and no two swapping
    "rotated": {1: 3, 2: 0, 5: 1, 7: 2},
}


def _truth(version: int) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(7 + version)
    return {
        NAMES[0]: torch.randn(EXPERTS, 6, 3, generator=generator).to(torch.bfloat16),
        NAMES[1]: torch.randn(EXPERTS, 3, 3, generator=generator).to(torch.bfloat16),
    }


def _regrouped(
    rank: int, truth: dict[str, torch.Tensor], owners: dict[int, int]
) -> list[tuple[str, torch.Tensor, ShardBlock]]:
    expert = owners.get(rank)
    if expert is None:
        # what the Miles adapter collects for a rank without an expert: a placeholder lane inside the block
        return [
            (n, torch.empty((1, *t.shape[1:]), dtype=t.dtype, device="meta"), ShardBlock(0, EXPERTS, 0))
            for n, t in truth.items()
        ]
    return [(n, t[expert : expert + 1].clone(), ShardBlock(0, EXPERTS, expert)) for n, t in truth.items()]


def _lanes(ep_size: int) -> list[dict]:
    return [
        {
            "ep_size": ep_size,
            "ep_rank": i,
            "tp_size": ep_size,
            "tp_rank": i,
            "tp_shard_non_expert": False,
            "data_addr": (ep_size, i),
        }
        for i in range(ep_size)
    ]


def _deliver(local_weights_by_rank, lanes):
    """Apply every rank's encode jobs to simulated engine EP ranks; return the buffers and the frame set."""
    received: dict[tuple, torch.Tensor] = {}
    frames = set()
    for rank, local_weights in enumerate(local_weights_by_rank):
        sender = Sender(rank=rank, world_size=len(local_weights_by_rank), timeout_s=5)
        try:
            jobs, _, targets = sender._collect_encode_jobs(local_weights, rank=rank, all_endpoints=lanes)
        finally:
            sender.close()
        for key, (name, _, gshape, tensor, src, dst) in jobs.items():
            part = tensor if src is None else tensor.narrow(*src)
            for dest in targets[key]:
                frames.add((dest, name, dst, part.view(torch.int16).numpy().tobytes()))
                ep_size = dest[0]
                buf = received.setdefault(
                    (dest, name), torch.full((gshape[0] // ep_size, *gshape[1:]), -1.0, dtype=tensor.dtype)
                )
                view = buf if dst is None else buf.narrow(*dst)
                assert torch.all(
                    view.view(torch.int16) == torch.tensor(-1.0, dtype=tensor.dtype).view(torch.int16)
                ), "expert delivered twice"
                view.copy_(part)
    return received, frames


def test_owner_mappings_cover_every_expert_once():
    for owners in OWNERS.values():
        assert sorted(owners.values()) == list(range(EXPERTS)) and set(owners) <= set(range(WORLD))
    rotated = OWNERS["rotated"]
    assert all(rank != expert for rank, expert in rotated.items())
    assert not any(rotated.get(expert) == rank for rank, expert in rotated.items()), "a swap hides a mix-up"


@pytest.mark.parametrize("owners", OWNERS.values(), ids=OWNERS.keys())
def test_manifest_accepts_placeholder_lanes_outside_the_experts(owners):
    truth = _truth(0)
    manifests = [
        [
            (n, tuple(t.shape), "bfloat16", (b.dim, b.count), b.index, not t.is_meta)
            for n, t, b in _regrouped(rank, truth, owners)
        ]
        for rank in range(WORLD)
    ]
    shapes, dtypes = _validate(manifests)
    assert shapes == {n: list(t.shape) for n, t in truth.items()} and set(dtypes.values()) == {"bfloat16"}
    # a second rank claiming an expert that another rank already owns is not a cover
    taken = next(expert for expert in owners.values())
    idle = next(rank for rank in range(WORLD) if rank not in owners)
    manifests[idle] = [(n, s, d, layout, taken, True) for n, s, d, layout, _, _ in manifests[idle]]
    with pytest.raises(ValueError, match="shard coverage"):
        _validate(manifests)


@pytest.mark.parametrize("owners", OWNERS.values(), ids=OWNERS.keys())
@pytest.mark.parametrize("ep_size", [1, 2, 4])
def test_regrouped_experts_route_like_one_whole_expert_per_rank(ep_size, owners):
    truth = _truth(0)
    lanes = _lanes(ep_size)
    received, frames = _deliver([_regrouped(rank, truth, owners) for rank in range(WORLD)], lanes)
    whole_per_rank = [
        [(n, t[rank : rank + 1].clone(), ShardBlock(0, EXPERTS, rank)) for n, t in truth.items()]
        for rank in range(EXPERTS)
    ]
    reference, reference_frames = _deliver(whole_per_rank, lanes)
    assert frames == reference_frames
    per_engine = EXPERTS // ep_size
    for (dest, name), buf in received.items():
        want = truth[name][dest[1] * per_engine : (dest[1] + 1) * per_engine]
        assert torch.equal(buf.view(torch.int16), want.view(torch.int16)), (dest, name)
        assert torch.equal(buf.view(torch.int16), reference[(dest, name)].view(torch.int16))
    assert len(received) == ep_size * len(NAMES)
