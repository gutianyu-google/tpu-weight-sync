"""Check local expert ownership and the EP32 to EP16 wire mapping."""

from unittest.mock import Mock

import pytest

torch = pytest.importorskip("torch")
from torch.distributed.tensor import DTensor, Shard  # noqa: E402
from torch.distributed.tensor.placement_types import _StridedShard  # noqa: E402

from tpu_weight_sync.delta.manifest import singleton_fsdp_expert_block  # noqa: E402
from tpu_weight_sync.delta.sender import _route_shard as route_shard  # noqa: E402


def test_local_experts():
    x = Mock(spec=DTensor, ndim=3, shape=(256, 1, 1))
    x.placements = (_StridedShard(0, split_factor=32), Shard(0))
    x.device_mesh = Mock(ndim=2, shape=(1, 32))
    lanes = [{"ep_size": 16, "ep_rank": i, "data_addr": str(i)} for i in range(16)]
    for rank in range(32):
        x.device_mesh.get_coordinate.return_value = (0, 31 - rank)
        local = x.to_local.return_value = torch.empty(8, 1, 1)
        routes = route_shard(
            name="model.layers.0.mlp.experts.down_proj",
            local_tensor=local,
            block=singleton_fsdp_expert_block(x),
            global_shape=list(x.shape),
            rank=rank,
            endpoints=lanes,
            world_size=32,
        )
        assert routes == [(str(15 - rank // 2), None, (0, 8 * (1 - rank % 2), 8))]

    x.to_local.return_value = torch.empty(7, 1, 1)
    with pytest.raises(ValueError, match="Invalid local expert partition"):
        singleton_fsdp_expert_block(x)
    x.device_mesh.shape = (2, 32)
    assert singleton_fsdp_expert_block(x) is None
    x.device_mesh.shape = (1, 32)
    x.placements = (_StridedShard(0, split_factor=16), Shard(0))
    assert singleton_fsdp_expert_block(x) is None
    x.placements = (_StridedShard(0, split_factor=32), Shard(1))
    assert singleton_fsdp_expert_block(x) is None
    assert singleton_fsdp_expert_block(torch.empty(8, 1, 1)) is None
