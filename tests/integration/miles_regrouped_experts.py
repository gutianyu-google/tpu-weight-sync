"""Run with the Miles checkout and its dependencies on PYTHONPATH (see frameworks.py); no Miles test module needed."""

import contextlib
from argparse import Namespace
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Shard
from torch.testing._internal.distributed.fake_pg import FakeStore

from tpu_weight_sync.contracts import ShardBlock
from tpu_weight_sync.integrations.miles import delta as delta_mod
from tpu_weight_sync.integrations.miles.delta import UpdateWeightTpuDelta

GATE_UP, DOWN = "model.layers.0.mlp.experts.gate_up_proj", "model.layers.0.mlp.experts.down_proj"


def _args() -> Namespace:
    """The trainer flags the protocol reads up to send_bucket on one rank."""
    return Namespace(
        tpu_sync_registration_timeout=10.0,
        tpu_sync_return_after_d2h=False,
        update_weight_engine_request_timeout=30.0,
        ft_components=(),
    )


@contextlib.contextmanager
def _single_rank_dist():
    """A one-rank trainer without a process group: every collective is the identity."""
    with contextlib.ExitStack() as stack:
        stack.enter_context(patch.object(delta_mod.NodeProbeMixin, "_get_node_ip", return_value="127.0.0.1"))
        stack.enter_context(
            patch(
                "miles.backends.fsdp_utils.dtensor.current_platform.current_device",
                return_value=torch.device("cpu"),
            )
        )
        stack.enter_context(patch.object(delta_mod, "get_gloo_group", return_value=None))
        stack.enter_context(patch("miles.utils.distributed_utils.get_gloo_group", return_value=None))
        stack.enter_context(patch("torch.distributed.is_initialized", return_value=True))
        stack.enter_context(patch("torch.distributed.get_rank", return_value=0))
        stack.enter_context(patch("torch.distributed.get_world_size", return_value=1))
        stack.enter_context(patch("torch.distributed.barrier"))
        stack.enter_context(patch("torch.distributed.broadcast_object_list"))
        stack.enter_context(patch("torch.distributed.all_reduce"))
        stack.enter_context(
            patch(
                "torch.distributed.all_gather_object",
                side_effect=lambda out, obj, group=None: out.__setitem__(0, obj),
            )
        )
        yield


@contextlib.contextmanager
def _fake_process_group():
    """A one-rank fake process group, enough to build a DTensor on the CPU."""
    dist.init_process_group("fake", rank=0, world_size=1, store=FakeStore())
    try:
        yield
    finally:
        dist.destroy_process_group()


def _collect(blocks, bucket, *, keep_protocol: bool = False):
    """What send_bucket collects on one rank for the blocks a regrouping iterator published."""
    protocol = UpdateWeightTpuDelta(_args())
    try:
        with _single_rank_dist():
            protocol.iteration_options(SimpleNamespace(regrouped_expert_blocks=blocks), exporting=False)
            assert protocol.begin_sync(1, lambda **_: iter(()))
            protocol.send_bucket(bucket)
            collected = list(protocol._collected_weights)
    finally:
        if not keep_protocol:
            protocol.shutdown()
    return (collected, protocol) if keep_protocol else collected


def test_regrouped_experts_become_dim0_blocks_or_placeholder_lanes():
    gate_up = torch.randn(1, 6, 3).to(torch.bfloat16)
    collected = _collect(
        {GATE_UP: (4, 2), DOWN: (4, None)},
        [(GATE_UP, gate_up), (DOWN, torch.empty(0, 3, 3, dtype=torch.bfloat16))],
    )
    assert [(name, tuple(t.shape), t.is_meta, block) for name, t, block in collected] == [
        (GATE_UP, (1, 6, 3), False, ShardBlock(0, 4, 2)),
        (DOWN, (1, 3, 3), True, ShardBlock(0, 4, 0)),
    ]
    assert torch.equal(collected[0][1].view(torch.int16), gate_up.view(torch.int16))


def test_regrouped_expert_shape_must_match_the_announced_block():
    with pytest.raises(ValueError, match="one whole expert or none"):
        _collect({DOWN: (4, 1)}, [(DOWN, torch.empty(2, 3, 3, dtype=torch.bfloat16))])
    with pytest.raises(ValueError, match="outside 4 experts"):
        _collect({DOWN: (4, 4)}, [(DOWN, torch.empty(1, 3, 3, dtype=torch.bfloat16))])


def test_announced_expert_count_must_be_positive():
    """A placeholder lane inside a block of 0 experts would be a manifest with no cover to check against."""
    with pytest.raises(ValueError, match="announced 0 experts"):
        _collect({DOWN: (0, None)}, [(DOWN, torch.empty(0, 3, 3, dtype=torch.bfloat16))])
    with pytest.raises(ValueError, match="announced 0 experts"):
        _collect({DOWN: (0, 0)}, [(DOWN, torch.empty(1, 3, 3, dtype=torch.bfloat16))])


def test_an_announced_expert_that_arrives_sharded_is_refused():
    """The iterator announces whole experts as plain tensors; a DTensor under an announced name is a bug, not a
    tensor for the replicated path."""
    with _fake_process_group():
        mesh = init_device_mesh("cpu", (1,))
        sharded = DTensor.from_local(torch.zeros(1, 3, 3, dtype=torch.bfloat16), mesh, [Shard(0)])
        with pytest.raises(ValueError, match="arrived as a DTensor"):
            _collect({DOWN: (4, 1)}, [(DOWN, sharded)])


def test_unannounced_plain_tensors_keep_the_replicated_path():
    (entry,) = _collect(None, [("model.norm.weight", torch.ones(8, dtype=torch.bfloat16))])
    assert entry[0] == "model.norm.weight" and entry[2] is None and not entry[1].is_meta


def test_shutdown_drops_the_published_blocks():
    """The mapping belongs to one iteration; the protocol does not keep it past its lifetime."""
    blocks = {DOWN: (4, None)}
    _, protocol = _collect(blocks, [(DOWN, torch.empty(0, 3, 3, dtype=torch.bfloat16))], keep_protocol=True)
    assert protocol._regrouped_experts is blocks
    protocol.shutdown()
    assert protocol._regrouped_experts is None
