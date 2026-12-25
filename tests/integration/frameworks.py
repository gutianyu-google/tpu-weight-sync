"""Run with both source checkouts and their test dependencies on PYTHONPATH."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from miles.backends.training_utils.weight_update.protocols.tpu_delta import UpdateWeightTpuDelta
from miles.utils.distributed_utils import RanksFailedError
from sglang_tpu.rl.weight_sync import tpu_delta_handlers as handlers
from tests.fast.backends.training_utils.weight_update.protocols.test_tpu_delta import _args, _single_rank_dist

from tpu_weight_sync.delta import Receiver


class Engine:
    """Replace the scheduler RPC only. The plugin and tensor data path are real."""

    def __init__(self):
        model = torch.nn.Linear(64, 1024, bias=False, dtype=torch.bfloat16)
        self.weight = model.weight
        config = SimpleNamespace(quantization=None, dtype=model.weight.dtype)
        runner = SimpleNamespace(model=model, model_config=config)
        self.context = SimpleNamespace(
            state={}, runners=[("target", runner)], tp_size=1, tp_rank=0, register_invalidator=None
        )
        self.reject = False
        self.paused = False
        self.version = None

    async def pause_generation(self, mode):
        self.paused = True

    async def flush_cache(self):
        assert self.paused

    async def begin_weight_update(self, selector, sync_base):
        assert self.paused and sync_base
        return {"success": True}

    async def end_weight_update(self, expected_lora_checksums=None):
        assert self.paused
        return {"success": True}

    async def update_weight_version(self, weight_version):
        self.version = int(weight_version)

    async def continue_generation(self):
        self.paused = False

    async def get_server_info(self):
        return {"quantization": None, "dtype": "bfloat16"}

    async def plugin_weight_update(self, handler, payload, flush_cache=False):
        if handler == "tpu_delta.init_receiver":
            payload = dict(payload, bind_ip="127.0.0.1")
        batch = handlers.DELTA_WEIGHT_UPDATE_HANDLERS[handler](context=self.context, payload=payload)
        if self.reject and batch:
            return {"success": False, "message": "final loader rejected weights"}
        for name, value in batch:
            assert name == "weight"
            self.weight.detach().copy_(value)
        return {"success": True}

    def close(self):
        for value in self.context.state.values():
            if isinstance(value, Receiver):
                value.shutdown()


def test_miles_to_sglang():
    engine = Engine()
    protocol = UpdateWeightTpuDelta(_args())
    parallel = SimpleNamespace(pp_size=1, moe_ep_size=1, moe_ep_rank=0)
    execution = SimpleNamespace(moe=SimpleNamespace(ep_join_mode=None))
    source = torch.zeros_like(engine.weight)
    identity = id(engine.weight)

    def send(step):
        assert protocol.begin_sync(step, lambda **_: iter(()))
        protocol.send_bucket([("weight", source)])
        protocol.after_base_weights()
        assert not engine.paused and engine.version == step
        assert id(engine.weight) == identity
        assert torch.equal(engine.weight.view(torch.uint8), source.view(torch.uint8))

    try:
        with (
            _single_rank_dist(),
            patch.object(handlers, "get_parallel", return_value=parallel),
            patch.object(handlers, "get_exec", return_value=execution),
        ):
            protocol.connect([engine], [1], [0], ["c0"], None, protocol.required_placement, "all")
            send(1)
            source[1, 3] = -3.5
            send(2)
            assert protocol.update_weight_metrics["tpu_delta/dirty_shards"] == 1
            send(3)
            assert protocol.update_weight_metrics["tpu_delta/dirty_shards"] == 0
            engine.reject = True
            source[5, 7] = 0.25
            with pytest.raises(RanksFailedError, match="install"):
                send(4)
            assert engine.paused and engine.version == 3
            with pytest.raises(RuntimeError, match="quarantined"):
                send(4)
            engine.close()
            engine = Engine()
            identity = id(engine.weight)
            protocol.set_target_snapshot({"c0": "replacement"})
            protocol.connect([engine], [1], [0], ["c0"], None, protocol.required_placement, "all")
            send(4)
            assert protocol.update_weight_metrics["tpu_delta/is_full"] == 1
    finally:
        protocol.shutdown()
        engine.close()
