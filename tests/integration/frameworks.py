"""Run with both source checkouts and their test dependencies on PYTHONPATH."""

import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from miles.backends.sglang_utils.sglang_api_client import SGLangApiClient
from miles.backends.training_utils.weight_update.protocol import get_weight_transfer_protocol
from miles.utils.distributed_utils import RanksFailedError
from pydantic import TypeAdapter
from sglang.srt.managers.io_struct import (
    BeginWeightUpdateReqInput,
    EndWeightUpdateReqInput,
    PluginWeightUpdateReqInput,
    UpdateWeightVersionReqInput,
)
from sglang.srt.managers.scheduler_components import weight_updater as scheduler
from sglang.srt.managers.scheduler_components.pause_state import PauseState
from sglang_tpu.rl.weight_sync import tpu_delta_handlers as handlers
from sglang_tpu.tpu_platform import TpuSRTPlatform
from tests.fast.backends.training_utils.weight_update.protocols.test_tpu_delta import _args, _single_rank_dist

from tpu_weight_sync.delta import Receiver


class Engine(SGLangApiClient):
    """Run SGLang's scheduler in-process with a CPU model and an in-memory RPC boundary."""

    def __init__(self):
        super().__init__(server_url="http://127.0.0.1")
        model = torch.nn.Linear(64, 1024, bias=False, dtype=torch.bfloat16)
        self.weight = model.weight
        config = SimpleNamespace(quantization=None, dtype=model.weight.dtype)
        updater = SimpleNamespace(
            get_model=lambda: model,
            begin_weight_update=lambda: None,
            end_weight_update=self.finish,
            load_rejection=lambda op: None,
            load_weights_from_distributed=self.load,
        )
        runner = SimpleNamespace(model=model, model_config=config, weight_updater=updater)
        self.pause = PauseState()
        self.manager = scheduler.SchedulerWeightUpdaterManager(
            tp_worker=SimpleNamespace(
                model_runner=runner, weight_update_runners=lambda: [("target", runner)]
            ),
            draft_worker=None,
            memory_saver_adapter=None,
            flush_cache=lambda **kwargs: True,
            is_fully_idle=lambda **kwargs: True,
            scheduler=SimpleNamespace(
                pause_state=self.pause,
                wait_for_launched_forward=lambda: None,
                record_weight_version_change=lambda new_version: None,
            ),
        )
        self.reject = False
        self.fail_postprocess = False
        self.version = None

    async def pause_generation(self, mode):
        self.pause.pause()

    async def flush_cache(self):
        assert self.pause.paused

    async def continue_generation(self):
        self.pause.resume()

    async def get_server_info(self):
        return {"quantization": None, "dtype": "bfloat16"}

    async def _make_request(self, endpoint, payload=None, **kwargs):
        # Exercise the Miles client and serialize its control payload before scheduler dispatch.
        assert self.pause.paused
        body = json.dumps(payload)
        if endpoint == "begin_weight_update":
            # This fork only supports base sessions and ignores Miles' optional LoRA fields.
            assert payload["sync_base"] is True
            response = self.manager.begin_weight_update(
                TypeAdapter(BeginWeightUpdateReqInput).validate_json(body)
            )
        elif endpoint == "end_weight_update":
            assert payload["expected_lora_checksums"] is None
            response = self.manager.end_weight_update(
                TypeAdapter(EndWeightUpdateReqInput).validate_json(body)
            )
        elif endpoint == "update_weight_version":
            request = TypeAdapter(UpdateWeightVersionReqInput).validate_json(body)
            self.version = int(request.new_version)
            return {"success": True}
        else:
            assert endpoint == "plugin_weight_update"
            request = TypeAdapter(PluginWeightUpdateReqInput).validate_json(body)
            if request.handler == "tpu_delta.init_receiver":
                request.payload["bind_ip"] = "127.0.0.1"
            response = self.manager.plugin_weight_update(request)
        return {"success": response.success, "message": response.message}

    def load(self, batch):
        if self.reject:
            return False, "final loader rejected weights"
        for name, value in batch:
            assert name == "weight"
            self.weight.detach().copy_(value)
        return True, "loaded"

    def finish(self, *, run_post_load):
        if self.fail_postprocess:
            raise RuntimeError("postprocess failed")

    def close(self):
        for value in self.manager._plugin_state.values():
            if isinstance(value, Receiver):
                value.shutdown()


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("background", [False, True])
def test_miles_to_sglang(monkeypatch, packed, background):
    monkeypatch.setenv("TPU_DELTA_PACKED_NONEXPERT", str(int(packed)))
    parallel = SimpleNamespace(
        tp_rank=0,
        tp_size=1,
        pp_size=1,
        moe_ep_size=1,
        moe_ep_rank=0,
        tp_group=SimpleNamespace(cpu_group=None),
    )
    monkeypatch.setattr(scheduler, "get_parallel", lambda: parallel)
    platform = TpuSRTPlatform.get_weight_update_handlers(SimpleNamespace())
    monkeypatch.setattr(
        scheduler, "current_platform", SimpleNamespace(get_weight_update_handlers=lambda: platform)
    )
    engine = Engine()
    protocol = get_weight_transfer_protocol(_args(tpu_sync_return_after_d2h=background))
    execution = SimpleNamespace(moe=SimpleNamespace(ep_join_mode=None))
    source = torch.zeros_like(engine.weight)
    identity = id(engine.weight)

    def send(step):
        assert protocol.begin_sync(step, lambda **_: iter(()))
        protocol.send_bucket([("weight", source)])
        protocol.after_base_weights()
        if protocol.has_pending_sync:
            protocol.wait_pending_sync()
        assert not engine.pause.paused and engine.version == step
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
            # Include a signed zero and a NaN payload, which numerical equality cannot validate.
            source.view(torch.int16)[0, :2] = torch.tensor([-32768, 0x7FC1], dtype=torch.int16)
            source[1, 3] = -3.5
            metric = "tpu_delta/bg_dirty_shards" if background else "tpu_delta/dirty_shards"
            send(2)
            assert protocol.update_weight_metrics[metric] == 1
            send(3)
            assert protocol.update_weight_metrics[metric] == 0
            engine.reject = True
            source[5, 7] = 0.25
            with pytest.raises(RanksFailedError, match="background transfer" if background else "install"):
                send(4)
            engine.pause.resume()
            assert engine.pause.paused and engine.version == 3
            receiver = engine.manager._plugin_state[handlers._DELTA_RECEIVER_KEY]
            assert receiver.committed_version is None
            with pytest.raises(RuntimeError, match="quarantined"):
                send(4)
            engine.close()
            engine = Engine()
            identity = id(engine.weight)
            protocol.set_target_snapshot({"c0": "replacement"})
            protocol.connect([engine], [1], [0], ["c0"], None, protocol.required_placement, "all")
            send(4)
            assert protocol.update_weight_metrics["tpu_delta/is_full"] == 1
            engine.fail_postprocess = True
            source[2, 4] = 1
            with pytest.raises(RanksFailedError):
                send(5)
            engine.pause.resume()
            assert engine.pause.paused and engine.version == 4
            assert engine.manager._plugin_state[handlers._DELTA_RECEIVER_KEY].committed_version is None
    finally:
        protocol.shutdown()
        engine.close()
