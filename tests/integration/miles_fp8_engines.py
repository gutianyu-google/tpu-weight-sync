"""Run with the Miles checkout and its test dependencies on PYTHONPATH (see frameworks.py).

Self-contained: the trainer arguments and the single-rank stand-ins below mirror what the Miles tpu-delta
tests build, so this file does not import them.
"""

import contextlib
from argparse import Namespace
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from tpu_weight_sync.integrations.miles import delta as delta_mod
from tpu_weight_sync.integrations.miles.delta import UpdateWeightTpuDelta

RECIPE = "rowwise_with_gw_hp"


def _args(**overrides) -> Namespace:
    defaults = dict(
        update_weight_transfer_mode="tpu-delta",
        custom_weight_transfer_protocol_path=None,
        colocate=False,
        lora_rank=0,
        train_backend="torchtitan",
        prefill_num_servers=None,
        pipeline_model_parallel_size=1,
        sglang_speculative_algorithm=None,
        enable_mtp_training=False,
        titan_fp8_recipe=None,
        update_weight_engine_request_timeout=30.0,
        ft_components=(),
        tpu_sync_registration_timeout=10.0,
        tpu_sync_return_after_d2h=False,
        log_inference_engine_weight_checksums=False,
    )
    defaults.update(overrides)
    return Namespace(**defaults)


@contextlib.contextmanager
def _single_rank_dist():
    """One trainer rank without a process group: the collectives of ``connect`` return their own input."""
    with contextlib.ExitStack() as stack:
        stack.enter_context(patch.object(delta_mod.NodeProbeMixin, "_get_node_ip", return_value="127.0.0.1"))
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


def _engine(quantization, runtime="channelwise"):
    info = {"quantization": quantization, "dtype": "bfloat16", "tpu_fp8_runtime": runtime}
    return SimpleNamespace(get_server_info=lambda: info)


def test_validate_args_accepts_the_fp8_recipe():
    for recipe in (None, RECIPE):
        UpdateWeightTpuDelta.validate_args(_args(titan_fp8_recipe=recipe))


@pytest.mark.parametrize(
    ("recipe", "engine", "expected"),
    [
        (None, _engine(None), set()),
        (None, _engine("fp8"), {"c0"}),
        (RECIPE, _engine("fp8"), {"c0"}),
        (RECIPE, _engine(None), "--quantization None"),
        (RECIPE, _engine("fp8", "blockwise"), "--tpu-fp8-runtime blockwise"),
    ],
)
def test_connect_reads_the_engine_dtype_and_requires_channelwise_fp8_with_a_recipe(recipe, engine, expected):
    """The recipe lives on the trainer config's backend; rank 0 reads ``get_server_info`` through the real
    check and hands the FP8 cells to the coordinator."""
    args = _args(backend=SimpleNamespace(titan_fp8_recipe=recipe))
    protocol = UpdateWeightTpuDelta(args)
    try:
        with _single_rank_dist():
            if isinstance(expected, str):
                with pytest.raises(Exception, match=expected):
                    protocol.connect([engine], [1], [0], ["c0"], None, protocol.required_placement, "all")
            else:
                protocol.connect([engine], [1], [0], ["c0"], None, protocol.required_placement, "all")
                assert protocol._quantized_cells == expected
    finally:
        protocol.shutdown()
