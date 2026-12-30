"""Run with the Miles checkout and its test dependencies on PYTHONPATH (see frameworks.py)."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
from tests.fast.backends.training_utils.weight_update.protocols.test_tpu_delta import _args, _single_rank_dist

from tpu_weight_sync.integrations.miles import delta as delta_mod
from tpu_weight_sync.integrations.miles.delta import UpdateWeightTpuDelta, _check_engine_dtypes


class _Updater:
    def __init__(self, info):
        self._info = info

    def submit_client_call(self, method):
        assert method == "get_server_info"
        return SimpleNamespace(result=lambda: self._info)


def _cells(**quantization_by_cell):
    return {
        cell: _Updater({"quantization": q, "dtype": "bfloat16"}) for cell, q in quantization_by_cell.items()
    }


def test_engine_dtype_check_reports_fp8_cells_and_refuses_other_quantizations():
    assert _check_engine_dtypes(_cells(a=None, b="fp8"), require_fp8=False) == {"b"}
    assert _check_engine_dtypes(_cells(a="fp8"), require_fp8=True) == {"a"}
    with pytest.raises(ValueError, match="--quantization None"):
        _check_engine_dtypes(_cells(a=None, b="fp8"), require_fp8=True)
    with pytest.raises(ValueError, match="quantization 'awq'"):
        _check_engine_dtypes(_cells(a="awq"), require_fp8=False)
    with pytest.raises(ValueError, match="--dtype 'float16'"):
        _check_engine_dtypes({"a": _Updater({"quantization": "fp8", "dtype": "float16"})}, require_fp8=True)


def test_validate_args_accepts_the_fp8_recipe():
    for recipe in (None, "rowwise_with_gw_hp"):
        UpdateWeightTpuDelta.validate_args(
            _args(
                titan_fp8_recipe=recipe,
                tpu_sync_return_after_d2h=False,
                log_inference_engine_weight_checksums=False,
            )
        )


@pytest.mark.parametrize("recipe", [None, "rowwise_with_gw_hp"])
def test_connect_requires_fp8_engines_exactly_with_a_recipe_and_keeps_the_fp8_cells(recipe):
    """The recipe lives on the trainer config's backend; the FP8 cells reach the coordinator."""
    args = _args(tpu_sync_return_after_d2h=False, backend=SimpleNamespace(titan_fp8_recipe=recipe))
    protocol = UpdateWeightTpuDelta(args)
    engine = SimpleNamespace(get_server_info=lambda: {"quantization": "fp8", "dtype": "bfloat16"})
    seen = {}

    def check(updaters, *, require_fp8):
        seen["require_fp8"] = require_fp8
        return {"c0"}

    try:
        with (
            _single_rank_dist(),
            patch.object(delta_mod, "get_gloo_group", return_value=None),
            patch.object(delta_mod, "_check_engine_dtypes", side_effect=check),
        ):
            protocol.connect([engine], [1], [0], ["c0"], None, protocol.required_placement, "all")
    finally:
        protocol.shutdown()
    assert seen == {"require_fp8": recipe is not None}
    assert protocol._quantized_cells == {"c0"}
