# SPDX-License-Identifier: Apache-2.0
"""CPU checks of what the Miles trainer protocols accept from an engine's ``get_server_info``."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from tpu_weight_sync.integrations.miles.engine_info import (
    FP8_RECIPE_REASON,
    check_engine_dtypes,
    require_fp8_engines,
)


class _Updater:
    """The ``get_server_info`` RPC of one rollout cell, as the protocols call it."""

    def __init__(self, info):
        self._info = info

    def submit_client_call(self, method):
        assert method == "get_server_info"
        return SimpleNamespace(result=lambda: self._info)


def _bf16():
    return {"quantization": None, "dtype": "bfloat16", "tpu_fp8_runtime": "channelwise"}


def _fp8(runtime="channelwise"):
    return {"quantization": "fp8", "dtype": "bfloat16", "tpu_fp8_runtime": runtime}


def _cells(**info_by_cell):
    return {cell: _Updater(info) for cell, info in info_by_cell.items()}


def test_a_pool_is_bf16_or_fp8_and_the_fp8_cells_are_returned():
    assert check_engine_dtypes(_cells(a=_bf16(), b=_bf16()), require_fp8=False) == set()
    assert check_engine_dtypes(_cells(a=_fp8(), b=_fp8()), require_fp8=False) == {"a", "b"}
    # A BF16 trainer may sample from FP8 engines of either runtime layout; the engine re-quantizes.
    assert check_engine_dtypes(_cells(a=_fp8("blockwise")), require_fp8=False) == {"a"}
    with pytest.raises(ValueError, match=r"\['b'\] serve FP8 and cells \['a'\] serve BF16"):
        check_engine_dtypes(_cells(a=_bf16(), b=_fp8()), require_fp8=False)
    with pytest.raises(ValueError, match="--quantization 'awq'"):
        check_engine_dtypes(_cells(a={**_bf16(), "quantization": "awq"}), require_fp8=False)
    with pytest.raises(ValueError, match="--dtype 'float16'"):
        check_engine_dtypes(_cells(a={**_fp8(), "dtype": "float16"}), require_fp8=False)
    with pytest.raises(RuntimeError, match="could not read get_server_info"):
        check_engine_dtypes(_cells(a=None), require_fp8=False)


def test_the_fp8_recipe_requires_channelwise_fp8_on_every_engine():
    assert check_engine_dtypes(_cells(a=_fp8(), b=_fp8()), require_fp8=True) == {"a", "b"}
    with pytest.raises(ValueError, match="engine b serves --quantization None --tpu-fp8-runtime channelwise"):
        check_engine_dtypes(_cells(a=_fp8(), b=_bf16()), require_fp8=True)
    with pytest.raises(ValueError, match="--tpu-fp8-runtime blockwise; launch it with"):
        check_engine_dtypes(_cells(a=_fp8("blockwise")), require_fp8=True)
    # An engine that does not report its FP8 runtime layout is not known to be channelwise.
    without_runtime = {"quantization": "fp8", "dtype": "bfloat16"}
    with pytest.raises(ValueError, match="--tpu-fp8-runtime None"):
        check_engine_dtypes(_cells(a=without_runtime), require_fp8=True)


@pytest.mark.parametrize("require_fp8", [False, True])
def test_an_engine_without_a_quantization_field_is_refused_not_treated_as_bf16(require_fp8):
    with pytest.raises(ValueError, match="engine a has no 'quantization' field"):
        check_engine_dtypes(_cells(a={"dtype": "bfloat16"}), require_fp8=require_fp8)


def test_the_ici_protocol_shares_the_fp8_engine_check():
    require_fp8_engines(_cells(a=_fp8(), b=_fp8()), reason=FP8_RECIPE_REASON)
    with pytest.raises(ValueError, match=f"{FP8_RECIPE_REASON}, but rollout engine a serves .*blockwise"):
        require_fp8_engines(_cells(a=_fp8("blockwise")), reason=FP8_RECIPE_REASON)
    with pytest.raises(ValueError, match="no 'quantization' field"):
        require_fp8_engines(_cells(a={"dtype": "bfloat16"}), reason=FP8_RECIPE_REASON)
