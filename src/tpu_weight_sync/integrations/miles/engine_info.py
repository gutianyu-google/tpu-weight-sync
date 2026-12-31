# SPDX-License-Identifier: Apache-2.0
"""What a rollout engine's ``get_server_info`` says about its weights, read by the Miles trainer protocols.

The trainer protocols read every engine's ``get_server_info`` once at connect, on trainer rank 0, before
any weight leaves the trainer. The fields come from SGLang's resolved server arguments, so a missing field is
an engine the trainer does not understand, not a default. Importing this module requires no Miles.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

logger = logging.getLogger(__name__)

FP8_QUANTIZATION = "fp8"
FP8_RUNTIME_CHANNELWISE = "channelwise"
# What `--titan-fp8-recipe` asks of the engines: it trains the W8A8 forward with per-channel scales.
FP8_RECIPE_REASON = "--titan-fp8-recipe trains with W8A8 FP8 linears"
FP8_ENGINE_LAUNCH = f"--quantization {FP8_QUANTIZATION} --tpu-fp8-runtime {FP8_RUNTIME_CHANNELWISE}"
_BF16_DTYPES = frozenset({None, "auto", "bfloat16", "bf16", "torch.bfloat16"})


def read_server_infos(cell_updaters_of_cell_id: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    """``get_server_info`` of every cell; a cell that returns none is an error."""
    infos: dict[str, Mapping[str, Any]] = {}
    for cell_id, updater in cell_updaters_of_cell_id.items():
        server_info = updater.submit_client_call("get_server_info").result()
        if server_info is None:
            raise RuntimeError(f"could not read get_server_info() from rollout engine {cell_id}")
        infos[cell_id] = server_info
    return infos


def quantization_of(cell_id: str, server_info: Mapping[str, Any]) -> str | None:
    """The engine's ``--quantization``; ``None`` is an unquantized engine. The field must be present."""
    if "quantization" not in server_info:
        raise ValueError(
            f"get_server_info() of rollout engine {cell_id} has no 'quantization' field; the trainer cannot "
            "tell BF16 from quantized weights"
        )
    return server_info["quantization"]


def check_fp8_engine(cell_id: str, server_info: Mapping[str, Any], *, reason: str) -> None:
    """Refuse an engine that does not serve channelwise FP8 (``--quantization fp8 --tpu-fp8-runtime channelwise``)."""
    quantization = quantization_of(cell_id, server_info)
    runtime = server_info.get("tpu_fp8_runtime")
    if quantization != FP8_QUANTIZATION or runtime != FP8_RUNTIME_CHANNELWISE:
        raise ValueError(
            f"{reason}, but rollout engine {cell_id} serves --quantization {quantization} "
            f"--tpu-fp8-runtime {runtime}; launch it with {FP8_ENGINE_LAUNCH}"
        )


def require_fp8_engines(cell_updaters_of_cell_id: Mapping[str, Any], *, reason: str) -> None:
    """Every engine must serve channelwise FP8."""
    for cell_id, server_info in read_server_infos(cell_updaters_of_cell_id).items():
        check_fp8_engine(cell_id, server_info, reason=reason)


def check_engine_dtypes(cell_updaters_of_cell_id: Mapping[str, Any], *, require_fp8: bool) -> set[str]:
    """Return the cells that serve FP8 weights, for a trainer that ships BF16 (tpu-delta).

    A BF16 engine takes the delta in place. An FP8 engine takes it only through a receiver that reloads layer
    by layer from its BF16 host mirror, which the coordinator verifies when the receiver registers its
    ``reload_mode``. Other quantizations are refused. One rollout pool serves one weight dtype: a pool that
    mixes BF16 and FP8 engines would sample from two policies. An FP8 trainer (``require_fp8``,
    ``--titan-fp8-recipe``) trains the W8A8 forward the FP8 engine serves, so it requires channelwise FP8
    engines; a BF16 trainer against FP8 engines samples from a quantized policy it does not compute, which is
    allowed but logged.
    """
    infos = read_server_infos(cell_updaters_of_cell_id)
    quantized: set[str] = set()
    for cell_id, server_info in infos.items():
        quantization = quantization_of(cell_id, server_info)
        if require_fp8:
            check_fp8_engine(cell_id, server_info, reason=FP8_RECIPE_REASON)
        if quantization == FP8_QUANTIZATION:
            quantized.add(cell_id)
        elif quantization is not None:
            raise ValueError(
                f"tpu-delta requires BF16 or FP8 rollout engines, but rollout engine {cell_id} serves "
                f"--quantization {quantization!r}"
            )
        dtype = server_info.get("dtype")
        if dtype not in _BF16_DTYPES:
            raise ValueError(
                f"tpu-delta requires a BF16 rollout model, but rollout engine {cell_id} serves --dtype {dtype!r}"
            )
    if quantized and len(quantized) != len(infos):
        raise ValueError(
            f"tpu-delta requires one weight dtype per rollout pool, but cells {sorted(quantized)} serve FP8 and "
            f"cells {sorted(set(infos) - quantized)} serve BF16"
        )
    if quantized and not require_fp8:
        logger.warning(
            "[tpu-delta] cells %s serve FP8 weights re-quantized from the BF16 delta; the trainer computes BF16",
            sorted(quantized),
        )
    return quantized


__all__ = [
    "FP8_ENGINE_LAUNCH",
    "FP8_QUANTIZATION",
    "FP8_RECIPE_REASON",
    "FP8_RUNTIME_CHANNELWISE",
    "check_engine_dtypes",
    "check_fp8_engine",
    "quantization_of",
    "read_server_infos",
    "require_fp8_engines",
]
