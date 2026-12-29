# SPDX-License-Identifier: Apache-2.0
"""Cross-slice DCN weight transfer backed by google/tpu-sync (Raiden)."""

from importlib import import_module

_EXPORTS = {
    "DEFAULT_TRANSFER_TIMEOUT_S": ("receiver", "DEFAULT_TRANSFER_TIMEOUT_S"),
    "RaidenReceiveSpec": ("receiver", "ReceiveSpec"),
    "RaidenTransferController": ("controller", "RaidenTransferController"),
    "TpuSyncReceiver": ("receiver", "TpuSyncReceiver"),
    "build_receive_spec": ("receiver", "build_receive_spec"),
    "engine_job_name": ("controller", "engine_job_name"),
    "fsdp_shard_block": ("manifest", "fsdp_shard_block"),
    "full_shape": ("manifest", "full_shape"),
    "gather_and_validate_manifest": ("manifest", "gather_and_validate_manifest"),
    "has_oversized_base": ("manifest", "has_oversized_base"),
    "parse_dtype": ("receiver", "parse_dtype"),
    "unroll_grouped_expert": ("receiver", "unroll_grouped_expert"),
}

__all__ = list(_EXPORTS)


def __getattr__(name: str):
    if name not in _EXPORTS:
        raise AttributeError(name)
    module_name, attr_name = _EXPORTS[name]
    return getattr(import_module(f".{module_name}", __name__), attr_name)
