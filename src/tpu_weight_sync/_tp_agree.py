# SPDX-License-Identifier: Apache-2.0
"""Rank-agreement helper shared by tpu-sync and tpu-delta receivers."""

from __future__ import annotations

from typing import Any

import torch.distributed as dist


def agree_across_tp(
    cpu_group: Any,
    *,
    tp_size: int,
    tp_rank: int,
    local_error: BaseException | None,
    action: str,
    state: Any = None,
) -> list[Any]:
    """Exchange ``(state, error)`` over CPU Gloo; re-raise locally or fail peers."""
    if cpu_group is None:
        if local_error is not None:
            raise local_error
        raise ValueError(f"{action} with tp_size={tp_size} requires tp_cpu_group")
    payloads: list[tuple[Any, str | None]] = [(None, None)] * tp_size
    err_msg = None if local_error is None else f"tp_rank={tp_rank}: {local_error}"
    dist.all_gather_object(payloads, (state, err_msg), group=cpu_group)
    if local_error is not None:
        raise local_error
    peer_errors = [err for _, err in payloads if err is not None]
    if peer_errors:
        raise RuntimeError(
            f"Skipping {action} because peer TP rank(s) failed: {'; '.join(peer_errors)}"
        )
    return [item for item, _ in payloads]
