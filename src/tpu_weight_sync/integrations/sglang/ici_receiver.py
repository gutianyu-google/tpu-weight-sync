# SPDX-License-Identifier: Apache-2.0
"""SGLang shared-slice bootstrap and receiver adapter."""

from __future__ import annotations

from types import SimpleNamespace

from sglang.srt.platforms.interface import WeightUpdateReceiver

from tpu_weight_sync.ici import shared_slice


class _SglangSharedSliceReceiver(WeightUpdateReceiver):
    """Adapt ``SharedSliceReceiver`` to SGLang's ``WeightUpdateReceiver`` contract."""

    def __init__(self, inner: shared_slice.SharedSliceReceiver) -> None:
        self._inner = inner

    def receive(self, names, dtypes, shapes, device):
        return self._inner.receive(names, dtypes, shapes, device)


def create_shared_slice_receiver(backend: str, *, tp_rank: int):
    if backend != shared_slice.BACKEND_NAME:
        return None
    return _SglangSharedSliceReceiver(shared_slice.receiver(tp_rank))


def get_bootstrap() -> SimpleNamespace:
    """Expose shared-slice lifecycle hooks to ``sglang_tpu.tpu_platform``."""
    return SimpleNamespace(
        BACKEND_NAME=shared_slice.BACKEND_NAME,
        ENGINE_ENV_VAR=shared_slice.ENGINE_ENV_VAR,
        SharedSliceBucket=shared_slice.SharedSliceBucket,
        spec=lambda: shared_slice.spec(shared_slice.ENGINE_ENV_VAR),
        enter_slice_env=shared_slice.enter_slice_env,
        join=shared_slice.join_engine,
        joined=shared_slice.joined,
        receiver=shared_slice.receiver,
    )
