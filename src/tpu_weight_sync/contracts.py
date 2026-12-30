# SPDX-License-Identifier: Apache-2.0
"""Address-free shared contracts across tpu-weight-sync transports.

Importing this module requires no PyTorch, Miles, SGLang, or TPU runtime.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NamedTuple, Protocol

if TYPE_CHECKING:
    import torch

# How a receiver installs the BF16 bytes it mirrors. A BF16 engine takes the delta in place
# ("direct"). A quantized engine cannot: its receiver restores one unit (layer) at a time from
# the BF16 mirror and re-quantizes it ("layered"). The receiver registers its mode and the
# coordinator refuses a direct receiver on a quantized cell.
RELOAD_MODE_DIRECT = "direct"
RELOAD_MODE_LAYERED = "layered"
RELOAD_MODES = frozenset({RELOAD_MODE_DIRECT, RELOAD_MODE_LAYERED})


class ShardBlock(NamedTuple):
    """Single-axis even shard owned by one rank: slice ``index`` of ``count`` along ``dim``."""

    dim: int
    count: int
    index: int


@dataclass(frozen=True)
class WeightManifest:
    """Complete, address-free logical inventory for one weight generation."""

    shapes: Mapping[str, tuple[int, ...]]
    dtypes: Mapping[str, str]
    placement: Mapping[str, tuple[Any, ...]] | None = None

    def __post_init__(self) -> None:
        if not self.shapes or self.shapes.keys() != self.dtypes.keys():
            raise ValueError("WeightManifest requires matching nonempty shapes and dtypes")
        if self.placement is not None and self.placement.keys() != self.shapes.keys():
            raise ValueError("WeightManifest placement must cover the exact same weights")


@dataclass(frozen=True)
class SyncReceipt:
    """Opaque publication receipt returned to the training framework after policy commit.

    A receipt certifies that the framework committed ``weight_version`` on the exact
    engine membership represented by ``snapshot_hashes``; any mismatch, restart, or
    missing receipt must force a fresh full transfer.
    """

    protocol: str
    attempt_id: str
    weight_version: int
    snapshot_hashes: Mapping[str, str]
    stream_id: str | None = None


class EngineWeightSink(Protocol):
    """Minimal serving-engine contract exposed to tpu-weight-sync receiver handlers."""

    tp_rank: int
    tp_size: int
    ep_rank: int
    ep_size: int
    device: torch.device

    def agree(self, *, local_error: BaseException | None, action: str, state: Any = None) -> list[Any]:
        """Collect ``(state, error)`` across TP ranks and raise on any local/peer failure."""
        ...

    def load_weights(self, weights: list[tuple[str, torch.Tensor]]) -> None:
        """Apply HF-named tensors to the engine's live parameters."""
        ...

    def unroll_grouped_expert(
        self, name: str, tensor: torch.Tensor, *, first_expert: int
    ) -> list[tuple[str, torch.Tensor]]:
        """Expand a local 3D grouped expert tensor into per-expert engine names."""
        ...

    def direct_expert_targets(self) -> Mapping[str, Callable[[], torch.Tensor]] | None:
        """Optional direct-copy targets for pretiled or bypass expert loading."""
        ...


__all__ = [
    "RELOAD_MODES",
    "RELOAD_MODE_DIRECT",
    "RELOAD_MODE_LAYERED",
    "EngineWeightSink",
    "ShardBlock",
    "SyncReceipt",
    "WeightManifest",
]
