# SPDX-License-Identifier: Apache-2.0
"""Local FSDP/EP shard inspection and ordered manifest checks for Raiden transfers."""

from __future__ import annotations

import math

import torch
import torch.distributed as dist

from tpu_weight_sync.contracts import ShardBlock

LocalWeight = tuple[str, torch.Tensor, ShardBlock | None]


def fsdp_shard_block(param: torch.Tensor) -> ShardBlock | None:
    """Return ``ShardBlock(dim, count, index)`` for an even single-axis DTensor shard, else ``None``."""
    from torch.distributed.tensor import DTensor, Replicate, Shard
    from torch.distributed.tensor._utils import compute_local_shape_and_global_offset

    if not isinstance(param, DTensor) or param.ndim < 2:
        return None
    shard_dims: set[int] = set()
    for placement in param.placements:
        if isinstance(placement, Replicate):
            continue
        if type(placement) is not Shard:
            return None
        dim = placement.dim if placement.dim >= 0 else param.ndim + placement.dim
        if not 0 <= dim < param.ndim:
            return None
        shard_dims.add(dim)
    if len(shard_dims) != 1:
        return None
    dim = next(iter(shard_dims))
    count = math.prod(
        param.device_mesh.size(d) for d, p in enumerate(param.placements) if type(p) is Shard
    )
    if count <= 1 or param.shape[dim] % count != 0:
        return None
    if param.device_mesh.ndim == 1:
        return ShardBlock(dim=dim, count=count, index=param.device_mesh.get_local_rank(0))
    # 2D/ND mesh (e.g. HSDP / FSDP+EP): verify the local slice is one contiguous even block along `dim`.
    local_shape, global_offset = compute_local_shape_and_global_offset(
        param.shape, param.device_mesh, param.placements
    )
    expected_dim = param.shape[dim] // count
    if local_shape[dim] != expected_dim or global_offset[dim] % expected_dim != 0:
        return None
    for axis in range(param.ndim):
        if axis != dim and (local_shape[axis] != param.shape[axis] or global_offset[axis] != 0):
            return None
    return ShardBlock(dim=dim, count=count, index=global_offset[dim] // expected_dim)


def has_oversized_base(tensor: torch.Tensor) -> bool:
    """Whether ``tensor`` views a larger or nested base beyond DTensor.to_local's same-shape alias."""
    base = tensor._base
    return base is not None and (
        base.numel() != tensor.numel() or base.dtype != tensor.dtype or base._base is not None
    )


def full_shape(tensor: torch.Tensor, block: ShardBlock | None) -> list[int]:
    shape = list(tensor.shape)
    if block is not None:
        shape[block.dim] *= block.count
    return shape


def gather_and_validate_manifest(
    local_weights: list[LocalWeight],
    *,
    group,
) -> tuple[dict[str, list[int]], dict[str, str]]:
    """Gather the ordered HF manifest from every rank and require an exact match across ranks."""
    local_manifest = [
        (name, full_shape(tensor, block), str(tensor.dtype).removeprefix("torch."))
        for name, tensor, block in local_weights
    ]
    world = dist.get_world_size(group=group)
    manifests: list[list[tuple[str, list[int], str]] | None] = [None] * world
    dist.all_gather_object(manifests, local_manifest, group=group)
    ref = manifests[0]
    assert ref is not None
    for peer_rank, peer_manifest in enumerate(manifests[1:], start=1):
        if peer_manifest != ref:
            ref_names = {entry[0] for entry in ref}
            peer_names = {entry[0] for entry in peer_manifest} if peer_manifest is not None else set()
            only_ref = sorted(ref_names - peer_names)[:5]
            only_peer = sorted(peer_names - ref_names)[:5]
            raise ValueError(
                f"[tpu-sync] weight manifest mismatch between rank 0 and rank {peer_rank} "
                f"(rank0_count={len(ref)}, rank{peer_rank}_count={len(peer_manifest or ())}, "
                f"only_on_rank0={only_ref}, only_on_rank{peer_rank}={only_peer}). "
                "Per-rank split MoE experts are not yet supported by tpu-sync; every trainer rank must emit "
                "the same ordered HF weight manifest."
            )
    weight_shapes = {name: shape for name, shape, _ in ref}
    weight_dtypes = {name: dtype for name, _, dtype in ref}
    return weight_shapes, weight_dtypes
