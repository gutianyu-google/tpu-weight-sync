"""Validate the complete set of sources before a receiver can consume a delta."""

import torch
import torch.distributed as dist

from .sender import ShardBlock, _replicated_owner


def singleton_fsdp_expert_block(tensor):
    """Recognize whole experts on a singleton FSDP axis followed by EP."""
    from torch.distributed.tensor import DTensor, Shard
    from torch.distributed.tensor.placement_types import _StridedShard

    if not isinstance(tensor, DTensor) or tensor.ndim != 3 or tensor.device_mesh.ndim != 2:
        return None
    fsdp, ep = tensor.placements
    outer, count = tensor.device_mesh.shape
    if (
        outer != 1
        or count <= 1
        or type(fsdp) is not _StridedShard
        or fsdp.dim != 0
        or fsdp.split_factor != count
        or type(ep) is not Shard
        or ep.dim != 0
        or tensor.shape[0] % count
    ):
        return None
    # The size-one outer split leaves the inner EP shard unchanged, even on a reordered mesh.
    coord = tensor.device_mesh.get_coordinate()
    if coord is None or tensor.to_local().shape != (tensor.shape[0] // count, *tensor.shape[1:]):
        raise ValueError("Invalid local expert partition")
    return ShardBlock(dim=0, count=count, index=coord[1])


class ManifestCache:
    """One ordered trainer stream. Clear on reset and enable on every rank together."""

    def __init__(self):
        self.clear()

    def clear(self):
        self._group = None
        self._source = None
        self._result = None

    def _lookup(self, group, source):
        # Even a rank with unchanged tensors must participate when another rank misses.
        changed = self._group is not group or self._source != source
        if dist.get_world_size(group) > 1:
            vote = torch.tensor(int(changed), dtype=torch.int32, device="cpu")
            dist.all_reduce(vote, op=dist.ReduceOp.MAX, group=group)
            changed = bool(vote.item())
        if changed:
            self.clear()
        return self._result


def gather_manifest(local_weights, *, group, include_placement=False, cache: ManifestCache | None = None):
    """Optionally return ownership for Coordinator.prepare. A cache requires a CPU collective group."""
    local = [
        (
            name,
            tuple(t.shape),
            str(t.dtype).removeprefix("torch."),
            None if block is None else (block.dim, block.count),
            0 if block is None else block.index,
            {"cpu": True, "meta": False}.get(t.device.type),
        )
        for name, t, block in local_weights
    ]
    source = (dist.get_rank(), local)
    if cache is not None and group is None:
        group = dist.group.WORLD
    result = cache._lookup(group, source) if cache is not None else None
    if result is None:
        manifests = [None] * dist.get_world_size(group)
        dist.all_gather_object(manifests, source, group=group)
        if any(rank != slot for slot, (rank, _) in enumerate(manifests)):
            raise ValueError("manifest group order must match the global trainer ranks")
        result = _validate([entries for _, entries in manifests], include_placement=True)
        if cache is not None:
            cache._group, cache._source, cache._result = group, source, result
    shapes, dtypes, placement = result
    if cache is not None:
        # Public shape lists are mutable. Protect the cached copy from downstream changes.
        shapes = {name: shape.copy() for name, shape in shapes.items()}
        dtypes, placement = dtypes.copy(), placement.copy()
    return (shapes, dtypes, placement) if include_placement else (shapes, dtypes)


def _validate(manifests, *, include_placement=False):
    shapes, dtypes, placement = {}, {}, {}
    if any(len(rank) != len(manifests[0]) for rank in manifests):
        raise ValueError("weight manifest length mismatch")
    for entries in zip(*manifests, strict=True):
        name, shape, dtype, layout = entries[0][:4]
        if name in shapes or any(entry[:4] != entries[0][:4] for entry in entries):
            raise ValueError(f"duplicate or inconsistent weight manifest for {name!r}")
        full = list(shape)
        lanes = tuple((index, present) for *_, index, present in entries)
        count = 1 if layout is None else layout[1]
        if any(present is None or not 0 <= index < count for index, present in lanes):
            raise ValueError(f"invalid host or meta placement for {name!r}")
        if layout is None:
            if not lanes[_replicated_owner(name, len(entries))][1]:
                raise ValueError(f"missing replica owner for {name!r}")
        else:
            dim, count = layout
            owners = sorted(index for index, present in lanes if present)
            if not (0 <= dim < len(full) and 0 < count == len(owners) and owners == list(range(count))):
                raise ValueError(f"invalid shard coverage for {name!r}: {owners}, layout={layout}")
            full[dim] *= count
        shapes[name], dtypes[name] = full, dtype
        if include_placement:
            placement[name] = (layout, lanes)
    return (shapes, dtypes, placement) if include_placement else (shapes, dtypes)
