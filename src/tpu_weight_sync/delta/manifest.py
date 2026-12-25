"""Validate the complete set of sources before a receiver can consume a delta."""

import torch.distributed as dist

from .sender import _replicated_owner


def gather_manifest(local_weights, *, group):
    """All ranks contribute metadata, even those with only meta placeholders."""
    local = [
        (
            name,
            tuple(t.shape),
            str(t.dtype).removeprefix("torch."),
            None if block is None else (block.dim, block.count),
            0 if block is None else block.index,
            not t.is_meta,
        )
        for name, t, block in local_weights
    ]
    manifests = [None] * dist.get_world_size(group)
    dist.all_gather_object(manifests, local, group=group)
    return _validate(manifests)


def _validate(manifests):
    shapes, dtypes = {}, {}
    if any(len(rank) != len(manifests[0]) for rank in manifests):
        raise ValueError("weight manifest length mismatch")
    for entries in zip(*manifests, strict=True):
        name, shape, dtype, layout = entries[0][:4]
        if name in shapes or any(entry[:4] != entries[0][:4] for entry in entries):
            raise ValueError(f"duplicate or inconsistent weight manifest for {name!r}")
        full = list(shape)
        if layout is None:
            if not entries[_replicated_owner(name, len(entries))][5]:
                raise ValueError(f"missing replica owner for {name!r}")
        else:
            dim, count = layout
            owners = sorted(index for *_, index, present in entries if present)
            if not (0 <= dim < len(full) and 0 < count == len(owners) and owners == list(range(count))):
                raise ValueError(f"invalid shard coverage for {name!r}: {owners}, layout={layout}")
            full[dim] *= count
        shapes[name], dtypes[name] = full, dtype
    return shapes, dtypes
