"""Static expert placement. Expert indices on the wire always refer to the original checkpoint."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ExpertPlacement:
    """Each row maps physical slots to logical expert IDs for one grouped parameter."""

    order: tuple[int, ...]
    group: int = 2

    def __post_init__(self):
        object.__setattr__(self, "order", tuple(self.order))
        if not self.order or any(type(i) is not int for i in self.order):
            raise ValueError("Expected nonempty integer expert IDs")
        if sorted(self.order) != list(range(len(self.order))):
            raise ValueError("Expected a permutation of expert IDs")
        if type(self.group) is not int or self.group <= 0 or len(self.order) % self.group:
            raise ValueError("Expert count must be divisible by group size")
        for i in range(0, len(self.order), self.group):
            first = self.order[i]
            expected = tuple(range(first, first + self.group))
            if first % self.group or self.order[i : i + self.group] != expected:
                raise ValueError("Expert groups must be aligned and contiguous")

    def inverse(self):
        slots = [0] * len(self.order)
        for slot, expert in enumerate(self.order):
            slots[expert] = slot
        return slots

    def routes(self, block, endpoints):
        """Split one local EP block into contiguous groups in canonical receiver order."""
        if block is None or block.dim != 0 or len(self.order) % (block.count * self.group):
            raise ValueError("Expected whole expert groups on each trainer")
        width = len(self.order) // block.count
        start = block.index * width
        for ep in endpoints:
            size = int(ep["ep_size"])
            if size <= 0 or len(self.order) % (size * self.group):
                raise ValueError("Expected whole expert groups on each receiver")
            span = len(self.order) // size
            for src in range(0, width, self.group):
                lane, offset = divmod(self.order[start + src], span)
                if lane == int(ep["ep_rank"]):
                    yield ep["data_addr"], (0, src, self.group), (0, offset, self.group)
