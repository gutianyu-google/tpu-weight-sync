"""Print the frozen Qwen3.5 EP32 paired placement as JSON, using the first ten calibration steps."""

import json
from pathlib import Path


def assign(counts):
    """Place the heaviest remaining pair on the least loaded non-full rank."""
    loads = [0] * 32
    ranks = [[] for _ in loads]
    pairs = [sum(counts[i : i + 2]) for i in range(0, 256, 2)]
    for pair in sorted(range(128), key=pairs.__getitem__, reverse=True):
        rank = min((i for i in range(32) if len(ranks[i]) < 8), key=loads.__getitem__)
        ranks[rank].extend((2 * pair, 2 * pair + 1))
        loads[rank] += pairs[pair]
    return [expert for rank in ranks for expert in rank]


if __name__ == "__main__":
    path = Path(__file__).resolve().parents[2] / "docs/benchmarks/122b-sync-evidence.json"
    steps = json.loads(path.read_text())["paired_routes"]["counts"][:10]
    layers = zip(*steps, strict=True)
    print(json.dumps([assign(list(map(sum, zip(*rows, strict=True)))) for rows in layers]))
