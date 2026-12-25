# tpu-weight-sync

Experimental BF16 weight transfer between TPU trainers and inference engines.
Version 0.2.0a2 includes the [design review](docs/review.html) fixes. Install the same candidate and adapters on every worker. Old receivers lack the required stream-bound install capability.

## Transfer contract

1. Have every trainer call `gather_manifest(..., include_placement=True, cache=...)` on the same globally ordered CPU process group. Supply a separate `ManifestCache` on every rank or disable caching everywhere. One changed rank forces everyone to rebuild.
2. Pass the placement to `Coordinator.prepare` on the leader and broadcast its immutable `TransferPlan`. Each sender checks its local layout and the destination lanes. On placement drift, stop the delta, reset all senders and the coordinator, and export a new full snapshot including frozen towers. Miles invalidates the failed transfer. Retry on a fresh stream.
3. Collect sender outcomes before calling `install`. The receiver requires the stream ID and target version. Registered streams never reuse a target version. Background reports additionally require the transfer ID and trainer rank.
4. Keep serving paused through the final model load, postprocessing, session close and policy version update. A mirror version alone does not certify a usable policy. Commit the sender snapshots and coordinator receipt after the framework succeeds. If installation or publication is uncertain, replace affected engines and start with a full transfer. There is no in-place rollback.
5. Shared-slice ICI remains a separate selectable path. This package implements the cross-slice TBD1 protocol. Use the pre-tiled expert option only with a compatible layout on both sides.

## Local checks

Use Python 3.10 or later. The codec needs NumPy and Zstandard. The session tests also require PyTorch.

```sh
python -m pip install -e '.[sessions,test]'
python -m pytest -q tests
```

The [CPU example](tests/test_sessions.py) exercises full replication, changed weights and a no-change update. Hardware and framework checks in [tests/integration](tests/integration) require their respective runtimes and explicit invocation. Use the transport only on a trusted, isolated cluster network.

## Integration snapshots

Install the same package on every trainer and inference worker. The following patches contain the changes to the pinned framework checkouts. Apply each with `git apply --check` first, then `git apply` from the indicated repository. These are source snapshots for reproducing the experiment. The upstream PRs contain the original standalone implementations.

| Adapter | Base revision | Snapshot |
| --- | --- | --- |
| Miles | [244fe295a0](https://github.com/radixark/miles/commit/244fe295a0b7a5aac3c03fba7f3a04de1bb90d46) | [Miles patch](integrations/miles-phase2.patch) |
| SGLang | [cac8f20050](https://github.com/sgl-project/sglang-torchtpu/commit/cac8f20050f341aae8f8cf8f493040894570a316) | [SGLang patch](integrations/sglang-torchtpu-phase2.patch) |

## Evidence and design history

- [Review fixes and hardware validation](docs/benchmarks/122b-fixed.html)
- [Original design review and release gates](docs/review.html)
- [Earlier 0.2.0a1 Qwen3.5-122B-A10B results](docs/benchmarks/122b-results.html) and [rank-level evidence](docs/benchmarks/122b-evidence.json)
- [Phase 2 session tests](docs/phase2.html) and [device comparisons](docs/benchmarks/phase2-tpu-checks.csv)
- [Original proposal](docs/design.html) and [Phase 1 validation](docs/validation.html)

Transport code was adapted from the pinned Miles and SGLang TPU sources. See the [upstream notices and license](third_party).
