# tpu-weight-sync

Experimental BF16 weight transfer between TPU trainers and inference engines.
This repository captures the 0.2.0a1 implementation used for the 122B cross-slice experiment.

**Do not deploy with changing shard ownership.** Reset the coordinator and every sender and start with a full transfer after any placement change. The current delta cache can silently retain old weights. Avoid standalone RAW_H2D mode 2 without a chunk loader. Use identical collective settings on every tensor-parallel rank. See the [design review](docs/review.html) for additional limitations and release gates.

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

- [Design review and release gates](docs/review.html)
- [Qwen3.5-122B-A10B results](docs/benchmarks/122b-results.html) and [rank-level evidence](docs/benchmarks/122b-evidence.json)
- [Phase 2 session tests](docs/phase2.html) and [device comparisons](docs/benchmarks/phase2-tpu-checks.csv)
- [Original proposal](docs/design.html) and [Phase 1 validation](docs/validation.html)

Transport code was adapted from the pinned Miles and SGLang TPU sources. See the [upstream notices and license](third_party).
