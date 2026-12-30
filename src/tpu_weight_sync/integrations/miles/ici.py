# SPDX-License-Identifier: Apache-2.0
"""Miles custom weight-transfer protocol for shared-slice ICI transfer."""

from __future__ import annotations

from argparse import Namespace
from collections.abc import Sequence

import torch
import torch.distributed as dist
from miles.backends.sglang_utils.sglang_api_client import SGLangApiClient
from miles.backends.training_utils.parallel import ParallelState
from miles.backends.training_utils.weight_update.hf_weight_iterator import WeightUpdatePlacement
from miles.backends.training_utils.weight_update.protocol import WeightTransferProtocol
from miles.backends.training_utils.weight_update.rollout_cell_updater import create_rollout_cell_updaters
from miles.backends.training_utils.weight_update.session import check_weight_sync_results
from miles.utils import async_utils
from miles.utils.distributed_utils import get_gloo_group
from miles.utils.timer import timer

from tpu_weight_sync.ici import shared_slice
from tpu_weight_sync.integrations.miles._common import model_splits_experts_per_rank

# HF config fields that count a model's routed experts, by model family
_EXPERT_COUNT_FIELDS = ("n_routed_experts", "num_experts", "num_local_experts")


class UpdateWeightIci(WeightTransferProtocol):
    """Device-to-device weight sync over the ICI links of a TPU slice shared with engines.

    The trainer holds slice ranks 0..T-1 and the engines follow it. The n-th engine device after the trainer
    hears from trainer rank n % T (``shared_slice.pair_sources`` with its ``offset`` strategy). For a MoE model
    every engine has k = --rollout-num-gpus-per-engine devices and k divides the trainer's expert shard group
    (the dp_shard ranks of one pipeline stage of one HSDP replica, which hold every expert once), so EP rank j
    of every engine hears from a trainer rank i with i % k == j, and that rank sends the experts EP rank j
    loads: its own EP shard when an engine is one shard group, else the shard it regroups from the m ranks of
    a group m engines wide. Startup refuses every other layout; ``connect`` repeats the check with the engines'
    real sizes and the expert-parallel size they report.
    """

    # Every trainer rank sends whole dense tensors, so it must hold every PP stage's.
    required_placement = WeightUpdatePlacement(gather_pp=True)
    # Each trainer rank sends the experts its paired engine rank loads, not the gathered expert set.
    yields_rank_local_experts = True

    def __init__(self, args: Namespace) -> None:
        super().__init__(args)
        self.group_name = "miles-ici"
        self._streaming = False
        self._pending_load = None

    @classmethod
    def validate_args(cls, args: Namespace) -> None:
        assert args.train_backend == "torchtitan", (
            "ICI weight transfer is implemented for the torchtitan trainer only."
        )
        assert not args.colocate, (
            "ICI weight transfer needs the engine on its own devices of the shared slice."
        )
        assert args.lora_rank <= 0, "LoRA weight sync is not supported for ICI weight transfer."
        assert (
            not args.use_critic
        ), "ICI weight transfer joins one trainer job to the slice; a critic would be a second."
        assert not args.use_fault_tolerance, (
            "ICI weight transfer cannot reconnect a restarted engine to the slice."
        )
        if shared_slice.spec(shared_slice.TRAINER_ENV_VAR) is None:
            raise ValueError(
                f"{cls.__name__} needs {shared_slice.TRAINER_ENV_VAR} on the trainer, "
                "naming the slice it shares with the engine"
            )
        num_experts = _routed_expert_count(args.hf_checkpoint)
        # a train-only run (--debug-train-only, set by --load-debug-rollout-data) starts no engine that
        # receives weights, and miles zeroes --rollout-num-gpus after this check; its stale engine size
        # must not refuse the run. An engine that does join is checked again in connect.
        if num_experts and not args.debug_train_only:
            _validate_moe_engine_layout(args, num_experts=num_experts)

    @classmethod
    def validate_model_config(cls, args: Namespace, model_config: object) -> None:
        """Only grouped experts regroup across a shard group wider than the engine; refuse a per-rank split.

        Runs in the trainer after its process group exists (the parallelism config sized the mesh from it);
        ``args`` is the trainer's config, which has no actor node counts. A train-only run feeds no engine,
        so its engine size does not matter (see ``validate_args``).
        """
        if args.debug_train_only or not model_splits_experts_per_rank(model_config):
            return
        shard_group = _expert_shard_group(
            dist.get_world_size(),
            dp_replicate_size=args.backend.dp_replicate_size,
            pipeline_size=args.backend.pipeline_model_parallel_size,
        )
        if shard_group != args.rollout_num_gpus_per_engine:
            adapter_cls = type(model_config)._owner.state_dict_adapter_cls
            raise ValueError(
                f"ICI weight transfer from an expert shard group of {shard_group} ranks to "
                f"{args.rollout_num_gpus_per_engine}-device engines regroups grouped experts only, but "
                f"{adapter_cls.__name__} splits MoE routed experts per rank; use engines of {shard_group} devices."
            )

    @classmethod
    def before_distributed_init(cls, args: Namespace, *, job_rank: int, job_size: int) -> None:
        shared = shared_slice.spec(shared_slice.TRAINER_ENV_VAR)
        if shared is not None:
            shared_slice.join_trainer(shared, job_rank=job_rank, job_size=job_size)

    def connect(
        self,
        rollout_engines: Sequence[SGLangApiClient],
        engine_gpu_counts: Sequence[int] | None,
        engine_gpu_offsets: Sequence[int] | None,
        engine_cell_ids: Sequence[str],
        parallel_state: ParallelState,
        placement: WeightUpdatePlacement,
        selector: str,
    ) -> None:
        shared = shared_slice.spec(shared_slice.TRAINER_ENV_VAR)
        if shared is None:
            raise ValueError(f"{shared_slice.TRAINER_ENV_VAR} must be set for ICI weight transfer")
        trainer_size = dist.get_world_size()
        engine_slice_ranks = [
            trainer_size + offset + rank
            for offset, count in zip(engine_gpu_offsets or (), engine_gpu_counts or (), strict=True)
            for rank in range(count)
        ]
        if shared.rank_offset != 0 or not engine_slice_ranks or max(engine_slice_ranks) >= shared.size:
            raise ValueError(
                "ICI weight transfer puts the trainer at slice ranks 0.. and its engines right after: "
                f"slice rank offset {shared.rank_offset} (must be 0), trainer ranks {trainer_size}, "
                f"engine devices {engine_gpu_counts} at offsets {engine_gpu_offsets}, slice size {shared.size}"
            )
        # startup checked the flags; an engine's real size can still differ, and then experts go stale. The
        # pairing below is positional, so with every engine of k = --rollout-num-gpus-per-engine devices and k
        # dividing the trainer's expert shard group (hence its rank count), EP rank j of every engine hears
        # from a trainer rank i with i % k == j, whatever offset the engine starts at
        k = self.args.rollout_num_gpus_per_engine
        is_moe = _routed_expert_count(self.args.hf_checkpoint) > 0
        if is_moe:
            shard_group = _expert_shard_group(
                trainer_size,
                dp_replicate_size=self.args.backend.dp_replicate_size,
                pipeline_size=self.args.backend.pipeline_model_parallel_size,
            )
            if set(engine_gpu_counts or ()) != {k} or shard_group % k:
                raise ValueError(
                    f"ICI weight transfer of a MoE model needs engines of one size k = --rollout-num-gpus-per-engine "
                    f"({k}) that divides the trainer's expert shard group ({trainer_size} trainer ranks / "
                    f"--dp-replicate-size {self.args.backend.dp_replicate_size} / --pipeline-model-parallel-size "
                    f"{self.args.backend.pipeline_model_parallel_size} = {shard_group}), got engines of "
                    f"{engine_gpu_counts} devices"
                )
        # the trainer precedes its engines on the slice, so only the positional pairing applies here; the
        # ``same_chip`` strategy needs trainer and engine ranks interleaved on the slice's chips
        source_of = shared_slice.pair_sources(
            list(range(trainer_size)),
            engine_slice_ranks,
            strategy="offset",
        )
        self.rollout_engines = rollout_engines
        self.cell_updaters_of_cell_id = create_rollout_cell_updaters(
            self.args, rollout_engines, engine_cell_ids
        )
        self.is_sender = True
        self._selector = selector
        self._dst_slice_ranks = [dst for dst, src in source_of.items() if src == dist.get_rank()]
        shared_slice.reset_tags()
        if dist.get_rank() == 0:
            shared_slice.post_sources(source_of)
            serves_fp8 = self.args.backend.titan_fp8_recipe is not None
            if is_moe or serves_fp8:
                server_info_of_cell_id = {
                    cell_id: updater.submit_client_call("get_server_info").result()
                    for cell_id, updater in self.cell_updaters_of_cell_id.items()
                }
                if is_moe:
                    _assert_engines_run_ep(server_info_of_cell_id, ep_size=k)
                if serves_fp8:
                    _assert_engines_serve_fp8(server_info_of_cell_id)
            futures = [
                updater.submit_client_call(
                    "init_weights_update_group",
                    master_address=shared.store_host,
                    master_port=shared.store_port,
                    rank_offset=0,
                    world_size=shared.size,
                    group_name=self.group_name,
                    backend=shared_slice.BACKEND_NAME,
                )
                for updater in self.cell_updaters_of_cell_id.values()
            ]
            async_utils.wait_futures(futures)

    def begin_sync(self, weight_version: int, iter_buckets) -> bool:
        if self._pending_load is not None:
            raise RuntimeError("Previous ICI bucket has not finished loading")
        self._streaming = True
        return True

    def after_base_weights(self) -> None:
        self._streaming = False
        if self._pending_load is not None:
            self._finish_load()

    def send_bucket(self, bucket: list[tuple[str, torch.Tensor]]) -> None:
        names = [name for name, _ in bucket]
        pack_error = None
        packed: torch.Tensor | None = None
        try:
            if self._dst_slice_ranks or dist.get_rank() == 0:
                # Pack into one materialized 1D int16 PjRtBuffer: avoids 3D XLA tile-padding
                # mismatches (e.g., Qwen3.5 conv1d.weight) and torch_tpu CrossHostSendBuffers
                # segfaults on dtype views.
                packed = shared_slice.pack([tensor for _, tensor in bucket])
        except Exception as error:  # noqa: BLE001 - agreed across ranks in _finish_load
            pack_error = error
        self._finish_load(pack_error)
        futures = []
        if dist.get_rank() == 0:
            futures = [
                updater.submit_client_call(
                    "update_weights_from_distributed",
                    names=names,
                    dtypes=[tensor.dtype for _, tensor in bucket],
                    shapes=[tensor.shape for _, tensor in bucket],
                    selector=self._selector,
                    group_name=self.group_name,
                )
                for updater in self.cell_updaters_of_cell_id.values()
            ]
        with timer("ici_send"):
            for dst_slice_rank in self._dst_slice_ranks:
                shared_slice.send(packed, dst_slice_rank, names=names)
        self._pending_load = futures, packed
        if not self._streaming:
            self._finish_load()

    def _finish_load(self, pack_error: Exception | None = None) -> None:
        pending = self._pending_load
        self._pending_load = None
        with timer("ici_engine_load"):
            engine_error = None
            if pending is not None and pending[0]:
                try:
                    check_weight_sync_results(async_utils.wait_futures(pending[0]), is_lora=False)
                except Exception as error:  # noqa: BLE001 - re-raised after all ranks agree
                    engine_error = error
            status = torch.tensor([engine_error is None, pack_error is None], dtype=torch.int32)
            dist.all_reduce(status, op=dist.ReduceOp.MIN, group=get_gloo_group())
        if engine_error is not None:
            raise engine_error
        if pack_error is not None:
            raise pack_error
        if not status[0].item():
            raise RuntimeError("the engine failed to load an ICI weight bucket (see trainer rank 0)")
        if not status[1].item():
            raise RuntimeError("another trainer rank failed to pack an ICI weight bucket")


def _routed_expert_count(hf_checkpoint: str) -> int:
    """How many routed experts the checkpoint's text model has; 0 for a dense model."""
    from miles.utils.hf_utils.config import load_hf_config

    hf_config = load_hf_config(hf_checkpoint).get_text_config()
    for name in _EXPERT_COUNT_FIELDS:
        count = getattr(hf_config, name, None)
        if count:
            return count
    return 0


def _expert_shard_group(trainer_ranks: int, *, dp_replicate_size: int, pipeline_size: int) -> int:
    """The trainer ranks that together hold every routed expert once: one pipeline stage of one HSDP replica.

    Checks the flags before dividing by them, so a bad value names itself instead of raising ZeroDivisionError
    or flooring the group silently.
    """
    if dp_replicate_size < 1:
        raise ValueError(f"--dp-replicate-size must be at least 1, got {dp_replicate_size}")
    if pipeline_size < 1:
        raise ValueError(f"--pipeline-model-parallel-size must be at least 1, got {pipeline_size}")
    groups = dp_replicate_size * pipeline_size
    if trainer_ranks < groups or trainer_ranks % groups:
        raise ValueError(
            f"{trainer_ranks} trainer ranks do not split into --dp-replicate-size {dp_replicate_size} replicas "
            f"of --pipeline-model-parallel-size {pipeline_size} stages"
        )
    return trainer_ranks // groups


def _validate_moe_engine_layout(args: Namespace, *, num_experts: int) -> None:
    """Refuse an engine layout whose EP ranks would keep stale experts, naming the failing value.

    Engine rank j of every k-device engine loads EP shard j of k, sent by trainer rank i (j = i % k):
    its own experts when an engine is one expert shard group (all trainer ranks or one HSDP replica's
    dp_shard ranks), else gathered from the m shards of a group m engines wide.
    """
    engine_size = args.rollout_num_gpus_per_engine
    if engine_size < 1:
        raise ValueError(f"--rollout-num-gpus-per-engine must be at least 1, got {engine_size}")
    trainer_ranks = args.actor_num_nodes * args.actor_num_gpus_per_node
    shard_group = _expert_shard_group(
        trainer_ranks,
        dp_replicate_size=args.dp_replicate_size,
        pipeline_size=args.pipeline_model_parallel_size,
    )
    assert args.sglang_ep_size == engine_size and shard_group % engine_size == 0, (
        "ICI weight transfer of a MoE model needs engines whose devices divide the trainer's expert shard "
        f"group ({trainer_ranks} trainer ranks / --dp-replicate-size {args.dp_replicate_size} / "
        f"--pipeline-model-parallel-size {args.pipeline_model_parallel_size} = {shard_group}), with "
        f"--sglang-ep-size equal to them, got {engine_size} devices per engine and --sglang-ep-size "
        f"{args.sglang_ep_size}; other expert splits would keep stale experts."
    )
    # every export splits the experts evenly over the shard group (the engine itself when the two coincide)
    assert num_experts % shard_group == 0, (
        f"ICI weight transfer from an expert shard group of {shard_group} ranks to {engine_size}-device "
        f"engines needs {num_experts} experts divisible by {shard_group}"
    )
    # the gather over a wider group is one exchange every rank enters, so no pipeline stages
    assert shard_group == engine_size or args.pipeline_model_parallel_size == 1, (
        f"ICI weight transfer from an expert shard group of {shard_group} ranks to {engine_size}-device "
        f"engines needs --pipeline-model-parallel-size 1, got {args.pipeline_model_parallel_size}"
    )


def _assert_engines_run_ep(server_info_of_cell_id: dict, *, ep_size: int) -> None:
    """An engine that reports its expert-parallel size must split its experts the way the trainer sends them."""
    for cell_id, server_info in server_info_of_cell_id.items():
        reported = None if server_info is None else server_info.get("ep_size")
        if reported is not None and reported != ep_size:
            raise ValueError(
                f"ICI weight transfer sends each engine EP shard j of --rollout-num-gpus-per-engine ({ep_size}), "
                f"but rollout engine {cell_id} reports ep_size {reported}; launch it with --ep-size {ep_size}"
            )


def _assert_engines_serve_fp8(server_info_of_cell_id: dict) -> None:
    for cell_id, server_info in server_info_of_cell_id.items():
        quantization = None if server_info is None else server_info.get("quantization")
        if quantization != "fp8":
            raise ValueError(
                f"--titan-fp8-recipe trains with W8A8 FP8 linears, but rollout engine {cell_id} serves "
                f"--quantization {quantization}; launch it with --quantization fp8 --tpu-fp8-runtime channelwise"
            )
