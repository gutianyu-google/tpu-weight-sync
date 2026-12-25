"""Qwen3.5-122B-A10B, derived from ours-tpu-delta at 486f07d, scripts only."""

from __future__ import annotations

import datetime
import json
import logging
import math
import os
import pathlib
import secrets
import shlex
import socket
import subprocess
import sys
import time
import urllib.request
from dataclasses import dataclass

import ray
import torch.distributed as dist
from drain import cleanup, finish_head, finish_peer

logger = logging.getLogger(__name__)
_RAY = [sys.executable, "-m", "ray.scripts.scripts"]
_SCAN_EMITTER_OFF = "--xla_tpu_use_associative_scan_emitter=false"
# sglang-torchtpu's benchmark/tpu/common_env.sh flags (exporting LIBTPU_INIT_ARGS replaces them there), with scoped
# VMEM at the v7x maximum
_ENGINE_LIBTPU_ARGS = (
    "--xla_tpu_scoped_vmem_limit_kib=65472 "
    "--xla_tpu_enable_async_collective_fusion=true "
    "--xla_tpu_overlap_compute_collective_tc=true "
    "--xla_tpu_enable_async_collective_fusion_multiple_steps=true "
    "--xla_tpu_enable_latency_hiding_scheduler=true "
    "--xla_latency_hiding_scheduler_rerun=10 "
    "--xla_tpu_all_gather_collective_matmul_mode=post_spmd_conservative "
    "--xla_tpu_reduce_scatter_collective_matmul_mode=post_spmd_conservative "
    "--xla_tpu_enable_sparse_core_collective_offload_all_reduce=false "
    "--xla_tpu_offload_gather_to_sparsecore=false "
    "--xla_tpu_enable_sparse_core_collective_offload_reduce_scatter=false "
    f"{_SCAN_EMITTER_OFF}"
)
# the engine's other flags change neither the trainer's compile time nor its step time
_TRAINER_LIBTPU_ARGS = _SCAN_EMITTER_OFF

_SGLANG_GDN_FP8_IGNORED_LAYERS = (
    "linear_attn.in_proj_qkv,linear_attn.in_proj_z,linear_attn.in_proj_a,linear_attn.in_proj_b,linear_attn.out_proj"
)

_GKE_TPU_ENV_VARS = (
    "TPU_VISIBLE_CHIPS",
    "TPU_CHIPS_PER_HOST_BOUNDS",
    "TPU_HOST_BOUNDS",
    "TPU_WORKER_HOSTNAMES",
    "TPU_WORKER_ID",
    "TPU_NAME",
    "TPU_TOPOLOGY",
    "MEGASCALE_COORDINATOR_ADDRESS",
    "MEGASCALE_NUM_SLICES",
    "MEGASCALE_PORT",
    "MEGASCALE_SLICE_ID",
    "CLOUD_TPU_TASK_ID",
)

# TPU v7x host has 2x2 physical chips (8 TensorCores).
_ENGINE_TOPOLOGIES: dict[int, str] = {
    1: "1,1,1,1",
    2: "1,1,1,2",
    4: "1,2,1,2",
    8: "2,2,1,2",
}


@dataclass(frozen=True)
class ModelPreset:
    key: str
    model_dir_name: str
    default_hf_id: str
    titan_model_name: str
    titan_model_flavor: str
    default_tp: int
    default_ep: int
    default_rollout_bs: int
    default_n_samples: int
    default_seq_len: int
    default_max_resp: int
    default_max_reqs: int
    default_mem_fraction_static: float = 0.70
    default_routing_replay: bool = False
    is_gdn: bool = False
    sglang_extra_args: str = ""
    trainer_libtpu_extra: str = ""
    # bounds the whole weight sync, each engine call in it and the tpu-sync unit registration
    sync_timeout_s: float = 600.0
    # transfer rounds per sync; an engine stages one round's weights at a time
    tpu_sync_groups: int = 1


MODEL_PRESETS: dict[str, ModelPreset] = {
    "122b": ModelPreset(
        key="122b",
        model_dir_name="Qwen3.5-122B-A10B",
        default_hf_id="Qwen/Qwen3.5-122B-A10B",
        titan_model_name="qwen3_5",
        titan_model_flavor="122B-A10B",
        default_tp=16,
        default_ep=16,
        default_rollout_bs=64,
        default_n_samples=16,
        default_seq_len=5120,
        default_max_resp=4096,
        default_max_reqs=128,
        default_mem_fraction_static=0.6,
        default_routing_replay=False,
        is_gdn=True,
        sglang_extra_args="--moe-a2a-backend none",
        trainer_libtpu_extra="--xla_tpu_scoped_vmem_limit_kib=65472",
        sync_timeout_s=3600.0,
        tpu_sync_groups=8,
    ),
}

_DEVICES_PER_HOST = 8
# sglang's torch.distributed rendezvous on node 0 of a multi-host engine
_ENGINE_DIST_PORT = 10011
# Qwen3.5 engine settings from scripts/tpu/run_qwen3_5_torchtitan.py: warm the short extend buckets a prefix-cache hit
# needs, and skip the vision tower's precompile (rollouts are text only)
_GDN_ENGINE_ARGS = ("--tpu-compile-tokens", "128", "256", "512", "1024", "2048")
_GDN_ENGINE_ENV = {"SGLANG_TPU_VIT_PRECOMPILE_SIZES": ""}
# dapo grades the "Answer:" line the dapo-math prompts ask for; the eval set gets the same instruction
_GDN_REWARD_ARGS = ("--rm-type", "dapo", "--reward-key", "score", "--eval-reward-key", "acc")


def _engine_topology(tp_size: int) -> str:
    if tp_size not in _ENGINE_TOPOLOGIES:
        raise ValueError(f"Unsupported tp_size={tp_size}; expected one of {sorted(_ENGINE_TOPOLOGIES)}")
    return _ENGINE_TOPOLOGIES[tp_size]


def _engine_settings(spec: ModelPreset, quant: str) -> tuple[int, int, float]:
    tp = int(os.environ.get("MILES_ROLLOUT_TP", spec.default_tp))
    ep = int(os.environ.get("MILES_EP_SIZE", spec.default_ep))
    fraction = float(os.environ.get("MILES_MEM_FRACTION_STATIC", spec.default_mem_fraction_static))
    if quant not in ("", "bf16") or tp != 16 or ep != 16:
        raise ValueError("this launcher needs two BF16 TP16/EP16 engines")
    return tp, ep, fraction


def _validate_engine_layout(*, tp_size: int, num_rollout_hosts: int) -> None:
    if tp_size <= _DEVICES_PER_HOST:
        _engine_topology(tp_size)
        return
    if tp_size % _DEVICES_PER_HOST or num_rollout_hosts % (tp_size // _DEVICES_PER_HOST):
        raise ValueError(
            f"MILES_ROLLOUT_TP={tp_size} spans {tp_size / _DEVICES_PER_HOST} hosts per engine: it must be a multiple "
            f"of {_DEVICES_PER_HOST} whose host count divides MILES_ROLLOUT_HOSTS={num_rollout_hosts}"
        )


def _validate_trainer_topology(topology: str, *, num_trainer_hosts: int) -> None:
    devices = math.prod(int(d) for d in topology.split(","))
    if devices != num_trainer_hosts * _DEVICES_PER_HOST:
        raise ValueError(
            f"trainer topology {topology} has {devices} devices, not the {num_trainer_hosts * _DEVICES_PER_HOST} of "
            f"MILES_TRAINER_HOSTS={num_trainer_hosts}; set MILES_TPU_TOPOLOGY to the trainer slice (e.g. 4x4x8)"
        )


def _host_ip() -> str:
    ip = os.environ.get("POD_IP", "").strip()
    if ip:
        return ip
    return socket.gethostbyname(socket.gethostname())


def _resolve_coord_ip(coord_host: str, timeout_s: float = 300.0) -> str:
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            return socket.gethostbyname(coord_host)
        except OSError:
            if time.monotonic() > deadline:
                raise
            time.sleep(2.0)


def _resolve_admin_api_key(store: dist.TCPStore, *, is_master: bool) -> str:
    """Share SGLANG_ADMIN_API_KEY via TCPStore, generating a random key on trainer host 0 when unset."""
    explicit = os.environ.get("SGLANG_ADMIN_API_KEY", "").strip()
    if is_master:
        key = explicit or secrets.token_urlsafe(24)
        store.set("sglang_admin_api_key", key)
        return key
    shared = store.get("sglang_admin_api_key").decode()
    if explicit and explicit != shared:
        raise ValueError("SGLANG_ADMIN_API_KEY does not match trainer host 0")
    return shared


def _strip_gke_tpu_env() -> dict[str, str]:
    return {var: os.environ.pop(var) for var in _GKE_TPU_ENV_VARS if var in os.environ}


def _check_model(directory: pathlib.Path) -> None:
    """A config can be the first file copied. Check the index and every weight shard before use."""
    index = directory / "model.safetensors.index.json"
    shards = set(json.loads(index.read_text())["weight_map"].values()) if index.is_file() else {"model.safetensors"}
    if not shards:
        raise ValueError(f"Empty weight index in {directory}")
    for name in ("config.json", *shards):
        if not (directory / name).stat().st_size:
            raise ValueError(f"Empty checkpoint file: {directory / name}")


def _wait_ray_nodes(address: str, *, num_nodes: int, timeout_s: float) -> None:
    """Submitting before every trainer host joined would place the actors on fewer hosts."""
    ray.init(address=address, logging_level="ERROR")
    try:
        deadline = time.monotonic() + timeout_s
        while (alive := sum(node["Alive"] for node in ray.nodes())) < num_nodes:
            if time.monotonic() > deadline:
                raise TimeoutError(f"only {alive} of {num_nodes} trainer hosts joined the Ray cluster")
            time.sleep(2.0)
    finally:
        ray.shutdown()


def _wait_health(
    port: int,
    proc: subprocess.Popen,
    *,
    timeout_s: float = 1800.0,
    poll_interval_s: float = 3.0,
) -> None:
    url = f"http://127.0.0.1:{port}/health"
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        rc = proc.poll()
        if rc is not None:
            raise RuntimeError(f"SGLang server on port {port} exited before becoming healthy (rc={rc})")
        try:
            with urllib.request.urlopen(url, timeout=5) as resp:
                if resp.status == 200:
                    return
        except OSError:
            logger.debug("Waiting for SGLang health", exc_info=True)
        time.sleep(poll_interval_s)
    raise TimeoutError(f"SGLang server on port {port} did not become healthy within {timeout_s}s")


@dataclass(frozen=True)
class _EnginePlacement:
    """Where one sglang server process of a rollout host runs."""

    slot: int
    base_device: int
    # hosts of this engine in node-rank order; one host for an engine of up to 8 devices
    hosts: tuple[str, ...]
    node_rank: int


def _engine_placements(store: dist.TCPStore, *, host_idx: int, my_ip: str, tp_size: int) -> list[_EnginePlacement]:
    """Several engines on one host for TP < 8, or this host's node of an engine spanning tp_size // 8 hosts.

    The hosts of a multi-host engine are consecutive rollout host indices, which must be one ICI slice in
    TPU_WORKER_ID order.
    """
    if tp_size <= _DEVICES_PER_HOST:
        return [
            _EnginePlacement(slot=slot, base_device=slot * tp_size, hosts=(my_ip,), node_rank=0)
            for slot in range(_DEVICES_PER_HOST // tp_size)
        ]
    hosts_per_engine = tp_size // _DEVICES_PER_HOST
    first = host_idx - host_idx % hosts_per_engine
    store.set(f"rollout_host_{host_idx}_ip", my_ip)
    hosts = tuple(store.get(f"rollout_host_{i}_ip").decode() for i in range(first, first + hosts_per_engine))
    if len(set(hosts)) != 2:
        raise ValueError(f"expected two distinct rollout hosts, got {hosts}")
    print(f"rollout slice={first // 2} hosts={hosts} rank={host_idx - first}", flush=True)
    return [_EnginePlacement(slot=0, base_device=0, hosts=hosts, node_rank=host_idx - first)]


def _engine_env(
    placement: _EnginePlacement,
    *,
    tp_size: int,
    spec: ModelPreset,
    my_ip: str,
    admin_api_key: str,
    slice_env: dict[str, str],
):
    env = os.environ.copy()
    env.update(
        {
            "POD_IP": my_ip,
            "SGLANG_ADMIN_API_KEY": admin_api_key,
            "LIBTPU_INIT_ARGS": _ENGINE_LIBTPU_ARGS,
            "TORCH_TPU_TIER2_COMPILATION_CACHE": "disabled",
            "TORCHINDUCTOR_FX_GRAPH_CACHE": "0",
            "TORCHINDUCTOR_AUTOGRAD_CACHE": "0",
            "TPU_SKIP_MDS_QUERY": "true",
            "TPU_DISABLE_DIAGNOSTIC_COORDINATOR": "1",
            "TPU_ENABLE_TELEMETRY": "0",
            # the batched ragged paged attention reads this KV layout fastest
            "SGLANG_TPU_USE_SEQ_ALONG_LANE_KV": "1",
        }
    )
    if spec.is_gdn:
        env.update(_GDN_ENGINE_ENV)
    if len(placement.hosts) == 1:
        base_sb_port = 31000 + placement.slot * 16
        env["TORCH_TPU_TOPOLOGY"] = _engine_topology(tp_size)
        env["TORCH_TPU_SLICEBUILDER_ADDRESSES"] = ",".join(f"127.0.0.1:{base_sb_port + i}" for i in range(tp_size))
    else:
        # sglang-torchtpu derives the slice builders and topology of a multi-host engine from these
        # with host-order normalization off, the engine node rank must be the host's TPU worker id in its slice
        env.update({var: slice_env[var] for var in ("TPU_HOST_BOUNDS", "TPU_CHIPS_PER_HOST_BOUNDS", "TPU_WORKER_ID")})
        if int(slice_env["TPU_WORKER_ID"]) != placement.node_rank:
            raise ValueError(
                f"rollout host {placement.node_rank} of its engine is TPU worker {slice_env['TPU_WORKER_ID']} of its slice; "
                "give each rollout slice consecutive MILES_HOST_INDEX values in TPU worker order"
            )
        env["TPU_WORKER_HOSTNAMES"] = ",".join(placement.hosts)
        env["TPU_TOPOLOGY"] = os.environ.get("MILES_ROLLOUT_TPU_TOPOLOGY", f"2x2x{len(placement.hosts)}")
    return env


def _engine_cmd(
    placement: _EnginePlacement,
    *,
    port: int,
    spec: ModelPreset,
    model_dir: pathlib.Path,
    tp_size: int,
    ep_size: int,
    seq_len: int,
    max_reqs: int,
    mem_fraction_static: float,
    quant: str,
    fp8_runtime: str,
    routing_replay: bool,
    extra_sglang_args: str,
) -> list[str]:
    cmd = [
        sys.executable,
        "-m",
        "sglang.launch_server",
        "--model-path",
        str(model_dir),
        "--host",
        "0.0.0.0",
        "--port",
        str(port),
        "--device",
        "tpu",
        "--dtype",
        "bfloat16",
        "--tp-size",
        str(tp_size),
        "--base-gpu-id",
        str(placement.base_device),
        "--gpu-id-step",
        "1",
        "--ep-size",
        str(ep_size),
        "--attention-backend",
        "pallas_tpu_rpa_batched",
        "--page-size",
        "256",
        "--kv-cache-dtype",
        "bfloat16",
        "--context-length",
        str(seq_len),
        # no prefill chunk may exceed the largest compiled token bucket
        "--chunked-prefill-size",
        "2048",
        "--grammar-backend",
        "none",
        "--mem-fraction-static",
        str(mem_fraction_static),
        "--max-running-requests",
        str(max_reqs),
        # disables the piecewise prefill graph, which TPU does not implement
        "--enable-torch-compile",
        "--torch-compile-max-bs",
        str(max_reqs),
        "--skip-server-warmup",
        "--tpu-compile-tracer",
        "direct",
    ]
    if len(placement.hosts) > 1:
        cmd.extend(
            [
                "--nnodes",
                str(len(placement.hosts)),
                "--node-rank",
                str(placement.node_rank),
                "--dist-init-addr",
                f"{placement.hosts[0]}:{_ENGINE_DIST_PORT}",
                # these pods report host-relative chip coordinates, so the engine cannot order hosts itself
                "--no-tpu-node-normalization",
            ]
        )
    if spec.is_gdn:
        cmd.extend(_GDN_ENGINE_ARGS)
    if routing_replay:
        cmd.append("--enable-return-routed-experts")
    if quant == "fp8":
        cmd.extend(["--quantization", "fp8", "--tpu-fp8-runtime", fp8_runtime])
    if spec.sglang_extra_args:
        cmd.extend(shlex.split(spec.sglang_extra_args))
    if extra_sglang_args:
        cmd.extend(shlex.split(extra_sglang_args))
    return cmd


def _launch_rollout_host(
    *,
    store: dist.TCPStore,
    host_idx: int,
    spec: ModelPreset,
    tp_size: int,
    ep_size: int,
    quant: str,
    admin_api_key: str,
    compile_cache_dir: str,
    health_timeout_s: float,
    log_dir: pathlib.Path,
    slice_env: dict[str, str],
    **engine_args,
) -> None:
    my_ip = _host_ip()
    placements = _engine_placements(store, host_idx=host_idx, my_ip=my_ip, tp_size=tp_size)
    procs: list[subprocess.Popen] = []
    serving: list[tuple[int, subprocess.Popen]] = []
    try:
        for placement in placements:
            port = 30000 + placement.slot * 10
            env = _engine_env(
                placement, tp_size=tp_size, spec=spec, my_ip=my_ip, admin_api_key=admin_api_key, slice_env=slice_env
            )
            if compile_cache_dir:
                tag = f"{spec.key}_tp{tp_size}_ep{ep_size}_{quant or 'bf16'}_slot{placement.slot}_node{placement.node_rank}"
                cache_path = pathlib.Path(compile_cache_dir) / tag
                cache_path.mkdir(parents=True, exist_ok=True)
                env["TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT"] = str(cache_path)
            if quant == "fp8" and spec.is_gdn:
                env["SGLANG_FP8_IGNORED_LAYERS"] = _SGLANG_GDN_FP8_IGNORED_LAYERS
            cmd = _engine_cmd(
                placement, port=port, spec=spec, tp_size=tp_size, ep_size=ep_size, quant=quant, **engine_args
            )

            log_path = log_dir / f"sglang_slot{placement.slot}_node{placement.node_rank}_port{port}.log"
            with log_path.open("w") as log_file:
                proc = subprocess.Popen(cmd, env=env, stdout=log_file, stderr=subprocess.STDOUT, start_new_session=True)
            procs.append(proc)
            # only node 0 of an engine serves HTTP
            if placement.node_rank == 0:
                serving.append((port, proc))

        for port, proc in serving:
            _wait_health(port, proc, timeout_s=health_timeout_s)

        urls = [f"http://{my_ip}:{port}" for port, _ in serving]
        store.set(f"rollout_host_{host_idx}_urls", json.dumps(urls))
        print(f"[rollout {host_idx}] Ready & published: {urls}", flush=True)

        finish_peer(store, f"rollout-{host_idx}", procs, follower=not serving)
    finally:
        cleanup(procs)


def main() -> None:
    role = os.environ["MILES_ROLE"].strip().lower()
    host_idx = int(os.environ.get("MILES_HOST_INDEX", os.environ.get("JOB_COMPLETION_INDEX", "0")))
    coord_host = os.environ["MILES_COORD_HOST"].strip()
    num_trainer_hosts = int(os.environ.get("MILES_TRAINER_HOSTS", "1"))
    num_rollout_hosts = int(os.environ.get("MILES_ROLLOUT_HOSTS", "1"))
    output_dir = pathlib.Path(os.environ["MILES_OUTPUT_DIR"])
    output_dir.mkdir(parents=True, exist_ok=True)

    spec = MODEL_PRESETS[os.environ.get("MILES_MODEL", "4b").strip().lower()]
    quant = os.environ.get("MILES_SGLANG_QUANT", "").strip().lower()
    tp_size, ep_size, mem_fraction_static = _engine_settings(spec, quant)
    num_rollout = int(os.environ.get("MILES_NUM_ROLLOUT", "100"))
    rollout_bs = int(os.environ.get("MILES_ROLLOUT_BS", str(spec.default_rollout_bs)))
    n_samples = int(os.environ.get("MILES_N_SAMPLES", str(spec.default_n_samples)))
    global_bs = int(os.environ.get("MILES_GLOBAL_BS", str(rollout_bs * n_samples)))
    seq_len = int(os.environ.get("MILES_SEQ_LEN", str(spec.default_seq_len)))
    max_resp = int(os.environ.get("MILES_MAX_RESP_LEN", str(spec.default_max_resp)))
    max_reqs = int(os.environ.get("MILES_MAX_REQS", str(spec.default_max_reqs)))
    fp8_runtime = os.environ.get("MILES_TPU_FP8_RUNTIME", "channelwise").strip()
    fully_async = os.environ.get("MILES_FULLY_ASYNC", "0").strip() == "1"
    routing_replay = os.environ.get("MILES_ROUTING_REPLAY", "1" if spec.default_routing_replay else "0") == "1"
    lr = os.environ.get("MILES_LR", "1e-6" if spec.key == "4b" else "2.5e-6")
    weight_decay = os.environ.get("MILES_WEIGHT_DECAY", "0.1" if spec.key == "4b" else "0.01")
    adam_beta2 = os.environ.get("MILES_ADAM_BETA2", "0.98" if spec.key == "4b" else "0.999")
    # This timing run uses rollout and train only, without periodic evaluation.
    seed = int(os.environ.get("MILES_SEED", "42"))
    compile_cache_dir = os.environ.get("MILES_COMPILE_CACHE_DIR", "").strip()
    extra_train_args = os.environ.get("MILES_EXTRA_TRAIN_ARGS", "").strip()
    extra_sglang_args = os.environ.get("MILES_EXTRA_SGLANG_ARGS", "").strip()
    # Require the staged checkpoint instead of downloading weights on every host.
    health_timeout_s = float(os.environ.get("MILES_ROLLOUT_HEALTH_TIMEOUT_S", "1800"))
    # Keep TCPStore wait above per-engine cold-compile health timeout so trainer host 0 never times out first.
    store_timeout_s = float(os.environ.get("MILES_STORE_TIMEOUT_S", str(max(3600.0, health_timeout_s * 2))))
    sync_timeout_s = os.environ.get("MILES_WEIGHT_SYNC_TIMEOUT_S", str(spec.sync_timeout_s))
    # The legacy tpu-sync group count is inapplicable to tpu-delta.
    enable_thinking = os.environ.get("MILES_ENABLE_THINKING", "0") == "1"
    max_prompt_len = os.environ.get("MILES_MAX_PROMPT_LEN", "1024")
    _validate_engine_layout(tp_size=tp_size, num_rollout_hosts=num_rollout_hosts)

    raw_topo = os.environ.get("MILES_TPU_TOPOLOGY", os.environ.get("TPU_TOPOLOGY", "")).strip()
    default_topo = f"2,2,{num_trainer_hosts},2" if role == "trainer" else "2,2,1,2"
    trainer_topo = (
        raw_topo
        if raw_topo.count(",") == 3
        else (f"{raw_topo.replace('x', ',')},2" if raw_topo and "x" in raw_topo else default_topo)
    )
    if role == "trainer":
        _validate_trainer_topology(trainer_topo, num_trainer_hosts=num_trainer_hosts)
    slice_env = _strip_gke_tpu_env()

    model_dir = pathlib.Path(os.environ["MILES_MODEL_SRC_DIR"]).resolve()
    _check_model(model_dir)
    if role not in {"trainer", "rollout"} or not 0 <= host_idx < 4:
        raise ValueError(f"invalid host {role}/{host_idx}")
    if (num_trainer_hosts, num_rollout_hosts) != (4, 4):
        raise ValueError("expected four trainer and four rollout hosts")
    if not fully_async or not math.isclose(float(lr), 1e-6) or global_bs != rollout_bs * n_samples or global_bs % 32:
        raise ValueError("expected fully async, lr=1e-6 and complete batches divisible by 32")
    if int(max_prompt_len) + max_resp > seq_len:
        raise ValueError("sequence length is too short for prompt plus response")
    train_data = pathlib.Path(os.environ["MILES_PROMPT_DATA"]).resolve()
    if role == "trainer" and host_idx == 0:
        with train_data.open() as f:
            example = json.loads(next(f))
        if not example.get("prompt") or "label" not in example:
            raise ValueError(f"expected DAPO JSONL with prompt and label in {train_data}")
    print(f"{role}/{host_idx} ip={_host_ip()} coordinator={coord_host} model={model_dir}", flush=True)

    log_dir = output_dir / f"{role}_{host_idx}"
    log_dir.mkdir(parents=True, exist_ok=True)

    is_master = role == "trainer" and host_idx == 0
    coord_ip = _host_ip() if is_master else _resolve_coord_ip(coord_host)
    store = dist.TCPStore(
        host_name=coord_ip,
        port=29580,
        world_size=num_trainer_hosts + num_rollout_hosts,
        is_master=is_master,
        timeout=datetime.timedelta(seconds=store_timeout_s),
    )
    admin_api_key = _resolve_admin_api_key(store, is_master=is_master)

    if role == "rollout":
        _launch_rollout_host(
            store=store,
            host_idx=host_idx,
            spec=spec,
            tp_size=tp_size,
            ep_size=ep_size,
            quant=quant,
            admin_api_key=admin_api_key,
            compile_cache_dir=compile_cache_dir,
            health_timeout_s=health_timeout_s,
            log_dir=log_dir,
            slice_env=slice_env,
            model_dir=model_dir,
            seq_len=seq_len,
            max_reqs=max_reqs,
            mem_fraction_static=mem_fraction_static,
            fp8_runtime=fp8_runtime,
            routing_replay=routing_replay,
            extra_sglang_args=extra_sglang_args,
        )
        return

    my_ip = _host_ip()
    store.set(f"trainer_host_{host_idx}_ip", my_ip)
    trainer_ips = [store.get(f"trainer_host_{i}_ip").decode() for i in range(num_trainer_hosts)]

    if len(set(trainer_ips)) != 4 or trainer_ips[0] != _resolve_coord_ip(coord_host):
        raise ValueError(f"invalid trainer rank order {trainer_ips}")
    if host_idx > 0:
        store.get("ray_ready")
        ray_proc = subprocess.Popen(
            [
                *_RAY,
                "start",
                f"--address={trainer_ips[0]}:6379",
                "--num-gpus=8",
                f"--node-ip-address={my_ip}",
                "--block",
            ],
            env={**os.environ, "MILES_RAY_NODE_RANK": str(host_idx)},
            start_new_session=True,
        )
        try:
            finish_peer(store, f"trainer-{host_idx}", [ray_proc], ray_node=True)
        finally:
            cleanup([ray_proc])
        return

    # Trainer Host 0: start Ray head, wait for workers & rollout engines, submit Miles training job.
    head_proc = None
    try:
        head_proc = subprocess.Popen(
            [
                *_RAY,
                "start",
                "--block",
                "--head",
                "--port=6379",
                "--dashboard-port=8265",
                "--num-gpus=8",
                f"--node-ip-address={my_ip}",
            ],
            env={**os.environ, "MILES_RAY_NODE_RANK": "0"},
            start_new_session=True,
        )
        deadline = time.monotonic() + 180
        while True:
            if head_proc.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError("Ray head failed to start")
            try:
                with socket.create_connection((my_ip, 6379), timeout=1):
                    break
            except OSError:
                time.sleep(1)
        store.set("ray_ready", "1")
        engine_urls: list[str] = []
        for r in range(num_rollout_hosts):
            engine_urls.extend(json.loads(store.get(f"rollout_host_{r}_urls").decode()))
        _wait_ray_nodes(f"{my_ip}:6379", num_nodes=num_trainer_hosts, timeout_s=store_timeout_s)

        if len(set(engine_urls)) != 2 or len(engine_urls) != 2:
            raise ValueError(f"expected one address per engine, got {engine_urls}")
        print(f"trainers={trainer_ips} rollout={engine_urls}", flush=True)
        sb_addrs = ",".join(f"{ip}:{30100 + c}" for ip in trainer_ips for c in range(8))
        trainer_libtpu = _TRAINER_LIBTPU_ARGS
        # ours: MILES_DK_TRAINER_LIBTPU_EXTRA replaces the preset's extra trainer libtpu flags (empty = none).
        # --xla_tpu_scoped_vmem_limit_kib=65472 gives a non-finite loss at 35B EP32 and at seq 10240 (35b-w5 vs w6).
        libtpu_extra = os.environ.get("MILES_DK_TRAINER_LIBTPU_EXTRA", spec.trainer_libtpu_extra)
        if libtpu_extra:
            trainer_libtpu = f"{trainer_libtpu} {libtpu_extra}"

        runtime_env = {
            "MILES_ACCELERATOR": "tpu",
            "TPU_SKIP_MDS_QUERY": "true",
            "PYTHONPATH": os.environ["PYTHONPATH"],
            **{key: value for key, value in os.environ.items() if key.startswith("TPU_DELTA_")},
            "TORCH_TPU_TOPOLOGY": trainer_topo,
            "TORCH_TPU_SLICEBUILDER_ADDRESSES": sb_addrs,
            "LIBTPU_INIT_ARGS": trainer_libtpu,
            "TORCH_TPU_TIER2_COMPILATION_CACHE": "miles_trainer",
            "TORCHINDUCTOR_FX_GRAPH_CACHE": "0",
            "TORCHINDUCTOR_AUTOGRAD_CACHE": "0",
            "WANDB_X_DISABLE_STATS": "true",
            "PYTHONUNBUFFERED": "1",
            "SGLANG_ADMIN_API_KEY": admin_api_key,
        }
        if compile_cache_dir:
            t_cache = pathlib.Path(compile_cache_dir) / f"{spec.key}_trn_h{num_trainer_hosts}_seq{seq_len}"
            t_cache.mkdir(parents=True, exist_ok=True)
            runtime_env["TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT"] = str(t_cache)

        # ours: MILES_DK_ASYNC_LOOP=1 runs train_async.py WITHOUT --fully-async: rollout N+1 is generated while step N
        # trains (one weight version behind), and the weight sync waits for it; pair with --use-rollout-logprobs
        async_loop = fully_async or os.environ.get("MILES_DK_ASYNC_LOOP", "0").strip() == "1"
        train_script = "train_async.py" if async_loop else "train.py"
        cmd = [
            *_RAY,
            "job",
            "submit",
            "--address=http://127.0.0.1:8265",
            f"--runtime-env-json={json.dumps({'env_vars': runtime_env})}",
            "--",
            sys.executable,
            str(pathlib.Path(os.environ["MILES_ROOT"]) / train_script),
            "--hf-checkpoint",
            str(model_dir),
            "--prompt-data",
            str(train_data),
            "--input-key",
            "prompt",
            "--label-key",
            "label",
            "--apply-chat-template",
            "--apply-chat-template-kwargs",
            json.dumps({"enable_thinking": enable_thinking}),
            "--rollout-shuffle",
            *(_GDN_REWARD_ARGS if spec.is_gdn else ("--rm-type", "math")),
            "--rollout-max-prompt-len",
            max_prompt_len,
            "--rollout-seed",
            str(seed),
            "--seed",
            str(seed),
            "--num-rollout",
            str(num_rollout),
            "--rollout-batch-size",
            str(rollout_bs),
            "--n-samples-per-prompt",
            str(n_samples),
            "--rollout-max-response-len",
            str(max_resp),
            "--global-batch-size",
            str(global_bs),
            "--advantage-estimator",
            "grpo",
            "--eps-clip",
            "0.2",
            "--eps-clip-high",
            "0.28",
            "--optimizer",
            "adam",
            "--lr",
            lr,
            "--lr-decay-style",
            "constant",
            "--weight-decay",
            weight_decay,
            "--adam-beta1",
            "0.9",
            "--adam-beta2",
            adam_beta2,
            "--rollout-external-engine-addrs",
            *engine_urls,
            "--rollout-external-engine-discovery-timeout",
            os.environ.get("MILES_EXTERNAL_ENGINE_DISCOVERY_TIMEOUT_S", "1800"),
            "--rollout-num-gpus",
            str(num_rollout_hosts * 8),
            "--rollout-num-gpus-per-engine",
            str(tp_size),
            "--update-weight-transfer-mode",
            "tpu-delta",
            "--sglang-ep-size",
            str(ep_size),
            "--expert-model-parallel-size",
            "32",
            "--max-weight-staleness",
            "4",
            "--async-submit-within-staleness",
            "--update-weights-interval",
            "1",
            "--use-rollout-logprobs",
            "--pause-generation-mode",
            "in_place",
            "--update-weights-timeout",
            sync_timeout_s,
            "--update-weight-engine-request-timeout",
            sync_timeout_s,
            "--tpu-sync-registration-timeout",
            sync_timeout_s,
            "--train-backend",
            "torchtitan",
            "--titan-model-name",
            spec.titan_model_name,
            "--titan-model-flavor",
            spec.titan_model_flavor,
            "--seq-length",
            str(seq_len),
            "--micro-batch-size",
            "1",
            "--gradient-checkpointing",
            "--distributed-backend",
            "tpu_dist",
            "--use-dynamic-batch-size",
            "--max-tokens-per-gpu",
            str(seq_len),
            "--actor-num-nodes",
            str(num_trainer_hosts),
            "--actor-num-gpus-per-node",
            "8",
            "--num-gpus-per-node",
            "8",
        ]
        if routing_replay:
            cmd.append("--use-rollout-routing-replay")
        if fully_async:
            cmd.append("--fully-async")
        if extra_train_args:
            cmd.extend(shlex.split(extra_train_args))

        print(shlex.join(cmd[cmd.index("--") + 1 :]), flush=True)
        with open(log_dir / "train.log", "w") as lf:
            proc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, check=False)
            if proc.returncode != 0:
                raise SystemExit(proc.returncode)
    finally:
        training_failed = sys.exc_info()[0] is not None
        try:
            finish_head(store, head_proc, num_trainer_hosts, num_rollout_hosts)
        except Exception:
            if not training_failed:
                raise
            logger.exception("Shutdown also failed after the training error")


if __name__ == "__main__":
    main()
