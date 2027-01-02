# SPDX-License-Identifier: Apache-2.0
"""CPU checks for joining a shared slice from an engine on any host of the slice."""

from __future__ import annotations

import os
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch.distributed as dist

from tpu_weight_sync.ici import shared_slice

_JOB_ENV = ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE")


def _set_job_env(monkeypatch: pytest.MonkeyPatch, env: dict[str, str], devices_per_host: str | None) -> None:
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    if devices_per_host is None:
        monkeypatch.delenv(shared_slice.DEVICES_PER_HOST_ENV_VAR, raising=False)
    else:
        monkeypatch.setenv(shared_slice.DEVICES_PER_HOST_ENV_VAR, devices_per_host)


def _env(*keys: str) -> tuple[str, ...]:
    return tuple(os.environ[key] for key in keys)


@pytest.mark.parametrize(
    ("offset", "size", "job_rank", "job_size", "devices_per_host", "want"),
    [
        # want = (slice rank, LOCAL_RANK, LOCAL_WORLD_SIZE)
        (0, 8, 6, 8, None, ("6", "6", "8")),  # one host: the slice rank is the device index
        (8, 16, 3, 8, "8", ("11", "3", "8")),  # a TP8 engine on host 1
        (24, 32, 5, 8, "8", ("29", "5", "8")),  # engine 1 of two, on host 3
        (120, 128, 7, 8, "8", ("127", "7", "8")),  # the last rank of 16 hosts
        (8, 16, 5, 8, "4", ("13", "1", "4")),  # 4 devices per host: host 3
        (52, 64, 3, 4, "8", ("55", "7", "8")),  # engine 5 of eight TP4s
        (17, 32, 0, 1, "8", ("17", "1", "8")),  # a TP1 engine on host 2
    ],
)
def test_enter_slice_env_keeps_the_device_index_within_the_host(
    monkeypatch: pytest.MonkeyPatch,
    offset: int,
    size: int,
    job_rank: int,
    job_size: int,
    devices_per_host: str | None,
    want: tuple[str, str, str],
) -> None:
    """Slice ranks come in blocks of one host's devices: torch_tpu pins the device to LOCAL_RANK."""
    _set_job_env(
        monkeypatch,
        {
            "RANK": str(job_rank),
            "WORLD_SIZE": str(job_size),
            "LOCAL_RANK": str(job_rank),
            "LOCAL_WORLD_SIZE": str(job_size),
        },
        devices_per_host,
    )
    job = shared_slice.enter_slice_env(shared_slice.SharedSlice(offset, size, "h", 1))
    assert job == shared_slice.JobRank(job_rank, job_size)
    slice_rank, local_rank, local_world_size = want
    assert _env(*_JOB_ENV) == (slice_rank, local_rank, str(size), local_world_size)


@pytest.mark.parametrize(("offset", "size", "job_size"), [(28, 32, 8), (-1, 8, 4), (0, 0, 1)])
def test_enter_slice_env_refuses_an_engine_past_the_slice(
    monkeypatch: pytest.MonkeyPatch, offset: int, size: int, job_size: int
) -> None:
    """Refused before the env changes, so the worker fails at startup instead of waiting for a peer."""
    env = {"RANK": "0", "WORLD_SIZE": str(job_size), "LOCAL_RANK": "0", "LOCAL_WORLD_SIZE": str(job_size)}
    _set_job_env(monkeypatch, env, None)
    with pytest.raises(ValueError, match=shared_slice.ENGINE_ENV_VAR):
        shared_slice.enter_slice_env(shared_slice.SharedSlice(offset, size, "h", 1))
    assert _env(*_JOB_ENV) == tuple(env[key] for key in _JOB_ENV)


def _fake_torch_tpu(global_device_id) -> dict[str, ModuleType]:
    distributed = ModuleType("torch_tpu._internal.distributed")
    distributed.tpu_distributed = SimpleNamespace(
        global_device_id=global_device_id,
        create_process_group=lambda *args, **kwargs: object(),
    )
    return {
        "torch_tpu": ModuleType("torch_tpu"),
        "torch_tpu._internal": ModuleType("torch_tpu._internal"),
        "torch_tpu._internal.distributed": distributed,
    }


def _join_engine(
    monkeypatch: pytest.MonkeyPatch, shared: shared_slice.SharedSlice, env: dict[str, str], store: dist.Store
) -> tuple[dict[str, str], dict[str, str]]:
    """Join with a real in-memory store; return the env the runtime started with and the env after."""
    at_startup: dict[str, str] = {}

    def global_device_id() -> int:
        at_startup.update(dict(zip(_JOB_ENV, _env(*_JOB_ENV), strict=True)))
        return 77

    _set_job_env(monkeypatch, env, None)
    for name, module in _fake_torch_tpu(global_device_id).items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(dist, "TCPStore", lambda *args, **kwargs: store)
    monkeypatch.setattr(shared_slice, "_membership", None)
    shared_slice.join_engine(shared, shared_slice.enter_slice_env(shared))
    assert shared_slice.joined()
    after = dict(
        zip((*_JOB_ENV, "TORCH_TPU_JOB_DEVICE_IDS"), _env(*_JOB_ENV, "TORCH_TPU_JOB_DEVICE_IDS"), strict=True)
    )
    return at_startup, after


def _store_with_devices(slice_size: int, first_device: int) -> dist.Store:
    store = dist.HashStore()
    for rank in range(slice_size):
        store.set(f"device:{rank}", str(first_device + rank))
    return store


def test_an_engine_on_a_further_host_joins_and_hears_from_its_posted_sender(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Engine 1 of two TP8 engines (offset 24 of 32), TP rank 5 on host 3: the runtime starts on device
    5 of its host, the job's env comes back after the join, and the receiver takes the sender the
    trainer posted for slice rank 29."""
    store = _store_with_devices(32, 1000)
    store.set(shared_slice.source_rank_key(29), "13")
    env = {"RANK": "5", "WORLD_SIZE": "8", "LOCAL_RANK": "5", "LOCAL_WORLD_SIZE": "8"}
    at_startup, after = _join_engine(monkeypatch, shared_slice.SharedSlice(24, 32, "h", 1), env, store)
    assert at_startup == {"RANK": "29", "LOCAL_RANK": "5", "WORLD_SIZE": "32", "LOCAL_WORLD_SIZE": "8"}
    assert store.get("device:29") == b"77"
    assert after == {
        **env,
        # the job's devices in job order, this worker's own among them
        "TORCH_TPU_JOB_DEVICE_IDS": ",".join("77" if rank == 5 else str(1024 + rank) for rank in range(8)),
    }
    receiver = shared_slice.receiver(5)
    assert (receiver._src_slice_rank, receiver._slice_rank) == (13, 29)


def test_an_engine_over_two_hosts_gets_its_rank_within_the_host_back(monkeypatch: pytest.MonkeyPatch) -> None:
    """A TP16 engine at offset 32 of 64, TP rank 10: device 2 of the engine's second host. After the join
    LOCAL_RANK is the job's rank within its host and LOCAL_WORLD_SIZE one host's devices, as the
    launcher set them."""
    store = _store_with_devices(64, 0)
    env = {"RANK": "10", "WORLD_SIZE": "16", "LOCAL_RANK": "2", "LOCAL_WORLD_SIZE": "8"}
    at_startup, after = _join_engine(monkeypatch, shared_slice.SharedSlice(32, 64, "h", 1), env, store)
    assert at_startup == {"RANK": "42", "LOCAL_RANK": "2", "WORLD_SIZE": "64", "LOCAL_WORLD_SIZE": "8"}
    assert after == {
        **env,
        "TORCH_TPU_JOB_DEVICE_IDS": ",".join("77" if rank == 42 else str(rank) for rank in range(32, 48)),
    }
    assert shared_slice.receiver(10)._src_slice_rank == 10  # nothing posted: falls back to the TP rank


def test_a_one_host_engine_joins_as_before(monkeypatch: pytest.MonkeyPatch) -> None:
    """A TP4 engine after a 4-rank trainer on one host: slice rank and device index coincide."""
    store = _store_with_devices(8, 500)
    env = {"RANK": "2", "WORLD_SIZE": "4", "LOCAL_RANK": "2", "LOCAL_WORLD_SIZE": "4"}
    at_startup, after = _join_engine(monkeypatch, shared_slice.SharedSlice(4, 8, "h", 1), env, store)
    assert at_startup == {"RANK": "6", "LOCAL_RANK": "6", "WORLD_SIZE": "8", "LOCAL_WORLD_SIZE": "8"}
    assert after == {**env, "TORCH_TPU_JOB_DEVICE_IDS": "504,505,77,507"}


@pytest.mark.parametrize(
    ("offset", "size", "job_size", "devices_per_host"),
    [
        (4, 16, 8, "8"),  # a TP8 engine over devices 4-7 of host 0 and 0-3 of host 1
        (2, 8, 4, "4"),  # a TP4 engine over two 4-device hosts, off the host boundary
        (0, 16, 12, "8"),  # an engine of 12 ranks: host 1 holds 4 of them under LOCAL_WORLD_SIZE 8
    ],
)
def test_enter_slice_env_refuses_an_engine_straddling_a_host_boundary(
    monkeypatch: pytest.MonkeyPatch, offset: int, size: int, job_size: int, devices_per_host: str
) -> None:
    """After join_engine restores ``job rank % devices per host``, the further host would have no
    ``LOCAL_RANK == 0`` leader; refused before the env changes."""
    env = {"RANK": "0", "WORLD_SIZE": str(job_size), "LOCAL_RANK": "0", "LOCAL_WORLD_SIZE": str(job_size)}
    _set_job_env(monkeypatch, env, devices_per_host)
    with pytest.raises(ValueError, match="straddles"):
        shared_slice.enter_slice_env(shared_slice.SharedSlice(offset, size, "h", 1))
    assert _env(*_JOB_ENV) == tuple(env[key] for key in _JOB_ENV)


@pytest.mark.parametrize(
    ("offset", "size", "job_size", "devices_per_host"), [(8, 24, 16, "8"), (12, 16, 4, "8")]
)
def test_enter_slice_env_accepts_a_host_aligned_or_one_host_engine(
    monkeypatch: pytest.MonkeyPatch, offset: int, size: int, job_size: int, devices_per_host: str
) -> None:
    """A TP16 engine filling hosts 1-2, and a TP4 engine on the second half of host 1, both pass."""
    env = {"RANK": "0", "WORLD_SIZE": str(job_size), "LOCAL_RANK": "0", "LOCAL_WORLD_SIZE": str(job_size)}
    _set_job_env(monkeypatch, env, devices_per_host)
    assert shared_slice.enter_slice_env(
        shared_slice.SharedSlice(offset, size, "h", 1)
    ) == shared_slice.JobRank(0, job_size)


@pytest.mark.parametrize("devices_per_host", ["0", "-1"])
def test_enter_slice_env_refuses_fewer_than_one_device_per_host(
    monkeypatch: pytest.MonkeyPatch, devices_per_host: str
) -> None:
    """``"0"`` is a truthy string: it must not read as 0 devices per host and divide by zero after RANK changed."""
    env = {"RANK": "0", "WORLD_SIZE": "8", "LOCAL_RANK": "0", "LOCAL_WORLD_SIZE": "8"}
    _set_job_env(monkeypatch, env, devices_per_host)
    with pytest.raises(ValueError, match=shared_slice.DEVICES_PER_HOST_ENV_VAR):
        shared_slice.enter_slice_env(shared_slice.SharedSlice(0, 8, "h", 1))
    assert _env(*_JOB_ENV) == tuple(env[key] for key in _JOB_ENV)


@pytest.mark.parametrize("job_rank", ["-1", "8", "12"])
def test_enter_slice_env_refuses_a_rank_outside_the_engine(
    monkeypatch: pytest.MonkeyPatch, job_rank: str
) -> None:
    """A RANK outside 0..WORLD_SIZE-1 would land on another job's slice rank; refused before the env changes."""
    env = {"RANK": job_rank, "WORLD_SIZE": "8", "LOCAL_RANK": job_rank, "LOCAL_WORLD_SIZE": "8"}
    _set_job_env(monkeypatch, env, "8")
    with pytest.raises(ValueError, match="RANK"):
        shared_slice.enter_slice_env(shared_slice.SharedSlice(8, 24, "h", 1))
    assert _env(*_JOB_ENV) == tuple(env[key] for key in _JOB_ENV)
