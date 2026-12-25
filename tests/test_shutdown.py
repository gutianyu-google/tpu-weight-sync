"""Regression checks for the 122B benchmark's distributed launcher."""

import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

import pytest

from benchmarks.qwen35_122b import drain


class Store:
    def __init__(self):
        self.keys = {}

    def set(self, key, value):
        self.keys[key] = value.encode()

    def get(self, key):
        return self.keys[key]

    def check(self, keys):
        return all(key in self.keys for key in keys)


@pytest.fixture(autouse=True)
def fast_poll(monkeypatch):
    monkeypatch.setattr(drain, "POLL_SECONDS", 0.005)


def child(pid, status=0):
    return Mock(pid=pid, poll=Mock(return_value=None), wait=Mock(return_value=status))


def test_follower_waits_for_broadcast_and_head_waits_for_drain():
    store = Store()
    head, worker, leader, follower = child(1, 1), child(2, 1), child(3), child(4)
    broadcast = threading.Event()
    store.set("training_done", "1")

    def request_shutdown():
        assert store.check(["ready/rollout-0", "ready/rollout-1", "ready/trainer-1"])
        broadcast.set()

    def receive_shutdown(timeout):
        assert broadcast.wait(min(timeout, 5))
        return 0

    def stop_head():
        assert store.check(["stopped/rollout-0", "stopped/rollout-1", "stopped/trainer-1"])

    leader.terminate.side_effect = request_shutdown
    follower.wait.side_effect = receive_shutdown
    head.terminate.side_effect = stop_head
    head.poll.side_effect = [None, 1]
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = [
            pool.submit(drain.finish_peer, store, "trainer-1", [worker], ray_node=True),
            pool.submit(drain.finish_peer, store, "rollout-0", [leader]),
            pool.submit(drain.finish_peer, store, "rollout-1", [follower], follower=True),
        ]
        drain.finish_head(store, head, trainers=2, rollouts=2)
        for job in jobs:
            job.result()
    follower.terminate.assert_not_called()
    leader.terminate.assert_called_once()
    worker.terminate.assert_called_once()
    head.terminate.assert_called_once()


def test_early_ray_exit_is_not_a_requested_stop():
    proc = child(20)
    proc.poll.return_value = 1
    with pytest.raises(RuntimeError, match="before shutdown"):
        drain.finish_peer(Store(), "trainer-1", [proc], ray_node=True)
    proc.terminate.assert_not_called()


def test_rejected_stop_reaches_the_head():
    store = Store()
    store.set("training_done", "1")
    store.set("release", "1")
    with pytest.raises(RuntimeError, match="rc=-9"):
        drain.finish_peer(store, "rollout-0", [child(30, -9)])
    with pytest.raises(RuntimeError, match="rollout-0"):
        drain.finish_head(store, None, trainers=1, rollouts=1)


def test_absent_peer_releases_remaining_hosts(monkeypatch):
    monkeypatch.setattr(drain, "READY_SECONDS", 0)
    store = Store()
    with pytest.raises(TimeoutError, match="ready/trainer-1"):
        drain.finish_head(store, None, trainers=2, rollouts=0)
    assert store.get("release") == b"1"


def test_normal_stop_signals_only_the_parent(tmp_path):
    # A scheduler in the same process group must survive until the server tells it to exit.
    script = """
import os, signal, sys
r, w = os.pipe()
pid = os.fork()
if not pid:
    os.close(w)
    os._exit(0 if os.read(r, 1) == b'Q' else 2)
os.close(r)
def stop(*_):
    os.write(w, b'Q')
    sys.exit(os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]))
signal.signal(signal.SIGTERM, stop)
print('ready', flush=True)
signal.pause()
"""
    with subprocess.Popen(
        [sys.executable, "-c", script], cwd=tmp_path, start_new_session=True, stdout=subprocess.PIPE
    ) as proc:
        try:
            assert proc.stdout.readline() == b"ready\n"
            drain._drain([proc], ray_node=False)
        finally:
            drain.cleanup([proc])


def test_missing_worker_does_not_cut_off_live_worker(monkeypatch):
    monkeypatch.setattr(drain, "EXIT_SECONDS", 1)
    monkeypatch.setattr(drain, "READY_SECONDS", 0)
    dist = pytest.importorskip("torch.distributed")
    store = dist.TCPStore("127.0.0.1", 0, world_size=1, is_master=True)
    store.set("ready/trainer-1", "1")
    head = child(10)
    head.poll.side_effect = [None, 0]

    def stop_worker():
        drain._await_keys(store, ["release"], 2)
        head.terminate.assert_not_called()
        store.set("stopped/trainer-1", "ok")

    with ThreadPoolExecutor(max_workers=1) as pool:
        worker = pool.submit(stop_worker)
        with pytest.raises(TimeoutError, match="ready/trainer-2"):
            drain.finish_head(store, head, trainers=3, rollouts=0)
        worker.result()
    head.terminate.assert_called_once()
