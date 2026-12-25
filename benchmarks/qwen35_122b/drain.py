"""Shutdown protocol for dedicated Ray and SGLang jobs started in new sessions."""

import logging
import os
import signal
import subprocess
import time

logger = logging.getLogger(__name__)

# The tokenizer samples its drain flag every five seconds. Allow the scheduler
# release and Ray's worker drain to finish before taking down the control plane.
READY_SECONDS = 60
EXIT_SECONDS = 180
POLL_SECONDS = 0.25


def _alive(proc):
    rc = proc.poll()
    if rc is not None:
        raise RuntimeError(f"Child {proc.pid} exited before shutdown (rc={rc})")


def _await_keys(store, keys, timeout):
    pending = set(keys)
    deadline = time.monotonic() + timeout
    while pending:
        pending = {key for key in pending if not store.check([key])}
        if not pending:
            return
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Shutdown missing {sorted(pending)}")
        time.sleep(POLL_SECONDS)


def cleanup(procs):
    """Backstop for failed launches or drains only. Each child owns its session."""
    for proc in procs:
        if proc.poll() is None:
            proc.terminate()
    deadline = time.monotonic() + 10
    for proc in procs:
        try:
            proc.wait(timeout=max(0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            logger.error("Graceful shutdown timed out for group %d", proc.pid)
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                continue
            proc.wait(timeout=10)


def _drain(procs, *, ray_node, follower=False):
    for proc in procs:
        if not follower:
            _alive(proc)
            # Only the parent owns shutdown. SGLang broadcasts ShutdownReq to
            # all schedulers. Ray needs its raylet and GCS alive while draining.
            proc.terminate()
    deadline = time.monotonic() + EXIT_SECONDS
    for proc in procs:
        rc = proc.wait(timeout=max(0, deadline - time.monotonic()))
        # Ray 2.58.2's Node.sigterm_handler explicitly calls sys.exit(1).
        if rc != 0 and not (ray_node and rc == 1):
            raise RuntimeError(f"Child {proc.pid} failed during shutdown (rc={rc})")


def finish_peer(store, name, procs, *, ray_node=False, follower=False):
    """Watch for early failures until all hosts can enter the same shutdown."""
    errors = 0
    while True:
        for proc in procs:
            _alive(proc)
        try:
            if store.check(["training_done"]):
                break
            errors = 0
        except Exception:
            errors += 1
            if errors >= 5:
                raise
        time.sleep(1)
    store.set(f"ready/{name}", "1")
    _await_keys(store, ["release"], READY_SECONDS + 10)
    try:
        _drain(procs, ray_node=ray_node, follower=follower)
    except Exception:
        store.set(f"stopped/{name}", "failed")
        raise
    store.set(f"stopped/{name}", "ok")
    print(f"Shutdown complete: {name}", flush=True)


def finish_head(store, head, trainers, rollouts):
    """Keep TCPStore and the Ray head alive through the last peer exit."""
    names = [f"trainer-{i}" for i in range(1, trainers)]
    names.extend(f"rollout-{i}" for i in range(rollouts))
    try:
        store.set("training_done", "1")
        try:
            _await_keys(store, [f"ready/{name}" for name in names], READY_SECONDS)
        except TimeoutError:
            # An absent peer must not take the head down while live workers drain.
            present = [name for name in names if store.check([f"ready/{name}"])]
            store.set("release", "1")
            _await_keys(store, [f"stopped/{name}" for name in present], EXIT_SECONDS + 15)
            raise
        else:
            store.set("release", "1")
        _await_keys(store, [f"stopped/{name}" for name in names], EXIT_SECONDS + 15)
        failed = [name for name in names if store.get(f"stopped/{name}") != b"ok"]
        if failed:
            raise RuntimeError(f"Shutdown failed for {failed}")
    finally:
        if head is not None:
            try:
                _drain([head], ray_node=True)
            finally:
                cleanup([head])
    print("Shutdown complete: trainer-0", flush=True)
