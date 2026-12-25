"""Launch one torchrun job per single-host slice. Each device has one remote peer."""

import argparse
import json
import os
import socket
import time
from contextlib import closing

import numpy as np
import torch
import torch.distributed as dist

from tpu_weight_sync.delta import Coordinator, Receiver, ReceiveSpec, Sender

TIMEOUT = 120
STEPS = ("full", "delta", "delta", "unchanged", "refresh")


def reference(rank, width):
    words = np.random.default_rng(rank).integers(0, 65536, (width, width), dtype="<u2")
    for step, mode in enumerate(STEPS):
        if mode != "unchanged":
            words.flat[step::997] ^= 0x8001
        yield words


def exchange(channel, handler, payload):
    channel.write(json.dumps([handler, payload]).encode() + b"\n")
    channel.flush()
    if channel.readline(4) != b"OK\n":
        raise RuntimeError(f"receiver failed during {handler}")
    return ["cell"]


def train(channel, bind, _peer, rank, width, device):
    coordinator = Coordinator(
        bind_ip=bind,
        world_size=1,
        engine_tp_sizes={"cell": 1},
        dispatch=lambda handler, requests: exchange(channel, handler, requests["cell"]),
        timeout_s=TIMEOUT,
        registration_timeout_s=TIMEOUT,
    )
    with closing(coordinator), closing(Sender(rank=0, world_size=1, timeout_s=TIMEOUT)) as sender:
        for mode, words in zip(STEPS, reference(rank, width), strict=True):
            if mode == "refresh":
                coordinator.reset()
                sender.reset()
            source = torch.from_numpy(words.view("i2")).view(torch.bfloat16).to(device)
            host = source.cpu()
            np.testing.assert_array_equal(host.view(torch.uint8).numpy(), words.view("u1"))
            plan = coordinator.prepare(
                weight_shapes={"w": list(words.shape)}, weight_dtypes={"w": "bfloat16"}
            )
            assert plan["is_full"] == (mode in ("full", "refresh"))
            result = sender.send([("w", host, None)], plan)
            _, raw, wire, dirty = result
            assert dirty == int(mode != "unchanged")
            if mode == "delta":
                assert 0 < wire < raw
            coordinator.install(plan)
            sender.commit(plan, result)
            coordinator.commit(plan)
            print(f"PASS trainer rank={rank} mode={mode} raw={raw} wire={wire} dirty={dirty}", flush=True)


def infer(channel, bind, peer, rank, width, device):
    target = torch.zeros((width, width), dtype=torch.bfloat16, device=device)
    spec = ReceiveSpec("w", list(target.shape), list(target.shape), target.dtype)
    receiver = None
    try:
        for mode, words in zip(STEPS, reference(rank, width), strict=True):
            if mode in ("full", "refresh"):
                if receiver is not None:
                    receiver.shutdown()
                init = read_request(channel, "init_receiver")
                assert init["controller_address"].rsplit(":", 1)[0] == peer
                assert init.pop("weight_shapes") == {"w": list(target.shape)}
                assert init.pop("weight_dtypes") == {"w": "bfloat16"}
                receiver = Receiver(device=device, specs={"w": spec}, bind_ip=bind, **init)
                acknowledge(channel)
            begin = read_request(channel, "begin_receive")
            receiver.begin_receive(**begin)
            acknowledge(channel)
            batch = receiver.install(**read_request(channel, "install"))
            assert [name for name, _ in batch] == ([] if mode == "unchanged" else ["w"])
            for _, value in batch:
                target.copy_(value)
            np.testing.assert_array_equal(target.cpu().view(torch.uint8).numpy(), words.view("u1"))
            print(f"PASS receiver rank={rank} mode={mode} bytes={words.nbytes}", flush=True)
            acknowledge(channel)
    finally:
        if receiver is not None:
            receiver.shutdown()


def read_request(channel, expected):
    handler, payload = json.loads(channel.readline(65536))
    if handler != f"tpu_delta.{expected}":
        raise RuntimeError(f"unexpected request {handler}")
    return payload


def acknowledge(channel):
    channel.write(b"OK\n")
    channel.flush()


def connect(args, port):
    if args.role == "receiver":
        with socket.create_server((args.bind, port)) as listener:
            listener.settimeout(TIMEOUT)
            conn, address = listener.accept()
            if address[0] != args.peer:
                conn.close()
                raise RuntimeError("unexpected trainer address")
            return conn
    deadline = time.monotonic() + TIMEOUT
    while True:
        try:
            return socket.create_connection((args.peer, port), TIMEOUT, source_address=(args.bind, 0))
        except ConnectionRefusedError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("trainer", "receiver"))
    parser.add_argument("--bind", required=True)
    parser.add_argument("--peer", required=True)
    parser.add_argument("--port", type=int, default=29100)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    rank = int(os.environ.get("LOCAL_RANK", "0"))
    if not args.cpu:
        import torch_tpu  # noqa: F401

        if args.bind == args.peer:
            parser.error("TPU test requires separate host IPs")
        dist.init_process_group("tpu_dist")
    try:
        role = train if args.role == "trainer" else infer
        with connect(args, args.port + rank) as conn, conn.makefile("rwb") as channel:
            conn.settimeout(TIMEOUT)
            role(channel, args.bind, args.peer, rank, args.width, torch.device("cpu" if args.cpu else "tpu"))
    finally:
        if not args.cpu:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
