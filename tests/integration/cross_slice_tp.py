"""Two single-host slices, one sharded trainer and one tensor-parallel SGLang receiver."""

import argparse
from contextlib import ExitStack, closing
from datetime import timedelta

import numpy as np
import torch
import torch.distributed as dist
from cross_slice import TIMEOUT, acknowledge, connect, exchange, read_request

from tpu_weight_sync.delta import Coordinator, Sender, ShardBlock
from tpu_weight_sync.delta.manifest import gather_manifest


def broadcast(value, group):
    slot = [value]
    dist.broadcast_object_list(slot, src=0, group=group)
    return slot[0]


def run(args, group, stack):
    rank, size = dist.get_rank(), dist.get_world_size()
    assert size > 1 and args.width % size == 0 and args.width >= 1024
    channel = None
    if rank == 0:
        conn = stack.enter_context(connect(args, args.port))
        conn.settimeout(TIMEOUT)
        channel = stack.enter_context(conn.makefile("rwb"))
    trainer = args.role == "trainer"
    if trainer:
        sender = stack.enter_context(closing(Sender(rank=rank, world_size=size, timeout_s=TIMEOUT)))
        if rank == 0:
            coordinator = stack.enter_context(
                closing(
                    Coordinator(
                        bind_ip=args.bind,
                        world_size=size,
                        engine_tp_sizes={"cell": size},
                        dispatch=lambda name, req: exchange(channel, name, req["cell"]),
                        registration_timeout_s=TIMEOUT,
                        timeout_s=TIMEOUT,
                    )
                )
            )
    else:
        from sglang_tpu.rl.weight_sync.tpu_delta_receiver import TpuDeltaReceiver

        model = torch.nn.Linear(args.width, args.width, bias=False, dtype=torch.bfloat16).to("tpu")

        def request(handler):
            return broadcast(read_request(channel, handler) if channel else None, group)

        def ready():
            dist.barrier(group=group)
            if channel:
                acknowledge(channel)

    words = np.random.default_rng(7).integers(0, 65536, (args.width, args.width), dtype="<u2")
    for step, mode in enumerate(("full", "delta", "unchanged", "delta")):
        if mode == "delta":
            words[0 if step == 1 else -1, 0] ^= 0x8001
        if trainer:
            shard = np.split(words, size)[rank]
            host = torch.from_numpy(shard.view("i2")).view(torch.bfloat16).to("tpu").cpu()
            np.testing.assert_array_equal(host.view(torch.uint8).numpy(), shard.view("u1"))
            local = [("weight", host, ShardBlock(0, size, rank))]
            shapes, dtypes, placement = gather_manifest(local, group=group, include_placement=True)
            plan = broadcast(
                coordinator.prepare(weight_shapes=shapes, weight_dtypes=dtypes, placement=placement)
                if channel else None,
                group,
            )
            assert plan["is_full"] == (step == 0)
            result = sender.send(local, plan)
            dirty = step == 0 or (step == 1 and rank == 0) or (step == 3 and rank == size - 1)
            assert result[3] == int(dirty)
            dist.barrier(group=group)
            if channel:
                coordinator.install(plan)
                coordinator.commit(plan)
            dist.barrier(group=group)
            sender.commit(plan, result)
            print(f"PASS trainer rank={rank} step={step} mode={mode} wire={result[2]}", flush=True)
        else:
            if step == 0:
                init = request("init_receiver")
                assert init["controller_address"].rsplit(":", 1)[0] == args.peer
                receiver = TpuDeltaReceiver(
                    model=model,
                    bind_ip=args.bind,
                    tp_size=size,
                    tp_rank=rank,
                    ep_size=1,
                    ep_rank=0,
                    tp_device_group=dist.group.WORLD,
                    tp_cpu_group=group,
                    **init,
                )
                stack.callback(receiver.shutdown)
                assert receiver._specs["weight"].gather_on_tp
                ready()
            receiver.begin_receive(**request("begin_receive"))
            ready()
            batch = receiver.install(**request("install"))
            assert [name for name, _ in batch] == ([] if mode == "unchanged" else ["weight"])
            for _, value in batch:
                model.weight.detach().copy_(value)
            actual = model.weight.detach().cpu().view(torch.uint8).numpy()
            np.testing.assert_array_equal(actual, words.view("u1"))
            print(f"PASS receiver rank={rank} step={step} mode={mode} bytes={words.nbytes}", flush=True)
            ready()


def main():
    import torch_tpu  # noqa: F401

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("trainer", "receiver"))
    parser.add_argument("--bind", required=True)
    parser.add_argument("--peer", required=True)
    parser.add_argument("--port", type=int, default=29300)
    parser.add_argument("--width", type=int, default=4096)
    args = parser.parse_args()
    if args.bind == args.peer:
        parser.error("TPU test requires separate host IPs")
    dist.init_process_group("tpu_dist")
    try:
        group = dist.new_group(backend="gloo", timeout=timedelta(seconds=TIMEOUT))
        with ExitStack() as stack:
            run(args, group, stack)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
