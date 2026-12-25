"""Run under torchrun on a single TPU slice, or pass --cpu for a transport-only smoke test."""

import argparse
import os
from contextlib import ExitStack, closing
from unittest.mock import patch

import torch
import torch.distributed as dist

from tpu_weight_sync.delta import Coordinator, Receiver, ReceiveSpec, Sender

HOST = "127.0.0.1"
# The odd BF16 vector cannot be transferred as a whole number of int32 words.
SHAPES = {"a": [128, 128], "b": [128, 128], "odd": [129]}
ELIGIBLE = {"a", "b"}


def install(rx, request, device, dirty, chunked):
    chunks = []
    with ExitStack() as spies:
        if device.type == "tpu":
            assert rx._raw_h2d_mode == 2 and set(rx._ws_names) == ELIGIBLE, "mode 2 unavailable"
            for index, name in enumerate(rx._ws_names):
                assert rx._mirror[name].data_ptr() == rx._ws.get_host_buffer(index, 0).data_ptr()
            h2d = spies.enter_context(patch.object(rx._ws, "h2d", wraps=rx._ws.h2d))
            bt = rx._batch_transfer
            assert bt is not None, "raw sparse H2D unavailable"
            batch = spies.enter_context(patch.object(bt, "batch_transfer_h2d", wraps=bt.batch_transfer_h2d))
        request["h2d_chunk_bytes"] = sum(torch.Size(SHAPES[k]).numel() * 2 for k in ELIGIBLE)
        final = rx.install(**request, load_chunk=chunks.append if chunked else None)
        assert len(chunks) == int(chunked and dirty == set(SHAPES))
        if device.type == "tpu":
            complete = ELIGIBLE <= dirty
            assert h2d.call_count == int(complete)
            raw = set() if complete else dirty & ELIGIBLE
            assert batch.call_count == int(bool(raw))
            if raw:
                sources, destinations = batch.call_args.args
                assert [t.data_ptr() for t in sources] == [rx._mirror[name].data_ptr() for name in raw]
                assert all(t.device.type == "tpu" for t in destinations)
            # Release recorded device tensors before the distributed TPU runtime shuts down.
            batch.reset_mock()
            h2d.reset_mock()
    delivered = [pair for chunk in [*chunks, final] for pair in chunk]
    assert sorted(name for name, _ in delivered) == sorted(dirty)
    assert all(value.device.type == device.type for _, value in delivered)
    return delivered


def run(device, rank, stack):
    # Every process exercises its own device and ephemeral localhost endpoints, independent of global rank.
    source = {
        k: torch.full(shape, i + 1, dtype=torch.bfloat16) for i, (k, shape) in enumerate(SHAPES.items())
    }
    specs = {k: ReceiveSpec(k, shape, shape, torch.bfloat16) for k, shape in SHAPES.items()}
    model = {}
    rx = None

    def dispatch(handler, requests):
        nonlocal rx
        payload = dict(requests["local"])
        if handler == "tpu_delta.init_receiver":
            shapes = payload.pop("weight_shapes")
            dtypes = payload.pop("weight_dtypes")
            assert shapes == SHAPES and set(dtypes.values()) == {"bfloat16"}
            rx = Receiver(device=device, specs=specs, bind_ip=HOST, **payload)
            stack.callback(rx.shutdown)
        elif handler == "tpu_delta.begin_receive":
            rx.begin_receive(**payload)
        else:
            assert handler == "tpu_delta.install"
            for name, value in install(rx, payload, device, dirty, chunked):
                model[name] = value.clone()
        return ["local"]

    coord = Coordinator(
        bind_ip=HOST,
        world_size=1,
        engine_tp_sizes={"local": 1},
        dispatch=dispatch,
        timeout_s=60,
        registration_timeout_s=60,
    )
    stack.callback(coord.close)
    sender = stack.enter_context(closing(Sender(rank=0, world_size=1, timeout_s=60)))
    cases = [set(SHAPES), {"a"}, set(), {"b", "odd"}, ELIGIBLE, set()]
    for version, dirty in enumerate(cases, 1):
        chunked = version <= 3
        for name in dirty:
            source[name].flatten()[-1] += 1
        plan = coord.prepare(weight_shapes=SHAPES, weight_dtypes=dict.fromkeys(SHAPES, "bfloat16"))
        local = [(name, value.to(device).cpu(), None) for name, value in source.items()]
        result = sender.send(local, plan)
        assert result[3] == len(dirty)
        coord.install(plan)
        for name, expected in source.items():
            assert torch.equal(model[name].cpu().view(torch.uint8), expected.view(torch.uint8)), name
        coord.commit(plan)
        sender.commit(plan, result)
        assert rx.committed_version == sender.committed_version == version
        print(
            f"PASS rank={rank} device={device} v={version} dirty={sorted(dirty)} chunked={chunked}",
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cpu", action="store_true", help="Use ordinary CPU mirrors without raw TPU transfers"
    )
    cpu = parser.parse_args().cpu
    with ExitStack() as stack:
        if not cpu:
            import torch_tpu  # noqa: F401

            os.environ["TPU_DELTA_RAW_H2D"] = "2"
            dist.init_process_group("tpu_dist")
            stack.callback(dist.destroy_process_group)
        run(torch.device("cpu" if cpu else "tpu"), 0 if cpu else dist.get_rank(), stack)


if __name__ == "__main__":
    main()
