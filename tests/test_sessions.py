"""Exercise the session API without a TPU or either framework."""

from contextlib import ExitStack, closing

import pytest

torch = pytest.importorskip("torch")

from tpu_weight_sync.delta import Coordinator, Receiver, ReceiveSpec, Sender, ShardBlock  # noqa: E402
from tpu_weight_sync.delta.manifest import _validate  # noqa: E402


def test_manifest_coverage():
    def shard(index, present=True):
        return [("w", (3, 5), "bfloat16", (1, 2), index, present)]

    assert _validate([shard(0), shard(1), shard(0, False)]) == ({"w": [3, 10]}, {"w": "bfloat16"})
    for peer in (shard(0), shard(1, False), shard(2), []):
        with pytest.raises(ValueError):
            _validate([shard(0), peer])
    with pytest.raises(ValueError, match="missing replica"):
        _validate([[("w", (3,), "bfloat16", None, 0, False)]])


def test_two_sender_relay_and_direct_deltas():
    bind = "127.0.0.1"
    source = torch.zeros((128, 64), dtype=torch.bfloat16)
    spec = ReceiveSpec("w", list(source.shape), list(source.shape), source.dtype)
    receivers, installed = {}, {}

    def dispatch(handler, requests):
        for cell, request in requests.items():
            payload = dict(request)
            if handler == "tpu_delta.init_receiver":
                payload.pop("weight_shapes")
                payload.pop("weight_dtypes")
                rx = Receiver(device=source.device, specs={"w": spec}, bind_ip=bind, **payload)
                stack.callback(rx.shutdown)
                receivers[cell] = rx
            elif handler == "tpu_delta.begin_receive":
                lane = payload.pop("relay_next_by_tp", [None])[0]
                receivers[cell].begin_receive(relay_next_addr=lane, **payload)
            else:
                assert handler == "tpu_delta.install"
                batch = receivers[cell].install(**payload)
                installed[cell] = [tensor.clone() for _, tensor in batch]
        return list(requests)

    with ExitStack() as stack:
        coord = stack.enter_context(
            closing(
                Coordinator(
                    bind_ip=bind,
                    world_size=2,
                    engine_tp_sizes={"a": 1, "b": 1},
                    dispatch=dispatch,
                    timeout_s=5,
                    registration_timeout_s=5,
                )
            )
        )
        senders = [stack.enter_context(closing(Sender(rank=i, world_size=2, timeout_s=5))) for i in range(2)]
        manifest = {"weight_shapes": {"w": list(source.shape)}, "weight_dtypes": {"w": "bfloat16"}}
        for step in range(3):
            if step == 1:
                source[-1, 0] = 3.5
            plan = coord.prepare(**manifest)
            assert plan["relay_root_cell_ids"] == (["a", "b"] if step == 0 else None)
            with pytest.raises(RuntimeError, match="pending transfer"):
                coord.prepare(**manifest)
            with pytest.raises(RuntimeError, match="installed plan"):
                coord.commit(plan)
            results = []
            for i, part in enumerate(source.chunk(2)):
                local = [("w", part, ShardBlock(0, 2, i))]
                results.append(senders[i].send(local, plan))
                with pytest.raises(RuntimeError, match="pending transfer"):
                    senders[i].send(local, plan)
            assert sum(result[3] for result in results) == 2 - step
            assert coord.install(plan) == ["a", "b"]
            for cell in ("a", "b"):
                if step == 2:
                    assert installed[cell] == []
                else:
                    (actual,) = installed[cell]
                    assert torch.equal(actual.view(torch.uint8), source.view(torch.uint8))
            for sender, result in zip(senders, results, strict=True):
                sender.commit(plan, result)
            coord.commit(plan)
        with pytest.raises(ValueError, match="manifest changed"):
            coord.prepare(weight_shapes={"w": [64, 128]}, weight_dtypes={"w": "bfloat16"})
