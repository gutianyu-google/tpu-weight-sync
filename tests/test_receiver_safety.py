"""CPU regressions for install routing and the pre-collective handshake."""

import uuid
from contextlib import contextmanager
from unittest.mock import Mock

import pytest

torch = pytest.importorskip("torch")

from tpu_weight_sync.delta import Receiver, ReceiveSpec  # noqa: E402
from tpu_weight_sync.delta import _compat as wire  # noqa: E402


@contextmanager
def _receiver(stream, *, agree=None, registered=False):
    specs = {
        key: ReceiveSpec(key, [8] if agree else [4], [4], torch.bfloat16, gather_on_tp=bool(agree))
        for key in ("a", "b", "c")
    }
    rx = Receiver(
        device=torch.device("cpu"),
        specs=specs,
        controller_address="127.0.0.1:1",
        job_name="test",
        stream_id=stream,
        bind_ip="127.0.0.1",
        register_with_controller=registered,
        register_endpoint=Mock(),
        tp_size=2 if agree else 1,
        tp_shard_non_expert=bool(agree),
        tp_cpu_group=object() if agree else None,
        tp_device_group=object() if agree else None,
        agree_across_tp=agree,
    )
    try:
        yield rx
    finally:
        rx.shutdown()


def _stage(rx, stream, keys, version=1):
    rx.begin_receive(
        stream_id=stream,
        base_version=wire.FULL_BASE_VERSION if version == 1 else version - 1,
        target_version=version,
        is_full=version == 1,
        expected_senders=[0],
    )
    for key in keys:
        body = bytes([version]) * 8
        meta = {
            "name": key,
            "dtype": "bfloat16",
            "global_shape": rx.specs[key].global_shape,
            "slice": None,
            "encoding": wire.ENCODING_FULL_RAW,
            "adler32": wire.adler32_u32(body),
        }
        rx._apply_shard(rx._active_sync, memoryview(wire.encode_shard_payload(meta, body)))
    rx._record_sender_done(rx._active_sync, memoryview(wire.SYNC_DONE_STRUCT.pack(0, len(keys))))


@pytest.mark.parametrize("dirty", ["ab", "a", "ac", "abc"])
@pytest.mark.parametrize("chunked", [False, True])
def test_mode_two_installs_every_dirty_tensor(monkeypatch, dirty, chunked):
    stream = uuid.uuid4().hex
    with _receiver(stream) as rx:
        _stage(rx, stream, "abc")
        rx.install(stream_id=stream, target_version=1)
        _stage(rx, stream, dirty, version=2)
        monkeypatch.setattr(rx, "_raw_h2d_mode", 2)
        monkeypatch.setattr(rx, "_ws", Mock())
        monkeypatch.setattr(rx, "_ws_names", ["a", "b"])
        monkeypatch.setattr(rx, "_ws_name_set", {"a", "b"})
        monkeypatch.setattr(rx, "_ws_total_bytes", 16)
        transfer = Mock(return_value=[(key, rx._mirror[key].clone()) for key in "ab"])
        monkeypatch.setattr(rx, "_ws_h2d_all", transfer)
        seen = []
        final = rx.install(
            stream_id=stream,
            target_version=2,
            load_chunk=seen.extend if chunked else None,
            h2d_chunk_bytes=16,
        )
        seen.extend(final)
        assert sorted(key for key, _ in seen) == sorted(dirty)
        assert all(torch.all(value.view(torch.uint8) == 2) for _, value in seen)
        assert transfer.call_count == int("b" in dirty)
        assert rx.committed_version == 2


@pytest.mark.parametrize("mismatch", ["batch", "layout", "packed"])
def test_gather_disagreement_precedes_device_work(monkeypatch, mismatch):
    def agree(group, *, action, state, local_error, **kwargs):
        if local_error is not None:
            raise local_error
        if action != "tpu_delta.install":
            return [state, state]
        peer = list(state)
        if mismatch == "batch":
            peer[4] = not state[4]
        elif mismatch == "packed":
            peer[6] = not state[6]
        else:
            peer[5] = b"other gathered shapes"
        return [state, tuple(peer)]

    stream = uuid.uuid4().hex
    with _receiver(stream, agree=agree) as rx:
        _stage(rx, stream, "abc")
        device_work = Mock(side_effect=AssertionError("unexpected device gather"))
        monkeypatch.setattr(rx, "_gather_chunk", device_work)
        with pytest.raises(ValueError, match="TP ranks disagreed"):
            rx.install(stream_id=stream, target_version=1)
        device_work.assert_not_called()
        assert rx.committed_version is None


def test_stale_install_cannot_consume_reused_version():
    stream = uuid.uuid4()
    with _receiver(stream.hex) as rx:
        _stage(rx, stream.hex, "abc")
        with pytest.raises(TypeError, match="stream_id"):
            rx.install(target_version=1)
        with pytest.raises(ValueError, match="stream_id mismatch"):
            rx.install(stream_id=uuid.uuid4().hex, target_version=1)
        assert rx.committed_version is None
        assert len(rx.install(stream_id=str(stream).upper(), target_version=1)) == 3


def test_registered_begin_rejects_retired_stream_and_aborted_target():
    stream = uuid.uuid4()
    with _receiver(str(stream).upper(), registered=True) as rx:
        with pytest.raises(ValueError, match="stream mismatch"):
            _stage(rx, uuid.uuid4().hex, "abc")
        _stage(rx, stream.hex, "abc")
        rx.abort_receive(target_version=1)
        with pytest.raises(ValueError, match="target_version must advance"):
            _stage(rx, stream.hex, "abc")


@pytest.mark.parametrize("registered", [False, True])
def test_target_fence_survives_invalidation(registered):
    stream = uuid.uuid4().hex
    with _receiver(stream, registered=registered) as rx:
        _stage(rx, stream, "abc")
        rx.install(stream_id=stream, target_version=1)
        _stage(rx, stream, "a", version=2)
        rx.install(stream_id=stream, target_version=2)
        with pytest.raises(ValueError, match="target_version must advance"):
            rx.begin_receive(
                stream_id=stream, base_version=2, target_version=2, is_full=False, expected_senders=[0]
            )
        rx.invalidate()
        with pytest.raises(ValueError, match="target_version must advance"):
            _stage(rx, stream, "abc")
        if not registered:
            replacement = uuid.uuid4().hex
            _stage(rx, replacement, "abc")
            assert len(rx.install(stream_id=replacement, target_version=1)) == 3


@pytest.mark.parametrize("chunked", [False, True])
def test_packed_install_returns_only_the_dirty_views(monkeypatch, chunked):
    monkeypatch.setenv("TPU_DELTA_PACKED_NONEXPERT", "1")
    monkeypatch.setenv("TPU_DELTA_PROF", "1")
    stream = uuid.uuid4().hex
    with _receiver(stream) as rx:
        assert len({tensor.untyped_storage().data_ptr() for tensor in rx._mirror.values()}) == 1
        for version, keys in enumerate(("abc", "ac", ""), 1):
            _stage(rx, stream, keys, version=version)
            loaded = []
            loaded.extend(
                rx.install(
                    stream_id=stream,
                    target_version=version,
                    load_chunk=loaded.extend if chunked else None,
                )
            )
            assert sorted(name for name, _ in loaded) == list(keys)
            assert all(torch.all(value.view(torch.uint8) == version) for _, value in loaded)
            assert torch.all(rx._mirror["b"].view(torch.uint8) == 1)
