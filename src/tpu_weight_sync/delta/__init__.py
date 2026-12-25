"""TBD1 sessions. Codec-only users need neither PyTorch nor an accelerator runtime."""

from importlib import import_module

_MODULES = {
    "Sender": "sender",
    "ShardBlock": "sender",
    "Coordinator": "coordinator",
    "Receiver": "receiver",
    "ReceiveSpec": "receiver",
    "TransferPlan": "coordinator",
    "TransferReceipt": "coordinator",
    "codec": "_compat",
    "v1": "v1",
}
__all__ = list(_MODULES)


def __getattr__(name: str):
    if name not in _MODULES:
        raise AttributeError(name)
    module = import_module(f".{_MODULES[name]}", __name__)
    return module if name in ("codec", "v1") else getattr(module, name)
