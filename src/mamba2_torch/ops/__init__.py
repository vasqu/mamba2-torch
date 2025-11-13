from __future__ import annotations
import sys, types

HAS_TRITON = True
try:
    import triton
    import triton.language
except Exception:
    HAS_TRITON = False

    triton_mod = types.ModuleType("triton")
    triton_mod.__version__ = "0.0.0"

    def _identity(fn): return fn
    def _decorator(*a, **k):
        def dec(fn): return fn
        return dec

    triton_mod.jit = _identity
    triton_mod.autotune = _decorator
    triton_mod.heuristics = _decorator
    triton_mod.Config = type("Config", (), {"__init__": lambda self, *a, **k: None})

    tl_mod = types.ModuleType("triton.language")
    def __getattr__(name):
        return type(name, (), {})
    tl_mod.__getattr__ = __getattr__

    sys.modules.setdefault("triton", triton_mod)
    sys.modules.setdefault("triton.language", tl_mod)
