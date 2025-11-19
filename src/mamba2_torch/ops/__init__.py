from __future__ import annotations
import sys, types

HAS_TRITON = True
try:
    import triton
    import triton.language as tl
except Exception:
    HAS_TRITON = False

    # Fake top-level triton module
    triton = types.ModuleType("triton")
    triton.__version__ = "0.0.0"

    def _identity(fn):
        return fn

    def _decorator(*args, **kwargs):
        def dec(fn):
            return fn
        return dec

    triton.jit = _identity
    triton.autotune = _decorator
    triton.heuristics = _decorator
    triton.Config = type("Config", (), {"__init__": lambda self, *a, **k: None})

    # Fake triton.language submodule
    tl = types.ModuleType("triton.language")

    def _tl_getattr(name: str):
        return type(name, (), {})()

    tl.__getattr__ = _tl_getattr

    triton.language = tl

    # Register both modules so imports work
    sys.modules["triton"] = triton
    sys.modules["triton.language"] = tl
