"""Array backend selection (NumPy by default; CuPy/JAX are optional, Phase 4).

Phase 2 samples on NumPy. The ``xp`` indirection is in place so GPU sampling can
be added without touching the engines; special functions (Marcum-Q, incomplete
gamma) stay on the CPU because CuPy/JAX coverage is incomplete.
"""

from __future__ import annotations

from types import ModuleType

import numpy as np


def get_xp(name: str = "numpy") -> ModuleType:
    if name == "numpy":
        return np
    if name == "cupy":
        try:
            import cupy
        except ImportError as exc:  # pragma: no cover - optional
            raise RuntimeError("backend 'cupy' requested but CuPy is not installed") from exc
        return cupy
    if name == "jax":
        try:
            import jax.numpy as jnp
        except ImportError as exc:  # pragma: no cover - optional
            raise RuntimeError("backend 'jax' requested but JAX is not installed") from exc
        return jnp
    raise ValueError(f"unknown backend {name!r}")
