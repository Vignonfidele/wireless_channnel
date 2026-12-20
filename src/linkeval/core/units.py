"""Unit conversions. Internally everything is linear; dB only at the boundary."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike


def db2lin(x_db: ArrayLike) -> np.ndarray:
    return np.power(10.0, np.asarray(x_db, dtype=float) / 10.0)


def lin2db(x: ArrayLike) -> np.ndarray:
    return 10.0 * np.log10(np.asarray(x, dtype=float))


def esn0_to_ebn0_db(esn0_db: ArrayLike, bits_per_symbol: int) -> np.ndarray:
    """Eb/N0 [dB] = Es/N0 [dB] - 10 log10(log2 M)."""
    return np.asarray(esn0_db, dtype=float) - 10.0 * np.log10(bits_per_symbol)


def ebn0_to_esn0_db(ebn0_db: ArrayLike, bits_per_symbol: int) -> np.ndarray:
    return np.asarray(ebn0_db, dtype=float) + 10.0 * np.log10(bits_per_symbol)


def rate_to_threshold(rate_bps_hz: float) -> float:
    """SNR threshold for a target spectral efficiency: gamma_th = 2^R - 1 (Shannon)."""
    return float(2.0**rate_bps_hz - 1.0)
