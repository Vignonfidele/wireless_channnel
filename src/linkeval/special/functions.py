from __future__ import annotations

import mpmath as mp
import numpy as np
from numpy.typing import ArrayLike
from scipy import special as sc
from scipy import stats


def qfunc(x: ArrayLike) -> np.ndarray:
    """Gaussian Q-function, Q(x) = 0.5 erfc(x / sqrt 2). Accurate in the far tail."""
    return 0.5 * sc.erfc(np.asarray(x, dtype=float) / np.sqrt(2.0))


def marcum_q1(a: ArrayLike, b: ArrayLike) -> np.ndarray:
    """First-order Marcum Q-function Q_1(a, b).

    Uses the identity Q_1(a, b) = P[chi'^2_2(a^2) > b^2] (non-central chi-square
    survival function with 2 degrees of freedom), Simon & Alouini (2005), Sec. 4.3
    context. Valid for a >= 0, b >= 0.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    out = np.where(
        a == 0.0, np.exp(-0.5 * b**2), stats.ncx2.sf(b**2, 2, np.maximum(a, 1e-300) ** 2)
    )
    return np.asarray(out, dtype=float)


def gamma_upper(s: float, x: float) -> float:
    """Upper incomplete gamma Gamma(s, x), any real s (including s <= 0), via mpmath."""
    return float(mp.gammainc(s, a=x))


def hyp2f1_mp(a: float, b: float, c: float, z: float, dps: int = 30) -> float:
    """Gauss hypergeometric 2F1 evaluated in extended precision."""
    with mp.workdps(dps):
        return float(mp.hyp2f1(a, b, c, z))
