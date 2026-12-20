"""Evaluation of Craig-form conditional error probabilities."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from ...core.interfaces import CraigTerm
from ...special import qfunc


def craig_integral(x: ArrayLike, theta_max: float, n: int = 64) -> np.ndarray:
    """(1/pi) int_0^theta_max exp(-x / sin^2 t) dt, vectorised in x >= 0.

    theta_max = pi/2 -> Q(sqrt(2x)); theta_max = pi/4 -> Q^2(sqrt(2x)) (closed forms,
    [Cr91], [SA05] Ch. 4); otherwise Gauss-Legendre with ``n`` nodes on a smooth
    integrand (the integrand vanishes with all derivatives at t = 0).
    """
    x = np.asarray(x, dtype=float)
    if np.isclose(theta_max, np.pi / 2):
        return qfunc(np.sqrt(2.0 * x))
    if np.isclose(theta_max, np.pi / 4):
        return qfunc(np.sqrt(2.0 * x)) ** 2
    nodes, weights = np.polynomial.legendre.leggauss(n)
    t = 0.5 * theta_max * (nodes + 1.0)
    w = 0.5 * theta_max * weights
    s2 = np.sin(t) ** 2
    vals = np.exp(-x[..., None] / s2)
    return (vals @ w) / np.pi


def conditional_error(terms: list[CraigTerm], gamma: ArrayLike) -> np.ndarray:
    gamma = np.asarray(gamma, dtype=float)
    out = np.zeros_like(gamma)
    for t in terms:
        out = out + t.c * craig_integral(t.g * gamma, t.theta_max)
    return out
