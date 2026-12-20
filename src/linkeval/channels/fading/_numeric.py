"""Fixed quadrature rules shared by fading models without closed-form PDF/CDF/MGF.

They are deterministic (same nodes every call) and vectorised over the evaluation
points, so a model built on them behaves like a closed-form model for the engines.
The node counts were chosen so that the regression tests reach a relative accuracy of
about 1e-8 for the parameter ranges documented in each model.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache

import numpy as np
from scipy import special

Arr = np.ndarray


@lru_cache(maxsize=32)
def legendre01(n: int) -> tuple[Arr, Arr]:
    """Gauss-Legendre nodes and weights on [0, 1]."""
    x, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (x + 1.0), 0.5 * w


@lru_cache(maxsize=64)
def gamma_nodes(m: float, n: int = 64) -> tuple[Arr, Arr]:
    """Nodes/weights with sum(w * h(g)) = E[h(G)], G ~ Gamma(shape m, scale 1/m).

    Generalised Gauss-Laguerre with weight u^(m-1) e^(-u), exact for polynomials in G.
    """
    u, w = special.roots_genlaguerre(n, m - 1.0)
    return u / m, w / special.gamma(m)


@lru_cache(maxsize=64)
def lognormal_nodes(sigma: float, n: int = 48) -> tuple[Arr, Arr]:
    """Nodes/weights with sum(w * h(S)) = E[h(S)], ln S ~ N(-sigma^2/2, sigma^2) (E[S] = 1)."""
    x, w = np.polynomial.hermite.hermgauss(n)
    return np.exp(-0.5 * sigma**2 + np.sqrt(2.0) * sigma * x), w / np.sqrt(np.pi)


def average(fn: Callable[[Arr, Arr], Arr], x: Arr, nodes: Arr, weights: Arr) -> Arr:
    """sum_k w_k fn(x, node_k), vectorised: fn receives x[..., None] and nodes[None, :]."""
    x = np.asarray(x, dtype=float)
    vals = fn(x[..., None], nodes)
    return np.asarray(vals @ weights, dtype=float)


def sum_cdf(
    pdf_a: Callable[[Arr], Arr],
    cdf_b: Callable[[Arr], Arr],
    shape_a: float,
    x: Arr,
    n: int = 96,
) -> Arr:
    """CDF of A + B (independent, nonnegative) at x: int_0^x f_A(a) F_B(x - a) da.

    ``shape_a`` is the exponent with f_A(a) ~ a^(shape_a - 1) at 0. The substitution
    a = x u^(1/shape_a) cancels that singularity, so plain Gauss-Legendre converges.
    """
    x = np.asarray(x, dtype=float)
    u, w = legendre01(n)
    xs = np.maximum(x, 0.0)[..., None]
    a = xs * u ** (1.0 / shape_a)
    jac = xs / shape_a * u ** (1.0 / shape_a - 1.0)
    vals = pdf_a(a) * jac * cdf_b(xs - a)
    return np.asarray(np.where(x > 0, vals @ w, 0.0), dtype=float)


def sum_pdf(
    pdf_a: Callable[[Arr], Arr],
    pdf_b: Callable[[Arr], Arr],
    shape_a: float,
    shape_b: float,
    x: Arr,
    n: int = 96,
) -> Arr:
    """PDF of A + B: the convolution split at x/2 so each half removes one singularity."""
    x = np.asarray(x, dtype=float)
    u, w = legendre01(n)
    xs = np.maximum(x, 1e-300)[..., None]
    half = xs / 2.0
    a = half * u ** (1.0 / shape_a)
    ja = half / shape_a * u ** (1.0 / shape_a - 1.0)
    b = half * u ** (1.0 / shape_b)
    jb = half / shape_b * u ** (1.0 / shape_b - 1.0)
    vals = pdf_a(a) * pdf_b(xs - a) * ja + pdf_b(b) * pdf_a(xs - b) * jb
    return np.asarray(np.where(x > 0, vals @ w, 0.0), dtype=float)
