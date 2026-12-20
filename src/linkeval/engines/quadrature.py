"""Quadrature rules with error control.

Every routine returns ``(value, error_estimate, info)``. Fixed-order Gauss rules
estimate their error by comparing ``n`` and ``2n`` nodes and double ``n`` until the
relative change is below ``rtol``; if ``n_max`` is reached they fall back to
SciPy's adaptive QUADPACK routine (``quad``), whose own error estimate is reported.

References
----------
[AS64] M. Abramowitz and I. A. Stegun, *Handbook of Mathematical Functions*, 1964,
       Sec. 25.4 (Gauss-Legendre, -Laguerre, -Hermite, -Chebyshev).
[PFTV] W. H. Press et al., *Numerical Recipes*, 3rd ed., 2007, Ch. 4.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy import integrate

VecFn = Callable[[np.ndarray], np.ndarray]


@dataclass
class QuadInfo:
    method: str
    nodes: int
    converged: bool
    fallback: bool = False


def _adaptive(f: VecFn, a: float, b: float, rtol: float) -> tuple[float, float, QuadInfo]:
    def scalar(x: float) -> float:
        return float(f(np.array([x]))[0])

    if np.isinf(b):
        v1, e1 = integrate.quad(scalar, a, a + 1.0, epsabs=0.0, epsrel=rtol, limit=500)
        v2, e2 = integrate.quad(scalar, a + 1.0, np.inf, epsabs=0.0, epsrel=rtol, limit=500)
        val, err = v1 + v2, e1 + e2
    else:
        val, err = integrate.quad(scalar, a, b, epsabs=0.0, epsrel=rtol, limit=500)
    return float(val), float(err), QuadInfo("adaptive", 0, err <= max(rtol * abs(val), 1e-300))


def gauss_legendre(
    f: VecFn, a: float, b: float, rtol: float = 1e-10, n0: int = 16, n_max: int = 2048
) -> tuple[float, float, QuadInfo]:
    """int_a^b f(x) dx on a finite interval."""

    def rule(n: int) -> float:
        x, w = np.polynomial.legendre.leggauss(n)
        xm = 0.5 * (b - a) * (x + 1.0) + a
        return float(0.5 * (b - a) * np.dot(w, f(xm)))

    n = n0
    prev = rule(n)
    while n < n_max:
        n *= 2
        cur = rule(n)
        err = abs(cur - prev)
        if err <= rtol * abs(cur) or err == 0.0:
            return cur, err, QuadInfo("gauss_legendre", n, True)
        prev = cur
    val, err, info = _adaptive(f, a, b, rtol)
    info.fallback = True
    return val, err, info


def gauss_laguerre(
    f: VecFn, rtol: float = 1e-10, n0: int = 16, n_max: int = 256
) -> tuple[float, float, QuadInfo]:
    """int_0^inf f(x) dx written as int_0^inf e^{-x} [e^{x} f(x)] dx.

    Exact for f = e^{-x} * polynomial (Rayleigh-type integrands). For other integrands
    convergence is checked and the adaptive fallback is used when needed.
    NumPy's laggauss is limited to about 180 nodes before weights underflow.
    """

    def rule(n: int) -> float:
        x, w = np.polynomial.laguerre.laggauss(n)
        return float(np.dot(w * np.exp(x), f(x)))

    n = n0
    prev = rule(n)
    while n < n_max:
        n = min(2 * n, 180)
        cur = rule(n)
        err = abs(cur - prev)
        if err <= rtol * abs(cur) or err == 0.0:
            return cur, err, QuadInfo("gauss_laguerre", n, True)
        prev = cur
        if n == 180:
            break
    val, err, info = _adaptive(f, 0.0, np.inf, rtol)
    info.fallback = True
    return val, err, info


def gauss_hermite_lognormal(
    h: VecFn, mu: float, sigma: float, rtol: float = 1e-10, n0: int = 16, n_max: int = 256
) -> tuple[float, float, QuadInfo]:
    """E[h(Y)] for Y = exp(mu + sigma Z), Z ~ N(0, 1)  ([AS64] 25.4.46).

    Used for log-normal shadowing (Phase 3); provided now so that the rule is tested.
    """

    def rule(n: int) -> float:
        x, w = np.polynomial.hermite.hermgauss(n)
        return float(np.dot(w, h(np.exp(mu + np.sqrt(2.0) * sigma * x))) / np.sqrt(np.pi))

    n = n0
    prev = rule(n)
    while n < n_max:
        n *= 2
        cur = rule(n)
        err = abs(cur - prev)
        if err <= rtol * abs(cur) or err == 0.0:
            return cur, err, QuadInfo("gauss_hermite", n, True)
        prev = cur
    return prev, err, QuadInfo("gauss_hermite", n, False)


def gauss_chebyshev(
    f: VecFn, a: float, b: float, rtol: float = 1e-10, n0: int = 16, n_max: int = 4096
) -> tuple[float, float, QuadInfo]:
    """int_a^b f(x) dx with Chebyshev (first kind) nodes after the change x = cos.

    Equivalent to a midpoint rule in the angle, spectrally accurate for smooth periodic
    integrands such as Craig's integrand ([AS64] 25.4.38).
    """

    def rule(n: int) -> float:
        k = np.arange(1, n + 1)
        u = np.cos((2 * k - 1) * np.pi / (2 * n))
        x = 0.5 * (b - a) * (u + 1.0) + a
        return float(0.5 * (b - a) * np.pi / n * np.dot(np.sqrt(1 - u**2), f(x)))

    n = n0
    prev = rule(n)
    while n < n_max:
        n *= 2
        cur = rule(n)
        err = abs(cur - prev)
        if err <= rtol * abs(cur) or err == 0.0:
            return cur, err, QuadInfo("gauss_chebyshev", n, True)
        prev = cur
    val, err, info = _adaptive(f, a, b, rtol)
    info.fallback = True
    return val, err, info


def adaptive(f: VecFn, a: float, b: float, rtol: float = 1e-10) -> tuple[float, float, QuadInfo]:
    return _adaptive(f, a, b, rtol)
