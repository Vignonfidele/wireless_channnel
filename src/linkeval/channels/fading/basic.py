"""AWGN, Rayleigh, Rice and Nakagami-m fading in the power domain.

All models describe X = |h|^2 with E[X] = 1. Formulas are given for X; the SNR
distribution follows by scaling (see :mod:`linkeval.core.distribution`).

References
----------
[SA05] M. K. Simon and M.-S. Alouini, *Digital Communication over Fading
       Channels*, 2nd ed., Wiley, 2005, Sec. 2.2.1 and Table 2.2.
[WG03] Z. Wang and G. B. Giannakis, "A simple and general parameterization
       quantifying performance in fading channels," IEEE Trans. Commun.,
       vol. 51, no. 8, pp. 1389-1398, 2003.
"""

from __future__ import annotations

from typing import ClassVar

import numpy as np
from numpy.typing import ArrayLike
from pydantic import Field
from scipy import integrate, special, stats

from ...core.interfaces import FadingModel, FloatArray, NearZero, Params
from ...core.registry import register


def _arr(x: ArrayLike) -> FloatArray:
    return np.asarray(x, dtype=float)


@register("fading", "awgn")
class AWGN(FadingModel):
    """No fading: X = 1 with probability one."""

    deterministic: ClassVar[bool] = True
    references: ClassVar[tuple[str, ...]] = ("[SA05] Sec. 2.1",)

    def cdf(self, x: ArrayLike) -> FloatArray:
        return (_arr(x) >= 1.0).astype(float)

    def mgf(self, s: ArrayLike) -> FloatArray:
        return np.exp(_arr(s))

    def moment(self, n: int) -> float:
        return 1.0

    def ppf(self, p: ArrayLike) -> FloatArray:
        return np.ones_like(_arr(p))

    def mean_log(self) -> float:
        return 0.0

    def sample(self, n: int, rng: np.random.Generator) -> FloatArray:
        return np.ones(n)

    def complex_gain(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return np.ones(n, dtype=complex)


@register("fading", "rayleigh")
class Rayleigh(FadingModel):
    """Rayleigh envelope; X is exponential with unit mean.

    pdf f(x) = exp(-x), x >= 0; MGF M(s) = 1 / (1 - s), s < 1   [SA05] Sec. 2.2.1, Table 2.2.
    Near zero: a = 1, t = 0  =>  diversity order 1  [WG03].
    """

    references: ClassVar[tuple[str, ...]] = ("[SA05] Sec. 2.2.1, Table 2.2", "[WG03]")

    def pdf(self, x: ArrayLike) -> FloatArray:
        x = _arr(x)
        return np.where(x >= 0, np.exp(-np.maximum(x, 0.0)), 0.0)

    def cdf(self, x: ArrayLike) -> FloatArray:
        return -np.expm1(-np.maximum(_arr(x), 0.0))

    def mgf(self, s: ArrayLike) -> FloatArray:
        return 1.0 / (1.0 - _arr(s))

    def moment(self, n: int) -> float:
        return float(special.factorial(n))

    def ppf(self, p: ArrayLike) -> FloatArray:
        return -np.log1p(-_arr(p))

    def near_zero(self) -> NearZero:
        return NearZero(a=1.0, t=0.0)

    def mean_log(self) -> float:
        return -float(np.euler_gamma)

    def sample(self, n: int, rng: np.random.Generator) -> FloatArray:
        return rng.exponential(1.0, size=n)

    def complex_gain(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2.0)


class NakagamiParams(Params):
    m: float = Field(ge=0.5, description="fading figure, m >= 1/2")


@register("fading", "nakagami")
class Nakagami(FadingModel):
    """Nakagami-m envelope; X ~ Gamma(shape m, scale 1/m).

    pdf f(x) = m^m x^(m-1) exp(-m x) / Gamma(m)       [SA05] Sec. 2.2.1
    MGF M(s) = (1 - s/m)^(-m), s < m                   [SA05] Table 2.2
    E[X^n] = Gamma(m+n) / (Gamma(m) m^n)
    E[ln X] = psi(m) - ln m
    Near zero: a = m^m / Gamma(m), t = m - 1  =>  diversity order m  [WG03].
    Validity: m >= 1/2 (m = 1 is Rayleigh; m -> inf tends to AWGN).
    """

    Params = NakagamiParams
    references: ClassVar[tuple[str, ...]] = ("[SA05] Sec. 2.2.1, Table 2.2", "[WG03]")

    @property
    def m(self) -> float:
        return float(self.params.m)  # type: ignore[attr-defined]

    def pdf(self, x: ArrayLike) -> FloatArray:
        return stats.gamma.pdf(_arr(x), a=self.m, scale=1.0 / self.m)

    def cdf(self, x: ArrayLike) -> FloatArray:
        return special.gammainc(self.m, self.m * np.maximum(_arr(x), 0.0))

    def mgf(self, s: ArrayLike) -> FloatArray:
        return (1.0 - _arr(s) / self.m) ** (-self.m)

    def moment(self, n: int) -> float:
        m = self.m
        return float(np.exp(special.gammaln(m + n) - special.gammaln(m) - n * np.log(m)))

    def ppf(self, p: ArrayLike) -> FloatArray:
        return special.gammaincinv(self.m, _arr(p)) / self.m

    def near_zero(self) -> NearZero:
        m = self.m
        return NearZero(a=float(np.exp(m * np.log(m) - special.gammaln(m))), t=m - 1.0)

    def mean_log(self) -> float:
        return float(special.digamma(self.m) - np.log(self.m))

    def sample(self, n: int, rng: np.random.Generator) -> FloatArray:
        return rng.gamma(self.m, 1.0 / self.m, size=n)


class RiceParams(Params):
    K: float = Field(ge=0.0, description="Rician factor (linear), LOS power / scattered power")


@register("fading", "rice")
class Rice(FadingModel):
    """Rician envelope with factor K; h = mu + CN(0, sigma^2), mu^2 = K/(K+1), sigma^2 = 1/(K+1).

    pdf f(x) = (1+K) e^{-K} exp(-(1+K) x) I_0(2 sqrt(K (1+K) x))    [SA05] Sec. 2.2.1
    CDF F(x) = 1 - Q_1(sqrt(2K), sqrt(2 (1+K) x))                   [SA05] Table 2.2
    MGF M(s) = (1+K)/(1+K-s) exp(K s / (1+K-s)), s < 1+K             [SA05] Table 2.2
    E[X^n] = n! / (1+K)^n * 1F1(-n; 1; -K)
    Near zero: a = (1+K) e^{-K}, t = 0  =>  diversity order 1 for every finite K [WG03].
    Implementation: 2 (1+K) X ~ noncentral chi-square(2 dof, noncentrality 2K).
    Validity: K >= 0 (K = 0 is Rayleigh; K -> inf tends to AWGN).
    """

    Params = RiceParams
    references: ClassVar[tuple[str, ...]] = ("[SA05] Sec. 2.2.1, Table 2.2", "[WG03]")

    @property
    def K(self) -> float:
        return float(self.params.K)  # type: ignore[attr-defined]

    def _scale(self) -> float:
        return 1.0 / (2.0 * (1.0 + self.K))

    def pdf(self, x: ArrayLike) -> FloatArray:
        x = np.maximum(_arr(x), 0.0)
        K = self.K
        z = 2.0 * np.sqrt(K * (1.0 + K) * x)
        # i0e(z) = exp(-z) I0(z): stable for large K
        return (1.0 + K) * np.exp(-K - (1.0 + K) * x + z) * special.i0e(z)

    def cdf(self, x: ArrayLike) -> FloatArray:
        x = np.maximum(_arr(x), 0.0)
        K = self.K
        if K == 0.0:
            return -np.expm1(-x)
        return stats.ncx2.cdf(x / self._scale(), 2, 2.0 * K)

    def mgf(self, s: ArrayLike) -> FloatArray:
        s = _arr(s)
        K = self.K
        d = 1.0 + K - s
        return (1.0 + K) / d * np.exp(K * s / d)

    def moment(self, n: int) -> float:
        K = self.K
        return float(special.factorial(n) / (1.0 + K) ** n * special.hyp1f1(-n, 1.0, -K))

    def ppf(self, p: ArrayLike) -> FloatArray:
        K = self.K
        if K == 0.0:
            return -np.log1p(-_arr(p))
        return self._scale() * stats.ncx2.ppf(_arr(p), 2, 2.0 * K)

    def near_zero(self) -> NearZero:
        K = self.K
        return NearZero(a=float((1.0 + K) * np.exp(-K)), t=0.0)

    def mean_log(self) -> float:
        val, _ = integrate.quad(lambda x: np.log(x) * float(self.pdf(x)), 0.0, np.inf, limit=200)
        return float(val)

    def sample(self, n: int, rng: np.random.Generator) -> FloatArray:
        return np.abs(self.complex_gain(n, rng)) ** 2

    def complex_gain(self, n: int, rng: np.random.Generator) -> np.ndarray:
        K = self.K
        mu = np.sqrt(K / (K + 1.0))
        sigma = np.sqrt(1.0 / (K + 1.0))
        return mu + sigma * (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2.0)
