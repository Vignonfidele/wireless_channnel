"""Generalised fading models: Weibull, Hoyt, kappa-mu, eta-mu, alpha-mu, alpha-eta-kappa-mu,
Fluctuating Two-Ray, Shadowed-Rician (Abdi) and Loo.

All models describe the normalised power X = |h|^2 with E[X] = 1. Where a quantity has
no closed form, it is computed with the fixed quadratures in :mod:`._numeric` (documented
per method), so every model still exposes PDF, CDF and sampler, and the MGF whenever it
is a one-dimensional integral or better.

References
----------
[SA05]  M. K. Simon and M.-S. Alouini, Digital Communication over Fading Channels, 2005.
[Ya07a] M. D. Yacoub, "The alpha-mu distribution: a physical fading model for the Stacy
        distribution," IEEE Trans. Veh. Technol., 56(1), pp. 27-34, 2007.
[Ya07b] M. D. Yacoub, "The kappa-mu distribution and the eta-mu distribution," IEEE Antennas
        Propag. Mag., 49(1), pp. 68-81, 2007.
[Ya16]  M. D. Yacoub, "The alpha-eta-kappa-mu fading model," IEEE Trans. Antennas Propag.,
        64(8), pp. 3597-3610, 2016.
[RJ17]  J. M. Romero-Jerez, F. J. Lopez-Martinez, J. F. Paris and A. J. Goldsmith, "The
        fluctuating two-ray fading model: statistical characterization and performance
        analysis," IEEE Trans. Wireless Commun., 16(7), pp. 4420-4432, 2017.
[Ab03]  A. Abdi, W. C. Lau, M.-S. Alouini and M. Kaveh, "A new simple model for land mobile
        satellite channels: first- and second-order statistics," IEEE Trans. Wireless
        Commun., 2(3), pp. 519-528, 2003.
[Lo85]  C. Loo, "A statistical model for a land mobile satellite link," IEEE Trans. Veh.
        Technol., 34(3), pp. 122-127, 1985.
"""

from __future__ import annotations

from functools import cached_property
from typing import ClassVar

import numpy as np
from numpy.typing import ArrayLike
from pydantic import Field
from scipy import integrate, optimize, special, stats

from ...core.interfaces import FadingModel, FloatArray, NearZero, Params
from ...core.registry import register
from . import _numeric as nq


def _arr(x: ArrayLike) -> FloatArray:
    return np.asarray(x, dtype=float)


class _NumericFallbacks(FadingModel):
    """Generic numerical moment, inverse CDF and E[ln X] from the PDF/CDF."""

    def moment(self, n: int) -> float:
        val, _ = integrate.quad(lambda x: x**n * float(self.pdf(x)), 0.0, np.inf, limit=400)
        return float(val)

    def mean_log(self) -> float:
        f = lambda x: np.log(x) * float(self.pdf(x))  # noqa: E731
        v1, _ = integrate.quad(f, 0.0, 1.0, limit=400)
        v2, _ = integrate.quad(f, 1.0, np.inf, limit=400)
        return float(v1 + v2)

    def ppf(self, p: ArrayLike) -> FloatArray:
        p = _arr(p)

        def one(pi: float) -> float:
            hi = 1.0
            while float(self.cdf(hi)) < pi:
                hi *= 2.0
            lo = hi / 2.0
            while float(self.cdf(lo)) > pi and lo > 1e-300:
                lo /= 10.0
            return float(optimize.brentq(lambda x: float(self.cdf(x)) - pi, lo, hi, rtol=1e-13))

        return np.vectorize(one, otypes=[float])(p)


def _rice_pdf(x: np.ndarray, los: np.ndarray, sc: float) -> np.ndarray:
    """Power PDF of a Rician sample with LOS power ``los`` and scattered power ``sc``."""
    z = 2.0 * np.sqrt(np.maximum(x, 0.0) * los) / sc
    return np.exp(-((np.sqrt(np.maximum(x, 0.0)) - np.sqrt(los)) ** 2) / sc) * special.i0e(z) / sc


def _rice_cdf(x: np.ndarray, los: np.ndarray, sc: float) -> np.ndarray:
    return stats.ncx2.cdf(2.0 * np.maximum(x, 0.0) / sc, 2, np.maximum(2.0 * los / sc, 1e-300))


def _chunked(fn, x: ArrayLike, chunk: int = 4096) -> FloatArray:
    x = _arr(x)
    flat = x.ravel()
    out = np.concatenate([fn(flat[i : i + chunk]) for i in range(0, max(flat.size, 1), chunk)])
    return out[: flat.size].reshape(x.shape)


# =====================================================================================
# Weibull and alpha-mu
# =====================================================================================


class WeibullParams(Params):
    beta: float = Field(gt=0.0, description="Weibull shape of the envelope (beta = 2: Rayleigh)")


@register("fading", "weibull")
class Weibull(FadingModel):
    """Weibull envelope with shape beta; the power is Weibull with shape k = beta/2.

    f(x) = (k/l) (x/l)^(k-1) exp(-(x/l)^k), l = 1/Gamma(1 + 1/k)       [SA05] Sec. 2.2.1
    Near zero: a = k / l^k, t = k - 1  =>  diversity order beta/2.
    MGF: no elementary form (Meijer-G for rational k), so engines use the PDF path.
    Validity: beta > 0; beta = 2 is Rayleigh.
    """

    Params = WeibullParams
    references: ClassVar[tuple[str, ...]] = ("[SA05] Sec. 2.2.1",)

    @cached_property
    def k(self) -> float:
        return float(self.params.beta) / 2.0  # type: ignore[attr-defined]

    @cached_property
    def lam(self) -> float:
        return float(1.0 / special.gamma(1.0 + 1.0 / self.k))

    def pdf(self, x):
        return stats.weibull_min.pdf(_arr(x), self.k, scale=self.lam)

    def cdf(self, x):
        return -np.expm1(-((np.maximum(_arr(x), 0.0) / self.lam) ** self.k))

    def ppf(self, p):
        return self.lam * (-np.log1p(-_arr(p))) ** (1.0 / self.k)

    def moment(self, n):
        return float(self.lam**n * special.gamma(1.0 + n / self.k))

    def near_zero(self):
        return NearZero(a=self.k / self.lam**self.k, t=self.k - 1.0)

    def mean_log(self):
        return float(np.log(self.lam) - np.euler_gamma / self.k)

    def sample(self, n, rng):
        return self.lam * rng.weibull(self.k, size=n)


class AlphaMuParams(Params):
    alpha: float = Field(gt=0.0, description="non-linearity of the medium (alpha = 2: Nakagami-m)")
    mu: float = Field(gt=0.0, description="number of multipath clusters")


@register("fading", "alpha_mu")
class AlphaMu(FadingModel):
    """alpha-mu (generalised Gamma / Stacy) fading [Ya07a].

    The envelope satisfies R^alpha ~ Gamma(mu). With b = alpha/2 and
    theta = (Gamma(mu) / Gamma(mu + 1/b))^b (so that E[X] = 1):
      f(x) = b x^(b mu - 1) exp(-x^b / theta) / (Gamma(mu) theta^mu)
      F(x) = P(mu, x^b / theta)
      E[X^n] = theta^(n/b) Gamma(mu + n/b) / Gamma(mu)
    Near zero: a = b / (Gamma(mu) theta^mu), t = b mu - 1  =>  diversity order alpha mu / 2.
    Special cases: alpha = 2 -> Nakagami-m (m = mu); mu = 1 -> Weibull (beta = alpha).
    MGF: Fox-H in general, so engines use the PDF path.
    """

    Params = AlphaMuParams
    references: ClassVar[tuple[str, ...]] = ("[Ya07a]",)

    @cached_property
    def b(self) -> float:
        return float(self.params.alpha) / 2.0  # type: ignore[attr-defined]

    @cached_property
    def mu(self) -> float:
        return float(self.params.mu)  # type: ignore[attr-defined]

    @cached_property
    def theta(self) -> float:
        b, mu = self.b, self.mu
        return float(np.exp(b * (special.gammaln(mu) - special.gammaln(mu + 1.0 / b))))

    def pdf(self, x):
        x = np.maximum(_arr(x), 1e-300)
        b, mu, th = self.b, self.mu, self.theta
        return np.exp(np.log(b) + (b * mu - 1) * np.log(x) - x**b / th - special.gammaln(mu) - mu * np.log(th))

    def cdf(self, x):
        return special.gammainc(self.mu, np.maximum(_arr(x), 0.0) ** self.b / self.theta)

    def ppf(self, p):
        return (self.theta * special.gammaincinv(self.mu, _arr(p))) ** (1.0 / self.b)

    def moment(self, n):
        b, mu = self.b, self.mu
        return float(np.exp((n / b) * np.log(self.theta) + special.gammaln(mu + n / b) - special.gammaln(mu)))

    def near_zero(self):
        b, mu = self.b, self.mu
        return NearZero(a=float(b / (special.gamma(mu) * self.theta**mu)), t=b * mu - 1.0)

    def mean_log(self):
        return float((special.digamma(self.mu) + np.log(self.theta)) / self.b)

    def sample(self, n, rng):
        return (self.theta * rng.gamma(self.mu, 1.0, size=n)) ** (1.0 / self.b)


# =====================================================================================
# Hoyt, eta-mu, kappa-mu
# =====================================================================================


class _TwoGammaSum(FadingModel):
    """X = A + B with A ~ Gamma(s, th1), B ~ Gamma(s, th2) independent (eta-mu, Hoyt)."""

    def _shape_scales(self) -> tuple[float, float, float]:
        raise NotImplementedError

    def cdf(self, x):
        s, t1, t2 = self._shape_scales()

        def fa(a):
            return stats.gamma.pdf(a, s, scale=t1)

        def fb(b):
            return special.gammainc(s, np.maximum(b, 0.0) / t2)

        return _chunked(lambda xx: nq.sum_cdf(fa, fb, s, xx), x)

    def mgf(self, z):
        s, t1, t2 = self._shape_scales()
        z = _arr(z)
        return (1.0 - t1 * z) ** (-s) * (1.0 - t2 * z) ** (-s)

    def moment(self, n):
        s, t1, t2 = self._shape_scales()

        def mom(th: float, k: int) -> float:
            return float(th**k * np.exp(special.gammaln(s + k) - special.gammaln(s)))

        return float(sum(special.comb(n, k) * mom(t1, k) * mom(t2, n - k) for k in range(n + 1)))

    def near_zero(self):
        s, t1, t2 = self._shape_scales()
        return NearZero(a=float(1.0 / (special.gamma(2 * s) * (t1 * t2) ** s)), t=2 * s - 1.0)

    def sample(self, n, rng):
        s, t1, t2 = self._shape_scales()
        return rng.gamma(s, t1, size=n) + rng.gamma(s, t2, size=n)


class HoytParams(Params):
    q: float = Field(gt=0.0, le=1.0, description="Nakagami-q: ratio of quadrature std deviations")


@register("fading", "hoyt")
class Hoyt(_TwoGammaSum, _NumericFallbacks):
    """Hoyt (Nakagami-q): h = X_I + j X_Q, var(X_I)/var(X_Q) = q^2, total power 1.

    f(x) = (1+q^2)/(2q) exp(-(1+q^2)^2 x / (4q^2)) I_0((1-q^4) x / (4q^2))   [SA05] Sec. 2.2.1
    M(s) = (1 - 2 s s_I^2)^(-1/2) (1 - 2 s s_Q^2)^(-1/2)
    CDF: numerical (Gauss-Legendre convolution of the two chi-square components).
    Near zero: a = (1+q^2)/(2q), t = 0  =>  diversity order 1.
    Validity: 0 < q <= 1 (q = 1 is Rayleigh; q -> 0 is one-sided Gaussian).
    """

    Params = HoytParams
    references: ClassVar[tuple[str, ...]] = ("[SA05] Sec. 2.2.1",)

    def _shape_scales(self):
        q2 = float(self.params.q) ** 2  # type: ignore[attr-defined]
        return 0.5, 2.0 * q2 / (1.0 + q2), 2.0 / (1.0 + q2)

    def pdf(self, x):
        q = float(self.params.q)  # type: ignore[attr-defined]
        x = np.maximum(_arr(x), 0.0)
        A = (1 + q * q) ** 2 / (4 * q * q)
        B = (1 - q**4) / (4 * q * q)
        return (1 + q * q) / (2 * q) * np.exp(-(A - B) * x) * special.i0e(B * x)

    def near_zero(self):
        q = float(self.params.q)  # type: ignore[attr-defined]
        return NearZero(a=(1 + q * q) / (2 * q), t=0.0)


class EtaMuParams(Params):
    eta: float = Field(gt=0.0, description="power ratio of in-phase to quadrature scattered waves")
    mu: float = Field(gt=0.0, description="half the number of multipath clusters")


@register("fading", "eta_mu")
class EtaMu(_TwoGammaSum, _NumericFallbacks):
    """eta-mu fading, format 1 [Ya07b].

    X = sum over 2 mu clusters of in-phase and quadrature powers with ratio eta:
    X = A + B, A ~ Gamma(mu, eta / (mu (1+eta))), B ~ Gamma(mu, 1 / (mu (1+eta))).
      f(x) = 2 sqrt(pi) mu^(mu+1/2) h^mu x^(mu-1/2) e^(-2 mu h x) I_(mu-1/2)(2 mu H x)
             / (Gamma(mu) H^(mu-1/2)),  h = (2 + 1/eta + eta)/4,  H = (1/eta - eta)/4
      M(s) = (1 - s eta/(mu(1+eta)))^(-mu) (1 - s/(mu(1+eta)))^(-mu)
    CDF: numerical (convolution). Near zero: t = 2 mu - 1 => diversity order 2 mu.
    Special cases: eta = 1 -> Nakagami-m with m = 2 mu; mu = 1/2 -> Hoyt with q^2 = eta.
    """

    Params = EtaMuParams
    references: ClassVar[tuple[str, ...]] = ("[Ya07b]",)

    def _shape_scales(self):
        eta, mu = float(self.params.eta), float(self.params.mu)  # type: ignore[attr-defined]
        return mu, eta / (mu * (1 + eta)), 1.0 / (mu * (1 + eta))

    def pdf(self, x):
        eta, mu = float(self.params.eta), float(self.params.mu)  # type: ignore[attr-defined]
        x = np.maximum(_arr(x), 1e-300)
        if np.isclose(eta, 1.0):
            return stats.gamma.pdf(x, 2 * mu, scale=1.0 / (2 * mu))
        h = (2 + 1 / eta + eta) / 4
        H = abs(1 / eta - eta) / 4
        logc = (np.log(2 * np.sqrt(np.pi)) + (mu + 0.5) * np.log(mu) + mu * np.log(h)
                - special.gammaln(mu) - (mu - 0.5) * np.log(H))
        z = 2 * mu * H * x
        return np.exp(logc + (mu - 0.5) * np.log(x) - 2 * mu * (h - H) * x) * special.ive(mu - 0.5, z)


class KappaMuParams(Params):
    kappa: float = Field(ge=0.0, description="dominant-to-scattered power ratio")
    mu: float = Field(gt=0.0, description="number of multipath clusters")


@register("fading", "kappa_mu")
class KappaMu(FadingModel):
    """kappa-mu fading [Ya07b]; 2 mu (1+kappa) X ~ noncentral chi-square(2 mu, 2 kappa mu).

    f(x) = mu (1+k)^((mu+1)/2) x^((mu-1)/2) / (k^((mu-1)/2) e^(mu k))
           * exp(-mu (1+k) x) I_(mu-1)(2 mu sqrt(k (1+k) x))
    F(x) = 1 - Q_mu(sqrt(2 k mu), sqrt(2 (1+k) mu x))   (generalised Marcum Q)
    M(s) = (mu(1+k) / (mu(1+k) - s))^mu exp(k mu s / (mu(1+k) - s))
    E[X^n] = Gamma(mu+n) e^(-k mu) / (Gamma(mu) (mu(1+k))^n) 1F1(mu+n; mu; k mu)
    Near zero: a = (mu(1+k))^mu e^(-k mu) / Gamma(mu), t = mu - 1 => diversity order mu.
    Special cases: mu = 1 -> Rice with K = kappa; kappa = 0 -> Nakagami-m with m = mu.
    """

    Params = KappaMuParams
    references: ClassVar[tuple[str, ...]] = ("[Ya07b]",)

    @cached_property
    def k(self) -> float:
        return float(self.params.kappa)  # type: ignore[attr-defined]

    @cached_property
    def mu(self) -> float:
        return float(self.params.mu)  # type: ignore[attr-defined]

    @property
    def _scale(self) -> float:
        return 1.0 / (2.0 * self.mu * (1.0 + self.k))

    def pdf(self, x):
        x = _arr(x)
        if self.k == 0.0:
            return stats.gamma.pdf(x, self.mu, scale=1.0 / self.mu)
        return stats.ncx2.pdf(x / self._scale, 2 * self.mu, 2 * self.k * self.mu) / self._scale

    def cdf(self, x):
        x = np.maximum(_arr(x), 0.0)
        if self.k == 0.0:
            return special.gammainc(self.mu, self.mu * x)
        return stats.ncx2.cdf(x / self._scale, 2 * self.mu, 2 * self.k * self.mu)

    def ppf(self, p):
        if self.k == 0.0:
            return special.gammaincinv(self.mu, _arr(p)) / self.mu
        return self._scale * stats.ncx2.ppf(_arr(p), 2 * self.mu, 2 * self.k * self.mu)

    def mgf(self, s):
        s = _arr(s)
        c = self.mu * (1 + self.k)
        return (c / (c - s)) ** self.mu * np.exp(self.k * self.mu * s / (c - s))

    def moment(self, n):
        k, mu = self.k, self.mu
        return float(np.exp(special.gammaln(mu + n) - k * mu - special.gammaln(mu) - n * np.log(mu * (1 + k)))
                     * special.hyp1f1(mu + n, mu, k * mu))

    def near_zero(self):
        k, mu = self.k, self.mu
        return NearZero(a=float(np.exp(mu * np.log(mu * (1 + k)) - k * mu - special.gammaln(mu))), t=mu - 1.0)

    def mean_log(self):
        f = lambda x: np.log(x) * float(self.pdf(x))  # noqa: E731
        return float(integrate.quad(f, 0, 1, limit=400)[0] + integrate.quad(f, 1, np.inf, limit=400)[0])

    def sample(self, n, rng):
        if self.k == 0.0:
            return rng.gamma(self.mu, 1.0 / self.mu, size=n)
        return self._scale * rng.noncentral_chisquare(2 * self.mu, 2 * self.k * self.mu, size=n)


# =====================================================================================
# alpha-eta-kappa-mu (restricted form)
# =====================================================================================


class AEKMParams(Params):
    alpha: float = Field(gt=0.0)
    eta: float = Field(gt=0.0, description="in-phase/quadrature power ratio (scattered and dominant)")
    kappa: float = Field(ge=0.0, description="dominant-to-scattered power ratio")
    mu: float = Field(gt=0.0, description="number of clusters (real Gaussian pairs)")


@register("fading", "alpha_eta_kappa_mu")
class AlphaEtaKappaMu(_NumericFallbacks):
    """alpha-eta-kappa-mu fading, restricted form of [Ya16].

    Construction used here: R^alpha = W = A + B, where the in-phase part
    A = s_I^2 chi'^2(mu, d_I^2 / s_I^2) and the quadrature part B = s_Q^2 chi'^2(mu, d_Q^2 / s_Q^2),
    with scattered powers mu (s_I^2 + s_Q^2) = 1/(1+kappa), dominant powers
    d_I^2 + d_Q^2 = kappa/(1+kappa), and the same ratio eta for both (s_I^2/s_Q^2 = d_I^2/d_Q^2 = eta).
    Yacoub's general model has two further parameters that split clusters and dominant
    components independently; they are fixed by this tie (planned extension).
    The power is X = W^(2/alpha) / E[W^(2/alpha)].

    PDF/CDF: numerical convolution of the two noncentral chi-square parts.
    Near zero: t = alpha mu / 2 - 1  =>  diversity order alpha mu / 2.
    Special cases (tested): eta = 1, alpha = 2 -> kappa-mu(kappa, mu);
    kappa = 0, alpha = 2 -> eta-mu(eta, mu/2); eta = 1, kappa = 0 -> alpha-mu(alpha, mu).
    """

    Params = AEKMParams
    references: ClassVar[tuple[str, ...]] = ("[Ya16] (restricted form, see docstring)",)

    @cached_property
    def _parts(self) -> tuple[float, float, float, float, float, float]:
        p = self.params
        a, eta, k, mu = float(p.alpha), float(p.eta), float(p.kappa), float(p.mu)  # type: ignore[attr-defined]
        sq = 1.0 / ((1 + k) * mu * (1 + eta))
        si = eta * sq
        dq = k / ((1 + k) * (1 + eta))
        di = eta * dq
        return a, mu, si, sq, di / si, dq / sq

    def _fa(self, w):
        _, mu, si, _, li, _ = self._parts
        return stats.ncx2.pdf(w / si, mu, max(li, 1e-300)) / si

    def _fb(self, w):
        _, mu, _, sq, _, lq = self._parts
        return stats.ncx2.pdf(w / sq, mu, max(lq, 1e-300)) / sq

    def _Fb(self, w):
        _, mu, _, sq, _, lq = self._parts
        return stats.ncx2.cdf(np.maximum(w, 0.0) / sq, mu, max(lq, 1e-300))

    def _pdf_w(self, w):
        mu = self._parts[1]
        return _chunked(lambda ww: nq.sum_pdf(self._fa, self._fb, mu / 2, mu / 2, ww), w)

    def _cdf_w(self, w):
        mu = self._parts[1]
        return _chunked(lambda ww: nq.sum_cdf(self._fa, self._Fb, mu / 2, ww), w)

    @cached_property
    def _K0(self) -> float:
        """E[W^(2/alpha)] by quadrature of the W density."""
        beta = 2.0 / self._parts[0]
        if np.isclose(beta, 1.0):
            return 1.0
        f = lambda w: w**beta * float(self._pdf_w(np.array([w]))[0])  # noqa: E731
        return float(integrate.quad(f, 0, 1, limit=200)[0] + integrate.quad(f, 1, np.inf, limit=200)[0])

    def pdf(self, x):
        beta = 2.0 / self._parts[0]
        x = np.maximum(_arr(x), 1e-300)
        w = (self._K0 * x) ** (1.0 / beta)
        return self._pdf_w(w) * (self._K0 ** (1.0 / beta)) * x ** (1.0 / beta - 1.0) / beta

    def cdf(self, x):
        beta = 2.0 / self._parts[0]
        return self._cdf_w((self._K0 * np.maximum(_arr(x), 0.0)) ** (1.0 / beta))

    def mgf(self, s):
        a, mu, si, sq, li, lq = self._parts
        if not np.isclose(a, 2.0):
            return super().mgf(s)
        s = _arr(s)
        return ((1 - 2 * si * s) ** (-mu / 2) * np.exp(li * si * s / (1 - 2 * si * s))
                * (1 - 2 * sq * s) ** (-mu / 2) * np.exp(lq * sq * s / (1 - 2 * sq * s)))

    def near_zero(self):
        a, mu, si, sq, li, lq = self._parts
        aw = np.exp(-(li + lq) / 2 - special.gammaln(mu) - (mu / 2) * np.log(4 * si * sq))
        beta = 2.0 / a
        return NearZero(a=float(aw / beta * self._K0 ** (mu / beta)), t=mu / beta - 1.0)

    def sample(self, n, rng):
        a, mu, si, sq, li, lq = self._parts
        A = si * (rng.noncentral_chisquare(mu, li, size=n) if li > 0 else rng.chisquare(mu, size=n))
        B = sq * (rng.noncentral_chisquare(mu, lq, size=n) if lq > 0 else rng.chisquare(mu, size=n))
        return (A + B) ** (2.0 / a) / self._K0


# =====================================================================================
# Fluctuating Two-Ray
# =====================================================================================


class FTRParams(Params):
    K: float = Field(ge=0.0, description="specular-to-diffuse power ratio")
    Delta: float = Field(ge=0.0, le=1.0, description="specular imbalance 2 V1 V2 / (V1^2 + V2^2)")
    m: float = Field(gt=0.0, description="Nakagami-m fluctuation of the specular components")


@register("fading", "ftr")
class FluctuatingTwoRay(_NumericFallbacks):
    """Fluctuating Two-Ray (FTR) fading [RJ17].

    h = sqrt(z) (V1 e^{j p1} + V2 e^{j p2}) + diffuse CN(0, s), z ~ Gamma(m, 1/m),
    s = 1/(1+K). Given z and the phase difference t, the power is Rician with specular
    power p = z K s (1 + Delta cos t). PDF and CDF average the Rician expressions over
    z (generalised Gauss-Laguerre, 48 nodes) and t (Gauss-Legendre on [0, pi], 48 nodes);
    the MGF averages over t only, since the z-average is closed:
      M(s) = E_t[ (1/(1 - s_d s)) (1 - p_t s / (m (1 - s_d s)))^(-m) ],  p_t = K s_d (1 + Delta cos t).
    Near zero: t = 0 (diversity order 1), a = (1/s) E_t[(1 + K (1 + Delta cos t)/m)^(-m)].
    Special cases: Delta = 0 -> Shadowed-Rician (K, m); Delta = 0, m -> inf -> Rice(K).
    Validity: the quadrature is accurate for m >= 0.3 and K <= 50 (tested ranges).
    """

    Params = FTRParams
    references: ClassVar[tuple[str, ...]] = ("[RJ17]",)

    @cached_property
    def _nodes(self):
        p = self.params
        K, D, m = float(p.K), float(p.Delta), float(p.m)  # type: ignore[attr-defined]
        sc = 1.0 / (1.0 + K)
        z, wz = nq.gamma_nodes(m, 48)
        u, wu = nq.legendre01(48)
        t = np.pi * u
        los = (z[:, None] * K * sc * (1 + D * np.cos(t))[None, :]).ravel()
        w = (wz[:, None] * wu[None, :]).ravel()
        return sc, los, w, K, D, m, t, wu

    def pdf(self, x):
        sc, los, w, *_ = self._nodes
        return _chunked(lambda xx: _rice_pdf(xx[:, None], los[None, :], sc) @ w, x, 512)

    def cdf(self, x):
        sc, los, w, *_ = self._nodes
        return _chunked(lambda xx: _rice_cdf(xx[:, None], los[None, :], sc) @ w, x, 512)

    def mgf(self, s):
        sc, _, _, K, D, m, t, wu = self._nodes
        s = _arr(s)[..., None]
        pt = K * sc * (1 + D * np.cos(t))
        d = 1 - sc * s
        return ((1 / d) * (1 - pt * s / (m * d)) ** (-m)) @ wu

    def near_zero(self):
        sc, _, _, K, D, m, t, wu = self._nodes
        return NearZero(a=float(((1 + K * (1 + D * np.cos(t)) / m) ** (-m)) @ wu / sc), t=0.0)

    def sample(self, n, rng):
        p = self.params
        K, D, m = float(p.K), float(p.Delta), float(p.m)  # type: ignore[attr-defined]
        sc = 1.0 / (1.0 + K)
        r = np.sqrt(max(1 - D * D, 0.0))
        v1, v2 = np.sqrt(K * sc * (1 + r) / 2), np.sqrt(K * sc * (1 - r) / 2)
        z = rng.gamma(m, 1.0 / m, size=n)
        spec = np.sqrt(z) * (v1 * np.exp(2j * np.pi * rng.random(n)) + v2 * np.exp(2j * np.pi * rng.random(n)))
        diff = np.sqrt(sc / 2) * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
        return np.abs(spec + diff) ** 2


# =====================================================================================
# Land-mobile satellite: Shadowed-Rician (Abdi) and Loo
# =====================================================================================


class SRParams(Params):
    K: float = Field(gt=0.0, description="average LOS-to-scattered power ratio Omega / (2 b0)")
    m: float = Field(gt=0.0, description="Nakagami-m parameter of the LOS amplitude")


@register("fading", "shadowed_rician")
class ShadowedRician(_NumericFallbacks):
    """Shadowed-Rician fading of Abdi et al. [Ab03].

    h = A e^{j phi} + CN(0, 2 b0), A Nakagami-m with E[A^2] = Omega; here 2 b0 = 1/(1+K),
    Omega = K/(1+K). With s = 2 b0:
      f(x) = (s m / (s m + Omega))^m (1/s) exp(-x/s) 1F1(m; 1; Omega x / (s (s m + Omega)))
      M(t) = (1 - s t)^(m-1) / (1 - s t - Omega t / m)^m                      [Ab03]
    CDF: Rician CDF averaged over the Gamma LOS power (generalised Gauss-Laguerre, 64 nodes).
    Near zero: a = (s m / (s m + Omega))^m / s, t = 0 => diversity order 1.
    Special cases: m -> inf -> Rice(K); m = 1 -> Rayleigh with power 1 (LOS is Rayleigh too).
    """

    Params = SRParams
    references: ClassVar[tuple[str, ...]] = ("[Ab03]",)

    @cached_property
    def _p(self):
        K, m = float(self.params.K), float(self.params.m)  # type: ignore[attr-defined]
        sc = 1.0 / (1 + K)
        return sc, K * sc, m

    def pdf(self, x):
        sc, om, m = self._p
        x = np.maximum(_arr(x), 0.0)
        z = om * x / (sc * (sc * m + om))
        # Kummer: 1F1(m;1;z) = e^z 1F1(1-m;1;-z) keeps the exponent bounded
        logc = m * np.log(sc * m / (sc * m + om)) - np.log(sc)
        return np.exp(logc - x * m / (sc * m + om)) * special.hyp1f1(1 - m, 1.0, -z)

    def cdf(self, x):
        sc, om, m = self._p
        g, w = nq.gamma_nodes(m, 64)
        los = om * g
        return _chunked(lambda xx: _rice_cdf(xx[:, None], los[None, :], sc) @ w, x, 2048)

    def mgf(self, t):
        sc, om, m = self._p
        t = _arr(t)
        return (1 - sc * t) ** (m - 1) / (1 - sc * t - om * t / m) ** m

    def near_zero(self):
        sc, om, m = self._p
        return NearZero(a=float((sc * m / (sc * m + om)) ** m / sc), t=0.0)

    def sample(self, n, rng):
        sc, om, m = self._p
        los = om * rng.gamma(m, 1.0 / m, size=n)
        h = np.sqrt(los) * np.exp(2j * np.pi * rng.random(n))
        h += np.sqrt(sc / 2) * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
        return np.abs(h) ** 2


class LooParams(Params):
    K: float = Field(gt=0.0, description="average LOS-to-scattered power ratio")
    sigma_db: float = Field(gt=0.0, le=12.0, description="std of the LOS amplitude in dB (Loo's d0 in dB)")


@register("fading", "loo")
class Loo(_NumericFallbacks):
    """Loo's land-mobile satellite model [Lo85]: lognormal LOS amplitude plus Rayleigh scatter.

    LOS power P = K s L with ln L ~ N(-s2/2, s2), s = 2 sigma_db ln(10)/20 (power std of an
    amplitude std of sigma_db dB), scattered power s_d = 1/(1+K).
    PDF, CDF and MGF average the Rician expressions over L with 48-node Gauss-Hermite.
    Near zero: t = 0, a = (1/s_d) E[exp(-P/s_d)].
    Mapping to Loo's (alpha, psi0, d0): d0 [dB] = sigma_db, b0 = s_d / 2,
    and the LOS mean power is K s_d.
    """

    Params = LooParams
    references: ClassVar[tuple[str, ...]] = ("[Lo85]",)

    @cached_property
    def _p(self):
        K, sdb = float(self.params.K), float(self.params.sigma_db)  # type: ignore[attr-defined]
        sc = 1.0 / (1 + K)
        sig = 2.0 * sdb * np.log(10) / 20.0
        L, w = nq.lognormal_nodes(sig, 48)
        return sc, K * sc * L, w, sig, K

    def pdf(self, x):
        sc, los, w, *_ = self._p
        return _chunked(lambda xx: _rice_pdf(xx[:, None], los[None, :], sc) @ w, x, 2048)

    def cdf(self, x):
        sc, los, w, *_ = self._p
        return _chunked(lambda xx: _rice_cdf(xx[:, None], los[None, :], sc) @ w, x, 2048)

    def mgf(self, t):
        sc, los, w, *_ = self._p
        t = _arr(t)[..., None]
        d = 1 - sc * t
        return (np.exp(los * t / d) / d) @ w

    def near_zero(self):
        sc, los, w, *_ = self._p
        return NearZero(a=float(np.exp(-los / sc) @ w / sc), t=0.0)

    def sample(self, n, rng):
        sc, _, _, sig, K = self._p
        L = np.exp(-0.5 * sig**2 + sig * rng.standard_normal(n))
        h = np.sqrt(K * sc * L) * np.exp(2j * np.pi * rng.random(n))
        h += np.sqrt(sc / 2) * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
        return np.abs(h) ** 2
