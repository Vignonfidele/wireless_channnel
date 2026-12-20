"""Phase 2 metrics: BER, SER, outage probability, ergodic and outage capacity.

Each metric implements the four computation paths. The engines in
:mod:`linkeval.engines` only add timing, caching and error handling.

References
----------
[SA05] M. K. Simon and M.-S. Alouini, *Digital Communication over Fading Channels*,
       2nd ed., Wiley, 2005, Ch. 5 and 9 (MGF approach).
[Go05] A. Goldsmith, *Wireless Communications*, Cambridge Univ. Press, 2005, Ch. 4.
[WG03] Z. Wang and G. B. Giannakis, IEEE Trans. Commun., 51(8), 2003 (asymptotics).
[LTV05] A. Lozano, A. M. Tulino and S. Verdu, "High-SNR power offset in multiantenna
        communication," IEEE Trans. Inf. Theory, 51(12), 2005 (capacity asymptote).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, ClassVar, Literal

import numpy as np
from pydantic import Field, model_validator
from scipy import integrate, optimize, special

from ..core.distribution import SNRDistribution
from ..core.interfaces import Metric, Modulation, NotAvailable, Params, Result
from ..core.registry import register
from ..core.units import db2lin, rate_to_threshold
from ..engines import closed_forms as cf
from ..engines import quadrature as quad
from ..transceiver.modulation.craig import conditional_error, craig_integral


@dataclass
class Ctx:
    """Everything a metric needs to evaluate one sweep point."""

    dist: SNRDistribution
    modulation: Modulation | None = None
    options: dict[str, Any] = field(default_factory=dict)

    @property
    def fading(self):
        return self.dist.fading

    @property
    def gbar(self) -> float:
        return self.dist.gamma_bar


@dataclass
class MCKernel:
    """How the gamma-level Monte Carlo engine estimates the metric.

    kind = "mean": E[func(gamma)], CLT confidence interval.
    kind = "indicator": P[func(gamma) is True], Wilson interval, counts events.
    kind = "quantile": the ``q``-quantile of gamma, mapped through ``post``.
    """

    kind: Literal["mean", "indicator", "quantile"]
    func: Callable[[np.ndarray], np.ndarray] | None = None
    q: float = 0.0
    post: Callable[[float], float] = lambda v: v
    #: threshold on X = gamma / gbar, used to bias the sampler (importance sampling)
    x_threshold: float | None = None


# =====================================================================================
# Error probability (BER / SER) via Craig's form
# =====================================================================================


class ErrorRate(Metric):
    needs_modulation: ClassVar[bool] = True
    quantity: ClassVar[str] = "ser"
    references: ClassVar[tuple[str, ...]] = ("[SA05] Ch. 5, 9", "[WG03]")

    def _terms(self, ctx: Ctx):
        if ctx.modulation is None:
            raise NotAvailable(f"{self.plugin_name} requires a modulation")
        return ctx.modulation.craig_terms(self.quantity)

    def approximate(self, ctx: Ctx) -> bool:
        return self.quantity == "ber" and not (ctx.modulation and ctx.modulation.ber_is_exact())

    # --- analytical -----------------------------------------------------------------
    def analytical(self, ctx: Ctx) -> Result:
        entry = cf.lookup("craig", ctx.fading.plugin_name)
        if entry is None:
            return Result.na(f"no closed form for {self.plugin_name} in {ctx.fading.plugin_name}")
        fn, ref = entry
        total = 0.0
        try:
            for t in self._terms(ctx):
                total += t.c * fn(ctx.fading, ctx.gbar, g=t.g, theta=t.theta_max)
        except cf.NoClosedForm as exc:
            return Result.na(str(exc))
        note = ref + ("; BER = Gray approximation Ps/log2 M" if self.approximate(ctx) else "")
        return Result(value=total, error=0.0, note=note)

    # --- numerical (MGF approach, [SA05] Ch. 9) -------------------------------------
    def numerical(self, ctx: Ctx) -> Result:
        rtol = float(ctx.options.get("rtol", 1e-10))
        method = ctx.options.get("method", "auto")
        terms = self._terms(ctx)
        if ctx.dist.deterministic:
            v = float(sum(t.c * craig_integral(t.g * ctx.gbar, t.theta_max, n=512) for t in terms))
            return Result(value=v, error=0.0, note="AWGN: Craig integral, 512-node Gauss-Legendre")
        try:
            total, err, used = 0.0, 0.0, []
            for t in terms:

                def integrand(th: np.ndarray, t=t) -> np.ndarray:
                    s2 = np.sin(th) ** 2
                    with np.errstate(divide="ignore", over="ignore"):
                        s = np.where(s2 > 0, -t.g / np.maximum(s2, 1e-300), -np.inf)
                        val = ctx.dist.mgf(s)
                    return np.where(np.isfinite(val), val, 0.0) / np.pi

                if method in ("auto", "gauss_legendre"):
                    v, e, info = quad.gauss_legendre(integrand, 0.0, t.theta_max, rtol)
                elif method == "gauss_chebyshev":
                    v, e, info = quad.gauss_chebyshev(integrand, 0.0, t.theta_max, rtol)
                else:
                    v, e, info = quad.adaptive(integrand, 0.0, t.theta_max, rtol)
                total += t.c * v
                err += abs(t.c) * e
                used.append(f"{info.method}[{info.nodes}]" + ("*fallback" if info.fallback else ""))
            return Result(value=total, error=err, note="MGF/Craig: " + ", ".join(used))
        except NotAvailable:
            pass
        # Fallback: average the conditional error over the PDF
        f = ctx.fading

        def h(x: np.ndarray) -> np.ndarray:
            return conditional_error(terms, ctx.gbar * x) * f.pdf(x)

        v, e, info = quad.adaptive(h, 0.0, np.inf, rtol)
        return Result(value=v, error=e, note=f"PDF average: {info.method}")

    # --- Monte Carlo ----------------------------------------------------------------
    def mc_kernel(self, ctx: Ctx) -> MCKernel:
        terms = self._terms(ctx)
        return MCKernel("mean", func=lambda g: conditional_error(terms, g))

    # --- asymptotic ([WG03]) --------------------------------------------------------
    def asymptotic(self, ctx: Ctx) -> Result:
        nz = ctx.dist.near_zero()  # may raise NotAvailable
        t_ = nz.t
        # int_0^inf u^t * (1/pi) int_0^th exp(-g u / sin^2) dth du
        #   = Gamma(t+1) / (pi g^{t+1}) int_0^th sin^{2(t+1)}(th) dth
        coeff = 0.0
        for term in self._terms(ctx):
            s, _ = integrate.quad(lambda th: np.sin(th) ** (2 * (t_ + 1)), 0.0, term.theta_max)
            coeff += term.c * special.gamma(t_ + 1) / (np.pi * term.g ** (t_ + 1)) * s
        Gd = t_ + 1.0
        Gc = (nz.a * coeff) ** (-1.0 / Gd)
        val = (Gc * ctx.gbar) ** (-Gd)
        return Result(
            value=float(val),
            diversity_order=Gd,
            coding_gain=float(Gc),
            note="P ~ (Gc gbar)^-Gd [WG03]; valid as gbar -> inf",
        )


@register("metric", "ser")
class SER(ErrorRate):
    """Average symbol error probability."""

    quantity: ClassVar[str] = "ser"


@register("metric", "ber")
class BER(ErrorRate):
    """Average bit error probability (Gray mapping)."""

    quantity: ClassVar[str] = "ber"


# =====================================================================================
# Outage probability
# =====================================================================================


class OutageParams(Params):
    threshold_db: float | None = Field(None, description="SNR threshold gamma_th [dB]")
    rate: float | None = Field(
        None, gt=0, description="target rate R [bit/s/Hz]; gamma_th = 2^R - 1"
    )

    @model_validator(mode="after")
    def _one_of(self) -> OutageParams:
        if (self.threshold_db is None) == (self.rate is None):
            raise ValueError("outage needs exactly one of 'threshold_db' or 'rate'")
        return self

    @property
    def gamma_th(self) -> float:
        if self.rate is not None:
            return rate_to_threshold(self.rate)
        return float(db2lin(self.threshold_db))


@register("metric", "outage")
class Outage(Metric):
    """P_out = P[gamma < gamma_th] = F_gamma(gamma_th)   [Go05] Ch. 4."""

    Params = OutageParams
    references: ClassVar[tuple[str, ...]] = ("[Go05] Ch. 4", "[WG03]")

    @property
    def gth(self) -> float:
        return self.params.gamma_th  # type: ignore[attr-defined]

    def analytical(self, ctx: Ctx) -> Result:
        entry = cf.lookup("outage", ctx.fading.plugin_name)
        if entry is None:
            return Result.na(f"no closed-form CDF for {ctx.fading.plugin_name}")
        fn, ref = entry
        return Result(value=fn(ctx.fading, ctx.gbar, gth=self.gth), error=0.0, note=ref)

    def numerical(self, ctx: Ctx) -> Result:
        """int_0^{x_th} f_X(x) dx with x = x_th v^2 (removes the x^{t} singularity, t >= -1/2)."""
        xth = self.gth / ctx.gbar
        if ctx.dist.deterministic:
            return Result(value=float(xth > 1.0), error=0.0, note="deterministic SNR")
        f = ctx.fading
        rtol = float(ctx.options.get("rtol", 1e-10))

        def h(v: np.ndarray) -> np.ndarray:
            return f.pdf(xth * v * v) * 2.0 * xth * v

        v, e, info = quad.gauss_legendre(h, 0.0, 1.0, rtol)
        return Result(
            value=min(v, 1.0),
            error=e,
            note=f"PDF integral: {info.method}[{info.nodes}]"
            + (" fallback" if info.fallback else ""),
        )

    def mc_kernel(self, ctx: Ctx) -> MCKernel:
        gth = self.gth
        return MCKernel("indicator", func=lambda g: g < gth, x_threshold=gth / ctx.gbar)

    def asymptotic(self, ctx: Ctx) -> Result:
        nz = ctx.dist.near_zero()
        Gd = nz.t + 1.0
        xth = self.gth / ctx.gbar
        val = nz.a * xth**Gd / Gd
        Gc = (Gd / nz.a) ** (1.0 / Gd) / self.gth
        return Result(
            value=float(val),
            diversity_order=Gd,
            coding_gain=float(Gc),
            note="P_out ~ a x_th^(t+1)/(t+1) [WG03]; valid as gbar -> inf",
        )


# =====================================================================================
# Ergodic capacity
# =====================================================================================


@register("metric", "ergodic_capacity")
class ErgodicCapacity(Metric):
    """C = E[log2(1 + gamma)] in bit/s/Hz, CSI at the receiver only ([Go05] Ch. 4)."""

    kind: ClassVar[str] = "rate"
    references: ClassVar[tuple[str, ...]] = ("[Go05] Ch. 4", "[AG99]", "[LTV05]")

    def analytical(self, ctx: Ctx) -> Result:
        entry = cf.lookup("ergodic_capacity", ctx.fading.plugin_name)
        if entry is None:
            return Result.na(f"no closed form for capacity in {ctx.fading.plugin_name}")
        fn, ref = entry
        try:
            return Result(value=fn(ctx.fading, ctx.gbar), error=0.0, note=ref)
        except cf.NoClosedForm as exc:
            return Result.na(str(exc))

    def numerical(self, ctx: Ctx) -> Result:
        """C = (1/ln 2) int_0^inf gbar (1 - F_X(x)) / (1 + gbar x) dx (integration by parts)."""
        g = ctx.gbar
        if ctx.dist.deterministic:
            return Result(value=float(np.log2(1 + g)), error=0.0, note="deterministic SNR")
        rtol = float(ctx.options.get("rtol", 1e-10))
        f = ctx.fading
        if ctx.options.get("method") == "gauss_laguerre":
            v, e, info = quad.gauss_laguerre(lambda x: np.log2(1 + g * x) * f.pdf(x), rtol)
            return Result(value=v, error=e, note=f"{info.method}[{info.nodes}]")

        def h(x: np.ndarray) -> np.ndarray:
            return g * (1.0 - f.cdf(x)) / (1.0 + g * x) / np.log(2.0)

        v, e, info = quad.adaptive(h, 0.0, np.inf, rtol)
        return Result(value=v, error=e, note="CCDF integral: adaptive")

    def mc_kernel(self, ctx: Ctx) -> MCKernel:
        return MCKernel("mean", func=lambda gm: np.log2(1.0 + gm))

    def asymptotic(self, ctx: Ctx) -> Result:
        """C ~ log2(gbar) + E[log2 X]: slope 1 bit per 3 dB, offset -E[log2 X] (see [LTV05])."""
        ml = ctx.fading.mean_log()
        val = np.log2(ctx.gbar) + ml / np.log(2.0)
        return Result(
            value=float(val), note=f"high-SNR offset L_inf = {-ml / np.log(2):.4f} bit [LTV05]"
        )


# =====================================================================================
# Outage capacity
# =====================================================================================


class OCapParams(Params):
    epsilon: float = Field(gt=0.0, lt=1.0, description="outage probability target")


@register("metric", "outage_capacity")
class OutageCapacity(Metric):
    """C_eps = log2(1 + F_gamma^{-1}(eps)) [bit/s/Hz]   [Go05] Ch. 4."""

    Params = OCapParams
    kind: ClassVar[str] = "rate"
    references: ClassVar[tuple[str, ...]] = ("[Go05] Ch. 4", "[WG03]")

    @property
    def eps(self) -> float:
        return float(self.params.epsilon)  # type: ignore[attr-defined]

    def analytical(self, ctx: Ctx) -> Result:
        entry = cf.lookup("outage_capacity", ctx.fading.plugin_name)
        if entry is None:
            return Result.na(f"no closed-form inverse CDF for {ctx.fading.plugin_name}")
        fn, ref = entry
        return Result(value=fn(ctx.fading, ctx.gbar, eps=self.eps), error=0.0, note=ref)

    def numerical(self, ctx: Ctx) -> Result:
        """Solve F_X(x) = eps with Brent's method on the CDF (independent of any ppf)."""
        if ctx.dist.deterministic:
            return Result(value=float(np.log2(1 + ctx.gbar)), error=0.0, note="deterministic SNR")
        F = ctx.fading.cdf
        hi = 1.0
        while float(F(hi)) < self.eps:
            hi *= 2.0
        lo = hi
        while float(F(lo)) > self.eps and lo > 1e-300:
            lo /= 2.0 if lo > 1e-6 else 1e3
        x, r = optimize.brentq(
            lambda x: float(F(x)) - self.eps, lo, hi, xtol=1e-300, rtol=1e-14, full_output=True
        )
        val = float(np.log2(1 + ctx.gbar * x))
        return Result(
            value=val, error=1e-12 * abs(val), note=f"Brent root of CDF ({r.iterations} it)"
        )

    def mc_kernel(self, ctx: Ctx) -> MCKernel:
        return MCKernel("quantile", q=self.eps, post=lambda gq: float(np.log2(1 + gq)))

    def asymptotic(self, ctx: Ctx) -> Result:
        """Small-outage expansion: F_X(x) ~ a x^{t+1}/(t+1)  =>  x_eps ~ (eps (t+1) / a)^{1/(t+1)}.

        C_eps ~ log2(1 + gbar x_eps); valid for eps -> 0 at any gbar [WG03]. The diversity
        order sets how fast the rate falls as eps -> 0 (C_eps grows like log2(eps)/Gd).
        """
        nz = ctx.dist.near_zero()
        Gd = nz.t + 1.0
        x_eps = (self.eps * Gd / nz.a) ** (1.0 / Gd)
        return Result(
            value=float(np.log2(1.0 + ctx.gbar * x_eps)),
            diversity_order=Gd,
            note="small-eps expansion of the CDF [WG03]",
        )
