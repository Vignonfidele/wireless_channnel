"""The four computation engines.

All engines share one signature, ``evaluate(metric, ctx, rng) -> Result``, and never
raise for an unsupported combination: they return a ``Result`` whose ``status`` is
``not_applicable`` (or ``failed`` with the exception text).
"""

from __future__ import annotations

import time
import traceback
from abc import ABC, abstractmethod
from typing import Any

import numpy as np
from scipy import stats

from ..core.interfaces import Metric, NotAvailable, Result

ENGINE_NAMES = ("analytical", "numerical", "montecarlo", "montecarlo_symbol", "asymptotic")


class Engine(ABC):
    name: str = ""

    def __init__(self, **options: Any) -> None:
        self.options = options

    def evaluate(self, metric: Metric, ctx: Any, rng: np.random.Generator) -> Result:
        t0 = time.perf_counter()
        try:
            res = self._run(metric, ctx, rng)
        except NotAvailable as exc:
            res = Result.na(f"not available: {exc}")
        except Exception as exc:  # report, never crash a sweep
            res = Result(
                status="failed",
                note=f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=3)}",
            )
        if res.status == "ok" and not np.isfinite(res.value):
            res.status, res.note = "failed", f"non-finite value; {res.note}"
        res.seconds = time.perf_counter() - t0
        return res

    @abstractmethod
    def _run(self, metric: Metric, ctx: Any, rng: np.random.Generator) -> Result: ...


class AnalyticalEngine(Engine):
    name = "analytical"

    def _run(self, metric, ctx, rng):
        if not hasattr(metric, "analytical"):
            raise NotAvailable("metric has no analytical path")
        return metric.analytical(ctx)


class NumericalEngine(Engine):
    name = "numerical"

    def _run(self, metric, ctx, rng):
        from dataclasses import replace

        return metric.numerical(replace(ctx, options={**ctx.options, **self.options}))


class AsymptoticEngine(Engine):
    name = "asymptotic"

    def _run(self, metric, ctx, rng):
        return metric.asymptotic(ctx)


def _z(confidence: float) -> float:
    return float(stats.norm.ppf(0.5 + confidence / 2.0))


def wilson(k: int, n: int, confidence: float) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion (Wilson, JASA 1927)."""
    if n == 0:
        return 0.0, 1.0
    z = _z(confidence)
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, centre - half), min(1.0, centre + half)


class _MCBase(Engine):
    def _opt(self, key: str, default: Any) -> Any:
        return self.options.get(key, default)

    def _batches(self):
        n = int(self._opt("batch", 10_000))
        n_max = int(self._opt("max_samples", 10**7))
        done = 0
        while done < n_max:
            b = min(n, n_max - done)
            yield b
            done += b
            n = min(2 * n, 1_000_000)


class MonteCarloEngine(_MCBase):
    """Monte Carlo on the instantaneous SNR (fast; validates the integrals).

    Stops when the CI half-width is below ``rel_ci`` times the estimate **and** at least
    ``min_events`` events were observed (indicator and quantile estimators), or when
    ``max_samples`` is reached (status ``budget_exhausted``).
    Importance sampling (outage only): X is drawn from the same family scaled by
    s = min(1, 2 x_th) and re-weighted by f(x) / (f(x/s)/s); requires a PDF.
    """

    name = "montecarlo"

    def _run(self, metric, ctx, rng):
        k = metric.mc_kernel(ctx)
        conf = float(self._opt("confidence", 0.99))
        rel = float(self._opt("rel_ci", 0.05))
        min_ev = int(self._opt("min_events", 100))
        if ctx.dist.deterministic and k.kind != "quantile":
            v = k.func(np.array([ctx.gbar]))
            return Result(
                value=float(np.mean(v)),
                error=0.0,
                ci_low=float(np.mean(v)),
                ci_high=float(np.mean(v)),
                samples=1,
                note="deterministic SNR",
            )
        if k.kind == "mean":
            return self._mean(k, ctx, rng, conf, rel)
        if k.kind == "indicator":
            use_is = (
                bool(self._opt("importance_sampling", False))
                and k.x_threshold is not None
                and k.x_threshold < 0.5
            )
            return (
                self._indicator_is(k, ctx, rng, conf, rel, min_ev)
                if use_is
                else self._indicator(k, ctx, rng, conf, rel, min_ev)
            )
        return self._quantile(k, ctx, rng, conf, rel, min_ev)

    def _mean(self, k, ctx, rng, conf, rel):
        z = _z(conf)
        s = s2 = 0.0
        n = 0
        for b in self._batches():
            v = k.func(ctx.dist.sample(b, rng))
            s += float(v.sum())
            s2 += float((v * v).sum())
            n += b
            m = s / n
            var = max(s2 / n - m * m, 0.0) * n / max(n - 1, 1)
            hw = z * np.sqrt(var / n)
            if n >= 10_000 and m != 0 and hw <= rel * abs(m):
                return Result(value=m, error=hw, ci_low=m - hw, ci_high=m + hw, samples=n)
        return Result(
            value=m,
            error=hw,
            ci_low=m - hw,
            ci_high=m + hw,
            samples=n,
            status="budget_exhausted",
            note="max_samples reached before rel_ci",
        )

    def _indicator(self, k, ctx, rng, conf, rel, min_ev):
        ev = n = 0
        for b in self._batches():
            ev += int(np.count_nonzero(k.func(ctx.dist.sample(b, rng))))
            n += b
            p = ev / n
            lo, hi = wilson(ev, n, conf)
            if ev >= min_ev and (hi - lo) / 2 <= rel * p:
                return Result(
                    value=p, error=(hi - lo) / 2, ci_low=lo, ci_high=hi, samples=n, events=ev
                )
        return Result(
            value=p,
            error=(hi - lo) / 2,
            ci_low=lo,
            ci_high=hi,
            samples=n,
            events=ev,
            status="budget_exhausted",
            note=f"max_samples reached with {ev} events; consider importance_sampling",
        )

    def _indicator_is(self, k, ctx, rng, conf, rel, min_ev):
        f = ctx.fading
        xth = k.x_threshold
        scale = min(1.0, 2.0 * xth)
        f.pdf(np.array([0.5]))  # raises NotAvailable early if no PDF
        z = _z(conf)
        s = s2 = 0.0
        n = ev = 0
        for b in self._batches():
            x = scale * f.sample(b, rng)
            hit = x < xth
            w = np.zeros(b)
            xh = x[hit]
            w[hit] = f.pdf(xh) / (f.pdf(xh / scale) / scale)
            s += float(w.sum())
            s2 += float((w * w).sum())
            n += b
            ev += int(hit.sum())
            m = s / n
            hw = z * np.sqrt(max(s2 / n - m * m, 0.0) / n)
            if ev >= min_ev and m > 0 and hw <= rel * m:
                return Result(
                    value=m,
                    error=hw,
                    ci_low=m - hw,
                    ci_high=m + hw,
                    samples=n,
                    events=ev,
                    note=f"importance sampling, scale={scale:.3g}",
                )
        return Result(
            value=m,
            error=hw,
            ci_low=m - hw,
            ci_high=m + hw,
            samples=n,
            events=ev,
            status="budget_exhausted",
            note=f"importance sampling, scale={scale:.3g}",
        )

    def _quantile(self, k, ctx, rng, conf, rel, min_ev):
        alpha = 1 - conf
        chunks: list[np.ndarray] = []
        n = 0
        cap = min(int(self._opt("max_samples", 10**7)), 2 * 10**7)
        for b in self._batches():
            if n >= cap:
                break
            chunks.append(ctx.dist.sample(b, rng))
            n += b
            ev = int(k.q * n)
            if ev < min_ev:
                continue
            x = np.sort(np.concatenate(chunks))
            chunks = [x]
            i_lo = int(stats.binom.ppf(alpha / 2, n, k.q))
            i_hi = min(int(stats.binom.ppf(1 - alpha / 2, n, k.q)), n - 1)
            est = k.post(float(np.quantile(x, k.q)))
            lo, hi = k.post(float(x[max(i_lo - 1, 0)])), k.post(float(x[i_hi]))
            if (hi - lo) / 2 <= rel * abs(est):
                return Result(
                    value=est,
                    error=(hi - lo) / 2,
                    ci_low=lo,
                    ci_high=hi,
                    samples=n,
                    events=ev,
                    note="empirical quantile, order-statistic CI",
                )
        x = np.sort(np.concatenate(chunks))
        est = k.post(float(np.quantile(x, k.q)))
        return Result(
            value=est,
            samples=n,
            events=int(k.q * n),
            status="budget_exhausted",
            note="max_samples reached before rel_ci",
        )


_POPCOUNT = np.array([bin(i).count("1") for i in range(1 << 12)], dtype=np.int64)


class SymbolMonteCarloEngine(_MCBase):
    """Waveform-level Monte Carlo: modulate, apply h and AWGN, detect, count errors.

    Validates the conditional error expressions themselves. Es = 1, N0 = 1 / gbar,
    coherent detection with perfect CSI (r = y / h, then the modulation's ML slicer).
    The bit-error CI treats bits as independent, which slightly understates the width
    for M > 2 (bits in one symbol are correlated).
    """

    name = "montecarlo_symbol"

    def _run(self, metric, ctx, rng):
        quantity = getattr(metric, "quantity", None)
        if quantity not in ("ber", "ser") or ctx.modulation is None:
            raise NotAvailable("symbol-level Monte Carlo applies to BER/SER only")
        mod = ctx.modulation
        const, labels = mod.constellation(), mod.labels()
        kbits = mod.bits_per_symbol
        n0 = 1.0 / ctx.gbar
        conf = float(self._opt("confidence", 0.99))
        rel = float(self._opt("rel_ci", 0.05))
        min_ev = int(self._opt("min_events", 100))
        ev = trials = nsym = 0
        for b in self._batches():
            idx = rng.integers(0, mod.order, size=b)
            h = ctx.fading.complex_gain(b, rng)
            noise = np.sqrt(n0 / 2) * (rng.standard_normal(b) + 1j * rng.standard_normal(b))
            y = h * const[idx] + noise
            idx_hat = mod.detect(y / h)
            if quantity == "ser":
                ev += int(np.count_nonzero(idx_hat != idx))
                trials += b
            else:
                ev += int(_POPCOUNT[labels[idx] ^ labels[idx_hat]].sum())
                trials += b * kbits
            nsym += b
            p = ev / trials
            lo, hi = wilson(ev, trials, conf)
            if ev >= min_ev and (hi - lo) / 2 <= rel * p:
                return Result(
                    value=p, error=(hi - lo) / 2, ci_low=lo, ci_high=hi, samples=nsym, events=ev
                )
        return Result(
            value=p,
            error=(hi - lo) / 2,
            ci_low=lo,
            ci_high=hi,
            samples=nsym,
            events=ev,
            status="budget_exhausted",
            note=f"max_samples reached with {ev} error events",
        )


def build_engine(name: str, **options: Any) -> Engine:
    cls: type[Engine] = {
        "analytical": AnalyticalEngine,
        "numerical": NumericalEngine,
        "montecarlo": MonteCarloEngine,
        "montecarlo_symbol": SymbolMonteCarloEngine,
        "asymptotic": AsymptoticEngine,
    }[name]  # type: ignore[type-abstract]
    return cls(**options)
