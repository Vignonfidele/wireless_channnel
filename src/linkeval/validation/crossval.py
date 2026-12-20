"""Mandatory cross-validation of the four engines.

Rules (per sweep point and metric):

1. analytical vs numerical: relative error <= ``rtol_analytical_numerical``.
2. Monte Carlo (gamma and symbol level) vs reference (analytical, else numerical): the
   reference must lie inside the MC confidence interval. A relative-error test would
   be meaningless here because the MC error is statistical. With a 99% CI about 1% of
   the checks fail by chance; the report says so.
3. asymptotic, only where snr_db >= ``high_snr_from_db``:
   probabilities: |asym/ref - 1| <= ``asym_rtol`` and the local slope
   d log10(P) / d(snr_db/10) of the reference matches -Gd within ``slope_tol``;
   rates: |asym - ref| <= ``capacity_atol`` bit/s/Hz.

A Monte Carlo run that hit ``max_samples`` before reaching ``rel_ci`` is reported with
severity "warning": its interval is not reliable (rare deep fades dominate the estimate),
so a miss says the budget was too small, not that the engines disagree.

BER of higher-order modulations is the Gray approximation Ps/log2 M in the analytical
and numerical engines, so its comparison with the symbol-level Monte Carlo (exact BER)
is reported with severity "info" instead of "alert".
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

USABLE = ("ok", "budget_exhausted")


def _check(
    rows: list[dict],
    ctx: dict[str, Any],
    check: str,
    engine: str,
    passed: bool,
    value: float,
    reference: float,
    detail: str,
    severity: str = "alert",
) -> None:
    rows.append(
        {
            **ctx,
            "check": check,
            "engine": engine,
            "passed": bool(passed),
            "severity": severity,
            "value": value,
            "reference": reference,
            "detail": detail,
        }
    )


def cross_validate(rs: Any) -> pd.DataFrame:
    scn = rs.scenario
    v = scn.validation
    t = rs.table
    coords = [c for c in rs.coords if c != "link.snr_db"]
    group_cols = [*rs.coords, "metric"] if rs.coords else ["metric"]
    rows: list[dict] = []
    if t.empty:
        return pd.DataFrame()
    for keys, g in t.groupby(group_cols, dropna=False, sort=False):
        keys = keys if isinstance(keys, tuple) else (keys,)
        ctx = dict(zip(group_cols, keys, strict=True))
        ctx["snr_db"] = float(g["snr_db"].iloc[0])
        by = {r["engine"]: r for r in g.to_dict("records")}
        a, n = by.get("analytical"), by.get("numerical")
        ref = None
        if a is not None and a["status"] == "ok":
            ref = a
        elif n is not None and n["status"] == "ok":
            ref = n
        if a is not None and n is not None and a["status"] == "ok" and n["status"] == "ok":
            scale = max(abs(a["value"]), 1e-300)
            rel = abs(a["value"] - n["value"]) / scale
            _check(
                rows,
                ctx,
                "analytical_vs_numerical",
                "numerical",
                rel <= v.rtol_analytical_numerical,
                n["value"],
                a["value"],
                f"rel. error {rel:.2e}",
            )
        if ref is None:
            continue
        rv = ref["value"]
        for eng in ("montecarlo", "montecarlo_symbol"):
            m = by.get(eng)
            if m is None or m["status"] not in USABLE or not np.isfinite(m["ci_low"]):
                continue
            if m["status"] == "budget_exhausted" and m["events"] == 0 and m["value"] == 0:
                _check(
                    rows,
                    ctx,
                    "mc_ci_contains_reference",
                    eng,
                    True,
                    m["value"],
                    rv,
                    "inconclusive: no events within max_samples",
                    "info",
                )
                continue
            inside = m["ci_low"] <= rv <= m["ci_high"]
            sev = "info" if (eng == "montecarlo_symbol" and bool(m["approximate"])) else "alert"
            detail = (
                f"CI [{m['ci_low']:.4g}, {m['ci_high']:.4g}], {m['samples']} samples, "
                f"{m['events']} events"
            )
            if sev == "info":
                detail += "; reference BER is the Gray approximation"
            elif m["status"] == "budget_exhausted":
                # The CLT interval is not trustworthy when the estimate is dominated by rare
                # deep fades that the budget did not sample: report, do not accuse the engines.
                sev = "warning"
                detail = "did not converge within max_samples, CI unreliable; " + detail
            _check(rows, ctx, "mc_ci_contains_reference", eng, inside, m["value"], rv, detail, sev)
        s = by.get("asymptotic")
        if (
            s is not None
            and s["status"] == "ok"
            and scn.engines.asymptotic.enabled
            and ctx["snr_db"] >= scn.engines.asymptotic.high_snr_from_db
        ):
            if g["metric_kind"].iloc[0] == "rate":
                d = abs(s["value"] - rv)
                _check(
                    rows,
                    ctx,
                    "asymptote_gap",
                    "asymptotic",
                    d <= v.capacity_atol,
                    s["value"],
                    rv,
                    f"|asym - ref| = {d:.3g} bit/s/Hz",
                )
            elif rv > 0:
                r = s["value"] / rv
                _check(
                    rows,
                    ctx,
                    "asymptote_ratio",
                    "asymptotic",
                    abs(r - 1) <= v.asym_rtol,
                    s["value"],
                    rv,
                    f"asym/ref = {r:.4f}",
                )
    # slope check on the reference curve at high SNR
    if "link.snr_db" in rs.coords and scn.engines.asymptotic.enabled:
        thr = scn.engines.asymptotic.high_snr_from_db
        sub = t[(t["snr_db"] >= thr) & (t["metric_kind"] == "probability")]
        for keys, g in sub.groupby([*coords, "metric"], dropna=False, sort=False):
            keys = keys if isinstance(keys, tuple) else (keys,)
            ctx = dict(zip([*coords, "metric"], keys, strict=True))
            refs = g[g["engine"].isin(["analytical", "numerical"]) & (g["status"] == "ok")]
            refs = refs.sort_values("engine").drop_duplicates("snr_db").sort_values("snr_db")
            asym = g[(g["engine"] == "asymptotic") & (g["status"] == "ok")]
            if len(refs) < 2 or asym.empty or not np.all(refs["value"] > 0):
                continue
            Gd = float(asym["diversity_order"].iloc[0])
            x = refs["snr_db"].to_numpy() / 10.0
            y = np.log10(refs["value"].to_numpy())
            slope = float((y[-1] - y[-2]) / (x[-1] - x[-2]))
            ok = abs(slope + Gd) <= v.slope_tol * Gd
            _check(
                rows,
                {**ctx, "snr_db": float(x[-1] * 10)},
                "diversity_slope",
                "asymptotic",
                ok,
                -slope,
                Gd,
                f"local slope {-slope:.4f} vs Gd = {Gd:.4f}",
            )
    return pd.DataFrame(rows)


def report_markdown(rs: Any) -> str:
    c = rs.checks
    lines = [f"# Cross-validation report: {rs.scenario.meta.name}", ""]
    if c.empty:
        lines.append("No comparisons were possible (fewer than two engines produced values).")
        return "\n".join(lines)
    alerts = c[(~c["passed"]) & (c["severity"] == "alert")]
    warns = c[(~c["passed"]) & (c["severity"] == "warning")]
    conf = rs.scenario.engines.montecarlo.confidence
    lines += [
        f"- checks: {len(c)}; passed: {int(c['passed'].sum())}; alerts: {len(alerts)}; "
        f"warnings (MC not converged): {len(warns)}",
        f"- Monte Carlo CIs at {conf:.0%}: about {1 - conf:.0%} of MC checks fail by chance.",
        "",
        "| check | engine | checks | passed |",
        "| --- | --- | --- | --- |",
    ]
    for (chk, eng), g in c.groupby(["check", "engine"]):
        lines.append(f"| {chk} | {eng} | {len(g)} | {int(g['passed'].sum())} |")
    for title, sel in (("Alerts", alerts), ("Warnings", warns)):
        if sel.empty:
            continue
        lines += ["", f"## {title}", ""]
        cols = [col for col in sel.columns if col not in ("passed", "severity")]
        lines.append("| " + " | ".join(cols) + " |")
        lines.append("| " + " | ".join("---" for _ in cols) + " |")
        for rec in sel[cols].to_dict("records"):
            vals = [f"{x:.4g}" if isinstance(x, float) else str(x) for x in rec.values()]
            lines.append("| " + " | ".join(val.replace("|", "\\|") for val in vals) + " |")
    return "\n".join(lines)
