"""Publication figures (IEEE single-column style)."""

from __future__ import annotations

from itertools import cycle
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

IEEE_RC: dict[str, Any] = {
    "figure.figsize": (3.5, 2.6),  # IEEE column width 3.5 in
    "font.family": "serif",
    "font.size": 8,
    "axes.labelsize": 8,
    "legend.fontsize": 6.5,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "lines.linewidth": 1.0,
    "lines.markersize": 3.5,
    "axes.grid": True,
    "grid.linewidth": 0.3,
    "grid.alpha": 0.6,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
    "pgf.rcfonts": False,
}

STYLE: dict[str, dict[str, Any]] = {
    "analytical": dict(linestyle="-", marker=None),
    "numerical": dict(linestyle="none", marker="x"),
    "montecarlo": dict(linestyle="none", marker="o", fillstyle="none"),
    "montecarlo_symbol": dict(linestyle="none", marker="s", fillstyle="none"),
    "asymptotic": dict(linestyle="--", marker=None),
}


def plot_metric(rs: Any, metric: str, ax=None):
    t = rs.table[
        (rs.table["metric"] == metric) & rs.table["status"].isin(["ok", "budget_exhausted"])
    ]
    others = [c for c in rs.coords if c != "link.snr_db"]
    ax = ax or plt.gca()
    groups = t.groupby(others, sort=True) if others else [((), t)]
    colors = cycle(plt.rcParams["axes.prop_cycle"].by_key()["color"])
    prob = t["metric_kind"].iloc[0] == "probability" if len(t) else True
    for keys, g in groups:
        keys = keys if isinstance(keys, tuple) else (keys,)
        color = next(colors)
        label_base = ", ".join(
            f"{k.split('.')[-1]}={v:g}" for k, v in zip(others, keys, strict=True)
        )
        for eng, sty in STYLE.items():
            e = g[g["engine"] == eng].sort_values("snr_db")
            if e.empty or (
                eng == "numerical"
                and (g["engine"] == "analytical").any()
                and (g[g["engine"] == "analytical"]["status"] == "ok").all()
            ):
                continue
            y = e["value"].to_numpy()
            if prob:
                y = np.where(y > 0, y, np.nan)
            lab = f"{label_base} {eng}".strip()
            if eng.startswith("montecarlo"):
                yerr = np.vstack([y - e["ci_low"].to_numpy(), e["ci_high"].to_numpy() - y])
                ax.errorbar(
                    e["snr_db"],
                    y,
                    yerr=np.abs(yerr),
                    color=color,
                    label=lab,
                    capsize=1.5,
                    elinewidth=0.5,
                    **sty,
                )
            else:
                ax.plot(e["snr_db"], y, color=color, label=lab, **sty)
    if prob:
        ax.set_yscale("log")
    ax.set_xlabel(r"average $E_s/N_0$ per branch [dB]")
    ax.set_ylabel(metric)
    ax.legend(ncol=1, frameon=False)
    return ax


def plot_all(rs: Any, out: Path, formats: list[str]) -> list[Path]:
    paths = []
    with plt.rc_context(IEEE_RC):  # type: ignore[arg-type]
        for m in rs.table["metric"].unique():
            fig, ax = plt.subplots()
            plot_metric(rs, m, ax)
            safe = "".join(ch if ch.isalnum() else "_" for ch in m)
            for fmt in formats:
                p = out / f"fig_{safe}.{fmt}"
                fig.savefig(p, backend="pgf" if fmt == "pgf" else None)
                paths.append(p)
            plt.close(fig)
    return paths
