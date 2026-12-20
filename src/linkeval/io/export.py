"""Write a ResultSet to disk: CSV (long format), NetCDF/HDF5, LaTeX, figures, provenance."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from ..validation.crossval import report_markdown


def latex_table(rs: Any, metric: str, engine: str = "analytical") -> str:
    """booktabs table of one metric: rows = sweep points, columns = engines."""
    t = rs.table[rs.table["metric"] == metric]
    idx = rs.coords or ["snr_db"]
    piv = t.pivot_table(index=idx, columns="engine", values="value", aggfunc="first")
    return piv.to_latex(
        float_format=lambda v: f"{v:.4e}",
        na_rep="--",
        caption=f"{metric} ({rs.scenario.meta.name})",
        label=f"tab:{metric}",
    )


def save(rs: Any, out_dir: str | Path | None = None) -> Path:
    scn = rs.scenario
    out = Path(out_dir or scn.output.dir.format(name=scn.meta.name))
    out.mkdir(parents=True, exist_ok=True)
    fmts = scn.output.formats
    table = rs.table.drop(columns=["cache_key"])
    if "csv" in fmts:
        table.to_csv(out / "results.csv", index=False)
        if not rs.checks.empty:
            rs.checks.to_csv(out / "crossval.csv", index=False)
    if "netcdf" in fmts:
        rs.to_xarray().to_netcdf(out / "results.nc", engine="h5netcdf")
    if "latex" in fmts:
        for m in table["metric"].unique():
            safe = "".join(ch if ch.isalnum() else "_" for ch in m)
            (out / f"table_{safe}.tex").write_text(latex_table(rs, m))
    (out / "provenance.json").write_text(json.dumps(rs.provenance, indent=2, default=str))
    (out / "crossval.md").write_text(report_markdown(rs))
    if scn.output.figures.enabled and "link.snr_db" in rs.coords:
        from ..plotting import plot_all

        plot_all(rs, out, scn.output.figures.format)
    return out


def load_csv(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path)
