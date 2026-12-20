"""Run a scenario: expand the sweep, evaluate every (point, metric, engine), cross-validate."""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from .. import __version__
from ..config import Scenario, expand
from ..core import registry
from ..core.distribution import SNRDistribution
from ..core.units import db2lin
from ..engines import build_engine
from ..metrics.standard import Ctx
from . import provenance
from .cache import Cache, key


@dataclass
class ResultSet:
    scenario: Scenario
    table: pd.DataFrame
    provenance: dict[str, Any]
    checks: pd.DataFrame = field(default_factory=pd.DataFrame)
    coords: list[str] = field(default_factory=list)

    @property
    def n_alerts(self) -> int:
        if self.checks.empty:
            return 0
        return int((~self.checks["passed"] & (self.checks["severity"] == "alert")).sum())

    def to_xarray(self):
        idx = [*self.coords, "metric", "engine"]
        df = self.table.set_index(idx)
        cols = ["value", "ci_low", "ci_high", "error", "diversity_order", "coding_gain"]
        ds = df[cols].to_xarray()
        ds.attrs["provenance"] = json.dumps(self.provenance, default=str)
        return ds


def _engine_plan(scn: Scenario, metric: Any) -> list[tuple[str, dict[str, Any]]]:
    e = scn.engines
    plan: list[tuple[str, dict[str, Any]]] = []
    if e.analytical.enabled:
        plan.append(("analytical", {}))
    if e.numerical.enabled:
        plan.append(("numerical", {"method": e.numerical.method, "rtol": e.numerical.rtol}))
    if e.montecarlo.enabled:
        mc = e.montecarlo.model_dump(exclude={"enabled", "level", "backend"})
        if e.montecarlo.level in ("gamma", "both"):
            plan.append(("montecarlo", mc))
        if e.montecarlo.level in ("symbol", "both") and getattr(metric, "quantity", None):
            plan.append(("montecarlo_symbol", mc))
    if e.asymptotic.enabled:
        plan.append(("asymptotic", {}))
    return plan


def _plugin_versions(scn: Scenario) -> dict[str, str]:
    v = {"fading": registry.get("fading", scn.channel.fading.model).version}
    if scn.transceiver.modulation:
        v["modulation"] = registry.get("modulation", scn.transceiver.modulation.model).version
    return v


def evaluate_point(
    point_cfg: dict[str, Any], coords: dict[str, float], cache_dir: str | None
) -> list[dict]:
    """Evaluate one sweep point. Top-level so it can run in a worker process."""
    scn = Scenario.model_validate(point_cfg)
    cache = Cache(cache_dir)
    fading = scn.channel.fading.build("fading")
    mod = scn.transceiver.modulation.build("modulation") if scn.transceiver.modulation else None
    dist = SNRDistribution(fading, float(db2lin(scn.link.snr_db)))
    canon = scn.model_dump(exclude={"output", "validation", "workers", "engines", "metrics"})
    versions = _plugin_versions(scn)
    rows = []
    for mref in scn.metrics:
        metric = mref.build()
        ctx = Ctx(dist, mod)
        approx = bool(getattr(metric, "approximate", lambda c: False)(ctx))
        for ename, opts in _engine_plan(scn, metric):
            k = key(
                {
                    "point": canon,
                    "metric": mref.model_dump(),
                    "engine": ename,
                    "opts": opts,
                    "versions": versions,
                    "metric_version": registry.get("metric", mref.name).version,
                    "pkg": __version__.rsplit(".", 1)[0],
                }
            )
            res = cache.get(k)
            if res is None:
                seed = np.random.SeedSequence([scn.meta.seed, int(k[:8], 16)])
                rng = np.random.default_rng(seed)
                res = build_engine(ename, **opts).evaluate(metric, ctx, rng)
                cache.put(k, res)
            rows.append(
                {
                    **coords,
                    "snr_db": scn.link.snr_db,
                    "metric": mref.key,
                    "metric_kind": metric.kind,
                    "engine": ename,
                    "approximate": approx,
                    "cache_key": k,
                    **res.to_dict(),
                }
            )
    return rows


def run(scn: Scenario, *, workers: int | None = None, use_cache: bool = True) -> ResultSet:
    from ..validation.crossval import cross_validate

    points = expand(scn)
    coords = list(points[0].coords) if points else []
    cache_dir = scn.output.cache_dir if use_cache else None
    workers = workers or scn.workers
    args = [(p.scenario.model_dump(), p.coords, cache_dir) for p in points]
    rows: list[dict] = []
    if workers > 1 and len(points) > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for r in ex.map(evaluate_point, *zip(*args, strict=True)):
                rows.extend(r)
    else:
        for a in args:
            rows.extend(evaluate_point(*a))
    table = pd.DataFrame(rows)
    rs = ResultSet(scn, table, provenance.collect(scn.model_dump(mode="json")), coords=coords)
    rs.checks = cross_validate(rs)
    return rs
