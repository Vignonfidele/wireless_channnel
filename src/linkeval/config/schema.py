"""Scenario schema (Pydantic v2).

Plugin blocks (``fading``, ``modulation``, metrics) are validated against the
``Params`` model of the plugin named in ``model``/``name``, looked up in the
registry. New plugins therefore become valid in YAML without editing this file.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ..core import registry


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PluginRef(BaseModel):
    """``{model: <registry name>, <param>: <value>, ...}``."""

    model_config = ConfigDict(extra="allow")
    model: str

    @property
    def params(self) -> dict[str, Any]:
        return dict(self.model_extra or {})

    def check(self, kind: str) -> None:
        info = registry.get(kind, self.model)
        info.cls.Params(**self.params)  # type: ignore[attr-defined]  # raises ValidationError with a clear message

    def build(self, kind: str) -> Any:
        return registry.create(kind, self.model, **self.params)


class Meta(_Strict):
    name: str
    description: str = ""
    seed: int = Field(0, ge=0)
    extends: str | None = None
    tags: list[str] = []


class Link(_Strict):
    mode: Literal["snr", "budget"] = "snr"
    snr_db: float = Field(10.0, description="average Es/N0 per branch [dB]")

    @model_validator(mode="after")
    def _phase(self) -> Link:
        if self.mode == "budget":
            raise ValueError("link.mode='budget' (link budget from geometry) arrives in Phase 3")
        return self


class FadingRef(PluginRef):
    @model_validator(mode="after")
    def _check(self) -> FadingRef:
        self.check("fading")
        return self


class Noise(_Strict):
    model: Literal["awgn"] = "awgn"


class Channel(_Strict):
    fading: FadingRef
    noise: Noise = Noise()


class ModulationRef(PluginRef):
    detection: Literal["coherent"] = "coherent"

    @property
    def params(self) -> dict[str, Any]:
        return {k: v for k, v in (self.model_extra or {}).items()}

    @model_validator(mode="after")
    def _check(self) -> ModulationRef:
        self.check("modulation")
        return self


class Receiver(_Strict):
    combining: Literal["none"] = "none"
    branches: int = Field(1, ge=1, le=1, description="diversity arrives in Phase 3")


class Transceiver(_Strict):
    modulation: ModulationRef | None = None
    receiver: Receiver = Receiver()


class MetricRef(BaseModel):
    model_config = ConfigDict(extra="allow")
    name: str

    @property
    def params(self) -> dict[str, Any]:
        return dict(self.model_extra or {})

    @model_validator(mode="after")
    def _check(self) -> MetricRef:
        info = registry.get("metric", self.name)
        info.cls.Params(**self.params)  # type: ignore[attr-defined]
        return self

    def build(self) -> Any:
        return registry.create("metric", self.name, **self.params)

    @property
    def key(self) -> str:
        """Stable label, e.g. ``outage[threshold_db=5]``."""
        if not self.params:
            return self.name
        inner = ",".join(f"{k}={v}" for k, v in sorted(self.params.items()))
        return f"{self.name}[{inner}]"


class EngineToggle(_Strict):
    enabled: bool = True


class NumericalCfg(EngineToggle):
    method: Literal["auto", "gauss_legendre", "gauss_chebyshev", "gauss_laguerre", "adaptive"] = (
        "auto"
    )
    rtol: float = Field(1e-10, gt=0, lt=1e-2)


class MonteCarloCfg(EngineToggle):
    level: Literal["gamma", "symbol", "both"] = "both"
    rel_ci: float = Field(0.05, gt=0, lt=1)
    min_events: int = Field(100, ge=1)
    max_samples: int = Field(10**7, ge=1000)
    batch: int = Field(10_000, ge=100)
    confidence: float = Field(0.99, gt=0.5, lt=1)
    backend: Literal["numpy", "cupy", "jax"] = "numpy"
    importance_sampling: bool = False

    @field_validator("backend")
    @classmethod
    def _phase(cls, v: str) -> str:
        if v != "numpy":
            raise ValueError("GPU backends (cupy, jax) arrive in Phase 4")
        return v


class AsymptoticCfg(EngineToggle):
    high_snr_from_db: float = 30.0


class Engines(_Strict):
    analytical: EngineToggle = EngineToggle()
    numerical: NumericalCfg = NumericalCfg()
    montecarlo: MonteCarloCfg = MonteCarloCfg()
    asymptotic: AsymptoticCfg = AsymptoticCfg()


class Linspace(_Strict):
    linspace: tuple[float, float, int]


class Logspace(_Strict):
    logspace: tuple[float, float, int]


AxisSpec = list[float] | Linspace | Logspace


class Sweep(_Strict):
    mode: Literal["product", "zip"] = "product"
    axes: dict[str, AxisSpec]

    def values(self) -> dict[str, list[float]]:
        import numpy as np

        out: dict[str, list[float]] = {}
        for path, spec in self.axes.items():
            if isinstance(spec, Linspace):
                a, b, n = spec.linspace
                out[path] = [float(v) for v in np.linspace(a, b, int(n))]
            elif isinstance(spec, Logspace):
                a, b, n = spec.logspace
                out[path] = [float(v) for v in np.logspace(a, b, int(n))]
            else:
                out[path] = [float(v) for v in spec]
        if self.mode == "zip":
            lens = {len(v) for v in out.values()}
            if len(lens) > 1:
                raise ValueError(f"zip sweep needs axes of equal length, got {sorted(lens)}")
        return out


class Validation(_Strict):
    rtol_analytical_numerical: float = 1e-6
    asym_rtol: float = 0.15
    slope_tol: float = 0.05
    capacity_atol: float = 0.05
    strict: bool = False


class Figures(_Strict):
    style: Literal["ieee"] = "ieee"
    format: list[Literal["pdf", "pgf", "png"]] = ["pdf"]
    enabled: bool = True


class Output(_Strict):
    dir: str = "results/{name}"
    formats: list[Literal["csv", "netcdf", "latex"]] = ["csv", "netcdf"]
    figures: Figures = Figures()
    cache_dir: str | None = ".linkeval_cache"


class Scenario(_Strict):
    meta: Meta
    link: Link = Link()
    channel: Channel
    transceiver: Transceiver = Transceiver()
    metrics: list[MetricRef] = Field(min_length=1)
    engines: Engines = Engines()
    sweep: Sweep | None = None
    validation: Validation = Validation()
    output: Output = Output()
    workers: int = Field(1, ge=1)

    @model_validator(mode="after")
    def _cross_checks(self) -> Scenario:
        for m in self.metrics:
            info = registry.get("metric", m.name)
            if getattr(info.cls, "needs_modulation", False) and self.transceiver.modulation is None:
                raise ValueError(f"metric {m.name!r} requires transceiver.modulation")
        keys = [m.key for m in self.metrics]
        if len(keys) != len(set(keys)):
            raise ValueError("duplicate metric entries")
        if self.sweep is not None:
            from .paths import get_path

            data = self.model_dump(exclude={"sweep"})
            for path in self.sweep.axes:
                try:
                    val = get_path(data, path)
                except (KeyError, IndexError, TypeError):
                    raise ValueError(
                        f"sweep path {path!r} does not exist in the scenario"
                    ) from None
                if isinstance(val, bool) or not isinstance(val, int | float):
                    raise ValueError(f"sweep path {path!r} must point to a numeric value")
        return self
