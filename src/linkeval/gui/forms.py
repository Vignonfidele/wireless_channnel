"""Turn the registry and the scenario schema into form descriptions.

Nothing here imports Streamlit, so the logic is testable and reusable by other front
ends. A :class:`FieldSpec` says which widget a parameter needs and its limits; the
widgets themselves are drawn in :mod:`.app`.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, get_args, get_origin

import annotated_types as at
import yaml

from ..config.loader import LIBRARY
from ..config.paths import set_path
from ..core import registry

Widget = Literal["float", "int", "bool", "select", "text"]


@dataclass(frozen=True)
class FieldSpec:
    name: str
    widget: Widget
    default: Any = None
    required: bool = False
    minimum: float | None = None
    maximum: float | None = None
    exclusive_min: bool = False
    exclusive_max: bool = False
    options: tuple[Any, ...] = ()
    help: str = ""
    optional: bool = False  # annotation allows None

    def clamp_hint(self) -> str:
        lo = (
            ""
            if self.minimum is None
            else f"{'>' if self.exclusive_min else '>='} {self.minimum:g}"
        )
        hi = (
            ""
            if self.maximum is None
            else f"{'<' if self.exclusive_max else '<='} {self.maximum:g}"
        )
        return ", ".join(s for s in (lo, hi) if s)


def _unwrap_optional(tp: Any) -> tuple[Any, bool]:
    args = get_args(tp)
    if args and type(None) in args:
        rest = [a for a in args if a is not type(None)]
        return (rest[0] if len(rest) == 1 else tp), True
    return tp, False


def field_specs(params_model: type) -> list[FieldSpec]:
    """Describe every field of a plugin ``Params`` model."""
    specs: list[FieldSpec] = []
    for name, f in params_model.model_fields.items():  # type: ignore[attr-defined]
        tp, optional = _unwrap_optional(f.annotation)
        lo = hi = None
        emin = emax = False
        for m in f.metadata:
            if isinstance(m, at.Ge):
                lo = float(m.ge)  # type: ignore[arg-type]
            elif isinstance(m, at.Gt):
                lo, emin = float(m.gt), True  # type: ignore[arg-type]
            elif isinstance(m, at.Le):
                hi = float(m.le)  # type: ignore[arg-type]
            elif isinstance(m, at.Lt):
                hi, emax = float(m.lt), True  # type: ignore[arg-type]
        default = None if f.is_required() else f.default
        if get_origin(tp) is Literal:
            widget: Widget = "select"
            options = tuple(get_args(tp))
        elif tp is bool:
            widget, options = "bool", ()
        elif tp is int:
            widget, options = "int", ()
        elif tp is float:
            widget, options = "float", ()
        else:
            widget, options = "text", ()
        specs.append(
            FieldSpec(
                name,
                widget,
                default,
                f.is_required(),
                lo,
                hi,
                emin,
                emax,
                options,
                f.description or "",
                optional,
            )
        )
    return specs


def plugin_specs(kind: str, name: str) -> list[FieldSpec]:
    info = registry.get(kind, name)
    return field_specs(info.cls.Params)  # type: ignore[attr-defined]


def plugin_doc(kind: str, name: str) -> str:
    info = registry.get(kind, name)
    doc = (info.cls.__doc__ or "").strip()
    refs = "; ".join(info.references)
    return doc + (f"\n\nReferences: {refs}" if refs else "")


def suggested_value(spec: FieldSpec) -> Any:
    """A valid starting value for a required parameter without default."""
    if spec.default is not None:
        return spec.default
    if spec.widget == "select":
        return spec.options[0]
    if spec.widget == "bool":
        return False
    if spec.optional:
        return None
    lo = spec.minimum if spec.minimum is not None else 0.0
    hi = spec.maximum
    val = lo + (1.0 if spec.exclusive_min or lo == 0 else 0.0)
    if hi is not None and val >= hi:
        val = (lo + hi) / 2
    return int(val) if spec.widget == "int" else float(val)


# ----------------------------------------------------------------------------------
# Scenario dictionaries
# ----------------------------------------------------------------------------------

DEFAULT_SCENARIO: dict[str, Any] = {
    "meta": {"name": "my_scenario", "seed": 1},
    "channel": {"fading": {"model": "rayleigh"}},
    "transceiver": {"modulation": {"model": "bpsk"}},
    "metrics": [{"name": "ber"}],
    "engines": {
        "analytical": {"enabled": True},
        "numerical": {"enabled": True, "method": "auto", "rtol": 1e-10},
        "montecarlo": {
            "enabled": True,
            "level": "both",
            "rel_ci": 0.05,
            "min_events": 100,
            "max_samples": 1_000_000,
            "confidence": 0.99,
        },
        "asymptotic": {"enabled": True, "high_snr_from_db": 30.0},
    },
    "sweep": {"mode": "product", "axes": {"link.snr_db": {"linspace": [0.0, 30.0, 7]}}},
}


def new_scenario() -> dict[str, Any]:
    return copy.deepcopy(DEFAULT_SCENARIO)


def library_files() -> list[Path]:
    if not LIBRARY.exists():
        return []
    return sorted(p for p in LIBRARY.rglob("*.yaml") if p.name != "base.yaml")


def to_yaml(cfg: dict[str, Any]) -> str:
    return yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True)


def from_yaml(text: str) -> dict[str, Any]:
    data = yaml.safe_load(text)
    if not isinstance(data, dict):
        raise ValueError("the YAML document must be a mapping")
    return data


def numeric_paths(cfg: dict[str, Any] | list[Any], prefix: str = "") -> list[str]:
    """Dotted paths of every numeric leaf (sweepable parameters)."""
    out: list[str] = []
    items: Any = cfg.items() if isinstance(cfg, dict) else enumerate(cfg)
    for k, v in items:
        p = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, bool):
            continue
        if isinstance(v, int | float):
            out.append(p)
        elif isinstance(v, dict | list) and not p.startswith(
            ("sweep", "engines", "validation", "output")
        ):
            out.extend(numeric_paths(v, p))
    return out


def ensure_snr(cfg: dict[str, Any]) -> dict[str, Any]:
    cfg = copy.deepcopy(cfg)
    cfg.setdefault("link", {}).setdefault("snr_db", 10.0)
    return cfg


def set_plugin(cfg: dict[str, Any], path: str, model: str, kind: str, key: str = "model") -> None:
    """Replace a plugin block, keeping parameters that the new plugin also accepts."""
    parts = path.split(".")
    node = cfg
    for p in parts[:-1]:
        node = node.setdefault(p, {})
    old = node.get(parts[-1]) or {}
    new: dict[str, Any] = {key: model}
    for spec in plugin_specs(kind, model):
        if spec.name in old:
            new[spec.name] = old[spec.name]
        elif spec.required:
            new[spec.name] = suggested_value(spec)
    node[parts[-1]] = new


def apply_value(cfg: dict[str, Any], path: str, value: Any) -> None:
    set_path(cfg, path, value)
