"""Load scenarios from YAML/JSON, resolve ``extends`` and expand sweeps."""

from __future__ import annotations

import copy
import itertools
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from .paths import set_path
from .schema import Scenario

LIBRARY = Path(__file__).resolve().parents[3] / "scenarios"


def _deep_merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _read(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    data = json.loads(text) if path.suffix == ".json" else yaml.safe_load(text)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: top level must be a mapping")
    return data


def _resolve(path: Path, seen: tuple[Path, ...] = ()) -> dict[str, Any]:
    path = path.resolve()
    if path in seen:
        raise ValueError(f"circular 'extends' chain: {' -> '.join(map(str, (*seen, path)))}")
    data = _read(path)
    parent = (data.get("meta") or {}).get("extends")
    if not parent:
        return data
    cand = [path.parent / parent, LIBRARY / parent]
    base_path = next((c for c in cand if c.exists()), None)
    if base_path is None:
        raise FileNotFoundError(f"{path}: extends {parent!r} not found (looked in {cand})")
    merged = _deep_merge(_resolve(base_path, (*seen, path)), data)
    merged["meta"].pop("extends", None)
    return merged


def load_dict(path: str | Path) -> dict[str, Any]:
    return _resolve(Path(path))


def load(path: str | Path) -> Scenario:
    return Scenario.model_validate(load_dict(path))


@dataclass(frozen=True)
class Point:
    index: int
    coords: dict[str, float]
    scenario: Scenario  # sweep removed, values substituted


def expand(scn: Scenario) -> list[Point]:
    """One fully-resolved Scenario per sweep point (validated again after substitution)."""
    base = scn.model_dump(exclude={"sweep"})
    if scn.sweep is None:
        return [Point(0, {}, Scenario.model_validate(base))]
    axes = scn.sweep.values()
    names = list(axes)
    combos = (
        zip(*axes.values(), strict=True)
        if scn.sweep.mode == "zip"
        else itertools.product(*axes.values())
    )
    points = []
    for i, combo in enumerate(combos):
        d = copy.deepcopy(base)
        for name, val in zip(names, combo, strict=True):
            set_path(d, name, val)
        points.append(Point(i, dict(zip(names, combo, strict=True)), Scenario.model_validate(d)))
    return points
