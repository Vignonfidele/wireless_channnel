"""Form generation from plugin ``Params`` models."""

from __future__ import annotations

import pytest

from linkeval.config import Scenario
from linkeval.core import registry
from linkeval.gui import forms


def _spec(kind: str, name: str, field: str) -> forms.FieldSpec:
    return {s.name: s for s in forms.plugin_specs(kind, name)}[field]


def test_bounds_are_read_from_annotations() -> None:
    m = _spec("fading", "nakagami", "m")
    assert m.widget == "float" and m.minimum == 0.5 and not m.exclusive_min
    k = _spec("fading", "rice", "K")
    assert k.minimum == 0.0


def test_every_registered_plugin_has_a_valid_suggestion() -> None:
    for info in registry.all_plugins():
        for spec in forms.plugin_specs(info.kind, info.name):
            val = forms.suggested_value(spec)
            if spec.minimum is not None and val is not None:
                assert val > spec.minimum if spec.exclusive_min else val >= spec.minimum


def test_default_scenario_is_valid() -> None:
    Scenario.model_validate(forms.new_scenario())


def test_set_plugin_keeps_shared_and_fills_required() -> None:
    cfg = forms.new_scenario()
    forms.set_plugin(cfg, "channel.fading", "nakagami", "fading")
    assert cfg["channel"]["fading"]["model"] == "nakagami"
    Scenario.model_validate(cfg)
    forms.set_plugin(cfg, "channel.fading", "rice", "fading")
    assert "m" not in cfg["channel"]["fading"]
    Scenario.model_validate(cfg)


def test_yaml_round_trip_and_errors() -> None:
    cfg = forms.new_scenario()
    assert forms.from_yaml(forms.to_yaml(cfg)) == cfg
    with pytest.raises(ValueError):
        forms.from_yaml("- just a list")


def test_numeric_paths_skip_engine_settings() -> None:
    cfg = forms.ensure_snr(forms.new_scenario())
    forms.set_plugin(cfg, "channel.fading", "nakagami", "fading")
    paths = forms.numeric_paths(cfg)
    assert "link.snr_db" in paths and "channel.fading.m" in paths
    assert not any(p.startswith("engines") for p in paths)


def test_library_is_found() -> None:
    names = [p.name for p in forms.library_files()]
    assert "bpsk_rayleigh.yaml" in names and "base.yaml" not in names
