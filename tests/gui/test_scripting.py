"""The in-app script runner."""

from __future__ import annotations

import pytest

from linkeval.core import registry
from linkeval.gui import forms, scripting


@pytest.fixture
def cfg() -> dict:
    c = forms.new_scenario()
    c["sweep"] = {"axes": {"link.snr_db": [10.0]}}
    c["engines"]["montecarlo"]["enabled"] = False
    return c


def test_stdout_and_show(cfg: dict) -> None:
    res = scripting.run_script("print('hi'); show(1 + 1)", cfg)
    assert res.error is None and res.stdout.strip() == "hi" and res.shown == [2]


def test_error_points_at_script_line(cfg: dict) -> None:
    res = scripting.run_script("x = 1\ny = 1 / 0\n", cfg)
    assert res.error is not None
    assert "ZeroDivisionError" in res.error and "line 2" in res.error
    assert "scripting.py" not in res.error


def test_cfg_and_rs_changes_are_reported(cfg: dict) -> None:
    res = scripting.run_script(
        'cfg["channel"]["fading"] = {"model": "nakagami", "m": 2.0}\n'
        "rs = run(Scenario.model_validate(cfg))\n",
        cfg,
    )
    assert res.error is None, res.error
    assert res.cfg_changed and res.cfg["channel"]["fading"]["m"] == 2.0
    assert res.rs_changed and len(res.rs.table) > 0
    assert cfg["channel"]["fading"]["model"] == "rayleigh"  # caller's copy untouched


def test_figures_are_collected(cfg: dict) -> None:
    res = scripting.run_script("fig, ax = plt.subplots(); ax.plot([1, 2])", cfg)
    assert res.error is None and len(res.figures) == 1


@pytest.mark.parametrize("name", list(scripting.EXAMPLES))
def test_examples_run(name: str, cfg: dict) -> None:
    res = scripting.run_script(scripting.EXAMPLES[name], cfg)
    assert res.error is None, res.error


def test_plugin_example_registers_and_is_usable(cfg: dict) -> None:
    scripting.run_script(scripting.EXAMPLES["Define a new fading model"], cfg)
    assert "my_gamma" in registry.available("fading")
    # running it twice must not fail (re-registration from the editor)
    res = scripting.run_script(scripting.EXAMPLES["Define a new fading model"], cfg)
    assert res.error is None, res.error


def test_save_and_load(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(scripting, "SCRIPTS_DIR", tmp_path)
    scripting.save_script("my test", "print(1)")
    assert scripting.list_saved() == ["my test"] or scripting.list_saved() == ["my_test"]
    assert scripting.load_script(scripting.list_saved()[0]) == "print(1)"
