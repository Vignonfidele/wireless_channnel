"""Headless test of the Streamlit app (skipped without Streamlit)."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = Path(__file__).resolve().parents[2] / "src" / "linkeval" / "gui" / "app.py"


def _button(at: AppTest, label: str):
    return next(b for b in at.button if b.label == label)


@pytest.fixture
def at(monkeypatch) -> AppTest:
    monkeypatch.setenv("LINKEVAL_PLAIN_EDITOR", "1")
    app = AppTest.from_file(str(APP), default_timeout=300)
    app.run()
    assert not app.exception
    return app


def test_tabs_render(at: AppTest) -> None:
    assert [t.label for t in at.tabs] == ["Scenario", "YAML", "Run", "Script"]


def test_load_and_run_scenario(at: AppTest) -> None:
    sb = next(s for s in at.selectbox if s.label == "Ready-made scenario")
    sb.select("reference/qam_awgn.yaml").run()
    _button(at, "Load scenario").click().run()
    _button(at, "Run scenario").click().run()
    assert not at.exception and not at.error
    labels = {m.label: m.value for m in at.metric}
    assert int(labels["Results"]) > 0


def test_script_tab_runs_example(at: AppTest) -> None:
    _button(at, "Load example").click().run()
    _button(at, "Run script").click().run()
    assert not at.exception and not at.error
