import textwrap

import pytest
from pydantic import ValidationError

from linkeval.config import Scenario, expand, load

BASE = {
    "meta": {"name": "t"},
    "channel": {"fading": {"model": "nakagami", "m": 2}},
    "transceiver": {"modulation": {"model": "bpsk"}},
    "metrics": [{"name": "ber"}],
}


def scn(**over):
    d = {**BASE, **over}
    return Scenario.model_validate(d)


def test_valid_minimal():
    s = scn()
    assert s.channel.fading.params == {"m": 2}
    assert s.engines.montecarlo.confidence == 0.99


@pytest.mark.parametrize(
    "over, msg",
    [
        ({"channel": {"fading": {"model": "nakagami", "m": 0.3}}}, "greater than or equal"),
        ({"channel": {"fading": {"model": "nope"}}}, "no fading plugin"),
        ({"transceiver": {}}, "requires transceiver.modulation"),
        ({"metrics": [{"name": "outage"}]}, "exactly one"),
        ({"metrics": [{"name": "outage", "rate": 1, "threshold_db": 3}]}, "exactly one"),
        ({"transceiver": {"modulation": {"model": "mqam", "M": 8}}}, "square"),
        ({"link": {"mode": "budget"}}, "Phase 3"),
        ({"sweep": {"axes": {"channel.fading.q": [1, 2]}}}, "does not exist"),
        ({"bogus": 1}, "Extra inputs"),
    ],
)
def test_invalid(over, msg):
    with pytest.raises(ValidationError, match=msg):
        scn(**over)


def test_product_and_zip_sweeps():
    s = scn(sweep={"axes": {"link.snr_db": {"linspace": [0, 10, 3]}, "channel.fading.m": [1, 2]}})
    pts = expand(s)
    assert len(pts) == 6
    assert {p.scenario.channel.fading.params["m"] for p in pts} == {1.0, 2.0}
    z = scn(sweep={"mode": "zip", "axes": {"link.snr_db": [0, 5], "channel.fading.m": [1, 3]}})
    pts = expand(z)
    assert [(p.scenario.link.snr_db, p.scenario.channel.fading.params["m"]) for p in pts] == [
        (0, 1),
        (5, 3),
    ]


def test_zip_unequal_lengths():
    s = scn(sweep={"mode": "zip", "axes": {"link.snr_db": [0, 5], "channel.fading.m": [1]}})
    with pytest.raises(ValueError, match="equal length"):
        expand(s)


def test_sweep_metric_parameter_by_index():
    s = scn(
        metrics=[{"name": "outage", "threshold_db": 0}],
        sweep={"axes": {"metrics.0.threshold_db": [0, 3]}},
    )
    assert [p.scenario.metrics[0].params["threshold_db"] for p in expand(s)] == [0, 3]


def test_extends(tmp_path):
    (tmp_path / "base.yaml").write_text(
        textwrap.dedent("""
        meta: {name: base, seed: 7}
        channel: {fading: {model: rayleigh}}
        transceiver: {modulation: {model: bpsk}}
        metrics: [{name: ber}]
    """)
    )
    (tmp_path / "child.yaml").write_text(
        textwrap.dedent("""
        meta: {name: child, extends: base.yaml}
        channel: {fading: {model: rice, K: 3}}
    """)
    )
    s = load(tmp_path / "child.yaml")
    assert s.meta.seed == 7 and s.meta.name == "child"
    assert s.channel.fading.model == "rice"


def test_library_scenarios_validate():
    from pathlib import Path

    root = Path(__file__).resolve().parents[2] / "scenarios"
    files = sorted(root.rglob("*.yaml"))
    assert files
    for f in files:
        load(f)
