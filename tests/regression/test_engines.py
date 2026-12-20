"""Engine agreement and asymptotic behaviour (regression against published closed forms)."""

import mpmath as mp
import numpy as np
import pytest
from scipy import integrate, stats

from linkeval.config import Scenario
from linkeval.core import registry
from linkeval.runner import run
from tests.conftest import make_ctx, value

BER = registry.create("metric", "ber")


@pytest.mark.parametrize("m", [0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.5])
@pytest.mark.parametrize("snr_db", [0, 10, 25])
def test_nakagami_bpsk_closed_form_vs_mpmath(m, snr_db):
    g = 10 ** (snr_db / 10)
    with mp.workdps(30):

        def f(x):
            return (
                0.5 * mp.erfc(mp.sqrt(g * x)) * m**m * x ** (m - 1) * mp.e ** (-m * x) / mp.gamma(m)
            )

        ref = float(mp.quad(f, [0, 1e-6, 1e-2, 1, mp.inf]))
    assert value(
        "analytical", BER, make_ctx("nakagami", {"m": m}, snr_db=snr_db)
    ).value == pytest.approx(ref, rel=1e-8)


@pytest.mark.parametrize("m", [1, 2, 3, 5])
@pytest.mark.parametrize("snr_db", [-5, 10, 30])
def test_nakagami_capacity_closed_form(m, snr_db):
    g = 10 ** (snr_db / 10)
    ref, _ = integrate.quad(
        lambda x: np.log2(1 + g * x) * stats.gamma.pdf(x, m, scale=1 / m),
        0,
        np.inf,
        epsabs=0,
        epsrel=1e-12,
        limit=400,
    )
    cap = registry.create("metric", "ergodic_capacity")
    assert value(
        "analytical", cap, make_ctx("nakagami", {"m": m}, mod=None, snr_db=snr_db)
    ).value == pytest.approx(ref, rel=1e-8)


@pytest.mark.parametrize(
    "fading, params, gd",
    [("rayleigh", {}, 1), ("nakagami", {"m": 2.5}, 2.5), ("rice", {"K": 6.0}, 1)],
)
def test_diversity_order_and_asymptote(fading, params, gd):
    for met in (BER, registry.create("metric", "outage", threshold_db=0)):
        ctx = make_ctx(fading, params, snr_db=60)
        a = value("asymptotic", met, ctx)
        ref = value("numerical", met, ctx).value
        assert a.diversity_order == pytest.approx(gd)
        assert a.value == pytest.approx(ref, rel=2e-2)


def test_bpsk_rayleigh_coding_gain():
    # P ~ 1/(4 gbar) => Gd = 1, Gc = 4
    a = value("asymptotic", BER, make_ctx("rayleigh", snr_db=30))
    assert a.coding_gain == pytest.approx(4.0)


@pytest.mark.parametrize(
    "fading, params", [("rayleigh", {}), ("nakagami", {"m": 2}), ("rice", {"K": 3})]
)
@pytest.mark.parametrize("mod, mp_", [("qpsk", {}), ("mpsk", {"M": 8}), ("mqam", {"M": 16})])
def test_symbol_mc_matches_ser(fading, params, mod, mp_):
    ser = registry.create("metric", "ser")
    ctx = make_ctx(fading, params, mod=mod, mparams=mp_, snr_db=12)
    ref = value("numerical", ser, ctx).value
    r = value("montecarlo_symbol", ser, ctx, seed=3, rel_ci=0.05, confidence=0.999)
    assert r.ci_low <= ref <= r.ci_high


def test_importance_sampling_low_outage():
    out = registry.create("metric", "outage", threshold_db=-20)
    ctx = make_ctx("nakagami", {"m": 2}, mod=None, snr_db=20)  # P_out ~ 2e-8
    ref = value("analytical", out, ctx).value
    r = value("montecarlo", out, ctx, seed=1, importance_sampling=True, max_samples=10**6)
    assert r.status == "ok"
    assert r.ci_low <= ref <= r.ci_high
    plain = value("montecarlo", out, ctx, seed=1, max_samples=10**6)
    assert plain.status == "budget_exhausted"


def test_outage_capacity_engines_agree():
    oc = registry.create("metric", "outage_capacity", epsilon=0.05)
    ctx = make_ctx("rice", {"K": 4}, mod=None, snr_db=15)
    num = value("numerical", oc, ctx).value
    mc = value("montecarlo", oc, ctx, seed=2, rel_ci=0.01, confidence=0.999)
    assert mc.ci_low <= num <= mc.ci_high
    assert value(
        "analytical", oc, make_ctx("rayleigh", mod=None, snr_db=15)
    ).value == pytest.approx(
        value("numerical", oc, make_ctx("rayleigh", mod=None, snr_db=15)).value, rel=1e-10
    )


def test_unavailable_paths_are_reported_not_raised():
    from linkeval.engines import build_engine

    ctx = make_ctx("rice", {"K": 2}, mod="bpsk")
    res = build_engine("analytical").evaluate(BER, ctx, np.random.default_rng(0))
    assert res.status == "not_applicable"
    res = build_engine("asymptotic").evaluate(BER, make_ctx("awgn"), np.random.default_rng(0))
    assert res.status == "not_applicable"


def _scenario(tmp_path, **over):
    d = {
        "meta": {"name": "rt", "seed": 11},
        "channel": {"fading": {"model": "nakagami", "m": 1.0}},
        "transceiver": {"modulation": {"model": "bpsk"}},
        "metrics": [{"name": "ber"}, {"name": "outage", "rate": 1}, {"name": "ergodic_capacity"}],
        "engines": {
            "montecarlo": {"max_samples": 400000, "rel_ci": 0.1, "confidence": 0.999},
            "asymptotic": {"high_snr_from_db": 40},
        },
        "sweep": {"axes": {"link.snr_db": [0, 20, 40, 45], "channel.fading.m": [1, 2]}},
        "output": {"cache_dir": str(tmp_path / "cache"), "dir": str(tmp_path / "out")},
    }
    d.update(over)
    return Scenario.model_validate(d)


def test_full_run_cross_validation(tmp_path):
    rs = run(_scenario(tmp_path))
    c = rs.checks
    det = c[c["check"] != "mc_ci_contains_reference"]
    assert det["passed"].all(), det[~det["passed"]]
    assert set(c["check"]) >= {
        "analytical_vs_numerical",
        "mc_ci_contains_reference",
        "asymptote_ratio",
        "diversity_slope",
        "asymptote_gap",
    }
    # reproducibility: same seed -> identical MC values, served from cache the second time
    rs2 = run(_scenario(tmp_path))
    np.testing.assert_array_equal(rs.table["value"].to_numpy(), rs2.table["value"].to_numpy())
    rs3 = run(_scenario(tmp_path), use_cache=False)
    np.testing.assert_array_equal(rs.table["value"].to_numpy(), rs3.table["value"].to_numpy())


def test_save_outputs(tmp_path):
    from linkeval.io import save

    scn = _scenario(
        tmp_path,
        output={
            "cache_dir": None,
            "dir": str(tmp_path / "o"),
            "formats": ["csv", "netcdf", "latex"],
        },
    )
    out = save(run(scn))
    for name in ("results.csv", "results.nc", "provenance.json", "crossval.md", "fig_ber.pdf"):
        assert (out / name).exists(), name
    import xarray as xr

    ds = xr.open_dataset(out / "results.nc", engine="h5netcdf")
    assert "value" in ds and "provenance" in ds.attrs
