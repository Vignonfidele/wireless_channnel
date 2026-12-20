"""Statistical checks of every fading model: samples vs theory."""

import numpy as np
import pytest
from scipy import integrate, stats

from linkeval.core import registry

MODELS = [
    ("rayleigh", {}),
    ("nakagami", {"m": 0.5}),
    ("nakagami", {"m": 1.7}),
    ("nakagami", {"m": 4.0}),
    ("rice", {"K": 0.0}),
    ("rice", {"K": 1.0}),
    ("rice", {"K": 10.0}),
]
IDS = [f"{n}-{p}" for n, p in MODELS]


@pytest.mark.parametrize("name, params", MODELS, ids=IDS)
def test_ks_samples_vs_cdf(name, params, rng):
    f = registry.create("fading", name, **params)
    x = f.sample(20_000, rng)
    res = stats.kstest(x, lambda v: f.cdf(v))
    assert res.pvalue > 1e-3, res


@pytest.mark.parametrize("name, params", MODELS, ids=IDS)
def test_complex_gain_power_matches_cdf(name, params, rng):
    f = registry.create("fading", name, **params)
    x = np.abs(f.complex_gain(20_000, rng)) ** 2
    assert stats.kstest(x, lambda v: f.cdf(v)).pvalue > 1e-3


@pytest.mark.parametrize("name, params", MODELS, ids=IDS)
def test_unit_mean_and_moments(name, params):
    f = registry.create("fading", name, **params)
    assert f.moment(1) == pytest.approx(1.0, rel=1e-12)
    for n in (1, 2, 3):
        num, _ = integrate.quad(lambda x, n=n: x**n * float(f.pdf(x)), 0, np.inf, limit=200)
        assert f.moment(n) == pytest.approx(num, rel=1e-6)


@pytest.mark.parametrize("name, params", MODELS, ids=IDS)
def test_mgf_matches_expectation(name, params):
    f = registry.create("fading", name, **params)
    for s in (-0.1, -1.0, -10.0):
        num, _ = integrate.quad(
            lambda x, s=s: np.exp(s * x) * float(f.pdf(x)), 0, np.inf, limit=200
        )
        assert float(f.mgf(s)) == pytest.approx(num, rel=1e-6)


@pytest.mark.parametrize("name, params", MODELS, ids=IDS)
def test_pdf_integrates_to_cdf(name, params):
    f = registry.create("fading", name, **params)
    for x in (0.05, 0.7, 2.5):
        num, _ = integrate.quad(lambda u: float(f.pdf(u)), 0, x, limit=200)
        assert float(f.cdf(x)) == pytest.approx(num, rel=1e-6)


@pytest.mark.parametrize("name, params", MODELS, ids=IDS)
def test_ppf_inverts_cdf(name, params):
    f = registry.create("fading", name, **params)
    p = np.array([1e-4, 0.01, 0.5, 0.9])
    np.testing.assert_allclose(f.cdf(f.ppf(p)), p, rtol=1e-8)


@pytest.mark.parametrize("name, params", MODELS, ids=IDS)
def test_near_zero_matches_pdf(name, params):
    f = registry.create("fading", name, **params)
    nz = f.near_zero()
    x = 1e-7
    assert float(f.pdf(x)) == pytest.approx(nz.a * x**nz.t, rel=1e-3)


@pytest.mark.parametrize("name, params", MODELS, ids=IDS)
def test_mean_log(name, params, rng):
    f = registry.create("fading", name, **params)
    x = f.sample(400_000, rng)
    est = np.log(x).mean()
    se = np.log(x).std() / np.sqrt(len(x))
    assert abs(f.mean_log() - est) < 5 * se
