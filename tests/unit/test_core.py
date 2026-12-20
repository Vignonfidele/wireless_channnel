import numpy as np
import pytest

from linkeval.core import registry
from linkeval.core.interfaces import Result
from linkeval.core.units import db2lin, ebn0_to_esn0_db, esn0_to_ebn0_db, lin2db, rate_to_threshold
from linkeval.engines import quadrature as q
from linkeval.engines import wilson
from linkeval.runner.cache import Cache, key


def test_registry_lookup_and_errors():
    assert "nakagami" in registry.available("fading")
    with pytest.raises(registry.RegistryError, match="available"):
        registry.get("fading", "does-not-exist")
    with pytest.raises(registry.RegistryError):
        registry.register("unknown-kind", "x")


def test_registry_plugin_without_core_change():
    from linkeval.channels.fading.basic import Rayleigh

    @registry.register("fading", "test_scaled_rayleigh")
    class Scaled(Rayleigh):
        pass

    f = registry.create("fading", "test_scaled_rayleigh")
    assert f.plugin_name == "test_scaled_rayleigh"
    with pytest.raises(registry.RegistryError, match="already registered"):
        registry.register("fading", "rayleigh")(Scaled)


def test_units():
    assert db2lin(10) == pytest.approx(10)
    assert lin2db(100) == pytest.approx(20)
    assert esn0_to_ebn0_db(10, 2) == pytest.approx(10 - 3.0103, abs=1e-4)
    assert ebn0_to_esn0_db(esn0_to_ebn0_db(7, 4), 4) == pytest.approx(7)
    assert rate_to_threshold(1) == 1.0 and rate_to_threshold(2) == 3.0


@pytest.mark.parametrize(
    "rule, args, exact",
    [
        (q.gauss_legendre, (np.cos, 0.0, np.pi / 2), 1.0),
        (q.gauss_chebyshev, (np.sin, 0.0, np.pi), 2.0),
        (q.adaptive, (lambda x: np.exp(-x), 0.0, np.inf), 1.0),
        (q.gauss_laguerre, (lambda x: x**3 * np.exp(-x),), 6.0),
    ],
)
def test_quadrature_rules(rule, args, exact):
    val, err, info = rule(*args)
    assert val == pytest.approx(exact, rel=1e-9)
    assert err < 1e-6


def test_gauss_hermite_lognormal_mean():
    mu, s = 0.3, 0.8
    val, _, _ = q.gauss_hermite_lognormal(lambda y: y, mu, s)
    assert val == pytest.approx(np.exp(mu + s * s / 2), rel=1e-9)


def test_wilson_interval():
    lo, hi = wilson(50, 1000, 0.95)
    assert lo < 0.05 < hi
    assert wilson(0, 100, 0.99)[0] == 0.0


def test_cache_roundtrip(tmp_path):
    c = Cache(tmp_path)
    k = key({"a": 1, "b": [1, 2]})
    assert k == key({"b": [1, 2], "a": 1})
    assert c.get(k) is None
    c.put(k, Result(value=0.25, samples=10))
    assert c.get(k).value == 0.25 and c.hits == 1
    c.put(key({"x": 1}), Result(status="failed"))
    assert c.get(key({"x": 1})) is None
