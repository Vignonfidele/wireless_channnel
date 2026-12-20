import numpy as np
import pytest

from linkeval.core import registry
from linkeval.core.distribution import SNRDistribution
from linkeval.core.units import db2lin
from linkeval.engines import build_engine
from linkeval.metrics.standard import Ctx


def make_ctx(fading="rayleigh", fparams=None, mod="bpsk", mparams=None, snr_db=10.0):
    f = registry.create("fading", fading, **(fparams or {}))
    m = registry.create("modulation", mod, **(mparams or {})) if mod else None
    return Ctx(SNRDistribution(f, float(db2lin(snr_db))), m)


def value(engine, metric, ctx, seed=0, **opts):
    r = build_engine(engine, **opts).evaluate(metric, ctx, np.random.default_rng(seed))
    assert r.status in ("ok", "budget_exhausted"), r.note
    return r


@pytest.fixture
def rng():
    return np.random.default_rng(12345)
