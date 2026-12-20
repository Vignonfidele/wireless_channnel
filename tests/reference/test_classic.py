"""Classic reference cases that any implementation must reproduce."""

import numpy as np
import pytest
from scipy import integrate

from linkeval.core import registry
from linkeval.special import qfunc
from tests.conftest import make_ctx, value

BER = registry.create("metric", "ber")
SER = registry.create("metric", "ser")
CAP = registry.create("metric", "ergodic_capacity")


@pytest.mark.parametrize(
    "ebn0_db, expected, rel",
    [(0, 7.8650e-2, 1e-4), (4, 1.2501e-2, 1e-4), (9.6, 1.0e-5, 0.05), (10, 3.8721e-6, 1e-4)],
)
def test_bpsk_awgn_table(ebn0_db, expected, rel):
    # Pb = Q(sqrt(2 Eb/N0)), tabulated Q-function values; 9.6 dB is the usual "1e-5" rule of thumb
    ctx = make_ctx("awgn", mod="bpsk", snr_db=ebn0_db)
    for eng in ("analytical", "numerical"):
        assert value(eng, BER, ctx).value == pytest.approx(expected, rel=rel)


@pytest.mark.parametrize("snr_db", [0, 10, 20, 30, 40])
def test_bpsk_rayleigh_closed_form(snr_db):
    g = 10 ** (snr_db / 10)
    exact = 0.5 * (1 - np.sqrt(g / (1 + g)))  # Simon & Alouini (2005), Ch. 5
    ctx = make_ctx("rayleigh", snr_db=snr_db)
    assert value("analytical", BER, ctx).value == pytest.approx(exact, rel=1e-12)
    assert value("numerical", BER, ctx).value == pytest.approx(exact, rel=1e-9)


@pytest.mark.parametrize("snr_db", [0, 15, 30])
@pytest.mark.parametrize("metric", ["ber", "ergodic_capacity"])
def test_nakagami_m1_equals_rayleigh(snr_db, metric):
    met = registry.create("metric", metric)
    a = value("analytical", met, make_ctx("nakagami", {"m": 1.0}, snr_db=snr_db)).value
    b = value("analytical", met, make_ctx("rayleigh", snr_db=snr_db)).value
    assert a == pytest.approx(b, rel=1e-10)


@pytest.mark.parametrize("snr_db", [0, 15, 30])
def test_rice_k0_equals_rayleigh(snr_db):
    for met in (BER, CAP, registry.create("metric", "outage", threshold_db=3)):
        a = value("numerical", met, make_ctx("rice", {"K": 0.0}, snr_db=snr_db)).value
        b = value("analytical", met, make_ctx("rayleigh", snr_db=snr_db)).value
        assert a == pytest.approx(b, rel=1e-8)


def test_fading_distributions_m1_k0_identical():
    x = np.linspace(0, 8, 41)
    ray = registry.create("fading", "rayleigh")
    for f in (
        registry.create("fading", "nakagami", m=1.0),
        registry.create("fading", "rice", K=0.0),
    ):
        np.testing.assert_allclose(f.pdf(x), ray.pdf(x), rtol=1e-12)
        np.testing.assert_allclose(f.cdf(x), ray.cdf(x), rtol=1e-12, atol=1e-15)
        s = -np.logspace(-2, 3, 20)
        np.testing.assert_allclose(f.mgf(s), ray.mgf(s), rtol=1e-12)


@pytest.mark.parametrize("fading, params", [("rice", {"K": 2000.0}), ("nakagami", {"m": 2000.0})])
def test_weak_fading_tends_to_awgn(fading, params):
    a = value("numerical", BER, make_ctx(fading, params, snr_db=8)).value
    b = value("analytical", BER, make_ctx("awgn", snr_db=8)).value
    assert a == pytest.approx(b, rel=0.05)


def test_qpsk_ber_equals_bpsk_at_same_ebn0():
    # Gray QPSK: Pb(Eb/N0) identical to BPSK; Es/N0 = Eb/N0 + 3.01 dB
    for fading in ("awgn", "rayleigh"):
        b = value("analytical", BER, make_ctx(fading, mod="bpsk", snr_db=7)).value
        q = value(
            "analytical", BER, make_ctx(fading, mod="qpsk", snr_db=7 + 10 * np.log10(2))
        ).value
        assert q == pytest.approx(b, rel=1e-10)


def test_16qam_awgn_ser_textbook():
    g = 10**1.2
    q = qfunc(np.sqrt(3 * g / 15))
    exact = 4 * 0.75 * q - 4 * 0.75**2 * q**2  # Proakis & Salehi (2008), Sec. 4.3
    ctx = make_ctx("awgn", mod="mqam", mparams={"M": 16}, snr_db=12)
    assert value("analytical", SER, ctx).value == pytest.approx(exact, rel=1e-12)
    assert value("numerical", SER, ctx).value == pytest.approx(exact, rel=1e-9)


def test_rayleigh_capacity_value():
    # C = log2(e) e^{1/g} E1(1/g); at 10 dB = 2.9065 bit/s/Hz (Lee 1990)
    ctx = make_ctx("rayleigh", mod=None, snr_db=10)
    assert value("analytical", CAP, ctx).value == pytest.approx(2.906514808, rel=1e-8)
    assert value("numerical", CAP, ctx).value == pytest.approx(2.906514808, rel=1e-8)


@pytest.mark.parametrize("M", [8, 16, 32])
@pytest.mark.parametrize("snr_db", [5, 20])
def test_mpsk_rayleigh_closed_form_vs_quadrature(M, snr_db):
    ctx = make_ctx("rayleigh", mod="mpsk", mparams={"M": M}, snr_db=snr_db)
    g = 10 ** (snr_db / 10)
    s = np.sin(np.pi / M) ** 2
    direct, _ = integrate.quad(
        lambda t: 1 / (1 + g * s / np.sin(t) ** 2), 0, (M - 1) * np.pi / M, epsabs=0, epsrel=1e-12
    )
    assert value("analytical", SER, ctx).value == pytest.approx(direct / np.pi, rel=1e-9)
