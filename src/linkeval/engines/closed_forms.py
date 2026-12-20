"""Library of closed-form expressions, keyed by (quantity, fading model).

Each function documents its reference and validity domain. A missing entry means
"no closed form in the library": the analytical engine then reports the point as
not applicable and the numerical engine provides the value.

References
----------
[SA05] M. K. Simon and M.-S. Alouini, *Digital Communication over Fading Channels*,
       2nd ed., Wiley, 2005.
[AG99] M.-S. Alouini and A. J. Goldsmith, "Capacity of Rayleigh fading channels under
       different adaptive transmission and diversity-combining techniques," IEEE Trans.
       Veh. Technol., vol. 48, no. 4, pp. 1165-1181, 1999.
[Go05] A. Goldsmith, *Wireless Communications*, Cambridge Univ. Press, 2005, Ch. 4 and 6.
[Le90] W. C. Y. Lee, "Estimate of channel capacity in Rayleigh fading environment,"
       IEEE Trans. Veh. Technol., vol. 39, no. 3, pp. 187-189, 1990.
"""

from __future__ import annotations

from collections.abc import Callable
from math import comb

import mpmath as mp
import numpy as np
from scipy import special

from ..core.interfaces import FadingModel
from ..special import qfunc

ClosedForm = Callable[..., float]
_LIB: dict[tuple[str, str], tuple[ClosedForm, str]] = {}


def closed_form(quantity: str, fading: str, ref: str) -> Callable[[ClosedForm], ClosedForm]:
    def deco(fn: ClosedForm) -> ClosedForm:
        _LIB[(quantity, fading)] = (fn, ref)
        return fn

    return deco


def lookup(quantity: str, fading: str) -> tuple[ClosedForm, str] | None:
    return _LIB.get((quantity, fading))


def _is_int(x: float) -> bool:
    return abs(x - round(x)) < 1e-12


class NoClosedForm(Exception):
    """Raised by an entry when its parameters fall outside the closed form's domain."""


# ------------------------------------------------------------------------------------
# Average of one Craig term  E[(1/pi) int_0^theta exp(-g gamma / sin^2 t) dt]
# ------------------------------------------------------------------------------------


@closed_form("craig", "awgn", "[Cr91]: theta=pi/2 -> Q(sqrt(2x)), theta=pi/4 -> Q^2(sqrt(2x))")
def _craig_awgn(fading: FadingModel, gbar: float, g: float, theta: float) -> float:
    x = g * gbar
    if np.isclose(theta, np.pi / 2):
        return float(qfunc(np.sqrt(2 * x)))
    if np.isclose(theta, np.pi / 4):
        return float(qfunc(np.sqrt(2 * x)) ** 2)
    raise NoClosedForm("AWGN M-PSK (M >= 8) has no closed form; use the numerical engine")


@closed_form(
    "craig",
    "rayleigh",
    "[SA05] Ch. 5 (Rayleigh, MGF-based closed form valid for any upper limit theta)",
)
def _craig_rayleigh(fading: FadingModel, gbar: float, g: float, theta: float) -> float:
    """(1/pi) int_0^theta sin^2 t / (sin^2 t + c) dt, c = g * gbar.

    = theta/pi - (1/pi) sqrt(c/(1+c)) [arctan(sqrt((1+c)/c) tan theta) (+ pi if theta > pi/2)]
    Derived by direct antiderivative; checked against quadrature in tests.
    Validity: 0 < theta < pi, c > 0.
    """
    c = g * gbar
    r = np.sqrt(c / (1.0 + c))
    if np.isclose(theta, np.pi / 2):
        at = np.pi / 2
    else:
        at = float(np.arctan(np.tan(theta) / r))
        if theta > np.pi / 2:
            at += np.pi
    return float(theta / np.pi - r * at / np.pi)


@closed_form(
    "craig",
    "nakagami",
    "[SA05] Ch. 5 (Nakagami-m, BPSK-type term): integer m finite sum; arbitrary m via 2F1",
)
def _craig_nakagami(fading: FadingModel, gbar: float, g: float, theta: float) -> float:
    """Only the Q-type term (theta = pi/2), i.e. E[Q(sqrt(2 g gamma))].

    Integer m:  [(1-mu)/2]^m sum_{k=0}^{m-1} C(m-1+k, k) [(1+mu)/2]^k,
                mu = sqrt(c/(1+c)), c = g gbar / m.
    Any m >= 1/2: sqrt(c/pi) Gamma(m+1/2) / (2 (1+c)^(m+1/2) Gamma(m+1))
                  * 2F1(1, m+1/2; m+1; 1/(1+c))   (evaluated with mpmath).
    """
    if not np.isclose(theta, np.pi / 2):
        raise NoClosedForm("Nakagami-m Q^2 / M-PSK terms need Appell functions (not in library)")
    m = float(fading.params.m)  # type: ignore[attr-defined]
    c = g * gbar / m
    if _is_int(m):
        mi = int(round(m))
        mu = np.sqrt(c / (1.0 + c))
        s = sum(comb(mi - 1 + k, k) * ((1 + mu) / 2) ** k for k in range(mi))
        return float(((1 - mu) / 2) ** mi * s)
    with mp.workdps(30):
        val = (
            mp.sqrt(c / mp.pi)
            * mp.gamma(m + 0.5)
            / (2 * (1 + c) ** (m + 0.5) * mp.gamma(m + 1))
            * mp.hyp2f1(1, m + 0.5, m + 1, 1 / (1 + c))
        )
    return float(val)


# ------------------------------------------------------------------------------------
# Outage probability  P[gamma < gamma_th] = F_X(gamma_th / gbar)        [Go05] Ch. 4
# ------------------------------------------------------------------------------------


@closed_form("outage", "awgn", "deterministic SNR: P_out = 1{gbar < gamma_th}")
def _out_awgn(fading: FadingModel, gbar: float, gth: float) -> float:
    return float(gbar < gth)


@closed_form("outage", "rayleigh", "[Go05] Ch. 4: P_out = 1 - exp(-gamma_th / gbar)")
def _out_rayleigh(fading: FadingModel, gbar: float, gth: float) -> float:
    return float(-np.expm1(-gth / gbar))


@closed_form(
    "outage", "nakagami", "[SA05] Table 2.2: P_out = P(m, m gamma_th / gbar) (regularised gamma)"
)
def _out_nakagami(fading: FadingModel, gbar: float, gth: float) -> float:
    m = float(fading.params.m)  # type: ignore[attr-defined]
    return float(special.gammainc(m, m * gth / gbar))


@closed_form(
    "outage",
    "rice",
    "[SA05] Table 2.2: P_out = 1 - Q_1(sqrt(2K), sqrt(2 (1+K) gamma_th / gbar))",
)
def _out_rice(fading: FadingModel, gbar: float, gth: float) -> float:
    from ..special import marcum_q1

    K = float(fading.params.K)  # type: ignore[attr-defined]
    return float(1.0 - marcum_q1(np.sqrt(2 * K), np.sqrt(2 * (1 + K) * gth / gbar)))


# ------------------------------------------------------------------------------------
# Ergodic capacity  E[log2(1 + gamma)]  [bit/s/Hz], CSI at receiver only
# ------------------------------------------------------------------------------------


@closed_form("ergodic_capacity", "awgn", "Shannon: C = log2(1 + gbar)")
def _cap_awgn(fading: FadingModel, gbar: float) -> float:
    return float(np.log2(1 + gbar))


@closed_form("ergodic_capacity", "rayleigh", "[Le90]; [AG99]: C = log2(e) e^{1/gbar} E1(1/gbar)")
def _cap_rayleigh(fading: FadingModel, gbar: float) -> float:
    # exp(x) E1(x) computed as scipy.special.exp1 scaled; use mpmath for large 1/gbar
    x = 1.0 / gbar
    if x < 50:
        return float(np.exp(x) * special.exp1(x) / np.log(2))
    with mp.workdps(30):
        return float(mp.e**x * mp.e1(x) / mp.log(2))


@closed_form(
    "ergodic_capacity",
    "nakagami",
    "[AG99] (Nakagami-m, integer m): C = log2(e) e^{mu} sum_{k=0}^{m-1} mu^k Gamma(-k, mu), "
    "mu = m / gbar",
)
def _cap_nakagami(fading: FadingModel, gbar: float) -> float:
    m = float(fading.params.m)  # type: ignore[attr-defined]
    if not _is_int(m):
        raise NoClosedForm("closed-form Nakagami capacity requires integer m")
    mi = int(round(m))
    with mp.workdps(40):
        mu = mp.mpf(m) / gbar
        s = mp.fsum(mu**k * mp.gammainc(-k, a=mu) for k in range(mi))
        return float(mp.e**mu * s / mp.log(2))


# ------------------------------------------------------------------------------------
# Outage capacity  C_eps = log2(1 + gbar F_X^{-1}(eps))           [Go05] Ch. 4
# ------------------------------------------------------------------------------------


@closed_form("outage_capacity", "awgn", "Shannon: C_eps = log2(1 + gbar) for any eps")
def _ocap_awgn(fading: FadingModel, gbar: float, eps: float) -> float:
    return float(np.log2(1 + gbar))


@closed_form("outage_capacity", "rayleigh", "[Go05] Ch. 4: C_eps = log2(1 - gbar ln(1 - eps))")
def _ocap_rayleigh(fading: FadingModel, gbar: float, eps: float) -> float:
    return float(np.log2(1 - gbar * np.log1p(-eps)))


@closed_form(
    "outage_capacity",
    "nakagami",
    "C_eps = log2(1 + gbar P^{-1}(m, eps) / m), P^{-1} = inverse regularised gamma",
)
def _ocap_nakagami(fading: FadingModel, gbar: float, eps: float) -> float:
    m = float(fading.params.m)  # type: ignore[attr-defined]
    return float(np.log2(1 + gbar * special.gammaincinv(m, eps) / m))
