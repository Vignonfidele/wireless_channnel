"""BPSK, QPSK, M-PSK and square M-QAM with coherent detection.

The error probability conditioned on the instantaneous Es/N0 ``gamma`` is written
as a sum of Craig terms ``c/pi * int_0^theta exp(-g gamma / sin^2 t) dt``. With
theta = pi/2 a term equals ``c Q(sqrt(2 g gamma))``; with theta = pi/4 it equals
``c Q^2(sqrt(2 g gamma))``.

References
----------
[Cr91] J. W. Craig, "A new, simple and exact result for calculating the probability
       of error for two-dimensional signal constellations," IEEE MILCOM, 1991.
[SA05] M. K. Simon and M.-S. Alouini, *Digital Communication over Fading Channels*,
       2nd ed., Wiley, 2005: eqs. (8.22) M-PSK, (8.10)-(8.12) M-QAM, Sec. 4.2 (Q^2).
[Pr08] J. G. Proakis and M. Salehi, *Digital Communications*, 5th ed., 2008, Sec. 4.3.

Validity: AWGN conditioned on gamma, coherent ML detection, perfect CSI and timing.
BER for M-PSK with M >= 8 and M-QAM with M >= 16 is the Gray approximation
Ps / log2(M) (tight at high SNR, optimistic at low SNR).
"""

from __future__ import annotations

from typing import ClassVar

import numpy as np
from numpy.typing import NDArray
from pydantic import Field, field_validator

from ...core.interfaces import CraigTerm, Modulation, NotAvailable, Params
from ...core.registry import register

HALF_PI = np.pi / 2
QUARTER_PI = np.pi / 4


def _gray(i: NDArray[np.int64]) -> NDArray[np.int64]:
    return i ^ (i >> 1)


class _PSKBase(Modulation):
    references: ClassVar[tuple[str, ...]] = ("[Cr91]", "[SA05] Ch. 8 (M-PSK)", "[Pr08] Sec. 4.3")

    def constellation(self) -> NDArray[np.complex128]:
        M = self.order
        return np.exp(2j * np.pi * np.arange(M) / M)

    def labels(self) -> NDArray[np.int64]:
        return _gray(np.arange(self.order, dtype=np.int64))

    def detect(self, r: NDArray[np.complex128]) -> NDArray[np.int64]:
        M = self.order
        return np.mod(np.rint(np.angle(r) / (2 * np.pi / M)).astype(np.int64), M)

    def craig_terms(self, quantity: str) -> list[CraigTerm]:
        M = self.order
        if M == 2:
            return [CraigTerm(1.0, 1.0, HALF_PI)]
        if M == 4:
            if quantity == "ber":
                return [CraigTerm(1.0, 0.5, HALF_PI)]
            if quantity == "ser":
                return [CraigTerm(2.0, 0.5, HALF_PI), CraigTerm(-1.0, 0.5, QUARTER_PI)]
        g = float(np.sin(np.pi / M) ** 2)
        ser = [CraigTerm(1.0, g, (M - 1) * np.pi / M)]
        if quantity == "ser":
            return ser
        if quantity == "ber":
            k = np.log2(M)
            return [CraigTerm(t.c / k, t.g, t.theta_max) for t in ser]
        raise NotAvailable(quantity)

    def ber_is_exact(self) -> bool:
        return self.order <= 4


@register("modulation", "bpsk")
class BPSK(_PSKBase):
    """Binary PSK: Pb = Ps = Q(sqrt(2 gamma))."""

    @property
    def order(self) -> int:
        return 2


@register("modulation", "qpsk")
class QPSK(_PSKBase):
    """Gray QPSK with Es/N0 = gamma.

    Pb = Q(sqrt(gamma)), Ps = 2Q(sqrt(gamma)) - Q^2(sqrt(gamma)).
    """

    @property
    def order(self) -> int:
        return 4


class MParams(Params):
    M: int = Field(ge=2)

    @field_validator("M")
    @classmethod
    def _power_of_two(cls, v: int) -> int:
        if v & (v - 1):
            raise ValueError("M must be a power of two")
        return v


@register("modulation", "mpsk")
class MPSK(_PSKBase):
    """M-PSK: Ps = (1/pi) int_0^{(M-1)pi/M} exp(-gamma sin^2(pi/M) / sin^2 t) dt  [SA05] Ch. 8."""

    Params = MParams

    @property
    def order(self) -> int:
        return int(self.params.M)  # type: ignore[attr-defined]


class QAMParams(MParams):
    @field_validator("M")
    @classmethod
    def _square(cls, v: int) -> int:
        r = int(round(np.sqrt(v)))
        if r * r != v or v < 4:
            raise ValueError("only square M-QAM (M = 4, 16, 64, 256, ...) is supported")
        return v


@register("modulation", "mqam")
class MQAM(Modulation):
    """Square M-QAM with Gray mapping per dimension.

    Ps = 4q Q(sqrt(2 g gamma)) - 4q^2 Q^2(sqrt(2 g gamma)), q = 1 - 1/sqrt(M), g = 3 / (2 (M - 1))
    [SA05] Ch. 8.
    """

    Params = QAMParams
    references: ClassVar[tuple[str, ...]] = ("[SA05] Ch. 8", "[Pr08] Sec. 4.3")

    @property
    def order(self) -> int:
        return int(self.params.M)  # type: ignore[attr-defined]

    @property
    def _L(self) -> int:
        return int(round(np.sqrt(self.order)))

    def _norm(self) -> float:
        return float(np.sqrt(2.0 * (self.order - 1) / 3.0))

    def constellation(self) -> NDArray[np.complex128]:
        L = self._L
        k = np.arange(self.order)
        i, q = k // L, k % L
        pts = ((2 * i - (L - 1)) + 1j * (2 * q - (L - 1))) / self._norm()
        return pts.astype(np.complex128)

    def labels(self) -> NDArray[np.int64]:
        L = self._L
        b = int(np.log2(L))
        k = np.arange(self.order, dtype=np.int64)
        return (_gray(k // L) << b) | _gray(k % L)

    def detect(self, r: NDArray[np.complex128]) -> NDArray[np.int64]:
        L = self._L
        z = r * self._norm()
        i = np.clip(np.rint((z.real + (L - 1)) / 2), 0, L - 1).astype(np.int64)
        q = np.clip(np.rint((z.imag + (L - 1)) / 2), 0, L - 1).astype(np.int64)
        return i * L + q

    def craig_terms(self, quantity: str) -> list[CraigTerm]:
        M = self.order
        if M == 4:
            return QPSK().craig_terms(quantity)
        q = 1.0 - 1.0 / np.sqrt(M)
        g = 3.0 / (2.0 * (M - 1))
        ser = [CraigTerm(4 * q, g, HALF_PI), CraigTerm(-4 * q * q, g, QUARTER_PI)]
        if quantity == "ser":
            return ser
        if quantity == "ber":
            k = np.log2(M)
            return [CraigTerm(t.c / k, t.g, t.theta_max) for t in ser]
        raise NotAvailable(quantity)

    def ber_is_exact(self) -> bool:
        return self.order == 4
