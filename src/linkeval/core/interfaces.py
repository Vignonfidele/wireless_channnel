"""Abstract interfaces.

Conventions used throughout the package:

* A :class:`FadingModel` describes the *normalised instantaneous power gain*
  ``X = |h|^2`` with ``E[X] = 1`` (``Omega = 1``). The instantaneous SNR is
  ``gamma = gamma_bar * X``, where ``gamma_bar`` is the average Es/N0 per branch
  in linear scale.
* A method that a model cannot provide raises :class:`NotAvailable`; engines
  catch it and report the point as "not applicable" instead of failing.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np
from numpy.typing import ArrayLike, NDArray
from pydantic import BaseModel, ConfigDict

FloatArray = NDArray[np.float64]


class NotAvailable(NotImplementedError):
    """Raised when a model/engine has no way to compute the requested quantity."""


class Params(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


@dataclass(frozen=True)
class NearZero:
    """Behaviour of the PDF of the normalised power at the origin.

    ``f_X(x) = a * x**t + o(x**t)`` as ``x -> 0``. This is the parameterisation
    of Wang & Giannakis (IEEE Trans. Commun., 51(8), 2003); the diversity order
    of any error metric is ``t + 1``.
    """

    a: float
    t: float


class FadingModel(ABC):
    """Distribution of the normalised power gain ``X`` (``E[X] = 1``)."""

    Params: ClassVar[type[Params]] = Params
    references: ClassVar[tuple[str, ...]] = ()
    deterministic: ClassVar[bool] = False
    plugin_name: ClassVar[str]
    plugin_version: ClassVar[str]

    def __init__(self, **params: Any) -> None:
        self.params = self.Params(**params)

    # --- required -----------------------------------------------------------------
    @abstractmethod
    def cdf(self, x: ArrayLike) -> FloatArray: ...

    @abstractmethod
    def sample(self, n: int, rng: np.random.Generator) -> FloatArray: ...

    # --- optional (raise NotAvailable by default) ------------------------------------
    def pdf(self, x: ArrayLike) -> FloatArray:
        raise NotAvailable(f"{type(self).__name__}.pdf")

    def mgf(self, s: ArrayLike) -> FloatArray:
        """``E[exp(s X)]`` for real ``s <= 0`` (the range used by the MGF approach)."""
        raise NotAvailable(f"{type(self).__name__}.mgf")

    def moment(self, n: int) -> float:
        raise NotAvailable(f"{type(self).__name__}.moment")

    def ppf(self, p: ArrayLike) -> FloatArray:
        raise NotAvailable(f"{type(self).__name__}.ppf")

    def near_zero(self) -> NearZero:
        raise NotAvailable(f"{type(self).__name__}.near_zero")

    def mean_log(self) -> float:
        """``E[ln X]``; used by the high-SNR capacity expansion."""
        raise NotAvailable(f"{type(self).__name__}.mean_log")

    def complex_gain(self, n: int, rng: np.random.Generator) -> NDArray[np.complex128]:
        """Complex channel gains ``h`` with ``|h|^2 ~ X``. Default: uniform phase."""
        x = self.sample(n, rng)
        phase = rng.uniform(0.0, 2.0 * np.pi, size=n)
        return np.sqrt(x) * np.exp(1j * phase)

    def describe(self) -> str:
        p = ", ".join(f"{k}={v}" for k, v in self.params.model_dump().items())
        return f"{self.plugin_name}({p})"


@dataclass(frozen=True)
class CraigTerm:
    """One term ``c * (1/pi) * int_0^theta_max exp(-g * gamma / sin^2 t) dt``.

    The conditional error probability of every coherent modulation in Phase 2 is a
    finite sum of such terms (Craig, MILCOM 1991; Simon & Alouini 2005, Sec. 4.1-4.2).
    """

    c: float
    g: float
    theta_max: float


class Modulation(ABC):
    """A modulation with coherent detection and perfect CSI."""

    Params: ClassVar[type[Params]] = Params
    references: ClassVar[tuple[str, ...]] = ()
    plugin_name: ClassVar[str]
    plugin_version: ClassVar[str]

    def __init__(self, **params: Any) -> None:
        self.params = self.Params(**params)

    @property
    @abstractmethod
    def order(self) -> int: ...

    @property
    def bits_per_symbol(self) -> int:
        return int(round(np.log2(self.order)))

    @abstractmethod
    def craig_terms(self, quantity: str) -> list[CraigTerm]:
        """Craig representation of ``quantity`` in {"ser", "ber"} given Es/N0."""

    def ber_is_exact(self) -> bool:
        """False when the BER is the Gray approximation ``Ps / log2 M``."""
        return True

    @abstractmethod
    def constellation(self) -> NDArray[np.complex128]:
        """Unit-average-energy constellation; index ``i`` carries Gray label ``bits(i)``."""

    @abstractmethod
    def labels(self) -> NDArray[np.int64]:
        """Gray bit label (as integer) of each constellation point."""

    def describe(self) -> str:
        return f"{self.plugin_name}(M={self.order})"


class Metric(ABC):
    """A performance metric: a functional of the SNR distribution."""

    Params: ClassVar[type[Params]] = Params
    references: ClassVar[tuple[str, ...]] = ()
    plugin_name: ClassVar[str]
    plugin_version: ClassVar[str]
    #: "probability" metrics are compared in log scale; "rate" metrics in bits.
    kind: ClassVar[str] = "probability"
    needs_modulation: ClassVar[bool] = False

    def __init__(self, **params: Any) -> None:
        self.params = self.Params(**params)

    @property
    def label(self) -> str:
        return self.plugin_name


@dataclass
class Result:
    """Output of one engine for one (point, metric)."""

    value: float = float("nan")
    #: estimated absolute error (quadrature) or CI half-width (Monte Carlo)
    error: float = float("nan")
    ci_low: float = float("nan")
    ci_high: float = float("nan")
    status: str = "ok"  # ok | not_applicable | budget_exhausted | failed
    note: str = ""
    seconds: float = 0.0
    samples: int = 0
    events: int = 0
    diversity_order: float = float("nan")
    coding_gain: float = float("nan")

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Result:
        return cls(**d)

    @classmethod
    def na(cls, why: str) -> Result:
        return cls(status="not_applicable", note=why)
