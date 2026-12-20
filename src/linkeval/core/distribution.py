"""Distribution of the instantaneous SNR ``gamma = gamma_bar * X``.

This is the single object every engine consumes. It only rescales the
normalised :class:`~linkeval.core.interfaces.FadingModel`:

    f_gamma(g) = f_X(g / gamma_bar) / gamma_bar
    F_gamma(g) = F_X(g / gamma_bar)
    M_gamma(s) = M_X(s * gamma_bar)

Phase 3 adds composition (combining, shadowing, interference) by returning other
implementations with the same methods.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from .interfaces import FadingModel, FloatArray, NearZero


@dataclass(frozen=True)
class SNRDistribution:
    fading: FadingModel
    gamma_bar: float  # average Es/N0 per branch, linear

    @property
    def deterministic(self) -> bool:
        return self.fading.deterministic

    def pdf(self, g: ArrayLike) -> FloatArray:
        g = np.asarray(g, dtype=float)
        return self.fading.pdf(g / self.gamma_bar) / self.gamma_bar

    def cdf(self, g: ArrayLike) -> FloatArray:
        return self.fading.cdf(np.asarray(g, dtype=float) / self.gamma_bar)

    def mgf(self, s: ArrayLike) -> FloatArray:
        return self.fading.mgf(np.asarray(s, dtype=float) * self.gamma_bar)

    def ppf(self, p: ArrayLike) -> FloatArray:
        return self.gamma_bar * self.fading.ppf(p)

    def sample(self, n: int, rng: np.random.Generator) -> FloatArray:
        return self.gamma_bar * self.fading.sample(n, rng)

    def near_zero(self) -> NearZero:
        """Near-zero behaviour of the *normalised* power X (independent of gamma_bar)."""
        return self.fading.near_zero()
