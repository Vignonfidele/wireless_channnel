"""Imports every built-in plugin so that it registers itself."""

from .channels.fading import basic as _fading_basic  # noqa: F401
from .metrics import standard as _metrics_standard  # noqa: F401
from .transceiver.modulation import coherent as _mod_coherent  # noqa: F401
