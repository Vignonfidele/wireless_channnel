"""linkeval: performance evaluation of wireless and satellite links."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("linkeval")
except PackageNotFoundError:  # running from a source tree
    __version__ = "0.2.0.dev0"

__all__ = ["__version__"]
