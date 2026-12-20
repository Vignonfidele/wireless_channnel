"""Plugin registry.

Every concrete channel, modulation and metric registers itself here under a
``(kind, name)`` key. The configuration schema, the CLI and the orchestrator
only talk to the registry, so adding a plugin never requires editing the core.

External packages expose plugins through the ``linkeval.plugins`` entry-point
group; each entry point is a module that is imported (and thereby registers its
classes) the first time the registry is queried.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from importlib import import_module
from importlib.metadata import entry_points
from typing import Any, TypeVar

KINDS = ("fading", "modulation", "metric")

T = TypeVar("T")


@dataclass(frozen=True)
class PluginInfo:
    kind: str
    name: str
    cls: type
    version: str = "1"
    references: tuple[str, ...] = field(default_factory=tuple)


_REGISTRY: dict[str, dict[str, PluginInfo]] = {k: {} for k in KINDS}
_LOADED = False


class RegistryError(ValueError, LookupError):
    pass


def register(kind: str, name: str, *, version: str = "1") -> Callable[[type[T]], type[T]]:
    """Class decorator that registers a plugin.

    ``version`` must be bumped whenever the plugin's numerical output changes;
    it is part of the cache key, so bumping it invalidates cached results.
    """
    if kind not in KINDS:
        raise RegistryError(f"unknown plugin kind {kind!r}; expected one of {KINDS}")

    def deco(cls: type[T]) -> type[T]:
        existing = _REGISTRY[kind].get(name)
        if existing is not None and existing.cls is not cls:
            raise RegistryError(f"{kind} plugin {name!r} already registered by {existing.cls}")
        refs = tuple(getattr(cls, "references", ()) or ())
        _REGISTRY[kind][name] = PluginInfo(kind, name, cls, version, refs)
        cls.plugin_name = name  # type: ignore[attr-defined]
        cls.plugin_version = version  # type: ignore[attr-defined]
        return cls

    return deco


def unregister(kind: str, name: str) -> None:
    """Remove a plugin (used by the GUI so a script can redefine its own plugins)."""
    _REGISTRY[kind].pop(name, None)


def _ensure_loaded() -> None:
    global _LOADED
    if _LOADED:
        return
    _LOADED = True
    import_module("linkeval.builtin")
    for ep in entry_points(group="linkeval.plugins"):
        if ep.value == "linkeval.builtin":
            continue
        ep.load()


def get(kind: str, name: str) -> PluginInfo:
    _ensure_loaded()
    try:
        return _REGISTRY[kind][name]
    except KeyError:
        avail = ", ".join(sorted(_REGISTRY.get(kind, {}))) or "none"
        raise RegistryError(f"no {kind} plugin named {name!r} (available: {avail})") from None


def available(kind: str) -> list[str]:
    _ensure_loaded()
    return sorted(_REGISTRY[kind])


def create(kind: str, name: str, **params: Any) -> Any:
    """Instantiate a plugin, validating ``params`` with its ``Params`` model."""
    info = get(kind, name)
    return info.cls(**params)


def all_plugins() -> list[PluginInfo]:
    _ensure_loaded()
    return [info for k in KINDS for info in _REGISTRY[k].values()]
