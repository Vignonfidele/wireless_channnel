"""Dotted paths into nested dicts/lists, e.g. ``channel.fading.m`` or ``metrics.0.rate``."""

from __future__ import annotations

from typing import Any


def _step(node: Any, part: str) -> Any:
    if isinstance(node, list):
        return node[int(part)]
    return node[part]


def get_path(data: Any, path: str) -> Any:
    node = data
    for part in path.split("."):
        node = _step(node, part)
    return node


def set_path(data: Any, path: str, value: Any) -> None:
    parts = path.split(".")
    node = data
    for part in parts[:-1]:
        node = _step(node, part)
    last = parts[-1]
    if isinstance(node, list):
        node[int(last)] = value
    else:
        if last not in node:
            raise KeyError(path)
        node[last] = value
