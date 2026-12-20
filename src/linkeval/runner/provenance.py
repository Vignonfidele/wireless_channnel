"""Provenance stored with every result set (reproducibility)."""

from __future__ import annotations

import datetime as _dt
import platform
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from .. import __version__

_DEPS = ("numpy", "scipy", "mpmath", "pydantic", "xarray")


def _git(root: Path) -> dict[str, Any]:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=root,
                capture_output=True,
                text=True,
                timeout=5,
                check=True,
            ).stdout.strip()
        )
        return {"commit": commit, "dirty": dirty}
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "dirty": None}


def collect(config: dict[str, Any]) -> dict[str, Any]:
    deps: dict[str, str | None] = {}
    for d in _DEPS:
        try:
            deps[d] = version(d)
        except PackageNotFoundError:
            deps[d] = None
    return {
        "linkeval_version": __version__,
        "git": _git(Path(__file__).resolve().parent),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "dependencies": deps,
        "timestamp_utc": _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds"),
        "config": config,
    }
