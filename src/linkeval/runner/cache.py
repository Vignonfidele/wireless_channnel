"""On-disk result cache: one JSON file per (point, metric, engine).

Key = SHA-256 of the canonical JSON of the resolved point configuration, the metric
configuration, the engine name and options, the plugin versions and the package
version. Bumping a plugin's ``version`` invalidates only its entries.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from ..core.interfaces import Result


def key(payload: dict[str, Any]) -> str:
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode()).hexdigest()


class Cache:
    def __init__(self, directory: str | Path | None) -> None:
        self.dir = Path(directory) if directory else None
        if self.dir:
            self.dir.mkdir(parents=True, exist_ok=True)
        self.hits = 0

    def _file(self, k: str) -> Path:
        assert self.dir is not None
        return self.dir / k[:2] / f"{k}.json"

    def get(self, k: str) -> Result | None:
        if not self.dir:
            return None
        f = self._file(k)
        if not f.exists():
            return None
        self.hits += 1
        return Result.from_dict(json.loads(f.read_text()))

    def put(self, k: str, res: Result) -> None:
        if not self.dir or res.status == "failed":
            return
        f = self._file(k)
        f.parent.mkdir(exist_ok=True)
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(res.to_dict(), default=float))
        tmp.replace(f)
