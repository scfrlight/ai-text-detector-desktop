"""Helpers shared by detector plugins (not a plugin itself)."""
from __future__ import annotations

import functools
import json
from pathlib import Path

from .. import config
from ..linear import LinearModel


@functools.lru_cache(maxsize=None)
def load_weights(name: str, lang: str) -> dict | None:
    """Load ``aitd/weights/<name>.<lang>.json`` falling back to ``<name>.json``."""
    for fn in (f"{name}.{lang}.json", f"{name}.json"):
        p = Path(config.WEIGHTS_DIR) / fn
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
    return None


def linear_from(weights: dict | None, key: str = "model") -> LinearModel | None:
    if not weights or key not in weights:
        return None
    return LinearModel.from_dict(weights[key])
