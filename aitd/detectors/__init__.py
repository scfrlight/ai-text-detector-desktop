"""Detector plugins. Importing :func:`load_all` registers every module in this package."""
from __future__ import annotations

import importlib
import pkgutil

from .base import Detector, DetectorResult, SpanScore, registry

__all__ = ["Detector", "DetectorResult", "SpanScore", "registry", "load_all", "create"]

_SKIP = {"base"}


def load_all() -> dict[str, type[Detector]]:
    for m in pkgutil.iter_modules(__path__):
        if m.name not in _SKIP and not m.name.startswith("_"):
            importlib.import_module(f"{__name__}.{m.name}")
    return registry()


def create(name: str, **kwargs) -> Detector:
    load_all()
    return registry()[name](**kwargs)
