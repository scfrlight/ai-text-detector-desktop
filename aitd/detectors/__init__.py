"""Detector plugins. Importing :func:`load_all` registers every module in this package."""
from __future__ import annotations

import importlib
import pkgutil

from .base import Detector, DetectorResult, SpanScore, registry

__all__ = ["Detector", "DetectorResult", "SpanScore", "registry", "load_all", "create"]

_SKIP = {"base"}
# Built-in plugins, listed explicitly because pkgutil cannot enumerate modules inside a frozen
# (PyInstaller) app. Third-party/new plugin files are still auto-discovered by pkgutil below.
BUILTIN = ("xlmr_classifier", "stylometry", "perplexity", "binoculars", "fast_detectgpt", "embedding")


def load_all() -> dict[str, type[Detector]]:
    for name in BUILTIN:
        importlib.import_module(f"{__name__}.{name}")
    for m in pkgutil.iter_modules(__path__):
        if m.name not in _SKIP and not m.name.startswith("_"):
            importlib.import_module(f"{__name__}.{m.name}")
    return registry()


def create(name: str, **kwargs) -> Detector:
    load_all()
    return registry()[name](**kwargs)
