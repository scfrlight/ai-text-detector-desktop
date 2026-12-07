"""Meta-classifier over detector outputs + probability calibration."""
from __future__ import annotations

import json
import math
from pathlib import Path

from . import config
from .linear import LinearModel


def logit(p: float, eps: float = 1e-4) -> float:
    p = min(max(p, eps), 1 - eps)
    return math.log(p / (1 - p))


class Ensemble:
    def __init__(self, model: LinearModel | None, detectors: list[str]):
        self.model = model
        self.detectors = detectors

    @classmethod
    def load(cls, lang: str, with_xlmr: bool = False) -> "Ensemble":
        names = [f"ensemble_xlmr.{lang}.json"] if with_xlmr else []
        for fn in names + [f"ensemble.{lang}.json", "ensemble.json"]:
            p = Path(config.WEIGHTS_DIR) / fn
            if p.exists():
                d = json.loads(p.read_text(encoding="utf-8"))
                return cls(LinearModel.from_dict(d["model"]), d["detectors"])
        return cls(None, [])

    def combine(self, probs: dict[str, float]) -> float:
        """Combine per-detector probabilities. Missing detectors are mean-imputed by the model."""
        if self.model is None or not self.detectors:
            vals = list(probs.values())
            return sum(vals) / len(vals) if vals else 0.5
        x = [logit(probs[d]) if d in probs else float("nan") for d in self.detectors]
        return self.model.predict_proba(x)


def verdict(p: float, low: float = config.UNCERTAIN_LOW, high: float = config.UNCERTAIN_HIGH) -> str:
    if p >= high:
        return "ai"
    if p <= low:
        return "human"
    return "uncertain"
