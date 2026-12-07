"""Common detector interface and auto-registration.

Every detector is a subclass of :class:`Detector`. Subclasses are registered automatically
(``__init_subclass__``) when their module is imported; :func:`aitd.detectors.load_all`
imports every module in this package, so adding a new detector is a matter of dropping a new
file into ``aitd/detectors/`` -- no core code changes.
"""
from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, ClassVar

_REGISTRY: dict[str, type["Detector"]] = {}


@dataclass
class SpanScore:
    """A character span of the input with an AI-likeness score in [0, 1]."""

    start: int
    end: int
    score: float

    def to_dict(self) -> dict[str, Any]:
        return {"start": self.start, "end": self.end, "score": round(float(self.score), 4)}


@dataclass
class DetectorResult:
    prob_ai: float                      # calibrated P(AI | text) for this detector alone, in [0, 1]
    confidence: float                   # 0..1, how far from the decision boundary / reliability of input
    details: dict[str, Any] = field(default_factory=dict)  # raw features and scores
    per_span_scores: list[SpanScore] = field(default_factory=list)
    raw_score: float | None = None      # detector-native score (e.g. Binoculars ratio) used by the ensemble

    def to_dict(self) -> dict[str, Any]:
        return {
            "prob_ai": float(self.prob_ai),
            "confidence": float(self.confidence),
            "details": self.details,
            "per_span_scores": [s.to_dict() for s in self.per_span_scores],
            "raw_score": None if self.raw_score is None else float(self.raw_score),
        }


class Detector(ABC):
    """Base class. Subclasses must set ``name`` and implement :meth:`score`."""

    name: ClassVar[str] = ""
    #: human readable label key in the i18n tables
    label_key: ClassVar[str] = ""
    #: languages the detector is calibrated for
    languages: ClassVar[tuple[str, ...]] = ("sk", "en")
    #: Hugging Face model ids that must be present locally
    required_models: ClassVar[tuple[str, ...]] = ()
    #: set False for abstract intermediate classes
    register: ClassVar[bool] = True

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if cls.__dict__.get("register", True) and cls.name:
            if cls.name in _REGISTRY and _REGISTRY[cls.name] is not cls:
                raise ValueError(f"duplicate detector name {cls.name!r}")
            _REGISTRY[cls.name] = cls

    def supports(self, lang: str) -> bool:
        return lang in self.languages

    @abstractmethod
    def score(self, text: str, lang: str) -> DetectorResult:
        """Return a :class:`DetectorResult` for ``text`` written in ``lang``."""

    # helpers -------------------------------------------------------------------
    @staticmethod
    def confidence_from_prob(p: float) -> float:
        """Distance from 0.5 rescaled to [0, 1]."""
        return float(min(1.0, abs(p - 0.5) * 2))


def registry() -> dict[str, type[Detector]]:
    return dict(_REGISTRY)


def sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    z = math.exp(x)
    return z / (1.0 + z)
