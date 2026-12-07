"""Binoculars (Hans et al., ICML 2024): ratio of performer log-perplexity to observer/performer
cross-perplexity. Zero-shot; the decision threshold is calibrated on Slovak data."""
from __future__ import annotations

from .. import config
from ..lm import binoculars_score, pair_stats, token_slices_for_spans
from ..text_utils import sentence_spans
from .base import Detector, DetectorResult, SpanScore
from ._common import linear_from, load_weights


class BinocularsDetector(Detector):
    name = "binoculars"
    label_key = "det_binoculars"

    def __init__(self, observer: str | None = None, performer: str | None = None):
        self.observer = observer or config.MODELS["bino_observer"]
        self.performer = performer or config.MODELS["bino_performer"]
        self.required_models = (self.observer, self.performer)

    def score(self, text: str, lang: str) -> DetectorResult:
        s = pair_stats(text, self.observer, self.performer)
        b = binoculars_score(s)
        model = linear_from(load_weights(self.name, lang))
        p = model.predict_proba([b]) if model else (1.0 if b < 0.9 else 0.0)
        spans = []
        if model is not None:
            sps = sentence_spans(text)
            for sp, sl in zip(sps, token_slices_for_spans(s, sps)):
                if sl.stop - sl.start >= 3:
                    spans.append(SpanScore(sp.start, sp.end, model.predict_proba([binoculars_score(s, sl)])))
        return DetectorResult(prob_ai=p, confidence=self.confidence_from_prob(p) if model else 0.0,
                              details={"binoculars_score": b, "observer": self.observer, "performer": self.performer,
                                       "calibrated": model is not None},
                              per_span_scores=spans, raw_score=b)
