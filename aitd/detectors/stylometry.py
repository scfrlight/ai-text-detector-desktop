"""Model-free stylometric detector: lexical diversity (TTR, MTLD), n-gram repetition,
sentence-length statistics, punctuation profile -> logistic regression."""
from __future__ import annotations

from ..features import stylometry as F
from ..text_utils import sentence_spans
from .base import Detector, DetectorResult, SpanScore
from ._common import linear_from, load_weights


class StylometryDetector(Detector):
    name = "stylometry"
    label_key = "det_stylometry"

    def score(self, text: str, lang: str) -> DetectorResult:
        feats = F.extract(text)
        w = load_weights(self.name, lang)
        model = linear_from(w)
        if model is None:
            p, calibrated = 0.5, False
        else:
            p, calibrated = model.predict_proba(feats), True
        spans = []
        span_model = linear_from(w, "span_model")
        if span_model is not None:
            for sp in sentence_spans(text):
                spans.append(SpanScore(sp.start, sp.end, span_model.predict_proba(F.extract(sp.text))))
        return DetectorResult(prob_ai=p, confidence=self.confidence_from_prob(p) if calibrated else 0.0,
                              details={"features": feats, "calibrated": calibrated},
                              per_span_scores=spans, raw_score=model.decision([feats.get(f) for f in model.features]) if model else None)
