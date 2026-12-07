"""Fast-DetectGPT (Bao et al., ICLR 2024), analytic sampling-discrepancy criterion.
Scoring model = observer (base LM); reference/sampling distribution = performer (instruct LM)."""
from __future__ import annotations

from .. import config
from ..lm import fast_detectgpt_score, pair_stats, token_slices_for_spans
from ..text_utils import sentence_spans
from .base import Detector, DetectorResult, SpanScore
from ._common import linear_from, load_weights


class FastDetectGPTDetector(Detector):
    name = "fast_detectgpt"
    label_key = "det_fast_detectgpt"

    def __init__(self, scorer: str | None = None, reference: str | None = None):
        self.scorer = scorer or config.MODELS["fdg_scorer"]
        self.reference = reference or config.MODELS["fdg_reference"]
        self.required_models = (self.scorer, self.reference)

    def score(self, text: str, lang: str) -> DetectorResult:
        s = pair_stats(text, self.scorer, self.reference)
        mode = "perf" if self.reference != self.scorer else "self"
        d = fast_detectgpt_score(s, reference=mode)
        model = linear_from(load_weights(self.name, lang))
        p = model.predict_proba([d]) if model else (1.0 if d > 2.0 else 0.0)
        spans = []
        if model is not None:
            sps = sentence_spans(text)
            for sp, sl in zip(sps, token_slices_for_spans(s, sps)):
                n = sl.stop - sl.start
                if n >= 3:
                    # sentence-level discrepancy scales with sqrt(length); rescale to document length
                    scale = (len(s.ll_obs) / n) ** 0.5
                    spans.append(SpanScore(sp.start, sp.end, model.predict_proba([fast_detectgpt_score(s, sl, mode) * scale])))
        return DetectorResult(prob_ai=p, confidence=self.confidence_from_prob(p) if model else 0.0,
                              details={"discrepancy": d, "scorer": self.scorer, "reference": self.reference,
                                       "calibrated": model is not None},
                              per_span_scores=spans, raw_score=d)
