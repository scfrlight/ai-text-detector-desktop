"""Supervised embedding classifier: multilingual-e5-small embeddings -> logistic regression
(or XGBoost, if ``embedding_xgb.json`` is shipped and selected in the weights file)."""
from __future__ import annotations

from pathlib import Path

from .. import config
from ..embeddings import embed
from ..text_utils import sentence_spans
from .base import Detector, DetectorResult, SpanScore
from ._common import linear_from, load_weights


class EmbeddingDetector(Detector):
    name = "embedding"
    label_key = "det_embedding"

    def __init__(self, model_id: str | None = None, spans: bool = True):
        self.model_id = model_id or config.MODELS["embedder"]
        self.required_models = (self.model_id,)
        self.spans = spans

    def _proba(self, w: dict, vecs):
        if w.get("backend") == "xgboost":
            import xgboost as xgb

            booster = xgb.Booster()
            booster.load_model(str(Path(config.WEIGHTS_DIR) / w["xgb_file"]))
            raw = booster.predict(xgb.DMatrix(vecs))
            cal = linear_from(w, "model").calibrator if "model" in w else None
            return [cal(float(r)) if cal else float(r) for r in raw]
        model = linear_from(w)
        return [model.predict_proba(list(map(float, v))) for v in vecs]

    def score(self, text: str, lang: str) -> DetectorResult:
        w = load_weights(self.name, lang)
        sps = sentence_spans(text) if self.spans else []
        # sentence windows of 3 for span scores (single sentences are too short for embeddings)
        windows = []
        for i in range(0, len(sps), 3):
            grp = sps[i:i + 3]
            windows.append((grp[0].start, grp[-1].end, text[grp[0].start:grp[-1].end]))
        vecs = embed([text] + [t for _, _, t in windows], self.model_id)
        if w is None:
            return DetectorResult(prob_ai=0.5, confidence=0.0, details={"calibrated": False})
        probs = self._proba(w, vecs)
        p = probs[0]
        spans = [SpanScore(a, b, q) for (a, b, _), q in zip(windows, probs[1:])]
        return DetectorResult(prob_ai=p, confidence=self.confidence_from_prob(p),
                              details={"model": self.model_id, "backend": w.get("backend", "logreg"), "calibrated": True},
                              per_span_scores=spans, raw_score=p)
