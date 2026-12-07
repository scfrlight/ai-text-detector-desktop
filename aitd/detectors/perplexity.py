"""Statistical LM detector: perplexity and burstiness (variance of per-sentence perplexity)
under a local causal LM (default Qwen2.5-1.5B), plus token-rank / entropy statistics."""
from __future__ import annotations

import math

import numpy as np

from .. import config
from ..lm import PairStats, pair_stats, token_slices_for_spans
from ..text_utils import sentence_spans
from .base import Detector, DetectorResult, SpanScore, sigmoid
from ._common import linear_from, load_weights

FEATURES = ["mean_ll", "std_ll", "burstiness", "sent_ppl_cv", "max_sent_nll", "min_sent_nll", "mean_entropy",
            "mean_log_rank", "top1_frac", "top10_frac", "ll_minus_neg_entropy"]


def perplexity_features(s: PairStats, text: str) -> tuple[dict[str, float], list[tuple[int, int, float]]]:
    ll = s.ll_obs
    spans = sentence_spans(text)
    sls = token_slices_for_spans(s, spans)
    sent_nll = []
    sent_out = []
    for sp, sl in zip(spans, sls):
        if sl.stop - sl.start >= 3:
            v = float(-ll[sl].mean())
            sent_nll.append(v)
            sent_out.append((sp.start, sp.end, v))
    sn = np.array(sent_nll) if sent_nll else np.array([float(-ll.mean())])
    ppl = np.exp(np.clip(sn, None, 30))
    feats = {
        "mean_ll": float(ll.mean()),
        "std_ll": float(ll.std()),
        "burstiness": float(sn.std() / sn.mean()) if sn.mean() > 0 else 0.0,
        "sent_ppl_cv": float(ppl.std() / ppl.mean()) if ppl.mean() > 0 else 0.0,
        "max_sent_nll": float(sn.max()),
        "min_sent_nll": float(sn.min()),
        "mean_entropy": float(s.ent_obs.mean()),
        "mean_log_rank": float(np.log1p(s.rank_obs).mean()),
        "top1_frac": float((s.rank_obs == 0).mean()),
        "top10_frac": float((s.rank_obs < 10).mean()),
        "ll_minus_neg_entropy": float((ll + s.ent_obs).mean()),
    }
    return feats, sent_out


class PerplexityDetector(Detector):
    name = "perplexity"
    label_key = "det_perplexity"

    def __init__(self, model_id: str | None = None):
        self.model_id = model_id or config.MODELS["ppl_lm"]
        self.required_models = (self.model_id,)

    def score(self, text: str, lang: str) -> DetectorResult:
        s = pair_stats(text, config.MODELS["bino_observer"] if self.model_id == config.MODELS["bino_observer"] else self.model_id,
                       config.MODELS["bino_performer"] if self.model_id == config.MODELS["bino_observer"] else None)
        feats, sent = perplexity_features(s, text)
        w = load_weights(self.name, lang)
        model = linear_from(w)
        p = model.predict_proba(feats) if model else 0.5
        spans = []
        sp_cfg = (w or {}).get("span")
        for a, b, nll in sent:
            # lower sentence NLL (more predictable) -> more AI-like
            z = (sp_cfg["center"] - nll) / sp_cfg["scale"] if sp_cfg else 0.0
            spans.append(SpanScore(a, b, sigmoid(z)))
        return DetectorResult(prob_ai=p, confidence=self.confidence_from_prob(p) if model else 0.0,
                              details={"features": feats, "perplexity": math.exp(-feats["mean_ll"]),
                                       "model": self.model_id, "calibrated": model is not None},
                              per_span_scores=spans,
                              raw_score=model.decision([feats[f] for f in model.features]) if model else None)
