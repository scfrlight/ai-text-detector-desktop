"""Core Slovak detector: XLM-RoBERTa-base fine-tuned for AI-vs-human classification
(research/finetune_xlmr.py), with isotonic calibration fitted on the calibration split.

The fine-tuned weights (~1.1 GB) are not shipped in git. They are loaded from
``config.xlmr_dir()`` (default: <model cache>/xlmr-sk-detector, override with $AITD_XLMR_DIR),
and downloaded on first run from ``config.XLMR_HF_REPO`` / ``config.XLMR_URL`` when configured.
If no weights are present the detector reports ``calibrated=False`` and the ensemble falls back to
the variant trained without it.

Licence note: weights trained on BLUFF (CC BY-NC-SA 4.0) inherit its non-commercial restriction.
"""
from __future__ import annotations

import functools
import json
from pathlib import Path

from .. import config
from ..linear import Calibrator
from ..text_utils import sentence_spans
from .base import Detector, DetectorResult, SpanScore


@functools.lru_cache(maxsize=2)
def _load(path: str):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from ..compact import COMPACT_NAME, load_compact_model

    tok = AutoTokenizer.from_pretrained(path)
    if (Path(path) / COMPACT_NAME).exists() and not any(Path(path).glob("model.safetensors")):
        model = load_compact_model(path)
    else:
        model = AutoModelForSequenceClassification.from_pretrained(path).eval()
    cfg_p = Path(path) / "aitd_calibration.json"
    cfg = json.loads(cfg_p.read_text()) if cfg_p.exists() else {}
    torch.set_num_threads(max(1, torch.get_num_threads()))
    return tok, model, Calibrator.from_dict(cfg.get("calibrator")), int(cfg.get("max_len", 256))


def available(path: Path | None = None) -> bool:
    p = path or config.xlmr_dir()
    return (p / "config.json").exists() and any(p.glob("*.safetensors"))  # model.safetensors or model.compact.safetensors


class XLMRClassifierDetector(Detector):
    name = "xlmr_classifier"
    label_key = "det_xlmr_classifier"
    languages = ("sk",)

    def __init__(self, model_dir: str | None = None, spans: bool = True):
        self.model_dir = Path(model_dir) if model_dir else config.xlmr_dir()
        self.spans = spans

    def _probs(self, texts: list[str]) -> list[float]:
        import torch

        tok, model, cal, max_len = _load(str(self.model_dir))
        out = []
        with torch.no_grad():
            for i in range(0, len(texts), 8):
                enc = tok(texts[i:i + 8], truncation=True, max_length=max_len, padding=True, return_tensors="pt")
                out += [cal(float(v)) for v in torch.softmax(model(**enc).logits, -1)[:, 1]]
        return out

    def score(self, text: str, lang: str) -> DetectorResult:
        if not available(self.model_dir):
            return DetectorResult(prob_ai=0.5, confidence=0.0, details={"calibrated": False, "reason": "weights not installed"})
        windows = []
        if self.spans:
            sps = sentence_spans(text)
            for i in range(0, len(sps), 3):
                g = sps[i:i + 3]
                windows.append((g[0].start, g[-1].end, text[g[0].start:g[-1].end]))
        probs = self._probs([text] + [w[2] for w in windows])
        p = probs[0]
        return DetectorResult(prob_ai=p, confidence=self.confidence_from_prob(p),
                              details={"calibrated": True, "model_dir": str(self.model_dir)},
                              per_span_scores=[SpanScore(a, b, q) for (a, b, _), q in zip(windows, probs[1:])],
                              raw_score=p)
