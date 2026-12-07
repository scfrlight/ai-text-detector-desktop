"""High-level analysis pipeline used by the UI, the CLI and the research scripts."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

from . import config, detectors
from .ensemble import Ensemble, verdict
from .langdetect import detect as detect_lang
from .text_utils import normalize_ws, word_count

DEFAULT_DETECTORS = ("xlmr_classifier", "stylometry", "perplexity", "binoculars", "fast_detectgpt", "embedding")


@dataclass
class AnalysisResult:
    text: str
    lang: str                          # language identified internally (informational only)
    n_words: int
    prob_ai: float
    verdict: str                       # ai | human | uncertain
    too_short: bool
    detection_lang: str = config.DETECTION_LANG
    detectors: dict[str, dict[str, Any]] = field(default_factory=dict)
    spans: list[dict[str, Any]] = field(default_factory=list)  # merged span scores
    errors: dict[str, str] = field(default_factory=dict)
    elapsed_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


def _merge_spans(results: dict[str, dict[str, Any]], weights: dict[str, float] | None = None) -> list[dict[str, Any]]:
    """Average span scores over detectors on a common sentence grid (the finest boundaries)."""
    cuts: set[int] = set()
    for r in results.values():
        for s in r.get("per_span_scores", []):
            cuts.update((s["start"], s["end"]))
    pts = sorted(cuts)
    merged = []
    for a, b in zip(pts, pts[1:]):
        tot = wsum = 0.0
        for name, r in results.items():
            w = (weights or {}).get(name, 1.0)
            for s in r.get("per_span_scores", []):
                if s["start"] <= a and b <= s["end"]:
                    tot += w * s["score"]
                    wsum += w
        if wsum:
            merged.append({"start": a, "end": b, "score": tot / wsum})
    return merged


class Analyzer:
    def __init__(self, enabled: tuple[str, ...] = DEFAULT_DETECTORS, detector_kwargs: dict | None = None):
        reg = detectors.load_all()
        self.detectors = {n: reg[n](**(detector_kwargs or {}).get(n, {})) for n in enabled if n in reg}
        self._ens: dict[str, Ensemble] = {}

    def ensemble(self, lang: str, with_xlmr: bool = False) -> Ensemble:
        key = (lang, with_xlmr)
        if key not in self._ens:
            self._ens[key] = Ensemble.load(lang, with_xlmr)
        return self._ens[key]

    def analyze(self, text: str, lang: str | None = None,
                progress: Callable[[str, int, int], None] | None = None) -> AnalysisResult:
        t0 = time.time()
        text = normalize_ws(text)
        # Detection is Slovak-only: the identified language is informational and never changes the models.
        lang = lang or detect_lang(text)
        n_words = word_count(text)
        eff_lang = config.DETECTION_LANG
        results: dict[str, dict[str, Any]] = {}
        errors: dict[str, str] = {}
        names = list(self.detectors)
        for i, name in enumerate(names):
            if progress:
                progress(name, i, len(names))
            try:
                results[name] = self.detectors[name].score(text, eff_lang).to_dict()
            except Exception as e:  # keep going with the remaining detectors
                errors[name] = f"{type(e).__name__}: {e}"
        if progress:
            progress("ensemble", len(names), len(names))
        probs = {n: r["prob_ai"] for n, r in results.items() if r["details"].get("calibrated", True)}
        p = self.ensemble(eff_lang, with_xlmr="xlmr_classifier" in probs).combine(probs)
        too_short = n_words < config.MIN_WORDS
        v = verdict(p)
        return AnalysisResult(text=text, lang=lang, n_words=n_words, prob_ai=p, verdict=v, too_short=too_short,
                              detectors=results, spans=_merge_spans(results),
                              errors=errors, elapsed_s=time.time() - t0)
