"""Language identification for sk / cs / en / ru.

Uses ``lingua-language-detector`` (offline, Apache-2.0) when installed, otherwise a small
character/stop-word heuristic that is sufficient to distinguish the supported languages.
"""
from __future__ import annotations

import functools
import re

_SK_CHARS = set("ľĺŕôä")
_CS_CHARS = set("ěřů")
_SK_WORDS = {"je", "a", "na", "sa", "že", "ako", "aj", "ktorý", "ktoré", "ktorá", "pre", "alebo", "nie", "tak", "môže",
             "však", "sú", "bolo", "bol", "ich", "ale", "keď", "iba", "veľmi", "tiež"}
_EN_WORDS = {"the", "and", "of", "to", "is", "in", "that", "it", "for", "with", "as", "was", "on", "are", "this"}
_CS_WORDS = {"jsou", "který", "které", "která", "také", "jako", "není", "byl", "bylo", "však", "když", "pouze", "velmi"}


@functools.lru_cache(maxsize=1)
def _lingua():
    try:
        from lingua import Language, LanguageDetectorBuilder

        langs = [Language.SLOVAK, Language.CZECH, Language.ENGLISH, Language.RUSSIAN]
        return LanguageDetectorBuilder.from_languages(*langs).build(), {
            Language.SLOVAK: "sk", Language.CZECH: "cs", Language.ENGLISH: "en", Language.RUSSIAN: "ru"}
    except Exception:  # pragma: no cover - optional dependency
        return None


def heuristic(text: str) -> str:
    sample = text[:5000]
    cyr = len(re.findall(r"[А-Яа-яЁё]", sample))
    lat = len(re.findall(r"[A-Za-zÀ-žĺľŕôäěřů]", sample))
    if cyr > lat:
        return "ru"
    toks = re.findall(r"\w+", sample.lower())
    sk = sum(t in _SK_WORDS for t in toks) + 3 * sum(ch in _SK_CHARS for ch in sample.lower())
    cs = sum(t in _CS_WORDS for t in toks) + 3 * sum(ch in _CS_CHARS for ch in sample.lower())
    en = sum(t in _EN_WORDS for t in toks)
    best = max((sk, "sk"), (cs, "cs"), (en, "en"))
    return best[1] if best[0] > 0 else "unknown"


def detect(text: str) -> str:
    lg = _lingua()
    if lg is not None:
        det, m = lg
        r = det.detect_language_of(text[:5000])
        if r is not None:
            return m[r]
    return heuristic(text)
