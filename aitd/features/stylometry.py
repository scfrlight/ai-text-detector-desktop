"""Model-free stylometric / linguistic features (language-agnostic, Unicode-aware)."""
from __future__ import annotations

import math
import re
from collections import Counter

from ..text_utils import sentences, words

FEATURES = [
    "n_words", "ttr", "mtld", "hapax_ratio", "avg_word_len", "sent_len_mean", "sent_len_std", "sent_len_cv",
    "rep_bigram", "rep_trigram", "punct_per_word", "comma_per_word", "upper_ratio", "digit_ratio",
    "paragraph_len_cv", "func_word_ratio",
]

# Very frequent function words (sk + en); used only as a ratio feature.
_FUNC = set("""a aj ale alebo ako by do je ktorý ktorá ktoré na nie od po pre pri s sa si so to tak v vo z za že
the of and to in is that it for as with was on be by this are or an at from""".split())


def mtld(tokens: list[str], threshold: float = 0.72) -> float:
    """Measure of Textual Lexical Diversity (McCarthy & Jarvis, 2010), bidirectional average."""
    if len(tokens) < 10:
        return float("nan")

    def one_pass(seq: list[str]) -> float:
        factors, types, count = 0.0, set(), 0
        for t in seq:
            count += 1
            types.add(t)
            if len(types) / count <= threshold:
                factors += 1
                types, count = set(), 0
        if count > 0:
            ttr = len(types) / count
            factors += (1 - ttr) / (1 - threshold) if ttr != 1 else 0
        return len(seq) / factors if factors > 0 else float(len(seq))

    return (one_pass(tokens) + one_pass(tokens[::-1])) / 2


def _rep_ngram(tokens: list[str], n: int) -> float:
    grams = [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]
    if not grams:
        return 0.0
    c = Counter(grams)
    return sum(v for v in c.values() if v > 1) / len(grams)


def _cv(xs: list[float]) -> float:
    if len(xs) < 2:
        return 0.0
    m = sum(xs) / len(xs)
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))
    return sd / m if m else 0.0


def extract(text: str) -> dict[str, float]:
    toks = [w.lower() for w in words(text)]
    n = len(toks) or 1
    sents = sentences(text) or [text]
    slen = [len(words(s)) for s in sents]
    m = sum(slen) / len(slen)
    sd = math.sqrt(sum((x - m) ** 2 for x in slen) / max(1, len(slen) - 1))
    paras = [p for p in re.split(r"\n\s*\n", text) if p.strip()]
    letters = [ch for ch in text if ch.isalpha()]
    c = Counter(toks)
    return {
        "n_words": float(len(toks)),
        "ttr": len(c) / n,
        "mtld": mtld(toks),
        "hapax_ratio": sum(1 for v in c.values() if v == 1) / n,
        "avg_word_len": sum(len(t) for t in toks) / n,
        "sent_len_mean": m,
        "sent_len_std": sd,
        "sent_len_cv": sd / m if m else 0.0,
        "rep_bigram": _rep_ngram(toks, 2),
        "rep_trigram": _rep_ngram(toks, 3),
        "punct_per_word": sum(1 for ch in text if ch in ".,;:!?—–-()\"'„“”«»") / n,
        "comma_per_word": text.count(",") / n,
        "upper_ratio": sum(1 for ch in letters if ch.isupper()) / max(1, len(letters)),
        "digit_ratio": sum(1 for ch in text if ch.isdigit()) / max(1, len(text)),
        "paragraph_len_cv": _cv([len(words(p)) for p in paras]),
        "func_word_ratio": sum(1 for t in toks if t in _FUNC) / n,
    }
