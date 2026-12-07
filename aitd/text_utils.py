"""Language-agnostic text utilities (sentence splitting, tokenisation, truncation)."""
from __future__ import annotations

import re
from dataclasses import dataclass

_WORD_RE = re.compile(r"[^\W\d_]+(?:[-'’][^\W\d_]+)*", re.UNICODE)
# Sentence boundary: ., !, ?, … followed by whitespace and an upper-case letter / quote / digit.
_SENT_RE = re.compile(r"(?<=[.!?…])[\"”»)]*\s+(?=[\"„«(]?[A-ZÁÄČĎÉÍĹĽŇÓÔŔŠŤÚÝŽА-ЯЁ0-9])")
# Common Slovak/English abbreviations that should not end a sentence.
_ABBR = {"napr", "tzv", "t.j", "resp", "atď", "pr", "st", "sv", "č", "str", "mr", "mrs", "dr", "prof",
         "ing", "mgr", "phd", "e.g", "i.e", "vs", "etc", "tj", "p", "r", "min", "max"}


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    text: str


def words(text: str) -> list[str]:
    return _WORD_RE.findall(text)


def word_count(text: str) -> int:
    return len(words(text))


def normalize_ws(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t\u00a0]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def sentence_spans(text: str) -> list[Span]:
    """Split text into sentences, returning character spans into the original string."""
    spans: list[Span] = []
    start = 0
    candidates = [m.end() for m in _SENT_RE.finditer(text)]
    # paragraph breaks are hard boundaries
    candidates += [m.end() for m in re.finditer(r"\n\s*\n", text)]
    for cut in sorted(set(candidates)):
        chunk = text[start:cut]
        tail_word = chunk.rstrip().rsplit(" ", 1)[-1].rstrip(".").lower() if chunk.strip() else ""
        if chunk.rstrip().endswith(".") and tail_word in _ABBR:
            continue
        s, e = _strip_bounds(text, start, cut)
        if e > s:
            spans.append(Span(s, e, text[s:e]))
        start = cut
    s, e = _strip_bounds(text, start, len(text))
    if e > s:
        spans.append(Span(s, e, text[s:e]))
    return spans


def _strip_bounds(text: str, s: int, e: int) -> tuple[int, int]:
    while s < e and text[s].isspace():
        s += 1
    while e > s and text[e - 1].isspace():
        e -= 1
    return s, e


def sentences(text: str) -> list[str]:
    return [s.text for s in sentence_spans(text)]


def truncate_words(text: str, max_words: int, min_words: int = 0) -> str:
    """Truncate at a sentence boundary so that the result has <= max_words words when possible."""
    out: list[str] = []
    n = 0
    for s in sentences(text):
        w = word_count(s)
        if n + w > max_words and n >= min_words:
            break
        out.append(s)
        n += w
    return " ".join(out)
