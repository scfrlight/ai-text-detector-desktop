"""Command-line interface: python -m aitd.cli FILE_OR_TEXT [--json] [--light]"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .analyzer import DEFAULT_DETECTORS, Analyzer
from .parsers import read_file


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Estimate whether a text is AI-generated (probability, not proof).")
    ap.add_argument("input", help="path to .txt/.docx/.pdf or '-' for stdin")
    ap.add_argument("--lang", default=None)
    ap.add_argument("--light", action="store_true", help="stylometry only (no models)")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    text = sys.stdin.read() if a.input == "-" else read_file(Path(a.input))
    an = Analyzer(enabled=("stylometry",) if a.light else DEFAULT_DETECTORS)
    r = an.analyze(text, lang=a.lang).to_dict()
    if a.json:
        print(json.dumps(r, ensure_ascii=False, indent=1, default=float))
    else:
        print(f"lang={r['lang']} words={r['n_words']} P(AI)={r['prob_ai']:.3f} verdict={r['verdict']}"
              f"{' (too short)' if r['too_short'] else ''}")
        for n, d in r["detectors"].items():
            print(f"  {n:15s} {d['prob_ai']:.3f}")
        if r["errors"]:
            print("errors:", r["errors"])
        print("This is a probability, not proof.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
