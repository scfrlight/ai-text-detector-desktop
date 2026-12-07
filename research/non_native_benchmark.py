"""Benchmark on non-native Slovak writers (false-positive rate on human texts reported separately).

Expected layout (gitignored, never committed -- real student texts must not be pushed):
  samples/non-native/human/*.txt|.docx|.pdf   texts written by non-native Slovak writers (anonymised, with consent)
  samples/non-native/ai/*.txt|.docx|.pdf      AI versions (e.g. from research/non_native_generate.py)

Usage:
  python research/non_native_benchmark.py                  # full detector stack
  python research/non_native_benchmark.py --light          # stylometry only
Writes docs/results/non_native_results.{json,md} (aggregate numbers only, no text).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from aitd.parsers import SUPPORTED_EXT, read_file  # noqa: E402

DEFAULT_DIR = ROOT / "samples" / "non-native"


def collect(base: Path) -> list[tuple[str, int, str]]:
    out = []
    for sub, label in (("human", 0), ("ai", 1)):
        d = base / sub
        if not d.exists():
            continue
        for p in sorted(d.iterdir()):
            if p.suffix.lower() in SUPPORTED_EXT:
                txt = read_file(p).strip()
                if txt:
                    out.append((p.name, label, txt))
    return out


def run(base: Path, analyzer, n_boot: int = 1000) -> dict:
    from research.metrics import bootstrap, metrics_with_ci

    items = collect(base)
    if not items:
        return {"status": "empty", "message": f"no files in {base}/human or {base}/ai"}
    y, p, words, short = [], [], [], []
    per_det: dict[str, list[float]] = {}
    for _name, label, txt in items:
        r = analyzer.analyze(txt, lang="sk")
        y.append(label)
        p.append(r.prob_ai)
        words.append(r.n_words)
        short.append(r.too_short)
        for d, v in r.detectors.items():
            per_det.setdefault(d, []).append(v["prob_ai"])
    y, p = np.array(y), np.array(p)
    hum = y == 0
    res: dict = {"status": "ok", "n_human": int(hum.sum()), "n_ai": int((~hum).sum()),
                 "median_words": float(np.median(words)), "share_too_short": float(np.mean(short))}
    if hum.any():
        ph = p[hum]
        res["human_fpr"] = {}
        for t in (0.5, 0.65):
            fpr = float((ph >= t).mean())
            # Wilson-free percentile bootstrap over texts
            vals = [float((np.random.default_rng(i).choice(ph, len(ph)) >= t).mean()) for i in range(n_boot)]
            res["human_fpr"][f"@{t}"] = {"fpr": fpr, "ci95": [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]}
        res["human_uncertain_share"] = float(((ph > 0.35) & (ph < 0.65)).mean())
    if len(set(y)) == 2:
        res["ensemble"] = metrics_with_ci(y, p, n_boot=n_boot)
        res["per_detector_auroc"] = {d: bootstrap(y, np.array(v), lambda a, b: __import__("sklearn.metrics").metrics.roc_auc_score(a, b), n_boot=300)
                                     for d, v in per_det.items() if len(v) == len(y)}
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(DEFAULT_DIR))
    ap.add_argument("--light", action="store_true")
    a = ap.parse_args()
    from aitd.analyzer import DEFAULT_DETECTORS, Analyzer

    an = Analyzer(enabled=("stylometry",) if a.light else DEFAULT_DETECTORS)
    res = run(Path(a.dir), an)
    out = ROOT / "docs" / "results"
    out.mkdir(parents=True, exist_ok=True)
    (out / "non_native_results.json").write_text(json.dumps(res, indent=1))
    lines = ["# Non-native Slovak writers benchmark", ""]
    if res["status"] != "ok":
        lines.append(res["message"])
    else:
        lines.append(f"Human texts: {res['n_human']}, AI texts: {res['n_ai']}, median length {res['median_words']:.0f} words, "
                     f"{100 * res['share_too_short']:.0f}% under 150 words.")
        for k, v in res.get("human_fpr", {}).items():
            lines.append(f"- False-positive rate on non-native human texts {k}: {v['fpr']:.3f} (95% CI {v['ci95'][0]:.3f}-{v['ci95'][1]:.3f})")
        if "ensemble" in res:
            e = res["ensemble"]
            lines.append(f"- Ensemble AUROC: {e['auroc']:.3f} (95% CI {e['ci95']['auroc'][0]:.3f}-{e['ci95']['auroc'][1]:.3f}); "
                         f"TPR@1%FPR {e['tpr@1%fpr']:.3f}")
    (out / "non_native_results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
