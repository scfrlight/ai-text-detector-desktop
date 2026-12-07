"""Reference-free quality estimation of the EN->SK machine translation (CPU).

Model: Unbabel/wmt20-comet-qe-da (open, XLM-R large based, reference-free). The newer
Unbabel/wmt22-cometkiwi-da is gated on Hugging Face (licence acceptance + login), so it is not used
by default. Runs in a separate venv because unbabel-comet pins its own dependencies:

  uv venv -p 3.11 .venv-comet && source .venv-comet/bin/activate
  uv pip install --index-url https://download.pytorch.org/whl/cpu torch==2.5.1
  uv pip install unbabel-comet "setuptools<70"
  python research/data/comet_qe.py --n 400            # sentence sample per class

Writes docs/results/mt_quality.json and data/raw/hc3_mt_spotcheck.jsonl (20 random segments for
manual spot checks).
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--segments", default="data/raw/hc3_mt_segments.jsonl")
    ap.add_argument("--n", type=int, default=400, help="segments per class (human / AI)")
    ap.add_argument("--model", default="Unbabel/wmt20-comet-qe-da")
    ap.add_argument("--threads", type=int, default=6)
    a = ap.parse_args()
    import torch
    from comet import download_model, load_from_checkpoint

    torch.set_num_threads(a.threads)
    segs = [json.loads(l) for l in open(ROOT / a.segments, encoding="utf-8")]
    segs = [s for s in segs if len(s["src"].split()) >= 3]
    rng = random.Random(0)
    by = {0: [s for s in segs if s["label"] == 0], 1: [s for s in segs if s["label"] == 1]}
    sample = []
    for lab, lst in by.items():
        rng.shuffle(lst)
        sample += lst[: a.n]
    model = load_from_checkpoint(download_model(a.model))
    out = model.predict([{"src": s["src"], "mt": s["mt"]} for s in sample], batch_size=16, gpus=0, progress_bar=False)
    scores = list(out.scores)
    res = {"model": a.model, "n_segments": len(sample)}
    for lab, name in ((0, "human"), (1, "ai")):
        v = [sc for sc, s in zip(scores, sample) if s["label"] == lab]
        res[name] = {"n": len(v), "mean": statistics.mean(v), "median": statistics.median(v),
                     "p10": sorted(v)[len(v) // 10]}
    (ROOT / "docs/results").mkdir(parents=True, exist_ok=True)
    (ROOT / "docs/results/mt_quality.json").write_text(json.dumps(res, indent=1))
    spot = rng.sample(list(zip(scores, sample)), 20)
    with open(ROOT / "data/raw/hc3_mt_spotcheck.jsonl", "w", encoding="utf-8") as f:
        for sc, s in spot:
            f.write(json.dumps({"score": sc, **s}, ensure_ascii=False) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
