"""Translate English human/AI pairs (HC3) to Slovak with Helsinki-NLP/opus-mt-en-sk (MarianMT, CPU).

Both classes go through the *same* MT system, so translation artefacts are shared by human and AI
texts. This keeps the label signal partly intact but compresses stylistic differences
("translationese"), see docs/data_card.md.

Usage:
  python research/data/translate_en_sk.py --inp data/raw/hc3_en.jsonl --out data/raw/hc3_mt_sk.jsonl --n-pairs 300
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import MarianMTModel, MarianTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from aitd.text_utils import sentences  # noqa: E402

MT = "Helsinki-NLP/opus-mt-en-sk"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", default="data/raw/hc3_en.jsonl")
    ap.add_argument("--out", default="data/raw/hc3_mt_sk.jsonl")
    ap.add_argument("--n-pairs", type=int, default=300)
    ap.add_argument("--threads", type=int, default=3)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    tok = MarianTokenizer.from_pretrained(MT)
    model = MarianMTModel.from_pretrained(MT).eval()
    rows = [json.loads(l) for l in open(ROOT / a.inp, encoding="utf-8")][: 2 * a.n_pairs]
    seg_log = open(ROOT / "data/raw/hc3_mt_segments.jsonl", "w", encoding="utf-8")
    with open(ROOT / a.out, "w", encoding="utf-8") as f:
        for i, r in enumerate(rows):
            src = sentences(r["text"])
            out = []
            for j in range(0, len(src), 16):
                b = src[j: j + 16]
                enc = tok(b, return_tensors="pt", padding=True, truncation=True, max_length=256)
                with torch.no_grad():
                    gen = model.generate(**enc, num_beams=2, max_new_tokens=256)
                out += tok.batch_decode(gen, skip_special_tokens=True)
            for s, t in zip(src, out):
                seg_log.write(json.dumps(dict(id=r["id"], label=r["label"], src=s, mt=t), ensure_ascii=False) + "\n")
            rec = dict(r)
            rec.update(id=r["id"] + "-sk", text=" ".join(out), lang="sk", source="hc3_mt_sk", text_en=r["text"],
                       translator=MT)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if i % 50 == 0:
                print(i, len(rows), flush=True)
    seg_log.close()


if __name__ == "__main__":
    main()
