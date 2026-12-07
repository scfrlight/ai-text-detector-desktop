"""Compute and cache all detector inputs for every text (resumable).

Outputs (gitignored):
  data/features/stylometry.jsonl     model-free features
  data/features/lm_<tag>.jsonl       perplexity features + Binoculars + Fast-DetectGPT (one pass per model)
  data/features/emb_e5.npz           multilingual-e5-small embeddings (doc-level)

Usage:
  python research/extract_features.py --inputs data/dataset.jsonl --lm-observer Qwen/Qwen2.5-1.5B \
      --lm-performer Qwen/Qwen2.5-1.5B-Instruct --max-tokens 512
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from aitd import lm  # noqa: E402
from aitd.detectors.perplexity import perplexity_features  # noqa: E402
from aitd.features import stylometry  # noqa: E402

FEAT = ROOT / "data" / "features"


def load_rows(paths):
    rows = []
    for p in paths:
        rows += [json.loads(l) for l in open(ROOT / p, encoding="utf-8")]
    return rows


def done_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {json.loads(l)["id"] for l in open(path, encoding="utf-8")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", default=["data/dataset.jsonl"])
    ap.add_argument("--lm-observer", default="Qwen/Qwen2.5-1.5B")
    ap.add_argument("--lm-performer", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--tag", default="qwen15")
    ap.add_argument("--skip", nargs="*", default=[], help="parts to skip: stylo lm emb")
    ap.add_argument("--langs", nargs="*", default=["sk", "en"])
    a = ap.parse_args()
    FEAT.mkdir(parents=True, exist_ok=True)
    rows = [r for r in load_rows(a.inputs) if r["lang"] in a.langs]
    print(len(rows), "texts", flush=True)

    if "stylo" not in a.skip:
        p = FEAT / "stylometry.jsonl"
        have = done_ids(p)
        with open(p, "a", encoding="utf-8") as f:
            for r in rows:
                if r["id"] not in have:
                    f.write(json.dumps({"id": r["id"], **stylometry.extract(r["text"])}) + "\n")
        print("stylometry done", flush=True)

    if "emb" not in a.skip:
        from aitd.embeddings import embed

        p = FEAT / "emb_e5.npz"
        old = dict(np.load(p, allow_pickle=False)) if p.exists() else {}
        ids_old = list(old.get("ids", []))
        todo = [r for r in rows if r["id"] not in set(ids_old)]
        if todo:
            E = embed([r["text"] for r in todo])
            ids = ids_old + [r["id"] for r in todo]
            X = np.concatenate([old["X"], E], 0) if ids_old else E
            np.savez(p, ids=np.array(ids), X=X)
        print("embeddings done", flush=True)

    if "lm" not in a.skip:
        p = FEAT / f"lm_{a.tag}.jsonl"
        have = done_ids(p)
        todo = [r for r in rows if r["id"] not in have]
        t0 = time.time()
        with open(p, "a", encoding="utf-8") as f:
            for i, r in enumerate(todo):
                s = lm.pair_stats(r["text"], a.lm_observer, a.lm_performer, max_tokens=a.max_tokens)
                feats, sent = perplexity_features(s, r["text"])
                feats.update(binoculars=lm.binoculars_score(s), fdg_ref=lm.fast_detectgpt_score(s, reference="perf"),
                             fdg_self=lm.fast_detectgpt_score(s, reference="self"), n_tokens=int(len(s.ll_obs)),
                             sent_nll=[x[2] for x in sent])
                f.write(json.dumps({"id": r["id"], **feats}) + "\n")
                if i % 25 == 0:
                    f.flush()
                    el = time.time() - t0
                    print(f"lm {i}/{len(todo)} {el:.0f}s ({el / (i + 1):.2f}s/text)", flush=True)
        print("lm done", flush=True)


if __name__ == "__main__":
    main()
