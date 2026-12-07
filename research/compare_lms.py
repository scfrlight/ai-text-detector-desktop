"""Compare candidate LMs for the zero-shot / statistical detectors on Slovak (train split only).

For every candidate we compute, on the same balanced Slovak subsample:
  * mean token log-likelihood (perplexity), burstiness             -> AUROC
  * Fast-DetectGPT analytic criterion (white-box and, for pairs, with the instruct model as reference)
  * Binoculars score (pairs sharing a tokenizer only)
  * SlovakBERT: pseudo-log-likelihood (PLL, Salazar et al., 2020; each token masked in turn)
  * CPU seconds per text (this box: 8 vCPU Xeon, shared)

Usage:
  python research/compare_lms.py --n-per-class 100 --max-tokens 256
Gemma-2-2b / gemma-2-2b-it are gated on Hugging Face (licence acceptance + token):
  huggingface-cli login && python research/compare_lms.py --candidates gemma
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from aitd import lm  # noqa: E402
from aitd.detectors.perplexity import perplexity_features  # noqa: E402

CANDIDATES = {
    "slovak-gpt-j-162M": ("Milos/slovak-gpt-j-162M", None),
    "qwen2.5-0.5B pair": ("Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-0.5B-Instruct"),
    "qwen2.5-1.5B pair": ("Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-1.5B-Instruct"),
    "salamandra-2b pair": ("BSC-LT/salamandra-2b", "BSC-LT/salamandra-2b-instruct"),
    "salamandra-2b (base only)": ("BSC-LT/salamandra-2b", None),
    "gemma-2-2b pair": ("google/gemma-2-2b", "google/gemma-2-2b-it"),
    "slovakbert (MLM)": ("gerulata/slovakbert", "mlm"),
}
DEFAULT = ["slovak-gpt-j-162M", "slovakbert (MLM)", "qwen2.5-0.5B pair", "qwen2.5-1.5B pair", "salamandra-2b pair"]


def pll_slovakbert(texts, model_id="gerulata/slovakbert", max_tokens=256, batch=64):
    import torch
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForMaskedLM.from_pretrained(model_id).eval()
    out = []
    for t in texts:
        ids = tok(t, truncation=True, max_length=max_tokens, return_tensors="pt")["input_ids"][0]
        pos = list(range(1, len(ids) - 1))
        lls = []
        for i in range(0, len(pos), batch):
            ps = pos[i:i + batch]
            x = ids.repeat(len(ps), 1)
            for r, p in enumerate(ps):
                x[r, p] = tok.mask_token_id
            with torch.no_grad():
                lo = torch.log_softmax(model(input_ids=x).logits, -1)
            lls += [float(lo[r, p, ids[p]]) for r, p in enumerate(ps)]
        a = np.array(lls)
        out.append({"mean_pll": float(a.mean()), "std_pll": float(a.std())})
    return out


def auroc(y, s):
    return float(roc_auc_score(y, s))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-per-class", type=int, default=100)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--candidates", nargs="*", default=DEFAULT)
    ap.add_argument("--split", default="train")
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(ROOT / "data/dataset.jsonl", encoding="utf-8")]
    rows = [r for r in rows if r["lang"] == "sk" and r["split"] == a.split]
    rng = random.Random(7)
    hum = [r for r in rows if r["label"] == 0]
    ai = [r for r in rows if r["label"] == 1]
    rng.shuffle(hum)
    rng.shuffle(ai)
    sub = hum[: a.n_per_class] + ai[: a.n_per_class]
    y = np.array([r["label"] for r in sub])
    texts = [r["text"] for r in sub]
    outdir = ROOT / "data" / "compare"
    outdir.mkdir(parents=True, exist_ok=True)
    _rf = ROOT / "docs" / "results" / "lm_comparison.json"
    results = json.loads(_rf.read_text()) if _rf.exists() else {}  # merge: candidates can be run in separate processes
    for name in a.candidates:
        obs, perf = CANDIDATES[name]
        t0 = time.time()
        try:
            if perf == "mlm":
                feats = pll_slovakbert(texts, obs, a.max_tokens)
                dt = (time.time() - t0) / len(texts)
                res = {"auroc_mean_ll": auroc(y, [f["mean_pll"] for f in feats])}
            else:
                feats = []
                for t in texts:
                    s = lm.pair_stats(t, obs, perf, max_tokens=a.max_tokens)
                    f, _ = perplexity_features(s, t)
                    f["fdg_self"] = lm.fast_detectgpt_score(s, reference="self")
                    if perf:
                        f["fdg_ref"] = lm.fast_detectgpt_score(s, reference="perf")
                        f["binoculars"] = lm.binoculars_score(s)
                    feats.append(f)
                dt = (time.time() - t0) / len(texts)
                res = {"auroc_mean_ll": auroc(y, [f["mean_ll"] for f in feats]),
                       "auroc_burstiness(low=AI)": auroc(y, [-f["burstiness"] for f in feats]),
                       "auroc_fdg_whitebox": auroc(y, [f["fdg_self"] for f in feats])}
                if perf:
                    res["auroc_fdg_ref_instruct"] = auroc(y, [f["fdg_ref"] for f in feats])
                    res["auroc_binoculars(low=AI)"] = auroc(y, [-f["binoculars"] for f in feats])
                lm.load_causal.cache_clear()
                lm._pair_stats_cached.cache_clear()
            res["sec_per_text"] = dt
            res["n"] = int(len(y))
            res["models"] = [obs, perf]
            # per-generator AUROC (human vs each generator) for the main criterion
            key = "binoculars" if perf and perf != "mlm" else ("mean_ll" if perf != "mlm" else "mean_pll")
            sign = -1 if key == "binoculars" else 1
            per = {}
            for g in sorted({r["generator"] for r in sub if r["label"] == 1}):
                m = [i for i, r in enumerate(sub) if r["label"] == 0 or r["generator"] == g]
                per[g] = auroc(y[m], [sign * feats[i][key] for i in m])
            res[f"per_generator_auroc[{key}]"] = per
            with open(outdir / f"{name.replace(' ', '_').replace('/', '_')}.json", "w") as f:
                json.dump({"res": res, "feats": feats, "ids": [r["id"] for r in sub]}, f)
        except Exception as e:
            res = {"error": f"{type(e).__name__}: {str(e)[:300]}"}
        results[name] = res
        print(name, json.dumps(res, indent=1), flush=True)
        (ROOT / "docs" / "results" / "lm_comparison.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
