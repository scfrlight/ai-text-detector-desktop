"""Shrink the fine-tuned XLM-R weights for distribution and measure the AUROC change on the test split.

Variants (all evaluated on the same Slovak test-split texts as the dev tables, raw P(AI) and
isotonic-calibrated P(AI) with the calibrator fitted for the fp32 model):
  fp32            original model.safetensors
  fp16            weights stored as float16 safetensors, upcast to fp32 on load (storage-only compression)
  int8-linear     torch dynamic int8 quantisation of nn.Linear layers (embeddings stay fp32)
  int8-linear+emb as above + int8 weight-only quantisation of the 250k-token embedding matrix

Usage: python research/quantize_xlmr.py [--model-dir model_cache/xlmr-sk-detector] [--out model_cache/xlmr-quant]
"""
from __future__ import annotations

import argparse
import copy
import io
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from aitd.linear import Calibrator  # noqa: E402


def nbytes(sd) -> int:
    buf = io.BytesIO()
    torch.save(sd, buf)
    return buf.tell()


def predict(model, tok, texts, max_len):
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), 8):
            enc = tok(texts[i:i + 8], truncation=True, max_length=max_len, padding=True, return_tensors="pt")
            out += torch.softmax(model(**enc).logits.float(), -1)[:, 1].tolist()
    return np.array(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="model_cache/xlmr-sk-detector")
    ap.add_argument("--out", default="model_cache/xlmr-quant")
    ap.add_argument("--threads", type=int, default=3)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    md = ROOT / a.model_dir
    cfg = json.loads((md / "aitd_calibration.json").read_text())
    cal, max_len = Calibrator.from_dict(cfg["calibrator"]), int(cfg["max_len"])
    rows = [json.loads(l) for l in open(ROOT / "data/dataset.jsonl", encoding="utf-8")]
    test = [r for r in rows if r["lang"] == "sk" and r["split"] == "test"]
    y = np.array([r["label"] for r in test])
    texts = [r["text"] for r in test]
    tok = AutoTokenizer.from_pretrained(md)
    base = AutoModelForSequenceClassification.from_pretrained(md).eval()
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    res = {"n_test": len(test), "n_ai": int(y.sum()), "n_human": int((1 - y).sum()), "variants": {}}

    def evaluate(name, model, size_bytes, file):
        t0 = time.time()
        p = predict(model, tok, texts, max_len)
        dt = time.time() - t0
        pc = np.array([cal(float(v)) for v in p])
        res["variants"][name] = {"file": file, "size_mb": round(size_bytes / 2 ** 20, 1), "auroc_raw": float(roc_auc_score(y, p)),
                                 "auroc_calibrated": float(roc_auc_score(y, pc)), "mean_abs_dp_vs_fp32": None,
                                 "sec_per_text": dt / len(texts), "_p": p.tolist()}
        print(name, {k: v for k, v in res["variants"][name].items() if k != "_p"}, flush=True)

    fp32_bytes = (md / "model.safetensors").stat().st_size
    evaluate("fp32", base, fp32_bytes, "model.safetensors")

    # fp16 storage
    from safetensors.torch import load_file, save_file

    sd16 = {k: v.half().contiguous() if v.is_floating_point() else v for k, v in base.state_dict().items()}
    # tied/shared tensors must be de-duplicated for safetensors
    seen, sd_save = {}, {}
    for k, v in sd16.items():
        sd_save[k] = v.clone()
    save_file(sd_save, str(out / "model.fp16.safetensors"), metadata={"format": "pt"})
    m16 = AutoModelForSequenceClassification.from_pretrained(md)
    m16.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in load_file(str(out / "model.fp16.safetensors")).items()}, strict=False)
    evaluate("fp16-storage", m16.eval(), (out / "model.fp16.safetensors").stat().st_size, "model.fp16.safetensors")
    del m16

    # int8 dynamic (Linear)
    q1 = torch.quantization.quantize_dynamic(copy.deepcopy(base), {torch.nn.Linear}, dtype=torch.qint8)
    torch.save(q1.state_dict(), out / "model.int8_linear.pt")
    evaluate("int8-linear", q1.eval(), (out / "model.int8_linear.pt").stat().st_size, "model.int8_linear.pt")
    del q1

    # int8 Linear + int8 embeddings (weight-only)
    m2 = copy.deepcopy(base)
    m2.roberta.embeddings.word_embeddings.qconfig = torch.quantization.float_qparams_weight_only_qconfig
    torch.quantization.prepare(m2, inplace=True)
    torch.quantization.convert(m2, inplace=True)
    q2 = torch.quantization.quantize_dynamic(m2, {torch.nn.Linear}, dtype=torch.qint8)
    torch.save(q2.state_dict(), out / "model.int8_linear_emb.pt")
    evaluate("int8-linear+emb", q2.eval(), (out / "model.int8_linear_emb.pt").stat().st_size, "model.int8_linear_emb.pt")

    p0 = np.array(res["variants"]["fp32"]["_p"])
    for k, v in res["variants"].items():
        v["mean_abs_dp_vs_fp32"] = float(np.mean(np.abs(np.array(v["_p"]) - p0)))
        v["auroc_delta_raw"] = v["auroc_raw"] - res["variants"]["fp32"]["auroc_raw"]
        # bootstrap CI of the AUROC difference vs fp32 (paired)
        rng = np.random.default_rng(0)
        diffs = []
        for _ in range(500):
            i = rng.integers(0, len(y), len(y))
            if len(set(y[i])) == 2:
                diffs.append(roc_auc_score(y[i], np.array(v["_p"])[i]) - roc_auc_score(y[i], p0[i]))
        v["auroc_delta_ci95"] = [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]
        del v["_p"]
    (ROOT / "docs/results/xlmr_quantization.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
