"""Fine-tune FacebookAI/xlm-roberta-base as the core Slovak AI-vs-human classifier (CPU).

Uses the same leakage-safe split as every other detector (data/dataset.jsonl, built by
research/data/build_dataset.py): train -> fine-tuning, calib -> isotonic calibration,
test -> development metrics. holdout -> predicted but only read by train_eval.py --unseal.
AI-only out-of-domain sources (science) never enter training. Classes are balanced per domain with
a weighted sampler (weight 1 / count(domain, label)).

Outputs (NOT in git; ~1.1 GB):
  <out>/                 model.safetensors, config.json, tokenizer files, aitd_calibration.json
  data/features/xlmr_preds.jsonl   raw P(AI) for every Slovak text (all splits, incl. paraphrases)
  docs/results/xlmr_finetune.json  hyper-parameters, N, wall time, hardware, dev metrics

Usage:
  python research/finetune_xlmr.py --max-len 256 --epochs 2 --out model_cache/xlmr-sk-detector
  python research/finetune_xlmr.py --exclude-family gemini ...        # leave-one-generator-out
  python research/finetune_xlmr.py --exclude-domain bluff_news ...    # leave-one-domain-out
  python research/finetune_xlmr.py --ceaid-dir /path/to/CEAID         # once access is granted (stub)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import random
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from research.metrics import metrics_with_ci  # noqa: E402

BASE = "FacebookAI/xlm-roberta-base"


def load_ceaid(path: str) -> list[dict]:
    """Loader stub for CEAID / MULTITuDE v3 (access on request; non-commercial research only).

    Expected to return records with: id, text, label (0/1), lang="sk", source, domain, generator,
    gen_family, topic_id, split (train/calib/test/holdout). Implement once the data is available.
    """
    raise NotImplementedError("CEAID loader not implemented: dataset access has not been granted yet")


def hardware() -> dict:
    try:
        cpu = [l.split(":", 1)[1].strip() for l in subprocess.check_output(["lscpu"], text=True).splitlines()
               if l.startswith("Model name")][0]
    except Exception:
        cpu = platform.processor()
    try:
        mem = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2 ** 30
    except Exception:
        mem = float("nan")
    return {"cpu": cpu, "logical_cpus": os.cpu_count(), "ram_gb": round(mem, 1), "gpu": "none",
            "torch_threads": int(os.environ.get("AITD_THREADS", "7"))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/dataset.jsonl")
    ap.add_argument("--extra-eval", nargs="*", default=["data/raw/para_attack.jsonl"])
    ap.add_argument("--ceaid-dir", default=None)
    ap.add_argument("--out", default="model_cache/xlmr-sk-detector")
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--micro-bs", type=int, default=4, help="micro-batch (gradient accumulation) to bound RAM")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max-train", type=int, default=0, help="cap on training texts (0 = all)")
    ap.add_argument("--exclude-family", default=None)
    ap.add_argument("--exclude-domain", default=None)
    ap.add_argument("--tag", default="main")
    ap.add_argument("--time-budget-h", type=float, default=6.0)
    a = ap.parse_args()

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    torch.set_num_threads(int(os.environ.get("AITD_THREADS", "7")))
    torch.manual_seed(0)
    random.seed(0)
    rows = load_ceaid(a.ceaid_dir) if a.ceaid_dir else [json.loads(l) for l in open(ROOT / a.data, encoding="utf-8")]
    rows = [r for r in rows if r["lang"] == "sk"]
    for e in a.extra_eval:
        if (ROOT / e).exists():
            for r in map(json.loads, open(ROOT / e, encoding="utf-8")):
                r["split"] = "para"
                rows.append(r)
    excl = lambda r: (a.exclude_family and r.get("gen_family") == a.exclude_family and r["label"] == 1) or \
        (a.exclude_domain and r.get("domain") == a.exclude_domain)  # noqa: E731
    train = [r for r in rows if r["split"] == "train" and not excl(r)]
    if a.max_train and len(train) > a.max_train:
        random.Random(1).shuffle(train)
        train = train[: a.max_train]
    cnt = Counter((r.get("domain"), r["label"]) for r in train)
    weights = [1.0 / cnt[(r.get("domain"), r["label"])] for r in train]
    print("train N =", len(train), "per (domain,label):", dict(cnt), flush=True)

    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForSequenceClassification.from_pretrained(BASE, num_labels=2)
    steps_per_epoch = math.ceil(len(train) / a.bs)
    total = int(steps_per_epoch * a.epochs)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    sch = get_linear_schedule_with_warmup(opt, int(0.1 * total), total)
    sampler = torch.utils.data.WeightedRandomSampler(weights, num_samples=total * a.bs, replacement=True,
                                                     generator=torch.Generator().manual_seed(0))
    order = list(sampler)
    model.train()
    t0 = time.time()
    losses = []
    for step in range(total):
        idx = order[step * a.bs:(step + 1) * a.bs]
        b = [train[i] for i in idx]
        loss_v = 0.0
        for j in range(0, len(b), a.micro_bs):
            mb = b[j:j + a.micro_bs]
            enc = tok([r["text"] for r in mb], truncation=True, max_length=a.max_len, padding=True, return_tensors="pt")
            out = model(**enc, labels=torch.tensor([r["label"] for r in mb]))
            (out.loss * len(mb) / len(b)).backward()
            loss_v += float(out.loss) * len(mb) / len(b)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sch.step()
        opt.zero_grad()
        losses.append(loss_v)
        if step % 10 == 0 or step == total - 1:
            el = time.time() - t0
            print(f"step {step + 1}/{total} loss={np.mean(losses[-10:]):.4f} {el:.0f}s "
                  f"ETA {el / (step + 1) * (total - step - 1) / 60:.1f} min", flush=True)
        if time.time() - t0 > a.time_budget_h * 3600:
            print("time budget reached; stopping early at step", step + 1, flush=True)
            total = step + 1
            break
    train_s = time.time() - t0

    model.eval()
    t1 = time.time()
    preds = {}
    with torch.no_grad():
        for i in range(0, len(rows), 8):
            b = rows[i:i + 8]
            enc = tok([r["text"] for r in b], truncation=True, max_length=a.max_len, padding=True, return_tensors="pt")
            p = torch.softmax(model(**enc).logits, -1)[:, 1].numpy()
            for r, v in zip(b, p):
                preds[r["id"]] = float(v)
    infer_s = time.time() - t1

    from aitd.linear import fit_calibrator

    cal_rows = [r for r in rows if r["split"] == "calib" and not excl(r)]
    cal = fit_calibrator([preds[r["id"]] for r in cal_rows], [r["label"] for r in cal_rows], "isotonic")
    test = [r for r in rows if r["split"] == "test"]
    y = np.array([r["label"] for r in test])
    p_cal = np.array([cal(preds[r["id"]]) for r in test])
    g = np.array([r["topic_id"] for r in test])
    dev = {"test_all": metrics_with_ci(y, p_cal, groups=g, n_boot=1000), "test_by_domain": {}}
    for d in sorted({r.get("domain") for r in test}):
        m = np.array([(r.get("domain") == d) or (r["label"] == 0 and d == "science") for r in test])
        # science is AI-only: evaluate it against all test humans
        if len(set(y[m])) == 2:
            dev["test_by_domain"][d] = metrics_with_ci(y[m], p_cal[m], groups=g[m], n_boot=500)
    if a.exclude_family:
        m = np.array([r["label"] == 0 or r.get("gen_family") == a.exclude_family for r in test])
        if len(set(y[m])) == 2:
            dev["held_out_family"] = metrics_with_ci(y[m], p_cal[m], groups=g[m], n_boot=500)
    if a.exclude_domain and a.exclude_domain in dev["test_by_domain"]:
        dev["held_out_domain"] = dev["test_by_domain"][a.exclude_domain]
    out = Path(a.out) if Path(a.out).is_absolute() else ROOT / a.out
    if a.tag == "main":
        out.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(out, safe_serialization=True)
        tok.save_pretrained(out)
        (out / "aitd_calibration.json").write_text(json.dumps({"calibrator": cal.to_dict(), "max_len": a.max_len,
                                                               "base": BASE}, indent=1))
        (ROOT / "data/features").mkdir(parents=True, exist_ok=True)
        with open(ROOT / "data/features/xlmr_preds.jsonl", "w") as f:
            for k, v in preds.items():
                f.write(json.dumps({"id": k, "p": v}) + "\n")
    info = {"base": BASE, "tag": a.tag, "exclude_family": a.exclude_family, "exclude_domain": a.exclude_domain,
            "n_train": len(train), "n_calib": len(cal_rows), "n_test": len(test), "max_len": a.max_len,
            "epochs": a.epochs, "steps": total, "batch_size": a.bs, "lr": a.lr, "train_seconds": round(train_s),
            "inference_seconds_all": round(infer_s), "n_predicted": len(preds), "hardware": hardware(),
            "train_balance": {f"{k[0]}|{k[1]}": v for k, v in cnt.items()}, "dev": dev}
    (ROOT / "docs/results").mkdir(parents=True, exist_ok=True)
    (ROOT / f"docs/results/xlmr_finetune_{a.tag}.json").write_text(json.dumps(info, indent=1))
    print(json.dumps({k: v for k, v in info.items() if k != "dev"}, indent=1))
    print("test AUROC", dev["test_all"]["auroc"], dev["test_all"]["ci95"].get("auroc"))


if __name__ == "__main__":
    main()
