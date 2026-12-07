"""Extra variant: int8 weight-only embedding matrix + fp16-stored remaining weights (<500 MB target)."""
import copy, json, sys, time
from pathlib import Path
import numpy as np, torch
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from aitd.linear import Calibrator
from research.quantize_xlmr import predict

torch.set_num_threads(3)
md = ROOT / "model_cache/xlmr-sk-detector"
cfg = json.loads((md / "aitd_calibration.json").read_text()); cal = Calibrator.from_dict(cfg["calibrator"])
rows = [r for r in map(json.loads, open(ROOT / "data/dataset.jsonl", encoding="utf-8")) if r["lang"] == "sk" and r["split"] == "test"]
y = np.array([r["label"] for r in rows]); texts = [r["text"] for r in rows]
tok = AutoTokenizer.from_pretrained(md)
base = AutoModelForSequenceClassification.from_pretrained(md).eval()
m = copy.deepcopy(base)
# per-row symmetric int8 for word embeddings; dequantised at load time (storage-only compression)
W = m.roberta.embeddings.word_embeddings.weight.data
scale = W.abs().amax(1, keepdim=True).clamp_min(1e-8) / 127
q = torch.round(W / scale).clamp(-127, 127).to(torch.int8)
m.roberta.embeddings.word_embeddings.weight.data = q.float() * scale
# remaining weights stored as fp16
for n, p in m.named_parameters():
    if "word_embeddings" not in n:
        p.data = p.data.half().float()
p = predict(m.eval(), tok, texts, int(cfg["max_len"]))
p0 = predict(base, tok, texts, int(cfg["max_len"]))
size_mb = (q.numel() * 1 + scale.numel() * 2 + sum(x.numel() * 2 for n, x in m.named_parameters() if "word_embeddings" not in n)) / 2 ** 20
rng = np.random.default_rng(0); d = []
for _ in range(500):
    i = rng.integers(0, len(y), len(y))
    if len(set(y[i])) == 2: d.append(roc_auc_score(y[i], p[i]) - roc_auc_score(y[i], p0[i]))
res = {"variant": "int8-embedding(per-row)+fp16-rest, dequantised on load", "size_mb": round(size_mb, 1),
       "auroc_raw": float(roc_auc_score(y, p)), "auroc_calibrated": float(roc_auc_score(y, [cal(float(v)) for v in p])),
       "auroc_fp32_raw": float(roc_auc_score(y, p0)), "mean_abs_dp": float(np.abs(p - p0).mean()),
       "auroc_delta_ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))], "n_test": len(y)}
(ROOT / "docs/results/xlmr_quantization_emb8.json").write_text(json.dumps(res, indent=1)); print(res)
