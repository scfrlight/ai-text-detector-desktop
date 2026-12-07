"""Add raw XLM-R P(AI) for texts missing from data/features/xlmr_preds.jsonl (e.g. paraphrases)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch  # noqa: E402
from transformers import AutoModelForSequenceClassification, AutoTokenizer  # noqa: E402

model_dir = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "model_cache/xlmr-sk-detector")
inputs = sys.argv[2:] or ["data/dataset.jsonl", "data/raw/para_attack.jsonl"]
pp = ROOT / "data/features/xlmr_preds.jsonl"
have = {json.loads(l)["id"] for l in open(pp)} if pp.exists() else set()
rows = [r for f in inputs if (ROOT / f).exists() for r in map(json.loads, open(ROOT / f, encoding="utf-8"))
        if r["lang"] == "sk" and r["id"] not in have]
tok = AutoTokenizer.from_pretrained(model_dir)
model = AutoModelForSequenceClassification.from_pretrained(model_dir).eval()
max_len = json.loads((model_dir / "aitd_calibration.json").read_text()).get("max_len", 256)
with open(pp, "a") as f, torch.no_grad():
    for i in range(0, len(rows), 8):
        b = rows[i:i + 8]
        enc = tok([r["text"] for r in b], truncation=True, max_length=max_len, padding=True, return_tensors="pt")
        for r, v in zip(b, torch.softmax(model(**enc).logits, -1)[:, 1]):
            f.write(json.dumps({"id": r["id"], "p": float(v)}) + "\n")
print("added", len(rows))
