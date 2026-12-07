"""Write the ~350 MB compact weights (int8 embeddings + fp16 rest) next to the fine-tuned model.

  python research/export_xlmr_compact.py --model-dir model_cache/xlmr-sk-detector --out model_cache/xlmr-sk-detector-compact
The output folder is what you publish (HF model repo / release asset) and what the app loads.
"""
import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from aitd.compact import COMPACT_NAME, save_compact  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model-dir", default="model_cache/xlmr-sk-detector")
ap.add_argument("--out", default="model_cache/xlmr-sk-detector-compact")
a = ap.parse_args()
from transformers import AutoModelForSequenceClassification  # noqa: E402

src, dst = ROOT / a.model_dir, ROOT / a.out
dst.mkdir(parents=True, exist_ok=True)
for f in src.iterdir():
    if f.name != "model.safetensors":
        shutil.copy(f, dst / f.name)
size = save_compact(AutoModelForSequenceClassification.from_pretrained(src), dst / COMPACT_NAME)
print(f"wrote {dst / COMPACT_NAME} ({size / 2**20:.0f} MB)")
