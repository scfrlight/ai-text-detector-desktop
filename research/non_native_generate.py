"""Helper: create AI versions of the non-native human texts with a local open model (no cloud).

For each file in samples/non-native/human/, asks a local instruction model to write a new text on
the same topic and of similar length (it does NOT copy the student text), and stores it in
samples/non-native/ai/<same name>.ai.txt. Both folders are gitignored.

Usage:
  python research/non_native_generate.py --model Qwen/Qwen2.5-1.5B-Instruct
  python research/non_native_generate.py --model gguf:bartowski/Qwen2.5-7B-Instruct-GGUF/Qwen2.5-7B-Instruct-Q4_K_M.gguf
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from aitd.parsers import SUPPORTED_EXT, read_file  # noqa: E402
from aitd.text_utils import word_count  # noqa: E402

PROMPT = ("Si vysokoškolský študent. Napíš po slovensky text na rovnakú tému a v rovnakom žánri ako ukážka nižšie, "
          "v rozsahu asi {w} slov. Nepreberaj vety z ukážky. Vráť iba text.\n\nUkážka (len na určenie témy):\n{snippet}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--dir", default=str(ROOT / "samples" / "non-native"))
    ap.add_argument("--temperature", type=float, default=0.8)
    a = ap.parse_args()
    from research.data.llm_backend import ChatLLM

    base = Path(a.dir)
    (base / "ai").mkdir(parents=True, exist_ok=True)
    llm = ChatLLM(a.model)
    for p in sorted((base / "human").iterdir()):
        if p.suffix.lower() not in SUPPORTED_EXT:
            continue
        out = base / "ai" / (p.stem + ".ai.txt")
        if out.exists():
            continue
        txt = read_file(p)
        w = max(150, min(600, word_count(txt)))
        snippet = " ".join(txt.split()[:80])
        r = llm.chat([[{"role": "user", "content": PROMPT.format(w=w, snippet=snippet)}]], a.temperature, int(w * 2.6))[0]
        out.write_text(r.strip() + "\n", encoding="utf-8")
        print("wrote", out.name, word_count(r), "words")


if __name__ == "__main__":
    main()
