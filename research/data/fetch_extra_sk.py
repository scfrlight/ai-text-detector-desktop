"""Fetch the additional Slovak detection datasets (all open; licences in docs/data_card.md).

  * Zenodo record 21992520/21992521 "AI-generated text detection for Slavic languages" (CC BY 4.0).
    File names are swapped upstream: the Slovak STVR articles are in CT24_r_chatgpt_deepseek.json.
    Fields: body (human), ai_deepseek, ai_chatgpt. Every text is language-checked; only "sk" is kept.
  * BLUFF jsl5710/BLUFF, Slovak "slk" subsets (CC BY-NC-SA 4.0, NON-COMMERCIAL). Human-written
    fact-check / news articles (many are labelled fake, but they are human-written) and machine-
    generated articles (MGT only; hybrid and machine-translated rows are dropped).
  * ajtakto/Slovak_Sci_Texts plos_sk.zip (CC0): Gemini-written Slovak scientific summaries, AI only.
    Used ONLY as an out-of-domain AI test set (no open Slovak human scientific text of the same kind
    was found), so that no detector can learn "science domain = AI".

Usage: python research/data/fetch_extra_sk.py --bluff-ai-max 1300 --bluff-human-max 1300 --sci-n 600
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import sys
import zipfile
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from aitd.langdetect import detect  # noqa: E402
from aitd.text_utils import normalize_ws, truncate_words, word_count  # noqa: E402

RAW = ROOT / "data" / "raw"
STVR_URL = "https://zenodo.org/api/records/21992521/files/CT24_r_chatgpt_deepseek.json/content"


def sid(s: str) -> str:
    return hashlib.sha1(s.encode()).hexdigest()[:12]


def clip(t: str) -> str:
    t = normalize_ws(str(t))
    return truncate_words(t, 450, min_words=40) if word_count(t) > 450 else t


def write(name, rows):
    with open(RAW / f"{name}.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(name, len(rows), {k: sum(1 for r in rows if r["label"] == k) for k in (0, 1)})


def stvr():
    data = requests.get(STVR_URL, timeout=120).json()
    items = data if isinstance(data, list) else data.get("data") or list(data.values())
    rows, dropped = [], 0
    for i, it in enumerate(items):
        tid = f"stvr-{i}"
        for field, label, gen in (("body", 0, "human"), ("ai_deepseek", 1, "deepseek"), ("ai_chatgpt", 1, "chatgpt")):
            t = it.get(field)
            if not t or word_count(str(t)) < 40:
                continue
            t = clip(t)
            if detect(t) != "sk":
                dropped += 1
                continue
            rows.append(dict(id=f"{tid}-{gen}", text=t, label=label, lang="sk", source="stvr_sk", domain="news_stvr",
                             generator=gen, topic_id=tid, timestamp=it.get("date")))
    print("stvr dropped non-sk:", dropped)
    write("stvr_sk", rows)


def bluff(ai_max: int, human_max: int, rng: random.Random):
    from huggingface_hub import HfApi, hf_hub_download

    files = [f for f in HfApi().list_repo_files("jsl5710/BLUFF", repo_type="dataset")
             if "/slk/" in f and f.startswith("data/processed/generated_data/") and f.endswith(".csv")]
    ai, hum, dropped = [], [], 0
    for f in files:
        df = pd.read_csv(hf_hub_download("jsl5710/BLUFF", f, repo_type="dataset"))
        is_ai = "/ai_generated/" in f
        gen = f.split("/")[4] if is_ai else "human"
        for _, r in df.iterrows():
            yes = lambda v: str(v).strip().lower() in ("y", "yes", "1", "true")  # noqa: E731
            if is_ai and not (yes(r.get("MGT")) and not yes(r.get("HAT"))):
                continue
            # AI rows are often generated in English and machine-translated (MTT=y): the Slovak text is
            # in translated_content. Human rows: article_content (language-checked).
            t = r.get("article_content")
            if is_ai and isinstance(r.get("translated_content"), str) and "slk" in str(r.get("language(translated_content)")):
                t = r.get("translated_content")
            if not isinstance(t, str) or word_count(t) < 60:
                continue
            t = clip(t)
            if detect(t) != "sk":
                dropped += 1
                continue
            uid = str(r.get("uuid") or sid(t))
            rec = dict(id=f"bluff-{'ai' if is_ai else 'h'}-{uid}-{sid(gen)}", text=t, label=int(is_ai), lang="sk",
                       source="bluff_sk", domain="bluff_news", generator=gen, topic_id=f"bluff-{uid}",
                       veracity=str(r.get("veracity")), machine_translated=bool(is_ai and yes(r.get("MTT"))),
                       timestamp=None)
            (ai if is_ai else hum).append(rec)
    seen, hu = set(), []
    for r in hum:
        k = r["text"][:200]
        if k not in seen:
            seen.add(k)
            hu.append(r)
    rng.shuffle(ai)
    rng.shuffle(hu)
    n = min(ai_max, len(ai))
    print(f"bluff available: ai={len(ai)} human={len(hu)}; dropped non-sk={dropped}")
    write("bluff_sk", ai[:n] + hu[:min(human_max, len(hu), max(n, 1))])


def sci(n: int, rng: random.Random):
    from huggingface_hub import hf_hub_download

    z = zipfile.ZipFile(hf_hub_download("ajtakto/Slovak_Sci_Texts", "plos_sk.zip", repo_type="dataset"))
    names = [x for x in z.namelist() if not x.endswith("/")]
    print("sci zip entries:", len(names), names[:3])
    rng.shuffle(names)
    texts = []
    for nm in names:
        raw = z.read(nm).decode("utf-8", errors="ignore")
        if nm.endswith(".json") or nm.endswith(".jsonl"):
            try:
                objs = [json.loads(l) for l in raw.splitlines() if l.strip()] if nm.endswith(".jsonl") else json.loads(raw)
            except Exception:
                continue
            objs = objs if isinstance(objs, list) else [objs]
            for o in objs:
                if isinstance(o, dict):
                    texts.append((nm, max((v for v in o.values() if isinstance(v, str)), key=len, default="")))
        elif nm.endswith(".csv"):
            df = pd.read_csv(io.StringIO(raw))
            col = max(df.columns, key=lambda c: df[c].astype(str).str.len().mean())
            texts += [(nm, t) for t in df[col].astype(str)]
        else:
            texts.append((nm, raw))
        if len(texts) > 5 * n:
            break
    rng.shuffle(texts)
    rows = []
    for nm, t in texts:
        if word_count(t) < 60:
            continue
        t = clip(t)
        if detect(t) != "sk":
            continue
        rows.append(dict(id=f"sci-{sid(nm + t[:100])}", text=t, label=1, lang="sk", source="sci_sk", domain="science",
                         generator="gemini", topic_id=f"sci-{sid(nm + t[:100])}", timestamp=None))
        if len(rows) >= n:
            break
    write("sci_sk", rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bluff-ai-max", type=int, default=1300)
    ap.add_argument("--bluff-human-max", type=int, default=1300)
    ap.add_argument("--sci-n", type=int, default=600)
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    rng = random.Random(3)
    for k, fn in dict(stvr=stvr, bluff=lambda: bluff(a.bluff_ai_max, a.bluff_human_max, rng), sci=lambda: sci(a.sci_n, rng)).items():
        if not a.only or k in a.only:
            fn()
