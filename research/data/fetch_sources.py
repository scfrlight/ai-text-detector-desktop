"""Download and normalise the open text sources used for training/evaluation.

Writes JSONL files to data/raw/ (gitignored). Every record has:
  id, text, label (0 human / 1 AI), lang, source, generator, topic_id, timestamp (or null)

Sources (all public, no login):
  * Slovak Wikipedia (wikimedia/wikipedia, 20231101.sk)            CC BY-SA 4.0   human
  * Slovak mC4 shard 0 (allenai/c4, multilingual/c4-sk ...00000)     ODC-BY         human (web, timestamps)
  * HC3 English (Hello-SimpleAI/HC3, all.jsonl)                       CC BY-SA       human + ChatGPT
  * RAID train.csv, byte-range samples (liamdugan/raid)              MIT            human + 11 LLMs (EN)

Usage:
  python research/data/fetch_sources.py --n-wiki 450 --n-mc4 350 --n-hc3 300 --n-raid 600
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import random
import sys
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from aitd.text_utils import normalize_ws, truncate_words, word_count  # noqa: E402

RAW = ROOT / "data" / "raw"
DL = ROOT / "data" / "downloads"
HF = "https://huggingface.co/datasets"

WIKI_URL = f"{HF}/wikimedia/wikipedia/resolve/main/20231101.sk/train-00000-of-00001.parquet"
MC4_URL = f"{HF}/allenai/c4/resolve/main/multilingual/c4-sk.tfrecord-00000-of-00512.json.gz"
HC3_URL = f"{HF}/Hello-SimpleAI/HC3/resolve/main/all.jsonl"
RAID_URL = f"{HF}/liamdugan/raid/resolve/main/train.csv"
RAID_SIZE = 11779491051


def download(url: str, dest: Path) -> Path:
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    print("downloading", url)
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        tmp = dest.with_suffix(dest.suffix + ".part")
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
        tmp.rename(dest)
    return dest


def sid(*parts: str) -> str:
    return hashlib.sha1("|".join(parts).encode()).hexdigest()[:12]


def clip(text: str, rng: random.Random, lo: int = 120, hi: int = 420) -> str | None:
    text = normalize_ws(text)
    target = rng.randint(max(lo, 160), hi)
    out = truncate_words(text, target, min_words=lo)
    return out if word_count(out) >= lo else None


def write(name: str, rows: list[dict]) -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    with open(RAW / f"{name}.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(name, len(rows))


def fetch_wiki(n: int, rng: random.Random) -> None:
    p = download(WIKI_URL, DL / "wiki_sk.parquet")
    df = pd.read_parquet(p, columns=["id", "title", "text"])
    df = df[df.text.str.len() > 2500].sample(frac=1.0, random_state=1)
    rows = []
    for _, r in df.iterrows():
        body = r.text
        # drop lists / headings / reference sections: keep prose paragraphs only
        paras = [x.strip() for x in body.split("\n") if len(x.strip()) > 200 and not x.strip().startswith(("*", "|", "{"))]
        t = clip("\n\n".join(paras), rng)
        if not t:
            continue
        rows.append(dict(id=f"wiki-{r.id}", text=t, label=0, lang="sk", source="wiki_sk", generator="human",
                         topic_id=f"wiki-{r.id}", title=r.title, timestamp=None))
        if len(rows) >= n:
            break
    write("wiki_sk", rows)


def fetch_mc4(n: int, rng: random.Random) -> None:
    p = download(MC4_URL, DL / "mc4_sk_00000.json.gz")
    rows = []
    with gzip.open(p, "rt", encoding="utf-8") as f:
        docs = [json.loads(l) for l in f]
    rng.shuffle(docs)
    for d in docs:
        txt = d["text"]
        # filter boilerplate-heavy pages: require mostly long lines
        lines = [l for l in txt.split("\n") if len(l) > 120]
        if sum(len(l) for l in lines) < 1500:
            continue
        t = clip("\n\n".join(lines), rng)
        if not t:
            continue
        # crude Slovak check (diacritics typical for sk, not cs: ľ, ô, ä)
        if not any(c in t for c in "ľôä"):
            continue
        rows.append(dict(id=f"mc4-{sid(d['url'])}", text=t, label=0, lang="sk", source="mc4_sk", generator="human",
                         topic_id=f"mc4-{sid(d['url'])}", url=d["url"], timestamp=d.get("timestamp")))
        if len(rows) >= n:
            break
    write("mc4_sk", rows)


def fetch_hc3(n: int, rng: random.Random) -> None:
    p = download(HC3_URL, DL / "hc3_all.jsonl")
    items = [json.loads(l) for l in open(p, encoding="utf-8")]
    rng.shuffle(items)
    rows = []
    for i, it in enumerate(items):
        h = [a for a in it.get("human_answers", []) if a and word_count(a) >= 80]
        c = [a for a in it.get("chatgpt_answers", []) if a and word_count(a) >= 80]
        if not h or not c:
            continue
        tid = f"hc3-{sid(it['question'])}"
        rows.append(dict(id=tid + "-h", text=normalize_ws(h[0]), label=0, lang="en", source="hc3_en", generator="human",
                         topic_id=tid, question=it["question"], domain=it.get("source"), timestamp=None))
        rows.append(dict(id=tid + "-c", text=normalize_ws(c[0]), label=1, lang="en", source="hc3_en", generator="chatgpt",
                         topic_id=tid, question=it["question"], domain=it.get("source"), timestamp=None))
        if len(rows) >= 2 * n:
            break
    write("hc3_en", rows)


def fetch_raid(n: int, rng: random.Random, n_chunks: int = 80, chunk_bytes: int = 1_500_000) -> None:
    """RAID is 11.8 GB; read byte ranges at random offsets and parse complete rows only."""
    cols = ["id", "adv_source_id", "source_id", "model", "decoding", "repetition_penalty", "attack", "domain",
            "title", "prompt", "generation"]
    rows: list[dict] = []
    # train.csv is stored in large blocks per (attack, model); only some blocks are unattacked
    # ("none"), so many small random byte ranges are read and non-attacked rows kept.
    offsets = sorted(rng.sample(range(0, RAID_SIZE - chunk_bytes), n_chunks))
    for off in offsets:
        r = requests.get(RAID_URL, headers={"Range": f"bytes={off}-{off + chunk_bytes}"}, timeout=120)
        raw = r.content.decode("utf-8", errors="ignore")
        # rows start with a uuid at line start; cut to first and last full row
        import re
        starts = [m.start() for m in re.finditer(r"\n[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12},", raw)]
        if len(starts) < 3:
            continue
        body = raw[starts[0] + 1: starts[-1]]
        try:
            df = pd.read_csv(io.StringIO(body), names=cols, header=None, on_bad_lines="skip", engine="python")
        except Exception as e:  # pragma: no cover
            print("raid chunk failed", e)
            continue
        df = df[(df.attack == "none") & df.generation.notna()]
        for _, x in df.iterrows():
            t = normalize_ws(str(x.generation))
            if word_count(t) < 80:
                continue
            rows.append(dict(id=f"raid-{x.id}", text=t, label=int(x.model != "human"), lang="en", source="raid_en",
                             generator=str(x.model), topic_id=f"raid-{x.source_id}", domain=x.domain, timestamp=None))
    rng.shuffle(rows)
    write("raid_en", rows[:n])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-wiki", type=int, default=450)
    ap.add_argument("--n-mc4", type=int, default=350)
    ap.add_argument("--n-hc3", type=int, default=300)
    ap.add_argument("--n-raid", type=int, default=600)
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    rng = random.Random(13)
    jobs = dict(wiki=lambda: fetch_wiki(a.n_wiki, rng), mc4=lambda: fetch_mc4(a.n_mc4, rng),
                hc3=lambda: fetch_hc3(a.n_hc3, rng), raid=lambda: fetch_raid(a.n_raid, rng))
    for k, fn in jobs.items():
        if not a.only or k in a.only:
            fn()
