"""Merge raw sources into data/dataset.jsonl with leakage-safe split assignment.

Split design (Slovak):
  * grouping unit = topic_id. A human text and every AI text generated from the same topic share a
    topic_id, so they always land in the same split (no topic leakage).
  * mC4 (has crawl timestamps): time walk-forward -- the newest 35% of mC4 topics go to the
    evaluation side (test / holdout), the oldest 65% to train / calib.
  * Wikipedia and HC3-MT (no timestamps): random group split.
  * Generators held out completely from training ("out-of-generator", OOG):
      - Qwen2.5-7B-Instruct (Q4_K_M GGUF) texts -> split "oog"
  * Split fractions (of groups): train 0.50, calib 0.15, test 0.20, holdout 0.15.
    "holdout" is sealed: research/evaluate.py refuses to read it unless --unseal is passed, and
    records the unsealing in docs/results/holdout_access.log.
English (HC3, RAID) is used for training only (secondary language) and is split by group too.
"""
from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from aitd.text_utils import word_count  # noqa: E402

RAW = ROOT / "data" / "raw"
OOG_GENERATORS = {"Qwen2.5-7B-Instruct-Q4_K_M"}
# Out-of-domain AI-only sources: never used for training/calibration (prevents "domain = AI" shortcuts).
EVAL_ONLY_SOURCES = {"sci_sk"}
DOMAIN_OF_SOURCE = {"wiki_sk": "wiki", "gen_wiki_sk": "wiki", "mc4_sk": "web", "gen_mc4_sk": "web",
                    "hc3_mt_sk": "hc3_mt", "hc3_en": "hc3_en", "raid_en": "raid_en", "stvr_sk": "news_stvr",
                    "bluff_sk": "bluff_news", "sci_sk": "science"}


def generator_family(g: str) -> str:
    g = g.lower()
    for fam, keys in (("human", ("human",)), ("deepseek", ("deepseek",)), ("chatgpt", ("chatgpt", "gpt-4", "gpt-3", "gpt4", "gpt3")),
                      ("gemini", ("gemini",)), ("salamandra", ("salamandra",)), ("qwen", ("qwen",)),
                      ("llama", ("llama",)), ("cohere", ("aya", "cohere"))):
        if any(k in g for k in keys):
            return fam
    return "other"
FRAC = [("train", 0.50), ("calib", 0.15), ("test", 0.20), ("holdout", 0.15)]


def h01(s: str, salt: str = "aitd-v1") -> float:
    return int(hashlib.sha256((salt + s).encode()).hexdigest()[:12], 16) / 16 ** 12


def assign(u: float, fracs=FRAC) -> str:
    acc = 0.0
    for name, f in fracs:
        acc += f
        if u < acc:
            return name
    return fracs[-1][0]


def main() -> None:
    rows = []
    for p in sorted(RAW.glob("*.jsonl")):
        if p.name.startswith("_") or p.name == "hc3_mt_segments.jsonl" or p.name.startswith("para_"):
            continue
        rows += [json.loads(l) for l in open(p, encoding="utf-8")]
    rows = [r for r in rows if r.get("text") and word_count(r["text"]) >= 40]
    # time walk-forward for mC4 topics
    mc4 = sorted({(r["timestamp"], r["topic_id"]) for r in rows if r["source"] == "mc4_sk" and r.get("timestamp")})
    cut = int(len(mc4) * 0.65)
    mc4_old = {t for _, t in mc4[:cut]}
    mc4_new = {t for _, t in mc4[cut:]}
    mc4_cut_ts = mc4[cut][0] if mc4 else None
    split_of: dict[str, str] = {}
    for r in rows:
        t = r["topic_id"]
        if t in split_of:
            continue
        u = h01(t)
        if r["source"] in EVAL_ONLY_SOURCES:
            split_of[t] = assign(u, [("test", 0.20 / 0.35), ("holdout", 0.15 / 0.35)])
        elif t in mc4_old:
            split_of[t] = assign(u, [("train", 0.50 / 0.65), ("calib", 0.15 / 0.65)])
        elif t in mc4_new:
            split_of[t] = assign(u, [("test", 0.20 / 0.35), ("holdout", 0.15 / 0.35)])
        else:
            split_of[t] = assign(u)
    out = ROOT / "data" / "dataset.jsonl"
    stats = Counter()
    with open(out, "w", encoding="utf-8") as f:
        for r in rows:
            s = "oog" if r.get("generator") in OOG_GENERATORS else split_of[r["topic_id"]]
            r["split"] = s
            r["n_words"] = word_count(r["text"])
            if r["source"] in ("hc3_mt_sk", "hc3_en"):
                r["hc3_domain"] = r.get("domain")
                r["domain"] = DOMAIN_OF_SOURCE[r["source"]]
            r["domain"] = r.get("domain") or DOMAIN_OF_SOURCE.get(r["source"], r["source"])
            r["gen_family"] = generator_family(r.get("generator", "human"))
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            stats[(r["lang"], s, r["generator"])] += 1
    meta = {"mc4_time_cut": mc4_cut_ts, "counts": {"|".join(k): v for k, v in sorted(stats.items())}}
    (ROOT / "data" / "dataset_meta.json").write_text(json.dumps(meta, indent=1))
    for k, v in sorted(stats.items()):
        print(k, v)
    print("mC4 time cut:", mc4_cut_ts)


if __name__ == "__main__":
    main()
