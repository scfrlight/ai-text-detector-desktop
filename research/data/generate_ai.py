"""Generate Slovak AI texts locally with open instruction-tuned LLMs (CPU).

Each AI text is *topic-matched* to a human text (same topic_id), so that splits grouped by
topic never put a human text and its AI counterpart on different sides of a split.

Prompt templates and sampling temperatures are varied per sample (recorded in the output).

Usage:
  python research/data/generate_ai.py --model Qwen/Qwen2.5-1.5B-Instruct --n 300 --out data/raw/ai_qwen15.jsonl
  python research/data/generate_ai.py --model BSC-LT/salamandra-2b-instruct --n 150 --out data/raw/ai_salamandra.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from aitd.text_utils import normalize_ws, word_count  # noqa: E402
from research.data.llm_backend import ChatLLM  # noqa: E402

TEMPLATES_WIKI = [
    "Napíš encyklopedický text po slovensky (asi {w} slov) na tému: {topic}. Píš súvislý text v odsekoch, bez nadpisov a bez odrážok.",
    "Napíš krátku seminárnu prácu v slovenčine (približne {w} slov) na tému „{topic}“. Iba súvislý text, žiadne nadpisy.",
    "Vysvetli po slovensky v rozsahu asi {w} slov, čo by mal študent vedieť o téme: {topic}. Odpovedz súvislým textom.",
    "Si študent vysokej školy. Napíš esej po slovensky (okolo {w} slov) o téme {topic}. Nepoužívaj nadpisy ani zoznamy.",
]
TEMPLATES_WEB = [
    "Napíš po slovensky článok na web (asi {w} slov), ktorý začína touto myšlienkou: „{topic}“. Píš súvislý text bez nadpisov.",
    "Napíš po slovensky blogový príspevok (približne {w} slov) na tému, ktorú naznačuje táto veta: „{topic}“. Bez odrážok a nadpisov.",
    "Pokračuj v písaní slovenského textu (asi {w} slov) na rovnakú tému ako veta: „{topic}“. Iba súvislý text.",
]
TEMPS = [0.5, 0.7, 0.9, 1.1]

SYSTEM = "Si užitočný asistent. Vždy odpovedáš výhradne po slovensky."


def topic_of(row: dict) -> tuple[str, list[str]]:
    if row["source"] == "wiki_sk":
        return row["title"], TEMPLATES_WIKI
    first = row["text"].split(". ")[0][:220]
    return first, TEMPLATES_WEB


def clean(text: str) -> str:
    text = normalize_ws(text)
    lines = [l for l in text.split("\n") if not l.strip().startswith(("#", "**", "Názov", "Nadpis"))]
    return normalize_ws("\n".join(lines).replace("**", ""))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max-new", type=int, default=520)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip", type=int, default=0, help="skip first K human rows (to avoid overlap between generators)")
    ap.add_argument("--human", nargs="+", default=["data/raw/wiki_sk.jsonl", "data/raw/mc4_sk.jsonl"])
    a = ap.parse_args()
    rng = random.Random(a.seed)
    humans = []
    for p in a.human:
        humans += [json.loads(l) for l in open(ROOT / p, encoding="utf-8")]
    random.Random(42).shuffle(humans)
    humans = humans[a.skip: a.skip + a.n]

    llm = ChatLLM(a.model, seed=a.seed)
    out_path = ROOT / a.out
    done = set()
    if out_path.exists():
        done = {json.loads(l)["topic_id"] for l in open(out_path, encoding="utf-8")}
    todo = [h for h in humans if h["topic_id"] not in done]
    print(f"{len(todo)} to generate with {a.model}", flush=True)
    gen_name = llm.name
    t0 = time.time()
    with open(out_path, "a", encoding="utf-8") as f:
        for i in range(0, len(todo), a.batch):
            batch = todo[i: i + a.batch]
            temp = rng.choice(TEMPS)
            prompts, metas = [], []
            for h in batch:
                topic, tpls = topic_of(h)
                tpl_i = rng.randrange(len(tpls))
                w = rng.choice([200, 250, 300, 350])
                user = tpls[tpl_i].format(w=w, topic=topic)
                msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
                prompts.append(msgs)
                metas.append(dict(template=f"{'wiki' if h['source']=='wiki_sk' else 'web'}-{tpl_i}", target_words=w, prompt=user))
            texts = llm.chat(prompts, temperature=temp, max_new=a.max_new)
            for h, m, t in zip(batch, metas, texts):
                t = clean(t)
                rec = dict(id=f"{gen_name}-{h['topic_id']}", text=t, label=1, lang="sk", source=f"gen_{h['source']}",
                           generator=gen_name, topic_id=h["topic_id"], temperature=temp, timestamp=None, **m)
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            el = time.time() - t0
            print(f"{i + len(batch)}/{len(todo)} {el:.0f}s words={[word_count(t) for t in texts]}", flush=True)


if __name__ == "__main__":
    main()
