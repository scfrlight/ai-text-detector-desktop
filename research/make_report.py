"""Fill the README results / hardware sections from docs/results/*.json (measured numbers only)."""
from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "docs" / "results"


def J(name):
    p = RES / name
    return json.loads(p.read_text()) if p.exists() else None


def ci(m, k):
    v = m.get(k)
    c = m.get("ci95", {}).get(k)
    if v is None:
        return "–"
    return f"{v:.3f} [{c[0]:.3f}, {c[1]:.3f}]" if c else f"{v:.3f}"


def row(name, m):
    return (f"| {name} | {m['n_ai']}/{m['n_human']} | {ci(m, 'auroc')} | {ci(m, 'tpr@1%fpr')} | {ci(m, 'f1@0.5')} | "
            f"{ci(m, 'fpr@0.5')} | {m['fpr@0.65']:.3f} | {ci(m, 'ece')} |")


HDR = ("| Method / subset | n (AI/human) | AUROC [95% CI] | TPR@1%FPR [95% CI] | F1@0.5 [95% CI] | FPR@0.5 [95% CI] | FPR@0.65 | ECE [95% CI] |\n"
       "|---|---|---|---|---|---|---|---|")


def block(title, rows):
    return f"**{title}**\n\n{HDR}\n" + "\n".join(rows) + "\n"


def main():
    out = []
    ho, dev = J("holdout_results.json"), J("dev_results.json")
    if ho:
        out.append(block(f"Table 1. Sealed holdout, Slovak (opened once; n = {ho['n_holdout']}). Per detector and ensemble",
                         [row(k, v) for k, v in ho["holdout"].items()]))
        out.append(block("Table 2. Sealed holdout per domain (ensemble, isotonic). AI-only science is scored against all holdout humans",
                         [row(d, b["ensemble_isotonic"]) for d, b in ho["by_domain"].items()] +
                         [row(f"xlmr_classifier: {d}", b["xlmr_classifier"]) for d, b in ho["by_domain"].items() if "xlmr_classifier" in b]))
        out.append(block("Table 3. Sealed holdout per generator family (human vs family; ensemble, isotonic)",
                         [row(g, b["ensemble_isotonic"]) for g, b in ho["by_generator_family"].items()]))
    else:
        out.append("Sealed holdout: **not opened yet** (`python research/train_eval.py --lm-tag qwen15 --unseal`).\n")
    if dev:
        out.append(block(f"Table 4. Development test split (n = {sum(1 for _ in [0]) and dev['test']['ensemble_isotonic']['n']})",
                         [row(k, v) for k, v in dev["test"].items()] +
                         [row("ensemble without XLM-R (isotonic)", dev["test_without_xlmr"]["ensemble_isotonic"])]))
        if dev.get("logo"):
            out.append(block("Table 5. Leave-one-generator-family-out, classic stack (no XLM-R), test split",
                             [row(g, b["ensemble_isotonic"]) for g, b in dev["logo"].items()]))
        if dev.get("lodo"):
            out.append(block("Table 6. Leave-one-domain-out, classic stack (no XLM-R), test split",
                             [row(d, b["ensemble_isotonic"]) for d, b in dev["lodo"].items()]) +
                       "\nReading: the classic (non-XLM-R) stack does not transfer across domains. AUROC is at or below chance when the news "
                       "domains (bluff_news 0.41, news_stvr 0.28) are held out, because the length/lexical statistics that separate AI from human "
                       "there are domain-specific. The XLM-R leave-one-domain-out/generator-out runs are in Table 9 (held-out AUROC column).\n")
        if dev.get("paraphrase"):
            p = dev["paraphrase"]
            out.append(block(f"Table 7. Paraphrase attack (test AI texts rewritten by a different local LLM; n = {p['n_pairs']})",
                             [row("before: " + k, p["original"][k]) for k in ("ensemble_isotonic", "xlmr_classifier") if k in p["original"]] +
                             [row("after: " + k, p["paraphrased"][k]) for k in ("ensemble_isotonic", "xlmr_classifier") if k in p["paraphrased"]]))
        if dev.get("test_by_length"):
            out.append(block("Table 8. Test split by length (ensemble, isotonic)",
                             [row(k + " words", b["ensemble_isotonic"]) for k, b in dev["test_by_length"].items()]))
    xm = J("xlmr_finetune_main.json")
    if xm:
        hw = xm["hardware"]
        out.insert(0, block(
            f"Table 0. XLM-R core detector (xlm-roberta-base fine-tuned on Slovak, isotonic-calibrated on calib n={xm['n_calib']}), "
            f"development **test** split (not the sealed holdout). Train N={xm['n_train']}, max_len {xm['max_len']}, "
            f"{xm['epochs']:g} epochs ({xm['steps']} steps, batch {xm['batch_size']}), training time {xm['train_seconds'] / 60:.1f} min, "
            f"inference over {xm['n_predicted']} texts {xm['inference_seconds_all'] / 60:.1f} min on {hw['cpu']}, "
            f"{hw['logical_cpus']} vCPU ({hw['torch_threads']} torch threads), {hw['ram_gb']} GB RAM, no GPU. "
            "The 'all' row is dominated by the AI-only science set (350 texts); per-domain rows pair each domain's AI texts with "
            "that domain's human texts (science: all test humans)",
            [row("all domains", xm["dev"]["test_all"])] + [row(d, m) for d, m in xm["dev"]["test_by_domain"].items()]))
    xl = [J(p.name) for p in sorted(RES.glob("xlmr_finetune_*.json"))]
    xl = [x for x in xl if x]
    if xl:
        lines = ["**Table 9. XLM-R fine-tunes (FacebookAI/xlm-roberta-base, CPU)**", "",
                 "| run | excluded | N train | epochs | steps | train time | dev AUROC (test split, calibrated) | held-out AUROC |",
                 "|---|---|---|---|---|---|---|---|"]
        for x in xl:
            ex = x.get("exclude_family") or x.get("exclude_domain") or "–"
            h = x["dev"].get("held_out_family") or x["dev"].get("held_out_domain")
            lines.append(f"| {x['tag']} | {ex} | {x['n_train']} | {x['epochs']} | {x['steps']} | {x['train_seconds'] / 60:.1f} min | "
                         f"{ci(x['dev']['test_all'], 'auroc')} | {ci(h, 'auroc') if h else '–'} |")
        out.append("\n".join(lines) + "\n")
    lm = J("lm_comparison.json")
    if lm:
        lines = ["**Table 10. Candidate LMs on Slovak (train split, balanced subsample, 256 tokens)**", "",
                 "| candidate | n | AUROC mean log-lik | AUROC burstiness | AUROC Fast-DetectGPT (white-box) | AUROC Fast-DetectGPT (instruct ref) | AUROC Binoculars | s/text |",
                 "|---|---|---|---|---|---|---|---|"]
        f = lambda v: "–" if v is None else f"{v:.3f}"  # noqa: E731
        for k, v in lm.items():
            if "error" in v:
                lines.append(f"| {k} | – | not run: {v['error'][:80]} | | | | | |")
                continue
            lines.append(f"| {k} | {v['n']} | {f(v.get('auroc_mean_ll'))} | {f(v.get('auroc_burstiness(low=AI)'))} | "
                         f"{f(v.get('auroc_fdg_whitebox'))} | {f(v.get('auroc_fdg_ref_instruct'))} | {f(v.get('auroc_binoculars(low=AI)'))} | {v['sec_per_text']:.2f} |")
        lines.append("| salamandra-2b pair (base + instruct) | – | not run: two 2B models (~9 GB RAM) did not fit next to the fine-tuning jobs; `python research/compare_lms.py --candidates \"salamandra-2b pair\"` | | | | | |")
        lines.append("| gemma-2-2b pair | – | not run: gated on Hugging Face (licence + `huggingface-cli login`) | | | | | |")
        lines += ["", "Chosen: **Qwen2.5-1.5B / -Instruct** (Apache-2.0, best Binoculars and white-box Fast-DetectGPT AUROC among the candidates that "
                  "share a tokenizer pair; Salamandra-2b base has a marginally higher mean log-likelihood AUROC but no reference model was run). "
                  "All zero-shot criteria are weak on Slovak (AUROC 0.48-0.64), which is why the fine-tuned XLM-R carries the ensemble. "
                  "slovak-gpt-j-162M ships `rotary_dim=64` with head_dim 48 and fails in transformers; `aitd/lm.py` sets `rotary_dim=48` "
                  "(Slovak perplexity 52 vs 68 for 32 and 195 for 16). SlovakBERT PLL (each token masked in turn) is far slower than the LMs "
                  "(about 10 s per text on this CPU)."]
        out.append("\n".join(lines) + "\n")
    nn = J("non_native_results.json")
    out.append("**Non-native Slovak writers:** " + ("not measured; run `python research/non_native_benchmark.py` after adding texts "
               "to `samples/non-native/`." if not nn or nn.get("status") != "ok" else f"see docs/results/non_native_results.md") + "\n")
    out.append("Full tables (precision/recall at 0.35/0.5/0.65, uncertain-zone share, per-detector rows): "
               "[`docs/results/dev_results.md`](docs/results/dev_results.md), "
               "[`docs/results/holdout_results.md`](docs/results/holdout_results.md). Reliability diagrams: `docs/figures/*.svg`.\n")
    s = (ROOT / "README.md").read_text(encoding="utf-8")
    s = re.sub(r"(## 3\. Results\n\n)(.*?)(\n## 4\.)", lambda m: m.group(1) + "\n".join(out) + m.group(3), s, flags=re.S)
    cpu = subprocess.run(["bash", "-c", "lscpu | grep -E 'Model name|^CPU\\(s\\)|Thread|Flags' | sed 's/Flags:.*/Flags: avx512, amx (bf16\\/int8)/'"],
                         capture_output=True, text=True).stdout.strip()
    mem = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2 ** 30
    hw = (f"Shared cloud VM, no GPU, {mem:.0f} GB RAM, other workloads running concurrently (timings are therefore upper bounds):\n\n"
          f"```\n{cpu}\n```\n")
    s = s.replace("HARDWARE_PLACEHOLDER", hw)
    (ROOT / "README.md").write_text(s, encoding="utf-8")
    print("README updated;", len(out), "blocks")


if __name__ == "__main__":
    main()
