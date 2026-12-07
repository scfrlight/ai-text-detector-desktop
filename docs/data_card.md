# Data card

All datasets are downloaded by scripts into `data/` (gitignored). Nothing in this repository contains
dataset text except the short test fixtures in `tests/fixtures/` (with their source and licence noted).

## Sources

| Source | Lang | Class | Licence | Access | How it is used |
|---|---|---|---|---|---|
| Slovak Wikipedia `wikimedia/wikipedia` 20231101.sk | sk | human | CC BY-SA 4.0 | open | 450 articles of at least 2,500 characters; prose paragraphs only; clipped at a sentence boundary to 120-420 words |
| mC4 Slovak shard 00000 `allenai/c4` multilingual | sk | human | ODC-BY | open | 350 web pages (2013-2020 crawls, so before modern LLMs); long lines only; requires the Slovak letters ľ/ô/ä; crawl timestamp used for the time-ordered split |
| HC3 `Hello-SimpleAI/HC3` all.jsonl | en | human + ChatGPT | CC BY-SA | open | 300 question pairs (one human and one ChatGPT answer each) |
| HC3 → Slovak (MT) | sk | human + ChatGPT | CC BY-SA (derived) | generated locally | the same pairs translated with `Helsinki-NLP/opus-mt-en-sk` (MarianMT, beam 2, sentence by sentence) |
| Local generations | sk | AI | model licences (Apache-2.0) | generated locally | topic-matched to a human text (same `topic_id`); 4-7 prompt templates (encyclopaedic, seminar paper, essay, blog, continuation); temperature in {0.5, 0.7, 0.9, 1.1}; top-p 0.95; target 200-350 words |
| STVR news, Zenodo record 21992520 "AI-generated text detection for Slavic languages" | sk | human + DeepSeek | CC BY 4.0 | open | 100 articles (`body` human, `ai_deepseek`). Upstream file names are swapped: the Slovak text is in `CT24_r_chatgpt_deepseek.json`. All 100 `ai_chatgpt` texts were identified as non-Slovak by the language check and dropped. Domain `news_stvr` |
| BLUFF `jsl5710/BLUFF`, `slk` subsets | sk | human + MGT | **CC BY-NC-SA 4.0 (non-commercial)** | open | Human-written fact-check/news articles (many labelled fake, but human-written) and machine-generated articles (MGT=y, HAT=n; Slovak text from `translated_content`, i.e. generated then machine-translated). After the language check: 268 AI (gpt-4.1 152, Qwen3-Next 65, DeepSeek-R1 20, Llama-4 15, Aya 7, Gemini 7, …) and 2,153 unique human texts, of which 268 were sampled to balance the domain. 2,567 rows labelled Slovak were dropped because they were detected as Czech or another language. Domain `bluff_news` |
| Slovak_Sci_Texts `ajtakto/Slovak_Sci_Texts` (plos_sk.zip) | sk | AI (Gemini) | CC0 | open | 600 sampled summaries; **out-of-domain test only** (test/holdout splits), because no open Slovak human scientific text of the same kind was found. Domain `science` |
| RAID `liamdugan/raid` train.csv | en | human + 11 LLMs | MIT | open (11.8 GB) | random sample of rows with `attack == none`, English secondary training only |

Local generators: `BSC-LT/salamandra-2b-instruct`, 64 texts. Generation was stopped early to give the CPU to
the XLM-R fine-tune once the STVR and BLUFF data were added. The planned `Qwen2.5-1.5B-Instruct` (120) and
`Qwen2.5-7B-Instruct` Q4_K_M (24, out-of-generator) runs were **not done**; the commands are in the README §6.2.
HC3 EN→SK translation was stopped at 222 texts (111 pairs) for the same reason.

**Licence consequence:** models trained on BLUFF (the XLM-R fine-tune and the shipped JSON weights) inherit
CC BY-NC-SA 4.0 (non-commercial). The code is MIT.

## Not used (and why)

| Dataset | Status |
|---|---|
| MultiSocial (Macko et al., ACL 2025; Zenodo record 13846152), which includes Slovak | **Restricted.** Request access on Zenodo with an official university or research e-mail; research use only. |
| CEAID (Zenodo 20391069) | Access on request, non-commercial research only. Not downloaded. `research/finetune_xlmr.py --ceaid-dir` is a stub loader. |
| MULTITuDE / MULTITuDE v3 (KInIT) | Not openly downloadable from the Hugging Face Hub at the time of writing; see github.com/kinit-sk/CEAID for the access terms. CEAID has 4,343 Slovak test samples, the best public Slovak benchmark. |
| M4 (Wang et al., EACL 2024) | No Slovak. Not downloaded. |
| MaCoCu-sk | Gated on the Hugging Face Hub (login + terms). Not used. |
| RuATD | Russian; Russian is no longer a target language. |

## Known artefacts and risks

* **Translationese.** Both classes of HC3-MT pass through the same MT system, which compresses style
  differences. The label signal partly survives (content and structure), but detector scores on MT text
  are not representative of native Slovak writing. MT quality is estimated with reference-free COMET
  (`Unbabel/wmt20-comet-qe-da`, `research/data/comet_qe.py`) and 20 manual spot checks.
* **Weak generators.** Small local models (especially Qwen2.5-1.5B) write noticeably worse Slovak than
  commercial assistants. A detector trained on them can learn "ungrammatical = AI". This is why a stronger
  generator (Qwen2.5-7B) is held out, and why performance on commercial-LLM Slovak text is expected to be
  lower than the in-distribution numbers.
* **mC4 noise.** Some mC4 Slovak pages are themselves machine-translated or SEO spam (pre-LLM). They
  are labelled human, which matches what a detector sees in the wild but adds label noise.
* **Topic leakage control.** Each AI text shares the `topic_id` of the human text whose title or first
  sentence prompted it, and splits are made by `topic_id`.

## Splits (`research/data/build_dataset.py`)

* Grouped by `topic_id`: train 50%, calib 15%, test 20%, sealed holdout 15%.
* mC4: time-ordered split. The oldest 65% of topics (by crawl timestamp) go to train/calib, the newest 35% to test/holdout.
* Qwen2.5-7B-Instruct texts: split `oog` (never used for training or calibration).
* The holdout is read only by `research/train_eval.py --unseal`, which logs the access.

Exact counts per split, language and generator: `data/dataset_meta.json` and the README tables.
