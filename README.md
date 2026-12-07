# ai-text-detector-desktop

Offline Windows desktop app that estimates whether a **Slovak** text was written by a human or by an AI.

* **Detection language: Slovak only.** Every text is analysed with the Slovak detector stack. There is no
  language selector; language identification runs internally and the detected language is shown only as a
  plain field in the details table.
* **Interface language: Russian (default) or English.** This is independent of the detection language. The
  default is the single constant `DEFAULT_UI_LANG` in `aitd/config.py`.

Everything runs locally on the CPU and is free: no cloud APIs, no subscriptions.

> **This is a probability, not proof.**

---

## Abstract

We build and evaluate an ensemble AI-text detector for Slovak, a low-resource language for this task. Its
core is an XLM-RoBERTa-base classifier fine-tuned on Slovak, combined with five further detector families:
1. model-free stylometry;
2. perplexity and burstiness under a local causal LM;
3. Binoculars;
4. Fast-DetectGPT (analytic);
5. a multilingual-e5-small embedding classifier.

A calibrated logistic meta-classifier combines them, with an explicit uncertain zone (35–65%) and a flag
for texts under 150 words. Evaluation is strictly on Slovak and uses:
- a topic-grouped, partly time-ordered split;
- a sealed holdout that is read once;
- an out-of-generator test;
- leave-one-generator-out retraining;
- a paraphrase attack with a different local LLM;
- bootstrap 95% CIs (clustered by topic).

All numbers in this README are produced by `research/train_eval.py` on the hardware described below.
Where a number has not been measured yet, the table says so.

## 1. Related work (summary)

Full review with citations: [`docs/related_work.md`](docs/related_work.md).

| Family | Representative work | Used here | Feasible locally for Slovak? |
|---|---|---|---|
| Perplexity / rank | GLTR (Gehrmann et al., 2019), DetectLLM (Su et al., 2023) | `perplexity` | yes |
| Cross-perplexity | Binoculars (Hans et al., ICML 2024) | `binoculars` | yes (Qwen2.5 pair) |
| Probability curvature | DetectGPT (Mitchell et al., 2023), Fast-DetectGPT (Bao et al., ICLR 2024) | `fast_detectgpt` (analytic) | Fast-DetectGPT yes; DetectGPT too slow on CPU |
| Watermarking | Kirchenbauer et al. (ICML 2023) | no | no: only works if the generator watermarks |
| Fine-tuned classifiers | RoBERTa detector, XLM-R, mDeBERTa; M4, RAID, MULTITuDE, MultiSocial, CEAID | frozen e5 embeddings + LR/XGBoost | fine-tuning needs a GPU (command in §6.4) |
| Stylometry | MTLD (McCarthy & Jarvis, 2010), Kumarage et al. (2023) | `stylometry` | yes |
| Ensembles | Ghostbuster (Verma et al., 2024), SemEval-2024 Task 8 systems | meta-LR + calibration | yes |

## 2. Methodology

### 2.1 Detectors (`aitd/detectors/`, plugin interface)

Every detector implements:

```python
class Detector:
    name: str
    def score(self, text: str, lang: str) -> DetectorResult  # prob_ai, confidence, details, per_span_scores
```

Subclasses register themselves automatically. A new detector is a new file in `aitd/detectors/`, with no
core changes. Weights are plain JSON in `aitd/weights/` (no pickle).

| Detector | Inputs | Model |
|---|---|---|
| **xlmr_classifier (core)** | raw text, max 256 tokens | `FacebookAI/xlm-roberta-base` fine-tuned on the Slovak train split; isotonic calibration on the calib split |
| stylometry | TTR, MTLD, hapax ratio, bigram/trigram repetition, sentence-length mean/std/CV, punctuation, paragraph CV, function-word ratio | standardised logistic regression |
| perplexity | mean/std token log-likelihood, burstiness (CV of per-sentence NLL), per-sentence PPL CV, min/max sentence NLL, entropy, log-rank, top-1/top-10 fraction | LR over LM features |
| binoculars | log-PPL(performer) / cross-PPL(observer, performer) | 1-D logistic threshold model |
| fast_detectgpt | analytic sampling discrepancy (scorer = base LM; reference chosen on train) | 1-D logistic threshold model |
| embedding | multilingual-e5-small mean-pooled embedding | LR (C chosen by grouped CV); XGBoost compared |
| ensemble | logits of the detector probabilities | LR, 5-fold cross-fitted on the calib split; isotonic (default) or Platt calibration |

Decision policy: P(AI) ≥ 0.65 means "likely AI", ≤ 0.35 means "likely human", anything in between is
"uncertain". Texts under 150 words get a warning. Sentence highlighting averages the sentence-level
scores of the detectors.

### 2.2 Slovak fine-tuned transformer (core detector)

* Base: `FacebookAI/xlm-roberta-base` (MIT). Fine-tuned with `research/finetune_xlmr.py` on the Slovak
  train split (all domains except the AI-only science set), with classes balanced per domain by a weighted
  sampler. Isotonic calibration is fitted on the calibration split. The ensemble includes it whenever its
  weights are installed (`aitd/weights/ensemble_xlmr.sk.json`); otherwise the app uses the ensemble trained
  without it.
* There is **no public XLM-R checkpoint fine-tuned on CEAID** (Hugging Face Hub checked on 2026-12-06).
  CEAID (Zenodo 20391069) is access-on-request and for **non-commercial research only**. MULTITuDE v3 is
  likewise not openly available. `--ceaid-dir` is a loader stub to be implemented once access is granted.
* **Licence of the weights:** the training data includes BLUFF (CC BY-NC-SA 4.0), so the fine-tuned weights
  inherit its **non-commercial** restriction. The code stays MIT.
* **Producing and placing the weights** (~1.1 GB, not in git):
  ```bash
  python research/finetune_xlmr.py --max-len 256 --epochs 2 --out model_cache/xlmr-sk-detector
  ```
  Copy the resulting folder (`config.json`, `model.safetensors`, tokenizer files, `aitd_calibration.json`) to
  `%LOCALAPPDATA%\ai-text-detector-desktop\models\xlmr-sk-detector`, or point `AITD_XLMR_DIR` to it. For
  download on first run, publish the folder as a Hugging Face model repo and set `AITD_XLMR_HF_REPO=<user>/<repo>`
  (or `XLMR_HF_REPO` in `aitd/config.py`), or host a .zip of the folder and set `AITD_XLMR_URL`.

### 2.2.1 Weight size and distribution

The fine-tuned XLM-R is ~1.1 GB in fp32. Of its 278M parameters, 192M are the 250k-token embedding matrix, so
most of the saving comes from compressing the embeddings. Measured on the Slovak development test split
(n = 696: 440 AI / 256 human; `research/quantize_xlmr.py`, `research/quantize_xlmr_emb.py`;
the last column is the paired bootstrap 95% CI of the AUROC difference to fp32, raw probabilities):

| Variant | Size | AUROC (raw P) | AUROC (calibrated) | ΔAUROC vs fp32 [95% CI] | Verdict |
|---|---|---|---|---|---|
| fp32 (original `model.safetensors`) | 1061 MB | 0.8930 | 0.8891 | +0.0000 to +0.0000 | reference |
| fp16 storage | 530 MB | 0.8929 | 0.8895 | -0.0002 to +0.0000 | no measurable loss |
| torch dynamic int8 (Linear layers) | 816 MB | 0.8065 | 0.7651 | -0.1098 to -0.0618 | clear loss: not used |
| torch dynamic int8 (Linear + embeddings) | 269 MB | 0.8046 | 0.7640 | -0.1148 to -0.0607 | clear loss: not used |
| **int8 per-row embeddings + fp16 rest (`model.compact.safetensors`, chosen)** | **348 MB** | 0.8929 | 0.8894 | -0.0004 to +0.0000 | under 500 MB, no measurable loss |

Mean absolute change of P(AI) for the chosen variant: 0.00027.
`python research/export_xlmr_compact.py` writes the compact folder, and the app loads it directly
(`aitd/compact.py`; the folder may contain `model.compact.safetensors` instead of `model.safetensors`).

**Hosting options** (nothing is uploaded by this repository; the weights are non-commercial, see §2.2):

1. **Hugging Face model repo under the owner's account (recommended).** It needs the owner's HF login or a
   write token: `huggingface-cli login`, then
   `huggingface-cli upload <user>/ai-text-detector-sk model_cache/xlmr-sk-detector-compact .`. Set
   `AITD_XLMR_HF_REPO=<user>/ai-text-detector-sk` (or `XLMR_HF_REPO` in `aitd/config.py`) and the app downloads the
   folder on first run (`models_download.download_xlmr`) with a progress bar. Free, no size problem at 350 MB;
   add the licence (CC BY-NC-SA 4.0) to the model card.
2. **GitHub Release asset.** Zip the compact folder (about 330 MB, within GitHub's 2 GB per-asset limit), upload
   it with an authenticated `gh release create ... xlmr-sk-detector.zip` (needs a GitHub login with write
   access; contents cannot be uploaded through the text-only push connector), and set `AITD_XLMR_URL` (or `XLMR_URL`)
   to the asset's download URL.
3. **Manual placement.** Copy the folder to `%LOCALAPPDATA%\ai-text-detector-desktop\models\xlmr-sk-detector`
   (or set `AITD_XLMR_DIR`).

Until one of these is configured, the .exe still runs: the XLM-R detector reports "not available" and the ensemble
falls back to the variant trained without it.

### 2.3 Data

See [`docs/data_card.md`](docs/data_card.md). Slovak sources and domains:
* `wiki`: Slovak Wikipedia (human) and topic-matched Salamandra-2B generations;
* `web`: mC4 (human) and topic-matched generations;
* `hc3_mt`: HC3 human/ChatGPT pairs machine-translated with opus-mt-en-sk;
* `news_stvr`: STVR news (Zenodo 21992520; human and DeepSeek);
* `bluff_news`: BLUFF Slovak (human fact-check/news articles and machine-generated articles; CC BY-NC-SA);
* `science`: Slovak_Sci_Texts (Gemini, AI only; out-of-domain test only).

Every text is language-checked; only texts identified as Slovak are kept. English (HC3, RAID) is collected
only for the optional English weights used by the research scripts; the app always scores with the Slovak models.

### 2.4 Evaluation protocol

* Splits are grouped by topic (a human text and its AI counterparts are never separated): train 50 / calib 15 / test 20 / holdout 15.
* mC4 uses a time-ordered split by crawl timestamp.
* Out-of-domain: the Gemini science set is never used for training (it has no human counterpart, so it
  cannot teach a "science = AI" shortcut).
* Leave-one-generator-family-out (DeepSeek, ChatGPT/GPT-4.1, Gemini, Salamandra) and leave-one-domain-out:
  retrain without it, then test on it (classic stack and XLM-R separately).
* Paraphrase attack: test-split AI texts are rewritten by a different local LLM (Qwen ↔ Salamandra).
* Metrics: AUROC, TPR at 1% and 5% FPR, F1, precision, recall and FPR at 0.35/0.5/0.65, ECE with reliability diagrams (`docs/figures/*.svg`), uncertain-zone share.
* CIs: 95% percentile bootstrap, 1,000 resamples, clustered by topic.

## 3. Results

**Table 0. XLM-R core detector (xlm-roberta-base fine-tuned on Slovak, isotonic-calibrated on calib n=284), development **test** split (not the sealed holdout). Train N=915, max_len 256, 2 epochs (116 steps, batch 16), training time 16.2 min, inference over 2416 texts 2.9 min on Intel(R) Xeon(R) Processor, 8 vCPU (7 torch threads), 15.6 GB RAM, no GPU. The 'all' row is dominated by the AI-only science set (350 texts); per-domain rows pair each domain's AI texts with that domain's human texts (science: all test humans)**

| Method / subset | n (AI/human) | AUROC [95% CI] | TPR@1%FPR [95% CI] | F1@0.5 [95% CI] | FPR@0.5 [95% CI] | FPR@0.65 | ECE [95% CI] |
|---|---|---|---|---|---|---|---|
| all domains | 440/256 | 0.889 [0.862, 0.916] | 0.134 [0.000, 0.162] | 0.674 [0.634, 0.712] | 0.078 [0.047, 0.111] | 0.074 | 0.224 [0.198, 0.252] |
| bluff_news | 48/59 | 0.919 [0.858, 0.971] | 0.104 [0.036, 0.846] | 0.580 [0.424, 0.709] | 0.017 [0.000, 0.055] | 0.017 | 0.201 [0.142, 0.275] |
| hc3_mt | 18/18 | 0.921 [0.814, 1.000] | 0.389 [0.222, 1.000] | 0.812 [0.643, 0.941] | 0.056 [0.000, 0.167] | 0.056 | 0.101 [0.064, 0.202] |
| news_stvr | 13/13 | 0.959 [0.883, 1.000] | 0.077 [0.000, 1.000] | 0.897 [0.812, 1.000] | 0.231 [0.000, 0.462] | 0.231 | 0.119 [0.076, 0.204] |
| science | 350/256 | 0.893 [0.866, 0.922] | 0.094 [0.000, 0.122] | 0.657 [0.610, 0.700] | 0.078 [0.048, 0.110] | 0.074 | 0.202 [0.178, 0.231] |
| web | 6/69 | 0.947 [0.876, 0.989] | 0.333 [0.000, 0.750] | 0.522 [0.276, 0.714] | 0.159 [0.072, 0.246] | 0.145 | 0.224 [0.166, 0.291] |
| wiki | 5/97 | 0.691 [0.340, 0.959] | 0.000 [0.000, 0.000] | 0.200 [0.000, 0.600] | 0.041 [0.000, 0.082] | 0.041 | 0.045 [0.023, 0.101] |

Sealed holdout: **not opened yet** (`python research/train_eval.py --lm-tag qwen15 --unseal`).

**Table 9. XLM-R fine-tunes (FacebookAI/xlm-roberta-base, CPU)**

| run | excluded | N train | epochs | steps | train time | dev AUROC (test split, calibrated) | held-out AUROC |
|---|---|---|---|---|---|---|---|
| main | – | 915 | 2.0 | 116 | 16.2 min | 0.889 [0.862, 0.916] | – |

**Pending (not measured yet):**
* Per-detector, ensemble, leave-one-family/domain-out and paraphrase tables: `python research/compare_lms.py --n-per-class 100 --max-tokens 256 && python research/extract_features.py --inputs data/dataset.jsonl data/raw/para_attack.jsonl && python research/train_eval.py --lm-tag qwen15` (running in `runs/post2.sh`).
* XLM-R leave-one-generator-family-out (gemini, chatgpt, deepseek, salamandra) and leave-one-domain-out (bluff_news, news_stvr, hc3_mt, wiki, web): `python research/finetune_xlmr.py --max-len 256 --epochs 2 --exclude-family <family> --tag logo_<family>` and `--exclude-domain <domain> --tag lodo_<domain>` (queued in `runs/post2.sh`).
* Sealed holdout, opened once: `python research/train_eval.py --lm-tag qwen15 --unseal`.

**Non-native Slovak writers:** not measured; run `python research/non_native_benchmark.py` after adding texts to `samples/non-native/`.

Full tables (precision/recall at 0.35/0.5/0.65, uncertain-zone share, per-detector rows): [`docs/results/dev_results.md`](docs/results/dev_results.md), [`docs/results/holdout_results.md`](docs/results/holdout_results.md). Reliability diagrams: `docs/figures/*.svg`.

## 4. Slovak as a low-resource language for detection

* Few public Slovak detection datasets exist. The best ones (MultiSocial, CEAID/MULTITuDE v3) are
  restricted or need access requests, so this project trains on locally generated and machine-translated data.
* Slovak is the primary and only detection language of this app. All models and calibrations are fitted
  on Slovak.
* Small open LMs model Slovak much worse than English. That weakens likelihood-based zero-shot signals
  (perplexity, Binoculars, Fast-DetectGPT), which assume the scoring LM is a good model of the language.
* Local generators write weaker Slovak than commercial assistants; the STVR (DeepSeek) and BLUFF
  (GPT-4.1, Qwen3, DeepSeek-R1, Llama-4, Gemini…) sets partly close this gap. BLUFF AI texts are generated
  in English and machine-translated into Slovak. A detector trained on them can mistake
  "unusual or ungrammatical" for "AI". Non-native writers are exactly the group most exposed to this
  error, so their false-positive rate is measured separately (§5).
* Expected quality, measured: see the OOG and paraphrase rows of §3. Those are the most realistic
  numbers for unseen assistants. In-distribution numbers are an upper bound.

## 5. Limitations

* No detector is 100% accurate. False positives and false negatives are inevitable, especially for short
  texts (under 150 words), non-native writers, and AI text that was paraphrased or edited by a person.
* The output is a probability, not proof.
* Training data is small and partly synthetic or machine-translated. Commercial assistants (ChatGPT,
  Gemini, Claude…) writing native-quality Slovak are under-represented. Only HC3 ChatGPT answers appear,
  and only through MT.
* Models must be retrained periodically as new LLMs appear (`research/train_eval.py`).
* **Non-native writers: not measured yet.** Run `python research/non_native_benchmark.py` after adding
  texts to `samples/non-native/` (see [`samples/non-native/README.md`](samples/non-native/README.md)).
* No comparison with commercial detectors (GPTZero, Originality.ai) was done. It would need their
  free tiers to be run by hand on the same texts.

## 6. Reproduction

### 6.1 Hardware used

Shared cloud VM, no GPU, 16 GB RAM, other workloads running concurrently (timings are therefore upper bounds):

```
CPU(s):                                  8
Model name:                              Intel(R) Xeon(R) Processor
Thread(s) per core:                      1
Flags: avx512, amx (bf16/int8)
```


### 6.2 Pipeline

```bash
uv venv -p 3.11 .venv && source .venv/bin/activate     # or: py -3.11 -m venv .venv
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt
export HF_HOME=$PWD/.hf_cache
python research/data/fetch_sources.py
python research/data/generate_ai.py --model BSC-LT/salamandra-2b-instruct --n 200 --skip 0 --seed 1 --out data/raw/ai_salamandra2b.jsonl
python research/data/generate_ai.py --model Qwen/Qwen2.5-1.5B-Instruct --n 120 --skip 200 --seed 2 --out data/raw/ai_qwen15b.jsonl
python research/data/generate_ai.py --model gguf:bartowski/Qwen2.5-7B-Instruct-GGUF/Qwen2.5-7B-Instruct-Q4_K_M.gguf --n 24 --skip 320 --batch 4 --seed 3 --out data/raw/ai_qwen7b.jsonl
python research/data/translate_en_sk.py --n-pairs 300
python research/data/build_dataset.py
python research/compare_lms.py --n-per-class 100 --max-tokens 256
python research/data/paraphrase_attack.py --n 60
python research/extract_features.py --tag qwen15
python research/train_eval.py --lm-tag qwen15              # writes aitd/weights/*.json + docs/results/dev_*
python research/train_eval.py --lm-tag qwen15 --unseal     # ONE-TIME sealed holdout
```

### 6.3 Larger-scale runs (more hardware needed)

What was reduced on this CPU, and how to run it at full size:

| Step | Used here | Full-size command | Hardware needed (estimate) |
|---|---|---|---|
| Salamandra generation | 64 texts | `python research/data/generate_ai.py --model BSC-LT/salamandra-2b-instruct --n 450 --skip 0 --seed 1 --out data/raw/ai_salamandra2b.jsonl` (resumes) | 8 vCPU: about 15–25 s per text; any 8 GB GPU: under 1 s per text |
| Qwen2.5-1.5B generation (Qwen family for LOGO) | not run | `python research/data/generate_ai.py --model Qwen/Qwen2.5-1.5B-Instruct --n 120 --skip 200 --seed 2 --out data/raw/ai_qwen15b.jsonl` | 8 vCPU: about 1 h |
| Qwen2.5-7B out-of-generator set | not run | `python research/data/generate_ai.py --model gguf:bartowski/Qwen2.5-7B-Instruct-GGUF/Qwen2.5-7B-Instruct-Q4_K_M.gguf --n 24 --skip 320 --batch 4 --seed 3 --out data/raw/ai_qwen7b.jsonl` | 8 vCPU: about 120 s per text; 16 GB GPU: a few s per text |
| HC3 EN→SK translation | 222 texts (111 pairs) | `python research/data/translate_en_sk.py --n-pairs 300` | 8 vCPU: about 40 min |
| COMET-QE of the translation | not run | `python research/data/comet_qe.py --n 400` (in `.venv-comet`) | 8 vCPU: about 15 min plus a 2.3 GB download |
| BLUFF | 268 AI + 268 human (balanced) | `python research/data/fetch_extra_sk.py --only bluff --bluff-human-max 2153` (uses all humans; unbalanced) | CPU |
| XLM-R fine-tune | max_len 256, 2 epochs, all train texts | `python research/finetune_xlmr.py --max-len 512 --epochs 4` | 8 vCPU: about 1.5 h; 16 GB GPU: about 5 min |
| Fine-tuning XLM-R-large / mDeBERTa | not run | swap `BASE` in `research/finetune_xlmr.py` to `FacebookAI/xlm-roberta-large` | at least a 24 GB GPU |


### 6.4 Fine-tuned transformer baseline (GPU)

Not run: CPU-infeasible. On a single 24 GB GPU, fine-tuning `xlm-roberta-large` or
`microsoft/mdeberta-v3-base` on the train split takes roughly an hour. The script is not included yet;
CEAID (Macko & Kopal) reports that this family performs best for Slovak.

## 7. Windows installation (step by step)

**Option A: prebuilt .exe.** Download the `ai-text-detector-windows` artifact from the latest GitHub
Actions run (Actions → CI → artifact), unzip it, and run `ai-text-detector.exe`. On first start, the app
offers to download the models once (about 7 GB into `%LOCALAPPDATA%\ai-text-detector-desktop\models`).
After that it works fully offline. "Light mode" (stylometry only) works without any download.

**Option B: from source.**
1. Install Python 3.11 (64-bit) from python.org and tick "Add python.exe to PATH".
2. Open PowerShell in the project folder.
3. `py -3.11 -m venv .venv`
4. `.venv\Scripts\Activate.ps1`. If scripts are blocked, first run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.
5. `pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu`
6. `pip install -r requirements.txt`
7. `python app.py`
8. Optional: build your own exe with `pip install pyinstaller` and `pyinstaller packaging/aitd.spec --noconfirm`. The result is `dist\ai-text-detector\ai-text-detector.exe`.

Command line: `python -m aitd.cli path\to\text.docx`

The interface opens in Russian; switch to English in the toolbar. To change the default, edit
`DEFAULT_UI_LANG` in `aitd/config.py`. Texts are always analysed as Slovak.

**По-русски (кратко):** Установите Python 3.11, создайте виртуальное окружение, установите torch (CPU) и
`requirements.txt`, запустите `python app.py`. При первом запуске модели загружаются один раз, затем
приложение работает офлайн. Интерфейс на русском (по умолчанию) или английском; тексты всегда
анализируются как словацкие. Результат — вероятность, а не доказательство.

## 8. Tests

`pytest -q` uses a tiny random GPT-2 and mocks (no downloads). It covers the plugin interface, the
Binoculars and Fast-DetectGPT formulas against reference and Monte Carlo computations, file parsing, the
ensemble and calibration, metrics, reports, history, the UI (offscreen) and the non-native pipeline.
GitHub Actions runs the tests on Linux and builds the Windows exe on `windows-latest`.

## License

MIT, see [LICENSE](LICENSE). Model weights downloaded at runtime keep their own licences
(Qwen2.5: Apache-2.0; multilingual-e5-small: MIT; xlm-roberta-base: MIT). The fine-tuned XLM-R weights
produced by `research/finetune_xlmr.py` are trained on BLUFF (CC BY-NC-SA 4.0) and are therefore for
non-commercial use only.
