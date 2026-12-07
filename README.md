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

**Table 4. Development test split (n = 696)**

| Method / subset | n (AI/human) | AUROC [95% CI] | TPR@1%FPR [95% CI] | F1@0.5 [95% CI] | FPR@0.5 [95% CI] | FPR@0.65 | ECE [95% CI] |
|---|---|---|---|---|---|---|---|
| xlmr_classifier | 440/256 | 0.893 [0.865, 0.920] | 0.134 [0.011, 0.215] | 0.869 [0.846, 0.890] | 0.449 [0.387, 0.512] | 0.000 | 0.246 [0.221, 0.272] |
| stylometry | 440/256 | 0.584 [0.541, 0.631] | 0.018 [0.002, 0.063] | 0.168 [0.124, 0.212] | 0.066 [0.037, 0.098] | 0.008 | 0.332 [0.299, 0.366] |
| perplexity | 440/256 | 0.816 [0.784, 0.848] | 0.125 [0.058, 0.234] | 0.371 [0.320, 0.421] | 0.031 [0.012, 0.054] | 0.000 | 0.270 [0.244, 0.303] |
| binoculars | 440/256 | 0.736 [0.699, 0.769] | 0.143 [0.034, 0.264] | 0.371 [0.320, 0.421] | 0.012 [0.000, 0.027] | 0.000 | 0.296 [0.267, 0.327] |
| fast_detectgpt | 440/256 | 0.650 [0.606, 0.690] | 0.064 [0.024, 0.135] | 0.135 [0.093, 0.176] | 0.012 [0.000, 0.027] | 0.000 | 0.316 [0.285, 0.349] |
| embedding | 440/256 | 0.855 [0.823, 0.885] | 0.082 [0.007, 0.122] | 0.579 [0.533, 0.619] | 0.082 [0.051, 0.120] | 0.059 | 0.330 [0.303, 0.364] |
| ensemble_uncalibrated | 440/256 | 0.929 [0.906, 0.949] | 0.200 [0.038, 0.333] | 0.760 [0.725, 0.792] | 0.059 [0.033, 0.088] | 0.039 | 0.237 [0.215, 0.262] |
| ensemble_platt | 440/256 | 0.929 [0.906, 0.949] | 0.200 [0.038, 0.333] | 0.759 [0.723, 0.791] | 0.059 [0.033, 0.088] | 0.055 | 0.222 [0.198, 0.250] |
| ensemble_isotonic | 440/256 | 0.922 [0.900, 0.943] | 0.159 [0.000, 0.316] | 0.757 [0.721, 0.790] | 0.059 [0.033, 0.088] | 0.039 | 0.236 [0.212, 0.265] |
| ensemble without XLM-R (isotonic) | 440/256 | 0.884 [0.857, 0.908] | 0.073 [0.000, 0.205] | 0.735 [0.698, 0.769] | 0.098 [0.063, 0.134] | 0.043 | 0.282 [0.254, 0.313] |

**Table 5. Leave-one-generator-family-out, classic stack (no XLM-R), test split**

| Method / subset | n (AI/human) | AUROC [95% CI] | TPR@1%FPR [95% CI] | F1@0.5 [95% CI] | FPR@0.5 [95% CI] | FPR@0.65 | ECE [95% CI] |
|---|---|---|---|---|---|---|---|
| chatgpt | 45/256 | 0.859 [0.797, 0.904] | 0.089 [0.000, 0.288] | 0.355 [0.215, 0.490] | 0.023 [0.008, 0.043] | 0.008 | 0.047 [0.028, 0.087] |
| deepseek | 16/256 | 0.874 [0.826, 0.924] | 0.000 [0.000, 0.000] | 0.194 [0.000, 0.388] | 0.047 [0.023, 0.070] | 0.027 | 0.055 [0.031, 0.077] |
| gemini | 351/256 | 0.889 [0.863, 0.917] | 0.026 [0.000, 0.082] | 0.737 [0.700, 0.777] | 0.102 [0.070, 0.141] | 0.027 | 0.278 [0.246, 0.308] |
| qwen | 14/256 | 0.846 [0.757, 0.910] | 0.000 [0.000, 0.000] | 0.207 [0.000, 0.384] | 0.047 [0.023, 0.071] | 0.047 | 0.061 [0.038, 0.089] |
| salamandra | 11/256 | 0.701 [0.523, 0.873] | 0.000 [0.000, 0.231] | 0.065 [0.000, 0.188] | 0.074 [0.043, 0.105] | 0.016 | 0.056 [0.039, 0.089] |

**Table 6. Leave-one-domain-out, classic stack (no XLM-R), test split**

| Method / subset | n (AI/human) | AUROC [95% CI] | TPR@1%FPR [95% CI] | F1@0.5 [95% CI] | FPR@0.5 [95% CI] | FPR@0.65 | ECE [95% CI] |
|---|---|---|---|---|---|---|---|
| bluff_news | 48/59 | 0.405 [0.301, 0.520] | 0.000 [0.000, 0.000] | 0.037 [0.000, 0.122] | 0.085 [0.016, 0.162] | 0.085 | 0.434 [0.324, 0.548] |
| hc3_mt | 18/18 | 0.679 [0.534, 0.817] | 0.000 [0.000, 0.333] | 0.333 [0.100, 0.526] | 0.111 [0.000, 0.278] | 0.111 | 0.303 [0.245, 0.369] |
| news_stvr | 13/13 | 0.284 [0.114, 0.527] | 0.000 [0.000, 0.000] | 0.333 [0.083, 0.588] | 0.538 [0.308, 0.769] | 0.538 | 0.459 [0.264, 0.653] |
| web | 6/69 | 0.813 [0.700, 0.921] | 0.000 [0.000, 0.087] | 0.370 [0.140, 0.560] | 0.232 [0.145, 0.333] | 0.217 | 0.241 [0.179, 0.312] |
| wiki | 5/97 | 0.628 [0.397, 0.881] | 0.000 [0.000, 0.000] | 0.182 [0.000, 0.393] | 0.155 [0.082, 0.227] | 0.031 | 0.147 [0.099, 0.207] |

Reading: the classic (non-XLM-R) stack does not transfer across domains. AUROC is at or below chance when the news domains (bluff_news 0.41, news_stvr 0.28) are held out, because the length/lexical statistics that separate AI from human there are domain-specific. The XLM-R leave-one-domain-out/generator-out runs are in Table 9 (held-out AUROC column).

**Table 7. Paraphrase attack (test AI texts rewritten by a different local LLM; n = 60)**

| Method / subset | n (AI/human) | AUROC [95% CI] | TPR@1%FPR [95% CI] | F1@0.5 [95% CI] | FPR@0.5 [95% CI] | FPR@0.65 | ECE [95% CI] |
|---|---|---|---|---|---|---|---|
| before: ensemble_isotonic | 60/256 | 0.931 [0.897, 0.962] | 0.367 [0.000, 0.556] | 0.770 [0.692, 0.844] | 0.059 [0.034, 0.087] | 0.039 | 0.031 [0.022, 0.063] |
| before: xlmr_classifier | 60/256 | 0.902 [0.862, 0.940] | 0.283 [0.050, 0.436] | 0.485 [0.415, 0.552] | 0.449 [0.390, 0.512] | 0.000 | 0.274 [0.242, 0.309] |
| after: ensemble_isotonic | 60/256 | 0.874 [0.820, 0.920] | 0.317 [0.000, 0.439] | 0.611 [0.505, 0.706] | 0.059 [0.034, 0.087] | 0.039 | 0.052 [0.029, 0.089] |
| after: xlmr_classifier | 60/256 | 0.855 [0.805, 0.903] | 0.150 [0.034, 0.254] | 0.478 [0.409, 0.546] | 0.449 [0.390, 0.512] | 0.000 | 0.271 [0.237, 0.307] |

**Table 8. Test split by length (ensemble, isotonic)**

| Method / subset | n (AI/human) | AUROC [95% CI] | TPR@1%FPR [95% CI] | F1@0.5 [95% CI] | FPR@0.5 [95% CI] | FPR@0.65 | ECE [95% CI] |
|---|---|---|---|---|---|---|---|
| 0-150 words | 19/63 | 0.949 [0.880, 0.992] | 0.526 [0.311, 0.844] | 0.800 [0.596, 0.916] | 0.032 [0.000, 0.093] | 0.000 | 0.045 [0.023, 0.106] |
| 150-250 words | 32/78 | 0.918 [0.859, 0.966] | 0.312 [0.175, 0.733] | 0.814 [0.700, 0.900] | 0.038 [0.000, 0.092] | 0.038 | 0.073 [0.044, 0.135] |
| 250-10000 words | 389/115 | 0.898 [0.857, 0.933] | 0.136 [0.000, 0.309] | 0.749 [0.714, 0.785] | 0.087 [0.038, 0.142] | 0.061 | 0.312 [0.282, 0.349] |

**Table 9. XLM-R fine-tunes (FacebookAI/xlm-roberta-base, CPU)**

| run | excluded | N train | epochs | steps | train time | dev AUROC (test split, calibrated) | held-out AUROC |
|---|---|---|---|---|---|---|---|
| main | – | 915 | 2.0 | 116 | 16.2 min | 0.889 [0.862, 0.916] | – |

**Table 10. Candidate LMs on Slovak (train split, balanced subsample, 256 tokens)**

| candidate | n | AUROC mean log-lik | AUROC burstiness | AUROC Fast-DetectGPT (white-box) | AUROC Fast-DetectGPT (instruct ref) | AUROC Binoculars | s/text |
|---|---|---|---|---|---|---|---|
| slovak-gpt-j-162M | 200 | 0.482 | 0.528 | 0.477 | – | – | 0.25 |
| qwen2.5-0.5B pair | 200 | 0.534 | 0.510 | 0.529 | 0.522 | 0.569 | 0.82 |
| qwen2.5-1.5B pair | 200 | 0.585 | 0.499 | 0.622 | 0.582 | 0.640 | 1.09 |
| salamandra-2b (base only) | 200 | 0.600 | 0.526 | 0.618 | – | – | 0.92 |
| salamandra-2b pair (base + instruct) | – | not run: two 2B models (~9 GB RAM) did not fit next to the fine-tuning jobs; `python research/compare_lms.py --candidates "salamandra-2b pair"` | | | | | |
| gemma-2-2b pair | – | not run: gated on Hugging Face (licence + `huggingface-cli login`) | | | | | |

Chosen: **Qwen2.5-1.5B / -Instruct** (Apache-2.0, best Binoculars and white-box Fast-DetectGPT AUROC among the candidates that share a tokenizer pair; Salamandra-2b base has a marginally higher mean log-likelihood AUROC but no reference model was run). All zero-shot criteria are weak on Slovak (AUROC 0.48-0.64), which is why the fine-tuned XLM-R carries the ensemble. slovak-gpt-j-162M ships `rotary_dim=64` with head_dim 48 and fails in transformers; `aitd/lm.py` sets `rotary_dim=48` (Slovak perplexity 52 vs 68 for 32 and 195 for 16). SlovakBERT PLL (each token masked in turn) is far slower than the LMs (about 10 s per text on this CPU).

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
