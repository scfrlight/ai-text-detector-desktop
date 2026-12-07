# Related work

The citations below are real publications; arXiv identifiers are given where they exist. Each family
is marked with whether it is **feasible locally for Slovak** in this project (CPU-only, open models,
no paid APIs).

## 1. Likelihood / perplexity-based zero-shot detection
* Gehrmann, Strobelt, Rush (2019). *GLTR: Statistical Detection and Visualization of Generated Text.* ACL 2019 (System Demonstrations). arXiv:1906.04043. Token rank and probability statistics under a reference LM.
* Su, Zhuo, Wang, Nakov (2023). *DetectLLM: Leveraging Log Rank Information for Zero-Shot Detection of Machine-Generated Text.* Findings of EMNLP 2023. arXiv:2306.05540.
* GPTZero (Tian & Cui, 2023) popularised perplexity plus "burstiness" (variation of perplexity across sentences). It is a commercial product with no peer-reviewed paper.
* Hans, Schwarzschild, Cherepanova, Kazemi, Saha, Goldblum, Geiping, Goldstein (2024). *Spotting LLMs With Binoculars: Zero-Shot Detection of Machine-Generated Text.* ICML 2024. arXiv:2401.12070. The ratio of log-perplexity to observer/performer cross-perplexity; needs two LMs that share a tokenizer.

**Feasible for Slovak: yes.** We use perplexity/burstiness/rank features (`perplexity` detector) and
Binoculars with a Qwen2.5 base/instruct pair. Quality depends on how well the small LM models Slovak,
which is why candidate LMs are compared on Slovak data (`research/compare_lms.py`).

## 2. Perturbation / probability-curvature methods
* Mitchell, Lee, Khazatsky, Manning, Finn (2023). *DetectGPT: Zero-Shot Machine-Generated Text Detection using Probability Curvature.* ICML 2023. arXiv:2301.11305. It needs about 100 T5 mask-filling perturbations per text, which is **CPU-infeasible** at interactive speed.
* Bao, Zhao, Teng, Yang, Zhang (2024). *Fast-DetectGPT: Efficient Zero-Shot Detection of Machine-Generated Text via Conditional Probability Curvature.* ICLR 2024. arXiv:2310.05130. Its analytic sampling discrepancy needs a single forward pass per model.
* Bao, Zhao, He, Zhang (2025). *Glimpse: Enabling White-Box Methods to Use Proprietary Models for Zero-Shot LLM-Generated Text Detection.* ICLR 2025. arXiv:2412.11506. Requires a proprietary API, so it is excluded here (no paid APIs).

**Feasible for Slovak: Fast-DetectGPT yes** (analytic version, Qwen2.5 scorer/reference). The original DetectGPT is not.

## 3. Watermarking
* Kirchenbauer, Geiping, Wen, Katz, Miers, Goldstein (2023). *A Watermark for Large Language Models.* ICML 2023. arXiv:2301.10226.
* Kirchenbauer et al. (2024). *On the Reliability of Watermarks for Large Language Models.* ICLR 2024. arXiv:2306.04634.

**Not applicable.** Watermark detection works only if the generating model embedded a watermark and the
detector knows the key. Arbitrary student text produced with unknown, mostly unwatermarked assistants
cannot be checked this way, so this project does not implement it.

## 4. Supervised (fine-tuned) classifiers
* Solaiman et al. (2019). *Release Strategies and the Social Impacts of Language Models.* arXiv:1908.09203. The RoBERTa GPT-2 output detector.
* Liu et al. (2019). *RoBERTa: A Robustly Optimized BERT Pretraining Approach.* arXiv:1907.11692.
* Conneau et al. (2020). *Unsupervised Cross-lingual Representation Learning at Scale* (XLM-R). ACL 2020. arXiv:1911.02116.
* He, Gao, Chen (2023). *DeBERTaV3: Improving DeBERTa using ELECTRA-Style Pre-Training with Gradient-Disentangled Embedding Sharing* (includes mDeBERTa-v3). ICLR 2023. arXiv:2111.09543.
* Guo et al. (2023). *How Close is ChatGPT to Human Experts? Comparison Corpus, Evaluation, and Detection* (HC3). arXiv:2301.07597.
* Wang et al. (2024). *M4: Multi-generator, Multi-domain, and Multi-lingual Black-Box Machine-Generated Text Detection.* EACL 2024. arXiv:2305.14902.
* Dugan et al. (2024). *RAID: A Shared Benchmark for Robust Evaluation of Machine-Generated Text Detectors.* ACL 2024. arXiv:2405.07940.
* Macko et al. (2023). *MULTITuDE: Large-Scale Multilingual Machine-Generated Text Detection Benchmark.* EMNLP 2023. arXiv:2310.13606.
* Macko, Kopál, Moro, Srba (2025). *MultiSocial: Multilingual Benchmark of Machine-Generated Text Detection of Social-Media Texts.* ACL 2025. arXiv:2406.12549. Includes Slovak; the data is restricted (Zenodo).
* Macko, Kopál (2025/2026). *CEAID: Benchmark of Multilingual Machine-Generated Text Detection Methods for Central European Languages.* arXiv:2509.26051; Findings of ACL 2026. Slovak is evaluation-only (4,343 test samples); fine-tuned detectors in Central European languages perform best and are the most robust to obfuscation.
* Wang, Yang, Huang, Yang, Majumder, Wei (2024). *Multilingual E5 Text Embeddings: A Technical Report.* arXiv:2402.05672.
* Pikuliak et al. (2022). *SlovakBERT: Slovak Masked Language Model.* Findings of EMNLP 2022. arXiv:2109.15254.

**Feasible for Slovak: partly.** Fine-tuning XLM-R-large or mDeBERTa on CPU is impractical (hours to days
per epoch on our data). We use the frozen-encoder variant (multilingual-e5-small embeddings plus logistic
regression or XGBoost). The fine-tuning command and GPU requirement are documented in the README.

## 5. Stylometry
* McCarthy, Jarvis (2010). *MTLD, vocd-D, and HD-D: A validation study of sophisticated approaches to lexical diversity assessment.* Behavior Research Methods 42(2).
* Uchendu, Le, Shu, Lee (2020). *Authorship Attribution for Neural Text Generation.* EMNLP 2020.
* Kumarage et al. (2023). *Stylometric Detection of AI-Generated Text in Twitter Timelines.* arXiv:2303.03697.

**Feasible for Slovak: yes** (language-agnostic features: TTR, MTLD, hapax ratio, n-gram repetition,
sentence-length statistics, punctuation profile).

## 6. Ensembles and feature combination
* Verma, Fleisig, Tomlin, Klein (2024). *Ghostbuster: Detecting Text Ghostwritten by Large Language Models.* NAACL 2024. arXiv:2305.15047. Combines features from several weak LMs with a linear classifier.
* Wang et al. (2024). *SemEval-2024 Task 8: Multidomain, Multimodel and Multilingual Machine-Generated Text Detection.* SemEval 2024. arXiv:2404.14183. Most top systems were ensembles.
* Spiegel, Macko (2024). *KInIT at SemEval-2024 Task 8: Fine-tuned LLMs for Multilingual Machine-Generated Text Detection.* SemEval 2024. arXiv:2402.13671. Combines fine-tuned LLMs with statistical detectors.

**Feasible for Slovak: yes.** A logistic-regression meta-classifier over the detector logits, calibrated with isotonic or Platt scaling.

## 7. Robustness, bias and reliability
* Krishna, Song, Karpinska, Wieting, Iyyer (2023). *Paraphrasing evades detectors of AI-generated text, but retrieval is an effective defense.* NeurIPS 2023. arXiv:2303.13408.
* Sadasivan, Kumar, Balasubramanian, Wang, Feizi (2023). *Can AI-Generated Text be Reliably Detected?* arXiv:2303.11156.
* Liang, Yuksekgonul, Mao, Wu, Zou (2023). *GPT detectors are biased against non-native English writers.* Patterns 4(7). arXiv:2304.02819. This motivates the separate non-native FPR benchmark.
* Weber-Wulff et al. (2023). *Testing of detection tools for AI-generated text.* International Journal for Educational Integrity 19, 26. arXiv:2306.15666.
* Macko et al. (2024). *Authorship Obfuscation in Multilingual Machine-Generated Text Detection.* Findings of EMNLP 2024. arXiv:2401.07867.
* Wu, Yang, Zhan, Yuan, Chao, Wong (2025). *A Survey on LLM-Generated Text Detection: Necessity, Methods, and Future Directions.* Computational Linguistics 51(1). arXiv:2310.14724.

## 8. Calibration and MT quality (methods used)
* Platt (1999). *Probabilistic Outputs for Support Vector Machines and Comparisons to Regularized Likelihood Methods.*
* Zadrozny, Elkan (2002). *Transforming Classifier Scores into Accurate Multiclass Probability Estimates.* KDD 2002 (isotonic calibration).
* Guo, Pleiss, Sun, Weinberger (2017). *On Calibration of Modern Neural Networks.* ICML 2017 (ECE, reliability diagrams).
* Salazar, Liang, Nguyen, Kirchhoff (2020). *Masked Language Model Scoring.* ACL 2020 (pseudo-log-likelihood for SlovakBERT).
* Tiedemann, Thottingal (2020). *OPUS-MT: Building open translation services for the World.* EAMT 2020.
* Rei, Stewart, Farinha, Lavie (2020). *COMET: A Neural Framework for MT Evaluation.* EMNLP 2020.
* Qwen Team (2024). *Qwen2.5 Technical Report.* arXiv:2412.15115.
* Gonzalez-Agirre et al. (2025). *Salamandra Technical Report.* arXiv:2502.08489.
