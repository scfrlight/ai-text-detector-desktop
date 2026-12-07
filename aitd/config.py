"""Central configuration: model identifiers, paths and decision thresholds."""
from __future__ import annotations

import os
import sys
from pathlib import Path

APP_NAME = "ai-text-detector-desktop"

# Repository / package locations -------------------------------------------------
PACKAGE_DIR = Path(__file__).resolve().parent
WEIGHTS_DIR = PACKAGE_DIR / "weights"


def user_data_dir() -> Path:
    """Per-user writable directory (models cache, history DB)."""
    override = os.environ.get("AITD_HOME")
    if override:
        p = Path(override)
    elif sys.platform.startswith("win"):
        p = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local")) / APP_NAME
    elif sys.platform == "darwin":
        p = Path.home() / "Library" / "Application Support" / APP_NAME
    else:
        p = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share")) / APP_NAME
    p.mkdir(parents=True, exist_ok=True)
    return p


def model_cache_dir() -> Path:
    p = Path(os.environ.get("AITD_MODEL_CACHE", user_data_dir() / "models"))
    p.mkdir(parents=True, exist_ok=True)
    return p


# Models (all Apache-2.0 / MIT, no Hugging Face login required) -----------------
# Chosen by the Slovak comparison in research/compare_lms.py (see README, Table 10).
MODELS = {
    # causal LM for perplexity / burstiness (statistical detector)
    "ppl_lm": "Qwen/Qwen2.5-1.5B",
    # Binoculars observer / performer (shared tokenizer)
    "bino_observer": "Qwen/Qwen2.5-1.5B",
    "bino_performer": "Qwen/Qwen2.5-1.5B-Instruct",
    # Fast-DetectGPT sampling/scoring model (analytic variant)
    "fdg_scorer": "Qwen/Qwen2.5-1.5B",
    "fdg_reference": "Qwen/Qwen2.5-1.5B-Instruct",
    # sentence embeddings for the embedding classifier
    "embedder": "intfloat/multilingual-e5-small",
}

# Maximum tokens fed to the LMs per text (CPU budget).
MAX_TOKENS = int(os.environ.get("AITD_MAX_TOKENS", "512"))

# Decision policy ----------------------------------------------------------------
UNCERTAIN_LOW = 0.35
UNCERTAIN_HIGH = 0.65
MIN_WORDS = 150

# Detection language and UI language are independent.
# Detection: Slovak only. Every text is scored with the Slovak detector stack; language identification
# runs internally and is only shown as an informational field.
DETECTION_LANG = "sk"
# User interface: Russian and English; Russian is the default (one-line change here).
UI_LANGS = ("ru", "en")
DEFAULT_UI_LANG = "ru"

# Fine-tuned XLM-R Slovak classifier (core detector). Weights (~1.1 GB) are not in git. They are
# looked up, in order: $AITD_XLMR_DIR, <model cache>/xlmr-sk-detector, then downloaded on first run
# from XLMR_HF_REPO (a Hugging Face repo id) or XLMR_URL (a .zip with the model folder) if set.
XLMR_DIR_NAME = "xlmr-sk-detector"
XLMR_HF_REPO = os.environ.get("AITD_XLMR_HF_REPO", "")
XLMR_URL = os.environ.get("AITD_XLMR_URL", "")


def xlmr_dir() -> Path:
    env = os.environ.get("AITD_XLMR_DIR")
    return Path(env) if env else model_cache_dir() / XLMR_DIR_NAME
