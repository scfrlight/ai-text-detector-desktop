"""First-run model download (Hugging Face Hub, no login needed), then fully offline use."""
from __future__ import annotations

import fnmatch
import json
import os
from pathlib import Path
from typing import Callable

from . import config

PATTERNS = ["*.json", "*.safetensors", "*.model", "*.txt", "tokenizer*", "merges.txt", "vocab*"]
EXCLUDE = ["*onnx*", "*openvino*", "*.msgpack", "*.h5", "*tflite*", "pytorch_model*.bin", "*.gguf"]


def required_models() -> list[str]:
    seen, out = set(), []
    for v in config.MODELS.values():
        if v not in seen:
            seen.add(v)
            out.append(v)
    return out


def _marker() -> Path:
    return config.model_cache_dir() / "aitd_models_ok.json"


def models_ready() -> bool:
    m = _marker()
    if not m.exists():
        return False
    try:
        return set(json.loads(m.read_text())["models"]) >= set(required_models())
    except Exception:
        return False


def _files(repo: str) -> list[tuple[str, int]]:
    from huggingface_hub import HfApi

    info = HfApi().model_info(repo, files_metadata=True)
    out = []
    for s in info.siblings:
        name = s.rfilename
        if any(fnmatch.fnmatch(name, p) for p in EXCLUDE) or "/" in name:
            continue
        if any(fnmatch.fnmatch(name, p) for p in PATTERNS):
            out.append((name, s.size or 0))
    return out


def plan() -> list[tuple[str, str, int]]:
    return [(repo, f, size) for repo in required_models() for f, size in _files(repo)]


def download_all(progress: Callable[[str, int, int, int, int], None] | None = None,
                 cancelled: Callable[[], bool] | None = None) -> None:
    """progress(name, file_i, n_files, bytes_done, bytes_total)."""
    from huggingface_hub import hf_hub_download

    files = plan()
    total = sum(s for *_, s in files)
    done = 0
    cache = str(config.model_cache_dir())
    for i, (repo, fn, size) in enumerate(files, 1):
        if cancelled and cancelled():
            raise InterruptedError
        if progress:
            progress(f"{repo}/{fn}", i, len(files), done, total)
        hf_hub_download(repo, fn, cache_dir=cache)
        done += size
    if progress:
        progress("done", len(files), len(files), total, total)
    _marker().write_text(json.dumps({"models": required_models()}))


def enable_offline() -> None:
    """After the download, never touch the network again."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["AITD_OFFLINE"] = "1"
