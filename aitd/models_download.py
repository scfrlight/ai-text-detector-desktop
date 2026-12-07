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
    download_xlmr(progress)
    if progress:
        progress("done", len(files), len(files), total, total)
    _marker().write_text(json.dumps({"models": required_models()}))


def download_xlmr(progress: Callable[[str, int, int, int, int], None] | None = None) -> bool:
    """Fetch the fine-tuned XLM-R Slovak detector if it is not installed and a source is configured.

    Source (first match): config.XLMR_HF_REPO (Hugging Face model repo id) or config.XLMR_URL (a .zip
    containing the model folder). Returns True if the weights are available afterwards.
    """
    from .detectors.xlmr_classifier import available

    dest = config.xlmr_dir()
    if available(dest):
        return True
    if config.XLMR_HF_REPO:
        from huggingface_hub import snapshot_download

        if progress:
            progress(config.XLMR_HF_REPO, 1, 1, 0, 1)
        snapshot_download(config.XLMR_HF_REPO, local_dir=str(dest))
    elif config.XLMR_URL:
        import io
        import zipfile

        import requests

        dest.mkdir(parents=True, exist_ok=True)
        with requests.get(config.XLMR_URL, stream=True, timeout=60) as r:
            r.raise_for_status()
            total = int(r.headers.get("content-length", 0))
            buf, done = io.BytesIO(), 0
            for chunk in r.iter_content(1 << 20):
                buf.write(chunk)
                done += len(chunk)
                if progress:
                    progress("xlmr-sk-detector.zip", 1, 1, done, total or done)
        zipfile.ZipFile(buf).extractall(dest)
        inner = [p for p in dest.iterdir() if p.is_dir() and (p / "config.json").exists()]
        if inner and not (dest / "config.json").exists():
            for f in inner[0].iterdir():
                f.rename(dest / f.name)
    return available(dest)


def enable_offline() -> None:
    """After the download, never touch the network again."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["AITD_OFFLINE"] = "1"
