"""Sentence embeddings with intfloat/multilingual-e5-small (mean pooling, L2-normalised)."""
from __future__ import annotations

import functools
import os

import numpy as np

from . import config


@functools.lru_cache(maxsize=2)
def _load(model_id: str):
    from transformers import AutoModel, AutoTokenizer

    kw = dict(cache_dir=str(config.model_cache_dir()) if not os.environ.get("HF_HOME") else None,
              local_files_only=os.environ.get("HF_HUB_OFFLINE") == "1" or os.environ.get("AITD_OFFLINE") == "1")
    return AutoTokenizer.from_pretrained(model_id, **kw), AutoModel.from_pretrained(model_id, **kw).eval()


def embed(texts: list[str], model_id: str | None = None, batch_size: int = 16) -> np.ndarray:
    import torch

    tok, model = _load(model_id or config.MODELS["embedder"])
    out = []
    for i in range(0, len(texts), batch_size):
        b = ["query: " + t for t in texts[i:i + batch_size]]
        enc = tok(b, padding=True, truncation=True, max_length=512, return_tensors="pt")
        with torch.no_grad():
            h = model(**enc).last_hidden_state
        m = enc["attention_mask"].unsqueeze(-1).float()
        e = (h * m).sum(1) / m.sum(1)
        out.append(torch.nn.functional.normalize(e, dim=-1).numpy())
    return np.concatenate(out, 0) if out else np.zeros((0, 384))
