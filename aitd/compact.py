"""Compact weight format for the fine-tuned XLM-R (distribution size ~350 MB instead of 1.1 GB).

* the 250k x 768 word-embedding matrix is stored as per-row symmetric int8 + fp16 row scales
* every other floating-point tensor is stored as fp16
Everything is dequantised to fp32 on load. Measured on the Slovak test split (docs/results/xlmr_quantization_emb8.json)
the AUROC changes by less than 0.0004 (95% CI of the paired difference includes about 0).
"""
from __future__ import annotations

from pathlib import Path

COMPACT_NAME = "model.compact.safetensors"
EMB_KEY = "roberta.embeddings.word_embeddings.weight"


def save_compact(model, path: str | Path) -> int:
    import torch
    from safetensors.torch import save_file

    tensors = {}
    for k, v in model.state_dict().items():
        v = v.detach().cpu()
        if k == EMB_KEY:
            scale = v.abs().amax(1, keepdim=True).clamp_min(1e-8) / 127
            tensors[k + ".int8"] = torch.round(v / scale).clamp(-127, 127).to(torch.int8).contiguous()
            tensors[k + ".scale"] = scale.half().contiguous()
        elif v.is_floating_point():
            tensors[k] = v.half().contiguous()
        else:
            tensors[k] = v.contiguous()
    save_file(tensors, str(path), metadata={"format": "pt", "aitd": "compact-int8emb-fp16"})
    return Path(path).stat().st_size


def load_compact_state(path: str | Path) -> dict:
    import torch
    from safetensors.torch import load_file

    raw = load_file(str(path))
    sd = {}
    for k, v in raw.items():
        if k.endswith(".int8"):
            base = k[: -len(".int8")]
            sd[base] = v.float() * raw[base + ".scale"].float()
        elif k.endswith(".scale"):
            continue
        else:
            sd[k] = v.float() if v.is_floating_point() else v
    return sd


def load_compact_model(model_dir: str | Path):
    import torch
    from transformers import AutoConfig, AutoModelForSequenceClassification

    model_dir = Path(model_dir)
    cfg = AutoConfig.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_config(cfg)
    missing, unexpected = model.load_state_dict(load_compact_state(model_dir / COMPACT_NAME), strict=False)
    # position_ids buffers may be absent in the file; anything else missing is an error
    bad = [k for k in missing if "position_ids" not in k]
    if bad:
        raise RuntimeError(f"compact weights incomplete: {bad[:5]}")
    return model.eval()
