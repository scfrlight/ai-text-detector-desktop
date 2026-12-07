"""Shared causal-LM scoring used by the perplexity, Binoculars and Fast-DetectGPT detectors.

A single forward pass of the *observer* (base) and *performer* (instruct) models yields all
token-level statistics needed by the three detectors; results are cached per text so that the
detectors share the computation.
"""
from __future__ import annotations

import functools
import hashlib
import os
import threading
from dataclasses import dataclass

import numpy as np

from . import config

_LOCK = threading.Lock()


def _offline() -> bool:
    return os.environ.get("HF_HUB_OFFLINE") == "1" or os.environ.get("AITD_OFFLINE") == "1"


@functools.lru_cache(maxsize=4)
def load_causal(model_id: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(int(os.environ.get("AITD_THREADS", str(max(1, (os.cpu_count() or 2) - 1)))))
    kw = dict(cache_dir=str(config.model_cache_dir()) if not os.environ.get("HF_HOME") else None,
              local_files_only=_offline())
    tok = AutoTokenizer.from_pretrained(model_id, **kw)
    dtype = torch.bfloat16 if os.environ.get("AITD_DTYPE", "bf16") == "bf16" else torch.float32
    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(model_id, **kw)
    if getattr(cfg, "model_type", "") == "gptj" and cfg.rotary_dim > cfg.n_embd // cfg.n_head:
        # Milos/slovak-gpt-j-162M ships rotary_dim=64 with head_dim=48, which transformers rejects at the first forward pass.
        # Rotating the whole head (48) gives the lowest Slovak perplexity of the values tried (48: 52, 32: 68, 16: 195).
        cfg.rotary_dim = cfg.n_embd // cfg.n_head
    model = AutoModelForCausalLM.from_pretrained(model_id, config=cfg, torch_dtype=dtype, **kw).eval()
    return tok, model


@dataclass
class PairStats:
    """Token-level statistics for tokens 1..n (the first token is the prefix)."""

    offsets: np.ndarray        # (n, 2) character offsets of each scored token
    ll_obs: np.ndarray         # log p_observer(x_t)
    ll_perf: np.ndarray        # log p_performer(x_t)
    xent: np.ndarray           # sum_v p_obs(v) * -log p_perf(v)   (Binoculars cross-perplexity)
    ent_obs: np.ndarray        # entropy of observer distribution
    fdg_mu_ref: np.ndarray     # E_{v~p_perf}[log p_obs(v)]         (Fast-DetectGPT, ref=performer)
    fdg_var_ref: np.ndarray    # Var_{v~p_perf}[log p_obs(v)]
    fdg_mu_self: np.ndarray    # E_{v~p_obs}[log p_obs(v)]          (Fast-DetectGPT, white-box)
    fdg_var_self: np.ndarray
    rank_obs: np.ndarray       # rank of x_t under observer (0 = top-1)


def _forward_logits(model, ids):
    import torch

    with torch.no_grad():
        return model(input_ids=ids).logits[0, :-1].float()


def pair_stats(text: str, observer: str, performer: str | None, max_tokens: int | None = None) -> PairStats:
    return _pair_stats_cached(hashlib.sha1(text.encode()).hexdigest(), text, observer, performer or observer,
                              max_tokens or config.MAX_TOKENS)


@functools.lru_cache(maxsize=64)
def _pair_stats_cached(_h: str, text: str, observer: str, performer: str, max_tokens: int) -> PairStats:
    import torch

    with _LOCK:
        tok, m_obs = load_causal(observer)
        enc = tok(text, return_offsets_mapping=True, add_special_tokens=False, truncation=True, max_length=max_tokens)
        prefix = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
        ids = torch.tensor([[prefix] + enc["input_ids"]])
        labels = ids[0, 1:]
        lo = _forward_logits(m_obs, ids)
        if performer != observer:
            _, m_perf = load_causal(performer)
            lp = _forward_logits(m_perf, ids)
        else:
            lp = lo
        v = min(lo.shape[-1], lp.shape[-1])
        lo, lp = lo[:, :v], lp[:, :v]
        lso, lsp = torch.log_softmax(lo, -1), torch.log_softmax(lp, -1)
        po, pp = lso.exp(), lsp.exp()
        ll_obs = lso.gather(-1, labels[:, None])[:, 0]
        ll_perf = lsp.gather(-1, labels[:, None])[:, 0]
        xent = -(po * lsp).sum(-1)
        ent = -(po * lso).sum(-1)
        mu_ref = (pp * lso).sum(-1)
        var_ref = (pp * lso.square()).sum(-1) - mu_ref.square()
        mu_self = (po * lso).sum(-1)
        var_self = (po * lso.square()).sum(-1) - mu_self.square()
        rank = (lo > lo.gather(-1, labels[:, None])).sum(-1)
        f = lambda t: t.detach().cpu().numpy().astype(np.float64)  # noqa: E731
        return PairStats(offsets=np.array(enc["offset_mapping"], dtype=np.int64), ll_obs=f(ll_obs), ll_perf=f(ll_perf),
                         xent=f(xent), ent_obs=f(ent), fdg_mu_ref=f(mu_ref), fdg_var_ref=f(var_ref),
                         fdg_mu_self=f(mu_self), fdg_var_self=f(var_self), rank_obs=f(rank))


# --- scores derived from PairStats --------------------------------------------------------

def binoculars_score(s: PairStats, sl: slice = slice(None)) -> float:
    """Binoculars (Hans et al., 2024): log-PPL_performer / cross-PPL(observer, performer). Lower = more AI-like."""
    ppl = -s.ll_perf[sl].mean()
    xppl = s.xent[sl].mean()
    return float(ppl / xppl) if xppl > 0 else float("nan")


def fast_detectgpt_score(s: PairStats, sl: slice = slice(None), reference: str = "perf") -> float:
    """Analytic Fast-DetectGPT sampling discrepancy (Bao et al., 2024). Higher = more AI-like."""
    mu = s.fdg_mu_ref if reference == "perf" else s.fdg_mu_self
    var = s.fdg_var_ref if reference == "perf" else s.fdg_var_self
    num = (s.ll_obs[sl] - mu[sl]).sum()
    den = np.sqrt(np.clip(var[sl], 1e-12, None).sum())
    return float(num / den)


def token_slices_for_spans(s: PairStats, spans) -> list[slice]:
    """Map character spans to slices of token positions (tokens whose start lies in the span)."""
    starts = s.offsets[:, 0]
    out = []
    for sp in spans:
        i = int(np.searchsorted(starts, sp.start, side="left"))
        j = int(np.searchsorted(starts, sp.end, side="left"))
        out.append(slice(i, max(i, j)))
    return out
