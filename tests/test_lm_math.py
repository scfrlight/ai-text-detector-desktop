"""LM-based scores on a tiny random GPT-2 with a whitespace tokenizer (no downloads)."""
import re

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from aitd import lm  # noqa: E402


class WsTok:
    bos_token_id = 0
    eos_token_id = 0

    def __init__(self, vocab=50):
        self.vocab = vocab

    def __call__(self, text, return_offsets_mapping=False, add_special_tokens=False, truncation=True, max_length=512):
        ms = list(re.finditer(r"\S+", text))[:max_length]
        ids = [1 + (sum(map(ord, m.group())) % (self.vocab - 1)) for m in ms]
        return {"input_ids": ids, "offset_mapping": [(m.start(), m.end()) for m in ms]}


@pytest.fixture()
def fake_models(monkeypatch):
    from transformers import GPT2Config, GPT2LMHeadModel

    torch.manual_seed(0)
    cfg = GPT2Config(vocab_size=50, n_positions=128, n_embd=32, n_layer=2, n_head=2)
    models = {"obs": GPT2LMHeadModel(cfg).eval(), "perf": GPT2LMHeadModel(cfg).eval()}
    tok = WsTok()
    monkeypatch.setattr(lm, "load_causal", lambda mid: (tok, models[mid]))
    lm._pair_stats_cached.cache_clear()
    return tok, models


TEXT = "Toto je krátky testovací text . Druhá veta je tu . A tretia veta končí text ."


def _logits(model, tok, text):
    ids = torch.tensor([[0] + tok(text)["input_ids"]])
    with torch.no_grad():
        return model(input_ids=ids).logits[0, :-1].double(), ids[0, 1:]


def test_pair_stats_shapes(fake_models):
    s = lm.pair_stats(TEXT, "obs", "perf")
    n = len(TEXT.split())
    assert s.ll_obs.shape == (n,) and s.offsets.shape == (n, 2)
    assert np.all(s.ll_obs <= 0) and np.all(s.xent > 0)


def test_binoculars_matches_reference_formula(fake_models):
    tok, models = fake_models
    s = lm.pair_stats(TEXT, "obs", "perf")
    lo, y = _logits(models["obs"], tok, TEXT)
    lp, _ = _logits(models["perf"], tok, TEXT)
    ppl = torch.nn.functional.cross_entropy(lp, y).item()                       # performer log-PPL
    xppl = (-(torch.softmax(lo, -1) * torch.log_softmax(lp, -1)).sum(-1)).mean().item()
    assert lm.binoculars_score(s) == pytest.approx(ppl / xppl, rel=1e-4)


def test_fast_detectgpt_analytic_matches_monte_carlo(fake_models):
    tok, models = fake_models
    s = lm.pair_stats(TEXT, "obs", "obs")
    lo, y = _logits(models["obs"], tok, TEXT)
    lp = torch.log_softmax(lo, -1)
    g = torch.Generator().manual_seed(1)
    samples = torch.multinomial(lp.exp(), 20000, replacement=True, generator=g)   # (n, S)
    ll_s = lp.gather(-1, samples).sum(0)                                            # (S,)
    ll_x = lp.gather(-1, y[:, None]).sum().item()
    mc = (ll_x - ll_s.mean().item()) / ll_s.std().item()
    assert lm.fast_detectgpt_score(s, reference="self") == pytest.approx(mc, abs=0.05)


def test_span_slices_cover_tokens(fake_models):
    from aitd.text_utils import sentence_spans

    s = lm.pair_stats(TEXT, "obs", "perf")
    sl = lm.token_slices_for_spans(s, sentence_spans(TEXT))
    assert sum(x.stop - x.start for x in sl) == len(s.ll_obs)


def test_lm_detectors_use_weights(fake_models, monkeypatch):
    from aitd import config, detectors

    monkeypatch.setitem(config.MODELS, "bino_observer", "obs")
    monkeypatch.setitem(config.MODELS, "bino_performer", "perf")
    monkeypatch.setitem(config.MODELS, "fdg_scorer", "obs")
    monkeypatch.setitem(config.MODELS, "fdg_reference", "perf")
    monkeypatch.setitem(config.MODELS, "ppl_lm", "obs")
    import aitd.detectors.binoculars as b
    import aitd.detectors.fast_detectgpt as f
    import aitd.detectors.perplexity as p
    from aitd.linear import LinearModel

    def fake_weights(name, lang):
        feats = p.FEATURES if name == "perplexity" else [name]
        n = len(feats)
        return {"model": LinearModel(feats, [0.0] * n, [1.0] * n, [0.1] * n, 0.0).to_dict(),
                "span": {"center": 3.0, "scale": 1.0}}

    for mod in (b, f, p):
        monkeypatch.setattr(mod, "load_weights", fake_weights)
    for name in ("binoculars", "fast_detectgpt", "perplexity"):
        r = detectors.create(name).score(TEXT, "sk")
        assert 0 <= r.prob_ai <= 1
        assert r.raw_score is not None
