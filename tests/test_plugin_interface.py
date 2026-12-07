import math

import pytest

from aitd import detectors
from aitd.detectors.base import Detector, DetectorResult, SpanScore, registry


def test_all_builtin_detectors_registered():
    reg = detectors.load_all()
    for name in ("xlmr_classifier", "stylometry", "perplexity", "binoculars", "fast_detectgpt", "embedding"):
        assert name in reg
        assert issubclass(reg[name], Detector)


def test_new_plugin_autoregisters_without_core_changes():
    class DummyDetector(Detector):
        name = "dummy_test_plugin"

        def score(self, text, lang):
            return DetectorResult(prob_ai=0.25, confidence=0.5, details={"len": len(text)},
                                  per_span_scores=[SpanScore(0, min(5, len(text)), 0.1)])

    assert "dummy_test_plugin" in registry()
    r = detectors.create("dummy_test_plugin").score("hello world", "en").to_dict()
    assert set(r) >= {"prob_ai", "confidence", "details", "per_span_scores"}
    assert r["per_span_scores"][0] == {"start": 0, "end": 5, "score": 0.1}


def test_duplicate_names_rejected():
    with pytest.raises(ValueError):
        class Dup(Detector):  # noqa: F811
            name = "stylometry"

            def score(self, text, lang):
                raise NotImplementedError


def test_stylometry_output_contract(human_sk):
    r = detectors.create("stylometry").score(human_sk, "sk")
    assert 0.0 <= r.prob_ai <= 1.0 and 0.0 <= r.confidence <= 1.0
    assert all(0 <= s.start < s.end <= len(human_sk) and 0 <= s.score <= 1 for s in r.per_span_scores)
    assert not any(math.isnan(v) for v in r.details["features"].values() if isinstance(v, float))


def test_xlmr_without_weights_is_excluded(tmp_path, human_sk):
    from aitd.detectors.xlmr_classifier import XLMRClassifierDetector, available

    assert not available(tmp_path)
    r = XLMRClassifierDetector(model_dir=str(tmp_path)).score(human_sk, "sk")
    assert r.details["calibrated"] is False and r.prob_ai == 0.5


def test_xlmr_tiny_model_roundtrip(tmp_path, human_sk):
    """A tiny randomly initialised XLM-R saved locally loads through the plugin (no downloads)."""
    pytest.importorskip("transformers")
    import json as _json

    from transformers import PreTrainedTokenizerFast, XLMRobertaConfig, XLMRobertaForSequenceClassification
    from tokenizers import Tokenizer, models, pre_tokenizers

    from aitd.detectors.xlmr_classifier import XLMRClassifierDetector, _load

    vocab = {"<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3}
    tk = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.Whitespace()
    fast = PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="<unk>", pad_token="<pad>", bos_token="<s>", eos_token="</s>")
    fast.save_pretrained(tmp_path)
    cfg = XLMRobertaConfig(vocab_size=8, hidden_size=16, num_hidden_layers=1, num_attention_heads=2, intermediate_size=32,
                           max_position_embeddings=300, num_labels=2, pad_token_id=1)
    XLMRobertaForSequenceClassification(cfg).save_pretrained(tmp_path, safe_serialization=True)
    (tmp_path / "aitd_calibration.json").write_text(_json.dumps({"calibrator": {"kind": "identity"}, "max_len": 64}))
    _load.cache_clear()
    r = XLMRClassifierDetector(model_dir=str(tmp_path)).score(human_sk, "sk")
    assert r.details["calibrated"] is True and 0 <= r.prob_ai <= 1 and r.per_span_scores


def test_compact_weights_roundtrip(tmp_path, human_sk):
    """int8-embedding + fp16 storage loads back and predicts almost identically to fp32."""
    torch = pytest.importorskip("torch")
    from transformers import XLMRobertaConfig, XLMRobertaForSequenceClassification

    from aitd.compact import COMPACT_NAME, load_compact_model, save_compact

    torch.manual_seed(0)
    cfg = XLMRobertaConfig(vocab_size=64, hidden_size=16, num_hidden_layers=1, num_attention_heads=2, intermediate_size=32,
                           max_position_embeddings=64, num_labels=2, pad_token_id=1)
    m = XLMRobertaForSequenceClassification(cfg).eval()
    m.save_pretrained(tmp_path, safe_serialization=True)
    (tmp_path / "model.safetensors").unlink()
    save_compact(m, tmp_path / COMPACT_NAME)
    m2 = load_compact_model(tmp_path)
    ids = torch.randint(3, 60, (2, 12))
    with torch.no_grad():
        a, b = m(input_ids=ids).logits, m2(input_ids=ids).logits
    assert torch.allclose(a, b, atol=5e-2)
