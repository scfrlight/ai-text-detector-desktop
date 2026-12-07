import sqlite3

import pytest

from aitd import config
from aitd.analyzer import Analyzer, _merge_spans
from aitd.history import History
from aitd.i18n import STRINGS, tr
from aitd.langdetect import detect, heuristic
from aitd.report import save_html, save_pdf, to_html
from aitd.text_utils import sentence_spans, word_count


def test_language_detection(human_sk, human_en):
    assert detect(human_sk) == "sk"
    assert detect(human_en) == "en"
    assert detect("Это простой русский текст о погоде и о том, как прошёл день.") == "ru"
    assert heuristic(human_sk) == "sk"
    assert heuristic("Toto je text, který je napsán česky a není to slovenština, jsou zde také další věty.") == "cs"


def test_too_short_flag_and_uncertain_zone():
    a = Analyzer(enabled=("stylometry",))
    r = a.analyze("Krátky text. Má len pár slov.")
    assert r.too_short and r.n_words < config.MIN_WORDS
    assert r.verdict in ("ai", "human", "uncertain")


def test_long_text_not_flagged(human_sk):
    r = Analyzer(enabled=("stylometry",)).analyze(human_sk)
    assert word_count(human_sk) >= 150 and not r.too_short
    assert 0 <= r.prob_ai <= 1


def test_detector_failure_is_isolated(monkeypatch, human_sk):
    a = Analyzer(enabled=("stylometry",))

    def boom(*_a, **_k):
        raise RuntimeError("model missing")

    monkeypatch.setattr(a.detectors["stylometry"], "score", boom)
    r = a.analyze(human_sk)
    assert "stylometry" in r.errors and 0 <= r.prob_ai <= 1


def test_merge_spans():
    res = {"a": {"per_span_scores": [{"start": 0, "end": 10, "score": 0.2}, {"start": 10, "end": 20, "score": 0.8}]},
           "b": {"per_span_scores": [{"start": 0, "end": 20, "score": 0.5}]}}
    m = _merge_spans(res)
    assert m == [{"start": 0, "end": 10, "score": 0.35}, {"start": 10, "end": 20, "score": 0.65}]


def test_sentence_spans_roundtrip(human_sk):
    for sp in sentence_spans(human_sk):
        assert human_sk[sp.start:sp.end] == sp.text


def test_i18n_complete_and_disclaimer():
    assert config.UI_LANGS == ("ru", "en") and config.DEFAULT_UI_LANG == "ru"
    for k, row in STRINGS.items():
        assert set(row) == {"ru", "en"}, k
    assert tr("disclaimer", "en") == "This is a probability, not proof."
    assert tr("disclaimer", "ru") == "Это вероятность, а не доказательство."
    assert tr("app_title") == STRINGS["app_title"]["ru"]  # Russian is the default UI language


def test_no_unsupported_language_notices():
    import aitd.ui.main_window as mw
    from pathlib import Path

    assert not any("unsupported" in k or "not supported" in v.get("en", "").lower() for k, v in STRINGS.items())
    for f in (Path(mw.__file__), Path(mw.__file__).parents[1] / "report.py"):
        assert "unsupported" not in f.read_text(encoding="utf-8")


def test_detection_is_always_slovak(human_en):
    r = Analyzer(enabled=("stylometry",)).analyze(human_en)
    assert r.lang == "en" and r.detection_lang == "sk"


def _result(text):
    return Analyzer(enabled=("stylometry",)).analyze(text).to_dict()


def test_reports(tmp_path, human_sk):
    r = _result(human_sk)
    for lang in ("ru", "en"):
        html = to_html(r, lang)
        assert tr("disclaimer", lang) in html
    p = save_html(r, tmp_path / "r.html", "ru")
    assert p.read_text(encoding="utf-8").startswith("<!DOCTYPE html>")
    pdf = save_pdf(r, tmp_path / "r.pdf", "ru")
    assert pdf.read_bytes()[:4] == b"%PDF"


def test_history(tmp_path, human_sk):
    h = History(tmp_path / "h.sqlite3")
    r = _result(human_sk)
    i = h.add(r)
    assert h.list()[0]["id"] == i
    assert h.get(i)["text"] == r["text"]
    h.delete(i)
    assert h.list() == []
    h.close()
    assert sqlite3.connect(str(tmp_path / "h.sqlite3")).execute("select count(*) from checks").fetchone()[0] == 0


def test_ui_smoke(human_sk):
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from aitd.ui.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    w = MainWindow(light_mode=True)
    w.input.setPlainText(human_sk)
    r = w.analyzer.analyze(human_sk).to_dict()
    w.show_result(r, store=True)
    assert w.lbl_pct.text().endswith("%")
    for i, code in enumerate(config.UI_LANGS):
        w.lang_combo.setCurrentIndex(i)
        assert w.lbl_disc.text() == tr("disclaimer", code)
    w.close()
    del app
