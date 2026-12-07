"""UI string tables: Russian (default) and English.

The UI language is independent of the detection language (always Slovak). Plain-Python string
tables keep the build simple (no lrelease step). To add a UI language, add a column to ``STRINGS``
and its code to ``config.UI_LANGS``; missing keys fall back to English.
"""
from __future__ import annotations

from . import config

DEFAULT_LANG = config.DEFAULT_UI_LANG
_current = DEFAULT_LANG

STRINGS: dict[str, dict[str, str]] = {
    "app_title": {"ru": "Детектор текстов, написанных ИИ", "en": "AI Text Detector"},
    "disclaimer": {"ru": "Это вероятность, а не доказательство.",
                   "en": "This is a probability, not proof."},
    "paste_hint": {"ru": "Вставьте текст или перетащите сюда файл .txt, .docx или .pdf…",
                   "en": "Paste text or drop a .txt, .docx or .pdf file here…"},
    "analyze": {"ru": "Анализировать", "en": "Analyze"},
    "open_file": {"ru": "Открыть файл…", "en": "Open file…"},
    "clear": {"ru": "Очистить", "en": "Clear"},
    "export_html": {"ru": "Экспорт HTML", "en": "Export HTML"},
    "export_pdf": {"ru": "Экспорт PDF", "en": "Export PDF"},
    "history": {"ru": "История", "en": "History"},
    "delete": {"ru": "Удалить", "en": "Delete"},
    "language": {"ru": "Язык интерфейса", "en": "Interface language"},
    "result": {"ru": "Результат", "en": "Result"},
    "prob_ai": {"ru": "Вероятность текста ИИ", "en": "Probability of AI text"},
    "verdict_ai": {"ru": "Вероятно, ИИ", "en": "Likely AI"},
    "verdict_human": {"ru": "Вероятно, человек", "en": "Likely human"},
    "verdict_uncertain": {"ru": "Неопределённо (35–65 %)", "en": "Uncertain (35–65%)"},
    "too_short": {"ru": "Текст слишком короткий (< 150 слов) для надёжной оценки.",
                  "en": "Text is too short (< 150 words) for a reliable estimate."},
    "detection_lang": {"ru": "Язык анализа: словацкий", "en": "Analysis language: Slovak"},
    "detected_lang": {"ru": "Определённый язык", "en": "Detected language"},
    "words": {"ru": "слов", "en": "words"},
    "breakdown": {"ru": "Разбивка по методам", "en": "Per-method breakdown"},
    "method": {"ru": "Метод", "en": "Method"},
    "highlight_legend": {"ru": "Подсветка: чем краснее предложение, тем больше оно похоже на текст ИИ.",
                         "en": "Highlighting: the redder a sentence, the more AI-like it scores."},
    "det_stylometry": {"ru": "Стилометрия (TTR, MTLD, повторы, длина предложений)",
                       "en": "Stylometry (TTR, MTLD, repetition, sentence lengths)"},
    "det_perplexity": {"ru": "Перплексия и burstiness", "en": "Perplexity & burstiness"},
    "det_binoculars": {"ru": "Binoculars", "en": "Binoculars"},
    "det_fast_detectgpt": {"ru": "Fast-DetectGPT", "en": "Fast-DetectGPT"},
    "det_xlmr_classifier": {"ru": "XLM-R (дообучен на словацком)", "en": "XLM-R (fine-tuned on Slovak)"},
    "det_embedding": {"ru": "Классификатор эмбеддингов (e5)",
                      "en": "Embedding classifier (e5)"},
    "ensemble": {"ru": "Итоговая оценка (калиброванная)",
                 "en": "Ensemble (calibrated)"},
    "analyzing": {"ru": "Анализ: {step}…", "en": "Analyzing: {step}…"},
    "done_in": {"ru": "Готово за {s:.1f} с", "en": "Done in {s:.1f} s"},
    "first_run_title": {"ru": "Первый запуск: загрузка моделей",
                        "en": "First run: downloading models"},
    "first_run_text": {"ru": "Модели (~{gb:.1f} ГБ) загружаются один раз, затем приложение работает полностью офлайн.",
                       "en": "Models (~{gb:.1f} GB) are downloaded once; afterwards the app works fully offline."},
    "download": {"ru": "Скачать", "en": "Download"},
    "cancel": {"ru": "Отмена", "en": "Cancel"},
    "skip_light": {"ru": "Только лёгкий режим (без моделей)",
                   "en": "Light mode only (no models)"},
    "downloading": {"ru": "Загрузка {name} ({i}/{n})…",
                    "en": "Downloading {name} ({i}/{n})…"},
    "error": {"ru": "Ошибка", "en": "Error"},
    "file_error": {"ru": "Не удалось прочитать файл: {err}",
                   "en": "Could not read the file: {err}"},
    "empty_text": {"ru": "Введите текст для анализа.", "en": "Enter text to analyze."},
    "report_title": {"ru": "Отчёт об анализе текста", "en": "Text analysis report"},
    "date": {"ru": "Дата", "en": "Date"},
    "analyzed_text": {"ru": "Проанализированный текст", "en": "Analyzed text"},
    "not_available": {"ru": "недоступно", "en": "not available"},
    "saved_to": {"ru": "Сохранено: {path}", "en": "Saved: {path}"},
}


def set_language(lang: str) -> None:
    global _current
    if lang not in config.UI_LANGS:
        raise ValueError(lang)
    _current = lang


def current_language() -> str:
    return _current


def tr(key: str, lang: str | None = None, **kw) -> str:
    row = STRINGS.get(key)
    if row is None:
        return key
    s = row.get(lang or _current) or row.get("en") or key
    return s.format(**kw) if kw else s
