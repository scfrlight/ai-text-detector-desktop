"""PySide6 desktop UI."""
from __future__ import annotations

import datetime as dt
import traceback
from pathlib import Path

from PySide6.QtCore import QObject, QSettings, Qt, QThread, Signal
from PySide6.QtGui import QAction, QFont
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QComboBox, QFileDialog, QHBoxLayout, QHeaderView,
                               QLabel, QMainWindow, QMessageBox, QProgressBar, QProgressDialog, QPushButton,
                               QSplitter, QTableWidget, QTableWidgetItem, QTabWidget, QTextBrowser, QTextEdit,
                               QToolBar, QVBoxLayout, QWidget)

from .. import config, i18n, models_download
from ..history import History
from ..i18n import tr
from ..parsers import SUPPORTED_EXT, read_file
from ..report import highlighted_html, save_html, save_pdf

LANG_NAMES = {"ru": "Русский", "en": "English"}


class DropTextEdit(QTextEdit):
    fileDropped = Signal(str)

    def __init__(self):
        super().__init__()
        self.setAcceptDrops(True)
        self.setAcceptRichText(False)

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()
        else:
            super().dragEnterEvent(e)

    def dragMoveEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()
        else:
            super().dragMoveEvent(e)

    def dropEvent(self, e):
        urls = e.mimeData().urls()
        if urls:
            p = urls[0].toLocalFile()
            if Path(p).suffix.lower() in SUPPORTED_EXT:
                self.fileDropped.emit(p)
                return
        super().dropEvent(e)


class AnalyzeWorker(QObject):
    progress = Signal(str, int, int)
    finished = Signal(dict)
    failed = Signal(str)

    def __init__(self, analyzer, text):
        super().__init__()
        self.analyzer, self.text = analyzer, text

    def run(self):
        try:
            r = self.analyzer.analyze(self.text, progress=lambda s, i, n: self.progress.emit(s, i, n))
            self.finished.emit(r.to_dict())
        except Exception:
            self.failed.emit(traceback.format_exc())


class DownloadWorker(QObject):
    progress = Signal(str, int, int, int, int)
    finished = Signal()
    failed = Signal(str)

    def __init__(self):
        super().__init__()
        self._cancel = False

    def cancel(self):
        self._cancel = True

    def run(self):
        try:
            models_download.download_all(lambda *a: self.progress.emit(*a), lambda: self._cancel)
            self.finished.emit()
        except Exception as e:
            self.failed.emit(str(e))


class MainWindow(QMainWindow):
    def __init__(self, light_mode: bool = False):
        super().__init__()
        self.settings = QSettings("aitd", config.APP_NAME)
        i18n.set_language(self.settings.value("ui_lang", i18n.DEFAULT_LANG))
        self.history = History()
        self.light_mode = light_mode
        self._analyzer = None
        self.result: dict | None = None
        self._build()
        self.retranslate()
        self.refresh_history()

    # ---------------------------------------------------------------- layout
    def _build(self):
        self.resize(1200, 780)
        tb = QToolBar()
        tb.setMovable(False)
        self.addToolBar(tb)
        self.act_open = QAction(self)
        self.act_open.triggered.connect(self.open_file)
        self.act_clear = QAction(self)
        self.act_clear.triggered.connect(self.clear)
        self.act_html = QAction(self)
        self.act_html.triggered.connect(lambda: self.export("html"))
        self.act_pdf = QAction(self)
        self.act_pdf.triggered.connect(lambda: self.export("pdf"))
        for a in (self.act_open, self.act_clear, self.act_html, self.act_pdf):
            tb.addAction(a)
        tb.addSeparator()
        self.lang_label = QLabel()
        tb.addWidget(self.lang_label)
        self.lang_combo = QComboBox()
        for code in config.UI_LANGS:
            self.lang_combo.addItem(LANG_NAMES[code], code)
        self.lang_combo.setCurrentIndex(list(config.UI_LANGS).index(i18n.current_language()))
        self.lang_combo.currentIndexChanged.connect(self.change_language)
        tb.addWidget(self.lang_combo)

        self.tabs = QTabWidget()
        self.setCentralWidget(self.tabs)
        # --- analysis tab
        main = QWidget()
        split = QSplitter(Qt.Horizontal)
        left = QWidget()
        lv = QVBoxLayout(left)
        self.input = DropTextEdit()
        self.input.fileDropped.connect(self.load_file)
        self.input.setFont(QFont("Segoe UI", 11))
        self.highlight = QTextBrowser()
        self.highlight.setVisible(False)
        lv.addWidget(self.input)
        lv.addWidget(self.highlight)
        row = QHBoxLayout()
        self.btn_analyze = QPushButton()
        self.btn_analyze.setMinimumHeight(36)
        self.btn_analyze.clicked.connect(self.analyze)
        self.progress = QProgressBar()
        self.progress.setVisible(False)
        self.status = QLabel()
        row.addWidget(self.btn_analyze)
        row.addWidget(self.progress, 1)
        row.addWidget(self.status)
        lv.addLayout(row)
        right = QWidget()
        rv = QVBoxLayout(right)
        self.lbl_result = QLabel()
        self.lbl_result.setStyleSheet("font-size: 15px; font-weight: 600")
        self.lbl_pct = QLabel("—")
        self.lbl_pct.setStyleSheet("font-size: 44px; font-weight: 700")
        self.lbl_verdict = QLabel()
        self.lbl_verdict.setStyleSheet("font-size: 18px")
        self.lbl_warn = QLabel()
        self.lbl_warn.setWordWrap(True)
        self.lbl_warn.setStyleSheet("color: #a15c00")
        self.lbl_meta = QLabel()
        self.lbl_disc = QLabel()
        self.lbl_disc.setWordWrap(True)
        self.lbl_disc.setStyleSheet("color: #555; font-style: italic")
        self.table = QTableWidget(0, 2)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.lbl_legend = QLabel()
        self.lbl_legend.setWordWrap(True)
        for w in (self.lbl_result, self.lbl_pct, self.lbl_verdict, self.lbl_warn, self.lbl_meta, self.lbl_disc,
                  self.table, self.lbl_legend):
            rv.addWidget(w)
        split.addWidget(left)
        split.addWidget(right)
        split.setSizes([760, 440])
        QVBoxLayout(main).addWidget(split)
        self.tabs.addTab(main, "")
        # --- history tab
        hist = QWidget()
        hv = QVBoxLayout(hist)
        self.hist_table = QTableWidget(0, 6)
        self.hist_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.hist_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.hist_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        self.hist_table.cellDoubleClicked.connect(self.load_history_row)
        self.btn_del = QPushButton()
        self.btn_del.clicked.connect(self.delete_history_row)
        hv.addWidget(self.hist_table)
        hv.addWidget(self.btn_del, 0, Qt.AlignLeft)
        self.tabs.addTab(hist, "")

    def retranslate(self):
        self.setWindowTitle(tr("app_title"))
        self.act_open.setText(tr("open_file"))
        self.act_clear.setText(tr("clear"))
        self.act_html.setText(tr("export_html"))
        self.act_pdf.setText(tr("export_pdf"))
        self.lang_label.setText(tr("language") + ": ")
        self.input.setPlaceholderText(tr("paste_hint"))
        self.btn_analyze.setText(tr("analyze"))
        self.lbl_result.setText(tr("prob_ai"))
        self.lbl_disc.setText(tr("disclaimer"))
        self.lbl_legend.setText(tr("highlight_legend"))
        self.table.setHorizontalHeaderLabels([tr("method"), "P(AI)"])
        self.tabs.setTabText(0, tr("result"))
        self.tabs.setTabText(1, tr("history"))
        self.btn_del.setText(tr("delete"))
        self.hist_table.setHorizontalHeaderLabels(["#", tr("date"), tr("analyzed_text"), tr("detected_lang"),
                                                   tr("words"), "P(AI)"])
        if self.result:
            self.show_result(self.result, store=False)

    def change_language(self, idx):
        code = self.lang_combo.itemData(idx)
        i18n.set_language(code)
        self.settings.setValue("ui_lang", code)
        self.retranslate()

    # ---------------------------------------------------------------- actions
    @property
    def analyzer(self):
        if self._analyzer is None:
            from ..analyzer import DEFAULT_DETECTORS, Analyzer

            enabled = ("stylometry",) if self.light_mode else DEFAULT_DETECTORS
            self._analyzer = Analyzer(enabled=enabled)
        return self._analyzer

    def open_file(self):
        p, _ = QFileDialog.getOpenFileName(self, tr("open_file"), "", "Documents (*.txt *.md *.docx *.pdf)")
        if p:
            self.load_file(p)

    def load_file(self, p: str):
        try:
            self.input.setPlainText(read_file(p))
            self.input.setVisible(True)
            self.highlight.setVisible(False)
        except Exception as e:
            QMessageBox.warning(self, tr("error"), tr("file_error", err=str(e)))

    def clear(self):
        self.input.clear()
        self.input.setVisible(True)
        self.highlight.setVisible(False)
        self.result = None
        self.lbl_pct.setText("—")
        self.lbl_verdict.clear()
        self.lbl_warn.clear()
        self.lbl_meta.clear()
        self.table.setRowCount(0)

    def analyze(self):
        text = self.input.toPlainText().strip()
        if not text:
            QMessageBox.information(self, tr("app_title"), tr("empty_text"))
            return
        self.btn_analyze.setEnabled(False)
        self.progress.setVisible(True)
        self.progress.setRange(0, 0)
        self._thread = QThread()
        self._worker = AnalyzeWorker(self.analyzer, text)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.progress.connect(self._on_progress)
        self._worker.finished.connect(self._on_done)
        self._worker.failed.connect(self._on_fail)
        self._worker.finished.connect(self._thread.quit)
        self._worker.failed.connect(self._thread.quit)
        self._thread.start()

    def _on_progress(self, step, i, n):
        self.progress.setRange(0, n)
        self.progress.setValue(i)
        self.status.setText(tr("analyzing", step=tr("det_" + step) if step != "ensemble" else tr("ensemble")))

    def _on_fail(self, err):
        self.btn_analyze.setEnabled(True)
        self.progress.setVisible(False)
        QMessageBox.critical(self, tr("error"), err[-2000:])

    def _on_done(self, result):
        self.btn_analyze.setEnabled(True)
        self.progress.setVisible(False)
        self.status.setText(tr("done_in", s=result["elapsed_s"]))
        self.show_result(result, store=True)

    def show_result(self, r: dict, store: bool):
        self.result = r
        self.lbl_pct.setText(f"{100 * r['prob_ai']:.0f} %")
        color = {"ai": "#c0392b", "human": "#1e8449", "uncertain": "#b9770e"}[r["verdict"]]
        self.lbl_verdict.setText(f"<span style='color:{color}'>{tr('verdict_' + r['verdict'])}</span>")
        warns = []
        if r["too_short"]:
            warns.append("⚠ " + tr("too_short"))
        self.lbl_warn.setText("\n".join(warns))
        self.lbl_meta.setText(f"{tr('detection_lang')} · {r['n_words']} {tr('words')}")
        dets = r.get("detectors", {})
        self.table.setRowCount(len(dets) + 2)
        for i, (name, d) in enumerate(dets.items()):
            ok = d.get("details", {}).get("calibrated", True)
            self.table.setItem(i, 0, QTableWidgetItem(tr("det_" + name)))
            self.table.setItem(i, 1, QTableWidgetItem(f"{100 * d['prob_ai']:.0f} %" if ok else tr("not_available")))
        self.table.setItem(len(dets), 0, QTableWidgetItem(tr("ensemble")))
        self.table.setItem(len(dets), 1, QTableWidgetItem(f"{100 * r['prob_ai']:.0f} %"))
        self.table.setItem(len(dets) + 1, 0, QTableWidgetItem(tr("detected_lang")))
        self.table.setItem(len(dets) + 1, 1, QTableWidgetItem(r["lang"]))
        self.highlight.setHtml(f"<div style='font-size:11pt; line-height:150%'>{highlighted_html(r['text'], r.get('spans', []))}</div>")
        self.highlight.setVisible(True)
        if store:
            self.history.add(r)
            self.refresh_history()

    def export(self, kind: str):
        if not self.result:
            return
        p, _ = QFileDialog.getSaveFileName(self, tr(f"export_{kind}"), f"report.{kind}", f"*.{kind}")
        if not p:
            return
        lang = i18n.current_language()
        (save_html if kind == "html" else save_pdf)(self.result, p, lang)
        self.status.setText(tr("saved_to", path=p))

    def refresh_history(self):
        rows = self.history.list()
        self.hist_table.setRowCount(len(rows))
        for i, r in enumerate(rows):
            vals = [str(r["id"]), dt.datetime.fromtimestamp(r["created"]).strftime("%Y-%m-%d %H:%M"), r["title"],
                    r["lang"], str(r["n_words"]), f"{100 * r['prob_ai']:.0f} %"]
            for j, v in enumerate(vals):
                self.hist_table.setItem(i, j, QTableWidgetItem(v))

    def load_history_row(self, row, _col):
        cid = int(self.hist_table.item(row, 0).text())
        r = self.history.get(cid)
        if r:
            self.input.setPlainText(r["text"])
            self.show_result(r, store=False)
            self.tabs.setCurrentIndex(0)

    def delete_history_row(self):
        row = self.hist_table.currentRow()
        if row >= 0:
            self.history.delete(int(self.hist_table.item(row, 0).text()))
            self.refresh_history()


def first_run(parent=None) -> bool:
    """Return True if full models are available (downloaded now or before), False for light mode."""
    if models_download.models_ready():
        models_download.enable_offline()
        return True
    try:
        gb = sum(s for *_, s in models_download.plan()) / 1e9
    except Exception:
        gb = 7.5
    box = QMessageBox(parent)
    box.setWindowTitle(tr("first_run_title"))
    box.setText(tr("first_run_text", gb=gb))
    b_dl = box.addButton(tr("download"), QMessageBox.AcceptRole)
    box.addButton(tr("skip_light"), QMessageBox.RejectRole)
    box.exec()
    if box.clickedButton() is not b_dl:
        return False
    dlg = QProgressDialog(tr("first_run_title"), tr("cancel"), 0, 1000, parent)
    dlg.setWindowModality(Qt.WindowModal)
    dlg.setMinimumWidth(520)
    th = QThread()
    w = DownloadWorker()
    w.moveToThread(th)
    state = {"ok": False, "done": False}

    def on_prog(name, i, n, done, total):
        dlg.setLabelText(tr("downloading", name=name, i=i, n=n))
        dlg.setValue(int(1000 * done / max(1, total)))

    def finish(ok):
        state.update(ok=ok, done=True)
        th.quit()
        dlg.close()

    w.progress.connect(on_prog)
    w.finished.connect(lambda: finish(True))
    w.failed.connect(lambda e: (QMessageBox.warning(parent, tr("error"), e), finish(False)))
    dlg.canceled.connect(w.cancel)
    th.started.connect(w.run)
    th.start()
    while not state["done"]:
        QApplication.processEvents()
        th.wait(50)
    if state["ok"]:
        models_download.enable_offline()
    return state["ok"]


def run(argv=None) -> int:
    import sys

    app = QApplication(argv or sys.argv)
    settings = QSettings("aitd", config.APP_NAME)
    i18n.set_language(settings.value("ui_lang", i18n.DEFAULT_LANG))
    full = first_run()
    w = MainWindow(light_mode=not full)
    w.show()
    return app.exec()
