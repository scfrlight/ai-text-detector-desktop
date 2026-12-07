"""HTML and PDF report export."""
from __future__ import annotations

import datetime as dt
import html
from pathlib import Path

from .i18n import tr


def span_color(score: float) -> str:
    """White (human-like) -> red (AI-like)."""
    s = max(0.0, min(1.0, score))
    g = int(255 - 150 * s)
    return f"rgb(255,{g},{g})"


def highlighted_html(text: str, spans: list[dict]) -> str:
    out, pos = [], 0
    for sp in sorted(spans, key=lambda s: s["start"]):
        a, b = sp["start"], sp["end"]
        if a < pos:
            continue
        out.append(html.escape(text[pos:a]))
        out.append(f'<span style="background:{span_color(sp["score"])}" title="P(AI)≈{sp["score"]:.2f}">'
                   f"{html.escape(text[a:b])}</span>")
        pos = b
    out.append(html.escape(text[pos:]))
    return "".join(out).replace("\n", "<br>")


def verdict_text(result: dict, lang: str) -> str:
    return tr(f"verdict_{result['verdict']}", lang)


def to_html(result: dict, lang: str = "ru") -> str:
    rows = []
    for name, r in result.get("detectors", {}).items():
        ok = r.get("details", {}).get("calibrated", True)
        val = f"{100 * r['prob_ai']:.0f} %" if ok else tr("not_available", lang)
        rows.append(f"<tr><td>{html.escape(tr('det_' + name, lang))}</td><td style='text-align:right'>{val}</td></tr>")
    warn = ""
    if result.get("too_short"):
        warn += f"<p class='warn'>⚠ {html.escape(tr('too_short', lang))}</p>"
    now = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    return f"""<!DOCTYPE html>
<html lang="{lang}"><head><meta charset="utf-8"><title>{html.escape(tr('report_title', lang))}</title>
<style>
body {{ font-family: 'Segoe UI', DejaVu Sans, Arial, sans-serif; max-width: 900px; margin: 2em auto; color: #222; }}
.big {{ font-size: 2.4em; font-weight: 600; }}
.warn {{ color: #a15c00; }}
.disc {{ color: #555; font-style: italic; }}
table {{ border-collapse: collapse; }} td, th {{ padding: 4px 12px; border-bottom: 1px solid #ddd; }}
.text {{ line-height: 1.6; border: 1px solid #ddd; padding: 1em; }}
</style></head><body>
<h1>{html.escape(tr('report_title', lang))}</h1>
<p>{tr('date', lang)}: {now} · {tr('detection_lang', lang)} · {tr('detected_lang', lang)}: {html.escape(result['lang'])} · {result['n_words']} {tr('words', lang)}</p>
<p>{tr('prob_ai', lang)}:</p>
<p class="big">{100 * result['prob_ai']:.0f} % — {html.escape(verdict_text(result, lang))}</p>
{warn}
<p class="disc">{html.escape(tr('disclaimer', lang))}</p>
<h2>{tr('breakdown', lang)}</h2>
<table><tr><th>{tr('method', lang)}</th><th>P(AI)</th></tr>{''.join(rows)}
<tr><td><b>{tr('ensemble', lang)}</b></td><td style='text-align:right'><b>{100 * result['prob_ai']:.0f} %</b></td></tr></table>
<h2>{tr('analyzed_text', lang)}</h2>
<p>{html.escape(tr('highlight_legend', lang))}</p>
<div class="text">{highlighted_html(result['text'], result.get('spans', []))}</div>
</body></html>"""


def save_html(result: dict, path: str | Path, lang: str = "ru") -> Path:
    path = Path(path)
    path.write_text(to_html(result, lang), encoding="utf-8")
    return path


def _font_name() -> str:
    """Register a Unicode TTF (Slovak/Cyrillic glyphs) for ReportLab if one is available."""
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    candidates = [Path("C:/Windows/Fonts/arial.ttf"), Path("C:/Windows/Fonts/segoeui.ttf"),
                  Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
                  Path("/Library/Fonts/Arial Unicode.ttf")]
    for c in candidates:
        if c.exists():
            try:
                pdfmetrics.registerFont(TTFont("AITDUni", str(c)))
                return "AITDUni"
            except Exception:
                continue
    return "Helvetica"


def save_pdf(result: dict, path: str | Path, lang: str = "ru") -> Path:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    path = Path(path)
    font = _font_name()
    ss = getSampleStyleSheet()
    st = {k: ParagraphStyle(k, parent=ss[p], fontName=font) for k, p in
          (("h1", "Heading1"), ("h2", "Heading2"), ("n", "BodyText"))}
    big = ParagraphStyle("big", parent=st["n"], fontSize=22, leading=28)
    disc = ParagraphStyle("disc", parent=st["n"], textColor=colors.HexColor("#555555"))
    doc = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm)
    now = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    flow = [Paragraph(html.escape(tr("report_title", lang)), st["h1"]),
            Paragraph(f"{tr('date', lang)}: {now} · {tr('detection_lang', lang)} · {tr('detected_lang', lang)}: {result['lang']} · "
                      f"{result['n_words']} {tr('words', lang)}", st["n"]),
            Spacer(1, 8), Paragraph(tr("prob_ai", lang), st["n"]),
            Paragraph(f"{100 * result['prob_ai']:.0f} % — {html.escape(verdict_text(result, lang))}", big)]
    if result.get("too_short"):
        flow.append(Paragraph("⚠ " + html.escape(tr("too_short", lang)), st["n"]))
    flow.append(Paragraph(html.escape(tr("disclaimer", lang)), disc))
    flow.append(Paragraph(tr("breakdown", lang), st["h2"]))
    data = [[tr("method", lang), "P(AI)"]]
    for name, r in result.get("detectors", {}).items():
        ok = r.get("details", {}).get("calibrated", True)
        data.append([tr("det_" + name, lang), f"{100 * r['prob_ai']:.0f} %" if ok else tr("not_available", lang)])
    data.append([tr("ensemble", lang), f"{100 * result['prob_ai']:.0f} %"])
    t = Table(data, colWidths=[11 * cm, 3 * cm])
    t.setStyle(TableStyle([("FONTNAME", (0, 0), (-1, -1), font), ("LINEBELOW", (0, 0), (-1, -1), 0.3, colors.grey),
                           ("ALIGN", (1, 0), (1, -1), "RIGHT")]))
    flow += [t, Paragraph(tr("analyzed_text", lang), st["h2"]), Paragraph(html.escape(tr("highlight_legend", lang)), st["n"])]
    text = result["text"]
    pos, chunks = 0, []
    for sp in sorted(result.get("spans", []), key=lambda s: s["start"]):
        if sp["start"] < pos:
            continue
        chunks.append(html.escape(text[pos:sp["start"]]))
        s = max(0.0, min(1.0, sp["score"]))
        g = int(255 - 150 * s)
        chunks.append(f'<span backColor="#ff{g:02x}{g:02x}">{html.escape(text[sp["start"]:sp["end"]])}</span>')
        pos = sp["end"]
    chunks.append(html.escape(text[pos:]))
    flow.append(Paragraph("".join(chunks).replace("\n", "<br/>"), st["n"]))
    doc.build(flow)
    return path
