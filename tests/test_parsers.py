from pathlib import Path

import pytest

from aitd.parsers import UnsupportedFileError, read_file

SK = "Žltý kôň úpel ďábelské ódy. Ľudia v Bratislave čítajú noviny."


def test_txt_utf8(tmp_path: Path):
    p = tmp_path / "a.txt"
    p.write_text(SK, encoding="utf-8")
    assert read_file(p) == SK


def test_txt_cp1250(tmp_path: Path):
    p = tmp_path / "b.txt"
    p.write_bytes(SK.encode("cp1250"))
    assert read_file(p) == SK


def test_docx(tmp_path: Path):
    docx = pytest.importorskip("docx")
    d = docx.Document()
    d.add_paragraph("Prvý odsek.")
    d.add_paragraph(SK)
    p = tmp_path / "c.docx"
    d.save(str(p))
    out = read_file(p)
    assert "Prvý odsek." in out and "Ľudia v Bratislave" in out


def test_pdf(tmp_path: Path):
    pytest.importorskip("reportlab")
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas

    p = tmp_path / "d.pdf"
    c = canvas.Canvas(str(p), pagesize=A4)
    c.drawString(72, 750, "Hello PDF world. This is a test document.")
    c.save()
    assert "Hello PDF world" in read_file(p)


def test_unsupported(tmp_path: Path):
    p = tmp_path / "x.xlsx"
    p.write_bytes(b"0")
    with pytest.raises(UnsupportedFileError):
        read_file(p)
