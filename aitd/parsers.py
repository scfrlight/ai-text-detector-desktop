"""Extract plain text from .txt, .docx and .pdf files."""
from __future__ import annotations

from pathlib import Path

SUPPORTED_EXT = (".txt", ".md", ".docx", ".pdf")


class UnsupportedFileError(ValueError):
    pass


def read_txt(path: Path) -> str:
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "utf-16", "cp1250", "cp1251", "latin-1"):
        try:
            txt = raw.decode(enc)
            if enc == "utf-16" and not raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
                continue
            return txt
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def read_docx(path: Path) -> str:
    import docx  # python-docx

    d = docx.Document(str(path))
    parts = [p.text for p in d.paragraphs]
    for table in d.tables:
        for row in table.rows:
            parts.append(" ".join(c.text for c in row.cells))
    return "\n\n".join(p for p in parts if p.strip())


def read_pdf(path: Path) -> str:
    try:
        import pdfplumber

        with pdfplumber.open(str(path)) as pdf:
            text = "\n\n".join((pg.extract_text() or "") for pg in pdf.pages)
        if text.strip():
            return text
    except Exception:
        pass
    from pypdf import PdfReader

    return "\n\n".join((pg.extract_text() or "") for pg in PdfReader(str(path)).pages)


def read_file(path: str | Path) -> str:
    path = Path(path)
    ext = path.suffix.lower()
    if ext in (".txt", ".md"):
        return read_txt(path)
    if ext == ".docx":
        return read_docx(path)
    if ext == ".pdf":
        return read_pdf(path)
    raise UnsupportedFileError(ext)
