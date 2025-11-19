from __future__ import annotations

from io import BytesIO
import os
import tempfile
from typing import Callable

from pdfminer.high_level import extract_text as pdf_extract_text
from docx import Document

try:
    import textract  # type: ignore
except ImportError:  # pragma: no cover - optional dependency
    textract = None


class UnsupportedDocumentError(Exception):
    """Raised when an uploaded document format cannot be parsed."""


def _decode_text(data: bytes) -> str:
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode("utf-8", errors="ignore")


def _parse_pdf(data: bytes) -> str:
    buffer = BytesIO(data)
    text = pdf_extract_text(buffer)
    if not text.strip():
        raise UnsupportedDocumentError("PDF tidak memiliki teks yang dapat dibaca.")
    return text


def _parse_docx(data: bytes) -> str:
    document = Document(BytesIO(data))
    paragraphs = [para.text.strip() for para in document.paragraphs if para.text.strip()]
    text = "\n".join(paragraphs)
    if not text.strip():
        raise UnsupportedDocumentError("DOCX tidak memiliki teks yang dapat dibaca.")
    return text


def _parse_doc(data: bytes) -> str:
    if textract is None:
        raise UnsupportedDocumentError(
            "Format .doc memerlukan pustaka 'textract'. Konversi file ke DOCX atau TXT sebelum mengunggah."
        )
    with tempfile.NamedTemporaryFile(suffix=".doc", delete=False) as tmp:
        tmp.write(data)
        tmp.flush()
        path = tmp.name
    try:
        text = textract.process(path)
    except Exception as exc:  # pragma: no cover - textract internal errors
        raise UnsupportedDocumentError(f"Gagal membaca file DOC: {exc}") from exc
    finally:
        os.remove(path)
    return text.decode("utf-8", errors="ignore")


_PARSERS: dict[str, Callable[[bytes], str]] = {
    "text/plain": _decode_text,
    "application/pdf": _parse_pdf,
    "application/x-pdf": _parse_pdf,
    "application/acrobat": _parse_pdf,
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": _parse_docx,
    "application/msword": _parse_doc,
}


def extract_text_from_upload(
    *,
    filename: str | None,
    content_type: str | None,
    data: bytes,
) -> str:
    if not data:
        raise UnsupportedDocumentError("File kosong.")

    ctype = (content_type or "").lower()
    parser = _PARSERS.get(ctype)

    if parser is None and filename:
        lowered = filename.lower()
        if lowered.endswith(".txt"):
            parser = _decode_text
        elif lowered.endswith(".pdf"):
            parser = _parse_pdf
        elif lowered.endswith(".docx"):
            parser = _parse_docx
        elif lowered.endswith(".doc"):
            parser = _parse_doc

    if parser is None:
        raise UnsupportedDocumentError(f"Format file tidak didukung: {content_type or filename or 'unknown'}")

    return parser(data)
