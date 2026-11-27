"""Safe PDF upload handling and text extraction (PyMuPDF)."""
from __future__ import annotations

import re
import uuid
from pathlib import Path

import pymupdf  # PyMuPDF
from werkzeug.utils import secure_filename

from services.errors import DocumentError, ScannedPdfError

MIN_TOTAL_CHARS = 100  # below this the PDF is treated as scanned / image-only


def validate_upload(file_storage, max_bytes: int) -> tuple[str, bytes]:
    """Return (display_name, bytes) or raise DocumentError. Never trusts the client's filename/type."""
    raw_name = getattr(file_storage, "filename", "") or ""
    display = secure_filename(raw_name)
    if not display:
        raise DocumentError("The file has no usable name.")
    if Path(display).suffix.lower() != ".pdf":
        raise DocumentError(f"'{raw_name}' is not a PDF. Only .pdf files are accepted.")
    data = file_storage.read(max_bytes + 1)
    if not data:
        raise DocumentError(f"'{raw_name}' is empty.")
    if len(data) > max_bytes:
        raise DocumentError(f"'{raw_name}' is larger than the {max_bytes // (1024 * 1024)} MB limit.")
    if not data.lstrip()[:5] == b"%PDF-":
        raise DocumentError(f"'{raw_name}' does not look like a real PDF file.")
    return display, data


def save_pdf(data: bytes, upload_dir: Path) -> tuple[str, Path]:
    """Store under a random server-generated name (the user never controls the path)."""
    upload_dir = Path(upload_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)
    doc_id = uuid.uuid4().hex
    path = upload_dir / f"{doc_id}.pdf"
    path.write_bytes(data)
    return doc_id, path


def _clean(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_pages(path: Path, max_pages: int = 300) -> tuple[list[dict], dict]:
    """Return ([{'page': 1-based, 'text': str}], stats). Raises ScannedPdfError if no text layer."""
    try:
        doc = pymupdf.open(path)
    except Exception:
        raise DocumentError("This file could not be opened. It may be corrupted or not a valid PDF.")
    try:
        if doc.needs_pass:
            raise DocumentError("This PDF is password-protected. Remove the password and upload it again.")
        n_pages = doc.page_count
        if n_pages == 0:
            raise DocumentError("This PDF has no pages.")
        if n_pages > max_pages:
            raise DocumentError(f"This PDF has {n_pages} pages; the limit is {max_pages}.")
        pages, empty = [], 0
        for i in range(n_pages):
            text = _clean(doc[i].get_text("text"))
            if text:
                pages.append({"page": i + 1, "text": text})
            else:
                empty += 1
    finally:
        doc.close()

    total_chars = sum(len(p["text"]) for p in pages)
    if total_chars < MIN_TOTAL_CHARS:
        raise ScannedPdfError(
            "No readable text was found. This looks like a scanned or image-only PDF. "
            "OCR (optical character recognition) is required to read it; SpendWise AI does not run OCR. "
            "Convert it first with an OCR tool (for example Adobe Acrobat, Google Drive 'Open with Google Docs', "
            "or ocrmypdf) and upload the text version."
        )
    return pages, {"pages": n_pages, "pages_with_text": len(pages), "pages_without_text": empty, "characters": total_chars}
