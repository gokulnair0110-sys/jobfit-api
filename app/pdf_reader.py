"""Safe text extraction for uploaded .txt and .pdf resumes."""

from __future__ import annotations

import io
from pathlib import Path

ALLOWED_EXTENSIONS = {".txt", ".md", ".pdf"}


def extract_resume_text(
    filename: str,
    content: bytes,
    max_bytes: int,
    max_pdf_pages: int = 20,
) -> str:
    """Validate file size/type and extract plain text from a resume upload."""
    if len(content) == 0:
        raise ValueError("Uploaded file is empty.")
    if len(content) > max_bytes:
        raise OverflowError(f"Uploaded file exceeds the {max_bytes // (1024 * 1024)} MB limit.")

    ext = Path(filename or "").suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_EXTENSIONS))
        raise ValueError(f"Unsupported file type '{ext}'. Allowed types: {allowed}.")

    if ext in {".txt", ".md"}:
        text = content.decode("utf-8", errors="replace").strip()
        if len(text) < 20:
            raise ValueError("Resume text is too short (minimum 20 characters).")
        return text

    # Import lazily so the core text analyzer runs even without pypdf installed.
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise RuntimeError("PDF support requires 'pypdf' to be installed.") from exc

    try:
        reader = PdfReader(io.BytesIO(content))
        if reader.is_encrypted:
            raise ValueError("Encrypted PDFs are not supported. Upload an unlocked PDF or .txt file.")
        if len(reader.pages) > max_pdf_pages:
            raise ValueError(f"PDF exceeds the maximum allowed {max_pdf_pages} pages.")
        chunks = [page.extract_text() or "" for page in reader.pages]
        text = "\n".join(chunks).strip()
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Could not read PDF file: {exc}") from exc

    if len(text) < 20:
        raise ValueError("No readable text found in PDF (it may be a scanned image).")
    return text
