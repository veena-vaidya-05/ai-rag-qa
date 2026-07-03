import os
from pypdf import PdfReader
from docx import Document


def load_pdf(filepath):
    reader = PdfReader(filepath)
    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        if text.strip():
            pages.append({"page": i + 1, "text": text})
    return pages


def load_docx(filepath):
    doc = Document(filepath)
    text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
    return [{"page": 1, "text": text}]


def load_txt(filepath):
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()
    return [{"page": 1, "text": text}]


def load_document(filepath):
    """
    Returns a list of dicts: [{"page": int, "text": str}, ...]
    """
    ext = os.path.splitext(filepath)[1].lower().lstrip(".")
    if ext == "pdf":
        return load_pdf(filepath)
    elif ext == "docx":
        return load_docx(filepath)
    elif ext == "txt":
        return load_txt(filepath)
    else:
        raise ValueError(f"Unsupported file type: {ext}")
