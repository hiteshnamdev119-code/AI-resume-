"""Text extraction and cleaning for PDF / DOCX / TXT resumes."""
import re
import pdfplumber
import docx


def _name_of(file):
    return getattr(file, "name", str(file)).lower()


def extract_text(file):
    """Accepts a file path or a file-like object (e.g. Streamlit upload)."""
    name = _name_of(file)
    if name.endswith(".pdf"):
        with pdfplumber.open(file) as pdf:
            text = " ".join((p.extract_text() or "") for p in pdf.pages)
    elif name.endswith(".docx"):
        text = " ".join(p.text for p in docx.Document(file).paragraphs)
    else:
        if isinstance(file, str):
            with open(file, encoding="utf-8", errors="ignore") as f:
                text = f.read()
        else:
            raw = file.read()
            text = raw.decode("utf-8", errors="ignore") if isinstance(raw, bytes) else raw
    return clean(text)


def clean(text):
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def anonymize(text):
    """Remove emails, phone numbers and links so scoring ignores identity details."""
    text = re.sub(r"[\w\.-]+@[\w\.-]+\.\w+", " ", text)
    text = re.sub(r"(\+?\d[\d\-\s()]{8,}\d)", " ", text)
    text = re.sub(r"(https?://\S+|www\.\S+|linkedin\.com\S*|github\.com\S*)", " ", text, flags=re.I)
    text = re.sub(r"\b(he|she|his|her|him|mr|mrs|ms|male|female)\b", " ", text, flags=re.I)
    return clean(text)
