from __future__ import annotations

import hashlib
from io import BytesIO
from pathlib import Path
from typing import List, Tuple

import pandas as pd
from docx import Document as DocxDocument
from pypdf import PdfReader


def sha256_bytes(data: bytes) -> str:
    h = hashlib.sha256()
    h.update(data)
    return h.hexdigest()


def sha256_file(file_path: Path) -> str:
    with open(file_path, "rb") as f:
        return sha256_bytes(f.read())


def read_pdf_to_text(data: bytes) -> str:
    reader = PdfReader(BytesIO(data))
    texts = []
    for page in reader.pages:
        try:
            t = page.extract_text() or ""
        except Exception:
            t = ""
        texts.append(t)
    return "\n".join(texts).strip()


def read_docx_to_text(data: bytes) -> str:
    stream = BytesIO(data)
    doc = DocxDocument(stream)
    return "\n".join(p.text for p in doc.paragraphs).strip()


def read_csv_to_text(data: bytes) -> str:
    stream = BytesIO(data)
    # Bandome aptikti skyriklį; jei nepavyksta — naudosime kablelį
    try:
        df = pd.read_csv(stream)
    except Exception:
        stream.seek(0)
        df = pd.read_csv(stream, sep=";")
    # Konvertuojame į paprastą tekstą (galima būtų ir markdown lentelę)
    return df.to_csv(index=False)


def read_plain_to_text(data: bytes, encoding: str = "utf-8") -> str:
    try:
        return data.decode(encoding, errors="ignore")
    except Exception:
        return data.decode("utf-8", errors="ignore")


def chunk_text(text: str, chunk_size: int, overlap: int) -> List[str]:
    if chunk_size <= 0:
        return [text]
    tokens = list(text)
    chunks: List[str] = []
    start = 0
    n = len(tokens)
    while start < n:
        end = min(start + chunk_size, n)
        chunk = "".join(tokens[start:end]).strip()
        if chunk:
            chunks.append(chunk)
        if end == n:
            break
        start = end - overlap if (end - overlap) > start else end
    return chunks


def sniff_text_from_extension(filename: str, data: bytes) -> str:
    name = filename.lower()
    if name.endswith(".pdf"):
        return read_pdf_to_text(data)
    if name.endswith(".docx"):
        return read_docx_to_text(data)
    if name.endswith(".csv"):
        return read_csv_to_text(data)
    # .txt or .md or other plaintext
    return read_plain_to_text(data)
