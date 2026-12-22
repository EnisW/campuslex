"""PDF dosyasını sayfa sayfa düz metne çevirir."""

import io
import re
import unicodedata
from dataclasses import dataclass

from pypdf import PdfReader


@dataclass(frozen=True)
class Page:
    number: int  # 1'den başlar, kaynak gösterirken kullanılır
    text: str


def clean(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # satır sonunda bölünen kelimeler
    text = re.sub(r"[ \t\u00a0]+", " ", text)
    text = re.sub(r" ?\n ?", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def read_pdf(data: bytes) -> list[Page]:
    reader = PdfReader(io.BytesIO(data))
    pages = [
        Page(number, clean(page.extract_text() or ""))
        for number, page in enumerate(reader.pages, start=1)
    ]
    pages = [page for page in pages if page.text]
    if not pages:
        raise ValueError("PDF içinde metin bulunamadı. Taranmış bir belge olabilir.")
    return pages
