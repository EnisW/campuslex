"""Yönetmelik metnini aranabilir parçalara böler.

Yönetmelikler "MADDE 5 - ..." biçiminde yazılır ve her madde tek bir konuyu
anlatır. Bu yüzden metin önce maddelerden bölünür; yalnızca uzun maddeler
örtüşen küçük pencerelere ayrılır.
"""

import re
from bisect import bisect_right
from collections.abc import Iterator
from dataclasses import dataclass

from asistan.loader import Page

ARTICLE = re.compile(
    r"^(?:(?:GEÇİCİ|Geçici|EK|Ek) )?(?:MADDE|Madde) \d+(?=\s*[-–—.:(])", re.MULTILINE
)


@dataclass(frozen=True)
class Chunk:
    text: str
    page_start: int
    page_end: int
    article: str  # örneğin "MADDE 5"; madde dışındaki metinde boş


def chunk_pages(pages: list[Page], max_chars: int = 900, overlap: int = 150) -> list[Chunk]:
    if not 0 <= overlap < max_chars / 2:
        raise ValueError("overlap, max_chars değerinin yarısından küçük olmalı.")

    full, page_offsets = "", []
    for page in pages:
        page_offsets.append(len(full))
        full += page.text + "\n"

    def page_at(position: int) -> int:
        return pages[bisect_right(page_offsets, position) - 1].number

    matches = list(ARTICLE.finditer(full))
    sections = [(_heading_start(full, m.start()), m.group()) for m in matches]
    if not sections or sections[0][0] > 0:
        sections.insert(0, (0, ""))

    chunks = []
    for index, (start, article) in enumerate(sections):
        stop = sections[index + 1][0] if index + 1 < len(sections) else len(full)
        for left, right in _windows(full, start, stop, max_chars, overlap):
            raw = full[left:right]
            text = raw.strip()
            if not text:
                continue
            first = left + len(raw) - len(raw.lstrip())
            last = first + len(text) - 1
            chunks.append(Chunk(text, page_at(first), page_at(last), article))
    return chunks


def _heading_start(full: str, article_start: int) -> int:
    """Madde başlığı bir üst satırdaysa ("Staj süresi") onu da maddeye katar."""
    line_start = full.rfind("\n", 0, max(article_start - 1, 0)) + 1
    line = full[line_start:article_start].strip()
    is_heading = 0 < len(line) <= 80 and line[-1] not in ".;:," and not ARTICLE.match(line)
    return line_start if is_heading else article_start


def _windows(
    full: str, start: int, stop: int, max_chars: int, overlap: int
) -> Iterator[tuple[int, int]]:
    while True:
        end = min(start + max_chars, stop)
        if end < stop:
            # Mümkünse cümle sonunda, değilse boşlukta kes.
            middle = start + max_chars // 2
            cut = max(full.rfind(". ", middle, end), full.rfind(".\n", middle, end))
            if cut == -1:
                cut = max(full.rfind(" ", middle, end), full.rfind("\n", middle, end))
            if cut != -1:
                end = cut + 1
        yield start, end
        if end >= stop:
            return
        # Önceki pencerenin sonunu tekrar et, ama kelimenin ortasından başlama.
        start = end - overlap
        while start < end and not full[start - 1].isspace():
            start += 1
