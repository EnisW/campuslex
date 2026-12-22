"""Document indexing and question answering (RAG)."""

import hashlib
from dataclasses import dataclass

from campuslex.chunker import chunk_pages
from campuslex.loader import read_pdf
from campuslex.models import Backend
from campuslex.store import Hit, Store

NOT_FOUND = "Bu bilgi yüklediğin belgelerde bulunamadı."
MARKER = "BULUNAMADI"

# Documents, questions and answers are in Turkish, so the prompt is too.
SYSTEM_PROMPT = f"""Üniversite yönetmelikleri hakkında soruları yanıtlayan bir asistansın.
Soruyu verilen kaynaklara dayanarak bir veya iki Türkçe cümleyle yanıtla.
Sayıları ve koşulları kaynakta yazdığı gibi aktar, kaynakta olmayan bilgi ekleme.
Yalnızca kaynakların hiçbiri soruyu yanıtlamıyorsa {MARKER} yaz."""


@dataclass(frozen=True)
class Answer:
    text: str
    sources: list[Hit]


class Assistant:
    def __init__(
        self,
        store: Store,
        backend: Backend,
        max_chars: int = 900,
        overlap: int = 150,
        limit: int = 4,
        min_score: float = 0.48,
    ):
        self.store = store
        self.backend = backend
        self.max_chars = max_chars
        self.overlap = overlap
        self.limit = limit
        self.min_score = min_score

    def add_pdf(self, name: str, data: bytes) -> bool:
        """Adds a document. Returns False if the same file was already added."""
        digest = hashlib.sha256(data).hexdigest()
        if self.store.has(digest):
            return False
        chunks = chunk_pages(read_pdf(data), self.max_chars, self.overlap)
        vectors = self.backend.embed_documents([chunk.text for chunk in chunks])
        self.store.add(name, digest, chunks, vectors)
        return True

    def search(self, question: str) -> list[Hit]:
        return self.store.search(self.backend.embed_query(question), self.limit)

    def ask(self, question: str) -> Answer:
        hits = [hit for hit in self.search(question) if hit.score >= self.min_score]
        if not hits:
            return Answer(NOT_FOUND, [])
        context = "\n\n".join(
            f"[Kaynak {number}: {label(hit)}]\n{hit.chunk.text}"
            for number, hit in enumerate(hits, start=1)
        )
        text = self.backend.chat(SYSTEM_PROMPT, f"Kaynaklar:\n{context}\n\nSoru: {question}")
        if text.startswith(MARKER) or text.rstrip(" .").endswith(MARKER):
            return Answer(NOT_FOUND, [])
        return Answer(text, hits)


def label(hit: Hit) -> str:
    chunk = hit.chunk
    pages = f"s. {chunk.page_start}"
    if chunk.page_end != chunk.page_start:
        pages += f"-{chunk.page_end}"
    return ", ".join(part for part in (hit.document, chunk.article, pages) if part)
