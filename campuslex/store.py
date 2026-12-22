"""Stores chunks and embeddings in SQLite and searches them by similarity."""

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from campuslex.chunker import Chunk

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    digest TEXT NOT NULL UNIQUE
);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY,
    document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    text TEXT NOT NULL,
    page_start INTEGER NOT NULL,
    page_end INTEGER NOT NULL,
    article TEXT NOT NULL,
    embedding BLOB NOT NULL
);
"""


@dataclass(frozen=True)
class Hit:
    document: str
    chunk: Chunk
    score: float  # cosine similarity, closer to 1 means closer in meaning


class Store:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.executescript(SCHEMA)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.path)
        try:
            db.execute("PRAGMA foreign_keys = ON")
            with db:
                yield db
        finally:
            db.close()

    def has(self, digest: str) -> bool:
        with self._connect() as db:
            row = db.execute("SELECT 1 FROM documents WHERE digest = ?", (digest,)).fetchone()
        return row is not None

    def documents(self) -> list[tuple[int, str]]:
        with self._connect() as db:
            return db.execute("SELECT id, name FROM documents ORDER BY name").fetchall()

    def add(self, name: str, digest: str, chunks: list[Chunk], vectors: np.ndarray) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("Each chunk needs exactly one embedding.")
        vectors = _normalize(vectors)
        with self._connect() as db:
            document_id = db.execute(
                "INSERT INTO documents (name, digest) VALUES (?, ?)", (name, digest)
            ).lastrowid
            db.executemany(
                "INSERT INTO chunks (document_id, text, page_start, page_end, article, embedding)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                [
                    (document_id, c.text, c.page_start, c.page_end, c.article, v.tobytes())
                    for c, v in zip(chunks, vectors)
                ],
            )

    def delete(self, document_id: int) -> None:
        with self._connect() as db:
            db.execute("DELETE FROM documents WHERE id = ?", (document_id,))

    def search(self, query: np.ndarray, limit: int = 4) -> list[Hit]:
        with self._connect() as db:
            rows = db.execute(
                "SELECT d.name, c.text, c.page_start, c.page_end, c.article, c.embedding"
                " FROM chunks c JOIN documents d ON d.id = c.document_id"
            ).fetchall()
        if not rows:
            return []
        # Vectors are normalized, so the dot product equals cosine similarity.
        matrix = np.stack([np.frombuffer(row[5], dtype=np.float32) for row in rows])
        scores = matrix @ _normalize(query.reshape(1, -1))[0]
        best = np.argsort(-scores)[:limit]
        return [Hit(rows[i][0], Chunk(*rows[i][1:5]), float(scores[i])) for i in best]


def _normalize(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float32)
    lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.maximum(lengths, 1e-12)
