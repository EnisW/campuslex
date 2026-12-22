import numpy as np

from campuslex.chunker import Chunk
from campuslex.store import Store


def test_returns_closest_chunk_first_and_deletes_with_document(tmp_path):
    store = Store(tmp_path / "test.db")
    chunks = [Chunk("staj", 1, 1, "MADDE 1"), Chunk("sınav", 2, 2, "MADDE 2")]
    store.add("a.pdf", "digest", chunks, np.array([[1.0, 0.0], [0.0, 5.0]]))

    hits = store.search(np.array([0.1, 1.0]))
    assert [hit.chunk.text for hit in hits] == ["sınav", "staj"]
    assert 0.99 < hits[0].score <= 1.0001
    assert store.has("digest")

    store.delete(store.documents()[0][0])
    assert store.search(np.array([1.0, 0.0])) == []
