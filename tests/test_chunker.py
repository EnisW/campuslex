import pytest

from campuslex.chunker import chunk_pages
from campuslex.loader import Page


def test_splits_by_article_and_keeps_heading():
    text = "Süre\nMADDE 1 - Staj 40 gündür.\nBaşvuru\nMADDE 2 - Form verilir."
    chunks = chunk_pages([Page(1, text)])
    assert [c.article for c in chunks] == ["MADDE 1", "MADDE 2"]
    assert chunks[1].text == "Başvuru\nMADDE 2 - Form verilir."


def test_article_reference_inside_sentence_is_not_a_boundary():
    text = "MADDE 1 - Bu kural\nMADDE 5 hükümlerine göre uygulanır."
    assert len(chunk_pages([Page(1, text)])) == 1


def test_article_spanning_two_pages_reports_both():
    chunks = chunk_pages([Page(3, "MADDE 1 - Cümlenin başı"), Page(4, "ve sonu.")])
    assert (chunks[0].page_start, chunks[0].page_end) == (3, 4)


def test_long_article_is_split_without_losing_words():
    words = [f"kelime{i}" for i in range(400)]
    chunks = chunk_pages([Page(1, "MADDE 1 - " + " ".join(words))], max_chars=300, overlap=50)
    assert len(chunks) > 5
    assert all(len(c.text) <= 300 and c.article == "MADDE 1" for c in chunks)
    assert set(words) <= {word for c in chunks for word in c.text.split()}


def test_text_without_articles_still_works():
    chunks = chunk_pages([Page(1, "Düz bir metin.")])
    assert chunks[0].article == ""


def test_rejects_too_large_overlap():
    with pytest.raises(ValueError):
        chunk_pages([Page(1, "metin")], max_chars=100, overlap=50)
