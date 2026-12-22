import json
from pathlib import Path

import pytest

from campuslex.rag import MARKER, NOT_FOUND, Assistant, label
from campuslex.store import Store
from evaluate import evaluate
from tests.fakes import FakeBackend

EXAMPLES = Path(__file__).parent.parent / "examples"
PDF = EXAMPLES / "ornek_yonerge.pdf"


@pytest.fixture
def assistant(tmp_path):
    assistant = Assistant(Store(tmp_path / "test.db"), FakeBackend(), min_score=0.1)
    assert assistant.add_pdf(PDF.name, PDF.read_bytes())
    return assistant


def test_answer_uses_and_cites_the_right_article(assistant):
    answer = assistant.ask("Staja devam ve devamsızlık kaç iş günü?")
    assert answer.text == "Örnek cevap."
    assert answer.sources[0].chunk.article == "MADDE 8"
    assert "en fazla 3 iş günü" in assistant.backend.prompts[0]
    assert label(answer.sources[0]).startswith("ornek_yonerge.pdf, MADDE 8, s. ")


def test_same_file_is_added_once(assistant):
    assert not assistant.add_pdf("baska_ad.pdf", PDF.read_bytes())


def test_unrelated_question_does_not_reach_the_model(assistant):
    assistant.min_score = 0.99
    answer = assistant.ask("Yemekhane kaçta açılıyor?")
    assert answer.text == NOT_FOUND
    assert assistant.backend.prompts == []


@pytest.mark.parametrize("reply", [f"{MARKER}.", f"Kaynaklarda belirtilmiyor. {MARKER}"])
def test_model_saying_not_found_shows_no_sources(assistant, reply):
    assistant.backend.reply = reply
    answer = assistant.ask("Staj süresi")
    assert answer.text == NOT_FOUND
    assert answer.sources == []


def test_evaluation_runs_on_sample_questions():
    questions = json.loads((EXAMPLES / "questions.json").read_text(encoding="utf-8"))
    result = evaluate(FakeBackend(), PDF, questions, 900, 150)
    assert 0 <= result["first"] <= result["in_top"] <= 1
