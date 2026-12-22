from campuslex.rag import NOT_FOUND
from compare_models import is_correct


def test_checks_expected_information():
    assert is_correct("Staj en az 40 iş günüdür.", ["40"])
    assert not is_correct("Staj 20 gündür.", ["40"])
    assert not is_correct(NOT_FOUND, ["40"])


def test_unanswerable_question_requires_refusal():
    assert is_correct(NOT_FOUND, None)
    assert not is_correct("Saat 11'de açılır.", None)
