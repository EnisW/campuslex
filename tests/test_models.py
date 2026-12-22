from foundry_local_sdk import MessageItem, TextItem, TextItemType

from campuslex.models import response_text


def test_reads_text_inside_message():
    assert response_text([MessageItem.assistant("En az 40 iş günü.")]) == "En az 40 iş günü."


def test_reads_plain_text_and_skips_reasoning():
    items = [TextItem("düşünme", TextItemType.REASONING), TextItem("Cevap")]
    assert response_text(items) == "Cevap"
