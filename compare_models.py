"""Sohbet modellerini örnek sorularla karşılaştırır.

Kullanım: python compare_models.py qwen2.5-1.5b qwen2.5-7b
"""

import json
import sys
import tempfile
import time
from pathlib import Path

from asistan.models import CHAT_MODEL, FoundryBackend
from asistan.rag import NOT_FOUND, Assistant
from asistan.store import Store

EXAMPLES = Path(__file__).parent / "examples"


def is_correct(text: str, expected: list[str] | None) -> bool:
    if expected is None:
        return text == NOT_FOUND
    return text != NOT_FOUND and any(part.casefold() in text.casefold() for part in expected)


def compare(assistant: Assistant, questions: list[dict]) -> tuple[int, float]:
    """Doğru cevap sayısını ve soru başına ortalama süreyi döndürür."""
    correct, started = 0, time.perf_counter()
    for item in questions:
        answer = assistant.ask(item["question"])
        passed = is_correct(answer.text, item["answer"])
        correct += passed
        print(f"[{'+' if passed else '-'}] {item['question']}\n    {answer.text}", flush=True)
    return correct, (time.perf_counter() - started) / len(questions)


def main() -> None:
    questions = json.loads((EXAMPLES / "sorular.json").read_text(encoding="utf-8"))
    pdf = EXAMPLES / "ornek_yonerge.pdf"
    aliases = sys.argv[1:] or [CHAT_MODEL]
    backend = FoundryBackend(aliases[0])
    summary = []
    with tempfile.TemporaryDirectory() as folder:
        assistant = Assistant(Store(Path(folder) / "test.db"), backend)
        assistant.add_pdf(pdf.name, pdf.read_bytes())
        for index, alias in enumerate(aliases):
            if index > 0:
                backend.use_chat_model(alias)
            print(f"\n## {alias}")
            correct, seconds = compare(assistant, questions)
            summary.append(f"| {alias} | {correct}/{len(questions)} | {seconds:.1f} sn |")
    print("\n| Model | Doğru | Soru başına süre |\n|---|---|---|")
    print("\n".join(summary))


if __name__ == "__main__":
    main()
