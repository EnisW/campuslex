"""Measures how often retrieval finds the right article at different chunk sizes.

Usage: python evaluate.py [document.pdf questions.json]
"""

import json
import sys
import tempfile
from pathlib import Path

from campuslex.models import Backend, FoundryBackend
from campuslex.rag import Assistant
from campuslex.store import Store

EXAMPLES = Path(__file__).parent / "examples"
SETTINGS = [(300, 50), (900, 150), (1800, 300)]  # (chunk size, overlap)


def evaluate(backend: Backend, pdf: Path, questions: list[dict], max_chars: int, overlap: int) -> dict:
    with tempfile.TemporaryDirectory() as folder:
        assistant = Assistant(Store(Path(folder) / "test.db"), backend, max_chars, overlap)
        assistant.add_pdf(pdf.name, pdf.read_bytes())
        first = in_top = answerable = 0
        known_scores, unknown_scores = [], []
        for item in questions:
            hits = assistant.search(item["question"])
            if item["article"] is None:  # question the document cannot answer
                unknown_scores.append(hits[0].score)
                continue
            answerable += 1
            known_scores.append(hits[0].score)
            articles = [hit.chunk.article for hit in hits]
            first += articles[0] == item["article"]
            in_top += item["article"] in articles
    return {
        "first": first / answerable,
        "in_top": in_top / answerable,
        "lowest_known": min(known_scores),
        "highest_unknown": max(unknown_scores, default=0.0),
    }


def main() -> None:
    pdf, questions_file = EXAMPLES / "ornek_yonerge.pdf", EXAMPLES / "questions.json"
    if len(sys.argv) == 3:
        pdf, questions_file = Path(sys.argv[1]), Path(sys.argv[2])
    questions = json.loads(questions_file.read_text(encoding="utf-8"))
    backend = FoundryBackend()

    print("| Chunk size | Ranked first | In top 4 | Lowest answerable score | Highest unanswerable score |")
    print("|---|---|---|---|---|")
    for max_chars, overlap in SETTINGS:
        r = evaluate(backend, pdf, questions, max_chars, overlap)
        print(
            f"| {max_chars} | {r['first']:.0%} | {r['in_top']:.0%}"
            f" | {r['lowest_known']:.2f} | {r['highest_unknown']:.2f} |"
        )


if __name__ == "__main__":
    main()
