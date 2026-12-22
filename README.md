# CampusLex

**Ask your university's rulebook a question. Get the answer with the exact article and page.**

CampusLex is a local-first RAG assistant for Turkish university regulations. Upload the PDFs, ask in Turkish, and check every answer against the article it came from. Both models run on your own machine through [Microsoft Foundry Local](https://github.com/microsoft/Foundry-Local), so documents and questions are not sent to a cloud AI service.

![CampusLex answers a question about internship length and cites MADDE 4](docs/screenshot.jpg)

*"How many working days must an internship last?" → "At least 40 working days", with MADDE 4 (Article 4) as the first source.*

## Why

The answer to "how long must my internship be?" is usually buried in a long PDF. A general chatbot does not know your university's rules and may guess. CampusLex searches only the documents you upload, shows its sources, and is designed to say so when the answer is not there.

## How it works

```mermaid
flowchart LR
    subgraph Indexing
        PDF --> S[Split by legal article] --> E1[Embed] --> DB[(SQLite)]
    end
    subgraph Answering
        Q[Question] --> E2[Embed] --> R[Cosine search, top 4] --> T{Score above threshold?}
        T -- no --> N[Not found]
        T -- yes --> L[Local LLM] --> A[Answer with sources]
    end
    DB --> R
```

| Module | Responsibility |
|---|---|
| `campuslex/loader.py` | Extracts and cleans PDF text page by page |
| `campuslex/chunker.py` | Splits text at `MADDE n` (article) boundaries and tracks page numbers |
| `campuslex/store.py` | Stores chunks and vectors in SQLite, runs similarity search |
| `campuslex/models.py` | Runs the embedding and chat models with Foundry Local |
| `campuslex/rag.py` | Connects retrieval, refusal and answer generation |
| `app.py` | Streamlit interface |

## Results

Measured on the fictional regulation in `examples/` with 12 questions: 9 answerable, 3 not.

| Chat model | Expected answers | Time per question |
|---|---|---|
| `qwen2.5-1.5b` | 5/12 | 10.4 s |
| `qwen2.5-7b` (default) | **11/12** | 2.5 s |

- Retrieval ranked the correct article first for 7 of 9 answerable questions and in the top 4 for all 9.
- The 7B model's one miss was the appeals question: it reported no answer, although retrieval had placed the right article in the top 4.
- Chunk sizes of 300, 900 and 1800 characters scored the same, because the sample articles are already short.

This is a small test, and the similarity threshold was chosen on the same questions. It does not predict accuracy on real regulations.

## Getting started

Requires Python 3.11 to 3.14. Tested on Windows with 16 GB RAM and an RTX 3060. A supported GPU is used through WebGPU; otherwise the models run more slowly on the CPU.

```bash
git clone https://github.com/EnisW/campuslex.git
cd campuslex
python -m venv .venv
.venv\Scripts\activate          # macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The first launch downloads several gigabytes of models and caches them. To try the app, upload `examples/ornek_yonerge.pdf`.

The interface is in Turkish, like the documents and students it is built for.

### Choosing other models

`python -m campuslex.models` lists the available models. Set these environment variables to switch:

| Variable | Default |
|---|---|
| `CHAT_MODEL` | `qwen2.5-7b` |
| `EMBEDDING_MODEL` | `qwen3-embedding-0.6b` |

After changing the embedding model, delete the `data/` folder and add your documents again.

## Tests and evaluation

```bash
pip install -r requirements-dev.txt
pytest                                               # uses a fake model, no downloads
python evaluate.py                                   # retrieval quality by chunk size
python compare_models.py qwen2.5-1.5b qwen2.5-7b     # answer quality by chat model
```

To measure retrieval on your own document: `python evaluate.py document.pdf questions.json`

## Design decisions

- **Split by article, not by length.** Fixed-size chunks can mix two unrelated rules. Article boundaries keep each rule intact and make citations precise. Only long articles are split further, with overlap.
- **Refuse before generating.** If no chunk passes the similarity threshold, the chat model is never called.
- **SQLite and NumPy instead of a vector database.** Scanning every vector is fast enough for a few hundred pages and needs no extra service.
- **A fresh session for every question.** Earlier answers cannot influence new ones. The trade-off is that follow-ups such as "what about the second one?" are not supported.

## Limitations

- Scanned PDFs are not supported, as there is no OCR.
- The model can still be wrong. Read the cited article before making an important decision.
- The similarity threshold should be checked with `evaluate.py` on your own documents.

## Development note

Built with the help of AI coding tools.
