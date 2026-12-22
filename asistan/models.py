"""Foundry Local ile bilgisayarda çalışan embedding ve sohbet modelleri.

Kullanılabilir modelleri listelemek için: python -m asistan.models
"""

import os
from collections.abc import Callable
from typing import Protocol

import numpy as np
from foundry_local_sdk import (
    ChatSession,
    Configuration,
    EmbeddingsSession,
    FoundryLocalManager,
    MessageItem,
    Request,
    RequestOptions,
    SearchOptions,
    TensorItem,
    TextItem,
)

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "qwen3-embedding-0.6b")
CHAT_MODEL = os.getenv("CHAT_MODEL", "qwen2.5-1.5b")
BATCH_SIZE = 16

# Qwen3 embedding modelleri, soruların başına görev tanımı eklenmesini önerir.
QUERY_PREFIX = "Instruct: Find the regulation article that answers the question\nQuery: "


class Backend(Protocol):
    def embed_documents(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...

    def chat(self, system: str, user: str) -> str: ...


def get_manager() -> FoundryLocalManager:
    if FoundryLocalManager.instance is None:
        FoundryLocalManager.initialize(Configuration(app_name="yonetmelik_asistani"))
    return FoundryLocalManager.instance


class FoundryBackend:
    def __init__(self, on_progress: Callable[[str, float], None] = lambda name, percent: None):
        self._embedding = self._load(EMBEDDING_MODEL, on_progress)
        self._chat = self._load(CHAT_MODEL, on_progress)

    @staticmethod
    def _load(alias: str, on_progress: Callable[[str, float], None]):
        model = get_manager().catalog.get_model(alias)
        if model is None:
            raise RuntimeError(
                f"'{alias}' modeli bulunamadı. Listeyi görmek için: python -m asistan.models"
            )
        if not model.is_cached:
            model.download(lambda percent: on_progress(alias, percent))
        model.load()
        return model

    def _embed(self, texts: list[str]) -> np.ndarray:
        vectors = []
        with EmbeddingsSession(self._embedding) as session:
            for start in range(0, len(texts), BATCH_SIZE):
                with Request() as request:
                    for text in texts[start : start + BATCH_SIZE]:
                        request.add_item(TextItem(text))
                    with session.process_request(request) as response:
                        vectors += [
                            np.frombuffer(item.data, dtype=np.float32).copy()
                            for item in response
                            if isinstance(item, TensorItem)
                        ]
        return np.stack(vectors)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._embed(texts)

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed([QUERY_PREFIX + text])[0]

    def chat(self, system: str, user: str) -> str:
        # Her soru için yeni oturum: önceki cevaplar yeni cevabı etkilemesin.
        with ChatSession(self._chat) as session:
            session.set_options(
                RequestOptions(search=SearchOptions(temperature=0.0, max_output_tokens=400))
            )
            with Request() as request:
                request.add_item(MessageItem.system(system))
                request.add_item(MessageItem.user(user))
                with session.process_request(request) as response:
                    return "".join(i.text for i in response if isinstance(i, TextItem)).strip()


if __name__ == "__main__":
    for available in get_manager().catalog.list_models():
        print(f"{available.alias:<32} {available.info.task}")
