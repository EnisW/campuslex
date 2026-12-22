"""Embedding and chat models running on this machine with Foundry Local.

List the available models with: python -m campuslex.models
"""

import os
from collections.abc import Iterable
from typing import Protocol

import numpy as np
from foundry_local_sdk import (
    ChatSession,
    Configuration,
    EmbeddingsSession,
    FoundryLocalException,
    FoundryLocalManager,
    Item,
    MessageItem,
    Request,
    RequestOptions,
    SearchOptions,
    TensorItem,
    TextItem,
    TextItemType,
)

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "qwen3-embedding-0.6b")
CHAT_MODEL = os.getenv("CHAT_MODEL", "qwen2.5-7b")
BATCH_SIZE = 16

# Qwen3 embedding models recommend prefixing queries with a task description.
QUERY_PREFIX = "Instruct: Find the regulation article that answers the question\nQuery: "


class Backend(Protocol):
    def embed_documents(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...

    def chat(self, system: str, user: str) -> str: ...


def get_manager() -> FoundryLocalManager:
    if FoundryLocalManager.instance is None:
        FoundryLocalManager.initialize(Configuration(app_name="campuslex"))
        try:
            # WebGPU works across GPU vendors without extra installation.
            FoundryLocalManager.instance.download_and_register_eps(["WebGpuExecutionProvider"])
        except FoundryLocalException as error:
            print(f"GPU support is unavailable, falling back to CPU: {error}")
    return FoundryLocalManager.instance


def response_text(items: Iterable[Item]) -> str:
    """An answer can arrive as plain text or as a message made of text parts."""
    parts = []
    for item in items:
        parts += item.parts if isinstance(item, MessageItem) else [item]
    return "".join(
        part.text
        for part in parts
        if isinstance(part, TextItem) and part.type != TextItemType.REASONING
    ).strip()


class FoundryBackend:
    def __init__(self, chat_model: str = CHAT_MODEL):
        self._embedding = self._load(EMBEDDING_MODEL)
        self._chat = self._load(chat_model)

    def use_chat_model(self, alias: str) -> None:
        self._chat.unload()
        self._chat = self._load(alias)

    @staticmethod
    def _load(alias: str):
        model = get_manager().catalog.get_model(alias)
        if model is None:
            raise RuntimeError(
                f"'{alias}' was not found. List the models with: python -m campuslex.models"
            )
        if not model.is_cached:
            print(f"{alias} is downloading...", flush=True)
            model.download()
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
        # Use a new session per question so earlier answers cannot affect this one.
        with ChatSession(self._chat) as session:
            session.set_options(
                RequestOptions(search=SearchOptions(temperature=0.0, max_output_tokens=400))
            )
            with Request() as request:
                request.add_item(MessageItem.system(system))
                request.add_item(MessageItem.user(user))
                with session.process_request(request) as response:
                    text = response_text(response)
        if not text:
            raise RuntimeError("The model returned an empty answer.")
        return text


if __name__ == "__main__":
    for available in get_manager().catalog.list_models():
        print(f"{available.alias:<32} {available.info.task}")
