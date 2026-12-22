"""Testlerde gerçek model yerine kullanılan, kelime eşleşmesine dayalı sahte model."""

import re
import zlib

import numpy as np


class FakeBackend:
    def __init__(self, reply: str = "Örnek cevap."):
        self.reply = reply
        self.prompts: list[str] = []

    def embed_query(self, text: str) -> np.ndarray:
        vector = np.zeros(512, dtype=np.float32)
        for word in re.findall(r"\w+", text.lower()):
            vector[zlib.crc32(word[:5].encode()) % 512] += 1
        return vector

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.stack([self.embed_query(text) for text in texts])

    def chat(self, system: str, user: str) -> str:
        self.prompts.append(user)
        return self.reply
