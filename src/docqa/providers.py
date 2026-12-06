"""Factories for the LLM and embedding model (Google GenAI or local Ollama)."""

from __future__ import annotations

from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.llms import LLM

from docqa.config import Settings


def build_llm(settings: Settings) -> LLM:
    if settings.llm_provider == "google":
        from llama_index.llms.google_genai import GoogleGenAI

        return GoogleGenAI(model=settings.llm_model, temperature=settings.llm_temperature)

    if settings.llm_provider == "ollama":
        try:
            from llama_index.llms.ollama import Ollama
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError("Install the 'ollama' extra: pip install -e .[ollama]") from exc

        return Ollama(
            model=settings.llm_model,
            base_url=settings.ollama_base_url,
            temperature=settings.llm_temperature,
            request_timeout=180.0,
        )

    raise ValueError(f"Unsupported LLM provider: {settings.llm_provider}")


def build_embed_model(settings: Settings) -> BaseEmbedding:
    if settings.embed_provider == "google":
        from llama_index.embeddings.google_genai import GoogleGenAIEmbedding

        return GoogleGenAIEmbedding(model_name=settings.embed_model)

    if settings.embed_provider == "ollama":
        try:
            from llama_index.embeddings.ollama import OllamaEmbedding
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError("Install the 'ollama' extra: pip install -e .[ollama]") from exc

        return OllamaEmbedding(model_name=settings.embed_model, base_url=settings.ollama_base_url)

    if settings.embed_provider == "hash":
        return HashingEmbedding()

    raise ValueError(f"Unsupported embedding provider: {settings.embed_provider}")


class HashingEmbedding(BaseEmbedding):
    """Local lexical embeddings: hashed unigrams and bigrams, no network, no quota.

    A fallback for when the embedding API is unavailable (offline, daily quota exhausted). It
    captures word overlap only, so it is roughly a second lexical retriever next to BM25:
    questions phrased like the documents work, paraphrases ("sổ đỏ" for "giấy chứng nhận") do
    not. Scores are on a different scale from neural embeddings, so MIN_SIMILARITY must be
    recalibrated (near 0) when using it. Changing to or from it rebuilds the index.
    """

    dimensions: int = 2048

    @classmethod
    def class_name(cls) -> str:
        return "HashingEmbedding"

    def _vector(self, text: str) -> list[float]:
        import math
        import re
        import unicodedata
        import zlib

        words = re.findall(r"\w+", unicodedata.normalize("NFC", text).lower())
        features = words + [f"{a}_{b}" for a, b in zip(words, words[1:], strict=False)]
        vector = [0.0] * self.dimensions
        for feature in features:
            digest = zlib.crc32(feature.encode("utf-8"))
            vector[digest % self.dimensions] += 1.0 if digest & 1 << 31 else -1.0
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]

    def _get_text_embedding(self, text: str) -> list[float]:
        return self._vector(text)

    def _get_query_embedding(self, query: str) -> list[float]:
        return self._vector(query)

    async def _aget_text_embedding(self, text: str) -> list[float]:
        return self._vector(text)

    async def _aget_query_embedding(self, query: str) -> list[float]:
        return self._vector(query)
