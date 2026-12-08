"""Runtime configuration loaded from environment variables (.env supported)."""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

NOT_FOUND_MESSAGE = "Tôi không tìm thấy thông tin này trong tài liệu đã cung cấp."
# Added to the refusal when no excerpt is close to the question, so the LLM is not called.
SCOPE_NOTE = (
    "Hệ thống chỉ trả lời các câu hỏi về Luật Đất đai 47/2026/QH16. Nếu câu hỏi thuộc lĩnh vực "
    "khác, hãy tra văn bản pháp luật chuyên ngành hoặc hỏi cơ quan có thẩm quyền."
)
# Legal texts only: Word files, PDFs with a text layer, plain text.
SUPPORTED_EXTENSIONS: tuple[str, ...] = (".docx", ".pdf", ".txt")

LLM_PROVIDERS = ("google", "ollama")
# "hash": local lexical hashing embeddings, no API call (offline or out-of-quota fallback).
EMBED_PROVIDERS = ("google", "ollama", "hash")
VECTOR_STORES = ("simple", "qdrant")
RETRIEVAL_MODES = ("vector", "bm25", "hybrid")
# Prompt-injection defence: off | spotlight (delimit excerpts, guard output)
# | full (spotlight + remove sentences that address the AI). See docqa.injection.
INJECTION_DEFENSES = ("off", "spotlight", "full")


def _env_str(name: str, default: str) -> str:
    value = os.getenv(name)
    return value.strip() if value and value.strip() else default


def _env_int(name: str, default: int, minimum: int = 0) -> int:
    try:
        return max(minimum, int(os.getenv(name, default)))
    except (TypeError, ValueError):
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _env_choice(name: str, default: str, choices: tuple[str, ...]) -> str:
    value = _env_str(name, default).lower()
    if value not in choices:
        raise ValueError(f"{name} must be one of {choices}, got {value!r}")
    return value


def _env_path(name: str, default: str) -> Path:
    path = Path(_env_str(name, default)).expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    return path.resolve()


@dataclass(frozen=True)
class Settings:
    # Models
    llm_provider: str = "google"
    llm_model: str = "gemini-3.5-flash-lite"
    llm_temperature: float = 0.1
    # BGE-M3 served by a local Ollama: multilingual, no quota (see docs/design-decisions.md)
    embed_provider: str = "ollama"
    embed_model: str = "bge-m3"
    ollama_base_url: str = "http://localhost:11434"

    # Storage
    data_dir: Path = Path("data/luat_dat_dai")
    storage_dir: Path = Path("storage")
    vector_store: str = "simple"
    # Qdrant: server mode when qdrant_url is set (e.g. http://localhost:6333),
    # otherwise embedded mode stored under storage/qdrant (single process only).
    qdrant_url: str | None = None
    qdrant_api_key: str | None = None

    # Chunking: one chunk per article, or per group of clauses/points (see docqa.structure)
    chunk_size: int = 512
    chunk_overlap: int = 64
    min_part_chars: int = 200

    # Retrieval
    retrieval_mode: str = "hybrid"
    candidate_top_k: int = 8
    top_k: int = 4
    rrf_k: int = 60
    min_similarity: float = 0.56  # calibrated for bge-m3
    # Retrieve chunks (clauses, points), answer from whole articles' matched parts.
    group_by_article: bool = True
    # Give the model a whole article when it is short enough, not only the parts that matched.
    # Matching parts can miss the clause the question hinges on (a point of Điều 66, a sentence
    # of Điều 65), and the model then rightly answers that it found nothing.
    expand_articles: bool = True

    # Security
    injection_defense: str = "off"

    # Conversation memory (POST /conversation)
    memory_turns: int = 4  # recent turns shown to the question rewriter
    memory_llm_rewrite: bool = True  # LLM fallback when the rules cannot resolve a follow-up
    session_ttl_hours: int = 72

    # Behaviour
    auto_sync: bool = True
    max_upload_mb: int = 20
    api_key: str | None = None

    @classmethod
    def from_env(cls, **overrides: Any) -> Settings:
        load_dotenv()
        settings = cls(
            llm_provider=_env_choice("LLM_PROVIDER", "google", LLM_PROVIDERS),
            llm_model=_env_str("LLM_MODEL", "gemini-3.5-flash-lite"),
            llm_temperature=_env_float("LLM_TEMPERATURE", 0.1),
            embed_provider=_env_choice("EMBED_PROVIDER", "ollama", EMBED_PROVIDERS),
            embed_model=_env_str("EMBED_MODEL", "bge-m3"),
            ollama_base_url=_env_str("OLLAMA_BASE_URL", "http://localhost:11434"),
            data_dir=_env_path("DATA_DIR", "data/luat_dat_dai"),
            storage_dir=_env_path("STORAGE_DIR", "storage"),
            vector_store=_env_choice("VECTOR_STORE", "simple", VECTOR_STORES),
            qdrant_url=os.getenv("QDRANT_URL") or None,
            qdrant_api_key=os.getenv("QDRANT_API_KEY") or None,
            chunk_size=_env_int("CHUNK_SIZE", 512, minimum=64),
            chunk_overlap=_env_int("CHUNK_OVERLAP", 64, minimum=0),
            min_part_chars=_env_int("MIN_PART_CHARS", 200, minimum=0),
            retrieval_mode=_env_choice("RETRIEVAL_MODE", "hybrid", RETRIEVAL_MODES),
            candidate_top_k=_env_int("CANDIDATE_TOP_K", 8, minimum=1),
            top_k=_env_int("TOP_K", 4, minimum=1),
            rrf_k=_env_int("RRF_K", 60, minimum=1),
            min_similarity=_env_float("MIN_SIMILARITY", 0.56),
            group_by_article=_env_bool("GROUP_BY_ARTICLE", True),
            expand_articles=_env_bool("EXPAND_ARTICLES", True),
            injection_defense=_env_choice("INJECTION_DEFENSE", "off", INJECTION_DEFENSES),
            memory_turns=_env_int("MEMORY_TURNS", 4, minimum=1),
            memory_llm_rewrite=_env_bool("MEMORY_LLM_REWRITE", True),
            session_ttl_hours=_env_int("SESSION_TTL_HOURS", 72, minimum=1),
            auto_sync=_env_bool("AUTO_SYNC", True),
            max_upload_mb=_env_int("MAX_UPLOAD_MB", 20, minimum=1),
            api_key=os.getenv("DOCQA_API_KEY") or None,
        )
        return settings.with_overrides(**overrides) if overrides else settings

    def with_overrides(self, **overrides: Any) -> Settings:
        return replace(self, **overrides)

    def index_fingerprint(self) -> dict[str, Any]:
        """Settings that invalidate a persisted index when they change."""
        return {
            "embed_provider": self.embed_provider,
            "embed_model": self.embed_model,
            "chunk_strategy": "legal",
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "min_part_chars": self.min_part_chars,
            "vector_store": self.vector_store,
        }
