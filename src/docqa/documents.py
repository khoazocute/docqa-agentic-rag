"""Load legal texts into LlamaIndex Documents with stable, content-based identity."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

from llama_index.core.schema import Document

from docqa.config import SUPPORTED_EXTENSIONS
from docqa.structure import structured_documents

logger = logging.getLogger(__name__)

# file_name and section (heading path) help retrieval; the rest is bookkeeping.
EXCLUDED_EMBED_KEYS = ["source", "page_label"]
EXCLUDED_LLM_KEYS = ["source", "file_name", "page_label"]
DEFAULT_MIN_PART_CHARS = 200


@dataclass
class LoadResult:
    documents: list[Document] = field(default_factory=list)
    # Relative paths that could not be parsed or are not legal texts.
    failed: list[str] = field(default_factory=list)


def discover_files(data_dir: Path) -> list[Path]:
    """Return supported files under ``data_dir``, skipping hidden and temporary files."""
    if not data_dir.exists():
        return []
    files = []
    for path in data_dir.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        relative = path.relative_to(data_dir)
        if any(part.startswith((".", "~$")) for part in relative.parts):
            continue
        files.append(path)
    return sorted(files)


def load_directory(
    data_dir: Path, min_part_chars: int = DEFAULT_MIN_PART_CHARS, chunk_size: int = 512
) -> LoadResult:
    """Load every legal text: one Document per article, or per group of clauses or points.

    Each Document gets the id ``<relative/path>::<part index>`` so re-ingesting the same folder
    yields the same ids, which is what incremental sync relies on. A file that cannot be parsed,
    or is not a legal text, is reported in ``failed`` instead of aborting the whole ingestion.
    """
    data_dir = data_dir.resolve()
    result = LoadResult()
    for file_path in discover_files(data_dir):
        source = file_path.relative_to(data_dir).as_posix()
        try:
            documents = structured_documents(
                file_path,
                source,
                min_part_chars,
                EXCLUDED_EMBED_KEYS,
                EXCLUDED_LLM_KEYS,
                chunk_tokens=chunk_size,
            )
        except Exception as exc:
            logger.warning("Skipping %s: %s", source, exc)
            result.failed.append(source)
            continue
        if not documents:
            logger.warning("Skipping %s: not a legal text (no 'Điều N.' articles found)", source)
            result.failed.append(source)
            continue
        result.documents.extend(documents)
    logger.info(
        "Loaded %d document parts (%d files skipped)", len(result.documents), len(result.failed)
    )
    return result
