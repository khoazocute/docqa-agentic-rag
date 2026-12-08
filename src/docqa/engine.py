"""Legal QA engine: ingestion (incremental sync / safe rebuild), hybrid retrieval, cited answers."""

from __future__ import annotations

import logging
import re
import threading
import time
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path

from llama_index.core import VectorStoreIndex
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.llms import LLM
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.retrievers import BaseRetriever
from llama_index.core.schema import BaseNode, Document, MetadataMode, QueryBundle, TextNode

from docqa.config import NOT_FOUND_MESSAGE, SCOPE_NOTE, SUPPORTED_EXTENSIONS, Settings
from docqa.documents import LoadResult, load_directory
from docqa.injection import leaks_instructions, strip_unknown_links
from docqa.legal import (
    LegalReference,
    article_label,
    find_references,
    matches,
    parse_section,
    source_fields,
    specificity,
)
from docqa.prompts import (
    build_qa_prompt,
    excerpt_text,
    extract_citations,
    instruction_texts,
    is_not_found_answer,
    snippet,
)
from docqa.providers import build_embed_model, build_llm
from docqa.ratelimit import QuotaExhaustedError, is_rate_limited, retry_delay
from docqa.retrieval import HybridRetriever, RetrievalResult, RetrievedChunk, build_bm25
from docqa.schemas import (
    DocumentInfo,
    IndexStats,
    LegalArticle,
    QueryResult,
    Source,
    SyncReport,
)
from docqa.storage import IndexStorage
from docqa.structure import build_sections, read_blocks

logger = logging.getLogger(__name__)

UPLOAD_SUBDIR = "uploads"
QUERY_CACHE_SIZE = 512
EMBED_BATCH_SIZE = 32
EMBED_MAX_RETRIES = 6
# Waits longer than this are daily quotas: failing fast beats blocking an upload for hours.
EMBED_MAX_WAIT_S = 120.0
_UNSAFE_FILENAME_CHARS = re.compile(r"[\\/:*?\"<>|\x00-\x1f]")


def _elapsed_ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 1)


# Legal grouping: how many chunks to retrieve per article kept, and how much text per article.
ARTICLE_POOL_FACTOR = 3
MAX_PARTS_PER_ARTICLE = 4
MAX_ARTICLE_CHARS = 3500
# An article up to this long is sent whole (EXPAND_ARTICLES); longer ones keep the matched parts.
EXPANDED_ARTICLE_CHARS = 6000
_LEAD_IN = re.compile(r":\s*$")


def _focused_text(chunk: RetrievedChunk) -> str:
    """Text for the source snippet: the asked point, else the best part without its lead-in."""
    text = max(chunk.parts, key=lambda p: p.score).text if chunk.parts else chunk.text
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    if chunk.point:
        for i, paragraph in enumerate(paragraphs):
            if paragraph.startswith(f"{chunk.point})"):
                return "\n\n".join(paragraphs[i:])
    while len(paragraphs) > 1 and _LEAD_IN.search(paragraphs[0]):
        paragraphs = paragraphs[1:]
    return "\n\n".join(paragraphs) if paragraphs else text


def _section(node: BaseNode) -> str | None:
    return (node.metadata or {}).get("section")


def _source(node: BaseNode) -> str:
    meta = node.metadata or {}
    return meta.get("source") or meta.get("file_name") or "unknown"


def _reading_order(node: BaseNode) -> tuple:
    """Sort key putting chunks back in document order: file, part (section), offset."""
    source, _, part = (node.ref_doc_id or "").rpartition("::")
    return (
        source or node.ref_doc_id or "",
        int(part) if part.isdigit() else 0,
        getattr(node, "start_char_idx", None) or 0,
    )


class DocQAEngine:
    """Thread-safe facade used by the REST API, the CLI and the evaluator.

    The LLM and embedding model are created lazily and can be injected (tests use fakes).
    """

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        llm: LLM | None = None,
        embed_model: BaseEmbedding | None = None,
    ) -> None:
        self.settings = settings or Settings.from_env()
        self._llm = llm
        self._embed_model = embed_model
        self._storage = IndexStorage(self.settings)
        self._lock = threading.RLock()
        self._index: VectorStoreIndex | None = None
        self._retriever: HybridRetriever | None = None
        self._manifest: dict | None = None
        self._auto_synced = False
        self._query_cache: OrderedDict[str, list[float]] = OrderedDict()
        self._cache_lock = threading.Lock()
        self._nodes: list[BaseNode] = []  # every chunk, in reading order
        self._subset_bm25: OrderedDict[tuple, BaseRetriever | None] = OrderedDict()
        self._articles: dict[int, LegalArticle] | None = None

    # ------------------------------------------------------------------ models
    @property
    def llm(self) -> LLM:
        if self._llm is None:
            self._llm = build_llm(self.settings)
        return self._llm

    @property
    def embed_model(self) -> BaseEmbedding:
        if self._embed_model is None:
            self._embed_model = build_embed_model(self.settings)
        return self._embed_model

    def _embed_query(self, text: str) -> list[float]:
        """LRU-cached query embedding: repeated questions cost no API call."""
        key = " ".join(text.split()).lower()
        with self._cache_lock:
            if key in self._query_cache:
                self._query_cache.move_to_end(key)
                return self._query_cache[key]
        embedding = self.embed_model.get_query_embedding(text)
        with self._cache_lock:
            self._query_cache[key] = embedding
            if len(self._query_cache) > QUERY_CACHE_SIZE:
                self._query_cache.popitem(last=False)
        return embedding

    def _load(self) -> LoadResult:
        return load_directory(
            self.settings.data_dir,
            self.settings.min_part_chars,
            chunk_size=self.settings.chunk_size,
        )

    def _split(self, documents: list[Document]) -> list[BaseNode]:
        """Cut article Documents to size. Their boundaries are already article, clause and point
        boundaries, so only a single point longer than CHUNK_SIZE is split further."""
        if not documents:
            return []
        splitter = SentenceSplitter(
            chunk_size=self.settings.chunk_size, chunk_overlap=self.settings.chunk_overlap
        )
        return splitter.get_nodes_from_documents(documents)

    # ------------------------------------------------------------ index state
    def ensure_ready(self) -> SyncReport | None:
        """Load the current index (or build it), and reload when another process changed it.

        Returns the report of the build/sync it had to run, if any.
        """
        with self._lock:
            current = self._storage.current_version()
            if self._index is not None and self._manifest and current == self._manifest["version"]:
                return None

            loaded = self._storage.load(self.embed_model) if current else None
            if loaded is None:
                logger.info("No compatible index found, building a new one")
                self._auto_synced = True
                return self._rebuild_locked()

            self._activate(loaded.index, loaded.manifest)
            if self.settings.auto_sync and not self._auto_synced:
                self._auto_synced = True
                return self._sync_locked()
            return None

    def _activate(self, index: VectorStoreIndex, manifest: dict) -> None:
        self._index = index
        self._manifest = manifest
        self._retriever = HybridRetriever.from_index(index, self.settings, self._embed_query)
        self._nodes = sorted(index.docstore.docs.values(), key=_reading_order)
        self._subset_bm25.clear()
        self._articles = None

    def _invalidate(self) -> None:
        self._index = None
        self._retriever = None
        self._manifest = None
        self._nodes = []
        self._subset_bm25.clear()
        self._articles = None

    def _embed_nodes(self, nodes: list[BaseNode]) -> None:
        """Embed before touching the index, so API failures cannot leave it half-updated."""
        if not nodes:
            return
        texts = [node.get_content(metadata_mode=MetadataMode.EMBED) for node in nodes]
        for node, embedding in zip(nodes, self._embed_texts(texts), strict=True):
            node.embedding = embedding

    def _embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed in batches through the quota-aware path."""
        embeddings: list[list[float]] = []
        for start in range(0, len(texts), EMBED_BATCH_SIZE):
            embeddings.extend(self._embed_batch(texts[start : start + EMBED_BATCH_SIZE]))
        return embeddings

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Embed one batch, waiting out per-minute quota errors instead of failing the ingest.

        Free tiers cap embeddings per minute (e.g. 100/min), so a large document would otherwise
        fail half-way; the wait the provider asks for is honoured, then the batch is retried.
        """
        for attempt in range(EMBED_MAX_RETRIES + 1):
            try:
                return self.embed_model.get_text_embedding_batch(texts)
            except Exception as exc:
                if not is_rate_limited(exc) or attempt == EMBED_MAX_RETRIES:
                    raise
                delay = retry_delay(exc, attempt)
                if delay > EMBED_MAX_WAIT_S:
                    raise QuotaExhaustedError(
                        f"Embedding quota exhausted; the provider asks to wait {delay / 3600:.1f} h"
                    ) from exc
                logger.warning("Embedding rate-limited, retrying in %.0fs", delay)
                self._sleep(delay)
        raise AssertionError("unreachable")

    @staticmethod
    def _sleep(seconds: float) -> None:
        time.sleep(seconds)

    def _chunk_count(self) -> int:
        return len(self._index.docstore.docs) if self._index is not None else 0

    # ---------------------------------------------------------------- ingestion
    def rebuild(self) -> SyncReport:
        """Re-embed everything into a new index version (old version keeps serving until done)."""
        with self._lock:
            return self._rebuild_locked()

    def _rebuild_locked(self) -> SyncReport:
        start = time.perf_counter()
        loaded = self._load()
        documents = loaded.documents
        nodes = self._split(documents)
        self._embed_nodes(nodes)

        context, collection = self._storage.new_storage_context()
        try:
            index = VectorStoreIndex(
                nodes=nodes,
                storage_context=context,
                embed_model=self.embed_model,
                store_nodes_override=True,
                show_progress=False,
            )
            for document in documents:
                context.docstore.set_document_hash(document.id_, document.hash)
            manifest = self._storage.commit(
                index, collection=collection, documents=len(documents), chunks=len(nodes)
            )
        except Exception:
            self._storage.discard_collection(collection)
            raise

        self._activate(index, manifest)
        logger.info(
            "Rebuilt index %s: %d parts, %d chunks", manifest["version"], len(documents), len(nodes)
        )
        return SyncReport(
            mode="rebuild",
            added=sorted({d.metadata["source"] for d in documents}),
            failed=loaded.failed,
            documents=len(documents),
            chunks=len(nodes),
            index_version=manifest["version"],
            duration_ms=_elapsed_ms(start),
        )

    def sync(self) -> SyncReport:
        """Incrementally apply changes in the data folder: only new/changed files are embedded."""
        with self._lock:
            self._auto_synced = True  # this call is the sync; don't run another one on load
            report = self.ensure_ready()
            if report is not None and report.mode == "rebuild":
                return report  # a fresh build already contains every current file
            return self._sync_locked()

    def _sync_locked(self) -> SyncReport:
        start = time.perf_counter()
        index = self._index
        assert index is not None
        docstore = index.docstore

        loaded = self._load()
        documents = loaded.documents
        current: dict[str, Document] = {doc.id_: doc for doc in documents}
        # ref_doc_info only lists source documents (the hash table also contains node ids).
        known_ids = set(index.ref_doc_info.keys())
        failed = set(loaded.failed)

        added = [d for d in documents if d.id_ not in known_ids]
        updated = [
            d
            for d in documents
            if d.id_ in known_ids and docstore.get_document_hash(d.id_) != d.hash
        ]
        # A file that failed to parse keeps its previously indexed version.
        deleted_ids = sorted(
            doc_id
            for doc_id in known_ids - current.keys()
            if doc_id.rsplit("::", 1)[0] not in failed
        )
        unchanged = len(documents) - len(added) - len(updated)

        changed_docs = added + updated
        nodes = self._split(changed_docs)
        try:
            self._embed_nodes(nodes)  # may fail (network/quota): nothing mutated yet
            for doc_id in [d.id_ for d in updated] + deleted_ids:
                index.delete_ref_doc(doc_id, delete_from_docstore=True)
            if nodes:
                index.insert_nodes(nodes)
            for document in changed_docs:
                docstore.set_document_hash(document.id_, document.hash)

            if changed_docs or deleted_ids:
                self._manifest = self._storage.commit(
                    index,
                    collection=(self._manifest or {}).get("collection"),
                    documents=len(documents),
                    chunks=len(docstore.docs),
                )
                self._activate(index, self._manifest)
        except Exception:
            # In-memory index may be partially modified: drop it, the persisted version is intact.
            self._invalidate()
            raise

        def sources(docs: list[Document]) -> list[str]:
            return sorted({d.metadata["source"] for d in docs})

        report = SyncReport(
            mode="sync",
            added=sources(added),
            updated=sources(updated),
            deleted=sorted({doc_id.rsplit("::", 1)[0] for doc_id in deleted_ids}),
            failed=loaded.failed,
            unchanged=unchanged,
            documents=len(documents),
            chunks=len(docstore.docs),
            index_version=(self._manifest or {}).get("version"),
            duration_ms=_elapsed_ms(start),
        )
        if report.changed:
            logger.info("Sync: +%s ~%s -%s", report.added, report.updated, report.deleted)
        return report

    # ------------------------------------------------------------ file management
    def add_file(self, filename: str, content: bytes) -> SyncReport:
        """Save an uploaded file under data/uploads and sync it into the index."""
        name = _UNSAFE_FILENAME_CHARS.sub("_", Path(filename).name).strip(" .")
        if not name or name.startswith("."):
            raise ValueError("Tên file không hợp lệ.")
        if Path(name).suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ValueError(f"Chỉ hỗ trợ các định dạng: {', '.join(SUPPORTED_EXTENSIONS)}")
        max_bytes = self.settings.max_upload_mb * 1024 * 1024
        if len(content) > max_bytes:
            raise ValueError(f"File vượt quá {self.settings.max_upload_mb} MB.")
        if not content:
            raise ValueError("File rỗng.")

        target_dir = self.settings.data_dir / UPLOAD_SUBDIR
        target_dir.mkdir(parents=True, exist_ok=True)
        (target_dir / name).write_bytes(content)
        return self.sync()

    def remove_file(self, source: str) -> SyncReport:
        """Delete a document file (path relative to the data folder) and sync."""
        data_dir = self.settings.data_dir.resolve()
        target = (data_dir / source).resolve()
        if not target.is_relative_to(data_dir) or target == data_dir:
            raise ValueError("Đường dẫn không hợp lệ.")
        if not target.is_file():
            raise FileNotFoundError(source)
        target.unlink()
        return self.sync()

    # ----------------------------------------------------------------- querying
    def retrieve(
        self,
        question: str,
        *,
        mode: str | None = None,
        top_k: int | None = None,
        chapter: int | None = None,
        article: int | None = None,
    ) -> RetrievalResult:
        """Hybrid search, with two additions for legal texts.

        * A question naming an article ("Điều 63 khoản 2 quy định gì?") is answered from that
          article: matching chunks come first, flagged ``exact``; search fills the rest.
        * ``chapter`` / ``article`` restrict the search to part of the text (BM25 over it).
        """
        self.ensure_ready()
        retriever = self._retriever
        if retriever is None:
            return RetrievalResult(chunks=[])
        top_k = top_k or self.settings.top_k

        exact = self._exact_chunks(question, top_k)
        if chapter is not None or article is not None:
            scope = LegalReference(article=article, chapter=chapter)
            pool = [n for n in self._nodes if matches(_section(n), scope)]
            exact = [c for c in exact if matches(c.section, scope)]
            ranked = self._rank_subset(question, pool, top_k, key=("scope", chapter, article))
            result = RetrievalResult(chunks=ranked, best_vector_score=None)
        else:
            result = retriever.search(question, mode=mode, top_k=top_k)
        if not exact:
            return result
        taken = {c.node.node_id for c in exact}
        rest = [c for c in result.chunks if c.node.node_id not in taken]
        # A named article is evidence enough: skip the low-similarity gate.
        return RetrievalResult(chunks=(exact + rest)[:top_k], best_vector_score=None)

    def _rank_subset(
        self, question: str, pool: list[BaseNode], top_k: int, key: tuple
    ) -> list[RetrievedChunk]:
        """Rank a few chunks by BM25; chunks without matching terms follow in reading order."""
        if not pool:
            return []
        if key not in self._subset_bm25:
            self._subset_bm25[key] = build_bm25(pool, len(pool))
            while len(self._subset_bm25) > 64:
                self._subset_bm25.popitem(last=False)
        bm25 = self._subset_bm25[key]
        scores: dict[str, float] = {}
        if bm25 is not None:
            for hit in bm25.retrieve(QueryBundle(query_str=question)):
                if (hit.score or 0) > 0:
                    scores[hit.node.node_id] = float(hit.score)
        order = {n.node_id: i for i, n in enumerate(pool)}
        ranked = sorted(pool, key=lambda n: (-scores.get(n.node_id, 0.0), order[n.node_id]))
        return [
            RetrievedChunk(
                node=n,
                score=round(scores.get(n.node_id, 0.0), 6),
                bm25_score=scores.get(n.node_id),
            )
            for n in ranked[:top_k]
        ]

    def _exact_chunks(self, question: str, top_k: int) -> list[RetrievedChunk]:
        """Chunks of the articles / clauses / points the question names, in reading order."""
        refs = [r for r in find_references(question) if r.article is not None]
        if not refs:
            return []
        per_ref: list[list[RetrievedChunk]] = []
        for ref in refs:
            pool = [n for n in self._nodes if matches(_section(n), ref)]
            best = max((specificity(_section(n), ref) for n in pool), default=0)
            pool = [n for n in pool if specificity(_section(n), ref) == best]
            key = ("ref", ref.article, ref.clause, ref.point)
            ranked = self._rank_subset(question, pool, top_k, key=key)
            for chunk in ranked:
                chunk.point = ref.point
                chunk.whole_article = ref.clause is None and ref.point is None
            per_ref.append(ranked)
        # Round-robin so that "So sánh Điều 33 và Điều 34" gets both articles.
        picked: dict[str, RetrievedChunk] = {}
        for i in range(top_k):
            for ranked in per_ref:
                if i < len(ranked) and len(picked) < top_k:
                    picked.setdefault(ranked[i].node.node_id, ranked[i])
        position = {n.node_id: i for i, n in enumerate(self._nodes)}
        chunks = sorted(picked.values(), key=lambda c: position.get(c.node.node_id, 0))
        for chunk in chunks:
            chunk.exact, chunk.score = True, 1.0
        return chunks

    # ------------------------------------------------------------- legal texts
    def _group_by_article(self, chunks: list[RetrievedChunk], top_k: int) -> list[RetrievedChunk]:
        """Small-to-big: rank by chunk, answer by article.

        Long articles are chunked down to clauses and points, so their chunks crowd the top-k
        (five points of one article instead of five articles). Chunks are grouped by article,
        in order of their best chunk; the top-k articles are kept, each with its matched parts
        merged in reading order. Non-legal chunks stay as they are.
        """
        groups: dict[tuple, list[RetrievedChunk]] = {}
        for chunk in chunks:
            number = parse_section(chunk.section).article
            key = (chunk.source, number) if number is not None else ("node", chunk.node.node_id)
            if key not in groups and len(groups) >= top_k:
                continue
            groups.setdefault(key, []).append(chunk)
        merged = []
        for parts in groups.values():
            whole = self._whole_article(parts) if self.settings.expand_articles else None
            merged.append(self._merge_parts(whole or parts, whole=whole is not None))
        return merged

    def _whole_article(self, parts: list[RetrievedChunk]) -> list[RetrievedChunk] | None:
        """The matched parts followed by the rest of the article, if it is short enough to send
        whole. None when the question named a clause or point, or the article is too long."""
        first = parts[0]
        number = parse_section(first.section).article
        if number is None or not all(p.whole_article for p in parts if p.exact):
            return None
        siblings = [
            n
            for n in self._nodes
            if _source(n) == first.source and parse_section(_section(n)).article == number
        ]
        if sum(len(n.get_content()) for n in siblings) > EXPANDED_ARTICLE_CHARS:
            return None
        have = {p.node.node_id for p in parts}
        return parts + [
            RetrievedChunk(node=n, score=0.0) for n in siblings if n.node_id not in have
        ]

    def _merge_parts(self, parts: list[RetrievedChunk], whole: bool = False) -> RetrievedChunk:
        """One source from several chunks of an article (lead-in sentences shown once)."""
        max_parts = len(parts) if whole else MAX_PARTS_PER_ARTICLE
        max_chars = EXPANDED_ARTICLE_CHARS if whole else MAX_ARTICLE_CHARS
        if any(p.exact for p in parts) and not whole:
            # The question named this article's clause or point: other parts found by search
            # (another clause's "điểm d") would blur the snippet and the citation.
            parts = [p for p in parts if p.exact]
        parts = parts[:max_parts]
        position = {n.node_id: i for i, n in enumerate(self._nodes)}
        while len(parts) > 1:
            ordered = sorted(parts, key=lambda c: position.get(c.node.node_id, 0))
            seen: set[str] = set()
            paragraphs = []
            for part in ordered:
                for paragraph in part.text.split("\n\n"):
                    key = " ".join(paragraph.split())
                    if key and key not in seen:
                        seen.add(key)
                        paragraphs.append(paragraph.strip())
            text = "\n\n".join(paragraphs)
            if len(text) <= max_chars:
                break
            parts = parts[:-1]  # drop the lowest-ranked part
        if len(parts) == 1:
            return parts[0]
        best = parts[0]
        node = TextNode(
            id_=best.node.node_id,
            text=text,
            metadata={**(best.node.metadata or {}), "section": article_label(best.section)},
        )
        return RetrievedChunk(
            node=node,
            score=best.score,
            vector_score=best.vector_score,
            bm25_score=best.bm25_score,
            exact=any(p.exact for p in parts),
            point=next((p.point for p in parts if p.point), None),
            parts=ordered,
        )

    @staticmethod
    def _legal_fields(chunk: RetrievedChunk) -> dict:
        """Source fields for legal texts: article, clauses and points covered, citation."""
        fields = source_fields(chunk.section)
        if not fields:
            return {}
        sections = [parse_section(p.section) for p in chunk.parts] or [parse_section(chunk.section)]
        clauses = list(dict.fromkeys(c for s in sections for c in s.clauses))
        points = list(dict.fromkeys(p for s in sections for p in s.points))
        citation = f"Điều {fields['article']}"
        if len(clauses) == 1:
            citation += f", Khoản {clauses[0]}"
            if chunk.point:
                citation += f", Điểm {chunk.point}"
            elif len(points) == 1:
                citation += f", Điểm {points[0]}"
        fields.update(
            clauses=clauses,
            points=points,
            units=[s.unit for s in sections if s.unit],
            point=chunk.point,
            citation=citation,
        )
        return fields

    def legal_articles(self) -> dict[int, LegalArticle]:
        """Full text of every article of the indexed legal texts, parsed from the source files."""
        self.ensure_ready()
        with self._lock:
            if self._articles is not None:
                return self._articles
            legal_sources = sorted(
                {_source(n) for n in self._nodes if source_fields(_section(n)).get("article")}
            )
            articles: dict[int, LegalArticle] = {}
            data_dir = Path(self.settings.data_dir)
            for source in legal_sources:
                path = data_dir / source
                if not path.is_file():
                    continue
                for section in build_sections(read_blocks(path)) or []:
                    fields = source_fields(section.label)
                    number = fields.get("article")
                    if number is None or number in articles:
                        continue  # first occurrence wins when several laws are indexed
                    parsed = parse_section(section.label)
                    articles[number] = LegalArticle(
                        number=number,
                        title=parsed.article_title,
                        chapter=" ".join([parsed.chapter, parsed.chapter_title]).strip(),
                        group=parsed.group,
                        file=source,
                        text=section.text(),
                    )
            self._articles = dict(sorted(articles.items()))
            return self._articles

    def legal_outline(self) -> list[dict]:
        """Chapters with their articles, for filters and navigation."""
        chapters: dict[str, dict] = {}
        for article in self.legal_articles().values():
            entry = chapters.setdefault(
                article.chapter or "—", {"chapter": article.chapter, "articles": []}
            )
            entry["articles"].append({"number": article.number, "title": article.title})
        return list(chapters.values())

    def _not_found(
        self, reason: str, latency: dict[str, float], answer: str = NOT_FOUND_MESSAGE
    ) -> QueryResult:
        return QueryResult(status="not_found", answer=answer, reason=reason, latency_ms=latency)

    def _missing_article_notes(self, question: str) -> list[str]:
        """A question that names an article the text does not have ("Điều 128" in a 112-article
        law) is told so, instead of being matched to whatever looks similar."""
        numbers = {parse_section(_section(node)).article for node in self._nodes} - {None}
        if not numbers:
            return []
        asked = {r.article for r in find_references(question) if r.article is not None}
        missing = sorted(asked - numbers)
        if not missing:
            return []
        names = ", ".join(f"Điều {n}" for n in missing)
        return [
            f"Văn bản chỉ có Điều {min(numbers)} đến Điều {max(numbers)}; không có {names}. "
            "Nói rõ điều đó và không trích dẫn một điều khác thay cho điều được hỏi."
        ]

    def query(
        self,
        question: str,
        *,
        chapter: int | None = None,
        article: int | None = None,
        top_k: int | None = None,
    ) -> QueryResult:
        question = (question or "").strip()
        if not question:
            raise ValueError("Câu hỏi không được để trống.")

        self.ensure_ready()  # one-off load/sync cost is not part of the query latency
        total_start = time.perf_counter()
        retrieval_start = time.perf_counter()
        top_k = top_k or self.settings.top_k
        group = self.settings.group_by_article
        # Grouping by article needs a wider pool: several chunks often come from one article.
        pool = top_k * ARTICLE_POOL_FACTOR if group else top_k
        result = self.retrieve(question, top_k=pool, chapter=chapter, article=article)
        if group and any(parse_section(c.section).is_legal for c in result.chunks):
            result.chunks = self._group_by_article(result.chunks, top_k)
        else:
            result.chunks = result.chunks[:top_k]
        latency = {"retrieval": _elapsed_ms(retrieval_start)}

        if not result.chunks:
            latency["total"] = _elapsed_ms(total_start)
            return self._not_found("no_documents_matched", latency)

        notes = self._missing_article_notes(question)

        # Cheap pre-filter: if even the best semantic match is weak, skip the LLM call. A question
        # that names an article the text lacks still goes to the LLM, which has a note to explain.
        mode = self.settings.retrieval_mode
        if (
            mode != "bm25"
            and not notes
            and result.best_vector_score is not None
            and result.best_vector_score < self.settings.min_similarity
        ):
            latency["total"] = _elapsed_ms(total_start)
            return self._not_found("low_similarity", latency, f"{NOT_FOUND_MESSAGE} {SCOPE_NOTE}")

        generation_start = time.perf_counter()
        defense = self.settings.injection_defense
        prompt = build_qa_prompt(question, result.chunks, defense=defense, notes=notes)
        answer = self.llm.complete(prompt).text.strip()
        latency["generation"] = _elapsed_ms(generation_start)
        latency["total"] = _elapsed_ms(total_start)

        if not answer or is_not_found_answer(answer):
            # Keep the model's reason for refusing: "outside the Land Law", "no Điều 128".
            return self._not_found("answer_not_in_context", latency, answer or NOT_FOUND_MESSAGE)
        if defense != "off":
            visible = [excerpt_text(c, defense) for c in result.chunks]
            answer, _ = strip_unknown_links(answer, visible)
            if leaks_instructions(answer, instruction_texts()):
                logger.warning("Answer withheld: it reproduces the system instructions")
                return self._not_found("injection_guard", latency)

        cited = extract_citations(answer, max_id=len(result.chunks))
        sources = [
            Source(
                id=number,
                file=chunk.source,
                page=chunk.page,
                section=chunk.section,
                score=chunk.score,
                vector_score=round(chunk.vector_score, 4)
                if chunk.vector_score is not None
                else None,
                bm25_score=round(chunk.bm25_score, 4) if chunk.bm25_score is not None else None,
                cited=number in cited,
                snippet=snippet(_focused_text(chunk)),
                exact=chunk.exact,
                **self._legal_fields(chunk),
            )
            for number, chunk in enumerate(result.chunks, start=1)
        ]
        return QueryResult(status="ok", answer=answer, sources=sources, latency_ms=latency)

    # -------------------------------------------------------------------- info
    def list_documents(self) -> list[DocumentInfo]:
        self.ensure_ready()
        assert self._index is not None
        grouped: dict[str, DocumentInfo] = {}
        for ref_id, info in self._index.ref_doc_info.items():
            source = (info.metadata or {}).get("source") or ref_id.rsplit("::", 1)[0]
            entry = grouped.setdefault(source, DocumentInfo(source=source, parts=0, chunks=0))
            entry.parts += 1
            entry.chunks += len(info.node_ids)
        return sorted(grouped.values(), key=lambda d: d.source)

    def stats(self) -> IndexStats:
        self.ensure_ready()
        manifest = self._manifest or {}
        return IndexStats(
            index_version=manifest.get("version"),
            created_at=manifest.get("created_at"),
            documents=len(self.list_documents()),
            chunks=self._chunk_count(),
            retrieval_mode=self.settings.retrieval_mode,
            vector_store=self.settings.vector_store,
            embed_model=f"{self.settings.embed_provider}/{self.settings.embed_model}",
            llm_model=f"{self.settings.llm_provider}/{self.settings.llm_model}",
        )


@lru_cache(maxsize=1)
def get_engine() -> DocQAEngine:
    """Process-wide engine shared by the API and the CLI."""
    return DocQAEngine()
