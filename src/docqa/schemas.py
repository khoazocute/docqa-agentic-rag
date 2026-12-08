"""Public data contracts shared by the engine, API and evaluation."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

QueryStatus = Literal["ok", "not_found", "error"]


class Source(BaseModel):
    id: int = Field(description="Citation number used in the answer, e.g. [1].")
    file: str
    page: str | None = None
    section: str | None = Field(
        default=None,
        description="Heading path of the chunk, e.g. 'Chương III … > Điều 63. … > Khoản 2'.",
    )
    score: float = Field(description="Final ranking score (RRF in hybrid mode).")
    vector_score: float | None = None
    bm25_score: float | None = None
    cited: bool = False
    snippet: str
    exact: bool = Field(
        default=False, description="Retrieved because the question named it (e.g. 'Điều 63')."
    )
    # Parsed from ``section`` (empty for parts outside articles, e.g. the preamble).
    article: int | None = None
    article_title: str | None = None
    chapter: str | None = None
    clauses: list[str] = Field(default_factory=list)
    points: list[str] = Field(default_factory=list)
    units: list[str] = Field(
        default_factory=list,
        description="Parts of the article in this source, e.g. ['Khoản 1 (điểm a–d)', 'Khoản 3'].",
    )
    point: str | None = Field(default=None, description="The point the question asked for.")
    citation: str | None = Field(default=None, description="e.g. 'Điều 63, Khoản 2'.")


class LegalArticle(BaseModel):
    number: int
    title: str
    chapter: str = ""
    group: str = ""
    file: str
    text: str = ""


class QueryResult(BaseModel):
    status: QueryStatus
    answer: str
    sources: list[Source] = Field(default_factory=list)
    reason: str | None = Field(default=None, description="Why the status is not 'ok'.")
    latency_ms: dict[str, float] = Field(default_factory=dict)


class ConversationResult(QueryResult):
    """A /query answer within a conversation: the follow-up is rewritten before retrieval."""

    session_id: str
    question: str = Field(description="The message as the user wrote it.")
    standalone_question: str = Field(description="What was actually retrieved and answered.")
    rewrite: Literal["none", "rule", "llm"] = "none"
    focus: str | None = Field(default=None, description="What the conversation is about now.")


class ConversationTurn(BaseModel):
    question: str
    standalone_question: str
    rewrite: str
    answer: str
    status: str
    citations: list[str] = Field(default_factory=list)


class ConversationHistory(BaseModel):
    session_id: str
    focus: str | None = None
    turns: list[ConversationTurn] = Field(default_factory=list)


class SyncReport(BaseModel):
    mode: Literal["sync", "rebuild"]
    added: list[str] = Field(default_factory=list)
    updated: list[str] = Field(default_factory=list)
    deleted: list[str] = Field(default_factory=list)
    failed: list[str] = Field(
        default_factory=list, description="Files that could not be parsed or are not legal texts."
    )
    unchanged: int = 0
    documents: int = 0
    chunks: int = 0
    index_version: str | None = None
    duration_ms: float = 0.0

    @property
    def changed(self) -> bool:
        return bool(self.added or self.updated or self.deleted)


class DocumentInfo(BaseModel):
    source: str
    parts: int
    chunks: int


class IndexStats(BaseModel):
    index_version: str | None
    created_at: str | None
    documents: int
    chunks: int
    retrieval_mode: str
    vector_store: str
    embed_model: str
    llm_model: str
