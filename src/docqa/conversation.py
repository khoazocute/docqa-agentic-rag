"""Multi-turn RAG: rewrite the follow-up, answer it statelessly, remember the turn.

The engine's ``query`` stays stateless. This layer only decides *what* to ask it, and keeps the
session: the history goes to the question rewriter, never into the answer prompt.
"""

from __future__ import annotations

import logging

from docqa.engine import DocQAEngine
from docqa.memory import (
    ConversationStore,
    Session,
    Turn,
    focus_after_turn,
    resolve_question,
)
from docqa.schemas import ConversationHistory, ConversationResult, ConversationTurn

logger = logging.getLogger(__name__)


class ConversationService:
    def __init__(self, engine: DocQAEngine, store: ConversationStore | None = None) -> None:
        self.engine = engine
        settings = engine.settings
        self.store = store or ConversationStore(
            settings.storage_dir / "conversations.sqlite", ttl_hours=settings.session_ttl_hours
        )

    # ----------------------------------------------------------------- rewriting
    def standalone(self, question: str, session: Session) -> tuple[str, str]:
        """(standalone question, how it was obtained: "none" | "rule" | "llm")."""
        settings = self.engine.settings
        return resolve_question(
            question,
            session.focus,
            session.turns,
            llm=self.engine.llm if settings.memory_llm_rewrite else None,
            window=settings.memory_turns,
        )

    # -------------------------------------------------------------------- asking
    def ask(
        self,
        message: str,
        session_id: str | None = None,
        *,
        chapter: int | None = None,
        article: int | None = None,
        top_k: int | None = None,
    ) -> ConversationResult:
        message = (message or "").strip()
        if not message:
            raise ValueError("Câu hỏi không được để trống.")
        session = self.store.get(session_id) or self.store.create()

        standalone, how = self.standalone(message, session)
        result = self.engine.query(standalone, chapter=chapter, article=article, top_k=top_k)

        evidence = [s.section for s in result.sources if s.cited] if result.status == "ok" else []
        focus = focus_after_turn(standalone, evidence, session.focus)
        citations = [s.citation or s.file for s in result.sources if s.cited]
        self.store.append(
            session,
            Turn(message, standalone, how, result.answer, result.status, citations),
            focus,
        )
        return ConversationResult(
            **result.model_dump(),
            session_id=session.id,
            question=message,
            standalone_question=standalone,
            rewrite=how,
            focus=focus.label() or None,
        )

    def history(self, session_id: str) -> ConversationHistory | None:
        session = self.store.get(session_id)
        if session is None:
            return None
        return ConversationHistory(
            session_id=session.id,
            focus=session.focus.label() or None,
            turns=[
                ConversationTurn(
                    question=t.question,
                    standalone_question=t.standalone,
                    rewrite=t.rewrite,
                    answer=t.answer,
                    status=t.status,
                    citations=t.citations,
                )
                for t in session.turns
            ],
        )

    def forget(self, session_id: str) -> bool:
        return self.store.delete(session_id)
