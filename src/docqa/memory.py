"""Conversation memory for multi-turn RAG: follow-up rewriting, focus state, SQLite sessions.

A follow-up such as "còn khoản 2 thì sao?" cannot be retrieved on its own. Before retrieval it is
rewritten into a standalone question ("Khoản 2 Điều 63 quy định gì?") in two stages:

1. Rules, using the conversation's *focus*: the article / clause the conversation is about. They
   resolve bare references ("khoản 2", "điểm b", "điều này", "khoản đó") deterministically, at no
   cost, and cover the most common legal follow-ups.
2. An LLM rewrite, only when the question still depends on context ("trường hợp đó có được bồi
   thường không?") and there is history. It sees recent turns, a list of older questions and the
   focus, and must return a question, not an answer.

History is used only to understand the question. Answers are generated from retrieved excerpts
and the standalone question alone, so a wrong earlier answer can never become evidence.
"""

from __future__ import annotations

import json
import logging
import re
import sqlite3
import threading
import time
import unicodedata
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

from llama_index.core import PromptTemplate

from docqa.legal import LegalReference, find_references, parse_section

logger = logging.getLogger(__name__)


# ----------------------------------------------------------------------------- focus
@dataclass
class Focus:
    """The legal location the conversation is about (what "khoản 2" or "điều này" refers to)."""

    article: int | None = None
    clause: str | None = None

    def __bool__(self) -> bool:
        return self.article is not None

    def label(self) -> str:
        if self.article is None:
            return ""
        return f"Khoản {self.clause} Điều {self.article}" if self.clause else f"Điều {self.article}"


def focus_after_turn(standalone: str, sections: list[str | None], previous: Focus) -> Focus:
    """New focus: the first article named in the question, else the main evidence's article.

    ``sections`` are the section labels of the evidence, most important first (the cited
    sources of an answer, or the top retrieved chunk).
    """
    for ref in find_references(standalone):
        if ref.article is not None:
            return Focus(ref.article, ref.clause)
    for label in sections:
        section = parse_section(label)
        if section.article is not None:
            clause = section.clauses[0] if len(section.clauses) == 1 else None
            return Focus(section.article, clause)
    return previous


# ----------------------------------------------------------------------------- rule rewriting
_WORD = r"(?<![\w])"  # word start that also works next to Vietnamese letters
_ANAPHORA = r"(?:này|đó|ấy|trên|nói\s+trên|vừa\s+rồi|vừa\s+nêu|đấy)(?![\w])"
_ARTICLE_ANAPHORA = re.compile(_WORD + r"điều\s+" + _ANAPHORA, re.IGNORECASE)
_CLAUSE_ANAPHORA = re.compile(_WORD + r"khoản\s+" + _ANAPHORA, re.IGNORECASE)
_POINT_CLAUSE = re.compile(_WORD + r"điểm\s+([a-zđ])\s*,?\s*khoản\s+(\d+[a-zđ]?)(?![\w])", re.I)
_CLAUSE = re.compile(_WORD + r"khoản\s+(\d+[a-zđ]?)(?![\w])", re.IGNORECASE)
_POINT = re.compile(_WORD + r"điểm\s+([a-zđ])(?![\w])", re.IGNORECASE)
# Words that carry no content in a follow-up: "còn khoản 2 thì sao?" is only a reference.
_FILLER = {
    "còn", "thì", "sao", "thế", "nào", "nữa", "vậy", "như", "nói", "gì", "quy", "định", "về",
    "ạ", "nhé", "nhỉ", "ơi", "xem", "cho", "tôi", "mình", "hỏi", "với", "của", "và", "là",
    "được", "có", "không", "đâu", "luôn", "tiếp", "giải", "thích", "nội", "dung", "cụ", "thể",
}  # fmt: skip
# Signs that a question leans on earlier turns.
_DEPENDENT = re.compile(
    r"(?<![\w])(?:nó|đó|ấy|đấy|vậy|thế|trên|kia|còn|họ|này)(?![\w])", re.IGNORECASE
)
_SELF_CONTAINED_THIS = re.compile(r"(?<![\w])(?:luật|bộ\s+luật)\s+này(?![\w])", re.IGNORECASE)


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text).strip()


def _has_article(text: str) -> bool:
    return any(r.article is not None for r in find_references(text))


def _content_words(text: str, spans: list[tuple[int, int]]) -> list[str]:
    for start, end in sorted(spans, reverse=True):
        text = text[:start] + " " + text[end:]
    words = re.findall(r"\w+", text.lower())
    return [w for w in words if w not in _FILLER and not w.isdigit() and len(w) > 1]


def rewrite_with_rules(question: str, focus: Focus) -> str | None:
    """Resolve references to the focus; None when there is nothing to resolve.

    "còn khoản 2 thì sao?" -> "Khoản 2 Điều 63 quy định gì?"
    "điểm b khoản 2 nói gì" (focus Điều 63) -> "Điểm b khoản 2 Điều 63 quy định gì?"
    "khoản 3 điều này có gì đáng chú ý" -> "khoản 3 Điều 81 có gì đáng chú ý"
    """
    text = _nfc(question)
    if _has_article(text):
        # "còn Điều 64 thì sao?" names its article but asks nothing specific.
        refs = [r for r in find_references(text) if r.article is not None]
        if len(refs) == 1 and _is_bare_reference(text):
            plain = _reference_text(refs[0]) + " quy định gì?"
            return plain if plain.lower() != text.lower() else None
        return None
    if not focus:
        return None

    article = f"Điều {focus.article}"
    clause = f"khoản {focus.clause} {article}" if focus.clause else article
    rewritten = _ARTICLE_ANAPHORA.sub(article, text)
    rewritten = _CLAUSE_ANAPHORA.sub(clause, rewritten)
    ref = None
    if not _has_article(rewritten):
        if (m := _POINT_CLAUSE.search(rewritten)) or (m := _CLAUSE.search(rewritten)):
            ref = f"{m.group(0)} {article}"
        elif (m := _POINT.search(rewritten)) and focus.clause:
            ref = f"{m.group(0)} khoản {focus.clause} {article}"
        elif m:
            ref = f"{m.group(0)} {article}"
        else:
            return None
        rewritten = rewritten[: m.start()] + ref + rewritten[m.end() :]

    if rewritten == text:
        return None
    # A bare reference ("còn khoản 2 thì sao?") becomes a plain question about that text.
    if _is_bare_reference(rewritten):
        refs = [r for r in find_references(rewritten) if r.article is not None]
        # Prefer the reference built above: "điểm c Điều 65" has no clause, and the parser
        # only recognises points together with their clause.
        plain = " ".join(ref.split()) if ref else (_reference_text(refs[0]) if refs else "")
        if plain:
            return plain[0].upper() + plain[1:] + " quy định gì?"
    return rewritten[0].upper() + rewritten[1:]


def _reference_text(ref: LegalReference) -> str:
    """ "Điểm b khoản 2 Điều 63", "Khoản 2 Điều 63" or "Điều 63"."""
    parts = [f"điểm {ref.point}"] if ref.point else []
    if ref.clause:
        parts.append(f"khoản {ref.clause}")
    parts.append(f"Điều {ref.article}")
    text = " ".join(parts)
    return text[0].upper() + text[1:]


def _is_bare_reference(text: str) -> bool:
    spans = [m.span() for m in re.finditer(r"(?:điểm|khoản|điều)\s+\w+", text, re.I)]
    return not _content_words(text, spans)


def depends_on_context(question: str) -> bool:
    """Heuristic: does the question need earlier turns to be understood?"""
    text = _SELF_CONTAINED_THIS.sub(" ", _nfc(question))
    return bool(_DEPENDENT.search(text)) or len(re.findall(r"\w+", text)) <= 3


# ----------------------------------------------------------------------------- LLM rewriting
CONDENSE_PROMPT = PromptTemplate(
    "Bạn viết lại câu hỏi cuối cùng của người dùng thành MỘT câu hỏi độc lập, hiểu được mà "
    "không cần đọc hội thoại trước.\n"
    "Quy tắc:\n"
    "- Thay các từ như 'nó', 'đó', 'trường hợp này', 'còn ... thì sao' bằng nội dung cụ thể "
    "trong hội thoại.\n"
    "- Giữ nguyên số điều, khoản, điểm và thuật ngữ pháp lý mà người dùng đã viết. Chỉ thêm "
    "số điều, khoản khi câu hỏi cuối nhắc tới chúng (ví dụ 'khoản đó', 'điều này'); nếu "
    "người dùng hỏi sang khía cạnh khác thì KHÔNG gắn số điều, khoản đang nói.\n"
    "- KHÔNG trả lời câu hỏi, KHÔNG thêm thông tin mới.\n"
    "- Nếu câu hỏi đã độc lập thì chép lại nguyên văn.\n"
    "- Chỉ trả về câu hỏi, trên một dòng.\n\n"
    "{earlier}"
    "{focus}"
    "Hội thoại gần đây:\n{history}\n\n"
    "Câu hỏi cuối: {question}\n"
    "Câu hỏi độc lập:"
)
_CITATION_TAGS = re.compile(
    r"\[(?:#?[0-9a-fA-F]{6,32}|\d{1,2}(?::\s*(?:\d+[a-zđ]?(?:\.\s*[a-zđ]\d?)?|[a-zđ]\d?))?)\]"
)
MAX_REWRITE_CHARS = 400


def build_condense_prompt(question: str, turns: list[Turn], focus: Focus, window: int) -> str:
    recent, older = turns[-window:], turns[:-window]
    history = "\n".join(
        f"Người dùng: {t.standalone or t.question}\n"
        f"Trợ lý: {_shorten(_CITATION_TAGS.sub('', t.answer), 300)}"
        for t in recent
    )
    earlier = (
        "Các câu hỏi trước đó: " + "; ".join(t.standalone or t.question for t in older[-6:]) + "\n"
        if older
        else ""
    )
    return CONDENSE_PROMPT.format(
        earlier=earlier,
        focus=f"Đang nói về: {focus.label()}\n" if focus else "",
        history=history or "(chưa có)",
        question=_nfc(question),
    )


def parse_condensed(raw: str, original: str) -> str:
    """The rewritten question, or the original when the model's reply is unusable."""
    lines = [line.strip() for line in (raw or "").strip().splitlines() if line.strip()]
    if not lines:
        return original
    text = re.sub(r"^(?:câu hỏi(?: độc lập)?\s*:\s*)", "", lines[0], flags=re.I).strip(" \"'“”`*")
    if not text or len(text) > MAX_REWRITE_CHARS:
        return original
    return text


def _shorten(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def resolve_question(
    question: str, focus: Focus, turns: list[Turn], llm=None, window: int = 4
) -> tuple[str, str]:
    """(standalone question, how: "none" | "rule" | "llm"). Rules first, then the LLM if given."""
    if rewritten := rewrite_with_rules(question, focus):
        return rewritten, "rule"
    if llm is not None and turns and depends_on_context(question):
        prompt = build_condense_prompt(question, turns, focus, window=window)
        try:
            raw = llm.complete(prompt).text
        except Exception:  # quota, network: answer the question as written
            logger.warning("Follow-up rewrite failed; using the question as written")
            return question, "none"
        rewritten = parse_condensed(raw, question)
        if rewritten.strip() != question.strip():
            return rewritten, "llm"
    return question, "none"


# ----------------------------------------------------------------------------- session store
@dataclass
class Turn:
    question: str
    standalone: str
    rewrite: str  # "none" | "rule" | "llm"
    answer: str
    status: str
    citations: list[str] = field(default_factory=list)
    created_at: float = 0.0


@dataclass
class Session:
    id: str
    focus: Focus
    turns: list[Turn]


class ConversationStore:
    """Sessions and turns in SQLite: survives API restarts, shared by API workers on one host."""

    MAX_TURNS_KEPT = 50

    def __init__(self, path: Path | str, ttl_hours: int = 72) -> None:
        self.path = Path(path)
        if str(path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self.ttl_s = ttl_hours * 3600
        self._lock = threading.Lock()
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.executescript(
            """
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY, focus TEXT NOT NULL, created REAL, updated REAL);
            CREATE TABLE IF NOT EXISTS turns (
                session_id TEXT NOT NULL, idx INTEGER NOT NULL, data TEXT NOT NULL,
                PRIMARY KEY (session_id, idx));
            """
        )

    def get(self, session_id: str | None) -> Session | None:
        if not session_id:
            return None
        with self._lock:
            row = self._db.execute(
                "SELECT focus, updated FROM sessions WHERE id = ?", (session_id,)
            ).fetchone()
            if row is None or time.time() - row[1] > self.ttl_s:
                return None
            rows = self._db.execute(
                "SELECT data FROM turns WHERE session_id = ? ORDER BY idx", (session_id,)
            ).fetchall()
        return Session(
            id=session_id,
            focus=Focus(**json.loads(row[0])),
            turns=[Turn(**json.loads(r[0])) for r in rows],
        )

    def create(self) -> Session:
        session = Session(id=uuid.uuid4().hex, focus=Focus(), turns=[])
        now = time.time()
        with self._lock, self._db:
            self._db.execute(
                "INSERT INTO sessions VALUES (?, ?, ?, ?)",
                (session.id, json.dumps(asdict(session.focus)), now, now),
            )
        return session

    def append(self, session: Session, turn: Turn, focus: Focus) -> None:
        now = time.time()
        turn.created_at = now
        with self._lock, self._db:
            (index,) = self._db.execute(
                "SELECT COALESCE(MAX(idx), -1) + 1 FROM turns WHERE session_id = ?", (session.id,)
            ).fetchone()
            self._db.execute(
                "INSERT OR REPLACE INTO turns VALUES (?, ?, ?)",
                (session.id, index, json.dumps(asdict(turn), ensure_ascii=False)),
            )
            self._db.execute(
                "DELETE FROM turns WHERE session_id = ? AND idx <= ?",
                (session.id, index - self.MAX_TURNS_KEPT),
            )
            self._db.execute(
                "UPDATE sessions SET focus = ?, updated = ? WHERE id = ?",
                (json.dumps(asdict(focus)), now, session.id),
            )
            self._expire(now)
        session.turns.append(turn)
        session.focus = focus

    def delete(self, session_id: str) -> bool:
        with self._lock, self._db:
            self._db.execute("DELETE FROM turns WHERE session_id = ?", (session_id,))
            return self._db.execute("DELETE FROM sessions WHERE id = ?", (session_id,)).rowcount > 0

    def _expire(self, now: float) -> None:
        cutoff = now - self.ttl_s
        self._db.execute(
            "DELETE FROM turns WHERE session_id IN (SELECT id FROM sessions WHERE updated < ?)",
            (cutoff,),
        )
        self._db.execute("DELETE FROM sessions WHERE updated < ?", (cutoff,))

    def close(self) -> None:
        self._db.close()
