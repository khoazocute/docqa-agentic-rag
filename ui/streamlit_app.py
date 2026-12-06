"""Streamlit chat UI for DocQA. Talks to the REST API (run `docqa serve` first).

streamlit run ui/streamlit_app.py

When the index holds a legal text (articles "Điều N"), the UI adds legal features: citations
rendered as "Điều 63, Khoản 2, Điểm a", source cards per article with a full-text dialog,
chapter / article filters and suggested questions.
"""

from __future__ import annotations

import contextlib
import os
import re
from pathlib import Path

import httpx
import streamlit as st

from docqa.legal import describe_units, render_citations, roman_to_int

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
API_KEY = os.getenv("DOCQA_API_KEY", "")
SUGGESTIONS_FILE = Path(os.getenv("SUGGESTIONS_FILE", Path(__file__).with_name("suggestions.txt")))
TIMEOUT = httpx.Timeout(180.0, connect=5.0)
TOP_K_CHOICES = [4, 6, 8, 10]
DIRECT, AGENT = "RAG trực tiếp", "Agent (ADK)"
DISCLAIMER = (
    "Thông tin chỉ mang tính tham khảo, trích từ văn bản đã lập chỉ mục; "
    "không thay thế tư vấn pháp lý."
)

st.set_page_config(page_title="DocQA – Hỏi đáp pháp luật", page_icon="⚖️", layout="wide")


def api(method: str, path: str, **kwargs):
    headers = {"X-API-Key": API_KEY} if API_KEY else {}
    response = httpx.request(method, f"{API_URL}{path}", headers=headers, timeout=TIMEOUT, **kwargs)
    if response.status_code >= 400:
        try:
            detail = response.json().get("detail")
        except ValueError:
            detail = response.text
        raise RuntimeError(f"{response.status_code}: {detail}")
    return response.json()


@st.cache_data(ttl=300, show_spinner=False)
def legal_outline() -> list[dict]:
    try:
        return api("GET", "/legal/outline")
    except Exception:
        return []


@st.cache_data(ttl=300, show_spinner=False)
def legal_article(number: int) -> dict:
    return api("GET", f"/legal/articles/{number}")


def suggestions() -> list[str]:
    if not SUGGESTIONS_FILE.is_file():
        return []
    lines = SUGGESTIONS_FILE.read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip() and not line.startswith("#")]


def _escape(text: str) -> str:
    """Keep legal text literal in markdown ("*", "_", "[", "$" are rare but break rendering)."""
    return re.sub(r"([\\*_\[\]$#<>`])", r"\\\1", text)


# ---------------------------------------------------------------------- rendering
TOOL_LABELS = {
    "search_passages": "🔎 Tìm",
    "read_context": "📖 Đọc thêm ngữ cảnh",
    "check_answer": "✅ Kiểm tra câu trả lời",
    "list_documents": "📚 Liệt kê tài liệu",
    "sync_documents": "🔄 Đồng bộ",
}


def render_steps(steps: list[dict], llm_calls: int = 0) -> None:
    """Show how the agent reached its answer: searches, re-searches, context reads, checks."""
    if not steps:
        return
    with st.expander(f"Các bước agent đã thực hiện ({len(steps)} bước · {llm_calls} lần gọi LLM)"):
        for number, step in enumerate(steps, start=1):
            label = TOOL_LABELS.get(step["tool"], step["tool"])
            args = step.get("args") or {}
            detail = args.get("query") or args.get("passage_id") or ""
            if args.get("document"):
                detail += f"  (chỉ trong `{args['document']}`)"
            st.markdown(f"{number}. **{label}** {detail}")
            st.caption(f"↳ {step.get('result', '')}")


REWRITE_LABELS = {"rule": "theo ngữ cảnh hội thoại", "llm": "LLM viết lại theo hội thoại"}


def render_memory(memory: dict) -> None:
    """Show how a follow-up was understood ("còn khoản 2?" -> "Khoản 2 Điều 63 quy định gì?")."""
    if memory.get("rewrite") in REWRITE_LABELS:
        st.caption(
            f"🔁 Hiểu câu hỏi là: *{_escape(memory['standalone_question'])}* "
            f"({REWRITE_LABELS[memory['rewrite']]})"
        )


def render_answer(answer: str, sources: list[dict]) -> None:
    st.markdown(render_citations(answer, sources, template=" :blue-background[**{}**]"))


@st.dialog("Toàn văn điều luật", width="large")
def show_article(number: int, clauses: tuple[str, ...] = ()) -> None:
    try:
        article = legal_article(number)
    except Exception as exc:
        st.error(str(exc))
        return
    st.markdown(f"### Điều {article['number']}. {_escape(article['title'])}")
    st.caption(" · ".join(x for x in [article.get("chapter"), article.get("group")] if x))
    if clauses:
        st.caption("Phần được trích dẫn được tô màu: Khoản " + ", ".join(clauses))
    current = None
    for paragraph in article["text"].split("\n\n"):
        if match := re.match(r"^(\d+[a-zđ]?)\.\s", paragraph):
            current = match.group(1)
        text = _escape(paragraph)
        st.markdown(f":blue-background[{text}]" if current in clauses else text)
    st.caption(f"Nguồn: {article['file']}")


def _relevance(source: dict, sources: list[dict]) -> tuple[str, str]:
    """(label, tooltip) for the top-right corner of a card."""
    if source.get("exact"):
        return (
            ":green[**✓ Đúng điều được hỏi**]",
            "Lấy theo số điều/khoản/điểm nêu trong câu hỏi, không qua xếp hạng tìm kiếm.",
        )
    best = max((s["score"] for s in sources if not s.get("exact")), default=0) or 1
    return (
        f"{round(100 * source['score'] / best)}% liên quan",
        "So với nguồn liên quan nhất trong câu trả lời này (không phải độ chính xác tuyệt đối).",
    )


def render_source_card(source: dict, sources: list[dict], key: str) -> None:
    with st.container(border=True):
        if source.get("article") is None:  # not a legal text
            page = f" – trang {source['page']}" if source.get("page") else ""
            st.markdown(f"**[{source['id']}] {source['file']}{page}**")
            if source.get("section"):
                st.caption(f"📑 {source['section']}")
            st.caption(source["snippet"][:300])
            return
        left, right = st.columns([1, 1])
        left.badge(f"Điều {source['article']}", color="blue")
        label, tooltip = _relevance(source, sources)
        right.markdown(label, help=tooltip)
        covered = describe_units(source.get("units") or [], source.get("point"))
        location = [source.get("chapter") or "", covered]
        if source.get("cited"):
            location.append("được trích dẫn")
        st.caption(" · ".join(x for x in location if x))
        st.markdown(f"**{_escape(source.get('article_title') or '')}**")
        st.caption(_escape(source["snippet"][:260]))
        if st.button(f"Xem toàn văn Điều {source['article']}", key=key, width="stretch"):
            show_article(source["article"], tuple(source.get("clauses") or ()))


def render_sources(sources: list[dict], message_index: int) -> None:
    if not sources:
        return
    legal = any(s.get("article") is not None for s in sources)
    # Cited and directly looked-up sources first; the others are still shown (as context used).
    ordered = sorted(sources, key=lambda s: not (s.get("cited") or s.get("exact")))
    title = f"Nguồn căn cứ pháp lý ({len(sources)} điều)" if legal else f"Nguồn ({len(sources)})"
    with st.expander(title, expanded=True):
        columns = st.columns(3)
        for i, source in enumerate(ordered):
            with columns[i % 3]:
                render_source_card(source, sources, key=f"src-{message_index}-{source['id']}")


def render_sync_report(report: dict) -> None:
    parts = [
        f"thêm {len(report['added'])}",
        f"cập nhật {len(report['updated'])}",
        f"xóa {len(report['deleted'])}",
        f"không đổi {report['unchanged']}",
    ]
    st.success(f"Đã đồng bộ: {', '.join(parts)} · {report['chunks']} đoạn")
    if report.get("failed"):
        st.warning("Không đọc được: " + ", ".join(report["failed"]))


# ---------------------------------------------------------------- session state
st.session_state.setdefault("messages", [])
st.session_state.setdefault("session_id", None)  # agent (ADK) session
st.session_state.setdefault("rag_session_id", None)  # conversation memory of direct RAG
st.session_state.setdefault("pending", None)
st.session_state.setdefault("top_k", 6)
outline = legal_outline()
is_legal = bool(outline)


def reset_filters() -> None:
    st.session_state.chapter = "Tất cả"
    st.session_state.article = "Tất cả"
    st.session_state.top_k = 6


def new_conversation() -> None:
    if st.session_state.rag_session_id:
        with contextlib.suppress(Exception):  # forget the server-side memory too
            api("DELETE", f"/conversation/{st.session_state.rag_session_id}")
    st.session_state.messages = []
    st.session_state.session_id = None
    st.session_state.rag_session_id = None


def ask(question: str) -> None:
    st.session_state.pending = question


# --------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("⚖️ Hỏi đáp pháp luật" if is_legal else "📄 DocQA")
    try:
        stats = api("GET", "/stats")
        st.caption(
            f"{stats['documents']} văn bản · {stats['chunks']} đoạn · "
            f"truy xuất {stats['retrieval_mode']}"
            + (f" · {sum(len(c['articles']) for c in outline)} điều" if is_legal else "")
        )
    except Exception as exc:  # API down or misconfigured
        st.error(f"Không kết nối được API ({API_URL}): {exc}")

    mode = st.radio(
        "Chế độ",
        [DIRECT, AGENT],
        horizontal=True,
        help="RAG trực tiếp: nhớ điều/khoản đang hỏi để hiểu câu hỏi nối tiếp ('còn khoản 2 "
        "thì sao?'), dùng được bộ lọc; một lần gọi LLM mỗi câu. Agent: tự lập kế hoạch, tìm lại "
        "khi thiếu bằng chứng và tự kiểm tra câu trả lời; nhiều lần gọi LLM hơn.",
    )

    chapter_number = article_number = None
    top_k = None
    if is_legal:
        st.subheader("Bộ lọc")
        chapter_labels = {"Tất cả": None}
        for entry in outline:
            name = entry["chapter"] or "Khác"
            chapter_labels[name if len(name) < 60 else name[:57] + "…"] = entry
        chapter_choice = st.selectbox("Chương", list(chapter_labels), key="chapter")
        chosen = chapter_labels[chapter_choice]
        articles = chosen["articles"] if chosen else [a for c in outline for a in c["articles"]]
        article_labels = {"Tất cả": None} | {
            f"Điều {a['number']}. {a['title']}"[:70]: a["number"] for a in articles
        }
        if st.session_state.get("article") not in article_labels:
            st.session_state.article = "Tất cả"
        article_choice = st.selectbox("Điều", list(article_labels), key="article")
        article_number = article_labels[article_choice]
        if chosen and chosen["chapter"]:
            match = re.match(r"Chương\s+([IVXLC]+)", chosen["chapter"])
            chapter_number = roman_to_int(match.group(1)) if match else None
        top_k = st.select_slider("Số đoạn trích", TOP_K_CHOICES, key="top_k")
        if mode == AGENT and (chapter_number or article_number):
            st.caption("Bộ lọc chỉ áp dụng ở chế độ RAG trực tiếp.")

    col1, col2 = st.columns(2)
    col1.button("Đặt lại bộ lọc", on_click=reset_filters, width="stretch", disabled=not is_legal)
    col2.button("Hội thoại mới", on_click=new_conversation, width="stretch")

    questions = suggestions() if is_legal else []
    if questions:
        st.subheader("Câu hỏi gợi ý")
        for i, question in enumerate(questions):
            st.button(question, key=f"suggest-{i}", on_click=ask, args=(question,), width="stretch")

    with st.expander("Quản lý tài liệu"):
        uploaded = st.file_uploader("Thêm tài liệu", type=["pdf", "docx", "txt", "md"])
        if uploaded and st.button("⬆️ Tải lên & lập chỉ mục", width="stretch"):
            with st.spinner("Đang xử lý tài liệu..."):
                try:
                    report = api(
                        "POST", "/documents", files={"file": (uploaded.name, uploaded.getvalue())}
                    )
                    render_sync_report(report)
                    legal_outline.clear()
                except Exception as exc:
                    st.error(str(exc))
        if st.button("🔄 Đồng bộ thư mục dữ liệu", width="stretch"):
            with st.spinner("Đang đồng bộ..."):
                try:
                    render_sync_report(api("POST", "/index/sync"))
                    legal_outline.clear()
                except Exception as exc:
                    st.error(str(exc))


# ------------------------------------------------------------------------ chat
st.title("Hỏi đáp văn bản pháp luật" if is_legal else "Hỏi đáp tài liệu nội bộ")
st.caption(
    DISCLAIMER
    if is_legal
    else "Câu trả lời chỉ dựa trên tài liệu đã lập chỉ mục, kèm trích dẫn nguồn [n]."
)

for index, message in enumerate(st.session_state.messages):
    with st.chat_message(message["role"]):
        if message["role"] == "user":
            st.markdown(message["content"])
            continue
        render_memory(message.get("memory") or {})
        render_answer(message["content"], message.get("sources", []))
        render_steps(message.get("steps", []), message.get("llm_calls", 0))
        render_sources(message.get("sources", []), index)

typed = st.chat_input("Hỏi về một điều, khoản hoặc tình huống cụ thể...")
question = typed or st.session_state.pending
st.session_state.pending = None

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"), st.spinner("Đang tra cứu văn bản..."):
        try:
            if mode == AGENT:
                data = api(
                    "POST",
                    "/chat",
                    json={"message": question, "session_id": st.session_state.session_id},
                )
                st.session_state.session_id = data["session_id"]
            else:
                body = {
                    "question": question,
                    "top_k": top_k,
                    "session_id": st.session_state.rag_session_id,
                }
                if chapter_number:
                    body["chapter"] = chapter_number
                if article_number:
                    body["article"] = article_number
                data = api("POST", "/conversation", json=body)
                st.session_state.rag_session_id = data["session_id"]
            answer, sources = data["answer"], data.get("sources", [])
            steps, llm_calls = data.get("steps", []), data.get("llm_calls", 0)
            memory = {k: data.get(k) for k in ("standalone_question", "rewrite", "focus")}
        except Exception as exc:
            answer, sources, steps, llm_calls = f"⚠️ Lỗi: {exc}", [], [], 0
            memory = {}
        render_memory(memory)
        render_answer(answer, sources)
        render_steps(steps, llm_calls)
        render_sources(sources, len(st.session_state.messages))
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
            "sources": sources,
            "steps": steps,
            "llm_calls": llm_calls,
            "memory": memory,
        }
    )
