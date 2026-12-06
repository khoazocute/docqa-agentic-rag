"""Conversation memory: follow-up rewriting, focus, SQLite sessions, the /conversation API."""

import time

import pytest
from fastapi.testclient import TestClient

from docqa.api.app import create_app
from docqa.conversation import ConversationService
from docqa.engine import DocQAEngine
from docqa.memory import (
    ConversationStore,
    Focus,
    Turn,
    build_condense_prompt,
    depends_on_context,
    focus_after_turn,
    parse_condensed,
    rewrite_with_rules,
)
from tests.conftest import FakeEmbedding, FakeLLM
from tests.test_legal_engine import FAKE_LAW

ART63 = Focus(63, None)
ART63_K2 = Focus(63, "2")


# ----------------------------------------------------------------------------- rules
@pytest.mark.parametrize(
    ("question", "focus", "expected"),
    [
        ("còn khoản 2 thì sao?", ART63, "Khoản 2 Điều 63 quy định gì?"),
        ("Còn khoản 2 thì sao", ART63_K2, "Khoản 2 Điều 63 quy định gì?"),
        ("điểm d nói gì?", ART63_K2, "Điểm d khoản 2 Điều 63 quy định gì?"),
        ("điểm b khoản 1 thì sao", ART63_K2, "Điểm b khoản 1 Điều 63 quy định gì?"),
        (
            "khoản 3 điều này áp dụng cho ai?",
            Focus(81),
            "Khoản 3 Điều 81 áp dụng cho ai?",
        ),
        (
            "Khoản đó có ngoại lệ không?",
            ART63_K2,
            "Khoản 2 Điều 63 có ngoại lệ không?",
        ),
        ("còn Điều 64 thì sao?", ART63, "Điều 64 quy định gì?"),  # explicit but vague
        ("Điều 64 quy định gì?", ART63, None),  # already standalone
        ("Thời hạn sử dụng đất ở là bao lâu?", ART63, None),  # nothing to resolve
        ("còn khoản 2 thì sao?", Focus(), None),  # no focus yet: leave it to the LLM
        ("Điểm mới của luật là gì?", ART63_K2, None),  # "điểm mới" is not a point reference
    ],
)
def test_rule_rewriting(question, focus, expected):
    assert rewrite_with_rules(question, focus) == expected


def test_focus_after_turn():
    assert focus_after_turn("Khoản 2 Điều 63 quy định gì?", [], Focus()) == ART63_K2
    cited = ["Chương VI > Điều 81. Thời hạn sử dụng đất > Khoản 2 (điểm a)"]
    assert focus_after_turn("Thời hạn giao đất nông nghiệp?", cited, ART63) == Focus(81, "2")
    multi = ["Chương VI > Điều 81. Thời hạn sử dụng đất > Khoản 1–2"]
    assert focus_after_turn("Thời hạn?", multi, ART63) == Focus(81, None)
    assert focus_after_turn("Câu hỏi khác", ["Sổ tay > Nghỉ phép"], ART63) == ART63


def test_depends_on_context():
    assert depends_on_context("Trường hợp đó có được bồi thường không?")
    assert depends_on_context("còn đất ở?")
    assert depends_on_context("Tại sao?")
    assert not depends_on_context("Luật này có hiệu lực từ ngày nào?")  # "luật này" = the law
    assert not depends_on_context("Thời hạn giao đất nông nghiệp cho cá nhân là bao nhiêu năm?")


def test_condense_prompt_and_parsing():
    turns = [Turn(f"q{i}", f"Câu hỏi {i}", "none", f"Trả lời {i} [1][2:a]", "ok") for i in range(6)]
    prompt = build_condense_prompt("còn đất ở thì sao?", turns, Focus(81, "2"), window=2)
    assert "Câu hỏi 5" in prompt and "Câu hỏi 4" in prompt
    assert "Các câu hỏi trước đó: Câu hỏi 0; Câu hỏi 1" in prompt  # older turns, questions only
    assert "Trả lời 3" not in prompt and "[2:a]" not in prompt
    assert "Đang nói về: Khoản 2 Điều 81" in prompt
    assert parse_condensed('Câu hỏi độc lập: "Đất ở có thời hạn không?"\nGiải thích...', "x") == (
        "Đất ở có thời hạn không?"
    )
    assert parse_condensed("", "gốc") == "gốc" and parse_condensed("a" * 500, "gốc") == "gốc"


# ----------------------------------------------------------------------------- store
def test_store_persists_and_expires(tmp_path):
    path = tmp_path / "conv.sqlite"
    store = ConversationStore(path)
    session = store.create()
    store.append(session, Turn("q", "q", "none", "a", "ok", ["Điều 1"]), Focus(1, "2"))
    store.close()

    reopened = ConversationStore(path)  # survives a restart
    loaded = reopened.get(session.id)
    assert loaded.focus == Focus(1, "2") and loaded.turns[0].citations == ["Điều 1"]
    assert reopened.get("unknown") is None

    reopened.ttl_s = 0.01
    time.sleep(0.05)
    assert reopened.get(session.id) is None
    assert reopened.delete(session.id) in (True, False)


def test_store_keeps_numbering_after_trimming(tmp_path):
    store = ConversationStore(tmp_path / "c.sqlite")
    store.MAX_TURNS_KEPT = 3
    session = store.create()
    for i in range(5):
        store.append(session, Turn(f"q{i}", f"q{i}", "none", "a", "ok"), Focus())
    assert [t.question for t in store.get(session.id).turns] == ["q2", "q3", "q4"]


# ----------------------------------------------------------------------------- service
@pytest.fixture
def service(tmp_path, settings):
    data = tmp_path / "law"
    data.mkdir()
    (data / "luat_mau.txt").write_text(FAKE_LAW, encoding="utf-8")
    s = settings.with_overrides(
        data_dir=data,
        storage_dir=tmp_path / "law_storage",
        chunk_strategy="structure",
        chunk_size=160,
        top_k=4,
        candidate_top_k=6,
    )
    engine = DocQAEngine(s, llm=FakeLLM(), embed_model=FakeEmbedding())
    return ConversationService(engine)


def test_follow_up_is_resolved_from_the_conversation(service):
    # The fake LLM refuses questions sharing few words with the excerpts; answer every turn.
    service.engine.llm.forced_answer = "Nội dung của đoạn trích [1]."
    first = service.ask("Điều 3 khoản 1 quy định thời hạn đăng ký thế nào?")
    assert first.rewrite == "none" and first.focus == "Khoản 1 Điều 3"

    second = service.ask("còn khoản 2 thì sao?", first.session_id)
    assert second.session_id == first.session_id
    assert (second.rewrite, second.standalone_question) == ("rule", "Khoản 2 Điều 3 quy định gì?")
    assert second.sources[0].exact and second.sources[0].clauses == ["2"]

    third = service.ask("điểm b thì sao?", first.session_id)
    assert third.standalone_question == "Điểm b khoản 2 Điều 3 quy định gì?"
    assert third.sources[0].point == "b" and "b" in third.sources[0].points
    assert third.sources[0].citation == "Điều 3, Khoản 2, Điểm b"

    history = service.history(first.session_id)
    assert [t.rewrite for t in history.turns] == ["none", "rule", "rule"]


def test_history_is_never_evidence(service):
    first = service.ask("Điều 4 quy định gì về việc hủy đặt phòng?")
    service.ask("còn Điều 5 thì sao?", first.session_id)
    answer_prompt = service.engine.llm.prompts[-1]
    assert first.answer not in answer_prompt  # earlier answers stay out of the answer prompt
    assert "Câu hỏi: Điều 5 quy định gì?" in answer_prompt


def test_llm_rewrite_fallback_and_its_failure(service):
    first = service.ask("Điều 3 khoản 1 quy định thời hạn đăng ký thế nào?")
    service.engine.llm.condensed = "Trường hợp khẩn cấp thì được đăng ký trước bao nhiêu giờ?"
    follow = service.ask("còn trường hợp khẩn cấp?", first.session_id)
    assert follow.rewrite == "llm"
    assert follow.standalone_question.startswith("Trường hợp khẩn cấp")

    def broken(*args, **kwargs):
        raise RuntimeError("quota")

    service.engine.llm.condensed = None
    object.__setattr__(service.engine, "_llm", type("Broken", (), {"complete": broken})())
    assert service.standalone("vậy thì sao?", service.store.get(first.session_id)) == (
        "vậy thì sao?",
        "none",
    )


def test_conversation_api(service):
    client = TestClient(create_app(lambda: service.engine, conversation_provider=lambda: service))
    first = client.post("/conversation", json={"question": "Điều 3 khoản 1 quy định gì?"}).json()
    sid = first["session_id"]
    second = client.post(
        "/conversation", json={"question": "còn khoản 2 thì sao?", "session_id": sid}
    ).json()
    assert second["standalone_question"] == "Khoản 2 Điều 3 quy định gì?"
    assert len(client.get(f"/conversation/{sid}").json()["turns"]) == 2
    assert client.delete(f"/conversation/{sid}").json() == {"deleted": True}
    assert client.get(f"/conversation/{sid}").status_code == 404
    # An unknown or expired session id starts a new conversation instead of failing.
    fresh = client.post("/conversation", json={"question": "Điều 4?", "session_id": sid}).json()
    assert fresh["session_id"] != sid


def test_multiturn_eval_shows_what_memory_adds(service, tmp_path):
    from docqa.multiturn_eval import Conversation, EvalTurn, run_strategy, summarize

    conversation = Conversation(
        "c1",
        [
            EvalTurn("Điều 3 khoản 1 quy định gì?", "Điều 3 khoản 1", "first"),
            EvalTurn("còn khoản 3 thì sao?", "Điều 3 khoản 3", "rule"),
        ],
    )
    without = summarize(run_strategy(service.engine, [conversation], "none", top_k=1))
    with_rules = summarize(run_strategy(service.engine, [conversation], "rules", top_k=1))
    assert with_rules["follow_ups"]["hit@1"] == 1.0
    assert without["follow_ups"]["hit@1"] == 0.0
    assert with_rules["rewrites"] == {"none": 0, "rule": 1, "llm": 0}


def test_point_without_clause_keeps_the_point():
    assert rewrite_with_rules("còn điểm c?", Focus(65)) == "Điểm c Điều 65 quy định gì?"
