"""Legal features end to end: exact article lookup, filters, full-text articles, API."""

import pytest
from fastapi.testclient import TestClient

from docqa.api.app import create_app
from docqa.engine import DocQAEngine
from tests.conftest import FakeEmbedding, FakeLLM

_FILLER = " ".join(["Nội dung này được giữ nguyên để kiểm thử việc chia đoạn theo khoản."] * 4)

# A fictional statute in the official layout. Article 3 is long enough to be split by clause.
FAKE_LAW = f"""LUẬT MẪU VỀ PHÒNG HỌP
Chương I
QUY ĐỊNH CHUNG
Điều 1. Phạm vi điều chỉnh
Luật này quy định về việc sử dụng phòng họp chung của cơ quan.
Điều 2. Giải thích từ ngữ
Trong Luật này, các từ ngữ dưới đây được hiểu như sau:
1. Phòng họp chung là phòng dùng cho nhiều đơn vị.
2. Người đặt phòng là người đăng ký sử dụng phòng họp trên hệ thống.
Chương II
ĐẶT PHÒNG
Điều 3. Thời hạn đăng ký
Việc đăng ký phòng họp được thực hiện như sau:
1. Người đặt phòng đăng ký trước ít nhất 24 giờ. {_FILLER}
2. Trường hợp khẩn cấp thì được đăng ký trước 2 giờ, trừ các trường hợp sau đây:
a) Phòng đã có người đặt; {_FILLER}
b) Phòng đang bảo trì. {_FILLER}
3. Người đặt phòng phải hủy đăng ký khi không sử dụng. {_FILLER}
Điều 4. Hủy đặt phòng
Việc hủy đặt phòng thực hiện theo quy định tại Điều 3 của Luật này.
Điều 5. Phòng họp trực tuyến
Phòng họp trực tuyến được đăng ký trước 24 giờ như phòng họp thông thường.
"""


@pytest.fixture
def legal_engine(tmp_path, settings) -> DocQAEngine:
    data = tmp_path / "law"
    data.mkdir()
    (data / "luat_mau.txt").write_text(FAKE_LAW, encoding="utf-8")
    s = settings.with_overrides(
        data_dir=data,
        storage_dir=tmp_path / "law_storage",
        chunk_size=160,
        top_k=4,
        candidate_top_k=6,
    )
    return DocQAEngine(s, llm=FakeLLM(), embed_model=FakeEmbedding())


def _labels(result):
    return [(c.section or "").split(" > ")[-1] for c in result.chunks]


def test_question_naming_an_article_retrieves_it_first(legal_engine):
    result = legal_engine.retrieve("Điều 4 quy định gì?")
    first = result.chunks[0]
    assert first.exact and "Điều 4." in first.section
    assert result.best_vector_score is None  # a named article skips the similarity gate
    assert not any(c.exact for c in result.chunks[1:])


def test_named_clause_beats_lexically_closer_chunks(legal_engine):
    # "24 giờ" also appears in Điều 5 and clause 1, but the question names clause 2.
    result = legal_engine.retrieve("Khoản 2 Điều 3 nói gì về 24 giờ?")
    exact = [c for c in result.chunks if c.exact]
    assert exact and all("Điều 3." in c.section for c in exact)
    assert all("2" in c.section.rsplit(" > ", 1)[-1] for c in exact)
    assert result.chunks[: len(exact)] == exact


def test_comparison_question_gets_both_articles(legal_engine):
    result = legal_engine.retrieve("So sánh Điều 1 và Điều 4")
    articles = {c.section.split(" > ")[1][:7] for c in result.chunks if c.exact}
    assert articles == {"Điều 1.", "Điều 4."}


def test_chapter_and_article_filters(legal_engine):
    in_chapter = legal_engine.retrieve("đăng ký phòng họp", chapter=1)
    assert in_chapter.chunks and all(c.section.startswith("Chương I ") for c in in_chapter.chunks)
    in_article = legal_engine.retrieve("đăng ký phòng họp", article=5)
    assert [c.section.split(" > ")[-1][:7] for c in in_article.chunks] == ["Điều 5."]


def test_query_sources_carry_legal_fields(legal_engine):
    result = legal_engine.query("Điều 4 quy định gì về việc hủy đặt phòng?")
    assert result.status == "ok"
    source = result.sources[0]
    assert source.exact and source.article == 4
    assert source.citation == "Điều 4" and source.article_title == "Hủy đặt phòng"
    assert source.chapter == "Chương II"


def test_full_article_text_and_outline(legal_engine):
    articles = legal_engine.legal_articles()
    assert sorted(articles) == [1, 2, 3, 4, 5]
    article_3 = articles[3].text
    assert article_3.count("Việc đăng ký phòng họp được thực hiện như sau:") == 1  # lead-in once
    assert "a) Phòng đã có người đặt;" in article_3 and "3. Người đặt phòng phải hủy" in article_3
    outline = legal_engine.legal_outline()
    assert [len(c["articles"]) for c in outline] == [2, 3]
    assert outline[1]["chapter"].startswith("Chương II")


def test_legal_api(legal_engine):
    client = TestClient(create_app(lambda: legal_engine))
    assert client.get("/legal/articles/3").json()["title"] == "Thời hạn đăng ký"
    assert client.get("/legal/articles/99").status_code == 404
    assert len(client.get("/legal/outline").json()) == 2
    body = client.post("/query", json={"question": "Hủy đặt phòng thế nào?", "article": 4}).json()
    assert body["sources"][0]["citation"] == "Điều 4"
    assert client.post("/query", json={"question": "x", "top_k": 0}).status_code == 422


def test_sources_are_grouped_by_article(legal_engine):
    legal_engine.llm.forced_answer = "Theo đoạn trích [1:2.a]."
    result = legal_engine.query(
        "Trường hợp đăng ký phòng đã có người đặt hoặc đang bảo trì", top_k=3
    )
    articles = [s.article for s in result.sources]
    assert len(articles) == len(set(articles))  # one source per article
    article_3 = next(s for s in result.sources if s.article == 3)
    assert len(article_3.units) >= 2 and article_3.citation.startswith("Điều 3")
    prompt = legal_engine.llm.prompts[-1]
    assert prompt.count("trừ các trường hợp sau đây:") == 1  # the shared lead-in appears once


def test_asked_point_focuses_the_snippet(legal_engine):
    legal_engine.llm.forced_answer = "Nội dung [1]."
    source = legal_engine.query("Điểm b khoản 2 Điều 3 quy định gì?").sources[0]
    assert source.exact and source.point == "b"
    assert source.snippet.startswith("b) Phòng đang bảo trì")
    assert source.citation == "Điều 3, Khoản 2, Điểm b"


def test_grouping_can_be_disabled(legal_engine):
    legal_engine.settings = legal_engine.settings.with_overrides(group_by_article=False)
    legal_engine.llm.forced_answer = "Nội dung [1]."
    result = legal_engine.query("Khoản 2 Điều 3 nói gì?", top_k=4)
    assert [s.article for s in result.sources].count(3) > 1


def test_named_part_is_not_mixed_with_other_parts_of_the_article(legal_engine):
    legal_engine.llm.forced_answer = "Nội dung [1]."
    # BM25 also matches clause 1 ("đăng ký ... 24 giờ"); only the named point may be kept.
    source = legal_engine.query("Điểm b khoản 2 Điều 3 về đăng ký trước 24 giờ?").sources[0]
    assert source.clauses == ["2"] and source.snippet.startswith("b)")


def test_legal_answers_use_the_two_part_style(legal_engine):
    from docqa.injection import leaks_instructions
    from docqa.prompts import LEGAL_STYLE, instruction_texts

    legal_engine.llm.forced_answer = "Nội dung [1]."
    legal_engine.query("Điều 4 quy định gì?")
    assert "**Căn cứ pháp lý:**" in legal_engine.llm.prompts[-1]
    answer = (
        "**Trả lời ngắn:** Được hủy theo Điều 3 [1].\n\n**Căn cứ pháp lý:**\n"
        "- Việc hủy đặt phòng thực hiện theo quy định tại Điều 3 [1]."
    )
    assert not leaks_instructions(answer, instruction_texts())  # the headings are not a leak
    assert leaks_instructions(LEGAL_STYLE, instruction_texts())


# --------------------------------------------------------------- whole articles (EXPAND_ARTICLES)
def _chunk_of(engine, article: int, containing: str):
    from docqa.retrieval import RetrievedChunk

    engine.ensure_ready()
    node = next(
        n
        for n in engine._nodes
        if f"Điều {article}." in (n.metadata.get("section") or "") and containing in n.get_content()
    )
    return RetrievedChunk(node=node, score=0.5)


def test_a_matched_part_brings_the_rest_of_a_short_article(legal_engine):
    chunk = _chunk_of(legal_engine, 3, "hủy đăng ký khi không sử dụng")
    [merged] = legal_engine._group_by_article([chunk], top_k=1)

    assert "hủy đăng ký khi không sử dụng" in merged.text
    assert "trước ít nhất 24 giờ" in merged.text  # clause 1 did not match, but is in the article
    assert "Phòng đang bảo trì" in merged.text  # nor did point b


def test_expansion_can_be_switched_off(legal_engine):
    legal_engine.settings = legal_engine.settings.with_overrides(expand_articles=False)
    chunk = _chunk_of(legal_engine, 3, "hủy đăng ký khi không sử dụng")
    [merged] = legal_engine._group_by_article([chunk], top_k=1)

    assert "trước ít nhất 24 giờ" not in merged.text


def test_a_long_article_keeps_only_its_matched_parts(legal_engine, monkeypatch):
    import docqa.engine as engine_module

    monkeypatch.setattr(engine_module, "EXPANDED_ARTICLE_CHARS", 200)
    chunk = _chunk_of(legal_engine, 3, "hủy đăng ký khi không sử dụng")
    [merged] = legal_engine._group_by_article([chunk], top_k=1)

    assert "trước ít nhất 24 giờ" not in merged.text


def test_a_question_naming_an_article_gets_all_of_it(legal_engine):
    result = legal_engine.retrieve("Điều 3 quy định gì?", top_k=12)
    [merged] = [
        c
        for c in legal_engine._group_by_article(result.chunks, top_k=4)
        if "Điều 3." in (c.section or "") or "Điều 3" in (c.section or "")
    ][:1]

    assert "trước ít nhất 24 giờ" in merged.text and "Phòng đang bảo trì" in merged.text


def test_a_question_naming_a_clause_stays_on_that_clause(legal_engine):
    result = legal_engine.retrieve("Khoản 3 Điều 3 quy định gì?", top_k=12)
    merged = legal_engine._group_by_article(result.chunks, top_k=4)[0]

    assert "hủy đăng ký khi không sử dụng" in merged.text
    assert "trước ít nhất 24 giờ" not in merged.text
