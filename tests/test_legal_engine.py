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
        chunk_strategy="structure",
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


def test_non_legal_corpus_is_unaffected(engine):
    assert engine.legal_articles() == {} and engine.legal_outline() == []
    assert not any(c.exact for c in engine.retrieve("Điều 3 quy định gì?").chunks)
