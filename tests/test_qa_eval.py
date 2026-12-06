import pytest

from docqa.config import NOT_FOUND_MESSAGE
from docqa.engine import DocQAEngine
from docqa.qa_eval import (
    QACase,
    contains,
    evaluate,
    load_viquad_cases,
    normalize,
    refused,
    summarize,
    to_markdown,
    token_f1,
    token_recall,
    write_corpus,
)


def test_normalize_drops_citations_and_punctuation():
    assert normalize("Hà Nội [1], thủ đô [#82cbf963]!") == ["hà", "nội", "thủ", "đô"]


def test_answer_metrics_reward_correct_verbose_answers():
    answer = "Theo tài liệu, thủ đô của Việt Nam là Hà Nội [1]."
    assert token_recall(answer, "Hà Nội") == 1.0
    assert contains(answer, "hà nội")
    assert 0 < token_f1(answer, "Hà Nội") < 0.5  # F1 penalises the extra words
    assert token_recall("Thủ đô là Huế.", "Hà Nội") == 0.0


def test_refusal_detection():
    assert refused(NOT_FOUND_MESSAGE, NOT_FOUND_MESSAGE)
    assert refused("Tài liệu không đề cập đến dân số năm 3000.", NOT_FOUND_MESSAGE)
    assert not refused("Thủ đô là Hà Nội [1].", NOT_FOUND_MESSAGE)


def test_load_viquad_cases_rebuilds_articles_and_samples_both_kinds(tmp_path):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    para_1 = "Hà Nội là thủ đô của Việt Nam."
    para_2 = "Hồ Hoàn Kiếm nằm ở trung tâm Hà Nội."
    rows = [
        {
            "id": "a1",
            "title": "Hà Nội",
            "context": para_1,
            "question": "Thủ đô của Việt Nam là gì?",
            "answers": {"text": ["Hà Nội"], "answer_start": [0]},
            "is_impossible": False,
        },
        {
            "id": "u1",
            "title": "Hà Nội",
            "context": para_2,
            "question": "Hồ Hoàn Kiếm sâu bao nhiêu mét?",
            "answers": {"text": [], "answer_start": []},
            "is_impossible": True,
        },
    ]
    path = tmp_path / "v.parquet"
    pq.write_table(pa.Table.from_pylist(rows), str(path))

    articles, cases = load_viquad_cases(path, n_answerable=5, n_unanswerable=5, seed=1)

    assert articles == {"Hà Nội": para_1 + "\n\n" + para_2}
    assert {c.id: c.answerable for c in cases} == {"a1": True, "u1": False}
    write_corpus(articles, tmp_path / "corpus")
    assert (tmp_path / "corpus" / "Hà_Nội.txt").read_text(encoding="utf-8").startswith("Hà Nội")


def test_end_to_end_scoring_with_fake_models(settings, fake_llm, fake_embed):
    (settings.data_dir / "ha_noi.txt").write_text(
        "Hà Nội\n\nHà Nội là thủ đô của nước Việt Nam.\n", encoding="utf-8"
    )
    engine = DocQAEngine(settings, llm=fake_llm, embed_model=fake_embed)
    cases = [
        QACase(id="a", question="Thủ đô của nước Việt Nam là thành phố nào?", answers=["Hà Nội"]),
        QACase(id="u", question="Giá vé tham quan bảo tàng là bao nhiêu?"),
    ]

    rows = evaluate(engine, cases)
    summary = summarize(rows)

    by_id = {r["id"]: r for r in rows}
    assert by_id["a"]["retrieval_hit"] and by_id["a"]["token_recall"] == 1.0
    assert by_id["u"]["refused"]
    assert summary["correct_refusal"]["mean"] == 1.0 and summary["errors"] == 0
    assert "Token recall" in to_markdown(summary, {"seed": 1})
