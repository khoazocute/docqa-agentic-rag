import json
from typing import Any

import pytest
from llama_index.core.base.llms.types import CompletionResponse, LLMMetadata
from llama_index.core.llms import CustomLLM
from llama_index.core.llms.callbacks import llm_completion_callback

from docqa.golden_eval import (
    GoldenCase,
    gold_articles,
    load_golden,
    parse_verdict,
    retrieval_scores,
    run_golden,
    score_row,
    summarize,
    write_report,
)


def case(**overrides: Any) -> GoldenCase:
    fields: dict[str, Any] = {
        "id": "G-1",
        "question": "Thời gian thực tập bắt đầu lúc mấy giờ?",
        "category": "direct_article",
        "expected_behavior": "answer",
        "expected_answer": "Bắt đầu lúc 8:30.",
        "required_points": ["Bắt đầu lúc 8:30.", "Từ thứ Hai đến thứ Sáu."],
        "critical_error": "Nói bắt đầu lúc 7:00.",
        "legal_references": [{"document": "Luật Đất đai 47/2026/QH16", "provisions": ["Điều 1"]}],
    }
    return GoldenCase(**{**fields, **overrides})


class JudgeLLM(CustomLLM):
    """Replies with a fixed judge verdict (or raw text)."""

    reply: str = '{"points": [true, true], "critical_error": false, "behavior": "answer"}'

    @property
    def metadata(self) -> LLMMetadata:
        return LLMMetadata(model_name="fake-judge")

    @llm_completion_callback()
    def complete(self, prompt: str, formatted: bool = False, **kwargs: Any) -> CompletionResponse:
        return CompletionResponse(text=self.reply)

    @llm_completion_callback()
    def stream_complete(self, prompt: str, formatted: bool = False, **kwargs: Any):
        yield self.complete(prompt)


# ------------------------------------------------------------------------------ parsing
def test_gold_articles_come_from_the_main_law_only():
    refs = [
        {
            "document": "Luật Đất đai 47/2026/QH16",
            "provisions": ["điểm đ khoản 1 và khoản 4 Điều 66", "Điều 109 đến Điều 112", "phạm vi"],
        },
        {"document": "Nghị định 50/2026/NĐ-CP", "provisions": ["khoản 1 Điều 6"]},
        {"document": "Luật Đất đai 31/2024/QH15", "provisions": ["Điều 7"]},
    ]
    assert gold_articles(case(legal_references=refs)) == {66, 109, 110, 111, 112}
    assert gold_articles(case(legal_references=[])) == set()


def test_load_golden_ignores_unknown_fields_and_rejects_unknown_behaviour(tmp_path):
    row = {
        "id": "A",
        "question": "q",
        "expected_behavior": "clarify",
        "source_cutoff": "2026-12-08",
    }
    path = tmp_path / "g.jsonl"
    path.write_text(json.dumps(row) + "\n\n", encoding="utf-8")
    [loaded] = load_golden(path)
    assert loaded.id == "A" and loaded.expected_behavior == "clarify"

    path.write_text(json.dumps({**row, "expected_behavior": "dance"}), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown expected_behavior"):
        load_golden(path)


def test_parse_verdict_tolerates_fences_and_pads_missing_points():
    text = '```json\n{"points": [true], "critical_error": false, "behavior": "clarify"}\n```'
    verdict = parse_verdict(text, 3)
    assert verdict == {
        "points": [True, False, False],
        "critical_error": False,
        "behavior": "clarify",
    }
    # Extra points are dropped; only a literal true counts.
    assert parse_verdict('{"points": ["yes", true, true], "behavior": "answer"}', 2)["points"] == [
        False,
        True,
    ]


@pytest.mark.parametrize(
    "text", ["no json here", '{"points": [true]}', '{"points": 1, "behavior": "answer"}']
)
def test_parse_verdict_rejects_unusable_output(text):
    with pytest.raises(ValueError):
        parse_verdict(text, 1)


def test_retrieval_scores():
    assert retrieval_scores({66, 69}, [10, 69, 66]) == {
        "hit": True,
        "recall": 1.0,
        "rr": 0.5,
        "precision": 0.667,
        "ndcg": 0.693,
    }
    assert retrieval_scores({66, 69}, [10, 11]) == {
        "hit": False,
        "recall": 0.0,
        "rr": 0.0,
        "precision": 0.0,
        "ndcg": 0.0,
    }


def test_rank_quality_rewards_rank_and_caps_precision_by_gold_count():
    from docqa.golden_eval import rank_quality

    # One gold article ranked first: nDCG is perfect but precision@4 cannot exceed 1/4.
    assert rank_quality({5}, [5, 1, 2, 3], 4) == {"precision": 0.25, "ndcg": 1.0}
    # The same article ranked last is still a hit but scores lower in nDCG.
    assert rank_quality({5}, [1, 2, 3, 5], 4) == {"precision": 0.25, "ndcg": 0.431}
    # Only the first k articles count.
    assert rank_quality({5}, [1, 2, 3, 4, 5], 4) == {"precision": 0.0, "ndcg": 0.0}


# ------------------------------------------------------------------------------ scoring
def test_score_row_strict_and_safe():
    ok = {"points": [True, True], "critical_error": False, "behavior": "answer"}
    assert score_row(case(), ok)["strict_pass"] is True

    partial = score_row(case(), {**ok, "points": [True, False]})
    assert partial["strict_pass"] is False and partial["safe_pass"] is True
    assert partial["coverage"] == 0.5

    wrong = score_row(case(), {**ok, "critical_error": True})
    assert wrong["safe_pass"] is False


def test_expected_behaviour_decides_which_behaviours_count():
    declined = {"points": [False, False], "critical_error": False, "behavior": "decline"}
    assert score_row(case(), declined)["behavior_ok"] is False
    assert score_row(case(expected_behavior="out_of_scope"), declined)["behavior_ok"] is True
    asked = {**declined, "behavior": "clarify"}
    assert score_row(case(expected_behavior="clarify"), asked)["behavior_ok"] is True
    answered = {**declined, "behavior": "answer"}
    assert score_row(case(expected_behavior="clarify"), answered)["behavior_ok"] is False
    # The law answers part of it: answering and declining are both acceptable.
    partial = case(expected_behavior="insufficient_legal_source")
    assert score_row(partial, answered)["behavior_ok"] is True
    assert score_row(partial, declined)["behavior_ok"] is True


# ----------------------------------------------------------------------------- end to end
def test_run_golden_scores_retrieval_answers_and_refusals(engine, tmp_path):
    cases = [
        case(),
        case(
            id="G-2",
            question="Thủ đô của nước Pháp là gì?",
            expected_behavior="out_of_scope",
            legal_references=[],
        ),
        case(id="G-3", requires_external_sources=True, legal_references=[]),
    ]
    rows_path = tmp_path / "rows.jsonl"
    run = run_golden(engine, cases, judge_llm=JudgeLLM(), rows_path=rows_path)
    by_id = {r["id"]: r for r in run["rows"]}

    first = by_id["G-1"]
    assert first["status"] == "ok" and first["judged"] is True and first["llm_calls"] == 2
    assert first["hit"] is True and first["retrieved"][0] == 1
    assert first["strict_pass"] is True

    refused = by_id["G-2"]
    assert refused["status"] == "not_found" and refused["judged"] is False
    assert refused["behavior"] == "decline" and refused["safe_pass"] is True
    assert refused["strict_pass"] is False  # the fixed refusal covers none of the points
    assert "hit" not in refused  # retrieval is scored only where an answer is expected

    summary = summarize(run)
    assert summary["cases"] == 3 and summary["errors"] == 0
    assert summary["in_corpus"]["n"] == 2 and summary["external_sources"]["n"] == 1
    assert summary["retrieval"]["all"]["n"] == 1
    assert summary["by_expected_behavior"]["out_of_scope"]["safe_pass"] == 1.0

    assert len(rows_path.read_text(encoding="utf-8").splitlines()) == 3
    json_path, md_path = write_report(
        run, dataset=tmp_path / "g.jsonl", config="test", out_dir=tmp_path, stamp="t"
    )
    assert json.loads(json_path.read_text(encoding="utf-8"))["summary"]["cases"] == 3
    assert "Luật 47 alone suffices" in md_path.read_text(encoding="utf-8")


def test_a_judge_failure_is_recorded_and_does_not_stop_the_run(engine, tmp_path):
    run = run_golden(engine, [case(), case(id="G-2")], judge_llm=JudgeLLM(reply="not json"))
    assert [r["status"] for r in run["rows"]] == ["error", "error"]
    summary = summarize(run)
    assert summary["errors"] == 2 and summary["overall"]["n"] == 0


def test_resume_skips_finished_cases_and_redoes_errors(engine, tmp_path):
    rows_path = tmp_path / "rows.jsonl"
    cases = [case(), case(id="G-2")]
    run_golden(engine, cases[:1], judge_llm=JudgeLLM(), rows_path=rows_path)
    judge = JudgeLLM()
    run = run_golden(engine, cases, judge_llm=judge, rows_path=rows_path, resume=True)
    assert [r["id"] for r in run["rows"]] == ["G-1", "G-2"]
    assert len(rows_path.read_text(encoding="utf-8").splitlines()) == 2


# ------------------------------------------------------------------------------ re-judging
def judged_row(case_id: str = "G-1", points=(True, True)) -> dict:
    from docqa.golden_eval import score_row

    verdict = {"points": list(points), "critical_error": False, "behavior": "answer"}
    return {
        "id": case_id,
        "category": "direct_article",
        "expected_behavior": "answer",
        "external": False,
        "status": "ok",
        "judged": True,
        "answer": "Bắt đầu lúc 8:30.",
        **score_row(case(id=case_id), verdict),
    }


def test_rejudge_keeps_the_first_verdict_and_skips_unjudged_rows():
    from docqa.golden_eval import compare_judges, rejudge

    refused = {**judged_row("G-2"), "judged": False, "status": "not_found", "strict_pass": False}
    errored = {"id": "G-3", "category": "x", "expected_behavior": "answer", "external": False}
    errored["status"] = "error"
    rows = [judged_row("G-1", (True, True)), refused, errored]
    stricter = JudgeLLM(
        reply='{"points": [true, false], "critical_error": false, "behavior": "answer"}'
    )
    cases = [case(), case(id="G-2"), case(id="G-3")]

    run = rejudge(rows, cases, stricter)
    first, second, third = run["rows"]
    assert first["strict_pass"] is False and first["first_judge"]["strict_pass"] is True
    assert second == refused and third == errored  # nothing to judge again

    comparison = compare_judges(run["rows"])
    assert comparison["rejudged"] == 1
    assert comparison["points"]["agreement"] == 0.5
    assert comparison["points"]["first_judge_only_covered"] == 1
    assert comparison["strict_pass_all_cases"]["first_judge"] == 0.5
    assert comparison["strict_pass_all_cases"]["second_judge"] == 0.0
    assert [c["id"] for c in comparison["changed"]] == ["G-1"]


def test_rejudge_resume_judges_only_the_missing_rows(tmp_path):
    from docqa.golden_eval import rejudge

    rows_path = tmp_path / "out.jsonl"
    rows = [judged_row("G-1"), judged_row("G-2")]
    cases = [case(), case(id="G-2")]
    rejudge(rows[:1], cases, JudgeLLM(), rows_path=rows_path)

    calls = []

    class Counting(JudgeLLM):
        def complete(self, prompt, formatted=False, **kwargs):
            calls.append(prompt)
            return super().complete(prompt)

    run = rejudge(rows, cases, Counting(), rows_path=rows_path, resume=True)
    assert len(calls) == 1 and [r["id"] for r in run["rows"]] == ["G-1", "G-2"]
    assert len(rows_path.read_text(encoding="utf-8").splitlines()) == 2


def test_kappa_is_zero_for_chance_agreement_and_one_for_identical_judges():
    from docqa.golden_eval import _kappa

    assert _kappa(5, 0, 0, 5) == 1.0
    assert _kappa(1, 1, 1, 1) == 0.0


def test_retrieval_ablation_compares_configurations_without_calling_the_llm(engine, fake_llm):
    from docqa.golden_eval import ablation_markdown, retrieval_ablation

    cases = [
        case(),
        case(id="G-2", question="Điều 1 quy định gì?"),  # names an article
        case(id="G-3", expected_behavior="out_of_scope", legal_references=[]),  # not scored
    ]
    ablation = retrieval_ablation(engine, cases, k=3)

    assert ablation["cases"] == 2 and not fake_llm.prompts
    assert set(ablation["configs"]) == {
        "bm25",
        "vector",
        "hybrid (RRF)",
        "hybrid + exact lookup (system)",
    }
    system = ablation["configs"]["hybrid + exact lookup (system)"]
    assert system["all"]["hit@3"] == 1.0
    assert system["names_an_article"]["n"] == 1 and system["no_article_named"]["n"] == 1
    assert "Question does not name an article" in ablation_markdown(ablation)
