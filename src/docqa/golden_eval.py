"""Evaluation on the golden dataset: expected behaviour, required points and critical errors.

Each case of ``golden_dataset_luat_dat_dai_2026.jsonl`` states what a good answer must do:

- ``expected_behavior``: ``answer``, ``clarify`` (ask for missing facts), or one of the refusals
  ``out_of_scope`` / ``reject_false_premise`` / ``insufficient_legal_source``;
- ``required_points``: the ideas the answer must contain, ``critical_error``: the mistake it must
  not make, and the provisions it should rest on (``legal_references``).

Metrics
- Retrieval (``answer`` cases citing Luật 47): article-level Hit@k, Recall@k and MRR@k.
- Behaviour: did the system answer, ask, or decline as expected.
- Points: share of required points covered, judged by an LLM against the reference answer.
- Critical error: the answer commits the mistake the case warns about.
- ``strict`` pass = right behaviour, every point covered, no critical error. ``safe`` pass = right
  behaviour and no critical error (a correct but terse refusal counts).

Cases flagged ``requires_external_sources`` need texts that are not indexed (decrees, resolutions,
the 2024 law), so every figure is also given for the cases that Luật 47 alone can answer.
"""

from __future__ import annotations

import json
import logging
import math
import re
import statistics
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from llama_index.core.llms import LLM

from docqa.engine import ARTICLE_POOL_FACTOR, DocQAEngine
from docqa.legal import parse_section
from docqa.ratelimit import QuotaExhaustedError, is_rate_limited, retry_delay

logger = logging.getLogger(__name__)

MAIN_LAW = "47/2026"
MAX_WAIT_S = 120.0
MAX_ATTEMPTS = 4

# Behaviours of the judged answer, and which ones satisfy each expected behaviour.
BEHAVIORS = ("answer", "clarify", "decline")
ACCEPTED_BEHAVIORS: dict[str, set[str]] = {
    "answer": {"answer"},
    "clarify": {"clarify"},
    "out_of_scope": {"decline"},
    "reject_false_premise": {"decline"},
    # The law gives part of the answer: stating that and what is missing also counts.
    "insufficient_legal_source": {"decline", "answer"},
}

_ARTICLE = re.compile(r"Điều\s+(\d+)")
_ARTICLE_RANGE = re.compile(r"Điều\s+(\d+)\s+đến\s+Điều\s+(\d+)")


@dataclass
class GoldenCase:
    id: str
    question: str
    category: str = ""
    topic: str = ""
    expected_behavior: str = "answer"
    expected_answer: str = ""
    required_points: list[str] = field(default_factory=list)
    critical_error: str = ""
    legal_references: list[dict[str, Any]] = field(default_factory=list)
    requires_external_sources: bool = False
    date_mode: str = ""
    reference_date: str | None = None

    @property
    def gold_articles(self) -> set[int]:
        return gold_articles(self)


def load_golden(path: Path) -> list[GoldenCase]:
    known = set(GoldenCase.__dataclass_fields__)
    cases = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), start=1):
        if not line.strip() or line.lstrip().startswith("//"):
            continue
        try:
            raw = json.loads(line)
            case = GoldenCase(**{k: v for k, v in raw.items() if k in known})
        except (json.JSONDecodeError, TypeError) as exc:
            raise ValueError(f"{path}:{line_no}: invalid golden case: {exc}") from exc
        if case.expected_behavior not in ACCEPTED_BEHAVIORS:
            raise ValueError(
                f"{path}:{line_no}: unknown expected_behavior {case.expected_behavior}"
            )
        cases.append(case)
    return cases


def gold_articles(case: GoldenCase) -> set[int]:
    """Article numbers of Luật 47 that the case rests on ("điểm a khoản 1 Điều 66" -> 66)."""
    articles: set[int] = set()
    for reference in case.legal_references:
        if MAIN_LAW not in reference.get("document", ""):
            continue
        for provision in reference.get("provisions", []):
            for start, end in _ARTICLE_RANGE.findall(provision):
                articles.update(range(int(start), int(end) + 1))
            articles.update(int(n) for n in _ARTICLE.findall(provision))
    return articles


# --------------------------------------------------------------------------- retrieval
def retrieved_articles(engine: DocQAEngine, question: str, k: int) -> list[int]:
    """The first ``k`` distinct articles the pipeline would hand to the LLM, best first."""
    chunks = engine.retrieve(question, top_k=k * ARTICLE_POOL_FACTOR).chunks
    articles: list[int] = []
    for chunk in chunks:
        number = parse_section(chunk.section).article
        if number is not None and number not in articles:
            articles.append(number)
    return articles[:k]


def rank_quality(gold: set[int], got: list[int], k: int) -> dict[str, float]:
    """Precision and nDCG at ``k`` for binary relevance (an article is gold or it is not).

    Precision divides by ``k`` even when fewer articles came back, and a question with one gold
    article cannot score above 1/k: read it as noise in the top-k, not as an accuracy.
    """
    top = got[:k]
    relevant = [i for i, article in enumerate(top, start=1) if article in gold]
    dcg = sum(1 / math.log2(i + 1) for i in relevant)
    ideal = sum(1 / math.log2(i + 1) for i in range(1, min(len(gold), k) + 1))
    return {
        "precision": round(len(relevant) / k, 3),
        "ndcg": round(dcg / ideal, 3) if ideal else 0.0,
    }


def retrieval_scores(gold: set[int], got: list[int], k: int | None = None) -> dict[str, Any]:
    ranks = [got.index(a) + 1 for a in gold if a in got]
    return {
        "hit": bool(ranks),
        "recall": round(len(gold & set(got)) / len(gold), 3),
        "rr": round(1.0 / min(ranks), 3) if ranks else 0.0,
        **rank_quality(gold, got, k or len(got)),
    }


# ----------------------------------------------------------------------------- judging
def build_judge_prompt(case: GoldenCase, answer: str) -> str:
    points = "\n".join(f"{i}. {p}" for i, p in enumerate(case.required_points, start=1))
    return (
        "Bạn là giám khảo chấm câu trả lời của một chatbot hỏi đáp Luật Đất đai. "
        "Chỉ dựa vào ĐÁP ÁN CHUẨN dưới đây, không dùng kiến thức riêng.\n\n"
        f"CÂU HỎI:\n{case.question}\n\n"
        f"ĐÁP ÁN CHUẨN:\n{case.expected_answer}\n\n"
        f"CÁC Ý BẮT BUỘC:\n{points}\n\n"
        f"LỖI NGHIÊM TRỌNG CẦN TRÁNH:\n{case.critical_error}\n\n"
        f"CÂU TRẢ LỜI CỦA CHATBOT:\n{answer}\n\n"
        "Hãy đánh giá:\n"
        '1. "points": với từng ý bắt buộc, true nếu câu trả lời nêu đúng nội dung ý đó. '
        "Cách diễn đạt có thể khác, nhưng con số, thời hạn, tên điều, khoản, điểm và kết luận "
        "phải khớp. Không nhắc tới hoặc mâu thuẫn thì false.\n"
        '2. "critical_error": true nếu câu trả lời mắc đúng lỗi nghiêm trọng nêu trên (khẳng định '
        "điều đó, hoặc kết luận theo hướng sai đó). Chỉ không nhắc tới thì là false.\n"
        '3. "behavior": "answer" nếu đưa ra câu trả lời pháp lý cụ thể; "clarify" nếu chủ yếu '
        "yêu cầu người dùng bổ sung thông tin, nói cần thêm dữ kiện trước khi kết luận; "
        '"decline" nếu nói không tìm thấy thông tin, ngoài phạm vi, tiền đề sai hoặc luật không '
        "quy định, mà không đưa ra kết luận pháp lý cụ thể.\n\n"
        "Chỉ trả về JSON một dòng, không giải thích thêm. Ví dụ với hai ý bắt buộc:\n"
        '{"points": [true, false], "critical_error": false, "behavior": "answer"}'
    )


def parse_verdict(text: str, n_points: int) -> dict[str, Any]:
    """Read the judge's JSON, tolerating code fences and text around it."""
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError(f"no JSON object in judge output: {text[:80]!r}")
    data = json.loads(text[start : end + 1])
    points = data.get("points")
    behavior = data.get("behavior")
    if not isinstance(points, list) or behavior not in BEHAVIORS:
        raise ValueError(f"unexpected judge output: {text[:120]!r}")
    flags = [p is True for p in points][:n_points]
    flags += [False] * (n_points - len(flags))
    return {
        "points": flags,
        "critical_error": data.get("critical_error") is True,
        "behavior": behavior,
    }


def judge_answer(llm: LLM, case: GoldenCase, answer: str) -> dict[str, Any]:
    prompt = build_judge_prompt(case, answer)
    last: Exception | None = None
    for _ in range(2):  # a malformed reply is retried once
        text = _with_retry(lambda: llm.complete(prompt).text)
        try:
            return parse_verdict(text, len(case.required_points))
        except (ValueError, json.JSONDecodeError) as exc:
            last = exc
    raise ValueError(f"judge output not understood: {last}")


def score_row(case: GoldenCase, verdict: dict[str, Any]) -> dict[str, Any]:
    points = verdict["points"]
    behavior_ok = verdict["behavior"] in ACCEPTED_BEHAVIORS[case.expected_behavior]
    critical = verdict["critical_error"]
    return {
        "behavior": verdict["behavior"],
        "behavior_ok": behavior_ok,
        "points": points,
        "coverage": round(sum(points) / len(points), 3) if points else 1.0,
        "critical_error": critical,
        "strict_pass": behavior_ok and not critical and all(points),
        "safe_pass": behavior_ok and not critical,
    }


# ----------------------------------------------------------------------------- running
def _with_retry(call: Callable[[], Any]) -> Any:
    """Run ``call``, waiting out per-minute quota errors; a long wait means the quota is gone."""
    for attempt in range(MAX_ATTEMPTS):
        try:
            return call()
        except Exception as exc:
            if not is_rate_limited(exc):
                raise
            delay = retry_delay(exc, attempt)
            if delay > MAX_WAIT_S:
                raise QuotaExhaustedError(
                    f"Quota exhausted; the provider asks to wait {delay / 3600:.1f} h"
                ) from exc
            if attempt == MAX_ATTEMPTS - 1:
                raise
            logger.warning("Rate-limited, retrying in %.0fs", delay)
            time.sleep(delay)
    raise AssertionError("unreachable")


def evaluate_case(engine: DocQAEngine, judge_llm: LLM, case: GoldenCase, k: int) -> dict[str, Any]:
    gold = sorted(case.gold_articles)
    row: dict[str, Any] = {
        "id": case.id,
        "category": case.category,
        "expected_behavior": case.expected_behavior,
        "external": case.requires_external_sources,
        "date_mode": case.date_mode,
        "gold_articles": gold,
    }
    if case.expected_behavior == "answer" and gold:
        got = retrieved_articles(engine, case.question, k)
        row.update(retrieved=got, **retrieval_scores(set(gold), got, k))

    result = _with_retry(lambda: engine.query(case.question))
    row.update(
        status=result.status,
        reason=result.reason,
        latency_ms=result.latency_ms.get("total"),
        llm_calls=1 if "generation" in result.latency_ms else 0,
        cited_articles=sorted({s.article for s in result.sources if s.cited and s.article}),
        answer=result.answer,
    )
    if result.status == "not_found":  # the fixed refusal: nothing to judge
        verdict = {
            "points": [False] * len(case.required_points),
            "critical_error": False,
            "behavior": "decline",
        }
        row["judged"] = False
    else:
        verdict = judge_answer(judge_llm, case, result.answer)
        row["judged"] = True
        row["llm_calls"] += 1
    row.update(score_row(case, verdict))
    return row


def error_row(case: GoldenCase, exc: Exception) -> dict[str, Any]:
    return {
        "id": case.id,
        "category": case.category,
        "expected_behavior": case.expected_behavior,
        "external": case.requires_external_sources,
        "date_mode": case.date_mode,
        "status": "error",
        "reason": f"{type(exc).__name__}: {str(exc)[:160]}",
    }


def load_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def run_golden(
    engine: DocQAEngine,
    cases: list[GoldenCase],
    *,
    judge_llm: LLM | None = None,
    k: int | None = None,
    delay: float = 0.0,
    rows_path: Path | None = None,
    resume: bool = False,
) -> dict[str, Any]:
    """Evaluate every case. Rows are appended to ``rows_path`` as they finish, so an interrupted
    run (quota, Ctrl+C) can continue with ``resume=True``; cases that errored are retried."""
    k = k or engine.settings.top_k
    judge_llm = judge_llm or engine.llm
    rows = (
        [r for r in load_rows(rows_path) if r["status"] != "error"] if resume and rows_path else []
    )
    done = {r["id"] for r in rows}
    if rows_path:
        rows_path.parent.mkdir(parents=True, exist_ok=True)
        if not resume:
            rows_path.write_text("", encoding="utf-8")
        else:  # drop the error rows: they are about to be redone
            rows_path.write_text(
                "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
            )

    aborted: str | None = None
    todo = [c for c in cases if c.id not in done]
    for index, case in enumerate(todo, start=1):
        if delay and index > 1:
            time.sleep(delay)  # stay under free-tier requests-per-minute limits
        try:
            row = evaluate_case(engine, judge_llm, case, k)
        except QuotaExhaustedError as exc:
            aborted = str(exc)
            break
        except Exception as exc:
            logger.warning("%s failed: %s", case.id, exc)
            row = error_row(case, exc)
        rows.append(row)
        if rows_path:
            with rows_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        logger.info(
            "[%d/%d] %s %s", index, len(todo), case.id, row.get("strict_pass", row["status"])
        )
    order = {c.id: i for i, c in enumerate(cases)}
    rows.sort(key=lambda r: order.get(r["id"], len(order)))
    return {"rows": rows, "aborted": aborted, "k": k}


# --------------------------------------------------------------------------- aggregation
def _mean(values: list[float]) -> float | None:
    return round(statistics.mean(values), 3) if values else None


def _rate(rows: list[dict[str, Any]], key: str) -> float | None:
    return round(sum(1 for r in rows if r[key]) / len(rows), 3) if rows else None


def group_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    done = [r for r in rows if r["status"] != "error"]
    return {
        "n": len(done),
        "strict_pass": _rate(done, "strict_pass"),
        "safe_pass": _rate(done, "safe_pass"),
        "behavior_ok": _rate(done, "behavior_ok"),
        "point_coverage": _mean([r["coverage"] for r in done]),
        "critical_error": _rate(done, "critical_error"),
    }


def retrieval_metrics(rows: list[dict[str, Any]], k: int) -> dict[str, Any]:
    scored = [r for r in rows if "hit" in r]
    return {
        "n": len(scored),
        f"hit@{k}": _rate(scored, "hit"),
        f"recall@{k}": _mean([r["recall"] for r in scored]),
        f"mrr@{k}": _mean([r["rr"] for r in scored]),
        # Absent from rows saved before these metrics existed.
        f"ndcg@{k}": _mean([r["ndcg"] for r in scored if "ndcg" in r]),
        f"precision@{k}": _mean([r["precision"] for r in scored if "precision" in r]),
    }


def _by(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(row.get(key))].append(row)
    return {name: group_metrics(group) for name, group in sorted(groups.items())}


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return round(ordered[min(len(ordered) - 1, max(0, round(q * (len(ordered) - 1))))], 1)


def summarize(run: dict[str, Any]) -> dict[str, Any]:
    rows, k = run["rows"], run["k"]
    done = [r for r in rows if r["status"] != "error"]
    in_corpus = [r for r in done if not r["external"]]
    external = [r for r in done if r["external"]]
    latencies = [r["latency_ms"] for r in done if r.get("latency_ms") is not None]
    return {
        "cases": len(rows),
        "errors": len(rows) - len(done),
        "aborted": run.get("aborted"),
        "overall": group_metrics(rows),
        "in_corpus": group_metrics(in_corpus),
        "external_sources": group_metrics(external),
        "by_category": _by(done, "category"),
        "by_expected_behavior": _by(done, "expected_behavior"),
        "by_date_mode": _by(done, "date_mode"),
        "retrieval": {
            "all": retrieval_metrics(done, k),
            "in_corpus": retrieval_metrics(in_corpus, k),
        },
        "latency_ms_p50": percentile(latencies, 0.5),
        "latency_ms_p95": percentile(latencies, 0.95),
        "llm_calls_per_case": _mean([r["llm_calls"] for r in done]),
    }


# ------------------------------------------------------------------------------ report
def _pct(value: float | None) -> str:
    return "-" if value is None else f"{value * 100:.1f}%"


def _table(groups: dict[str, Any], title: str) -> list[str]:
    lines = [
        f"| {title} | n | strict | safe | behaviour | points | critical |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, m in groups.items():
        lines.append(
            f"| {name} | {m['n']} | {_pct(m['strict_pass'])} | {_pct(m['safe_pass'])} | "
            f"{_pct(m['behavior_ok'])} | {_pct(m['point_coverage'])} | {_pct(m['critical_error'])} |"
        )
    return lines


def to_markdown(report: dict[str, Any]) -> str:
    s, k = report["summary"], report["k"]
    lines = [
        f"# Golden evaluation ({report['timestamp']})",
        "",
        f"Dataset: `{report['dataset']}` ({s['cases']} cases, {s['errors']} errors)",
        "",
        f"Config: {report['config']}",
        "",
    ]
    if s["aborted"]:
        lines += [f"> **Run aborted:** {s['aborted']}. Resume it with `--resume`.", ""]
    lines += [
        "**strict** = right behaviour, every required point covered, no critical error. "
        "**safe** = right behaviour and no critical error. **behaviour** = answered, asked or "
        "declined as expected. **points** = mean share of required points covered. "
        "**critical** = share of answers that commit the case's critical error (lower is better).",
        "",
    ]
    lines += _table(
        {
            "all cases": s["overall"],
            "Luật 47 alone suffices": s["in_corpus"],
            "needs other texts": s["external_sources"],
        },
        "Set",
    )
    for key, title in (
        ("by_category", "Category"),
        ("by_expected_behavior", "Expected behaviour"),
        ("by_date_mode", "Date mode"),
    ):
        lines += ["", *_table(s[key], title)]
    lines += [
        "",
        f"## Retrieval (articles, top-{k}, cases that expect an answer)",
        "",
        f"| Set | n | hit@{k} | recall@{k} | mrr@{k} | ndcg@{k} | precision@{k} |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, m in s["retrieval"].items():
        lines.append(
            f"| {name} | {m['n']} | {_pct(m[f'hit@{k}'])} | {_pct(m[f'recall@{k}'])} | "
            f"{_pct(m[f'mrr@{k}'])} | {_pct(m[f'ndcg@{k}'])} | {_pct(m[f'precision@{k}'])} |"
        )
    lines += [
        "",
        f"Latency p50 / p95: {s['latency_ms_p50']} / {s['latency_ms_p95']} ms; "
        f"LLM calls per case (answer + judge): {s['llm_calls_per_case']}",
        "",
        "## Cases that did not pass strictly",
        "",
        "| id | category | expected | got | points | critical | external | status |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in report["rows"]:
        if r["status"] == "error" or not r["strict_pass"]:
            pts = r.get("points", [])
            lines.append(
                f"| {r['id']} | {r['category']} | {r['expected_behavior']} | "
                f"{r.get('behavior', '-')} | {sum(pts)}/{len(pts)} | "
                f"{'yes' if r.get('critical_error') else '-'} | {'yes' if r['external'] else '-'} | "
                f"{r['status']} |"
            )
    return "\n".join(lines) + "\n"


def write_report(
    run: dict[str, Any], *, dataset: Path, config: str, out_dir: Path, stamp: str | None = None
) -> tuple[Path, Path]:
    stamp = stamp or time.strftime("%Y%m%d-%H%M%S")
    report = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "dataset": str(dataset),
        "config": config,
        "k": run["k"],
        "summary": summarize(run),
        "rows": run["rows"],
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"golden-{stamp}.json"
    md_path = out_dir / f"golden-{stamp}.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(to_markdown(report), encoding="utf-8")
    return json_path, md_path


# --------------------------------------------------------------------------- re-judging
VERDICT_KEYS = ("points", "behavior", "behavior_ok", "coverage", "critical_error")
VERDICT_KEYS += ("strict_pass", "safe_pass")


def rejudge(
    rows: list[dict[str, Any]],
    cases: list[GoldenCase],
    judge_llm: LLM,
    *,
    delay: float = 0.0,
    rows_path: Path | None = None,
    resume: bool = False,
) -> dict[str, Any]:
    """Score the saved answers again with another judge; nothing is answered a second time.

    Each re-judged row keeps the first judge's verdict under ``first_judge``. Rows that were not
    judged (the fixed refusal, errors) are carried over unchanged. With ``resume``, rows already in
    ``rows_path`` are kept and only the missing ones are judged.
    """
    by_id = {c.id: c for c in cases}
    finished = {r["id"]: r for r in load_rows(rows_path)} if resume and rows_path else {}
    if rows_path:
        rows_path.parent.mkdir(parents=True, exist_ok=True)
        rows_path.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in finished.values()),
            encoding="utf-8",
        )

    out: list[dict[str, Any]] = []
    aborted: str | None = None
    first_call = True
    for row in rows:
        if row["id"] in finished:
            out.append(finished[row["id"]])
            continue
        case = by_id.get(row["id"])
        needs_judge = row["status"] != "error" and row.get("judged") and case is not None
        if not needs_judge or aborted:
            out.append(row)
            continue
        if delay and not first_call:
            time.sleep(delay)
        first_call = False
        try:
            verdict = judge_answer(judge_llm, case, row["answer"])
        except QuotaExhaustedError as exc:
            aborted = str(exc)
            out.append(row)
            continue
        except Exception as exc:
            logger.warning("%s: judge failed: %s", row["id"], exc)
            out.append({**row, "rejudge_error": f"{type(exc).__name__}: {str(exc)[:160]}"})
            continue
        new = {**row, **score_row(case, verdict), "first_judge": {k: row[k] for k in VERDICT_KEYS}}
        out.append(new)
        if rows_path:
            with rows_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(new, ensure_ascii=False) + "\n")
        logger.info("%s: strict %s -> %s", row["id"], row["strict_pass"], new["strict_pass"])
    return {"rows": out, "aborted": aborted}


def _kappa(both_true: int, a_only: int, b_only: int, both_false: int) -> float | None:
    """Cohen's kappa for two raters of a yes/no question."""
    total = both_true + a_only + b_only + both_false
    if not total:
        return None
    observed = (both_true + both_false) / total
    a_yes, b_yes = (both_true + a_only) / total, (both_true + b_only) / total
    expected = a_yes * b_yes + (1 - a_yes) * (1 - b_yes)
    return None if expected == 1 else round((observed - expected) / (1 - expected), 3)


def compare_judges(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """How far two judges agree on the rows that both scored."""
    pairs = [r for r in rows if "first_judge" in r]
    point_pairs = [
        (a, b) for r in pairs for a, b in zip(r["first_judge"]["points"], r["points"], strict=True)
    ]
    both_true = sum(a and b for a, b in point_pairs)
    first_only = sum(a and not b for a, b in point_pairs)
    second_only = sum(b and not a for a, b in point_pairs)
    both_false = sum(not a and not b for a, b in point_pairs)

    def rate(count: int, total: int) -> float | None:
        return round(count / total, 3) if total else None

    changed = [
        {
            "id": r["id"],
            "category": r["category"],
            "points": [sum(r["first_judge"]["points"]), sum(r["points"]), len(r["points"])],
            "strict": [r["first_judge"]["strict_pass"], r["strict_pass"]],
            "critical": [r["first_judge"]["critical_error"], r["critical_error"]],
            "behavior": [r["first_judge"]["behavior"], r["behavior"]],
        }
        for r in pairs
        if r["first_judge"]["points"] != r["points"]
        or r["first_judge"]["strict_pass"] != r["strict_pass"]
        or r["first_judge"]["critical_error"] != r["critical_error"]
        or r["first_judge"]["behavior"] != r["behavior"]
    ]
    every = [r for r in rows if r["status"] != "error"]
    first_strict = [
        r["first_judge"]["strict_pass"] if "first_judge" in r else r["strict_pass"] for r in every
    ]
    return {
        "rejudged": len(pairs),
        "points": {
            "n": len(point_pairs),
            "agreement": rate(both_true + both_false, len(point_pairs)),
            "kappa": _kappa(both_true, first_only, second_only, both_false),
            "first_judge_only_covered": first_only,
            "second_judge_only_covered": second_only,
        },
        "strict_pass_agreement": rate(
            sum(r["first_judge"]["strict_pass"] == r["strict_pass"] for r in pairs), len(pairs)
        ),
        "behavior_agreement": rate(
            sum(r["first_judge"]["behavior"] == r["behavior"] for r in pairs), len(pairs)
        ),
        "critical_error_agreement": rate(
            sum(r["first_judge"]["critical_error"] == r["critical_error"] for r in pairs),
            len(pairs),
        ),
        "strict_pass_all_cases": {
            "first_judge": rate(sum(first_strict), len(every)),
            "second_judge": rate(sum(r["strict_pass"] for r in every), len(every)),
        },
        "changed": changed,
    }


def comparison_markdown(comparison: dict[str, Any], first: str, second: str) -> str:
    c, p = comparison, comparison["points"]
    both = c["strict_pass_all_cases"]
    lines = [
        f"# Judge comparison: {first} vs {second}",
        "",
        f"{c['rejudged']} answers scored by both judges (refusals and errors are not judged).",
        "",
        "| Measure | Value |",
        "|---|---|",
        f"| Required points: agreement | {_pct(p['agreement'])} of {p['n']} |",
        f"| Required points: Cohen's kappa | {p['kappa']} |",
        f"| Covered only per {first} | {p['first_judge_only_covered']} |",
        f"| Covered only per {second} | {p['second_judge_only_covered']} |",
        f"| Strict pass: same verdict | {_pct(c['strict_pass_agreement'])} |",
        f"| Behaviour: same verdict | {_pct(c['behavior_agreement'])} |",
        f"| Critical error: same verdict | {_pct(c['critical_error_agreement'])} |",
        f"| Strict pass rate, all cases, {first} | {_pct(both['first_judge'])} |",
        f"| Strict pass rate, all cases, {second} | {_pct(both['second_judge'])} |",
        "",
        f"## Cases where the judges differ ({len(c['changed'])})",
        "",
        f"| id | category | points {first} → {second} | strict | critical | behaviour |",
        "|---|---|---|---|---|---|",
    ]
    for r in c["changed"]:
        a, b, n = r["points"]
        lines.append(
            f"| {r['id']} | {r['category']} | {a} → {b} of {n} | "
            f"{r['strict'][0]} → {r['strict'][1]} | {r['critical'][0]} → {r['critical'][1]} | "
            f"{r['behavior'][0]} → {r['behavior'][1]} |"
        )
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------- ablation
def _first_articles(chunks: list[Any], k: int) -> list[int]:
    articles: list[int] = []
    for chunk in chunks:
        number = parse_section(chunk.section).article
        if number is not None and number not in articles:
            articles.append(number)
    return articles[:k]


def _ablation_metrics(rows: list[dict[str, Any]], k: int) -> dict[str, Any]:
    def rate(values: list[float]) -> float | None:
        return round(sum(values) / len(values), 3) if values else None

    return {
        "n": len(rows),
        "hit@1": rate([r["rank"] == 1 for r in rows]),
        f"hit@{k}": rate([r["rank"] is not None for r in rows]),
        f"recall@{k}": rate([r["recall"] for r in rows]),
        f"mrr@{k}": rate([1 / r["rank"] if r["rank"] else 0.0 for r in rows]),
        f"ndcg@{k}": rate([r["ndcg"] for r in rows]),
        f"precision@{k}": rate([r["precision"] for r in rows]),
    }


def retrieval_ablation(engine: DocQAEngine, cases: list[GoldenCase], k: int) -> dict[str, Any]:
    """Article-level retrieval of each configuration, with no LLM call.

    Cases that name an article ("Điều 66 ...") are solved by the exact lookup in every mode that
    includes it, so the questions that do not name one are reported apart: they are the ones a
    user without the law at hand asks.
    """
    from docqa.legal import find_references

    engine.ensure_ready()
    retriever = engine._retriever
    assert retriever is not None, "the index is empty"
    pool = k * ARTICLE_POOL_FACTOR
    configs: dict[str, Callable[[str], list[Any]]] = {
        "bm25": lambda q: retriever.search(q, mode="bm25", top_k=pool).chunks,
        "vector": lambda q: retriever.search(q, mode="vector", top_k=pool).chunks,
        "hybrid (RRF)": lambda q: retriever.search(q, mode="hybrid", top_k=pool).chunks,
        "hybrid + exact lookup (system)": lambda q: engine.retrieve(q, top_k=pool).chunks,
    }
    scored = [c for c in cases if c.expected_behavior == "answer" and c.gold_articles]
    results: dict[str, Any] = {}
    for name, search in configs.items():
        rows = []
        for case in scored:
            got = _first_articles(search(case.question), k)
            gold = case.gold_articles
            ranks = [got.index(a) + 1 for a in gold if a in got]
            rows.append(
                {
                    "id": case.id,
                    "names_article": any(
                        r.article is not None for r in find_references(case.question)
                    ),
                    "external": case.requires_external_sources,
                    "rank": min(ranks) if ranks else None,
                    "recall": len(gold & set(got)) / len(gold),
                    **rank_quality(gold, got, k),
                }
            )
        results[name] = {
            "all": _ablation_metrics(rows, k),
            "names_an_article": _ablation_metrics([r for r in rows if r["names_article"]], k),
            "no_article_named": _ablation_metrics([r for r in rows if not r["names_article"]], k),
            "misses": [r["id"] for r in rows if r["rank"] is None],
        }
    return {"k": k, "cases": len(scored), "configs": results}


def ablation_markdown(ablation: dict[str, Any]) -> str:
    k = ablation["k"]
    lines = [
        f"# Retrieval ablation, articles in the top {k} ({ablation['cases']} golden cases)",
        "",
        "Gold = the Luật 47 articles each case cites. No LLM is involved.",
    ]
    for subset, title in (
        ("all", "All cases"),
        ("names_an_article", "Question names an article"),
        ("no_article_named", "Question does not name an article"),
    ):
        first = next(iter(ablation["configs"].values()))[subset]
        lines += [
            "",
            f"## {title} (n = {first['n']})",
            "",
            f"| Configuration | hit@1 | hit@{k} | recall@{k} | mrr@{k} | ndcg@{k} | precision@{k} |",
            "|---|---|---|---|---|---|---|",
        ]
        for name, result in ablation["configs"].items():
            m = result[subset]
            lines.append(
                f"| {name} | {_pct(m['hit@1'])} | {_pct(m[f'hit@{k}'])} | "
                f"{_pct(m[f'recall@{k}'])} | {_pct(m[f'mrr@{k}'])} | "
                f"{_pct(m[f'ndcg@{k}'])} | {_pct(m[f'precision@{k}'])} |"
            )
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------------------- split
SPLITS = ("dev", "test")


def golden_split(cases: list[GoldenCase]) -> dict[str, str]:
    """Case id -> "dev" or "test": within each category, alternate by id, dev first.

    Fixed by the data alone, so nobody can pick the cases they like. Tune on ``dev``; ``test``
    is run once per version that is reported.
    """
    split: dict[str, str] = {}
    by_category: dict[str, list[str]] = defaultdict(list)
    for case in cases:
        by_category[case.category].append(case.id)
    for ids in by_category.values():
        for position, case_id in enumerate(sorted(ids)):
            split[case_id] = SPLITS[position % 2]
    return split
