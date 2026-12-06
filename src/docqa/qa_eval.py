"""End-to-end answer evaluation on UIT-ViQuAD 2.0 in an open-domain setting.

UIT-ViQuAD 2.0 (VLSP 2021) is a reading-comprehension dataset: a question comes with its gold
paragraph, and about a third of the questions are unanswerable from it. Here the system is
given no paragraph: the validation articles are rebuilt into documents and indexed, and the
system must retrieve the evidence itself, as in "SQuAD-open" (DrQA). Results are therefore not
comparable with the VLSP leaderboard.

The system writes full, cited sentences, so the official extractive Exact Match would score
correct answers as wrong. Answers are scored with:
- token recall: share of the gold answer's tokens found in the answer, which tracks human
  judgement of generative QA better than EM/F1 (Adlakha et al., 2024);
- contains: the normalised gold answer appears verbatim;
- token F1, for reference (it penalises longer, still correct answers);
- retrieval hit: a retrieved chunk contains the gold answer (separates retrieval from generation
  errors);
- refusal: correct on unanswerable questions, false on answerable ones.

Caveat: unanswerable questions were written against one paragraph; in an open corpus another
paragraph of the same article may occasionally answer them, so correct refusal is a lower bound.
"""

from __future__ import annotations

import json
import random
import re
import time
import unicodedata
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from docqa.ir_metrics import bootstrap_ci
from docqa.prompts import REFUSAL_RE

_CITATION_RE = re.compile(r"\[#?[0-9a-fA-F]{1,32}\]|\[\d+\]")
_PUNCT_RE = re.compile(r"[^\w\s]", re.UNICODE)


@dataclass
class QACase:
    id: str
    question: str
    answers: list[str] = field(default_factory=list)  # empty for unanswerable questions
    title: str = ""

    @property
    def answerable(self) -> bool:
        return bool(self.answers)


def normalize(text: str) -> list[str]:
    """Lower-case, NFC, drop citations and punctuation, split into tokens (syllables)."""
    text = unicodedata.normalize("NFC", text).lower()
    text = _CITATION_RE.sub(" ", text)
    return _PUNCT_RE.sub(" ", text).split()


def token_recall(prediction: str, gold: str) -> float:
    gold_tokens = normalize(gold)
    if not gold_tokens:
        return 0.0
    common = Counter(normalize(prediction)) & Counter(gold_tokens)
    return sum(common.values()) / len(gold_tokens)


def token_f1(prediction: str, gold: str) -> float:
    pred, ref = normalize(prediction), normalize(gold)
    common = sum((Counter(pred) & Counter(ref)).values())
    if not pred or not ref or not common:
        return 0.0
    precision, recall = common / len(pred), common / len(ref)
    return 2 * precision * recall / (precision + recall)


def contains(prediction: str, gold: str) -> bool:
    return " ".join(normalize(gold)) in " ".join(normalize(prediction))


def refused(answer: str, not_found: str) -> bool:
    text = unicodedata.normalize("NFC", answer).lower()
    return unicodedata.normalize("NFC", not_found).lower() in text or bool(REFUSAL_RE.search(text))


def best_over_answers(metric: Callable[[str, str], float], prediction: str, answers: list[str]):
    return max(metric(prediction, gold) for gold in answers)


# ----------------------------------------------------------------------------- data
def load_viquad_cases(
    parquet: Path, n_answerable: int, n_unanswerable: int, seed: int = 42
) -> tuple[dict[str, str], list[QACase]]:
    """Articles (title -> text, paragraphs in order of first appearance) and a seeded sample."""
    import pyarrow.parquet as pq

    rows = pq.read_table(str(parquet)).to_pylist()
    paragraphs: dict[str, list[str]] = {}
    for row in rows:
        paras = paragraphs.setdefault(row["title"], [])
        if row["context"] not in paras:
            paras.append(row["context"])
    articles = {title: "\n\n".join(paras) for title, paras in paragraphs.items()}

    answerable, unanswerable = [], []
    for row in rows:
        answers = [a for a in ((row.get("answers") or {}).get("text") or []) if a.strip()]
        case = QACase(id=row["id"], question=row["question"], title=row["title"])
        if row.get("is_impossible"):
            unanswerable.append(case)
        elif answers:
            case.answers = list(dict.fromkeys(answers))
            answerable.append(case)
    rng = random.Random(seed)
    sample = rng.sample(answerable, min(n_answerable, len(answerable))) + rng.sample(
        unanswerable, min(n_unanswerable, len(unanswerable))
    )
    return articles, sample


def write_corpus(articles: dict[str, str], directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for title, text in articles.items():
        name = re.sub(r"[^\w\-]+", "_", unicodedata.normalize("NFC", title)).strip("_") or "doc"
        (directory / f"{name}.txt").write_text(f"{title}\n\n{text}\n", encoding="utf-8")


# ----------------------------------------------------------------------------- running
def evaluate(engine, cases: list[QACase], delay: float = 0.0) -> list[dict[str, Any]]:
    """Ask every question through the one-shot RAG path and score it."""
    from docqa.config import NOT_FOUND_MESSAGE

    rows = []
    for case in cases:
        start = time.perf_counter()
        try:
            result = engine.query(case.question)
            answer, status, error = result.answer, result.status, None
            chunks = engine.retrieve(case.question).chunks  # query embedding is cached
            retrieved = " ".join(c.text for c in chunks)
        except Exception as exc:  # recorded, not fatal: a quota error must not lose the run
            answer, status, error, retrieved = "", "error", f"{type(exc).__name__}: {exc}"[:200], ""
        row = {
            "id": case.id,
            "question": case.question,
            "answerable": case.answerable,
            "gold": case.answers,
            "answer": answer[:500],
            "status": status,
            "refused": refused(answer, NOT_FOUND_MESSAGE) if error is None else None,
            "error": error,
            "seconds": round(time.perf_counter() - start, 2),
        }
        if case.answerable and error is None:
            row["token_recall"] = round(best_over_answers(token_recall, answer, case.answers), 4)
            row["token_f1"] = round(best_over_answers(token_f1, answer, case.answers), 4)
            row["contains"] = any(contains(answer, g) for g in case.answers)
            row["retrieval_hit"] = any(contains(retrieved, g) for g in case.answers)
        rows.append(row)
        if delay:
            time.sleep(delay)
    return rows


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def stat(values: list[float]) -> dict[str, float] | None:
        if not values:
            return None
        low, high = bootstrap_ci(values)
        return {
            "mean": round(sum(values) / len(values), 4),
            "ci_low": round(low, 4),
            "ci_high": round(high, 4),
            "n": len(values),
        }

    ok = [r for r in rows if r["error"] is None]
    answerable = [r for r in ok if r["answerable"]]
    unanswerable = [r for r in ok if not r["answerable"]]
    return {
        "token_recall": stat([r["token_recall"] for r in answerable]),
        "contains": stat([float(r["contains"]) for r in answerable]),
        "token_f1": stat([r["token_f1"] for r in answerable]),
        "retrieval_hit": stat([float(r["retrieval_hit"]) for r in answerable]),
        "false_refusal": stat([float(r["refused"]) for r in answerable]),
        "correct_refusal": stat([float(r["refused"]) for r in unanswerable]),
        "errors": len(rows) - len(ok),
    }


def to_markdown(summary: dict[str, Any], config: dict[str, Any]) -> str:
    labels = {
        "token_recall": "Token recall (answerable)",
        "contains": "Contains gold answer (answerable)",
        "token_f1": "Token F1 (answerable)",
        "retrieval_hit": "Retrieval hit (answerable)",
        "false_refusal": "False refusal (answerable)",
        "correct_refusal": "Correct refusal (unanswerable)",
    }
    lines = [
        "Config: " + ", ".join(f"{k}=`{v}`" for k, v in config.items()),
        "",
        "| Metric | Mean | 95% CI | n |",
        "|---|---|---|---|",
    ]
    for key, label in labels.items():
        value = summary.get(key)
        if value:
            lines.append(
                f"| {label} | {value['mean']:.3f} | {value['ci_low']:.3f}–{value['ci_high']:.3f} "
                f"| {value['n']} |"
            )
    lines.append(f"\nErrors (not scored): {summary['errors']}")
    return "\n".join(lines)


def write_report(
    rows: list[dict[str, Any]], summary: dict[str, Any], config: dict[str, Any], out_dir: Path
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = out_dir / f"qa-viquad-{stamp}.md"
    path.write_text(
        f"# UIT-ViQuAD 2.0, open-domain answers ({stamp})\n\n{to_markdown(summary, config)}\n",
        encoding="utf-8",
    )
    (out_dir / f"qa-viquad-{stamp}.json").write_text(
        json.dumps(
            {"config": config, "summary": summary, "rows": rows}, ensure_ascii=False, indent=2
        ),
        encoding="utf-8",
    )
    return path
