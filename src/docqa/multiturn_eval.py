"""Multi-turn retrieval evaluation: does memory make follow-up questions retrievable?

Each conversation is a list of turns labelled with the legal reference that answers them
("Điều 63 khoản 2"). Every turn is retrieved three ways:

* ``none``: the question as written (no memory),
* ``rules``: follow-ups resolved by the rules against the conversation's focus,
* ``rules+llm``: rules, then the LLM rewrite for questions that still depend on context.

A turn is a hit when a retrieved chunk is part of the referenced text (``legal.matches``).
Retrieval only: no answer is generated, so the numbers isolate the memory's contribution.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from docqa.engine import DocQAEngine
from docqa.legal import find_references, matches
from docqa.memory import Focus, Turn, focus_after_turn, resolve_question
from docqa.prompts import snippet

STRATEGIES = ("none", "rules", "rules+llm")


@dataclass
class EvalTurn:
    question: str
    reference: str
    kind: str  # first | rule | llm | standalone | explicit


@dataclass
class Conversation:
    id: str
    turns: list[EvalTurn]
    topic: str = ""


@dataclass
class TurnResult:
    conversation: str
    index: int
    kind: str
    question: str
    standalone: str
    rewrite: str
    hit_at_1: bool
    hit_at_k: bool
    retrieved: list[str] = field(default_factory=list)


def load_conversations(path: Path) -> list[Conversation]:
    conversations = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip().startswith("{"):
            data = json.loads(line)
            turns = [EvalTurn(**t) for t in data["turns"]]
            conversations.append(Conversation(data["id"], turns, data.get("topic", "")))
    return conversations


def run_strategy(
    engine: DocQAEngine, conversations: list[Conversation], strategy: str, top_k: int
) -> list[TurnResult]:
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown strategy {strategy!r}; expected one of {STRATEGIES}")
    llm = engine.llm if strategy == "rules+llm" else None
    results = []
    for conversation in conversations:
        focus, history = Focus(), []
        for index, turn in enumerate(conversation.turns):
            if strategy == "none":
                standalone, how = turn.question, "none"
            else:
                standalone, how = resolve_question(
                    turn.question, focus, history, llm=llm, window=engine.settings.memory_turns
                )
            chunks = engine.retrieve(standalone, top_k=top_k).chunks
            refs = [r for r in find_references(turn.reference) if r.article is not None]
            hits = [any(matches(c.section, r) for r in refs) for c in chunks]
            results.append(
                TurnResult(
                    conversation=conversation.id,
                    index=index,
                    kind=turn.kind,
                    question=turn.question,
                    standalone=standalone,
                    rewrite=how,
                    hit_at_1=bool(hits[:1] and hits[0]),
                    hit_at_k=any(hits),
                    retrieved=[(c.section or "").rsplit(" > ", 2)[-1] for c in chunks[:3]],
                )
            )
            top = chunks[0] if chunks else None
            focus = focus_after_turn(standalone, [top.section] if top else [], focus)
            # Retrieval-only run: the top excerpt stands in for the assistant's answer.
            history.append(
                Turn(turn.question, standalone, how, snippet(top.text, 300) if top else "", "ok")
            )
    return results


def summarize(results: list[TurnResult]) -> dict:
    def rates(rows: list[TurnResult]) -> dict:
        n = len(rows)
        return {
            "n": n,
            "hit@1": round(sum(r.hit_at_1 for r in rows) / n, 3) if n else None,
            "hit@k": round(sum(r.hit_at_k for r in rows) / n, 3) if n else None,
        }

    by_kind: dict[str, list[TurnResult]] = defaultdict(list)
    for r in results:
        by_kind[r.kind].append(r)
    follow_ups = [r for r in results if r.index > 0]
    return {
        "all_turns": rates(results),
        "follow_ups": rates(follow_ups),
        "by_kind": {kind: rates(rows) for kind, rows in sorted(by_kind.items())},
        "rewrites": {
            how: sum(r.rewrite == how for r in follow_ups) for how in ("none", "rule", "llm")
        },
    }
