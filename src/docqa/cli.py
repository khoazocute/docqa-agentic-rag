"""Command line interface: ``docqa sync | rebuild | stats | docs | ask | eval | golden-eval |
golden-rejudge | multiturn-eval | serve | web``."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

from docqa.config import RETRIEVAL_MODES

LEGAL_EVAL_SET = Path("eval/legal/luat_dat_dai_2026.jsonl")
MULTITURN_EVAL_SET = Path("eval/legal/multiturn_luat_dat_dai_2026.jsonl")
GOLDEN_EVAL_SET = Path("data/golden_dataset_luat_dat_dai_2026.jsonl")


def _configure_logging() -> None:
    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        force=True,
    )
    for noisy in ("llama_index", "httpx", "httpcore", "google_genai", "qdrant_client", "bm25s"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def _print(data) -> None:
    if hasattr(data, "model_dump"):
        data = data.model_dump()
    elif isinstance(data, list):
        data = [d.model_dump() if hasattr(d, "model_dump") else d for d in data]
    print(json.dumps(data, ensure_ascii=False, indent=2))


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(prog="docqa", description="Hỏi đáp Luật Đất đai (RAG)")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("sync", help="Incrementally index new/changed/deleted files in DATA_DIR")
    sub.add_parser("rebuild", help="Re-embed every document into a new index version")
    sub.add_parser("stats", help="Show index statistics")
    sub.add_parser("docs", help="List indexed documents")

    ask = sub.add_parser("ask", help="Ask one question")
    ask.add_argument("question")
    ask.add_argument("--json", action="store_true", help="Print the raw JSON result")

    ev = sub.add_parser("eval", help="Evaluate retrieval and answers on the labelled legal set")
    ev.add_argument("--dataset", type=Path, default=LEGAL_EVAL_SET)
    ev.add_argument("--modes", default="vector,bm25,hybrid", help="Retrieval modes to compare")
    ev.add_argument("--k", type=int, default=None, help="Top-k (default: TOP_K)")
    ev.add_argument("--retrieval-only", action="store_true", help="Skip LLM answer generation")
    ev.add_argument("--judge", action="store_true", help="Add LLM-as-judge faithfulness")
    ev.add_argument(
        "--delay", type=float, default=0.0, help="Seconds between LLM calls (free-tier rate limits)"
    )
    ev.add_argument(
        "--kinds",
        default="",
        help="Only answer these question kinds: single,multi_hop,unanswerable (default: all)",
    )
    ev.add_argument("--limit", type=int, default=None, help="Answer at most N questions")
    ev.add_argument("--out", type=Path, default=Path("eval/results"))

    gd = sub.add_parser(
        "golden-eval",
        help="Evaluate on the golden dataset: behaviour, required points, critical errors",
    )
    gd.add_argument("--dataset", type=Path, default=GOLDEN_EVAL_SET)
    gd.add_argument(
        "--delay", type=float, default=2.0, help="Seconds between cases (free-tier rate limits)"
    )
    gd.add_argument("--limit", type=int, default=None, help="Evaluate at most N cases")
    gd.add_argument("--categories", default="", help="Only these categories, comma-separated")
    gd.add_argument(
        "--split",
        choices=("dev", "test", "all"),
        default="all",
        help="dev: for tuning; test: run once per reported version (default: all)",
    )
    gd.add_argument(
        "--retrieval-only",
        action="store_true",
        help="Only compare retrieval configurations (BM25, vector, hybrid); no LLM call",
    )
    gd.add_argument(
        "--judge-model", default=None, help="LLM model for the judge (default: LLM_MODEL)"
    )
    gd.add_argument(
        "--resume", type=Path, default=None, help="Rows file (golden-*.rows.jsonl) to continue"
    )
    gd.add_argument("--out", type=Path, default=Path("eval/results"))

    rj = sub.add_parser(
        "golden-rejudge",
        help="Score the answers of a golden-eval run again with another judge model",
    )
    rj.add_argument("rows", type=Path, help="golden-*.rows.jsonl written by golden-eval")
    rj.add_argument("--judge-model", required=True, help="Model that scores the saved answers")
    rj.add_argument("--dataset", type=Path, default=GOLDEN_EVAL_SET)
    rj.add_argument("--delay", type=float, default=2.0, help="Seconds between judge calls")
    rj.add_argument("--resume", type=Path, default=None, help="Rows file of an interrupted run")
    rj.add_argument("--out", type=Path, default=Path("eval/results"))

    mt = sub.add_parser(
        "multiturn-eval", help="Follow-up retrieval with and without conversation memory"
    )
    mt.add_argument("dataset", type=Path, nargs="?", default=MULTITURN_EVAL_SET)
    mt.add_argument("--strategies", default="none,rules", help="none,rules,rules+llm")
    mt.add_argument("--top-k", type=int, default=6)
    mt.add_argument("--out", type=Path, default=Path("eval/results"))

    serve = sub.add_parser("serve", help="Run the REST API")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--reload", action="store_true")

    web = sub.add_parser("web", help="Run the browser UI against a running DocQA API")
    web.add_argument("--api-url", default=os.getenv("API_URL", "http://127.0.0.1:8000"))
    web.add_argument("--host", default="127.0.0.1")
    web.add_argument("--port", type=int, default=8501)

    args = parser.parse_args(argv)
    _configure_logging()

    if args.command == "serve":
        import uvicorn

        uvicorn.run("docqa.api.app:app", host=args.host, port=args.port, reload=args.reload)
        return 0

    if args.command == "web":
        import uvicorn

        from docqa.api.web_server import create_web_app

        uvicorn.run(create_web_app(args.api_url), host=args.host, port=args.port)
        return 0

    if args.command == "golden-rejudge":  # needs no index, so it can run beside a server
        return _golden_rejudge(args, parser)

    from docqa.engine import get_engine

    engine = get_engine()

    if args.command == "sync":
        _print(engine.sync())
    elif args.command == "rebuild":
        _print(engine.rebuild())
    elif args.command == "stats":
        _print(engine.stats())
    elif args.command == "docs":
        _print(engine.list_documents())
    elif args.command == "ask":
        result = engine.query(args.question)
        if args.json:
            _print(result)
        else:
            print(result.answer)
            for source in result.sources:
                mark = "*" if source.cited else " "
                where = source.citation or source.section or source.file
                print(f" {mark}[{source.id}] {where}  score={source.score}")
            print(f"\nstatus={result.status} latency={result.latency_ms}")
    elif args.command == "multiturn-eval":
        return _multiturn_eval(engine, args, parser)
    elif args.command == "golden-eval":
        return _golden_eval(engine, args, parser)
    elif args.command == "eval":
        from docqa.evaluation import run_evaluation, summary

        modes = [m.strip() for m in args.modes.split(",") if m.strip()]
        invalid = set(modes) - set(RETRIEVAL_MODES)
        if invalid:
            parser.error(f"unknown modes: {invalid}")
        report = run_evaluation(
            engine,
            args.dataset,
            modes=modes,
            k=args.k or engine.settings.top_k,
            retrieval_only=args.retrieval_only,
            judge=args.judge,
            delay=args.delay,
            kinds=[k.strip() for k in args.kinds.split(",") if k.strip()] or None,
            limit=args.limit,
            out_dir=args.out,
        )
        _print(summary(report))
        print(f"\nReport: {report.get('written_to')}")
    return 0


def _golden_eval(engine, args, parser) -> int:
    import time

    from docqa.golden_eval import load_golden, run_golden, summarize, write_report
    from docqa.providers import build_llm

    if not args.dataset.exists():
        parser.error(f"dataset not found: {args.dataset}")
    cases = load_golden(args.dataset)
    if args.retrieval_only:
        from docqa.golden_eval import ablation_markdown, retrieval_ablation

        ablation = retrieval_ablation(engine, cases, engine.settings.top_k)
        args.out.mkdir(parents=True, exist_ok=True)
        path = args.out / f"golden-retrieval-{time.strftime('%Y%m%d-%H%M%S')}"
        path.with_suffix(".json").write_text(json.dumps(ablation, indent=2), encoding="utf-8")
        path.with_suffix(".md").write_text(ablation_markdown(ablation), encoding="utf-8")
        print(ablation_markdown(ablation))
        print(f"Report: {path.with_suffix('.md')}")
        return 0
    if args.split != "all":
        from docqa.golden_eval import golden_split

        assignment = golden_split(cases)
        cases = [c for c in cases if assignment[c.id] == args.split]
    if args.categories:
        wanted = {c.strip() for c in args.categories.split(",") if c.strip()}
        if unknown := wanted - {c.category for c in cases}:
            parser.error(f"unknown categories: {sorted(unknown)}")
        cases = [c for c in cases if c.category in wanted]
    if args.limit:
        cases = cases[: args.limit]

    settings = engine.settings
    judge_llm = engine.llm
    judge_name = f"{settings.llm_provider}/{settings.llm_model}"
    if args.judge_model:
        judge_llm = build_llm(settings.with_overrides(llm_model=args.judge_model))
        judge_name = f"{settings.llm_provider}/{args.judge_model}"

    stamp = time.strftime("%Y%m%d-%H%M%S")
    args.out.mkdir(parents=True, exist_ok=True)
    rows_path = args.resume or args.out / f"golden-{stamp}.rows.jsonl"
    run = run_golden(
        engine,
        cases,
        judge_llm=judge_llm,
        delay=args.delay,
        rows_path=rows_path,
        resume=args.resume is not None,
    )
    config = (
        f"embed=`{settings.embed_provider}/{settings.embed_model}`, "
        f"llm=`{settings.llm_provider}/{settings.llm_model}`, judge=`{judge_name}`, "
        f"retrieval=`{settings.retrieval_mode}`, top_k={settings.top_k}, "
        f"min_similarity={settings.min_similarity}"
    )
    json_path, md_path = write_report(
        run, dataset=args.dataset, config=config, out_dir=args.out, stamp=stamp
    )
    _print(summarize(run))
    print(f"\nReport: {md_path}\nRows (for --resume): {rows_path}")
    return 2 if run["aborted"] else 0


def _golden_rejudge(args, parser) -> int:
    import time

    from docqa.config import Settings
    from docqa.golden_eval import (
        compare_judges,
        comparison_markdown,
        load_golden,
        load_rows,
        rejudge,
        summarize,
        write_report,
    )
    from docqa.providers import build_llm

    for path in (args.rows, args.dataset):
        if not path.exists():
            parser.error(f"not found: {path}")
    settings = Settings.from_env()
    first = f"{settings.llm_provider}/{settings.llm_model}"
    second = f"{settings.llm_provider}/{args.judge_model}"
    judge_llm = build_llm(settings.with_overrides(llm_model=args.judge_model))

    old_rows = load_rows(args.rows)
    k = max((len(r["retrieved"]) for r in old_rows if "retrieved" in r), default=settings.top_k)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    args.out.mkdir(parents=True, exist_ok=True)
    rows_path = args.resume or args.out / f"golden-rejudge-{stamp}.rows.jsonl"
    run = rejudge(
        old_rows,
        load_golden(args.dataset),
        judge_llm,
        delay=args.delay,
        rows_path=rows_path,
        resume=args.resume is not None,
    )
    run["k"] = k
    config = f"answers from {args.rows.name}; first judge `{first}`, second judge `{second}`"
    _, md_path = write_report(
        run, dataset=args.dataset, config=config, out_dir=args.out, stamp=f"rejudge-{stamp}"
    )
    comparison = compare_judges(run["rows"])
    compare_path = args.out / f"golden-judges-{stamp}.md"
    compare_path.write_text(comparison_markdown(comparison, first, second), encoding="utf-8")
    _print({"comparison": {k: v for k, v in comparison.items() if k != "changed"}})
    _print({"summary_second_judge": summarize(run)["overall"]})
    print(f"\nComparison: {compare_path}\nReport: {md_path}\nRows (for --resume): {rows_path}")
    return 2 if run["aborted"] else 0


def _multiturn_eval(engine, args, parser) -> int:
    import time
    from dataclasses import asdict

    from docqa.multiturn_eval import STRATEGIES, load_conversations, run_strategy, summarize

    strategies = [x.strip() for x in args.strategies.split(",") if x.strip()]
    if invalid := set(strategies) - set(STRATEGIES):
        parser.error(f"unknown strategies: {invalid}")
    conversations = load_conversations(args.dataset)
    report = {"dataset": str(args.dataset), "top_k": args.top_k, "strategies": {}}
    for strategy in strategies:
        results = run_strategy(engine, conversations, strategy, args.top_k)
        report["strategies"][strategy] = {
            "summary": summarize(results),
            "turns": [asdict(r) for r in results],
        }
        _print({strategy: report["strategies"][strategy]["summary"]})
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"multiturn-{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nReport: {path}")
    return 0
