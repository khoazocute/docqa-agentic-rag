---
name: llamaindex-document-agent
description: Maintain and extend the DocQA Land Law project (LlamaIndex hybrid RAG over the Vietnamese Land Law, answers citing articles and clauses). Use when changing ingestion, chunking, retrieval, prompts, conversation memory, the API or the evaluation sets.
---

# DocQA maintenance skill

## Where things are

| Task | File |
|---|---|
| Change how the law is parsed or chunked (Chương, Điều, Khoản, Điểm) | `src/docqa/structure.py` |
| Change citations, article references in questions | `src/docqa/legal.py` |
| Change the answer prompt or citation handling | `src/docqa/prompts.py` |
| Change retrieval (modes, fusion, BM25 setup) | `src/docqa/retrieval.py` |
| Change exact article lookup, grouping by article, sync | `src/docqa/engine.py` |
| Change follow-up rewriting or sessions | `src/docqa/memory.py`, `src/docqa/conversation.py` |
| Change persistence | `src/docqa/storage.py` |
| Add a setting | `src/docqa/config.py` and `.env.example` and the README table |
| Add an endpoint | `src/docqa/api/app.py` and `tests/test_api.py` |

## Workflow for quality changes

1. Run a baseline: `docqa eval --out eval/results` and `docqa multiturn-eval` (needs
   `GOOGLE_API_KEY` for answers; `--retrieval-only` for retrieval alone).
2. Make the change.
3. Re-run the evaluation and compare Hit@k, MRR, answer accuracy, correct and false rejection.
4. Add questions to `eval/legal/luat_dat_dai_2026.jsonl` for any new failure mode. Each
   answerable case needs `source`, `evidence` (a phrase that appears verbatim in the law) and
   `answer_keywords`.

## Done criteria

- `ruff check src tests ui` and `pytest` pass offline.
- The README and `docs/` describe the actual behaviour.
