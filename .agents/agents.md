# Guide for coding agents working on this repo

The project answers questions about the Vietnamese Land Law (Luật Đất đai 47/2026/QH16) with a
LlamaIndex hybrid RAG pipeline. It indexes legal texts only.

## Layout

- `src/docqa/`: installable package (`pip install -e ".[dev]"`). All logic lives here.
- `ui/streamlit_app.py`: UI; talks to the REST API only.
- `tests/`: offline tests; fakes live in `tests/conftest.py`.
- `eval/legal/`: labelled questions on the Land Law (single turn and multi-turn).

## Rules

- Any change to ingestion must keep these invariants (covered by `tests/test_engine.py`):
  network calls happen before index mutation; writes go to a new version folder and then
  switch `CURRENT`; settings that affect vectors belong in `Settings.index_fingerprint()`.
- Chunks follow the law's own units (article, clause, point). A chunk never mixes two articles.
- Do not add hard-coded keyword rules for specific questions. Improve retrieval and prompts and
  measure the effect with `docqa eval` and `docqa multiturn-eval`.
- Never commit `.env`, `storage/` or files in `data/`.

## Checks before finishing

```bash
ruff check src tests ui && ruff format --check src tests ui
pytest
```
