# Architecture

## Layers

| Layer | Module | Responsibility |
|---|---|---|
| Interfaces | `ui/streamlit_app.py`, `src/docqa/api/app.py`, `src/docqa/cli.py` | Chat UI, REST API, CLI |
| Conversation | `src/docqa/conversation.py`, `src/docqa/memory.py` | Rewrites follow-ups into standalone questions; sessions in SQLite |
| Engine | `src/docqa/engine.py` | Single facade for ingestion, retrieval and answering; thread-safe; process-wide singleton via `get_engine()` |
| Legal references | `src/docqa/legal.py` | Parses "Điều 63 khoản 2" in questions and section labels; renders citations |
| Retrieval | `src/docqa/retrieval.py` | `HybridRetriever` (LlamaIndex `BaseRetriever`): vector + BM25 + Reciprocal Rank Fusion |
| Generation | `src/docqa/prompts.py`, `src/docqa/injection.py` | Numbered-context prompt (answer style and behaviour rules), refusal detection, citation parsing, injection defences |
| Ingestion | `src/docqa/documents.py`, `src/docqa/structure.py` | Legal parsing (Phần / Chương / Mục / Điều, clauses, points), stable ids, failure isolation |
| Persistence | `src/docqa/storage.py` | Versioned index folders, atomic `CURRENT` pointer, Qdrant collections (server or embedded), cleanup |
| Evaluation | `src/docqa/evaluation.py`, `src/docqa/golden_eval.py`, `src/docqa/multiturn_eval.py` | Labelled-set and golden-set evaluation (LLM judge, dev/test split, re-judging, retrieval ablation), follow-up retrieval |
| Config | `src/docqa/config.py`, `src/docqa/providers.py` | Env-based settings; BGE-M3 embeddings via Ollama (default), Gemini, or offline hashing; Gemini or Ollama for answers |

## Query path

```text
question (+ session_id)
  └─ ConversationService.ask                          (/conversation only; /query starts below)
       ├─ resolve_question       rules ("còn khoản 2?" → "Khoản 2 Điều 63 quy định gì?"), else LLM
       └─ DocQAEngine.query(standalone question)
            ├─ ensure_ready()     load/reload current index version (build if missing/incompatible)
            ├─ retrieve
            │    ├─ exact lookup  articles/clauses/points named in the question, score 1.0
            │    └─ hybrid        vector top-8 ┐
            │                     bm25  top-8  ┴─ RRF → 3 × top-k chunks (+ best cosine score)
            │                     (BM25 over one chapter/article when the UI filter is set)
            ├─ group by article   top-k articles; matched parts merged in reading order, or the whole
            │                     article (≤ 6000 chars) when EXPAND_ARTICLES and no clause is named
            ├─ notes              "Điều 128 does not exist in the text" when the question names a missing article
            ├─ similarity gate    best cosine < MIN_SIMILARITY → not_found + scope note
            │                     (skipped for exact hits and when a note exists)
            ├─ LLM.complete       numbered excerpts, cite [n] or [n:khoản.điểm]; answer, ask for missing
            │                     facts, or refuse with a reason (BEHAVIOR_RULES)
            └─ post-process       refusal → not_found (the model's explanation is kept); output guard; sources with article, clauses,
                                  citation ("Điều 63, Khoản 2"); latency per stage
       └─ focus_after_turn + store the turn (question, standalone question, answer, citations)
```

The history is only used to rewrite the question. The answer prompt sees the standalone question and the retrieved excerpts, never earlier answers.

## Ingestion and persistence

```text
DATA_DIR/** ─ discover_files (.docx, .pdf, .txt)
  └─ structure.read_blocks         python-docx / pypdf / text → heading, paragraph, table blocks
       not a legal text (< 3 "Điều N.") → reported in `failed`, not indexed
  └─ build_sections                heading path: "Chương V … > Điều 34. …"
  └─ merge_short_sections          articles always alone; chapter titles, signatures merged
  └─ legal_units                   long articles → groups of clauses / points under their lead-in
  └─ Document(id="<relative path>::<part>", metadata={source, file_name, section})
  └─ SentenceSplitter              only cuts a single point longer than CHUNK_SIZE
sync():
  known   = index.ref_doc_info          (documents currently indexed)
  added   = ids not in known
  updated = ids whose content hash changed
  deleted = known ids missing on disk (except files that failed to parse)
  1. split + embed added/updated chunks     ← network calls happen BEFORE any mutation
  2. delete updated/deleted ref docs, insert new nodes, store hashes
  3. commit: persist to storage/versions/<new>, write manifest, atomically switch CURRENT
  on failure: drop in-memory index → next call reloads the last committed version
```

`manifest.json` stores the *index fingerprint* (embedding provider and model, chunk size and overlap, vector store). If the current settings differ from it, the engine rebuilds instead of mixing incompatible vectors.

The full text of an article (`/legal/articles/{n}`) is parsed again from the source file on first use and cached, so the dialog shows the article exactly as written, not as chunked.

## Concurrency model

- One `RLock` per engine serializes ingestion (sync, rebuild, upload, delete).
- Queries take a snapshot of the current retriever object; a sync swaps the retriever atomically after commit.
- Several processes (API, CLI) can share `storage/`. Each process compares the `CURRENT` version with what it has loaded and reloads when it changes. Embedded Qdrant (`QDRANT_URL` empty) allows one process at a time.

## Testing strategy

All tests run offline:

- `FakeEmbedding` makes hashed bag-of-words vectors, so related Vietnamese texts really are closer.
- `FakeLLM` answers from the best-matching numbered excerpt or refuses, and echoes the question for the follow-up rewriter.
- Fixtures are small texts in the layout of a statute, so they go through the same legal parser as the law.
