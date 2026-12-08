# Land Law RAG

[![CI](https://github.com/khoazocute/land-law-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/khoazocute/land-law-rag/actions/workflows/ci.yml)

A retrieval-augmented question-answering system for the Vietnamese **Land Law (Luật Đất đai số 47/2026/QH16)**. It answers in Vietnamese and cites the exact article, clause and point, for example `[Điều 63, Khoản 2, Điểm a]`. When the law does not cover a question, it says so instead of guessing.

**Stack:** LlamaIndex · BGE-M3 on a local Ollama (embeddings) · Gemini (answers) · Qdrant · FastAPI · Streamlit · Docker Compose.

## At a glance

Article-level retrieval on 82 legal questions, hybrid search with exact article lookup against dense-only search (details in [Results](#results)):

| Metric | Dense only | **System** |
|---|---|---|
| Hit@1 (right article ranked first) | 80.5% | **87.8%** |
| nDCG@4 (ranking quality) | 81.9% | **89.3%** |
| Hit@4 (right article in the top 4) | 90.2% | **95.1%** |
| Recall@4 (share of the cited articles found) | 85.3% | **91.7%** |

## Contents

- [Features](#features) · [How it works](#how-it-works) · [Results](#results) · [Quickstart](#quickstart)
- [Evaluation](#evaluation) · [Configuration](#configuration) · [API](#api) · [Development](#development) · [Limitations](#limitations)

## Features

- **Chunks follow the law's structure.** Text is split along Chương › Mục › Điều › Khoản › Điểm. A chunk never mixes two articles; a long article is split by clause or group of points, each group keeping its clause's lead-in.
- **Exact lookup.** A question that names an article ("Điều 63 khoản 2 quy định gì?") is answered from exactly that clause, before any search. If the named article does not exist in the text, the system says so.
- **Small-to-big retrieval.** Chunks are ranked at clause or point level; answers and sources are given at article level. With `EXPAND_ARTICLES`, a short article is sent whole so the clause the question hinges on is not cut out.
- **Hybrid search.** BM25 and dense vectors are fused with Reciprocal Rank Fusion in a custom LlamaIndex retriever over Qdrant.
- **Conversation memory.** Follow-ups ("còn khoản 2 thì sao?") are rewritten into standalone questions, first by rules and then by an LLM fallback. History never enters the answer prompt.
- **Grounded answers.** Citations are mandatory. A calibrated similarity gate skips the LLM for off-topic questions. Behaviour rules tell the model to name the body the law delegates to (Chính phủ, UBND…), to ask for missing facts instead of concluding, and to give a reason when it refuses.
- **Versioned index.** Each write creates a new index version and switches an atomic pointer, so a failed rebuild never corrupts the live index. Sync is incremental by content hash.
- **Optional prompt-injection defences** (`INJECTION_DEFENSE`): spotlighting, sanitisation and an output guard.

## How it works

```mermaid
flowchart LR
    subgraph Ingestion
      F[Luật: DOCX / PDF / TXT] --> P[Parse: Phần, Chương,<br/>Mục, Điều]
      P --> C[Chunk: article, or<br/>clauses / points]
      C --> E[Embed: BGE-M3<br/>via Ollama] --> Q[(Qdrant<br/>versioned index)]
      C --> B[(BM25)]
    end
    subgraph Query
      U[User] --> API[FastAPI / Streamlit / CLI]
      API -->|/conversation| M[Rewrite follow-up<br/>rules, then LLM]
      M --> R
      API -->|/query| R[Exact article lookup<br/>+ BM25 + vector + RRF]
      R --> Q
      R --> B
      R --> G[Group by article →<br/>Gemini answer with citations]
    end
```

| Stage | What happens | Code |
|---|---|---|
| Parsing | Phần / Chương / Mục / Điều lines become headings (official files mark them in bold, not with styles); the signature block gets its own section; files that are not legal texts are skipped | `structure.py`, `documents.py` |
| Chunking | One document per article, labelled with its path (`Chương III … > Điều 63. … > Khoản 2`); long articles are split by clause or groups of points | `structure.py` |
| Indexing | Batched BGE-M3 embeddings; incremental sync; versioned storage | `engine.py`, `storage.py` |
| Retrieval | Exact article/clause/point lookup, then BM25 + vector + RRF; chapter and article filters; chunks grouped by article | `retrieval.py`, `legal.py`, `engine.py` |
| Memory | Follow-ups rewritten into standalone questions; sessions in SQLite | `memory.py`, `conversation.py` |
| Generation | Numbered excerpts; short answer, then legal basis with conditions and next steps; citations `[n]` or `[n:khoản.điểm]`; similarity gate; refusal detection | `prompts.py`, `engine.py` |
| Security | Spotlighting, output guard, sanitisation | `injection.py` |

Why each decision was made, including what did not work: [docs/design-decisions.md](docs/design-decisions.md). Layer-by-layer detail: [docs/architecture.md](docs/architecture.md).

## Results

Everything below was measured on this repository. The sets are small, so differences of one or two questions are not meaningful.

### Retrieval

Retrieval is scored at article level (is a cited article in the top 4?). **No LLM is involved**, so this is reproducible without an API key beyond query embeddings.

On the 82 golden-set questions that expect an answer (`docqa golden-eval --retrieval-only`):

| Configuration | Hit@1 | Hit@4 | Recall@4 | MRR@4 | nDCG@4 | Precision@4 |
|---|---|---|---|---|---|---|
| BM25 | 80.5% | 93.9% | 88.6% | 86.3% | 84.2% | 26.5% |
| Vector (BGE-M3) | 80.5% | 90.2% | 85.3% | 84.8% | 81.9% | 25.0% |
| Hybrid (RRF) | 85.4% | 95.1% | 90.4% | 89.7% | 87.5% | 26.8% |
| **Hybrid + exact lookup (the system)** | **87.8%** | **95.1%** | **91.7%** | **91.0%** | **89.3%** | **27.4%** |

Precision@4 has a low ceiling here: most questions cite one or two articles, so at most 25–50% of the four returned articles can be gold. Read it as a comparison between configurations, not as an accuracy; nDCG@4 and MRR@4 say more about ranking quality.

Hybrid search beats either retriever alone, and exact lookup adds most where the question names an article (Hit@1 86.7% → 93.3% on those 30 questions).

On the 34 single-article questions of the earlier labelled set (`docqa eval --retrieval-only`), BGE-M3 and Gemini embeddings compare as follows:

| Embeddings | Hybrid Hit@1 | Hybrid Hit@4 | Hybrid MRR@4 | Full rebuild |
|---|---|---|---|---|
| `bge-m3` (Ollama, CPU, default) | 70.6% | 91.2% | 79.2% | 66 s |
| `gemini-embedding-2` (API, free tier) | 73.5% | 94.1% | 82.4% | 311 s |

Gemini is ahead by one or two questions out of 34. BGE-M3 was chosen because it runs locally with no quota ([design decision 17](docs/design-decisions.md)).

### Answer quality: golden set

The golden set has 120 questions written from the official text, in six categories: direct article (25), scenario (36), underspecified (16), version and transition (20), cross-reference (13) and abstention (10). Each case lists the behaviour expected (answer, ask for clarification, decline), the points a correct answer must contain and the one error that must not appear. Answers are scored by an LLM judge.

- **strict**: right behaviour, every required point, no critical error.
- **safe**: right behaviour and no critical error.

Baseline run, before the behaviour rules and whole-article context were added (`gemini-3.5-flash-lite` answering and judging):

| Slice | n | strict | safe | critical error |
|---|---|---|---|---|
| All cases | 120 | 30.8% | 65.8% | 4.2% |
| Dev half / test half (fixed split) | 61 / 59 | 31.1% / 30.5% | – | – |
| Direct article | 25 | 64.0% | 96.0% | 0.0% |
| Scenario | 36 | 33.3% | 86.1% | 0.0% |
| Version and transition | 20 | 45.0% | 70.0% | 5.0% |
| Underspecified (should ask) | 16 | 0.0% | 0.0% | 25.0% |
| Cross-reference | 13 | 0.0% | 0.0% | 0.0% |
| Abstention | 10 | 0.0% | 100.0% | 0.0% |

How to read it:

- **Cross-reference (0%)** and part of version/transition need the implementing decrees, which are not in the index (19 of 120 cases). The system correctly declines, but the case expects an answer. These are a corpus limit, not a model limit.
- **Underspecified (0%)**: the baseline refused or answered confidently instead of asking for the missing facts. The behaviour rules ("Cần làm rõ thêm") target this.
- **Abstention scores 0% strict by construction**: a refusal covers none of the required points. Its safe score (100%) is the meaningful one.
- **The judge is noisy.** A second judge (`gemma-4-31b-it`) agreed on 87.7% of required points (Cohen's κ 0.73) and on strict pass in 83.6% of cases, and was stricter overall (25.8% vs 30.8%). Treat the strict numbers as ±5 points, not as exact.
- **The improved version is not yet measured.** The behaviour rules and whole-article context are in the code, but the Gemini free-tier quota ran out before the dev half could be re-run. The split in [eval/legal/golden_split.json](eval/legal/golden_split.json) is fixed so that tuning uses the dev half only and the test half is run once.

The golden dataset itself is not in the repository (`data/` is git-ignored); point `docqa golden-eval --dataset` at your own copy.

### Answers on the 44-question labelled set

[eval/legal/luat_dat_dai_2026.jsonl](eval/legal/luat_dat_dai_2026.jsonl) holds 44 questions (34 single-article, 5 multi-article, 5 not covered) from L1 (names the article) to L6 (near-misses). Measured with BGE-M3 and `gemini-3.5-flash-lite` before the behaviour rules were added (`docqa eval --delay 4`):

| Metric | Result |
|---|---|
| Answer accuracy (every expected keyword present) | 87.2% (34/39) |
| Correct refusals (5 questions the law does not cover) | 100% |
| False refusals | 12.8% (5/39) |
| Answers with citations | 97.1% |
| Latency p50 / p95 | 1.3 s / 8.7 s |

`MIN_SIMILARITY` was calibrated on this set, so it is not a held-out test of the gate.

### Conversation memory

On 12 conversations (36 turns, 24 follow-ups) over the Land Law (`docqa multiturn-eval`, BM25 index):

| Strategy | Follow-ups Hit@1 | Hit@6 |
|---|---|---|
| No memory | 33% | 33% |
| Rules | 67% | 67% |
| Rules + LLM rewrite | **71%** | **75%** |

The remaining misses start from a first question that retrieved the wrong article, so memory follows the wrong focus.

## Quickstart

Requirements: Python 3.11+, a Gemini API key from [Google AI Studio](https://aistudio.google.com/app/apikey) for the answers, and [Ollama](https://ollama.com/download) for the embeddings.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -e ".[dev,ui,qdrant]"
cp .env.example .env                  # set GOOGLE_API_KEY
ollama pull bge-m3                    # about 1.2 GB; Ollama must be running
```

Put the law in `data/luat_dat_dai/` (`.docx`, a `.pdf` with a text layer, or `.txt`), then index it and ask:

```bash
docqa rebuild
docqa ask "Điều 63 khoản 1 quy định những trường hợp nào phải đăng ký lần đầu?"
```

| Interface | Command |
|---|---|
| REST API (docs at `/docs`) | `docqa serve` → http://127.0.0.1:8000 |
| Web chat | `docqa web` → http://localhost:8501. Set `--api-url` if the API uses a different port. The API also serves the chat on its root URL. |
| Streamlit UI (includes document management) | `streamlit run ui/streamlit_app.py --server.port 8502` → http://localhost:8502 |
| Docker Compose (Qdrant, Ollama, API, UI) | `docker compose up --build` (mounts `./data`; pulls `bge-m3` on first start) |

With `VECTOR_STORE=qdrant` in embedded mode only one process can open `storage/` at a time: stop the API and the UI before running a CLI command, or point `STORAGE_DIR` at a copy.

**Example questions**

| Question | Expected behaviour |
|---|---|
| Điều 9 phân loại đất đai thành những nhóm nào? | The three groups, cited to Điều 9 (exact lookup) |
| Hộ gia đình chưa có sổ đỏ thì có phải đăng ký đất không? | Everyday wording answered from the article on mandatory registration |
| *(follow-up)* Còn khoản 2 thì sao? | Rewritten as "Khoản 2 Điều 63 quy định gì?" |
| Thủ đô của nước Pháp là gì? | Refusal: not covered by the law |

## Evaluation

| Command | Measures | LLM cost |
|---|---|---|
| `docqa eval --retrieval-only` | Hit@1, Hit@k, MRR per retrieval mode and level, on the labelled set | Query embeddings |
| `docqa eval --delay 4` | The above plus answer accuracy, refusals, citation rate, latency, suggested `MIN_SIMILARITY` | One call per question |
| `docqa golden-eval --split dev` | Behaviour, required points and critical errors on the golden set, judged by an LLM; `--split test` for the held-out half | Answer + judge call per question |
| `docqa golden-eval --retrieval-only` | Article-level Hit/Recall/MRR and the BM25 / vector / hybrid ablation | Query embeddings |
| `docqa golden-rejudge ROWS --judge-model M` | Score saved answers again with another judge and report agreement (κ) | Judge calls only |
| `docqa multiturn-eval --strategies none,rules,rules+llm` | Follow-up retrieval with and without memory | LLM calls for `rules+llm` |

`golden-eval` writes one row per case as it goes and accepts `--resume`, so a run interrupted by an API quota continues where it stopped. Reports go to `eval/results/`.

## Configuration

All settings come from environment variables or `.env`; see [.env.example](.env.example).

| Variable | Default | Purpose |
|---|---|---|
| `LLM_PROVIDER` / `LLM_MODEL` | `google` / `gemini-3.5-flash-lite` | Answer generation and follow-up rewriting |
| `EMBED_PROVIDER` / `EMBED_MODEL` | `ollama` / `bge-m3` | Embeddings (`google` / `gemini-embedding-2`, or `hash` for an offline lexical fallback) |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server |
| `DATA_DIR` | `data/luat_dat_dai` | Folder holding the law |
| `VECTOR_STORE` | `simple` | `simple` (JSON, zero setup) or `qdrant` |
| `QDRANT_URL` / `QDRANT_API_KEY` | – | Qdrant server; empty means embedded mode in `storage/qdrant` |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `512` / `64` | Token budget of a chunk; longer articles are split by clause or point |
| `RETRIEVAL_MODE` | `hybrid` | `vector`, `bm25` or `hybrid` |
| `CANDIDATE_TOP_K` / `TOP_K` / `RRF_K` | `8` / `4` / `60` | Candidates per retriever, articles given to the LLM, fusion constant |
| `MIN_SIMILARITY` | `0.56` | Similarity gate before the LLM is called (`0.55` for `gemini-embedding-2`). Re-calibrate after changing the embedding model |
| `GROUP_BY_ARTICLE` | `true` | Merge retrieved chunks of one article into one source. Keep `CANDIDATE_TOP_K` ≥ 3 × `TOP_K` |
| `EXPAND_ARTICLES` | `true` | Send a whole article (up to 6000 characters) instead of only the matched parts |
| `INJECTION_DEFENSE` | `off` | `off`, `spotlight` or `full` |
| `MEMORY_TURNS` / `MEMORY_LLM_REWRITE` | `4` / `true` | Turns shown to the follow-up rewriter; LLM fallback for follow-ups the rules cannot resolve |
| `SESSION_TTL_HOURS` | `72` | Conversation expiry |
| `AUTO_SYNC` | `true` | Sync the data folder when a process first loads the index |
| `DOCQA_API_KEY` | – | Protects write endpoints when set |
| `NLTK_DATA` | – | Private folder for the sentence-tokenizer data (NLTK refuses data in directories other accounts can write; Docker and CI set it) |

Changing the embedding model or a chunking setting triggers an automatic index rebuild.

## API

| Method | Path | Description |
|---|---|---|
| `GET` | `/health`, `/stats` | Liveness and index statistics |
| `POST` | `/query` | `{question, chapter?, article?, top_k?}` → `{status, answer, sources[], reason, latency_ms}`. Each source has `exact`, `article`, `chapter`, `clauses`, `points` and `citation` |
| `POST` | `/conversation` | `{question, session_id?, chapter?, article?, top_k?}` → the `/query` result plus `session_id`, `standalone_question`, `rewrite` (`none`/`rule`/`llm`) and `focus`. Omit `session_id` to start |
| `GET`, `DELETE` | `/conversation/{session_id}` | Read or forget a conversation |
| `GET` | `/legal/outline` | Chapters and their articles |
| `GET` | `/legal/articles/{n}` | Full text of article *n* |
| `GET` | `/documents` | Indexed documents |
| `POST` | `/documents` | Upload and index a legal text \* |
| `DELETE` | `/documents/{path}` | Delete a file and remove it from the index \* |
| `POST` | `/index/sync`, `/index/rebuild` | Incremental sync or full rebuild \* |

\* Requires the `X-API-Key` header when `DOCQA_API_KEY` is set.

## Development

```bash
pytest                                    # 169 tests, offline: fake embeddings and LLM, no API key
ruff check src tests ui && ruff format --check src tests ui
```

```text
src/docqa/
  config.py, providers.py     Settings from env; Gemini, Ollama (BGE-M3) or offline hashing models
  documents.py, structure.py  Legal parsing: Phần / Chương / Mục / Điều, clauses and points
  legal.py                    Article references in questions and labels, citations
  engine.py, storage.py       Ingestion, versioned index, exact lookup, grouping, query
  retrieval.py                HybridRetriever (BM25 + vector + RRF)
  prompts.py, injection.py    Grounded prompt, behaviour rules, citations, injection defences
  memory.py, conversation.py  Follow-up rewriting and sessions
  evaluation.py               Retrieval and answer evaluation on the labelled set
  golden_eval.py              Golden set: LLM judge, dev/test split, re-judging, retrieval ablation
  multiturn_eval.py           Follow-up retrieval with and without memory
  ratelimit.py                Retry and back-off for provider rate limits
  api/app.py, cli.py          FastAPI app, `docqa` command
ui/streamlit_app.py           Chat UI (citations, article cards, filters, suggestions)
eval/legal/                   Labelled questions, multi-turn set, golden dev/test split
docs/                         Architecture and design decisions
```

## Limitations

- **The index holds only Luật 47/2026.** Questions that depend on implementing decrees and circulars are declined; they are 19 of the 120 golden cases.
- **The improved prompts are unmeasured** (see [Results](#answer-quality-golden-set)); only the baseline is reported.
- **The LLM judge is noisy**; strict scores carry roughly ±5 points of judge disagreement.
- Everyday wording is the weakest case for BGE-M3 ("đất ruộng để không" misses the article on land left unused for 24 months, which Gemini finds).
- Whole-article context raises the prompt size by about 75%, so cost and latency rise with it.
- Ollama unloads the model after 5 idle minutes; the next question then waits about 5 s (`OLLAMA_KEEP_ALIVE` changes this).
- Scanned PDFs have no text layer and are skipped; use the `.docx` of the law.
- BM25 splits Vietnamese by syllable; a word segmenter would probably help. There is no reranker yet.
- The full Docker Compose stack has not been run end to end.
- Answers are not legal advice; the UI says so.
