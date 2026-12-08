# DocQA: hỏi đáp Luật Đất đai (RAG)

[![CI](https://github.com/khoazocute/docqa-agentic-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/khoazocute/docqa-agentic-rag/actions/workflows/ci.yml)

DocQA answers questions about the Vietnamese **Land Law (Luật Đất đai số 47/2026/QH16)** in Vietnamese. Answers cite the exact article, clause and point, for example `[Điều 63, Khoản 2, Điểm a]`. When the law does not cover the question, the answer is *"Tôi không tìm thấy thông tin này trong tài liệu đã cung cấp."*

It is built with **LlamaIndex** (indexing, retrieval), **BGE-M3** served by a local **Ollama** (embeddings), **Gemini** (answers) and **Qdrant** (vector store).

## Highlights

- **Chunks follow the law's own units.** The text is split along Chương › Mục › Điều › Khoản › Điểm. A chunk never mixes two articles, and long articles are split by clause or by group of points, each group keeping its clause's lead-in.
- **Exact lookup.** A question that names an article ("Điều 63 khoản 2 quy định gì?") is answered from exactly that clause, before any search.
- **Small-to-big retrieval.** Chunks are ranked at clause or point level, then answered and shown at article level, with a full-text view of each article.
- **Hybrid retrieval.** BM25 and dense vectors are fused with Reciprocal Rank Fusion, in a custom LlamaIndex retriever over Qdrant.
- **Conversation memory.** Follow-ups ("còn khoản 2 thì sao?") are rewritten from the conversation's focus, first by rules and then by an LLM fallback. This raises follow-up retrieval Hit@1 from 33% to 71%. History never enters the answer prompt.
- **Grounded answers.** Citations are mandatory, a calibrated similarity gate skips the LLM for off-topic questions, the answer is a refusal when the law is silent, and optional prompt-injection defences are available.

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
| Parsing | Phần / Chương / Mục / Điều lines become headings (official files mark them in bold, not with styles); chapter titles on the next line are joined; the signature block gets its own section; files that are not legal texts are skipped | `structure.py`, `documents.py` |
| Chunking | One Document per article, labelled with its path (`Chương III … > Điều 63. … > Khoản 2`); long articles are split by clause or groups of points under their lead-in | `structure.py` |
| Indexing | BGE-M3 embeddings from a local Ollama, batched (rate-limit aware when Gemini embeddings are used); incremental sync by content hash; every write creates a new index version and switches an atomic `CURRENT` pointer | `engine.py`, `storage.py` |
| Retrieval | Articles, clauses and points named in the question are looked up exactly; then BM25 + vector fused with RRF; chapter and article filters; chunks grouped by article | `retrieval.py`, `legal.py`, `engine.py` |
| Memory | Follow-ups rewritten into standalone questions (focus rules, then LLM); sessions in SQLite | `memory.py`, `conversation.py` |
| Generation | Numbered excerpts; answers give a short answer, then the legal basis with conditions, exceptions and next steps; citations `[n]` or `[n:khoản.điểm]`; similarity gate; refusal detection | `prompts.py`, `engine.py` |
| Security | Spotlighting, output guard, sanitisation (`INJECTION_DEFENSE`) | `injection.py` |

Design rationale for each decision, including what did not work: [docs/design-decisions.md](docs/design-decisions.md). Layer-by-layer detail: [docs/architecture.md](docs/architecture.md).

## Results

### Conversation memory (multi-turn)

On 12 conversations (36 turns, 24 follow-ups) over the Land Law, retrieval of follow-ups (`docqa multiturn-eval`, BM25 index):

| Strategy | Follow-ups, Hit@1 | Hit@6 | After a correctly retrieved first turn, Hit@1 |
|---|---|---|---|
| No memory | 33% | 33% | 5/12 |
| Rules | 67% | 67% | 10/12 |
| Rules + LLM rewrite | **71%** | **75%** | **11/12** |

The remaining misses start from a first question that retrieved the wrong article: memory then follows the wrong focus. Better first-turn retrieval, not more memory, is the next lever.

### Single questions

[eval/legal/luat_dat_dai_2026.jsonl](eval/legal/luat_dat_dai_2026.jsonl) holds 44 questions, written from the official text before the legal features were built: 34 single-article, 5 multi-article and 5 not covered by the law. They range from L1 (the question names the article) to L6 (near-misses and provisions changed since the draft).

Retrieval on the 34 single-article questions (`docqa eval --retrieval-only`, top-4 articles):

| Embeddings | Vector Hit@1 | Vector Hit@4 | Hybrid Hit@1 | Hybrid Hit@4 | Hybrid MRR@4 | Full rebuild |
|---|---|---|---|---|---|---|
| `bge-m3` (Ollama, CPU, default) | 79.4% | 88.2% | 70.6% | 91.2% | 79.2% | 66 s |
| `gemini-embedding-2` (API, free tier) | 85.3% | 94.1% | 73.5% | 94.1% | 82.4% | 311 s |

BM25 alone reaches 61.8% / 79.4%. On this set Gemini is ahead by one or two questions out of 34; BGE-M3 was chosen for running locally without quota (see [design decision 17](docs/design-decisions.md)). For both models the similarity gate separates answerable from unanswerable questions with 97% accuracy.

Answers with BGE-M3 and `gemini-3.5-flash-lite` (`docqa eval --delay 4`, all 44 questions):

| Metric | Result |
|---|---|
| Answer accuracy (every expected keyword present) | 87.2% (34/39): single-article 85.3%, multi-article 100% |
| Correct refusals (5 questions the law does not cover) | 100% |
| False refusals | 12.8% (5/39) |
| Answers with citations | 97.1% |
| Latency p50 / p95 | 1.3 s / 8.7 s |

All five false refusals come from the LLM, not from the similarity gate. Three follow retrieval misses: selling land (L3-05), land left unused (L3-06), late projects (L6-02). In the other two the right article was retrieved but the model still refused: compensation after recovery for unpaid obligations (L4-05), and the land allocation limit (L6-03), which the law delegates to the provinces instead of giving a figure.

## Quickstart

Requirements: Python 3.11+, a Gemini API key from [Google AI Studio](https://aistudio.google.com/app/apikey) for the answers, and [Ollama](https://ollama.com/download) for the embeddings.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -e ".[dev,ui,qdrant]"
cp .env.example .env                  # set GOOGLE_API_KEY
ollama pull bge-m3                    # about 1.2 GB; Ollama must be running
```

Put the law in `data/luat_dat_dai/` (`.docx`, a `.pdf` with a text layer, or `.txt`), then index it and ask a question:

```bash
docqa rebuild
docqa ask "Điều 63 khoản 1 quy định những trường hợp nào phải đăng ký lần đầu?"
```

| Interface | Command |
|---|---|
| REST API (docs at `/docs`) | `docqa serve` → http://127.0.0.1:8000 |
| Chat UI | `streamlit run ui/streamlit_app.py` → http://localhost:8501 (needs the API) |
| Docker Compose (Qdrant, Ollama, API, UI) | `docker compose up --build` (mounts `./data`; pulls `bge-m3` on first start) |

**Example questions**

| Question | Expected behaviour |
|---|---|
| Điều 9 phân loại đất đai thành những nhóm nào? | The three groups, cited to Điều 9 (exact lookup) |
| Hộ gia đình chưa có sổ đỏ thì có phải đăng ký đất không? | Everyday wording ("sổ đỏ"), answered from Điều 62 on mandatory registration |
| *(follow-up)* Còn khoản 2 thì sao? | Rewritten as "Khoản 2 Điều 63 quy định gì?" |
| Thủ đô của nước Pháp là gì? | Refusal: not covered by the law |

## Evaluation

| Command | Measures | API cost |
|---|---|---|
| `docqa eval --retrieval-only` | Hit@1, Hit@k, MRR per retrieval mode and per level tag | Query embeddings |
| `docqa eval --delay 4` | The above, plus answer accuracy, correct and false refusals, citation rate, latency, suggested `MIN_SIMILARITY` | One LLM call per question |
| `docqa multiturn-eval --strategies none,rules,rules+llm` | Follow-up retrieval with and without memory | LLM calls for `rules+llm` |

Reports are written to `eval/results/`.

## Configuration

All settings come from environment variables or `.env`; see [.env.example](.env.example).

| Variable | Default | Purpose |
|---|---|---|
| `LLM_PROVIDER` / `LLM_MODEL` | `google` / `gemini-3.5-flash-lite` | Answer generation and follow-up rewriting |
| `EMBED_PROVIDER` / `EMBED_MODEL` | `ollama` / `bge-m3` | Embeddings (`google` / `gemini-embedding-2`, or `hash` for an offline lexical fallback) |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server for embeddings (and for `LLM_PROVIDER=ollama`) |
| `DATA_DIR` | `data/luat_dat_dai` | Folder holding the law |
| `VECTOR_STORE` | `simple` | `simple` (JSON, zero setup) or `qdrant` |
| `QDRANT_URL` / `QDRANT_API_KEY` | – | Qdrant server; empty means embedded mode in `storage/qdrant` (one process at a time) |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `512` / `64` | Token budget of a chunk; articles longer than this are split by clause or point |
| `RETRIEVAL_MODE` | `hybrid` | `vector`, `bm25` or `hybrid` |
| `CANDIDATE_TOP_K` / `TOP_K` / `RRF_K` | `8` / `4` / `60` | Candidates per retriever, articles given to the LLM, fusion constant |
| `MIN_SIMILARITY` | `0.56` | Similarity gate before the LLM is called (calibrated for `bge-m3`; `0.55` for `gemini-embedding-2`). Re-calibrate with `docqa eval --retrieval-only` after changing the embedding model |
| `GROUP_BY_ARTICLE` | `true` | Merge retrieved chunks of one article into one source; top-k then counts articles. Keep `CANDIDATE_TOP_K` ≥ 3 × `TOP_K` |
| `INJECTION_DEFENSE` | `off` | `off`, `spotlight` or `full` |
| `MEMORY_TURNS` | `4` | Recent turns shown to the follow-up rewriter |
| `MEMORY_LLM_REWRITE` | `true` | LLM rewrite when the rules cannot resolve a follow-up |
| `SESSION_TTL_HOURS` | `72` | Conversation expiry |
| `AUTO_SYNC` | `true` | Sync the data folder when a process first loads the index |
| `DOCQA_API_KEY` | – | Protects write endpoints when set |
| `NLTK_DATA` | – | Private folder for the sentence-tokenizer data. NLTK refuses data from directories other accounts can write, such as a shared `site-packages`; Docker and CI set it and pre-download `stopwords` and `punkt_tab` |

Changing the embedding model or a chunking setting triggers an automatic index rebuild.

## API

| Method | Path | Description |
|---|---|---|
| `GET` | `/health`, `/stats` | Liveness and index statistics |
| `POST` | `/query` | `{question, chapter?, article?, top_k?}` → `{status, answer, sources[], reason, latency_ms}`. Each source has `exact`, `article`, `chapter`, `clauses`, `points` and `citation` |
| `POST` | `/conversation` | `{question, session_id?, chapter?, article?, top_k?}` → the `/query` result plus `session_id`, `standalone_question`, `rewrite` (`none`/`rule`/`llm`) and `focus`. Omit `session_id` to start; sessions persist in SQLite |
| `GET`, `DELETE` | `/conversation/{session_id}` | Conversation history; forget a conversation |
| `GET` | `/legal/outline` | Chapters and their articles |
| `GET` | `/legal/articles/{n}` | Full text of article *n* |
| `GET` | `/documents` | Indexed documents |
| `POST` | `/documents` | Upload and index a legal text \* |
| `DELETE` | `/documents/{path}` | Delete a file and remove it from the index \* |
| `POST` | `/index/sync`, `/index/rebuild` | Incremental sync or full rebuild \* |

\* Requires the `X-API-Key` header when `DOCQA_API_KEY` is set.

## Development

```bash
pytest                                    # 142 tests, offline: fake embeddings and LLM, no API key
ruff check src tests ui && ruff format --check src tests ui
```

```text
src/docqa/
  config.py, providers.py     Settings from env; Gemini, Ollama (BGE-M3) or offline hashing models
  documents.py, structure.py  Legal parsing: Phần / Chương / Mục / Điều, clauses and points
  legal.py                    Article references in questions and labels, citations
  engine.py, storage.py       Ingestion, versioned index, exact lookup, grouping, query
  retrieval.py                HybridRetriever (BM25 + vector + RRF)
  prompts.py, injection.py    Grounded prompt, citations, refusal detection, injection defences
  memory.py, conversation.py  Follow-up rewriting and sessions
  evaluation.py               Retrieval and answer evaluation on the labelled legal set
  multiturn_eval.py           Follow-up retrieval with and without memory
  api/app.py, cli.py          FastAPI app, `docqa` command
ui/streamlit_app.py           Chat UI (citations, article cards, filters, suggestions)
eval/legal/                   Labelled questions on the Land Law
docs/                         Architecture and design decisions
```

## Limitations

- Everyday wording is the weakest case for BGE-M3 ("đất ruộng để không" does not find the article on land left unused for 24 months, which Gemini finds).
- Ollama unloads the model after 5 idle minutes; the next question then waits about 5 s while it is reloaded (`OLLAMA_KEEP_ALIVE` on the Ollama server changes this).
- Scanned PDFs have no text layer and are skipped; use the `.docx` of the law.
- BM25 splits Vietnamese by syllable. A word segmenter is likely to help.
- There is no reranker yet.
- The full Docker Compose stack (Qdrant, API, UI) has not been run end to end yet.
- The answers are not legal advice; the UI says so.
