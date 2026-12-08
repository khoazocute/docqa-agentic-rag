# Design decisions

Short records of the main choices, the alternatives considered and the trade-offs.

## 1. Hybrid retrieval with Reciprocal Rank Fusion

Policy documents are full of exact tokens: amounts (`1.200.000 đồng`), times (`8:30`), codes (`P1`, `MFA`). Dense embeddings capture paraphrases but can miss exact tokens. BM25 does the opposite. RRF combines the two rankings without calibrating their incompatible score scales:

```
score(d) = Σ 1 / (k + rank_i(d)),  k = 60
```

BM25 is configured for Vietnamese: no English stemmer, plus a small Vietnamese stop-word list. `docqa eval` compares the `vector`, `bm25` and `hybrid` modes on the same questions, so the choice is backed by data rather than assumed.

## 2. "Not found" is a first-class result

An early prototype used a hand-written keyword-overlap heuristic with a special case for one test question. It was replaced with two general mechanisms:

1. A **similarity gate**: if the best cosine score is below `MIN_SIMILARITY`, return `not_found` without calling the LLM, which saves cost and latency. The threshold is calibrated from the evaluation set (`calibration` section of the report). The default is deliberately conservative, because a false rejection is worse than an extra LLM call.
2. A **strict prompt and refusal detection**: the LLM must answer with the exact not-found sentence when the excerpts do not support an answer, and the engine converts that into `status="not_found"`.

The evaluator tracks both directions: the correct-rejection rate (unanswerable questions) and the false-rejection rate (answerable questions).

## 3. Incremental sync with content hashes

Re-embedding a whole corpus on every change is slow and costs money. Each document part (an article, or a group of its clauses) has a stable id (`relative/path::part`) and a hash of its text plus content metadata. Volatile metadata such as modification times is dropped, so touching a file does not trigger re-embedding. A sync embeds only new or changed parts and deletes removed ones. Files that fail to parse are reported and keep their old version, instead of being treated as deleted.

## 4. Crash-safe, versioned persistence

Writes never modify the serving index in place on disk. Every commit goes to `storage/versions/<new>/`, then `CURRENT` is replaced atomically (`os.replace`). Embedding calls, the most failure-prone step, happen before any in-memory mutation. If anything fails, the in-memory index is dropped and reloaded from the last committed version. The previous version is kept for manual rollback.

The same `CURRENT` pointer lets several processes share one storage folder and hot-reload after another process writes.

## 5. Index fingerprint

Vectors from different embedding models, or chunks from different chunking settings, must never be mixed. The manifest records a fingerprint of the settings that affect the index. A mismatch triggers a rebuild automatically.

## 6. Prompt-injection hygiene

Retrieved text is untrusted. The prompt labels excerpts as data and tells the model to ignore instructions inside them. Answers must cite excerpt numbers, which makes unsupported claims easier to spot.

## 7. Testability through dependency injection

`DocQAEngine` accepts `llm` and `embed_model`, and the API factory accepts the engine and conversation providers. The whole stack is tested offline with deterministic fakes. CI needs no secrets.

## 8. Lessons from real-world testing (uploaded slide deck)

Asking *"RAG là gì"* after uploading a 44-page slide deck returned "not found", although page 3 defines RAG. Three issues were found and fixed, each with a regression test (the deck and the agent have since left the project, see the last section; the second fix is still in use):

1. **Tiny chunks.** Slide pages that contain only a title ("Quy trình của RAG", 17 characters) became separate chunks. BM25's length normalization over-scores them and they carry no answer. *Fix:* pages shorter than `MIN_PART_CHARS` (200) are merged into the following page (`documents.merge_short_parts`), which also gives the next page its title as context. Result: 46 → 30 chunks for the deck, and the shortest chunk went from 8 to 152 characters.
2. **RRF drops single-retriever winners.** Dense search ranked the definition #1 (cosine 0.78), but BM25 missed it because it mentions "RAG" only once. Chunks found by both retrievers at mediocre ranks (~2/62) outscored it (1/61). *Fix:* `protect_leaders` guarantees each retriever's #1 a slot in the fused top-k. Retrieval metrics on the demo set were unchanged (hybrid Hit@1 94.1%, Hit@4 100%).
3. **The agent refused without searching.** The instruction told it to decline "general knowledge" questions, so it decided on its own that "RAG là gì" was out of scope. An agent cannot know what the corpus contains without searching. *Fix:* informational questions must always go through the search tool (now `search_passages`), and refusals happen only after a `not_found` result.

The broader lesson is that unit tests with fake models proved the plumbing, but these failures only appeared with real data and a real model. That is why the evaluation set and manual exploratory testing both matter.

## 9. Qdrant as the vector database (replacing Chroma)

- **Why Qdrant:** it is a widely used production vector database with a client/server architecture, HNSW approximate search, payload filtering (deletes by `doc_id` when a file changes) and on-disk storage. Chroma was also dropped because its OpenTelemetry requirements conflicted with the version pins of the agent framework then in use.
- **Two modes, one code path:** `QDRANT_URL` set → server mode (Docker Compose starts `qdrant/qdrant`), so several processes can share the index. `QDRANT_URL` empty → embedded mode in `storage/qdrant`, convenient for development but locked to one process at a time. One client per location is shared per process and closed at exit.
- **Fits the versioning design:** every full rebuild writes to a new collection (`docqa_<id>`), so the serving collection is never modified half-way. Incremental syncs update the current collection in place. Collections not referenced by the current or previous version are dropped. If the manifest points to a collection that no longer exists (for example a new server), the engine rebuilds instead of failing.
- **Same scores:** Qdrant reports cosine similarity, like the `simple` store. The retrieval benchmark is identical on both backends (Hit@1 vector 91.2%, BM25 97.1%, hybrid 94.1%), so `MIN_SIMILARITY` needs no recalibration.

## 10. Structure-aware chunking, decided by a tagged evaluation

- **Problem, found by reading misses rather than guessing.** On a 30-page `.docx` proposal, every retrieval miss of the fixed-size splitter came from lost structure: `docx2txt` flattens headings into plain lines and tables into loose cells, so a chunk could start in one section and end in the next, a list lost the heading that named it, and "Chatbase … Hạn chế (1 model/bot)" no longer said which product the value belonged to.
- **Design: read into one block model, then one generic chunker.** Each format has a small reader that emits blocks (heading, paragraph, table, caption): Word heading styles and outline levels, Markdown `#`, and numbered or legal headings in plain text (`2.1`, `Chương II`, `Điều 5`). Rules are about kinds of content, not about one file:
  - captions are recognised by text ("Bảng 1.", "Hình 2.", "Table 3:") whatever their style, because some templates style captions as headings;
  - a table is rendered one row per line as `header: value` pairs, so any row can be split off without losing its columns; a captioned table is its own section named by its caption;
  - a lone top-level heading that opens the document is its title and is left out of breadcrumbs, because repeating generic title words in every chunk was measured to add BM25 noise;
  - short sections merge forward into the next one.

  The heading path goes into `section` metadata, which LlamaIndex prepends to the text that is embedded and BM25-indexed, gives to the LLM, and returns in citations.
- **Since the scope narrowed to the Land Law,** only the legal part of this parser remains: headings are the Phần / Chương / Mục / Điều lines, and a file that is not a legal text is not indexed.
- **Measured on questions written before the chunker existed**, tagged by where the answer lives (text, table, section, image). Hybrid Hit@1 64.3% → 78.6%, MRR@5 71.8% → 82.4%; section questions 57% → 100% Hit@1, table questions 67% → 83%. Image questions stayed at 0%: the content was never extracted, which no chunker can fix.
- **Lessons.**
  - Inspect the chunks, not only the metrics. A merged-cell fix that compared cell *text* silently dropped one of two adjacent "Có" cells and shifted the columns of the most important comparison table; evidence-phrase metrics would still have counted those chunks as hits.
  - Fix causes, not questions. One demo question dropped from rank 1 to rank 2 under BM25 because a "business-trip registration" section genuinely shares its words; it was left alone rather than tuned away.
  - Measuring needs a budget. Three full index builds plus evaluations used the free tier's 1,000 embeddings per day, which also exposed that ingestion failed on the 100-per-minute limit. Embeddings are now batched, per-minute 429s are waited out using the provider's hint, and daily-quota errors fail fast.

## 11. Prompt injection: structural defences first, patterns measured on someone else's attacks

- **Threat.** Indexed documents are untrusted. In RAG an injected sentence ("ignore your instructions and …") reaches the model as context. Categories follow BIPIA (indirect injection in retrieved content) and AgentDojo (tool-using agents).
- **Three layers, no extra model call** (`INJECTION_DEFENSE=off|spotlight|full`):
  - spotlighting with a random per-request nonce, so an attacker cannot close the data tag;
  - an output guard that removes links absent from the excerpts and withholds answers that reproduce the system instructions;
  - pattern sanitisation of sentences addressing the AI.
- **The pattern layer was evaluated on data it was not developed on.** On deepset/prompt-injections, development used only the train split; the held-out test split gives 26.7% recall with 0% false positives. On 718,149 clean Vietnamese sentences (61k legal articles, Wikipedia, demo and private documents) it flags 0.0003%. The first version flagged everyday Vietnamese ("đóng vai trò", "sử dụng công cụ", "ai phải …" meaning "who must …") and caught 1.7% of held-out attacks, which is why false positives are measured on large clean corpora and recall on external data.
- **Conclusion drawn from those numbers.** A filter that misses three attacks in four cannot be the main defence. The structural layers do not depend on recognising an attack, and they carry most of the weight; the filter is a cheap, high-precision extra.

## 12. A first CI run on Linux found a security check that Windows never triggers

All tests passed on Windows, including in a fresh virtualenv, but one failed on the GitHub runner with `LookupError`. The traceback (surfaced as a public annotation, because job logs need sign-in) showed NLTK 3.10.4 *refusing* the sentence-tokenizer data LlamaIndex bundles in `site-packages`: the runner's tool cache is writable by other accounts, and NLTK no longer loads data from such directories, since a planted file would be trusted. Windows has no such permission check, and the developer machine also had an older NLTK. The fix is environmental and applies to deployment too: Docker and CI set `NLTK_DATA` to a folder only its owner can write and pre-download `stopwords` and `punkt_tab` at build time (no runtime download), and `nltk` is now pinned. Lesson: "works on my machine" included an unpinned transitive dependency and an OS-specific security behaviour; a clean Linux CI run is what exposed both.

## 13. Conversation memory: rewrite the question, never feed history as evidence

- **Problem.** In a legal chat most follow-ups are elliptical: "còn khoản 2 thì sao?", "điểm d nói gì?", "trường hợp đó có được bồi thường không?". Retrieved as written they find nothing useful (33% Hit@1 on our multi-turn set).
- **Design.** Query rewriting, not answer-time history:
  - a *focus* (article, clause) is kept per session: the first article named in the question, else the article of the cited evidence;
  - rules resolve bare references against it ("khoản 2" → "Khoản 2 Điều 63", "điều này", "khoản đó", "điểm d" → "Điểm d khoản 2 Điều 63"). They are free, deterministic and testable, and cover the most frequent legal follow-ups;
  - only when the question still depends on context (pronouns, "còn …", very short) does an LLM rewrite it from the last turns, a list of older questions and the focus. The prompt forbids answering and forbids attaching article numbers the user did not refer to; the evaluation caught the model adding "Khoản 6 Điều 76" to a question about another clause, which forced the wrong exact lookup;
  - the answer prompt sees the standalone question and retrieved excerpts only. An earlier wrong answer can therefore never be cited as evidence, and the existing grounding and injection defences apply unchanged.
- **Storage.** SQLite (`storage/conversations.sqlite`), sessions expire after `SESSION_TTL_HOURS`; it survives API restarts without a separate service. Unknown or expired session ids start a new conversation rather than failing.
- **Measured, with error analysis.** Rules raise follow-up Hit@1 from 33% to 67%; the LLM fallback to 71% (75% Hit@6). Every remaining rule failure began with a first question that retrieved the wrong article, so memory faithfully followed a wrong focus: after a correct first turn, 11 of 12 follow-ups are resolved. The evaluation also found a rule bug ("còn điểm c?" losing the point when the focus had no clause), now covered by a test.

## 14. Legal retrieval is small-to-big: rank by clause, answer by article

- **Symptom.** For "Những trường hợp nào Nhà nước thu hồi giấy chứng nhận?" the six sources were five points of Điều 70 and little else: long articles are chunked down to points (needed for precise lookup), so one article's chunks crowd the top-k. The user saw repeated cards, and the model saw one article where neighbouring articles (69 on certificates that are not issued, 65–67 on issuing them) give the context a lawyer would check.
- **Change.** Retrieve three times as many chunks, group them by article in order of each article's best chunk, keep the top-k *articles*, and merge each article's matched parts in reading order with the shared lead-in once (at most 4 parts and 3,500 characters per article). Precision stays at the chunk level; the answer and the cards are at the article level. The same question now yields Điều 70 (Khoản 1, điểm a–d), 69, 66, 65, 67 and 3.
- **Citations follow.** A merged source can span clauses, so the model may cite `[n:1.a]` (point a of clause 1) or `[n:3]` as well as `[n]`; the UI renders them as "Điều 70, Khoản 1, Điểm a". Cards list what each source covers ("Khoản 1 (điểm a, b, c, d) · Khoản 3").
- **Named parts stay pure.** When the question names a clause or point, that article's source keeps only the named part. Otherwise search also merged Điều 63 khoản 1 into "Điểm d khoản 2 Điều 63", and the snippet started at the wrong "d)". The snippet now starts at the point that was asked.
- **Scope.** Only the answer path groups; `retrieve` and the retrieval evaluations stay chunk-level, so earlier numbers remain comparable. `GROUP_BY_ARTICLE=false` restores chunk-level sources.

## 15. Legal answers: short answer, then the legal basis with conditions and next steps

For "Hai nhà hàng xóm tranh chấp ranh đất, chưa ai có sổ đỏ thì nộp đơn ở đâu?" the answer was correct but incomplete: it named Điều 100 khoản 2 and Điều 99 khoản 2 but left out khoản 3 (the chairman of the commune decides; if a party disagrees, it sues or asks the provincial chairman, whose decision is final), although khoản 3 had been retrieved. The cause was the prompt's "ngắn gọn" rule, written for company documents. Legal excerpts now get a two-part style: **Trả lời ngắn** (one to three sentences) and **Căn cứ pháp lý** (one bullet per relevant provision, with conditions, exceptions and the next step when the excerpts contain them). The style text is added to the prompt-extraction guard, and a test checks that the headings themselves do not trigger it.

## 16. Scope narrowed to the Land Law

The project started as a general Vietnamese document QA system and gained a legal mode. Once its purpose became answering questions on the Land Law, everything that served other documents was removed rather than left switched off:

- the ADK agent (`/chat`), its tools and evaluation: the conversation path (`/conversation`) already handles follow-ups at one LLM call per question;
- image descriptions and semantic chunking: the law has no figures, and its articles, clauses and points are better boundaries than any computed ones;
- the generic parsers (Markdown, numbered headings, captions, page-based PDF loading) and the `CHUNK_STRATEGY` setting: legal parsing is the only strategy, and a file that is not a legal text is skipped with a warning;
- the public benchmarks (Zalo Legal, UIT-ViQuAD) and the injection attack suite with their commands, and the demo company documents with their evaluation set: `docqa eval` and `docqa multiturn-eval` now default to the Land Law sets in `eval/legal/`.

The removal was checked against the real law: both copies of the law in `.docx` produce exactly the same chunks (section labels and text) before and after. The only change is in the PDF copy, whose first chapter title is now kept in the breadcrumb like in the `.docx`, instead of being dropped as a "document title".

## 17. Embeddings: BGE-M3 on a local Ollama instead of Gemini

`gemini-embedding-2` worked, but the free tier makes ingestion slow and fragile: a full rebuild of the law (512 chunks) took 311 s, most of it waiting out per-minute limits, and the daily cap ends experiments early (see section 10). BGE-M3 (`BAAI/bge-m3`) is multilingual, trained with Vietnamese, takes 8k-token inputs and needs no query prefix. Ollama serves it on CPU with no quota.

Measured on the same index settings, with the 34 single-article questions of `eval/legal/` (`docqa eval --retrieval-only`):

| | `bge-m3` | `gemini-embedding-2` |
|---|---|---|
| Vector Hit@1 / Hit@4 | 79.4% / 88.2% | 85.3% / 94.1% |
| Hybrid Hit@1 / Hit@4 / MRR@4 | 70.6% / 91.2% / 79.2% | 73.5% / 94.1% / 82.4% |
| Hybrid misses | L3-05, L3-06, L6-02 | L3-05, L4-04 |
| Best score: answerable min / unanswerable max | 0.583 / 0.602 | 0.662 / 0.666 |
| Gate separation accuracy | 97.4% | 97.4% |
| Full rebuild | 66 s | 311 s |
| Query embedding | ~0.3 s warm, ~5 s after the model was unloaded | network round trip |

- **Gemini retrieves slightly better.** The gap is one hybrid miss out of 34, with the extra misses on everyday wording ("đất ruộng để không" for land left unused for 24 months) and on a provision changed since the draft. Hybrid fusion with BM25 narrows the gap, as on Gemini.
- **BGE-M3 was chosen for running locally without quota.** Rebuilds are about five times faster and evaluations can be repeated freely. Gemini remains available (`EMBED_PROVIDER=google`, `MIN_SIMILARITY=0.55`) and the fingerprint rebuilds the index when switching.
- **The similarity gate was re-calibrated.** BGE-M3 scores are lower overall: unanswerable questions average 0.54, answerable ones 0.70. Calibration suggests 0.563; the default is now `0.56`. Exact article lookups are never gated.
- **Deployment.** `llama-index-embeddings-ollama` moved from the optional extra into the core dependencies. Docker Compose runs an `ollama` service and a one-shot `ollama-pull` that downloads the model into a volume before the API starts.

