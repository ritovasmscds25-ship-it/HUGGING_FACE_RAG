# Hugging Face RAG interview guide

This project answers customer support questions from local help articles. It combines a direct FAQ path with retrieval-augmented generation (RAG). The service can return a cited answer, indicate that a human was requested, or escalate when the available evidence or generated response fails a check.

## A 60-second project walkthrough

> I built a support bot that reads Markdown help articles and indexes them by section. For a new question I check for explicit human handoff and then try a scoped FAQ match. Otherwise I combine semantic search and BM25, fuse their rankings, and rerank the candidates with a cross-encoder. A local Qwen model drafts a cited answer from those passages. The pipeline checks the citation numbers and uses an entailment model to verify individual claims before returning the answer. FastAPI serves the API and browser form. I measure retrieval, action selection, intent, and grounding separately so I can locate failures.

### Execution paths

| Path | Sequence |
| --- | --- |
| Build the index | Help articles → section splitting → chunking → embeddings → FAISS and JSON artifacts |
| Serve a request | Browser or API client → FastAPI → intent → FAQ or retrieval and generation → response and chat log |
| Evaluate offline | Labeled JSONL → retrieval ranks, pipeline actions, intent predictions, or grounding decisions |

## Configuration and dependencies

[config.py](config.py) reads settings once at import time. Environment variables override the defaults.

| Setting | Default and purpose |
| --- | --- |
| `DOCS_DIR`, `INDEX_DIR`, `LOG_DIR` | `data/docs`, `index`, and `data/logs`. These paths are relative to the process working directory by default. |
| `EMBED_MODEL` | BAAI/bge-small-en-v1.5 maps passages and queries into the same vector space. |
| `QUERY_PREFIX` | BGE retrieval instruction prepended to indexed-search queries in `dense`. FAQ similarity encodes questions without this prefix. |
| `RERANK_MODEL` | cross-encoder/ms-marco-MiniLM-L-6-v2 scores each question and passage together. |
| `ANSWER_MODEL` | Qwen/Qwen2.5-0.5B-Instruct drafts the reply. |
| `NLI_MODEL` | cross-encoder/nli-MiniLM2-L6-H768 is shared by intent and grounding checks. |
| `CHUNK_CHARS`, `CHUNK_OVERLAP` | 800 and 150 characters. The stored breadcrumb is added after body splitting. |
| `CANDIDATES`, `TOP_N` | 20 candidates per retrieval branch and at most four final passages. The fused pool is also capped at 20 before reranking. |
| `MIN_RERANK_SCORE` | −3.0. The top cross-encoder logit must clear this gate before generation. |
| `INTENT_THRESHOLD`, `MIN_CONFIDENCE` | 0.65 for human intent and 0.6 for grounding. The two thresholds apply to separate decisions. |
| `MAX_HISTORY_TURNS` | Declared as six. The active request and pipeline limits are set directly in `api.py` and `pipeline.py`. |
| `API_KEY` | Empty by default. A configured value activates header validation on protected routes. |

[requirements.txt](requirements.txt) lists Transformers and PyTorch for inference, Accelerate for device placement, Sentence Transformers for embeddings and reranking, FAISS CPU for vector search, rank-bm25 for keyword ranking, NumPy for vector and score operations, and FastAPI, Uvicorn, and Pydantic for HTTP serving and validation.

## Document ingestion

[ingest.py](ingest.py) builds the searchable corpus offline.

| Symbol | What it does |
| --- | --- |
| `HEADING`, `split_sections` | Recognize Markdown headings with one to three hash marks. Capture text up to the next heading, skip empty bodies, and use a filename-derived title for a preamble or plain text. |
| `SEPARATORS`, `split_recursive` | Try paragraph, line, sentence, and word boundaries in that order. Descend to finer boundaries for oversized pieces and hard-cut once separators are exhausted. Preserve separators while splitting so adjacent text can be joined again. |
| `merge_pieces` | Greedily pack pieces into chunks. When the next piece would overflow, emit the current chunk and drop leading pieces until the remaining suffix fits both the overlap allowance and the next piece. Whole-piece overlap means the actual amount can vary. |
| `chunk_text` | Coordinate splitting and packing, reject overlap at least as large as the chunk size, and return an empty list for whitespace. |
| `make_chunks` | Turn a file path and text into dictionaries with `source`, `heading`, and `text`. Prefix each body with a title and section breadcrumb so a standalone passage retains context. |
| `build_index` | Walk the document directory in sorted order, ingest Markdown and plain text, assign sequential IDs, and stop if no chunks exist. Encode the chunk texts as normalized vectors, convert them to float32, and add them to a flat FAISS inner-product index. Persist the index, metadata, and position-aligned chunk records. |
| Main guard | Run `build_index` for `python ingest.py`. Pure splitting functions can be imported without loading the models. |

`index/faiss.index` stores vectors, `index/chunks.json` maps vector positions to passage records, and `index/meta.json` records the embedding model and chunk count. With unit vectors, the dot product equals cosine similarity. `IndexFlatIP` performs exact search, which keeps the design simple for a small corpus. Its scan cost grows with the number of vectors.

## Hybrid retrieval

[retriever.py](retriever.py) turns a question into ranked passage dictionaries.

| Symbol | What it does |
| --- | --- |
| `tokenize` | Lowercase text and extract word tokens with a regular expression. BM25 uses the same tokenizer on corpus and query. |
| `rrf` | Add `1 / (60 + rank)` for every list containing an ID, with ranks starting at one. Sort by total. RRF combines rankings without requiring BM25 and cosine scores to share a scale. |
| `Retriever.__init__` | Require index metadata and check that the configured embedding model matches the index. Load the chunk JSON and FAISS index, build BM25 in memory, and instantiate the embedder, reranker, and FAQ example matcher. |
| `dense` | Embed the prefixed query as a normalized float32 vector and ask FAISS for the nearest IDs. Drop the `-1` placeholders returned when there are too few results. Dense search can retrieve paraphrases with different vocabulary. |
| `sparse` | Score token overlap with BM25 and return the highest-scoring IDs. BM25 helps preserve useful exact terms. |
| `search` | Select dense, BM25, fused hybrid, or fused plus reranked retrieval. Copy passage records before attaching scores. In production's rerank mode, predict a score for each question–passage pair and sort descending before returning the top passages. |

A bi-encoder lets the application precompute document vectors. A cross-encoder processes the question and passage jointly, which gives it more context for relevance at greater cost per pair. The candidate cap keeps that cost bounded. Recall lost before the reranker cannot be recovered by it.

## Direct FAQ answers

[faq.py](faq.py) can return a cited verbatim excerpt from one indexed section before generation.

- `load_rules` reads and compiles patterns in `data/docs/faq.json` and caches results by path. Each rule points to a source and heading. A missing file yields an empty ruleset.
- `SimilarQuestions.__init__` loads `data/docs/faq-examples.json` when it exists and its model matches configuration. It embeds example questions once. Examples can point to a heading or carry a null heading for unsupported requests.
- `SimilarQuestions.target` embeds the incoming question, calculates dot products with the normalized examples, and looks at the best candidate. The best example needs a heading, similarity of at least 0.90, and a lead of at least 0.04 over the strongest differently labeled example. That comparison includes unsupported examples.
- `match` case-folds the query, collapses whitespace, and strips terminal question marks, periods, and exclamation marks. It tries full-string rules first, then similarity if no rule matched. It requires one target and exactly one matching indexed chunk, strips the breadcrumb, and returns the excerpt and its chunk metadata. Ambiguous matches and multi-chunk sections fall through.

Full-string matching makes it harder for a mixed request to trigger a rule just because it contains a familiar phrase. The similarity path is heuristic. A direct hit returns the indexed excerpt with a source, so this path avoids generation and the generated-claim entailment check.

## Answering and verification

[pipeline.py](pipeline.py) owns the action decision. Its `answer` function uses a nested `result` helper to give every return path an action, message, sources list, latency, and any branch-specific metadata.

1. Call `classify_intent`. A handoff decision returns the handoff message and confidence immediately. The service emits an action flag and message. A live agent integration would be a separate component.
2. Try `faq.match`. Return its verbatim excerpt with citation `[1]` and the associated filename and heading.
3. On the retrieval path, prepend the most recent user message among the last four history entries when one exists. This expanded query goes to retrieval. Generation receives the current question and retrieved context.
4. Escalate with `low_retrieval` if there are no hits or the best reranker score is below the configured minimum.
5. Number the passages and call `generate`. That function lazily creates a local Transformers text-generation pipeline using automatic device placement. It sends system and user chat messages, asks for context-only citations or `NO_ANSWER`, disables sampling, caps output at 250 new tokens, and extracts the assistant text from the returned shape.
6. Escalate with `no_answer` if the draft contains `NO_ANSWER`. The `CITATION` regex and `check_citations` extract numeric bracket references and require at least one, with every number within the retrieved passage range. Failures return `bad_citations`.
7. Call `verify_grounding`. Escalate with `ungrounded` if the check fails. On success, return the draft and metadata for the cited passages only.
8. The exception handler logs unexpected failures and returns a standard escalation with reason `error`.

[verification.py](verification.py) uses natural language inference, or NLI. The premise is the evidence and the hypothesis is the statement being tested.

| Symbol | Implementation and interpretation |
| --- | --- |
| `_model` | Cache a tokenizer and sequence classifier. Put the model in evaluation mode and locate the entailment class from its label configuration. |
| `entailment` | Tokenize a premise and hypothesis as a pair truncated to 512 tokens, run under PyTorch inference mode, and return the entailment class's softmax score. |
| `classify_intent` | Score the question against a human-handoff hypothesis and an information-request hypothesis. Handoff requires its score to meet the threshold and exceed the competing score. Otherwise return the question intent. |
| `verify_grounding` | Validate global citation numbers, split the draft on sentence and line boundaries, and require a citation on each substantive claim. For each claim take the maximum entailment score across its cited passages. Take the minimum of those claim scores as the answer confidence. Compare it with the configured threshold. |

The minimum makes a single unsupported claim enough to reject a draft. The heuristic sentence splitter can place a citation written after sentence-ending punctuation into a separate segment. Citation validation checks reference structure, and NLI estimates evidence support. Factual answer quality requires a separate rubric or manual review.

## API and browser

[api.py](api.py) exposes the bot through FastAPI.

- The module configures logging, defines chat and feedback file paths, and keeps a shared state dictionary and process-local write lock.
- `_read` returns records from a JSONL file or an empty list when it is missing. `_append` serializes a record and appends it under the lock. `_percentile` sorts values and selects a rounded index, returning null for an empty sample.
- `lifespan` creates the log directory, loads a retriever, and restores known chat IDs before serving requests. `app` registers this lifecycle handler.
- `require_key` uses FastAPI header injection and `hmac.compare_digest` to validate the optional key. Unauthorized requests get HTTP 401. The page and health endpoints are public.
- `Message` limits the role to user or assistant and bounds message length. `ChatRequest` requires a 1–2,000 character question and allows up to 20 messages. `FeedbackRequest` accepts a chat ID, up or down rating, and a comment of up to 1,000 characters.

| Endpoint | Handler and behavior |
| --- | --- |
| `GET /` | `chat_page` serves the static HTML next to the Python module. |
| `GET /health` | `health` returns an OK status and chunk count from startup state. |
| `POST /chat` | `chat` converts history objects to dictionaries, calls the pipeline, assigns a UUID, appends question and response to the chat log, and returns the result with the ID. |
| `POST /feedback` | `feedback` checks the chat ID against the in-memory set, returns 404 for unknown IDs, and appends the rating and comment. |
| `GET /metrics` | `metrics` computes action rates, escalation reasons, thumbs-up rate, p50 and p95 latency, and up to 20 recent gap and disliked-answer questions. Gap candidates come from low retrieval and model abstentions. Disliked questions are joined from feedback via chat ID. |

The live auto-resolution rate measures the share of responses labeled `answered`. Offline action accuracy measures agreement with expected actions. JSONL provides simple prototype persistence. The write lock applies within one process, reads scan the files, and stored support questions may contain user text.

[chat.html](chat.html) contains the markup, styles, and browser code in one file.

- The document declares UTF-8 and a responsive viewport. CSS sets the centered form, responsive spacing, visible disabled state, and preserved answer line breaks. Form labels and the live status region support keyboard and screen-reader use.
- The script stores DOM references and attaches an async submit handler. It prevents default navigation, trims the question, blocks blank submissions, disables the button during the request, and shows a waiting status.
- It sends JSON to `./chat` with an empty history and adds the API-key header when supplied. A 401 reveals the key input. Other HTTP failures and network failures produce different status messages.
- On success it displays the response and creates citation list items from the returned number, filename, and heading. It uses `textContent` for model output and citation values so the browser displays the text without interpreting it as HTML. It replaces prior citations, hides an empty list, and re-enables the button in `finally`. The interactive API docs are linked from the page.

## Evaluation and datasets

[eval.py](eval.py) provides independently runnable evaluations.

| Symbol | What it measures or handles |
| --- | --- |
| `MODES`, `load_rows` | Define the four retrieval modes and parse JSONL. Validate nonempty questions and source arrays. Normalize a singular `source` into `sources`, using an empty list when the singular source is null. Report bad line numbers. |
| `retrieval_eval` | Score only rows with expected sources. Hit@k counts whether any acceptable source appears in the first k results. Mean reciprocal rank averages `1 / first matching rank`, with zero for misses. A hit can come from any section of the named file. |
| `e2e_eval` | Run the real answer pipeline. Track correct and wrong filenames, unnecessary escalations, successful refusals, wrongly answered unsupported questions, errors, and available grounding scores. Compute action accuracy and breakdowns using rows with an expected action. A refusal can count as correct on the broad answerability metric while missing a specific `handoff` label. |
| `intent_eval` | Count expected and predicted intent pairs and report accuracy, confusion counts, and per-class precision, recall, and F1. |
| `grounding_eval` | Validate premise, claim, and binary target fields. Apply the entailment threshold and report binary accuracy and false accepts divided by the number of negative examples. |
| `main` | Parse the dataset path, modes, ranking cutoff, and detail flag. The default run measures retrieval. `--e2e` adds the full pipeline. Intent-only and grounding-only runs bypass retrieval setup. `--top-n` sets the retrieval evaluation cutoff. The pipeline uses the configured `TOP_N` for its own requests. |

Precision asks what share of predicted examples of a class were correct. Recall asks what share of actual examples of that class were found. F1 is their harmonic mean. Support is the number of examples labeled with that class.

- [eval_set.jsonl](eval_set.jsonl) is the smoke test. It has 11 questions, seven answerable, and nine with explicit action labels.
- [Dataset guide](datasets/DATASET_GUIDE.md) describes 135 synthetic support questions and the disjoint 77 train, 29 validation, and 29 test splits. The combined CSV and JSONL represent the same corpus. Tune choices on validation and measure the final configuration on held-out test questions. Reference guidance supports human review and is unused by the evaluator.
- `datasets/grounding_claims.jsonl` is a separate set of annotated evidence and claims. Contradicted and unsupported claims both count as negative in the binary grounding metric.
- `data/docs/example-password-reset.md` is the indexed knowledge source. It covers requesting a link, missing mail, expiration, signing in after a reset, and unexpected reset email.
- [Scorecard](rag-evaluation-metrics.png) records 100% filename hit@4 across all retrieval modes, 3 of 7 answerable questions answered with the expected source, and 4 of 9 labeled actions correct in the latest smoke run. Three citation failures, one model abstention, and one missed handoff account for the five labeled action misses. The earlier 58.6% action score came from 29 held-out questions. A regression comparison requires running the same dataset with both configurations.

## Running, packaging, and tests

```powershell
python -m pip install -r requirements.txt
python ingest.py
uvicorn api:app --reload
python eval.py --e2e --details
python eval.py datasets/test.jsonl --e2e --details
python eval.py datasets/test.jsonl --intent --details
python eval.py --grounding --details
python -m pytest -q
```

Run commands from the project root in an environment with the dependencies and pytest installed. Use a separate terminal for the server. Model weights must be available locally or downloaded when first loaded.

[Dockerfile](Dockerfile) starts from Python 3.11 slim, sets the working directory to `/app`, installs requirements, predownloads the default embedder and reranker, and copies the application and help documents. It declares port 8000 and launches Uvicorn on all interfaces. The index is built separately or supplied through a volume. The answer and NLI models load when needed.

| Test file | Coverage |
| --- | --- |
| [test_basics.py](tests/test_basics.py) | Paragraph splitting, carry-over, hard cuts, short and blank inputs, invalid overlap, headings and plain text, breadcrumbs, RRF, tokenization, and valid and invalid citation ranges. |
| [test_eval_verification.py](tests/test_eval_verification.py) | Row loading, missing files, no-answerable and multiple-source retrieval cases, intent decision from model scores, and claim-level grounding. |
| [test_dataset_integration.py](tests/test_dataset_integration.py) | Disjoint split coverage and intent and grounding evaluation with mocked scores. |
| [test_faq.py](tests/test_faq.py) | Exact excerpt and citation for matching FAQ input, fallthrough for a mixed request, and the required similarity lead over competing examples. |

The suite uses small inputs, fake scores, and test doubles where needed. The last run passed 22 tests. Model-assisted output quality is covered separately by the evaluation commands.

## Interview questions and answers

**Why use RAG for a support article?**  
The source can change independently of the model. Updating content and rebuilding the index lets answers reflect the new article, and citations expose the supporting section.

**Why retrieve well and still miss the action?**  
Retrieval puts candidate evidence into context. Generation can still abstain or omit a valid citation. The grounding check can also reject a response, and handoff depends on a separate classifier. The smoke test showed full filename retrieval with three citation failures and one abstention among answerable cases.

**Why use an FAQ branch alongside generation?**  
A clearly matched request can be answered by quoting the article directly. This saves inference time and avoids adding claims while still citing a source. Full-rule and similarity constraints limit which inputs take the shortcut.

**How would you evaluate a change?**  
Keep the test questions fixed, tune on validation data, and compare action confusion by class and category. Review whether citations resolve to the supporting section and whether each required part of the answer is present. This matters with one source file because filename-level retrieval can look strong even when the wrong section ranks first.

**Where would you investigate unnecessary escalations first?**  
Start with the recorded reason. For `bad_citations`, inspect the draft and citation placement. For `no_answer`, inspect the prompt and retrieved sections. For a missed handoff, inspect the two intent scores and the threshold on validation examples. This isolates the component before changing any threshold.

**What would change for a larger deployment?**  
Measure search latency and recall as the corpus grows before considering approximate FAISS indexes. A shared store would support multiple workers, retention, and faster aggregation. A real handoff would need a downstream agent system. Each change should be measured against fixed labeled cases and the latency budget.
