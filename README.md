# Local Hugging Face Support Bot

Simple document-grounded customer support chatbot with FastAPI, FAISS + BM25 retrieval, a Hugging Face reranker, and local Qwen answer generation. No Anthropic API key required.

## Setup

Python 3.10+ recommended. Local generation uses PyTorch; a GPU helps, but a CPU works more slowly.

```bash
pip install -r requirements.txt
python ingest.py
uvicorn api:app --reload
```

Open http://127.0.0.1:8000/docs and try POST /chat:

```json
{"question":"How do I reset my password?","history":[]}
```

Place your own Markdown or text articles under `data/docs/` and rerun `python ingest.py` whenever the articles or embedding model change.

## Models

- Answer generation: `Qwen/Qwen2.5-0.5B-Instruct` (local, via Transformers)
- Embeddings: `BAAI/bge-small-en-v1.5`
- Reranker: `cross-encoder/ms-marco-MiniLM-L-6-v2`

Override `ANSWER_MODEL`, `EMBED_MODEL`, or `RERANK_MODEL` using environment variables. If you change `EMBED_MODEL`, rebuild the index.

## Endpoints

- `POST /chat`: answers with numbered citations, or escalates
- `POST /feedback`: stores thumbs-up/down feedback
- `GET /metrics`: simple metrics
- `GET /health`: basic status

Set `API_KEY` to require an `X-API-Key` header on protected endpoints.

## Tests

```bash
pip install pytest
pytest -q
```

## Limitations

This streamlined version replaces LLM triage and independent grounding verification with simple rules and citation validation. Citation presence does **not** prove factual correctness. Sensitive requests and out-of-scope questions require additional handling before production use. `/chat` logs customer questions in plaintext: add redaction, access controls, and retention limits before production. The Docker image may download the answer model on first use. Test model quality on your own help articles before deployment.

## Model-based intent and grounding

Both checks use the local Hugging Face NLI model `cross-encoder/nli-MiniLM2-L6-H768` (downloaded on first use). `NLI_MODEL` overrides it. Intent classification compares entailment scores for *human handoff* and *information request*, with `INTENT_THRESHOLD=0.65`. Grounding checks each answer sentence against its cited passage using entailment probability, requiring `MIN_CONFIDENCE=0.6`. These are heuristic model scores, not calibrated guarantees. Tune thresholds on a representative labeled evaluation set. All model inference runs locally after the initial download.

## Evaluation

Run `python ingest.py` before evaluation to create the index, then:

```bash
python eval.py                  # retrieval hit rate and MRR by mode
python eval.py --e2e --details # also test intent, generation and grounding
pytest -q                      # fast tests without model downloads
```

`eval_set.jsonl` is a **tiny smoke-test dataset**, not a statistically meaningful benchmark. Use a larger manually labeled dataset to measure accuracy. Each line needs `question` and `source` (null for questions outside the knowledge base); alternatively use `sources` for multiple acceptable documents. `--e2e` loads the Hugging Face models and may take time and RAM on the first run. A correct source citation does not prove the generated answer is factually correct; manually review generated answers before claiming quality.

## Refinement dataset and evaluation

The bundled `datasets/` directory contains **135 simulated, labeled customer questions** (77 train, 29 validation, 29 held-out test) and **20 evidence/claim grounding cases**. These are not real customer conversations. All expected answers are based on the included password-reset document; do not treat the dataset as covering other support policies.

```bash
python -m pip install -r requirements.txt
python -m pip install pytest
python ingest.py
python eval.py datasets/validation.jsonl --intent --details  # intent only, no index required
python eval.py --grounding --details                  # evidence entailment only
python eval.py datasets/test.jsonl --top-n 4          # retrieval
python eval.py datasets/test.jsonl --e2e --details   # full pipeline, including action scores
python -m pytest -q
```

`--intent` scores intent labels (accuracy, per-class precision/recall/F1); `--grounding` scores entailment versus annotated evidence (accuracy, false-accept rate); `--e2e` scores actions and citation/source matching. The intent-only command does not load the retrieval index. The grounding-only command does not load the retrieval index. Hugging Face weights download on first use. Tune thresholds with **validation**, not the held-out **test** split. A correct citation does not prove a generated answer is factually correct; manually inspect end-to-end answers. Running the tests alone does not verify downloaded model weights or inference quality.
