# Support-bot refinement dataset

All questions are **synthetic realistic examples**, not collected real customer messages. No private customer information is included. Ground truth is limited to `data/docs/example-password-reset.md`.

## Contents
- `support_queries_all.jsonl` and `.csv`: 135 labeled questions.
- `train.jsonl`, `validation.jsonl`, `test.jsonl`: 77 training, 29 validation, and 29 held-out test questions. Keep test data held out during threshold tuning.
- `grounding_claims.jsonl`: separate evidence-versus-claim test cases, including entailment, contradiction and unsupported claims.

## Run
From the project root: `python ingest.py` then `python eval.py datasets/test.jsonl --top-n 4 --details` and `python eval.py datasets/test.jsonl --e2e --details`.

## Label meanings and caveats
- `expected_intent`: `handoff` vs `question`, matching `verification.classify_intent`.
- `expected_action`: `answered`, `handoff`, or `escalate`. Use `--e2e` to score expected actions. Retrieval-only evaluation uses `sources` to determine answerability.
- `sources`: acceptable retrieval source filenames. Empty for requests that cannot be fully answered from the current knowledge base.
- `reference_guidance` is guidance, not a gold generated response. It is not used by eval.py.
- Ambiguous queries should ideally prompt clarification, but the current pipeline has no `clarify` action; `escalate` is used as its nearest safe existing behavior.
- Mixed requests are labeled `escalate` unless they explicitly request human handoff, because the single article does not answer the entire request.
- Grounding cases have `expected_relation` and `expected_grounded`; run `python eval.py --grounding --details` to score the binary grounding labels.
- `contradicted` means inconsistent with the source; `unsupported` means the source does not establish the claim.

## Recommended refinement
Measure per-category action accuracy and handoff precision/recall, and manually review factual answer quality and unsupported claims. Tune intent and NLI thresholds on `validation.jsonl` only; evaluate once on `test.jsonl`. Add genuine, consented, de-identified support queries later to test real distribution shift. Avoid training a large language model from scratch on this small benchmark.
