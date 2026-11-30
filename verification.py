"""Shared local NLI model for intent and evidence verification."""
import re
from functools import lru_cache
import config

@lru_cache(maxsize=1)
def _model():
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(config.NLI_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(config.NLI_MODEL)
    model.eval()
    labels = {str(k).lower(): v for k, v in model.config.label2id.items()}
    entail = next((v for k, v in labels.items() if 'entail' in k), None)
    if entail is None:
        raise ValueError(f'NLI model {config.NLI_MODEL} lacks an entailment label: {labels}')
    return tokenizer, model, entail


def entailment(premise: str, hypothesis: str) -> float:
    import torch
    tokenizer, model, entail_id = _model()
    inputs = tokenizer(premise, hypothesis, return_tensors='pt', truncation=True, max_length=512)
    with torch.inference_mode():
        probabilities = model(**inputs).logits.softmax(dim=-1)[0]
    return float(probabilities[entail_id])


def classify_intent(question: str) -> tuple[str, float]:
    """NLI-based classification; general questions remain knowledge requests."""
    hypotheses = {
        'handoff': 'The customer is asking to speak to a human support agent or representative.',
        'question': 'The customer is asking for information or instructions about a product or service.',
    }
    scores = {label: entailment(question, hypothesis) for label, hypothesis in hypotheses.items()}
    if scores['handoff'] >= config.INTENT_THRESHOLD and scores['handoff'] > scores['question']:
        return 'handoff', scores['handoff']
    return 'question', scores['question']


def verify_grounding(answer: str, hits: list[dict]) -> tuple[bool, float]:
    """Require every substantive answer sentence to be supported by its cited chunks.

    NLI is a probabilistic check, not a proof of factual correctness.
    """
    from pipeline import check_citations
    cited = check_citations(answer, len(hits))
    if not cited:
        return False, 0.0
    sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+|\n+', answer) if s.strip()]
    scores = []
    for sentence in sentences:
        refs = {int(n) for n in re.findall(r'\[(\d+)\]', sentence)}
        claim = re.sub(r'\[\d+\]', '', sentence).strip(' .')
        if not claim:
            continue
        # A sentence without a citation is not grounded, even if another sentence is.
        if not refs:
            return False, 0.0
        score = max(entailment(hits[i - 1]['text'], claim) for i in refs)
        scores.append(score)
    confidence = min(scores) if scores else 0.0
    return confidence >= config.MIN_CONFIDENCE, confidence
