import json
import pytest
import eval as evaluation
import verification

class FakeRetriever:
    def search(self, question, top_n=4, mode='rerank'):
        return [{'source': 'doc.md', 'text': 'You can reset your password.'}]

def test_load_rows_and_missing_file(tmp_path):
    path = tmp_path / 'eval.jsonl'
    path.write_text(json.dumps({'question': 'How?', 'source': 'doc.md'}) + '\n')
    assert evaluation.load_rows(path)[0]['sources'] == ['doc.md']
    with pytest.raises(FileNotFoundError):
        evaluation.load_rows(tmp_path / 'missing.jsonl')

def test_retrieval_no_answerable_rows():
    assert evaluation.retrieval_eval(FakeRetriever(), [{'question': 'x', 'sources': []}], 4) == {}

def test_retrieval_multiple_expected_sources():
    metrics = evaluation.retrieval_eval(FakeRetriever(), [{'question': 'x', 'sources': ['other.md', 'doc.md']}], 4)
    assert metrics['rerank']['hit_rate'] == 1.0

def test_intent_uses_model_scores(monkeypatch):
    monkeypatch.setattr(verification, 'entailment', lambda premise, hypothesis: 0.95 if 'human support' in hypothesis else 0.05)
    assert verification.classify_intent('Connect me with a person')[0] == 'handoff'

def test_grounding_checks_each_claim(monkeypatch):
    monkeypatch.setattr(verification, 'entailment', lambda premise, hypothesis: 0.9 if 'reset' in hypothesis else 0.1)
    hits = [{'text': 'You can reset your password.'}]
    assert verification.verify_grounding('You can reset your password [1].', hits)[0]
    assert not verification.verify_grounding('You can reset your password [1]. Unrelated claim.', hits)[0]
    assert not verification.verify_grounding('Unrelated claim [1].', hits)[0]
