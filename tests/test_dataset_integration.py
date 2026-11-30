import json
from pathlib import Path
import eval as evaluation

ROOT = Path(__file__).resolve().parents[1]


def test_splits_are_disjoint_and_cover_full_dataset():
    splits = {name: evaluation.load_rows(ROOT / 'datasets' / (name + '.jsonl'))
              for name in ('train', 'validation', 'test')}
    all_rows = evaluation.load_rows(ROOT / 'datasets' / 'support_queries_all.jsonl')
    ids = [row['id'] for rows in splits.values() for row in rows]
    assert len(ids) == len(set(ids)) == len(all_rows)
    assert set(ids) == {row['id'] for row in all_rows}
    assert all(row['expected_action'] in ('answered', 'escalate', 'handoff') for row in all_rows)


def test_intent_eval_without_models(monkeypatch):
    import verification
    monkeypatch.setattr(verification, 'classify_intent', lambda question: ('handoff', 0.9))
    result = evaluation.intent_eval([{'question': 'human please', 'expected_intent': 'handoff'}])
    assert result['accuracy'] == 1.0


def test_grounding_eval_without_models(monkeypatch, tmp_path):
    import verification
    monkeypatch.setattr(verification, 'entailment', lambda premise, claim: 0.9 if claim == 'yes' else 0.1)
    path = tmp_path / 'claims.jsonl'
    path.write_text('\n'.join(json.dumps({'premise': 'context', 'claim': claim, 'expected_grounded': expected}) for claim, expected in [('yes', True), ('no', False)]))
    assert evaluation.grounding_eval(path)['accuracy'] == 1.0
