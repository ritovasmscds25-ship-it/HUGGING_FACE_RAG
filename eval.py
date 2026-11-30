"""Evaluate retrieval and (optionally) full local RAG inference.

Rows: {"question": "...", "source": "doc.md"} or {"question": "...", "source": null}
Optional: "sources": ["doc1.md", "doc2.md"] for multiple acceptable sources.
Run: python eval.py [dataset.jsonl] [--e2e] [--top-n 4] [--details]
"""
import argparse
import json
from collections import Counter
from pathlib import Path
import config
from retriever import Retriever

MODES = ('dense', 'bm25', 'hybrid', 'rerank')


def load_rows(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(f'{path} not found. Create JSONL rows with question and source (null for unanswerable).')
    rows = []
    for number, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if not isinstance(row, dict) or not isinstance(row.get('question'), str) or not row['question'].strip():
                raise ValueError('question must be a nonempty string')
            sources = row.get('sources', [row.get('source')] if row.get('source') else [])
            if not isinstance(sources, list) or not all(isinstance(s, str) and s for s in sources):
                raise ValueError('sources must be a list of nonempty strings')
            row['sources'] = sources
            rows.append(row)
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            raise ValueError(f'Invalid evaluation row {number} in {path}: {exc}') from exc
    if not rows:
        raise ValueError(f'No evaluation rows found in {path}')
    return rows


def retrieval_eval(retriever, rows: list[dict], top_n: int, details: bool = False) -> dict:
    answerable = [r for r in rows if r['sources']]
    print(f'Retrieval: {len(answerable)} answerable questions, top-{top_n}')
    if not answerable:
        print('No answerable questions: retrieval evaluation skipped.')
        return {}
    print(f"{'mode':<9} {'hit@'+str(top_n):>9} {'MRR':>9}")
    metrics = {}
    for mode in MODES:
        hits, rr = 0, 0.0
        for row in answerable:
            results = retriever.search(row['question'], top_n=top_n, mode=mode)
            sources = [r['source'] for r in results]
            positions = [i for i, src in enumerate(sources) if src in row['sources']]
            if positions:
                hits += 1
                rr += 1.0 / (min(positions) + 1)
            elif details:
                print(f'  MISS [{mode}] {row["question"]!r} expected={row["sources"]!r}')
        metrics[mode] = {'hit_rate': hits / len(answerable), 'mrr': rr / len(answerable)}
        print(f"{mode:<9} {metrics[mode]['hit_rate']:>9.2%} {metrics[mode]['mrr']:>9.3f}")
    return metrics


def e2e_eval(retriever, rows: list[dict], details: bool = False) -> dict:
    import pipeline
    stats = dict(correct_source=0, wrong_source=0, unnecessary_escalation=0,
                 correct_refusal=0, wrongly_answered=0, errors=0)
    answerable = sum(bool(r['sources']) for r in rows)
    unanswerable = len(rows) - answerable
    confidences = []
    actions = []
    for row in rows:
        response = pipeline.answer(retriever, row['question'])
        action = response.get('action')
        actions.append((row.get('expected_action'), action, row.get('category', 'unknown')))
        if response.get('reason') == 'error':
            stats['errors'] += 1
        if response.get('grounding_confidence') is not None:
            confidences.append(response['grounding_confidence'])
        if row['sources']:
            if action != 'answered':
                stats['unnecessary_escalation'] += 1
            elif any(s['source'] in row['sources'] for s in response.get('sources', [])):
                stats['correct_source'] += 1
            else:
                stats['wrong_source'] += 1
        else:
            stats['wrongly_answered' if action == 'answered' else 'correct_refusal'] += 1
        if details:
            print(json.dumps({'question': row['question'], 'expected_sources': row['sources'], **response}, ensure_ascii=False))
    print(f'\nEnd-to-end: {answerable} answerable, {unanswerable} unanswerable')
    for key, denominator in [('correct_source', answerable), ('wrong_source', answerable),
                             ('unnecessary_escalation', answerable), ('correct_refusal', unanswerable),
                             ('wrongly_answered', unanswerable)]:
        if denominator:
            print(f'{key:<24} {stats[key] / denominator:>7.1%} ({stats[key]}/{denominator})')
    print(f"pipeline_errors          {stats['errors']}")
    if confidences:
        print(f'average_grounding_confidence {sum(confidences)/len(confidences):.3f}')
    labeled = [(expected, predicted, category) for expected, predicted, category in actions if expected]
    if labeled:
        stats['action_accuracy'] = sum(a == b for a, b, _ in labeled) / len(labeled)
        print(f"action_accuracy          {stats['action_accuracy']:.1%} ({len(labeled)} labeled)")
        for category in sorted({c for _, _, c in labeled}):
            group = [(a, b) for a, b, c in labeled if c == category]
            print(f"  {category:<24} {sum(a == b for a, b in group)}/{len(group)}")
        for label in ('answered', 'handoff', 'escalate'):
            tp = sum(a == b == label for a, b, _ in labeled)
            pred = sum(b == label for _, b, _ in labeled)
            gold = sum(a == label for a, _, _ in labeled)
            precision = tp / pred if pred else 0.0
            recall = tp / gold if gold else 0.0
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
            print(f'  {label}: precision={precision:.3f} recall={recall:.3f} f1={f1:.3f} support={gold}')
    print('Note: source matching and NLI confidence do NOT establish factual answer correctness.')
    return stats


def intent_eval(rows: list[dict], details: bool = False) -> dict:
    from verification import classify_intent
    labeled = [r for r in rows if r.get('expected_intent')]
    if not labeled:
        print('No intent labels; intent evaluation skipped.')
        return {}
    counts = Counter()
    for row in labeled:
        predicted, confidence = classify_intent(row['question'])
        expected = row['expected_intent']
        counts[(expected, predicted)] += 1
        if details and expected != predicted:
            print(f'INTENT MISS {row["id"] if "id" in row else row["question"]}: expected={expected}, predicted={predicted}, confidence={confidence:.3f}')
    accuracy = sum(n for (a, b), n in counts.items() if a == b) / len(labeled)
    print(f'Intent accuracy: {accuracy:.1%} ({len(labeled)} cases)')
    for label in sorted({k for pair in counts for k in pair}):
        tp = counts[(label, label)]
        predicted = sum(n for (_, b), n in counts.items() if b == label)
        expected = sum(n for (a, _), n in counts.items() if a == label)
        precision = tp / predicted if predicted else 0.0
        recall = tp / expected if expected else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        print(f'  {label}: precision={precision:.3f} recall={recall:.3f} f1={f1:.3f} support={expected}')
    return {'accuracy': accuracy, 'confusion': dict((f'{a}->{b}', n) for (a, b), n in counts.items())}


def grounding_eval(path: Path, details: bool = False) -> dict:
    from verification import entailment
    cases = []
    for number, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row.get('premise'), str) or not isinstance(row.get('claim'), str) or not isinstance(row.get('expected_grounded'), bool):
            raise ValueError(f'Invalid grounding row {number} in {path}')
        cases.append(row)
    if not cases:
        raise ValueError('No grounding cases found')
    correct = 0
    false_accepts = 0
    unsupported = 0
    for row in cases:
        score = entailment(row['premise'], row['claim'])
        predicted = score >= config.MIN_CONFIDENCE
        expected = row['expected_grounded']
        correct += predicted == expected
        false_accepts += predicted and not expected
        unsupported += not expected
        if details:
            print(f"{row.get('id', '')} expected={expected} predicted={predicted} entailment={score:.3f}")
    metrics = {'accuracy': correct / len(cases), 'false_accept_rate': false_accepts / unsupported if unsupported else 0.0, 'total': len(cases)}
    print(f"Grounding accuracy: {metrics['accuracy']:.1%} ({len(cases)} cases); false accept rate: {metrics['false_accept_rate']:.1%}")
    print('This evaluates evidence-claim entailment, not full generated-answer factuality.')
    return metrics

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('file', nargs='?', default='eval_set.jsonl')
    parser.add_argument('--e2e', action='store_true', help='Run generation, intent and grounding models')
    parser.add_argument('--top-n', type=int, default=config.TOP_N)
    parser.add_argument('--details', action='store_true')
    parser.add_argument('--intent', action='store_true', help='Evaluate labeled intent classification')
    parser.add_argument('--grounding', nargs='?', const='datasets/grounding_claims.jsonl', metavar='PATH', help='Evaluate NLI evidence-claim grounding; skips retrieval')
    args = parser.parse_args()
    if args.top_n < 1:
        parser.error('--top-n must be positive')
    if args.grounding:
        grounding_eval(Path(args.grounding), args.details)
        return
    rows = load_rows(Path(args.file))
    if args.intent:
        intent_eval(rows, args.details)
    if not args.intent or args.e2e:
        retriever = Retriever()
        retrieval_eval(retriever, rows, args.top_n, args.details)
        if args.e2e:
            e2e_eval(retriever, rows, args.details)

if __name__ == '__main__':
    main()
