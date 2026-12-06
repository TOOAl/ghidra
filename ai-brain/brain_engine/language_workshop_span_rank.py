"""Inspect model scores for authored gold spans, without changing inference."""
import math


def span_rank(model, text, question, gold_span):
    logp, cache = model.forward(text, question)
    if gold_span is None or tuple(gold_span) not in cache['pairs']:
        raise ValueError('gold span absent from candidate inventory')
    index = cache['pairs'].index(tuple(gold_span))
    scores = [float(v) for v in logp]
    if len(scores)!=len(cache['pairs'])+1 or not all(math.isfinite(v) for v in scores):
        raise ValueError('invalid model scores')
    selected = max(range(len(scores)), key=scores.__getitem__)
    return {'candidate_count': len(scores), 'gold_rank': 1+sum(v>scores[index] for v in scores),
            'gold_selected': selected == index, 'null_selected': selected == len(cache['pairs']),
            'gold_log_margin_from_top': scores[index]-max(scores)}
