"""Behavioral smoke study inspired by linguistic capability matrices.

Author-created development cases, not independent gold or copyrighted corpus.
The Korean template analyzer is compared to English only to expose its coverage
limit; no English-trained model is evaluated here.
"""
from pathlib import Path
import json
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain_engine.automatic_help_scope import analyze_help_scope

CASES = [
    ('ko', '지도는 길 찾기에 도움이 되었다.', 'asserted', 'simple'),
    ('ko', '지도가 길 찾기에 도움이 되지 않았다.', 'denied', 'negation'),
    ('ko', '그가 도왔다면 다리는 완성되었을 것이다.', 'not_asserted', 'conditional'),
    ('ko', '그가 도왔다고 말한 사람은 없었다.', 'not_asserted', 'quotation_negated_report'),
    ('en', 'The map helped the traveler.', 'asserted', 'simple'),
    ('en', 'The map did not help the traveler.', 'denied', 'negation'),
    ('en', 'If the map had helped, the trip would have changed.', 'not_asserted', 'conditional'),
    ('en', 'Nobody said that the map helped the traveler.', 'not_asserted', 'quotation_negated_report'),
]

def run():
    rows = []
    for language, text, hypothesis, capability in CASES:
        result = analyze_help_scope(text)
        rows.append({'language': language, 'text': text,
                     'author_scope_hypothesis_not_gold': hypothesis,
                     'capability': capability, 'detected': result.get('scope'),
                     'status': result['status']})
    return {'origin': 'author_written_development_not_independent', 'rows': rows,
            'counts': {lang: {'total': sum(r['language'] == lang for r in rows),
                              'partial': sum(r['language'] == lang and r['status'] == 'partial' for r in rows)}
                       for lang in ('ko', 'en')}}

if __name__ == '__main__':
    print(json.dumps(run(), ensure_ascii=False, indent=2))
