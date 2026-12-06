"""Validate transcription structure and exact text anchors, not annotator truth."""
import json
from pathlib import Path

ALLOWED_STATES = {'affirmed', 'quoted_help_not_asserted', 'conditional_help_not_asserted'}
FIELDS = ('helper_surface', 'helper_head', 'direct_argument_surface', 'direct_argument_head', 'outcome_goal_surface')


def check_ledger(path):
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    if data.get('purpose') != 'developmental_disagreement_preservation_not_gold':
        raise ValueError('cannot validate as gold')
    seen = set()
    for case in data['sentences']:
        text = case['text']
        if case['id'] in seen or not isinstance(text, str) or not text:
            raise ValueError('duplicate or invalid sentence')
        seen.add(case['id'])
        if [x['answer_block'] for x in case['claims']] != ['A', 'B']:
            raise ValueError('both original answer blocks required')
        for c in case['claims']:
            if c['sentence_state'] not in ALLOWED_STATES or c['world_truth'] != 'not_verified':
                raise ValueError('state or truth changed')
            for key in FIELDS:
                value = c[key]
                if value is not None and (not isinstance(value, str) or not value or value not in text):
                    raise ValueError('claim text not found in sentence')
            for stem in ('helper', 'direct_argument'):
                full, head = c[stem+'_surface'], c[stem+'_head']
                if (full is None) != (head is None) or (full is not None and head not in full):
                    raise ValueError('head and surface mismatch')
    return {'cases': len(seen), 'answer_blocks': 2*len(seen),
            'exact_text_anchors_verified': True, 'interpretation_verified': False}


if __name__ == '__main__':
    import sys
    print(check_ledger(sys.argv[1]))
