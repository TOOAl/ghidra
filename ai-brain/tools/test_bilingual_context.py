#!/usr/bin/env python3
"""Fixture approvals below are NOT human review or model predictions."""
import copy
import json
from pathlib import Path
import unittest

from build_bilingual_review import build
from score_bilingual_context import content_digest, score, validate_decision

ROOT = Path(__file__).resolve().parent.parent


class BilingualTests(unittest.TestCase):
    def setUp(self):
        self.data = json.loads((ROOT / 'evaluation/bilingual_context_review.json').read_text())
        self.pred = {'predictions': [dict(id=c['id'], language=lang, **copy.deepcopy(c['candidate']))
                                     for c in self.data['cases'] for lang in ('ko', 'en')]}

    def fixture(self):
        data = copy.deepcopy(self.data)
        for c in data['cases']:
            c['review'] = {'status': 'approved', 'reviewer': 'TEST_ONLY_NOT_HUMAN',
                           'translation_equivalence': 'approved', 'content_digest': content_digest(c),
                           'approved': copy.deepcopy(c['candidate'])}
        return data

    def test_drafts_blocked(self):
        with self.assertRaisesRegex(ValueError, 'review required'):
            score(self.data, self.pred)

    def test_translation_not_implicitly_approved(self):
        data = self.fixture()
        data['cases'][0]['review']['translation_equivalence'] = None
        with self.assertRaises(ValueError):
            score(data, self.pred)

    def test_either_language_or_assumption_edit_blocks(self):
        for section, key in [('texts','ko'),('texts','en'),('assumptions','en')]:
            data = self.fixture()
            if section == 'texts':
                data['cases'][0][section][key]['a'] += ' EDIT'
            else:
                data['cases'][0][section][key] += ' EDIT'
            with self.subTest(section=section,key=key), self.assertRaisesRegex(ValueError, 'changed'):
                score(data, self.pred)

    def test_missing_duplicate_or_extra_language_blocks(self):
        for mode in ('missing','duplicate','extra_language'):
            p = copy.deepcopy(self.pred)
            if mode == 'missing':
                p['predictions'].pop()
            elif mode == 'duplicate':
                p['predictions'].append(p['predictions'][0])
            else:
                p['predictions'][0]['language'] = 'fr'
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                score(self.fixture(), p)

    def test_metrics_separate_language_and_axis(self):
        p = copy.deepcopy(self.pred)
        row = next(r for r in p['predictions'] if r['id'] == 'B02' and r['language'] == 'en')
        row['relation'] = 'contradiction'
        result = score(self.fixture(), p)
        self.assertEqual(1, result['metrics']['ko']['joint_accuracy'])
        self.assertEqual(11/12, result['metrics']['en']['relation_accuracy'])
        self.assertEqual(1, result['metrics']['en']['sufficiency_accuracy'])
        self.assertEqual(11/12, result['cross_language_decision_agreement'])
        self.assertFalse(result['production_promoted'])

    def test_agreement_does_not_mean_correctness(self):
        p = copy.deepcopy(self.pred)
        for r in p['predictions']:
            if r['id'] == 'B02':
                r['relation'] = 'contradiction'
        result = score(self.fixture(), p)
        self.assertEqual(1, result['cross_language_decision_agreement'])
        self.assertLess(result['metrics']['ko']['relation_accuracy'], 1)

    def test_invalid_axes_or_inconsistent_abstention_block(self):
        for key,value in [('relation','compatible'),('sufficiency','needs_context'),
                          ('context_difference',['none','time']),('missing_slots',['imagined'])]:
            r = copy.deepcopy(self.pred['predictions'][0]); r[key]=value
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_decision(r)

    def test_generator_matches_content_and_digests(self):
        self.assertEqual([content_digest(c) for c in build()['cases']],
                         [content_digest(c) for c in self.data['cases']])
        self.assertEqual(12, len(self.data['cases']))
        for c in self.data['cases']:
            self.assertEqual(content_digest(c), c['content_digest'])
            self.assertFalse(c['training_allowed'])
            validate_decision(c['candidate'])

    def test_direction_cannot_silently_change(self):
        data = self.fixture(); data['relation_direction'] = 'B_to_A'
        with self.assertRaises(ValueError):
            score(data, self.pred)


if __name__ == '__main__':
    unittest.main()
