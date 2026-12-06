#!/usr/bin/env python3
"""Draft checks and transcript comparison, not guaranteed language detection."""
import copy
import unittest

import check_response_contract as guard


def fixture(text='결과는 확인했지만 내구성은 미검증입니다.'):
    return {'schema': 1, 'expected_language': 'ko',
            'segments': [{'role': 'body', 'text': text}],
            'manual_review': {key: {'status': 'reviewed', 'note': 'Fixture declaration only.'}
                              for key in guard.REVIEW_ITEMS}}


class ResponseContractTests(unittest.TestCase):
    def test_korean_draft_is_not_delivery_or_truth_proof(self):
        result = guard.check(fixture())
        self.assertEqual('draft_checks_passed', result['status'])
        self.assertEqual('not_observed', result['delivery_status'])
        self.assertFalse(result['semantic_truth_verified'])
        self.assertFalse(result['automatic_chat_gate'])

    def test_observed_incident_pattern_blocked(self):
        result = guard.check(fixture('82개 테스트가 통과했습니다。実際の一時ファイル実行では、確認しました。'))
        self.assertEqual('blocked', result['status'])

    def test_halfwidth_katakana_blocked(self):
        self.assertEqual('blocked', guard.check(fixture('결과 ﾃｽﾄ'))['status'])

    def test_english_example_explicitly_exempted(self):
        draft = fixture()
        draft['segments'].append({'role': 'quote', 'text': '\nI am unavailable before noon.',
                                  'reason': 'English learning example'})
        self.assertEqual('draft_checks_passed', guard.check(draft)['status'])
        self.assertEqual(1, len(guard.check(draft)['exemptions']))

    def test_japanese_incident_quote_requires_reason(self):
        draft = fixture()
        draft['segments'].append({'role': 'quote', 'text': '確認しました。'})
        self.assertEqual('blocked', guard.check(draft)['status'])
        draft['segments'][-1]['reason'] = 'Preserve original incident quotation'
        self.assertEqual('draft_checks_passed', guard.check(draft)['status'])

    def test_manual_review_is_not_assumed(self):
        draft = fixture()
        del draft['manual_review']['conditions']
        self.assertEqual('needs_review', guard.check(draft)['status'])

    def test_empty_manual_note_does_not_pass(self):
        draft = fixture()
        draft['manual_review']['meaning']['note'] = ' '
        self.assertEqual('needs_review', guard.check(draft)['status'])

    def test_english_only_body_needs_review(self):
        self.assertEqual('needs_review', guard.check(fixture('All tests passed.'))['status'])

    def test_exact_observation_matches_without_authentication(self):
        draft = fixture()
        result = guard.reconcile(draft, guard.render(draft), 'Test-supplied visible text')
        self.assertTrue(result['exact_match'])
        self.assertFalse(result['source_authenticated'])
        self.assertFalse(result['automatic_chat_capture'])

    def test_changed_delivery_detected_without_changing_draft(self):
        draft = fixture()
        before = copy.deepcopy(draft)
        result = guard.reconcile(draft, '結果を確認しました。', 'Test incident')
        self.assertEqual('delivery_mismatch', result['state'])
        self.assertEqual('blocked', result['observed_language_check']['status'])
        self.assertEqual(before, draft)

    def test_negation_change_mismatch_even_same_language(self):
        draft = fixture('내구성은 미검증입니다.')
        result = guard.reconcile(draft, '내구성은 검증됐습니다.', 'Test comparison')
        self.assertFalse(result['exact_match'])
        # Hash/string mismatch exposes change, does not interpret the semantics.
        self.assertFalse(result['observed_language_check']['semantic_truth_verified'])

    def test_invalid_shape_rejected(self):
        for draft in ({}, {'schema': 1, 'expected_language': 'ko', 'segments': []}):
            with self.assertRaises(ValueError):
                guard.check(draft)

    def test_no_source_note_rejected(self):
        with self.assertRaises(ValueError):
            guard.reconcile(fixture(), '관측문', '')


if __name__ == '__main__':
    unittest.main()
