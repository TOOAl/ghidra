#!/usr/bin/env python3
import copy
import unittest
from h1_io_contract import build_view, supervision_accounting, validate_input, validate_output


def fixture():
    # Only a formatting fixture; interpretation correctness is not certified.
    raw = dict(text='가가 나를 보았다.', question='누가 보았는가?', allowed_context=[])
    target = dict(candidates=[dict(candidate_id='c1', interpretation='가가 보았다.',
                                   evidence_spans=[dict(source_id='text', start=0, end=len(raw['text']), quote=raw['text'])],
                                   assumptions=[])],
                  unresolved_questions=[], coverage='not_established', abstention_reason=None)
    return raw, target


class H1ContractTests(unittest.TestCase):
    def setUp(self):
        self.raw, self.target = fixture()

    def test_raw_view_invariant_under_supervision_changes(self):
        before = copy.deepcopy((self.raw, self.target))
        a = build_view(self.raw, self.target)
        other = {'gold_candidates': ['DO_NOT_LEAK'], 'candidate_count': 999, 'expected': 'hidden'}
        self.assertEqual(a, build_view(self.raw, other))
        self.assertEqual(a['model_input'], self.raw)
        self.assertEqual((self.raw, self.target), before)
        self.assertFalse(a['training_authorized'])

    def test_forbidden_top_level_metadata_rejected(self):
        for key in ('expected', 'candidate_count', 'source_label', 'parse_tree', 'rationale', 'split'):
            with self.subTest(key=key):
                bad = copy.deepcopy(self.raw)
                bad[key] = 'hidden'
                with self.assertRaises(ValueError):
                    validate_input(bad)

    def test_oracle_explicit_separate_and_no_shared_mutation(self):
        oracle = build_view(self.raw, self.target, mode='oracle_candidates_diagnostic')
        self.assertFalse(oracle['measures_candidate_generation'])
        self.assertTrue(oracle['supervision_supplied'])
        oracle['model_input']['oracle_candidates'][0]['interpretation'] = 'modified'
        self.assertNotEqual(oracle['model_input']['oracle_candidates'], self.target['candidates'])
        with self.assertRaises(ValueError):
            build_view(self.raw, mode='oracle_candidates_diagnostic')
        with self.assertRaises(ValueError):
            build_view(self.raw, mode='training_approved')

    def test_span_validation_and_accounting(self):
        self.assertTrue(validate_output(self.target, self.raw)['structural_pass'])
        self.assertFalse(validate_output(self.target, self.raw)['semantic_certified'])
        self.assertEqual(supervision_accounting(self.target, self.raw)['candidate_count'], 1)
        self.target['candidates'][0]['evidence_spans'][0]['start'] = True
        with self.assertRaises(ValueError):
            validate_output(self.target, self.raw)

    def test_context_ids_and_source_scope(self):
        self.raw['allowed_context'] = [dict(context_id='ctx1', text='추가 문맥')]
        self.target['candidates'][0]['evidence_spans'] = [dict(source_id='ctx1', start=0, end=2, quote='추가')]
        self.assertTrue(validate_output(self.target, self.raw)['structural_pass'])
        self.raw['allowed_context'][0]['context_id'] = 'text'
        with self.assertRaises(ValueError):
            validate_input(self.raw)

    def test_empty_candidates_explicit_abstention_not_success(self):
        self.target['candidates'] = []
        with self.assertRaises(ValueError):
            validate_output(self.target, self.raw)
        self.target['abstention_reason'] = '해석을 생성하지 못함'
        report = validate_output(self.target, self.raw)
        self.assertTrue(report['structural_pass'])
        self.assertFalse(report['evaluation_ready'])

    def test_duplicates_and_exhaustiveness_claim_rejected(self):
        self.target['candidates'].append(copy.deepcopy(self.target['candidates'][0]))
        with self.assertRaises(ValueError):
            validate_output(self.target, self.raw)
        self.target = fixture()[1]
        self.target['coverage'] = 'exhaustive'
        with self.assertRaises(ValueError):
            validate_output(self.target, self.raw)

    def test_text_embedded_leakage_is_not_certified_away(self):
        # Document the limit: key allowlists are not a semantic contamination detector.
        self.raw['allowed_context'] = [dict(context_id='ctx1', text='정답 해설이 섞인 문맥')]
        result = build_view(self.raw)
        self.assertIn('정답 해설', result['model_input']['allowed_context'][0]['text'])
        self.assertFalse(result['evaluation_ready'])
        self.assertIn('does not detect', result['warning'])


if __name__ == '__main__':
    unittest.main()
