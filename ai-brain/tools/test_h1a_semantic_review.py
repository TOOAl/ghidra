#!/usr/bin/env python3
import copy
import hashlib
import json
import unittest
from prepare_h1a_semantic_review import SOURCE, OUTPUT, build_packet, validate_responses


class SemanticReviewTests(unittest.TestCase):
    def setUp(self):
        self.cases=json.loads(SOURCE.read_text())
        self.prompts,self.keys,self.review=build_packet(self.cases)

    def test_prompt_has_no_answer_or_scope_metadata(self):
        self.assertEqual(len(self.prompts),128)
        for p in self.prompts:self.assertEqual(set(p),{'review_id','text','question'})
        self.assertEqual(len({p['review_id'] for p in self.prompts}),128)
        self.assertEqual(json.loads((OUTPUT/'prompts.json').read_text()),self.prompts)
        for c,k in zip(self.cases,self.keys):
            self.assertEqual(k['author_span'],c['expected_span'])
            self.assertEqual(k['case_id'],c['case_id'])

    def test_pending_is_not_completed_or_certified(self):
        report=validate_responses(self.prompts,self.review)
        self.assertEqual(report['counts']['pending'],128)
        self.assertFalse(report['complete'])
        for f in ['semantic_certified','evaluation_ready','training_authorized','independence_verified']:
            self.assertFalse(report[f])

    def test_missing_duplicate_or_unknown_id_rejected(self):
        for mode in ['missing','duplicate','unknown']:
            r=copy.deepcopy(self.review)
            if mode=='missing':r['responses'].pop()
            elif mode=='duplicate':r['responses'][0]=r['responses'][1]
            else:r['responses'][0]['review_id']='unknown'
            with self.assertRaises(ValueError):validate_responses(self.prompts,r)

    def test_invalid_spans_and_empty_rationale_rejected(self):
        for span in [[True,2],[-1,1],[1,999],[2,2],['0',2]]:
            r=copy.deepcopy(self.review)
            r['responses'][0].update(verdict='revise',proposed_span=span,rationale='수정 제안')
            with self.assertRaises(ValueError):validate_responses(self.prompts,r)
        r=copy.deepcopy(self.review);r['responses'][0]['verdict']='accept'
        with self.assertRaises(ValueError):validate_responses(self.prompts,r)

    def test_ambiguity_requires_alternative_and_pending_cannot_hide_judgment(self):
        r=copy.deepcopy(self.review)
        r['responses'][0].update(verdict='ambiguous',rationale='질문 범위가 모호함')
        with self.assertRaises(ValueError):validate_responses(self.prompts,r)
        r['responses'][0]['alternative_interpretation']='부정 명제의 논항을 묻는 것으로 읽힐 수 있음'
        self.assertEqual(validate_responses(self.prompts,r)['counts']['ambiguous'],1)
        r=copy.deepcopy(self.review);r['responses'][0]['proposed_span']=[0,2]
        with self.assertRaises(ValueError):validate_responses(self.prompts,r)

    def test_self_attested_complete_review_still_cannot_certify(self):
        for row in self.review['responses']:row.update(verdict='accept',rationale='형식 시험용 판단, 실제 검토 아님')
        with self.assertRaises(ValueError):validate_responses(self.prompts,self.review)
        self.review.update(reviewer_label='test fixture',independence_statement='self report not verified')
        result=validate_responses(self.prompts,self.review)
        self.assertTrue(result['complete'])
        self.assertFalse(result['semantic_certified']);self.assertFalse(result['independence_verified'])
        self.assertFalse(result['training_authorized']);self.assertFalse(result['evaluation_ready'])

    def test_manifest_files_match(self):
        m=json.loads((OUTPUT/'manifest.json').read_text())
        self.assertEqual(hashlib.sha256(SOURCE.read_bytes()).hexdigest(),m['source_sha256'])
        for name,sha in m['file_sha256'].items():
            self.assertEqual(hashlib.sha256((OUTPUT/name).read_bytes()).hexdigest(),sha)


if __name__=='__main__':unittest.main()
