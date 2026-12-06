#!/usr/bin/env python3
import unittest
import numpy as np
from run_question_paraphrase import question_pool, validate_phrases, HELD, variants, arrays, features


class ParaphraseTests(unittest.TestCase):
    def test_exact_phrase_split(self):
        audit=validate_phrases()
        self.assertEqual(16,audit['train_unique'])
        self.assertEqual(12,audit['evaluation_unique'])
        self.assertEqual(0,audit['exact_overlap'])

    def test_same_roles_four_variants_and_no_null_in_questions(self):
        pool=question_pool()
        self.assertEqual(set(HELD),set(pool))
        for kind,phrases in pool.items():
            self.assertEqual(4,len(phrases))
            self.assertEqual(4,len(set(phrases)))
            self.assertTrue(all('근거를 찾을 수 없음' not in q for q in phrases))
            self.assertTrue(all(features(q).shape==(128,) for q in phrases))

    def test_evidence_and_target_not_changed_by_question_choices(self):
        _,rows=variants();sf,qf,tqf,y=arrays(rows)
        before=sf.copy();targets=y.copy()
        pool=question_pool()
        question_features=np.array([[features(q) for q in pool[row['kind']]] for row in rows])
        self.assertEqual((192,4,128),question_features.shape)
        np.testing.assert_array_equal(before,sf)
        np.testing.assert_array_equal(targets,y)
        for i in range(0,len(rows),2):
            np.testing.assert_array_equal(question_features[i],question_features[i+1])


if __name__=='__main__':unittest.main()
