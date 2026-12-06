#!/usr/bin/env python3
import unittest
from run_quantized_actor_trial import audit


class QuantizedActorTrialTests(unittest.TestCase):
    def test_distortion_and_semantic_failures_reported_separately(self):
        r=audit();self.assertEqual(r['training_rows'],22)
        self.assertTrue(r['given_gold_help_trigger'])
        self.assertFalse(r['question_target_interpreted'])
        self.assertFalse(r['model_installed'])
        self.assertEqual(r['methods']['ptq_q4']['actual_q4_packed_bytes'],20)
        self.assertEqual(r['methods']['fp32']['fp32_weight_bytes'],28)
        dev=r['suites']['exposed_dev']['scores']
        stress=r['suites']['post_result_stress']['scores']
        self.assertEqual({k:v['correct'] for k,v in dev.items()},
                         {'fp32':6,'ptq_q4':6,'qat_like_q4':6,'ternary_like_w1_58a8':5})
        self.assertEqual({k:v['wrong_answered'] for k,v in stress.items()},
                         {'fp32':2,'ptq_q4':2,'qat_like_q4':2,'ternary_like_w1_58a8':1})


if __name__=='__main__':unittest.main()
