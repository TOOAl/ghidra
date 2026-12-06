#!/usr/bin/env python3
import unittest
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain_engine.verified_plan_loop import Step, digest


def step():
    return Step('resolve question', digest({'utterance':'민수가 말했다'}), 'who spoke',
                ('speaker identity unconfirmed',), ('test_output',), 'local-test-v1')


class PlanLoopTests(unittest.TestCase):
    def test_checked_is_not_truth(self):
        s=step(); s.delegate_result({'answer':'민수'},context_digest=s.context_digest,question_target=s.question_target)
        s.verify(artifact_digest=s.proposal_digest,verifier=s.verifier,passed=True,evidence={'test_output':'ok'})
        self.assertEqual(s.report()['status'],'checked')
        self.assertFalse(s.report()['semantic_truth_verified'])
        with self.assertRaises(ValueError): s.delegate_result('new',context_digest=s.context_digest,question_target=s.question_target)

    def test_context_target_and_artifact_binding(self):
        for mismatch in ('context', 'target'):
            s=step(); s.delegate_result('claim',context_digest='other' if mismatch=='context' else s.context_digest,
                                        question_target='other' if mismatch=='target' else s.question_target)
            self.assertEqual(s.report()['failure'],'context_or_target_mismatch')
        s=step(); s.delegate_result('claim',context_digest=s.context_digest,question_target=s.question_target)
        s.verify(artifact_digest=digest('changed'),verifier=s.verifier,passed=True,evidence={'test_output':'ok'})
        self.assertEqual(s.report()['failure'],'verifier_or_artifact_mismatch')

    def test_fail_closed_and_retry_requires_new_step(self):
        for passed, evidence, expected in ((False, {'test_output':'ok'}, 'checker_failed'),
                                           (True, {}, 'evidence_missing'),
                                           ('true', {'test_output':'ok'}, 'checker_failed')):
            s=step(); s.delegate_result('claim',context_digest=s.context_digest,question_target=s.question_target)
            s.verify(artifact_digest=s.proposal_digest,verifier=s.verifier,passed=passed,evidence=evidence)
            self.assertEqual(s.report()['failure'],expected)
            with self.assertRaises(ValueError): s.verify(artifact_digest=s.proposal_digest,verifier=s.verifier,passed=True,evidence={'test_output':'ok'})


if __name__=='__main__': unittest.main()
