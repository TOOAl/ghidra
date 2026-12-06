#!/usr/bin/env python3
"""연구 탐침→계획·위임·검증 루프 통합 테스트.

실제 언어 이해나 정확도를 보증하지 않는다. 통합 구조가 의도대로 작동하는지만 확인.
"""
import sys
from pathlib import Path
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain_engine.probe_plan_integration import (
    ProbePlanIntegrator, ProbePlanResult, PlanStep,
)
from brain_engine.verified_plan_loop import Step


class ProbePlanIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.integrator = ProbePlanIntegrator()

    def test_empty_input_abstains(self):
        r = self.integrator.integrate('', '무슨 일이 있었는가?')
        self.assertTrue(r.abstain)
        self.assertEqual(r.failure_mode, 'empty_input')
        r = self.integrator.integrate('어떤 문장이다.', '')
        self.assertTrue(r.abstain)

    def test_integration_produces_plan_steps(self):
        text = ('가람가 도서관에서 독서 모임을 열었다. '
                '나래가 체육관에서 운동 수업을 열었다.')
        q = '운동 수업을 연 사람은 누구인가?'
        r = self.integrator.integrate(text, q)
        self.assertFalse(r.abstain)
        self.assertGreaterEqual(len(r.steps), 3)  # 2 events + 1 target + relations
        for step in r.steps:
            self.assertIsInstance(step, PlanStep)
            self.assertEqual(step.verifier, 'independent_reviewer')
            self.assertEqual(step.status, 'planned')
            self.assertGreater(len(step.required_evidence), 0)

    def test_steps_convert_to_verified_plan_loop(self):
        text = '가람가 도서관에서 독서 모임을 열었다.'
        q = '독서 모임을 연 사람은 누구인가?'
        r = self.integrator.integrate(text, q)
        steps = self.integrator.to_plan_loop_steps(r)
        self.assertGreaterEqual(len(steps), 1)
        for step in steps:
            self.assertIsInstance(step, Step)
            self.assertEqual(step.status, 'planned')
            self.assertEqual(step.proposal_digest, '')

    def test_abstention_produces_no_steps(self):
        text = '가람가 도서관에서 독서 모임을 열었다.'
        q = '수영 강습을 연 사람은 누구인가?'  # 원문에 없는 사건
        r = self.integrator.integrate(text, q)
        self.assertTrue(r.abstain)
        self.assertEqual(r.failure_mode, 'no_target')
        # 보류 시에는 검증 단계가 생성되지 않음
        self.assertEqual(len(r.steps), 0)

    def test_failure_log_is_preserved(self):
        text = '가람가 도서관에서 독서 모임을 열었다.'
        q = '수영 강습을 연 사람은 누구인가?'
        r = self.integrator.integrate(text, q)
        self.assertGreaterEqual(len(r.failure_log), 1)
        for fl in r.failure_log:
            self.assertIn(fl.step, ('integrate', 'select_target', 'probe'))

    def test_context_digest_is_deterministic(self):
        text = '가람가 도서관에서 독서 모임을 열었다.'
        q = '독서 모임을 연 사람은 누구인가?'
        r1 = self.integrator.integrate(text, q)
        r2 = self.integrator.integrate(text, q)
        self.assertEqual(r1.source_text_digest, r2.source_text_digest)
        for s in r1.steps:
            self.assertIsInstance(s.context_digest, str)
            self.assertGreater(len(s.context_digest), 0)

    def test_plan_steps_have_required_evidence(self):
        text = '가람가 도서관에서 독서 모임을 열었다.'
        q = '독서 모임을 연 사람은 누구인가?'
        r = self.integrator.integrate(text, q)
        for step in r.steps:
            self.assertGreater(len(step.required_evidence), 0)
            for evidence in step.required_evidence:
                self.assertIsInstance(evidence, str)
                self.assertGreater(len(evidence.strip()), 0)

    def test_no_operational_connection(self):
        """통합 결과가 운영 경로로 연결되지 않음을 확인."""
        text = '가람가 도서관에서 독서 모임을 열었다.'
        q = '독서 모임을 연 사람은 누구인가?'
        r = self.integrator.integrate(text, q)
        # 모든 단계의 verifier가 independent_reviewer (외부 확인 필요)
        for step in r.steps:
            self.assertEqual(step.verifier, 'independent_reviewer')
        # abstain 시에는 어떤 단계도 생성되지 않음 (운영 연결 차단)
        r2 = self.integrator.integrate('어떤 문장이다.', '수영 강습은 누구인가?')
        self.assertTrue(r2.abstain)
        self.assertEqual(len(r2.steps), 0)


if __name__ == '__main__':
    unittest.main()
