#!/usr/bin/env python3
"""언어 진화 워크숍 시뮬레이터(LanguageEvolutionWorkshopSimulator) 단위 테스트 (P3-3: 코어 모듈 테스트).

외부 라이브러리 미사용. 순수 Python 기반 시뮬레이션 로직을 검증한다.
KLUE 미사용.
"""

import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain_engine.language_evolution_workshop_simulator import (
    LanguageEvolutionWorkshopSimulator,
    SubGoal,
    Plan,
    DelegatedTask,
    SimulationResult,
    create_plan,
    delegate_tasks,
)


class SubGoalTests(unittest.TestCase):
    """SubGoal 데이터 클래스 테스트"""

    def test_creation(self):
        """하위 목표 생성"""
        goal = SubGoal(
            goal_id='g1',
            description='형태소 분석',
            responsible_module='korean_morph',
            priority='P0',
            input_context={},
            expected_output={},
            verification_criteria={},
        )
        self.assertEqual(goal.goal_id, 'g1')
        self.assertEqual(goal.priority, 'P0')
        self.assertEqual(goal.failure_fallback, 'abstain')


class PlanTests(unittest.TestCase):
    """Plan 데이터 클래스 테스트"""

    def test_creation(self):
        """계획 생성"""
        plan = Plan(
            problem_id='p1',
            problem_statement='테스트 문제',
            sub_goals=[],
            priority_order=[],
            context_analysis={},
        )
        self.assertEqual(plan.problem_id, 'p1')
        self.assertEqual(plan.problem_statement, '테스트 문제')
        self.assertEqual(len(plan.sub_goals), 0)


class DelegatedTaskTests(unittest.TestCase):
    """DelegatedTask 데이터 클래스 테스트"""

    def test_creation(self):
        """위임 작업 생성"""
        goal = SubGoal(
            goal_id='g1',
            description='테스트',
            responsible_module='test',
            priority='P0',
            input_context={},
            expected_output={},
            verification_criteria={},
        )
        task = DelegatedTask(
            task_id='t1',
            sub_goal=goal,
            assigned_to='module_a',
            context_passed={},
            interface_spec={},
        )
        self.assertEqual(task.task_id, 't1')
        self.assertEqual(task.assigned_to, 'module_a')


class SimulationResultTests(unittest.TestCase):
    """SimulationResult 데이터 클래스 테스트"""

    def test_creation(self):
        """시뮬레이션 결과 생성"""
        result = SimulationResult(
            problem_id='p1',
            source_text='테스트 원문',
            plan=Plan(
                problem_id='p1',
                problem_statement='테스트',
                sub_goals=[],
                priority_order=[],
                context_analysis={},
            ),
            tasks=[],
            execution_trace=[],
            final_output={},
            verification_passed=True,
            hallucination_detected=False,
            confidence='high',
            abstain=False,
            abstain_reason=None,
        )
        self.assertEqual(result.problem_id, 'p1')
        self.assertTrue(result.verification_passed)
        self.assertFalse(result.hallucination_detected)
        self.assertEqual(result.confidence, 'high')
        self.assertFalse(result.abstain)


class CreatePlanTests(unittest.TestCase):
    """create_plan 함수 테스트"""

    def test_create_plan(self):
        """계획 생성"""
        plan = create_plan(
            problem_id='p1',
            problem_statement='이 문서에서 주요 사건을 추출하라.',
            source_text='이철수가 내일 회의를 엽니다.',
        )
        self.assertIsInstance(plan, Plan)
        self.assertEqual(plan.problem_id, 'p1')
        self.assertEqual(plan.problem_statement, '이 문서에서 주요 사건을 추출하라.')
        self.assertIsInstance(plan.sub_goals, list)
        self.assertIsInstance(plan.context_analysis, dict)


class DelegateTasksTests(unittest.TestCase):
    """delegate_tasks 함수 테스트"""

    def test_delegate_tasks(self):
        """작업 위임"""
        plan = create_plan(
            problem_id='p1',
            problem_statement='이 문서에서 주요 사건을 추출하라.',
            source_text='이철수가 내일 회의를 엽니다.',
        )
        tasks = delegate_tasks(plan)
        self.assertIsInstance(tasks, list)
        self.assertGreater(len(tasks), 0)
        for task in tasks:
            self.assertIsInstance(task, DelegatedTask)


class LanguageEvolutionWorkshopSimulatorTests(unittest.TestCase):
    """LanguageEvolutionWorkshopSimulator 클래스 테스트"""

    def setUp(self):
        self.simulator = LanguageEvolutionWorkshopSimulator()

    def test_initialization(self):
        """초기화"""
        self.assertIsNotNone(self.simulator.morph_analyzer)
        self.assertIsNotNone(self.simulator.event_probe)
        self.assertIsNotNone(self.simulator.cross_checker)
        self.assertIsNotNone(self.simulator.consistency_checker)
        self.assertIsNotNone(self.simulator.failure_loop)
        self.assertIsNotNone(self.simulator.confidence_manager)

    def test_run_simulation_basic(self):
        """기본 시뮬레이션"""
        result = self.simulator.run_simulation(
            problem_id='p1',
            problem_statement='이 문서에서 주요 사건을 추출하라.',
            source_text='이철수가 내일 회의를 엽니다.',
            question='누가 회의를 엽니까?',
        )
        self.assertIsInstance(result, SimulationResult)
        self.assertEqual(result.problem_id, 'p1')
        self.assertEqual(result.source_text, '이철수가 내일 회의를 엽니다.')
        self.assertIsInstance(result.plan, Plan)
        self.assertIsInstance(result.tasks, list)
        self.assertIsInstance(result.execution_trace, list)
        self.assertIsInstance(result.final_output, dict)
        self.assertIsInstance(result.verification_passed, bool)
        self.assertIsInstance(result.hallucination_detected, bool)
        self.assertIsInstance(result.confidence, str)
        self.assertIsInstance(result.abstain, bool)

    def test_run_simulation_empty_text(self):
        """빈 원문"""
        result = self.simulator.run_simulation(
            problem_id='p2',
            problem_statement='테스트',
            source_text='',
            question='무엇인가?',
        )
        self.assertIsInstance(result, SimulationResult)
        self.assertIsInstance(result.verification_passed, bool)

    def test_deterministic(self):
        """동일한 입력으로 동일한 결과"""
        result1 = self.simulator.run_simulation(
            problem_id='p3',
            problem_statement='테스트',
            source_text='이철수가 회의를 엽니다.',
            question='누가?',
        )
        result2 = self.simulator.run_simulation(
            problem_id='p3',
            problem_statement='테스트',
            source_text='이철수가 회의를 엽니다.',
            question='누가?',
        )
        self.assertEqual(result1.verification_passed, result2.verification_passed)
        self.assertEqual(result1.hallucination_detected, result2.hallucination_detected)


if __name__ == '__main__':
    unittest.main()