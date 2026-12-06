#!/usr/bin/env python3
"""Automatic observation/planning fixtures, not real inference tests."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain_engine.environment_plan import build_environment_plan
from brain_engine.slm_bridge import PortableSLMBridge


class PlanTests(unittest.TestCase):
    def setUp(self):
        self.env = {'os': 'FixtureOS', 'arch': 'fixture', 'memory': {'status': 'unknown'}}
        self.candidates = [{'engine_id': 'ollama', 'model': 'b'}, {'engine_id': 'llama_cpp', 'model': 'a'}]

    def test_missing_memory_preserved(self):
        p = build_environment_plan(self.env, self.candidates)
        self.assertEqual('validation_required', p['status'])
        self.assertTrue(all('memory_observation' in c['required_checks'] for c in p['candidates']))
        self.assertIsNone(p['selected_model'])
        self.assertFalse(p['model_request_authorized'])

    def test_measured_memory_not_fit_proof(self):
        self.env['memory'] = {'status': 'measured', 'available_gb': 100}
        p = build_environment_plan(self.env, self.candidates)
        self.assertTrue(all('model_resource_requirements' in c['required_checks'] for c in p['candidates']))
        self.assertFalse(p['execution_verified'])

    def test_order_independent_and_deduplicated(self):
        a = build_environment_plan(self.env, self.candidates)
        b = build_environment_plan(self.env, self.candidates[::-1] + self.candidates)
        self.assertEqual(a, b)

    def test_exclusions_do_not_recommend_excluded_candidate(self):
        p = build_environment_plan(self.env, self.candidates, {'excluded_models': ['a'], 'excluded_engines': ['ollama']})
        self.assertEqual('no_candidate', p['status'])
        self.assertTrue(all(c['status'] == 'excluded' for c in p['candidates']))

    def test_invalid_policy_fails_closed(self):
        for policy in ([], {'network': True}, {'excluded_models': 'a'}, {'excluded_models': [1]}):
            with self.subTest(policy=policy):
                self.assertEqual('blocked', build_environment_plan(self.env, self.candidates, policy)['status'])

    def test_empty_candidates_memory_path(self):
        p = build_environment_plan(self.env, [])
        self.assertEqual('no_candidate', p['status'])
        self.assertEqual('memory_retrieval', p['fallback'])

    def test_environment_changes_recomputed(self):
        first = build_environment_plan(self.env, self.candidates)
        second = build_environment_plan({**self.env, 'os': 'OtherOS', 'memory': {'status': 'measured', 'available_gb': 2}}, self.candidates)
        self.assertNotEqual(first['environment'], second['environment'])
        self.assertFalse(second['execution_verified'])

    def test_bridge_builds_plan_without_manual_profile_or_post(self):
        with tempfile.TemporaryDirectory() as tmp, patch('brain_engine.slm_bridge._http_get_json', return_value={'data': [{'id': 'fixture'}], 'models': [{'name': 'fixture'}]}), patch('brain_engine.slm_bridge._http_post_json') as post, patch('brain_engine.host_probe._detect_memory_gb', return_value={'status': 'unknown'}), patch('brain_engine.host_probe._detect_accelerator', return_value={'status': 'unknown'}):
            r = PortableSLMBridge(Path(tmp) / 'models').detect_active_engine()
        self.assertEqual(3, len(r['automatic_plan']['candidates']))
        self.assertEqual('validation_required', r['automatic_plan']['status'])
        self.assertFalse(r['online'])
        post.assert_not_called()


if __name__ == '__main__':
    unittest.main()
