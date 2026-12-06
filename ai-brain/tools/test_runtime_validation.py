#!/usr/bin/env python3
"""Mock protocol tests only: no real model or network requests."""
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
import io
import json
import contextlib

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain_engine.runtime_validation import validate_loaded_candidate
import run_brain


class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.plan = {'status': 'validation_required', 'candidates': [
            {'engine_id': 'ollama', 'model': 'fixture', 'status': 'needs_validation'}]}
        self.policy = {'schema': 1, 'allow_loaded_model_probe': True, 'excluded_models': []}
        self.loaded = {'models': [{'name': 'fixture'}]}
        self.reply = {'model': 'fixture', 'done': True, 'message': {'content': 'OK'}}

    def test_no_policy_no_transport(self):
        t = Mock()
        self.assertEqual('probe_policy_invalid', validate_loaded_candidate(self.plan, None, t)['reason'])
        t.assert_not_called()

    def test_false_authorization_no_transport(self):
        t = Mock()
        self.policy['allow_loaded_model_probe'] = False
        self.assertFalse(validate_loaded_candidate(self.plan, self.policy, t)['model_request_sent'])
        t.assert_not_called()

    def test_excluded_no_transport(self):
        t = Mock()
        self.policy['excluded_models'] = ['fixture']
        self.assertEqual('no_supported_candidate', validate_loaded_candidate(self.plan, self.policy, t)['reason'])
        t.assert_not_called()

    def test_unloaded_no_post(self):
        t = Mock(return_value={'models': []})
        self.assertEqual('no_already_loaded_candidate', validate_loaded_candidate(self.plan, self.policy, t)['reason'])
        self.assertEqual(1, t.call_count)

    def test_changed_load_no_post(self):
        t = Mock(side_effect=[self.loaded, {'models': []}])
        self.assertEqual('loaded_candidate_changed', validate_loaded_candidate(self.plan, self.policy, t)['reason'])
        self.assertEqual(2, t.call_count)

    def test_response_scoped_and_bounded_payload(self):
        t = Mock(side_effect=[self.loaded, self.loaded, self.reply])
        r = validate_loaded_candidate(self.plan, self.policy, t)
        self.assertEqual('response_observed', r['status'])
        self.assertFalse(r['production_selection_authorized'])
        self.assertFalse(r['execution_verified'])
        self.assertEqual(8, t.call_args.args[1]['options']['num_predict'])
        self.assertEqual(3, t.call_count)

    def test_timeout_failure_exposed(self):
        t = Mock(side_effect=[self.loaded, self.loaded, TimeoutError()])
        r = validate_loaded_candidate(self.plan, self.policy, t)
        self.assertEqual('failed', r['status'])
        self.assertTrue(r['model_request_sent'])
        self.assertEqual('failed_or_unconfirmed', r['attempts'][0]['status'])

    def test_malformed_or_wrong_model_not_success(self):
        for reply in ({}, {**self.reply, 'model': 'other'}, {**self.reply, 'done': False}):
            t = Mock(side_effect=[self.loaded, self.loaded, reply])
            self.assertEqual('failed', validate_loaded_candidate(self.plan, self.policy, t)['status'])

    def test_cli_missing_policy_no_ui(self):
        with patch.object(run_brain, 'runtime_report', return_value={'automatic_plan': self.plan}), patch.object(Path, 'read_text', side_effect=FileNotFoundError), patch.object(run_brain.subprocess, 'call') as call, contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(2, run_brain.main(['--probe-runtime']))
        call.assert_not_called()
        self.assertEqual('probe_policy_invalid', json.loads(out.getvalue())['validation']['reason'])


if __name__ == '__main__':
    unittest.main()
