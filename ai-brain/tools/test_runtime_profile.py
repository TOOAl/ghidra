#!/usr/bin/env python3
"""Mock endpoints and memory: no real model calls or hardware fit proof."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain_engine import slm_bridge as slm


class ProfileTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / 'runtime_profile.json'
        self.bridge = slm.PortableSLMBridge(Path(self.tmp.name) / 'models', self.path)
        self.profile = {'schema': 1, 'engine_id': 'llama_cpp', 'model': 'chosen', 'min_available_gib': 1.5}
        for target, value in [('brain_engine.host_probe._detect_memory_gb', {'status': 'measured', 'available_gb': 2}), ('brain_engine.slm_bridge._http_get_json', {'data': [{'id': 'first'}, {'id': 'chosen'}], 'models': [{'name': 'first'}, {'name': 'chosen'}]})]:
            mock = patch(target, return_value=value)
            mock.start()
            self.addCleanup(mock.stop)

    def write(self, profile=None):
        self.path.write_text(json.dumps(self.profile if profile is None else profile))

    def test_missing_never_auto_selects(self):
        r = self.bridge.detect_active_engine()
        self.assertFalse(r['online'])
        self.assertEqual('profile_missing', r['selection']['reason'])
        self.assertTrue(all(p['status'] == 'models_listed' for p in r['probes']))

    def test_exact_model_not_first(self):
        self.write()
        r = self.bridge.detect_active_engine()
        self.assertTrue(r['online'])
        self.assertEqual('chosen', r['active_model'])
        self.assertFalse(r['inference_verified'])

    def test_exact_engine(self):
        self.profile['engine_id'] = 'ollama'
        self.write()
        r = self.bridge.detect_active_engine()
        self.assertEqual('ollama', r['engine_id'])
        self.assertEqual('chosen', r['active_model'])

    def test_no_silent_substitution(self):
        self.profile['model'] = 'missing'
        self.write()
        r = self.bridge.detect_active_engine()
        self.assertFalse(r['online'])
        self.assertEqual('selected_model_or_endpoint_unavailable', r['selection']['reason'])

    def test_invalid_profiles(self):
        for profile in [[], {}, {**self.profile, 'schema': True}, {**self.profile, 'engine_id': 'unknown'}, {**self.profile, 'engine_id': []}, {**self.profile, 'model': ''}, {**self.profile, 'min_available_gib': True}, {**self.profile, 'min_available_gib': 0}, {**self.profile, 'min_available_gib': float('nan')}, {**self.profile, 'min_available_gib': float('inf')}, {**self.profile, 'min_available_gib': -1}, {**self.profile, 'extra': 1}]:
            with self.subTest(profile=profile):
                self.write(profile)
                r = self.bridge.detect_active_engine()
                self.assertFalse(r['online'])
                self.assertEqual('profile_invalid', r['selection']['reason'])

    def test_corrupt_json(self):
        self.path.write_text('{')
        self.assertEqual('profile_unreadable', self.bridge.detect_active_engine()['selection']['reason'])

    def test_unknown_memory(self):
        self.write()
        with patch('brain_engine.host_probe._detect_memory_gb', return_value={'status': 'unknown', 'available_gb': None}):
            r = self.bridge.detect_active_engine()
        self.assertFalse(r['online'])
        self.assertEqual('memory_unknown', r['selection']['reason'])

    def test_low_memory(self):
        self.write()
        with patch('brain_engine.host_probe._detect_memory_gb', return_value={'status': 'measured', 'available_gb': 0}):
            r = self.bridge.detect_active_engine()
        self.assertFalse(r['online'])
        self.assertEqual('memory_below_profile_floor', r['selection']['reason'])

    def test_resource_block_notifies_only_the_managed_runtime_owner(self):
        self.write()
        callback = Mock()
        bridge = slm.PortableSLMBridge(
            Path(self.tmp.name) / 'models', self.path, on_runtime_blocked=callback
        )
        with patch('brain_engine.host_probe._detect_memory_gb',
                   return_value={'status': 'measured', 'available_gb': 0}):
            result = bridge.detect_active_engine()
        self.assertFalse(result['online'])
        callback.assert_called_once_with('memory_below_profile_floor')

    def test_resource_block_notifies_owner_and_sends_no_model_post(self):
        self.write()
        callback = Mock()
        bridge = slm.PortableSLMBridge(
            Path(self.tmp.name) / 'models', self.path, on_runtime_blocked=callback
        )
        with patch('brain_engine.host_probe._detect_memory_gb',
                   return_value={'status': 'measured', 'available_gb': 0}), \
             patch.object(slm, '_http_post_json') as post:
            result = bridge.answer_with_memories('fixture', {})
        post.assert_not_called()
        callback.assert_called_once_with('memory_below_profile_floor')
        self.assertFalse(result['engine']['online'])
        self.assertEqual('memory_below_profile_floor', result['fallback_reason'])

    def test_blocked_answer_does_not_post(self):
        with patch.object(slm, '_http_post_json') as post:
            r = self.bridge.answer_with_memories('fixture', {})
        post.assert_not_called()
        self.assertEqual('profile_missing', r['fallback_reason'])

    def test_blocked_synthesis_does_not_post(self):
        with patch.object(slm, '_http_post_json') as post:
            r = self.bridge.synthesize_python('fixture')
        post.assert_not_called()
        self.assertEqual('grounded-fallback', r['via'])
        self.assertEqual('profile_missing', r['engine']['selection']['reason'])

    def test_model_order_cannot_change_choice(self):
        self.write()
        with patch.object(slm, '_http_get_json', return_value={'data': [{'id': 'other'}, {'id': 'chosen'}, {'id': 'first'}]}):
            self.assertEqual('chosen', self.bridge.detect_active_engine()['active_model'])


if __name__ == '__main__':
    unittest.main()
