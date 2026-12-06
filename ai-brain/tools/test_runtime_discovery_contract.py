#!/usr/bin/env python3
"""Mock-only device/listing/request boundary tests; no real model inference."""
import sys
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain_engine import host_probe as host
from brain_engine import slm_bridge as slm


class DiscoveryTests(unittest.TestCase):
    def test_apple_architecture_is_candidate(self):
        with patch.object(host.platform, 'system', return_value='Darwin'), patch.object(host.platform, 'machine', return_value='arm64'):
            r = host._detect_accelerator()
        self.assertEqual('candidate', r['status'])
        self.assertFalse(r['backend_verified'])

    def test_nvidia_device_is_not_cuda_runtime_proof(self):
        with patch.object(host.platform, 'system', return_value='Linux'), patch.object(host.shutil, 'which', return_value='/fixture/nvidia-smi'), patch.object(host.subprocess, 'check_output', return_value=b'Fixture GPU\n'):
            r = host._detect_accelerator()
        self.assertEqual('device_observed', r['status'])
        self.assertFalse(r['runtime_verified'])

    def test_no_tool_not_proof_of_no_gpu(self):
        with patch.object(host.platform, 'system', return_value='Linux'), patch.object(host.shutil, 'which', return_value=None):
            r = host._detect_accelerator()
        self.assertEqual('unknown', r['mode'])
        self.assertEqual('unknown', r['status'])

    def test_tool_failure_exposed(self):
        with patch.object(host.platform, 'system', return_value='Linux'), patch.object(host.shutil, 'which', return_value='/fixture/tool'), patch.object(host.subprocess, 'check_output', side_effect=TimeoutError):
            r = host._detect_accelerator()
        self.assertEqual('error', r['status'])
        self.assertEqual('TimeoutError', r['reason'])

    def test_candidate_does_not_raise_score(self):
        self.assertEqual(host._evaluate_environment(4, 2, 2, 10, 'unknown')['score'], host._evaluate_environment(4, 2, 2, 10, 'cuda')['score'])

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        profile = Path(self.tmp.name) / 'profile.json'
        profile.write_text(json.dumps({'schema': 1, 'engine_id': 'llama_cpp', 'model': 'fixture-model', 'min_available_gib': 0.001}))
        self.bridge = slm.PortableSLMBridge(Path(self.tmp.name), profile)
        memory = patch('brain_engine.host_probe._detect_memory_gb', return_value={'status': 'measured', 'available_gb': 2})
        memory.start()
        self.addCleanup(memory.stop)

    def test_listing_not_inference(self):
        with patch.object(slm, '_http_get_json', return_value={'data': [{'id': 'fixture-model'}], 'models': [{'name': 'fixture-model'}]}), patch.object(slm, '_http_post_json') as post:
            r = self.bridge.detect_active_engine()
        self.assertTrue(r['online'])  # legacy endpoint-discovery field only
        self.assertEqual('models_listed', r['discovery_status'])
        self.assertFalse(r['inference_verified'])
        self.assertEqual('explicit_profile', r['selection_basis'])
        self.assertTrue(all(p['status'] == 'models_listed' for p in r['probes']))
        post.assert_not_called()

    def test_gguf_file_alone_not_inference(self):
        (Path(self.tmp.name) / 'fixture.gguf').write_bytes(b'not-a-real-model')
        with patch.object(slm, '_http_get_json', side_effect=OSError):
            r = self.bridge.detect_active_engine()
        self.assertFalse(r['online'])
        self.assertFalse(r['inference_verified'])
        self.assertEqual(1, len(r['gguf_on_drive']))

    def test_success_is_request_scoped_not_semantic_proof(self):
        engine = {'online': True, 'kind': 'openai', 'base_url': 'http://fixture', 'active_model': 'fixture', 'inference_verified': False}
        with patch.object(self.bridge, 'detect_active_engine', return_value=engine), patch.object(slm, '_http_post_json', return_value={'choices': [{'message': {'content': 'fixture response'}}]}):
            r = self.bridge.answer_with_memories('fixture', {})
        observation = r['engine']['request_observation']
        self.assertEqual('nonempty_response_received', observation['status'])
        self.assertEqual('this_request_only', observation['scope'])
        self.assertFalse(observation['semantic_correctness_verified'])
        self.assertFalse(r['engine']['inference_verified'])

    def test_failed_request_fallback_exposed(self):
        engine = {'online': True, 'kind': 'openai', 'base_url': 'http://fixture', 'active_model': 'fixture'}
        with patch.object(self.bridge, 'detect_active_engine', return_value=engine), patch.object(slm, '_http_post_json', side_effect=TimeoutError):
            r = self.bridge.answer_with_memories('fixture', {})
        self.assertEqual('memory_fallback', r['engine']['request_observation']['status'])
        self.assertIn('TimeoutError', r['fallback_reason'])


if __name__ == '__main__':
    unittest.main()
