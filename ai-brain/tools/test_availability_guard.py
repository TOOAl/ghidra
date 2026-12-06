#!/usr/bin/env python3
"""Guard routing fixtures; pattern coverage is NOT a general semantic proof."""
from pathlib import Path
import sys
import tempfile
import unittest
import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brain_engine.availability_guard import inspect_availability, input_clarification, guard_response
from brain_engine.slm_bridge import PortableSLMBridge


class GuardTests(unittest.TestCase):
    def test_ambiguous_input_asks_not_assumes(self):
        r = input_clarification('정오~15시가 가능하다')
        self.assertEqual('needs_clarification', r['availability_guard']['status'])
        self.assertIn('하나 이상', r['answer'])

    def test_explicit_supported_template_passes(self):
        self.assertIsNone(input_clarification('12:00부터 15:00 직전까지 내내 시간이 됩니다.'))
        self.assertIsNone(input_clarification('12:00부터 15:00 직전 사이에 가능한 시간대가 하나 이상 있습니다.'))

    def test_added_exception_not_silently_removed(self):
        self.assertIsNotNone(input_clarification('12:00부터 15:00 직전까지 내내 시간이 됩니다. 다만 14시에는 불가합니다.'))

    def test_ordinary_code_request_not_blocked(self):
        self.assertIsNone(input_clarification('합계를 구하는 Python 코드를 작성해줘'))

    def test_no_detection_is_not_safe_certification(self):
        self.assertEqual('no_issue_detected_in_supported_patterns', inspect_availability('언젠가 될 수도 있어')['status'])

    def test_response_guard_does_not_mutate_original(self):
        original = {'answer': '정오~15시가 가능하다', 'engine': {'online': True}}
        r = guard_response(original)
        self.assertNotEqual(r['answer'], original['answer'])
        self.assertEqual('정오~15시가 가능하다', original['answer'])
        self.assertEqual(r, guard_response(r))

    def test_input_clarification_survives_http_output_guard(self):
        r = input_clarification('정오~15시가 가능하다')
        self.assertEqual(r, guard_response(r))

    def test_bridge_input_never_discovers_or_calls_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            bridge = PortableSLMBridge(Path(tmp))
            with patch.object(bridge, 'detect_active_engine') as discover, patch.object(bridge, '_answer_with_memories') as call:
                r = bridge.answer_with_memories('정오~15시가 가능하다', {})
            discover.assert_not_called(); call.assert_not_called()
            self.assertIn('availability_guard', r)

    def test_model_and_fallback_outputs_use_same_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            bridge = PortableSLMBridge(Path(tmp))
            for online in (False, True):
                with patch.object(bridge, '_answer_with_memories', return_value={'answer':'정오~15시가 가능하다','engine':{'online':online}}):
                    self.assertIn('availability_output_guard', bridge.answer_with_memories('설명해줘', {}))

    def test_heartbeat_clarifies_without_wish_or_execution(self):
        from brain_engine.evolution_heartbeat import EvolutionHeartbeat
        heartbeat = object.__new__(EvolutionHeartbeat)
        calls = []
        heartbeat._push_chat = lambda who, text: calls.append((who, text))
        heartbeat.status = lambda: {'chats': calls[:]}
        result = heartbeat.chat('정오~15시가 가능하다. 배워 줘')
        self.assertEqual('clarification', result['action'])
        self.assertEqual(2, len(calls))
        self.assertEqual(result, guard_response(result))

    def test_direct_chain_reasoner_input_and_output_guard(self):
        from brain_engine import chain_reasoner
        with patch.object(chain_reasoner, '_reason') as reason:
            self.assertFalse(chain_reasoner.reason('정오~15시가 가능하다', [])['known'])
            reason.assert_not_called()
        with patch.object(chain_reasoner, '_reason', return_value={'answer':'정오~15시가 가능하다','known':True}):
            self.assertFalse(chain_reasoner.reason('A와 B 관계', [])['known'])

    def test_http_output_boundary_replaces_unchecked_answer(self):
        from launch_brain import make_handler
        from types import SimpleNamespace
        state = SimpleNamespace(gardener=SimpleNamespace(list_notes=lambda: []))
        server = ThreadingHTTPServer(('127.0.0.1',0), make_handler(state))
        thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
        try:
            with patch('brain_engine.chain_reasoner.reason', return_value={'answer':'정오~15시가 가능하다'}):
                request = urllib.request.Request(f'http://127.0.0.1:{server.server_port}/api/reason', data=b'{"question":"test"}', headers={'Content-Type':'application/json'})
                with urllib.request.urlopen(request,timeout=5) as response:
                    result = json.load(response)
            self.assertIn('범위를 확인',result['answer'])
            self.assertEqual('needs_clarification',result['availability_output_guard']['fields']['answer']['status'])
        finally:
            server.shutdown();server.server_close();thread.join(timeout=5)

    def test_http_gate_before_state_side_effects(self):
        from launch_brain import make_handler
        # Any route use of state fails: early clarification must not access it.
        server = ThreadingHTTPServer(('127.0.0.1',0), make_handler(object()))
        thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
        try:
            for route, body in [('/api/chat',{'question':'정오~15시가 가능하다'}),
                                ('/api/reason',{'question':'정오~15시가 가능하다'}),
                                ('/api/evo/trace-chat',{'message':'정오~15시가 가능하다'}),
                                ('/api/quests',{'kind':'chain','question':'정오~15시가 가능하다'})]:
                request = urllib.request.Request(f'http://127.0.0.1:{server.server_port}{route}', data=json.dumps(body).encode(), headers={'Content-Type':'application/json'})
                with urllib.request.urlopen(request,timeout=5) as response:
                    result=json.load(response)
                self.assertEqual('input', result['availability_guard']['stage'])
        finally:
            server.shutdown(); server.server_close(); thread.join(timeout=5)


if __name__ == '__main__':
    unittest.main()
