#!/usr/bin/env python3
"""Normal SLM startup uses direct local inference and never probes a server."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from brain_engine.slm_bridge import PortableSLMBridge  # noqa: E402


class FakeLocalRuntime:
    def __init__(self):
        self.calls = []

    def status(self):
        return {
            "status": "model_candidate_ready",
            "reason": None,
            "execution_mode": "in_process",
            "separate_model_server_required": False,
            "network_required": False,
            "selected_model": "Qwen/Qwen3-0.6B",
            "model_loaded": False,
            "inference_verified": False,
            "available_gib": 12.0,
        }

    def inspect(self):
        return self.status()

    def generate_chat(self, messages, **options):
        self.calls.append((messages, options))
        return {
            "text": "현재 외장 드라이브의 기억을 바탕으로 답합니다.",
            "inference_verified": True,
        }


class SLMInProcessTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.models = self.root / "models"
        self.models.mkdir()
        self.runtime = FakeLocalRuntime()
        self.bridge = PortableSLMBridge(self.models, local_runtime=self.runtime)

    def test_normal_discovery_does_not_probe_any_loopback_server(self):
        with patch(
            "brain_engine.slm_bridge._http_get_json",
            side_effect=AssertionError("normal startup must not probe servers"),
        ):
            engine = self.bridge.detect_active_engine()

        self.assertTrue(engine["online"])
        self.assertEqual("in_process", engine["kind"])
        self.assertIsNone(engine["base_url"])
        self.assertEqual([], engine["probes"])
        self.assertFalse(engine["separate_model_server_required"])
        self.assertFalse(engine["network_required"])

    def test_chat_uses_in_process_runtime_without_http_or_subprocess(self):
        recall = {
            "recalled": [
                {
                    "title": "모델 보관 위치",
                    "category": "Ghidra",
                    "summary": "기반 모델은 models/brain_model에 둔다.",
                    "links": [],
                }
            ],
            "saved_tokens_pct": 10,
        }
        with (
            patch(
                "brain_engine.slm_bridge._http_get_json",
                side_effect=AssertionError("no model endpoint discovery"),
            ),
            patch(
                "brain_engine.slm_bridge._http_post_json",
                side_effect=AssertionError("no model endpoint request"),
            ),
            patch("subprocess.Popen", side_effect=AssertionError("no model subprocess")),
        ):
            result = self.bridge.answer_with_memories("Where is the base model?", recall)

        self.assertIn("외장 드라이브", result["answer"])
        self.assertEqual(1, len(self.runtime.calls))
        messages, options = self.runtime.calls[0]
        self.assertEqual("system", messages[0]["role"])
        self.assertIn("models/brain_model", messages[0]["content"])
        self.assertEqual(384, options["max_new_tokens"])
        self.assertEqual("in_process", result["engine"]["execution_mode"])
        self.assertTrue(result["engine"]["inference_verified"])
        self.assertFalse(
            result["engine"]["request_observation"]["semantic_correctness_verified"]
        )

    def test_explicit_legacy_profile_is_still_opt_in(self):
        profile = self.root / "state" / "runtime_profile.json"
        profile.parent.mkdir()
        profile.write_text(
            '{"schema":1,"engine_id":"ollama","model":"qwen3",'
            '"min_available_gib":1.0}',
            encoding="utf-8",
        )
        bridge = PortableSLMBridge(self.models, profile, local_runtime=self.runtime)
        with (
            patch(
                "brain_engine.slm_bridge._http_get_json",
                return_value={"models": [{"name": "qwen3"}]},
            ),
            patch(
                "brain_engine.host_probe._detect_memory_gb",
                return_value={"status": "measured", "available_gb": 12.0},
            ),
        ):
            engine = bridge.detect_active_engine()
        self.assertEqual("ollama", engine["engine_id"])
        self.assertTrue(engine["online"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
