#!/usr/bin/env python3
"""Unit contracts for the direct in-process local model runtime."""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from brain_engine import local_inference as inference_module  # noqa: E402
from brain_engine.local_inference import LocalTransformersRuntime  # noqa: E402


class FakeTensor:
    def __init__(self, shape=(1, 3)):
        self.shape = shape

    def __getitem__(self, item):
        return FakeTensor((4,))


class FakeTokenizer:
    eos_token_id = 2

    def __init__(self):
        self.messages = None

    def apply_chat_template(self, messages, **kwargs):
        self.messages = messages
        return "rendered local chat prompt"

    def __call__(self, prompt, **kwargs):
        self.prompt = prompt
        self.options = kwargs
        return {"input_ids": FakeTensor((1, 3))}

    def decode(self, tokens, **kwargs):
        return "검증용 로컬 응답"


class FakeModel:
    def __init__(self):
        self.generation = None

    def generate(self, **kwargs):
        self.generation = kwargs
        return FakeTensor((1, 7))


class LocalInferenceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.models = self.root / "models"
        self.model_root = self.models / "brain_model"
        self.model_root.mkdir(parents=True)
        self.hashes = {}
        for name, payload in {
            "model.safetensors": b"fixture-weights",
            "config.json": json.dumps(
                {"model_type": "qwen3", "architectures": ["Qwen3ForCausalLM"]}
            ).encode(),
            "tokenizer.json": b"fixture-tokenizer",
            "tokenizer_config.json": b"{}",
            "LICENSE.txt": b"Apache-2.0 fixture notice",
        }.items():
            path = self.model_root / name
            path.write_bytes(payload)
            self.hashes[name] = hashlib.sha256(payload).hexdigest()
        contract_patcher = patch.object(
            inference_module,
            "MODEL_FILES_SHA256",
            dict(self.hashes),
        )
        contract_patcher.start()
        self.addCleanup(contract_patcher.stop)
        revision_patcher = patch.object(
            inference_module, "MODEL_REVISION", "fixture-revision"
        )
        revision_patcher.start()
        self.addCleanup(revision_patcher.stop)
        self.write_manifest()

    def write_manifest(self, **overrides):
        manifest = {
            "format": "brain-transformers-model-v1",
            "model_id": "Qwen/Qwen3-0.6B",
            "model_type": "qwen3",
            "model_class": "Qwen3ForCausalLM",
            "source_revision": "fixture-revision",
            "weights_file": "model.safetensors",
            "weights_sha256": self.hashes["model.safetensors"],
            "adapter_included": False,
            "files": dict(self.hashes),
        }
        manifest.update(overrides)
        (self.model_root / "BRAIN_MODEL_MANIFEST.json").write_text(
            json.dumps(manifest), encoding="utf-8"
        )

    @staticmethod
    def memory(available=16.0):
        return {"status": "measured", "available_gb": available}

    def runtime(self, loader=None, available=16.0):
        return LocalTransformersRuntime(
            self.models,
            memory_reader=lambda: self.memory(available),
            model_loader=loader,
            thread_count=2,
        )

    def test_missing_model_falls_back_without_importing_transformers(self):
        (self.model_root / "BRAIN_MODEL_MANIFEST.json").unlink()
        runtime = self.runtime()
        status = runtime.inspect()
        self.assertEqual("memory_fallback", status["status"])
        self.assertEqual("local_model_not_staged", status["reason"])
        self.assertFalse(status["separate_model_server_required"])
        self.assertFalse(status["network_required"])

    def test_adapter_only_or_wrong_model_manifest_is_rejected(self):
        self.write_manifest(adapter_included=True)
        status = self.runtime().inspect()
        self.assertEqual("model_manifest_contract_invalid", status["reason"])

    def test_low_memory_fails_closed_before_model_loader(self):
        loader = unittest.mock.Mock()
        status = self.runtime(loader, available=0.1).inspect()
        self.assertEqual("memory_fallback", status["status"])
        self.assertEqual("memory_below_model_floor", status["reason"])
        loader.assert_not_called()

    def test_unknown_memory_reports_the_host_observation_reason(self):
        loader = unittest.mock.Mock()
        memory = {
            "status": "unknown",
            "reason": "vm_stat_fields_missing",
            "method": "sysctl_vm_stat",
            "availability_basis": None,
            "available_gb": None,
        }
        runtime = LocalTransformersRuntime(
            self.models, memory_reader=lambda: memory, model_loader=loader
        )

        status = runtime.inspect()

        self.assertEqual("memory_unknown", status["reason"])
        self.assertEqual(
            {
                "status": "unknown",
                "reason": "vm_stat_fields_missing",
                "method": "sysctl_vm_stat",
                "availability_basis": None,
            },
            status["memory_observation"],
        )
        loader.assert_not_called()

    def test_generation_is_direct_and_reports_only_observed_response(self):
        model = FakeModel()
        tokenizer = FakeTokenizer()
        runtime = self.runtime(lambda _path: (model, tokenizer))
        fake_torch = SimpleNamespace(inference_mode=nullcontext)
        with (
            patch.object(
                LocalTransformersRuntime,
                "_dependency_status",
                return_value={"available": True, "missing": []},
            ),
            patch.dict(sys.modules, {"torch": fake_torch}),
            patch("socket.create_connection", side_effect=AssertionError("no model socket")),
            patch("subprocess.Popen", side_effect=AssertionError("no model subprocess")),
        ):
            response = runtime.generate_chat(
                [
                    {"role": "system", "content": "vault context"},
                    {"role": "user", "content": "질문"},
                ],
                temperature=0,
            )

        self.assertEqual("검증용 로컬 응답", response["text"])
        self.assertEqual("in_process", response["execution_mode"])
        self.assertTrue(response["inference_verified"])
        self.assertFalse(response["semantic_correctness_verified"])
        self.assertFalse(model.generation["do_sample"])
        self.assertEqual(2, model.generation["pad_token_id"])
        self.assertEqual("system", tokenizer.messages[0]["role"])
        with patch.object(
            LocalTransformersRuntime,
            "_dependency_status",
            return_value={"available": True, "missing": []},
        ):
            self.assertEqual("inference_response_observed", runtime.status()["status"])
            self.assertFalse(runtime.status()["separate_model_server_required"])

    def test_hash_mismatch_prevents_loading(self):
        (self.model_root / "tokenizer.json").write_bytes(b"modified")
        loader = unittest.mock.Mock()
        runtime = self.runtime(loader)
        with patch.object(
            LocalTransformersRuntime,
            "_dependency_status",
            return_value={"available": True, "missing": []},
        ):
            with self.assertRaisesRegex(RuntimeError, "model_hash_mismatch:tokenizer.json"):
                runtime.generate_chat([{"role": "user", "content": "hello"}])
        loader.assert_not_called()

    def test_invalid_messages_are_rejected(self):
        runtime = self.runtime()
        with self.assertRaises(ValueError):
            runtime.generate_chat([])
        with self.assertRaises(ValueError):
            runtime.generate_chat([{"role": "tool", "content": "not allowed"}])


if __name__ == "__main__":
    unittest.main(verbosity=2)
