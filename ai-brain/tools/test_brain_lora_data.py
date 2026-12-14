#!/usr/bin/env python3
"""Fast schema/masking tests for the offline brain LoRA seed data."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from train_brain_lora import encode_example, load_jsonl, validate_split

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "training" / "brain_specialist" / "train.jsonl"
EVAL = ROOT / "training" / "brain_specialist" / "eval.jsonl"


class PrefixTokenizer:
    """Deterministic chat-template stub; user prompt is a strict full-sequence prefix."""

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking=False):
        assert tokenize is True
        flattened = []
        for message in messages:
            flattened.extend(message["role"].encode("utf-8"))
            flattened.append(250)
            flattened.extend(message["content"].encode("utf-8"))
            flattened.append(251)
        if add_generation_prompt:
            flattened.extend(b"assistant")
        return flattened


class BrainLoraDataTests(unittest.TestCase):
    def test_seed_train_eval_are_valid_and_disjoint(self):
        train = load_jsonl(TRAIN)
        evaluation = load_jsonl(EVAL)
        validate_split(train, evaluation)
        self.assertGreaterEqual(len(train), 16)
        self.assertGreaterEqual(len(evaluation), 4)

    def test_assistant_only_masking(self):
        row = {
            "id": "example",
            "messages": [
                {"role": "user", "content": "질문"},
                {"role": "assistant", "content": "근거에 따라 답변"},
            ],
        }
        encoded = encode_example(PrefixTokenizer(), row, max_length=1000)
        first_target = next(index for index, label in enumerate(encoded["labels"]) if label != -100)
        self.assertGreater(first_target, 0)
        self.assertTrue(all(label == -100 for label in encoded["labels"][:first_target]))
        self.assertEqual(encoded["input_ids"][first_target:], encoded["labels"][first_target:])

    def test_invalid_rows_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "invalid.jsonl"
            path.write_text(json.dumps({"id": "x", "messages": [{"role": "user", "content": "hi"}]}) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_jsonl(path)

    def test_template_mismatch_is_rejected(self):
        class BadTokenizer(PrefixTokenizer):
            def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking=False):
                result = super().apply_chat_template(messages, tokenize=tokenize, add_generation_prompt=add_generation_prompt, enable_thinking=enable_thinking)
                if not add_generation_prompt:
                    result[0] = 1
                return result

        row = {"id": "bad", "messages": [{"role": "user", "content": "질문"}, {"role": "assistant", "content": "답변"}]}
        with self.assertRaisesRegex(ValueError, "does not preserve"):
            encode_example(BadTokenizer(), row, max_length=1000)


if __name__ == "__main__":
    unittest.main()
