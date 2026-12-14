"""Regression coverage for standard-library-only portable memory paths."""
from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_core_memory_modules_import_and_work_without_site_packages_or_torch():
    probe = textwrap.dedent(
        """
        import sys
        import tempfile
        from pathlib import Path

        from brain_engine.quantized_knowledge_base import (
            CognitiveKnowledgeBase,
            CompactKnowledgeIndex,
            KnowledgeFragment,
        )
        from brain_engine.quantized_knowledge_base_adaptive import (
            AdaptiveCognitiveKnowledgeBase,
        )
        from brain_engine.quantized_knowledge_base_fast import (
            FastCognitiveKnowledgeBase,
        )
        from brain_engine.quantized_knowledge_base_optimized import (
            OptimizedCognitiveKnowledgeBase,
        )
        from brain_engine.self_learning.memory_system_optimized import (
            OptimizedMultiTimescaleMemory,
        )
        from brain_engine.subword_tokenizer import SubwordTokenizer

        assert "torch" not in sys.modules
        try:
            CompactKnowledgeIndex().add("id", "value", None)
        except RuntimeError as exc:
            assert "requires PyTorch" in str(exc)
        else:
            raise AssertionError("vector operation did not explain its optional dependency")

        tokenizer = SubwordTokenizer(vocab_size=128)
        tokenizer.train(["portable memory", "offline search"])
        fragment = KnowledgeFragment(
            id="offline-1",
            type="memory",
            content="portable memory works offline",
            tags={"portable", "po", "or", "rt", "ta", "ab", "bl", "le"},
        )

        legacy = CognitiveKnowledgeBase(tokenizer)
        assert legacy.vector_index is None
        legacy.add_fragment(fragment)
        assert legacy.search("portable")

        optimized = OptimizedCognitiveKnowledgeBase(tokenizer)
        assert optimized.vector_index is None
        optimized.add_fragment(fragment)
        assert optimized.search("portable")

        adaptive = AdaptiveCognitiveKnowledgeBase(tokenizer, threshold=1)
        adaptive.add_fragment(fragment)
        assert adaptive.implementation == "optimized"
        assert adaptive.search("portable")

        fast = FastCognitiveKnowledgeBase(
            tokenizer, small_threshold=1, large_threshold=1
        )
        fast.add_fragment(fragment)
        assert fast.stats.index_type == "trie"
        assert fast.search("portable")

        with tempfile.TemporaryDirectory(prefix="stdlib-memory-") as temp:
            memory = OptimizedMultiTimescaleMemory(
                Path(temp),
                stm_capacity=8,
                consolidate_interval=1,
                enable_cache=False,
            )
            memory.store("portable memory works offline", importance=0.9)
            assert memory.recall("portable memory")

        assert "torch" not in sys.modules
        print("stdlib-only keyword memory verified")
        """
    )
    env = os.environ.copy()
    for variable in ("PYTHONPATH", "PYTHONHOME", "PYTHONUSERBASE"):
        env.pop(variable, None)

    result = subprocess.run(
        [sys.executable, "-S", "-c", probe],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "stdlib-only keyword memory verified" in result.stdout
