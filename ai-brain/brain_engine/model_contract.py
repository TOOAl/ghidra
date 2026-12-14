"""Pinned, offline identity for the Qwen3 base model shipped with AI Brain.

The Transformers app never resolves a model from the network at runtime. The
checkpoint and its configuration/tokenizer are accepted only when their hashes
match this contract, at the upstream repository revision recorded below.
"""
from __future__ import annotations

MODEL_ID = "Qwen/Qwen3-0.6B"
MODEL_TYPE = "qwen3"
MODEL_CLASS = "Qwen3ForCausalLM"
MODEL_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"

# SHA-256 values from the cached upstream snapshot at MODEL_REVISION. Pinning
# config/tokenizer/licensing files as well as weights prevents a rewritten local
# manifest from blessing different model assets.
MODEL_FILES_SHA256 = {
    "model.safetensors": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b",
    "config.json": "660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd",
    "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    "tokenizer_config.json": "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101",
    "LICENSE.txt": "832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e",
    "generation_config.json": "2325da0f15bb848e018c5ae071b7943332e9f871d6b60e2ed22ca97d4cb993d2",
    "merges.txt": "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5",
    "vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
}
MODEL_SHA256 = MODEL_FILES_SHA256["model.safetensors"]
REQUIRED_MODEL_FILES = frozenset(
    {
        "model.safetensors",
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "LICENSE.txt",
    }
)
MANIFEST_NAME = "BRAIN_MODEL_MANIFEST.json"
MODEL_DIR_NAME = "brain_model"
MODEL_FORMAT = "brain-transformers-model-v1"
