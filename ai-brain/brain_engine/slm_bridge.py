"""Portable local-model bridge.

The default model path is in-process Transformers/PyTorch CPU inference from a
hash-manifested model under ``models/brain_model``. It needs no inference server,
loopback model endpoint, model subprocess, download, or host installation. Legacy
Ollama/LM Studio/llama.cpp endpoints remain an explicit-profile-only compatibility
path; they are never discovered or required during normal startup. If no eligible
local model is present, the grounded graph-memory fallback remains available.
"""

from __future__ import annotations

import ast
import json
import math
import re
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any, Dict, List, Optional

_CODE_FENCE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S)


def _extract_func_src(reply: str) -> Optional[str]:
    """LLM 응답에서 `def fn(x): ...` 파이썬 소스를 추출(코드펜스 우선)."""
    cand = None
    m = _CODE_FENCE.search(reply or "")
    if m:
        cand = m.group(1)
    else:
        i = (reply or "").find("def fn(")
        if i != -1:
            cand = reply[i:]
    if not cand:
        return None
    # 첫 'def fn(' 부터 잘라 들여쓰기 일관성 확보
    i = cand.find("def fn(")
    if i == -1:
        return None
    return cand[i:].strip()


def safe_synth_source(src: Optional[str]) -> bool:
    """LLM 이 준 소스가 안전한 단일 `def fn(x)` 인지 정적 검증.

    신뢰 경계: exec 는 빌트인 없는 네임스페이스에서 일어나고 최종 진실은
    차분 검증(원본 바이트 oracle 과 대조)이지만, 그 전에 import/던더/호출 등
    명백히 위험하거나 규칙 밖인 형태는 여기서 정직하게 거부해요.
    """
    if not src:
        return False
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return False
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        return False
    fn = tree.body[0]
    if fn.name != "fn" or [a.arg for a in fn.args.args] != ["x"]:
        return False
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal)):
            return False
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            return False
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            return False
    return True


ENDPOINTS = [
    {"id": "llama_cpp", "name": "Portable llama.cpp (llama-server)", "base": "http://127.0.0.1:8080", "kind": "openai"},
    {"id": "ollama", "name": "Ollama 로컬 엔진", "base": "http://127.0.0.1:11434", "kind": "ollama"},
    {"id": "lm_studio", "name": "LM Studio 로컬 서버", "base": "http://127.0.0.1:1234", "kind": "openai"},
]


def _http_get_json(url: str, timeout: float = 1.2) -> Any:
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="ignore"))


def _http_post_json(url: str, payload: Dict[str, Any], timeout: float = 45.0) -> Any:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="ignore"))


class PortableSLMBridge:
    def __init__(
        self,
        models_dir: Path,
        profile_path: Optional[Path] = None,
        on_runtime_blocked: Optional[Callable[[str], None]] = None,
        local_runtime: Any = None,
    ) -> None:
        self.profile_path = profile_path if profile_path is not None else models_dir.parent / "state" / "runtime_profile.json"
        self.models_dir = models_dir
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self._on_runtime_blocked = on_runtime_blocked
        self.runtime_stop_error = None
        if local_runtime is None:
            from .local_inference import LocalTransformersRuntime

            local_runtime = LocalTransformersRuntime(self.models_dir)
        self.local_runtime = local_runtime

    def _notify_runtime_blocked(self, reason: str) -> None:
        """Let a launcher release only its owned runtime after a blocked contract."""
        if self._on_runtime_blocked is None:
            return
        try:
            self._on_runtime_blocked(reason)
        except Exception as exc:
            self.runtime_stop_error = type(exc).__name__

    def scan_local_gguf_files(self) -> List[Dict[str, Any]]:
        files: List[Dict[str, Any]] = []
        for p in sorted(self.models_dir.glob("*.gguf")):
            size_mb = round(p.stat().st_size / (1024 * 1024), 1)
            files.append({"name": p.name, "size_mb": size_mb, "path": str(p.name)})
        return files

    def _selection_contract(self) -> Dict[str, Any]:
        """Explicit local policy, not a claim that resource estimates are correct."""
        try:
            profile = json.loads(self.profile_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {"status": "blocked", "reason": "profile_missing"}
        except Exception as exc:
            return {"status": "blocked", "reason": "profile_unreadable", "error_type": type(exc).__name__}
        fields = {"schema", "engine_id", "model", "min_available_gib"}
        if (not isinstance(profile, dict) or set(profile) != fields or
                type(profile.get("schema")) is not int or profile["schema"] != 1 or
                not isinstance(profile.get("engine_id"), str) or
                profile.get("engine_id") not in {ep["id"] for ep in ENDPOINTS} or
                not isinstance(profile.get("model"), str) or not profile["model"].strip() or
                type(profile.get("min_available_gib")) not in (int, float) or
                not math.isfinite(profile["min_available_gib"]) or profile["min_available_gib"] <= 0):
            return {"status": "blocked", "reason": "profile_invalid"}
        # Relative import keeps the observation adapter separate from selection policy.
        from .host_probe import _detect_memory_gb
        memory = _detect_memory_gb()
        available = memory.get("available_gb")
        contract = {"status": "eligible_for_request", "reason": None, "profile": profile,
                    "resource_observation": memory, "runtime_verified": False,
                    "limits": "Caller-declared RAM floor only; not model fit or container-limit proof"}
        if memory.get("status") != "measured" or type(available) not in (int, float) or not math.isfinite(available):
            return {**contract, "status": "blocked", "reason": "memory_unknown"}
        if available < profile["min_available_gib"]:
            return {**contract, "status": "blocked", "reason": "memory_below_profile_floor"}
        return contract

    def _detect_in_process_or_memory(self) -> Dict[str, Any]:
        """Normal startup: inspect the bundled in-process model and never probe servers."""
        ggufs = self.scan_local_gguf_files()
        status = self.local_runtime.status()
        ready = status.get("status") in {
            "model_candidate_ready",
            "model_loaded",
            "inference_response_observed",
        }
        common = {
            "engine_id": "transformers_in_process" if ready else "synapse_memory_fallback",
            "engine_name": (
                "내장 Qwen3 로컬 추론 (앱 프로세스 안에서 실행)"
                if ready
                else "내장 시냅스 기억 합성 모드 (모델 추론 아님)"
            ),
            "kind": "in_process" if ready else "fallback",
            "base_url": None,
            "execution_mode": "in_process" if ready else "memory_fallback",
            "separate_model_server_required": False,
            "network_required": False,
            "local_model_runtime": status,
            "gguf_on_drive": ggufs,
            "probes": [],
            "inference_verified": bool(status.get("inference_verified")),
            "backend_verified": bool(status.get("model_loaded")),
        }
        if ready:
            selected = status.get("selected_model") or "Qwen/Qwen3-0.6B"
            return {
                **common,
                "online": True,
                "active_model": selected,
                "available_models": [selected],
                "discovery_status": "local_model_manifest_and_memory_preflight",
                "selection_basis": "in_process_local_files",
                "selection": {
                    "status": "eligible_for_in_process_inference",
                    "reason": None,
                    "resource_observation": {
                        "status": "measured",
                        "available_gb": status.get("available_gib"),
                    },
                    "runtime_verified": bool(status.get("model_loaded")),
                    "execution_mode": "in_process",
                },
                "automatic_plan": {
                    "status": "local_in_process_model_selected",
                    "model": selected,
                },
            }
        reason = status.get("reason") or "local_model_unavailable"
        return {
            **common,
            "online": False,
            "active_model": "Synapse-Graph-v1 (기억 검색·정리; 모델 추론 아님)",
            "available_models": [],
            "discovery_status": "no_eligible_in_process_model",
            "selection_basis": "memory_fallback_not_model_inference",
            "selection": {"status": "blocked", "reason": reason},
            "automatic_plan": {
                "status": "memory_fallback",
                "reason": reason,
                "separate_model_server_required": False,
            },
            "managed_runtime_stop_error": self.runtime_stop_error,
        }

    def detect_active_engine(self) -> Dict[str, Any]:
        # A server is never required or probed during ordinary startup. The
        # legacy endpoint path is reachable only when the user explicitly wrote
        # a runtime_profile.json themselves.
        if not self.profile_path.exists() and not self.profile_path.is_symlink():
            return self._detect_in_process_or_memory()

        ggufs = self.scan_local_gguf_files()
        probes = []
        candidates = []
        active = None
        selection = self._selection_contract()
        if selection.get("status") == "blocked":
            self._notify_runtime_blocked(selection.get("reason") or "selection_blocked")
        for ep in ENDPOINTS:
            started = time.monotonic()
            probe = {"engine_id": ep["id"], "status": "unavailable"}
            try:
                suffix = "/api/tags" if ep["kind"] == "ollama" else "/v1/models"
                data = _http_get_json(f"{ep['base']}{suffix}")
                field = "models" if ep["kind"] == "ollama" else "data"
                key = "name" if ep["kind"] == "ollama" else "id"
                if not isinstance(data, dict) or not isinstance(data.get(field), list):
                    raise ValueError("Invalid model-list schema")
                if not all(isinstance(m, dict) for m in data[field]):
                    raise ValueError("Invalid model-list entries")
                models = [m[key] for m in data[field] if isinstance(m.get(key), str) and m[key].strip()]
                probe["status"] = "models_listed" if models else "no_models"
                probe["inference_verified"] = False
                candidates.extend({"engine_id": ep["id"], "model": model,
                                   "protocol": ep["kind"], "evidence": "model_list_only"}
                                  for model in models)
                selected = selection.get("profile", {})
                if (selection["status"] == "eligible_for_request" and
                        ep["id"] == selected["engine_id"] and selected["model"] in models):
                    active = {
                        "online": True, "engine_id": ep["id"], "engine_name": ep["name"],
                        "base_url": ep["base"], "kind": ep["kind"],
                        "active_model": selected["model"], "available_models": models,
                        "discovery_status": "models_listed",
                        "selection_basis": "explicit_profile",
                        "selection": selection,
                        "inference_verified": False,
                        "backend_verified": False,
                        "gguf_on_drive": ggufs,
                    }
            except Exception as exc:
                probe["error_type"] = type(exc).__name__
            probe["latency_ms"] = round((time.monotonic() - started) * 1000, 2)
            probes.append(probe)
        import platform

        from .environment_plan import build_environment_plan
        from .host_probe import _detect_accelerator, _detect_memory_gb
        observation = {"os": platform.system(), "arch": platform.machine(),
                       "memory": selection.get("resource_observation") or _detect_memory_gb(),
                       "accelerator": _detect_accelerator()}
        # No model request, binary launch, download or persisted success cache.
        automatic_plan = build_environment_plan(observation, candidates)
        if active is not None:
            active["automatic_plan"] = automatic_plan
            active["probes"] = probes
            return active
        if selection["status"] == "eligible_for_request":
            selection = {**selection, "status": "blocked", "reason": "selected_model_or_endpoint_unavailable"}
            self._notify_runtime_blocked(selection["reason"])
        return {
            "automatic_plan": automatic_plan,
            "selection": selection,
            "discovery_status": "no_model_endpoint_selected",
            "selection_basis": "memory_fallback_not_model_inference",
            "inference_verified": False,
            "backend_verified": False,
            "online": False,
            "engine_id": "synapse_memory_fallback",
            "engine_name": "내장 시냅스 기억 합성 모드 (무설치 기본 두뇌)",
            "base_url": None,
            "kind": "fallback",
            "active_model": "Synapse-Graph-v1 (기억 검색·정리; 모델 추론 아님)",
            "available_models": [],
            "gguf_on_drive": ggufs,
            "probes": probes,
            "managed_runtime_stop_error": self.runtime_stop_error,
        }

    def answer_with_memories(self, question: str, recall_bundle: Dict[str, Any]) -> Dict[str, Any]:
        from .availability_guard import guard_response, input_clarification
        clarification = input_clarification(question)
        if clarification is not None:
            return clarification
        return guard_response(self._answer_with_memories(question, recall_bundle))

    def _answer_with_memories(self, question: str, recall_bundle: Dict[str, Any]) -> Dict[str, Any]:
        engine = self.detect_active_engine()
        fallback_reason = engine.get("selection", {}).get("reason") or "SLM dormant"
        recalled: List[Dict[str, Any]] = recall_bundle.get("recalled", [])

        context_blocks = []
        for idx, n in enumerate(recalled, 1):
            context_blocks.append(
                f"[기억카드 {idx}: {n['title']} | 분류: {n['category']}]\n{n['summary']}\n링크: {', '.join(n['links'])}"
            )
        context_text = "\n\n".join(context_blocks) if context_blocks else "(관련 기억 카드 없음)"

        if engine.get("kind") == "in_process":
            sys_prompt = (
                "당신은 사용자의 외장 드라이브에 있는 AI Brain입니다. "
                "인출된 위키 기억을 우선 근거로 삼고, 기억에 없는 사실은 모른다고 밝히며 "
                "친절하고 명확한 한국어로 답하세요. 실험용 LoRA는 적용되지 않았습니다.\n\n"
                f"[인출된 기억 카드]\n{context_text}"
            )
            try:
                result = self.local_runtime.generate_chat(
                    [
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": question},
                    ],
                    max_new_tokens=384,
                    temperature=0.2,
                )
                reply = str(result.get("text", "")).strip()
                if reply:
                    runtime_status = self.local_runtime.status()
                    engine = {
                        **engine,
                        "local_model_runtime": runtime_status,
                        "inference_verified": bool(result.get("inference_verified")),
                        "backend_verified": True,
                        "request_observation": {
                            "status": "nonempty_response_received_in_process",
                            "execution_mode": "in_process",
                            "separate_model_server_required": False,
                            "network_required": False,
                            "semantic_correctness_verified": False,
                        },
                    }
                    return {"answer": reply, "engine": engine}
                fallback_reason = "in_process_model_returned_empty_response"
            except Exception as exc:  # noqa: BLE001 — model failures remain grounded
                fallback_reason = f"in_process_model_call_failed:{type(exc).__name__}"
        elif engine["online"]:
            sys_prompt = (
                "당신은 사용자의 외장하드에 서식하는 살아있는 다마고치형 개인 AI 두뇌입니다. "
                "아래 [인출된 마크다운 위키 기억카드]를 최우선 근거로 삼아 친절하고 명확하게 한국어로 답하세요.\n\n"
                f"{context_text}"
            )
            try:
                if engine["kind"] == "ollama":
                    resp = _http_post_json(
                        f"{engine['base_url']}/api/chat",
                        {
                            "model": engine["active_model"],
                            "stream": False,
                            "messages": [
                                {"role": "system", "content": sys_prompt},
                                {"role": "user", "content": question},
                            ],
                        },
                    )
                    reply = resp.get("message", {}).get("content", "").strip()
                else:
                    resp = _http_post_json(
                        f"{engine['base_url']}/v1/chat/completions",
                        {
                            "model": engine["active_model"],
                            "temperature": 0.3,
                            "messages": [
                                {"role": "system", "content": sys_prompt},
                                {"role": "user", "content": question},
                            ],
                        },
                    )
                    reply = resp["choices"][0]["message"]["content"].strip()
                if reply:
                    engine = {**engine, "request_observation": {
                        "status": "nonempty_response_received", "scope": "this_request_only",
                        "semantic_correctness_verified": False, "backend_verified": False}}
                    return {"answer": reply, "engine": engine}
                fallback_reason = "LLM returned empty output"
            except Exception as exc:
                fallback_reason = f"LLM call failed: {type(exc).__name__}"

        engine = {**engine, "request_observation": {
            "status": "memory_fallback", "reason": fallback_reason,
            "inference_verified": False}}
        # Memory retrieval fallback is not successful model inference.
        if not recalled:
            answer = (
                "🛑 **[환각 방어막 작동 — 억지 추측 차단]**\n"
                "방금 물어보신 내용은 아직 제 마크다운 위키 기억망(`vault/`)에 적혀 있지 않아요!\n\n"
                "거대 AI처럼 그럴듯한 거짓말(환각)을 지어내는 대신 솔직하게 **'아직 모르는 내용'** 이라고 말씀드립니다. "
                "상단 **「🌱 지식 먹이기」** 탭에 관련 내용을 한 줄만 넣어주시면 즉시 시냅스로 기억해 정확히 답할게요!"
            )
        else:
            lines = [
                f"🧠 **위키 기억망에서 검증된 근거 카드 {len(recalled)}개**를 찾아 정리했어요 "
                f"*(전체 문서 대비 {recall_bundle.get('saved_tokens_pct', 0)}% 읽기 절약)*:\n"
            ]
            for n in recalled:
                lines.append(f"• **[[{n['title']}]]** *({n['category']})*: {n['summary']}")
            connected = []
            for n in recalled:
                for lk in n["links"]:
                    if lk not in connected and all(r["title"] != lk for r in recalled):
                        connected.append(lk)
            if connected:
                lines.append("\n🔗 **연결된 시냅스 고리**: " + ", ".join(f"`[[{c}]]`" for c in connected[:4]))
            answer = "\n".join(lines)

        return {"answer": answer, "engine": engine, "fallback_reason": fallback_reason}

    # ── Stage N3: 코드 합성 oracle hook (부채⑤ — dormant SLM 에 실제 역할 부여) ──
    def synthesize_python(self, c_text: str, sig_hint: str = "") -> Dict[str, Any]:
        """디컴파일 C → clean-room 파이썬 `def fn(x): ...` 합성 시도.

        online  : 로컬 LLM 에게 동등 함수를 요청 → 코드펜스 추출 → 정적 안전 검증.
                  (최종 진실은 craft 의 차분 검증: 원본 바이트 oracle 과 100% 일치만 기록)
        offline : **grounded 폴백** — 코드를 발명하지 않고 정직하게 source=None 을
                  돌려줘 craft 가 규칙 기반 합성기(c_synthesize)를 쓰게 해요.
                  SLM 이 dormant 여도 환각으로 vault 를 오염시키지 않는 것이 핵심.
        """
        engine = self.detect_active_engine()
        if not engine.get("online"):
            return {"source": None, "via": "grounded-fallback", "engine": engine,
                    "reason": "SLM dormant — 환각 방지: 코드 발명 거부, 규칙 기반 합성 사용"}
        sys_prompt = (
            "You are a precise reverse-engineering assistant. Rewrite the given Ghidra "
            "decompiled C function as ONE clean-room Python function named exactly "
            "`fn` taking a single integer argument `x`. Rules: integer arithmetic only; "
            "no imports, no calls to builtins, no I/O; replicate C integer width/signedness "
            "and operator semantics faithfully; the first C parameter maps to `x`. "
            "Return ONLY a single ```python fenced block."
        )
        user_prompt = (
            (f"Signature hint: {sig_hint}\n" if sig_hint else "")
            + "Decompiled C:\n" + (c_text or "").strip()
        )
        try:
            if engine.get("kind") == "in_process":
                result = self.local_runtime.generate_chat(
                    [
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    max_new_tokens=384,
                    temperature=0.0,
                )
                reply = result.get("text", "")
            elif engine["kind"] == "ollama":
                resp = _http_post_json(
                    f"{engine['base_url']}/api/chat",
                    {"model": engine["active_model"], "stream": False,
                     "messages": [{"role": "system", "content": sys_prompt},
                                  {"role": "user", "content": user_prompt}]})
                reply = resp.get("message", {}).get("content", "")
            else:
                resp = _http_post_json(
                    f"{engine['base_url']}/v1/chat/completions",
                    {"model": engine["active_model"], "temperature": 0.0,
                     "messages": [{"role": "system", "content": sys_prompt},
                                  {"role": "user", "content": user_prompt}]})
                reply = resp["choices"][0]["message"]["content"]
            src = _extract_func_src(reply)
            if safe_synth_source(src):
                return {"source": src, "via": "llm", "engine": engine}
            return {"source": None, "via": "llm-rejected", "engine": engine,
                    "reason": "LLM 출력이 안전/형식 검증 통과 못 함(정직 거부)"}
        except Exception as exc:  # noqa: BLE001 — LLM 실패는 grounded 폴백으로
            return {"source": None, "via": "llm-error", "engine": engine,
                    "reason": f"LLM 호출 실패: {type(exc).__name__}"}
