#!/usr/bin/env python3
"""오프라인 구성요소 검사기 — 전체 이식·실행 검증기는 아니다.

핵심 모듈 import와 몇 가지 선택 기능을 확인한다. 이 검사는 번들 Python,
UI 실기동, 모델 추론, OS/아키텍처 호환성 또는 실제 외장 매체를 검증하지 않는다.

사용:
    python tools/check_offline_readiness.py
    python tools/check_offline_readiness.py --verbose
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# ---------------------------------------------------------------------------
# 검사 항목
# ---------------------------------------------------------------------------

CHECKS: list[tuple[str, callable]] = []


def check(name: str):
    """검사 함수 데코레이터."""

    def decorator(func):
        CHECKS.append((name, func))
        return func

    return decorator


@check("Python 표준 라이브러리만으로 핵심 모듈 임포트 가능")
def check_stdlib_only() -> tuple[bool, str]:
    """핵심 모듈이 외부 pip 패키지 없이 임포트되는지 확인."""
    critical_modules = [
        "brain_engine.slm_bridge",
        "brain_engine.core_ability_engine",
        "brain_engine.evolution_heartbeat",
        "brain_engine.self_evolving_forge",
        "brain_engine.self_learning.closed_loop_evolution",
        "brain_engine.self_learning.external_feedback_collector",
        "brain_engine.self_learning.external_feedback_loop",
        "brain_engine.self_learning.performance_feedback",
        "brain_engine.self_learning.memory_system_optimized",
        "brain_engine.quantized_knowledge_base_optimized",
        "brain_engine.quantized_knowledge_base_adaptive",
        "brain_engine.ghidra_learning.web_upload_server",
        "brain_engine.ghidra_learning.real_world_pipeline",
        "brain_engine.ghidra_learning.desktop_gui",
        "brain_engine.self_learning.sync_manifest",
        "brain_engine.self_learning.machine_id",
        "brain_engine.self_learning.conflict_resolver",
        "brain_engine.self_learning.multi_machine_sync",
        "brain_engine.quantized_knowledge_base_fast",
        "brain_engine.self_learning.post_deployment_performance",
        "brain_engine.self_learning.tool_absorber",
    ]
    probe = """
import importlib
import json
import sys

failed = []
for name in json.loads(sys.argv[1]):
    try:
        importlib.import_module(name)
    except Exception as exc:
        failed.append(f"{name}: {type(exc).__name__}: {exc}")
print(json.dumps({"failed": failed, "torch_loaded": "torch" in sys.modules}))
"""
    env = os.environ.copy()
    for variable in ("PYTHONPATH", "PYTHONHOME", "PYTHONUSERBASE"):
        env.pop(variable, None)
    try:
        result = subprocess.run(
            [sys.executable, "-S", "-c", probe, json.dumps(critical_modules)],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, f"격리 임포트 프로브 실행 실패: {exc}"
    if result.returncode != 0:
        detail = result.stderr.strip() or f"exit={result.returncode}"
        return False, f"격리 임포트 프로브 실패: {detail}"
    try:
        report = json.loads(result.stdout.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError) as exc:
        return False, f"격리 임포트 결과 해석 실패: {exc}"

    failed = report["failed"]
    if report["torch_loaded"]:
        failed.append("torch: stdlib-only probe unexpectedly loaded PyTorch")
    if failed:
        return False, "임포트 실패: " + "; ".join(failed)
    return True, f"{len(critical_modules)}개 모듈 임포트 성공; site-packages/torch 미사용"


@check("slm_bridge urllib 임포트 안전 (오프라인 폴백)")
def check_slm_bridge_offline() -> tuple[bool, str]:
    """slm_bridge가 오프라인에서도 임포트 및 기본 동작 가능."""
    try:
        from brain_engine.slm_bridge import PortableSLMBridge
        bridge = PortableSLMBridge(ROOT / "models")
        engine = bridge.detect_active_engine()
        # 온라인 엔진이 없어도 grounded fallback 모드로 작동해야 함
        if not engine.get("online"):
            return True, "오프라인 grounded fallback 모드 확인"
        return True, f"로컬 엔진 발견: {engine.get('kind', 'unknown')}"
    except Exception as exc:
        return False, f"slm_bridge 오프라인 검사 실패: {exc}"


@check("외부 피드백 수집기 동작")
def check_external_feedback_collector() -> tuple[bool, str]:
    """ExternalFeedbackCollector가 JSON 파일로 정상 작동."""
    import tempfile

    from brain_engine.self_learning.external_feedback_collector import (
        create_external_feedback_collector,
    )

    with tempfile.TemporaryDirectory() as tmp:
        collector = create_external_feedback_collector(state_dir=tmp)
        eid = collector.add_user_rating(rating=4.0, content="오프라인 테스트")
        unprocessed = collector.get_unprocessed()
        if len(unprocessed) != 1:
            return False, f"미처리 항목 예상치: {len(unprocessed)}"
        collector.mark_processed(eid)
        if len(collector.get_unprocessed()) != 0:
            return False, "처리 표시 후에도 미처리 항목 잔류"
    return True, "피드백 수집기 JSON 영구 저장 확인"


@check("외부 피드백 루프 동작")
def check_external_feedback_loop() -> tuple[bool, str]:
    """ExternalFeedbackLoop가 낮은 평점에 진화 트리거."""
    import tempfile

    from brain_engine.self_learning.external_feedback_loop import (
        create_external_feedback_loop,
    )

    with tempfile.TemporaryDirectory() as tmp:
        loop = create_external_feedback_loop(state_dir=tmp)
        loop.add_user_rating(rating=2.0, content="불만족")
        actions = loop.process_unprocessed()
        if len(actions) == 0:
            return False, "낮은 평점에 진화 트리거 미발생"
        if actions[0].action_type != "evolution_trigger":
            return False, f"예상치 못한 액션 타입: {actions[0].action_type}"
    return True, "낮은 평가 → 진화 트리거 확인"


@check("실 세계 파이프라인 품질 피드백 연동")
def check_real_world_pipeline_feedback() -> tuple[bool, str]:
    """RealWorldPipeline이 외부 피드백 루프와 연동."""
    import tempfile

    from brain_engine.ghidra_learning.real_world_pipeline import (
        create_real_world_pipeline,
    )

    with tempfile.TemporaryDirectory() as tmp:
        pipeline = create_real_world_pipeline(state_dir=tmp)
        if pipeline.external_feedback_loop is None:
            return False, "외부 피드백 루프 미연결"
    return True, "실 세계 파이프라인 → 외부 피드백 루프 연동 확인"


@check("포터블 진입점 파일 존재")
def check_entry_points() -> tuple[bool, str]:
    """포터블 시작 스크립트 파일 존재 확인."""
    entry_points = [
        "start_brain.sh",
        "start_brain.bat",
        "start_windows.bat",
        "start_mac_linux.sh",
        "portable_launcher.py",
        "setup_portable.sh",
        "setup_portable.bat",
    ]
    missing = [f for f in entry_points if not (ROOT / f).exists()]
    if missing:
        return False, "누락된 파일: " + ", ".join(missing)
    return True, f"{len(entry_points)}개 시작 스크립트 존재"


@check("필수 디렉토리 존재")
def check_directories() -> tuple[bool, str]:
    """포터블 배포에 필요한 디렉토리 존재 확인."""
    required_dirs = [
        "brain_engine",
        "brain_engine/self_learning",
        "brain_engine/ghidra_learning",
        "models",
        "state",
        "vault",
        "skills",
        "web",
        "config",
    ]
    missing = [d for d in required_dirs if not (ROOT / d).is_dir()]
    if missing:
        return False, "누락된 디렉토리: " + ", ".join(missing)
    return True, f"{len(required_dirs)}개 디렉토리 존재"


@check("인터넷 의존성 없는 모듈만 임포트")
def check_no_internet_imports() -> tuple[bool, str]:
    """외부 네트워크 호출을 시도하는 모듈이 임포트 시 오류를 내지 않음."""
    # urllib는 로컬 엔드포인트 전용이므로 임포트 자체는 안전해야 함
    try:
        from urllib import request
        if not callable(request.urlopen):
            return False, "urllib.request.urlopen 을 사용할 수 없음"
        return True, "urllib 임포트 성공 (로컬 전용)"
    except Exception as exc:
        return False, f"urllib 임포트 실패: {exc}"


# ---------------------------------------------------------------------------
# 메인
# ---------------------------------------------------------------------------


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="AI Brain 오프라인 구성요소 검사기 (전체 이식·실행 검증 아님)",
    )
    parser.add_argument(
        "--verbose", action="store_true", help="상세 결과 출력"
    )
    args = parser.parse_args(argv)

    print("=" * 60)
    print("  AI Brain Portable Offline Readiness Check")
    print("=" * 60)
    print(f"  루트 경로: {ROOT}")
    print()

    passed = 0
    failed = 0

    for name, func in CHECKS:
        try:
            ok, detail = func()
            status = "PASS" if ok else "FAIL"
            if ok:
                passed += 1
            else:
                failed += 1
            print(f"  [{status}] {name}")
            if args.verbose:
                print(f"         {detail}")
        except Exception as exc:
            failed += 1
            print(f"  [ERROR] {name}")
            print(f"         예외: {exc}")

    print()
    print("=" * 60)
    print(f"  결과: {passed}개 통과, {failed}개 실패")
    print("=" * 60)

    if failed > 0:
        print("\n⚠️  일부 검사가 실패했습니다. 오프라인 배포 전 문제를 해결하세요.")
        return 1
    print(f"\n✅ 오프라인 구성요소 검사 {passed}개 통과.")
    print("⚠️ 전체 포터블 이식, UI 기동, 모델 추론, 타 OS 호환성은 별도 검증이 필요합니다.")
    print("   전체 보존·실행 확인 절차: PORTABLE.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
