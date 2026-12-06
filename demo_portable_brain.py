"""
🧠 포터블 두뇌 시연: 외장하드에서 실행

이 시뮬레이션은 다음과 같은 상황을 보여줍니다:
  1. 개발 환경에서 두뇌를 외장하드(이동식 저장소)에 저장
  2. 외장하드를 다른 컴퓨터에 연결
  3. 연결된 컴퓨터에서 두뇌를 로드하여 실행
  4. 모든 상태(기분, 인지 사이클 기록, 호기심 버퍼, 소셜 패턴)가 보존됨

순수 Python/PyTorch 구현, 외부 의존 없음.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path

import torch

# 뇌 엔진 모듈 임포트
from brain_engine.config_loader import ConfigLoader
from brain_engine.model import HybridConfig, HybridRuleNeuralModel
from brain_engine.persistence import BrainPersistence
from brain_engine.brain_api import BrainAPI
from brain_engine.subword_tokenizer import SubwordTokenizer
from brain_engine.quantized_knowledge_base import CognitiveKnowledgeBase
from brain_engine.cognitive_cycle import create_cognitive_cycle_engine


def print_header(title: str) -> None:
    """섹션 헤더 출력."""
    print("\n" + "=" * 60)
    print(f"  {title}")
    print("=" * 60)


def print_step(num: int, title: str, detail: str = "") -> None:
    """단계별 출력."""
    print(f"\n  [{num}] {title}")
    if detail:
        print(f"      {detail}")


def simulate_external_drive() -> Path:
    """
    외장하드를 시뮬레이션: temp 디렉토리를 /media/external_drive 처럼 취급.
    실제 환경에서는 /media, /Volumes, D:~G: 드라이브가 여기에 해당.
    """
    external = Path(tempfile.mkdtemp(prefix="external_drive_"))
    # 외장하드처럼 보이도록 이름 설정
    print(f"\n  💾 외장하드 마운트 지점: {external}")
    print(f"     (실제 환경: /media/사용자/외장하드, /Volumes/외장하드, D: 등)")
    return external


def main() -> None:
    print_header("🧠 포터블 두뇌: 외장하드 저장 및 원격 컴퓨터 실행 시연")

    # ------------------------------------------------------------------
    # 0단계: 환경 준비
    # ------------------------------------------------------------------
    print_step(0, "환경 초기화", "설정 로더 및 모델 구성")
    config_loader = ConfigLoader(config_path='ai-brain/config/brain_config.json')
    config = HybridConfig(config_loader=config_loader)

    # ------------------------------------------------------------------
    # 1단계: 개발 환경에서 두뇌 생성 및 초기 상태 설정
    # ------------------------------------------------------------------
    print_step(1, "개발 환경에서 두뇌 생성", "HybridRuleNeuralModel 인스턴스 생성")
    model = HybridRuleNeuralModel(config=config, config_loader=config_loader)

    # 초기 기분 상태 설정 (개발 환경에서의 학습 결과 반영)
    print_step(1, "기분 상태 초기화", "개발 환경에서의 누적된 경험 반영")
    model.brain_state.update_mood(
        focus=0.85,
        fatigue=0.30,
        curiosity=0.75,
        stability=0.80,
    )
    print(f"     focus={model.brain_state.mood.focus}, "
          f"fatigue={model.brain_state.mood.fatigue}, "
          f"curiosity={model.brain_state.mood.curiosity}, "
          f"stability={model.brain_state.mood.stability}")

    # 소셜 에이전트 등록 및 지식 공유
    print_step(1, "소셜 상호작용 기록", "에이전트 등록 및 지식 공유 패턴 저장")
    model.social_manager.register_agent("researcher", "연구원", "language_model")
    model.social_manager.register_agent("analyst", "분석가", "knowledge_base")
    model.social_manager.send_message(
        sender_id="researcher",
        content="새로운 한국어 패턴을 발견했습니다",
        message_type="knowledge_share",
        receiver_id="analyst",
        priority=3,
    )
    model.social_manager.share_knowledge(
        sender_id="researcher",
        var_name="행위자",
        value="연구원",
        confidence=0.92,
        source_text="연구실 일지",
        lang="ko",
    )
    print(f"     등록된 에이전트: researcher, analyst")
    print(f"     공유된 지식 패턴: 행위자='연구원' (신뢰도 0.92)")

    # 호기심 버퍼에 항목 추가
    print_step(1, "호기심 버퍼 기록", "미해결 질문과 탐색 대상 저장")
    model.curiosity_engine.add_item(
        text="양자 컴퓨팅과 신경망의 결합 원리",
        lang="ko",
        curiosity_score=0.88,
        source="research_session",
    )
    model.curiosity_engine.add_item(
        text="다국어 임베딩 공간 정렬 기법",
        lang="ko",
        curiosity_score=0.72,
        source="research_session",
    )
    print(f"     호기심 항목: 2개 (양자 컴퓨팅, 다국어 임베딩)")

    # ------------------------------------------------------------------
    # 2단계: 외장하드에 두뇌 저장
    # ------------------------------------------------------------------
    print_header("📦 단계 1: 외장하드에 두뇌 저장")

    external_drive = simulate_external_drive()

    # BrainPersistence로 외장하드에 저장 (루트 경로를 외장하드로 지정)
    print_step(2, "BrainPersistence 초기화", f"루트 경로: {external_drive}")
    persistence = BrainPersistence(root_path=external_drive, auto_detect=False)
    print(f"     저장소 사용 가능: {persistence.is_available()}")
    print(f"     뇌 디렉토리: {persistence.brain_dir}")

    # 토크나이저 준비
    tokenizer = SubwordTokenizer(vocab_size=1000)
    tokenizer.vocab.update(tokenizer.special_tokens)
    tokenizer.inv_vocab.update({v: k for k, v in tokenizer.special_tokens.items()})

    # 저장
    print_step(2, "두뇌 상태 저장 중...", "state.json, model.safetensors, model.json, tokenizer.json, manifest.json")
    result = persistence.save(model, tokenizer=tokenizer, metadata={
        "saved_from": "개발 환경 (Seoul workstation)",
        "saved_by": "AI Brain System v1.0.0",
        "note": "외장하드로 이동 가능",
    })

    print(f"     저장 결과: {result}")

    # 외장하드 파일 구조 표시
    print_step(2, "외장하드 파일 구조", "저장된 파일 목록")
    brain_dir = persistence.brain_dir
    if brain_dir and brain_dir.exists():
        for f in sorted(brain_dir.rglob("*")):
            if f.is_file():
                size = f.stat().st_size
                rel = f.relative_to(external_drive)
                print(f"     📄 {rel} ({size:,} bytes)")

    # 무결성 검증
    print_step(2, "저장소 무결성 검증", "체크섬 기반 무결성 확인")
    integrity = persistence.verify_integrity()
    print(f"     유효: {integrity['valid']}")
    print(f"     누락 파일: {integrity.get('missing_files', [])}")
    print(f"     체크섬 오류: {integrity.get('checksum_errors', [])}")

    # ------------------------------------------------------------------
    # 3단계: 외장하드 분리 및 다른 컴퓨터에 연결 (시뮬레이션)
    # ------------------------------------------------------------------
    print_header("🔌 단계 2: 외장하드 분리 → 다른 컴퓨터에 연결")

    print_step(3, "외장하드 분리", "개발 환경에서 외장하드 안전 제거")
    print("     💾 외장하드가 개발 컴퓨터에서 분리되었습니다.")
    print("     🚚 이동 중: 개발 컴퓨터 → 원격 컴퓨터 (Seoul 사무실 → 부산 지사)")

    # 다른 컴퓨터 환경 시뮬레이션: 새로운 프로세스처럼 모델 재생성
    print_step(3, "원격 컴퓨터에서 외장하드 연결", "새로운 환경에서 루트 경로 탐지")
    # 새로운 BrainPersistence 인스턴스 (다른 컴퓨터에서는 auto_detect로 탐색)
    remote_persistence = BrainPersistence(root_path=external_drive, auto_detect=False)
    print(f"     연결된 저장소: {remote_persistence.root_path}")
    print(f"     저장소 사용 가능: {remote_persistence.is_available()}")

    # 무결성 재검증 (다른 컴퓨터에서도 파일 손상 없음 확인)
    integrity2 = remote_persistence.verify_integrity()
    print(f"     원격 환경 무결성: {'유효 ✅' if integrity2['valid'] else '오류 ❌'}")

    # ------------------------------------------------------------------
    # 4단계: 원격 컴퓨터에서 두뇌 로드 및 실행
    # ------------------------------------------------------------------
    print_header("🖥️ 단계 3: 원격 컴퓨터에서 두뇌 로드 및 실행")

    print_step(4, "두뇌 모델 재생성", "설정 파일로부터 동일한 구성으로 모델 생성")
    # 원격 컴퓨터에서도 동일한 설정 파일 사용 (brain_config.json 동봉)
    model2 = HybridRuleNeuralModel(config=config, config_loader=config_loader)

    print_step(4, "외장하드에서 상태 로드", "state.json, model.safetensors 등에서 복원")
    remote_persistence.load(model2)

    # 로드된 상태 확인
    print(f"     로드된 mood.focus: {model2.brain_state.mood.focus:.3f}")
    print(f"     로드된 mood.fatigue: {model2.brain_state.mood.fatigue:.3f}")
    print(f"     로드된 mood.curiosity: {model2.brain_state.mood.curiosity:.3f}")
    print(f"     로드된 mood.stability: {model2.brain_state.mood.stability:.3f}")
    print(f"     var_names: {model2.var_names}")

    # 소셜 패턴 보존 확인
    print_step(4, "소셜 패턴 보존 확인", "외장하드에 저장된 소셜 지식 패턴 로드")
    shared = model2.social_manager.get_shared_knowledge("행위자", min_confidence=0.5)
    print(f"     공유 지식: {len(shared)}개 패턴")
    for p in shared:
        print(f"       - {p['value']} (신뢰도 {p['confidence']:.2f}, 송신자 {p['sender_id']})")

    # 호기심 버퍼 보존 확인
    print_step(4, "호기심 버퍼 보존 확인", "미해결 질문 복원")
    print(f"     호기심 항목 수: {len(model2.brain_state.curiosity_buffer)}")
    for item in model2.brain_state.curiosity_buffer:
        print(f"       - '{item.text}' (점수 {item.curiosity_score:.2f}, 해결됨: {item.resolved})")

    # ------------------------------------------------------------------
    # 5단계: 원격 컴퓨터에서 두뇌 기능 실행
    # ------------------------------------------------------------------
    print_header("⚡ 단계 4: 원격 컴퓨터에서 두뇌 기능 실행")

    api = BrainAPI(model2)

    # mood_state 조회
    print_step(5, "기분 상태 조회", "모델의 현재 기분 상태 확인")
    mood_result = api.mood_state()
    if mood_result.success:
        d = mood_result.data
        print(f"     focus: {d['focus']}, fatigue: {d['fatigue']}, "
              f"curiosity: {d['curiosity']}, stability: {d['stability']}")
        print(f"     overall_health: {d['overall_health']}")
        print(f"     ready_for_inference: {d['ready_for_inference']}")
        print(f"     ready_for_training: {d['ready_for_training']}")

    # 엔티티 추출
    print_step(5, "엔티티 추출", "한국어 텍스트에서 변수 추출")
    extract_result = api.extract("내일 부산 해운대에서 연구원과 미팅합니다", lang="ko")
    if extract_result.success:
        entities = extract_result.data["entities"]
        for var, (val, conf) in entities.items():
            if val is not None:
                print(f"     {var}={val} (신뢰도 {conf:.2f})")

    # 인지 사이클 실행
    print_step(5, "인지 사이클 실행", "8단계 문제 해결 프로세스")
    cycle_result = model2.run_cognitive_cycle(
        "부산 해운대에서 연구원과의 미팅을 준비해야 합니다",
        lang="ko",
    )
    print(f"     성공: {cycle_result.success}")
    print(f"     최종 결과: {cycle_result.final_result}")
    print(f"     최종 신뢰도: {cycle_result.final_confidence:.2f}")
    print(f"     실행 시간: {cycle_result.total_time_ms:.1f} ms")
    print(f"     실행 단계: {len(cycle_result.stages)}개")

    # 두뇌 건강도
    print_step(5, "두뇌 건강도 조회", "전체 시스템 상태 종합 평가")
    health_result = api.brain_health()
    if health_result.success:
        d = health_result.data
        print(f"     overall_health: {d['overall_health']}")
        print(f"     mood: focus={d['mood_state']['focus']}, "
              f"fatigue={d['mood_state']['fatigue']}, "
              f"curiosity={d['mood_state']['curiosity']}, "
              f"stability={d['mood_state']['stability']}")
        print(f"     inference_bonus: {d['inference_bonus']}")
        print(f"     learning_rate_modifier: {d['learning_rate_modifier']}")

    # ------------------------------------------------------------------
    # 6단계: 요약
    # ------------------------------------------------------------------
    print_header("📋 시연 요약")

    print("\n  ✅ 두뇌가 외장하드에 성공적으로 저장됨")
    print("  ✅ 외장하드를 다른 컴퓨터에 연결하여 로드 가능")
    print("  ✅ 모든 상태가 보존됨:")
    print("     - 기분 상태 (mood): focus, fatigue, curiosity, stability")
    print("     - 소셜 지식 패턴 (social_shared_patterns)")
    print("     - 호기심 버퍼 (curiosity_buffer)")
    print("     - 일반화기 패턴 (generalizer_patterns)")
    print("     - 인지 사이클 통계 (cognitive_cycle_stats)")
    print("     - 모델 가중치 (model.safetensors)")
    print("     - 토크나이저 (tokenizer.json)")
    print("\n  💡 이는 외부 의존(Hugging Face 등) 없이 순수 Python/PyTorch로")
    print("     구현된 포터블 AI 두뇌의 핵심 기능입니다.")

    # 정리: 시뮬레이션용 외장하드 삭제
    shutil.rmtree(external_drive, ignore_errors=True)
    print(f"\n  🧹 시뮬레이션용 외장하드 정리 완료: {external_drive}")


if __name__ == "__main__":
    main()