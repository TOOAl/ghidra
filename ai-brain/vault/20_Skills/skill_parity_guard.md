---
title: "자가 진화 스킬 카트리지 — parity_guard"
category: "초소형뇌·양자화"
tags: [자가진화공방, 스킬카트리지, 유리방검증, parity_guard]
created: "2026-11-19 15:00 UTC"
---

# 자가 진화 스킬 카트리지 — parity_guard

#자가진화공방 #스킬카트리지 #유리방검증 #parity_guard

## 💡 핵심 요약
원인 역추적 돋보기와 복어 독 제거기를 거쳐 투명 유리방 쌍둥이 검증(6/6 100%)을 통과한 두뇌 영구 장착 스킬입니다.

## 📌 주요 포인트
- 장착 파이썬 모듈: `skills/skill_parity_guard.py`
- 4비트 신경 캡슐: `models/evo_skill_parity_guard_int4.sbrain`
```python
def parity_guard(bytes_in):
    """수리 완료: 복어 독 제거 + 정확한 짝수 패리티 보정"""
    if not bytes_in:
        return []
    guard = []
    for b in bytes_in:
        ones = bin(int(b) & 0xFF).count('1')
        guard.append(ones % 2)
    return guard
```

## 🔗 연결된 시냅스 (Wiki Links)
- [[역공학 해부 도감 — 🛰️ 수 패리티 수호기]]
- [[다수 작은 심판 합의형 CPU 강화학습 (Good Judges)]]
- [[역공학 해부 도감 — 🧩 니블 팩커 (4비트 쌍수납 저장소)]]
- [[자가 진화 스킬 카트리지 — pack_nibbles]]
- [[역공학 해부 도감 — 🛡️ 8비트 합 체크섬 파수꾼]]
- [[자가 진화 스킬 카트리지 — checksum_guard]]
- [[역공학 해부 도감 — 🗳️ 3연속 다수결 스무더]]
- [[자가 진화 스킬 카트리지 — majority_smooth]]
- [[역공학 해부 도감 — 🎚️ 데드존 양자화기]]
- [[자가 진화 스킬 카트리지 — deadzone_quant]]
- [[역공학 해부 도감 — 🔁 델타 흐름 압축기]]
- [[자가 진화 스킬 카트리지 — delta_encode]]
- [[역공학 해부 도감 — 🐡 복어 독(위험 명령) 혼입 압축기 (보안 제거 실습)]]
- [[자가 진화 스킬 카트리지 — compress_rle_safe]]
- [[역공학 해부 도감 — 🔐 XOR-회전 금고 해독기 (ELF64 x86-64)]]
- [[자가 진화 스킬 카트리지 — transform_payload]]
- [[Ghidra 헤드리스와 로컬 AI 역공학 결합]]
- [[자가 복제 공작 루프 — craft-anything 두뇌 판 (clean-room)]]
- [[주인님 × 성좌 피드백 담론 (자주 쓰는 핵심 성좌 모듈은 미리 캐시에)]]
- [[성좌 원탁 담론 — 암호·역공학 성좌 × 제1원리·진실검증 성좌 × 정보압축·무한확장 성좌 (외장하드 두뇌가 메모리 한계 없이 무한히 커)]]
- [[양자화 천재 멘토단 (앨런 튜링 × 리처드 파인만 × 클로드 섀넌 × 마거릿 해밀턴) 사고 공식]]
- [[외장하드 서식형 포터블 다마고치 두뇌 설계]]
- [[초소형 언어모델(SLM)과 4비트 양자화 원리]]
- [[천재 영입 심사록 — 이순신]]
- [[LLM 위키와 P-Reinforce 자율 정원사]]
