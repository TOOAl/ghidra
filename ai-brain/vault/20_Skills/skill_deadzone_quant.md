---
title: "자가 진화 스킬 카트리지 — deadzone_quant"
category: "초소형뇌·양자화"
tags: [자가진화공방, 스킬카트리지, 유리방검증, deadzone_quant]
created: "2026-11-19 15:37 UTC"
---

# 자가 진화 스킬 카트리지 — deadzone_quant

#자가진화공방 #스킬카트리지 #유리방검증 #deadzone_quant

## 💡 핵심 요약
원인 역추적 돋보기와 복어 독 제거기를 거쳐 투명 유리방 쌍둥이 검증(7/7 100%)을 통과한 두뇌 영구 장착 스킬입니다.

## 📌 주요 포인트
- 장착 파이썬 모듈: `skills/skill_deadzone_quant.py`
- 4비트 신경 캡슐: `models/evo_skill_deadzone_quant_int4.sbrain`
```python
def deadzone_quant(samples):
    """수리 완료: 데드존(±4) 침묵 + (+4)//8 눈금 보정 + 부호 보존"""
    if not samples:
        return []
    out = []
    for v in samples:
        s = -1 if int(v) < 0 else 1
        a = abs(int(v))
        if a < 4:
            out.append(0)
        else:
            out.append(s * ((a + 4) // 8))
    return out
```

## 🔗 연결된 시냅스 (Wiki Links)
- [[역공학 해부 도감 — 🎚️ 데드존 양자화기]]
- [[다수 작은 심판 합의형 CPU 강화학습 (Good Judges)]]
- [[역공학 해부 도감 — 🔁 델타 흐름 압축기]]
- [[자가 진화 스킬 카트리지 — delta_encode]]
- [[역공학 해부 도감 — 🛰️ 수 패리티 수호기]]
- [[자가 진화 스킬 카트리지 — parity_guard]]
- [[역공학 해부 도감 — 🧩 니블 팩커 (4비트 쌍수납 저장소)]]
- [[자가 진화 스킬 카트리지 — pack_nibbles]]
- [[역공학 해부 도감 — 🛡️ 8비트 합 체크섬 파수꾼]]
- [[자가 진화 스킬 카트리지 — checksum_guard]]
- [[역공학 해부 도감 — 🗳️ 3연속 다수결 스무더]]
- [[자가 진화 스킬 카트리지 — majority_smooth]]
- [[역공학 해부 도감 — 🐡 복어 독(위험 명령) 혼입 압축기 (보안 제거 실습)]]
- [[자가 진화 스킬 카트리지 — compress_rle_safe]]
- [[역공학 해부 도감 — 🔐 XOR-회전 금고 해독기 (ELF64 x86-64)]]
- [[자가 진화 스킬 카트리지 — transform_payload]]
- [[천재 영입 심사록 — 이순신]]
- [[주인님 × 성좌 피드백 담론 (자주 쓰는 핵심 성좌 모듈은 미리 캐시에)]]
- [[성좌 원탁 담론 — 암호·역공학 성좌 × 제1원리·진실검증 성좌 × 정보압축·무한확장 성좌 (외장하드 두뇌가 메모리 한계 없이 무한히 커)]]
- [[양자화 천재 멘토단 (앨런 튜링 × 리처드 파인만 × 클로드 섀넌 × 마거릿 해밀턴) 사고 공식]]
- [[Ghidra 헤드리스와 로컬 AI 역공학 결합]]
- [[LLM 위키와 P-Reinforce 자율 정원사]]
- [[외장하드 서식형 포터블 다마고치 두뇌 설계]]
- [[초소형 언어모델(SLM)과 4비트 양자화 원리]]
- [[자가 복제 공작 루프 — craft-anything 두뇌 판 (clean-room)]]
