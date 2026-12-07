# .sbrain 포맷 사양 (SynapseBrain Binary Format)

전체 문서: [AGENTS.md](../AGENTS.md) | 관련 스크립트: `scripts/sbrain_tool.py`

---

## 1. 개요

`.sbrain` 파일은 CPU-only 환경에서 실행 가능한 양자화 AI 두뇌 모델의 이진 컨테이너입니다. 외부 모델 의존 없이 위키 지식과 자체 학습 가중치를 4비트/8비트로 양자화하여 외장하드에 저장하고, 추론 시 로드하여 사용할 수 있습니다.

**핵심 설계 원칙:**
- **순수 Python 표준 라이브러리만으로 파싱 가능** (torch 등 외부 의존성 없음)
- **리틀 엔디안 통일** (모든 정수 필드)
- **확장 가능** (버전 필드, 예약 필드로 향후 확장 대비)
- **메타데이터 JSON + 가중치 이진 데이터** 분리 구조

---

## 2. 파일 구조 (Format v1)

| 오프셋 | 크기 | 타입 | 필드 | 설명 |
|--------|------|------|------|------|
| 0 | 4 바이트 | `char[4]` | Magic | `"SBRN"` (0x53 0x42 0x52 0x4E) |
| 4 | 1 바이트 | `uint8` | Version | 포맷 버전 (현재: `1`) |
| 5–7 | 3 바이트 | `uint24_LE` | MetaLen | 메타데이터 JSON 바이트 길이 |
| 8–11 | 4 바이트 | `uint32_LE` | WeightLen | 양자화 가중치 데이터 바이트 길이 |
| 12–20 | 9 바이트 | `reserved` | Reserved | 반드시 0x00 (향후 확장용) |
| 21 | MetaLen | `bytes` | Metadata | UTF-8 인코딩 JSON 메타데이터 |
| 21+MetaLen | WeightLen | `bytes` | Weights | 양자화된 가중치 이진 데이터 |

**헤더 크기: 21 바이트 (고정)**

---

## 3. 메타데이터 JSON 스키마

메타데이터는 UTF-8 JSON으로 인코딩되며, 다음 필드를 포함해야 합니다.

### 공통 필드 (모든 타입)

| 필드 | 타입 | 필수 | 설명 | 예시 |
|------|------|------|------|------|
| `format` | 문자열 | Y | 포맷 식별자 | `"SynapseBrain-v1"` |
| `version` | 정수 | Y | 포맷 버전 | `1` |
| `bits` | 정수 | Y | 양자화 비트 수 | `4` 또는 `8` |
| `block_size` | 정수 | Y | 양자화 블록 크기 | `32` |
| `created_at` | 문자열 | Y | 생성 시각 (UTC) | `"2026-12-08 10:00 UTC"` |
| `total_params` | 정수 | Y | 전체 파라미터 수 | `1500779` |
| `quant_method` | 문자열 | Y | 양자화 방법 | `"block_symmetric_int4"` 또는 `"block_symmetric_int8"` |

### 능력 캡슐 (Ability Capsule) 추가 필드

| 필드 | 타입 | 필수 | 설명 | 예시 |
|------|------|------|------|------|
| `ability` | 문자열 | Y | 능력 이름 | `"coding"` |
| `level` | 정수 | Y | 능력 레벨 | `20` |
| `tier` | 정수 | Y | 능력 티어 | `2` |

### 기술 캡슐 (Skill Capsule) 추가 필드

| 필드 | 타입 | 필수 | 설명 | 예시 |
|------|------|------|------|------|
| `skill_id` | 문자열 | Y | 기술 식별자 | `"checksum_guard"` |
| `specimen_id` | 문자열 | Y | 표본 식별자 | `"dream_checksum_guard"` |
| `entry_fn` | 문자열 | Y | 진입 함수명 | `"checksum_guard"` |
| `sandbox_pass_rate` | 실수 | Y | 샌드박스 통과율 | `100.0` |

### 사용자 정의 두뇌 (Custom Brain) 추가 필드

| 필드 | 타입 | 필수 | 설명 | 예시 |
|------|------|------|------|------|
| `vocab_size` | 정수 | Y | 어휘 사전 크기 | `256` |
| `hidden_dim` | 정수 | Y | 은닉 차원 | `64` |
| `vocab` | 문자열 배열 | Y | 어휘 목록 | `["시냅스", "양자화", ...]` |

---

## 4. 가중치 데이터 인코딩

### INT4 니블 패킹 (Block-32 Symmetric)

32개 가중치를 1개 블록으로 묶어 양자화합니다:

1. 가중치를 `block_size`(32) 단위로 패딩
2. 각 블록에서 최대 절댓값 `max_abs` 계산
3. 스케일: `scale = max_abs / 7.0` (INT4 범위는 -7~+7)
4. 양자화: `q = clamp(round(w / scale), -7, +7)`
5. 두 개의 4비트 값을 1바이트에 니블 패킹: 상위 니블 = 첫 번째 값 (+8 오프셋), 하위 니블 = 두 번째 값 (+8 오프셋)
6. 블록당 저장 크기: 4 바이트 (스케일 float32) + 16 바이트 (니블 패킹) = 20 바이트

**압축 비율:** FP32(128 바이트/블록) → INT4(20 바이트/블록) = **6.4배 압축**

### INT8 블록 스케일링 (Block-32 Symmetric)

1. 가중치를 `block_size`(32) 단위로 패딩
2. 각 블록에서 최대 절댓값 `max_abs` 계산
3. 스케일: `scale = max_abs / 127.0` (INT8 범위는 -127~+127)
4. 양자화: `q = clamp(round(w / scale), -127, +127)`
5. 블록당 저장: 4 바이트 (스케일 float32) + 32 바이트 (int8 가중치) = 36 바이트

**압축 비율:** FP32(128 바이트/블록) → INT8(36 바이트/블록) = **3.56배 압축**

---

## 5. 기존 파일과의 호환성

기존 `.sbrain` 파일들(Format v4, 역분석 결과)과 Format v1의 구조 비교:

| 항목 | 기존 (v4, 관롱적) | Format v1 (표준) |
|------|------------------|------------------|
| Magic | `SBRN` | `SBRN` ✅ |
| Version | 바이트 4 (0x04) | 바이트 4 (0x01) |
| MetaLen | 바이트 5–7 (uint24_LE) | 바이트 5–7 (uint24_LE) ✅ |
| WeightLen | 바이트 9–12 (uint32_LE) | 바이트 8–11 (uint32_LE) ⚠️ 오프셋 변경 |
| JSON 시작 | 오프셋 21 | 오프셋 21 ✅ |
| 엔디안 | 혼합 (추정) | 리틀 엔디안 통일 ✅ |

Format v1은 기존 파일과의 구조적 호환성(Magic + JSON + 가중치 분리)을 유지하면서, 헤더 필드를 정리하고 엔디안을 통일했습니다. 기존 파일은 변환 스크립트로 Format v1으로 마이그레이션할 수 있습니다.

---

## 6. 예시: core_ability_coding_int4.sbrain 역분석

실제 파일 (193 바이트):

```
오프셋  0–3:  53 42 52 4E  → Magic "SBRN"
오프셋      4:  04          → Version 4 (기존 관롱적)
오프셋  5–7:  98 00 00     → MetaLen = 152 (uint24_LE)
오프셋  8–11: 00 14 00 00  → WeightLen = 20 (기존 관롱적, uint32_LE)
오프셋 12–20: 00…00        → Reserved (9 바이트)
오프셋     21:  7B 22…     → JSON 시작: {"format": "SynapseAbilityCapsule-INT4", ...}
오프셋 173:  B7 6D…        → 가중치 이진 데이터 (20 바이트)
```

메타데이터:
```json
{
  "format": "SynapseAbilityCapsule-INT4",
  "ability": "coding",
  "level": 20,
  "tier": 2,
  "bits": 4,
  "block_size": 32,
  "created_at": "2026-11-21 18:50 UTC"
}
```

---

## 7. 읽기/쓰기 예시 (Python, 표준 라이브러리만 사용)

```python
import json
import struct
from pathlib import Path

MAGIC = b"SBRN"
VERSION = 1
HEADER_SIZE = 21


def write_sbrain(path, metadata: dict, weight_bytes: bytes) -> None:
    """.sbrain 파일을 작성한다."""
    meta_bytes = json.dumps(metadata, ensure_ascii=False).encode("utf-8")
    weight_len = len(weight_bytes)

    with open(path, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<B", VERSION))
        f.write(struct.pack("<I", len(meta_bytes))[:3])  # uint24_LE
        f.write(struct.pack("<I", weight_len))
        f.write(b"\x00" * 9)  # reserved
        f.write(meta_bytes)
        f.write(weight_bytes)


def read_sbrain(path: Path) -> tuple[dict, bytes]:
    """.sbrain 파일을 읽어 (메타데이터, 가중치 바이트)를 반환한다."""
    with open(path, "rb") as f:
        data = f.read()

    if len(data) < HEADER_SIZE:
        raise ValueError(f"파일이 너무 짧습니다: {len(data)} 바이트")

    magic = data[:4]
    if magic != MAGIC:
        raise ValueError(f"잘못된 매직 바이트: {magic!r}")

    version = data[4]
    meta_len = int.from_bytes(data[5:8], "little")
    weight_len = int.from_bytes(data[8:12], "little")

    meta_start = HEADER_SIZE
    meta_end = meta_start + meta_len
    weight_start = meta_end

    if len(data) < weight_start + weight_len:
        raise ValueError("파일이 손상되었습니다 (데이터 길이 불일치)")

    metadata = json.loads(data[meta_start:meta_end].decode("utf-8"))
    weights = data[weight_start:weight_start + weight_len]

    return metadata, weights
```

---

## 8. 검증 규칙

`.sbrain` 파일이 유효하려면 다음을 모두満た해야 합니다:

1. **Magic 바이트**: 처음 4 바이트가 `SBRN`이어야 함
2. **버전**: 바이트 4가 지원하는 버전이어야 함 (현재: `1`)
3. **메타데이터 길이**: MetaLen 필드가 실제 JSON 바이트 길이와 일치해야 함
4. **가중치 길이**: WeightLen 필드가 실제 가중치 바이트 길이와 일치해야 함
5. **JSON 파싱**: 메타데이터 바이트가 유효한 UTF-8 JSON이어야 함
6. **예약 필드**: 오프셋 12–20이 모두 0x00이어야 함
7. **필수 메타 필드**: `format`, `version`, `bits`, `block_size`, `created_at`, `total_params`, `quant_method`가 존재해야 함

---

## 9. 마이그레이션 경로

기존 `.sbrain` 파일(Format v4)을 Format v1으로 변환하려면:

1. 기존 파일에서 Magic, MetaLen, JSON 메타데이터, 가중치 데이터를 추출
2. Version을 `1`로 설정
3. WeightLen을 바이트 8–11에 uint32_LE로 기록
4. 예약 필드를 0x00로 채움
5. Format v1 파일로 재저장

변환 스크립트: `scripts/sbrain_tool.py --migrate <입력파일> <출력파일>`

---

## 10. 향후 확장

| 버전 | 계획된 기능 |
|------|------------|
| v1 | 기본 구조 (Magic + Meta + Weights), INT4/INT8 지원 |
| v2 | 여러 가중치 섹션 지원 (임베딩, 어텐션, FFN 분리), 압축 옵션 |
| v3 | 서명/해시 필드 추가 (무결성 검증), 암호화 옵션 |

---

**문서 버전**: 1.0  
**최종 업데이트**: 2026-12-08  
**작성자**: AI 에이전트 (Arena.ai Agent Mode)