#!/usr/bin/env python3
"""
공개 대체 데이터셋 로더 (연구용, 외부 라이브러리 미사용)

KLUE 데이터의 CC BY-SA 4.0 ShareAlike 조건을 피하기 위해,
CC0 1.0 (퍼블릭 도메인) 또는 CC BY 4.0 (출처 표기만 필요) 라이선스의
공개 대체 데이터셋을 로드하는 모듈입니다.

⚠️ 라이선스 주의사항:
- Kaggle Korean NLI (kor_nli): Kaggle 페이지는 CC0 1.0이라고 표기하나,
  실제 HuggingFace 원본(kakaobrain/kor_nli)은 CC BY-SA 4.0입니다.
  라이선스 불일치로 인해 사용 전 별도 확인이 필요합니다.
- TREK: CC BY 4.0 라이선스, Google Drive를 통해 부분 공개 중입니다.

작성일: 2026-11-21 | 상태: 신규 구현
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class DatasetInfo:
    """데이터셋 메타 정보."""
    name: str
    license: str
    source_url: str
    record_count: int
    sha256: Optional[str] = None
    download_path: Optional[str] = None
    download_url: Optional[str] = None
    notes: str = ""


@dataclass
class NLIRecord:
    """NLI 데이터 레코드."""
    premise: str
    hypothesis: str
    label: str  # entailment, contradiction, neutral
    source: str  # 데이터셋 이름


@dataclass
class RERecord:
    """RE 데이터 레코드."""
    head_entity: str
    tail_entity: str
    relation: str
    sentence: str
    source: str


class AlternativeDatasetLoader:
    """
    공개 대체 데이터셋 로더.

    CC0 1.0 또는 CC BY 4.0 라이선스의 공개 데이터셋을 로드하여,
    KLUE 데이터의 법적 리스크를 완화합니다.
    """

    def __init__(self, data_dir: str = "research/alternative_datasets") -> None:
        """
        Args:
            data_dir: 데이터셋 저장 디렉토리
        """
        self.data_dir = data_dir
        os.makedirs(data_dir, exist_ok=True)
        self.dataset_info: dict[str, DatasetInfo] = {}
        self.nli_records: list[NLIRecord] = []
        self.re_records: list[RERecord] = []

        # 등록된 데이터셋 메타 정보
        self._register_datasets()

    def _register_datasets(self) -> None:
        """지원하는 데이터셋 메타 정보 등록."""
        self.dataset_info['kaggle_korean_nli'] = DatasetInfo(
            name='Kaggle Korean NLI (kor_nli)',
            license='CC0 1.0 (Kaggle 표기) / CC BY-SA 4.0 (HuggingFace 원본) - 불일치 주의',
            source_url='https://www.kaggle.com/datasets/thedevastator/korean-natural-language-inference-datasets',
            record_count=0,  # 다운로드 후 업데이트
            notes='Kaggle 페이지와 HuggingFace 원본의 라이선스가 불일치함. 사용 전 별도 확인 필요.'
        )

        self.dataset_info['kaggle_korean_nli_hf'] = DatasetInfo(
            name='Kaggle Korean NLI (HuggingFace 원본)',
            license='CC BY-SA 4.0',
            source_url='https://huggingface.co/datasets/kakaobrain/kor_nli',
            record_count=950000,  # multi_nli 393k + snli 550k + xnli 7.5k
            notes='실제 HuggingFace 라이선스는 CC BY-SA 4.0. ShareAlike 조건 적용.'
        )

        self.dataset_info['trek'] = DatasetInfo(
            name='TREK (Document-Level RE in Korean)',
            license='CC BY 4.0',
            source_url='https://github.com/sonsuhyune/TREKER',
            record_count=285696,
            download_url='https://drive.google.com/file/d/11VX3xwhjVknDw0iqitpt1g4XbHWkBgwn/view',
            notes='Google Drive를 통해 부분 공개. 문서 수준 관계 추출.'
        )

    def list_datasets(self) -> list[DatasetInfo]:
        """등록된 데이터셋 목록 반환."""
        return list(self.dataset_info.values())

    def get_dataset_info(self, name: str) -> Optional[DatasetInfo]:
        """이름으로 데이터셋 정보 조회."""
        return self.dataset_info.get(name)

    def load_nli_csv(
        self,
        file_path: str,
        dataset_name: str = 'alternative_nli',
    ) -> list[NLIRecord]:
        """
        CSV 파일에서 NLI 데이터를 로드합니다.

        Args:
            file_path: CSV 파일 경로
            dataset_name: 데이터셋 이름

        Returns:
            list[NLIRecord]: 로드된 NLI 레코드 목록
        """
        records = []
        if not os.path.exists(file_path):
            raise FileNotFoundError(f'파일을 찾을 수 없습니다: {file_path}')

        with open(file_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                premise = row.get('premise', '').strip()
                hypothesis = row.get('hypothesis', '').strip()
                label = row.get('label', '').strip()

                if not premise or not hypothesis or not label:
                    continue

                # 라벨 정규화 (entailment/contradiction/neutral)
                label_lower = label.lower()
                if label_lower in ('entailment', '0', '0entailment'):
                    label_norm = 'entailment'
                elif label_lower in ('contradiction', '2', '2contradiction'):
                    label_norm = 'contradiction'
                elif label_lower in ('neutral', '1', '1neutral'):
                    label_norm = 'neutral'
                else:
                    label_norm = label_lower

                records.append(NLIRecord(
                    premise=premise,
                    hypothesis=hypothesis,
                    label=label_norm,
                    source=dataset_name,
                ))

        self.nli_records.extend(records)
        return records

    def load_re_json(
        self,
        file_path: str,
        dataset_name: str = 'alternative_re',
    ) -> list[RERecord]:
        """
        JSON 파일에서 RE 데이터를 로드합니다.

        Args:
            file_path: JSON 파일 경로
            dataset_name: 데이터셋 이름

        Returns:
            list[RERecord]: 로드된 RE 레코드 목록
        """
        records = []
        if not os.path.exists(file_path):
            raise FileNotFoundError(f'파일을 찾을 수 없습니다: {file_path}')

        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        # TREK 또는 일반적인 RE JSON 형식 지원
        if isinstance(data, list):
            for item in data:
                records.append(RERecord(
                    head_entity=item.get('head_entity', item.get('head', '')),
                    tail_entity=item.get('tail_entity', item.get('tail', '')),
                    relation=item.get('relation', item.get('rel', '')),
                    sentence=item.get('sentence', item.get('text', '')),
                    source=dataset_name,
                ))
        elif isinstance(data, dict):
            for key, items in data.items():
                if isinstance(items, list):
                    for item in items:
                        records.append(RERecord(
                            head_entity=item.get('head_entity', item.get('head', '')),
                            tail_entity=item.get('tail_entity', item.get('tail', '')),
                            relation=item.get('relation', item.get('rel', '')),
                            sentence=item.get('sentence', item.get('text', '')),
                            source=dataset_name,
                        ))

        self.re_records.extend(records)
        return records

    def compute_sha256(self, file_path: str) -> str:
        """
        파일의 SHA-256 해시를 계산합니다.

        Args:
            file_path: 파일 경로

        Returns:
            str: SHA-256 해시 문자열
        """
        sha256 = hashlib.sha256()
        with open(file_path, 'rb') as f:
            for chunk in iter(lambda: f.read(8192), b''):
                sha256.update(chunk)
        return sha256.hexdigest()

    def load_trek_json(
        self,
        file_path: str,
        dataset_name: str = 'trek',
        rel2id_path: Optional[str] = None,
    ) -> list[RERecord]:
        """
        TREK 형식의 JSON 파일에서 관계 추출 데이터를 로드합니다.

        TREK 데이터 구조:
        - content_id: 문서 ID
        - vertexSet: 개체 목록 (pos, type, sent_id, name, id)
        - labels: 관계 라벨 (r, h, t, h_name, t_name, r_name, intra, human)
        - title: 문서 제목
        - sents: 문장 토큰 목록

        Args:
            file_path: TREK JSON 파일 경로
            dataset_name: 데이터셋 이름
            rel2id_path: rel2id.json 파일 경로 (선택)

        Returns:
            list[RERecord]: 로드된 RE 레코드 목록
        """
        records = []
        if not os.path.exists(file_path):
            raise FileNotFoundError(f'파일을 찾을 수 없습니다: {file_path}')

        # rel2id 매핑 로드 (선택)
        rel_id_to_name = {}
        if rel2id_path and os.path.exists(rel2id_path):
            with open(rel2id_path, 'r', encoding='utf-8') as f:
                rel2id = json.load(f)
                rel_id_to_name = {v: k for k, v in rel2id.items()}

        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        if isinstance(data, list):
            for doc in data:
                content_id = doc.get('content_id', '')
                title = doc.get('title', '')
                sents = doc.get('sents', [])
                vertex_set = doc.get('vertexSet', [])
                labels = doc.get('labels', [])

                # 문장 토큰을 문자열로 재구성
                sentences = []
                for sent_tokens in sents:
                    if isinstance(sent_tokens, list):
                        sentences.append(' '.join(str(token) for token in sent_tokens))
                    else:
                        sentences.append(str(sent_tokens))
                full_text = ' '.join(sentences)

                # vertexSet에서 개체명 매핑 (인덱스 -> 대표명)
                entity_names = {}
                for entity_mentions in vertex_set:
                    if entity_mentions:
                        entity_id = entity_mentions[0].get('id', 0)
                        entity_name = entity_mentions[0].get('name', '')
                        entity_names[entity_id] = entity_name

                # 라벨에서 관계 추출
                for label in labels:
                    head_idx = label.get('h', -1)
                    tail_idx = label.get('t', -1)
                    rel_id = label.get('r', 'Na')
                    rel_name = label.get('r_name', '')

                    # 관계 ID를 이름으로 변환
                    if rel_id in rel_id_to_name:
                        rel_name = rel_id_to_name[rel_id]

                    # 개체명 가져오기 (labels에 h_name, t_name이 있으면 우선 사용)
                    head_entity = label.get('h_name', entity_names.get(head_idx, f'entity_{head_idx}'))
                    tail_entity = label.get('t_name', entity_names.get(tail_idx, f'entity_{tail_idx}'))

                    if head_entity and tail_entity and rel_name:
                        records.append(RERecord(
                            head_entity=head_entity,
                            tail_entity=tail_entity,
                            relation=rel_name,
                            sentence=full_text[:500],  # 문서 전체 텍스트 (첫 500자)
                            source=f'{dataset_name} ({content_id})',
                        ))

        self.re_records.extend(records)
        return records

    def get_nli_statistics(self) -> dict:
        """NLI 데이터 통계 반환."""
        if not self.nli_records:
            return {'total': 0}

        label_counts = {}
        for record in self.nli_records:
            label_counts[record.label] = label_counts.get(record.label, 0) + 1

        return {
            'total': len(self.nli_records),
            'label_distribution': label_counts,
            'sources': list(set(r.source for r in self.nli_records)),
        }

    def get_re_statistics(self) -> dict:
        """RE 데이터 통계 반환."""
        if not self.re_records:
            return {'total': 0}

        relation_counts = {}
        for record in self.re_records:
            relation_counts[record.relation] = relation_counts.get(record.relation, 0) + 1

        return {
            'total': len(self.re_records),
            'relation_distribution': relation_counts,
            'sources': list(set(r.source for r in self.re_records)),
        }

    def generate_report(self) -> str:
        """대체 데이터셋 로더 보고서 생성."""
        lines = []
        lines.append('=== 공개 대체 데이터셋 로더 보고서 ===')
        lines.append('')

        lines.append('## 등록된 데이터셋')
        for info in self.dataset_info.values():
            lines.append(f'### {info.name}')
            lines.append(f'  라이선스: {info.license}')
            lines.append(f'  출처: {info.source_url}')
            lines.append(f'  데이터 수: {info.record_count}건')
            if info.notes:
                lines.append(f'  비고: {info.notes}')
            lines.append('')

        lines.append('## 로드된 데이터 통계')
        nli_stats = self.get_nli_statistics()
        re_stats = self.get_re_statistics()
        lines.append(f'NLI 레코드: {nli_stats.get("total", 0)}건')
        lines.append(f'RE 레코드: {re_stats.get("total", 0)}건')
        lines.append('')

        lines.append('## ⚠️ 라이선스 주의사항')
        lines.append('- Kaggle Korean NLI: Kaggle 페이지는 CC0 1.0 표기, 하지만 HuggingFace 원본은 CC BY-SA 4.0')
        lines.append('- TREK: CC BY 4.0, Google Drive를 통해 부분 공개 중')
        lines.append('- 사용 전 실제 라이선스를 반드시 확인하세요.')
        lines.append('- ShareAlike 조건이 있는 데이터셋은 파생 저작물도 동일한 라이선스로 공유해야 합니다.')

        return '\n'.join(lines)


def run_loader_demo():
    """대체 데이터셋 로더 데모."""
    loader = AlternativeDatasetLoader()

    print(loader.generate_report())

    print('\n## 등록된 데이터셋 목록')
    for info in loader.list_datasets():
        print(f'  - {info.name}: {info.license} ({info.record_count}건)')


if __name__ == "__main__":
    run_loader_demo()
