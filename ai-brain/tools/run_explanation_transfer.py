#!/usr/bin/env python3
"""Collect actual bridge responses, without reference labels or mocked backends.

No downloads, training, profile writes or memory insertion. Empty recalled memory
isolates the supplied task; results do not evaluate retrieval quality.
"""
import hashlib
import json
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from brain_engine.slm_bridge import PortableSLMBridge


def classify(result):
    observation=result.get('engine',{}).get('request_observation',{})
    if observation.get('status') == 'nonempty_response_received':
        return 'model_endpoint_response_not_semantically_verified'
    if observation.get('status') == 'memory_fallback':
        return 'fallback_not_model_inference'
    return 'other_or_guard_response_not_model_proven'


def main():
    source=ROOT/'evaluation/explanation_transfer_inputs.json'
    tasks=json.loads(source.read_text(encoding='utf-8'))['tasks']
    bridge=PortableSLMBridge(ROOT/'models')
    rows=[]
    for task in tasks:
        prompt=task['situation']+'\n\n'+task['instruction']
        started=time.monotonic()
        try:
            result=bridge.answer_with_memories(prompt,{'recalled':[]})
            row={'id':task['id'],'prompt':prompt,'raw_response':result,
                 'response_kind':classify(result)}
        except Exception as exc:
            row={'id':task['id'],'prompt':prompt,'response_kind':'call_failed',
                 'error_type':type(exc).__name__}
        row['elapsed_seconds']=round(time.monotonic()-started,3)
        rows.append(row)
        print(row['id'],row['response_kind'],flush=True)
    count=sum(row['response_kind']=='model_endpoint_response_not_semantically_verified' for row in rows)
    report={'status':'actual_public_bridge_run','model_response_count':count,'total':len(rows),
            'cases':rows,'recall_policy':'empty_memory_no_reference_labels',
            'references_provided_to_predictor':False,'mock_backend_used':False,
            'semantic_accuracy':None,'human_review':'pending_user',
            'learning_or_generalization_proven':False,
            'limits':['No model backend identity authentication','Public author-written tasks, not holdout',
                      'Fallback output is not model expression ability','No retrieval evaluation'],
            'provenance':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
                          [source,Path(__file__),ROOT/'brain_engine/slm_bridge.py',ROOT/'brain_engine/availability_guard.py']}}
    path=ROOT/'evaluation/EXPLANATION_TRANSFER_ACTUAL.json'
    path.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    lines=['# 실제 응답 수집 결과','',
           f'실제 응답 경로 호출 {len(rows)}건. 모델 엔드포인트 응답 {count}건. 의미 정확성은 미평가입니다.','']
    for row in rows:
        lines += ['## '+row['id'],'','입력:','',row['prompt'],'','반환 종류: '+row['response_kind'],'','반환 원문:','',
                  row.get('raw_response',{}).get('answer',row.get('raw_response',{}).get('reply',row.get('error_type','답변 필드 없음'))),'']
    (ROOT/'evaluation/EXPLANATION_TRANSFER_ACTUAL.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__':
    main()
