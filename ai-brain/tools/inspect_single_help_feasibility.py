#!/usr/bin/env python3
"""Measure existing random-initialized H1a forward cost; never trains or scores accuracy."""
import hashlib
import json
import platform
import sys
import time
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from brain_engine.h1a_span import H1aSpan
OUTPUT=ROOT/'state/language_understanding/single_help_feasibility01'


def inspect():
    model=H1aSpan(seed=7)
    before={k:v.copy() for k,v in model.params.items()}
    count=sum(p.size for p in model.params.values())
    byte_count=sum(p.nbytes for p in model.params.values())
    proposed_width=2*model.hidden
    proposed_status_params=proposed_width*3+3
    examples=['나래가 민수를 도왔다.','나래가 민수를 돕지 않았다.',
              '나래가 민수를 도우면 문이 열린다.']
    questions=['이 글에서 돕는 쪽으로 언급된 사람은 누구인가요?',
               '이 글에서 도움의 대상으로 언급된 사람은 누구인가요?']
    measurements=[]
    for text in examples:
        elapsed=[]
        for _ in range(3):
            start=time.perf_counter()
            for question in questions:
                logp,_=model.forward(text,question)
                if not np.isfinite(logp).all():raise AssertionError('nonfinite output')
            elapsed.append(time.perf_counter()-start)
        measurements.append({'text':text,'text_utf8_bytes':len(text.encode()),
            'two_question_forward_seconds':elapsed,'median_seconds':float(np.median(elapsed))})
    unchanged=all(np.array_equal(before[k],v) for k,v in model.params.items())
    if not unchanged:raise AssertionError('forward changed parameters')
    return {'status':'resource_measurement_not_model_quality_or_training_authorization',
        'python':platform.python_version(),'numpy':np.__version__,
        'existing_parameter_count':count,'existing_parameter_bytes_float64':byte_count,
        'proposed_status_head':{'implemented':False,'summary_width':proposed_width,'classes':3,
            'formula':'summary_width * 3 + 3','additional_parameters':proposed_status_params,
            'combined_parameter_count_if_shared':count+proposed_status_params,
            'weights_plus_two_adam_moments_bytes_float64_only':(count+proposed_status_params)*8*3},
        'measurements':measurements,'forward_calls':18,'parameters_unchanged':unchanged,
        'accuracy_computed':False,'new_training_runs':0,'optimizer_updates':0,
        'limitations':['Forward timings only; exclude backward, optimizer, new head, checkpoint and evaluation.',
            'No encoder cache shared between the two questions in this measurement.',
            'No training wall-clock extrapolation or peak RAM claim from these measurements.',
            'Random initialization with authored examples; not an independent quality evaluation.',
            'Proposed head consumes a pooled text representation that is not implemented yet.']}


def main():
    OUTPUT.mkdir(parents=True,exist_ok=True)
    result=inspect()
    result['source_sha256']={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in
        ['tools/inspect_single_help_feasibility.py','brain_engine/h1a_span.py']}
    (OUTPUT/'observations.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
