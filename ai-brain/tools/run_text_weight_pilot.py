#!/usr/bin/env python3
"""Real small text-weight updates using newly authored generic sentences.

Not CSAT training, not fine-tuning a pretrained LLM, not an integrated brain.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
from pathlib import Path
import sys
import json
import hashlib
import math
import argparse
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from brain_engine.tiny_text_model import TinyTextModel

TRAIN=[
 '두 조건이 모두 필요하다는 설명은 두 조건의 순서를 정하지 않는다.',
 '먼저 일어난 사건과 나중에 일어난 사건을 구별한다.',
 '현재 부족하다는 판단은 앞으로도 배울 수 없다는 뜻이 아니다.',
 '일부가 맞는 설명도 전체 질문에 대한 답은 아닐 수 있다.',
 '가능성이 있다는 설명을 반드시 일어난다는 결론으로 바꾸지 않는다.',
 '예외가 있는 주장을 언제나 적용되는 규칙으로 바꾸지 않는다.',
 '주장의 대상과 그 주장을 내린 조건을 함께 기록한다.',
 '근거가 없다는 판단과 반대 주장이 참이라는 판단은 다르다.',
 '같은 이름이 나와도 사건과 당사자의 역할을 따로 확인한다.',
 '약속한 일과 실제로 마친 일을 구별한다.',
 '동작이 멈춘 이유를 모르면 완료했다고 확정하지 않는다.',
 '부분의 결과를 전체의 결과로 확대하지 않는다.',
 '두 사건의 날짜를 각 사건에 맞게 연결한다.',
 '관찰한 사실과 그 사실에 대한 해석을 구별한다.',
 '새 근거가 생기면 이전 판단의 조건을 다시 검토한다.',
 '학습한 문제를 다시 맞힌 결과만으로 새로운 문제의 능력을 보장하지 않는다.',
 'A claim needs evidence and a stated scope.',
 'A possible event is not a certain event.',
 'A stopped process is not always a completed process.',
 'A condition does not by itself determine an order.',
 'A correct detail may not answer the main question.',
 'An exception limits the scope of a general claim.',
 'Learning an answer is not proof of understanding.',
 'Keep an observation separate from its interpretation.'
]
AUDIT=[
 '두 사건이 필요하다고 해서 어느 사건이 먼저인지 알 수 있는 것은 아니다.',
 '지금의 실패가 미래의 실패를 보장하지 않는다.',
 '새로운 관찰이 있으면 주장의 적용 조건을 다시 확인한다.',
 '멈춘 동작이 완료된 동작인지는 별도의 근거가 필요하다.',
 'A missing reason does not prove the opposite claim.',
 'Keep the date attached to the correct event.',
 'A general claim can have an important exception.',
 'A detail can be correct without answering a question.'
]


def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'state/text_weight_pilot/run01')
    args=parser.parse_args();out=args.output
    if out.exists(): raise SystemExit('Output exists; choose a new output directory to preserve prior checkpoints')
    out.mkdir(parents=True)
    protocol_path=ROOT/'evaluation/text_weight_pilot_protocol.json'
    protocol=json.loads(protocol_path.read_text())
    config=protocol['model'];schedule=protocol['training']
    if set(TRAIN)&set(AUDIT): raise ValueError('duplicate sentences across sets')
    model=TinyTextModel(['<UNK>','<BOS>']+sorted(set(''.join(s+'\n' for s in TRAIN))),
                        config['context'],config['embedding'],config['hidden'],config['seed'])
    train=model.examples(TRAIN);audit=model.examples(AUDIT)
    (out/'corpus.json').write_text(json.dumps({'author':'assistant_newly_authored_generic_sentences_not_official_solutions',
        'train':TRAIN,'audit':AUDIT,'limits':'Authored public development split; lexical overlap and conceptual overlap expected; not independent evaluation'},ensure_ascii=False,indent=2)+'\n')
    stages=[]
    def record(name):
        path=out/(name+'.npz');model.save(path)
        stages.append({'name':name,'updates':model.updates,'checkpoint':path.name,'sha256':digest(path),
                       'train':model.evaluate(*train),'audit':model.evaluate(*audit)})
    record('initial')
    model.train(*train,steps=schedule['first_steps'],batch=schedule['batch'],rate=schedule['learning_rate'])
    record('step200')
    resumed=TinyTextModel.load(out/'step200.npz')
    reload_equal=all(np.array_equal(model.params[k],resumed.params[k]) for k in model.params)
    model=resumed
    model.train(*train,steps=schedule['resume_steps'],batch=schedule['batch'],rate=schedule['learning_rate'])
    record('step400_resumed')
    initial=TinyTextModel.load(out/'initial.npz')
    result={'status':'executed_character_language_weight_training','protocol':protocol,
            'provenance':{'protocol_sha256':digest(protocol_path),'runner_sha256':digest(__file__),
                          'module_sha256':digest(ROOT/'brain_engine/tiny_text_model.py'),'corpus_sha256':digest(out/'corpus.json'),
                          'numpy_version':np.__version__},
            'parameter_count':sum(v.size for v in model.params.values()),'vocabulary_size':len(model.vocabulary),
            'uniform_cross_entropy':math.log(len(model.vocabulary)),
            'stages':stages,'exact_parameter_reload':reload_equal,
            'changed_parameter_count':sum(int((model.params[k]!=initial.params[k]).sum()) for k in model.params),
            'l2_parameter_delta':float(sum(np.square(model.params[k]-initial.params[k]).sum() for k in model.params)**0.5),
            'exam_originals_or_supplied_solutions_used':False,'deployed_runtime_changed':False,
            'limits':['Character prediction is not demonstrated semantic understanding',
                      'No exam solving, instruction following, fluent text or reasoning claim',
                      'Authored audit split is small, non-independent, with train overlap in concepts and substrings',
                      'Unknown characters map to UNK; audit loss is not a full raw-text likelihood',
                      'Same corpus resumed; no new feedback or continual-learning evidence']}
    (out/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__': main()
