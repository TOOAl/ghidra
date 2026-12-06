#!/usr/bin/env python3
"""Synthetic Korean question-conditioned extraction pilot; not exam training."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from brain_engine.question_focus_learner import QuestionFocusLearner, features
from brain_engine.gradient_updates import AdamUpdates

QUESTIONS = [
 {'purpose': '글쓴이는 독자에게 무엇을 해 달라고 하나요?', 'reason': '이 활동을 준비한 이유는 무엇인가요?', 'time': '요청한 일은 언제까지 해야 하나요?', 'place': '요청한 일은 어디에서 해야 하나요?'},
 {'purpose': '이 글에서 요청하는 행동은 무엇인가요?', 'reason': '글에 나온 활동을 마련한 배경은 무엇인가요?', 'time': '마감 기한은 언제인가요?', 'place': '제출할 장소는 어디인가요?'},
 {'purpose': '독자에게 부탁하는 일은 무엇인가요?', 'reason': '활동을 준비하게 된 배경은 무엇인가요?', 'time': '요청을 수행할 기한은 언제인가요?', 'place': '요청한 자료를 낼 장소는 어디인가요?'},
 {'purpose': '글쓴이가 요청하는 핵심 행동은 무엇인가요?', 'reason': '활동을 마련한 이유는 무엇인가요?', 'time': '언제까지 자료를 내야 하나요?', 'place': '자료는 어디로 가져가야 하나요?'}]


def build():
    names = ['가람','나래','다솜','라온','마루','바다','새롬','아람','여울','온새미','자람','초롱','푸름','하람','한결','해담',
             '노을','달빛','별빛','솔빛','이슬','초원','한울','해솔']
    topics = ['독서','코딩','사진','연극','합창','그림','체육','과학','역사','환경','음악','토론','요리','공예','영상','글쓰기',
              '천문','원예','자원봉사','로봇','산책','체스','지도','건축']
    documents = []
    for i, (name, topic) in enumerate(zip(names, topics)):
        template = i % 2 if i < 16 else 2 + i % 2
        deadline = ['이번 주 수요일 오후 네 시', '다음 주 월요일 낮 열두 시', '이번 달 마지막 목요일 오후 세 시', '다음 달 첫째 금요일 오전 열 시'][i % 4]
        place = ['도서관 안내실', '문화관 접수대', '본관 사무실', '체육관 준비실'][i % 4]
        if template == 0:
            role_text = {'reason': f'{name} 모임은 {topic}을 더 배우고 싶다는 의견이 많아 이번 활동을 준비했습니다.',
                         'purpose': f'참여할 분들은 {topic} 활동 제안서를 작성해서 제출해 주세요.',
                         'time': f'제출 마감은 {deadline}까지입니다.', 'place': f'제안서는 {place}에 내시면 됩니다.',
                         'distractor': f'지난 행사에서는 {name} 모임의 사진을 전시했습니다.'}
        elif template == 1:
            role_text = {'reason': f'참가자들이 {topic}을 함께 경험하고 싶다고 해서 {name} 모임이 활동을 마련했습니다.',
                         'purpose': f'여러분이 원하는 {topic} 활동의 계획서를 내 주시기를 부탁드립니다.',
                         'time': f'계획서를 내야 하는 기한은 {deadline}입니다.', 'place': f'계획서를 받을 곳은 {place}입니다.',
                         'distractor': f'{name} 모임의 지난 소식지는 파란색 표지였습니다.'}
        elif template == 2:
            role_text = {'reason': f'{topic}에 관심 있는 사람들의 요청을 받아 {name} 모임이 새 활동을 준비하게 되었습니다.',
                         'purpose': f'함께할 {topic} 활동을 제안하는 문서를 보내 주시면 좋겠습니다.',
                         'time': f'문서는 늦어도 {deadline}까지 내야 합니다.', 'place': f'문서를 가져갈 장소는 {place}입니다.',
                         'distractor': f'{name} 모임은 이전 행사에서 노란색 안내지를 사용했습니다.'}
        else:
            role_text = {'reason': f'{name} 모임은 함께 {topic}을 배울 기회를 원한다는 이야기를 듣고 활동을 마련했습니다.',
                         'purpose': f'새로운 {topic} 활동에 관한 계획을 적은 자료를 제출해 주십시오.',
                         'time': f'자료를 받는 마지막 시각은 {deadline}입니다.', 'place': f'접수는 {place}에서 진행합니다.',
                         'distractor': f'{name} 모임이 지난번에 만든 안내판의 테두리는 초록색이었습니다.'}
        roles = list(role_text)
        rng = np.random.default_rng(41000 + i)
        rng.shuffle(roles)
        sentences = [role_text[r] for r in roles]
        text = '\n'.join(sentences)
        offsets = []
        cursor = 0
        for sentence in sentences:
            offsets.append([cursor, cursor + len(sentence)])
            cursor += len(sentence) + 1
        docs = {'id': i, 'split': 'train' if i < 16 else 'development', 'template': template,
                'origin': 'assistant_authored_synthetic_not_user_failure', 'text': text,
                'sentences': sentences, 'sentence_spans': offsets,
                'questions': [{'kind': role, 'question': question, 'target_sentence': roles.index(role)} for role, question in QUESTIONS[template].items()]}
        documents.append(docs)
    return documents


def arrays(documents):
    rows = []
    for doc in documents:
        for q in doc['questions']:
            rows.append({'document': doc['id'], 'split': doc['split'], **q})
    sf = np.array([[features(s) for s in documents[r['document']]['sentences']] for r in rows])
    qf = np.array([features(r['question']) for r in rows])
    y = np.array([r['target_sentence'] for r in rows])
    return rows, sf, qf, y


def measure(model, sf, qf, y, rows, split):
    ids = [i for i, r in enumerate(rows) if r['split'] == split]
    prediction = model.forward(sf[ids], qf[ids])[1].argmax(axis=1)
    docs = sorted({rows[i]['document'] for i in ids})
    by_doc = [[j for j, i in enumerate(ids) if rows[i]['document'] == d] for d in docs]
    return {'count': len(ids), 'accuracy': float((prediction == y[ids]).mean()),
            'all_four_correct': float(np.mean([np.all(prediction[js] == y[np.array(ids)[js]]) for js in by_doc])),
            'distinct_selections_per_document': [len(set(prediction[js].tolist())) for js in by_doc],
            'per_kind': {kind: float(np.mean([prediction[j] == y[i] for j, i in enumerate(ids) if rows[i]['kind'] == kind])) for kind in QUESTIONS[0]},
            'predictions': prediction.tolist(), 'row_ids': ids,
            'constant_position_best': max(float(np.mean(y[ids] == p)) for p in range(5))}


def main():
    protocol_path = ROOT / 'evaluation/question_focus_learning_protocol.json'
    protocol = json.loads(protocol_path.read_text())
    output = ROOT / 'state/language_understanding/question_focus_learning01'
    output.mkdir(exist_ok=False)
    documents = build()
    rows, sf, qf, y = arrays(documents)
    train = np.array([i for i, r in enumerate(rows) if r['split'] == 'train'])
    (output / 'cases.json').write_text(json.dumps({'documents': documents, 'rows': rows}, ensure_ascii=False, indent=2) + '\n')
    runs = []
    for seed in protocol['training']['seeds']:
        stream = np.random.default_rng(seed + 36000).choice(train, size=(1000, 32))
        for arm in protocol['arms']:
            model = QuestionFocusLearner(seed)
            questions = qf if arm == 'question_present' else np.zeros_like(qf)
            opt = AdamUpdates(model.params, rate=.003)
            tag = f'{seed}_{arm}'
            model.save(output / (tag + '_initial.npz'))
            exposures = np.zeros(len(rows), dtype=int)
            logs = []
            for step, ids in enumerate(stream, 1):
                np.add.at(exposures, ids, 1)
                loss, grads = model.loss_grad(sf[ids], questions[ids], y[ids])
                opt.apply(model.params, grads)
                if step == 1 or step % 100 == 0:
                    logs.append({'step': step, 'loss': loss})
            assert exposures.sum() == 32000 and not exposures[len(train):].any()
            model.save(output / (tag + '_final.npz'))
            opt.save(output / (tag + '_adam.npz'))
            metrics = {split: measure(model, sf, questions, y, rows, split) for split in ('train','development')}
            # Same trained question-present model with question removed at inference: out-of-distribution ablation, not calibrated.
            if arm == 'question_present':
                metrics['development_question_removed'] = measure(model, sf, np.zeros_like(qf), y, rows, 'development')
            run = {'seed': seed, 'arm': arm, 'allocated_parameters': sum(v.size for v in model.params.values()),
                   'sample_sha256': hashlib.sha256(stream.astype('<i8').tobytes()).hexdigest(),
                   'exposures': exposures.tolist(), 'losses': logs, 'metrics': metrics}
            runs.append(run)
            print(seed, arm, {k: (v['accuracy'], v['all_four_correct']) for k,v in metrics.items()}, flush=True)
    paths = [Path(__file__), protocol_path, ROOT / 'brain_engine/question_focus_learner.py', ROOT / 'brain_engine/gradient_updates.py']
    result = {'protocol': protocol, 'runs': runs,
              'source_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
              'artifact_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(output.iterdir())}}
    (output / 'results.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')


if __name__ == '__main__':
    main()
