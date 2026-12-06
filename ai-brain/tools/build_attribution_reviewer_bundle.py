#!/usr/bin/env python3
"""Make a standalone label-free packet; do not include repository answer keys."""
import hashlib
import io
import json
import zipfile
from pathlib import Path
from validate_attribution_review import ROOT,PROMPTS,PROMPTS_SHA,make_template

README='''발화 출처 독립 검토용 질문 묶음 (작성자 기존 10건)\n\n이 묶음만 검토자에게 전달하세요. 저장소 링크나 원래 정답은 제공하지 마세요.\nprompts.json만 먼저 읽고 문장의 직접 주장/보고·전언/모호/판단 불가를 판정하세요.\nresponses_template.json의 label, evidence_span=[시작,끝), reason, prior_exposure를 작성하세요.\n구간은 Python Unicode 코드포인트 기준입니다. 인용된 내용과 현실 사건의 발생을 혼동하지 마세요.\n기존 사례를 본 적이 있으면 prior_exposure=yes; 모르겠으면 unsure로 표시하세요.\n개인 식별 정보는 넣지 마세요. 답안 키는 이 묶음에 없습니다.\n주의: 사례 자체는 작성자가 제작했고 이미 개발에 노출됨. 파일 분리만으로 맹검/독립성/새 홀드아웃이 성립하지 않습니다.\n별도의 새 사례는 권리와 출처를 확인한 뒤 다른 경로로 수집해야 합니다.\n'''


def bundle_bytes():
    if hashlib.sha256(PROMPTS.read_bytes()).hexdigest()!=PROMPTS_SHA:
        raise ValueError('frozen review prompts changed')
    prompts=PROMPTS.read_bytes()
    template=(json.dumps(make_template(),ensure_ascii=False,indent=2)+'\n').encode()
    contents={'README.txt':README.encode(), 'prompts.json':prompts,
              'responses_template.json':template}
    manifest={'schema':'attribution_reviewer_bundle_v1',
              'files_sha256':{name:hashlib.sha256(data).hexdigest() for name,data in contents.items()},
              'response_count':0,'independence_verified':False,'semantic_certified':False}
    contents['manifest.json']=(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n').encode()
    out=io.BytesIO()
    with zipfile.ZipFile(out,'w',compression=zipfile.ZIP_DEFLATED) as archive:
        for name,data in contents.items():
            info=zipfile.ZipInfo(name,date_time=(2026,11,8,0,0,0))
            info.compress_type=zipfile.ZIP_DEFLATED
            archive.writestr(info,data)
    return out.getvalue()


if __name__=='__main__':
    target=ROOT/'evaluation/attribution_reviewer_bundle_v1.zip'
    with target.open('xb') as f:f.write(bundle_bytes())
    print(hashlib.sha256(target.read_bytes()).hexdigest(),target)
