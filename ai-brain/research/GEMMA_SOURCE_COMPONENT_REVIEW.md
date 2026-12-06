# Gemma 공식 공개 코드: 부품별 검토와 첫 실행 계약 검사

## 선택과 권한 경계

대상은영상의호스팅Gemini가아니라공식공개저장소 `google/gemma_pytorch`다. 검토commit은 `014acb7ac4563a5f77c76d7ff98f31b568c16508`로고정했다.

https://github.com/google/gemma_pytorch/tree/014acb7ac4563a5f77c76d7ff98f31b568c16508

GitHub API와실제LICENSE본문에서Apache2.0을확인했다. 이는**이저장소코드**에대한확인이다. README가안내하는Gemma1/2/3가중치와토크나이저파일의허가를대신하지않는다. 가중치는다운로드하지않았다. Gemma4에관한이전별도라이선스페이지를이저장소의다른버전가중치에소급적용하지않는다.

이번에는upstream코드를프로젝트실행부로복사하지않고선택함수들을읽었다. 추후복사·수정·배포한다면라이선스/고지/변경표시등조건을지켜야한다. 현재비공개Gemini서비스를추출하거나역공학한것이아니다.

## 직접 읽은 코드와 우리의 적용 판단

model.py 고정링크: https://github.com/google/gemma_pytorch/blob/014acb7ac4563a5f77c76d7ff98f31b568c16508/gemma/model.py

|부품/범위|직접확인한처리|우리에게의미하는것|자동으로입증하지않는것|
|---|---|---|---|
|Sampler,28행이후|temperature없으면argmax,그외top-p/top-k와multinomial|학습/표현의변화와샘플링변동을평가에서분리|결정적출력이정답이라는보장|
|precompute_freqs_cis/apply_rotary_emb,91행이후|위치주파수와Q/K회전|위치에관한학습·표현후보,별도원논문검토필요|역할/사건/문맥의이해|
|Linear/Embedding,116행이후|quant일때int8가중치와스케일을보유하고forward에서곱해사용|저비트저장과실제저비트연산성능을분리해야함|이코드만으로INT8커널속도향상이나학습가능성|
|GemmaAttention,215행이후|QKV투영,RoPE,위치index기준KV갱신,GQA복제,mask와softmax|같은중간결과를저장·재사용하는실행설계의참고|캐시가잘못돼도결론이보존된다는보장|
|GemmaDecoderLayer,342행이후|정규화,attention,잔차,MLP,잔차|토큰위치에공유되는변환과문맥의존결합을분리해검토|명시트리의새구조전이를해결했다는증거|

검토범위는README/LICENSE와model.py의선택구간이다. Gemma3구현전체/학습코드/벤치마크/실제모델은실행하지않았다. 이추론코드의Linear가requires_grad=False라는점도확인했으므로그대로훈련엔진으로쓰지않는다. 코드공개가학습자료공개나언어이해원리의규명을뜻하지않는다.

## 바로 실행한 작은 검사

`tools/test_attention_execution_contract.py`를독립적인NumPy수식으로작성했다. upstream함수나가중치는가져오지않았다. 고정Q/K/V의단일head causal attention에서만다음을검사했다.

1. 전체처리와1토큰/여러chunk로나눈동일prefix처리결과가rtol/atol1e-12안에서같다.
2. 미래V를바꿔도과거출력이변하지않는다.
3. 과거V를바꾸면출력이바뀔수있다. 무조건같은결과를내는불변성을성공으로취급하지않는다.
4. 토큰누락/0길이/음수chunk계획을거부한다.

4검사통과. torch/Gemma모델을실행한것도,실제지연/외부작업/캐시직렬화재개를검증한것도아니다. 테스트의cached함수는prefix배열을슬라이스하는참조계산이며운영용KV저장장치가아니다. 여러층/위치회전/샘플링/저정밀/학습은제외했다.

이검사는자원독립성의매우작은**연산동등성조건**을구체화한다. 일반의미판단/외부모델교체불변성이나부동소수점누적오차의보편보장이아니다.

## 다음 구조 연구로 연결

우리평면MLP의길이보강실패는공유표현을검토할동기다. 하지만Gemma식attention전체를붙이면원인이한꺼번에바뀐다. 다음학습은동일자료에서공유변환/문맥결합이새구조전이에기여하는지좁혀비교해야한다. Gemma코드는관찰가능한설계참고로사용하며브랜드나높은벤치마크를선택근거로대신하지않는다. 정답범위를사람이구문트리로주는비용과실제언어구조추출을계속분리한다.

당장채택:출처/코드버전의추적,추론재사용시계산동등성검사,평가시샘플링조건고정. 아직미채택:Gemma가중치/토크나이저복사,전체모델대체,양자화도입,출력증류. 새학생학습/모델호출은0이다.

## 보존

`state/language_understanding/gemma_source_review01.json`에README/LICENSE/model.py의고정commit/git blob SHA/SHA256/바이트수/링크와권한경계를보존했다. 저장소전체나대규모가중치를추가하지않았다. 신규4단위검사를CI에등록하며원격CI미실행이다.
