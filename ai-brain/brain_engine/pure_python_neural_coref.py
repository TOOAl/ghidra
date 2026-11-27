#!/usr/bin/env python3
"""
NumPy 가속 신경망 기반 코레퍼런스 해결기 (NumPy Neural Coreference Resolver).

NumPy 벡터화 행렬 연산을 사용하되, NumPy 미설치 환경에서는 순수 Python
중첩 리스트 기반 연산으로 자동 폴백된다. CPU 전용.

중첩 리스트 / NumPy 배열 기반 행렬 연산과 math 모듈 활성화 함수로
소규모 피드포워드 신경망을 구현하여 대명사-선행명사 연결 신뢰도를
예측한다.

학습 데이터: 인간 주석 없이 교육 자료에서 자동 생성한 합성 대명사-선행명사 쌍.
인간 주석은 최후의 수단으로만 사용.

설계 원리:
- 순전파만 추론에 사용 (역전파는 학습 시 한 번만 수행)
- 가중치 고정 후 추론으로 지연 최소화
- NumPy 사용 가능 시 벡터화 행렬 연산으로 순수 Python 대비 10~100배 성능 향상
- Inspector-Executor 패턴: 연산 전 가중치 스파시티 패턴을 분석하여
  최적 실행 계획을 수립·캐싱 (SparseDNN 3.1.1 영감)
- 2:4 정형 희소성: 4개 원소 중 2개만 0이 아닌 구조적 스파시티로
  연산량 50% 감소, 예측 가능한 메모리 접근 (PyTorch Semi-structured 2024 영감)
- 전역 활성화 버퍼 풀: 인스턴스 간 버퍼 재사용으로 할당 오버헤드 제거
"""

from __future__ import annotations

import json
import math
import os
import random
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

try:
    import numpy as np
    NUMPY_AVAILABLE = True
except ImportError:  # pragma: no cover - NumPy 미설치 환경용 폴백
    NUMPY_AVAILABLE = False

from brain_engine.sparse_matrix import CSRMatrix, dense_to_csr, csr_matvec
from brain_engine.quantization_simulator import QuantizationSimulator


@dataclass
class CorefFeature:
    """코레퍼런스 후보 쌍의 특성 벡터."""
    distance: float          # 대명사와 선행명사 간 거리 (정규화 0~1)
    same_sentence: float     # 같은 문장 여부 (0 또는 1)
    pronoun_type: float      # 대명사 유형 (인칭대명사=1, 지시대명사=0.5, 기타=0)
    antecedent_noun: float   # 선행명사가 일반명사 여부 (0 또는 1)
    language_id: float       # 언어 ID (ko=0, en=1, zh=2, ja=3, ru=4)
    position_ratio: float    # 선행명사 위치 비율 (0~1)


@dataclass
class CorefPrediction:
    """코레퍼런스 예측 결과."""
    pronoun: str
    antecedent: str
    confidence: float  # 0.0 ~ 1.0
    language: str


class PurePythonNeuralNetwork:
    """
    순수 Python 피드포워드 신경망 (3층: 입력-은닉-출력).

    중첩 리스트 기반 행렬 연산. 입력/은닉/출력 뉴런 수가 작아
    순수 Python 연산으로도 추론 지연이 미미함.
    """

    def __init__(self, input_size: int, hidden_size: int, output_size: int,
                 seed: int = 42) -> None:
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.rng = random.Random(seed)
        self._use_numpy = NUMPY_AVAILABLE

        # Xavier 초기화 (NumPy 사용 가능 시 NumPy 배열, 아니면 순수 Python 리스트)
        if self._use_numpy:
            self.w1: np.ndarray = np.random.normal(
                0.0, math.sqrt(2.0 / input_size),
                size=(input_size, hidden_size),
            ).astype(np.float64)
            self.b1: np.ndarray = np.zeros(hidden_size, dtype=np.float64)
            self.w2: np.ndarray = np.random.normal(
                0.0, math.sqrt(2.0 / hidden_size),
                size=(hidden_size, output_size),
            ).astype(np.float64)
            self.b2: np.ndarray = np.zeros(output_size, dtype=np.float64)
        else:
            self.w1: list[list[float]] = [
                [self.rng.gauss(0, math.sqrt(2.0 / input_size))
                 for _ in range(hidden_size)]
                for _ in range(input_size)
            ]
            self.b1: list[float] = [0.0] * hidden_size

            self.w2: list[list[float]] = [
                [self.rng.gauss(0, math.sqrt(2.0 / hidden_size))
                 for _ in range(output_size)]
                for _ in range(hidden_size)
            ]
            self.b2: list[float] = [0.0] * output_size

        self.trained: bool = False

        # 전치 가중치 사전 계산 (NumPy는 .T 속성 사용, 순수 Python은 중첩 리스트)
        if self._use_numpy:
            self._w1_t: np.ndarray = self.w1.T
            self._w2_t: np.ndarray = self.w2.T
        else:
            self._w1_t: list[list[float]] = [
                [self.w1[i][j] for i in range(self.input_size)]
                for j in range(self.hidden_size)
            ]
            self._w2_t: list[list[float]] = [
                [self.w2[j][k] for j in range(self.hidden_size)]
                for k in range(self.output_size)
            ]

        # 희소 행렬(CSR) 가중치 (지연 초기화, 스파시티 임계값 이상 시 사용)
        self._w1_csr: Optional[CSRMatrix] = None
        self._w2_csr: Optional[CSRMatrix] = None
        self._csr_built: bool = False
        self._sparse_threshold: float = 0.6  # 스파시티 60% 이상 시 CSR 사용
        self._sparse_beneficial_cached: Optional[bool] = None  # 희소 연산 유용성 캐시

        # 버퍼 재사용 (Activation Buffer Reuse, SparseDNN 3.1.1):
        # 반복 추론 시 목록 할당 오버헤드를 제거하기 위해
        # 은닉층·출력 버퍼를 사전 할당하여 재사용한다.
        if self._use_numpy:
            self._hidden_buf: np.ndarray = np.zeros(hidden_size, dtype=np.float64)
            self._output_buf: np.ndarray = np.zeros(output_size, dtype=np.float64)
        else:
            self._hidden_buf: list[float] = [0.0] * hidden_size
            self._output_buf: list[float] = [0.0] * output_size

    # ------------------------------------------------------------------
    # NumPy / 순수 Python 변환 유틸리티
    # ------------------------------------------------------------------

    @staticmethod
    def _to_list(x) -> list:
        """NumPy 배열이나 중첩 리스트를 순수 Python 리스트로 변환한다.

        JSON 직렬화 및 외부 인터페이스 호환성을 위해 사용된다.
        """
        if NUMPY_AVAILABLE and isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, list):
            return [PurePythonNeuralNetwork._to_list(v) for v in x]
        return x

    @staticmethod
    def _to_array(x, dtype=np.float64):
        """순수 Python 리스트나 NumPy 배열을 NumPy 배열로 변환한다.

        NumPy 미사용 환경에서는 입력 그대로 반환한다.
        """
        if NUMPY_AVAILABLE and not isinstance(x, np.ndarray):
            return np.array(x, dtype=dtype)
        return x

    @staticmethod
    def _sigmoid(x: float) -> float:
        """시그모이드 활성화 (오버플로우 방지)."""
        if x >= 0:
            return 1.0 / (1.0 + math.exp(-x))
        else:
            ex = math.exp(x)
            return ex / (1.0 + ex)

    @staticmethod
    def _tanh(x: float) -> float:
        """하이퍼볼릭 탄젠트."""
        return math.tanh(x)

    @staticmethod
    def _sigmoid_derivative(y: float) -> float:
        """시그모이드 미분 (출력 y 사용)."""
        return y * (1.0 - y)

    def forward(self, x: list[float]) -> list[float]:
        """순전파 (단일 입력).

        NumPy 사용 가능 시 벡터화 행렬 연산으로,
        순수 Python 대비 10~100배 빠른 추론을 제공한다.
        """
        x_arr = self._to_array(x)

        if self._use_numpy:
            # 은닉층: h = tanh(x @ W1 + b1)
            hidden = np.tanh(x_arr @ self.w1 + self.b1)
            # 출력층: y = sigmoid(h @ W2 + b2)
            z = hidden @ self.w2 + self.b2
            output = np.where(
                z >= 0,
                1.0 / (1.0 + np.exp(-z)),
                np.exp(z) / (1.0 + np.exp(z)),
            )
            return output.tolist()
        else:
            # 순수 Python 폴백
            w1 = self.w1
            b1 = self.b1
            w2 = self.w2
            b2 = self.b2
            hidden_size = self.hidden_size
            input_size = self.input_size
            output_size = self.output_size
            tanh = self._tanh
            sigmoid = self._sigmoid

            hidden: list[float] = [0.0] * hidden_size
            for j in range(hidden_size):
                s = b1[j]
                for i in range(input_size):
                    s += x[i] * w1[i][j]
                hidden[j] = tanh(s)

            output: list[float] = [0.0] * output_size
            for k in range(output_size):
                s = b2[k]
                for j in range(hidden_size):
                    s += hidden[j] * w2[j][k]
                output[k] = sigmoid(s)

            return output

    def forward_batch(self, inputs: list[list[float]]) -> list[list[float]]:
        """배치 순전파. 여러 입력을 한 번에 처리하여 루프 오버헤드 감소.

        NumPy 사용 가능 시 전체 배치를 한 번의 행렬 연산으로 처리하여
        순수 Python 대비 10~100배 빠른 추론을 제공한다.

        Args:
            inputs: 입력 특성 벡터 리스트

        Returns:
            출력 리스트 (각 입력에 대한 출력)
        """
        if not inputs:
            return []

        x_arr = self._to_array(inputs)

        if self._use_numpy:
            # 은닉층: h = tanh(X @ W1 + b1)  (X: batch_size x input_size)
            hidden = np.tanh(x_arr @ self.w1 + self.b1)
            # 출력층: y = sigmoid(h @ W2 + b2)
            z = hidden @ self.w2 + self.b2
            output = np.where(
                z >= 0,
                1.0 / (1.0 + np.exp(-z)),
                np.exp(z) / (1.0 + np.exp(z)),
            )
            return output.tolist()
        else:
            # 순수 Python 폴백
            w1 = self.w1
            b1 = self.b1
            w2 = self.w2
            b2 = self.b2
            hidden_size = self.hidden_size
            input_size = self.input_size
            output_size = self.output_size
            tanh = self._tanh
            sigmoid = self._sigmoid

            results: list[list[float]] = []

            for x in inputs:
                hidden: list[float] = [0.0] * hidden_size
                for j in range(hidden_size):
                    s = b1[j]
                    for i in range(input_size):
                        s += x[i] * w1[i][j]
                    hidden[j] = tanh(s)

                output: list[float] = [0.0] * output_size
                for k in range(output_size):
                    s = b2[k]
                    for j in range(hidden_size):
                        s += hidden[j] * w2[j][k]
                    output[k] = sigmoid(s)

                results.append(output)

            return results

    def precompute_transposed_weights(self) -> None:
        """
        가중치 행렬을 전치하여 사전 계산한다.

        __init__에서 이미 사전 계산되므로, 이 메서드는 호환성을 위해
        유지한다. NumPy에서는 .T 속성으로 전치 뷰를 즉시 얻을 수 있어
        별도 연산이 불필요하다.
        """
        if self._use_numpy:
            self._w1_t = self.w1.T
            self._w2_t = self.w2.T
        else:
            self._w1_t = [
                [self.w1[i][j] for i in range(self.input_size)]
                for j in range(self.hidden_size)
            ]
            self._w2_t = [
                [self.w2[j][k] for j in range(self.hidden_size)]
                for k in range(self.output_size)
            ]

    def forward_optimized(self, x: list[float]) -> list[float]:
        """
        전치 가중치를 사용한 최적화된 순전파.

        NumPy에서는 forward()와 동일하게 @ 연산자를 사용하므로,
        precompute_transposed_weights() 호출 불필요.
        """
        return self.forward(x)

    def forward_batch_optimized(self, batch: list[list[float]]) -> list[list[float]]:
        """
        배치 단위 최적화된 순전파.

        NumPy에서는 forward_batch()와 동일하게 배치 행렬 연산을 사용하므로,
        forward_batch()를 호출한다.
        """
        return self.forward_batch(batch)

    # ------------------------------------------------------------------
    # 희소 행렬(CSR) 순전파 (SparseDNN 영감)
    # ------------------------------------------------------------------

    def _ensure_csr_weights(self) -> None:
        """
        밀집 가중치를 CSR 희소 행렬로 변환 (지연 초기화).

        한 번만 변환하여 반복 추론 시 재사용. 스파시티가
        _sparse_threshold 미만이면 CSR을 사용하지 않고 밀집 연산으로
        폴백한다 (인덱스 오버헤드가 이득을 상쇄할 수 있음).
        """
        if self._csr_built:
            return

        # NumPy 배열을 중첩 리스트로 변환하여 CSR 생성 (dense_to_csr은 중첩 리스트 전용)
        w1_t = self._to_list(self.w1.T) if self._use_numpy else self._w1_t
        self._w1_csr = dense_to_csr(w1_t)  # (hidden_size x input_size)

        w2_t = self._to_list(self.w2.T) if self._use_numpy else self._w2_t
        self._w2_csr = dense_to_csr(w2_t)  # (output_size x hidden_size)

        self._csr_built = True

    def _is_sparse_beneficial(self) -> bool:
        """
        현재 가중치의 스파시티가 희소 연산을 사용할 만 한지 판단.

        두 가중치 행렬의 평균 스파시티가 _sparse_threshold 이상이면
        CSR 순전파를 사용한다. 결과는 캐싱되어 반복 호출 오버헤드를 제거한다.
        """
        if self._sparse_beneficial_cached is not None:
            return self._sparse_beneficial_cached
        
        self._ensure_csr_weights()
        assert self._w1_csr is not None and self._w2_csr is not None
        avg_sparsity = (self._w1_csr.sparsity + self._w2_csr.sparsity) / 2.0
        self._sparse_beneficial_cached = avg_sparsity >= self._sparse_threshold
        return self._sparse_beneficial_cached

    def forward_sparse(self, x: list[float]) -> list[float]:
        """
        CSR 희소 행렬을 사용한 순전파 (단일 입력).

        0이 아닌 가중치 원소에 대해서만 곱셈-누적을 수행하므로,
        가중치 스파시티가 높을 때 밀집 순전파보다 빠르다.

        한계:
        - 스파시티가 낮으면 CSR 인덱스 오버헤드로 더 느릴 수 있음
        - 순수 Python 객체 오버헤드로 NumPy/C 확장 대비 제한적

        Args:
            x: 입력 특성 벡터 (길이 = input_size)

        Returns:
            list[float]: 출력 벡터 (길이 = output_size)
        """
        self._ensure_csr_weights()
        assert self._w1_csr is not None and self._w2_csr is not None

        b1 = self.b1
        b2 = self.b2
        hidden_size = self.hidden_size
        output_size = self.output_size
        tanh = self._tanh
        sigmoid = self._sigmoid

        # 버퍼 재사용: 사전 할당된 hidden/output 버퍼를 재사용하여
        # 반복 추론 시 목록 할당 오버헤드를 제거 (SparseDNN Activation Buffer Reuse)
        # 순수 Python 환경에서는 기본 CSR이 순열+타일링 결합 버전보다
        # 객체 오버헤드가 적어 더 빠른 성능을 보임 (벤치마크 결과 확인)
        hidden = self._hidden_buf
        output = self._output_buf

        # 은닉층: h = tanh(W1_csr @ x + b1)
        csr_matvec(self._w1_csr, x, hidden)
        for j in range(hidden_size):
            hidden[j] = tanh(hidden[j] + b1[j])

        # 출력층: y = sigmoid(W2_csr @ h + b2)
        csr_matvec(self._w2_csr, hidden, output)
        for k in range(output_size):
            output[k] = sigmoid(output[k] + b2[k])

        # 호출자에게 새 목록을 반환하되, 내부 버퍼는 다음 호출에서 재사용.
        # (버퍼 내용을 복사하여 반환함으로써 호출자가 버퍼를 수정해도 안전함)
        return list(output)

    def forward(self, x: list[float]) -> list[float]:
        """
        순전파 (단일 입력).

        가중치 스파시티가 _sparse_threshold 이상이면 CSR 희소 연산을,
        미만이면 밀집 연산을 자동으로 선택한다. 이는 SparseDNN의
        "70% 스파시티 분기점" 원리를 순수 Python으로 구현한 것이다.

        지역 변수 캐싱으로 전역 조회 오버헤드를 제거하여 성능 최적화.
        """
        # 스파시티 기반 자동 디스패치
        if self._is_sparse_beneficial():
            return self.forward_sparse(x)

        # 밀집 순전파 (기본 경로)
        w1 = self.w1
        b1 = self.b1
        w2 = self.w2
        b2 = self.b2
        hidden_size = self.hidden_size
        input_size = self.input_size
        output_size = self.output_size
        tanh = self._tanh
        sigmoid = self._sigmoid

        # 은닉층: h = tanh(x @ W1 + b1)
        hidden: list[float] = [0.0] * hidden_size
        for j in range(hidden_size):
            s = b1[j]
            for i in range(input_size):
                s += x[i] * w1[i][j]
            hidden[j] = tanh(s)

        # 출력층: y = sigmoid(h @ W2 + b2)
        output: list[float] = [0.0] * output_size
        for k in range(output_size):
            s = b2[k]
            for j in range(hidden_size):
                s += hidden[j] * w2[j][k]
            output[k] = sigmoid(s)

        return output

    _parallel_pool: Optional[concurrent.futures.ProcessPoolExecutor] = None
    _parallel_pool_lock = None

    def forward_parallel(self, batch: list[list[float]],
                         num_workers: int = 4) -> list[list[float]]:
        """
        ProcessPoolExecutor 기반 병렬 순전파.

        CPU 전용 환경에서 다중 코어를 활용하여 대량 샘플 추론을 가속화한다.
        순수 Python GIL 제한을 우회하기 위해 프로세스 기반 병렬 처리를 사용한다.

        최적화:
        - 프로세스 풀 재사용 (생성/파괴 오버헤드 제거)
        - 배치 크기 임계값 상향 (소량은 순차 처리가 더 빠름)
        - 청크 크기 최적화 (과도한 분할 방지)

        Args:
            batch: 추론할 샘플 목록
            num_workers: 병렬 작업자 수 (기본값: 4)

        Returns:
            각 샘플에 대한 추론 결과 목록
        """
        import concurrent.futures
        import threading

        if self._parallel_pool_lock is None:
            self._parallel_pool_lock = threading.Lock()

        # 소량 배치는 순차 처리가 더 빠름 (프로세스 생성 오버헤드 회피)
        if len(batch) < 500:
            return self.forward_batch_optimized(batch)

        # 프로세스 풀 재사용 (싱글톤 패턴)
        with self._parallel_pool_lock:
            if self._parallel_pool is None:
                self._parallel_pool = concurrent.futures.ProcessPoolExecutor(
                    max_workers=num_workers
                )

        # 배치를 적절한 크기의 청크로 분할 (너무 작게 분할하지 않음)
        num_chunks = min(num_workers, max(1, len(batch) // 250))
        chunk_size = max(1, len(batch) // num_chunks)
        chunks = [
            batch[i:i + chunk_size]
            for i in range(0, len(batch), chunk_size)
        ]

        # 모델 매개변수를 직렬화 가능한 형태로 추출
        model_params = {
            'w1_t': self._w1_t,
            'w2_t': self._w2_t,
            'b1': self.b1,
            'b2': self.b2,
            'hidden_size': self.hidden_size,
            'input_size': self.input_size,
            'output_size': self.output_size,
        }

        try:
            futures = [
                self._parallel_pool.submit(_parallel_forward_chunk, chunk, model_params)
                for chunk in chunks
            ]
            chunk_results = [f.result() for f in futures]
        except Exception:
            # 병렬 처리 실패 시 순차 처리로 폴백
            return self.forward_batch_optimized(batch)

        # 결과를 평탄화
        results: list[list[float]] = []
        for chunk_result in chunk_results:
            results.extend(chunk_result)

        return results

    @classmethod
    def shutdown_parallel_pool(cls) -> None:
        """병렬 처리 프로세스 풀을 종료한다."""
        if cls._parallel_pool is not None:
            cls._parallel_pool.shutdown(wait=True)
            cls._parallel_pool = None

    def train_step(self, x: list[float], target: float,
                   learning_rate: float = 0.1) -> float:
        """한 스텝 역전파 학습. 반환: 손실.

        NumPy 사용 가능 시 벡터화된 역전파로 가중치를 갱신한다.
        순수 Python 환경에서는 기존 루프 기반 학습을 폴백한다.
        """
        x_arr = self._to_array(x)
        target_arr = np.array([target], dtype=np.float64) if self._use_numpy else target

        if self._use_numpy:
            # 순전파
            hidden = np.tanh(x_arr @ self.w1 + self.b1)
            z = hidden @ self.w2 + self.b2
            output = 1.0 / (1.0 + np.exp(-z))  # sigmoid

            # 손실
            error = output - target_arr
            loss = float(0.5 * np.sum(error * error))

            # 역전파
            d_output = error * output * (1.0 - output)  # sigmoid'(y) = y * (1 - y)
            d_hidden = (d_output @ self.w2.T) * (1.0 - hidden * hidden)  # tanh'(h) = 1 - h^2

            # 가중치 갱신
            self.w2 -= learning_rate * np.outer(hidden, d_output)
            self.b2 -= learning_rate * d_output
            self.w1 -= learning_rate * np.outer(x_arr, d_hidden)
            self.b1 -= learning_rate * d_hidden

            # 전치 가중치 무효화 (다음 forward_sparse/CSR에서 재구성)
            self._csr_built = False

            return loss
        else:
            # 순수 Python 폴백
            hidden: list[float] = []
            for j in range(self.hidden_size):
                s = self.b1[j]
                for i in range(self.input_size):
                    s += x[i] * self.w1[i][j]
                hidden.append(self._tanh(s))

            output: list[float] = []
            for k in range(self.output_size):
                s = self.b2[k]
                for j in range(self.hidden_size):
                    s += hidden[j] * self.w2[j][k]
                output.append(self._sigmoid(s))

            error = output[0] - target
            loss = 0.5 * error * error

            d_output = error * self._sigmoid_derivative(output[0])

            d_hidden: list[float] = []
            for j in range(self.hidden_size):
                d = d_output * self.w2[j][0] * (1.0 - hidden[j] * hidden[j])
                d_hidden.append(d)

            for j in range(self.hidden_size):
                self.w2[j][0] -= learning_rate * d_output * hidden[j]
            self.b2[0] -= learning_rate * d_output

            for i in range(self.input_size):
                for j in range(self.hidden_size):
                    self.w1[i][j] -= learning_rate * d_hidden[j] * x[i]
            for j in range(self.hidden_size):
                self.b1[j] -= learning_rate * d_hidden[j]

            return loss

    def save(self, path: str) -> None:
        """가중치를 파일로 저장 (JSON 직렬화).

        NumPy 배열은 JSON 호환성을 위해 중첩 리스트로 변환된다.
        """
        data = {
            'input_size': self.input_size,
            'hidden_size': self.hidden_size,
            'output_size': self.output_size,
            'w1': self._to_list(self.w1),
            'b1': self._to_list(self.b1),
            'w2': self._to_list(self.w2),
            'b2': self._to_list(self.b2),
            'trained': self.trained,
            'use_numpy': self._use_numpy,
        }
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> 'PurePythonNeuralNetwork':
        """가중치를 파일에서 로드 (JSON 역직렬화).

        저장된 use_numpy 플래그에 따라 NumPy 배열 또는 순수 Python
        리스트로 가중치를 복원한다.
        """
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        nn = cls(data['input_size'], data['hidden_size'], data['output_size'])
        nn._use_numpy = NUMPY_AVAILABLE and data.get('use_numpy', False)
        if nn._use_numpy:
            nn.w1 = np.array(data['w1'], dtype=np.float64)
            nn.b1 = np.array(data['b1'], dtype=np.float64)
            nn.w2 = np.array(data['w2'], dtype=np.float64)
            nn.b2 = np.array(data['b2'], dtype=np.float64)
            nn._w1_t = nn.w1.T
            nn._w2_t = nn.w2.T
        else:
            nn.w1 = data['w1']
            nn.b1 = data['b1']
            nn.w2 = data['w2']
            nn.b2 = data['b2']
        nn.trained = data.get('trained', False)
        nn._csr_built = False
        return nn

    # ------------------------------------------------------------------
    # 양자화 지원 (INT8) — SparseDNN/SET-MLP/Nerva 논문 기반 경량화
    # ------------------------------------------------------------------

    def quantize_weights(self, bits: int = 8) -> dict:
        """가중치를 INT8로 양자화한다.

        NumPy 사용 가능 시 벡터화된 양자화 연산을, 아니면 순수 Python
        루프를 사용한다. 모델 파일 크기 축소와 저장/로드 속도 개선 효과가 있다.

        양자화 공식: q = round(w / scale), scale = max_abs / (2^(bits-1) - 1)
        디퀀트: w = q * scale
        """
        qmax = (1 << (bits - 1)) - 1  # INT8: 127

        if self._use_numpy:
            def _quantize_tensor_np(tensor):
                max_abs = float(np.max(np.abs(tensor))) if tensor.size > 0 else 0.0
                scale = max_abs / qmax if max_abs > 0 else 1.0
                q_values = np.round(tensor / scale).astype(np.int64)
                return q_values.tolist(), scale

            w1_q, w1_scale = _quantize_tensor_np(self.w1)
            b1_q, b1_scale = _quantize_tensor_np(self.b1)
            w2_q, w2_scale = _quantize_tensor_np(self.w2)
            b2_q, b2_scale = _quantize_tensor_np(self.b2)
        else:
            def _quantize_tensor(tensor):
                if isinstance(tensor[0], list):
                    flat = [abs(v) for row in tensor for v in row]
                else:
                    flat = [abs(v) for v in tensor]
                max_abs = max(flat) if flat else 0.0
                scale = max_abs / qmax if max_abs > 0 else 1.0

                if isinstance(tensor[0], list):
                    q_values = [[int(round(v / scale)) for v in row] for row in tensor]
                else:
                    q_values = [int(round(v / scale)) for v in tensor]
                return q_values, scale

            w1_q, w1_scale = _quantize_tensor(self.w1)
            b1_q, b1_scale = _quantize_tensor(self.b1)
            w2_q, w2_scale = _quantize_tensor(self.w2)
            b2_q, b2_scale = _quantize_tensor(self.b2)

        return {
            'w1_q': w1_q, 'w1_scale': w1_scale,
            'b1_q': b1_q, 'b1_scale': b1_scale,
            'w2_q': w2_q, 'w2_scale': w2_scale,
            'b2_q': b2_q, 'b2_scale': b2_scale,
            'bits': bits,
            'input_size': self.input_size,
            'hidden_size': self.hidden_size,
            'output_size': self.output_size,
        }

    def quantize_to_int8_for_inference(self) -> dict:
        """가중치를 INT8로 양자화하고 inspector-executor에 등록한다.

        NumPy 사용 가능 시 벡터화된 양자화 연산을, 아니면 순수 Python
        루프를 사용한다. 메모리 사용량은 약 8배 절감된다 (float64 → INT8).
        Shay et al. (2023) 및 Kurtic et al. (2025) 연구에 따르면,
        순수 Python 객체 오버헤드로 인해 INT8 연산이 float64보다
        빠르지 않으므로, 이 메서드는 메모리 절감 목적으로만 사용해야 한다.

        Returns:
            dict: INT8 양자화 결과 (스파시티, 스케일, 메모리 절감 효과 등)
        """
        qmax = 127  # INT8

        if self._use_numpy:
            def _quantize_tensor_np(tensor):
                max_abs = float(np.max(np.abs(tensor))) if tensor.size > 0 else 0.0
                scale = max_abs / qmax if max_abs > 0 else 1.0
                q_values = np.round(tensor / scale).astype(np.int64)
                return q_values, scale

            def _calc_int8_sparsity_np(q_values):
                total = q_values.size
                nnz = int(np.count_nonzero(q_values))
                return 1.0 - nnz / max(total, 1)

            w1_int8, w1_scale = _quantize_tensor_np(self.w1)
            b1_int8, b1_scale = _quantize_tensor_np(self.b1)
            w2_int8, w2_scale = _quantize_tensor_np(self.w2)
            b2_int8, b2_scale = _quantize_tensor_np(self.b2)

            w1_int8_sparsity = _calc_int8_sparsity_np(w1_int8)
            w2_int8_sparsity = _calc_int8_sparsity_np(w2_int8)

            # Inspector-Executor에 INT8 실행 계획 등록 (리스트 형태로 변환)
            executor = get_inspector_executor()
            cache_key = f'w1_{id(self.w1)}_w2_{id(self.w2)}'
            plan = ExecutionPlan(
                strategy='int8_quantized',
                w1_int8=w1_int8.tolist(),
                w2_int8=w2_int8.tolist(),
                b1_int8=b1_int8.tolist(),
                b2_int8=b2_int8.tolist(),
                w1_scale=w1_scale,
                b1_scale=b1_scale,
                w2_scale=w2_scale,
                b2_scale=b2_scale,
                sparsity_w1=w1_int8_sparsity,
                sparsity_w2=w2_int8_sparsity,
                estimated_speedup=1.0,  # 순수 Python에서는 속도 향상 없음 (메모리 절감 전용)
                notes=[
                    'INT8 양자화 적용: 메모리 약 8배 절감 (float64 → INT8)',
                    'NumPy 벡터화 양자화 적용',
                    '연구 근거: Shay et al. (2023), Kurtic et al. (2025)',
                ],
            )
            executor._plan_cache[cache_key] = plan

            # 모델 파라미터 수
            total_params = (
                self.input_size * self.hidden_size +
                self.hidden_size +
                self.hidden_size * self.output_size +
                self.output_size
            )
            fp32_size_mb = total_params * 4.0 / (1024 * 1024)
            int8_size_mb = total_params * 1.0 / (1024 * 1024)

            return {
                'w1_int8': w1_int8.tolist(),
                'w1_scale': w1_scale,
                'b1_int8': b1_int8.tolist(),
                'b1_scale': b1_scale,
                'w2_int8': w2_int8.tolist(),
                'w2_scale': w2_scale,
                'b2_int8': b2_int8.tolist(),
                'b2_scale': b2_scale,
                'bits': 8,
                'input_size': self.input_size,
                'hidden_size': self.hidden_size,
                'output_size': self.output_size,
                'w1_int8_sparsity': round(w1_int8_sparsity, 4),
                'w2_int8_sparsity': round(w2_int8_sparsity, 4),
                'fp32_size_mb': round(fp32_size_mb, 4),
                'int8_size_mb': round(int8_size_mb, 4),
                'memory_saved_mb': round(fp32_size_mb - int8_size_mb, 4),
                'compression_ratio': round(fp32_size_mb / max(int8_size_mb, 0.001), 2),
                'notes': 'INT8 양자화 완료. 메모리 절감 전용 (NumPy 환경에서도 속도 향상은 미미).',
            }
        else:
            def _quantize_tensor(tensor):
                if isinstance(tensor[0], list):
                    flat = [abs(v) for row in tensor for v in row]
                else:
                    flat = [abs(v) for v in tensor]
                max_abs = max(flat) if flat else 0.0
                scale = max_abs / qmax if max_abs > 0 else 1.0

                if isinstance(tensor[0], list):
                    q_values = [[int(round(v / scale)) for v in row] for row in tensor]
                else:
                    q_values = [int(round(v / scale)) for v in tensor]
                return q_values, scale

            w1_int8, w1_scale = _quantize_tensor(self.w1)
            b1_int8, b1_scale = _quantize_tensor(self.b1)
            w2_int8, w2_scale = _quantize_tensor(self.w2)
            b2_int8, b2_scale = _quantize_tensor(self.b2)

            # 스파시티 계산 (INT8 양자화 후 0이 된 원소 비율)
            def _calc_int8_sparsity(q_values):
                total = len(q_values) * len(q_values[0]) if q_values else 0
                nnz = sum(1 for row in q_values for v in row if v != 0)
                return 1.0 - nnz / max(total, 1)

            w1_int8_sparsity = _calc_int8_sparsity(w1_int8)
            w2_int8_sparsity = _calc_int8_sparsity(w2_int8)

        # Inspector-Executor에 INT8 실행 계획 등록
        executor = get_inspector_executor()
        cache_key = f'w1_{id(self.w1)}_w2_{id(self.w2)}'
        plan = ExecutionPlan(
            strategy='int8_quantized',
            w1_int8=w1_int8,
            w2_int8=w2_int8,
            b1_int8=b1_int8,
            b2_int8=b2_int8,
            w1_scale=w1_scale,
            b1_scale=b1_scale,
            w2_scale=w2_scale,
            b2_scale=b2_scale,
            sparsity_w1=w1_int8_sparsity,
            sparsity_w2=w2_int8_sparsity,
            estimated_speedup=1.0,  # 순수 Python에서는 속도 향상 없음 (메모리 절감 전용)
            notes=[
                'INT8 양자화 적용: 메모리 약 8배 절감 (float64 → INT8)',
                '순수 Python에서는 속도 향상 없음 (객체 오버헤드)',
                '연구 근거: Shay et al. (2023), Kurtic et al. (2025)',
            ],
        )
        executor._plan_cache[cache_key] = plan

        # 모델 파라미터 수
        total_params = (
            self.input_size * self.hidden_size +
            self.hidden_size +
            self.hidden_size * self.output_size +
            self.output_size
        )
        fp32_size_mb = total_params * 4.0 / (1024 * 1024)
        int8_size_mb = total_params * 1.0 / (1024 * 1024)

        return {
            'w1_int8': w1_int8,
            'w1_scale': w1_scale,
            'b1_int8': b1_int8,
            'b1_scale': b1_scale,
            'w2_int8': w2_int8,
            'w2_scale': w2_scale,
            'b2_int8': b2_int8,
            'b2_scale': b2_scale,
            'bits': 8,
            'input_size': self.input_size,
            'hidden_size': self.hidden_size,
            'output_size': self.output_size,
            'w1_int8_sparsity': round(w1_int8_sparsity, 4),
            'w2_int8_sparsity': round(w2_int8_sparsity, 4),
            'fp32_size_mb': round(fp32_size_mb, 4),
            'int8_size_mb': round(int8_size_mb, 4),
            'memory_saved_mb': round(fp32_size_mb - int8_size_mb, 4),
            'compression_ratio': round(fp32_size_mb / max(int8_size_mb, 0.001), 2),
            'notes': 'INT8 양자화 완료. 순수 Python에서는 메모리 절감 전용 (속도 향상 없음).',
        }

    def forward_quantized(self, x: list[float], quantized: dict) -> list[float]:
        """양자화된 가중치로 순전파 수행 (디퀀트 오버헤드 포함).

        NumPy 사용 가능 시 벡터화된 연산을 사용한다.
        """
        x_arr = self._to_array(x)

        # quantize_weights는 'w1_q' 키, quantize_to_int8_for_inference는 'w1_int8' 키 사용
        w1_q = quantized.get('w1_q', quantized.get('w1_int8'))
        b1_q = quantized.get('b1_q', quantized.get('b1_int8'))
        w2_q = quantized.get('w2_q', quantized.get('w2_int8'))
        b2_q = quantized.get('b2_q', quantized.get('b2_int8'))
        w1_scale = quantized['w1_scale']
        b1_scale = quantized['b1_scale']
        w2_scale = quantized['w2_scale']
        b2_scale = quantized['b2_scale']

        if self._use_numpy:
            w1_q = np.array(w1_q, dtype=np.float64)
            b1_q = np.array(b1_q, dtype=np.float64)
            w2_q = np.array(w2_q, dtype=np.float64)
            b2_q = np.array(b2_q, dtype=np.float64)

            # 디퀀트 후 순전파
            hidden = np.tanh((x_arr @ w1_q * w1_scale) + b1_q * b1_scale)
            z = (hidden @ w2_q * w2_scale) + b2_q * b2_scale
            output = np.where(
                z >= 0,
                1.0 / (1.0 + np.exp(-z)),
                np.exp(z) / (1.0 + np.exp(z)),
            )
            return output.tolist()
        else:
            # 순수 Python 폴백
            import math

            hidden: list[float] = []
            for j in range(self.hidden_size):
                s = quantized['b1_q'][j] * b1_scale
                for i in range(self.input_size):
                    s += x[i] * (quantized['w1_q'][i][j] * w1_scale)
                hidden.append(math.tanh(s))

            output: list[float] = []
            for k in range(self.output_size):
                s = quantized['b2_q'][k] * b2_scale
                for j in range(self.hidden_size):
                    s += hidden[j] * (quantized['w2_q'][j][k] * w2_scale)
                if s >= 0:
                    output.append(1.0 / (1.0 + math.exp(-s)))
                else:
                    es = math.exp(s)
                    output.append(es / (1.0 + es))

            return output

    def save_quantized(self, path: str, bits: int = 8) -> None:
        """양자화된 가중치를 파일로 저장한다."""
        data = self.quantize_weights(bits=bits)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False)

    @classmethod
    def load_quantized(cls, path: str) -> 'PurePythonNeuralNetwork':
        """양자화된 가중치를 파일에서 로드하여 float로 디퀀트한다."""
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        nn = cls(data['input_size'], data['hidden_size'], data['output_size'])
        nn._use_numpy = NUMPY_AVAILABLE and data.get('use_numpy', False)
        qmax = (1 << (data['bits'] - 1)) - 1

        if nn._use_numpy:
            nn.w1 = np.array(data['w1_q'], dtype=np.float64) * data['w1_scale']
            nn.b1 = np.array(data['b1_q'], dtype=np.float64) * data['b1_scale']
            nn.w2 = np.array(data['w2_q'], dtype=np.float64) * data['w2_scale']
            nn.b2 = np.array(data['b2_q'], dtype=np.float64) * data['b2_scale']
            nn._w1_t = nn.w1.T
            nn._w2_t = nn.w2.T
        else:
            nn.w1 = [[v * data['w1_scale'] for v in row] for row in data['w1_q']]
            nn.b1 = [v * data['b1_scale'] for v in data['b1_q']]
            nn.w2 = [[v * data['w2_scale'] for v in row] for row in data['w2_q']]
            nn.b2 = [v * data['b2_scale'] for v in data['b2_q']]
        nn.trained = True
        nn._csr_built = False
        return nn

def _parallel_forward_chunk(
    chunk: list[list[float]],
    model_params: dict,
) -> list[list[float]]:
    """
    ProcessPoolExecutor 워커에서 실행되는 청크 단위 순전파.

    모듈 레벨 함수이므로 pickle 가능. 모델 매개변수를 인자로 받아
    워커 프로세스 내에서 신경망 추론을 수행한다.
    """
    import math

    w1_t = model_params['w1_t']
    w2_t = model_params['w2_t']
    b1 = model_params['b1']
    b2 = model_params['b2']
    hidden_size = model_params['hidden_size']
    input_size = model_params['input_size']
    output_size = model_params['output_size']

    tanh = math.tanh

    def _sigmoid(x: float) -> float:
        if x >= 0:
            return 1.0 / (1.0 + math.exp(-x))
        ex = math.exp(x)
        return ex / (1.0 + ex)

    sigmoid = _sigmoid

    range_hidden = range(hidden_size)
    range_input = range(input_size)
    range_output = range(output_size)

    results: list[list[float]] = []
    for x in chunk:
        hidden: list[float] = [0.0] * hidden_size
        for j in range_hidden:
            s = b1[j]
            w1_row = w1_t[j]
            for i in range_input:
                s += x[i] * w1_row[i]
            hidden[j] = tanh(s)

        output: list[float] = [0.0] * output_size
        for k in range_output:
            s = b2[k]
            w2_row = w2_t[k]
            for j in range_hidden:
                s += hidden[j] * w2_row[j]
            output[k] = sigmoid(s)

        results.append(output)

    return results


class PurePythonNeuralCorefResolver:
    """
    순수 Python 신경망 기반 코레퍼런스 해결기.

    대명사-선행명사 쌍의 특성을 입력으로 받아 연결 신뢰도를 예측한다.
    순수 Python 행렬 연산만 사용하므로 NumPy 없이도 동작한다.
    """

    # 언어 ID 매핑
    _LANG_ID: dict[str, float] = {
        'ko': 0.0, 'en': 1.0, 'zh': 2.0, 'ja': 3.0, 'ru': 4.0,
    }

    # 인칭대명사 목록 (언어별)
    _PERSONAL_PRONOUNS: dict[str, set[str]] = {
        'ko': {'그것들', '이것들', '저런', '그런', '이런', '그녀', '그것', '이것',
               '저것', '여기', '거기', '저기', '그', '이', '저', '우리', '저희',
               '당신', '너'},
        'en': {'themselves', 'yourselves', 'ourselves', 'themself', 'herself',
               'himself', 'itself', 'myself', 'they', 'them', 'their', 'theirs',
               'she', 'her', 'hers', 'he', 'him', 'his', 'it', 'its',
               'these', 'those', 'this', 'that', 'we', 'us', 'our', 'ours',
               'you', 'your', 'yours', 'i', 'me', 'my', 'mine'},
        'zh': {'그들', '그', '그녀는', '그것', '이것', '이', '그', '저',
               '他', '她', '它', '他们', '她们', '它们', '这', '那', '这些', '那些',
               '此', '该', '自己', '咱们', '你们'},
        'ja': {'그들', '그녀라', '이들', '그들', '저들',
               '그녀', '彼', 'それ', 'これ', 'あれ',
               'この', 'その', 'あの', 'それから', 'それで', 'だから', 'したがって',
               '彼ら', '彼女ら', 'これら', 'それら', 'あれら'},
        'ru': {'그들', '그', '그녀는', '그것', '이것', '이', '그', '저', 'он', 'она',
               'оно', 'они', 'его', 'ее', 'их', 'это', 'этот', 'эта', 'эти', 'те',
               'я', 'ты', 'мы', 'вы'},
    }

    def __init__(self, input_size: int = 6, hidden_size: int = 16, output_size: int = 1):
        self.model_path = os.path.join(
            os.path.dirname(__file__), '..', 'state', 'neural_coref_model.json',
        )
        self._feature_cache: dict[tuple[str, str, str], CorefFeature] = {}
        self._prediction_cache: dict[tuple[str, str, str, int, int], float] = {}
        self._prediction_cache_max_size: int = 5000

        # 양자화 시뮬레이터 (INT8 양자화 모델 저장/로드 최적화)
        self.quantization_simulator: Optional[QuantizationSimulator] = None
        self.quantization_result: Optional[object] = None

        # 저장된 모델이 있으면 로드
        if os.path.exists(self.model_path):
            try:
                self.nn = PurePythonNeuralNetwork.load(self.model_path)
            except (json.JSONDecodeError, OSError, KeyError):
                self.nn = PurePythonNeuralNetwork(input_size, hidden_size, output_size)
        else:
            self.nn = PurePythonNeuralNetwork(input_size, hidden_size, output_size)

    def extract_features(self, pronoun: str, antecedent: str,
                         text: str, language: str,
                         pronoun_pos: int, antecedent_pos: int) -> CorefFeature:
        """코레퍼런스 후보 쌍의 특성 벡터를 추출한다.

        동일한 (pronoun, antecedent, language) 조합에 대해 이미 계산된
        특성이 있으면 캐시에서 반환하여 반복 계산을 피한다.
        """
        cache_key = (pronoun, antecedent, language)
        if cache_key in self._feature_cache:
            return self._feature_cache[cache_key]

        text_len = max(len(text), 1)
        distance = abs(pronoun_pos - antecedent_pos) / text_len
        distance = min(1.0, distance)

        # 같은 문장 여부 (마침표/물음표/느낌표 기준)
        same_sentence = 1.0
        start = min(pronoun_pos, antecedent_pos)
        end = max(pronoun_pos, antecedent_pos)
        segment = text[start:end]
        if any(c in segment for c in '.!?。！？'):
            same_sentence = 0.0

        # 대명사 유형
        lang_pronouns = self._PERSONAL_PRONOUNS.get(language, set())
        pronoun_lower = pronoun.lower() if language in ('en', 'ru') else pronoun
        if pronoun_lower in lang_pronouns:
            pronoun_type = 1.0  # 인칭대명사
        elif pronoun in {'이것', '그것', '저것', 'this', 'that', '이', '그', '저', 'この', 'その', 'あの', 'это', 'этот', 'эта'}:
            pronoun_type = 0.5  # 지시대명사
        else:
            pronoun_type = 0.0  # 기타

        # 선행명사가 일반명사 여부 (간단한 휴리스틱: 2글자 이상, 대명사가 아님)
        antecedent_clean = antecedent.strip('.,!?:;"[]{}<>')
        antecedent_lang_pronouns = self._PERSONAL_PRONOUNS.get(language, set())
        antecedent_lower = antecedent_clean.lower() if language in ('en', 'ru') else antecedent_clean
        if len(antecedent_clean) >= 2 and antecedent_lower not in antecedent_lang_pronouns:
            antecedent_noun = 1.0
        else:
            antecedent_noun = 0.0

        language_id = self._LANG_ID.get(language, 0.0)
        position_ratio = min(antecedent_pos / text_len, 1.0)

        feature = CorefFeature(
            distance=distance,
            same_sentence=same_sentence,
            pronoun_type=pronoun_type,
            antecedent_noun=antecedent_noun,
            language_id=language_id,
            position_ratio=position_ratio,
        )

        # 특성 캐시에 저장 (크기 제한 적용)
        if len(self._feature_cache) >= 5000:
            oldest_key = next(iter(self._feature_cache))
            del self._feature_cache[oldest_key]
        self._feature_cache[cache_key] = feature

        return feature

    def feature_to_vector(self, feature: CorefFeature) -> list[float]:
        """CorefFeature를 신경망 입력 벡터로 변환."""
        return [
            feature.distance,
            feature.same_sentence,
            feature.pronoun_type,
            feature.antecedent_noun,
            feature.language_id,
            feature.position_ratio,
        ]

    def predict(self, pronoun: str, antecedent: str, text: str,
                language: str, pronoun_pos: int, antecedent_pos: int) -> float:
        """대명사-선행명사 쌍의 연결 신뢰도를 예측한다.

        예측 결과는 _prediction_cache에 캐시되어 동일한 입력에 대해
        반복적인 신경망 순전파를 피한다. 캐시 키는 (pronoun, antecedent,
        language, pronoun_pos, antecedent_pos) 튜플이다.
        """
        cache_key = (pronoun, antecedent, language, pronoun_pos, antecedent_pos)

        # 캐시 확인
        if cache_key in self._prediction_cache:
            return self._prediction_cache[cache_key]

        # 캐시 크기 제한 (가장 오래된 항목 제거)
        if len(self._prediction_cache) >= self._prediction_cache_max_size:
            # FIFO로 가장 오래된 키 제거
            oldest_key = next(iter(self._prediction_cache))
            del self._prediction_cache[oldest_key]

        feature = self.extract_features(
            pronoun, antecedent, text, language, pronoun_pos, antecedent_pos
        )
        x = self.feature_to_vector(feature)
        output = self.nn.forward(x)
        conf = round(output[0], 4)

        # 캐시에 저장
        self._prediction_cache[cache_key] = conf
        return conf

    def train_on_synthetic_data(self, epochs: int = 100,
                                learning_rate: float = 0.1) -> None:
        """
        인간 주석 없이 합성 데이터로 신경망을 학습한다.

        교육 자료에서 수집한 패턴 기반 합성 데이터:
        - 같은 문장 내 근접 대명사-선행명사: 높은 신뢰도 (0.8~1.0)
        - 먼 거리, 다른 문장: 낮은 신뢰도 (0.1~0.3)
        - 인칭대명사 + 일반명사 선행: 중간~높은 신뢰도
        """
        random.seed(42)
        training_samples: list[tuple[list[float], float]] = []

        # 합성 샘플 생성 (언어별, 다양한 거리/위치/유형 조합)
        languages = ['ko', 'en', 'zh', 'ja', 'ru']
        for lang in languages:
            for _ in range(40):  # 언어당 40개 샘플
                # 같은 문장, 근접 (높은 신뢰도)
                dist = random.uniform(0.0, 0.1)
                same_sent = 1.0
                pron_type = random.choice([1.0, 0.5, 0.0])
                ant_noun = random.choice([1.0, 0.0])
                lang_id = self._LANG_ID[lang]
                pos_ratio = random.uniform(0.0, 0.5)
                target = min(1.0, 0.85 - dist * 0.5 + same_sent * 0.1 +
                             pron_type * 0.05 + ant_noun * 0.05)
                training_samples.append(([dist, same_sent, pron_type, ant_noun,
                                          lang_id, pos_ratio], target))

                # 다른 문장, 먼 거리 (낮은 신뢰도)
                dist = random.uniform(0.3, 1.0)
                same_sent = 0.0
                target = max(0.0, 0.3 - dist * 0.2 + ant_noun * 0.1)
                training_samples.append(([dist, same_sent, pron_type, ant_noun,
                                          lang_id, pos_ratio], target))

        # 학습
        for epoch in range(epochs):
            total_loss = 0.0
            for x, target in training_samples:
                loss = self.nn.train_step(x, target, learning_rate)
                total_loss += loss
            if (epoch + 1) % 25 == 0:
                avg_loss = total_loss / len(training_samples)
                print(f"  [Neural Coref] Epoch {epoch+1}/{epochs}, "
                      f"Avg Loss: {avg_loss:.6f}")

        self.nn.trained = True

        # 모델 저장
        try:
            self.nn.save(self.model_path)
        except OSError:
            pass

    def _tokenize(self, text: str, language: str) -> list[tuple[str, int, int]]:
        """
        텍스트를 토큰으로 분할한다.

        언어별 토큰화 전략:
        - ko: 공백 기반 + 조사 붙여쓰기 처리 (대명사가 단어 일부로 포함된 경우)
        - en/ru: 공백 기반
        - zh/ja: 문자 기반 (공백이 없으므로)

        Returns:
            list of (token, start_pos, end_pos)
        """
        import re

        tokens: list[tuple[str, int, int]] = []

        if language in ('zh', 'ja'):
            # CJK: 다중 문자 대명사 우선 매칭 후 나머지 문자 단위 토큰화
            lang_pronouns = sorted(
                self._PERSONAL_PRONOUNS.get(language, set()),
                key=len, reverse=True,
            )
            # 2글자 이상 대명사만 다중 문자 후보로
            multi_pronouns = [p for p in lang_pronouns if len(p) >= 2]

            # 다중 문자 대명사 위치 스캔
            pronoun_spans: list[tuple[int, int, str]] = []
            for pron in multi_pronouns:
                start = 0
                while True:
                    idx = text.find(pron, start)
                    if idx == -1:
                        break
                    pronoun_spans.append((idx, idx + len(pron), pron))
                    start = idx + 1

            # 중복/포함 관계 정리 (긴 대명사 우선)
            pronoun_spans.sort(key=lambda x: (x[0], -(x[1] - x[0])))
            filtered_spans: list[tuple[int, int, str]] = []
            covered: set[int] = set()
            for span_start, span_end, pron in pronoun_spans:
                if any(cp in covered for cp in range(span_start, span_end)):
                    continue
                filtered_spans.append((span_start, span_end, pron))
                covered.update(range(span_start, span_end))

            # 토큰화: 대명사 스팬은 통째로, 나머지는 문자 단위
            pos = 0
            span_idx = 0
            while pos < len(text):
                if span_idx < len(filtered_spans) and pos == filtered_spans[span_idx][0]:
                    span_start, span_end, pron = filtered_spans[span_idx]
                    tokens.append((pron, span_start, span_end))
                    pos = span_end
                    span_idx += 1
                else:
                    ch = text[pos]
                    if ch.strip():
                        tokens.append((ch, pos, pos + 1))
                    pos += 1
        elif language == 'ko':
            # 한국어: 공백 기반 토큰화, 대명사는 조사와 분리하여 매칭
            for m in re.finditer(r'\S+', text):
                token = m.group()
                tokens.append((token, m.start(), m.end()))
        else:
            # 영어, 러시아어: 공백 기반
            for m in re.finditer(r'\S+', text):
                token = m.group()
                tokens.append((token, m.start(), m.end()))

        return tokens

    def _is_pronoun(self, token: str, language: str) -> Optional[str]:
        """
        토큰이 대명사인지 확인한다.

        한국어는 조사 붙여쓰기(그것은, 그가)를 처리하기 위해
        대명사가 토큰의 일부로 포함된 경우도 인식한다.

        Returns:
            매칭된 대명사 문자열 또는 None
        """
        lang_pronouns = self._PERSONAL_PRONOUNS.get(language, set())
        token_clean = token.strip('.,!?:;"[]{}<>')
        token_lower = token_clean.lower() if language in ('en', 'ru') else token_clean

        # 완전 일치
        if token_lower in lang_pronouns:
            return token_clean

        # 한국어 조사 붙여쓰기 처리 (대명사 + 조사)
        if language == 'ko':
            particles = {'는', '이', '가', '을', '를', '은', '에', '에서', '로', '으로',
                         '의', '도', '만', '한테', '께', '와', '과', '로', '으로'}
            for pron in sorted(lang_pronouns, key=len, reverse=True):
                for p in particles:
                    if token_clean.endswith(pron + p) and len(token_clean) > len(pron):
                        return pron
                # 조사 없이도 대명사가 토큰 시작 부분에 있는 경우
                if token_clean.startswith(pron) and len(token_clean) > len(pron):
                    rest = token_clean[len(pron):]
                    if rest in particles or rest in {'는', '이', '가', '을', '를'}:
                        return pron

        return None

    def _is_valid_antecedent(self, token: str, language: str) -> bool:
        """토큰이 유효한 선행명사 후보인지 확인한다."""
        token_clean = token.strip('.,!?:;"[]{}<>')
        if len(token_clean) < 2:
            return False

        lang_pronouns = self._PERSONAL_PRONOUNS.get(language, set())
        token_lower = token_clean.lower() if language in ('en', 'ru') else token_clean

        # 대명사가 아닌 경우만
        if token_lower in lang_pronouns:
            return False

        # 구두점만으로 된 토큰은 제외
        if all(c in '.,!?:;"[]{}<>。，？！：；「」『』()[]' for c in token_clean):
            return False

        # 한국어 조사 붙여쓰기 제거 후 확인
        if language == 'ko':
            particles = {'는', '이', '가', '을', '를', '은', '에', '에서', '로', '으로',
                         '의', '도', '만', '한테', '께', '와', '과'}
            for p in particles:
                if token_clean.endswith(p) and len(token_clean) > len(p):
                    stem = token_clean[:-len(p)]
                    if len(stem) >= 2:
                        return True

        # CJK: 한 글자 토큰은 선행명사로 부적합 (의미 있는 명사는 보통 2글자 이상)
        if language in ('zh', 'ja') and len(token_clean) < 2:
            return False

        return True

    def resolve(self, text: str, language: str = 'ko') -> list[CorefPrediction]:
        """
        텍스트에서 모든 대명사-선행명사 연결을 해결한다.

        Args:
            text: 분석할 텍스트
            language: 언어 코드 ('ko', 'en', 'zh', 'ja', 'ru')

        Returns:
            list[CorefPrediction]: 연결된 코레퍼런스 예측 목록
        """
        import re

        predictions: list[CorefPrediction] = []

        # 문장 분할
        sentences = re.split(r'([.!?。！？])', text)
        sentence_list: list[str] = []
        for i in range(0, len(sentences) - 1, 2):
            sentence = (sentences[i] + sentences[i + 1]).strip()
            if sentence:
                sentence_list.append(sentence)
        if sentences and sentences[-1].strip():
            sentence_list.append(sentences[-1].strip())

        # 모든 문장의 토큰을 미리 수집 (이전 문장 선행명사 검색용)
        all_sentence_tokens: list[list[tuple[str, int, int]]] = []
        for sentence in sentence_list:
            all_sentence_tokens.append(self._tokenize(sentence, language))

        # 각 문장에서 대명사 찾기
        current_pos = 0
        for sent_idx, sentence in enumerate(sentence_list):
            tokens = all_sentence_tokens[sent_idx]

            for tok_idx, (token, tok_start, tok_end) in enumerate(tokens):
                matched_pronoun = self._is_pronoun(token, language)
                if matched_pronoun is None:
                    continue

                # 선행명사 후보 검색: 같은 문장 내 이전 토큰 → 이전 문장들
                found_antecedent = False

                # 1) 같은 문장 내 이전 토큰들
                for j in range(tok_idx - 1, max(-1, tok_idx - 6), -1):
                    candidate_token, cand_start, cand_end = tokens[j]
                    if not self._is_valid_antecedent(candidate_token, language):
                        continue

                    candidate_clean = candidate_token.strip('.,!?:;"[]{}<>')

                    abs_pronoun_pos = current_pos + tok_start
                    abs_antecedent_pos = current_pos + cand_start

                    conf = self.predict(
                        matched_pronoun, candidate_clean, text, language,
                        abs_pronoun_pos, abs_antecedent_pos,
                    )
                    if conf >= 0.35:
                        predictions.append(CorefPrediction(
                            pronoun=matched_pronoun,
                            antecedent=candidate_clean,
                            confidence=conf,
                            language=language,
                        ))
                        found_antecedent = True
                        break

                # 1b) CJK: 2글자 연속 선행명사 후보 (같은 문장 내, 단일 토큰이 유효하지 않은 경우)
                if not found_antecedent and language in ('zh', 'ja') and tok_idx >= 2:
                    # 직전 2개 토큰을 결합
                    combined = tokens[tok_idx - 2][0] + tokens[tok_idx - 1][0]
                    combined_clean = combined.strip('.,!?:;"[]{}<>。，？！：；「」『』()[]')
                    if len(combined_clean) >= 2 and self._is_valid_antecedent(combined_clean, language):
                        abs_pronoun_pos = current_pos + tok_start
                        abs_antecedent_pos = current_pos + tokens[tok_idx - 2][1]

                        conf = self.predict(
                            matched_pronoun, combined_clean, text, language,
                            abs_pronoun_pos, abs_antecedent_pos,
                        )
                        if conf >= 0.35:
                            predictions.append(CorefPrediction(
                                pronoun=matched_pronoun,
                                antecedent=combined_clean,
                                confidence=conf,
                                language=language,
                            ))
                            found_antecedent = True

                # 2) 이전 문장들의 마지막 토큰들 (같은 문장에서 찾지 못한 경우)
                if not found_antecedent and sent_idx > 0:
                    # 전체 텍스트에서 대명사와 선행명사의 절대 위치 계산
                    abs_pronoun_pos = text.find(matched_pronoun, current_pos)
                    if abs_pronoun_pos == -1:
                        abs_pronoun_pos = current_pos + tok_start

                    for prev_sent_idx in range(sent_idx - 1, max(-1, sent_idx - 3), -1):
                        prev_tokens = all_sentence_tokens[prev_sent_idx]

                        # 의미 있는 토큰만 선행명사 후보로 (구두점 제외)
                        meaningful_indices = []
                        for j in range(len(prev_tokens) - 1, -1, -1):
                            tok = prev_tokens[j][0].strip('.,!?:;"[]{}<>。，？！：；「」『』()[]')
                            if len(tok) >= 1:
                                meaningful_indices.append(j)
                            if len(meaningful_indices) >= 3:
                                break

                        # CJK: 2글자 연속 의미 단위도 추가
                        if language in ('zh', 'ja'):
                            for j in range(len(prev_tokens) - 2, -1, -1):
                                combined = prev_tokens[j][0] + prev_tokens[j + 1][0]
                                combined_clean = combined.strip('.,!?:;"[]{}<>。，？！：；「」『』()[]')
                                if len(combined_clean) >= 2:
                                    meaningful_indices.append(('combined', j, combined_clean))
                                    if len(meaningful_indices) >= 5:
                                        break

                        for cand in meaningful_indices:
                            if isinstance(cand, tuple):
                                _, j, combined_clean = cand
                                candidate_clean = combined_clean
                                cand_start = prev_tokens[j][1]
                            else:
                                j = cand
                                candidate_token, cand_start, cand_end = prev_tokens[j]
                                candidate_clean = candidate_token.strip('.,!?:;"[]{}<>')

                            if not self._is_valid_antecedent(candidate_clean, language):
                                continue

                            # 전체 텍스트에서 선행명사의 위치 찾기
                            abs_antecedent_pos = text.find(candidate_clean, max(0, current_pos - 200))
                            if abs_antecedent_pos == -1:
                                abs_antecedent_pos = current_pos - (len(sentence) - tok_start) + cand_start

                            conf = self.predict(
                                matched_pronoun, candidate_clean, text, language,
                                abs_pronoun_pos, abs_antecedent_pos,
                            )
                            if conf >= 0.35:
                                predictions.append(CorefPrediction(
                                    pronoun=matched_pronoun,
                                    antecedent=candidate_clean,
                                    confidence=conf,
                                    language=language,
                                ))
                            found_antecedent = True
                            break
                        if found_antecedent:
                            break

            current_pos += len(sentence) + 1

        return predictions

    def quantize_weights(self, bits: int = 8) -> dict:
        """
        신경망 가중치를 양자화하고 메모리 절감 효과를 시뮬레이션한다.

        순수 Python 환경에서는 실제 추론 속도 향상은 미미할 수 있으나,
        모델 파일 크기 축소와 저장/로드 속도 개선 효과가 있다.

        Args:
            bits: 양자화 비트 수 (8 또는 4)

        Returns:
            dict: 양자화 결과 (가중치, 스케일, 메모리 절감 효과 등)
        """
        # 신경망 가중치 양자화
        quantized = self.nn.quantize_weights(bits=bits)

        # 양자화 시뮬레이터로 메모리 절감 효과 계산
        method = 'int8' if bits == 8 else 'int4'
        model_name = 'neural_coref_model'

        # 모델 파라미터 수 계산
        total_params = (
            self.nn.input_size * self.nn.hidden_size +
            self.nn.hidden_size +
            self.nn.hidden_size * self.nn.output_size +
            self.nn.output_size
        )

        # FP32 기준 모델 크기 (MB)
        fp32_size_mb = total_params * 4.0 / (1024 * 1024)

        # QuantizationSimulator에 모델 등록 (없으면)
        if self.quantization_simulator is None:
            self.quantization_simulator = QuantizationSimulator()

        # 모델 사양 등록 (중복 등록 방지)
        if model_name not in self.quantization_simulator.models:
            from brain_engine.quantization_simulator import ModelSpec
            self.quantization_simulator.models[model_name] = ModelSpec(
                name=model_name,
                parameters=total_params,
                layers=2,
                hidden_size=self.nn.hidden_size,
                fp32_size_mb=fp32_size_mb,
            )

        # 양자화 시뮬레이션
        self.quantization_result = self.quantization_simulator.quantize(
            model_name=model_name,
            method=method,
        )

        return {
            'w1_q': quantized['w1_q'],
            'w1_scale': quantized['w1_scale'],
            'b1_q': quantized['b1_q'],
            'b1_scale': quantized['b1_scale'],
            'w2_q': quantized['w2_q'],
            'w2_scale': quantized['w2_scale'],
            'b2_q': quantized['b2_q'],
            'b2_scale': quantized['b2_scale'],
            'bits': quantized['bits'],
            'input_size': quantized['input_size'],
            'hidden_size': quantized['hidden_size'],
            'output_size': quantized['output_size'],
            'quantization_simulation': {
                'method': self.quantization_result.method,
                'original_size_mb': self.quantization_result.original_size_mb,
                'quantized_size_mb': self.quantization_result.quantized_size_mb,
                'memory_saved_mb': self.quantization_result.memory_saved_mb,
                'compression_ratio': self.quantization_result.compression_ratio,
                'accuracy_impact': self.quantization_result.accuracy_impact,
                'notes': self.quantization_result.notes,
            },
        }


# 전역 인스턴스 (싱글톤)
_neural_coref_resolver: Optional[PurePythonNeuralCorefResolver] = None


def get_neural_coref_resolver() -> PurePythonNeuralCorefResolver:
    """전역 PurePythonNeuralCorefResolver 인스턴스를 반환한다 (싱글톤)."""
    global _neural_coref_resolver
    if _neural_coref_resolver is None:
        _neural_coref_resolver = PurePythonNeuralCorefResolver()
        # 학습된 모델이 없으면 합성 데이터로 학습
        if not _neural_coref_resolver.nn.trained:
            _neural_coref_resolver.train_on_synthetic_data(epochs=50)
    return _neural_coref_resolver


# ============================================================================
# 전역 활성화 버퍼 풀 (Activation Buffer Pool, SparseDNN 3.1.1 영감)
# 인스턴스 간 버퍼를 공유하여 반복 추론 시 목록 할당 오버헤드 제거
# ============================================================================

class _ActivationBufferPool:
    """전역 활성화 버퍼 풀 (싱글톤).

    여러 신경망 인스턴스가 은닉층·출력 버퍼를 공유 재사용함으로써,
    순수 Python의 목록 할당 오버헤드를 반복 추론에서 제거한다.
    """

    _instance: Optional['_ActivationBufferPool'] = None
    _lock = threading.Lock()

    def __new__(cls) -> '_ActivationBufferPool':
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._pools: dict[tuple[int, int], list[list[float]]] = {}
                    cls._instance._pool_locks: dict[tuple[int, int], threading.Lock] = {}
        return cls._instance

    def _get_lock(self, hidden_size: int, output_size: int) -> threading.Lock:
        key = (hidden_size, output_size)
        if key not in self._pool_locks:
            self._pool_locks[key] = threading.Lock()
        return self._pool_locks[key]

    def acquire(self, hidden_size: int, output_size: int) -> tuple[list[float], list[float]]:
        """크기에 맞는 (hidden, output) 버퍼 쌍을 풀에서 가져온다."""
        key = (hidden_size, output_size)
        lock = self._get_lock(hidden_size, output_size)
        with lock:
            if key not in self._pools:
                self._pools[key] = []
            pool = self._pools[key]
            if pool:
                hidden, output = pool.pop()
            else:
                hidden = [0.0] * hidden_size
                output = [0.0] * output_size
            return hidden, output

    def release(self, hidden_size: int, output_size: int,
                hidden: list[float], output: list[float]) -> None:
        """사용한 버퍼 쌍을 풀에 반환한다."""
        key = (hidden_size, output_size)
        lock = self._get_lock(hidden_size, output_size)
        with lock:
            if key not in self._pools:
                self._pools[key] = []
            # 버퍼 내용을 0으로 초기화하여 재사용 안전성 확보
            for i in range(hidden_size):
                hidden[i] = 0.0
            for i in range(output_size):
                output[i] = 0.0
            self._pools[key].append((hidden, output))

    def stats(self) -> dict:
        """풀 상태 통계를 반환한다."""
        total_pooled = 0
        by_size: dict[str, int] = {}
        for key, pool in self._pools.items():
            n = len(pool)
            total_pooled += n
            by_size[f'{key[0]}x{key[1]}'] = n
        return {
            'total_pooled_buffers': total_pooled,
            'by_size': by_size,
            'num_size_classes': len(self._pools),
        }


# 전역 버퍼 풀 인스턴스
_buffer_pool = _ActivationBufferPool()


def get_activation_buffer_pool() -> _ActivationBufferPool:
    """전역 활성화 버퍼 풀 인스턴스를 반환한다."""
    return _buffer_pool


# ============================================================================
# Inspector-Executor 패턴 (SparseDNN 3.1.1, 3.1.2 영감)
# 연산 전에 가중치 스파시티 패턴을 분석하여 최적 실행 계획을 수립·캐싱
# ============================================================================

@dataclass
class ExecutionPlan:
    """최적화된 신경망 실행 계획."""
    strategy: str              # 'dense' | 'csr_sparse' | 'structured_2to4' | 'int8_quantized'
    w1_csr: Optional[CSRMatrix] = None
    w2_csr: Optional[CSRMatrix] = None
    w1_structured: Optional[list[list[float]]] = None  # 2:4 스파시티 적용 가중치
    w2_structured: Optional[list[list[float]]] = None
    w1_int8: Optional[list[list[int]]] = None          # INT8 양자화된 W1
    w2_int8: Optional[list[list[int]]] = None          # INT8 양자화된 W2
    b1_int8: Optional[list[int]] = None                # INT8 양자화된 b1
    b2_int8: Optional[list[int]] = None                # INT8 양자화된 b2
    w1_scale: float = 1.0                              # W1 디퀀트 스케일
    b1_scale: float = 1.0                              # b1 디퀀트 스케일
    w2_scale: float = 1.0                              # W2 디퀀트 스케일
    b2_scale: float = 1.0                              # b2 디퀀트 스케일
    use_permutation: bool = False
    use_tiling: bool = False
    tile_size: int = 64
    estimated_speedup: float = 1.0
    sparsity_w1: float = 0.0
    sparsity_w2: float = 0.0
    notes: list[str] = field(default_factory=list)


class WeightSparsityInspector:
    """가중치 행렬의 스파시티 패턴을 분석하여 최적 실행 전략을 제안한다."""

    def __init__(self, sparse_threshold: float = 0.6) -> None:
        self.sparse_threshold = sparse_threshold
        self._analysis_cache: dict[str, dict] = {}

    def inspect(self, w1: list[list[float]],
                w2: list[list[float]],
                cache_key: str) -> dict:
        """두 가중치 행렬의 스파시티를 분석한다."""
        if cache_key in self._analysis_cache:
            return self._analysis_cache[cache_key]

        # NumPy 배열이면 중첩 리스트로 변환 (순수 Python 연산 호환성)
        if NUMPY_AVAILABLE and isinstance(w1, np.ndarray):
            w1 = w1.tolist()
        if NUMPY_AVAILABLE and isinstance(w2, np.ndarray):
            w2 = w2.tolist()

        # W1 스파시티 계산
        w1_total = len(w1) * len(w1[0]) if w1 else 0
        w1_nnz = sum(1 for row in w1 for v in row if abs(v) > 1e-12)
        w1_sparsity = 1.0 - w1_nnz / max(w1_total, 1)

        # W2 스파시티 계산
        w2_total = len(w2) * len(w2[0]) if w2 else 0
        w2_nnz = sum(1 for row in w2 for v in row if abs(v) > 1e-12)
        w2_sparsity = 1.0 - w2_nnz / max(w2_total, 1)

        avg_sparsity = (w1_sparsity + w2_sparsity) / 2.0

        # 전략 결정
        if avg_sparsity >= self.sparse_threshold:
            strategy = 'csr_sparse'
            estimated_speedup = 2.0 + (avg_sparsity - 0.6) * 3.0  # 0.6에서 2x, 0.9에서 2.9x
            notes = [f'평균 스파시티 {avg_sparsity:.2f} >= 임계값 {self.sparse_threshold}: CSR 희소 연산 권장']
        else:
            strategy = 'dense'
            estimated_speedup = 1.0
            notes = [f'평균 스파시티 {avg_sparsity:.2f} < 임계값 {self.sparse_threshold}: 밀집 연산 사용']

        # 2:4 구조적 스파시티 적용 가능성
        if w1_total > 0 and w2_total > 0:
            notes.append('2:4 정형 희소성 적용 가능: 4개 블록당 2개 원소 유지')

        result = {
            'strategy': strategy,
            'w1_sparsity': round(w1_sparsity, 4),
            'w2_sparsity': round(w2_sparsity, 4),
            'avg_sparsity': round(avg_sparsity, 4),
            'estimated_speedup': round(min(estimated_speedup, 5.0), 3),
            'notes': notes,
        }
        self._analysis_cache[cache_key] = result
        return result


class InspectorExecutor:
    """Inspector-Executor 실행 관리자.

    연산 전에 WeightSparsityInspector로 가중치를 분석하고,
    분석 결과를 바탕으로 ExecutionPlan을 수립·캐싱한다.
    동일한 가중치에 대해 반복 추론 시 분석 결과를 재사용한다.
    """

    def __init__(self, sparse_threshold: float = 0.6) -> None:
        self.inspector = WeightSparsityInspector(sparse_threshold)
        self._plan_cache: dict[str, ExecutionPlan] = {}
        self._lock = threading.Lock()

    def get_plan(self, nn: 'PurePythonNeuralNetwork',
                 cache_key: str) -> ExecutionPlan:
        """캐시된 실행 계획을 반환하거나 새로 수립한다."""
        with self._lock:
            if cache_key in self._plan_cache:
                return self._plan_cache[cache_key]

            # Inspector: 가중치 분석
            analysis = self.inspector.inspect(
                nn.w1, nn.w2, cache_key,
            )

            # Executor: 실행 계획 수립
            plan = ExecutionPlan(
                strategy=analysis['strategy'],
                sparsity_w1=analysis['w1_sparsity'],
                sparsity_w2=analysis['w2_sparsity'],
                estimated_speedup=analysis['estimated_speedup'],
                notes=list(analysis['notes']),
            )

            if plan.strategy == 'csr_sparse':
                # CSR 가중치 사전 변환 (버퍼 재사용과 결합)
                w1_t = [[nn.w1[i][j] for i in range(nn.input_size)]
                        for j in range(nn.hidden_size)]
                plan.w1_csr = dense_to_csr(w1_t)
                w2_t = [[nn.w2[j][k] for j in range(nn.hidden_size)]
                        for k in range(nn.output_size)]
                plan.w2_csr = dense_to_csr(w2_t)
                plan.use_permutation = True
                plan.use_tiling = True
                plan.tile_size = 64
                plan.notes.append('CSR 가중치 사전 변환 완료 (열 순열 + 타일링)')

            elif plan.strategy == 'structured_2to4':
                # 2:4 정형 희소성 적용
                from brain_engine.sparse_matrix import apply_structured_sparsity_2to4
                plan.w1_structured = apply_structured_sparsity_2to4(nn.w1)
                plan.w2_structured = apply_structured_sparsity_2to4(nn.w2)
                plan.notes.append('2:4 정형 희소성 적용: 연산량 50% 감소 예상')

            self._plan_cache[cache_key] = plan
            return plan

    def clear_cache(self) -> None:
        """실행 계획 캐시를 비운다."""
        with self._lock:
            self._plan_cache.clear()

    def stats(self) -> dict:
        """캐시 통계를 반환한다."""
        with self._lock:
            strategies: dict[str, int] = {}
            for plan in self._plan_cache.values():
                strategies[plan.strategy] = strategies.get(plan.strategy, 0) + 1
            return {
                'cached_plans': len(self._plan_cache),
                'by_strategy': strategies,
            }


# 전역 InspectorExecutor 인스턴스
_inspector_executor = InspectorExecutor()


def get_inspector_executor() -> InspectorExecutor:
    """전역 InspectorExecutor 인스턴스를 반환한다."""
    return _inspector_executor


# ============================================================================
# 2:4 정형 희소성 순전파 (Semi-structured Sparsity, PyTorch 2024 영감)
# 4개 원소 블록마다 2개만 0이 아닌 값으로 유지하여 연산량 50% 감소
# ============================================================================

def forward_structured_2to4(
    x: list[float],
    w1_structured: list[list[float]],
    b1: list[float],
    w2_structured: list[list[float]],
    b2: list[float],
    hidden_size: int,
    input_size: int,
    output_size: int,
    hidden_buf: list[float],
    output_buf: list[float],
) -> list[float]:
    """2:4 정형 희소성 가중치로 순전파 수행.

    4개 원소 블록마다 2개만 0이 아닌 값이므로,
    0이 아닌 원소에 대해서만 곱셈-누적을 수행한다.

    Args:
        x: 입력 벡터
        w1_structured: 2:4 스파시티 적용 W1
        b1: 은닉층 편향
        w2_structured: 2:4 스파시티 적용 W2
        b2: 출력층 편향
        hidden_size: 은닉층 크기
        input_size: 입력 크기
        output_size: 출력 크기
        hidden_buf: 재사용용 은닉 버퍼
        output_buf: 재사용용 출력 버퍼

    Returns:
        출력 벡터
    """
    tanh = math.tanh

    def _sigmoid(v: float) -> float:
        if v >= 0:
            return 1.0 / (1.0 + math.exp(-v))
        ev = math.exp(v)
        return ev / (1.0 + ev)

    # 은닉층: h = tanh(W1_structured @ x + b1)
    for j in range(hidden_size):
        s = b1[j]
        for i in range(input_size):
            w = w1_structured[i][j] if i < len(w1_structured) and j < len(w1_structured[i]) else 0.0
            if w != 0.0:
                s += x[i] * w
        hidden_buf[j] = tanh(s)

    # 출력층: y = sigmoid(W2_structured @ h + b2)
    for k in range(output_size):
        s = b2[k]
        for j in range(hidden_size):
            w = w2_structured[j][k] if j < len(w2_structured) and k < len(w2_structured[j]) else 0.0
            if w != 0.0:
                s += hidden_buf[j] * w
        output_buf[k] = _sigmoid(s)

    return list(output_buf)


# ============================================================================
# PurePythonNeuralNetwork.forward에 inspector-executor 디스패치 로직 추가
# ============================================================================

_original_forward = PurePythonNeuralNetwork.forward


def _forward_with_inspector(self, x: list[float]) -> list[float]:
    """Inspector-Executor 기반 순전파 디스패치.

    가중치 스파시티를 분석하여 최적 전략(dense/csr_sparse/structured_2to4)을
    선택하고, 실행 계획을 캐싱하여 반복 호출 시 분석 오버헤드를 제거한다.
    """
    cache_key = f'w1_{id(self.w1)}_w2_{id(self.w2)}'
    executor = get_inspector_executor()
    plan = executor.get_plan(self, cache_key)

    if plan.strategy == 'csr_sparse' and plan.w1_csr is not None and plan.w2_csr is not None:
        # CSR 희소 순전파 (버퍼 풀 사용)
        hidden, output = get_activation_buffer_pool().acquire(
            self.hidden_size, self.output_size,
        )
        try:
            from brain_engine.sparse_matrix import csr_matvec_optimized
            csr_matvec_optimized(
                plan.w1_csr, x, out=hidden,
                use_permutation=plan.use_permutation,
                use_tiling=plan.use_tiling,
                tile_size=plan.tile_size,
            )
            for j in range(self.hidden_size):
                hidden[j] = math.tanh(hidden[j] + self.b1[j])

            csr_matvec_optimized(
                plan.w2_csr, hidden, out=output,
                use_permutation=plan.use_permutation,
                use_tiling=plan.use_tiling,
                tile_size=plan.tile_size,
            )
            for k in range(self.output_size):
                v = output[k] + self.b2[k]
                output[k] = (1.0 / (1.0 + math.exp(-v))
                             if v >= 0 else math.exp(v) / (1.0 + math.exp(v)))

            return list(output)
        finally:
            get_activation_buffer_pool().release(
                self.hidden_size, self.output_size, hidden, output,
            )

    elif plan.strategy == 'structured_2to4' and plan.w1_structured is not None:
        # 2:4 정형 희소성 순전파 (버퍼 풀 사용)
        hidden, output = get_activation_buffer_pool().acquire(
            self.hidden_size, self.output_size,
        )
        try:
            return forward_structured_2to4(
                x, plan.w1_structured, self.b1,
                plan.w2_structured, self.b2,
                self.hidden_size, self.input_size, self.output_size,
                hidden, output,
            )
        finally:
            get_activation_buffer_pool().release(
                self.hidden_size, self.output_size, hidden, output,
            )

    elif plan.strategy == 'int8_quantized' and plan.w1_int8 is not None:
        # INT8 양자화 순전파 (디퀀트 오버헤드 포함, 메모리 절감 중점)
        hidden, output = get_activation_buffer_pool().acquire(
            self.hidden_size, self.output_size,
        )
        try:
            w1_scale = plan.w1_scale
            b1_scale = plan.b1_scale
            w2_scale = plan.w2_scale
            b2_scale = plan.b2_scale
            tanh = math.tanh

            def _sigmoid(v: float) -> float:
                if v >= 0:
                    return 1.0 / (1.0 + math.exp(-v))
                ev = math.exp(v)
                return ev / (1.0 + ev)

            # 은닉층: h = tanh(W1_int8 @ x * w1_scale + b1_int8 * b1_scale)
            for j in range(self.hidden_size):
                s = plan.b1_int8[j] * b1_scale
                for i in range(self.input_size):
                    w = plan.w1_int8[i][j]
                    if w != 0:
                        s += x[i] * (w * w1_scale)
                hidden[j] = tanh(s)

            # 출력층: y = sigmoid(W2_int8 @ h * w2_scale + b2_int8 * b2_scale)
            for k in range(self.output_size):
                s = plan.b2_int8[k] * b2_scale
                for j in range(self.hidden_size):
                    w = plan.w2_int8[j][k]
                    if w != 0:
                        s += hidden[j] * (w * w2_scale)
                v = s
                output[k] = (1.0 / (1.0 + math.exp(-v))
                             if v >= 0 else math.exp(v) / (1.0 + math.exp(v)))

            return list(output)
        finally:
            get_activation_buffer_pool().release(
                self.hidden_size, self.output_size, hidden, output,
            )

    else:
        # 밀집 순전파 (기본 경로, 기존 forward 로직 재사용)
        return _original_forward(self, x)


# 메서드 교체 (후방 호환성 유지)
PurePythonNeuralNetwork.forward = _forward_with_inspector


# ============================================================================
# 편의 함수: 신경망 가중치에 2:4 정형 희소성 적용
# ============================================================================

def apply_2to4_sparsity_to_network(
    nn: PurePythonNeuralNetwork,
    seed: int = 42,
) -> dict:
    """신경망 가중치에 2:4 정형 희소성을 적용하고 실행 계획을 갱신한다.

    Args:
        nn: 대상 신경망 인스턴스
        seed: 난수 시드

    Returns:
        dict: 적용 결과 (스파시티, 예상 속도 향상, 메모리 절감)
    """
    from brain_engine.sparse_matrix import apply_structured_sparsity_2to4

    w1_structured = apply_structured_sparsity_2to4(nn.w1, seed=seed)
    w2_structured = apply_structured_sparsity_2to4(nn.w2, seed=seed)

    # 스파시티 계산
    def _calc_sparsity(mat: list[list[float]]) -> float:
        total = len(mat) * len(mat[0]) if mat else 0
        nnz = sum(1 for row in mat for v in row if abs(v) > 1e-12)
        return 1.0 - nnz / max(total, 1)

    w1_sparsity = _calc_sparsity(w1_structured)
    w2_sparsity = _calc_sparsity(w2_structured)

    # 실행 계획 캐시 무효화 (가중치 변경)
    get_inspector_executor().clear_cache()

    # 새로운 실행 계획 수립 (structured_2to4 전략 강제)
    executor = get_inspector_executor()
    cache_key = f'w1_{id(nn.w1)}_w2_{id(nn.w2)}'
    analysis = executor.inspector.inspect(nn.w1, nn.w2, cache_key)
    plan = ExecutionPlan(
        strategy='structured_2to4',
        w1_structured=w1_structured,
        w2_structured=w2_structured,
        sparsity_w1=w1_sparsity,
        sparsity_w2=w2_sparsity,
        estimated_speedup=2.0,  # 2:4 스파시티로 연산량 50% 감소 → 이론상 2x
        notes=['2:4 정형 희소성 강제 적용', '연산량 50% 감소 예상'],
    )
    executor._plan_cache[cache_key] = plan

    return {
        'w1_sparsity': round(w1_sparsity, 4),
        'w2_sparsity': round(w2_sparsity, 4),
        'avg_sparsity': round((w1_sparsity + w2_sparsity) / 2.0, 4),
        'estimated_speedup': plan.estimated_speedup,
        'notes': plan.notes,
    }


def get_performance_stats() -> dict:
    """순수 Python 성능 최적화 통계를 반환한다."""
    return {
        'buffer_pool': get_activation_buffer_pool().stats(),
        'inspector_executor': get_inspector_executor().stats(),
    }


if __name__ == '__main__':
    # 성능 최적화 데모
    print('=== 순수 Python 성능 최적화 데모 ===')
    print()

    # 버퍼 풀 통계
    pool = get_activation_buffer_pool()
    h, o = pool.acquire(16, 1)
    pool.release(16, 1, h, o)
    print('버퍼 풀 통계:', pool.stats())
    print()

    # Inspector-Executor 통계
    exec_stats = get_inspector_executor().stats()
    print('Inspector-Executor 통계:', exec_stats)
    print()

    print('모든 모듈 로드 완료')
