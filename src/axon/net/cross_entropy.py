"""CrossEntropy: 로짓과 정답 번호로 평균 교차 엔트로피.

- forward[B, K](z: Tensor[f32, B, K], y: Tensor[i64, B]) -> Tensor[f32]
- 프리미티브 cross_entropy 를 불러요 (backward = softmax - onehot, 라벨 y 자리는 None)

아직 구현 전이에요. 같이 써요.
"""
