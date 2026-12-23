"""Softmax: 축 K 를 따라 exp 를 정규화해 합이 1 이 되게. y = exp(x - max) / Σ_k exp(x - max)

- 부르는 법: method `x.softmax(K)` / `x.softmax(-1)`
- shape: 그대로
- 축 고르기: K 는 텐서의 `axes` 에서 이름으로 찾아요. 같은 이름이 두 번이면 오류
  (어텐션 점수 (B, N, T, T) 의 `softmax(T)`), 위치(`-1`)는 허용
- 미분: 합성 연산: max, sub, exp, sum, div 로 쓰고 backward 는 쓰지 않아요.
  엔진이 안쪽 연산을 따라 미분해요. max 를 빼는 건 넘침을 막으려는 것 (max 쪽은 detach)
- 단계: 2단계 (GPT-2). MNIST 는 cross_entropy 가 안에서 따로 계산해요

아직 구현 전이에요. forward 는 같이 써요.
"""
