"""Sum: 축 K 를 따라 더해서 없애요. y = Σ_k x[..., k, ...]

- 부르는 법: method `x.sum(K)` / `x.sum(K, keep=True)`
- shape: (B, K) 를 K 로 줄이면 (B,). keep=True 면 (B, One)
- 축 고르기: K 는 텐서의 `axes` 에서 이름으로 찾아요. 같은 이름이 두 번이면 오류("위치로 골라
  주세요"), 위치(`-1`)는 허용
- 미분: gx = g 를 K 축으로 다시 늘린 것 (모든 원소의 기울기가 g)
- 단계: 1단계 (MNIST)

아직 구현 전이에요. forward / backward 는 같이 써요.
"""
