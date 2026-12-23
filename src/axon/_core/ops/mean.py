"""Mean: 축 K 를 따라 평균. y = (Σ_k x) / n_K

- 부르는 법: method `x.mean(K)`
- shape: sum 과 같아요
- 축 고르기: K 는 텐서의 `axes` 에서 이름으로 찾아요. 같은 이름이 두 번이면 오류("위치로 골라
  주세요"), 위치(`-1`)는 허용
- 미분: 합성 연산: x.sum(K) / n 으로 쓰고 backward 는 쓰지 않아요.
  엔진이 안쪽 sum, div 를 따라 미분해요 → gx = g / n
- 단계: 1단계 (MNIST)

아직 구현 전이에요. forward / backward 는 같이 써요.
"""
