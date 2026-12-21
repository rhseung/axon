"""Mean: 축 K 를 따라 평균. y = (Σ_k x) / n_K

- 부르는 법: method `x.mean(K)`
- shape: sum 과 같아요
- 미분: 합성 연산(제안): x.sum(K) / n 으로 쓰고 backward 는 쓰지 않아요.
  엔진이 안쪽 sum, div 를 따라 미분해요 → gx = g / n
- 단계: 1단계 (MNIST)

아직 구현 전이에요. forward / backward 는 같이 써요.
"""
