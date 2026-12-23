"""MatMul: 행렬곱. y[..., m, n] = Σ_k a[..., m, k] · b[..., k, n]

- 부르는 법: operator `a @ b`
- shape: a: (..., M, K), b: (..., K, N) → y: (..., M, N). 앞쪽 배치 축은 이름으로 broadcast.
  안쪽 축(K)은 크기뿐 아니라 이름도 같아야 해요. 다르면 오류
- 미분: ga = g @ bᵀ, gb = aᵀ @ g (마지막 두 축을 바꾼 전치)
- 단계: 1단계 (MNIST)

아직 구현 전이에요. forward / backward 는 같이 써요.
"""
