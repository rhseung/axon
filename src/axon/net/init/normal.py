"""Normal: fan 과 상관없이 고정된 표준편차로 뽑아요. Embedding, Transformer 계열에서 써요.

- 생성: `Normal(*, mean: float = 0.0, std: float = 0.02, truncate: float | None = None)`
- N(mean, std²)
- truncate=2.0 이면 mean ± 2·std 밖은 다시 뽑아요 (잘린 정규분포).
- fan_in, fan_out 은 받지만 쓰지 않아요.

아직 구현 전이에요. 같이 써요.
"""
