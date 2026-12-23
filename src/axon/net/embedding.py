"""Embedding: 토큰 번호 → 벡터 `Embedding[V, C]`.

- 생성: `Embedding[V, C](*, init: Init)` (예: `init=init.Normal(std=0.02, truncate=2.0)`, 기본값은
  구현하면서 정해요)
- forward[B, T](idx: Tensor[i64, B, T]) -> Tensor[f32, B, T, C]: W.take(idx, V)
- 단계: 2단계 (GPT-2)

아직 구현 전이에요. 같이 써요.
"""
