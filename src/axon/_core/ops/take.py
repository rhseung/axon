"""Take: 축 V 에서 idx 가 가리키는 행들을 골라요 (Embedding 조회)

- 부르는 법: method `w.take(idx, V)`
- shape: w: (V, C), idx: (B, T) i64 → (B, T, C)
- 미분: gw = 0 행렬에 g 를 idx 자리마다 더해 넣은 것 (같은 idx 가 여러 번이면 합).
  idx 쪽은 미분 안 함
- 단계: 2단계 (GPT-2)

아직 구현 전이에요. forward / backward 는 같이 써요.
"""
