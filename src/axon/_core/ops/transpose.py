"""Transpose: 두 축의 자리를 바꿔요 (멀티헤드에서 T 와 H)

- 부르는 법: method `x.transpose(A, B)`
- shape: (B, T, H, D).transpose(T, H) → (B, H, T, D). 두 축은 `x.shape` 에서 이름으로 찾고, 이름도
  같이 맞바꿔요
- 미분: gx = g.transpose(같은 두 축)
- 단계: 2단계 (GPT-2)

아직 구현 전이에요. forward / backward 는 같이 써요.
"""
