"""Reshape: 원소 순서는 그대로 두고 shape 만 바꿔요 (멀티헤드에서 C → H, D 쪼개기)

- 부르는 법: method `x.reshape(B, T, N, K)` (축 객체를 넘겨요)
- shape: 원소 수가 같아야 해요. 넘긴 축이 그대로 결과의 축 이름이 돼요 (`ax check` 가 이걸로
  추론해요)
- 미분: gx = g.reshape(x 의 shape)
- 단계: 2단계 (GPT-2)

아직 구현 전이에요. forward / backward 는 같이 써요.
"""
