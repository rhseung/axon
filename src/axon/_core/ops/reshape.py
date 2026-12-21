"""Reshape: 원소 순서는 그대로 두고 shape 만 바꿔요 (멀티헤드에서 C → H, D 쪼개기)

- 부르는 법: method `x.reshape(...)`
- shape: 원소 수가 같아야 해요. 결과 shape 은 받는 줄의 힌트로 붙여요
- 미분: gx = g.reshape(x 의 shape)
- 단계: 2단계 (GPT-2)

아직 구현 전이에요. forward / backward 는 같이 써요.
"""
