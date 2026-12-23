"""Split: 축 K 를 정해진 크기들로 잘라 여러 텐서로 (QKV 나누기)

- 부르는 법: method `x.split(K, sizes)`
- shape: 크기들의 합이 K 크기와 같아야 해요
- 미분: gx = 각 조각의 g 를 K 축으로 이어 붙인 것
- 단계: 2단계 (GPT-2)

아직 구현 전이에요. forward / backward 는 같이 써요.
"""
