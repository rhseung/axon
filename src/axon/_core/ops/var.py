"""Var: 축 K 를 따라 분산. y = mean((x - mean(x))²). LayerNorm

- 부르는 법: method `x.var(K)`
- shape: sum 과 같아요
- 미분: 합성 연산(제안): mean, sub, mul 로 쓰고 backward 는 쓰지 않아요
- 단계: 2단계 (GPT-2)

아직 구현 전이에요. forward / backward 는 같이 써요.
"""
