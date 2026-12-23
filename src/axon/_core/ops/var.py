"""Var: 축 K 를 따라 분산. y = mean((x - mean(x))²). LayerNorm

- 부르는 법: method `x.var(K)`
- shape: sum 과 같아요
- 축 고르기: K 는 텐서의 `axes` 에서 이름으로 찾아요. 같은 이름이 두 번이면 오류("위치로 골라
  주세요"), 위치(`-1`)는 허용
- 미분: 합성 연산: mean, sub, mul 로 쓰고 backward 는 쓰지 않아요
- 단계: 2단계 (GPT-2)

아직 구현 전이에요. forward / backward 는 같이 써요.
"""
