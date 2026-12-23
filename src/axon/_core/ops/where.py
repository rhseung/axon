"""Where: cond 가 참인 자리는 x, 거짓인 자리는 other 를 골라요 (ReLU, causal mask).

- 부르는 법: method `x.where(cond, other)`
- shape: x, cond, other 를 축 이름으로 broadcast. cond 는 bool
- 미분: gx = g · cond, gother = g · (not cond). cond 는 bool 이라 자동으로 상수
- 단계: 1단계 (MNIST), causal mask 에도 써요

아직 구현 전이에요. forward / backward 는 같이 써요.
"""
