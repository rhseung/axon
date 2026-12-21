"""Where: cond 가 참인 자리는 a, 거짓인 자리는 b (causal mask)

- 부르는 법: method `cond.where(a, b)`
- shape: cond, a, b 를 축 이름으로 broadcast
- 미분: ga = g · cond, gb = g · (not cond). cond 쪽은 미분 안 함
- 단계: 2단계 (GPT-2)

아직 구현 전이에요. forward / backward 는 같이 써요.
"""
