"""Add: 원소별 덧셈. y = a + b

- 부르는 법: operator `a + b`
- shape: a, b 는 축 이름으로 broadcast. y 는 맞춘 shape
- 미분: ∂y/∂a = 1, ∂y/∂b = 1 → ga = g, gb = g (늘어난 축은 엔진이 합쳐요)
- 단계: 1단계 (MNIST)

아직 구현 전이에요. forward / backward 는 같이 써요.
"""
