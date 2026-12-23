"""ReLU: max(x, 0).

- forward[*S](x: Tensor[f32, *S]) -> Tensor[f32, *S]: x * (x > 0)
- backward 는 쓰지 않아요 (안쪽 연산으로 미분)

아직 구현 전이에요. 같이 써요.
"""
