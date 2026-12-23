"""Affine: x @ W + b. 파라미터 없는 Fn 이라 W, b 도 인자로 받아요. Linear 가 불러요.

- forward[B, I, O](x: Tensor[f32, B, I], W: Tensor[f32, I, O], b: Tensor[f32, O]) -> Tensor[f32, B,
  O]
- backward 를 직접 써요: (g @ Wᵀ, xᵀ @ g, g.sum(B)) 를 x, W, b 순서로
- 엔진이 W, b 의 기울기를 부른 레이어의 속성 경로(`fc1.W`, `fc1.b`)에 붙여 줘요

아직 구현 전이에요. 같이 써요.
"""
