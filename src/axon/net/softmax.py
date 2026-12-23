"""Softmax: 마지막 축을 따라 softmax.

- forward[*S, K](x: Tensor[f32, *S, K]) -> Tensor[f32, *S, K]
- 같은 이름 축이 두 번일 수 있어서(어텐션 점수 (B, N, T, T)) 위치로 골라요

아직 구현 전이에요. 같이 써요.
"""
