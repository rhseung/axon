"""Softmax: 마지막 축을 따라 softmax.

- forward[*S, K](x: Tensor[f32, *S, K]) -> Tensor[f32, *S, K]
- 축을 이름으로 고르려면 Tensor 메서드 `x.softmax(S)` 를 써요 (어텐션 점수 (B, N, T, S))

아직 구현 전이에요. 같이 써요.
"""
