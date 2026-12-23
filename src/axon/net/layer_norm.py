"""LayerNorm: 마지막 축 C 를 정규화하고 scale, shift `LayerNorm[C]`.

- 생성: `LayerNorm[C](*, eps: float)` (eps 기본값은 구현하면서 정해요). scale 은 Ones, shift 는
  Zeros
- forward[*S](x: Tensor[f32, *S, C]) -> Tensor[f32, *S, C]
- 단계: 2단계 (GPT-2)

아직 구현 전이에요. 같이 써요.
"""
