"""Linear: 선형 레이어 `Linear[I, O]`.

- 생성: `Linear[I, O](*, init: Init = init.He(), bias: bool = True, bias_init: Init = init.Zeros())`
- 속성: W (I, O), b (O,), affine = Affine()
- forward[B](x: Tensor[f32, B, I]) -> Tensor[f32, B, O]: self.affine(x, self.W, self.b)

아직 구현 전이에요. 같이 써요.
"""
