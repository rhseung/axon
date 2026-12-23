"""Identity: 값을 그대로 돌려줘요. inspect 로 Fn 출력이 아닌 중간값을 기록할 때 끼워요.

- forward[*S, D: DType](x: Tensor[D, *S]) -> Tensor[D, *S]
- 예: `x = self.resid(x + self.attn(self.ln1(x)))` 후 `acts[blk.resid].out`

아직 구현 전이에요. 같이 써요.
"""
