"""Dropout: 학습 모드에서만 p 확률로 0 으로 만들고 1/(1-p) 배.

- 생성: 문서 표기는 `Dropout(p)`. 설정은 `*` 뒤 키워드라는 규칙과 맞출지(`Dropout(p=0.1)`)
  구현하면서 정해요
- `with model.train():` 안에서만 켜져요. 난수는 `ax.seed` 스코프에서
- forward[*S](x: Tensor[f32, *S]) -> Tensor[f32, *S]

아직 구현 전이에요. 같이 써요.
"""
