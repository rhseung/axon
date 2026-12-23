"""AdamW: Adam + 떼어낸 weight decay (θ ← θ - lr·wd·θ).

- 생성: `AdamW(*, lr: float | Schedule, wd: float, no_decay: tuple[object, ...] = (), clip: float |
  None = None, ...)` (betas, eps 와 기본값은 구현하면서 정해요)
- 부르는 법: `model.update(opt(grads, model))` (decay 에 θ 가 필요해서 model 도 받아요)
- 1차원 텐서(bias, norm)는 기본으로 decay 에서 빠지고, 더 뺄 건 `no_decay=(model.tok,)` 처럼 객체로

아직 구현 전이에요. 같이 써요.
"""
