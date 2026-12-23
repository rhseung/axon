"""Adam: 기울기의 1차(m), 2차(v) 이동평균으로 스텝을 맞춰요.

- 생성: `Adam(*, lr: float | Schedule, clip: float | None = None, ...)` (betas, eps 같은 나머지
  옵션과 기본값은 구현하면서 정해요)
- 부르는 법: `model.update(adam(grads))`
- m, v 는 첫 호출 때 기울기 트리 경로(`fc1.W`)마다 만들어요

아직 구현 전이에요. 같이 써요.
"""
