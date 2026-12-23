"""Init: 모든 초기화의 공통 바탕.

- 직접 만드는 초기화도 이걸 상속해요.
- 꼭 써야 하는 것:
  `__call__[*S](self, shape: Shape[*S], *, fan_in: int, fan_out: int, dtype: DType)`
  `-> Tensor[DT, *S]`
- 옵션은 생성자에서 `*` 뒤 키워드로만 받아요. 타입을 달고, **kwargs 는 쓰지 않아요.
- repr 은 옵션을 다 보여줘요: `He(gain=1.414, fan='in', dist='normal')`.
  모델 트리 출력에 그대로 나와요.

아직 구현 전이에요. 같이 써요.
"""
