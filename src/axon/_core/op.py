"""Op: 프리미티브의 바탕. `class Exp[*S](Op[Tensor[f32, *S], Tensor[f32, *S]])`.

- 손으로 쓰는 건 `_core/ops/` 의 Op 클래스뿐이에요. 칸, Tensor 메서드, probe 는 gen_prims.py 가
  만들어요.
- 부를 때마다 인스턴스가 새로 생겨 그게 그래프 노드가 돼요. backward 에 쓸 값은 타입 있는 필드로
  저장해요.
- backward 는 forward 인자 순서대로 기울기 하나씩을 튜플로. 상수 인자 자리는 None.
  backward 를 안 쓰면 합성 연산이라 엔진이 안쪽 연산을 따라 미분해요 (mean, var).
- 출력 dtype 이 bool 이나 정수면 엔진이 자동으로 상수로 다뤄요.
- backward 도 Tensor 연산으로 써요 (2계 미분이 그대로 되게).

노드 기록은 아직 구현 전이에요 (자동미분 엔진 단계).
"""

from abc import ABC, abstractmethod


class Op[*In, Out](ABC):
    """입력 타입들과 출력 타입을 적으면, backward 의 기울기 개수와 shape 를 ty 가 맞춰 봐요."""

    def __call__(self, *xs: *In) -> Out:
        return self.forward(*xs)

    @abstractmethod
    def forward(self, *xs: *In) -> Out: ...

    def backward(self, g: Out, /) -> tuple[*In]:
        raise NotImplementedError(f"{type(self).__name__} 에는 backward 가 없어요")
