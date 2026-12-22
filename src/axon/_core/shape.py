"""Axis, Shape.

- 축은 Fn 클래스의 타입 매개변수예요: `class MLP[C, F = 4 * C](ax.Fn)`.
- `MLP[768]` 처럼 크기를 주면 축이 크기를 가진 하위 클래스가 만들어져요 (같은 크기면 같은 클래스).
- 파생 축(`F = 4 * C`, `K = C // N`)은 클래스 머리의 기본값으로 계산해요.
  나누어떨어지지 않으면 ShapeError.
- `forward[B, T]` 의 축은 호출할 때 입력 shape 에서 정해져요.
- Shape 는 tuple 하위 클래스. `shape[0]`, `shape[T]` 둘 다 되고, 원소 수는 `shape.size`.

아직 구현 전이에요. 같이 써요.
"""
