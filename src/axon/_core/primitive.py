"""Primitive: 연산 하나의 빈 칸."""

from typing import Any

from axon._core.op import Op


class Primitive:
    """Tensor 는 이 칸만 부르고, 구현은 `ops/__init__.py` 가 끼워요.

    `a + b` 는 Tensor 에 있고 `Add` 는 Tensor 를 써서, 서로 import 하면 원이 돼요. 그래서
    tensor.py 에는 칸만 두고, Tensor 를 다 만든 다음에 Op 클래스를 끼워요.
    """

    op: type[Op[*tuple[Any, ...], Any]]

    def __call__(self, *xs: Any) -> Any:
        return self.op().forward(*xs)  # 부를 때마다 새 인스턴스. 나중에 그래프 노드가 돼요
