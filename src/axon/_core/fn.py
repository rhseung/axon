"""Fn: 모델·레이어의 바탕.

- 축은 타입 매개변수, 설정은 생성자 인자: `GPT2[768, 12](layers=12)`, `net.Linear[C, F]()`.
- forward 는 꼭 써요. `forward[B, T](self, x: Tensor[f32, B, T, C]) -> Tensor[f32, B, T, C]`.
- 호출하면 입력·출력의 dtype 과 shape 를 타입 힌트와 맞춰 봐요. shape 가 틀리면 ShapeError,
  dtype 이 틀리면 TypeError.
- 힌트에는 축 이름만 써요. 축 계산은 매개변수의 기본값으로: `forward[B, T, U = T // 2]`.
- backward 는 선택이에요. 오버라이드하면 노드 하나로 기록되고, 안 하면 안쪽 연산으로 미분해요.
- 모드는 컨텍스트 매니저(`with model.train():`), 파라미터 갱신은 `model.update(...)`.
  update 는 끝에서 새 파라미터로 `backend.compute` 를 불러요
  (MLX 가 미룬 계산이 스텝마다 쌓이지 않게).

크기 묶기와 호출 검사만 있어요. 파라미터 트리, train, update, backward 는 아직 구현 전이에요.
"""

from collections.abc import Mapping
from types import FunctionType, GenericAlias
from typing import ClassVar, Protocol, Self, TypeVar, TypeVarTuple, cast

from axon._core.binding import Binding, Param, Slot
from axon._core.dtype import DType
from axon._core.shape import ShapeError


class HasForward[F](Protocol):
    @property
    def forward(self) -> F: ...


class Fn:
    _axes: ClassVar[Binding] = Binding({})  # 클래스 축에 묶인 크기. 크기를 준 클래스마다 달라요
    _sized: ClassVar[dict[tuple[type[Fn], str], type[Fn]]] = {}

    def __class_getitem__(
        cls, sizes: Slot | Param | tuple[Slot | Param, ...]
    ) -> type[Fn] | GenericAlias:
        """`MLP[784, 256]`: 축에 크기가 묶인 하위 클래스 `MLP[D=784, H=256]`."""
        sizes = sizes if isinstance(sizes, tuple) else (sizes,)
        params = [p for p in cls.__type_params__ if isinstance(p, TypeVar)]
        if len(sizes) > len(params):
            raise ShapeError(f"{cls.__name__} 의 축은 {len(params)}개인데 {len(sizes)}개를 줬어요")
        slots: list[Slot] = []
        for size in sizes:
            if isinstance(size, (TypeVar, TypeVarTuple)):
                return GenericAlias(cls, sizes)  # class Wide[C](Linear[C, C])
            if not isinstance(size, int) and not (
                isinstance(size, type) and issubclass(size, DType)
            ):
                raise TypeError(f"{cls.__name__}[...] 에는 정수 크기를 넣어 주세요: {size!r}")
            slots.append(size)

        if missing := [p.__name__ for p in params[len(sizes) :] if p.evaluate_default is None]:
            raise ShapeError(f"{cls.__name__} 에 {', '.join(missing)} 축의 크기가 없어요")

        axes = Binding({p: (size,) for p, size in zip(params, slots, strict=False)})
        axes.fill(params)
        values = [axes.found[p][0] for p in params]
        title = ", ".join(v.__name__ if isinstance(v, type) else str(v) for v in values)
        key = (cls, f"{cls.__name__}[{title}]")  # "MLP[D=784, H=256]"
        if key not in Fn._sized:
            Fn._sized[key] = _bind_class(*key, axes)
        return Fn._sized[key]

    def __new__(cls, *args: object, **kwargs: object) -> Self:
        if params := cls.__type_params__:
            names = ", ".join(p.__name__ for p in params)
            raise ShapeError(f"축의 크기를 먼저 주세요: {cls.__name__}[{names}](...)")
        return super().__new__(cls)

    @property
    def __call__[F](self: HasForward[F]) -> F:
        """부르는 쪽에서는 forward 와 타입이 같아요. 그래서 `model(x)` 의 shape 를 ty 가 알아요."""
        return cast(F, cast(Fn, self)._run)

    def _run(self, *args: object, **kwargs: object) -> object:
        cls = type(self)
        forward = cast("HasForward[FunctionType]", cls).forward
        hints = _hints(forward)
        names = forward.__code__.co_varnames[1 : forward.__code__.co_argcount]

        axes = Binding(cls._axes.found)
        for name, x in (*zip(names, args, strict=False), *kwargs.items()):
            axes.match(hints.get(name), x, f"{cls.__name__} 입력 {name}")
        axes.fill(forward.__type_params__)

        named = [axes.attach(hints.get(n), x) for n, x in zip(names, args, strict=False)]
        kwargs = {name: axes.attach(hints.get(name), x) for name, x in kwargs.items()}
        out = axes.into(forward)(self, *named, *args[len(names) :], **kwargs)

        axes.match(hints.get("return"), out, f"{cls.__name__} 출력")
        return axes.attach(hints.get("return"), out)


def _bind_class(cls: type[Fn], name: str, axes: Binding) -> type[Fn]:
    body: dict[str, object] = {
        key: axes.into(value)
        for key, value in vars(cls).items()
        if isinstance(value, FunctionType) and key != "__annotate_func__"
    }
    # class Wide[C](Linear[C, C]) 면 Linear 의 메서드도 크기가 묶인 Linear[C=8, C=8] 에서 찾게 해요
    parents = [
        base.__origin__[*(axes.found[a][0] if a in axes.found else a for a in base.__args__)]
        for base in vars(cls).get("__orig_bases__", ())
        if isinstance(base, GenericAlias) and issubclass(base.__origin__, Fn)
    ]
    found = axes.found
    for parent in parents:
        found = parent._axes.found | found
    body |= {"__module__": cls.__module__, "__doc__": cls.__doc__, "_axes": Binding(found)}
    return cast("type[Fn]", type(name, (cls, *parents), body))


def _hints(forward: FunctionType) -> Mapping[str, object]:
    try:
        return forward.__annotations__  # 처음 한 번만 계산되고 함수에 남아요
    except TypeError as e:
        raise ShapeError(
            f"{forward.__qualname__} 의 힌트를 읽을 수 없어요 ({e}). 힌트에는 축 이름만 쓰고, "
            "계산은 forward[B, T, U = T // 2] 처럼 기본값으로 옮겨 주세요"
        ) from e
