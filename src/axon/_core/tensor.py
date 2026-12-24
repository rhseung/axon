"""Tensor 와 연산자 dunder. 프리미티브 칸·메서드는 scripts/gen_prims.py 가 생성 영역에 써요.

- 타입: `Tensor[DT, *S]`. dtype 이 첫 인자, 나머지가 축 (`Tensor[f32, B, T, C]`).
- 축 이름은 `x.shape` 에 있어요: 축마다 Axis(이름 붙은 정수), 이름 없는 원본 데이터는 int.
  `x.sum(T)` 는 여기서 이름으로 위치를 찾아요 (축과 shape 규칙은 shape.py).
- 출력은 `Tensor[f32, B=32, D=784]` 다음 줄에 값.
- 불변이에요. `+=` 같은 제자리 연산은 막아요.
- 연산자: `+ - * / ** @`, 단항 `-`, 비교 `== != < <= > >=` 는 원소별 bool 마스크.
  전체 비교는 `x.equal(y)`, `x.allclose(y)` -> bool. Tensor 는 해시가 안 돼요.
- `bool(t)`, `if t:` 는 원소가 하나일 때만. 스칼라 결과는 0차원 Tensor, Python 값은 `.item()`
  으로만.
- Python 숫자는 들어오자마자 약한 0차원 Tensor 가 돼요. 그래서 프리미티브는 Tensor 끼리만 구현해요.
- NumPy 와 바로 섞으면 오류 (`__array_ufunc__ = None`). 주고받기는
  `Tensor.from_numpy(a, f32)` / `t.to_numpy()`, `Tensor.from_list([[1, 2]], i64)` / `t.to_list()`.

아직 구현 전이에요. 같이 써요.
"""
