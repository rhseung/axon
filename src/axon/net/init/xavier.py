"""Xavier: tanh, sigmoid, 활성화 없는 층용. 앞뒤 크기를 같이 봐요.

- 생성: `Xavier(*, gain: float = 1.0, dist: Literal["normal", "uniform"] = "normal")`
- std = gain · √(2 / (fan_in + fan_out))
  - dist="normal": N(0, std²)
  - dist="uniform": U(-a, a), a = √3 · std
- gain: tanh 는 5/3 을 흔히 써요.

아직 구현 전이에요. 같이 써요.
"""
