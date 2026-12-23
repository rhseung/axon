"""He: ReLU 계열 앞에 두는 레이어용. 분산을 fan 에 맞춰 신호 크기를 층마다 유지해요.

- 생성:
  `He(*, gain: float = math.sqrt(2), fan: Literal["in", "out"] = "in",`
  `   dist: Literal["normal", "uniform"] = "normal")`
- std = gain / √fan
  - dist="normal": N(0, std²)
  - dist="uniform": U(-a, a), a = √3 · std (같은 분산)
- gain: ReLU 는 √2, LeakyReLU(기울기 s) 는 √(2 / (1 + s²)).
- fan="out" 은 역전파 쪽 크기를 맞추고 싶을 때.
- Linear, Conv 의 기본값이에요.

아직 구현 전이에요. 같이 써요.
"""
