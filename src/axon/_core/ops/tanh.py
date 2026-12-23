"""Tanh: 쌍곡탄젠트. y = (eˣ - e⁻ˣ) / (eˣ + e⁻ˣ). GELU 근사와 Tanh 레이어

- 부르는 법: method `x.tanh()`
- shape: y 는 x 와 같은 shape
- 미분: gx = g · (1 - y²) (y 를 저장)
- 단계: 2단계 (GPT-2)

아직 구현 전이에요. forward / backward 는 같이 써요.
"""
