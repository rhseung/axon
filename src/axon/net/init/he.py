"""He(*, gain=sqrt(2), fan="in", dist="normal"): std = gain / sqrt(fan)

dist="uniform": U(-a, a), a = sqrt(3) * std
LeakyReLU(s): gain = sqrt(2 / (1 + s**2))
"""
