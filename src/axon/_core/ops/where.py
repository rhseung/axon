# y(x, cond, other) = x if cond else other
# L = loss(y), g = ∂L/∂y
# ∂L/∂x = g if cond else 0
# ∂L/∂other = 0 if cond else g
