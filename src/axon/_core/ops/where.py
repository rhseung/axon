# y(x, cond, other) = x.where(cond, other)
# L = loss(y), g = ∂L/∂y
# ∂L/∂x = g * cond
# ∂L/∂other = g * (not cond)
