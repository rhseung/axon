# y(a, b) = a @ b, (..., M, K) @ (..., K, N) -> (..., M, N)
# The inner axes need the same name, not only the same size.
# L = loss(y), g = ∂L/∂y
# ∂L/∂a = g @ b.T
# ∂L/∂b = a.T @ g
