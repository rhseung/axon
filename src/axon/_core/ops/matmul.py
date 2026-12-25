"""MatMul: (..., M, K) @ (..., K, N) -> (..., M, N), ∂L/∂a = g @ b.T, ∂L/∂b = a.T @ g

The inner axes need the same name, not only the same size.
"""
