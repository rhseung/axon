# y(x, W, b) = x @ W + b
# L = loss(y), g = ∂L/∂y
# ∂L/∂x = g @ W.T
# ∂L/∂W = x.T @ g
# ∂L/∂b = g.sum(B)
# W and b are inputs, so backward returns one gradient per input. Linear calls it.
