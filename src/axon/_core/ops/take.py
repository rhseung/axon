# y(w, idx) = w.take(idx, V), (V, C) at (B, T) -> (B, T, C)
# L = loss(y), g = ∂L/∂y
# ∂L/∂w[idx] += g, a repeated idx adds up
