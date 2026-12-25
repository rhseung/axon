# y(z, t) = mean_b(logsumexp(z[b]) - z[b, t[b]]), z: (B, K) logits, t: (B,) i64 labels
# L = loss(y), g = ∂L/∂y
# ∂L/∂z = g * (softmax(z) - onehot(t)) / B
# Own backward for numerical stability. Only net.CrossEntropy calls it.
