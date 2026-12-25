"""CrossEntropy: mean_b(logsumexp(z[b]) - z[b, y[b]]), ∂L/∂z = g * (softmax(z) - onehot(y)) / B

Own backward for numerical stability. Only net.CrossEntropy calls it.
"""
