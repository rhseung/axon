"""CrossEntropy: mean_b(logsumexp(z[b]) - z[b, y[b]]), gz = g * (softmax(z) - onehot(y)) / B

Own backward for numerical stability. Only net.CrossEntropy calls it.
"""
