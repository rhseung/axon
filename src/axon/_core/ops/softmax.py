# y(x)[k] = exp(x[k]) / sum_j exp(x[j]), no own backward
# Computed with x - m, m = max_k x[k] detached, against overflow.
