"""Affine: x @ W + b, backward: g @ W.T, x.T @ g, g.sum(B)

W and b are inputs, so backward returns one gradient per input. Linear calls it.
"""
