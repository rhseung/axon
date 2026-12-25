"""check_grad(Affine(), shapes=[(B, I), (I, O), (O,)])

backward against (f(x + e) - f(x - e)) / 2e. Names the input and element that differ.
A constant input needs None.
"""
