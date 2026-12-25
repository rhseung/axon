"""Orthogonal(*, gain=1.0): A = QR for a normal A, then gain * Q * sign(diag(R))

Not square: make the larger square and cut it.
3-d and up: flatten all but the first axis.
TODO: does every backend have xp.linalg.qr?
"""
