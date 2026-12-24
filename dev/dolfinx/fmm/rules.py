"""Conical-product Gauss rule on the reference triangle."""
import numpy as np
from scipy.special import roots_jacobi


def _gj(n, a):
    x, w = roots_jacobi(n, a, 0)
    return (x + 1) / 2, w / 2 ** (a + 1)


def triangle(n):
    """(barycentric points, weights summing to 1), exact to degree 2n-1."""
    x, wx = _gj(n, 1)
    y, wy = _gj(n, 0)
    X, Y = np.meshgrid(x, y, indexing="ij")
    b1, b2 = X.ravel(), ((1 - X) * Y).ravel()
    return (np.ascontiguousarray(np.c_[1 - b1 - b2, b1, b2]),
            2 * np.outer(wx, wy).ravel())
