"""Operator cost against boundary size on a cube surface: python scaling.py TOL N [N ...]"""
import sys
import time

import numpy as np

from fmm_demag import _p, load, tune
from finmag.native.bem_arrays import compute_bem_fk_from_arrays


def surface(n):
    """Outward-oriented cube surface, n x n squares per face."""
    g = np.arange(n + 1)
    A, B = (a.ravel() for a in np.meshgrid(g, g, indexing="ij"))
    q = np.arange((n + 1) ** 2).reshape(n + 1, n + 1)
    a, b, c, d = (v.ravel() for v in (q[:-1, :-1], q[1:, :-1], q[1:, 1:], q[:-1, 1:]))
    T = np.vstack([np.c_[a, b, c], np.c_[a, c, d]])
    P, F = [], []
    for ax in range(3):
        for side in (0, n):
            p = np.empty((len(A), 3), int)
            p[:, ax], p[:, (ax + 1) % 3], p[:, (ax + 2) % 3] = side, A, B
            F.append((T if side else T[:, ::-1]) + len(P) * len(A))
            P.append(p)
    pts, inv = np.unique(np.vstack(P), axis=0, return_inverse=True)
    return pts / n, inv.ravel()[np.vstack(F)]


def main():
    tol, prev = float(sys.argv[1]), None
    for n in map(int, sys.argv[2:]):
        x, tri = surface(n)
        N = len(x)
        s = time.perf_counter()
        op, i = tune(x, tri, np.zeros(N), tol)
        ts = time.perf_counter() - s
        dense = "dense would need %.0f GB" % (8e-9 * N * N)
        if N < 11000:
            B = np.ascontiguousarray(compute_bem_fk_from_arrays(x, tri.astype(np.int64), np.arange(N))[0])
            u, y, a, b = np.ones(N), np.empty(N), [], []
            for _ in range(4):
                s = time.perf_counter(); np.dot(B, u); a.append(time.perf_counter() - s)
                s = time.perf_counter(); load().dense_apply(N, _p(B), _p(u), _p(y)); b.append(time.perf_counter() - s)
            dense = "dense %.2f ms, threaded %.2f ms, %.0f MB" % (1e3 * min(a), 1e3 * min(b), B.nbytes / 1e6)
            del B
        slope = "" if prev is None else "  slope %.2f" % (np.log(i["ms"] / prev[1]) / np.log(N / prev[0]))
        prev = (N, i["ms"])
        print("N=%6d  FMM %6.2f ms (p=%d theta=%.1f ncrit=%d err %.1e)%s  %.0f MB  tuning %.1f s | %s" % (
            N, i["ms"], i["order"], i["theta"], i["ncrit"], i["error"], slope,
            op.stats()["bytes"] / 1e6, ts, dense), flush=True)


if __name__ == "__main__":
    main()
