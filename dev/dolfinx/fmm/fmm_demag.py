"""Fredkin-Koehler demag with an FMM boundary operator (probe, not in src/).

FMMBEM replaces the dense boundary element matrix of FKDemag by an FMM built
on fmmgen operators, with exact Lindholm integrals in the near field.
Serial, non-periodic.
"""
import ctypes
import logging
import os
import time

import numpy as np

from finmag.energies.demag.fk_demag import FKDemag
from finmag.energies.demag.fk_demag_boundary import boundary_solid_angles
from rules import triangle

logger = logging.getLogger("finmag")
HERE = os.path.dirname(os.path.abspath(__file__))
_D, _I = ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int)
_libs = {}


def load(path=None):
    path = path or os.environ.get("FINMAG_FMM_LIB", os.path.join(HERE, "build", "libfmm.so"))
    if path not in _libs:
        lib = ctypes.CDLL(path)
        i, d, v = ctypes.c_int, ctypes.c_double, ctypes.c_void_p
        lib.fk_new.restype = v
        lib.fk_new.argtypes = [i, _D, i, _I, _D, i, _D, _D, i, d, i]
        lib.fk_apply.argtypes = [v, _D, _D]
        lib.fk_exact.argtypes = [i, _I, _D, i, _I, _D, _D, _D]
        lib.fk_stats.argtypes = [v, ctypes.POINTER(ctypes.c_int64)]
        lib.fk_set_order.argtypes = [v, i]
        lib.fk_free.argtypes = [v]
        _libs[path] = lib
    return _libs[path]


def _p(a):
    return a.ctypes.data_as(_I if a.dtype == np.int32 else _D)


def _f(a):
    return np.ascontiguousarray(a, dtype=np.float64)


class DoubleLayer:
    """phi = B @ u for the Fredkin-Koehler boundary operator B."""

    def __init__(self, coords, tri, diag, order=8, theta=0.5, ncrit=32, nq=None, lib=None):
        self.lib = load(lib)
        self._check(order)
        x, t, b = _f(coords), np.ascontiguousarray(tri, np.int32), _f(diag)
        # 4 points per triangle are enough up to order 8 (measured)
        s, w = triangle(nq or (2 if order <= 8 else 4))
        self.n = len(x)
        self.h = self.lib.fk_new(len(x), _p(x), len(t), _p(t), _p(b), len(w), _p(s), _p(w),
                                 order, theta, ncrit)

    def __call__(self, u):
        out = np.empty(self.n)
        self.lib.fk_apply(self.h, _p(_f(u)), _p(out))
        return out

    def _check(self, order):
        if not 2 <= order <= self.lib.max_order():
            raise ValueError("order must be in 2..%d for this build" % self.lib.max_order())

    def set_order(self, order):
        self._check(order)
        self.lib.fk_set_order(self.h, order)
        return self

    def stats(self):
        o = (ctypes.c_int64 * 4)()
        self.lib.fk_stats(self.h, o)
        return dict(near_entries=o[0], m2l=o[1], near_pairs=o[2], bytes=o[3])

    def __del__(self):
        if getattr(self, "h", None):
            self.lib.fk_free(self.h)


def tune(coords, tri, diag, tol=1e-5, lib=None, samples=200,
         thetas=(0.4, 0.5, 0.6, 0.7, 0.8), ncrits=(16, 32, 128, 256)):
    """Fastest DoubleLayer whose measured relative error is below ``tol``.

    The error is measured against exact Lindholm sums at ``samples`` nodes for
    a smooth test potential. For each theta the smallest sufficient order is
    found at ncrit=64; the two fastest are then re-timed over ``ncrits``.
    Returns (operator, info).
    """
    lib_ = load(lib)
    x, t, b = _f(coords), np.ascontiguousarray(tri, np.int32), _f(diag)
    c = (x - x.mean(0)) / np.abs(x - x.mean(0)).max()
    u = _f(np.sin(2 * c[:, 0] + 0.3) + c[:, 1] * c[:, 2] + 0.5 * c[:, 2])
    nodes = np.random.default_rng(0).choice(
        len(x), min(samples, len(x)), replace=False).astype(np.int32)
    ref = np.empty(len(nodes))
    lib_.fk_exact(len(nodes), _p(nodes), _p(x), len(t), _p(t), _p(b), _p(u), _p(ref))

    def error(op):
        return np.linalg.norm(op(u)[nodes] - ref) / np.linalg.norm(ref)

    def cost(op, n=7):
        best = np.inf
        for _ in range(n):
            s = time.perf_counter()
            op(u)
            best = min(best, time.perf_counter() - s)
        return best

    found, closest = [], np.inf
    for theta in thetas:
        # one near field per theta; quadrature is refined with it if needed
        for nq, orders in ((2, range(2, 9)), (4, range(9, lib_.max_order() + 1))):
            orders = [p for p in orders if p <= lib_.max_order()]
            if not orders:
                continue
            op = DoubleLayer(x, t, b, order=2, theta=theta, ncrit=64, nq=nq, lib=lib)
            hit = None
            for p in orders:
                e = error(op.set_order(p))
                closest = min(closest, e)
                if e <= tol:
                    hit = (cost(op), e, dict(order=p, theta=theta, ncrit=64, nq=nq), op)
                    break
            if hit:
                found.append(hit)
                break
    if not found:
        raise ValueError("FMM tolerance %g not reached; best was %.1e. Generate "
                         "higher-order operators or relax tol." % (tol, closest))
    found.sort(key=lambda f: f[0])
    for _, _, o, _ in found[:2]:
        for ncrit in ncrits:
            o2 = dict(o, ncrit=ncrit)
            op = DoubleLayer(x, t, b, lib=lib, **o2)
            e = error(op)
            if e <= tol:
                found.append((cost(op), e, o2, op))
    sec, e, o, op = min(found, key=lambda f: f[0])
    info = dict(o, error=e, ms=1e3 * sec)
    logger.info("FMM demag tuned for tol=%g: %s", tol, info)
    return op, info


class FMMBEM(FKDemag):
    """``Demag`` with the boundary matrix applied by FMM.

    ``tol`` is the relative error of the boundary potential; order, theta and
    ncrit are tuned to it for the given mesh. Passing any of order/theta/
    ncrit/nq switches tuning off and uses those values.
    """

    def __init__(self, tol=1e-5, name="Demag", lib=None, order=None, theta=None,
                 ncrit=None, nq=None, **kw):
        super().__init__(name=name, **kw)
        if self.macrogeometry is not None:
            raise NotImplementedError("FMMBEM: macrogeometry is not supported")
        self.tol, self._lib = tol, lib
        self._fixed = {k: v for k, v in dict(order=order, theta=theta, ncrit=ncrit, nq=nq).items()
                       if v is not None}

    def _setup_bem(self, coords, cells, b2g):
        self._b2g_map = np.asarray(b2g, dtype=np.int64)
        self._bem = None
        bsa = boundary_solid_angles(self.domain, self.S1, self._b2g_map)
        if self._fixed:
            self.op, self.info = DoubleLayer(coords, cells, bsa, lib=self._lib, **self._fixed), self._fixed
        else:
            self.op, self.info = tune(coords, cells, bsa, self.tol, lib=self._lib)

    def _apply_bem(self, phi_1_boundary):
        return self.op(phi_1_boundary)
