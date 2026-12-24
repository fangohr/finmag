"""Fredkin-Koehler demag with the boundary matrix applied by an FMM.

``Demag(solver='FMM')`` is :class:`~finmag.energies.demag.fk_demag.FKDemag`
with the dense ``B @ phi_1`` product replaced. Boundary triangles become dipole
quadrature points; well-separated clusters interact through multipole
expansions, and everything else through a sparse matrix of the exact Lindholm
integrals the dense matrix uses. Time and memory grow linearly with the number
of boundary nodes instead of quadratically.

The native code is in ``native/src/fmm``. It is threaded with OpenMP but not
distributed over MPI.
"""
import ctypes
import logging
import os
import time

import numpy as np

from .fk_demag import FKDemag
from .fk_demag_boundary import boundary_solid_angles

logger = logging.getLogger("finmag")

_DOUBLES = ctypes.POINTER(ctypes.c_double)
_INTS = ctypes.POINTER(ctypes.c_int)
_library = None


def _load():
    global _library
    if _library is None:
        import finmag.native  # builds the extension modules if necessary

        lib = ctypes.CDLL(
            os.path.join(os.path.dirname(finmag.native.__file__), "fmm.so"))
        integer, real, handle = ctypes.c_int, ctypes.c_double, ctypes.c_void_p
        lib.fmm_new.restype = handle
        lib.fmm_new.argtypes = [integer, _DOUBLES, integer, _INTS, _DOUBLES,
                                integer, _DOUBLES, _DOUBLES, integer, real,
                                integer]
        lib.fmm_apply.argtypes = [handle, _DOUBLES, _DOUBLES]
        lib.fmm_exact.argtypes = [integer, _INTS, _DOUBLES, integer, _INTS,
                                  _DOUBLES, _DOUBLES, _DOUBLES]
        lib.fmm_bytes.argtypes = [handle]
        lib.fmm_bytes.restype = real
        lib.fmm_set_order.argtypes = [handle, integer]
        lib.fmm_free.argtypes = [handle]
        _library = lib
    return _library


def _pointer(array):
    return array.ctypes.data_as(_INTS if array.dtype == np.int32 else _DOUBLES)


def _doubles(array):
    return np.ascontiguousarray(array, dtype=np.float64)


def _triangle_rule(n):
    """Conical-product Gauss rule with n**2 points, exact to degree 2n - 1.

    Returns barycentric points and weights that sum to 1.
    """
    from scipy.special import roots_jacobi

    (x, wx), (y, wy) = roots_jacobi(n, 1, 0), roots_jacobi(n, 0, 0)
    x, y = np.meshgrid((x + 1) / 2, (y + 1) / 2, indexing="ij")
    b1, b2 = x.ravel(), ((1 - x) * y).ravel()
    return _doubles(np.c_[1 - b1 - b2, b1, b2]), np.outer(wx, wy).ravel() / 4


class BoundaryOperator(object):
    """``phi = B @ u`` for the Fredkin-Koehler boundary matrix ``B``.

    ``order`` is the expansion order, ``theta`` the opening angle (clusters
    interact by expansion if the sum of their radii is below ``theta`` times
    their distance), ``ncrit`` the most triangles or nodes in a leaf, and
    ``quadrature`` the points per triangle direction (4 points per triangle
    are enough up to order 8).
    """

    def __init__(self, coords, triangles, diagonal, order=8, theta=0.5,
                 ncrit=64, quadrature=None):
        self._lib = _load()
        self._handle = None
        self._check_order(order)
        if not 0 < theta < 1:
            raise ValueError("FMM theta must be between 0 and 1")
        if ncrit < 1:
            raise ValueError("FMM ncrit must be at least 1")
        x, diagonal = _doubles(coords), _doubles(diagonal)
        triangles = np.ascontiguousarray(triangles, dtype=np.int32)
        points, weights = _triangle_rule(quadrature or (2 if order <= 8 else 4))
        self.size = len(x)
        self._handle = self._lib.fmm_new(
            len(x), _pointer(x), len(triangles), _pointer(triangles),
            _pointer(diagonal), len(weights), _pointer(points),
            _pointer(weights), order, theta, ncrit)

    def __call__(self, u):
        u, phi = _doubles(u), np.empty(self.size)
        if u.shape != phi.shape:
            raise ValueError("expected {} boundary values".format(self.size))
        self._lib.fmm_apply(self._handle, _pointer(u), _pointer(phi))
        return phi

    def _check_order(self, order):
        highest = self._lib.fmm_max_order()
        if not 2 <= order <= highest:
            raise ValueError("FMM order must be in 2..{}".format(highest))

    def set_order(self, order):
        """Change the order, keeping the tree and the near field."""
        self._check_order(order)
        self._lib.fmm_set_order(self._handle, order)
        return self

    @property
    def nbytes(self):
        return int(self._lib.fmm_bytes(self._handle))

    def __del__(self):
        if getattr(self, "_handle", None):
            self._lib.fmm_free(self._handle)


def tune(coords, triangles, diagonal, tol, samples=200,
         thetas=(0.4, 0.5, 0.6, 0.7), ncrits=(16, 32, 128, 256)):
    """Fastest :class:`BoundaryOperator` with a measured error below ``tol``.

    The relative error is measured against exact Lindholm sums at ``samples``
    nodes, for a smooth test potential. For each ``theta`` the lowest
    sufficient order is found at ``ncrit=64``; the two fastest are then timed
    over ``ncrits``. Returns the operator and a dict of its settings, error
    and time in ms.
    """
    lib = _load()
    x, diagonal = _doubles(coords), _doubles(diagonal)
    triangles = np.ascontiguousarray(triangles, dtype=np.int32)
    c = (x - x.mean(0)) / np.abs(x - x.mean(0)).max()
    u = np.sin(2 * c[:, 0] + 0.3) + c[:, 1] * c[:, 2] + 0.5 * c[:, 2]
    nodes = np.random.default_rng(0).choice(
        len(x), min(samples, len(x)), replace=False).astype(np.int32)
    exact = np.empty(len(nodes))
    lib.fmm_exact(len(nodes), _pointer(nodes), _pointer(x), len(triangles),
                  _pointer(triangles), _pointer(diagonal), _pointer(u),
                  _pointer(exact))

    def error(operator):
        return (np.linalg.norm(operator(u)[nodes] - exact)
                / np.linalg.norm(exact))

    def milliseconds(operator):
        times = []
        for _ in range(7):
            start = time.perf_counter()
            operator(u)
            times.append(time.perf_counter() - start)
        return 1e3 * min(times)

    def candidate(operator, err, **settings):
        return milliseconds(operator), err, settings, operator

    def lowest_order(theta):
        for quadrature, orders in ((2, range(2, 9)),
                                   (4, range(9, lib.fmm_max_order() + 1))):
            settings = dict(theta=theta, ncrit=64, quadrature=quadrature)
            operator = BoundaryOperator(x, triangles, diagonal, order=2, **settings)
            for order in orders:
                err = error(operator.set_order(order))
                closest.append(err)
                if err <= tol:
                    return candidate(operator, err, order=order, **settings)
        return None

    closest = []
    found = [c for c in map(lowest_order, thetas) if c is not None]
    if not found:
        raise ValueError(
            "The FMM cannot reach tol={:g} on this mesh; the best error was "
            "{:.1e}. Use a larger tol, or solver='FK'.".format(tol, min(closest)))
    found.sort(key=lambda c: c[0])
    for _, _, settings, _ in found[:2]:
        for ncrit in ncrits:
            settings = dict(settings, ncrit=ncrit)
            operator = BoundaryOperator(x, triangles, diagonal, **settings)
            err = error(operator)
            if err <= tol:
                found.append(candidate(operator, err, **settings))
    ms, err, settings, operator = min(found, key=lambda c: c[0])
    return operator, dict(settings, error=err, ms=ms)


class FMMBEM(FKDemag):
    """Fredkin-Koehler demag with an FMM in place of the dense matrix.

    ``tol`` is the relative error allowed in the boundary potential. Order,
    ``theta`` and ``ncrit`` are chosen for the mesh and machine at setup, as the
    fastest settings that meet it. The choice depends on timings, so it can
    differ between runs, within ``tol``. Pass any of ``order`` (2 to 12),
    ``theta`` or ``ncrit`` to use fixed settings instead; ``tol`` is then
    ignored. ``settings`` holds the ones in use after setup.

    ``solver_type``, ``parameters`` and ``thin_film`` are those of ``FKDemag``;
    ``solver_type='LU'`` is usually the fastest companion.
    """

    def __init__(self, tol=1e-5, order=None, theta=None, ncrit=None,
                 name="Demag", thin_film=False, macrogeometry=None,
                 solver_type=None, parameters=None):
        if macrogeometry is not None:
            raise NotImplementedError(
                "Demag(solver='FMM') does not support macrogeometry; use "
                "solver='FK' for periodic demag.")
        super(FMMBEM, self).__init__(
            name=name, thin_film=thin_film, solver_type=solver_type,
            parameters=parameters)
        self.tol = tol
        self._fixed = {k: v for k, v in (("order", order), ("theta", theta),
                                         ("ncrit", ncrit)) if v is not None}
        self.settings = None

    def _setup_bem(self, coords, cells, b2g):
        if self.domain.comm.size > 1:
            raise NotImplementedError(
                "Demag(solver='FMM') does not support more than one MPI rank; "
                "it uses OpenMP threads.")
        self._b2g_map = np.asarray(b2g, dtype=np.int64)
        self._bem = None  # no dense matrix
        diagonal = boundary_solid_angles(self.domain, self.S1, self._b2g_map)
        if self._fixed:
            self.settings = dict(self._fixed)
            self._operator = BoundaryOperator(
                coords, cells, diagonal, **self._fixed)
        else:
            self._operator, self.settings = tune(
                coords, cells, diagonal, self.tol)
        logger.info("FMM demag: %d boundary nodes, %.1f MB, settings %s",
                    len(coords), self._operator.nbytes / 1e6, self.settings)

    def _apply_bem(self, phi_1_boundary):
        """``phi_2|_bnd = B @ phi_1|_bnd`` by the FMM."""
        return self._operator(phi_1_boundary)
