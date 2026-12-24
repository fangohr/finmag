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
    ``quadrature`` the points per triangle direction (by default 4 points per
    triangle up to order 9, then 9).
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
        quadrature = quadrature or (2 if order <= 9 else 3)
        points, weights = _triangle_rule(quadrature)
        self.settings = dict(order=order, theta=theta, ncrit=ncrit,
                             quadrature=quadrature)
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
        self.settings["order"] = order
        return self

    @property
    def nbytes(self):
        return int(self._lib.fmm_bytes(self._handle))

    def __del__(self):
        if getattr(self, "_handle", None):
            self._lib.fmm_free(self._handle)


def _reference(x, triangles, diagonal, u, exact_limit):
    """``B @ u`` at every node, and a bound on its relative error.

    Exact sums cost nodes times triangles. Above ``exact_limit`` nodes an
    order-12 FMM is used, with its error measured by exact sums at 1000 nodes.
    """
    lib = _load()

    def exact(nodes):
        values = np.empty(len(nodes))
        lib.fmm_exact(len(nodes), _pointer(nodes), _pointer(x), len(triangles),
                      _pointer(triangles), _pointer(diagonal), _pointer(u),
                      _pointer(values))
        return values

    n = len(x)
    if n <= exact_limit:
        return exact(np.arange(n, dtype=np.int32)), 0.0
    values = BoundaryOperator(x, triangles, diagonal, order=lib.fmm_max_order(),
                              theta=0.3, ncrit=64)(u)
    nodes = np.random.default_rng(0).choice(
        n, min(1000, n), replace=False).astype(np.int32)
    return values, np.abs(values[nodes] - exact(nodes)).max() / np.abs(values).max()


def tune(coords, triangles, diagonal, tol, thetas=(0.3, 0.4, 0.5, 0.6),
         ncrits=(32, 128), exact_limit=10000):
    """Fastest :class:`BoundaryOperator` with a measured error below ``tol``.

    The error is the largest at any node, relative to the largest potential,
    for uniform magnetisation along +z, whose ``phi_1`` is ``Ms * z`` plus a
    constant. See :func:`_reference` for what it is measured against. For each
    ``theta`` the lowest sufficient order is found at ``ncrit=64``; the two
    fastest are then timed over ``ncrits``. Returns the operator and a dict of
    its settings with the ``error`` and the time in ``ms``.
    """
    x, diagonal = _doubles(coords), _doubles(diagonal)
    triangles = np.ascontiguousarray(triangles, dtype=np.int32)
    u = x[:, 2] - x[:, 2].mean()
    reference, reference_error = _reference(x, triangles, diagonal, u, exact_limit)
    largest = np.abs(reference).max()
    found, errors, best = [], [], None

    def accept(operator):
        """Time ``operator`` if it meets ``tol``, keeping only the fastest: each
        one can hold gigabytes."""
        nonlocal best
        err = np.abs(operator(u) - reference).max() / largest + reference_error
        errors.append(err)
        if err > tol:
            return False
        times = []
        for _ in range(7):
            start = time.perf_counter()
            operator(u)
            times.append(time.perf_counter() - start)
        info = dict(operator.settings, error=float(err), ms=1e3 * min(times))
        found.append(info)
        if best is None or info["ms"] < best[1]["ms"]:
            best = operator, info
        return True

    def lowest_order(theta):
        top = _load().fmm_max_order() + 1
        for quadrature, orders in ((2, range(2, 10)), (3, range(9, top))):
            operator = BoundaryOperator(x, triangles, diagonal, order=2, theta=theta,
                                        ncrit=64, quadrature=quadrature)
            if any(accept(operator.set_order(order)) for order in orders):
                return

    for theta in thetas:
        lowest_order(theta)
    if best is None:
        raise ValueError(
            "The FMM cannot reach tol={:g} on this mesh; the best error was "
            "{:.1e}. Use a larger tol, or solver='FK'.".format(tol, min(errors)))
    for info in sorted(found, key=lambda info: info["ms"])[:2]:
        for ncrit in ncrits:
            accept(BoundaryOperator(
                x, triangles, diagonal, order=info["order"], theta=info["theta"],
                ncrit=ncrit, quadrature=info["quadrature"]))
    return best


class FMMBEM(FKDemag):
    """Fredkin-Koehler demag with an FMM in place of the dense matrix.

    ``tol`` is the largest error allowed at any boundary node, relative to the
    largest boundary potential, for uniform magnetisation along +z; every node
    is checked at setup. The field error can be larger, because the field is a
    gradient of the potential. Order, ``theta`` and ``ncrit`` are chosen for the
    mesh and machine at setup, as the fastest settings that meet it. The choice depends on timings, so it can
    differ between runs, within ``tol``. The settings in use are logged
    (at INFO level) and kept in ``settings``; pass them back to repeat a run. Giving any of ``order``
    (2 to 12), ``theta``, ``ncrit`` or ``quadrature`` turns tuning off, ignores
    ``tol``, and uses defaults for the others.

    ``solver_type``, ``parameters`` and ``thin_film`` are those of ``FKDemag``;
    ``solver_type='LU'`` is usually the fastest companion.
    """

    def __init__(self, tol=1e-6, order=None, theta=None, ncrit=None,
                 quadrature=None, name="Demag", thin_film=False, macrogeometry=None,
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
                                         ("ncrit", ncrit),
                                         ("quadrature", quadrature))
                       if v is not None}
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
            how = "fixed by the caller"
            self._operator = BoundaryOperator(
                coords, cells, diagonal, **self._fixed)
        else:
            self._operator, info = tune(coords, cells, diagonal, self.tol)
            how = "tuned for tol={:g}: worst-node error {:.1e}, {:.2f} ms".format(
                self.tol, info["error"], info["ms"])
        self.settings = dict(self._operator.settings)
        logger.info(
            "FMM demag: order={order}, theta={theta}, ncrit={ncrit}, "
            "quadrature={quadrature} ({how}); {nodes} boundary nodes, "
            "{mb:.1f} MB".format(how=how, nodes=len(coords),
                                 mb=self._operator.nbytes / 1e6, **self.settings))

    def _apply_bem(self, phi_1_boundary):
        """``phi_2|_bnd = B @ phi_1|_bnd`` by the FMM."""
        return self._operator(phi_1_boundary)
