"""Fredkin-Koehler demag with the boundary matrix applied by an FMM.

``Demag(solver='FMM')`` is :class:`~finmag.energies.demag.fk_demag.FKDemag`
with the dense ``B @ phi_1`` product replaced. Boundary triangles become dipole
quadrature points; well-separated clusters interact through multipole
expansions, and everything else through a sparse matrix of the exact Lindholm
integrals the dense matrix uses. Time and memory grow linearly with the number
of boundary nodes instead of quadratically.

With ``macrogeometry``, tiles near the sample are treated in the same way, and
all others together through one small grid, so that their number hardly
matters (:func:`_distant_copies`; the method is that of ``fmmgen/periodic.py``).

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
from .fk_demag_pbc import check_row_sums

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
                                integer, integer, _DOUBLES]
        lib.fmm_set_distant.argtypes = [handle, _DOUBLES, _DOUBLES, _DOUBLES]
        lib.fmm_lattice_sum.argtypes = [integer, _DOUBLES, integer, _DOUBLES,
                                        _DOUBLES]
        lib.fmm_apply.argtypes = [handle, _DOUBLES, _DOUBLES]
        lib.fmm_exact.argtypes = [integer, _INTS, _DOUBLES, integer, _INTS,
                                  _DOUBLES, _DOUBLES, _DOUBLES, integer,
                                  _DOUBLES]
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


_HERE = np.zeros((1, 3))
_TABLE = 26   # Chebyshev points per axis at which the sum over distant copies is tabulated


def _chebyshev(n):
    return np.cos(np.pi * (np.arange(n) + 0.5) / n)


def _split_copies(x, copies):
    """``copies`` (shifts of the sample) close to it, the distant ones, and the
    centre and half-widths of a box around the sample.

    Distant means a gap along some axis of at least the sample's largest size,
    the separation that interpolation on a grid needs.
    """
    low, high = x.min(axis=0), x.max(axis=0)
    half = 0.5 * (high - low)
    half = np.maximum(half, 0.05 * 2 * half.max())   # a flat box still needs some thickness
    distant = (np.abs(copies) - 2 * half
               >= 2 * half.max() * (1 - 1e-9)).any(axis=1)
    return copies[~distant], copies[distant], 0.5 * (low + high), half


def _distant_copies(copies, half):
    """Potential of unit charges on a Chebyshev grid, in all ``copies``, at the
    points of the same grid: ``[target xyz][source xyz]``.

    It depends on the displacement ``d`` between two points only, as the sum of
    ``1/|d - T|`` over the shifts ``T``, which is smooth and tabulated once.
    Each term is relative to ``d = 0``, which has no effect on dipoles.
    """
    lib = _load()
    node, n = _chebyshev(_TABLE), _TABLE
    copies = _doubles(copies)

    def ordered(a):
        return a[np.lexsort(np.round(a / np.abs(copies).max(), 12).T)]

    # A lattice that is symmetric along every axis needs one octant only.
    even = all(np.allclose(ordered(copies * np.where(np.arange(3) == k, -1, 1)),
                           ordered(copies), rtol=0, atol=1e-9 * np.abs(copies).max())
               for k in range(3))
    axis = np.arange(n // 2 if even else n)
    grid = np.stack(np.meshgrid(*(2 * h * node[axis] for h in half),
                                indexing="ij"), -1)
    d, table = _doubles(grid.reshape(-1, 3)), np.empty(grid[..., 0].size)
    lib.fmm_lattice_sum(len(d), _pointer(d), len(copies), _pointer(copies),
                        _pointer(table))
    table = table.reshape(grid.shape[:3])
    if even:
        full = np.concatenate([axis, axis[::-1]])
        table = table[np.ix_(full, full, full)]
    # Interpolate from the table, one axis at a time, to pairs of grid points.
    p = lib.fmm_grid()
    points, order = _chebyshev(p), np.arange(n)
    pairs = 0.5 * (points[:, None] - points).ravel()
    coefficients = 2.0 / n * np.cos(np.outer(order, np.pi * (order + 0.5) / n))
    coefficients[0] *= 0.5
    weights = np.cos(np.outer(np.arccos(pairs), order)) @ coefficients
    for _ in range(3):
        table = np.tensordot(table, weights, axes=(0, 1))
    return _doubles(table.reshape((p,) * 6).transpose(0, 2, 4, 1, 3, 5)
                    .reshape(p**3, p**3))


class BoundaryOperator(object):
    """``phi = B @ u`` for the Fredkin-Koehler boundary matrix ``B``.

    ``order`` is the expansion order, ``theta`` the opening angle (clusters
    interact by expansion if the sum of their radii is below ``theta`` times
    their distance), ``ncrit`` the most triangles or nodes in a leaf, and
    ``quadrature`` the points per triangle direction (by default 4 points per
    triangle up to order 9, then 9). ``copies`` holds the shifts of all copies
    of the sample that act on it, the sample itself (zero) included.
    """

    def __init__(self, coords, triangles, diagonal, order=8, theta=0.5,
                 ncrit=64, quadrature=None, copies=_HERE):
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
        copies, distant, centre, half = _split_copies(x, _doubles(copies))
        copies = _doubles(copies)
        self._handle = self._lib.fmm_new(
            len(x), _pointer(x), len(triangles), _pointer(triangles),
            _pointer(diagonal), len(weights), _pointer(points),
            _pointer(weights), order, theta, ncrit, len(copies),
            _pointer(copies))
        if len(distant):
            self.add_distant(distant, centre, half)

    def add_distant(self, copies, centre, half):
        """Add copies far from the sample; see :func:`_split_copies`."""
        matrix = _distant_copies(copies, half)
        self._lib.fmm_set_distant(self._handle, _pointer(_doubles(centre)),
                                  _pointer(_doubles(half)), _pointer(matrix))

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


def _reference(x, triangles, diagonal, u, exact_limit, copies=_HERE):
    """``B @ u`` at every node, and a bound on its relative error.

    Exact sums cost nodes times triangles times copies. Above ``exact_limit``
    nodes (fewer with copies) an order-12 FMM is used, with its error measured by exact sums at 1000 nodes.
    """
    lib = _load()

    def exact(nodes):
        values = np.empty(len(nodes))
        lib.fmm_exact(len(nodes), _pointer(nodes), _pointer(x), len(triangles),
                      _pointer(triangles), _pointer(diagonal), _pointer(u),
                      _pointer(values), len(copies), _pointer(copies))
        return values

    n = len(x)
    if n * len(copies)**0.5 <= exact_limit:
        return exact(np.arange(n, dtype=np.int32)), 0.0
    values = BoundaryOperator(x, triangles, diagonal, order=lib.fmm_max_order(),
                              theta=0.3, ncrit=64, copies=copies)(u)
    nodes = np.random.default_rng(0).choice(
        n, min(1000, n), replace=False).astype(np.int32)
    return values, np.abs(values[nodes] - exact(nodes)).max() / np.abs(values).max()


def tune(coords, triangles, diagonal, tol, thetas=(0.3, 0.4, 0.5, 0.6),
         ncrits=(32, 96, 128), exact_limit=10000, copies=_HERE):
    """Fastest :class:`BoundaryOperator` with a measured error below ``tol``.

    The error is the largest at any node, relative to the largest potential,
    for uniform magnetisation along +z, whose ``phi_1`` is ``Ms * z`` plus a
    constant. See :func:`_reference` for what it is measured against. For each
    ``theta`` the lowest sufficient order is found at ``ncrit=64``; the two
    fastest are then timed over ``ncrits``. Returns the operator and a dict of
    its settings with the ``error`` and the time in ``ms``. Distant ``copies``
    are not part of that: no setting affects them.
    """
    x, diagonal = _doubles(coords), _doubles(diagonal)
    triangles = np.ascontiguousarray(triangles, dtype=np.int32)
    copies, distant, centre, half = _split_copies(x, _doubles(copies))
    copies = _doubles(copies)
    u = x[:, 2] - x[:, 2].mean()
    reference, reference_error = _reference(
        x, triangles, diagonal, u, exact_limit, copies)
    largest = np.abs(reference).max()
    if len(copies) + len(distant) > 1:
        # In a film of many tiles phi_2 tends to zero, but phi_1 does not.
        largest = max(largest, np.abs(u).max())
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
                                        ncrit=64, quadrature=quadrature,
                                        copies=copies)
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
                ncrit=ncrit, quadrature=info["quadrature"], copies=copies))
    if len(distant):
        best[0].add_distant(distant, centre, half)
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

    ``macrogeometry``, ``solver_type``, ``parameters`` and ``thin_film`` are those
    of ``FKDemag``; ``solver_type='LU'`` is usually the fastest companion. In a
    simulation with periodic boundaries, the default is ``PERIODIC_TILES``
    touching tiles along each periodic direction.
    """

    PERIODIC_TILES = 1001

    def __init__(self, tol=1e-6, order=None, theta=None, ncrit=None,
                 quadrature=None, name="Demag", thin_film=False, macrogeometry=None,
                 solver_type=None, parameters=None):
        super(FMMBEM, self).__init__(
            name=name, thin_film=thin_film, macrogeometry=macrogeometry,
            solver_type=solver_type, parameters=parameters)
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
        copies = _HERE
        if self.macrogeometry is not None:
            copies = _doubles(self.macrogeometry.compute_Ts(self.domain))
        if self._fixed:
            how = "fixed by the caller"
            self._operator = BoundaryOperator(
                coords, cells, diagonal, copies=copies, **self._fixed)
        else:
            self._operator, info = tune(coords, cells, diagonal, self.tol,
                                        copies=copies)
            how = "tuned for tol={:g}: worst-node error {:.1e}, {:.2f} ms".format(
                self.tol, info["error"], info["ms"])
        if len(copies) > 1:
            # The FMM's own error is far smaller than that of a mismatch.
            check_row_sums(self._operator(np.ones(len(coords))), 1e-2)
        self.settings = dict(self._operator.settings)
        logger.info(
            "FMM demag: order={order}, theta={theta}, ncrit={ncrit}, "
            "quadrature={quadrature} ({how}); {nodes} boundary nodes, "
            "{tiles}{mb:.1f} MB".format(how=how, nodes=len(coords),
                                 tiles="{} tiles, ".format(len(copies))
                                 if len(copies) > 1 else "",
                                 mb=self._operator.nbytes / 1e6, **self.settings))

    def _apply_bem(self, phi_1_boundary):
        """``phi_2|_bnd = B @ phi_1|_bnd`` by the FMM."""
        return self._operator(phi_1_boundary)
