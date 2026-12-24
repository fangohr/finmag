"""``Demag(solver='FMM')`` against the dense Lindholm boundary matrix."""
import dolfinx.fem as fem
import dolfinx.mesh as dm
import numpy as np
import pytest
from mpi4py import MPI

from finmag.energies import Demag
from finmag.energies.demag import MacroGeometry
from finmag.energies.demag.fk_demag import FKDemag
from finmag.energies.demag.fk_demag_boundary import (boundary_bem_arrays,
                                                     boundary_solid_angles)
from finmag.field import Field
from finmag.native.bem_arrays import compute_bem_fk_from_arrays
from finmag.util.meshes import sphere


def _error(a, b):
    return np.linalg.norm(a - b) / np.linalg.norm(b)


def _box(cells, size):
    return dm.create_box(
        MPI.COMM_WORLD, [np.zeros(3), np.array(size, float)], cells)


@pytest.fixture(scope="module", params=["cube", "film"])
def boundary(request):
    mesh = {"cube": lambda: _box((12, 12, 12), (30, 30, 30)),
            "film": lambda: _box((30, 30, 2), (75, 75, 5))}[request.param]()
    S1 = fem.functionspace(mesh, ("Lagrange", 1))
    x, triangles, b2g = boundary_bem_arrays(mesh, S1)
    diagonal = boundary_solid_angles(mesh, S1, b2g)
    B = np.asarray(compute_bem_fk_from_arrays(x, triangles, b2g)[0])
    return x, triangles, diagonal, B


def _operator(boundary, **options):
    from finmag.energies.demag.fmm_bem import BoundaryOperator
    return BoundaryOperator(*boundary[:3], **options)


def test_all_near_field_reproduces_the_dense_matrix(boundary):
    u = np.random.default_rng(0).random(len(boundary[0]))
    assert _error(_operator(boundary, theta=1e-9)(u), boundary[3] @ u) < 1e-12


def test_constant_potential_gives_minus_one(boundary):
    """Closed-surface identity: independent of the dense matrix."""
    values = _operator(boundary)(np.ones(len(boundary[0])))
    assert np.abs(values + 1).max() < 1e-4


def test_error_falls_with_order_up_to_twelve(boundary):
    x, _, _, B = boundary
    u = np.sin(x[:, 0] / 9) + x[:, 1] * x[:, 2] / 900
    operator = _operator(boundary, theta=0.4, quadrature=6)
    errors = [_error(operator.set_order(p)(u), B @ u) for p in range(2, 13, 2)]
    assert all(b < a / 2 for a, b in zip(errors, errors[1:])), errors
    assert errors[-1] < 1e-7, errors


@pytest.mark.parametrize("tol", [1e-3, 1e-5, 1e-7])
def test_tuned_operator_meets_its_tolerance(boundary, tol):
    from finmag.energies.demag.fmm_bem import tune

    x, triangles, diagonal, B = boundary
    operator, info = tune(x, triangles, diagonal, tol)
    # another potential, at every node rather than at the tuning samples
    u = np.cos(x[:, 0] / 12) + x[:, 1] / 30
    assert _error(operator(u), B @ u) < 3 * tol, info


@pytest.mark.parametrize("solver_type", ["Krylov", "LU"])
@pytest.mark.parametrize("cells", [(10, 10, 10), (24, 24, 2)])
def test_field_and_energy_match_dense_fk(cells, solver_type):
    size = 2.5 * np.array(cells)
    mesh = _box(cells, size)
    m = Field(fem.functionspace(mesh, ("Lagrange", 1, (3,))),
              lambda x: np.array([size[1] / 2 - x[1], x[0] - size[0] / 2,
                                  0 * x[0] + 3]), normalised=True)
    Ms = Field(fem.functionspace(mesh, ("DG", 0)), 8.6e5)
    dense = FKDemag(solver_type="LU")
    fmm = Demag(solver="FMM", solver_type=solver_type)
    for demag in (dense, fmm):
        demag.setup(m, Ms, unit_length=1e-9)
    assert _error(fmm.compute_field(), dense.compute_field()) < 2e-4
    assert abs(fmm.compute_energy() / dense.compute_energy() - 1) < 1e-4


def test_uniform_sphere_field_is_minus_a_third_of_ms():
    """Analytic check on a curved, unstructured surface."""
    mesh = sphere(r=10.0, maxh=2.5, save_result=False)
    Ms = 8.6e5
    m = Field(fem.functionspace(mesh, ("Lagrange", 1, (3,))), (0, 0, 1))
    demag = Demag(solver="FMM")
    demag.setup(m, Field(fem.functionspace(mesh, ("DG", 0)), Ms), 1e-9)
    H = demag.average_field()
    assert abs(H[2] / Ms + 1 / 3) < 0.01
    assert np.abs(H[:2]).max() < 0.01 * Ms


def test_fixed_settings_are_used_and_reproducible(boundary):
    x = boundary[0]
    settings = dict(order=9, theta=0.45, ncrit=40)
    u = np.sin(x[:, 0] / 9)
    first, second = (_operator(boundary, **settings) for _ in range(2))
    assert np.abs(first(u) - second(u)).max() < 1e-13

    demag = Demag(solver="FMM", **settings)
    mesh = _box((4, 4, 4), (10, 10, 10))
    demag.setup(Field(fem.functionspace(mesh, ("Lagrange", 1, (3,))), (1, 0, 0)),
                Field(fem.functionspace(mesh, ("DG", 0)), 8.6e5), 1e-9)
    assert demag.settings == settings


def test_unsupported_requests_are_refused_by_name(boundary):
    with pytest.raises(NotImplementedError, match="macrogeometry"):
        Demag(solver="FMM", macrogeometry=MacroGeometry(nx=3))
    with pytest.raises(ValueError, match="order"):
        _operator(boundary, order=13)
    with pytest.raises(ValueError, match="theta"):
        _operator(boundary, theta=1.0)
    with pytest.raises(ValueError, match="ncrit"):
        _operator(boundary, ncrit=0)


def test_more_than_one_mpi_rank_is_refused():
    class TwoRanks:
        size = 2

    class Mesh:
        comm = TwoRanks()

    demag = Demag(solver="FMM")
    demag.domain = Mesh()
    with pytest.raises(NotImplementedError, match="MPI"):
        demag._setup_bem(None, None, None)
