"""``Demag(solver='FMM')`` against the dense Lindholm boundary matrix."""
import logging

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
from finmag.energies.demag.fk_demag_pbc import build_periodic_bem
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
def test_tuned_operator_meets_its_tolerance_at_the_worst_node(boundary, tol):
    """``tol`` bounds the largest error, not an average that hides bad nodes."""
    from finmag.energies.demag.fmm_bem import tune

    x, triangles, diagonal, B = boundary
    operator, info = tune(x, triangles, diagonal, tol)
    # two of these potentials are not the one it was tuned on
    for u in (np.cos(x[:, 0] / 12) + x[:, 1] / 30, x[:, 0] - x[:, 0].mean(),
              x[:, 2] - x[:, 2].mean()):
        exact = B @ u
        worst = np.abs(operator(u) - exact).max() / np.abs(exact).max()
        assert worst < 2 * tol, info


def test_reference_for_large_meshes_agrees_with_exact_sums(boundary):
    """Above ``exact_limit`` nodes, tuning compares with an order-12 FMM."""
    from finmag.energies.demag.fmm_bem import _reference, tune

    x, triangles, diagonal, B = boundary
    u = x[:, 2] - x[:, 2].mean()
    triangles = triangles.astype(np.int32)
    exact, no_error = _reference(x, triangles, diagonal, u, exact_limit=len(x))
    assert no_error == 0 and _error(exact, B @ u) < 1e-12
    values, bound = _reference(x, triangles, diagonal, u, exact_limit=0)
    assert 0 < bound < 1e-8
    assert np.abs(values - exact).max() / np.abs(exact).max() < 2 * bound
    operator, info = tune(x, triangles, diagonal, 1e-6, exact_limit=0)
    assert np.abs(operator(u) - exact).max() / np.abs(exact).max() < 1e-6, info
    with pytest.raises(ValueError, match="cannot reach"):
        tune(x, triangles, diagonal, 1e-14, thetas=(0.5,))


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
    # in-plane magnetisation is the hardest case for the field in a film
    for state in (None, (1, 0, 0), (0, 0, 1)):
        if state is not None:
            m.set(state)
        difference = (fmm.compute_field() - dense.compute_field()).reshape(3, -1)
        assert np.linalg.norm(difference, axis=0).max() < 1e-4 * 8.6e5
        assert abs(fmm.compute_energy() / dense.compute_energy() - 1) < 1e-5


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


@pytest.mark.parametrize("given", [{}, {"order": 5}])
def test_settings_in_use_are_logged_and_reproduce_the_run(given, caplog, monkeypatch):
    """The log line and ``settings`` are complete: every value that affects the
    result, including defaults, in a form that can be passed back."""
    mesh = _box((6, 6, 6), (15, 15, 15))
    m = Field(fem.functionspace(mesh, ("Lagrange", 1, (3,))), (1, 0, 1), normalised=True)
    Ms = Field(fem.functionspace(mesh, ("DG", 0)), 8.6e5)
    # finmag does not pass messages to the root logger. Before pytest 9.2 caplog
    # only listens there; from 9.2 on it now sees each message twice.
    monkeypatch.setattr(logging.getLogger("finmag"), "propagate", True)
    with caplog.at_level(logging.INFO, logger="finmag"):
        demag = Demag(solver="FMM", solver_type="LU", **given)
        demag.setup(m, Ms, 1e-9)

    line, = {r for r in caplog.messages if r.startswith("FMM demag")}
    assert set(demag.settings) == {"order", "theta", "ncrit", "quadrature"}
    for name, value in demag.settings.items():
        assert "{}={}".format(name, value) in line
    assert ("tuned" in line) == (not given)

    again = Demag(solver="FMM", solver_type="LU", **demag.settings)
    again.setup(m, Ms, 1e-9)
    assert again.settings == demag.settings
    assert _error(again.compute_field(), demag.compute_field()) < 1e-12


@pytest.mark.parametrize("nx, ny, gap", [
    (3, 3, 0.0),    # all copies are close, and touch
    (3, 1, 0.4),
    (7, 5, 0.0),    # close and distant ones
    (5, 3, 2.0),    # distant ones only
])
def test_copies_match_the_dense_periodic_matrix(boundary, nx, ny, gap):
    x, triangles, diagonal, _ = boundary
    dx, dy = np.ptp(x, axis=0)[:2] * (1 + gap)
    copies = np.array(MacroGeometry(nx=nx, ny=ny, dx=dx, dy=dy).compute_Ts(None))
    B = build_periodic_bem(x, triangles, diagonal, copies)
    operator = _operator(boundary, order=12, theta=0.3, copies=copies)
    for u in (x[:, 0], x[:, 2], np.random.default_rng(0).random(len(x))):
        u = u - u.mean()
        assert np.abs(operator(u) - B @ u).max() < 1e-7 * np.abs(u).max()


def test_lattice_without_symmetry_matches_the_dense_periodic_matrix(boundary):
    """The table of distant copies has a shortcut for symmetric lattices."""
    x, triangles, diagonal, _ = boundary
    copies = np.array([[0, 0, 0], [230, 40, 0], [-90, 310, 20], [10, 0, -400.0]])
    B = build_periodic_bem(x, triangles, diagonal, copies)
    u = x[:, 0] + 2 * x[:, 1] - x[:, 2]
    values = _operator(boundary, order=12, theta=0.3, copies=copies)(u)
    assert np.abs(values - B @ u).max() < 1e-7 * np.abs(u).max()


def test_many_touching_tiles_approach_an_infinite_film():
    """H = -M out of plane, and 0 in plane.

    A square film of width W and thickness t is short of that at its centre by
    2 sqrt(2) / pi * t / W out of plane, and half of it in plane.
    """
    mesh = _box((8, 8, 2), (20, 20, 5))
    S3 = fem.functionspace(mesh, ("Lagrange", 1, (3,)))
    Ms = Field(fem.functionspace(mesh, ("DG", 0)), 8.6e5)
    m = Field(S3, (0.6, 0.0, 0.8))
    for n in (101, 1001):
        demag = Demag(solver="FMM", solver_type="LU",
                      macrogeometry=MacroGeometry(nx=n, ny=n))
        demag.setup(m, Ms, 1e-9)
        H = demag.compute_field().reshape(3, -1).T / 8.6e5
        short = 2 * np.sqrt(2) / np.pi * 5 / (20 * n)
        expected = [-0.6 * short / 2, 0, -0.8 * (1 - short)]
        assert np.abs(H - expected).max() < 0.02 * short


def test_unsupported_requests_are_refused_by_name(boundary):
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


def test_sim_with_builds_an_fmm_simulation():
    import finmag

    def simulation(**demag):
        return finmag.sim_with(
            _box((6, 6, 6), (15, 15, 15)), Ms=8.6e5, m_init=(1, 0, 1), alpha=1.0,
            unit_length=1e-9, A=13e-12, name="fmm_sim_with", **demag)

    dense = simulation(demag_solver_type="LU")
    fmm = simulation(demag_solver="FMM", demag_solver_type="LU")
    fixed = simulation(demag_solver="FMM", demag_solver_params={
        "order": 9, "theta": 0.4, "phi_1": {"relative_tolerance": 1e-9}})
    demag = fixed.get_interaction("Demag")
    assert (demag.settings["order"], demag.settings["theta"]) == (9, 0.4)
    assert demag.parameters["phi_1"]["relative_tolerance"] == 1e-9
    assert "order" not in demag.parameters
    for sim in (dense, fmm):
        sim.run_until(5e-12)
    assert np.abs(fmm.m - dense.m).max() < 1e-4
