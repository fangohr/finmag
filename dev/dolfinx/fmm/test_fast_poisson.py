"""FastPoisson on the dense BEM: needs no FMM build."""
import dolfinx.mesh as dm
import numpy as np
import pytest
from dolfinx import fem
from mpi4py import MPI

from fast_poisson import FastPoisson
from finmag.energies.demag.fk_demag import FKDemag
from finmag.field import Field


class FastFK(FastPoisson, FKDemag):
    pass


def err(a, b):
    return np.linalg.norm(a - b) / np.linalg.norm(b)


@pytest.fixture(params=[(9, 9, 9), (24, 24, 2)], ids=["cube", "film"])
def problem(request):
    L = 2.5 * np.array(request.param)
    mesh = dm.create_box(MPI.COMM_WORLD, [np.zeros(3), L], request.param)
    m = Field(fem.functionspace(mesh, ("Lagrange", 1, (3,))),
              lambda x: np.array([L[1]/2 - x[1], x[0] - L[0]/2, 0*x[0] + 3]), normalised=True)
    # non-uniform Ms, so the source is not just a surface charge
    Ms = Field(fem.functionspace(mesh, ("DG", 0)), lambda x: 8e5 * (1 + 0.3 * (x[0] > L[0]/2)))
    tight = {k: dict(relative_tolerance=1e-13, absolute_tolerance=1e-50) for k in ("phi_1", "phi_2")}
    ref = FKDemag(parameters=tight)
    ref.setup(m, Ms, 1e-9)
    return m, Ms, ref


@pytest.mark.parametrize("poisson, tol", [("cholesky", 1e-10), ("cg", 2e-5)])
def test_matches_tightly_converged_reference(problem, poisson, tol):
    m, Ms, ref = problem
    d = FastFK(poisson=poisson)
    d.setup(m, Ms, 1e-9)
    assert err(d.compute_field(), ref.compute_field()) < tol
    assert abs(d.compute_energy() / ref.compute_energy() - 1) < tol


def test_cholesky_has_no_memory_of_previous_calls(problem):
    m, Ms, _ = problem
    d = FastFK(poisson="cholesky")
    d.setup(m, Ms, 1e-9)
    first, m0 = d.compute_field(), m.f.x.array.copy()
    # carried-over state would scale with this; threaded MUMPS rounding
    # (~3e-15 even for repeated identical input) does not
    m.f.x.array[:] = 1000 * np.roll(m0, 3)
    d.compute_field()
    m.f.x.array[:] = m0
    assert err(d.compute_field(), first) < 1e-12


def test_cg_follows_a_changed_state(problem):
    m, Ms, ref = problem
    d = FastFK(poisson="cg")
    d.setup(m, Ms, 1e-9)
    d.compute_field()
    m.f.x.array[:] = np.roll(m.f.x.array, 3)
    assert err(d.compute_field(), ref.compute_field()) < 2e-5
