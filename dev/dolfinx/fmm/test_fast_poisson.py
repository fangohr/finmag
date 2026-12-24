"""WarmKrylov on the dense BEM: needs no FMM build."""
import dolfinx.mesh as dm
import numpy as np
import pytest
from dolfinx import fem
from mpi4py import MPI

from fast_poisson import WarmKrylov

pytest.importorskip("finmag", reason="the prototype CI job does not install finmag")
from finmag.energies.demag.fk_demag import FKDemag
from finmag.field import Field


class WarmFK(WarmKrylov, FKDemag):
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


def test_matches_reference_and_follows_a_changed_state(problem):
    m, Ms, ref = problem
    d = WarmFK()
    d.setup(m, Ms, 1e-9)
    assert err(d.compute_field(), ref.compute_field()) < 2e-5
    m.f.x.array[:] = np.roll(m.f.x.array, 3)
    assert err(d.compute_field(), ref.compute_field()) < 2e-5
