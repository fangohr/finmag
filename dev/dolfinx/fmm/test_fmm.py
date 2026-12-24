"""FMMBEM against the dense Lindholm BEM. Skipped unless build/libfmm.so exists."""
import os

import numpy as np
import pytest

from fmm_demag import HERE, FMMBEM, DoubleLayer, load, tune

if not os.path.exists(os.path.join(HERE, "build", "libfmm.so")):
    pytest.skip("FMM probe not built (see README.md)", allow_module_level=True)

import dolfinx.mesh as dm  # noqa: E402
from dolfinx import fem  # noqa: E402
from mpi4py import MPI  # noqa: E402

from finmag.energies.demag.fk_demag import FKDemag  # noqa: E402
from finmag.energies.demag.fk_demag_boundary import (  # noqa: E402
    boundary_bem_arrays, boundary_solid_angles)
from finmag.field import Field  # noqa: E402
from finmag.native.bem_arrays import compute_bem_fk_from_arrays  # noqa: E402


def err(a, b):
    return np.linalg.norm(a - b) / np.linalg.norm(b)


def box(cells, L):
    return dm.create_box(MPI.COMM_WORLD, [np.zeros(3), np.array(L, float)], cells)


@pytest.fixture(scope="module", params=[((12, 12, 12), (30, 30, 30)), ((30, 30, 2), (75, 75, 5))],
                ids=["cube", "film"])
def boundary(request):
    mesh = box(*request.param)
    S1 = fem.functionspace(mesh, ("Lagrange", 1))
    x, tri, b2g = boundary_bem_arrays(mesh, S1)
    diag = boundary_solid_angles(mesh, S1, b2g)
    B = np.asarray(compute_bem_fk_from_arrays(x, tri, b2g)[0])
    return x, tri, diag, B


def test_everything_near_reproduces_dense_matrix(boundary):
    x, tri, diag, B = boundary
    u = np.random.default_rng(0).random(len(x))
    assert err(DoubleLayer(x, tri, diag, theta=1e-9)(u), B @ u) < 1e-12


def test_constant_potential(boundary):
    # a closed surface's double layer of 1, plus the solid-angle term, is -1
    x, tri, diag, _ = boundary
    assert abs(DoubleLayer(x, tri, diag)(np.ones(len(x))) + 1).max() < 1e-4


def test_error_falls_with_order(boundary):
    x, tri, diag, B = boundary
    u = np.sin(x[:, 0] / 9) + x[:, 1] * x[:, 2] / 900
    op = DoubleLayer(x, tri, diag, theta=0.5, nq=6)
    e = [err(op.set_order(p)(u), B @ u) for p in range(4, load().max_order() + 1, 2)]
    assert all(b < a / 2 for a, b in zip(e, e[1:])), e
    assert e[2] < 1e-5 and e[-1] < 1e-6, e


@pytest.mark.parametrize("cells", [(10, 10, 10), (24, 24, 2)])
def test_field_and_energy_match_dense_fk(cells):
    L = 2.5 * np.array(cells)
    mesh = box(cells, L)
    m = Field(fem.functionspace(mesh, ("Lagrange", 1, (3,))),
              lambda x: np.array([L[1]/2 - x[1], x[0] - L[0]/2, 0*x[0] + 3]), normalised=True)
    Ms = Field(fem.functionspace(mesh, ("DG", 0)), 8.6e5)
    a, b = FKDemag(), FMMBEM()
    for d in (a, b):
        d.setup(m, Ms, 1e-9)
    assert err(b.compute_field(), a.compute_field()) < 2e-4
    assert abs(b.compute_energy() / a.compute_energy() - 1) < 1e-4


@pytest.mark.parametrize("tol", [1e-3, 1e-5, 1e-7])
def test_tuned_operator_meets_tolerance(boundary, tol):
    x, tri, diag, B = boundary
    op, info = tune(x, tri, diag, tol)
    # a different potential, at every node, not just the tuning samples
    u = np.cos(x[:, 0] / 12) + x[:, 1] / 30
    assert err(op(u), B @ u) < 3 * tol, info


def test_bad_order_is_refused():
    with pytest.raises(ValueError):
        FMMBEM_order = load().max_order() + 1
        DoubleLayer(np.eye(3), [[0, 1, 2]], np.zeros(3), order=FMMBEM_order)
