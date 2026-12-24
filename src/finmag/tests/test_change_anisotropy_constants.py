"""Changing an anisotropy constant after setup gives the same results as
starting with the new value."""
import numpy as np
import pytest
from dolfinx import fem, mesh
from mpi4py import MPI

from finmag.energies import CubicAnisotropy, UniaxialAnisotropy
from finmag.field import Field

BOX = mesh.create_box(
    MPI.COMM_WORLD, [np.zeros(3), np.array([3.0, 2.0, 1.0])], [3, 2, 1])


def uniaxial(K1, K2):
    return UniaxialAnisotropy(K1, (0, 0.6, 0.8), K2=K2)


def cubic(K1, K2):
    return CubicAnisotropy((1, 0, 0), (0, 1, 0), K1, K2)


def cubic_assembled(K1, K2):
    return CubicAnisotropy((1, 0, 0), (0, 1, 0), K1, K2, assemble=True)


def cubic_K3(K1, K3):
    return CubicAnisotropy((1, 0, 0), (0, 1, 0), K1, 0.0, K3)


def ready(energy):
    m = Field(fem.functionspace(BOX, ("Lagrange", 1, (3,))), name="m")
    m.set(lambda x: np.array([0.3 + 0.1 * x[0], 0.5 - 0.1 * x[1], 0.7]))
    m.normalise()
    Ms = Field(fem.functionspace(BOX, ("DG", 0)), 8e5)
    energy.setup(m, Ms, unit_length=1e-9)
    return energy


def by_set(field, value):
    field.set(value)


def by_array(field, value):
    field.f.x.array[:] = value


@pytest.mark.parametrize("change", [by_set, by_array])
@pytest.mark.parametrize("name, before, after", [
    ("K1", (5e4, 0.0), (9e4, 0.0)),
    ("K1", (5e4, 2e4), (9e4, 2e4)),
    ("K2", (5e4, 2e4), (5e4, 7e4)),
    ("K2", (5e4, 2e4), (5e4, 0.0)),
    ("K2", (5e4, 0.0), (5e4, 7e4)),
])
@pytest.mark.parametrize("make", [uniaxial, cubic, cubic_assembled])
def test_changed_constant_is_used(make, name, before, after, change):
    changed, expected = ready(make(*before)), ready(make(*after))
    changed.compute_field()
    change(getattr(changed, name), after[("K1", "K2").index(name)])

    for quantity in ("compute_field", "compute_energy", "energy_density"):
        np.testing.assert_allclose(
            getattr(changed, quantity)(), getattr(expected, quantity)(),
            rtol=1e-12, atol=1e-30, err_msg=quantity)


def test_changed_K3_of_cubic_anisotropy_is_used():
    changed, expected = ready(cubic_K3(5e4, 0.0)), ready(cubic_K3(5e4, 7e4))
    changed.compute_field()
    changed.K3.set(7e4)
    np.testing.assert_allclose(
        changed.compute_field(), expected.compute_field(), rtol=1e-12)


def test_changed_K2_on_part_of_the_mesh_is_used():
    changed = ready(uniaxial(5e4, 0.0))
    expected = ready(uniaxial(5e4, lambda x: 7e4 * (x[0] > 2.5)))
    changed.K2.set(lambda x: 7e4 * (x[0] > 2.5))
    np.testing.assert_allclose(
        changed.compute_field(), expected.compute_field(), rtol=1e-12)
