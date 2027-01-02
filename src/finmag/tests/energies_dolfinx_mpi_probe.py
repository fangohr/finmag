"""Two-rank production gate for DOLFINx energy ownership and assembly."""

import json

import numpy as np
from dolfinx import fem, mesh
from mpi4py import MPI

from finmag.energies import DMI, CubicAnisotropy, Exchange, UniaxialAnisotropy, Zeeman
from finmag.energies.energy_base import mu0
from finmag.field import Field, owned_raw_to_blocked


def _node_rows(blocked):
    """Component-blocked (``xxx``) flat -> per-rank owned-vertex node rows.

    Task 31: each rank's ``compute_field()`` returns its OWNED nodes in
    component-blocked ``[x(v0)..x(vK), y(v0)..y(vK), z(v0)..z(vK)]`` order
    (over that rank's owned vertices only), so per-node ``(K, 3)`` rows are
    ``reshape((3, -1)).T``.
    """
    return blocked.reshape((3, -1)).T


def _function_from_blocked(space, blocked):
    """Rebuild a Field/Function on ``space`` from a component-blocked array.

    Inverts the ``xxx`` ordering (like ``EffectiveField.get_dolfin_function``),
    since the raw ``Field(space, array)`` constructor would interpret the
    blocked array as raw backend-order dofs and scramble the components.
    """
    field = Field(space)
    field.set_with_ordered_numpy_array_xxx(blocked)
    return field


def _assert_function_ghosts_match_owners(field):
    function_space = field.functionspace
    index_map = function_space.dofmap.index_map
    owned = index_map.size_local
    ghosts = index_map.num_ghosts
    block_size = function_space.dofmap.index_map_bs
    local_indices = np.arange(owned + ghosts, dtype=np.int32)
    global_indices = index_map.local_to_global(local_indices)
    values = field.local_array_with_ghosts().reshape((-1, block_size))

    owned_tables = function_space.mesh.comm.allgather(
        (global_indices[:owned], values[:owned].copy())
    )
    owner_values = {
        int(global_index): value
        for indices, table in owned_tables
        for global_index, value in zip(indices, table)
    }
    for global_index, ghost_value in zip(global_indices[owned:], values[owned:]):
        assert np.allclose(ghost_value, owner_values[int(global_index)])


def _assert_demag_repeated_solves_are_stateless(comm):
    """FK demag must give the same field for the same ``m``, however often and
    in whatever order it is solved.

    The phi_2 Laplace right-hand side is built once at setup and zeroed per
    solve (register P1). That vector is *ghosted*, so clearing only its owned
    entries would leave the previous solve's lifting contribution in the ghost
    region for the following ``ghostUpdate(ADD, REVERSE)`` to accumulate.
    This is a parallel-only corruption -- measured at 54% of the field with
    owned-only zeroing under two ranks, while a serial run is clean -- and FK
    demag has no other multi-rank coverage, so it is pinned here.

    This only checks that repeated solves agree, not that the parallel field is
    correct. It is not correct at present: each rank builds the BEM matrix from
    its own part of the boundary only.
    """
    from finmag.energies.demag.fk_demag import FKDemag
    from finmag.util.meshes import box

    domain = box(0, 0, 0, 10, 10, 10, maxh=4.0, save_result=False)
    Ms = Field(fem.functionspace(domain, ("DG", 0)), 8.6e5)
    S3 = fem.functionspace(domain, ("Lagrange", 1, (3,)))
    m = Field(S3, (1, 0, 0))
    demag = FKDemag()
    demag.setup(m, Ms, unit_length=1e-9)

    first = demag.compute_field().copy()

    # An asymmetric intermediate state, so a leaked contribution cannot cancel.
    m.set(lambda x: np.vstack(
        (np.sin(0.7 * x[0]), np.cos(0.4 * x[1]), 0.3 + 0.1 * x[2])))
    m.normalise()
    between = demag.compute_field().copy()

    m.set((1, 0, 0))
    again = demag.compute_field().copy()

    scale = max(float(np.max(np.abs(first))), 1e-300)
    changed = comm.allreduce(
        float(np.max(np.abs(between - first))) / scale, op=MPI.MAX)
    drift = comm.allreduce(
        float(np.max(np.abs(again - first))) / scale, op=MPI.MAX)
    assert changed > 1e-6, (
        "probe precondition: the intermediate m must change the demag field"
    )
    assert drift < 1e-12, (
        "demag repeated solves are not stateless: relative drift {:.3e} "
        "(the phi_2 right-hand side's ghost region was not cleared)".format(drift)
    )


def _assert_constants_changed_on_one_rank_are_used(m, Ms):
    """A constant changed on only one rank must be picked up by every rank."""
    comm = m.mesh().comm
    space = fem.functionspace(m.mesh(), ("Lagrange", 1))
    index_map = space.dofmap.index_map
    ghosted = set().union(*comm.allgather(set(index_map.ghosts.tolist())))
    owned = index_map.local_to_global(
        np.arange(index_map.size_local, dtype=np.int32))
    # A node of rank 0 that rank 1 holds no copy of.
    private = [i for i, node in enumerate(owned) if int(node) not in ghosted]
    assert comm.bcast(len(private), root=0) > 0

    def ready():
        energies = (
            UniaxialAnisotropy(4.0, (0.0, 0.0, 1.0)),
            CubicAnisotropy((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), 4.0),
        )
        for energy in energies:
            energy.setup(m, Ms)
        return energies

    def change(uniaxial, cubic):
        if comm.rank == 0:
            uniaxial.K2.f.x.array[private[0]] = 1.5
            cubic.K1.f.x.array[private[0]] = 9.0

    changed, reference = ready(), ready()
    before = [energy.compute_field() for energy in changed]
    change(*changed)
    change(*reference)  # changed before the first evaluation
    after = [energy.compute_field() for energy in changed]

    assert not changed[0]._K2_left_out, "the K2 term was not put back"
    for old, new, energy in zip(before, after, reference):
        assert any(comm.allgather(not np.allclose(new, old)))
        np.testing.assert_allclose(new, energy.compute_field(), rtol=1e-12)


def run_probe():
    comm = MPI.COMM_WORLD
    if comm.size != 2:
        raise RuntimeError("production energy MPI probe requires exactly two ranks")

    domain = mesh.create_unit_square(comm, 3, 3)
    vector_space = fem.functionspace(domain, ("Lagrange", 1, (3,)))
    scalar_space = fem.functionspace(domain, ("DG", 0))
    m = Field(
        vector_space,
        lambda x: np.vstack(
            (x[0], 2.0 * x[1], np.full(x.shape[1], 0.8))
        ),
        name="m",
    )
    Ms = Field(scalar_space, 2.5, name="Ms")

    applied_value = np.array((1.25, -2.5, 3.75))
    zeeman = Zeeman(applied_value)
    zeeman.setup(m, Ms, unit_length=2.0e-9)
    assert np.allclose(_node_rows(zeeman.compute_field()), applied_value)
    assert np.allclose(zeeman.average_field(), applied_value)
    zeeman_function = _function_from_blocked(vector_space, zeeman.compute_field())
    _assert_function_ghosts_match_owners(zeeman_function)
    energies = comm.allgather(zeeman.compute_energy())
    assert np.allclose(energies, energies[0])
    zeeman.set_value(
        lambda x: np.vstack(
            (1.0 + x[0], np.full(x.shape[1], 2.0), np.full(x.shape[1], 3.0))
        )
    )
    assert np.allclose(zeeman.average_field(), (1.5, 2.0, 3.0))

    exchange_1 = Exchange(5.0)
    exchange_2 = Exchange(5.0)
    exchange_1.setup(m, Ms, unit_length=1.0)
    exchange_2.setup(m, Ms, unit_length=2.0)
    H1 = exchange_1.compute_field()
    H2 = exchange_2.compute_field()
    owned_scalar_dofs = (
        vector_space.dofmap.index_map.size_local
        * vector_space.dofmap.index_map_bs
    )
    assert H1.shape == (owned_scalar_dofs,)
    assert np.max(np.abs(H1)) > 0.0
    assert np.allclose(H2, H1 / 4.0)
    assert np.isclose(exchange_1.compute_energy(), 25.0, rtol=1e-12)
    density = exchange_1.energy_density()
    local_density_energy = np.dot(density, exchange_1.nodal_volume_S1)
    density_energy = comm.allreduce(local_density_energy, op=MPI.SUM)
    assert np.isclose(
        density_energy, exchange_1.compute_energy(), rtol=1e-12, atol=1e-14
    )
    density_function = Field(exchange_1.S1, exchange_1.energy_density_function())
    _assert_function_ghosts_match_owners(density_function)
    exchange_function = _function_from_blocked(vector_space, H1)
    _assert_function_ghosts_match_owners(exchange_function)

    local_component_volume = exchange_1.nodal_volume_S3.reshape((-1, 3)).sum(0)
    global_component_volume = np.zeros(3)
    comm.Allreduce(local_component_volume, global_component_volume, op=MPI.SUM)
    assert np.allclose(global_component_volume, 1.0)

    # H1 is component-blocked (Task 31); pair with the blocked nodal volumes so
    # each component's owned volume-weighted sum contracts matching nodes.
    vol_blocked = owned_raw_to_blocked(
        exchange_1.m.functionspace, exchange_1.nodal_volume_S3
    )
    weighted = (H1 * vol_blocked).reshape((3, -1)).sum(1)
    global_weighted = np.zeros(3)
    comm.Allreduce(weighted, global_weighted, op=MPI.SUM)
    assert np.allclose(global_weighted, 0.0, atol=1e-8)

    # DMI (Task 13): unit_length**-1 field scaling (not the exchange-style
    # unit_length**-2), collective energy agreement across ranks, and an
    # owned/ghost-consistent field, using the same distributed ``m``/``Ms``.
    dmi_1 = DMI(5.0, dmi_type="auto")
    dmi_2 = DMI(5.0, dmi_type="auto")
    dmi_1.setup(m, Ms, unit_length=1.0)
    dmi_2.setup(m, Ms, unit_length=2.0)
    H_dmi_1 = dmi_1.compute_field()
    H_dmi_2 = dmi_2.compute_field()
    assert np.max(np.abs(H_dmi_1)) > 0.0
    assert np.allclose(H_dmi_2, H_dmi_1 / 2.0)
    dmi_energies = comm.allgather(dmi_1.compute_energy())
    assert np.allclose(dmi_energies, dmi_energies[0])
    dmi_function = _function_from_blocked(vector_space, H_dmi_1)
    _assert_function_ghosts_match_owners(dmi_function)

    dmi_reversed = DMI(-5.0, dmi_type="auto")
    dmi_reversed.setup(m, Ms, unit_length=1.0)
    assert np.isclose(
        dmi_reversed.compute_energy(), -dmi_1.compute_energy(), rtol=1e-12
    )

    try:
        DMI(1.0, dmi_type="D2D")
    except NotImplementedError as error:
        assert "D2D" in str(error)
    else:
        raise AssertionError("dmi_type='D2D' was not rejected by name")

    anisotropy = UniaxialAnisotropy(4.0, (0.0, 0.0, 1.0), K2=1.5)
    anisotropy.setup(m, Ms)
    anisotropy_values = _node_rows(anisotropy.compute_field())
    expected_z = (2.0 * 4.0 * 0.8 + 4.0 * 1.5 * 0.8**3) / (mu0 * 2.5)
    assert np.allclose(
        anisotropy_values, (0.0, 0.0, expected_z), rtol=1e-13, atol=1e-9
    )
    expected_anisotropy_energy = 4.0 * (1.0 - 0.8**2) - 1.5 * 0.8**4
    assert np.isclose(
        anisotropy.compute_energy(), expected_anisotropy_energy, rtol=1e-12
    )
    anisotropy_function = _function_from_blocked(vector_space, anisotropy.compute_field())
    _assert_function_ghosts_match_owners(anisotropy_function)

    # Cubic anisotropy (Task 14): collective energy agreement across ranks and
    # owned/ghost-consistent fields under *both* field paths -- the
    # assemble=True box-assemble weak-form derivative and the legacy-default
    # assemble=False native analytic field (fix round 1) -- exercised here with
    # the same distributed m/Ms already used above.
    cubic = CubicAnisotropy((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), 4.0, K2=1.0,
                            assemble=True)
    cubic.setup(m, Ms)
    H_cubic = cubic.compute_field()
    assert np.max(np.abs(H_cubic)) > 0.0
    cubic_energies = comm.allgather(cubic.compute_energy())
    assert np.allclose(cubic_energies, cubic_energies[0])
    cubic_function = _function_from_blocked(vector_space, H_cubic)
    _assert_function_ghosts_match_owners(cubic_function)

    cubic_default = CubicAnisotropy((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), 4.0,
                                    K2=1.0)  # default assemble=False
    cubic_default.setup(m, Ms)
    assert np.isfinite(cubic_default.compute_energy())
    H_cubic_default = cubic_default.compute_field()
    assert np.max(np.abs(H_cubic_default)) > 0.0
    cubic_default_function = _function_from_blocked(vector_space, H_cubic_default)
    _assert_function_ghosts_match_owners(cubic_default_function)

    invalid_ms = Field(scalar_space, 2.5)
    if comm.rank == 0:
        invalid_ms.f.x.array[0] = 0.0
    invalid_ms.f.x.scatter_forward()
    try:
        Exchange(5.0).setup(m, invalid_ms)
    except ValueError as error:
        assert "Ms must be positive" in str(error)
    else:
        raise AssertionError("a rank-local zero Ms value was not rejected")

    _assert_demag_repeated_solves_are_stateless(comm)
    _assert_constants_changed_on_one_rank_are_used(m, Ms)

    owned_blocks = vector_space.dofmap.index_map.size_local
    ghost_blocks = vector_space.dofmap.index_map.num_ghosts
    owned_by_rank = comm.gather(owned_blocks, root=0)
    ghosts_by_rank = comm.gather(ghost_blocks, root=0)
    if comm.rank == 0:
        print(
            json.dumps(
                {
                    "ghost_blocks_by_rank": ghosts_by_rank,
                    "mpi_size": comm.size,
                    "owned_blocks_by_rank": owned_by_rank,
                    "status": "ok",
                },
                sort_keys=True,
            )
        )


if __name__ == "__main__":
    run_probe()
