"""Periodic boundaries of the magnetisation, ``Simulation(pbc='1d'/'2d')``.

``pbc_legacy.npz`` holds ``m`` and the exchange and DMI fields and energies of
legacy finmag (commit ba928093, FEniCS 2019.1, whose ``constrained_domain`` has a
single unknown for paired nodes), at every node of a 40x30 rectangle and a
40x30x6 box. The tests named under "master's tests" are transcribed from master.
"""

import logging
import os
from xml.etree import ElementTree

import numpy as np
import pytest
from dolfinx import fem, mesh as dmesh
from mpi4py import MPI

from finmag import Simulation, sim_with
from finmag.energies import DMI, Demag, Exchange, Zeeman
from finmag.energies.demag import MacroGeometry
from finmag.field import Field
from finmag.util.fileio import Tablereader
from finmag.util.pbc2d import PeriodicBoundary1D, PeriodicBoundary2D

LEGACY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pbc_legacy.npz")
SIZE = (40.0, 30.0, 6.0)
CELLS = (5, 4, 2)


def _rectangle(size, cells):
    return dmesh.create_rectangle(
        MPI.COMM_WORLD, [(0.0, 0.0), tuple(map(float, size))], list(cells))


def _box(size=SIZE, cells=CELLS):
    return dmesh.create_box(
        MPI.COMM_WORLD, [(0.0, 0.0, 0.0), tuple(map(float, size))], list(cells))


def _periodic_field(mesh, boundary, value, shape=()):
    space = fem.functionspace(mesh, ("Lagrange", 1) + ((shape,) if shape else ()))
    return Field(boundary(mesh).constrain(space), value)


def _match(x, points):
    """The index in ``x`` of each of ``points``."""
    x = x[:, :points.shape[1]]
    distance = np.linalg.norm(x[None] - points[:, None], axis=2)
    assert distance.min(axis=1).max() < 1e-6
    return distance.argmin(axis=1)


def _wavy(p):
    """Periodic over SIZE, different at every distinct node."""
    x, y = 2 * np.pi * p[0] / SIZE[0], 2 * np.pi * p[1] / SIZE[1]
    return np.array([np.sin(x) + 0.3 * np.cos(y), np.cos(x + y),
                     0.7 + 0.5 * np.sin(y) * np.cos(x) + 0.05 * p[2]])


def _simulation(pbc="2d", m=_wavy, mesh=None, **kwargs):
    options = dict(Ms=8e5, unit_length=1e-9, demag_solver=None, name="pbc")
    options.update(kwargs)
    return sim_with(_box() if mesh is None else mesh, m_init=m, pbc=pbc, **options)


# -- master's tests ---------------------------------------------------------

def test_pbc1d_2dmesh():
    M = _periodic_field(_rectangle((1, 1), (2, 2)), PeriodicBoundary1D,
                        lambda x: np.cos(x[0]))
    assert abs(M((0, 0.1)) - M((1, 0.1))) < 1e-15
    assert abs(M((0, 0)) - M((1, 0))) < 1e-15
    assert abs(M((0, 1)) - M((1, 1))) < 2e-15


def test_pbc2d_2dmesh():
    M = _periodic_field(_rectangle((1, 1), (2, 2)), PeriodicBoundary2D,
                        lambda x: np.cos(x[0]) + x[1])
    assert abs(M((0, 0.1)) - M((1, 0.1))) < 1e-15
    assert abs(M((0, 0)) - M((1, 0))) < 1e-15
    assert abs(M((0, 0)) - M((1, 1))) < 5e-15


def test_pbc2d_3dmesh():
    M = _periodic_field(_box((1, 1, 1), (2, 2, 1)), PeriodicBoundary2D,
                        lambda x: np.cos(x[0]) + x[1])
    assert abs(M((0, 0, 0)) - M((1, 0, 0))) < 1e-15
    assert abs(M((0, 0, 0)) - M((1, 1, 0))) < 1e-15
    assert abs(M((0, 0.1, 0)) - M((1, 0.1, 0))) < 1e-15
    assert abs(M((0, 0, 0)) - M((0.5, 0.5, 0))) > 0.1
    assert abs(M((0, 0, 1)) - M((0.5, 0.5, 1))) > 0.1


def test_pbc2d_3dmesh2():
    M = _periodic_field(
        _box((1, 1, 1), (2, 2, 1)), PeriodicBoundary2D,
        lambda x: np.array([np.cos(x[0] + x[2]), np.sin(x[0] + x[2]), 0.0]), (3,))
    # master only printed this difference; the corners must agree
    assert np.allclose(M((0, 0, 1)), M((1, 1, 1)), atol=1e-15)


def test_dmi_pbc2d():
    # <- energies/dmi_test.py (an expected failure in master)
    mesh = _box((1, 1, 0.1), (2, 2, 1))
    m = _periodic_field(mesh, PeriodicBoundary2D, (0.0, 0.0, 1.0), (3,))
    dmi = DMI(1)
    dmi.setup(m, Field(fem.functionspace(mesh, ("DG", 0)), 1.0))
    assert np.max(np.abs(dmi.compute_field())) < 1e-9


def test_dmi_pbc2d_1D():
    # <- energies/dmi_test.py
    sim = Simulation(_rectangle((20, 2), (10, 1)), 8.6e5, pbc="2d", unit_length=1e-9)
    sim.set_m(lambda p: [0.5, 0, 1] if p[0] < 10 else [-0.5, 0, -1])
    sim.add(Exchange(1.3e-11))
    sim.add(DMI(5e-3))
    sim.relax(stopping_dmdt=0.0001)
    mx = [sim.m_field.probe([x + 0.5, 1])[0] for x in range(20)]
    assert np.max(np.abs(mx)) < 1e-6


def test_compute_skyrmion_number_2d_pbc():
    # <- util/dmi_helper_test.py
    sim = Simulation(_rectangle((100, 100), (40, 40)), 8.6e5, pbc="2d",
                     unit_length=1e-9)
    sim.set_m(lambda p: (0, 0, -1) if (p[0] - 50) ** 2 + (p[1] - 50) ** 2 < 15 ** 2
              else (0, 0, 1))
    sim.add(Exchange(1.3e-11))
    sim.add(DMI(D=4e-3))
    sim.add(Zeeman((0, 0, 0.45 * 8.6e5)))
    sim.do_precession = False
    sim.relax(stopping_dmdt=1, dt_limit=1e-9)
    # master's compute_skyrmion_number_2d has the opposite sign
    assert -1.0 < -sim.skyrmion_number() < -0.95


# -- arrays: the same lengths as in legacy finmag ---------------------------

@pytest.mark.parametrize("pbc, distinct", [(None, 90), ("1d", 75), ("2d", 60)])
def test_arrays_have_the_lengths_of_legacy(pbc, distinct):
    sim = _simulation(pbc, A=1.3e-11, D=3e-3, H_ext=(0, 0, 1e5))
    sim.alpha = lambda x: 0.1 + 0.01 * x[2]
    assert sim.m.shape == sim.dmdt.shape == (3 * distinct,)
    assert sim.effective_field().shape == sim.llg.M.shape == (3 * distinct,)
    for name in sim.interactions():
        assert sim.get_interaction(name).compute_field().shape == (3 * distinct,)
    assert sim.alpha.shape == (distinct,)
    # these cover the whole mesh in legacy too
    assert sim.m_field.get_ordered_numpy_array_xxx().shape == (270,)
    assert sim.m_field.get_ordered_numpy_array_xyz().shape == (270,)
    assert sim.m_field.coords_and_values()[1].shape == (90, 3)


def test_m_belongs_to_the_distinct_nodes():
    sim = _simulation()
    x = sim.mesh.geometry.x[sim.pbc.nodes]
    assert x[:, 0].max() < SIZE[0] and x[:, 1].max() < SIZE[1]
    expected = np.array([_wavy(p) / np.linalg.norm(_wavy(p)) for p in x]).T
    assert np.allclose(sim.m.reshape((3, -1)), expected, atol=1e-14)


@pytest.mark.parametrize("whole_mesh", [False, True])
def test_m_can_be_set_from_an_array(whole_mesh):
    sim, other = _simulation(), _simulation(m=(0, 0, 1))
    other.set_m(sim.m_field.get_ordered_numpy_array_xxx() if whole_mesh else sim.m)
    assert np.allclose(other.m, sim.m, atol=1e-15)
    other.m = sim.m
    assert np.allclose(other.m, sim.m, atol=1e-15)
    with pytest.raises(ValueError):
        sim.set_m(sim.m[:-3])


# -- fields -----------------------------------------------------------------

@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("pbc", ["1d", "2d"])
def test_exchange_and_dmi_equal_legacy(dim, pbc):
    legacy, key = np.load(LEGACY), "{}_{}_".format(dim, pbc)
    mesh = _rectangle(SIZE[:2], CELLS[:2]) if dim == 2 else _box()
    order = _match(legacy[key + "x"], mesh.geometry.x[:, :dim])
    sim = _simulation(pbc, legacy[key + "m"][order].T.reshape(-1), mesh,
                      A=1.3e-11, D=3e-3)
    assert sim.m.size == legacy[key + "m_size"]
    for name in ("Exchange", "DMI"):
        H = Field(sim.S3, sim.get_field_as_dolfin_function(name))
        expected = legacy[key + name][order]
        assert np.allclose(H.coords_and_values()[1], expected, rtol=0,
                           atol=1e-10 * abs(expected).max())
        assert sim.compute_energy(name) == pytest.approx(
            float(legacy[key + name + "_E"]), rel=1e-10)


@pytest.mark.parametrize("pbc, repeats", [("1d", (3, 1)), ("2d", (3, 3))])
def test_local_terms_equal_the_middle_of_a_larger_mesh(pbc, repeats):
    """Also covers what legacy could not provide: the Zhang-Li gradient."""
    def m(p):
        y = 0.0 if pbc == "1d" else p[1]
        return _wavy((p[0], y, p[2])) * (1, 1, 1 + (0.02 * p[1] if pbc == "1d" else 0))

    size = [s * n for s, n in zip(SIZE, repeats + (1,))]
    cells = [c * n for c, n in zip(CELLS, repeats + (1,))]
    small = _simulation(pbc, m, A=1.3e-11, D=3e-3)
    large = _simulation(None, m, _box(size, cells), A=1.3e-11, D=3e-3)
    x = small.mesh.geometry.x[small.pbc.nodes]
    middle = [SIZE[0], SIZE[1] if pbc == "2d" else 0.0, 0.0]
    nodes = _match(large.mesh.geometry.x, x + middle)
    for sim in (small, large):
        sim.set_zhangli(J_profile=(1e12, 5e11, 0), P=0.5, beta=0.02)

    def terms(sim):
        yield "Exchange", sim.get_interaction("Exchange").compute_field()
        yield "DMI", sim.get_interaction("DMI").compute_field()
        yield "gradient", sim.llg._compute_zhangli_gradient().ravel()
        yield "dmdt", sim.llg.solve(0.0)

    for (name, a), (_, b) in zip(terms(small), terms(large)):
        a, b = a.reshape((3, -1)), b.reshape((3, -1))[:, nodes]
        assert abs(a - b).max() < 1e-10 * abs(b).max(), name


SHIFT = (3, 2)  # in cells


def _shifted(p):
    return _wavy([p[i] - SHIFT[i] * SIZE[i] / CELLS[i] for i in (0, 1)] + [p[2]])


def _undo_shift(sim, values):
    """``values`` moved back by SHIFT, through the periodic boundary."""
    x = sim.mesh.geometry.x[sim.pbc.nodes]
    moved = x.copy()
    for i in (0, 1):
        moved[:, i] = np.mod(np.round(x[:, i] + SHIFT[i] * SIZE[i] / CELLS[i], 9),
                             SIZE[i])
    return values.reshape((3, -1))[:, _match(x, moved)].ravel()


@pytest.mark.parametrize("backend", ["sundials", "scipy"])
def test_shifting_the_state_shifts_the_dynamics(backend):
    """No node is special once the boundaries are periodic."""
    def run(m):
        sim = _simulation(m=m, A=1.3e-11, D=2e-3, K1=4e5, K1_axis=(0, 0, 1),
                          H_ext=(1e4, 2e4, 3e4), alpha=0.1,
                          integrator_backend=backend)
        start = sim.m.copy()
        sim.set_tol(1e-9, 1e-9)
        sim.run_until(2e-12)
        assert abs(sim.m - start).max() > 0.1
        return sim

    a, b = run(_wavy), run(_shifted)
    assert abs(a.m - _undo_shift(b, b.m)).max() < 1e-6
    assert a.total_energy() == pytest.approx(b.total_energy(), rel=1e-6)


# -- demag ------------------------------------------------------------------

def test_fmm_demag_is_that_of_an_infinite_film_by_default():
    sim = _simulation(m=(0, 0, 1), demag_solver="FMM", demag_solver_type="LU")
    demag = sim.get_interaction("Demag")
    assert (demag.macrogeometry.nx, demag.macrogeometry.ny) == (1001, 1001)
    H = demag.compute_field().reshape((3, -1)) / 8e5
    assert abs(H - np.array([[0.0], [0.0], [-1.0]])).max() < 1e-3
    sim.set_m((1, 0, 0))
    assert abs(demag.compute_field()).max() / 8e5 < 1e-3


def test_fmm_demag_tiles_only_the_periodic_direction():
    sim = _simulation("1d", m=(1, 0, 0), demag_solver="FMM", demag_solver_type="LU")
    demag = sim.get_interaction("Demag")
    assert (demag.macrogeometry.nx, demag.macrogeometry.ny) == (1001, 1)
    assert abs(demag.compute_field()).max() / 8e5 < 1e-3


def test_demag_energy_of_a_magnetisation_wave_in_an_infinite_film():
    """m turns in the plane along x; only its x component has charges.

    Their energy density is mu0 Ms^2 / 4 * (1 - (1 - exp(-k t)) / (k t)).
    """
    k, t = 2 * np.pi / 40.0, 6.0
    analytic = (np.pi * 1e-7 * 8e5 ** 2 * (1 - (1 - np.exp(-k * t)) / (k * t))
                * 40.0 * 10.0 * t * 1e-27)
    errors = []
    for n in (1, 2):
        sim = _simulation(
            m=lambda p: (np.cos(k * p[0]), np.sin(k * p[0]), 0),
            mesh=_box((40, 10, t), (16 * n, 4 * n, 3 * n)),
            demag_solver="FMM", demag_solver_type="LU")
        errors.append(sim.compute_energy("Demag") / analytic - 1)
    # measured: -7.1e-2, -1.8e-2, and -4.7e-3 for n = 4, so second order
    assert abs(errors[1]) < 0.025
    assert abs((4 * errors[1] - errors[0]) / 3) < 2e-3


@pytest.mark.parametrize("solver", ["LU", "Krylov"])
def test_shifting_the_state_shifts_the_demag_field(solver):
    """The periodic faces are not special for the demag either."""
    options = dict(demag_solver="FMM", demag_solver_type=solver)
    if solver == "Krylov":
        options["demag_solver_params"] = {
            p: {"absolute_tolerance": 1e-12, "relative_tolerance": 1e-10}
            for p in ("phi_1", "phi_2")}
    a, b = _simulation(m=_wavy, **options), _simulation(m=_shifted, **options)
    H, K = (s.get_interaction("Demag").compute_field() for s in (a, b))
    assert abs(H).max() > 0.1 * 8e5
    assert abs(H - _undo_shift(b, K)).max() < 1e-5 * 8e5


def test_demag_can_be_set_up_again():
    sim = _simulation(demag_solver="FMM", demag_solver_type="LU")
    demag = sim.get_interaction("Demag")
    before = demag.compute_field()
    demag.setup(sim.m_field, sim.Ms, 1e-9)
    assert np.allclose(demag.compute_field(), before, rtol=0, atol=1e-8 * 8e5)


def test_dense_and_fmm_demag_agree():
    options = dict(nx=3, ny=3, demag_solver_type="LU")
    dense = _simulation(demag_solver="FK", **options).get_interaction("Demag")
    fmm = _simulation(demag_solver="FMM", **options).get_interaction("Demag")
    assert abs(dense.compute_field() - fmm.compute_field()).max() < 1e-4 * 8e5


def test_dense_demag_needs_a_number_of_tiles():
    with pytest.raises(ValueError, match="number of tiles"):
        _simulation(demag_solver="FK")
    sim = _simulation()
    sim.add(Demag(macrogeometry=MacroGeometry(nx=3, ny=3)))
    assert np.isfinite(sim.compute_energy("Demag"))


def test_treecode_demag_is_refused():
    with pytest.raises(NotImplementedError, match="Treecode"):
        _simulation().add(Demag(solver="Treecode"))


@pytest.mark.parametrize("tiles, message", [
    (dict(nx=3, ny=1), "single tile"),
    (dict(nx=3, ny=3, dx=50.0), "gaps between them")])
def test_demag_that_does_not_match_the_boundary_warns(
        caplog, monkeypatch, tiles, message):
    # finmag does not pass messages to the root logger, where caplog listens
    # before pytest 9.2.
    monkeypatch.setattr(logging.getLogger("finmag"), "propagate", True)
    with caplog.at_level("WARNING", logger="finmag"):
        _simulation().add(Demag(macrogeometry=MacroGeometry(**tiles)))
    assert message in caplog.text


# -- output -----------------------------------------------------------------

@pytest.fixture
def stepped(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    sim = _simulation(A=1.3e-11, D=2e-3, H_ext=(0, 0, 1e5))
    sim.run_until(1e-12)
    return sim


def _expected_on_mesh(sim, values):
    """All nodes of the mesh, worked out from the distinct ones by position."""
    x = sim.mesh.geometry.x.copy()
    for i in (0, 1):
        x[abs(x[:, i] - SIZE[i]) < 1e-9, i] = 0.0
    nodes = _match(sim.mesh.geometry.x[sim.pbc.nodes], x)
    return values.reshape((3, -1))[:, nodes].T


@pytest.mark.parametrize("name", ["m", "Exchange", "DMI", "Zeeman"])
def test_saved_fields_cover_the_whole_mesh(stepped, name):
    sim = stepped
    values = (sim.m if name == "m" else sim.get_interaction(name).compute_field())
    expected = _expected_on_mesh(sim, values)
    sim.save_field(name, "field.npy")
    assert np.array_equal(np.load("field.npy").reshape((-1, 3)), expected)

    f = Field(sim.S3, sim.get_field_as_dolfin_function(name), name=name)
    f.save_hdf5("field.h5")
    f.close_hdf5()
    for space in (sim.S3, fem.functionspace(sim.mesh, ("Lagrange", 1, (3,)))):
        again = Field.from_hdf5(space, "field.h5")
        assert np.array_equal(again.coords_and_values()[1], expected)


@pytest.mark.parametrize("name", ["m", "Exchange"])
def test_vtk_files_cover_the_whole_mesh(stepped, name):
    sim = stepped
    values = sim.m if name == "m" else sim.get_interaction(name).compute_field()
    sim.save_field_to_vtk(name, "field.pvd")
    piece, = [f for f in os.listdir(".") if f.endswith(".vtu")]
    tree = ElementTree.parse(piece)

    def array(path):
        return np.array(tree.find(path).text.split(), dtype=float).reshape((-1, 3))

    points = array(".//Points/DataArray")
    written = array(".//PointData/DataArray[@Name='{}']".format(name))
    order = _match(sim.mesh.geometry.x, points)
    assert len(points) == 90
    assert np.allclose(written, _expected_on_mesh(sim, values)[order],
                       rtol=1e-12, atol=0)


def test_xdmf_file_covers_the_whole_mesh(stepped):
    h5py = pytest.importorskip("h5py")
    stepped.save_vtk("m.xdmf")
    stepped.m_field.close_xdmf()
    with h5py.File("m.h5", "r") as f:
        x = f["Mesh"][list(f["Mesh"])[0]]["geometry"][()]
        group = f["Function"]
        while not isinstance(group, h5py.Dataset):
            group = group[list(group)[0]]
        written = group[()]
    order = _match(stepped.mesh.geometry.x, x)
    assert np.allclose(written, _expected_on_mesh(stepped, stepped.m)[order],
                       rtol=1e-12, atol=0)


def test_restart_and_averages(stepped):
    sim = stepped
    sim.save_averages()
    table = Tablereader(sim.ndtfilename)
    for i, axis in enumerate("xyz"):
        assert np.ravel(table["m_" + axis])[-1] == pytest.approx(
            sim.m_average[i], rel=1e-10)
    sim.save_restart_data("restart.npz")
    again = _simulation(m=(0, 0, 1), A=1.3e-11, D=2e-3, H_ext=(0, 0, 1e5))
    again.restart("restart.npz")
    assert np.allclose(again.m, sim.m, atol=1e-15) and again.t == sim.t
    again.run_until(2e-12)
    sim.run_until(2e-12)
    assert abs(again.m - sim.m).max() < 1e-5


def test_average_field_counts_paired_nodes_once():
    sim = _simulation(H_ext=lambda p: _wavy(p), A=1.3e-11)
    for name in ("Zeeman", "Exchange"):
        term = sim.get_interaction(name)
        mean = term.compute_field().reshape((3, -1)).mean(axis=1)
        assert np.allclose(term.average_field(), mean, rtol=1e-10,
                           atol=1e-10 * abs(term.compute_field()).max())


def test_probing_is_continuous_through_the_boundary(stepped):
    ends = stepped.probe_field("m", [[0, 11.0, 2.0], [SIZE[0], 11.0, 2.0]])
    assert np.allclose(ends[0], ends[1], atol=1e-14)


# -- pins, relaxation, refusals ---------------------------------------------

@pytest.mark.parametrize("far_side", [False, True])
def test_pinning_either_side_pins_the_node(far_side):
    sim = _simulation(H_ext=(0, 0, 1e6))
    corner = (SIZE[0], SIZE[1], 0.0) if far_side else (0.0, 0.0, 0.0)
    sim.pins = lambda p: np.linalg.norm(np.asarray(p) - corner) < 1e-6
    start = sim.m.reshape((3, -1)).copy()
    sim.run_until(1e-12)
    moved = abs(sim.m.reshape((3, -1)) - start).max(axis=0) > 0
    pinned = _match(sim.mesh.geometry.x[sim.pbc.nodes], np.zeros((1, 3)))
    assert np.array_equal(np.flatnonzero(~moved), pinned)


def test_spiral_relaxes_to_its_natural_period():
    """The film's edges no longer twist the magnetisation."""
    sim = _simulation(m=lambda p: (0.1, 0.05 * np.cos(p[0]), 1), A=1.3e-11, D=1e-3,
                      K1=8e5, K1_axis=(0, 0, 1), alpha=1.0)
    sim.do_precession = False
    sim.relax(stopping_dmdt=1.0)
    assert abs(sim.m.reshape((3, -1))[2] - 1).max() < 1e-4
    free = _simulation(None, m=(0.1, 0, 1), A=1.3e-11, D=1e-3, K1=8e5,
                       K1_axis=(0, 0, 1), alpha=1.0)
    free.do_precession = False
    free.relax(stopping_dmdt=1.0)
    assert abs(free.m.reshape((3, -1))[2] - 1).max() > 1e-3


def test_unmatched_faces_are_refused():
    mesh = _box()
    x = mesh.geometry.x
    node = np.flatnonzero((x[:, 0] == SIZE[0]) & (x[:, 1] == SIZE[1] / 2))[0]
    x[node, 1] += 0.5
    with pytest.raises(ValueError, match="same nodes and facets"):
        Simulation(mesh, 8e5, pbc="1d")


def test_matching_nodes_with_different_facets_are_refused():
    points = np.array([(x, y, z) for x in (0.0, 1.0) for y in (0.0, 1.0)
                       for z in (0.0, 1.0)])
    # five tetrahedra: the diagonals of opposite faces of the cube cross
    cells = np.array([(0, 1, 2, 4), (3, 1, 2, 7), (5, 1, 4, 7), (6, 2, 4, 7),
                      (1, 2, 4, 7)])
    import basix.ufl
    mesh = dmesh.create_mesh(MPI.COMM_WORLD, cells, basix.ufl.element(
        "Lagrange", "tetrahedron", 1, shape=(3,)), points)
    with pytest.raises(ValueError, match="same nodes and facets"):
        Simulation(mesh, 8e5, pbc="1d")


def test_unknown_pbc_is_refused():
    with pytest.raises(ValueError, match="'1d' or '2d'"):
        Simulation(_box(), 8e5, pbc="3d")


def test_simulation_without_pbc_shares_the_mesh_unchanged():
    """Periodicity belongs to a simulation, not to its mesh."""
    mesh = _box()
    before = _simulation(None, mesh=mesh, A=1.3e-11).effective_field()
    _simulation("2d", mesh=mesh, A=1.3e-11).effective_field()
    assert np.array_equal(
        _simulation(None, mesh=mesh, A=1.3e-11).effective_field(), before)
