"""muMAG Standard Problem 4 (field 1) with the dense and the FMM demag.

A 500 x 125 x 3 nm permalloy film switches from its S-state in a field of
(-24.6, 4.3, 0) mT. Every solver starts from the same relaxed state, on the same
mesh. The published solution is that of ``examples/std_prob_4``.

    python dev/dolfinx/fmm/std_prob_4.py relax OUTPUT       # shared start state
    python dev/dolfinx/fmm/std_prob_4.py run SOLVER OUTPUT  # fk, fk-lu or fmm-lu
    python dev/dolfinx/fmm/std_prob_4.py plot OUTPUT        # std_prob_4.png
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

from skyrmion import BLUE, GRID, INK, ORANGE, SOLVERS, STYLE, time_fields

MS, A, GAMMA, MU0 = 8e5, 1.3e-11, 2.211e5, 4e-7 * np.pi
SIZE, CELLS = (500.0, 125.0, 3.0), (125, 32, 1)
FIELD = (-24.6e-3 / MU0, 4.3e-3 / MU0, 0)
SNAPSHOT, END, EVERY = 0.138e-9, 0.5e-9, 2e-12  # s
AQUA = "#00b894"
NAMES = {"fk": "Dense, Krylov\n(default)", "fk-lu": "Dense, LU", "fmm-lu": "FMM, LU"}
REFERENCE = (Path(__file__).resolve().parents[3]
             / "examples/std_prob_4/m_averages_ref_martinez.txt")


def simulation(label, m, alpha):
    import dolfinx.mesh as dm
    import finmag
    from mpi4py import MPI

    mesh = dm.create_box(MPI.COMM_WORLD, [np.zeros(3), np.array(SIZE)], CELLS)
    solver, solver_type = SOLVERS[label]
    start = time.perf_counter()
    sim = finmag.sim_with(
        mesh, Ms=MS, m_init=m, alpha=alpha, unit_length=1e-9, A=A,
        demag_solver=solver, demag_solver_type=solver_type,
        name="sp4_" + label.replace("-", "_"))
    sim.gamma = GAMMA
    sim.get_interaction("Demag").compute_field()
    return sim, time.perf_counter() - start


def relax(output):
    sim, _ = simulation("fmm-lu", (1, 0.25, 0.1), 1.0)
    sim.relax(stopping_dmdt=0.1)
    np.save(Path(output) / "start.npy", sim.m)
    print("start state:", sim.m_average, "after {:.2f} ns".format(sim.t * 1e9))


def run(label, output):
    sim, setup = simulation(label, np.load(Path(output) / "start.npy"), 0.02)
    sim.set_H_ext(FIELD)
    demag = sim.get_interaction("Demag")
    spent, rows, snapshots = time_fields(demag), [], []

    def record(sim):
        rows.append([sim.t, *sim.m_average])
        if abs(sim.t - SNAPSHOT) < EVERY / 4:
            snapshots.append(sim.m.reshape(3, -1).copy())

    sim.schedule(record, every=EVERY)
    start = time.perf_counter()
    sim.schedule(lambda sim: print("{}: {:.2f} ns after {:.0f} s".format(
        label, sim.t * 1e9, time.perf_counter() - start), flush=True), every=5e-11)
    sim.run_until(END)
    total = time.perf_counter() - start
    info = dict(
        solver=label, setup_s=setup, run_s=total, demag_s=sum(spent),
        fields=len(spent), field_ms=1e3 * float(np.median(spent)),
        nodes=sim.mesh.geometry.x.shape[0], boundary_nodes=len(demag._b2g_map),
        tetrahedra=sim.mesh.topology.index_map(3).size_local,
        settings=getattr(demag, "settings", None))
    np.savez(Path(output) / (label + ".npz"), rows=np.array(rows),
             snapshot=snapshots[0], m=sim.m.reshape(3, -1),
             x=sim.S1.tabulate_dof_coordinates(), info=json.dumps(info))
    print(json.dumps(info))


def crossing(t, m):
    """Time at which <m_x> first reaches zero, and <m_y> then."""
    i = int(np.flatnonzero(m[0] <= 0)[0])
    f = m[0, i - 1] / (m[0, i - 1] - m[0, i])
    return t[i - 1] + f * (t[i] - t[i - 1]), m[1, i - 1] + f * (m[1, i] - m[1, i - 1])


def draw(axes, x, m, colours, title):
    """The top surface, coloured by m_x, with arrows along the in-plane m."""
    top = x[:, 2] > SIZE[2] - 1e-6
    x, m = x[top], m[:, top]
    axes.tripcolor(x[:, 0], x[:, 1], m[0], cmap=colours, vmin=-1, vmax=1,
                   shading="gouraud", rasterized=True)
    dx, dy = SIZE[0] / CELLS[0], SIZE[1] / CELLS[1]
    i, j = np.round(x[:, 0] / dx).astype(int), np.round(x[:, 1] / dy).astype(int)
    some = (i % 5 == 3) & (j % 5 == 1)
    axes.quiver(x[some, 0], x[some, 1], m[0, some], m[1, some], color=INK,
                pivot="mid", scale=42, width=0.0026, headwidth=4)
    axes.set_aspect("equal")
    axes.set_title(title)
    axes.axis("off")


def run_times(axes, info, title):
    """Stacked columns: demag field and everything else, for each solver."""
    demag = np.array([info[k]["demag_s"] for k in SOLVERS])
    other = np.array([info[k]["run_s"] for k in SOLVERS]) - demag
    axes.bar(range(3), demag, 0.4, color=AQUA, edgecolor="white", lw=1.5, label="Demag field")
    axes.bar(range(3), other, 0.4, bottom=demag, color="#b9b9b9", edgecolor="white",
             lw=1.5, label="Everything else")
    for i, total in enumerate(demag + other):
        axes.annotate("{:.0f} s".format(total), (i, total), (0, 4),
                      textcoords="offset points", ha="center")
    axes.set_xticks(range(3), [NAMES[k] for k in SOLVERS])
    axes.set_title(title)
    axes.set_ylim(0, 1.3 * (demag + other).max())
    axes.grid(axis="y", color=GRID, lw=0.8)
    axes.legend(frameon=False, loc="upper right")


def plot(output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, Normalize

    runs = {k: np.load(Path(output) / (k + ".npz")) for k in SOLVERS}
    info = {k: json.loads(str(r["info"])) for k, r in runs.items()}
    dense, fmm = runs["fk-lu"], runs["fmm-lu"]
    published = np.loadtxt(REFERENCE, unpack=True)
    ns = 1e9 * dense["rows"][:, 0]

    plt.rcParams.update(STYLE)
    figure = plt.figure(figsize=(12, 9), dpi=130)
    grid = figure.add_gridspec(3, 6, height_ratios=(1, 1, 2.3), hspace=0.3, wspace=0.9,
                               left=0.06, right=0.97, top=0.95, bottom=0.07)
    colours = LinearSegmentedColormap.from_list("m", ["#1757ac", "#f0f0f0", "#c92e30"])
    for row, key, when in ((0, "snapshot", SNAPSHOT), (1, "m", END)):
        for place, run, name in ((slice(0, 3), dense, "dense matrix"),
                                 (slice(3, 6), fmm, "FMM")):
            draw(figure.add_subplot(grid[row, place]), run["x"], run[key], colours,
                 "At {:g} ns, {}".format(when * 1e9, name))
    bar = figure.colorbar(plt.cm.ScalarMappable(Normalize(-1, 1), colours),
                          cax=figure.add_axes([0.42, 0.525, 0.16, 0.011]),
                          orientation="horizontal", ticks=(-1, 0, 1))
    bar.outline.set_visible(False)
    bar.set_label("$m_x$", labelpad=-2)

    axes = figure.add_subplot(grid[2, :4])
    show = published[0] <= 1e9 * END
    for i, name in ((1, "$m_x$"), (2, "$m_y$"), (3, "$m_z$")):
        axes.plot(published[0, show], published[i, show], color="#b9b9b9", lw=6,
                  solid_capstyle="round", label="Published (Martinez et al.)" if i == 1 else None)
        axes.plot(ns, dense["rows"][:, i], color=BLUE, lw=2,
                  label="Dense matrix" if i == 1 else None)
        axes.plot(ns[::9], fmm["rows"][::9, i], "o", color=ORANGE, ms=6, mec="white",
                  mew=1, label="FMM" if i == 1 else None)
        axes.annotate(name, (ns[-1], dense["rows"][-1, i]), (8, 0),
                      textcoords="offset points", va="center", annotation_clip=False)
    axes.set_title("Average magnetisation")
    axes.set_xlabel("Time (ns)")
    axes.set_xlim(0, 1e9 * END)
    axes.grid(color=GRID, lw=0.8)
    axes.legend(frameon=False, loc="upper right")
    run_times(figure.add_subplot(grid[2, 4:]), info,
              "Time to simulate {:g} ns (s)".format(1e9 * END))
    figure.savefig(Path(output) / "std_prob_4.png")

    print("published  crossing {:.5f} ns, m_y {:.4f}".format(
        *crossing(published[0], published[1:])))
    for k, r in runs.items():
        rows = r["rows"]
        print("{:7s} setup {setup_s:.1f} s  run {run_s:.1f} s  demag {demag_s:.1f} s "
              "({fields} fields, {field_ms:.1f} ms)".format(k, **info[k]),
              " crossing {:.5f} ns, m_y {:.4f}".format(*crossing(1e9 * rows[:, 0], rows[:, 1:].T)),
              " largest difference from fk-lu: curves {:.1e}, m at {:g} ns {:.1e}, "
              "at the end {:.1e}".format(
                  np.abs(rows[:, 1:] - dense["rows"][:, 1:]).max(), 1e9 * SNAPSHOT,
                  *(np.linalg.norm(r[q] - dense[q], axis=0).max() for q in ("snapshot", "m"))))
    print(info["fmm-lu"])


if __name__ == "__main__":
    dict(relax=relax, run=run, plot=plot)[sys.argv[1]](*sys.argv[2:])
