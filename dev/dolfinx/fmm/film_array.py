"""An array of Standard Problem 4 films, with the dense and the FMM periodic demag.

The film of ``std_prob_4.py`` switches in the same field, alone and with
neighbours 20 nm away on all sides that do as it does. Every run starts from
the relaxed state of the film alone.

    python dev/dolfinx/fmm/std_prob_4.py relax OUTPUT      # shared start state
    python dev/dolfinx/fmm/film_array.py run RUN OUTPUT    # each of RUNS
    python dev/dolfinx/fmm/film_array.py plot OUTPUT       # film_array.png
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

from skyrmion import BLUE, GRID, INK, ORANGE, STYLE, time_fields
from std_prob_4 import A, AQUA, CELLS, FIELD, GAMMA, MS, SIZE, crossing

GAP, END, EVERY = 20.0, 0.2e-9, 2e-12  # nm, s, s
RUNS = {"alone": ("FMM", 1), "fmm-5": ("FMM", 5), "fmm-1001": ("FMM", 1001),
        "fk-5": ("FK", 5)}


def run(label, output):
    import dolfinx.mesh as dm
    import finmag
    from mpi4py import MPI

    solver, tiles = RUNS[label]
    mesh = dm.create_box(MPI.COMM_WORLD, [np.zeros(3), np.array(SIZE)], CELLS)
    start = time.perf_counter()
    sim = finmag.sim_with(
        mesh, Ms=MS, m_init=np.load(Path(output) / "start.npy"), alpha=0.02,
        unit_length=1e-9, A=A, H_ext=FIELD, demag_solver=solver,
        demag_solver_type="LU", nx=tiles, ny=tiles, spacing_x=SIZE[0] + GAP,
        spacing_y=SIZE[1] + GAP, name="array_" + label.replace("-", "_"))
    sim.gamma = GAMMA
    demag = sim.get_interaction("Demag")
    demag.compute_field()
    setup = time.perf_counter() - start

    spent, rows = time_fields(demag), []
    sim.schedule(lambda sim: rows.append([sim.t, *sim.m_average]), every=EVERY)
    start = time.perf_counter()
    sim.schedule(lambda sim: print("{}: {:.2f} ns after {:.0f} s".format(
        label, sim.t * 1e9, time.perf_counter() - start), flush=True), every=2e-11)
    sim.run_until(END)
    total = time.perf_counter() - start
    info = dict(solver=label, setup_s=setup, run_s=total, demag_s=sum(spent),
                fields=len(spent), field_ms=1e3 * float(np.median(spent)),
                boundary_nodes=len(demag._b2g_map),
                settings=getattr(demag, "settings", None))
    np.savez(Path(output) / (label + ".npz"), rows=np.array(rows),
             m=sim.m.reshape(3, -1), x=sim.S1.tabulate_dof_coordinates(),
             info=json.dumps(info))
    print(json.dumps(info))


def draw(axes, x, m, colours, title, neighbours):
    """The top surface, coloured by m_x, with arrows; its neighbours are faded."""
    from matplotlib.colors import ListedColormap

    top = x[:, 2] > SIZE[2] - 1e-6
    x, m = x[top], m[:, top]
    pitch = np.array(SIZE[:2]) + GAP
    faded = ListedColormap(1 - 0.35 * (1 - colours(np.linspace(0, 1, 256))[:, :3]))
    for i in (-1, 0, 1) if neighbours else (0,):
        for j in (-1, 0, 1) if neighbours else (0,):
            axes.tripcolor(x[:, 0] + i * pitch[0], x[:, 1] + j * pitch[1], m[0],
                           cmap=colours if i == j == 0 else faded, vmin=-1, vmax=1,
                           shading="gouraud", rasterized=True)
    dx, dy = SIZE[0] / CELLS[0], SIZE[1] / CELLS[1]
    i, j = np.round(x[:, 0] / dx).astype(int), np.round(x[:, 1] / dy).astype(int)
    some = (i % 7 == 3) & (j % 7 == 2)
    axes.quiver(x[some, 0], x[some, 1], m[0, some], m[1, some], color=INK,
                pivot="mid", scale=42, width=0.0026, headwidth=4)
    axes.set_aspect("equal")
    axes.set_xlim(-160, SIZE[0] + 160)
    axes.set_ylim(-75, SIZE[1] + 75)
    axes.set_title(title)
    axes.axis("off")


def plot(output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, Normalize

    runs = {k: np.load(Path(output) / (k + ".npz")) for k in RUNS}
    info = {k: json.loads(str(r["info"])) for k, r in runs.items()}
    plt.rcParams.update(STYLE)
    figure = plt.figure(figsize=(12, 9), dpi=130)
    grid = figure.add_gridspec(3, 6, height_ratios=(1, 1, 1.9), hspace=0.25, wspace=0.9,
                               left=0.06, right=0.97, top=0.95, bottom=0.07)
    colours = LinearSegmentedColormap.from_list("m", ["#1757ac", "#f0f0f0", "#c92e30"])
    for place, key, name in ((grid[0, :3], "alone", "alone"),
                             (grid[0, 3:], "fmm-1001", "1001×1001 array, FMM"),
                             (grid[1, :3], "fk-5", "5×5 array, dense matrix"),
                             (grid[1, 3:], "fmm-5", "5×5 array, FMM")):
        draw(figure.add_subplot(place), runs[key]["x"], runs[key]["m"], colours,
             "At {:g} ns, {}".format(1e9 * END, name), key != "alone")
    bar = figure.colorbar(plt.cm.ScalarMappable(Normalize(-1, 1), colours),
                          cax=figure.add_axes([0.42, 0.485, 0.16, 0.011]),
                          orientation="horizontal", ticks=(-1, 0, 1))
    bar.outline.set_visible(False)
    bar.set_label("$m_x$", labelpad=-2)

    axes = figure.add_subplot(grid[2, :4])
    rows = {k: r["rows"] for k, r in runs.items()}
    ns = 1e9 * rows["fk-5"][:, 0]
    for i, name in ((1, "$m_x$"), (2, "$m_y$")):
        axes.plot(ns, rows["alone"][:, i], color="#b9b9b9", lw=4,
                  label="Alone" if i == 1 else None)
        axes.plot(ns, rows["fk-5"][:, i], color=BLUE, lw=2,
                  label="5×5 array, dense matrix" if i == 1 else None)
        axes.plot(ns[::5], rows["fmm-5"][::5, i], "o", color=ORANGE, ms=6, mec="white",
                  mew=1, label="5×5 array, FMM" if i == 1 else None)
        axes.annotate(name, (ns[-1], rows["fk-5"][-1, i]), (8, 0),
                      textcoords="offset points", va="center", annotation_clip=False)
    axes.set_title("Average magnetisation")
    axes.set_xlabel("Time (ns)")
    axes.set_xlim(0, 1e9 * END)
    axes.grid(color=GRID, lw=0.8)
    axes.legend(frameon=False, loc="lower left")

    axes = figure.add_subplot(grid[2, 4:])
    shown = ("fk-5", "fmm-5", "fmm-1001")
    demag = np.array([info[k]["demag_s"] for k in shown])
    other = np.array([info[k]["run_s"] for k in shown]) - demag
    axes.bar(range(3), demag, 0.4, color=AQUA, edgecolor="white", lw=1.5, label="Demag field")
    axes.bar(range(3), other, 0.4, bottom=demag, color="#b9b9b9", edgecolor="white",
             lw=1.5, label="Everything else")
    for i, total in enumerate(demag + other):
        axes.annotate("{:.0f} s".format(total), (i, total), (0, 4),
                      textcoords="offset points", ha="center")
    axes.set_xticks(range(3), ["Dense,\n5×5", "FMM,\n5×5", "FMM,\n1001×1001"])
    axes.set_title("Time to simulate {:g} ns (s)".format(1e9 * END))
    axes.set_ylim(0, 1.3 * (demag + other).max())
    axes.grid(axis="y", color=GRID, lw=0.8)
    axes.legend(frameon=False, loc="upper right")
    figure.savefig(Path(output) / "film_array.png")

    dense = runs["fk-5"]
    for k, r in runs.items():
        print("{:9s} setup {setup_s:.1f} s  run {run_s:.1f} s  demag {demag_s:.1f} s "
              "({fields} fields, {field_ms:.1f} ms)".format(k, **info[k]),
              " <m_x> = 0 at {:.4f} ns".format(
                  crossing(1e9 * r["rows"][:, 0], r["rows"][:, 1:].T)[0]),
              " largest difference from fk-5: curves {:.1e}, m at the end {:.1e}".format(
                  np.abs(r["rows"][:, 1:] - dense["rows"][:, 1:]).max(),
                  np.linalg.norm(r["m"] - dense["m"], axis=0).max()), info[k]["settings"])


if __name__ == "__main__":
    dict(run=run, plot=plot)[sys.argv[1]](*sys.argv[2:])
