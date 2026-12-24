"""A skyrmion on the corner of a film tile, with and without periodic boundaries.

    pixi run -e dolfinx python dev/dolfinx/pbc/skyrmion_on_corner.py

The pictures are drawn from the VTK files that finmag saves. Takes about a minute.
"""

import glob
import logging
import os
import tempfile
import time
from xml.etree import ElementTree

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from dolfinx import mesh as dmesh
from mpi4py import MPI

from finmag import sim_with

SIZE, THICKNESS, CELLS = 60.0, 2.0, 30
MS = 5.8e5


def start(p):
    """Reversed within 12 nm of any corner."""
    x, y = [min(c, SIZE - c) for c in p[:2]]
    return (0, 0, -1) if np.hypot(x, y) < 12 else (0, 0, 1)


def run(pbc):
    mesh = dmesh.create_box(
        MPI.COMM_WORLD, [(0.0, 0.0, 0.0), (SIZE, SIZE, THICKNESS)],
        [CELLS, CELLS, 1])
    sim = sim_with(mesh, MS, start, alpha=0.5, unit_length=1e-9, A=1.5e-11, D=3.5e-3,
                   K1=8e5, K1_axis=(0, 0, 1), pbc=pbc, demag_solver="FMM",
                   demag_solver_type="LU", name="corner_{}".format(pbc))
    sim.do_precession = False
    t = time.time()
    sim.relax(stopping_dmdt=1.0)
    print("pbc={}: {:.0f} s, {} values in sim.m, {} nodes in the mesh, "
          "skyrmion number {:.3f}".format(pbc, time.time() - t, sim.m.size,
                                          len(mesh.geometry.x), sim.skyrmion_number()))
    sim.save_vtk(sim.name + ".pvd")
    piece, = glob.glob(sim.name + "*.vtu")
    tree = ElementTree.parse(piece)

    def array(path, kind=float):
        return np.array(tree.find(path).text.split(), dtype=kind)

    x = array(".//Points/DataArray").reshape((-1, 3))
    m = array(".//PointData/DataArray[@Name='m']").reshape((-1, 3))
    top = x[:, 2] > THICKNESS - 1e-6
    order = np.lexsort((x[top][:, 0].round(6), x[top][:, 1].round(6)))
    return m[top][order][:, 2].reshape((CELLS + 1, CELLS + 1))


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    logging.getLogger("finmag").setLevel(logging.WARNING)
    with tempfile.TemporaryDirectory() as folder:
        os.chdir(folder)
        results = [("Free edges", run(None)), ("Periodic, pbc='2d'", run("2d"))]
        os.chdir(here)
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.6), layout="constrained")
    ticks = np.linspace(0, SIZE, CELLS + 1)
    for ax, (title, mz) in zip(axes, results):
        for i in (0, 1):
            for j in (0, 1):
                image = ax.pcolormesh(ticks + i * SIZE, ticks + j * SIZE, mz,
                                      cmap="RdBu_r", vmin=-1, vmax=1,
                                      shading="gouraud", rasterized=True)
        ax.axhline(SIZE, color="k", lw=0.8, ls="--")
        ax.axvline(SIZE, color="k", lw=0.8, ls="--")
        ax.set(title=title, aspect="equal", xlabel="x (nm)", ylabel="y (nm)")
    fig.colorbar(image, ax=axes, label="$m_z$", shrink=0.85)
    fig.suptitle("Relaxed film, 2×2 copies of one tile (dashed: tile edges)")
    fig.savefig(os.path.join(here, "skyrmion_on_corner.png"), dpi=130)


if __name__ == "__main__":
    main()
