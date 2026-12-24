"""Time per demag field: python benchmark.py {cube|film}:N [...]"""
import sys
import time

import dolfinx.mesh as dm
import numpy as np
from dolfinx import fem
from mpi4py import MPI

from finmag.energies import Demag
from finmag.field import Field

for case in sys.argv[1:]:
    kind, n = case.split(":")
    cells = (int(n), int(n), int(n) if kind == "cube" else 2)
    L = 2.5 * np.array(cells)
    mesh = dm.create_box(MPI.COMM_WORLD, [np.zeros(3), L], cells)
    m = Field(fem.functionspace(mesh, ("Lagrange", 1, (3,))),
              lambda x: np.array([L[1] / 2 - x[1], x[0] - L[0] / 2, 0 * x[0] + 9]), normalised=True)
    Ms = Field(fem.functionspace(mesh, ("DG", 0)), 8.6e5)
    reference = None
    for solver, kind_ in (("FK", "LU"), ("FK", "Krylov"), ("FMM", "Krylov"), ("FMM", "LU")):
        demag = Demag(solver=solver, solver_type=kind_)
        start = time.perf_counter()
        demag.setup(m, Ms, 1e-9)
        setup = time.perf_counter() - start
        H, times = demag.compute_field(), []
        for _ in range(7):
            start = time.perf_counter()
            demag.compute_field()
            times.append(time.perf_counter() - start)
        reference = H if reference is None else reference
        print("%-8s %-3s %-6s setup %5.1f s  field %6.1f ms  difference %.1e  %s" % (
            case, solver, kind_, setup, 1e3 * np.median(times),
            np.linalg.norm(H - reference) / np.linalg.norm(reference), getattr(demag, "settings", "")), flush=True)
        del demag
