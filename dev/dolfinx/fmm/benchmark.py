"""Demag through finmag: dense FK BEM (old), treecode (old), and the FMMBEM.

    python benchmark.py TOL[,TOL...] {cube|film}:N [...]
"""
import ctypes, sys, time
import numpy as np
from mpi4py import MPI
import dolfinx.mesh as dm
from dolfinx import fem
from finmag.field import Field
from finmag.energies.demag.fk_demag import FKDemag, mu0
from finmag.energies.demag.treecode_bem import TreecodeBEM
from fmm_demag import FMMBEM, load, _p

tols = [float(t) for t in sys.argv[1].split(",")]
err = lambda a, b: np.linalg.norm(a - b) / np.linalg.norm(b)
lib = load()


def best(f, n=5):
    f(); t = []
    for _ in range(n):
        s = time.perf_counter(); f(); t.append(time.perf_counter() - s)
    return 1e3 * min(t)


for case in sys.argv[2:]:
    kind, n = case.split(":"); n = int(n)
    cells = (n, n, n) if kind == "cube" else (n, n, 2)
    L = 2.5 * np.array(cells)
    mesh = dm.create_box(MPI.COMM_WORLD, [np.zeros(3), L], cells)
    S3 = fem.functionspace(mesh, ("Lagrange", 1, (3,)))
    vortex = lambda x: np.array([-(x[1]-L[1]/2), x[0]-L[0]/2, 0*x[0]+L[0]/8])
    Ms = Field(fem.functionspace(mesh, ("DG", 0)), 8.6e5)
    nn = S3.dofmap.index_map.size_global
    nb = nn - int(np.prod(np.array(cells) - 1))
    print("\n%s %s: %d nodes, %d boundary" % (kind, cells, nn, nb), flush=True)
    ref = None
    methods = [("dense BEM", FKDemag), ("treecode", TreecodeBEM)]
    methods += [("FMM %.0e" % t, lambda t=t: FMMBEM(tol=t)) for t in tols]
    for name, make in methods:
        if (name == "treecode" and nb > 6000) or (name == "dense BEM" and nb > 16000):
            print("  %-10s skipped" % name); continue
        m = Field(S3, vortex, normalised=True)
        d = make()
        s = time.perf_counter(); d.setup(m, Ms, 1e-9); ts = time.perf_counter() - s
        H = d.compute_field()
        ref = H if ref is None else ref
        extra = ""
        u = d._phi_1.x.array[d._b2g_map].copy(); tb = best(lambda: d._apply_bem(u))
        if d._bem is not None:
            B = np.ascontiguousarray(d._bem); y = np.empty(len(u))
            extra = "  (threaded dense %.2f ms)" % best(lambda: lib.dense_apply(len(u), _p(B), _p(u), _p(y)))
        tf = best(d.compute_field, 3)
        mem = d.op.stats()["bytes"] if hasattr(d, "op") else (d._bem.nbytes if d._bem is not None else np.nan)
        if hasattr(d, "info"):
            extra = "  " + str({k: v for k, v in d.info.items() if k in ("order", "theta", "ncrit")})
        # uniform cube: exact energy mu0 Ms^2 V / 6
        eu = ""
        if kind == "cube":
            m.set(np.array([0.0, 0.0, 1.0]))
            eu = "  uniform-cube energy err %+.1e" % (d.compute_energy() / (mu0*8.6e5**2*np.prod(L*1e-9)/6) - 1)
        print("  %-10s setup %6.2f s  operator %8.2f ms  full field %8.1f ms  mem %8.1f MB  dH vs dense %.1e%s%s" % (
            name, ts, tb, tf, mem/1e6, err(H, ref), eu, extra), flush=True)
        d = None
