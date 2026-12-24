"""Faster Poisson solves for any FKDemag subclass (probe, not in src/).

    class FastFK(FastPoisson, FKDemag): pass
    class FastFMM(FastPoisson, FMMBEM): pass

The two stiffness matrices are fixed for the life of the simulation, so
``poisson="cholesky"`` factorises each once (MUMPS) and every solve is then two
triangular sweeps, accurate to round-off. Factorisation cost grows quickly on
large solid meshes; ``poisson="cg"`` keeps CG with cheaper AMG settings and
starts from the previous solution. ``"auto"`` picks by node count.

With "cg" the result depends (within the solver tolerance) on the previous
call; with "cholesky" it does not, though threaded MUMPS varies at round-off
(~1e-15) between calls unless OMP_NUM_THREADS=1. Serial only.
"""
from petsc4py import PETSc

AMG = {"strong_threshold": 0.5, "coarsen_type": "HMIS", "interp_type": "ext+i", "agg_nl": 1}


class GroundedCholesky:
    """Factorised solve of the singular pure-Neumann problem.

    One node is grounded; the constant that fixes is arbitrary, so the mean is
    removed afterwards, as CG with the constant nullspace does.
    """

    def __init__(self, A, nullspace):
        A = A.copy()
        A.setNullSpace(PETSc.NullSpace())
        A.zeroRowsColumns([0], 1.0)
        self.ksp, self.nullspace = cholesky(A), nullspace

    def solve(self, b, x):
        b.setValue(0, 0.0)
        b.assemble()
        self.ksp.solve(b, x)
        self.nullspace.remove(x)


def cholesky(A):
    A.setOption(PETSc.Mat.Option.SPD, True)
    k = PETSc.KSP().create(A.getComm())
    k.setOperators(A)
    k.setType("preonly")
    k.getPC().setType("cholesky")
    k.getPC().setFactorSolverType("mumps")
    k.setErrorIfNotConverged(True)
    k.setUp()
    return k


class FastPoisson:
    def __init__(self, *args, poisson="auto", max_direct_nodes=60000, **kw):
        super().__init__(*args, **kw)
        if poisson not in ("auto", "cholesky", "cg"):
            raise ValueError("poisson must be 'auto', 'cholesky' or 'cg'")
        self.poisson, self.max_direct_nodes = poisson, max_direct_nodes

    def setup(self, m, Ms, unit_length=1):
        super().setup(m, Ms, unit_length)
        if self.domain.comm.size > 1:
            raise NotImplementedError("FastPoisson is serial only")
        n = self.S1.dofmap.index_map.size_global
        if self.poisson == "auto":
            self.poisson = "cholesky" if n <= self.max_direct_nodes else "cg"
        if self.poisson == "cholesky":
            self._poisson_solver = GroundedCholesky(self._A_neumann, self._nullspace)
            self._laplace_solver = cholesky(self._A_dirichlet)
        else:
            for name, k in (("phi_1", self._poisson_solver), ("phi_2", self._laplace_solver)):
                self._cg(k, self.parameters[name])

    @staticmethod
    def _cg(k, params):
        opts, prefix = PETSc.Options(), "fastpoisson_"
        k.setOptionsPrefix(prefix)
        names = {prefix + "pc_hypre_boomeramg_" + a: v for a, v in AMG.items()}
        for a, v in names.items():
            opts[a] = v
        k.setType("cg")
        k.getPC().setType("hypre")
        k.setFromOptions()
        for a in names:
            opts.delValue(a)
        k.setTolerances(rtol=float(params["relative_tolerance"]), atol=1e-50)
        k.setInitialGuessNonzero(True)
        k.setErrorIfNotConverged(True)
        k.setUp()
