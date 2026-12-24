"""Cheaper Krylov Poisson solves for FKDemag (probe, not in src/).

    class WarmFK(WarmKrylov, FKDemag): pass

For meshes too large for ``solver_type='LU'``: CG with cheaper AMG settings,
started from the previous solution. Results therefore depend, within the
solver tolerance, on the previous call; register P1 lists warm starting as
needing an owner ruling.
"""
from petsc4py import PETSc

AMG = {"strong_threshold": 0.5, "coarsen_type": "HMIS", "interp_type": "ext+i", "agg_nl": 1}


class WarmKrylov:
    def setup(self, m, Ms, unit_length=1):
        super().setup(m, Ms, unit_length)
        if self._direct:
            raise ValueError("WarmKrylov needs solver_type='Krylov'")
        for name, ksp in (("phi_1", self._poisson_solver), ("phi_2", self._laplace_solver)):
            self._tune(ksp, self.parameters[name])

    @staticmethod
    def _tune(ksp, params):
        opts, prefix = PETSc.Options(), "warmkrylov_"
        ksp.setOptionsPrefix(prefix)
        names = {prefix + "pc_hypre_boomeramg_" + a: v for a, v in AMG.items()}
        for a, v in names.items():
            opts[a] = v
        ksp.setType("cg")
        ksp.getPC().setType("hypre")
        ksp.setFromOptions()
        for a in names:
            opts.delValue(a)
        ksp.setTolerances(rtol=float(params["relative_tolerance"]), atol=1e-50)
        ksp.setInitialGuessNonzero(True)
        ksp.setErrorIfNotConverged(True)
        ksp.setUp()
