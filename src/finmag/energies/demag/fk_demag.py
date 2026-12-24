"""Fredkin-Koehler hybrid FEM/BEM demagnetising field, ported to DOLFINx.

This is the direct DOLFINx port of the legacy ``FKDemag`` two-potential method.
The discrete formulation is preserved verbatim from the FEniCS-2019 module:

1. ``phi_1`` solves the inhomogeneous Neumann Poisson problem
   ``div(grad(phi_1)) = div(M)`` on the whole domain (pure-Neumann, singular;
   the constant nullspace is projected out -- irrelevant to ``H = -grad(phi)``);
2. the boundary values of ``phi_2`` are set from the boundary element matrix
   ``phi_2|_bnd = B @ phi_1|_bnd`` (the compiled, dolfin-free
   ``finmag.native.bem_arrays.compute_bem_fk_from_arrays`` kernel, Task 11a);
3. ``phi_2`` solves the Laplace problem inside the domain with those Dirichlet
   boundary values;
4. ``H_demag = -grad(phi_1 + phi_2)``, recovered by the same lumped
   box (assemble-and-divide-by-nodal-volume) trick as the legacy module.

Only the FEM-API layer changed (DOLFINx function spaces / PETSc KSP solvers /
boundary submesh extraction / dof maps). The boundary-node ordering fed to the
native BEM kernel is built with an explicit, coordinate-driven mapping and the
boundary triangles are consistently outward-oriented; both are pinned against
the Task 11a golden BEM matrix in ``test_fk_demag_dolfinx.py``.

Deliberate deviations from the legacy module (documented in
``transition-notes.org`` and ``dev/dolfinx/porting_map.md``):

- ``solver_type='LU'`` factorises each matrix once at setup and reuses it, as
  legacy did, but by MUMPS Cholesky (the matrices are symmetric) with one
  grounded node in the singular Neumann matrix. ``macrogeometry`` (periodic ``MacroGeometry``
  demag) and the ``Treecode`` solver are ported in Task 23 on top of the native
  ``treecode_bem`` Cython BEM kernels; ``Demag2D`` and the ``GCR`` solver still
  raise by name through the ``Demag`` factory.
- Serial assembly of the BEM is used (the legacy BEM was effectively serial);
  the FEM solves themselves run through PETSc and are collective, but the
  slice is validated serial-only.

[Claude Opus 4.8]
"""

import logging
from math import pi

import numpy as np
import ufl
from dolfinx import fem
from dolfinx.fem import petsc as fem_petsc
from mpi4py import MPI
from petsc4py import PETSc

from finmag.field import (Field, assemble_owned, associated_scalar_space,
                          nodal_average,
                          owned_raw_to_blocked)
from finmag.util.configuration import get_config_option
from finmag.util.pbc2d import seam_of

from .fk_demag_boundary import boundary_bem_arrays, boundary_solid_angles

logger = logging.getLogger("finmag")

mu0 = 4.0 * pi * 1e-7


# Legacy finmag solver/preconditioner names -> PETSc names. These exist only
# to keep the legacy `parameters` dict accepted verbatim; an unrecognised name
# falls back to the first entry, which is the legacy default.
_KSP_TYPES = {"default": "cg", "cg": "cg", "gmres": "gmres",
              "bicgstab": "bcgs", "minres": "minres",
              "richardson": "richardson"}
_PC_TYPES = {"default": "hypre", "amg": "hypre", "hypre": "hypre",
             "petsc_amg": "gamg", "gamg": "gamg", "ilu": "ilu",
             "jacobi": "jacobi", "none": "none"}


def _ksp(matrix, method, preconditioner, tol_params, nullspace=None):
    """Build a PETSc KSP for ``matrix`` from legacy-style solver parameters."""
    ksp = PETSc.KSP().create(matrix.getComm())
    ksp.setOperators(matrix)
    ksp.setType(_KSP_TYPES.get(str(method).lower(), "cg"))

    pc = ksp.getPC()
    try:
        pc.setType(_PC_TYPES.get(str(preconditioner).lower(), "hypre"))
    except PETSc.Error:  # pragma: no cover - depends on the PETSc build
        pc.setType("gamg")

    ksp.setTolerances(
        rtol=float(tol_params.get("relative_tolerance", 1e-6)),
        atol=float(tol_params.get("absolute_tolerance", 1e-6)),
        max_it=int(tol_params.get("maximum_iterations", int(1e4))))
    if nullspace is not None:
        matrix.setNullSpace(nullspace)
    ksp.setFromOptions()
    return ksp


def _cholesky(matrix):
    """Factorise a symmetric positive definite ``matrix`` once, for reuse."""
    matrix.setOption(PETSc.Mat.Option.SPD, True)
    ksp = PETSc.KSP().create(matrix.getComm())
    ksp.setOperators(matrix)
    ksp.setType("preonly")
    ksp.getPC().setType("cholesky")
    ksp.getPC().setFactorSolverType("mumps")
    ksp.setErrorIfNotConverged(True)
    ksp.setUp()
    return ksp


class _NeumannCholesky:
    """Direct solver for the pure-Neumann matrix, singular up to a constant.

    Grounding one node makes the matrix definite. Which constant that selects
    is arbitrary, so the mean is removed afterwards; this also keeps phi_1
    small before it goes through an approximate boundary operator (Treecode).
    """

    def __init__(self, matrix, nullspace):
        self._nullspace = nullspace
        self._grounded = [0] if matrix.getComm().rank == 0 else []
        matrix = matrix.copy()
        matrix.zeroRowsColumns(self._grounded, 1.0)
        self._ksp = _cholesky(matrix)

    def solve(self, b, x):
        for row in self._grounded:
            b.setValue(row, 0.0)
        b.assemble()
        self._ksp.solve(b, x)
        self._nullspace.remove(x)


class _PeriodicPotentials:
    """The two Poisson problems with paired nodes merged.

    For a simulation with periodic boundaries whose tiles touch. The side faces
    between tiles are not a boundary then: phi_1 is continuous through them, so
    they add nothing to the boundary integral, and phi_2 is prescribed only on
    the real surfaces. Treating a tile as a body with side faces instead leaves
    field errors of some 3% of Ms next to them, which refinement does not remove.
    """

    def __init__(self, stiffness, seam, boundary_dofs):
        n = stiffness.getSize()[0]
        distinct = np.arange(n)
        distinct[seam.far] = seam.near
        _, self._distinct = np.unique(distinct, return_inverse=True)
        self._merge = PETSc.Mat().createAIJ(
            (n, self._distinct.max() + 1),
            csr=(np.arange(n + 1, dtype=PETSc.IntType),
                 self._distinct.astype(PETSc.IntType), np.ones(n)))
        self._merge.assemble()

        self.A_neumann = stiffness.ptap(self._merge)
        self.nullspace = PETSc.NullSpace().create(
            constant=True, comm=stiffness.getComm())

        surface = seam.dofs_on_surface()
        self._from_boundary = np.isin(boundary_dofs, surface)
        self._surface, self._row = np.unique(
            self._distinct[boundary_dofs[self._from_boundary]],
            return_inverse=True)
        self.A_dirichlet = self.A_neumann.copy()
        self.A_dirichlet.zeroRowsColumns(
            self._surface.astype(PETSc.IntType), 1.0)
        self._b, self._x = self.A_neumann.createVecs()

    def solve_phi_1(self, solver, b, x):
        self._merge.multTranspose(b, self._b)
        self.nullspace.remove(self._b)
        solver.solve(self._b, self._x)
        self._merge.mult(self._x, x)

    def solve_phi_2(self, solver, boundary_values, x):
        """Laplace's equation with the given values on the real surfaces."""
        values = (np.bincount(self._row, boundary_values[self._from_boundary])
                  / np.bincount(self._row))
        self._x.set(0.0)
        self._x.array[self._surface] = values
        self.A_neumann.mult(self._x, self._b)
        self._b.scale(-1.0)
        self._b.array[self._surface] = values
        solver.solve(self._b, self._x)
        self._merge.mult(self._x, x)


class FKDemag(object):
    """Fredkin-Koehler hybrid FEM/BEM demagnetising field (DOLFINx port).

    ``solver_type`` selects how the two Poisson problems are solved:

    - ``'Krylov'`` (default): iteratively, to the tolerances in ``parameters``;
    - ``'LU'``: directly, to round-off, reusing a factorisation made at setup.
      ``parameters`` is ignored. Usually much faster per evaluation, but setup
      time and memory grow quickly on solid 3D meshes: about 15 s and 600 MB
      per matrix (there are two) at 100,000 nodes.

    ``None`` reads ``[demag] solver_type`` from ``.finmagrc``, else 'Krylov'.
    """

    # Tiles along each periodic direction of the simulation if the caller gives
    # none. The dense matrix takes time for each tile, so it has no default.
    PERIODIC_TILES = None

    def __init__(self, name="Demag", thin_film=False, macrogeometry=None,
                 solver_type=None, parameters=None):
        self.name = name
        self.in_jacobian = False

        default_parameters = {
            "absolute_tolerance": 1e-6,
            "relative_tolerance": 1e-6,
            "maximum_iterations": int(1e4),
        }
        self.parameters = {
            "phi_1_solver": "default",
            "phi_1_preconditioner": "default",
            "phi_1": default_parameters,
            "phi_2_solver": "default",
            "phi_2_preconditioner": "default",
            "phi_2": default_parameters.copy(),
        }
        if parameters is not None:
            for (k, v) in parameters.items():
                if k in ("phi_1", "phi_2"):
                    for (k2, v2) in v.items():
                        self.parameters[k][k2] = v2
                else:
                    self.parameters[k] = v

        # Mirror the legacy behaviour of falling back to the '.finmagrc'
        # 'demag'/'solver_type' option when the kwarg is not given, so a user
        # config requesting a non-default solver is never silently ignored;
        # a config option other than 'Krylov'/'LU'/'None' fails loudly by name,
        # exactly like the explicit kwarg path below. [Claude Sonnet 5]
        effective_solver_type = solver_type
        if effective_solver_type is None:
            effective_solver_type = get_config_option(
                'demag', 'solver_type', 'Krylov')
            if effective_solver_type == 'None':
                # A literal 'solver_type = None' in .finmagrc is read back as
                # the string 'None' by configparser; the legacy module treats
                # that the same as not setting it at all.
                effective_solver_type = 'Krylov'

        self._direct = str(effective_solver_type).lower() == "lu"
        if not self._direct and str(effective_solver_type).lower() != "krylov":
            raise NotImplementedError(
                "FKDemag solver_type={!r} (from explicit kwarg or the "
                "'demag'/'solver_type' .finmagrc option) is not implemented "
                "in the DOLFINx port; use 'Krylov' or "
                "'LU'".format(effective_solver_type)
            )
        self.solver_type = solver_type

        if thin_film:
            self.parameters["phi_1_solver"] = "cg"
            self.parameters["phi_1_preconditioner"] = "ilu"
            self.parameters["phi_2_preconditioner"] = "none"

        # Periodic (MacroGeometry) demag is ported in Task 23: the boundary
        # element matrix is replaced by a Lindholm image sum over the
        # macro-geometry translation lattice (see ``_setup_bem`` and
        # ``fk_demag_pbc.BMatrixPBC``). It rides the native treecode BEM kernels
        # and is lazily wired, so a non-periodic FKDemag never imports them.
        self.macrogeometry = macrogeometry

    def setup(self, m, Ms, unit_length=1):
        """Bind the demag solver to magnetisation ``m`` and scalar ``Ms``.

        ``m`` is a three-component CG1 :class:`~finmag.field.Field`; ``Ms`` is a
        scalar :class:`~finmag.field.Field`; ``unit_length`` is the physical
        length (m) of one mesh unit.
        """
        assert isinstance(m, Field)
        assert isinstance(Ms, Field)

        self.m = m
        self.Ms = Ms
        self.unit_length = unit_length
        self.S3 = m.functionspace
        self.domain = m.mesh()
        self.dim = m.mesh_dim()
        self.S1 = associated_scalar_space(self.S3)

        v1 = ufl.TestFunction(self.S1)
        u1 = ufl.TrialFunction(self.S1)
        v3 = ufl.TestFunction(self.S3)

        # lumped nodal volumes (mesh-coordinate units, no unit_length factor).
        self._nodal_volumes_S1 = assemble_owned(v1 * ufl.dx, self.S1)
        self._nodal_volumes_S3 = assemble_owned(
            ufl.inner(v3, fem.Constant(self.domain, np.ones(3))) * ufl.dx,
            self.S3,
        )

        # Poisson/Laplace stiffness form, reused for both potentials.
        self._poisson_form = fem.form(
            ufl.inner(ufl.grad(u1), ufl.grad(v1)) * ufl.dx)

        # scalar potentials and the boundary-condition source function.
        self._phi_1 = fem.Function(self.S1)
        self._phi_2 = fem.Function(self.S1)
        self._phi = fem.Function(self.S1)
        self._g_bc = fem.Function(self.S1)  # Dirichlet source for phi_2
        self._H_func = fem.Function(self.S3)  # holds H for energy assembly

        # Boundary element operator + ordering contract.  ``_setup_bem`` is the
        # single override point: the base class builds the dense Fredkin-Koehler
        # BEM (or the periodic image-sum BEM when ``macrogeometry`` is set);
        # ``TreecodeBEM`` overrides it to build a fast-summation approximation.
        touching = self._match_periodic_boundary()
        if not hasattr(self, "_bem"):
            coords, cells, b2g = boundary_bem_arrays(self.domain, self.S1)
            self._setup_bem(coords, cells, b2g)
        if self._bem is not None:
            logger.debug(
                "Boundary element matrix uses {:.2f} MB of memory.".format(
                    self._bem.nbytes / 1024.0 ** 2))

        # linear forms re-assembled every solve (m, phi change).
        self._divergence_form = fem.form(
            self.Ms.f * ufl.inner(self.m.f, ufl.grad(v1)) * ufl.dx)
        self._gradient_form = fem.form(
            ufl.inner(v3, -ufl.grad(self._phi)) * ufl.dx)

        # energy integrands.
        self._E_form = fem.form(
            -0.5 * mu0 * ufl.dot(self._H_func, self.m.f * self.Ms.f) * ufl.dx)
        self._nodal_E_form = fem.form(
            -0.5 * mu0
            * ufl.dot(self._H_func, self.m.f * self.Ms.f) * v1 * ufl.dx)
        self._nodal_E_func = fem.Function(self.S1)

        # Dirichlet BC for phi_2 (values live in self._g_bc, updated per solve).
        self._boundary_dofs = np.asarray(
            self._b2g_map, dtype=np.int32)
        self._bc = fem.dirichletbc(self._g_bc, self._boundary_dofs)

        # Assembled operators.  A_neumann: pure Neumann (phi_1, singular);
        # A_dirichlet: same stiffness with phi_2 boundary rows/cols pinned.
        self._A_neumann = fem_petsc.assemble_matrix(self._poisson_form)
        self._A_neumann.assemble()
        self._nullspace = PETSc.NullSpace().create(
            constant=True, comm=self.domain.comm)
        self._A_dirichlet = fem_petsc.assemble_matrix(
            self._poisson_form, bcs=[self._bc])
        self._A_dirichlet.assemble()

        # Right-hand side for the phi_2 Laplace solve, reused across solves.
        # Its source term is zero, so there is no form to compile and no
        # integral to assemble (register P1).
        self._b2 = fem_petsc.create_vector(self.S1)

        self._periodic = None
        if touching:
            self._periodic = _PeriodicPotentials(
                self._A_neumann, seam_of(self.S1), self._b2g_map)
            self._A_neumann = self._periodic.A_neumann
            self._A_dirichlet = self._periodic.A_dirichlet
            self._nullspace = self._periodic.nullspace

        if self._direct:
            self._poisson_solver = _NeumannCholesky(
                self._A_neumann, self._nullspace)
            self._laplace_solver = _cholesky(self._A_dirichlet)
        else:
            self._poisson_solver = _ksp(
                self._A_neumann, self.parameters["phi_1_solver"],
                self.parameters["phi_1_preconditioner"], self.parameters["phi_1"],
                nullspace=self._nullspace)
            self._laplace_solver = _ksp(
                self._A_dirichlet, self.parameters["phi_2_solver"],
                self.parameters["phi_2_preconditioner"], self.parameters["phi_2"])

    def _match_periodic_boundary(self):
        """Tile the sample along the periodic directions of the simulation.

        Return whether it is periodic with touching tiles along all of them.
        """
        from .fk_demag_pbc import MacroGeometry

        seam = seam_of(self.S3)
        if seam is None:
            return False
        axes, extents = seam.boundary.axes, seam.boundary.extents
        if self.macrogeometry is None:
            if self.PERIODIC_TILES is None:
                raise ValueError(
                    "the demag of a simulation with periodic boundaries (pbc) "
                    "needs a number of tiles: pass nx and ny to sim_with, or "
                    "macrogeometry=MacroGeometry(nx, ny) to Demag. Or use "
                    "Demag(solver='FMM'), which takes many tiles by default.")
            self.macrogeometry = MacroGeometry(
                *[self.PERIODIC_TILES if axis in axes else 1 for axis in (0, 1)])
        tiles = self.macrogeometry
        if tiles.Ts is not None and tiles.dx is None:
            return False  # placed by the caller
        touching = True
        for axis, n, pitch in ((0, tiles.nx, tiles.dx), (1, tiles.ny, tiles.dy)):
            if axis not in axes:
                continue
            if n == 1:
                touching = False
                logger.warning(
                    "The simulation is periodic along %s, but its demag has a "
                    "single tile there.", "xy"[axis])
            elif pitch is not None and pitch > extents[axis] * (1 + 1e-3):
                touching = False
                logger.warning(
                    "The simulation is periodic along %s, but the tiles of its "
                    "demag are %g apart, with gaps between them (the mesh "
                    "measures %g).", "xy"[axis], pitch, extents[axis])
        return touching

    def _setup_bem(self, coords, cells, b2g):
        """Build the boundary-element operator (base: dense FK or periodic BEM).

        Sets ``self._bem`` (a dense ``(n, n)`` matrix) and ``self._b2g_map``.
        ``TreecodeBEM`` and ``FMMBEM`` override this to build a fast-summation
        operator and leave ``self._bem`` as ``None``.
        """
        self._b2g_map = np.asarray(b2g, dtype=np.int64)
        if self.macrogeometry is not None:
            from .fk_demag_pbc import build_periodic_bem

            Ts = self.macrogeometry.compute_Ts(self.domain)
            bsa = boundary_solid_angles(self.domain, self.S1, self._b2g_map)
            self._bem = build_periodic_bem(coords, cells, bsa, Ts)
        else:
            from finmag.native.bem_arrays import compute_bem_fk_from_arrays

            self._bem, _ = compute_bem_fk_from_arrays(
                coords, cells, self._b2g_map)

    def _apply_bem(self, phi_1_boundary):
        """Boundary potential ``phi_2|_bnd = B @ phi_1|_bnd`` (dense matvec).

        ``TreecodeBEM`` overrides this with the fast-summation matvec.
        """
        return np.dot(self._bem, phi_1_boundary)

    def precomputed_bem(self, bem, b2g_map):
        """Reuse a previously computed BEM matrix and boundary->global map."""
        self._bem, self._b2g_map = bem, np.asarray(b2g_map, dtype=np.int64)

    def _compute_magnetic_potential(self):
        # phi_1: inhomogeneous Neumann Poisson, div(M) source.
        b1 = fem_petsc.assemble_vector(self._divergence_form)
        b1.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES,
                       mode=PETSc.ScatterMode.REVERSE)
        if self._periodic is not None:
            self._periodic.solve_phi_1(
                self._poisson_solver, b1, self._phi_1.x.petsc_vec)
        else:
            # source is orthogonal to constants; project to be safe.
            self._nullspace.remove(b1)
            self._poisson_solver.solve(b1, self._phi_1.x.petsc_vec)
        self._phi_1.x.scatter_forward()
        b1.destroy()

        # phi_2 boundary values from the BEM, then Laplace solve.
        phi_1_boundary = self._phi_1.x.array[self._b2g_map]
        bem_values = self._apply_bem(phi_1_boundary)
        if self._periodic is not None:
            self._periodic.solve_phi_2(
                self._laplace_solver, bem_values, self._phi_2.x.petsc_vec)
        else:
            self._solve_phi_2(bem_values)
        self._phi_2.x.scatter_forward()

        # phi = phi_1 + phi_2
        self._phi.x.array[:] = self._phi_1.x.array + self._phi_2.x.array
        self._phi.x.scatter_forward()

    def _solve_phi_2(self, bem_values):
        self._g_bc.x.array[:] = 0.0
        self._g_bc.x.array[self._b2g_map] = bem_values
        self._g_bc.x.scatter_forward()

        # The block below is dolfinx's own `LinearProblem.solve()` sequence --
        # zero the vector, apply_lifting, reverse-scatter, set_bc, solve,
        # forward-scatter -- with two steps deliberately left out: the matrix
        # re-assembly it does on every call (A is fixed here, and re-assembling
        # it twice per field evaluation costs ~11.4 ms at 6929 S1 dofs against
        # a ~16.8 ms evaluation), and the source assembly (the source is zero).
        # Keep it in that order; it is the canonical idiom, not a hand-rolled
        # one.
        #
        # Zero through the local form, not `zeroEntries()`: the ghost region
        # must be cleared too, or the following reverse scatter would add this
        # vector's previous lifting contribution on top of the new one. This
        # matches upstream's `dolfinx.la.petsc._zero_vector`; owned-only
        # zeroing corrupts the field by 54% under two ranks.
        with self._b2.localForm() as b2_local:
            b2_local.set(0.0)
        fem_petsc.apply_lifting(
            self._b2, [self._poisson_form], bcs=[[self._bc]])
        self._b2.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES,
                             mode=PETSc.ScatterMode.REVERSE)
        fem_petsc.set_bc(self._b2, [self._bc])
        self._laplace_solver.solve(self._b2, self._phi_2.x.petsc_vec)

    def compute_potential(self):
        """Compute and return the total magnetic scalar potential Function."""
        self._compute_magnetic_potential()
        return self._phi

    def compute_field(self):
        """Compute the demag field in legacy component-blocked (``xxx``) order.

        Public field-array surface (Task 31): the raw node-interleaved owned
        gradient array (:meth:`_compute_field_raw`) is converted once here to
        the legacy component-blocked, owned-vertex ``xxx`` view via the shared
        helper. ``TreecodeBEM`` inherits this method unchanged.
        """
        return owned_raw_to_blocked(self.S3, self._compute_field_raw())

    def _compute_field_raw(self):
        """Raw node-interleaved owned demag field (pre-conversion layout).

        Internal: used by the public blocked ``compute_field``, by the
        order-invariant ``average_field`` nodal mean, and by ``_load_H_func``
        (which writes it straight into a DOLFINx Function's backend-order
        storage).
        """
        self._compute_magnetic_potential()
        return self._compute_gradient()

    def _compute_gradient(self):
        H = assemble_owned(self._gradient_form, self.S3)
        return H / self._nodal_volumes_S3

    def average_field(self):
        """Collective arithmetic average of the demag field over owned nodes."""
        return nodal_average(self.S3, self._compute_field_raw())

    def _load_H_func(self):
        """Copy the current demag field (owned) into ``self._H_func``."""
        owned = self._compute_field_raw()
        self._H_func.x.array[: owned.size] = owned
        self._H_func.x.scatter_forward()

    def compute_energy(self):
        """Total demag energy ``-1/2 mu0 int H.M`` in joules (collective)."""
        self._load_H_func()
        local = fem.assemble_scalar(self._E_form)
        return self.domain.comm.allreduce(local, op=MPI.SUM) \
            * self.unit_length ** self.dim

    def energy_density(self):
        """Owned lumped nodal demag energy density (collective assembly).

        Energy density is intensive: the ``unit_length**dim`` factors on the
        physical nodal energy and the physical nodal volume cancel, so this is
        assembled purely in mesh-coordinate units (matching the legacy module,
        which multiplied *and* divided by ``unit_length**dim``).
        """
        self._load_H_func()
        nodal_E = assemble_owned(self._nodal_E_form, self.S1)
        return nodal_E / self._nodal_volumes_S1

    def energy_density_function(self):
        """Return the lumped nodal energy density as a DOLFINx Function."""
        density = self.energy_density()
        self._nodal_E_func.x.array[: density.size] = density
        self._nodal_E_func.x.scatter_forward()
        return self._nodal_E_func
