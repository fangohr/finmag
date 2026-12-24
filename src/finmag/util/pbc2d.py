"""Periodic boundaries for the fields of a simulation.

DOLFINx has no ``constrained_domain``. Instead, every node on the far face of
the mesh is paired with the matching node on the near face, and both are kept:

- ``finmag.field.assemble_owned`` adds up what is assembled at paired nodes.
  Each holds the integral over the elements on its own side, so the sum is what
  a function space with a single node there would give. Copying the finished
  field from one side to the other is not enough.
- ``finmag.field.Field`` gives paired nodes the value of the near face.

As in legacy finmag, ``sim.m``, ``sim.dmdt``, ``sim.alpha`` and effective fields
hold one value for each distinct node, that is, without the far faces:
``sim.m.reshape((3, -1))[:, i]`` belongs to node ``sim.pbc.nodes[i]`` of the
mesh. Files, ``Field.coords_and_values`` and ``Field.get_ordered_numpy_array_*``
cover all nodes of the mesh.
"""

import numpy as np
from scipy.spatial import cKDTree


class PeriodicBoundary(object):
    """Pairs the nodes on opposite faces of ``mesh`` along ``axes`` (0: x, 1: y).

    The nodes and facets on opposite faces must match, as in a box mesh;
    ``ValueError`` is raised otherwise. ``primary[i]`` is the node that node
    ``i`` is identified with, which is ``i`` itself away from the far faces.
    ``nodes`` are the distinct nodes, and ``index[i]`` is the position of node
    ``i`` (or its partner) among them.
    ``ids_pbc`` and ``ids`` are the far nodes and their partners, as indices
    into a component-blocked vector field on all nodes of the mesh.
    """

    TOLERANCE = 1e-9  # relative to the extent of the mesh

    def __init__(self, mesh, axes):
        if mesh.comm.size > 1:
            raise NotImplementedError(
                "periodic boundary conditions (pbc) are not available on more "
                "than one MPI rank")
        self.mesh = mesh
        self.axes = tuple(axes)
        self.dim = mesh.topology.dim
        x = mesh.geometry.x
        self.length = len(x)
        self.extents = x.max(axis=0) - x.min(axis=0)
        self.width, self.height = self.extents[:2]

        self.primary = np.arange(self.length)
        for axis in self.axes:
            self.primary = self._partners(x, axis)[self.primary]

        far = np.flatnonzero(self.primary != np.arange(self.length))
        self.nodes, self.index = np.unique(self.primary, return_inverse=True)
        offsets = self.length * np.arange(3)[:, None]
        self.ids_pbc = (far + offsets).ravel()
        self.ids = (self.primary[far] + offsets).ravel()

    def _partners(self, x, axis):
        """The partner on the near face of each node on the far face of ``axis``."""
        name, extent = "xyz"[axis], self.extents[axis]
        if not extent > 0.0:
            raise ValueError(
                "the mesh has no extent along {}, so it cannot be periodic "
                "there".format(name))
        tolerance = self.TOLERANCE * self.extents.max()
        on_near, on_far = self._on_face(x, axis)
        near, far = np.flatnonzero(on_near), np.flatnonzero(on_far)
        across = [i for i in range(3) if i != axis]
        distance, match = cKDTree(x[near][:, across]).query(x[far][:, across])
        partners = np.arange(len(x))
        partners[far] = near[match]
        if (len(near) != len(far) or distance.max() > tolerance
                or len(np.unique(match)) != len(far)
                or not self._facets_match(on_near, on_far, partners)):
            raise ValueError(
                "periodic boundaries along {} need the same nodes and facets on "
                "opposite faces of the mesh ({} and {} nodes "
                "found)".format(name, len(near), len(far)))
        return partners

    def _on_face(self, x, axis):
        """Masks of the nodes on the near and on the far face of ``axis``."""
        tolerance = self.TOLERANCE * self.extents.max()
        return (x[:, axis] - x[:, axis].min() < tolerance,
                x[:, axis].max() - x[:, axis] < tolerance)

    def _exterior_facets(self):
        """The nodes of each facet on the outside of the mesh."""
        from dolfinx import mesh as dmesh

        topology = self.mesh.topology
        topology.create_connectivity(self.dim - 1, self.dim)
        topology.create_connectivity(self.dim, self.dim - 1)
        return dmesh.entities_to_geometry(
            self.mesh, self.dim - 1, dmesh.exterior_facet_indices(topology))

    def surface_nodes(self):
        """The nodes on the outside of the mesh, not counting periodic faces."""
        facets, x = self._exterior_facets(), self.mesh.geometry.x
        periodic = np.zeros(len(facets), dtype=bool)
        for axis in self.axes:
            for face in self._on_face(x, axis):
                periodic |= face[facets].all(axis=1)
        return np.unique(facets[~periodic])

    def _facets_match(self, on_near, on_far, partners):
        if self.dim == 1:
            return True
        facets = self._exterior_facets()

        def on(face, nodes):
            chosen = facets[face[facets].all(axis=1)]
            return {tuple(sorted(f)) for f in nodes[chosen]}

        return on(on_near, np.arange(self.length)) == on(on_far, partners)

    def constrain(self, functionspace):
        """Make every Field on this CG1 space, and what is assembled on it, periodic."""
        from finmag.field import _owned_vertex_to_dof

        functionspace._finmag_seam = Seam(self, _owned_vertex_to_dof(functionspace))
        return functionspace

    def modify_field(self, v):
        """Copy the near faces of a component-blocked vector field to the far ones."""
        v[self.ids_pbc] = v[self.ids]

    modify_m = modify_field


class PeriodicBoundary1D(PeriodicBoundary):
    """Periodic along x."""

    def __init__(self, mesh):
        super(PeriodicBoundary1D, self).__init__(mesh, (0,))


class PeriodicBoundary2D(PeriodicBoundary):
    """Periodic along x and y."""

    def __init__(self, mesh):
        super(PeriodicBoundary2D, self).__init__(mesh, (0, 1))


class Seam(object):
    """The paired nodes of a function space, in the order of its dofs."""

    def __init__(self, boundary, vertex_to_dof):
        self.boundary = boundary
        self._vertex_to_dof = vertex_to_dof
        far = np.flatnonzero(boundary.primary != np.arange(boundary.length))
        self.far = vertex_to_dof[far]
        self.near = vertex_to_dof[boundary.primary[far]]

    def dofs_on_surface(self):
        return self._vertex_to_dof[self.boundary.surface_nodes()]

    def copy(self, values):
        """Give the far nodes the values of their partners, in place."""
        values[self.far] = values[self.near]

    def add(self, values):
        """Give paired nodes the sum of their values, in place."""
        np.add.at(values, self.near, values[self.far])
        self.copy(values)


def seam_of(functionspace):
    """The Seam of a periodic function space, or None."""
    return getattr(functionspace, "_finmag_seam", None)
