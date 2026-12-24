# Periodic boundaries

Periodicity has two parts, set in two places:

| | Set on | What it does |
|---|---|---|
| `pbc='1d'` or `'2d'` | the simulation | makes the magnetisation periodic along x, or x and y |
| tiles: `nx`, `ny` or `MacroGeometry` | the demag | adds the field of copies of the sample |

The mesh is an ordinary mesh and knows nothing about either. This is the same
as in older versions of finmag. What has changed is listed under
[Changes from older versions](#changes-from-older-versions).

## Use

```python
import finmag
import numpy as np
from dolfinx.mesh import create_box
from mpi4py import MPI

mesh = create_box(MPI.COMM_WORLD, [np.zeros(3), np.array([40., 30., 6.])], [8, 6, 2])
sim = finmag.sim_with(mesh, Ms=8e5, m_init=(1, 0, 1), A=1.3e-11, unit_length=1e-9,
                      pbc='2d', demag_solver='FMM')
```

- **Mesh:** opposite faces must have the same nodes and facets, as in a box
  mesh. Otherwise `ValueError` is raised.
- **Demag with the FMM:** uses 1001 tiles along each periodic direction unless
  `nx` or `ny` is given. The number of tiles hardly affects the time.
- **Demag with the dense solver** (`'FK'`, the default): needs `nx` and `ny`,
  for example `nx=11, ny=11`. Its setup time grows with the number of tiles.
- **Limits:** one MPI rank only. The treecode demag is refused. There is no
  option for infinitely many tiles.

Tiles can also be used without `pbc`. The sample then has copies around it, but
exchange and DMI still see free edges. Tiles touch unless a spacing is given.

The field at the centre of the film above, uniformly magnetised, shows what each
part does. An infinite film would have 0 and −1:

| `pbc` | Tiles | H_x/M_s, m along x | H_z/M_s, m along z |
|---|---|---|---|
| none | 1 | −0.0580 | −0.8392 |
| none | 3×3 | −0.0191 | −0.9469 |
| `'2d'` | 3×3 | 0 | −0.9469 |
| none | 21×21 | −0.0027 | −0.9924 |
| `'2d'` | 1001×1001 | 0 | −0.9998 |

With `pbc`, the outer edges of the array carry no magnetic charge in this case,
because the periodic faces are not treated as surfaces. The remaining difference
for m along z comes from the finite number of tiles.

## Arrays and nodes

A node on a far face (largest x or y) is the same point as its partner on the
near face. The mesh has both. **`sim.m` has only the near one**, so it is shorter
than the mesh, and its columns don't line up with `mesh.geometry.x`.

| One entry for each distinct node | All nodes of the mesh, equal values on opposite faces |
|---|---|
| `sim.m`, `sim.dmdt` | `m_field.get_ordered_numpy_array_xxx()` |
| `sim.alpha`, if it varies | `m_field.coords_and_values()` |
| `sim.effective_field()` | `m_field.as_array()` (in dof order) |
| `compute_field()` of an energy | saved files: VTK, XDMF, HDF5, `.npy` |

To go from one to the other:

```python
m = sim.m.reshape((3, -1))
x = mesh.geometry.x[sim.pbc.nodes]   # position of each column of m
m_all = m[:, sim.pbc.index]          # one column for each node of the mesh
```

- **Setting `m`:** `sim.set_m` takes an array of either length. If values on
  opposite faces differ, from an array or from a function, the near face's are
  used.
- **Pins** are node numbers of the mesh, not positions in `sim.m`. Pinning a node
  on one face pins its partner too.
- **Varying damping:** set `sim.alpha` with a function. The array that
  `sim.alpha` returns can't be passed back, because the setter expects all nodes,
  in dof order.

## Changes from older versions

| | dolfin versions (`python2`, `python3`) | This version |
|---|---|---|
| Function space | one unknown for each pair of nodes (`constrained_domain`) | both unknowns are kept, with equal values |
| Length of `sim.m` and the other arrays above | distinct nodes | the same |
| Order of `sim.m` | dolfin's dof order | order of the mesh nodes |
| `m_field.as_array()`, and `.npy` files | distinct nodes | all nodes |
| `pbc` with a demag, without tiles | field of a single, isolated sample, without a warning | FMM: 1001 tiles in each periodic direction; dense: `ValueError` |
| Demag at faces where tiles touch | treated as surfaces | with `pbc`, treated as interior |
| Meshes that don't match on opposite faces | not checked | `ValueError` |

**Check old scripts that used `pbc` with a demag but no tiles:** they now stop with
an error, or give a different (periodic) field with the FMM. `nx=1, ny=1` gives
the old field of an isolated sample, and logs a warning.

## How it works

DOLFINx has no `constrained_domain`. Instead:

1. `finmag.util.pbc2d` pairs the nodes on opposite faces.
2. Each energy is assembled on the ordinary mesh. A node on a face then has only
   the contributions of the elements on its own side, so the values at paired
   nodes are added. The sum is what a single shared node would have.
   The nodal volumes are added in the same way.
3. The time integrator works on the distinct nodes only.
4. Where tiles touch, the demag solves its two Poisson problems with paired nodes
   merged, and leaves the periodic faces out of the surface. The boundary operator adds the
   field of the other tiles.

Averaging or copying finished field values between faces would not be enough:
each side would still have the field of a free edge.

If you write a new energy, assemble it with `finmag.field.assemble_owned`, which
does step 2. A plain DOLFINx `assemble_vector` gives wrong values at the faces.

## Examples

- [`tutorial-spin-waves-in-periodic-system`](../doc/ipython_notebooks_src/tutorial-spin-waves-in-periodic-system.ipynb):
  a spin wave crossing the boundary.
- [`tutorial-nmag-example-2.18`](../doc/ipython_notebooks_src/tutorial-nmag-example-2.18.ipynb):
  a film made of tiles, with `pbc='2d'`.
- [`tutorial-macrogeometry-1d`](../doc/ipython_notebooks_src/tutorial-macrogeometry-1d.ipynb):
  tiles only.
- [`skyrmion_on_corner.py`](../dev/dolfinx/pbc/skyrmion_on_corner.py): a skyrmion
  across the corner of a tile.
- [`spin_waves.py`](../dev/dolfinx/pbc/spin_waves.py): spin-wave frequencies of an
  infinite film against the theory of Kalinikos and Slavin
  ([figure](../dev/dolfinx/pbc/spin_waves.png)). They agree within 0.2% for the
  longest wave (250 nm) and 3.1% for the shortest (42 nm) on cells of 2.5 nm.
