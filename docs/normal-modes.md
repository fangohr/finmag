# Normal modes

`finmag.normal_mode_simulation` makes a simulation that can compute its normal
modes in two ways. Relax it first.

```python
import finmag
from finmag.example.normal_modes import disk

sim = disk()          # a relaxed permalloy disk
freqs, modes, errors = sim.compute_normal_modes(n_values=10)   # GHz
sim.plot_spatially_resolved_normal_mode(0, outfilename="mode_0.png")
sim.export_normal_mode_animation(0, filename="mode_0.pvd")     # for ParaView
```

**Eigenmodes.** `compute_normal_modes` linearises the LLG equation around the
current magnetisation and solves the eigenvalue problem. `solver` is
`"scipy_sparse"` (default), `"scipy_dense"`, `"slepc_krylovschur"` or an
instance from `finmag.normal_modes.eigenmodes.eigensolvers`.

**Ringdown.** `run_ringdown` records the dynamics after a change of the field.
`plot_spectrum`, `find_peak_near_frequency` and
`export_normal_mode_animation_from_ringdown` work on what it saved. Leaving out
`H_ext` switches the applied field off.

## Parts of a sample

Mark the regions to see which parts resonate at which frequency:

```python
sim.mark_regions(lambda pt: "left" if pt[0] < 0 else "right")
sim.run_ringdown(t_end=5e-9, alpha=0.01, H_ext=[1e5, 0, 0],
                 save_m_every=1e-11, m_snapshots_filename="m.npy")
sim.plot_spectrum(t_step=1e-11, t_ini=0, t_end=5e-9, mesh_region="left",
                  outfilename="spectrum_left.png")
sim.compute_normal_modes()
sim.plot_spatially_resolved_normal_mode(0, region="left",
                                        outfilename="mode_left.png")
```

`mesh_region` needs the snapshots of `save_m_every`: the averages in the `.ndt`
file are of the whole sample.

## Periodic boundaries

With `pbc="1d"` or `"2d"` the modes have the period of the mesh, so waves
longer than the mesh are missing. Use a longer mesh to see them. The matrices
have one row per distinct node. The returned modes have an entry for each node
of the mesh, copied to the far faces. See
[periodic-boundaries.md](periodic-boundaries.md).

## Cost

The matrix is dense and is filled column by column, with four effective fields
for each of the 2N columns, or two with `differentiate_H_numerically=False`.
Time grows at least as N² and memory as N², so this is for meshes of up to a few
thousand nodes. Use a ringdown for larger ones.

## Differences from older versions

- Movies (`.avi`, `.jpg`) need ParaView's Python module and are not ported.
  Since `create_movies=True` is still the default of
  `export_eigenmode_animations`, pass `create_movies=False`.
- Generated names of `.pvd` files contain `12-345_GHz` instead of `12.345_GHz`.
  DOLFINx drops what follows a point, so the frames would overwrite each other.
- SLEPc finds the smallest eigenvalues by inverting the matrix. Without that it
  did not converge for some problems.
- `example.normal_modes.disk` makes its mesh and relaxes, instead of loading a
  stored state.
