# Fast demag probes

The FMM boundary operator started here and is now `Demag(solver='FMM')`
(`src/finmag/energies/demag/fmm_bem.py`, `native/src/fmm`). What is left:

- `benchmark.py`: full field with the dense and FMM boundary operators and
  both Poisson solvers.

      pixi run -e dolfinx python dev/dolfinx/fmm/benchmark.py cube:32 film:70

- `fast_poisson.py`: probe for meshes too large for `solver_type='LU'`: CG with
  cheaper AMG settings and a warm start. Not in `src/`: warm starting needs an
  owner ruling (register P1).
