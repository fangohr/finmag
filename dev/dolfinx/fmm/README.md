# Fast demag probes

The FMM boundary operator started here and is now `Demag(solver='FMM')`
(`src/finmag/energies/demag/fmm_bem.py`, `native/src/fmm`). What is left:

- `benchmark.py`: full field with the dense and FMM boundary operators and
  both Poisson solvers.

      pixi run -e dolfinx python dev/dolfinx/fmm/benchmark.py cube:32 film:70

- `std_prob_4.py`: muMAG Standard Problem 4 with the dense and FMM demag, against
  the published solution, with run times. `std_prob_4.png` is its output on an
  Apple Silicon Mac (12 cores); the three runs took 48 minutes.

- `film_array.py`: the same film in an array of 5×5 and 1001×1001, with the dense
  and FMM periodic demag (`film_array.png`). The four runs took 11 minutes.

- `skyrmion.py`: relaxes the skyrmion of the nanodisk tutorial notebook with the
  dense and FMM demag, and compares the results (`skyrmion.png`).

- `fast_poisson.py`: probe for meshes too large for `solver_type='LU'`: CG with
  cheaper AMG settings and a warm start. Not in `src/`: warm starting needs an
  owner ruling (register P1).
