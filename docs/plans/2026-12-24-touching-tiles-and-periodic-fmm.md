# Touching tiles and periodic demag with the FMM — findings and next steps

**Status:** since applied to finmag, with a finite number of tiles, on the branch `periodic-fmm`. The text below is as
written before that. Appendix B, run on Linux (arm64 and x86-64), gave 3 of 60 boxes wrong before the patch and 0 after.

(Written 2026-12-24 on branch `fast-demag`, commit `a9733287`. **Nothing here has been applied to finmag.** Part 1
was tested on scratch copies of the native kernel only, not through DOLFINx or the demag solver. Part 2 is a design;
the periodic sum it relies on is implemented and tested in fmmgen, not in finmag.)

Relevant register rows: **D17** (touching tiles refused) and **D36** (the defect does not reproduce on macOS).

## 1. Touching tiles: probable root cause, and a fix

### What is wrong

`boundary_element` (`native/src/treecode_bem/common.c`) already has the right treatment for a node that coincides with
a vertex of an image triangle: `solid_angle_single_reduced` adds the solid angle of the neighbouring tile, seen along
`T`. This is needed because the potential of a double layer jumps across the surface, and the node must see the
neighbour's surface from outside.

But that branch runs only if `solid_angle_single` returns **exactly** `0.0`, and that depends on rounding:

- The vertex is computed as `y + T` with `T` = the mesh extent, so it equals the node bit for bit only for convenient
  coordinates. Otherwise it is off by about 1e-16, the solid angle is an arbitrary number, and the general formula
  runs with a distance of almost zero.
- The same comparison decides whether the node lies in the plane of a triangle. `atan2(tiny, negative)` is pi, not 0.

So the failure depends on the **coordinates**, not on the platform as such. On this Mac, where D36 says that the defect
does not reproduce, a slab of 7.3 x 7.3 x 0.7 fails: 18 of 92 nodes have wrong row sums in a 3 x 3 touching tiling.
Clang and GCC, with and without FMA, all fail on it. A cube from -10 to 10 is exact to 1e-15 with all of them.

**Not explained:** why Linux fails on that cube (`test_pbc_coincident_tile_spacing_produces_a_non_finite_bem`) and
macOS does not. An exact comparison makes such differences likely, but I have not run anything on Linux. D36 records
that moving coordinates by one ulp did not remove the non-finite entries there, so check the patch on Linux before
calling this the root cause of D17.

### The fix

Compare with a tolerance relative to the triangle's size (1e-9), snap coinciding vertices to the node, and treat
triangles in the node's plane explicitly. The patch is in appendix A. Results for a 3 x 3 touching tiling, on macOS:

| Check | Original | Patched |
|---|---|---|
| Boxes with wrong row sums, of 65 (5 chosen, 60 random) | 20 | 0 |
| Worst row sum of the copies, should be 0 | 99 (non-finite) | 1.4e-13 |
| One tile (`T = 0`), all entries | | identical |

The patched matrix is also the limit of a shrinking gap: the largest difference from the original kernel with a
relative gap of 1e-4, 1e-5, 1e-6 and 1e-7 is 5e-2, 8e-3, 1e-3 and 1e-4.

### Limits

- **The meshes of opposite faces must match** node for node. A node inside a neighbour's triangle still misses that
  tile's solid angle: shifting a copy by a third of a cell gave row sums wrong by up to 0.5. Structured boxes match;
  Gmsh needs periodic surfaces. Refuse the rest by checking that the row sums of `build_periodic_bem` are -1.
- **Overlapping tiles (`pitch < extent`) have no meaning** and should stay refused.

### To do

- [ ] Reproduce with appendix B on Linux, then apply appendix A and run it again. With the patch it must print
  `0 of 60 boxes wrong`.
- [ ] `dolfinx-native-build`, then `dolfinx-src-treecode-pytest`. If the fix holds, these start to fail *because* it
  holds, and need new expectations: the strict xfails `test_field_1d`, `test_field_2d` and
  `test_pbc_out_of_plane_thin_film_analytic_limit_touching_tiles`, and the pin
  `test_pbc_coincident_tile_spacing_produces_a_non_finite_bem`. Remove their platform conditions (D36).
- [ ] `test_pbc_out_of_plane_thin_film_analytic_limit_touching_tiles` xfails on macOS as well, on a
  flat slab. Whether that is this bug or its 3 x 3 tiling is too small for its bounds is not known; the pinned
  `Nx` with a small gap is 0.0079 for 3 x 3, which would pass.
- [ ] Add a test with inconvenient coordinates, such as 7.3 x 7.3 x 0.7 starting at (-0.4, 0.2, 0.1). The current ones
  use round numbers, which is why the defect looked like a platform difference.
- [ ] Add a row-sum check to `build_periodic_bem`.
- [ ] Only then allow `pitch == extent` in `_reject_touching_macro_geometry` (`src/finmag/sim/sim.py`) and update D17,
  D36 and `docs/SUPPORTED.md`.

`fmm.cpp` and the treecode call `boundary_element` with `T = 0`, for which the patch changes nothing in the tests above.

## 2. Periodic demag with `solver='FMM'`, finite or infinite

`FMMBEM` refuses `macrogeometry`, so periodic demag needs the dense matrix: memory grows as n², and assembly as n² times
the number of tiles. Neither is necessary, and the number of tiles need not be finite either.

### Method

The potential of all copies that are not next to the sample is smooth inside it. So:

1. **Near copies** (about the 8 around it for a film; none for tiles spaced by twice their size or more) are handled
   like the sample itself: expansions for distant pairs, and exact Lindholm integrals in the sparse near matrix for close
   ones, now with `T` not zero. Part 1 is what makes this work when tiles touch.
2. **All other copies** go through one small grid. Take the dipoles to p³ points around the sample (p = 10 to 14),
   multiply by a precomputed matrix, and interpolate the result at the boundary nodes. The matrix comes from a table of
   the lattice sum over the displacement, made once per geometry. Its cost does not depend on the number of copies.

For infinitely many copies, sum growing symmetric blocks and extrapolate from the powers of the block size that remain.

### What exists

This is implemented in fmmgen, in `fmmgen/periodic.py` (table, extrapolation) and `fmmgen/cpp/lattice.hpp` (particles to
grid and back, with OpenMP). It is on the branch `targets-and-copies`, commit `3d9d2b2`, in the worktree
`~/fmmgen-kifmm` on this machine; **not pushed** as of this note. Measured there, for point charges and dipoles:

- Films and wires agree with the exact Fourier series. The worst error of the lattice part, which includes the near
  copies summed exactly, is 2e-7 for p = 10, 1e-8 for p = 12 and 8e-10 for p = 14, also when tiles touch.
- For 100,000 dipoles at order 6 on an M2 Pro, the distant copies take about 20 ms per solve. An infinite film takes
  213 ms in all on the CPU, against 77 ms for one sample (41 against 8 ms on the GPU).

fmmgen's own solver cannot replace `native/src/fmm` as it is, because it has point sources only and the near
field here needs the exact triangle integrals. The grid part can be reused: its sources are the dipole quadrature points
that `fmm_apply` already fills (`k->mu`).

### Things to get right

- **Sign:** fmmgen's dipole potential is `-mu.R/R^3` with `R = target - source`, as noted in `fmm.cpp`, and is divided by
  `4 pi` there. The grid has the same convention.
- **Repeat along one or two axes only.** With three, the sum of a dipole lattice depends on the shape of the whole;
  fmmgen refuses it with an error.
- **One tile may be long and its period short.** Copies count as near within about the sample's largest size, so a 10 x 1
  sample tiled in both directions has 63 tiles in the near part.
- **`fmm_exact` and the tuning in `fmm_bem.py` need the copies too**, or `tol` will be checked against one tile.

### To do

- [ ] Part 1 first.
- [ ] Near copies in `fmm.cpp`: image cells in the interaction lists, `T` in the near matrix.
- [ ] Distant copies: port `lattice.hpp` and store the matrix from Python, or depend on fmmgen for the table.
- [ ] `MacroGeometry`: a way to ask for infinitely many tiles. This is new API, so an owner decision.
- [ ] Tests: the dense periodic matrix for 3 x 3 and 5 x 5; row sums of -1; for an infinite film with touching tiles,
  `H = -M` out of plane and 0 in plane.

## Appendix A: patch for `native/src/treecode_bem/common.c`

Tested as described in part 1. Save it to a file and use `git apply`.

```diff
--- a/native/src/treecode_bem/common.c
+++ b/native/src/treecode_bem/common.c
@@ -182,6 +182,7 @@
   
 }
 
+#define TOUCH 1e-9
 void boundary_element(double *xp, double *y1, double *y2, double *y3, double *res, double *T) {
 
     int i;
@@ -205,14 +206,32 @@
       res[i]=0;
     }
 
-    omega = solid_angle_single(xp, x1, x2, x3);
-
-    if (omega == 0.0) {
-        if (norm(T)>0){
-        	omega = solid_angle_single_reduced(xp, x1, x2, x3, T, res);
-        }
-       return;
+    /* xp + T and x are rounded, so neither a node of a touching copy nor a triangle in the plane of xp
+       gives exactly zero: compare with a tolerance relative to the triangle's size. */
+    {
+        double e1[3], e2[3], n[3], r[3], size, height;
+        for (i = 0; i < 3; i++) { e1[i] = x2[i] - x1[i]; e2[i] = x3[i] - x1[i]; }
+        size = fmax(norm(e1), norm(e2));
+        double *corner[3] = {x1, x2, x3};
+        int c, touches = 0;
+        for (c = 0; c < 3; c++) {
+            for (i = 0; i < 3; i++) r[i] = corner[c][i] - xp[i];
+            if (norm(r) <= TOUCH * size) {
+                for (i = 0; i < 3; i++) corner[c][i] = xp[i];
+                touches = 1;
+            }
+        }
+        if (touches) {
+            if (norm(T) > 0) solid_angle_single_reduced(xp, x1, x2, x3, T, res);
+            return;
+        }
+        cross(e1, e2, n);
+        for (i = 0; i < 3; i++) r[i] = x1[i] - xp[i];
+        height = fabs(dot(n, r)) / norm(n);
+        if (height <= TOUCH * size) return;   /* in its plane: no solid angle */
     }
+    omega = solid_angle_single(xp, x1, x2, x3);
+    if (omega == 0.0) return;
 
     for (i = 0; i < 3; i++) {
         rhov1[i] = x1[i] - xp[i];
```

## Appendix B: reproduce it

Needs a C compiler and NumPy, not DOLFINx. Run it from the root of the repository; an argument gives another
directory with the kernel. On macOS it currently prints `19 of 60 boxes wrong; worst row sum of the copies 9.9e+01, should be 0`.

```python
import ctypes, os, subprocess, sys, tempfile
import numpy as np

src = sys.argv[1] if len(sys.argv) > 1 else "native/src/treecode_bem"
so = os.path.join(tempfile.mkdtemp(), "bem.so")
subprocess.run(["cc", "-O2", "-shared", "-fPIC", "-std=gnu99", "-w", f"{src}/common.c", f"{src}/bem_pbc.c", "-o", so, "-lm"],
               check=True)
lib, real, integer = ctypes.CDLL(so), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int)


def box(n, size, origin):
    """Surface nodes and outward triangles of a box with n cells per axis."""
    index, x, triangles = {}, [], []

    def node(p):
        if p not in index:
            index[p] = len(x)
            x.append([origin[k] + size[k] * p[k] / n[k] for k in range(3)])
        return index[p]
    for a in range(3):
        for side in (0, n[a]):
            for i in range(n[(a + 1) % 3]):
                for j in range(n[(a + 2) % 3]):
                    q = []
                    for u, v in ((0, 0), (1, 0), (1, 1), (0, 1)):
                        p = [0, 0, 0]
                        p[a], p[(a + 1) % 3], p[(a + 2) % 3] = side, i + u, j + v
                        q.append(node(tuple(p)))
                    q = q if side else q[::-1]
                    triangles += [q[:3], [q[0], q[2], q[3]]]
    return np.array(x), np.array(triangles, np.int32)


def copies(x, triangles):
    """Sum of the blocks of the 8 touching copies in a 3 x 3 tiling."""
    n, extent, bm = len(x), np.ptp(x, axis=0), np.zeros((len(x), len(x)))
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            if i or j:
                T = np.array([i * extent[0], j * extent[1], 0.0])
                lib.build_matrix_T(x.ctypes.data_as(real), triangles.ctypes.data_as(integer), bm.ctypes.data_as(real),
                                   T.ctypes.data_as(real), n, len(triangles))
    return bm


rng, wrong, worst = np.random.default_rng(0), 0, 0.0
for _ in range(60):
    x, triangles = box(rng.integers(1, 6, 3).tolist(), rng.uniform(0.3, 60, 3), rng.uniform(-30, 30, 3))
    rows = np.abs(np.nan_to_num(copies(x, triangles).sum(axis=1), nan=99, posinf=99, neginf=99)).max()
    wrong, worst = wrong + (rows > 1e-6), max(worst, rows)
print(f"{wrong} of 60 boxes wrong; worst row sum of the copies {worst:.1e}, should be 0")
```
