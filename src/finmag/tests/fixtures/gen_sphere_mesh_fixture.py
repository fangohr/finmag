"""Generate the frozen r=1, maxh=0.2 sphere mesh used by the FK demag sphere
tests (acceptance register D35).

``finmag.util.meshes.sphere(r=1.0, maxh=0.2)`` meshes the sphere with gmsh,
and gmsh does not produce the same mesh on every platform: on linux-64 it
gives 661 vertices / 2694 tetrahedra, on osx-arm64 654 / 2663 (same gmsh
4.15.2). Master's pointwise sphere tolerances in
``energies/demag/fk_demag_test.py`` were measured on the linux-64 mesh and
are not met on the osx-arm64 one, so those tests load this frozen linux-64
mesh instead of generating one.

Run in the dolfinx environment on linux-64 (it refuses to run elsewhere, so
the fixture cannot silently change to another platform's mesh):

    pixi run -e dolfinx python src/finmag/tests/fixtures/gen_sphere_mesh_fixture.py

It writes ``sphere_r1_maxh0_2.npz`` next to this file: the DOLFINx geometry
coordinates ``x`` (float64, N x 3) and the tetrahedron connectivity
``cells`` (int64, M x 4) into ``x``.

[Claude Opus 5.5]
"""

import os
import platform
import sys

import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "sphere_r1_maxh0_2.npz")


def main():
    if (platform.system(), platform.machine()) != ("Linux", "x86_64"):
        sys.exit("generate this fixture on linux-64 only (see docstring)")
    from finmag.util.meshes import sphere
    mesh = sphere(r=1.0, maxh=0.2, save_result=False)
    x = np.ascontiguousarray(mesh.geometry.x, dtype=np.float64)
    cells = np.ascontiguousarray(mesh.geometry.dofmap, dtype=np.int64)
    np.savez_compressed(OUT, x=x, cells=cells)
    print("wrote {}: {} vertices, {} cells".format(OUT, len(x), len(cells)))


if __name__ == "__main__":
    main()
