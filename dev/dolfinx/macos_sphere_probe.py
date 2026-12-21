"""Bounded diagnostic probe for the macOS FK-demag sphere tolerance failures.

On osx-arm64 CI, ``fk_demag_test.py`` exceeds two master tolerances on the
r=1, maxh=0.2 gmsh sphere (max field diff 1.13e-2 vs 7e-3; max energy-density
rel diff 2.35% vs 1.7%), while the cube golden-BEM and oracle compares pass.
This probe separates "gmsh produced a different mesh on arm64" from "the same
mesh gives different numbers": it prints the raw gmsh mesh statistics and a
coordinate hash next to the Linux reference values, and the four sphere
quantities the tests check. It also writes the raw mesh to
``macos-sphere-mesh.npz`` so the mesh can be replayed on Linux.

Not a gate; run by the macOS workflow only while the port is brought up.
[Claude Opus 5.5]
"""

import hashlib
import json
import platform
import sys

import numpy as np

# Linux x86-64 reference (gmsh 4.15.2, dolfinx env, measured 2026-12-21).
LINUX_REFERENCE = {
    "nodes": 661,
    "tets": 2694,
    "coord_hash": "257eef5091058f21",
    "quality_minSICN_min": 0.30596,
    "max_field_diff_per_axis": [0.00437562, 0.00184738, 0.00233558],
    "energy_rel_diff": 0.0210816,
    "energy_density_max_rel_diff": 0.0107481,
}


def raw_gmsh_mesh(r=1.0, maxh=0.2):
    """Same OCC sphere and size options as finmag.util.meshes._make_build."""
    import gmsh
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("probe")
        occ = gmsh.model.occ
        vol = occ.addSphere(0, 0, 0, r)
        occ.synchronize()
        gmsh.model.addPhysicalGroup(3, [vol], 1)
        gmsh.option.setNumber("Mesh.MeshSizeMax", maxh)
        gmsh.option.setNumber("Mesh.MeshSizeMin", 0.0)
        gmsh.model.mesh.generate(3)
        _tags, x, _ = gmsh.model.mesh.getNodes()
        _types, etags, conn = gmsh.model.mesh.getElements(3)
        quality = gmsh.model.mesh.getElementQualities(etags[0], "minSICN")
        return {
            "gmsh": gmsh.__version__,
            "x": x.reshape(-1, 3),
            "conn": conn[0].reshape(-1, 4),
            "quality": np.asarray(quality),
        }
    finally:
        gmsh.finalize()


def coord_hash(x):
    rows = np.round(x, 9)
    rows = rows[np.lexsort(rows.T[::-1])]
    return hashlib.sha256(rows.tobytes()).hexdigest()[:16]


def sphere_quantities():
    from finmag.energies.demag import fk_demag_test as t
    demag = t.setup_demag_sphere(1)
    H = demag.compute_field().reshape((3, -1))
    diff = np.max(np.abs(H - np.array([-1.0 / 3, 0, 0])[:, None]), axis=1)
    Ms = 800e3
    demag = t.setup_demag_sphere(Ms)
    E = demag.compute_energy()
    E_expected = (1.0 / 6.0) * t.mu0 * Ms ** 2 * t.volume
    rho = demag.energy_density()
    rho_expected = E_expected / t.volume
    return {
        "max_field_diff_per_axis": [float(v) for v in diff],
        "energy_rel_diff": float(abs(E - E_expected) / E_expected),
        "energy_density_max_rel_diff": float(
            np.max(np.abs(rho - rho_expected)) / rho_expected),
    }


def main():
    raw = raw_gmsh_mesh()
    np.savez(sys.argv[1] if len(sys.argv) > 1 else "macos-sphere-mesh.npz",
             x=raw["x"], conn=raw["conn"])
    q = raw["quality"]
    report = {
        "machine": platform.machine(),
        "system": platform.system(),
        "gmsh": raw["gmsh"],
        "nodes": int(raw["x"].shape[0]),
        "tets": int(raw["conn"].shape[0]),
        "coord_hash": coord_hash(raw["x"]),
        "quality_minSICN": {"min": float(q.min()), "p1": float(np.percentile(q, 1)),
                            "mean": float(q.mean())},
    }
    report.update(sphere_quantities())
    print(json.dumps({"probe": report, "linux_reference": LINUX_REFERENCE},
                     indent=2))


if __name__ == "__main__":
    main()
