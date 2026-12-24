"""Spin-wave dispersion of an infinite film, against Kalinikos and Slavin.

A permalloy film, periodic in x and y, starts with a weak sum of waves along x,
one for each wavelength that fits the tile. Their frequencies are compared with
the dipole-exchange theory for thin films (B. A. Kalinikos and A. N. Slavin,
J. Phys. C 19, 7013 (1986), lowest mode, free surface spins) for a film
magnetised along the waves, across them in the plane, and out of the plane.

    pixi run python dev/dolfinx/pbc/spin_waves.py run CASE OUTPUT   # each of CASES
    pixi run python dev/dolfinx/pbc/spin_waves.py plot OUTPUT       # spin_waves.png
"""
import sys
import time
from pathlib import Path

import numpy as np

MS, A, MU0 = 8e5, 1.3e-11, 4e-7 * np.pi
LENGTH, WIDTH, THICKNESS = 250.0, 20.0, 5.0  # nm
CELLS = (100, 8, 2)
WAVES = np.arange(0, 7)
WEAK, END, EVERY = 1e-3, 0.3e-9, 2e-12  # rad, s, s
# direction of m and of the applied field, and the field in A/m
CASES = {"along": ((1, 0, 0), 8e4), "across": ((0, 1, 0), 8e4),
         "normal": ((0, 0, 1), 9e5)}


def theory(case, k, gamma):
    """Frequency in Hz for wavenumbers ``k`` in 1/m."""
    _, field = CASES[case]
    kd = np.maximum(k * THICKNESS * 1e-9, 1e-12)
    P = 1 + np.expm1(-kd) / kd
    H = field - (MS if case == "normal" else 0) + 2 * A / (MU0 * MS) * k ** 2
    if case == "normal":
        F = P
    elif case == "along":
        F = 1 - P
    else:
        F = 1 + MS * P * (1 - P) / H
    return gamma * np.sqrt(H * (H + MS * F)) / (2 * np.pi)


def frequency(t, signal):
    """Frequency of the sine that fits ``signal`` best."""
    from scipy.optimize import minimize_scalar

    def misfit(f):
        basis = np.column_stack([np.cos(2 * np.pi * f * t), np.sin(2 * np.pi * f * t)])
        coefficients = np.linalg.lstsq(basis, signal, rcond=None)[0]
        return np.linalg.norm(signal - basis @ coefficients) / np.linalg.norm(signal)

    step = 0.2 / t[-1]
    coarse = np.arange(step, 0.5 / (t[1] - t[0]), step)
    best = coarse[np.argmin([misfit(f) for f in coarse])]
    fit = minimize_scalar(misfit, bounds=(best - step, best + step), method="bounded",
                          options=dict(xatol=1e-6 * best))
    return fit.x, fit.fun


def run(case, output):
    import finmag
    from dolfinx import mesh as dmesh
    from mpi4py import MPI

    direction, field = CASES[case]
    direction = np.array(direction, dtype=float)
    first = np.array([0, 0, 1.0]) if case != "normal" else np.array([1.0, 0, 0])
    phases = 2.4 * WAVES  # so that the waves do not add up to a peak

    def start(p):
        waves = np.cos(2 * np.pi * WAVES * p[0] / LENGTH + phases).sum()
        return direction + WEAK * waves * first

    mesh = dmesh.create_box(
        MPI.COMM_WORLD, [np.zeros(3), np.array([LENGTH, WIDTH, THICKNESS])], CELLS)
    sim = finmag.sim_with(
        mesh, MS, start, alpha=0.0, unit_length=1e-9, A=A,
        H_ext=tuple(field * direction), pbc="2d", demag_solver="FMM",
        demag_solver_type="LU", name="spin_waves_" + case)
    sim.set_tol(1e-8, 1e-8)

    x = mesh.geometry.x[sim.pbc.nodes, 0]
    project = np.exp(-2j * np.pi * np.outer(WAVES, x) / LENGTH) / len(x)
    times, spectra = [], []

    def record(sim):
        times.append(sim.t)
        spectra.append(project @ (first @ sim.m.reshape((3, -1))))

    sim.schedule(record, every=EVERY)
    begin = time.perf_counter()
    sim.run_until(END)
    t, spectra = np.array(times), np.array(spectra)
    signals = (spectra * np.exp(-1j * phases)).real
    fits = np.array([frequency(t, s) for s in signals.T])
    k = 2 * np.pi * WAVES / (LENGTH * 1e-9)
    expected = theory(case, k, sim.gamma)
    np.savez(Path(output) / (case + ".npz"), k=k, f=fits[:, 0], gamma=sim.gamma)
    print("{}: {:.0f} s".format(case, time.perf_counter() - begin))
    for row in zip(k * 1e-9, fits[:, 0] * 1e-9, expected * 1e-9,
                   100 * (fits[:, 0] / expected - 1), fits[:, 1]):
        print("  k {:.4f} /nm  {:7.3f} GHz  theory {:7.3f}  {:+.2f}%  misfit {:.1e}".format(*row))


def plot(output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = {"along": "Magnetised along the waves",
             "across": "Magnetised across the waves, in the plane",
             "normal": "Magnetised out of the plane"}
    colours = {"along": "#2a78d6", "across": "#eb6834", "normal": "#1baf7a"}
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False,
                         "axes.spines.right": False})
    figure, axes = plt.subplots(figsize=(8, 5.2), layout="constrained")
    k = np.linspace(0, 2 * np.pi * WAVES[-1] / LENGTH, 300)
    for case in CASES:
        data = np.load(Path(output) / (case + ".npz"))
        axes.plot(k, 1e-9 * theory(case, 1e9 * k, float(data["gamma"])),
                  color=colours[case], lw=2)
        axes.plot(1e-9 * data["k"], 1e-9 * data["f"], "o", color=colours[case], ms=8,
                  mec="white", mew=1.5, label=names[case])
    axes.plot([], [], color="#52514e", lw=2, label="Kalinikos and Slavin")
    axes.set(xlabel="Wavenumber (1/nm)", ylabel="Frequency (GHz)", xlim=(-0.002, None),
             ylim=(0, None), title="Spin waves in a 5 nm permalloy film, pbc='2d'")
    axes.grid(color="#e4e3df", lw=0.8)
    axes.set_axisbelow(True)
    axes.legend(frameon=False, loc="upper left")
    figure.savefig(Path(output) / "spin_waves.png", dpi=130)


if __name__ == "__main__":
    dict(run=run, plot=plot)[sys.argv[1]](*sys.argv[2:])
