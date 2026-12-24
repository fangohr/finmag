"""Relaxing a skyrmion with the dense and the FMM demag.

The problem is ``doc/ipython_notebooks_src/tutorial-relaxing-and-plotting-a-nanodisk``:
an FeGe disk, 100 nm across and 10 nm thick, starting from a reversed core.
Every solver runs it from the same state, on the same mesh, to the same
stopping criterion.

    python dev/dolfinx/fmm/skyrmion.py run fk OUTPUT      # default: dense, Krylov
    python dev/dolfinx/fmm/skyrmion.py run fk-lu OUTPUT   # dense, direct Poisson
    python dev/dolfinx/fmm/skyrmion.py run fmm-lu OUTPUT  # FMM, direct Poisson
    python dev/dolfinx/fmm/skyrmion.py plot OUTPUT        # skyrmion.png
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

MS, A, D = 384e3, 8.78e-12, 1.58e-3
DIAMETER, THICKNESS, MAXH = 100.0, 10.0, 2.5  # nm
SOLVERS = {"fk": ("FK", None), "fk-lu": ("FK", "LU"), "fmm-lu": ("FMM", "LU")}


def initial_state(x):
    core = x[0]**2 + x[1]**2 <= (DIAMETER / 4)**2
    return np.array([0 * x[0], 0 * x[0], np.where(core, 1.0, -1.0)])


def run(label, output, stopping_dmdt=0.1):
    import finmag
    from finmag.energies import DMI, Demag, Exchange
    from finmag.util.meshes import nanodisk

    solver, solver_type = SOLVERS[label]
    mesh = nanodisk(DIAMETER, THICKNESS, MAXH, save_result=False)
    sim = finmag.Simulation(mesh, MS, unit_length=1e-9,
                            name="skyrmion_" + label.replace("-", "_"))
    sim.alpha = 1.0
    sim.set_m(initial_state)
    sim.add(Exchange(A))
    sim.add(DMI(D))
    demag = Demag(solver=solver, solver_type=solver_type)
    start = time.perf_counter()
    sim.add(demag)
    demag.compute_field()
    setup = time.perf_counter() - start

    compute, spent, rows = demag.compute_field, [], []

    def timed():
        start = time.perf_counter()
        field = compute()
        spent.append(time.perf_counter() - start)
        return field

    demag.compute_field = timed
    sim.schedule(lambda sim: rows.append([sim.t, *sim.m_average, sim.total_energy()]),
                 every=2e-12)
    sim.schedule(lambda sim: print("{}: {:.1f} ns after {:.0f} s".format(
        label, sim.t * 1e9, time.perf_counter() - start), flush=True), every=1e-10)
    start = time.perf_counter()
    sim.relax(stopping_dmdt=stopping_dmdt)
    total = time.perf_counter() - start
    info = dict(
        solver=label, setup_s=setup, run_s=total, demag_s=sum(spent),
        fields=len(spent), field_ms=1e3 * float(np.median(spent)), t_end=sim.t,
        energy=float(sim.total_energy()), nodes=mesh.geometry.x.shape[0],
        boundary_nodes=len(demag._b2g_map),
        tetrahedra=mesh.topology.index_map(3).size_local,
        settings=getattr(demag, "settings", None))
    np.savez(Path(output) / (label + ".npz"), rows=np.array(rows),
             m=sim.m.reshape(3, -1), field=compute().reshape(3, -1),
             x=sim.S1.tabulate_dof_coordinates(), info=json.dumps(info))
    print(json.dumps(info))


INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
NAMES = {"fk": "Dense, Krylov\n(default)", "fk-lu": "Dense, LU", "fmm-lu": "FMM, LU"}


def render(x, m, size=(1200, 700)):
    """Image of the disk, coloured by m_z, with arrows along m on its top."""
    import vtk
    from scipy.spatial import Delaunay
    from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy

    def points(p):
        out = vtk.vtkPoints()
        out.SetData(numpy_to_vtk(np.ascontiguousarray(p), deep=True))
        return out

    def scalars(values):
        array = numpy_to_vtk(np.ascontiguousarray(values), deep=True)
        array.SetName("mz")
        return array

    colours = vtk.vtkColorTransferFunction()
    for value, rgb in ((-1, (0.09, 0.34, 0.67)), (0, (0.94, 0.94, 0.94)),
                       (1, (0.79, 0.18, 0.19))):
        colours.AddRGBPoint(value, *rgb)

    def actor(source):
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputConnection(source.GetOutputPort())
        mapper.SetLookupTable(colours)
        out = vtk.vtkActor()
        out.SetMapper(mapper)
        out.GetProperty().SetAmbient(0.45)
        out.GetProperty().SetDiffuse(0.6)
        return out

    renderer = vtk.vtkRenderer()
    renderer.SetBackground(1, 1, 1)
    grid = vtk.vtkUnstructuredGrid()
    grid.SetPoints(points(x))
    for tetrahedron in Delaunay(x).simplices:
        grid.InsertNextCell(vtk.VTK_TETRA, 4, [int(i) for i in tetrahedron])
    grid.GetPointData().SetScalars(scalars(m[2]))
    surface = vtk.vtkDataSetSurfaceFilter()
    surface.SetInputData(grid)
    renderer.AddActor(actor(surface))

    from scipy.interpolate import LinearNDInterpolator
    top = x[:, 2] > x[:, 2].max() - 1e-6
    a = np.arange(-48, 49, 6.0)
    a, b = (v.ravel() for v in np.meshgrid(a, a))
    inside = np.hypot(a, b) < DIAMETER / 2 - 2
    a, b = a[inside], b[inside]
    arrows = LinearNDInterpolator(x[top, :2], m[:, top].T)(a, b)
    cloud = vtk.vtkPolyData()
    cloud.SetPoints(points(np.c_[a, b, np.full(len(a), x[:, 2].max() + 3.0)]))
    vectors = numpy_to_vtk(np.ascontiguousarray(arrows), deep=True)
    cloud.GetPointData().SetVectors(vectors)
    cloud.GetPointData().SetScalars(scalars(arrows[:, 2]))
    arrow = vtk.vtkArrowSource()
    arrow.SetTipRadius(0.22)
    arrow.SetTipLength(0.45)
    arrow.SetShaftRadius(0.08)
    arrow.SetTipResolution(24)
    glyph = vtk.vtkGlyph3D()
    glyph.SetInputData(cloud)
    glyph.SetSourceConnection(arrow.GetOutputPort())
    glyph.SetScaleFactor(6.0)
    glyph.SetScaleModeToDataScalingOff()
    glyph.SetColorModeToColorByScalar()
    renderer.AddActor(actor(glyph))

    window = vtk.vtkRenderWindow()
    window.SetOffScreenRendering(1)
    window.SetMultiSamples(8)
    window.SetSize(*size)
    window.AddRenderer(renderer)
    camera = renderer.GetActiveCamera()
    camera.SetFocalPoint(0, 0, 0)
    camera.SetPosition(0, -190, 170)
    camera.SetViewUp(0, 0, 1)
    camera.SetViewAngle(18)
    renderer.ResetCameraClippingRange()
    window.Render()
    grab = vtk.vtkWindowToImageFilter()
    grab.SetInput(window)
    grab.ReadFrontBufferOff()
    grab.Update()
    image = grab.GetOutput()
    width, height, _ = image.GetDimensions()
    return vtk_to_numpy(image.GetPointData().GetScalars()).reshape(
        height, width, -1)[::-1]


def plot(output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = {k: np.load(Path(output) / (k + ".npz")) for k in SOLVERS}
    info = {k: json.loads(str(r["info"])) for k, r in runs.items()}
    dense, fmm = runs["fk-lu"], runs["fmm-lu"]
    n = min(len(dense["rows"]), len(fmm["rows"]))
    a, b = dense["rows"][:n], fmm["rows"][:n]
    ns = 1e9 * a[:, 0]

    plt.rcParams.update({
        "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlesize": 11, "axes.titlelocation": "left", "axes.axisbelow": True})
    figure = plt.figure(figsize=(12, 8.2), dpi=130)
    grid = figure.add_gridspec(2, 6, height_ratios=(1, 1), hspace=0.3, wspace=1.3,
                               left=0.07, right=0.97, top=0.95, bottom=0.07)
    for place, run, title in ((grid[0, :3], dense, "Final state, dense matrix"),
                              (grid[0, 3:], fmm, "Final state, FMM")):
        axes = figure.add_subplot(place)
        axes.imshow(render(run["x"], run["m"]))
        axes.set_title(title)
        axes.axis("off")
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    bar = figure.colorbar(plt.cm.ScalarMappable(
        Normalize(-1, 1), LinearSegmentedColormap.from_list(
            "m", ["#1757ac", "#f0f0f0", "#c92e30"])),
        cax=figure.add_axes([0.42, 0.525, 0.16, 0.012]), orientation="horizontal",
        ticks=(-1, 0, 1))
    bar.outline.set_visible(False)
    bar.set_label("$m_z$", labelpad=-2)

    every = max(1, n // 22)
    for column, index, scale, title in (
            (slice(0, 2), 3, 1, "Average $m_z$"),
            (slice(2, 4), 4, 1e18, "Total energy (10$^{-18}$ J), from 0.03 ns")):
        axes = figure.add_subplot(grid[1, column])
        axes.plot(ns, scale * a[:, index], color=BLUE, lw=2, label="Dense matrix")
        axes.plot(ns[::every], scale * b[::every, index], "o", color=ORANGE, ms=6,
                  mec="white", mew=1, label="FMM")
        if index == 4:  # it starts far above the range of interest
            axes.set_ylim(scale * a[-1, 4] - 0.1, scale * a[ns >= 0.03][0, 4] + 0.1)
        axes.set_title(title)
        axes.set_xlabel("Time (ns)")
        axes.grid(color=GRID, lw=0.8)
        axes.legend(frameon=False)

    axes = figure.add_subplot(grid[1, 4:])
    keys = list(SOLVERS)
    demag = np.array([info[k]["demag_s"] for k in keys])
    other = np.array([info[k]["run_s"] for k in keys]) - demag
    axes.bar(range(3), demag, 0.4, color=AQUA, edgecolor="white", lw=1.5, label="Demag field")
    axes.bar(range(3), other, 0.4, bottom=demag, color="#b9b9b9", edgecolor="white",
             lw=1.5, label="Everything else")
    for i, total in enumerate(demag + other):
        axes.annotate("{:.0f} s".format(total), (i, total), (0, 4),
                      textcoords="offset points", ha="center")
    axes.set_xticks(range(3), [NAMES[k] for k in keys])
    axes.set_title("Time to relax (s)")
    axes.set_ylim(0, 1.3 * (demag + other).max())
    axes.grid(axis="y", color=GRID, lw=0.8)
    axes.legend(frameon=False, loc="upper right")
    figure.savefig(Path(output) / "skyrmion.png")

    reference = dense["m"]
    for k in keys:
        r = runs[k]
        dm = np.linalg.norm(r["m"] - reference, axis=0).max()
        dh = np.linalg.norm(r["field"] - dense["field"], axis=0).max() / MS
        q = min(n, len(r["rows"]))
        print("{:7s} setup {setup_s:5.1f} s  run {run_s:6.1f} s  demag {demag_s:6.1f} s "
              "({fields} fields, {field_ms:.1f} ms)  t_end {t_end:.3e}  E {energy:.8e}".format(
                  k, **info[k]),
              " largest |dm| {:.1e}  |dH|/Ms {:.1e}  curve difference {:.1e}".format(
                  dm, dh, np.abs(r["rows"][:q, 1:4] - dense["rows"][:q, 1:4]).max()))
    print(info["fmm-lu"])


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2], sys.argv[3], *map(float, sys.argv[4:]))
    else:
        plot(sys.argv[2])
