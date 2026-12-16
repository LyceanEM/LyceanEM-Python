"""
Make the user-guide figures: ``docs/source/_figures/<name>.png``, plus ``<name>.vtksz`` for 3D views.

Usage (from the repository root; ``docs/prebuild.py`` runs it for you)::

    python docs/make_figures.py              # every figure
    python docs/make_figures.py --list
    python docs/make_figures.py quickstart_horn_pattern

The gallery's figures come from the example scripts; these are the figures
of the rst pages (quick start, plotting guide), which Sphinx cannot reuse
between builds the way Sphinx-Gallery reuses example output. Each is placed
in a page with ``.. lyceanem-figure:: <name>``. A figure registered with
``interactive=True`` also gets its vtk.js scene and so an Interactive Scene
tab.

The code of each figure repeats the code shown on its page: change both
together. Runs on the engine ``LYCEANEM_ENGINE`` selects (``docs/prebuild.py``
sets it), with the gallery's theme and window size.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "docs" / "source" / "_figures"
sys.path.insert(0, str(REPO / "docs" / "source" / "_ext"))

FIGURES: dict = {}


def figure(name: str, interactive: bool):
    def register(fn):
        FIGURES[name] = (fn, interactive)
        return fn
    return register


# ---------------------------------------------------------------- the quick start's model
_cache: dict = {}


def quickstart():
    """The horn, excitation and pattern of getting_started/quickstart.rst, steps 1 to 4."""
    if not _cache:
        import lyceanem as lem
        frequency = 10e9
        wavelength = lem.C0 / frequency
        body, aperture = lem.mesh.horn(4 * wavelength, 2 * wavelength, 5 * wavelength,
                                       wall=0.5 * wavelength, flare_deg=10,
                                       spacing=wavelength / 4)
        horn = lem.Antenna(aperture=aperture, structure=body).rotated(y_deg=30)
        excitation = lem.Uniform(polarisation=(0, 1, 0), power=1.0)
        grid = lem.SphericalGrid.regular(2.0)
        pattern = lem.farfield(horn, excitation=excitation, grid=grid, frequency=frequency)
        _cache.update(lem=lem, frequency=frequency, wavelength=wavelength, horn=horn,
                      excitation=excitation, pattern=pattern)
    return _cache


@figure("quickstart_pattern_map", interactive=False)
def quickstart_pattern_map():
    q = quickstart()
    return q["pattern"].plot()


@figure("quickstart_horn_pattern", interactive=True)
def quickstart_horn_pattern():
    q = quickstart()
    lem = q["lem"]
    pl = lem.plotting.plot_scene(q["horn"])
    lem.plotting.plot_pattern_3d(q["pattern"], dynamic_range_db=30, scale=0.3, plotter=pl)
    return pl


@figure("quickstart_fields_line", interactive=False)
def quickstart_fields_line():
    q = quickstart()
    lem, horn, excitation = q["lem"], q["horn"], q["excitation"]
    frequency, wavelength = q["frequency"], q["wavelength"]
    x = np.linspace(-1, 1, 201)
    line = lem.PointSet(np.column_stack([x, np.zeros_like(x), np.full_like(x, 1.0)]),
                        np.tile([0, 0, -1.0], (len(x), 1)))
    plate = lem.mesh.plate(0.2, 0.2, spacing=wavelength / 4).transformed(
        lem.Pose.from_translation((0.3, 0, 0.5)))
    fields = lem.scattering(horn, line, excitation=excitation, frequency=frequency,
                            environment=lem.Environment(blockers=[plate]))
    free = lem.scattering(horn, line, excitation=excitation, frequency=frequency)
    return lem.plotting.line_chart(
        x, {"Free space": 20 * np.log10(np.linalg.norm(free.e, axis=1)),
            "Plate blocking": 20 * np.log10(np.linalg.norm(fields.e, axis=1) + 1e-12)},
        x_label="x (m) at z = 1 m", y_label="|E| (dBV/m)", y_range=(-10, 45))


@figure("plotting_scene_and_pattern", interactive=True)
def plotting_scene_and_pattern():
    q = quickstart()
    lem = q["lem"]
    pl = lem.plotting.plot_scene(q["horn"], normals=True)
    lem.plotting.plot_pattern_3d(q["pattern"], dynamic_range_db=30, scale=0.3, opacity=0.8,
                                 plotter=pl)
    return pl


# ---------------------------------------------------------------- writing the files
def export_scene(plotter, path: Path) -> None:
    """Write the vtk.js scene of a shown plotter (trame-pyvista's exporter, else PyVista's)."""
    component = getattr(plotter, "trame", None)
    if component is not None and hasattr(component, "export_vtksz"):
        component.export_vtksz(filename=str(path))
    else:
        plotter.export_vtksz(str(path))


def render(name: str, out: Path = OUT) -> list[Path]:
    import pyvista as pv

    fn, interactive = FIGURES[name]
    obj = fn()
    if not isinstance(obj, pv.Plotter):              # a chart: put it in a plotter of its own
        pl = pv.Plotter()
        pl.add_chart(obj)
        obj = pl
    png, scene = out / f"{name}.png", out / f"{name}.vtksz"
    obj.show(auto_close=False)
    obj.screenshot(str(png))
    written = [png]
    if interactive:
        export_scene(obj, scene)
        written.append(scene)
    obj.close()
    return written


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip(),
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", help="figures to make (default: all)")
    ap.add_argument("--list", action="store_true", help="list the figures and exit")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)
    if args.list:
        for name, (_, interactive) in FIGURES.items():
            print(f"{name}{'  (interactive)' if interactive else ''}")
        return 0
    unknown = sorted(set(args.names) - set(FIGURES))
    if unknown:
        print(f"make_figures: unknown figures {unknown}; --list shows them", file=sys.stderr)
        return 2

    import pyvista as pv
    from lyceanem_scraper import ResetPyVista

    pv.OFF_SCREEN = True
    ResetPyVista()(None, None, "before")
    names = args.names or list(FIGURES)
    if not args.names:                               # a full run starts from an empty folder
        shutil.rmtree(args.out, ignore_errors=True)
    args.out.mkdir(parents=True, exist_ok=True)
    for name in names:
        for path in render(name, args.out):
            print(f"make_figures: wrote {path.relative_to(REPO) if path.is_relative_to(REPO) else path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
