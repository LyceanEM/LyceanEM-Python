"""
Plotting with PyVista (``pip install lyceanem[viz]``).

Every figure is a :class:`pyvista.Plotter` (scenes, meshes, patterns and
maps) or a :class:`pyvista.Chart2D` (line graphs). Functions build the
figure and return it without showing it, so you can add to it first; call
``.show()`` to open the window, or ``.show(screenshot="figure.png")`` to
save it. Functions that draw into a plotter take ``plotter=`` to add to an
existing one, including one subplot of a multi-panel plotter::

    import pyvista as pv
    pl = pv.Plotter(shape=(1, 2))
    pl.subplot(0, 0)
    lem.plotting.plot_scene(antenna, plotter=pl)
    pl.subplot(0, 1)
    lem.plotting.plot_pattern(pattern, plotter=pl)
    pl.show()

:func:`~lyceanem.plotting.to_pyvista` converts geometry and results to PyVista datasets for
your own plots, filters or files (``.save("scene.vtp")``).

On a machine without a display (a cluster node, CI), set
``pyvista.OFF_SCREEN = True`` and save screenshots. VTK 9.4 and later falls
back to EGL, then OSMesa, when there is no display; the system needs the
matching library (``libegl1`` or ``libosmesa6`` on Debian and Ubuntu), or
run under a virtual display such as Xvfb.

Each plotter these functions draw on records what it shows in the attribute
``_lyceanem_view``: ``"3d"`` for scenes, 3D patterns and fields at points,
``"map"`` once any map is drawn on it. The documentation build reads it to
give 3D figures an interactive viewer and keep maps as images. (The name is
private because PyVista plotters refuse new public attributes.)
"""
from __future__ import annotations

from typing import Iterable, Mapping, Optional, Sequence

import numpy as np

DB_FLOOR = -300.0


def _pv():
    try:
        import pyvista as pv
    except ImportError as exc:          # pragma: no cover - exercised without pyvista
        raise ImportError("plotting needs PyVista: pip install lyceanem[viz]") from exc
    return pv


def _mark(plotter, view: str):
    """Record on ``plotter`` what it shows: ``"3d"`` or ``"map"``; a map is never overridden.

    PyVista (0.45 and later) lets new attributes onto a plotter only when
    their names start with ``_``, hence ``_lyceanem_view``.
    """
    if view == "map" or getattr(plotter, "_lyceanem_view", None) != "map":
        try:
            plotter._lyceanem_view = view
        except AttributeError:          # a plotter type that takes no new attributes at all
            pass
    return plotter


# ----------------------------------------------------------------------------
# Array builders (no PyVista needed; tested on their own)
# ----------------------------------------------------------------------------
def mesh_arrays(mesh) -> tuple[np.ndarray, np.ndarray]:
    """Global vertices (V, 3) and the VTK face array [3, i, j, k, 3, ...] of a TriangleMesh."""
    tri = np.asarray(mesh.triangles, dtype=np.int64)
    faces = np.column_stack([np.full(len(tri), 3, np.int64), tri]).ravel()
    return np.asarray(mesh.vertices, float) + np.asarray(mesh.origin, float), faces


def _directivity_db(result, component: str = "total") -> np.ndarray:
    """Directivity in dBi on the result's grid, for patterns, envelopes and beam maps."""
    if hasattr(result, "e_theta") or hasattr(result, "d_total"):
        return np.asarray(result.directivity(component, db=True), float)
    return np.asarray(result.directivity(db=True), float)


def pattern_surface_arrays(result, *, component: str = "total", dynamic_range_db: float = 30.0,
                           scale: float = 1.0, center: Sequence[float] = (0.0, 0.0, 0.0)):
    """Coordinates and values of a 3D pattern surface on the result's grid.

    The radius in each direction is ``scale`` times the directivity above
    (peak - dynamic range), divided by the dynamic range, so the peak sits at
    ``scale`` metres from ``center`` and anything at or below the floor at
    the centre. Returns X, Y, Z (n_el, n_az) and the clipped dBi values.
    """
    d = _directivity_db(result, component)
    top = float(np.nanmax(d))
    floor = top - float(dynamic_range_db)
    dc = np.clip(np.nan_to_num(d, nan=floor, neginf=floor), floor, top)
    r = scale * (dc - floor) / max(float(dynamic_range_db), 1e-12)
    xyz = result.grid.directions() * r[..., None] + np.asarray(center, float)
    return xyz[..., 0], xyz[..., 1], xyz[..., 2], dc


def map_arrays(x: np.ndarray, y: np.ndarray, values: np.ndarray, *, clim: Sequence[float]):
    """A flat grid in z = 0 for a map of values[i_y, i_x], with values clipped to clim."""
    X, Y = np.meshgrid(np.asarray(x, float), np.asarray(y, float))
    v = np.asarray(values, float)
    if v.shape != X.shape:
        raise ValueError(f"values have shape {v.shape}; the axes need {X.shape} (n_y, n_x)")
    lo, hi = float(clim[0]), float(clim[1])
    return X, Y, np.zeros_like(X), np.clip(np.nan_to_num(v, nan=lo, neginf=lo, posinf=hi), lo, hi)


# ----------------------------------------------------------------------------
# Conversion
# ----------------------------------------------------------------------------
def to_pyvista(obj, **kwargs):
    """A PyVista dataset for a geometry object or result.

    ================================  ====================================================
    Object                            Dataset
    ================================  ====================================================
    TriangleMesh, Surface             PolyData of triangles; cell data ``Area``, ``Normals``
    PointSet                          PolyData of points; point data ``Normals``, ``Area``
    Antenna                           MultiBlock: ``structure`` and ``aperture``
    Environment                       MultiBlock: ``blocker i``, ``scatterer i``
    FarfieldPattern, ApertureProjection,
    DirectivityMap                    StructuredGrid pattern surface (see
                                      :func:`~lyceanem.plotting.pattern_surface_arrays`); point data
                                      ``Directivity (dBi)``; keyword arguments go there
    FieldAtPoints                     PolyData of sinks; point data ``E`` (real part),
                                      ``|E| (dBV/m)``, ``Power density (W/m^2)``
    ================================  ====================================================
    """
    pv = _pv()
    from .primitives import PointSet, TriangleMesh
    from .results import ApertureProjection, DirectivityMap, FarfieldPattern, FieldAtPoints
    from .scene import Antenna, Environment, Surface

    if isinstance(obj, Surface):
        obj = obj.mesh
    if isinstance(obj, TriangleMesh):
        pts, faces = mesh_arrays(obj)
        poly = pv.PolyData(pts, faces=faces)
        poly.cell_data["Area"] = np.asarray(obj.areas)
        poly.cell_data["Normals"] = np.asarray(obj.normals)
        return poly
    if isinstance(obj, PointSet):
        poly = pv.PolyData(np.asarray(obj.world_positions, float))
        poly.point_data["Normals"] = np.asarray(obj.normals)
        if obj.areas is not None:
            poly.point_data["Area"] = np.asarray(obj.areas)
        return poly
    if isinstance(obj, Antenna):
        blocks = pv.MultiBlock()
        s = obj.world_structure()
        if s is not None:
            blocks["structure"] = to_pyvista(s.mesh)
        blocks["aperture"] = to_pyvista(obj.world_aperture())
        return blocks
    if isinstance(obj, Environment):
        blocks = pv.MultiBlock()
        for i, m in enumerate(obj.blockers):
            blocks[f"blocker {i}"] = to_pyvista(m)
        for i, s in enumerate(obj.scatterers):
            blocks[f"scatterer {i}"] = to_pyvista(s.mesh)
        return blocks
    if isinstance(obj, (FarfieldPattern, ApertureProjection, DirectivityMap)):
        X, Y, Z, d = pattern_surface_arrays(obj, **kwargs)
        grid = pv.StructuredGrid(X, Y, Z)
        grid.point_data["Directivity (dBi)"] = d.ravel(order="F")
        return grid
    if isinstance(obj, FieldAtPoints):
        poly = pv.PolyData(np.asarray(obj.sinks.world_positions, float))
        mag = np.linalg.norm(obj.e, axis=1)
        poly.point_data["E"] = np.real(obj.e)
        poly.point_data["|E| (dBV/m)"] = 20 * np.log10(np.maximum(mag, 1e-30))
        poly.point_data["Power density (W/m^2)"] = obj.power_density()
        return poly
    raise TypeError(f"cannot convert {type(obj).__name__} to PyVista")


# ----------------------------------------------------------------------------
# Scenes
# ----------------------------------------------------------------------------
def _parts(obj):
    """(meshes, point sets) that make up an object to draw."""
    from .primitives import PointSet, TriangleMesh
    from .scene import Antenna, Environment, Surface
    if isinstance(obj, Antenna):
        s = obj.world_structure()
        return ([s.mesh] if s is not None else []), [obj.world_aperture()]
    if isinstance(obj, Environment):
        return list(obj.blockers) + [s.mesh for s in obj.scatterers], []
    if isinstance(obj, Surface):
        return [obj.mesh], []
    if isinstance(obj, TriangleMesh):
        return [obj], []
    if isinstance(obj, PointSet):
        return [], [obj]
    raise TypeError(f"cannot plot {type(obj).__name__}; expected geometry, an Antenna or an "
                    "Environment")


def plot_scene(*objects, plotter=None, mesh_color: str = "lightgrey", point_color: str = "tomato",
               point_size: float = 8.0, show_edges: bool = False, opacity: float = 1.0,
               normals: bool = False, normal_length: Optional[float] = None,
               axes: bool = True, title: Optional[str] = None):
    """Draw meshes, point sets, antennas and environments in one 3D view.

    Meshes are drawn as shaded surfaces, aperture and other point sets as
    spheres; ``normals=True`` adds an arrow along each point's normal
    (``normal_length`` metres, default 5 % of the scene). Returns the
    plotter.
    """
    pv = _pv()
    pl = plotter if plotter is not None else pv.Plotter()
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    for obj in objects:
        meshes, points = _parts(obj)
        for m in meshes:
            poly = to_pyvista(m)
            pl.add_mesh(poly, color=mesh_color, show_edges=show_edges, opacity=opacity,
                        smooth_shading=False)
            b = np.asarray(poly.bounds, float).reshape(3, 2)
            lo, hi = np.minimum(lo, b[:, 0]), np.maximum(hi, b[:, 1])
        for p in points:
            w = np.asarray(p.world_positions, float)
            pl.add_points(w, color=point_color, point_size=point_size,
                          render_points_as_spheres=True)
            lo, hi = np.minimum(lo, w.min(axis=0)), np.maximum(hi, w.max(axis=0))
            if normals:
                span = float(np.max(hi - lo)) if np.all(np.isfinite(hi - lo)) else 1.0
                L = normal_length or 0.05 * (span or 1.0)
                pl.add_arrows(w, np.asarray(p.normals, float), mag=L, color=point_color)
    if axes:
        pl.add_axes()
    if title:
        pl.add_title(title, font_size=12)
    return _mark(pl, "3d")


# ----------------------------------------------------------------------------
# Patterns and maps
# ----------------------------------------------------------------------------
def plot_map(x, y, values, *, x_label: str = "x", y_label: str = "y", scalar_label: str = "",
             clim: Optional[Sequence[float]] = None, cmap: str = "viridis",
             contours: Optional[Iterable[float]] = None, contour_color: str = "black",
             plotter=None, title: Optional[str] = None):
    """A 2D map of ``values[i_y, i_x]`` over axes ``x`` and ``y``, viewed from above.

    Values are clipped to ``clim`` (default: their range). ``contours`` adds
    lines at those levels. Axis ticks show the data coordinates, so a map
    over azimuth and elevation reads in degrees. Returns the plotter.
    """
    pv = _pv()
    v = np.asarray(values, float)
    finite = v[np.isfinite(v)]
    if clim is None:
        clim = (float(finite.min()), float(finite.max())) if finite.size else (0.0, 1.0)
    X, Y, Z, vc = map_arrays(x, y, v, clim=clim)
    grid = pv.StructuredGrid(X, Y, Z)
    name = scalar_label or "value"
    grid.point_data[name] = vc.ravel(order="F")
    pl = plotter if plotter is not None else pv.Plotter()
    pl.add_mesh(grid, scalars=name, cmap=cmap, clim=list(clim), lighting=False,
                scalar_bar_args={"title": scalar_label, "vertical": True})
    if contours is not None:
        levels = [float(c) for c in contours if clim[0] < c < clim[1]]
        if levels:
            lines = grid.contour(isosurfaces=levels, scalars=name)
            if lines.n_points:
                pl.add_mesh(lines, color=contour_color, line_width=1.0, show_scalar_bar=False)
    pl.show_bounds(xtitle=x_label, ytitle=y_label, ztitle="", show_zaxis=False,
                   show_zlabels=False, location="outer", use_2d=True)
    pl.view_xy()
    if title:
        pl.add_title(title, font_size=12)
    return _mark(pl, "map")


def plot_pattern(result, *, component: str = "total", dynamic_range_db: float = 40.0,
                 cmap: str = "viridis", contours: Optional[Iterable[float]] = None,
                 plotter=None, title: Optional[str] = None):
    """Directivity (dBi) over azimuth and elevation, as a map.

    ``result`` is a :class:`~lyceanem.FarfieldPattern`,
    :class:`~lyceanem.ApertureProjection` or :class:`~lyceanem.DirectivityMap`;
    ``component`` is ``"total"``, ``"theta"`` or ``"phi"`` (patterns and
    maps). The colour scale spans ``dynamic_range_db`` below the peak.
    """
    d = _directivity_db(result, component)
    top = float(np.ceil(np.nanmax(d)))
    g = result.grid
    if title is None:
        title = f"Directivity ({component}), peak {np.nanmax(d):.1f} dBi"
    return plot_map(g.az_deg, g.el_deg, d, x_label="Azimuth (deg)", y_label="Elevation (deg)",
                    scalar_label="dBi", clim=(top - dynamic_range_db, top), cmap=cmap,
                    contours=contours, plotter=plotter, title=title)


def plot_pattern_3d(result, *, component: str = "total", dynamic_range_db: float = 30.0,
                    scale: float = 1.0, center: Sequence[float] = (0.0, 0.0, 0.0),
                    cmap: str = "viridis", opacity: float = 1.0, plotter=None,
                    title: Optional[str] = None):
    """Directivity as a 3D surface around ``center``, coloured by dBi.

    The radius is the directivity above (peak - ``dynamic_range_db``),
    scaled so the peak is ``scale`` metres out. Give the scale and centre of
    your structure, and pass the plotter from :func:`~lyceanem.plotting.plot_scene`, to draw
    the pattern over the antenna. Returns the plotter.
    """
    pv = _pv()
    grid = to_pyvista(result, component=component, dynamic_range_db=dynamic_range_db,
                      scale=scale, center=center)
    top = float(grid.point_data["Directivity (dBi)"].max())
    pl = plotter if plotter is not None else pv.Plotter()
    pl.add_mesh(grid, scalars="Directivity (dBi)", cmap=cmap, opacity=opacity,
                clim=[top - dynamic_range_db, top], smooth_shading=True,
                scalar_bar_args={"title": "dBi", "vertical": True})
    if title is None:
        title = f"Directivity, peak {top:.1f} dBi"
    if title:
        pl.add_title(title, font_size=12)
    return _mark(pl, "3d")


def plot_fields(fields, *, quantity: str = "|E| (dBV/m)", plotter=None, cmap: str = "viridis",
                point_size: float = 6.0, clim: Optional[Sequence[float]] = None,
                title: Optional[str] = None):
    """Sinks coloured by ``"|E| (dBV/m)"`` or ``"Power density (W/m^2)"``. Returns the plotter."""
    pv = _pv()
    poly = to_pyvista(fields)
    if quantity not in poly.point_data:
        raise ValueError("quantity must be '|E| (dBV/m)' or 'Power density (W/m^2)'")
    pl = plotter if plotter is not None else pv.Plotter()
    pl.add_mesh(poly, scalars=quantity, cmap=cmap, point_size=point_size,
                render_points_as_spheres=True, clim=None if clim is None else list(clim),
                scalar_bar_args={"title": quantity, "vertical": True})
    if title:
        pl.add_title(title, font_size=12)
    return _mark(pl, "3d")


# ----------------------------------------------------------------------------
# Line graphs
# ----------------------------------------------------------------------------
_COLOURS = ("#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2",
            "#7f7f7f")


def line_chart(x, lines: Mapping[str, object], *, x_label: str = "x",
               y_label: str = "y", title: Optional[str] = None,
               x_range: Optional[Sequence[float]] = None,
               y_range: Optional[Sequence[float]] = None,
               points: Optional[Mapping[str, tuple]] = None,
               styles: Optional[Mapping[str, str]] = None,
               colors: Optional[Mapping[str, str]] = None, width: float = 2.0):
    """A line graph: one line per entry of ``lines``, label to y values over ``x``.

    A value may also be an ``(x, y)`` pair, for a line with its own x values
    (a reference level, a marker line). ``points`` adds marker series, label
    to ``(x, y)``; ``styles`` sets a line style per label (``"-"``, ``"--"``,
    ``":"``, ``"-."``) and ``colors`` a colour per label (black suits a
    reference line). Returns a :class:`pyvista.Chart2D`; ``chart.show()``
    displays it, and ``plotter.add_chart(chart)`` puts it in a plotter or
    subplot.
    """
    pv = _pv()
    chart = pv.Chart2D(x_label=x_label, y_label=y_label)
    xs = np.asarray(x, float)
    styles = dict(styles or {})
    colors = dict(colors or {})
    for i, (label, y) in enumerate(lines.items()):
        if isinstance(y, tuple) and len(y) == 2:
            lx, ly = np.asarray(y[0], float), np.asarray(y[1], float)
        else:
            lx, ly = xs, np.asarray(y, float)
        chart.line(lx, ly, color=colors.get(label, _COLOURS[i % len(_COLOURS)]), width=width,
                   style=styles.get(label, "-"), label=label)
    for j, (label, (px, py)) in enumerate((points or {}).items()):
        chart.scatter(np.asarray(px, float), np.asarray(py, float), color="black", size=8,
                      style="o", label=label)
    if x_range is not None:
        chart.x_range = [float(x_range[0]), float(x_range[1])]
    if y_range is not None:
        chart.y_range = [float(y_range[0]), float(y_range[1])]
    if title:
        chart.title = title
    chart.legend_visible = len(lines) + len(points or {}) > 1
    return chart


def plot_cut(result, *, el_deg: Optional[float] = None, az_deg: Optional[float] = None,
             components: Sequence[str] = ("total", "theta", "phi"), floor_db: float = -40.0,
             title: Optional[str] = None):
    """Directivity (dBi) along a cut of constant elevation (default 0) or constant azimuth."""
    g = result.grid
    lines = {}
    if az_deg is None:
        e = 0.0 if el_deg is None else float(el_deg)
        i = int(np.argmin(np.abs(g.el_deg - e)))
        for c in components:
            lines[c] = np.maximum(result.directivity(c, db=True)[i], floor_db)
        x, xl = g.az_deg, "Azimuth (deg)"
        title = title or f"Elevation {g.el_deg[i]:g} deg"
    else:
        j = int(np.argmin(np.abs(g.az_deg - float(az_deg))))
        for c in components:
            lines[c] = np.maximum(result.directivity(c, db=True)[:, j], floor_db)
        x, xl = g.el_deg, "Elevation (deg)"
        title = title or f"Azimuth {g.az_deg[j]:g} deg"
    return line_chart(x, lines, x_label=xl, y_label="Directivity (dBi)", title=title)


__all__ = ["to_pyvista", "plot_scene", "plot_map", "plot_pattern", "plot_pattern_3d",
           "plot_fields", "line_chart", "plot_cut", "mesh_arrays", "pattern_surface_arrays",
           "map_arrays"]
