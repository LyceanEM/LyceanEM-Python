"""
Compatibility with LyceanEM 0.1 (temporary: removed in 0.3).

Scripts written for LyceanEM 0.1 keep running on 0.2. The 0.1 import paths
(``lyceanem.base_classes``, ``lyceanem.models.frequency_domain``,
``lyceanem.geometry.targets`` and so on) are thin wrappers: each one converts
its meshio arguments to the 0.2 types, calls the 0.2 model, and returns
arrays and meshio meshes in the 0.1 shapes. Every wrapper emits a
:class:`~lyceanem.errors.LyceanEMDeprecationWarning` naming its replacement.

This module holds what the wrappers share:

* :data:`settings`, the engine, precision, memory limit and radiator the
  wrappers use (0.1's ``cuda=`` and ``chunks=`` arguments are accepted and
  ignored);
* converters between 0.1's meshio meshes and the 0.2 geometry types, useful
  on their own when a script is moved to the new API a piece at a time
  (:func:`to_point_set`, :func:`to_triangle_meshes`, :func:`from_point_set`,
  :func:`from_triangle_mesh`);
* :func:`release`, which frees the ray-tracing structures the wrappers cache
  between calls.

Names, argument order, array shapes and point-data keys are 0.1's. The
physics is 0.2's, so numbers differ from 0.1 where 0.2 corrected it; see
:doc:`/migration`. Three conventions are worth knowing:

Amplitudes
    0.1 worked in RMS field amplitudes (power density ``|E|^2 / eta``);
    0.2 works in peak amplitudes (``|E|^2 / (2 eta)``). The models are
    linear, so the wrappers pass 0.1's amplitudes straight through:
    ``excitation_function`` returns the RMS values 0.1 returned, and the
    fields that come back are RMS as well.
Sources
    A 0.1 source radiated the vector it was given with the part along each
    ray removed, whatever the surface normal. That is 0.2's ``"electric"``
    radiator (an electric current element along the aperture field,
    J = -2 E / eta; see :class:`lyceanem.Antenna`), so the wrappers use it. Set
    ``settings.radiator = "huygens"`` for 0.2's default aperture model.
Scattering
    0.1 scattered from a cloud of points; 0.2 induces physical-optics
    currents on triangles [AEE §7.10-7.11]. ``scatter_points`` given as a
    triangle mesh (as ``meshedReflector`` returns it) becomes the scattering
    surface; a bare point cloud cannot, so every solid scatters instead and
    a warning says so.

References: [AEE] Balanis, *Advanced Engineering Electromagnetics*; [AT]
Balanis, *Antenna Theory*; the full list is in :doc:`/theory/references`.
"""
from __future__ import annotations

import functools
import hashlib
import os
import sys
import types
import warnings
from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence

import numpy as np

from .engines import EngineName, Precision
from .errors import InputError, LyceanEMDeprecationWarning, LyceanEMWarning, NotSupportedError
from .grids import SphericalGrid
from .primitives import PointSet, TriangleMesh
from .scene import C0, FREE_SPACE, Antenna, Environment, Medium, Radiator, Surface, _as_surface
from .solver import Solver

REMOVED_IN = "0.3"
ETA_LEGACY = 120.0 * np.pi           # the free-space impedance 0.1 used (ohms)
EPSILON = 1e-6                       # 0.1's gap between a solid's face and the points on it (m)


# ----------------------------------------------------------------------------
# Settings and the shared solver
# ----------------------------------------------------------------------------
@dataclass
class Settings:
    """What the 0.1 wrappers run on. Change the attributes of :data:`settings`.

    Attributes
    ----------
    engine : "auto" (default), "drjit" or "numpy"; replaces 0.1's ``cuda=``.
    precision : "single", "double" or None (the engine's native precision).
    memory_limit : working-memory budget in bytes or as ``"8GB"``; None is
        automatic (:mod:`lyceanem.memory`). Replaces 0.1's ``chunks=``.
    radiator : how a 0.1 source becomes currents: "electric" (default, the
        0.1 behaviour), "huygens" or "magnetic" (:class:`lyceanem.Antenna`).
    """

    engine: EngineName = "auto"
    precision: Optional[Precision] = None
    memory_limit: Any = None
    radiator: Radiator = "electric"


settings = Settings()

_state: dict = {"key": None, "solver": None}
_mesh_cache: dict = {}
_MESH_CACHE_SIZE = 32


def solver() -> Solver:
    """The :class:`~lyceanem.Solver` shared by the wrappers (made on first use).

    Sharing one solver lets consecutive legacy calls on the same geometry
    reuse its ray-tracing structures; 0.1 rebuilt them on every call.
    """
    key = (settings.engine, settings.precision, settings.memory_limit)
    if _state["solver"] is None or _state["key"] != key:
        release()
        _state["solver"] = Solver(settings.engine, settings.precision,
                                  memory_limit=settings.memory_limit)
        _state["key"] = key
    return _state["solver"]


def release() -> None:
    """Free the cached ray-tracing structures and converted meshes of the wrappers."""
    s = _state["solver"]
    _state["solver"], _state["key"] = None, None
    _mesh_cache.clear()
    if s is not None:
        s.release()


# ----------------------------------------------------------------------------
# Warnings
# ----------------------------------------------------------------------------
_depth = 0
_PACKAGE = os.path.dirname(os.path.abspath(__file__)) + os.sep


def warn(message: str, category=LyceanEMWarning) -> None:
    """Warn at the first line outside the lyceanem package: the user's call."""
    level = 2
    frame: Optional[types.FrameType] = sys._getframe(1)
    while frame is not None and os.path.abspath(frame.f_code.co_filename).startswith(_PACKAGE):
        frame, level = frame.f_back, level + 1
    warnings.warn(message, category, stacklevel=level)


def _message(name: str, replacement: str) -> str:
    return (f"{name} is part of the LyceanEM 0.1 API and will be removed in LyceanEM "
            f"{REMOVED_IN}; use {replacement} (see the migration guide)")


def deprecated(replacement: str) -> Callable:
    """Mark a 0.1 function: warn once per call site, at the caller's line.

    Wrappers call one another; only the outermost call warns, so the warning
    always points at the user's own line.
    """
    def wrap(func):
        msg = _message(f"{func.__module__}.{func.__qualname__}()", replacement)

        @functools.wraps(func)
        def inner(*args, **kwargs):
            global _depth
            if _depth == 0:
                warn(msg, LyceanEMDeprecationWarning)
            _depth += 1
            try:
                return func(*args, **kwargs)
            finally:
                _depth -= 1

        inner.__deprecated__ = msg
        return inner
    return wrap


def quiet(func):
    """Mark a method of a 0.1 class: its own calls to other wrappers do not warn."""
    @functools.wraps(func)
    def inner(*args, **kwargs):
        global _depth
        _depth += 1
        try:
            return func(*args, **kwargs)
        finally:
            _depth -= 1
    return inner


def deprecated_class(replacement: str) -> Callable:
    """Mark a 0.1 class: constructing it warns; its public methods are :func:`quiet`."""
    def wrap(cls):
        msg = _message(f"{cls.__module__}.{cls.__qualname__}", replacement)
        init = cls.__init__

        @functools.wraps(init)
        def __init__(self, *args, **kwargs):
            global _depth
            if _depth == 0:
                warn(msg, LyceanEMDeprecationWarning)
            _depth += 1
            try:
                init(self, *args, **kwargs)
            finally:
                _depth -= 1

        cls.__init__ = __init__
        for name, attr in list(vars(cls).items()):
            if isinstance(attr, types.FunctionType) and not name.startswith("_"):
                setattr(cls, name, quiet(attr))
        cls.__deprecated__ = msg
        return cls
    return wrap


def not_carried(module: str, names: dict, default: Optional[str] = None) -> Callable:
    """A module ``__getattr__`` that explains 0.1 names which have no 0.2 wrapper.

    ``names`` maps each dropped name to what to use instead. With ``default``
    every other public name gets that explanation too (for modules dropped
    whole). The error is a :class:`~lyceanem.errors.NotSupportedError`, so
    ``from module import name`` shows the explanation.
    """
    def __getattr__(name: str):
        hint = names.get(name)
        if hint is None and default is not None and not name.startswith("_"):
            hint = default
        if hint is None:
            raise AttributeError(f"module {module!r} has no attribute {name!r}")
        raise NotSupportedError(f"{module}.{name} from LyceanEM 0.1 has no wrapper in 0.2: {hint}")
    return __getattr__


# ----------------------------------------------------------------------------
# meshio
# ----------------------------------------------------------------------------
def meshio():
    """The meshio module, or a clear error: the 0.1 API passes meshio meshes everywhere."""
    try:
        import meshio as m
    except ImportError as exc:
        raise ImportError("the LyceanEM 0.1 compatibility wrappers need meshio: "
                          "pip install lyceanem[legacy]") from exc
    return m


def pyvista():
    """The PyVista module, or a clear error."""
    try:
        import pyvista as pv
    except ImportError as exc:
        raise ImportError("this LyceanEM 0.1 function returns or plots PyVista objects: "
                          "pip install lyceanem[legacy]") from exc
    return pv


def is_mesh(obj) -> bool:
    """True for meshio meshes and PyVista datasets (anything with points and point data)."""
    return hasattr(obj, "points") and hasattr(obj, "point_data")


def _blocks(obj):
    """(type, data) for every cell block of a meshio mesh."""
    for block in getattr(obj, "cells", None) or ():
        if isinstance(block, tuple) and len(block) == 2:
            yield block[0], np.asarray(block[1])
        elif hasattr(block, "type") and hasattr(block, "data"):
            yield block.type, np.asarray(block.data)


def triangles_of(obj) -> np.ndarray:
    """Triangles (T, 3) of a meshio mesh or a PyVista PolyData; quads are split in two."""
    out = []
    cells = getattr(obj, "cells", None)
    if isinstance(cells, (list, tuple)):
        for kind, data in _blocks(obj):
            if kind == "triangle" and data.size:
                out.append(data.reshape(-1, 3).astype(np.int64))
            elif kind == "quad" and data.size:
                q = data.reshape(-1, 4).astype(np.int64)
                out += [q[:, [0, 1, 2]], q[:, [0, 2, 3]]]
    elif hasattr(obj, "faces"):
        f = np.asarray(obj.faces, np.int64).ravel()
        if f.size and f.size % 4 == 0 and np.all(f[::4] == 3):
            out.append(f.reshape(-1, 4)[:, 1:])
        else:
            k = 0
            while k < f.size:
                n = int(f[k])
                ids = f[k + 1:k + 1 + n]
                out += [ids[[0, j, j + 1]].reshape(1, 3) for j in range(1, n - 1)]
                k += n + 1
    return np.vstack(out) if out else np.zeros((0, 3), np.int64)


def vertex_cells(n: int):
    """The ``("vertex", ...)`` cell block of an n-point cloud, as 0.1 wrote it."""
    return [("vertex", np.arange(n, dtype=np.int64).reshape(-1, 1))]


# ----------------------------------------------------------------------------
# Triangle geometry in NumPy (0.1 used PyVista filters for these)
# ----------------------------------------------------------------------------
def face_normals_areas(points: np.ndarray, tri: np.ndarray):
    """Unit face normals (T, 3) by the right-hand rule and areas (T,) of triangles."""
    p = np.asarray(points, float)
    cr = np.cross(p[tri[:, 1]] - p[tri[:, 0]], p[tri[:, 2]] - p[tri[:, 0]])
    twice = np.linalg.norm(cr, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        n = np.where(twice[:, None] > 0, cr / twice[:, None], 0.0)
    return n, 0.5 * twice


def point_areas(n_points: int, tri: np.ndarray, areas: np.ndarray) -> np.ndarray:
    """Area per vertex: a third of every triangle it belongs to (0.1's ``compute_areas``).

    The vertex rule of triangle quadrature, exact for linear integrands
    [Dunavant 1985]; the areas sum to the surface area.
    """
    out = np.zeros(n_points)
    np.add.at(out, tri.ravel(), np.repeat(areas / 3.0, 3))
    return out


def point_normals(n_points: int, tri: np.ndarray, normals: np.ndarray) -> np.ndarray:
    """Unit normal per vertex: the normalised sum of the unit normals of its triangles.

    The rule VTK's ``vtkPolyDataNormals`` applies, which 0.1 used through
    PyVista. Vertices on no triangle get NaN, as in 0.1.
    """
    out = np.zeros((n_points, 3))
    for k in range(3):
        np.add.at(out, tri[:, k], normals)
    length = np.linalg.norm(out, axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(length > 0, out / length, np.nan)


def spherical_coordinates(points: np.ndarray):
    """(r, theta, phi) of points about the origin, theta from +z (0.1's ``theta_phi_r``)."""
    p = np.asarray(points, float)
    r = np.linalg.norm(p, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        theta = np.arccos(np.clip(np.where(r > 0, p[:, 2] / r, 1.0), -1.0, 1.0))
    return r, theta, np.arctan2(p[:, 1], p[:, 0])


# ----------------------------------------------------------------------------
# 0.1 meshes -> 0.2 types
# ----------------------------------------------------------------------------
def _column(values, n: int, name: str) -> np.ndarray:
    a = np.asarray(values, float).reshape(-1)
    if a.size != n:
        raise InputError(f"point_data[{name!r}] has {a.size} values for {n} points")
    return a


def to_point_set(mesh, *, role: str = "aperture") -> PointSet:
    """A :class:`~lyceanem.PointSet` from a 0.1 point mesh.

    Parameters
    ----------
    mesh : meshio mesh or PyVista dataset with points and ``Normals`` point data.
    role : ``"aperture"`` needs ``Area`` point data (taken from the triangles,
        a third per vertex, when the mesh has triangles but no areas).
        ``"sinks"`` needs neither: observers in 0.2 receive from every
        direction, so missing or unusable normals are replaced by +z.
    """
    if isinstance(mesh, PointSet):
        return mesh
    if not is_mesh(mesh):
        raise InputError(f"expected a meshio mesh of points; got {type(mesh).__name__}")
    pos = np.asarray(mesh.points, float).reshape(-1, 3)
    n = len(pos)
    pd = mesh.point_data
    normals = np.asarray(pd["Normals"], float).reshape(-1, 3) if "Normals" in pd else None
    if role == "sinks":
        if normals is None or len(normals) != n:
            normals = np.tile([0.0, 0.0, 1.0], (n, 1))
        else:
            bad = ~np.isfinite(normals).all(axis=1) | (np.linalg.norm(normals, axis=1) == 0)
            normals = np.where(bad[:, None], [0.0, 0.0, 1.0], normals)
        return PointSet(pos, normals)
    if normals is None:
        raise InputError("the aperture mesh needs point_data['Normals']")
    if "Area" in pd:
        areas = _column(pd["Area"], n, "Area")
    else:
        tri = triangles_of(mesh)
        if not len(tri):
            raise InputError("the aperture mesh needs point_data['Area'] (square metres per "
                             "point); geometryfunctions.compute_areas adds it to a triangle mesh")
        areas = point_areas(n, tri, face_normals_areas(pos, tri)[1])
    # 0.1 gave isolated points zero area, hence zero weight: keep them, weightless
    areas = np.where(np.isfinite(areas) & (areas > 0), areas, 1e-30)
    return PointSet(pos, normals, areas)


def _triangle_mesh(points, tri) -> Optional[TriangleMesh]:
    """A TriangleMesh for these arrays, reused when the same geometry comes again.

    The solver caches ray-tracing structures by mesh identity, so returning
    the same object for the same arrays lets a loop of legacy calls build
    each structure once. Keys are content hashes: 0.1 meshes are mutable.
    Returns None when no triangle has any area.
    """
    p = np.ascontiguousarray(points, dtype=np.float64)
    t = np.ascontiguousarray(tri, dtype=np.int64)
    key = hashlib.blake2b(p.tobytes() + t.tobytes(), digest_size=16).digest()
    hit = _mesh_cache.get(key)
    if hit is None:
        # zero-area triangles are dropped here, quietly: 0.1 meshes of spheres have them at the
        # poles. (Not by silencing the GeometryWarning: touching the warning filters would make
        # Python repeat every deprecation warning of a loop.)
        t = t[face_normals_areas(p, t)[1] > 0]
        if not len(t):
            return None
        hit = TriangleMesh(p, t)
        if len(_mesh_cache) >= _MESH_CACHE_SIZE:
            _mesh_cache.pop(next(iter(_mesh_cache)))
        _mesh_cache[key] = hit
    return hit


def to_triangle_meshes(obj) -> list:
    """Every triangle mesh in a 0.1 solid argument, as :class:`~lyceanem.TriangleMesh` objects.

    Accepts what 0.1's models accepted for ``antenna_solid`` and
    ``environment``: a meshio mesh, a ``structures`` or ``antenna_structures``
    object, a list of any of these, or None. Meshes without triangles are
    skipped.
    """
    if obj is None:
        return []
    if isinstance(obj, TriangleMesh):
        return [obj]
    if isinstance(obj, Surface):
        return [obj.mesh]
    if isinstance(obj, (list, tuple)):
        return [m for item in obj for m in to_triangle_meshes(item)]
    if hasattr(obj, "_world_solids"):                 # base_classes.structures / antenna_structures
        return to_triangle_meshes(obj._world_solids())
    if is_mesh(obj):
        tri = triangles_of(obj)
        mesh = _triangle_mesh(np.asarray(obj.points, float), tri) if len(tri) else None
        return [] if mesh is None else [mesh]
    raise InputError(f"cannot use {type(obj).__name__} as a solid; expected a meshio mesh, "
                     "structures, antenna_structures or a list of them")


def scatter_surface(mesh) -> Optional[TriangleMesh]:
    """The triangles of a 0.1 ``scatter_points`` mesh, wound to agree with its ``Normals``.

    Physical-optics currents flow on the side a triangle's normal faces
    [AEE §7.10], so triangles whose winding disagrees with the mean of their
    vertices' normals are reversed. Returns None for a mesh without triangles.
    """
    tri = triangles_of(mesh)
    if not len(tri):
        return None
    pts = np.asarray(mesh.points, float)
    if "Normals" in mesh.point_data:
        pn = np.nan_to_num(np.asarray(mesh.point_data["Normals"], float).reshape(-1, 3))
        if len(pn) == len(pts):
            fn, _ = face_normals_areas(pts, tri)
            flip = np.sum(fn * pn[tri].sum(axis=1), axis=1) < 0
            tri = np.where(flip[:, None], tri[:, ::-1], tri)
    return _triangle_mesh(pts, tri)


def environment(antenna_solid, scatter_points, scattering: int) -> Optional[Environment]:
    """The 0.2 environment for 0.1's ``antenna_solid``, ``scatter_points`` and ``scattering``.

    Without scattering every solid only blocks. With scattering, a triangulated
    ``scatter_points`` mesh carries the currents and the solids block, as in
    0.1; without one (None, or a bare point cloud) every solid scatters.
    """
    solids = to_triangle_meshes(antenna_solid)
    if not scattering:
        return Environment(blockers=solids) if solids else None
    if scatter_points is not None:
        surface = scatter_surface(scatter_points)
        if surface is not None:
            return Environment(blockers=solids, scatterers=[surface])
        warn("scatter_points has no triangles: LyceanEM 0.2 scatters from surfaces, so every "
             "solid in antenna_solid scatters instead")
    if not solids:
        raise InputError("scattering >= 1 needs a triangulated scatter_points mesh or solids in "
                         "antenna_solid to scatter from")
    return Environment(scatterers=solids)


def medium(alpha: float, beta: Optional[float], wavelength: float):
    """0.2's medium and frequency arguments for 0.1's ``alpha``, ``beta`` and ``wavelength``.

    ``beta=None`` (the default now) is free space at this wavelength. 0.1's
    default was 2 pi rad/m whatever the wavelength, which 0.2 does not
    reproduce. Other values are honoured through a medium whose propagation
    constant is gamma = alpha + j beta at f = c0 / wavelength:
    eps_r = -(gamma / k0)^2, from gamma = j k0 sqrt(eps_r) [AEE §4.3].

    Returns
    -------
    medium : Medium
    kwargs : ``{"wavelength": ...}`` or ``{"frequency": ...}`` for the model call
    """
    if not wavelength > 0:
        raise InputError(f"wavelength must be positive; got {wavelength}")
    k0 = 2.0 * np.pi / float(wavelength)
    a = float(np.real(alpha))
    b = k0 if beta is None else float(np.real(beta))
    if a == 0.0 and abs(b - k0) <= 1e-6 * k0:
        return FREE_SPACE, {"wavelength": float(wavelength)}
    if a < 0 or b <= 0:
        raise InputError(f"alpha must be >= 0 and beta > 0; got alpha={alpha}, beta={beta}")
    eps_r = -((a + 1j * b) / k0) ** 2
    return Medium(relative_permittivity=complex(eps_r)), {"frequency": C0 / float(wavelength)}


def excitation_fields(desired_E_axis, aperture: PointSet, project_vectors: bool,
                      antenna_axes=None) -> np.ndarray:
    """The aperture field (N, 3) for 0.1's ``desired_E_axis`` argument.

    One vector applies to every point; N rows are used point by point (the
    weights ``excitation_function`` returns). With ``project_vectors`` rows
    are (u, v, n) components in each point's local frame
    (:meth:`lyceanem.PointSet.local_frames`, 0.1's ``vector_mapping``), with
    the normals first turned by ``antenna_axes`` as 0.1 did.
    """
    n = len(aperture)
    E = np.asarray(desired_E_axis, dtype=complex)
    if E.size == 3:
        E = np.repeat(E.reshape(1, 3), n, axis=0)
    elif E.ndim != 2 or E.shape != (n, 3):
        raise InputError(f"desired_E_axis must be one vector or have shape ({n}, 3); "
                         f"got {np.shape(desired_E_axis)}")
    if not project_vectors:
        return E
    frame = aperture
    if antenna_axes is not None and not np.allclose(antenna_axes, np.eye(3)):
        frame = PointSet(aperture.positions, aperture.normals @ np.asarray(antenna_axes, float))
    u, v, w = frame.local_frames()
    return E[:, :1] * u + E[:, 1:2] * v + E[:, 2:3] * w


def source(aperture: PointSet) -> Antenna:
    """A 0.1 source aperture as a 0.2 antenna, with the radiator from :data:`settings`."""
    return Antenna(aperture=aperture, radiator=settings.radiator)


def grid(az_range, el_range, *, n_default: int = 19):
    """A :class:`~lyceanem.SphericalGrid` for 0.1's angle ranges, and how to index back.

    0.1 accepted any azimuths (0 to 360, unsorted, repeated). The grid needs
    increasing azimuths in [-180, 180], so the angles are wrapped and sorted,
    and the returned index arrays put results back in the caller's order:
    ``pattern[np.ix_(i_el, i_az)]``.
    """
    az = np.linspace(-180.0, 180.0, n_default) if az_range is None else \
        np.asarray(az_range, float).reshape(-1)
    el = np.linspace(-90.0, 90.0, n_default) if el_range is None else \
        np.asarray(el_range, float).reshape(-1)
    if np.any(np.abs(el) > 90 + 1e-9):
        raise InputError("elevations must lie in [-90, 90] degrees")
    wrapped = np.where(np.abs(az) <= 180, az, (az + 180.0) % 360.0 - 180.0)
    g_az, i_az = np.unique(np.round(wrapped, 9), return_inverse=True)
    g_el, i_el = np.unique(np.round(np.clip(el, -90, 90), 9), return_inverse=True)
    return SphericalGrid(g_az, g_el), i_el.ravel(), i_az.ravel(), az, el


# ----------------------------------------------------------------------------
# 0.2 types -> 0.1 meshes
# ----------------------------------------------------------------------------
def point_cloud(positions, normals=None, areas=None, **point_data):
    """A meshio point cloud with 0.1's keys: ``Normals`` and ``Area`` point data, vertex cells."""
    m = meshio()
    pos = np.array(positions, dtype=float).reshape(-1, 3)
    pd = {}
    if normals is not None:
        pd["Normals"] = np.array(normals, dtype=float).reshape(-1, 3)
    if areas is not None:
        pd["Area"] = np.array(areas, dtype=float).reshape(-1)
    pd.update(point_data)
    return m.Mesh(pos, vertex_cells(len(pos)), point_data=pd)


def surface_mesh(vertices, triangles):
    """A meshio triangle mesh with 0.1's data: point and cell ``Normals`` and ``Area``."""
    m = meshio()
    v = np.array(vertices, dtype=float).reshape(-1, 3)
    t = np.array(triangles, dtype=np.int64).reshape(-1, 3)
    fn, fa = face_normals_areas(v, t)
    return m.Mesh(v, [("triangle", t)],
                  point_data={"Normals": point_normals(len(v), t, fn),
                              "Area": point_areas(len(v), t, fa)},
                  cell_data={"Normals": [fn], "Area": [fa]})


def from_point_set(points: PointSet):
    """A 0.1 point mesh (global coordinates) from a :class:`~lyceanem.PointSet`."""
    return point_cloud(points.world_positions, points.normals, points.areas)


def from_triangle_mesh(mesh: TriangleMesh):
    """A 0.1 solid (meshio triangle mesh, global coordinates) from a :class:`~lyceanem.TriangleMesh`."""
    return surface_mesh(mesh.vertices + mesh.origin, mesh.triangles)


def copy_mesh(mesh, points=None):
    """A new meshio mesh with the cells of ``mesh``; data dictionaries and lists are copied.

    A PyVista PolyData is accepted too (0.1 passed them to some functions):
    its triangles, or one vertex cell per point if it has none, become the cells.
    """
    m = meshio()
    pts = np.array(mesh.points if points is None else points, dtype=float).reshape(-1, 3)
    cells = [(k, d) for k, d in _blocks(mesh)]
    if not cells:
        tri = triangles_of(mesh)
        cells = [("triangle", tri)] if len(tri) else vertex_cells(len(pts))
    out = m.Mesh(pts, cells)
    out.point_data = {k: np.asarray(mesh.point_data[k]) for k in mesh.point_data.keys()}
    cd = getattr(mesh, "cell_data", None)
    out.cell_data = {} if cd is None else {
        k: [np.asarray(a) for a in cd[k]] if isinstance(cd[k], (list, tuple))
        else [np.asarray(cd[k])] for k in cd.keys()}
    return out


def wake_time(sources: PointSet, sinks: PointSet, env: Optional[Environment], scattering: int,
              line_of_sight: bool, phase_velocity: float) -> float:
    """Shortest geometric delay from any source to any sink (s): 0.1's ``WakeTimes``.

    The direct path when ``line_of_sight``, otherwise the shortest path by
    way of one scatter sample. Blockage is not tested, so this is a lower
    bound on the first arrival.
    """
    from scipy.spatial import cKDTree
    src, snk = sources.world_positions, sinks.world_positions
    best = np.inf
    if line_of_sight:
        best = float(cKDTree(src).query(snk)[0].min())
    if scattering and env is not None and env.scatterers:
        meshes = [_as_surface(s).mesh for s in env.scatterers]
        mid = np.concatenate([m.centroids + m.origin for m in meshes])
        via = cKDTree(src).query(mid)[0] + cKDTree(snk).query(mid)[0]
        best = min(best, float(via.min()))
    return best / phase_velocity if np.isfinite(best) else 0.0


__all__ = ["settings", "Settings", "solver", "release", "to_point_set", "to_triangle_meshes",
           "from_point_set", "from_triangle_mesh", "deprecated", "REMOVED_IN"]


def _all_legacy_modules() -> Sequence[str]:
    """Every module of the 0.1 compatibility layer: the files to delete in 0.3."""
    return (
        "lyceanem.legacy",
        "lyceanem.base_classes",
        "lyceanem.base_types",
        "lyceanem.models",
        "lyceanem.models.frequency_domain",
        "lyceanem.models.time_domain",
        "lyceanem.models.acceleration_structures",
        "lyceanem.geometry",
        "lyceanem.geometry.geometryfunctions",
        "lyceanem.geometry.targets",
        "lyceanem.electromagnetics",
        "lyceanem.electromagnetics.emfunctions",
        "lyceanem.electromagnetics.beamforming",
        "lyceanem.electromagnetics.empropagation",
        "lyceanem.electromagnetics.sources",
        "lyceanem.raycasting",
        "lyceanem.raycasting.rayfunctions",
        "lyceanem.utility",
        "lyceanem.utility.math_functions",
        "lyceanem.utility.mesh_functions",
        "lyceanem.tests",
        "lyceanem.tests.reflectordata",
    )
