"""
LyceanEM 0.1 geometry functions on meshio meshes (temporary: removed in 0.3).

Wrappers that keep 0.1 scripts running; see :mod:`lyceanem.legacy`. New code
uses :class:`lyceanem.Pose`, :class:`lyceanem.TriangleMesh` and
:class:`lyceanem.PointSet`, which carry areas and normals themselves.

Differences from 0.1: areas and normals are computed with NumPy (0.1 went
through PyVista filters), the functions return new meshes without editing
their arguments, and spherical point data (``theta_(Radians)`` and the
E(theta)/E(phi) components) is refreshed when a mesh is moved, where 0.1
left it stale.
"""
from __future__ import annotations

import numpy as np

from .. import legacy as L
from ..errors import InputError
from ..primitives import Pose

_E_KEYS = ("Ex-Real", "Ex-Imag", "Ey-Real", "Ey-Imag", "Ez-Real", "Ez-Imag")
_SPH_KEYS = ("E(theta)-Real", "E(theta)-Imag", "E(phi)-Real", "E(phi)-Imag")


def _rotation_matrix(rotation) -> np.ndarray:
    """3 x 3 matrix for 0.1's rotation argument: a rotation vector (radians) or a matrix."""
    from scipy.spatial.transform import Rotation
    r = np.asarray(rotation, float)
    if r.shape == (3, 3):
        return Rotation.from_matrix(r).as_matrix()
    if r.size == 3:
        return Rotation.from_rotvec(r.reshape(3)).as_matrix()
    raise ValueError("Rotation must be a 3 x 1 rotation vector or a 3 x 3 matrix")


def _cartesian_fields(pd) -> np.ndarray:
    return np.stack([np.asarray(pd[f"E{c}-Real"]).ravel() + 1j * np.asarray(pd[f"E{c}-Imag"]).ravel()
                     for c in "xyz"], axis=1)


def _store_cartesian(pd, E: np.ndarray) -> None:
    for k, c in enumerate("xyz"):
        shape = np.shape(pd.get(f"E{c}-Real", E[:, k]))
        pd[f"E{c}-Real"] = np.real(E[:, k]).reshape(shape)
        pd[f"E{c}-Imag"] = np.imag(E[:, k]).reshape(shape)


def _spherical_to_cartesian(pd, theta, phi) -> np.ndarray:
    """Ex, Ey, Ez from E(theta), E(phi): E = E_theta theta_hat + E_phi phi_hat [AEE §6.7]."""
    et = np.asarray(pd["E(theta)-Real"]).ravel() + 1j * np.asarray(pd["E(theta)-Imag"]).ravel()
    ep = np.asarray(pd["E(phi)-Real"]).ravel() + 1j * np.asarray(pd["E(phi)-Imag"]).ravel()
    return np.stack([et * np.cos(theta) * np.cos(phi) - ep * np.sin(phi),
                     et * np.cos(theta) * np.sin(phi) + ep * np.cos(phi),
                     -et * np.sin(theta)], axis=1)


def _store_spherical(pd, E: np.ndarray, theta, phi) -> None:
    et = E[:, 0] * np.cos(phi) * np.cos(theta) + E[:, 1] * np.sin(phi) * np.cos(theta) \
        - E[:, 2] * np.sin(theta)
    ep = -E[:, 0] * np.sin(phi) + E[:, 1] * np.cos(phi)
    pd["E(theta)-Real"], pd["E(theta)-Imag"] = np.real(et), np.imag(et)
    pd["E(phi)-Real"], pd["E(phi)-Imag"] = np.real(ep), np.imag(ep)


def _moved(mesh, points: np.ndarray, rot: np.ndarray | None):
    """A copy of ``mesh`` at new points, with vectors turned by ``rot`` and angles refreshed."""
    old = np.asarray(mesh.points, float)
    out = L.copy_mesh(mesh, points)
    pd, cd = out.point_data, out.cell_data
    has_xyz = all(k in pd for k in _E_KEYS)
    has_sph = all(k in pd for k in _SPH_KEYS)
    if rot is not None:
        if "Normals" in pd:
            pd["Normals"] = np.asarray(pd["Normals"], float).reshape(-1, 3) @ rot.T
        if isinstance(cd.get("Normals"), list):
            cd["Normals"] = [np.asarray(n, float) @ rot.T if np.ndim(n) == 2 and np.shape(n)[1] == 3
                             else n for n in cd["Normals"]]
        if has_xyz:
            _store_cartesian(pd, _cartesian_fields(pd) @ rot.T)
        elif has_sph:
            _, th, ph = L.spherical_coordinates(old)
            _store_cartesian(pd, _spherical_to_cartesian(pd, th, ph) @ rot.T)
            has_xyz = True
    if "theta_(Radians)" in pd or has_sph:
        r, th, ph = L.spherical_coordinates(points)
        if "theta_(Radians)" in pd:
            pd["Radial_Distance_(m)"], pd["theta_(Radians)"], pd["phi_(Radians)"] = r, th, ph
        if has_sph:
            E = _cartesian_fields(pd) if has_xyz else \
                _spherical_to_cartesian(pd, *L.spherical_coordinates(old)[1:])
            _store_spherical(pd, E, th, ph)
    return out


@L.deprecated("lyceanem.Pose with TriangleMesh.transformed() or PointSet.transformed()")
def mesh_rotate(mesh, rotation, rotation_centre=None):
    """Rotate a meshio mesh about a centre; normals and Cartesian fields turn with it.

    Parameters
    ----------
    mesh : meshio.Mesh
    rotation : (3,) rotation vector in radians (axis times angle), or a 3 x 3
        rotation matrix
    rotation_centre : (3,) point, default the origin

    Returns
    -------
    meshio.Mesh
        A new mesh. Fields held only as E(theta)/E(phi) are converted to
        Ex, Ey, Ez and turned, and the spherical components and angles are
        recomputed for the new positions.
    """
    R = _rotation_matrix(rotation)
    c = np.zeros(3) if rotation_centre is None else np.asarray(rotation_centre, float).reshape(3)
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = R, c - R @ c
    pose = Pose(m)
    return _moved(mesh, pose.apply(np.asarray(mesh.points, float)), R)


@L.deprecated("lyceanem.Pose.from_translation() with TriangleMesh.transformed() or "
              "PointSet.transformed()")
def mesh_translate(mesh, translation_vector):
    """Translate a meshio mesh by a vector (metres). Returns a new mesh."""
    t = np.asarray(translation_vector, float).reshape(3)
    return _moved(mesh, Pose.from_translation(t).apply(np.asarray(mesh.points, float)), None)


@L.deprecated("lyceanem.Pose with TriangleMesh.transformed() or PointSet.transformed()")
def mesh_transform(mesh, transform_matrix, rotate_only):
    """Apply a 4 x 4 transform to a meshio mesh (rotation part only if ``rotate_only``).

    Returns a new mesh; 0.1 edited the mesh it was given. As in 0.1 any
    matrix is accepted and field vectors are turned by its 3 x 3 part.
    """
    M = np.asarray(transform_matrix, float)
    if M.shape != (4, 4):
        raise InputError(f"transform_matrix must be 4 x 4; got {M.shape}")
    pts = np.asarray(mesh.points, float) @ M[:3, :3].T
    if not rotate_only:
        pts = pts + M[:3, 3]
    return _moved(mesh, pts, M[:3, :3])


def _cell_areas_normals(points: np.ndarray, kind: str, data: np.ndarray):
    if kind == "triangle":
        return L.face_normals_areas(points, data.reshape(-1, 3))[::-1]
    if kind == "quad":
        q = data.reshape(-1, 4)
        n1, a1 = L.face_normals_areas(points, q[:, [0, 1, 2]])
        n2, a2 = L.face_normals_areas(points, q[:, [0, 2, 3]])
        n = n1 * a1[:, None] + n2 * a2[:, None]
        length = np.linalg.norm(n, axis=1, keepdims=True)
        return a1 + a2, np.where(length > 0, n / np.maximum(length, 1e-300), 0.0)
    return np.zeros(len(data)), np.zeros((len(data), 3))


@L.deprecated("TriangleMesh.areas, or TriangleMesh.samples() for points with areas")
def compute_areas(field_data):
    """Add ``Area`` cell data and point data to a meshio mesh.

    Cell areas are exact for triangles and for planar quads. Each point gets
    an equal share of every cell it belongs to (a third of a triangle, a
    quarter of a quad): the vertex quadrature rule, whose weights sum to the
    surface area [Dunavant 1985]. Points on no surface cell get zero.

    Returns a new mesh; the argument is not edited.
    """
    out = L.copy_mesh(field_data)
    pts = np.asarray(out.points, float)
    cell_area, point_area = [], np.zeros(len(pts))
    for kind, data in L._blocks(out):
        a, _ = _cell_areas_normals(pts, kind, data)
        cell_area.append(a)
        if kind in ("triangle", "quad"):
            np.add.at(point_area, data.ravel(), np.repeat(a / data.shape[1], data.shape[1]))
    out.cell_data["Area"] = cell_area
    out.point_data["Area"] = point_area
    return out


@L.deprecated("TriangleMesh.normals, or TriangleMesh.samples() for points with normals")
def compute_normals(mesh):
    """Add ``Normals`` cell data and point data to a meshio mesh.

    Cell normals follow the winding (right-hand rule). A point's normal is
    the normalised sum of the unit normals of its cells, the rule of VTK's
    ``vtkPolyDataNormals`` that 0.1 applied through PyVista; unlike 0.1 the
    winding is not reordered for consistency. Points on no surface cell get
    NaN, unless the mesh has no surface cells at all: then, as 0.1 documented,
    each normal points from the origin to the point.

    Returns a new mesh; the argument is not edited.
    """
    out = L.copy_mesh(mesh)
    pts = np.asarray(out.points, float)
    cell_normals, total, surface = [], np.zeros((len(pts), 3)), False
    for kind, data in L._blocks(out):
        _, n = _cell_areas_normals(pts, kind, data)
        cell_normals.append(n)
        if kind in ("triangle", "quad"):
            surface = True
            for k in range(data.shape[1]):
                np.add.at(total, data[:, k], n)
    if not surface:
        total = pts.copy()
    length = np.linalg.norm(total, axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        out.point_data["Normals"] = np.where(length > 0, total / length, np.nan)
    out.cell_data["Normals"] = cell_normals
    return out


@L.deprecated("TriangleMesh.centroids, or TriangleMesh.samples()")
def cell_centroids(field_data):
    """A meshio point cloud of triangle centroids, with the triangles' cell data as point data."""
    pts = np.asarray(field_data.points, float)
    index, tri = None, None
    for i, (kind, data) in enumerate(L._blocks(field_data)):
        if kind == "triangle":
            index, tri = i, data.reshape(-1, 3)
    if tri is None:
        raise InputError("cell_centroids needs a mesh with triangle cells")
    out = L.point_cloud(pts[tri].mean(axis=1))
    for key, blocks in getattr(field_data, "cell_data", {}).items():
        out.point_data[key] = np.asarray(blocks[index])
    return out


@L.deprecated("TriangleMesh.from_meshio(), which reads every triangle block")
def locate_cell_index(field_data, cell_type="triangle"):
    """Index of the last cell block of a type in a meshio mesh."""
    found = None
    for i, (kind, _) in enumerate(L._blocks(field_data)):
        if kind == cell_type:
            found = i
    if found is None:
        raise InputError(f"the mesh has no {cell_type!r} cells")
    return found


@L.deprecated("SphericalGrid for directions, or numpy on PointSet.positions")
def theta_phi_r(field_data):
    """Add ``Radial_Distance_(m)``, ``theta_(Radians)`` (from +z) and ``phi_(Radians)`` point data.

    Spherical coordinates of the points about the origin. Edits and returns
    the mesh, as in 0.1.
    """
    r, th, ph = L.spherical_coordinates(np.asarray(field_data.points, float))
    pd = field_data.point_data
    pd["Radial_Distance_(m)"], pd["theta_(Radians)"], pd["phi_(Radians)"] = r, th, ph
    return field_data


@L.deprecated("TriangleMesh.merge() and TriangleMesh.to_meshio()")
def mesh_conversion_to_meshio(conversion_object):
    """One meshio triangle mesh from a ``structures`` or ``antenna_structures`` object.

    A meshio mesh is returned as it is.
    """
    if hasattr(conversion_object, "export_combined_meshio"):
        return conversion_object.export_combined_meshio()
    if hasattr(conversion_object, "_world_solids"):
        from ..base_classes import structures
        return structures(conversion_object._world_solids()).export_combined_meshio()
    if L.is_mesh(conversion_object):
        return conversion_object
    raise InputError(f"cannot convert {type(conversion_object).__name__} to a meshio mesh")


@L.deprecated("lyceanem.Pose")
def axes_from_normal(boresight_vector, boresight_along="x"):
    """Rotation matrix taking the x, y or z axis onto a boresight vector (minimal rotation)."""
    from scipy.spatial.transform import Rotation
    axes = {"x": [1.0, 0.0, 0.0], "y": [0.0, 1.0, 0.0], "z": [0.0, 0.0, 1.0]}
    if boresight_along not in axes:
        raise InputError("boresight_along must be 'x', 'y' or 'z'")
    b = np.asarray(boresight_vector, float).reshape(1, 3)
    rot, _ = Rotation.align_vectors(b / np.linalg.norm(b), np.array([axes[boresight_along]]))
    return rot.as_matrix()


@L.deprecated("90 - elevation; SphericalGrid.theta_phi_vectors() for the unit vectors")
def elevationtotheta(el):
    """Polar angle from +z in degrees for an elevation in degrees: theta = 90 - el."""
    return 90.0 - np.asarray(el, float)


@L.deprecated("90 - theta")
def thetatoelevation(theta):
    """Elevation in degrees for a polar angle from +z in degrees: el = 90 - theta."""
    return 90.0 - np.asarray(theta, float)


__getattr__ = L.not_carried(__name__, {
    "mesh_conversion": "0.2 engines take meshes directly; pass meshio meshes or structures to the "
                       "models, or use lyceanem.legacy.to_triangle_meshes()",
    "get_cross_prod_mat": "use numpy.cross",
    "calculate_align_mat": "use scipy.spatial.transform.Rotation.align_vectors",
})

__all__ = ["mesh_rotate", "mesh_translate", "mesh_transform", "compute_areas", "compute_normals",
           "cell_centroids", "locate_cell_index", "theta_phi_r", "mesh_conversion_to_meshio",
           "axes_from_normal", "elevationtotheta", "thetatoelevation"]
