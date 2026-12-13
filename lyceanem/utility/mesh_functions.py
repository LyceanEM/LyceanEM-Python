"""
LyceanEM 0.1 conversions between meshio and PyVista (temporary: removed in 0.3).

Kept so 0.1 scripts run; see :mod:`lyceanem.legacy`. In 0.2 geometry and
results have ``to_pyvista()`` and ``to_meshio()`` methods, and
:func:`lyceanem.plotting.to_pyvista` converts anything.
"""
from __future__ import annotations

import numpy as np

from .. import legacy as L
from ..errors import InputError

_CELL_TYPES = {1: "vertex", 2: "line", 3: "triangle", 4: "quad"}


@L.deprecated("meshio and numpy directly; 0.2 does not pass VTK face arrays around")
def id_cells(faces):
    """meshio cell blocks from a VTK face array ``[n, i0, ..., n, j0, ...]``."""
    f = np.asarray(faces, np.int64).ravel()
    cells = {name: [] for name in _CELL_TYPES.values()}
    k = 0
    while k < len(f):
        n = int(f[k])
        if n not in _CELL_TYPES:
            raise InputError(f"cells of {n} points are not supported")
        cells[_CELL_TYPES[n]].append(f[k + 1:k + 1 + n])
        k += n + 1
    return [(name, np.array(c)) for name, c in cells.items() if c]


@L.deprecated("pyvista.to_meshio(), or the to_meshio() methods of the 0.2 types")
def pyvista_to_meshio(polydata_object):
    """A meshio mesh with the points, faces and point data of a PyVista dataset."""
    m = L.meshio()
    faces = getattr(polydata_object, "faces", None)
    if faces is None or not len(faces):
        faces = getattr(polydata_object, "cells", np.zeros(0, np.int64))
    pts = np.asarray(polydata_object.points, float)
    cells = id_cells(faces) or L.vertex_cells(len(pts))
    pd = polydata_object.point_data
    return m.Mesh(pts, cells, point_data={k: np.asarray(pd[k]) for k in pd.keys()})


@L.deprecated("lyceanem.plotting.to_pyvista(), or the to_pyvista() methods of the 0.2 types")
def meshio_to_pyvista(meshio_object):
    """A PyVista PolyData with the triangles, point data and cell data of a meshio mesh."""
    pv = L.pyvista()
    tri = L.triangles_of(meshio_object)
    pts = np.asarray(meshio_object.points, float)
    if len(tri):
        poly = pv.PolyData(pts, faces=np.column_stack([np.full(len(tri), 3, np.int64), tri]).ravel())
    else:
        poly = pv.PolyData(pts)
    for key, value in meshio_object.point_data.items():
        poly.point_data[key] = np.asarray(value)
    for key, blocks in getattr(meshio_object, "cell_data", {}).items():
        for (kind, _), data in zip(L._blocks(meshio_object), blocks):
            if kind == "triangle" and len(data) == poly.n_cells:
                poly.cell_data[key] = np.asarray(data)
    return poly


@L.deprecated("lyceanem.PointSet(positions, normals)")
def points2pointcloud(xyz):
    """A meshio point cloud from (n, 3) points, with normals pointing away from their centroid."""
    p = np.asarray(xyz, float).reshape(-1, 3)
    d = p - p.mean(axis=0)
    length = np.linalg.norm(d, axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return L.point_cloud(p, np.where(length > 0, d / length, np.nan))


__all__ = ["pyvista_to_meshio", "meshio_to_pyvista", "id_cells", "points2pointcloud"]
