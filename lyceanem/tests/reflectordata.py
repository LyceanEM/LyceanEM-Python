"""
LyceanEM 0.1 demonstration data as meshio meshes (temporary: removed in 0.3).

Wrappers over :func:`lyceanem.data.uav_demo`; see :mod:`lyceanem.legacy`.
0.1 meshed the UAV's CAD model with gmsh on every call. 0.2 ships the meshes,
so these need no gmsh and write no files.
"""
from __future__ import annotations

from .. import data
from .. import legacy as L


@L.deprecated("lyceanem.data.uav_demo(), whose first value is the body")
def UAV_Demo(mesh_resolution=None, file_name=None):
    """The demonstration UAV body as a meshio triangle mesh with normals and areas.

    ``mesh_resolution`` and ``file_name`` are accepted for compatibility: the
    bundled mesh (11,886 triangles) is returned whatever the resolution, and
    no file is written. The body only blocks rays in the examples, where its
    resolution does not matter.
    """
    body, _ = data.uav_demo()
    return L.from_triangle_mesh(body)


@L.deprecated("lyceanem.data.uav_demo(aperture_spacing=...), whose second value is the aperture")
def UAV_Demo_Aperture(mesh_resolution=None, file_name=None):
    """The UAV's conformal aperture as a meshio point cloud with ``Normals`` and ``Area``.

    Parameters
    ----------
    mesh_resolution : largest spacing of the aperture points in metres (half
        a wavelength in the examples); None keeps one point per triangle of
        the bundled mesh.
    file_name : accepted for compatibility; no file is written.

    Returns
    -------
    meshio.Mesh
        A point cloud. 0.1 returned a triangle mesh with the same point data.
    """
    _, aperture = data.uav_demo(aperture_spacing=mesh_resolution)
    return L.from_point_set(aperture)


__all__ = ["UAV_Demo", "UAV_Demo_Aperture"]
