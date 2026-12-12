"""
LyceanEM 0.1 shapes as meshio meshes (temporary: removed in 0.3).

Wrappers over :mod:`lyceanem.mesh` and :class:`lyceanem.SphericalGrid` that
keep 0.1 scripts running; see :mod:`lyceanem.legacy`. The shapes come from
the 0.2 mesh functions, so they need neither gmsh nor PyVista and their
sample points differ from 0.1's: aperture points are cell centres with equal
areas (the midpoint rule [Dunavant 1985]) where 0.1 placed points on the
aperture's edges.
"""
from __future__ import annotations

import numpy as np

from .. import legacy as L
from .. import mesh as M
from ..errors import InputError, NotSupportedError
from ..grids import SphericalGrid
from ..primitives import Pose

EPSILON = L.EPSILON


def _box(majorsize, minorsize, thickness, spacing):
    """0.1's reflector solid: a closed box whose front face sits EPSILON below z = 0."""
    solid = M.plate(majorsize, minorsize, spacing=spacing, thickness=max(float(thickness), 0.0))
    return solid.transformed(Pose.from_translation((0.0, 0.0, -EPSILON)))


@L.deprecated("lyceanem.mesh.plate(width, height, spacing=..., thickness=...)")
def rectReflector(majorsize, minorsize, thickness):
    """A closed cuboid, front face centred just below the origin and facing +z (meshio mesh)."""
    return L.from_triangle_mesh(_box(majorsize, minorsize, thickness,
                                     max(majorsize, minorsize, thickness)))


@L.deprecated("lyceanem.mesh.plate(), whose triangles are the scattering samples")
def gridedReflectorPoints(majorsize, minorsize, thickness, grid_resolution, sides="all"):
    """Surface points of a cuboid as a triangulated meshio mesh with ``Normals`` and ``Area``.

    ``sides="front"`` gives the face in z = 0 facing +z, ``"all"`` every
    face, ``"centres"`` one point at the origin carrying the front face's
    area. The points are the vertices of a triangle mesh no coarser than
    ``grid_resolution``, each with a third of the area of its triangles.
    """
    if sides == "front":
        return L.from_triangle_mesh(M.plate(majorsize, minorsize, spacing=grid_resolution))
    if sides == "all":
        return L.from_triangle_mesh(M.plate(majorsize, minorsize, spacing=grid_resolution,
                                            thickness=thickness))
    if sides == "centres":
        return L.point_cloud([[0.0, 0.0, 0.0]], [[0.0, 0.0, 1.0]], [majorsize * minorsize])
    raise InputError("sides must be 'all', 'front' or 'centres'")


@L.deprecated("lyceanem.mesh.plate(width, height, spacing=...) in "
              "lyceanem.Environment(scatterers=[...])")
def meshedReflector(majorsize, minorsize, thickness, grid_resolution, sides="all"):
    """A cuboid reflector and its scattering points.

    Parameters
    ----------
    majorsize, minorsize : extent along x and y (m)
    thickness : extent behind the front face (m)
    grid_resolution : largest spacing of the scattering points (m); half a
        wavelength was 0.1's advice, lambda/4 or finer suits 0.2's physical
        optics
    sides : ``"all"``, ``"front"`` or ``"centres"`` (see
        :func:`gridedReflectorPoints`)

    Returns
    -------
    reflector : meshio.Mesh
        The closed cuboid, front face centred on the origin facing +z.
    mesh_points : meshio.Mesh
        The scattering points, as a triangle mesh with ``Normals`` and
        ``Area`` point data. Passed as ``scatter_points`` to the model
        wrappers, its triangles carry the physical-optics currents.
    """
    reflector = L.from_triangle_mesh(_box(majorsize, minorsize, thickness, grid_resolution))
    return reflector, gridedReflectorPoints(majorsize, minorsize, thickness, grid_resolution, sides)


@L.deprecated("lyceanem.mesh.horn(), whose body is the first value returned")
def shapeTrapezoid(x_size, y_size, length, flare_angle):
    """The solid body of a rectangular horn (meshio mesh); ``flare_angle`` in radians."""
    body, _ = M.horn(x_size, y_size, length, wall=0.0, flare_deg=float(np.degrees(flare_angle)),
                     spacing=max(x_size, y_size, length))
    return L.from_triangle_mesh(body)


@L.deprecated("lyceanem.mesh.horn(width, height, length, wall=..., flare_deg=..., spacing=...)")
def meshedHorn(majorsize, minorsize, length, edge_width, flare_angle, grid_resolution,
               sides="front"):
    """A rectangular horn: its solid body and its aperture points.

    The aperture is centred on the origin facing +z, ``majorsize`` along x
    and ``minorsize`` along y; the body extends back to z = -length and is
    ``edge_width`` wider than the aperture on every side.

    Parameters
    ----------
    majorsize, minorsize, length, edge_width : metres
    flare_angle : radians (0.2's :func:`lyceanem.mesh.horn` takes degrees)
    grid_resolution : largest spacing of the aperture points (m)

    Returns
    -------
    structure : meshio.Mesh
        The horn body as a closed triangle mesh.
    mesh_points : meshio.Mesh
        Aperture points with ``Normals`` and ``Area`` point data: cell
        centres with equal areas summing to the aperture area.
    """
    if sides != "front":
        raise NotSupportedError("meshedHorn supports sides='front' only")
    body, aperture = M.horn(majorsize, minorsize, length, wall=edge_width,
                            flare_deg=float(np.degrees(flare_angle)), spacing=grid_resolution)
    return L.from_triangle_mesh(body), L.from_point_set(aperture)


@L.deprecated("lyceanem.SphericalGrid(az_deg, el_deg), with .points(radius) for observers")
def spherical_field(az_range, elev_range, outward_normals=False, field_radius=1.0):
    """Points on a sphere at every (azimuth, elevation), as a triangulated meshio mesh.

    Parameters
    ----------
    az_range, elev_range : degrees
    outward_normals : normals point away from the origin (True) or towards it
        (False, the default, as in 0.1)
    field_radius : metres

    Returns
    -------
    meshio.Mesh
        Points ordered elevation by elevation with azimuth running fastest,
        so point data reshapes to ``(len(elev_range), len(az_range))``: the
        order 0.1's examples and ``antenna_pattern`` assume. Point data:
        ``Normals``, ``Area``, ``Radial_Distance_(m)``, ``theta_(Radians)``
        (from +z) and ``phi_(Radians)``. For a grid of increasing angles the
        areas are r^2 times the grid's solid-angle quadrature weights
        (:meth:`lyceanem.SphericalGrid.solid_angle_weights`), which integrate
        a pattern more accurately than the flat triangles 0.1 measured.
    """
    az = np.asarray(az_range, float).reshape(-1)
    el = np.asarray(elev_range, float).reshape(-1)
    n_el, n_az = len(el), len(az)
    A, E = np.meshgrid(np.radians(az), np.radians(el))
    d = np.stack([np.cos(E) * np.cos(A), np.cos(E) * np.sin(A), np.sin(E)], axis=-1).reshape(-1, 3)
    pts = float(field_radius) * d
    idx = np.arange(n_el * n_az).reshape(n_el, n_az)
    a, b = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel()
    c, e = idx[1:, 1:].ravel(), idx[1:, :-1].ravel()
    tri = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, e], 1)])
    m = L.meshio()
    if len(tri):
        _, cell_area = L.face_normals_areas(pts, tri)
        mesh = m.Mesh(pts, [("triangle", tri)], cell_data={"Area": [cell_area]})
    else:
        cell_area = np.zeros(0)
        mesh = m.Mesh(pts, L.vertex_cells(len(pts)))
    try:
        area = SphericalGrid(az, el).solid_angle_weights().reshape(-1) * float(field_radius) ** 2
    except InputError:                    # angles 0.2's grid does not take: 0.1's flat-triangle rule
        area = L.point_areas(len(pts), tri, cell_area)
    pd = mesh.point_data
    pd["Normals"] = d if outward_normals else -d
    pd["Area"] = area
    pd["Radial_Distance_(m)"] = np.full(len(pts), float(field_radius))
    pd["theta_(Radians)"] = (np.pi / 2 - E).reshape(-1)
    pd["phi_(Radians)"] = A.reshape(-1)
    return mesh


_GMSH = ("0.2 does not generate this shape; mesh it with gmsh and convert with "
         "lyceanem.mesh.from_gmsh(), or read a file with lyceanem.mesh.read()")
__getattr__ = L.not_carried(__name__, {name: _GMSH for name in (
    "parabolic_reflector", "parabolic_surface", "linear_parabolic_surface",
    "linear_parabolic_reflector")})

__all__ = ["meshedReflector", "meshedHorn", "spherical_field", "rectReflector", "shapeTrapezoid",
           "gridedReflectorPoints", "EPSILON"]
