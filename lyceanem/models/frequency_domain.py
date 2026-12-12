"""
LyceanEM 0.1 frequency-domain models (temporary: removed in 0.3).

Wrappers over :func:`lyceanem.aperture_projection`, :func:`lyceanem.farfield`,
:func:`lyceanem.element_farfields`, :func:`lyceanem.scattering` and
:func:`lyceanem.coupling` that keep 0.1 scripts running. Arguments and return
shapes are 0.1's; the physics is 0.2's (see :mod:`lyceanem.legacy` and
:doc:`/migration` for what that changes).

Arguments 0.1 used to steer its engines are accepted and ignored: ``cuda``
(the engine comes from ``lyceanem.legacy.settings``), ``chunks`` and
``acceleration_structure`` (0.2 sizes its launches from the memory available
and caches its ray-tracing structures), ``farfield_distance`` (patterns are
true far fields) and the source ``permittivity`` and ``permeability``.
"""
from __future__ import annotations

import numpy as np

from .. import legacy as L
from ..errors import InputError, NotSupportedError
from ..excitation import PerPoint
from ..geometry.targets import spherical_field

EPSILON = 1e-7
_EPS0, _MU0 = 8.8541878176e-12, 1.25663706212e-6        # 0.1's defaults for the sources


def _check_sources(permittivity, permeability) -> None:
    if abs(permittivity / _EPS0 - 1) > 1e-6 or abs(permeability / _MU0 - 1) > 1e-6:
        L.warn("permittivity and permeability of the sources are ignored in LyceanEM 0.2; "
               "describe the background with alpha and beta, or lyceanem.Medium")


@L.deprecated("lyceanem.aperture_projection(antenna, grid=..., wavelength=...)")
def aperture_projection(aperture, environment=None, wavelength=1.0, az_range=None,
                        elev_range=None, farfield_distance=2.0):
    """The maximum directivity an aperture allows in every direction, with shadowing.

    D_max = 4 pi A_proj / lambda^2 with A_proj the visible projected area of
    the aperture [Hannan 1964; AT ch. 12]; see :func:`lyceanem.aperture_projection`.

    Parameters
    ----------
    aperture : meshio.Mesh
        A triangle mesh (every triangle is a sample: centroid, normal and
        area) or a point cloud with ``Normals`` and ``Area`` point data.
    environment : structures, meshio.Mesh or a list, optional
        The blockers. Without one the aperture's own triangles block, as in 0.1.
    wavelength : metres
    az_range, elev_range : degrees; default 19 points over the full sphere
    farfield_distance : radius of the returned point cloud (m)

    Returns
    -------
    directivity_envelope : (elevations, azimuths) float array
    pcd : meshio.Mesh
        The directions as points on a sphere (:func:`spherical_field` order),
        with ``Projected_Area`` (N, 1), ``Directivity_Envelope`` and
        ``Directivity_Envelope_(dBi)`` point data.
    """
    if len(L.triangles_of(aperture)):
        own = L.scatter_surface(aperture)
        if own is None:
            raise InputError("the aperture mesh has no triangles with non-zero area")
        points = own.samples()
    else:
        own, points = None, L.to_point_set(aperture)
    blockers = L.to_triangle_meshes(environment) if environment is not None else \
        ([own] if own is not None else [])
    grid, i_el, i_az, az, el = L.grid(az_range, elev_range)
    result = L.solver().aperture_projection(
        L.source(points), grid=grid, wavelength=float(wavelength),
        environment=L.Environment(blockers=blockers) if blockers else None)
    area = result.projected_area[np.ix_(i_el, i_az)]
    envelope = 4 * np.pi * area / float(wavelength) ** 2
    pcd = spherical_field(az, el, outward_normals=True, field_radius=farfield_distance)
    pcd.point_data["Projected_Area"] = area.reshape(-1, 1)
    pcd.point_data["Directivity_Envelope"] = envelope.reshape(-1, 1)
    with np.errstate(divide="ignore"):
        pcd.point_data["Directivity_Envelope_(dBi)"] = 10 * np.log10(envelope.reshape(-1, 1))
    return envelope, pcd


def _setup(aperture_coords, antenna_solid, desired_E_axis, scatter_points, wavelength, scattering,
           los, project_vectors, antenna_axes, alpha, beta):
    """What every model wrapper needs: source antenna, aperture field and model keywords."""
    if isinstance(scattering, bool) or int(scattering) != scattering or scattering < 0:
        raise InputError(f"scattering must be a non-negative integer; got {scattering!r}")
    aperture = L.to_point_set(aperture_coords)
    medium, wave = L.medium(alpha, beta, wavelength)
    keywords = dict(environment=L.environment(antenna_solid, scatter_points, int(scattering)),
                    scattering=int(scattering), line_of_sight=bool(los), medium=medium, **wave)
    fields = None if desired_E_axis is None else \
        L.excitation_fields(desired_E_axis, aperture, project_vectors, antenna_axes)
    return L.source(aperture), aperture, fields, keywords


@L.deprecated("lyceanem.farfield(), or lyceanem.element_farfields() for elements=True")
def calculate_farfield(aperture_coords, antenna_solid, desired_E_axis, az_range=None,
                       el_range=None, scatter_points=None, wavelength=1.0, farfield_distance=2.0,
                       scattering=0, elements=False, los=True, project_vectors=False, cuda=False,
                       antenna_axes=None, alpha=0.0, beta=None):
    """Far-field pattern of an aperture on its structure.

    Parameters
    ----------
    aperture_coords : meshio.Mesh
        Source points with ``Normals`` and ``Area`` point data.
    antenna_solid : structures, antenna_structures, meshio.Mesh or a list
        Everything that blocks rays (and scatters, with ``scattering >= 1``
        and no ``scatter_points``).
    desired_E_axis : (3,) or (N, 3) complex
        The aperture field: one vector for every point, or the weights
        ``excitation_function`` returns.
    az_range, el_range : degrees; default 19 points over the full sphere
    scatter_points : meshio.Mesh, optional
        A triangulated surface to carry the scattered currents.
    wavelength : metres
    scattering : scattering orders, 0 to 3
    elements : one pattern per source point instead of their sum
    los : include the direct path
    project_vectors : read ``desired_E_axis`` in each point's local (u, v, n)
        frame, turned by ``antenna_axes``
    alpha, beta : attenuation (Np/m) and phase (rad/m) constants of the
        medium. Default free space at ``wavelength``; 0.1's default ``beta``
        was 2 pi rad/m at every wavelength.

    Returns
    -------
    etheta, ephi : complex arrays
        Far-field vector components in volts (E = F exp(-jkr) / r), flattened
        with azimuth running fastest: ``etheta.reshape(len(el_range),
        len(az_range))``. With ``elements`` the shape is (N, directions).
        0.1 returned fields at a finite distance instead; directivities
        compare, absolute levels do not.
    """
    antenna, _, fields, kw = _setup(aperture_coords, antenna_solid, desired_E_axis, scatter_points,
                                    wavelength, scattering, los, project_vectors, antenna_axes,
                                    alpha, beta)
    grid, i_el, i_az, _, _ = L.grid(az_range, el_range)
    solver = L.solver()
    if elements:
        p = solver.element_farfields(antenna, excitation=PerPoint(fields), grid=grid, **kw)
        pick = (slice(None),) + np.ix_(i_el, i_az)
        return (p.e_theta[pick].reshape(len(p), -1), p.e_phi[pick].reshape(len(p), -1))
    p = solver.farfield(antenna, excitation=PerPoint(fields), grid=grid, **kw)
    pick = np.ix_(i_el, i_az)
    return p.e_theta[pick].reshape(-1), p.e_phi[pick].reshape(-1)


@L.deprecated("lyceanem.scattering(), or lyceanem.coupling() for elements=True")
def calculate_scattering(aperture_coords, sink_coords, antenna_solid, desired_E_axis,
                         scatter_points=None, wavelength=1.0, scattering=0, elements=False,
                         los=True, project_vectors=False, antenna_axes=None, multiE=False,
                         alpha=0.0, beta=None, cuda=False, acceleration_structure=None, chunks=1,
                         permittivity=_EPS0, permeability=_MU0):
    """Electric field at sink points from an excited aperture, with blockage and scattering.

    Parameters
    ----------
    aperture_coords : meshio.Mesh
        Source points with ``Normals`` and ``Area`` point data.
    sink_coords : meshio.Mesh
        Observer points. They receive from every direction; 0.1 weighted
        each arrival by the cosine to the sink's normal.
    antenna_solid, desired_E_axis, scatter_points, wavelength, scattering :
        as :func:`calculate_farfield`.
    elements, los, project_vectors, antenna_axes, alpha, beta :
        as :func:`calculate_farfield`.
    multiE : every row of ``desired_E_axis`` is a separate excitation vector
        in the points' local frames; one field per row is returned.

    Returns
    -------
    Ex, Ey, Ez : complex arrays
        (sinks,) for the whole aperture, (sources, sinks) with ``elements``,
        (rows, sinks) with ``multiE``. V/m, in the amplitude convention of
        the aperture field given (RMS for ``excitation_function`` weights).
    """
    _check_sources(permittivity, permeability)
    sinks = L.to_point_set(sink_coords, role="sinks")
    antenna, aperture, fields, kw = _setup(
        aperture_coords, antenna_solid, None if multiE else desired_E_axis, scatter_points,
        wavelength, scattering, los, project_vectors, antenna_axes, alpha, beta)
    solver = L.solver()
    if multiE:
        if elements:
            raise NotSupportedError("multiE with elements=True is not available in LyceanEM 0.2; "
                                    "use lyceanem.coupling() once per polarisation")
        rows = np.asarray(desired_E_axis, complex).reshape(-1, 3)
        e = np.stack([solver.scattering(
            antenna, sinks, excitation=PerPoint(L.excitation_fields(row, aperture, True,
                                                                    antenna_axes)), **kw).e
            for row in rows])
    elif elements:
        e = solver.coupling(antenna, sinks, excitation=PerPoint(fields), **kw).e
    else:
        e = solver.scattering(antenna, sinks, excitation=PerPoint(fields), **kw).e
    return e[..., 0], e[..., 1], e[..., 2]


__getattr__ = L.not_carried(__name__, {
    "calculate_scattering_cuda": "the engine is chosen with lyceanem.legacy.settings.engine; "
                                 "call calculate_scattering",
})

__all__ = ["aperture_projection", "calculate_farfield", "calculate_scattering"]
