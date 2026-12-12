"""
LyceanEM 0.1 field functions on meshio meshes (temporary: removed in 0.3).

Wrappers that keep 0.1 scripts running; see :mod:`lyceanem.legacy`. In 0.2
excitations are :class:`lyceanem.Uniform`, :class:`lyceanem.Steered` and
:class:`lyceanem.PerPoint`, and fields come back as result objects with
their own analysis methods (:class:`lyceanem.FieldAtPoints`,
:class:`lyceanem.FarfieldPattern`).

Amplitudes here are RMS, as in 0.1: power density is ``|E|^2 / eta``
[AT ch. 2]. The 0.2 API uses peak amplitudes, ``|E|^2 / (2 eta)``.

The functions that add point data edit the mesh they are given and return
it, as in 0.1.
"""
from __future__ import annotations

import numpy as np

from .. import legacy as L
from ..errors import InputError
from ..geometry import geometryfunctions as GF
from ..utility import math_functions as MF

_E_KEYS = ("Ex-Real", "Ex-Imag", "Ey-Real", "Ey-Imag", "Ez-Real", "Ez-Imag")
_SPH_KEYS = ("E(theta)-Real", "E(theta)-Imag", "E(phi)-Real", "E(phi)-Imag")
ETA0 = 376.730313412          # ohms, as lyceanem.results


def _has(mesh, keys) -> bool:
    return all(k in mesh.point_data for k in keys)


def _complex(mesh, name: str) -> np.ndarray:
    pd = mesh.point_data
    return np.asarray(pd[f"{name}-Real"]).ravel() + 1j * np.asarray(pd[f"{name}-Imag"]).ravel()


def _angles(mesh):
    if not _has(mesh, ("theta_(Radians)", "phi_(Radians)")):
        GF.theta_phi_r(mesh)
    pd = mesh.point_data
    return np.asarray(pd["theta_(Radians)"]).ravel(), np.asarray(pd["phi_(Radians)"]).ravel()


@L.deprecated("lyceanem.Uniform(polarisation, power=..., frame='local') or lyceanem.Steered(...)")
def excitation_function(aperture_points, desired_e_vector, phase_shift="none", wavelength=1.0,
                        steering_vector=None, transmit_power=1.0, local_projection=True):
    """Aperture field for a polarisation, a beam and a transmit power: 0.1's excitation weights.

    Parameters
    ----------
    aperture_points : meshio.Mesh with ``Normals`` and, ideally, ``Area``
        point data. Without areas every point gets (wavelength / 2)^2, as in 0.1.
    desired_e_vector : one vector, or one per point. With ``local_projection``
        the components are (u, v, n) in each point's local frame
        (:meth:`lyceanem.PointSet.local_frames`); otherwise x, y, z.
    phase_shift : ``"none"``, ``"wavefront"`` (a plane wave towards
        ``steering_vector``) or ``"coherence"`` (focused on the point
        ``steering_vector``)
    wavelength : metres
    steering_vector : direction, or focal point for ``"coherence"``
    transmit_power : watts
    local_projection : bool

    Returns
    -------
    (N, 3) complex array
        RMS field amplitudes in V/m, the values 0.1 returned: every point
        radiates power density ``|w| P / sum(|w| A)`` and has amplitude
        ``sqrt(density * 120 pi)``. For equal amplitudes this is the field
        of :class:`lyceanem.Uniform` or :class:`lyceanem.Steered` with the
        same power on an ``"electric"`` radiator, divided by sqrt(2) (peak
        to RMS).
    """
    pos = np.asarray(aperture_points.points, float).reshape(-1, 3)
    n = len(pos)
    pd = aperture_points.point_data
    if "Area" in pd:
        areas = np.asarray(pd["Area"], float).reshape(-1)
    else:
        areas = np.full(n, (float(wavelength) * 0.5) ** 2)
    if local_projection:
        if "Normals" not in pd:
            raise InputError("local_projection needs point_data['Normals'] on the aperture")
        frame = L.PointSet(pos, np.asarray(pd["Normals"], float).reshape(-1, 3))
        weights = L.excitation_fields(desired_e_vector, frame, True)
    else:
        weights = L.excitation_fields(desired_e_vector, L.PointSet(pos, np.tile([0, 0, 1.0], (n, 1))),
                                      False)
    if phase_shift == "wavefront":
        from .beamforming import WavefrontWeights
        if steering_vector is None:
            raise InputError("phase_shift='wavefront' needs a steering_vector")
        weights = weights * WavefrontWeights(pos, steering_vector, wavelength).reshape(-1, 1)
    elif phase_shift == "coherence":
        from .beamforming import ArbitaryCoherenceWeights
        if steering_vector is None:
            raise InputError("phase_shift='coherence' needs a steering_vector (the focal point)")
        weights = weights * ArbitaryCoherenceWeights(pos, steering_vector, wavelength).reshape(-1, 1)
    elif phase_shift != "none":
        raise InputError("phase_shift must be 'none', 'wavefront' or 'coherence'")
    return MF.discrete_transmit_power(weights, areas, transmit_power)


@L.deprecated("the e array of lyceanem.FieldAtPoints (lyceanem.scattering())")
def update_electric_fields(field_data, ex, ey, ez):
    """Store complex Ex, Ey, Ez as ``Ex-Real`` ... ``Ez-Imag`` point data (N, 1), as 0.1 did."""
    pd = field_data.point_data
    n = len(np.asarray(field_data.points))
    for name, values in (("Ex", ex), ("Ey", ey), ("Ez", ez)):
        v = np.asarray(values).reshape(-1)
        if v.size != n:
            raise InputError(f"{name} has {v.size} values for {n} points")
        pd[f"{name}-Real"] = np.real(v).reshape(-1, 1).astype(float)
        pd[f"{name}-Imag"] = np.imag(v).reshape(-1, 1).astype(float)
    return field_data


@L.deprecated("the e array of lyceanem.FieldAtPoints")
def extract_electric_fields(field_data):
    """Complex (N, 3) electric field from the ``Ex-Real`` ... ``Ez-Imag`` point data."""
    return np.stack([_complex(field_data, c) for c in ("Ex", "Ey", "Ez")], axis=1)


@L.deprecated("numpy.abs(fields.e) on a lyceanem.FieldAtPoints")
def field_vectors(field_data):
    """Magnitudes (N, 3) of the Cartesian field components."""
    return np.abs(np.stack([_complex(field_data, c) for c in ("Ex", "Ey", "Ez")], axis=1))


@L.deprecated("numpy.abs() and numpy.angle() on the complex arrays of the 0.2 results")
def field_magnitude_phase(field_data):
    """Add ``-Magnitude`` and ``-Phase`` (radians) point data for every field component present."""
    pd = field_data.point_data
    names = (("Ex", "Ey", "Ez") if _has(field_data, _E_KEYS) else ()) + \
            (("E(theta)", "E(phi)") if _has(field_data, _SPH_KEYS) else ())
    for name in names:
        e = _complex(field_data, name)
        pd[f"{name}-Magnitude"], pd[f"{name}-Phase"] = np.abs(e), np.angle(e)
    return field_data


@L.deprecated("lyceanem.SphericalGrid.theta_phi_vectors()")
def Exyz_to_EthetaEphi(field_data):
    """Add E(theta), E(phi) point data from Ex, Ey, Ez, for points seen from the origin.

    E_theta = E . theta_hat and E_phi = E . phi_hat with theta from +z and
    phi from +x [AEE §6.7]; the angles are added if the mesh lacks them.
    """
    theta, phi = _angles(field_data)
    E = np.stack([_complex(field_data, c) for c in ("Ex", "Ey", "Ez")], axis=1)
    GF._store_spherical(field_data.point_data, E, theta, phi)
    return field_data


@L.deprecated("lyceanem.SphericalGrid.theta_phi_vectors()")
def EthetaEphi_to_Exyz(field_data):
    """Add Ex, Ey, Ez point data (N, 1) from E(theta), E(phi), for points seen from the origin."""
    theta, phi = _angles(field_data)
    E = GF._spherical_to_cartesian(field_data.point_data, theta, phi)
    return update_electric_fields(field_data, E[:, 0], E[:, 1], E[:, 2])


@L.deprecated("FieldAtPoints.poynting() and FieldAtPoints.power_density()")
def PoyntingVector(field_data):
    """Add the power density at every point, in W/m^2 and dBW/m^2.

    With ``Hx-Real`` ... ``Hz-Imag`` point data: ``|Re(E x H*)|``, the
    time-averaged Poynting vector for RMS amplitudes [AEE ch. 1] (0.1 took
    ``|E x H|``, which equals it for a travelling wave). Without H:
    ``|E|^2 / eta0``, the far-field value [AT ch. 2].

    Adds ``Poynting_Vector_(Magnitude_(W/m2))`` (N, 1) and
    ``Poynting_Vector_(Magnitude_(dBW/m2))`` (N,).
    """
    pd = field_data.point_data
    E = np.stack([_complex(field_data, c) for c in ("Ex", "Ey", "Ez")], axis=1)
    if _has(field_data, ("Hx-Real", "Hx-Imag", "Hy-Real", "Hy-Imag", "Hz-Real", "Hz-Imag")):
        H = np.stack([_complex(field_data, c) for c in ("Hx", "Hy", "Hz")], axis=1)
        s = np.linalg.norm(np.real(np.cross(E, np.conj(H))), axis=1)
    else:
        s = np.sum(np.abs(E) ** 2, axis=1) / ETA0
    pd["Poynting_Vector_(Magnitude_(W/m2))"] = s.reshape(-1, 1)
    with np.errstate(divide="ignore"):
        pd["Poynting_Vector_(Magnitude_(dBW/m2))"] = 10 * np.log10(s)
    return field_data


@L.deprecated("FarfieldPattern.directivity() or FieldAtPoints.directivity(center=...)")
def Directivity(field_data):
    """Add directivity point data ``D(theta)``, ``D(phi)`` and ``D(Total)`` for fields on a surface.

    D = U / U_av with U = |E|^2 per component and
    U_av = sum(U_total * dOmega) / (4 pi), dOmega = Area / r^2 [AT ch. 2]:
    the far-field directivity when the points surround the source well
    beyond 2 D^2 / lambda. Missing angles, E(theta)/E(phi) and areas are
    added first. Areas already on the mesh are kept; 0.1 recomputed them.
    """
    pd = field_data.point_data
    _angles(field_data)
    if not _has(field_data, _SPH_KEYS):
        Exyz_to_EthetaEphi(field_data)
    if "Area" not in pd:
        tri = L.triangles_of(field_data)
        if not len(tri):
            raise InputError("Directivity needs point_data['Area'] or a triangle mesh to take "
                             "areas from")
        pts = np.asarray(field_data.points, float)
        pd["Area"] = L.point_areas(len(pts), tri, L.face_normals_areas(pts, tri)[1])
    u_theta = np.abs(_complex(field_data, "E(theta)")) ** 2
    u_phi = np.abs(_complex(field_data, "E(phi)")) ** 2
    solid_angle = np.asarray(pd["Area"], float).ravel() / \
        np.asarray(pd["Radial_Distance_(m)"], float).ravel() ** 2
    u_av = np.nansum((u_theta + u_phi) * solid_angle) / (4 * np.pi)
    if not u_av > 0:
        raise InputError("Directivity needs a non-zero field")
    pd["D(theta)"], pd["D(phi)"], pd["D(Total)"] = u_theta / u_av, u_phi / u_av, \
        (u_theta + u_phi) / u_av
    return field_data


_ATMOSPHERE = ("0.2 has no atmospheric model yet; pass the attenuation and phase constants "
               "through lyceanem.Medium, or alpha= and beta= on the model wrappers")
__getattr__ = L.not_carried(__name__, {
    "fresnel_zone": "it built a PyVista ellipsoid for plots and has no 0.2 equivalent",
    "transform_em": "geometryfunctions.mesh_rotate turns the field data of a mesh",
    "Meshio_Pattern": "use antenna_pattern.pattern_mesh(), or FarfieldPattern.to_meshio() in 0.2",
    "oxygen_lines": _ATMOSPHERE, "water_vapour_lines": _ATMOSPHERE,
    "calculate_oxygen_attenuation": _ATMOSPHERE,
    "calculate_water_vapor_attenuation": _ATMOSPHERE,
    "calculate_total_gaseous_attenuation": _ATMOSPHERE,
    "calculate_phase_constant": _ATMOSPHERE,
    "calculate_atmospheric_propagation_constant": _ATMOSPHERE,
})

__all__ = ["excitation_function", "update_electric_fields", "extract_electric_fields",
           "field_vectors", "field_magnitude_phase", "Exyz_to_EthetaEphi", "EthetaEphi_to_Exyz",
           "PoyntingVector", "Directivity"]
