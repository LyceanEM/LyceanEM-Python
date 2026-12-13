"""
LyceanEM 0.1 coordinate and power helpers (temporary: removed in 0.3).

Kept so 0.1 scripts run; see :mod:`lyceanem.legacy`. These are plain NumPy
now (0.1 compiled them with Numba), so they take scalars or arrays.
"""
from __future__ import annotations

import numpy as np

from .. import legacy as L
from ..errors import InputError


@L.deprecated("numpy.hypot and numpy.arctan2")
def cart2pol(x, y):
    """(rho, phi) for Cartesian (x, y); phi in radians."""
    return np.hypot(x, y), np.arctan2(y, x)


@L.deprecated("numpy.cos and numpy.sin")
def pol2cart(rho, phi):
    """(x, y) for polar (rho, phi); phi in radians."""
    return rho * np.cos(phi), rho * np.sin(phi)


@L.deprecated("lyceanem.excitation.direction_vector() or SphericalGrid.directions()")
def polar2cart(theta, phi, r):
    """(x, y, z) for azimuth ``theta`` and polar angle ``phi`` from +z, in radians (0.1's naming)."""
    return r * np.sin(phi) * np.cos(theta), r * np.sin(phi) * np.sin(theta), r * np.cos(phi)


@L.deprecated("numpy.arctan2 and numpy.hypot")
def cart2polar(x, y, z):
    """(theta, phi, r): azimuth, polar angle from +z, radius (0.1's naming; radians)."""
    return np.arctan2(y, x), np.arctan2(np.hypot(x, y), z), np.sqrt(x ** 2 + y ** 2 + z ** 2)


@L.deprecated("numpy.arctan2 and numpy.hypot")
def cart2sph(x, y, z):
    """(azimuth, elevation, r) in radians for Cartesian coordinates."""
    hxy = np.hypot(x, y)
    return np.arctan2(y, x), np.arctan2(z, hxy), np.hypot(hxy, z)


@L.deprecated("lyceanem.excitation.direction_vector() or SphericalGrid.directions()")
def sph2cart(az, el, r):
    """(x, y, z) for azimuth and elevation in radians: r (cos el cos az, cos el sin az, sin el)."""
    return r * np.cos(el) * np.cos(az), r * np.cos(el) * np.sin(az), r * np.sin(el)


@L.deprecated("the power= argument of lyceanem.Uniform and lyceanem.Steered")
def discrete_transmit_power(weights, element_area, transmit_power=100.0, impedance=L.ETA_LEGACY):
    """Scale aperture weights (N, 3) to RMS field amplitudes carrying a transmit power.

    0.1's rule, unchanged: point i radiates power density
    ``S_i = |w_i| P / sum_j(|w_j| A_j)`` and its amplitude is
    ``sqrt(S_i * impedance)`` along ``w_i``, so that
    ``sum(|E_i|^2 A_i) / impedance = P``. The weight magnitudes act as
    relative power densities. Points with zero weight stay zero.
    """
    w = np.asarray(weights, dtype=complex).reshape(-1, 3)
    a = np.asarray(element_area, float).reshape(-1, 1)
    if len(a) != len(w):
        raise InputError(f"{len(a)} areas for {len(w)} weights")
    mag = np.linalg.norm(w, axis=1).reshape(-1, 1)
    total = float(np.sum(mag * a))
    if not total > 0:
        raise InputError("the weights carry no power: every weight or every area is zero")
    amplitude = np.sqrt(mag * float(transmit_power) / total * impedance)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(mag > 0, w / mag, 0.0) * amplitude


__getattr__ = L.not_carried(__name__, {
    name: "it served 0.1's ray tracer, which 0.2 replaces inside its engines"
    for name in ("calc_normals", "fast_calc_dv", "calc_dv", "calc_dv_norm", "FindAlignedVector")})

__all__ = ["cart2pol", "pol2cart", "polar2cart", "cart2polar", "cart2sph", "sph2cart",
           "discrete_transmit_power"]
