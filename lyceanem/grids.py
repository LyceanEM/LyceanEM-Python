"""
Spherical grids of directions (azimuth, elevation) for patterns.

Convention (unchanged from LyceanEM 0.1): azimuth from -180 to 180 degrees
and elevation from -90 to 90 degrees, with direction

    r = (cos el cos az, cos el sin az, sin el),

so theta = 90 deg - el (from +z) and phi = az. Field components follow the
usual spherical unit vectors theta_hat, phi_hat [AEE §6.7].
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .errors import InputError
from .primitives import PointSet


def _axis(values, name: str, lo: float, hi: float) -> np.ndarray:
    a = np.array(values, dtype=np.float64, copy=True).reshape(-1)
    if a.size == 0 or not np.isfinite(a).all():
        raise InputError(f"{name} must be a non-empty finite array")
    if a.size > 1 and np.any(np.diff(a) <= 0):
        raise InputError(f"{name} must be strictly increasing")
    if a.min() < lo - 1e-9 or a.max() > hi + 1e-9:
        raise InputError(f"{name} must lie in [{lo}, {hi}] degrees")
    a.flags.writeable = False
    return a


def _trapezoid_weights(x: np.ndarray) -> np.ndarray:
    if len(x) == 1:
        return np.ones(1)
    w = np.zeros(len(x))
    d = np.diff(x)
    w[:-1] += d / 2
    w[1:] += d / 2
    return w


@dataclass(frozen=True, eq=False)
class SphericalGrid:
    """A grid of far-field directions.

    Parameters
    ----------
    az_deg : (n_az,) increasing azimuths in [-180, 180]
    el_deg : (n_el,) increasing elevations in [-90, 90]
    radius : None for true far-field patterns (the exact limit r -> infinity
        of r exp(jkr) E). A number (metres) gives fields on a sphere of that
        radius from the full near-field propagator, as a chamber measures
        them; a :class:`~lyceanem.errors.NearFieldWarning` follows if it is
        inside 2 D^2 / lambda of the antenna [IEEE Std 145].
    """

    az_deg: np.ndarray
    el_deg: np.ndarray
    radius: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "az_deg", _axis(self.az_deg, "az_deg", -180.0, 180.0))
        object.__setattr__(self, "el_deg", _axis(self.el_deg, "el_deg", -90.0, 90.0))
        if self.radius is not None and not self.radius > 0:
            raise InputError(f"radius must be positive or None; got {self.radius}")

    @classmethod
    def regular(cls, step_deg: float | None = None, *, az_step_deg: float | None = None,
                el_step_deg: float | None = None, radius: float | None = None) -> SphericalGrid:
        """Full sphere: azimuth -180..180 and elevation -90..90 in equal steps (endpoints included)."""
        a = az_step_deg if az_step_deg is not None else step_deg
        e = el_step_deg if el_step_deg is not None else step_deg
        if a is None or e is None:
            raise InputError("give step_deg, or both az_step_deg and el_step_deg")
        n_az, n_el = int(round(360 / a)) + 1, int(round(180 / e)) + 1
        return cls(np.linspace(-180, 180, n_az), np.linspace(-90, 90, n_el), radius)

    @property
    def shape(self) -> tuple[int, int]:
        """(n_el, n_az): patterns are indexed [elevation, azimuth]."""
        return (len(self.el_deg), len(self.az_deg))

    @property
    def size(self) -> int:
        return len(self.el_deg) * len(self.az_deg)

    def _angles(self):
        az, el = np.meshgrid(np.radians(self.az_deg), np.radians(self.el_deg))
        return az, el

    def directions(self) -> np.ndarray:
        """Unit vectors (n_el, n_az, 3)."""
        az, el = self._angles()
        return np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], axis=-1)

    def theta_phi_vectors(self) -> tuple[np.ndarray, np.ndarray]:
        """theta_hat and phi_hat (n_el, n_az, 3) with theta = 90 deg - el, phi = az."""
        az, el = self._angles()
        th = np.pi / 2 - el
        t = np.stack([np.cos(th) * np.cos(az), np.cos(th) * np.sin(az), -np.sin(th)], axis=-1)
        p = np.stack([-np.sin(az), np.cos(az), np.zeros_like(az)], axis=-1)
        return t, p

    def solid_angle_weights(self) -> np.ndarray:
        """Quadrature weights (n_el, n_az) in steradians: trapezoid rule with dOmega = cos(el) del daz.

        A full-sphere grid sums to 4 pi to the accuracy of the trapezoid rule;
        the duplicated -180/180 meridian gets half weight on each side.
        """
        wa = _trapezoid_weights(np.radians(self.az_deg))
        el = np.radians(self.el_deg)
        we = _trapezoid_weights(el) * np.cos(el)
        return we[:, None] * wa[None, :]

    @property
    def coverage(self) -> float:
        """Solid angle covered by the grid (sr): 4 pi for a full sphere."""
        return float(self.solid_angle_weights().sum())

    @property
    def is_full_sphere(self) -> bool:
        return bool(np.isclose(self.az_deg[0], -180) and np.isclose(self.az_deg[-1], 180)
                    and np.isclose(self.el_deg[0], -90) and np.isclose(self.el_deg[-1], 90))

    def points(self, radius: float, *, center=(0.0, 0.0, 0.0), inward: bool = False) -> PointSet:
        """The grid as a PointSet on a sphere: positions, outward normals and areas r^2 dOmega.

        Use as observers for :func:`lyceanem.scattering` when fields on a sphere
        are wanted (for example to compare with chamber measurements).
        Directions with zero quadrature weight (the poles) get a tiny area.
        """
        d = self.directions().reshape(-1, 3)
        a = np.maximum(self.solid_angle_weights().reshape(-1) * radius ** 2, 1e-30)
        return PointSet(np.asarray(center, float) + radius * d, -d if inward else d, a)


__all__ = ["SphericalGrid"]
