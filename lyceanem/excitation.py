"""
Excitations: recipes for the aperture field, resolved against the aperture at solve time.

An excitation gives the complex aperture field E_a (V/m) at every aperture
point. The antenna's radiator model turns it into equivalent currents
(:class:`lyceanem.Antenna`). ``power`` normalises the field so the aperture
carries that power::

    P = sum_i |E_rad,i|^2 A_i / (2 Re(eta))

the Poynting power of a forward wave through the aperture, which equals the
radiated power for electrically large apertures [AT ch. 12]. E_rad is the
tangential field for Huygens and magnetic radiators and the full field for
electric ones.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol, Sequence

import numpy as np

from . import _validate as V
from .errors import InputError
from .primitives import PointSet

Frame = Literal["global", "local"]


class Excitation(Protocol):
    """Anything that can produce the aperture field for an aperture and wavelength."""

    def resolve(self, aperture: PointSet, *, wavelength: float, radiator: str,
                eta: complex) -> np.ndarray: ...


def _check_polarisation(pol) -> None:
    p = np.asarray(pol, dtype=complex)
    if p.shape != (3,) or not np.all(np.isfinite(p)) or not np.any(p):
        raise InputError(f"polarisation must be 3 finite components, not all zero; got {pol!r}")


def _polarisation(pol, aperture: PointSet, frame: str) -> np.ndarray:
    p = np.asarray(pol, dtype=complex).reshape(3)
    if not np.any(p):
        raise InputError("polarisation must be a non-zero vector")
    if frame == "global":
        return np.repeat(p[None, :], len(aperture), axis=0)
    u, v, n = aperture.local_frames()
    return p[0] * u + p[1] * v + p[2] * n


def _radiating_part(E: np.ndarray, aperture: PointSet, radiator: str) -> np.ndarray:
    if radiator == "electric":
        return E
    n = aperture.normals
    return E - np.sum(E * n, axis=1, keepdims=True) * n


def _normalise(E: np.ndarray, aperture: PointSet, radiator: str, eta: complex,
               power: float) -> np.ndarray:
    Er = _radiating_part(E, aperture, radiator)
    p = float(np.sum(np.sum(np.abs(Er) ** 2, axis=1) * aperture.areas) * np.real(1 / np.conj(eta)) / 2)
    if p <= 0:
        raise InputError(
            "the excitation has no radiating field on this aperture: a "
            f"{radiator!r} radiator radiates only fields tangential to the surface; "
            "use radiator='electric' for a field along the normal")
    return E * np.sqrt(power / p)


def direction_vector(direction_deg: Sequence[float]) -> np.ndarray:
    """Unit vector of (azimuth, elevation) in degrees: (cos el cos az, cos el sin az, sin el)."""
    az, el = np.radians(np.asarray(direction_deg, dtype=float).reshape(2))
    return np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])


@dataclass(frozen=True)
class Uniform:
    """The same polarisation at every point, equal amplitude and phase.

    Parameters
    ----------
    polarisation : 3 components, complex allowed (``(1, -1j, 0)`` is circular).
    power : aperture power in watts.
    frame : ``"global"`` (x, y, z components) or ``"local"`` ((u, v, n)
        components in each point's frame, see :meth:`~lyceanem.PointSet.local_frames`).
        ``"local"`` is what LyceanEM 0.1's ``excitation_function`` did by
        default; it keeps a conformal array's polarisation tied to its surface.
    """

    polarisation: Sequence[complex]
    power: float = 1.0
    frame: Frame = "global"

    def __post_init__(self) -> None:
        V.check_literal("frame", self.frame, Frame)
        _check_polarisation(self.polarisation)
        if not self.power > 0:
            raise InputError("power must be positive")

    def resolve(self, aperture: PointSet, *, wavelength: float, radiator: str,
                eta: complex) -> np.ndarray:
        E = _polarisation(self.polarisation, aperture, self.frame)
        return _normalise(E, aperture, radiator, eta, self.power)


@dataclass(frozen=True)
class Steered:
    """Uniform amplitude with phases that steer the beam to a direction.

    Wavefront (true time delay) steering: E_i = p exp(-j k s . r_i), which
    adds the contributions of every point in phase along s in the far field
    [AT §6.3; Mailloux 2017]. Resolved per frequency, so a sweep or a time
    series steers with true time delay.

    Parameters
    ----------
    polarisation, power, frame : as :class:`~lyceanem.Uniform`.
    direction_deg : (azimuth, elevation) of the beam in degrees.
    """

    polarisation: Sequence[complex]
    direction_deg: Sequence[float]
    power: float = 1.0
    frame: Frame = "global"

    def __post_init__(self) -> None:
        V.check_literal("frame", self.frame, Frame)
        _check_polarisation(self.polarisation)
        d = np.asarray(self.direction_deg, dtype=float)
        if d.shape != (2,) or not np.all(np.isfinite(d)) or abs(d[1]) > 90:
            raise InputError(f"direction_deg must be (azimuth, elevation) with |elevation| <= 90; "
                             f"got {self.direction_deg!r}")
        if not self.power > 0:
            raise InputError("power must be positive")

    def resolve(self, aperture: PointSet, *, wavelength: float, radiator: str,
                eta: complex) -> np.ndarray:
        s = direction_vector(self.direction_deg)
        k = 2 * np.pi / wavelength
        phase = np.exp(-1j * k * (aperture.positions @ s))
        E = _polarisation(self.polarisation, aperture, self.frame) * phase[:, None]
        return _normalise(E, aperture, radiator, eta, self.power)


@dataclass(frozen=True, eq=False)
class PerPoint:
    """An aperture field given point by point, (N, 3) complex V/m, used as given (no normalisation)."""

    fields: np.ndarray

    def __post_init__(self) -> None:
        f = np.array(self.fields, dtype=complex, copy=True)
        if f.ndim != 2 or f.shape[1] != 3:
            raise InputError(f"fields must have shape (N, 3); got {f.shape}")
        f.flags.writeable = False
        object.__setattr__(self, "fields", f)

    def resolve(self, aperture: PointSet, *, wavelength: float, radiator: str,
                eta: complex) -> np.ndarray:
        if len(self.fields) != len(aperture):
            raise InputError(f"PerPoint has {len(self.fields)} fields for {len(aperture)} points")
        return np.array(self.fields)


__all__ = ["Excitation", "Uniform", "Steered", "PerPoint", "direction_vector", "Frame"]
