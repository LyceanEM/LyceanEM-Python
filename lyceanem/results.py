"""
Result objects. Each model function returns exactly one of these, with labelled shapes.

Fields stay complex. Patterns are indexed [elevation, azimuth] on their
:class:`~lyceanem.SphericalGrid`. Far-field components are far-field vectors
F in volts, with E = F exp(-jkr) / r [AEE §6.7]; for a grid with a radius
they are r exp(jkr) E evaluated at that radius, so the two compare directly.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

from .errors import InputError, LyceanEMWarning
from .grids import SphericalGrid
from .primitives import PointSet


def _to_db(x: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore"):
        return 10 * np.log10(np.maximum(x, 0.0))


# ----------------------------------------------------------------------------
# Far-field patterns
# ----------------------------------------------------------------------------
@dataclass(frozen=True, eq=False)
class FarfieldPattern:
    """A far-field pattern: E_theta and E_phi on a spherical grid.

    Attributes
    ----------
    grid : SphericalGrid
    e_theta, e_phi : (n_el, n_az) complex, volts (far-field vector components)
    frequency : Hz
    eta : wave impedance of the background (ohms)
    """

    grid: SphericalGrid
    e_theta: np.ndarray
    e_phi: np.ndarray
    frequency: float
    eta: complex = 376.730313412

    def __post_init__(self) -> None:
        for name in ("e_theta", "e_phi"):
            a = np.array(getattr(self, name), dtype=complex, copy=True)
            if a.shape != self.grid.shape:
                raise InputError(f"{name} has shape {a.shape}; grid needs {self.grid.shape}")
            a.flags.writeable = False
            object.__setattr__(self, name, a)

    def intensity(self, component: str = "total") -> np.ndarray:
        """Radiation intensity ``U = |F|^2 / (2 Re(eta))`` in W/sr, (n_el, n_az)."""
        f = {"theta": np.abs(self.e_theta) ** 2, "phi": np.abs(self.e_phi) ** 2,
             "total": np.abs(self.e_theta) ** 2 + np.abs(self.e_phi) ** 2}
        if component not in f:
            raise InputError("component must be 'total', 'theta' or 'phi'")
        return f[component] / (2 * np.real(self.eta))

    def radiated_power(self) -> float:
        """Integral of U over the grid's solid angle (W), trapezoid rule in cos(el) d el d az."""
        return float(np.sum(self.intensity() * self.grid.solid_angle_weights()))

    def directivity(self, component: str = "total", *, db: bool = False) -> np.ndarray:
        """D = 4 pi U / P_rad, (n_el, n_az); component 'total', 'theta' or 'phi' [AT ch. 2].

        P_rad integrates the pattern over the grid, so the grid should cover
        the full sphere; otherwise the result is relative to the power through
        the grid's solid angle and a warning says so.
        """
        if not self.grid.is_full_sphere:
            warnings.warn("directivity is relative to the power through the grid's "
                          f"{self.grid.coverage:.2f} sr, not 4 pi", LyceanEMWarning, stacklevel=2)
        p = self.radiated_power()
        d = 4 * np.pi * self.intensity(component) / p if p > 0 else np.zeros(self.grid.shape)
        return _to_db(d) if db else d

    def max_directivity(self, *, db: bool = True) -> float:
        """Peak total directivity (dBi by default)."""
        d = float(self.directivity().max())
        return float(_to_db(np.array(d))) if db else d

    def peak_direction_deg(self) -> tuple[float, float]:
        """(azimuth, elevation) of the peak total intensity."""
        i, j = np.unravel_index(np.argmax(self.intensity()), self.grid.shape)
        el = float(self.grid.el_deg[i])
        return (0.0 if abs(el) == 90 else float(self.grid.az_deg[j])), el

    def plot(self, **kwargs):
        """Directivity map in dBi over azimuth and elevation (a PyVista plotter; call ``.show()``).

        See :func:`lyceanem.plotting.plot_pattern`; :func:`lyceanem.plotting.plot_pattern_3d`
        draws it in 3D.
        """
        from .plotting import plot_pattern
        return plot_pattern(self, **kwargs)

    def to_pyvista(self, **kwargs):
        """The pattern as a 3D PyVista surface; see :func:`lyceanem.plotting.to_pyvista`."""
        from .plotting import to_pyvista
        return to_pyvista(self, **kwargs)

    def to_meshio(self, radius: float = 1.0):
        """Grid points on a sphere with E(theta)/E(phi) and directivity point data (needs meshio)."""
        import meshio
        pts = self.grid.points(radius)
        d = self.directivity().reshape(-1)
        return meshio.Mesh(np.array(pts.positions), [("vertex", np.arange(len(pts)).reshape(-1, 1))],
                           point_data={"Normals": np.array(pts.normals),
                                       "E(theta)-Real": self.e_theta.real.ravel(),
                                       "E(theta)-Imag": self.e_theta.imag.ravel(),
                                       "E(phi)-Real": self.e_phi.real.ravel(),
                                       "E(phi)-Imag": self.e_phi.imag.ravel(),
                                       "D(Total)": d})


@dataclass(frozen=True, eq=False)
class ElementPatterns:
    """One far-field pattern per aperture point (element), sharing a grid.

    Attributes
    ----------
    e_theta, e_phi : (n_elements, n_el, n_az) complex, volts
    positions : (n_elements, 3) element positions, metres (global)

    Any beam is a weighted sum, so one model run serves every weight set
    (:meth:`~lyceanem.ElementPatterns.beamform`) [AT §6.2 pattern multiplication, generalised to
    embedded elements].
    """

    grid: SphericalGrid
    e_theta: np.ndarray
    e_phi: np.ndarray
    frequency: float
    positions: np.ndarray
    eta: complex = 376.730313412

    def __len__(self) -> int:
        return len(self.e_theta)

    def beamform(self, weights) -> FarfieldPattern:
        """The pattern of the array with complex element weights (n_elements,)."""
        w = np.asarray(weights, dtype=complex).reshape(-1)
        if len(w) != len(self):
            raise InputError(f"{len(w)} weights for {len(self)} elements")
        return FarfieldPattern(self.grid, np.tensordot(w, self.e_theta, 1),
                               np.tensordot(w, self.e_phi, 1), self.frequency, self.eta)

    def gram(self) -> np.ndarray:
        """C (n_e, n_e) with radiated power P(w) = w^H C w for weights w.

        C_mn = integral of (E_theta,m* E_theta,n + E_phi,m* E_phi,n) dOmega / (2 Re eta),
        on the grid's quadrature. Lets beam maps compute every beam's directivity
        without forming its pattern.
        """
        wq = self.grid.solid_angle_weights()
        et = self.e_theta.reshape(len(self), -1)
        ep = self.e_phi.reshape(len(self), -1)
        wv = wq.reshape(1, -1)
        return ((np.conj(et) * wv) @ et.T + (np.conj(ep) * wv) @ ep.T) / (2 * np.real(self.eta))


# ----------------------------------------------------------------------------
# Fields at points
# ----------------------------------------------------------------------------
@dataclass(frozen=True, eq=False)
class FieldAtPoints:
    """Complex E and H at observer points.

    Attributes
    ----------
    sinks : PointSet (global coordinates)
    e, h : (n_sink, 3) complex, V/m and A/m
    """

    sinks: PointSet
    e: np.ndarray
    h: np.ndarray
    frequency: float

    def poynting(self) -> np.ndarray:
        """Time-averaged Poynting vector 1/2 Re(E x H*) (n_sink, 3), W/m^2 [AEE ch. 1]."""
        return 0.5 * np.real(np.cross(self.e, np.conj(self.h)))

    def power_density(self) -> np.ndarray:
        """Power flux through each sink along its normal, S . n (n_sink,), W/m^2."""
        return np.sum(self.poynting() * self.sinks.normals, axis=1)

    def total_power(self) -> float:
        """sum (S . n) A over the sinks (W); needs sink areas."""
        if self.sinks.areas is None:
            raise InputError("total_power() needs sink areas")
        return float(np.sum(self.power_density() * self.sinks.areas))

    def directivity(self, *, center=(0.0, 0.0, 0.0), db: bool = False) -> np.ndarray:
        """D_i = 4 pi R_i^2 (S . n)_i / P for sinks on a closed surface around the source.

        P is the power through the sinks (``total_power``), R_i the distance
        from ``center``. For a sphere of radius well beyond 2 D^2 / lambda this
        is the far-field directivity [AT ch. 2].
        """
        R2 = np.sum((self.sinks.world_positions - np.asarray(center, float)) ** 2, axis=1)
        d = 4 * np.pi * R2 * self.power_density() / self.total_power()
        return _to_db(d) if db else d

    def integrated(self) -> np.ndarray:
        """sum E_i A_i over the sinks (3,), V m: LyceanEM 0.1's area-weighted response."""
        if self.sinks.areas is None:
            raise InputError("integrated() needs sink areas")
        return np.sum(self.e * self.sinks.areas[:, None], axis=0)

    def to_meshio(self):
        """Sinks with Ex/Ey/Ez real and imaginary point data (needs meshio)."""
        import meshio
        pd = {"Normals": np.array(self.sinks.normals)}
        for k, c in enumerate("xyz"):
            pd[f"E{c}-Real"], pd[f"E{c}-Imag"] = self.e[:, k].real, self.e[:, k].imag
        return meshio.Mesh(np.array(self.sinks.world_positions),
                           [("vertex", np.arange(len(self.sinks)).reshape(-1, 1))], point_data=pd)

    def to_pyvista(self):
        """The sinks with E, ``|E|`` and power density as PyVista point data."""
        from .plotting import to_pyvista
        return to_pyvista(self)

    def plot(self, **kwargs):
        """Sinks coloured by field strength (a PyVista plotter); see :func:`lyceanem.plotting.plot_fields`."""
        from .plotting import plot_fields
        return plot_fields(self, **kwargs)


@dataclass(frozen=True, eq=False)
class CouplingMatrix:
    """Fields at every sink from every source point separately.

    Attributes
    ----------
    e, h : (n_src, n_sink, 3) complex. Any excitation is a weighted sum
    (:meth:`~lyceanem.CouplingMatrix.combine`).
    """

    sources: PointSet
    sinks: PointSet
    e: np.ndarray
    h: np.ndarray
    frequency: float

    def combine(self, weights) -> FieldAtPoints:
        """Fields at the sinks for complex source weights (n_src,)."""
        w = np.asarray(weights, dtype=complex).reshape(-1)
        if len(w) != len(self.e):
            raise InputError(f"{len(w)} weights for {len(self.e)} sources")
        return FieldAtPoints(self.sinks, np.tensordot(w, self.e, 1), np.tensordot(w, self.h, 1),
                             self.frequency)


@dataclass(frozen=True, eq=False)
class TimeSeries:
    """Real-valued E(t) at observer points.

    Attributes
    ----------
    e : (n_sink, n_samples, 3) float, V/m
    sample_rate : Hz
    frequencies : the frequencies that were modelled (Hz)
    """

    sinks: PointSet
    e: np.ndarray
    sample_rate: float
    frequencies: np.ndarray

    @property
    def n_samples(self) -> int:
        return self.e.shape[1]

    @property
    def times(self) -> np.ndarray:
        """Sample times (s), starting at 0."""
        return np.arange(self.n_samples) / self.sample_rate

    def integrated(self) -> np.ndarray:
        """sum e_i(t) A_i over the sinks (n_samples, 3)."""
        if self.sinks.areas is None:
            raise InputError("integrated() needs sink areas")
        return np.tensordot(self.sinks.areas, self.e, 1)


# ----------------------------------------------------------------------------
# Aperture projection, RCS, beam maps
# ----------------------------------------------------------------------------
@dataclass(frozen=True, eq=False)
class ApertureProjection:
    """Visible projected aperture area and the maximum directivity it allows.

    D_max(theta, phi) = 4 pi A_proj(theta, phi) / lambda^2: Hannan's
    effective-area bound applied direction by direction, with shadowing by
    the structure [AT ch. 12; Hannan 1964].
    """

    grid: SphericalGrid
    projected_area: np.ndarray
    frequency: float
    wavelength: float

    def directivity(self, *, db: bool = False) -> np.ndarray:
        d = 4 * np.pi * self.projected_area / self.wavelength ** 2
        return _to_db(d) if db else d

    def max_directivity(self, *, db: bool = True) -> float:
        d = float(self.directivity().max())
        return float(_to_db(np.array(d))) if db else d

    def plot(self, **kwargs):
        """The envelope as a map in dBi (a PyVista plotter; call ``.show()``)."""
        from .plotting import plot_pattern
        kwargs.setdefault("title", "Maximum directivity envelope")
        return plot_pattern(self, **kwargs)


@dataclass(frozen=True, eq=False)
class ScatteringMatrix:
    """Monostatic polarimetric scattering matrix per look direction.

    Attributes
    ----------
    az_deg, el_deg : (n_look,) look directions (towards the radar)
    s : (n_look, 2, 2) complex, sqrt(m^2), index [look, rx, tx] with 0 = H
        (phi_hat), 1 = V (theta_hat), backscatter alignment [Lee & Pottier
        2009]; phase referenced to the origin. ``sigma = |S|^2`` [Knott et al.].
    """

    az_deg: np.ndarray
    el_deg: np.ndarray
    s: np.ndarray
    frequency: float

    def rcs(self, polarisation: str = "VV", *, db: bool = True) -> np.ndarray:
        """sigma for 'HH', 'HV', 'VH' or 'VV' (rx then tx), dBsm by default."""
        idx = {"H": 0, "V": 1}
        if len(polarisation) != 2 or any(c not in idx for c in polarisation):
            raise InputError("polarisation must be one of 'HH', 'HV', 'VH', 'VV'")
        sig = np.abs(self.s[:, idx[polarisation[0]], idx[polarisation[1]]]) ** 2
        return _to_db(sig) if db else sig


@dataclass(frozen=True, eq=False)
class MultistaticScatteringMatrix:
    """Polarimetric scattering matrices for every pair of transmit and receive directions.

    Attributes
    ----------
    incident_az_deg, incident_el_deg : (n_tx,) directions towards the transmitter
    az_deg, el_deg : (n_rx,) directions towards the receivers
    s : (n_tx, n_rx, 2, 2) complex, sqrt(m^2), index [tx direction, rx
        direction, rx polarisation, tx polarisation] with 0 = H (phi_hat)
        and 1 = V (theta_hat) of the antenna's own direction, so the entry
        for equal directions is the monostatic matrix of
        :class:`ScatteringMatrix` [Lee & Pottier 2009]; phase referenced to
        the origin. ``sigma = |S|^2`` is the bistatic radar cross section
        4 pi r^2 |E_s|^2 / |E_i|^2 [Knott et al.; IEEE Std 1502].
    """

    incident_az_deg: np.ndarray
    incident_el_deg: np.ndarray
    az_deg: np.ndarray
    el_deg: np.ndarray
    s: np.ndarray
    frequency: float

    def rcs(self, polarisation: str = "VV", *, db: bool = True) -> np.ndarray:
        """Bistatic sigma (n_tx, n_rx) for 'HH', 'HV', 'VH' or 'VV' (rx then tx), dBsm by default."""
        idx = {"H": 0, "V": 1}
        if len(polarisation) != 2 or any(c not in idx for c in polarisation):
            raise InputError("polarisation must be one of 'HH', 'HV', 'VH', 'VV'")
        sig = np.abs(self.s[:, :, idx[polarisation[0]], idx[polarisation[1]]]) ** 2
        return _to_db(sig) if db else sig

    def bistatic_angle_deg(self) -> np.ndarray:
        """Angle between the transmit and receive directions, (n_tx, n_rx): 0 is backscatter, 180 forward."""
        def unit(az, el):
            a, e = np.radians(az), np.radians(el)
            return np.stack([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)], -1)
        c = unit(self.incident_az_deg, self.incident_el_deg) @ unit(self.az_deg, self.el_deg).T
        return np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))

    def monostatic(self, tolerance_deg: float = 1e-6) -> ScatteringMatrix:
        """The entries whose transmit and receive directions coincide, as a :class:`ScatteringMatrix`."""
        i, j = np.nonzero(self.bistatic_angle_deg() <= tolerance_deg)
        if len(i) == 0:
            raise InputError("no receive direction coincides with a transmit direction")
        return ScatteringMatrix(self.incident_az_deg[i], self.incident_el_deg[i], self.s[i, j],
                                self.frequency)


@dataclass(frozen=True, eq=False)
class DirectivityMap:
    """Best directivity achieved when the array is steered to each direction of a grid."""

    grid: SphericalGrid
    d_theta: np.ndarray
    d_phi: np.ndarray
    d_total: np.ndarray

    def directivity(self, component: str = "total", *, db: bool = False) -> np.ndarray:
        d = {"theta": self.d_theta, "phi": self.d_phi, "total": self.d_total}[component]
        return _to_db(d) if db else d

    def steering_efficiency(self, *, threshold_db: float = 3.0, component: str = "total") -> float:
        """Percentage of the grid's solid angle where the map is within threshold_db of its peak.

        Solid-angle weighted (cos(el) d el d az); LyceanEM 0.1 counted grid
        points, which over-weights the poles.
        """
        d = self.directivity(component)
        ok = _to_db(d) >= _to_db(np.array(d.max())) - threshold_db
        w = self.grid.solid_angle_weights()
        return float(100 * np.sum(w * ok) / (4 * np.pi))

    def plot(self, **kwargs):
        """The map in dBi (a PyVista plotter; call ``.show()``)."""
        from .plotting import plot_pattern
        kwargs.setdefault("title", "Maximum directivity map")
        return plot_pattern(self, **kwargs)


__all__ = ["FarfieldPattern", "ElementPatterns", "FieldAtPoints", "CouplingMatrix", "TimeSeries",
           "ApertureProjection", "ScatteringMatrix", "MultistaticScatteringMatrix", "DirectivityMap"]
