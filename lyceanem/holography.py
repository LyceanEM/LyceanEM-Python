"""
Holographic beamforming on surfaces, and its realisation with a library of metatoms.

A surface that turns an illuminating wave into a wanted one is a hologram
[Gabor 1948]. At every point the reflection it needs is the wanted (object)
wave divided by the illuminating (reference) wave,

    Gamma(r) = O(r) R*(r) / |R(r)|^2,

the interference term a holographic plate records. On an artificial
impedance surface this is the holographic design rule [Fong et al. 2010];
on a reflector fed by a horn it is the phase-compensation rule of
reflectarrays [Huang & Encinar 2008]. Here it works on any triangle mesh,
lit by a plane wave or by any :class:`~lyceanem.Antenna`. The engine traces
the illumination, so the surface's own shadowing and the scene count.

1. :func:`holographic_beamforming` computes the incident (reference) field
   at every triangle, the object wave of the requested response and the
   reflection every triangle needs. The response is beams to directions
   and foci at points; nulls are added with ``method="least_squares"``.
   The result is a :class:`HolographicProfile`: amplitude and phase weights
   (``weights``) and the full 2 x 2 reflection of tangential E
   (``reflection``).
2. :func:`select_metatoms` (or :meth:`HolographicProfile.select`) picks, for
   every triangle or unit cell, the metatom of a :class:`MetatomLibrary`
   whose reflection is closest to the required one. The common phase and
   scale of the hologram are free, and are optimised [Lloyd 1982]. The
   result is a :class:`MetatomLayout`. :func:`optimise_quantised_weights`
   goes further: it chooses the states of all cells together against the
   pattern itself, from a library of weights or from a phase range, an
   amplitude range and a quantisation level [Wu & Zhang 2020].
3. Both results radiate in either of two models. ``model="aperture"`` is
   the equivalent phased aperture: each triangle's reflected tangential
   field radiates as a Huygens source, which is fast. ``model="physical_optics"``
   turns the result into a :class:`~lyceanem.Surface` with one equivalent
   tensor impedance per triangle (``surface()``) and runs the engine's
   scattering models on it.

Conventions
-----------
Time dependence exp(+j w t). A reflection is the 2 x 2 matrix taking the
incident tangential E to the reflected tangential E, in each triangle's
(u, v) frame: u is ``reference_axis`` with its normal part removed and
v = n x u, the frame of :class:`~lyceanem.CellTensorImpedance`. A perfect
conductor is -I, at every angle and in both polarisations.
"""
from __future__ import annotations

import dataclasses
import math
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Callable, Literal, Mapping, Optional, Sequence, Union

import numpy as np

from . import _validate as V
from . import memory as M
from .core import kernels as K
from .errors import InputError
from .excitation import Excitation, PerPoint, direction_vector
from .grids import SphericalGrid, _trapezoid_weights
from .holography_ad import ScatteringOperator, _host, build_operator
from .materials import CellTensorImpedance, LayerStack, _tangent_axes
from .primitives import PointSet, TriangleMesh
from .results import FarfieldPattern
from .scene import FREE_SPACE, Antenna, Environment, Medium, Radiator, Surface
from .solver import Solver, _core_medium, _look_vectors, _to_host3

ETA0 = 376.730313412                 # ohms, the value the rest of the package uses

Method = Literal["holographic", "least_squares"]
AmplitudeMode = Literal["phase_only", "free"]
Metric = Literal["field", "reflection", "phase"]
PatternModel = Literal["aperture", "physical_optics"]

_I2 = np.eye(2, dtype=complex)


def _readonly(a: np.ndarray) -> np.ndarray:
    a = np.ascontiguousarray(a)
    a.flags.writeable = False
    return a


def _unit(a, tiny=1e-300):
    """Rows of ``a`` normalised (zero rows stay zero), and their norms."""
    n = np.linalg.norm(a, axis=-1, keepdims=True)
    return a / np.maximum(n, tiny), n[..., 0]


def _power_metric(cos_theta, plane_uv) -> np.ndarray:
    """W = eta Z_w^-1 in (u, v), (N, 2, 2): (1 / cos) p p^T + cos s s^T.

    x^H W x / (2 eta) is the power a local plane wave with tangential E = x
    carries through the surface at this angle and plane of incidence
    (TM: |E_p|^2 / (2 eta cos), TE: |E_s|^2 cos / (2 eta)) [AEE §5.3-5.4].
    A reflection R is passive in the engine's local operator exactly when
    it never increases this norm (||Z_w^-1/2 R Z_w^1/2|| <= 1).
    """
    c = np.clip(np.asarray(cos_theta, float), 1e-3, 1.0)
    p, _ = _unit(np.asarray(plane_uv, float))
    s = np.stack([-p[:, 1], p[:, 0]], -1)
    return (p[:, :, None] * p[:, None, :] / c[:, None, None]
            + c[:, None, None] * s[:, :, None] * s[:, None, :])


def _pdot(a, b, W) -> np.ndarray:
    """a^H W b per row, (N,) (or (N, K) when b is (N, K, 2))."""
    if b.ndim == 3:
        return np.einsum("na,nab,nkb->nk", np.conj(a), W, b)
    return np.einsum("na,nab,nb->n", np.conj(a), W, b)


# ----------------------------------------------------------------------------
# Illumination and the wanted response
# ----------------------------------------------------------------------------
def _polarisation_vector(pol, r, t, p, what: str) -> np.ndarray:
    """A unit complex 3-vector across direction r from "H"/"V", "phi"/"theta", (h, v) or a 3-vector."""
    if isinstance(pol, str):
        key = pol.lower()
        if key in ("h", "phi"):
            return p.astype(complex)
        if key in ("v", "theta"):
            return t.astype(complex)
        raise InputError(f"{what} must be 'H', 'V', 'theta', 'phi', (h, v) or a 3-vector; got {pol!r}")
    c = np.asarray(pol, dtype=complex).reshape(-1)
    if not np.all(np.isfinite(c)):
        raise InputError(f"{what} must be finite; got {pol!r}")
    if c.size == 2:
        e = c[0] * p + c[1] * t
    elif c.size == 3:
        e = c - (c @ r) * r
    else:
        raise InputError(f"{what} must be 'H', 'V', (h, v) or a 3-vector; got {pol!r}")
    n = np.linalg.norm(e)
    if not n > 1e-12:
        raise InputError(f"{what} has no component across the direction of propagation")
    return e / n


def _direction_frame(direction_deg, what: str = "direction_deg"):
    d = np.asarray(direction_deg, float).reshape(-1)
    if d.shape != (2,) or not np.all(np.isfinite(d)) or abs(d[1]) > 90:
        raise InputError(f"{what} must be (azimuth, elevation) in degrees with |elevation| <= 90; "
                         f"got {direction_deg!r}")
    _, _, r, t, p = _look_vectors(d[0], d[1], what)
    return r[0], t[0], p[0]


@dataclass(frozen=True)
class PlaneWave:
    """A uniform plane wave arriving from a direction, used to light a surface.

    Parameters
    ----------
    direction_deg : (azimuth, elevation) towards the source, the convention
        of the look directions of :func:`~lyceanem.monostatic_rcs`. The wave
        travels along -r.
    polarisation : ``"H"`` (phi_hat), ``"V"`` (theta_hat), complex (h, v)
        components in that basis, or a complex 3-vector (its part across the
        direction of travel is used). Normalised to unit length.
    amplitude : peak |E| in V/m.

    E = amplitude e exp(-gamma k_hat . x) with k_hat = -r, and
    H = k_hat x E / eta [AEE §4.2-4.3].
    """

    direction_deg: Sequence[float]
    polarisation: Union[str, Sequence[complex]] = "V"
    amplitude: float = 1.0

    def __post_init__(self) -> None:
        self.vector()
        if not (np.isfinite(self.amplitude) and self.amplitude > 0):
            raise InputError(f"amplitude must be positive; got {self.amplitude}")

    def basis(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(r, theta_hat, phi_hat) at the source direction, each (3,)."""
        return _direction_frame(self.direction_deg)

    def vector(self) -> np.ndarray:
        """The unit polarisation vector e, (3,) complex."""
        r, t, p = self.basis()
        return _polarisation_vector(self.polarisation, r, t, p, "polarisation")

    def hv(self) -> np.ndarray:
        """(h, v): the polarisation in the (phi_hat, theta_hat) basis of the scattering matrices."""
        _, t, p = self.basis()
        e = self.vector()
        return np.array([p @ e, t @ e])


@dataclass(frozen=True)
class Beam:
    """A beam the surface should form: a wave leaving the surface along a direction.

    Parameters
    ----------
    direction_deg : (azimuth, elevation) of the beam.
    amplitude : relative complex amplitude; several targets superpose.
    polarisation : None (default) keeps the illumination's polarisation, so
        the hologram is a scalar reflection. ``"theta"``, ``"phi"``, (h, v)
        or a complex 3-vector asks for that far-field polarisation instead,
        a tensor hologram [Fong et al. 2010].
    """

    direction_deg: Sequence[float]
    amplitude: complex = 1.0
    polarisation: Optional[Union[str, Sequence[complex]]] = None

    def __post_init__(self) -> None:
        _direction_frame(self.direction_deg)
        _check_amplitude(self.amplitude)
        if self.polarisation is not None:
            self.vector()

    def vector(self) -> Optional[np.ndarray]:
        if self.polarisation is None:
            return None
        r, t, p = _direction_frame(self.direction_deg)
        return _polarisation_vector(self.polarisation, r, t, p, "Beam.polarisation")


@dataclass(frozen=True)
class Focus:
    """A point where the reflected field should converge (a near-field focus).

    Parameters
    ----------
    point : (3,) metres.
    amplitude : relative complex amplitude.
    polarisation : None (keep the illumination's polarisation) or a complex
        3-vector.

    The object wave is the converging spherical wave exp(+jk |x - point|),
    the conjugate of the wave the point would radiate [Goubau & Schwering 1961].
    """

    point: Sequence[float]
    amplitude: complex = 1.0
    polarisation: Optional[Sequence[complex]] = None

    def __post_init__(self) -> None:
        V.points3(self.point, "Focus.point", 1)
        _check_amplitude(self.amplitude)
        if self.polarisation is not None:
            self.vector()

    def vector(self) -> Optional[np.ndarray]:
        if self.polarisation is None:
            return None
        c = np.asarray(self.polarisation, complex).reshape(-1)
        if c.size != 3 or not np.all(np.isfinite(c)) or not np.linalg.norm(c) > 0:
            raise InputError(f"Focus.polarisation must be a non-zero 3-vector; got {self.polarisation!r}")
        return c / np.linalg.norm(c)


@dataclass(frozen=True)
class Null:
    """A direction (or point) where the scattered field should vanish; needs ``method="least_squares"``.

    Parameters
    ----------
    direction_deg : (azimuth, elevation), or
    point : (3,) metres (give exactly one).
    polarisation : None (default) nulls every component; otherwise only
        the given one (``"theta"``, ``"phi"``, (h, v) or a 3-vector).
    weight : how hard the null is held against the beams (default 10).
    """

    direction_deg: Optional[Sequence[float]] = None
    point: Optional[Sequence[float]] = None
    polarisation: Optional[Union[str, Sequence[complex]]] = None
    weight: float = 10.0

    def __post_init__(self) -> None:
        if (self.direction_deg is None) == (self.point is None):
            raise InputError("Null needs exactly one of direction_deg or point")
        if self.direction_deg is not None:
            _direction_frame(self.direction_deg)
        else:
            V.points3(self.point, "Null.point", 1)
        if not (np.isfinite(self.weight) and self.weight > 0):
            raise InputError(f"Null.weight must be positive; got {self.weight}")
        self.vectors()

    def vectors(self) -> np.ndarray:
        """The field components held at zero, (n, 3) complex unit vectors."""
        if self.direction_deg is not None:
            r, t, p = _direction_frame(self.direction_deg)
            if self.polarisation is None:
                return np.stack([t, p]).astype(complex)
            return _polarisation_vector(self.polarisation, r, t, p, "Null.polarisation")[None]
        if self.polarisation is None:
            return np.eye(3, dtype=complex)
        c = np.asarray(self.polarisation, complex).reshape(-1)
        if c.size != 3 or not np.linalg.norm(c) > 0:
            raise InputError("Null.polarisation at a point must be a non-zero 3-vector")
        return (c / np.linalg.norm(c))[None]


Target = Union[Beam, Focus, Null]


def _check_amplitude(a) -> None:
    c = complex(a)
    if not np.isfinite(c):
        raise InputError(f"amplitude must be finite; got {a!r}")


# ----------------------------------------------------------------------------
# Metatom library
# ----------------------------------------------------------------------------
def _passive(R: np.ndarray, what: str) -> None:
    sv = np.linalg.svd(R.reshape(-1, 2, 2), compute_uv=False)[:, 0]
    if np.any(sv > 1.0 + 1e-3):
        k = int(np.argmax(sv))
        raise InputError(f"{what} must be passive (largest singular value <= 1); entry {k} has "
                         f"{sv[k]:.4f}")


def _as_tensor(values, n_lead: int, what: str) -> np.ndarray:
    """(lead..., ) scalars -> (lead..., 2, 2) multiples of I; (lead..., 2, 2) unchanged."""
    a = np.array(values, dtype=complex, copy=True)
    if a.ndim == n_lead:
        return a[..., None, None] * _I2
    if a.ndim == n_lead + 2 and a.shape[-2:] == (2, 2):
        return a
    raise InputError(f"{what} has shape {a.shape}; expected {n_lead} leading axes, then nothing "
                     "(isotropic) or (2, 2)")


class MetatomLibrary:
    """The unit cells (metatoms) a surface can be built from, with their reflection of tangential E.

    Parameters
    ----------
    reflection : complex array, the reflection of each atom at normal
        incidence. Shapes:

        * (K,): isotropic atoms, Gamma times the identity;
        * (K, 2, 2): anisotropic atoms, in each atom's own (u, v) axes;
        * (K, F) or (K, F, 2, 2): the same at each of ``frequencies``.

        These are the values a unit-cell (Floquet) simulation or
        measurement gives with the convention of this module: a perfect
        conductor is -1.
    frequencies : (F,) Hz, increasing, or None for data that does not
        depend on frequency (ideal atoms). Values between frequencies are
        interpolated linearly; outside the range is an error.
    names : K names; by default ``"atom 0"``, ``"atom 1"``, ...
    parameters : ``{name: (K,) array}`` design parameters kept with every
        atom (patch length, bias voltage, rotation), carried through to the
        layout.

    For atoms whose response depends on the angle of incidence, use
    :meth:`from_te_tm` (isotropic atoms, TE and TM against cos(theta)) or
    :meth:`from_layer_stacks`. Normal-incidence data is used at every angle,
    the usual local-periodicity design assumption [Huang & Encinar 2008].
    The physical-optics model then supplies the angle dependence through the
    equivalent impedance (see :meth:`MetatomLayout.surface`).
    """

    def __init__(self, reflection=None, *, frequencies=None, names: Optional[Sequence[str]] = None,
                 parameters: Optional[Mapping[str, np.ndarray]] = None, gamma_te=None, gamma_tm=None,
                 cos_theta=None) -> None:
        if frequencies is not None:
            fr = np.array(frequencies, dtype=float, copy=True).reshape(-1)
            if fr.size == 0 or not np.all(np.isfinite(fr)) or np.any(fr <= 0) or np.any(np.diff(fr) <= 0):
                raise InputError("frequencies must be positive and strictly increasing")
            self.frequencies = _readonly(fr)
        else:
            self.frequencies = None
        lead = 1 if self.frequencies is None else 2
        if reflection is not None:
            if gamma_te is not None or gamma_tm is not None or cos_theta is not None:
                raise InputError("give reflection, or gamma_te, gamma_tm and cos_theta (from_te_tm), not both")
            R = _as_tensor(reflection, lead, "reflection")
            if lead == 1:
                R = R[:, None]
            elif R.shape[1] != len(self.frequencies):
                raise InputError(f"reflection has {R.shape[1]} frequencies; frequencies has "
                                 f"{len(self.frequencies)}")
            if not np.all(np.isfinite(R)) or len(R) == 0:
                raise InputError("reflection must be finite with at least one atom")
            _passive(R, "reflection")
            self._mode = "tensor"
            self._R = _readonly(R)                         # (K, F, 2, 2)
            n = len(R)
        else:
            if gamma_te is None or gamma_tm is None or cos_theta is None:
                raise InputError("give reflection, or gamma_te, gamma_tm and cos_theta")
            c = np.array(cos_theta, float, copy=True).reshape(-1)
            if c.size == 0 or np.any(c < 0) or np.any(c > 1) or np.any(np.diff(c) <= 0):
                raise InputError("cos_theta must be increasing within [0, 1]")
            te = np.array(gamma_te, complex, copy=True)
            tm = np.array(gamma_tm, complex, copy=True)
            want = (lead + 1)
            if te.shape != tm.shape or te.ndim != want or te.shape[-1] != c.size:
                raise InputError(f"gamma_te and gamma_tm must both have shape (K, {'F, ' if lead == 2 else ''}"
                                 f"{c.size}); got {te.shape} and {tm.shape}")
            if lead == 1:
                te, tm = te[:, None], tm[:, None]
            elif te.shape[1] != len(self.frequencies):
                raise InputError("gamma_te has a different number of frequencies than frequencies")
            if not (np.all(np.isfinite(te)) and np.all(np.isfinite(tm))):
                raise InputError("gamma_te and gamma_tm must be finite")
            if np.any(np.abs(te) > 1 + 1e-3) or np.any(np.abs(tm) > 1 + 1e-3):
                raise InputError("gamma_te and gamma_tm must be passive (|Gamma| <= 1)")
            self._mode = "te_tm"
            self._te, self._tm, self._cos = _readonly(te), _readonly(tm), _readonly(c)   # (K, F, C)
            n = len(te)
        if names is None:
            names = [f"atom {k}" for k in range(n)]
        names = tuple(str(x) for x in names)
        if len(names) != n:
            raise InputError(f"{len(names)} names for {n} atoms")
        self.names = names
        params = {}
        for key, val in (parameters or {}).items():
            a = np.array(val, copy=True).reshape(-1)
            if len(a) != n:
                raise InputError(f"parameter {key!r} has {len(a)} values for {n} atoms")
            params[str(key)] = _readonly(a)
        self.parameters = params

    # -- constructors -----------------------------------------------------------
    @classmethod
    def phase_states(cls, n_states: int, *, amplitude: float = 1.0,
                     offset_deg: float = 0.0) -> "MetatomLibrary":
        """``n_states`` ideal isotropic atoms with equally spaced reflection phases.

        Gamma_k = amplitude exp(j (offset + 360 k / n_states) degrees). With
        n_states = 2**b these are the states of a b-bit coding metasurface
        [Cui et al. 2014]; a large n_states approximates continuous phase.
        """
        n = int(n_states)
        if n < 1 or n != n_states:
            raise InputError(f"n_states must be a positive integer; got {n_states!r}")
        if not 0 < amplitude <= 1:
            raise InputError(f"amplitude must be within (0, 1]; got {amplitude}")
        ph = (float(offset_deg) + 360.0 * np.arange(n) / n + 180.0) % 360.0 - 180.0
        return cls(amplitude * np.exp(1j * np.radians(ph)), names=[f"{x:g} deg" for x in ph],
                   parameters={"phase_deg": ph})

    @classmethod
    def quantised(cls, phase_range_deg: Sequence[float] = (0.0, 360.0),
                  amplitude_range: Sequence[float] = (1.0, 1.0), *, bits: Optional[int] = None,
                  phase_levels: Optional[int] = None, amplitude_levels: int = 1) -> "MetatomLibrary":
        """Every weight on a quantised grid of phase and amplitude: the states of a digital surface.

        Parameters
        ----------
        phase_range_deg : (low, high) reflection phase the hardware covers, in
            degrees, with 0 < high - low <= 360. A full circle (the default)
            gives ``phase_levels`` states 360 / phase_levels apart, as
            :meth:`phase_states`. A narrower range, such as (0, 270) for a
            resonant patch, gives states equally spaced from low to high
            inclusive.
        amplitude_range : (low, high) reflection amplitude, 0 <= low <= high
            <= 1, in ``amplitude_levels`` equal steps from low to high
            inclusive. One level uses ``high``.
        bits : phase quantisation in bits (2**bits phase levels), or
        phase_levels : the number of phase levels directly (give one of the two).
        amplitude_levels : number of amplitude levels (default 1).

        The library holds amplitude_levels x phase_levels isotropic atoms,
        amplitude-major, with parameters ``phase_deg`` and ``amplitude``. An
        amplitude of 0 is kept once (its phase means nothing).
        """
        if (bits is None) == (phase_levels is None):
            raise InputError("give exactly one of bits or phase_levels")
        if bits is not None:
            if int(bits) != bits or not 0 <= bits <= 16:
                raise InputError(f"bits must be an integer from 0 to 16; got {bits!r}")
            n_ph = 2 ** int(bits)
        else:
            if int(phase_levels) != phase_levels or phase_levels < 1:
                raise InputError(f"phase_levels must be a positive integer; got {phase_levels!r}")
            n_ph = int(phase_levels)
        if int(amplitude_levels) != amplitude_levels or amplitude_levels < 1:
            raise InputError(f"amplitude_levels must be a positive integer; got {amplitude_levels!r}")
        n_amp = int(amplitude_levels)
        pr = np.asarray(phase_range_deg, float).reshape(-1)
        ar = np.asarray(amplitude_range, float).reshape(-1)
        if pr.shape != (2,) or not np.all(np.isfinite(pr)) or not 0 <= pr[1] - pr[0] <= 360 + 1e-9:
            raise InputError(f"phase_range_deg must be (low, high) with 0 <= high - low <= 360; "
                             f"got {phase_range_deg!r}")
        if ar.shape != (2,) or not np.all(np.isfinite(ar)) or not 0 <= ar[0] <= ar[1] <= 1:
            raise InputError(f"amplitude_range must be (low, high) with 0 <= low <= high <= 1; "
                             f"got {amplitude_range!r}")
        if n_ph > 1 and pr[1] == pr[0]:
            raise InputError("phase_range_deg has no width but more than one phase level was asked for")
        if pr[1] - pr[0] >= 360 - 1e-9:
            ph = pr[0] + 360.0 * np.arange(n_ph) / n_ph
        else:
            ph = np.linspace(pr[0], pr[1], n_ph)
        ph = (ph + 180.0) % 360.0 - 180.0
        amp = np.array([ar[1]]) if n_amp == 1 else np.linspace(ar[0], ar[1], n_amp)
        A, P = (x.ravel() for x in np.meshgrid(amp, ph, indexing="ij"))
        keep = np.ones(len(A), bool)
        keep[np.flatnonzero(A == 0)[1:]] = False                        # one absorbing state is enough
        A, P = A[keep], P[keep]
        if len(amp) == 1:
            names = [f"{x:g} deg" for x in P]
        else:
            names = [f"{a:.3g} @ {x:g} deg" for a, x in zip(A, P)]
        return cls(A * np.exp(1j * np.radians(P)), names=names, parameters={"phase_deg": P, "amplitude": A})

    @classmethod
    def from_impedance(cls, impedance, *, frequencies=None, names=None, parameters=None,
                       eta: complex = ETA0) -> "MetatomLibrary":
        """Atoms given by their surface impedance (ohms, E_t = Z J), reflection at normal incidence.

        Gamma = (Z - eta)(Z + eta)^-1 [Senior & Volakis 1995]. ``impedance``
        is (K,), (K, 2, 2), (K, F) or (K, F, 2, 2) as ``reflection`` in the
        class description. 0 is a perfect conductor (-1).
        """
        lead = 1 if frequencies is None else 2
        Z = _as_tensor(impedance, lead, "impedance")
        if not np.all(np.isfinite(Z)):
            raise InputError("impedance must be finite")
        R = np.linalg.solve(np.swapaxes(Z + eta * _I2, -1, -2), np.swapaxes(Z - eta * _I2, -1, -2))
        return cls(np.swapaxes(R, -1, -2), frequencies=frequencies, names=names, parameters=parameters)

    @classmethod
    def from_te_tm(cls, gamma_te, gamma_tm, *, cos_theta, frequencies=None, names=None,
                   parameters=None) -> "MetatomLibrary":
        """Isotropic atoms with their TE and TM reflection against the angle of incidence.

        Parameters
        ----------
        gamma_te, gamma_tm : (K, C), or (K, F, C) with ``frequencies``:
            reflection of tangential E for E across (TE) and in (TM) the
            plane of incidence. A perfect conductor is -1 for both; many
            texts and solvers give the TM coefficient with the opposite sign.
        cos_theta : (C,) increasing, cosines of the angle of incidence.
            Linear interpolation inside, the end values outside.
        """
        return cls(None, gamma_te=gamma_te, gamma_tm=gamma_tm, cos_theta=cos_theta,
                   frequencies=frequencies, names=names, parameters=parameters)

    @classmethod
    def from_layer_stacks(cls, stacks: Sequence[LayerStack], *, frequencies, cos_theta=None,
                          names=None, parameters=None) -> "MetatomLibrary":
        """Atoms that are :class:`~lyceanem.LayerStack` coatings, tabulated in angle and frequency.

        ``frequencies`` (F,) Hz; ``cos_theta`` defaults to 129 points on
        [0, 1]. Each stack's exact TE and TM reflection
        (:meth:`~lyceanem.LayerStack.reflection`) is tabulated [Chew ch. 2;
        Orfanidis ch. 6-7].
        """
        stacks = list(stacks)
        if not stacks or any(not isinstance(s, LayerStack) for s in stacks):
            raise InputError("stacks must be a non-empty sequence of LayerStack objects")
        fr = np.atleast_1d(np.asarray(frequencies, float))
        c = np.linspace(0.0, 1.0, 129) if cos_theta is None else np.asarray(cos_theta, float)
        te = np.zeros((len(stacks), len(fr), len(c)), complex)
        tm = np.zeros_like(te)
        for k, st in enumerate(stacks):
            for j, f in enumerate(fr):
                te[k, j], tm[k, j] = st.reflection(float(f), c)
        return cls(None, gamma_te=te, gamma_tm=tm, cos_theta=c, frequencies=fr, names=names,
                   parameters=parameters)

    # -- container --------------------------------------------------------------
    def __len__(self) -> int:
        return len(self.names)

    def __repr__(self) -> str:
        kind = "tensor, normal incidence" if self._mode == "tensor" else "TE/TM against angle"
        f = "any frequency" if self.frequencies is None else (
            f"{self.frequencies[0] / 1e9:.4g} GHz" if len(self.frequencies) == 1 else
            f"{self.frequencies[0] / 1e9:.4g}-{self.frequencies[-1] / 1e9:.4g} GHz")
        return f"MetatomLibrary({len(self)} atoms, {kind}, {f})"

    @property
    def angle_dependent(self) -> bool:
        """True for TE/TM data against angle (:meth:`from_te_tm`, :meth:`from_layer_stacks`)."""
        return self._mode == "te_tm"

    def subset(self, index) -> "MetatomLibrary":
        """The atoms selected by an index array, slice or boolean mask."""
        idx = np.atleast_1d(np.arange(len(self))[index])
        names = [self.names[i] for i in idx]
        params = {k: v[idx] for k, v in self.parameters.items()}
        if self._mode == "tensor":
            R = self._R[idx]
            return MetatomLibrary(R if self.frequencies is not None else R[:, 0],
                                  frequencies=self.frequencies, names=names, parameters=params)
        te, tm = self._te[idx], self._tm[idx]
        if self.frequencies is None:
            te, tm = te[:, 0], tm[:, 0]
        return MetatomLibrary(None, gamma_te=te, gamma_tm=tm, cos_theta=self._cos,
                              frequencies=self.frequencies, names=names, parameters=params)

    def rotated(self, angles_deg: Sequence[float]) -> "MetatomLibrary":
        """Every atom at every in-plane rotation: K x len(angles_deg) atoms.

        An atom turned by psi about the normal (from u towards v) reflects
        Q R Q^T with Q the rotation by psi. Anisotropic atoms placed at
        several angles give extra states (geometric-phase designs). Adds the
        parameter ``"rotation_deg"``.
        """
        if self._mode != "tensor":
            raise InputError("TE/TM (isotropic) atoms do not change when rotated")
        ang = np.asarray(angles_deg, float).reshape(-1)
        if ang.size == 0 or not np.all(np.isfinite(ang)):
            raise InputError("angles_deg must be a non-empty finite sequence")
        c, s = np.cos(np.radians(ang)), np.sin(np.radians(ang))
        Q = np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2)       # (A, 2, 2)
        R = np.einsum("aij,kfjl,aml->kafim", Q, self._R, Q)                  # Q R Q^T
        K_, A = len(self), len(ang)
        R = R.reshape(K_ * A, -1, 2, 2)
        names = [f"{n} @ {a:g} deg" for n in self.names for a in ang]
        params = {k: np.repeat(v, A) for k, v in self.parameters.items()}
        params["rotation_deg"] = np.tile(ang, K_) + (np.repeat(self.parameters["rotation_deg"], A)
                                                     if "rotation_deg" in self.parameters else 0.0)
        return MetatomLibrary(R if self.frequencies is not None else R[:, 0],
                              frequencies=self.frequencies, names=names, parameters=params)

    # -- evaluation -------------------------------------------------------------
    def _frequency_weights(self, frequency: float):
        """(i0, i1, w): value = (1 - w) table[i0] + w table[i1]."""
        f = float(frequency)
        fr = self.frequencies
        if fr is None:
            return 0, 0, 0.0
        if len(fr) == 1:
            if abs(f - fr[0]) > 1e-6 * fr[0]:
                raise InputError(f"the library is tabulated at {fr[0]:.6g} Hz only; asked for {f:.6g} Hz")
            return 0, 0, 0.0
        if f < fr[0] * (1 - 1e-9) or f > fr[-1] * (1 + 1e-9):
            raise InputError(f"{f:.6g} Hz is outside the library's {fr[0]:.6g}-{fr[-1]:.6g} Hz")
        i1 = int(np.clip(np.searchsorted(fr, f), 1, len(fr) - 1))
        i0 = i1 - 1
        return i0, i1, float(np.clip((f - fr[i0]) / (fr[i1] - fr[i0]), 0.0, 1.0))

    def _at_frequency(self, frequency: float):
        i0, i1, w = self._frequency_weights(frequency)
        if self._mode == "tensor":
            return (1 - w) * self._R[:, i0] + w * self._R[:, i1]                       # (K, 2, 2)
        return ((1 - w) * self._te[:, i0] + w * self._te[:, i1],
                (1 - w) * self._tm[:, i0] + w * self._tm[:, i1])                       # (K, C) each

    def _angle(self, table: np.ndarray, cos_theta: np.ndarray) -> np.ndarray:
        """Linear interpolation of (K, C) tables at cos_theta (n,): (n, K)."""
        c = self._cos
        if len(c) == 1:
            return np.broadcast_to(table[:, 0], (len(cos_theta), table.shape[0]))
        x = np.clip(cos_theta, c[0], c[-1])
        i = np.clip(np.searchsorted(c, x) - 1, 0, len(c) - 2)
        w = (x - c[i]) / (c[i + 1] - c[i])
        return (table[:, i] * (1 - w) + table[:, i + 1] * w).T

    def at(self, frequency: float, cos_theta: float = 1.0) -> np.ndarray:
        """The reflection of every atom, (K, 2, 2), in its own axes.

        For TE/TM atoms u is the TM direction (the plane of incidence) and
        v the TE direction, at the given angle.
        """
        if self._mode == "tensor":
            return np.array(self._at_frequency(frequency))
        te, tm = self._at_frequency(frequency)
        c = np.array([float(cos_theta)])
        g_te, g_tm = self._angle(te, c)[0], self._angle(tm, c)[0]
        out = np.zeros((len(self), 2, 2), complex)
        out[:, 0, 0], out[:, 1, 1] = g_tm, g_te
        return out

    def _in_cells(self, frequency: float, cos_theta: np.ndarray, plane_uv: np.ndarray,
                  index: Optional[np.ndarray] = None) -> np.ndarray:
        """Reflection in each cell's (u, v) frame: (1 or n, K, 2, 2), or (n, 2, 2) for ``index``.

        Tensor atoms are placed with their u axis along the cell's u. TE/TM
        atoms are read at each cell's angle of incidence and assembled in its
        plane of incidence: R = Gamma_TM p p^T + Gamma_TE s s^T, s = n x p.
        """
        if self._mode == "tensor":
            R = self._at_frequency(frequency)
            return R[index] if index is not None else R[None]
        te, tm = self._at_frequency(frequency)
        g_te = self._angle(te, cos_theta)                                             # (n, K)
        g_tm = self._angle(tm, cos_theta)
        if index is not None:
            rows = np.arange(len(index))
            g_te, g_tm = g_te[rows, index][:, None], g_tm[rows, index][:, None]
        p = plane_uv
        s = np.stack([-p[:, 1], p[:, 0]], -1)
        pp = p[:, :, None] * p[:, None, :]
        ss = s[:, :, None] * s[:, None, :]
        R = g_tm[:, :, None, None] * pp[:, None] + g_te[:, :, None, None] * ss[:, None]
        return R[:, 0] if index is not None else R


# ----------------------------------------------------------------------------
# Equivalent impedance: realise a reflection with the engine's tensor operator
# ----------------------------------------------------------------------------
def equivalent_impedance(reflection, cos_theta, plane_uv, *, eta: complex = ETA0,
                         max_reflection: float = 0.9999) -> np.ndarray:
    """The tensor surface impedance (ohms, (N, 2, 2) in (u, v)) that reflects ``reflection``.

    The engine's tensor-impedance operator (``physics.general_currents``)
    reflects tangential E with R = (Z - Z_w)(Z + Z_w)^-1, where
    Z_w = eta (cos(theta) p p^T + s s^T / cos(theta)) is the wave impedance
    of the local plane of incidence [Senior & Volakis 1995 §2; AEE §5.3-5.4].
    Inverting this with the power-normalised (Cayley) form
    S = Z_w^-1/2 R Z_w^1/2, z = (I - S)^-1 (I + S), Z = Z_w^1/2 z Z_w^1/2
    gives the Z that reproduces R exactly at the cell's design angle and
    plane of incidence. Z is passive exactly when ||S|| <= 1, so singular
    values above 1 are clipped. A reflection with an eigenvalue at +1 (a
    magnetic wall) has no finite Z, so where I - S is nearly singular, S is
    scaled by ``max_reflection`` (the default costs 0.0009 dB). A perfect
    conductor (R = -I) gives Z = 0, which the engine treats as PEC.

    Parameters
    ----------
    reflection : (N, 2, 2) complex, in each cell's (u, v) frame
    cos_theta : (N,) cosine of the design angle of incidence
    plane_uv : (N, 2) the TM direction (tangential part of the direction of
        travel) in (u, v); any unit vector at normal incidence
    """
    R = np.asarray(reflection, complex).reshape(-1, 2, 2)
    n = len(R)
    c = np.clip(np.broadcast_to(np.asarray(cos_theta, float), (n,)), 1e-3, 1.0)
    p, _ = _unit(np.broadcast_to(np.asarray(plane_uv, float), (n, 2)))
    s = np.stack([-p[:, 1], p[:, 0]], -1)
    pp = p[:, :, None] * p[:, None, :]
    ss = s[:, :, None] * s[:, None, :]
    rc = np.sqrt(c)[:, None, None]
    se = np.sqrt(complex(eta))
    half = se * (rc * pp + ss / rc)                       # Z_w^1/2
    ihalf = (pp / rc + rc * ss) / se                      # Z_w^-1/2
    S = ihalf @ R @ half
    U, sv, Vh = np.linalg.svd(S)
    S = (U * np.minimum(sv, 1.0)[:, None, :]) @ Vh
    smin = np.linalg.svd(_I2 - S, compute_uv=False)[:, -1]
    near = smin < (1.0 - max_reflection)
    S[near] *= max_reflection
    z = np.linalg.solve(_I2 - S, _I2 + S)
    Z = half @ z @ half
    herm = 0.5 * (Z + np.conj(np.swapaxes(Z, -1, -2)))
    lam = np.linalg.eigvalsh(herm)[:, 0]
    fix = lam < 0                                         # rounding only: ||S|| <= 1 makes Z passive
    Z[fix] = Z[fix] - lam[fix, None, None] * _I2
    Z[np.all(np.abs(R + _I2) < 1e-12, axis=(1, 2))] = 0.0
    return Z


# ----------------------------------------------------------------------------
# Engine helpers
# ----------------------------------------------------------------------------
@contextmanager
def _solver(solver: Optional[Solver], engine, precision, memory_limit):
    if solver is not None:
        if not isinstance(solver, Solver):
            raise InputError(f"solver must be a lyceanem.Solver; got {type(solver).__name__}")
        yield solver
        return
    with Solver(engine, precision, memory_limit=memory_limit) as s:
        yield s


def _plane_wave_lit(solver: Solver, samples: PointSet, occluders: list, r, t, p,
                    frequency: float, medium: Medium) -> np.ndarray:
    """Samples that a plane wave from r reaches: facing it and with a clear shadow ray.

    The PO currents of a perfect conductor under the engine's own plane-wave
    kernel are non-zero exactly there [AEE §7.10-7.11]; using that kernel
    keeps the lit region identical to the one :func:`~lyceanem.multistatic_rcs`
    uses.
    """
    xp = solver.xp
    n = len(samples)
    lit = np.zeros(n, bool)
    with solver._running() as plan:
        scene = solver._scene(tuple((id(m), b"") for m in occluders), list(occluders))
        med = _core_medium(xp, medium, frequency)
        looks = K.Looks(xp, r[None], t[None], p[None])

        def run(lo, hi):
            tgt = K.SampleSet(xp, samples.positions[lo:hi], samples.normals[lo:hi],
                              samples.areas[lo:hi], hi - lo, facing=True)
            J, _ = K.plane_wave_currents(xp, scene, tgt, looks, med, {"type": "pec"})
            Jh = _to_host3(xp, J).reshape(2, hi - lo, 3)
            lit[lo:hi] = np.max(np.linalg.norm(Jh, axis=2), axis=0) > 0

        M.run_chunked(n, plan.lanes, run, xp, what="surface samples")
    return lit


def _blockers(mesh: TriangleMesh, environment: Optional[Environment], illumination,
              include_surface: bool = True) -> Environment:
    """An environment in which everything blocks: the scene, the feed's structure and the surface."""
    env = environment if environment is not None else Environment()
    b = list(env.blockers) + [s.mesh for s in env.scatterers]
    if isinstance(illumination, Antenna):
        s = illumination.world_structure()
        if s is not None:
            b.append(s.mesh)
    if include_surface:
        b.append(mesh)
    return Environment(blockers=tuple(b))


def _illuminate(solver: Solver, mesh: TriangleMesh, samples: PointSet, u, v, illumination,
                excitation, environment, medium: Medium, frequency: float,
                scattering: int) -> dict:
    """Incident field at every sample and what the design needs from it.

    Returns e (N, 2) tangential E in (u, v); the scalar reference wave
    ``ref`` (N,); cos_theta and the TM direction ``plane`` (N, 2) from the
    Poynting vector Re(E x H*) [AEE ch. 1], as the engine's operators find
    them; and ``lit`` (N,).
    """
    pos = samples.world_positions
    nrm = samples.normals
    if isinstance(illumination, PlaneWave):
        r, t, p = illumination.basis()
        env = environment if environment is not None else Environment()
        occ = [mesh, *env.blockers, *(s.mesh for s in env.scatterers)]
        lit = _plane_wave_lit(solver, samples, occ, r, t, p, frequency, medium)
        gam = medium.propagation_constant(frequency)
        eta = medium.wave_impedance(frequency)
        phase = np.exp(gam * (pos @ r)) * lit
        E = illumination.amplitude * phase[:, None] * illumination.vector()[None, :]
        H = np.cross(-r[None, :], E) / eta
        ref = illumination.amplitude * phase
    elif isinstance(illumination, Antenna):
        if excitation is None:
            raise InputError("an Antenna illumination needs an excitation")
        env = environment if environment is not None else Environment()
        env = Environment(blockers=(*env.blockers, mesh), scatterers=env.scatterers)
        res = solver.scattering(illumination, samples, excitation=excitation, frequency=frequency,
                                environment=env, scattering=scattering, medium=medium)
        E, H = np.asarray(res.e, complex), np.asarray(res.h, complex)
        mag = np.linalg.norm(E, axis=1)
        lit = mag > 1e-6 * max(float(mag.max()), 1e-300)
        ref = None
    else:
        raise InputError(f"illumination must be a PlaneWave or an Antenna; got {type(illumination).__name__}")

    S = np.real(np.cross(E, np.conj(H)))
    k_hat, _ = _unit(S)
    kn = np.sum(k_hat * nrm, axis=1)
    lit = lit & (kn < 0)
    cos = np.maximum(-kn, 1e-3)
    kt = k_hat - kn[:, None] * nrm
    ktn = np.linalg.norm(kt, axis=1)
    p3 = np.where((ktn > 1e-6)[:, None], kt / np.maximum(ktn, 1e-300)[:, None], u)
    plane, _ = _unit(np.stack([np.sum(p3 * u, 1), np.sum(p3 * v, 1)], -1))
    cos = np.where(lit, cos, 1.0)
    e = np.stack([np.einsum("ni,ni->n", E, u), np.einsum("ni,ni->n", E, v)], -1) * lit[:, None]
    if ref is None:
        # the dominant tangential polarisation over the lit surface is the co-polar reference
        Et = e[:, :1] * u + e[:, 1:] * v
        w = samples.areas * lit
        C = (Et * w[:, None]).T @ np.conj(Et)
        _, vecs = np.linalg.eigh(C)
        c = vecs[:, -1]
        ref = Et @ np.conj(c)
    if not lit.any():
        raise InputError("the illumination reaches none of the surface's triangles (check the "
                         "direction, the normals and any blockers)")
    return {"e": e, "ref": np.asarray(ref, complex) * lit, "cos": cos, "plane": plane, "lit": lit}


def _cell_responses(solver: Solver, samples: PointSet, fields: np.ndarray, mesh: TriangleMesh,
                    environment: Environment, dirs: np.ndarray, points: np.ndarray,
                    frequency: float, wavelength: float, medium: Medium, radiator: str):
    """Far-field vectors (N, D, 3) and near fields (N, P, 3) of every cell radiating ``fields`` alone."""
    antenna = Antenna(aperture=samples, structure=mesh, radiator=radiator)
    Fd = np.zeros((len(samples), len(dirs), 3), complex)
    Ep = np.zeros((len(samples), len(points), 3), complex)
    with solver._running() as plan:
        med = _core_medium(solver.xp, medium, frequency)
        geo = solver._geometry(antenna, PerPoint(fields), environment, 0, wavelength, med.eta_c)
        ph = solver._physics(None)
        if len(dirs):
            Fd = solver._run_directions(geo, dirs, med, frequency, 0, True, True, plan, ph, wavelength)
        if len(points):
            sinks = PointSet(points, np.tile([0.0, 0.0, 1.0], (len(points), 1)))
            Ep, _ = solver._run_points(geo, sinks, med, frequency, 0, True, True, plan,
                                       want_h=False, physics=ph, wavelength=wavelength)
    return Fd, Ep


# ----------------------------------------------------------------------------
# The required reflection
# ----------------------------------------------------------------------------
def _object_wave(targets, pos, u, v, k, q_co):
    """Tangential object field o (N, 2) of the beams and foci, superposed."""
    o = np.zeros((len(pos), 2), complex)
    for tg in targets:
        if isinstance(tg, Beam):
            s = direction_vector(tg.direction_deg)
            ph = np.exp(-1j * k * (pos @ s))
        elif isinstance(tg, Focus):
            d = np.linalg.norm(pos - np.asarray(tg.point, float).reshape(1, 3), axis=1)
            ph = np.exp(1j * k * d)
        else:
            continue
        pv = tg.vector()
        q = q_co if pv is None else np.stack([pv @ u.T, pv @ v.T], -1)
        o += complex(tg.amplitude) * ph[:, None] * q
    return o


def _taper_values(taper, pos, n):
    if taper is None:
        return np.ones(n)
    t = np.asarray(taper(pos) if callable(taper) else taper, float).reshape(-1)
    if t.shape != (n,) or not np.all(np.isfinite(t)) or np.any(t < 0):
        raise InputError(f"taper must give {n} finite non-negative values")
    return t


def _least_squares(A, d, c, w0, lit, phase_only, regularisation, iterations, beam_rows):
    """Reflection weights w with A w ~ d, by alternating projections [Gerchberg & Saxton 1972].

    Each step is the minimum-norm correction w += A^H (A A^H + lam C^-1)^-1 (d - A w)
    (Tikhonov-regularised weighted least squares in its dual, row-space form),
    then, for phase-only designs, the projection |w| = 1 on lit cells. Beam
    rows keep their magnitudes but take the phase the surface gives them,
    since only relative levels are asked for.
    """
    G = A @ np.conj(A.T)
    lam = regularisation * float(np.real(np.trace(G))) / max(len(d), 1)
    Mm = G + lam * np.diag(1.0 / c)
    w = w0.copy()
    d = d.copy()
    for _ in range(max(1, int(iterations))):
        y = A @ w
        if beam_rows.any():
            d[beam_rows] = np.abs(d[beam_rows]) * np.exp(1j * np.angle(y[beam_rows]))
        w = w + np.conj(A.T) @ np.linalg.solve(Mm, d - y)
        w[~lit] = 0.0
        if phase_only:
            w[lit] = np.exp(1j * np.angle(w[lit]))
    return w


@dataclass(frozen=True, eq=False)
class HolographicProfile:
    """The reflection a surface needs for a response: one complex weight (and 2 x 2 tensor) per triangle.

    Attributes
    ----------
    mesh : TriangleMesh, the surface; one cell per triangle, in its order.
    samples : PointSet, the triangle centroids (lifted 0.1 mm), normals and areas.
    u, v : (N, 3) each triangle's tangent frame (v = n x u).
    frequency, wavelength : Hz and m.
    incident : (N, 2) incident tangential E in (u, v), V/m.
    cos_theta, plane : (N,) and (N, 2), the local angle of incidence and
        TM direction, from the incident Poynting vector.
    lit : (N,) bool, triangles the illumination reaches.
    target : (N, 2) the reflected tangential E the design asks for.
    reflection : (N, 2, 2) the required reflection of tangential E: target = reflection @ incident.
    weights : (N,) the co-polar reflection, amplitude and phase weight of
        every triangle (0 where unlit).
    """

    mesh: TriangleMesh
    samples: PointSet
    u: np.ndarray
    v: np.ndarray
    frequency: float
    wavelength: float
    incident: np.ndarray
    cos_theta: np.ndarray
    plane: np.ndarray
    lit: np.ndarray
    target: np.ndarray
    reflection: np.ndarray
    weights: np.ndarray
    illumination: object
    excitation: Optional[Excitation]
    environment: Optional[Environment]
    medium: Medium
    targets: tuple
    method: str
    amplitude_mode: str
    radiator: str
    scattering: int = 0

    def __post_init__(self) -> None:
        for name in ("u", "v", "incident", "cos_theta", "plane", "lit", "target", "reflection",
                     "weights"):
            object.__setattr__(self, name, _readonly(np.array(getattr(self, name))))

    def __len__(self) -> int:
        return len(self.weights)

    def __repr__(self) -> str:
        return (f"HolographicProfile({len(self)} triangles, {int(self.lit.sum())} lit, "
                f"{self.frequency / 1e9:.4g} GHz, {self.method}, {self.amplitude_mode})")

    @property
    def amplitude(self) -> np.ndarray:
        """|weights| (N,): the reflection amplitude each triangle needs."""
        return np.abs(self.weights)

    @property
    def phase_deg(self) -> np.ndarray:
        """arg(weights) in degrees (N,), within [-180, 180]."""
        return np.degrees(np.angle(self.weights))

    def select(self, library: "MetatomLibrary", **kwargs) -> "MetatomLayout":
        """The closest metatoms for this profile; see :func:`select_metatoms`."""
        return select_metatoms(self, library, **kwargs)

    def optimise_quantised(self, library=None, **kwargs) -> "MetatomLayout":
        """The quantised weights that best keep this profile's response; see :func:`optimise_quantised_weights`."""
        return optimise_quantised_weights(self, library, **kwargs)

    def operator(self, directions=None, *, grid: Optional[SphericalGrid] = None, points=None,
                 model: PatternModel = "aperture", cells=None, engine="auto", precision=None,
                 memory_limit=None, solver: Optional[Solver] = None) -> ScatteringOperator:
        """A differentiable :class:`~lyceanem.holography.ScatteringOperator` for this profile's illumination.

        Give exactly one of ``directions`` ((D, 2) azimuth, elevation in
        degrees), ``grid`` (every direction of a SphericalGrid, elevation-major)
        or ``points`` ((P, 3) metres). ``cells`` (an id per triangle, e.g.
        :func:`unit_cells`) makes the design parameters per cell. The engine
        computes the operator once; evaluating designs with it is
        differentiable with Dr.Jit in forward and reverse mode.
        """
        with _solver(solver, engine, precision, memory_limit) as sv:
            ill = {"e": np.array(self.incident), "cos": np.array(self.cos_theta),
                   "plane": np.array(self.plane), "lit": np.array(self.lit)}
            return _operator(sv, self.mesh, self.samples, self.u, self.v, ill, self.illumination,
                             self.environment, self.medium, self.frequency, self.wavelength,
                             self.radiator, model, directions, grid, points, cells, self)

    def with_weights(self, weights, *, cells=None) -> "HolographicProfile":
        """This profile with new co-polar weights (e.g. optimised ones): reflection = weights x I.

        weights : (N,) per triangle, or one per cell with ``cells``; NumPy or
        Dr.Jit (copied to the host). Passivity (|weight| <= 1) is checked.
        """
        w = _host(weights).astype(complex).reshape(-1)
        if cells is not None:
            ids = np.unique(np.asarray(cells).reshape(-1), return_inverse=True)[1].ravel()
            if len(ids) != len(self) or w.size != ids.max() + 1:
                raise InputError("with cells, give one weight per cell and one cell id per triangle")
            w = w[ids]
        if w.size != len(self):
            raise InputError(f"{w.size} weights for {len(self)} triangles")
        if not np.all(np.isfinite(w)) or np.any(np.abs(w) > 1 + 1e-6):
            raise InputError("weights must be finite with |weight| <= 1 (passive)")
        w = np.where(self.lit, w, 0.0)
        return dataclasses.replace(self, weights=w, target=w[:, None] * self.incident,
                                   reflection=w[:, None, None] * _I2, method=f"{self.method}+weights")

    def surface(self, *, max_reflection: float = 0.9999) -> Surface:
        """The ideal profile as a :class:`~lyceanem.Surface`: one equivalent tensor impedance per triangle.

        See :func:`equivalent_impedance`. Under the design illumination the
        engine's physical-optics operator reflects exactly ``reflection``.
        """
        return _surface(self, self.reflection, max_reflection)

    def scattered_pattern(self, grid: SphericalGrid, *, model: PatternModel = "aperture",
                          frequency: Optional[float] = None, scattering: int = 1,
                          engine="auto", precision=None, memory_limit=None,
                          solver: Optional[Solver] = None) -> FarfieldPattern:
        """The far field the ideal profile scatters; see :meth:`MetatomLayout.scattered_pattern`."""
        return _scattered_pattern(self, lambda f: self.reflection, grid, model, frequency,
                                  scattering, engine, precision, memory_limit, solver)

    def to_pyvista(self):
        """The mesh with cell data ``Amplitude``, ``Phase (deg)`` and ``Lit`` (needs PyVista)."""
        from .plotting import to_pyvista
        poly = to_pyvista(self.mesh)
        poly.cell_data["Amplitude"] = np.asarray(self.amplitude)
        poly.cell_data["Phase (deg)"] = np.asarray(self.phase_deg)
        poly.cell_data["Lit"] = np.asarray(self.lit, np.uint8)
        return poly


def holographic_beamforming(surface: TriangleMesh | Surface, illumination: PlaneWave | Antenna,
                            targets: Target | Sequence[Target], *, frequency: Optional[float] = None,
                            wavelength: Optional[float] = None,
                            excitation: Optional[Excitation] = None,
                            environment: Optional[Environment] = None, medium: Medium = FREE_SPACE,
                            method: Method = "holographic", amplitude: AmplitudeMode = "phase_only",
                            taper=None, dynamic_range_db: float = 30.0,
                            reference_axis: Sequence[float] = (1.0, 0.0, 0.0),
                            radiator: Radiator = "huygens", regularisation: float = 1e-3,
                            iterations: int = 50, scattering: int = 0, engine="auto",
                            precision=None, memory_limit=None,
                            solver: Optional[Solver] = None) -> HolographicProfile:
    """The amplitude and phase weights a surface needs to turn its illumination into a response.

    Parameters
    ----------
    surface : TriangleMesh (or a Surface, whose mesh is used). Each triangle
        is one cell of the hologram; its normal points into the lit side.
    illumination : :class:`PlaneWave`, or an :class:`~lyceanem.Antenna`
        (a feed) with ``excitation``. Its field at every triangle is the
        reference wave. The engine computes it with shadowing by the
        surface itself, by ``environment`` and by the feed's structure.
    targets : one or more :class:`Beam`, :class:`Focus` and (least squares
        only) :class:`Null`.
    frequency, wavelength : exactly one.
    environment : blockers and scatterers around the surface (they block
        the illumination and the equivalent aperture).
    method : ``"holographic"`` (default) or ``"least_squares"``.

        * ``"holographic"``: the object wave O of the beams and foci,
          superposed, divided by the reference wave R. Each beam is a plane
          wave leaving along its direction, each focus a converging
          spherical wave. Gamma = O R* / |R|^2 per triangle [Gabor 1948;
          Fong et al. 2010]. Polarisations are kept: with
          ``polarisation=None`` on every target the hologram is a scalar
          reflection, otherwise ``reflection`` holds the minimum-norm 2 x 2
          tensor that turns the incident tangential field into the target.
        * ``"least_squares"``: scalar (co-polar) weights w fitted to the
          far-field (or near-field) value of every target, nulls included.
          Every lit cell's reflected field is radiated through the engine
          to every target (shadowing by the surface and the scene
          included). The weights then solve a regularised weighted least
          squares, alternated with the amplitude constraint and with free
          beam phases [Gerchberg & Saxton 1972]. It starts from the
          holographic solution.

    amplitude : ``"phase_only"`` (default) or ``"free"``.

        * ``"phase_only"``: |Gamma| = 1, so the surface reflects everything
          and steers it by phase (a lossless reflectarray).
        * ``"free"``: amplitude and phase. The reflected field follows the
          object wave times ``taper``. It is scaled so that the strongest
          reflection is 1 (passive) over the triangles lit within
          ``dynamic_range_db`` of the peak; weaker triangles are clipped to
          |Gamma| = 1.

    taper : optional, with ``amplitude="free"`` only. (N,) values or a
        function of the (N, 3) centroids, the relative amplitude of the
        reflected field (a Taylor taper for low sidelobes, for example).
    reference_axis : sets u in every triangle (its tangential part); v = n x u.
    radiator : how a cell's reflected field radiates in the least-squares
        fit and the aperture model (see :class:`~lyceanem.Antenna`).
    regularisation, iterations : of the least-squares fit (relative
        Tikhonov parameter, number of alternating steps).
    scattering : scattering orders of the illumination run (feed
        illumination only): 1 adds the field the environment's scatterers
        reflect onto the surface.
    engine, precision, memory_limit, solver : as the model functions; give a
        :class:`~lyceanem.Solver` to reuse its ray-tracing structures.

    Returns
    -------
    HolographicProfile
        ``weights`` (amplitude and phase per triangle), ``reflection``
        (2 x 2), and methods to choose metatoms (``select``), build a
        Surface (``surface``) and compute the scattered pattern
        (``scattered_pattern``).
    """
    mesh = surface.mesh if isinstance(surface, Surface) else surface
    if not isinstance(mesh, TriangleMesh):
        raise InputError(f"surface must be a TriangleMesh or Surface; got {type(surface).__name__}")
    targets = (targets,) if isinstance(targets, (Beam, Focus, Null)) else tuple(targets)
    if not targets or any(not isinstance(t, (Beam, Focus, Null)) for t in targets):
        raise InputError("targets must be Beam, Focus or Null objects (at least one)")
    if not any(isinstance(t, (Beam, Focus)) for t in targets):
        raise InputError("give at least one Beam or Focus")
    V.check_literal("method", method, Method)
    V.check_literal("amplitude", amplitude, AmplitudeMode)
    V.check_literal("radiator", radiator, Radiator)
    if method == "holographic" and any(isinstance(t, Null) for t in targets):
        raise InputError("Null targets need method='least_squares'")
    if taper is not None and (amplitude != "free" or method != "holographic"):
        raise InputError("taper needs amplitude='free' and method='holographic'")
    if environment is not None and not isinstance(environment, Environment):
        raise InputError("environment must be an Environment")
    if isinstance(illumination, PlaneWave) and excitation is not None:
        raise InputError("excitation goes with an Antenna illumination, not a PlaneWave")
    if not dynamic_range_db > 0:
        raise InputError(f"dynamic_range_db must be positive; got {dynamic_range_db}")
    f, lam = V.frequency_and_wavelength(frequency, wavelength, medium.phase_velocity)
    k = 2 * math.pi / lam

    samples = mesh.samples()
    nrm = samples.normals
    u = _tangent_axes(nrm, np.asarray(reference_axis, float))
    v = np.cross(nrm, u)
    pos = samples.world_positions
    n = len(samples)

    with _solver(solver, engine, precision, memory_limit) as sv:
        ill = _illuminate(sv, mesh, samples, u, v, illumination, excitation, environment, medium,
                          f, scattering)
        e, ref, lit = ill["e"], ill["ref"], ill["lit"]
        W = _power_metric(ill["cos"], ill["plane"])
        emag = np.sqrt(np.real(_pdot(e, e, W)))          # power norms: see _power_metric
        rmag = np.abs(ref)
        good = lit & (rmag > 1e-9 * max(float(rmag.max()), 1e-300))
        q_co = np.where(good[:, None], e / np.where(good, ref, 1.0)[:, None], 0.0)

        o = _object_wave(targets, pos, u, v, k, q_co)
        omag = np.sqrt(np.real(_pdot(o, o, W)))
        o_ok = lit & (omag > 1e-12 * max(float(omag.max()), 1e-300))
        if amplitude == "phase_only":
            t = np.where(o_ok[:, None], emag[:, None] * o / np.maximum(omag, 1e-300)[:, None], 0.0)
        else:
            To = _taper_values(taper, pos, n)[:, None] * o
            tmag = np.sqrt(np.real(_pdot(To, To, W)))
            floor = float(emag.max()) * 10 ** (-float(dynamic_range_db) / 20)
            well = o_ok & (emag >= floor) & (tmag > 1e-12 * max(float(tmag.max()), 1e-300))
            if not well.any():
                raise InputError("no lit triangle carries the object wave; check the targets and taper")
            kappa = float(np.min(emag[well] / tmag[well]))
            t = kappa * To
            ratio = np.sqrt(np.real(_pdot(t, t, W))) / np.maximum(emag, 1e-300)
            over = ratio > 1.0
            t[over] /= ratio[over, None]
        t[~lit] = 0.0
        e2 = np.maximum(np.sum(np.abs(e) ** 2, axis=1), 1e-300)
        w = np.where(lit, np.sum(np.conj(e) * t, axis=1) / e2, 0.0)

        if method == "least_squares":
            env_b = _blockers(mesh, environment, illumination, include_surface=False)
            basis = e[:, :1] * u + e[:, 1:] * v
            dirs, pts = [], []
            for tg in targets:
                if isinstance(tg, Beam) or (isinstance(tg, Null) and tg.direction_deg is not None):
                    dirs.append(direction_vector(tg.direction_deg))
                else:
                    pts.append(np.asarray(tg.point, float).reshape(3))
            Fd, Ep = _cell_responses(sv, samples, basis, mesh, env_b, np.array(dirs).reshape(-1, 3),
                                     np.array(pts).reshape(-1, 3), f, lam, medium, radiator)
            rows, d, c, beam_rows = [], [], [], []
            idir = ipt = 0
            for tg in targets:
                if isinstance(tg, Beam) or (isinstance(tg, Null) and tg.direction_deg is not None):
                    resp, idir = Fd[:, idir], idir + 1
                    fallback = _direction_frame(tg.direction_deg)[1].astype(complex)
                else:
                    resp, ipt = Ep[:, ipt], ipt + 1
                    fallback = np.array([1.0, 0.0, 0.0], complex)
                if isinstance(tg, Null):
                    for pv in tg.vectors():
                        rows.append(resp @ np.conj(pv))
                        d.append(0.0)
                        c.append(tg.weight)
                        beam_rows.append(False)
                    continue
                pv = tg.vector()
                if pv is None:                           # the polarisation the hologram itself radiates
                    y = w @ resp
                    pv = y / np.linalg.norm(y) if np.linalg.norm(y) > 0 else fallback
                rows.append(resp @ np.conj(pv))
                d.append(complex(tg.amplitude))
                c.append(1.0)
                beam_rows.append(True)
            A = np.array(rows)
            d = np.array(d, complex)
            beam_rows = np.array(beam_rows)
            y0 = A @ w
            scale = np.max(np.abs(y0[beam_rows])) / max(np.max(np.abs(d[beam_rows])), 1e-300)
            d[beam_rows] *= scale if scale > 0 else 1.0
            w = _least_squares(A, d, np.array(c, float), w, lit, amplitude == "phase_only",
                               float(regularisation), iterations, beam_rows)
            if amplitude == "free":
                w = w / max(float(np.max(np.abs(w[lit]))), 1e-300)
            t = w[:, None] * e
            copol = True
        else:
            copol = all(tg.vector() is None for tg in targets)

        if copol:
            R = w[:, None, None] * _I2
        else:
            # minimum-norm reflection in the power norm: R = t e^H W / (e^H W e), so that
            # ||Z_w^-1/2 R Z_w^1/2|| = |t|_W / |e|_W <= 1 and the surface stays passive
            We = np.einsum("nab,nb->na", W, e)
            R = t[:, :, None] * np.conj(We)[:, None, :] / np.maximum(emag ** 2, 1e-300)[:, None, None]
        R[~lit] = 0.0

    return HolographicProfile(mesh, samples, u, v, f, lam, e, ill["cos"], ill["plane"], lit, t, R, w,
                              illumination, excitation, environment, medium, targets, method,
                              amplitude, radiator, scattering)


# ----------------------------------------------------------------------------
# Choosing metatoms
# ----------------------------------------------------------------------------
@dataclass(frozen=True, eq=False)
class MetatomLayout:
    """A metatom on every triangle: the realisation of a :class:`HolographicProfile` with a library.

    Attributes
    ----------
    profile : HolographicProfile
    library : MetatomLibrary
    index : (N,) the atom on each triangle (into ``library``)
    cells : (N,) unit-cell id of each triangle, or None (one cell per triangle)
    reference : the common complex factor alpha the hologram was matched
        with (reflected field ~ alpha x target)
    reflection : (N, 2, 2) realised reflection of each triangle, in its (u, v)
    metric : how closeness was measured
    info : None, or for a layout from :func:`optimise_quantised_weights` a
        dict with the objective before and after, its value after every
        sweep, and whether the search converged
    """

    profile: HolographicProfile
    library: MetatomLibrary
    index: np.ndarray
    cells: Optional[np.ndarray]
    reference: complex
    reflection: np.ndarray
    metric: str
    info: Optional[dict] = None

    def __post_init__(self) -> None:
        for name in ("index", "reflection"):
            object.__setattr__(self, name, _readonly(np.array(getattr(self, name))))
        if self.cells is not None:
            object.__setattr__(self, "cells", _readonly(np.array(self.cells)))

    def __len__(self) -> int:
        return len(self.index)

    def __repr__(self) -> str:
        return (f"MetatomLayout({len(self)} triangles, {int(np.count_nonzero(self.counts))} of "
                f"{len(self.library)} atoms used, fidelity {self.fidelity:.3f})")

    @property
    def names(self) -> tuple:
        """Name of the atom on each triangle."""
        return tuple(self.library.names[i] for i in self.index)

    @property
    def counts(self) -> np.ndarray:
        """How many triangles carry each atom, (K,)."""
        return np.bincount(self.index, minlength=len(self.library))

    @property
    def realised_weights(self) -> np.ndarray:
        """The co-polar reflection each triangle now has, (N,): compare with ``profile.weights``."""
        e = self.profile.incident
        eh = e / np.maximum(np.linalg.norm(e, axis=1), 1e-300)[:, None]
        g = np.einsum("na,nab,nb->n", np.conj(eh), self.reflection, eh)
        return np.where(self.profile.lit, g, 0.0)

    def _fields(self):
        p = self.profile
        F = np.einsum("nab,nb->na", self.reflection, p.incident)
        return F, p.target, p.samples.areas * p.lit, _power_metric(p.cos_theta, p.plane)

    @property
    def fidelity(self) -> float:
        """Normalised correlation of realised and required reflected fields, in [0, 1].

        rho = |sum A t^H W F|^2 / (sum A t^H W t sum A F^H W F) over lit
        triangles, with t the target, F the realised field, A the area and
        W the local power metric (identity at normal incidence). For a
        planar aperture this is the fraction of the realised reflected
        power that goes into the intended pattern (Parseval). Ideal b-bit
        phase quantisation gives about sinc^2(pi / 2^b): 0.405, 0.811 and
        0.950 for 1, 2 and 3 bits [Mailloux 2017].
        """
        F, t, A, W = self._fields()
        num = abs(np.sum(A * _pdot(t, F, W))) ** 2
        den = np.sum(A * np.real(_pdot(t, t, W))) * np.sum(A * np.real(_pdot(F, F, W)))
        return float(num / den) if den > 0 else 0.0

    @property
    def quantisation_loss_db(self) -> float:
        """10 log10(fidelity): the gain lost to the library's finite set of states."""
        return float(10 * np.log10(max(self.fidelity, 1e-300)))

    @property
    def phase_error_deg(self) -> np.ndarray:
        """Realised minus required co-polar phase, wrapped to [-180, 180], (N,); NaN where nothing is required."""
        req = self.reference * self.profile.weights
        ok = self.profile.lit & (np.abs(req) > 0)
        d = np.angle(self.realised_weights * np.conj(np.where(ok, req, 1.0)))
        return np.where(ok, np.degrees(d), np.nan)

    @property
    def rms_phase_error_deg(self) -> float:
        """RMS of ``phase_error_deg`` weighted by area and incident power."""
        d = self.phase_error_deg
        ok = np.isfinite(d)
        p = self.profile
        wgt = p.samples.areas * np.real(_pdot(p.incident, p.incident, _power_metric(p.cos_theta, p.plane)))
        return float(np.sqrt(np.sum(wgt[ok] * d[ok] ** 2) / max(np.sum(wgt[ok]), 1e-300)))

    def reflection_at(self, frequency: float) -> np.ndarray:
        """The realised reflection (N, 2, 2) at another frequency, from the library's data.

        The incidence angles are those of the design (same geometry).
        """
        p = self.profile
        return self.library._in_cells(frequency, p.cos_theta, p.plane, index=self.index)

    def surface(self, *, frequency: Optional[float] = None, max_reflection: float = 0.9999) -> Surface:
        """The layout as a :class:`~lyceanem.Surface` with one equivalent tensor impedance per triangle.

        Each triangle gets the impedance that reproduces its atom's
        reflection at the triangle's design angle and plane of incidence
        (:func:`equivalent_impedance`). Under the design illumination the
        engine's physical-optics operator then reflects exactly the atom's
        values. At other angles it follows the impedance model, the
        Leontovich angle dependence. Use it with any scattering model:
        :func:`~lyceanem.multistatic_rcs`, :func:`~lyceanem.monostatic_rcs`,
        or :func:`~lyceanem.farfield` with ``scattering >= 1``.

        frequency : evaluate the atoms at another frequency of the library
            (bandwidth studies); default the design frequency.
        """
        R = self.reflection if frequency is None else self.reflection_at(frequency)
        return _surface(self.profile, R, max_reflection)

    def scattered_pattern(self, grid: SphericalGrid, *, model: PatternModel = "aperture",
                          frequency: Optional[float] = None, scattering: int = 1,
                          engine="auto", precision=None, memory_limit=None,
                          solver: Optional[Solver] = None) -> FarfieldPattern:
        """The far field the surface scatters under its design illumination.

        model : ``"aperture"`` (default) or ``"physical_optics"``.

            * ``"aperture"``: the equivalent phased aperture. Each lit
              triangle radiates its reflected tangential field (realised
              reflection times incident field) as a source of the profile's
              ``radiator``, shadowed by the surface, the scene and the
              feed's structure. This is the reflectarray aperture-field
              method [Huang & Encinar 2008] and is fast.
            * ``"physical_optics"``: the engine's scattering of
              :meth:`surface` under the same illumination. For a plane wave
              that is :func:`~lyceanem.multistatic_rcs`; for a feed,
              :func:`~lyceanem.farfield` with ``scattering`` orders and
              ``line_of_sight=False``, so the feed's direct radiation is
              left out.

        frequency : another frequency (the illumination is recomputed there
            and the atoms read from the library); default the design frequency.

        Returns a :class:`~lyceanem.FarfieldPattern` in volts (E = F
        exp(-jkr) / r), with the plane wave's amplitude or the feed's
        excitation.
        """
        return _scattered_pattern(self.profile, lambda f: (self.reflection if f is None
                                                           else self.reflection_at(f)),
                                  grid, model, frequency, scattering, engine, precision,
                                  memory_limit, solver)

    def to_pyvista(self):
        """The mesh with cell data ``Metatom``, ``Phase error (deg)`` and the profile's (needs PyVista)."""
        poly = self.profile.to_pyvista()
        poly.cell_data["Metatom"] = np.asarray(self.index)
        poly.cell_data["Realised phase (deg)"] = np.degrees(np.angle(self.realised_weights))
        poly.cell_data["Phase error (deg)"] = np.nan_to_num(self.phase_error_deg)
        if self.cells is not None:
            poly.cell_data["Cell"] = np.asarray(self.cells)
        return poly


def unit_cells(mesh: TriangleMesh, pitch: float, *, origin: Optional[Sequence[float]] = None) -> np.ndarray:
    """An id per triangle that groups a mesh's triangles into unit cells about ``pitch`` across.

    Triangles whose centroids fall in the same cube of edge ``pitch``
    (measured from ``origin``, by default the corner of the mesh's bounding
    box) and whose normals lie in the same octant share an id, as in
    :meth:`~lyceanem.PointSet.coarsened`. On a plate in a coordinate plane
    these are the squares of a lattice. Pass the ids to
    :func:`select_metatoms` as ``cells`` so that each unit cell holds one atom.
    """
    if not (np.isfinite(pitch) and pitch > 0):
        raise InputError(f"pitch must be positive; got {pitch}")
    o = mesh.vertices.min(axis=0) if origin is None else np.asarray(origin, float).reshape(3)
    cell = np.floor((mesh.centroids - o) / float(pitch) + 1e-9).astype(np.int64)
    octant = (mesh.normals > 1e-9).astype(np.int64) @ np.array([1, 2, 4])
    _, ids = np.unique(np.column_stack([cell, octant]), axis=0, return_inverse=True)
    return ids.ravel()


def select_metatoms(profile: HolographicProfile, library: MetatomLibrary, *, metric: Metric = "field",
                    cells=None, optimise_reference: bool = True, n_reference: int = 36,
                    iterations: int = 10, max_elements: int = 1 << 22) -> MetatomLayout:
    """The metatom closest to the required reflection on every triangle (or unit cell).

    Parameters
    ----------
    profile : from :func:`holographic_beamforming`.
    library : :class:`MetatomLibrary`. Its data is read at the profile's
        frequency and, for angle-dependent atoms, at each triangle's angle
        and plane of incidence.
    metric : how closeness is measured, per triangle, then summed over the
        triangles of a cell weighted by area A:

        * ``"field"`` (default): A |R_k e - alpha t|_W^2, the error in the
          reflected tangential field, measured in the local power norm W
          (the plain norm at normal incidence). It is weighted by the
          illumination, counts cross-polarisation, and sees only the
          polarisation that is actually incident.
        * ``"reflection"``: A |g_k - alpha Gamma|^2 with g_k the atom's
          co-polar reflection for the incident polarisation: closest in
          the complex reflection plane, whatever the illumination level.
        * ``"phase"``: A |e|^2 wrap(arg g_k - arg(alpha Gamma))^2, the
          phase alone, for phase-only libraries and designs.

    cells : optional (N,) integer id per triangle (see :func:`unit_cells`);
        all triangles of a cell get the same atom, the one with the least
        summed error.
    optimise_reference : the hologram's common phase and scale alpha are
        free (they do not change the pattern). If True (default), alpha
        starts at the best of ``n_reference`` phases (at the library's
        largest reflection amplitude) and is then refined by alternating
        between choosing atoms and the least-squares alpha for that choice
        [Lloyd 1982] for up to ``iterations`` steps. If False, alpha = 1.
    max_elements : working-set size (triangles x atoms) per chunk.

    Triangles the illumination does not reach have no requirement. They get
    the atom with the weakest co-polar reflection (the first on ties).

    Tunable resonant elements, whose reachable reflections lie on a curve
    (Lorentzian-constrained, as in dynamic metasurface antennas [Smith et
    al. 2017]), are handled the same way: tabulate the reachable states as
    a library.

    Returns
    -------
    MetatomLayout
    """
    if not isinstance(profile, HolographicProfile):
        raise InputError("profile must be a HolographicProfile (from holographic_beamforming)")
    if not isinstance(library, MetatomLibrary):
        raise InputError("library must be a MetatomLibrary")
    V.check_literal("metric", metric, Metric)
    n, Kn = len(profile), len(library)
    f = profile.frequency
    library._at_frequency(f)                                    # range check up front
    if cells is None:
        gid = np.arange(n)
    else:
        cells = np.asarray(cells).reshape(-1)
        if cells.shape != (n,):
            raise InputError(f"cells must have one id per triangle ({n}); got {cells.shape}")
        _, gid = np.unique(cells, return_inverse=True)
        gid = gid.ravel()
    order = np.argsort(gid, kind="stable")
    gs = gid[order]
    starts = np.flatnonzero(np.r_[True, gs[1:] != gs[:-1]])     # first sorted triangle of each group
    n_groups = len(starts)
    bounds = np.r_[starts, n]

    e = profile.incident[order]
    t = profile.target[order]
    gam = profile.weights[order]
    lit = profile.lit[order]
    A = profile.samples.areas[order]
    cos = profile.cos_theta[order]
    plane = profile.plane[order]
    W = _power_metric(cos, plane)
    emag = np.linalg.norm(e, axis=1)
    ep2 = np.real(_pdot(e, e, W))                                        # incident power norm^2
    ehat = np.where(lit[:, None], e / np.maximum(emag, 1e-300)[:, None], np.array([1.0, 0.0]))
    pw = float(np.sum(A * ep2) / max(np.sum(A * lit), 1e-300))           # its mean over the lit area
    eps = 1e-9 * max(pw, 1e-300)

    # chunks of whole groups, about max_elements / K triangles each
    per = max(1, int(max_elements) // max(Kn, 1))
    chunks, g0 = [], 0
    while g0 < n_groups:
        g1 = int(np.searchsorted(bounds, bounds[g0] + per, side="right")) - 1
        g1 = max(g1, g0 + 1)
        g1 = min(g1, n_groups)
        chunks.append((g0, g1))
        g0 = g1

    def terms(g0, g1):
        lo, hi = bounds[g0], bounds[g1]
        sl = slice(lo, hi)
        R = library._in_cells(f, cos[sl], plane[sl])                       # (1|m, K, 2, 2)
        g = np.einsum("na,nkab,nb->nk", np.conj(ehat[sl]), np.broadcast_to(R, (hi - lo,) + R.shape[1:]),
                      ehat[sl])
        loc = bounds[g0:g1] - lo
        if metric == "phase":
            wgt = A[sl] * ep2[sl]
            gu = g / np.maximum(np.abs(g), 1e-300)
            tu = gam[sl] / np.maximum(np.abs(gam[sl]), 1e-300)
            return {"kind": "phase", "gu": gu, "tu": tu, "w": wgt, "loc": loc,
                    "weak": A[sl, None] * np.abs(g) ** 2}
        if metric == "field":
            F = np.einsum("nkab,nb->nka", np.broadcast_to(R, (hi - lo,) + R.shape[1:]), e[sl])
            Ws = W[sl]
            a = A[sl, None] * np.real(np.einsum("nka,nab,nkb->nk", np.conj(F), Ws, F))
            b = A[sl, None] * _pdot(t[sl], F, Ws)
            c = A[sl] * np.real(_pdot(t[sl], t[sl], Ws))
            a = a + eps * A[sl, None] * np.abs(g) ** 2
            b = b + eps * A[sl, None] * np.conj(gam[sl])[:, None] * g
            c = c + eps * A[sl] * np.abs(gam[sl]) ** 2
        else:
            a = A[sl, None] * np.abs(g) ** 2
            b = A[sl, None] * np.conj(gam[sl])[:, None] * g
            c = A[sl] * np.abs(gam[sl]) ** 2
        red = lambda x: np.add.reduceat(x, loc, axis=0)               # noqa: E731
        return {"kind": "quad", "a": red(a), "b": red(b), "c": red(c)}

    def errors(T, alpha):
        if T["kind"] == "quad":
            return T["a"] - 2 * np.real(np.conj(alpha) * T["b"]) + abs(alpha) ** 2 * T["c"][:, None]
        au = alpha / abs(alpha) if alpha != 0 else 1.0
        d = np.angle(T["gu"] * np.conj(au * T["tu"])[:, None])
        per_cell = T["w"][:, None] * d ** 2 + 1e-9 * T["weak"]
        return np.add.reduceat(per_cell, T["loc"], axis=0)

    def numerator(T, k_best, g0, g1):
        """Sum over groups of the alpha-update terms for the chosen atoms."""
        if T["kind"] == "quad":
            rows = np.arange(g1 - g0)
            return T["b"][rows, k_best].sum(), T["c"].sum()
        idx = np.repeat(k_best, np.diff(bounds[g0:g1 + 1]))
        rows = np.arange(len(idx))
        z = T["w"] * T["gu"][rows, idx] * np.conj(T["tu"])
        return z.sum(), 0.0

    cache = [terms(*ch) for ch in chunks] if len(chunks) == 1 else None
    get = (lambda i: cache[i]) if cache is not None else (lambda i: terms(*chunks[i]))

    if optimise_reference:
        amp0 = float(np.max(np.abs(np.einsum("kaa->k", library.at(f)) / 2)))
        amp0 = amp0 if amp0 > 1e-6 else 1.0
        cands = amp0 * np.exp(2j * np.pi * np.arange(max(1, int(n_reference))) / max(1, int(n_reference)))
        total = np.zeros(len(cands))
        for i in range(len(chunks)):
            T = get(i)
            for j, al in enumerate(cands):
                total[j] += errors(T, al).min(axis=1).sum()
        alpha = complex(cands[int(np.argmin(total))])
    else:
        alpha = 1.0 + 0j

    best = np.zeros(n_groups, np.int64)
    for it in range(max(1, int(iterations)) + 1 if optimise_reference else 1):
        num, den = 0j, 0.0
        new = np.zeros(n_groups, np.int64)
        for i, (g0, g1) in enumerate(chunks):
            T = get(i)
            kb = np.argmin(errors(T, alpha), axis=1)
            new[g0:g1] = kb
            a_, b_ = numerator(T, kb, g0, g1)
            num, den = num + a_, den + b_
        converged = it > 0 and np.array_equal(new, best)
        best = new
        if not optimise_reference or converged:
            break
        if metric == "phase":
            if abs(num) > 0:
                alpha = abs(alpha) * num / abs(num)
        elif den > 0 and abs(num) > 0:
            alpha = complex(num / den)

    index_sorted = np.repeat(best, np.diff(bounds))
    index = np.empty(n, np.int64)
    index[order] = index_sorted
    Rsel = library._in_cells(f, profile.cos_theta, profile.plane, index=index)
    return MetatomLayout(profile, library, index, None if cells is None else cells, complex(alpha),
                         Rsel, metric)


# ----------------------------------------------------------------------------
# Optimised selection of quantised weights
# ----------------------------------------------------------------------------
def _weight_library(library, phase_range_deg, amplitude_range, bits, phase_levels,
                    amplitude_levels) -> MetatomLibrary:
    """The allowed states: a library, an array of weights, or a quantised phase and amplitude grid."""
    grid_given = any(x is not None for x in (phase_range_deg, amplitude_range, bits, phase_levels,
                                             amplitude_levels))
    if library is not None:
        if grid_given:
            raise InputError("give a library of weights, or a phase and amplitude range with a "
                             "quantisation level, not both")
        if isinstance(library, MetatomLibrary):
            return library
        w = np.asarray(library, complex)
        if w.ndim != 1 and not (w.ndim == 3 and w.shape[1:] == (2, 2)):
            raise InputError("a library given as an array must be (K,) complex weights or (K, 2, 2) "
                             f"reflections; got shape {w.shape}")
        return MetatomLibrary(w)
    if bits is None and phase_levels is None:
        raise InputError("give a library of weights, or a quantisation level (bits or phase_levels) "
                         "for the phase and amplitude range")
    return MetatomLibrary.quantised((0.0, 360.0) if phase_range_deg is None else phase_range_deg,
                                    (1.0, 1.0) if amplitude_range is None else amplitude_range,
                                    bits=bits, phase_levels=phase_levels,
                                    amplitude_levels=1 if amplitude_levels is None else amplitude_levels)


def _direction_targets(values, what: str) -> list:
    """[(azimuth, elevation, weight), ...] from one (az, el[, weight]) or a sequence or array of them."""
    def one(v):
        a = np.asarray(v, float).reshape(-1)
        if a.size not in (2, 3) or not np.all(np.isfinite(a)):
            raise InputError(f"each of {what} must be (azimuth, elevation) or (azimuth, elevation, weight) "
                             f"in degrees; got {v!r}")
        w = float(a[2]) if a.size == 3 else 1.0
        if not w > 0:
            raise InputError(f"the weight of each of {what} must be positive; got {w}")
        _direction_frame(a[:2], what)
        return float(a[0]), float(a[1]), w

    try:
        items = list(values)
    except TypeError:
        raise InputError(f"{what} must be a list of (azimuth, elevation[, weight]); got {values!r}") from None
    if not items:
        raise InputError(f"{what} is empty")
    if np.ndim(items[0]) == 0:                          # a single (az, el[, weight])
        return [one(items)]
    return [one(v) for v in items]


def _pattern_target(pattern, weight):
    """(grid, level (D,) linear field magnitude, weight (D,)) of a target map.

    ``pattern`` is a FarfieldPattern (its field magnitude) or (grid, level_db).
    The quadrature weight of every sample is its solid angle; a pole row,
    which the trapezoid rule gives none, gets the cap it stands for, so a
    beam wanted exactly at the pole still counts.
    """
    if isinstance(pattern, FarfieldPattern):
        grid = pattern.grid
        level = np.sqrt(np.abs(pattern.e_theta) ** 2 + np.abs(pattern.e_phi) ** 2)
    else:
        if not (isinstance(pattern, (tuple, list)) and len(pattern) == 2 and isinstance(pattern[0], SphericalGrid)):
            raise InputError("pattern must be a FarfieldPattern or (SphericalGrid, level_db)")
        grid = pattern[0]
        db = np.asarray(pattern[1], float)
        if db.shape != grid.shape or np.any(np.isnan(db)) or np.any(db == np.inf):
            raise InputError(f"the target map must have the grid's shape {grid.shape} (elevation, azimuth) "
                             f"in dB, without NaN; got shape {db.shape}")
        level = 10.0 ** (db / 20.0)
    if grid.radius is not None:
        raise InputError("the target map must be on a far-field grid (radius=None)")
    if not np.all(np.isfinite(level)) or not level.max() > 0:
        raise InputError("the target map must be finite and not zero everywhere")
    wa = _trapezoid_weights(np.radians(grid.az_deg))
    el = np.radians(grid.el_deg)
    we = _trapezoid_weights(el) * np.cos(el)
    for i in (0, len(el) - 1):                           # pole rows: the cap out to half a step
        if abs(abs(grid.el_deg[i]) - 90.0) < 1e-9:
            step = abs(el[i] - el[i - 1 if i else 1]) if len(el) > 1 else 0.0
            we[i] = 1.0 - np.cos(step / 2.0) if step > 0 else 1.0
    quad = we[:, None] * wa[None, :]
    if weight is None:
        w = np.ones(grid.shape)
    else:
        w = np.asarray(weight, float)
        if w.shape != grid.shape or not np.all(np.isfinite(w)) or np.any(w < 0) or not w.max() > 0:
            raise InputError(f"pattern_weight must have the grid's shape {grid.shape}, be non-negative "
                             "and not zero everywhere")
    return grid, level.ravel(), (w * quad).ravel()


def _target_terms(profile: "HolographicProfile", sv: Solver, model: str, cells, peaks, nulls):
    """Operators at the targets, a row per field component of interest, and the objective's terms.

    Peaks and nulls each come from the lists given, or else from the
    profile's own targets. Returns (operators, rows, terms): rows[b] =
    (coefficients (R_b, C), output index (R_b,)) for operator b, and terms
    over all rows together:

    * ``peak`` (P, R) 0/1: the rows of each peak; its field magnitude is the
      root of the summed row powers;
    * ``d`` (P,): the level each peak should reach, ``wp`` (P,) its weight;
    * ``null`` (Q, R) 0/1 and ``wq`` (Q,): rows and weight of each null.

    A beam or focus of the profile is one row: the field projected on the
    target's polarisation, or on the one the ideal profile radiates there;
    its level is what the ideal profile reaches. A peak from a list is both
    field components at its direction; its level is an equal share of the
    most the lit surface could send there, sum over cells of \\|a_g\\| divided
    by root(number of peaks), with a_g the cell's field for unit reflection.
    A null from a list is both components; one of the profile's follows its
    ``Null.vectors()``.
    """
    user_peaks = None if peaks is None else _direction_targets(peaks, "peaks")
    user_nulls = None if nulls is None else _direction_targets(nulls, "nulls")
    entries = []                                         # (is direction, position, kind, target, weight)
    if user_peaks is None:
        entries += [(isinstance(t, Beam), t.direction_deg if isinstance(t, Beam) else t.point, "peak", t, 1.0)
                    for t in profile.targets if isinstance(t, (Beam, Focus))]
    else:
        entries += [(True, (az, el), "peak", None, w) for az, el, w in user_peaks]
    if user_nulls is None:
        entries += [(t.direction_deg is not None, t.direction_deg if t.direction_deg is not None else t.point,
                     "null", t, float(t.weight)) for t in profile.targets if isinstance(t, Null)]
    else:
        entries += [(True, (az, el), "null", None, w) for az, el, w in user_nulls]
    n_user_peaks = 0 if user_peaks is None else len(user_peaks)

    ops, rows, groups = [], [], []                        # groups: (kind, global rows, level, weight)
    offset = 0
    for is_dir in (True, False):
        group = [e for e in entries if e[0] == is_dir]
        if not group:
            continue
        pos = np.array([np.asarray(e[1], float).reshape(-1) for e in group])
        op = (profile.operator(pos, model=model, cells=cells, solver=sv) if is_dir
              else profile.operator(points=pos, model=model, cells=cells, solver=sv))
        ideal = np.stack(op.field(np.array(profile.target)), axis=-1)            # (D, C)
        eye = np.eye(op.n_comp, dtype=complex)
        coef, out = [], []
        for d, (_, where, kind, tg, w) in enumerate(group):
            if is_dir:
                _, th, ph = _direction_frame(where)
                to_comp = lambda pv: np.array([np.conj(pv) @ th, np.conj(pv) @ ph])    # noqa: E731
            else:
                to_comp = lambda pv: np.conj(pv)                                       # noqa: E731
            first = offset + len(coef)
            level = 0.0
            if tg is None:                               # from a list: both components
                mine = list(eye)
                if kind == "peak":
                    a = np.einsum("cna,na->cn", op.G[d], op.incident)
                    per_cell = np.stack([np.bincount(op.cell_of, weights=a[c].real, minlength=op.n_parameters)
                                         + 1j * np.bincount(op.cell_of, weights=a[c].imag,
                                                            minlength=op.n_parameters)
                                         for c in range(op.n_comp)])
                    level = float(np.sum(np.linalg.norm(per_cell, axis=0))) / math.sqrt(n_user_peaks)
            elif isinstance(tg, Null):
                mine = [to_comp(pv) for pv in tg.vectors()]
            else:
                pv = tg.vector()
                if pv is None:
                    nrm = np.linalg.norm(ideal[d])
                    mine = [np.conj(ideal[d]) / nrm if nrm > 0 else eye[0]]
                else:
                    mine = [to_comp(pv)]
                level = float(abs(mine[0] @ ideal[d]))
            coef += mine
            out += [d] * len(mine)
            groups.append((kind, np.arange(first, first + len(mine)), level, w))
        ops.append(op)
        rows.append((np.array(coef, complex), np.array(out)))
        offset += len(coef)

    def membership(kind):
        sel = [g for g in groups if g[0] == kind]
        m = np.zeros((len(sel), offset))
        for i, g in enumerate(sel):
            m[i, g[1]] = 1.0
        return m, np.array([g[2] for g in sel], float), np.array([g[3] for g in sel], float)

    peak, d, wp = membership("peak")
    null, _, wq = membership("null")
    return ops, rows, {"peak": peak, "d": d, "wp": wp, "null": null, "wq": wq}


def _cell_contributions(A: np.ndarray, RE: np.ndarray, bounds: np.ndarray, max_elements: int):
    """get(g) -> (K, R): what cell g adds to every row for each of its K possible states.

    A : (R, N, 2) rows against each (cell-sorted) triangle's reflected field;
    RE : (N, K, 2) the reflected field of each state on each triangle. The
    table (cells, K, R) is filled once when it fits in ``max_elements``
    complex numbers; otherwise each cell's part is computed when visited.
    """
    n_cells, K, R = len(bounds) - 1, RE.shape[1], A.shape[0]

    def block(lo, hi):                                   # (hi - lo triangles, K, R)
        return np.einsum("rna,nka->nkr", A[:, lo:hi], RE[lo:hi], optimize=True)

    if n_cells * K * R > max_elements:
        return lambda g: block(bounds[g], bounds[g + 1]).sum(axis=0)
    table = np.empty((n_cells, K, R), complex)
    per = max(1, int(max_elements) // max(K * R, 1))    # triangles per chunk, whole cells
    g0 = 0
    while g0 < n_cells:
        g1 = max(int(np.searchsorted(bounds, bounds[g0] + per, side="right")) - 1, g0 + 1)
        g1 = min(g1, n_cells)
        lo = bounds[g0]
        table[g0:g1] = np.add.reduceat(block(lo, bounds[g1]), bounds[g0:g1] - lo, axis=0)
        g0 = g1
    return lambda g: table[g]


def _coordinate_descent(get, y0: np.ndarray, atoms: np.ndarray, active: np.ndarray, objective,
                        sweeps: int, rng, tolerance: float):
    """Exact coordinate descent over one cell's state at a time [Wu & Zhang 2020].

    The rows are affine in the states, y = y0 + sum_g T_g[k_g], so trying all
    K states of cell g costs one (K, R) addition: y - T_g[k_g] + T_g. A state
    is changed only when the objective falls, so the objective never rises
    and the search stops at a selection no single change improves. Cells are
    visited in a new random order every sweep; y is recomputed from scratch
    after each sweep so rounding does not accumulate.
    """
    def total(sel):
        y = y0.copy()
        for g in active:
            y += get(g)[sel[g]]
        return y

    atoms = atoms.copy()
    y = total(atoms)
    J = float(objective(y))
    history, changes, converged = [J], 0, False
    for _ in range(max(1, int(sweeps))):
        changed = 0
        for g in rng.permutation(active):
            T = get(g)
            cand = (y - T[atoms[g]])[None, :] + T
            Jk = np.asarray(objective(cand), float)
            k = int(np.argmin(Jk))
            if k != atoms[g] and Jk[k] < J - tolerance * max(abs(J), 1e-300):
                atoms[g], y, J = k, cand[k], float(Jk[k])
                changed += 1
        y = total(atoms)
        J = float(objective(y))
        history.append(J)
        changes += changed
        if changed == 0:
            converged = True
            break
    return atoms, J, {"history": history, "sweeps": len(history) - 1, "changes": changes,
                      "converged": converged}


def optimise_quantised_weights(profile: HolographicProfile, library=None, *, peaks=None, nulls=None,
                               pattern=None, pattern_weight=None, phase_range_deg=None,
                               amplitude_range=None, bits: Optional[int] = None,
                               phase_levels: Optional[int] = None, amplitude_levels: Optional[int] = None,
                               cells=None, objective="match", operator=None,
                               model: PatternModel = "aperture", start="nearest", sweeps: int = 50,
                               restarts: int = 0, seed: int = 0, tolerance: float = 1e-12,
                               max_elements: int = 1 << 25, engine="auto", precision=None,
                               memory_limit=None, solver: Optional[Solver] = None) -> MetatomLayout:
    """The quantised weight on every cell that gives the best far-field pattern, from a set of allowed weights.

    :func:`select_metatoms` rounds every cell to its nearest state. That is
    the best single-cell choice, but the pattern is a sum over all cells, so
    the rounding errors can be traded against each other: a null that
    rounding fills in, or the gain a restricted phase range loses, can
    largely be won back. This function optimises the pattern itself over the
    selection.

    What the pattern should be is given by target peaks, target nulls, or a
    full target map; with none of them, by the profile's own targets.

    Parameters
    ----------
    profile : from :func:`holographic_beamforming`: the surface, its
        illumination and the ideal, continuous weights the search starts from.
    library : the allowed weights, as a :class:`MetatomLibrary` (measured or
        simulated atoms, amplitude tied to phase as the hardware has it) or
        an array of (K,) complex reflection weights. Or leave it out and
        describe a quantised grid:
    phase_range_deg, amplitude_range : (low, high) of the phase in degrees
        (default the full circle) and of the amplitude (default 1), with
    bits or phase_levels : the phase quantisation (2**bits levels), and
    amplitude_levels : the number of amplitude levels (default 1), as
        :meth:`MetatomLibrary.quantised`.
    peaks : target peaks of the far-field pattern: a list of
        ``(azimuth, elevation)`` or ``(azimuth, elevation, weight)`` in
        degrees (or an (n, 2) or (n, 3) array). The weight is the peak's
        importance (default 1): when the states cannot give every peak its
        level, peaks with more weight are kept closer to theirs. Every peak
        is asked for the same share of the power, whatever its weight.
        Without ``peaks``, the profile's own beams and foci are the peaks.
    nulls : target nulls, in the same form; the weight says how much power
        left at the null costs (default 1; see ``objective``). Without
        ``nulls``, the profile's own nulls (if it has any) are kept.
    pattern : a full target map of the far-field pattern, instead of peaks
        and nulls: ``(grid, level_db)`` with a :class:`~lyceanem.SphericalGrid`
        and the wanted level at every direction, shape ``grid.shape``
        (elevation, azimuth), in dB; or a :class:`~lyceanem.FarfieldPattern`,
        whose field magnitude is the target. Only the shape of the map
        counts: its level is set so that it carries the power the ideal
        profile radiates over the grid.
    pattern_weight : optional importance of every direction of the map,
        shape ``grid.shape``, non-negative (default 1). Each sample also
        counts by the solid angle it stands for.
    cells : optional (N,) unit-cell id per triangle (:func:`unit_cells`);
        each cell holds one weight.
    objective : what to minimise, through a :class:`ScatteringOperator` (the
        engine's fields, blocking included). With \\|F\\| the field magnitude
        at a target and d the level asked of it:

        * ``"match"`` (default). For peaks and nulls,
          [sum over peaks of w (\\|F\\| - d)^2 + sum over nulls of
          w \\|F\\|^2] / sum over peaks of w d^2. A null left at the level of
          a peak costs as much as a peak of the same weight missing
          altogether; a weight of 100 makes a null 20 dB down cost that
          much. For a map, sum of w (\\|F\\| - d)^2 / sum of w d^2 over its
          directions. 0 means every target is met.
        * ``"power"`` (peaks and nulls only): [- sum over peaks of
          w \\|F\\|^2 + sum over nulls of w \\|F\\|^2] / sum of w d^2: the most
          weighted power into the peaks, whatever their balance.
        * a function ``f(fields) -> value``, with ``operator``: any real
          objective of the operator's fields. ``fields`` is a complex array
          (..., n_out, n_comp); f must work on the leading axes (it is
          called with all K candidates of a cell at once). With several
          operators, ``fields`` is a tuple of such arrays, one per operator.

        The level d of a beam or focus of the profile is what the ideal
        profile reaches there, in the polarisation the target names (or the
        one the ideal profile radiates). The level of a peak from ``peaks``
        is an equal share of the most the lit surface could send to that
        direction, in any polarisation.
    operator : a :class:`ScatteringOperator`, or a sequence of them, for a
        function as objective: a sidelobe region, or several radar looks
        (:func:`scattering_operator`, one per look). Each operator applies
        the library at its own illumination and angle of incidence. They
        must be for this profile's mesh and share their ``cells``.
    model : ``"aperture"`` (default) or ``"physical_optics"``, for the
        operators this function builds itself.
    start : where the search starts. ``"nearest"`` (default) is
        :func:`select_metatoms`; or a :class:`MetatomLayout`, or atom indices
        per triangle or per cell (cells in the order of their sorted ids).
        The argmax of logits optimised with Dr.Jit
        (:meth:`ScatteringOperator.from_library`) is a good start too.
    sweeps : the most passes over all cells (default 50; the search stops at
        the first pass that changes nothing).
    restarts : further searches from random selections (default 0); the best
        result is kept. The search finds a selection that no single-cell
        change improves, not necessarily the global optimum, which is
        combinatorial (K^cells). Targets far from what the profile was
        designed for are far from the rounded start, so use restarts there,
        or design the profile for them first.
    seed : of the visiting order and the random restarts; results repeat for
        a given seed.
    tolerance : relative fall in the objective a change must bring.
    max_elements : size (complex numbers) of the table of every cell's
        contribution for every state; above it, contributions are computed
        as cells are visited (slower, same result). A map needs
        2 x directions rows, so keep its grid no finer than the pattern needs.
    engine, precision, memory_limit, solver : as the model functions, for
        building the operators.

    The search is exact coordinate descent: the fields at the targets are
    affine in every cell's reflected field, so each state of a cell is tried
    with a rank-one update, and a change is kept only if the objective falls
    [Wu & Zhang 2020]. The objective therefore never rises above its value
    at the start.

    Returns
    -------
    MetatomLayout
        with ``info``: ``objective`` and ``start`` (the objective after and
        before), ``history`` (after every sweep), ``sweeps``, ``changes``,
        ``converged`` and ``winner`` (0 for ``start``, i for restart i). For
        peaks and nulls also ``peak_levels_db`` (each peak against its
        level d) and ``null_levels_db`` (each null against the mean peak
        level); for a map, ``pattern_scale`` (the field, in volts, that
        0 dB of the map stands for, or the factor applied to a
        FarfieldPattern) and ``pattern_rms_error_db`` (weighted RMS
        difference in dB between the pattern and the map, both floored 40 dB
        below the map's peak).
    """
    if not isinstance(profile, HolographicProfile):
        raise InputError("profile must be a HolographicProfile (from holographic_beamforming)")
    lib = _weight_library(library, phase_range_deg, amplitude_range, bits, phase_levels, amplitude_levels)
    V.check_literal("model", model, PatternModel)
    n, Kn = len(profile), len(lib)
    lib._at_frequency(profile.frequency)                         # range check up front
    custom = callable(objective)
    if not custom and objective not in ("match", "power"):
        raise InputError(f"objective must be 'match', 'power' or a function; got {objective!r}")
    if custom and operator is None:
        raise InputError("a function as objective needs operator= (the fields it is a function of)")
    if not custom and operator is not None:
        raise InputError("operator= goes with a function as objective; 'match' and 'power' are "
                         "evaluated at the target peaks, nulls or map")
    if custom and any(x is not None for x in (peaks, nulls, pattern, pattern_weight)):
        raise InputError("peaks, nulls and pattern go with objective='match' or 'power'; a function "
                         "defines its own targets")
    if pattern is not None and (peaks is not None or nulls is not None):
        raise InputError("give target peaks and nulls, or a target pattern, not both (use pattern_weight "
                         "to stress parts of a map)")
    if pattern is None and pattern_weight is not None:
        raise InputError("pattern_weight goes with pattern")
    if pattern is not None and objective == "power":
        raise InputError("a target pattern is matched: use objective='match'")

    terms = grid_map = None
    with _solver(solver, engine, precision, memory_limit) as sv:
        if custom:
            single = isinstance(operator, ScatteringOperator)
            ops = [operator] if single else list(operator)
            if not ops or any(not isinstance(o, ScatteringOperator) for o in ops):
                raise InputError("operator must be a ScatteringOperator or a sequence of them")
            for o in ops:
                if o.n_triangles != n or not np.array_equal(o.cell_of, ops[0].cell_of):
                    raise InputError("every operator must be for this profile's mesh, with the same cells")
            if cells is not None and not np.array_equal(
                    np.unique(np.asarray(cells).reshape(-1), return_inverse=True)[1].ravel(), ops[0].cell_of):
                raise InputError("cells differ from the operators' cells; build the operators with them")
            rows = None
        elif pattern is not None:
            grid_map = _pattern_target(pattern, pattern_weight)
            ops, rows = [profile.operator(grid=grid_map[0], model=model, cells=cells, solver=sv)], None
        else:
            ops, rows, terms = _target_terms(profile, sv, model, cells, peaks, nulls)
    cell_of = ops[0].cell_of
    n_cells = int(cell_of.max()) + 1

    # rows against every triangle's reflected field, cell-sorted, for all operators together
    order = np.argsort(cell_of, kind="stable")
    bounds = np.r_[np.flatnonzero(np.r_[True, np.diff(cell_of[order]) != 0]), n]
    A_parts, y0_parts, RE_parts, shapes = [], [], [], []
    for b, op in enumerate(ops):
        if rows is None:
            A = op.G.reshape(op.n_out * op.n_comp, n, 2)
            y0 = op.F0.reshape(-1)
            shapes.append((op.n_out, op.n_comp))
        else:
            coef, out = rows[b]
            A = np.einsum("rc,rcna->rna", coef, op.G[out])
            y0 = np.einsum("rc,rc->r", coef, op.F0[out])
        A_parts.append(A[:, order])
        y0_parts.append(y0)
        RE_parts.append(op._library_fields(lib)[order])
    y0 = np.concatenate(y0_parts)
    splits = np.cumsum([len(a) for a in A_parts])[:-1]
    if len(ops) == 1:
        get = _cell_contributions(A_parts[0], RE_parts[0], bounds, max_elements)
    else:
        gets = [_cell_contributions(a, re, bounds, max(1, max_elements // len(ops)))
                for a, re in zip(A_parts, RE_parts)]
        get = lambda g: np.concatenate([f(g) for f in gets], axis=-1)        # noqa: E731

    # the objective, as a function of the stacked rows y (..., R)
    if custom:
        def fields_of(y):
            parts = np.split(y, splits, axis=-1)
            parts = [p.reshape(p.shape[:-1] + sh) for p, sh in zip(parts, shapes)]
            return parts[0] if single else tuple(parts)

        def obj(y):
            return np.asarray(objective(fields_of(y)), float)

        name = getattr(objective, "__name__", "function")
    elif grid_map is not None:
        _, level, wmap = grid_map
        n_comp = ops[0].n_comp
        ideal = np.sqrt(sum(np.abs(f) ** 2 for f in ops[0].field(np.array(profile.target))))
        p_ideal = float(np.sum(wmap * ideal ** 2))
        if not p_ideal > 0:
            raise InputError("the ideal profile radiates nothing over the target map's directions, so "
                             "the map's level cannot be set")
        map_scale = math.sqrt(p_ideal / float(np.sum(wmap * level ** 2)))
        level = level * map_scale
        scale = float(np.sum(wmap * level ** 2))

        def magnitude(y):
            return np.sqrt(np.sum((np.abs(y) ** 2).reshape(y.shape[:-1] + (-1, n_comp)), axis=-1))

        def obj(y):
            return np.sum(wmap * (magnitude(y) - level) ** 2, axis=-1) / scale

        name = "match (pattern)"
    else:
        peak, d, wp, null, wq = (terms[k] for k in ("peak", "d", "wp", "null", "wq"))
        scale = float(np.sum(wp * d ** 2))
        if not scale > 0:
            raise InputError("nothing can be sent to the target peaks (no level to match): check the "
                             "directions against the lit side of the surface")
        null_rows = wq @ null if len(wq) else np.zeros(len(y0))

        if objective == "match":
            def obj(y):
                p = np.abs(y) ** 2
                return (np.sum(wp * (np.sqrt(p @ peak.T) - d) ** 2, axis=-1) + p @ null_rows) / scale
        else:
            def obj(y):
                p = np.abs(y) ** 2
                return (-(p @ peak.T) @ wp + p @ null_rows) / scale
        name = objective if peaks is None and nulls is None else f"{objective} (peaks and nulls)"

    # starting selection, one atom per cell
    first = order[bounds[:-1]]                                   # a triangle of every cell
    if isinstance(start, str):
        if start != "nearest":
            raise InputError(f"start must be 'nearest', a MetatomLayout or atom indices; got {start!r}")
        atoms0 = np.array(select_metatoms(profile, lib, cells=cell_of).index)[first]
    else:
        if isinstance(start, MetatomLayout):
            if len(start) != n or len(start.library) != Kn:
                raise InputError("the starting layout is for another mesh or library")
            idx = np.array(start.index)
        else:
            idx = _host(start).astype(np.int64).reshape(-1)
        if idx.size == n_cells and n_cells != n:
            atoms0 = idx
        elif idx.size == n:
            atoms0 = idx[first]
            if not np.array_equal(atoms0[cell_of], idx):
                raise InputError("start has different atoms within one cell")
        else:
            raise InputError(f"start must give an atom per triangle ({n}) or per cell ({n_cells})")
        if atoms0.min() < 0 or atoms0.max() >= Kn:
            raise InputError(f"start holds atom indices outside 0..{Kn - 1}")
    atoms0 = atoms0.astype(np.int64)

    lit_cells = np.zeros(n_cells, bool)
    lit_cells[cell_of[np.asarray(profile.lit)]] = True
    for op in ops:                                               # other looks may light other cells
        lit_cells[cell_of[op.lit]] = True
    active = np.flatnonzero(lit_cells)

    def rows_of(sel):
        y = y0.copy()
        for g in active:
            y += get(g)[sel[g]]
        return y

    rng = np.random.default_rng(seed)
    best = None
    for run in range(1 + max(0, int(restarts))):
        if run == 0:
            sel = atoms0
            y_start = rows_of(sel)
            if custom:                                           # checked on real fields, two at once
                probe = np.asarray(objective(fields_of(np.stack([y_start, y_start]))))
                if probe.shape != (2,) or not np.all(np.isfinite(probe)) or np.iscomplexobj(probe):
                    raise InputError("the objective function must return one finite real value per "
                                     "leading index of fields (it is called with all candidates of "
                                     "a cell at once)")
            j_start = float(obj(y_start))
        else:
            sel = atoms0.copy()
            sel[active] = rng.integers(0, Kn, len(active))
        atoms, J, stats = _coordinate_descent(get, y0, sel, active, obj, sweeps, rng, tolerance)
        if best is None or J < best[1]:
            best = (atoms, J, stats, run)
    atoms, J, stats, winner = best

    info = {"objective": J, "start": j_start, "name": name, "winner": winner, "states": Kn,
            "cells": int(len(active)), **stats}
    y_end = rows_of(atoms)
    with np.errstate(divide="ignore"):
        if terms is not None:
            p = np.abs(y_end) ** 2
            info["peak_levels_db"] = 10 * np.log10(np.maximum(p @ peak.T, 1e-300) / d ** 2)
            info["null_levels_db"] = 10 * np.log10(np.maximum(p @ null.T, 1e-300) / float(np.mean(d ** 2)))
        elif grid_map is not None:
            floor = level.max() * 10 ** (-40 / 20)
            err = 20 * np.log10(np.maximum(magnitude(y_end), floor) / np.maximum(level, floor))
            info["pattern_scale"] = map_scale
            info["pattern_rms_error_db"] = float(np.sqrt(np.sum(wmap * err ** 2) / np.sum(wmap)))

    index = atoms[cell_of]
    R = lib._in_cells(profile.frequency, profile.cos_theta, profile.plane, index=index)
    # the common factor between the ideal and the realised fields, for the phase-error statistics
    W = _power_metric(profile.cos_theta, profile.plane)
    A_ = profile.samples.areas * profile.lit
    F = np.einsum("nab,nb->na", R, profile.incident)
    den = float(np.sum(A_ * np.real(_pdot(profile.target, profile.target, W))))
    ref = complex(np.sum(A_ * _pdot(profile.target, F, W)) / den) if den > 0 else 1.0 + 0j
    out_cells = None if np.array_equal(cell_of, np.arange(n)) else (cell_of if cells is None
                                                                    else np.asarray(cells).reshape(-1))
    return MetatomLayout(profile, lib, index, out_cells, ref if ref != 0 else 1.0 + 0j, R,
                         f"optimised ({name})", info)


# ----------------------------------------------------------------------------
# Realisation and patterns
# ----------------------------------------------------------------------------
def _surface(profile: HolographicProfile, R: np.ndarray, max_reflection: float) -> Surface:
    eta = profile.medium.wave_impedance(profile.frequency)
    Z = equivalent_impedance(R, profile.cos_theta, profile.plane, eta=eta,
                             max_reflection=max_reflection)
    return Surface(profile.mesh, CellTensorImpedance(Z, axis=profile.u))


def _scattered_pattern(profile: HolographicProfile, reflection_of: Callable, grid: SphericalGrid,
                       model: str, frequency, scattering, engine, precision, memory_limit,
                       solver) -> FarfieldPattern:
    V.check_literal("model", model, PatternModel)
    if not isinstance(grid, SphericalGrid):
        raise InputError("grid must be a SphericalGrid")
    f = profile.frequency if frequency is None else float(frequency)
    R = reflection_of(None if frequency is None else f)
    ill = profile.illumination
    with _solver(solver, engine, precision, memory_limit) as sv:
        if model == "aperture":
            if frequency is None:
                e = profile.incident
            else:
                e = _illuminate(sv, profile.mesh, profile.samples, profile.u, profile.v, ill,
                                profile.excitation, profile.environment, profile.medium, f,
                                profile.scattering)["e"]
            Fuv = np.einsum("nab,nb->na", R, e)
            Ea = Fuv[:, :1] * profile.u + Fuv[:, 1:] * profile.v
            ant = Antenna(aperture=profile.samples, structure=profile.mesh, radiator=profile.radiator)
            env = _blockers(profile.mesh, profile.environment, ill, include_surface=False)
            return sv.farfield(ant, excitation=PerPoint(Ea), grid=grid, frequency=f,
                               environment=env, medium=profile.medium)
        eta = profile.medium.wave_impedance(f)
        Z = equivalent_impedance(R, profile.cos_theta, profile.plane, eta=eta)
        surf = Surface(profile.mesh, CellTensorImpedance(Z, axis=profile.u))
        env0 = profile.environment if profile.environment is not None else Environment()
        env = Environment(blockers=env0.blockers, scatterers=(*env0.scatterers, surf))
        if isinstance(ill, PlaneWave):
            if grid.radius is not None:
                raise InputError("model='physical_optics' with a PlaneWave gives far fields only "
                                 "(grid.radius=None)")
            iaz, iel = (float(x) for x in ill.direction_deg)
            az, el = np.meshgrid(grid.az_deg, grid.el_deg)
            S = sv.multistatic_rcs(env, incident_az_deg=iaz, incident_el_deg=iel, az_deg=az.ravel(),
                                   el_deg=el.ravel(), frequency=f, scattering=scattering,
                                   medium=profile.medium).s
            hv = ill.hv() * ill.amplitude / np.sqrt(4 * np.pi)
            e_phi = (S[0, :, 0, :] @ hv).reshape(grid.shape)
            e_theta = (S[0, :, 1, :] @ hv).reshape(grid.shape)
            return FarfieldPattern(grid, e_theta, e_phi, f, profile.medium.wave_impedance(f))
        return sv.farfield(ill, excitation=profile.excitation, grid=grid, frequency=f,
                           environment=env, scattering=max(1, int(scattering)), line_of_sight=False,
                           medium=profile.medium)


# ----------------------------------------------------------------------------
# Differentiable operators
# ----------------------------------------------------------------------------
def _operator(sv: Solver, mesh: TriangleMesh, samples: PointSet, u, v, ill: dict, illumination,
              environment, medium: Medium, f: float, lam: float, radiator: str, model: str,
              directions, grid, points, cells, profile) -> ScatteringOperator:
    """Engine responses to unit currents on every lit triangle, assembled into F_0 and G.

    A unit electric current along u (or v) is an "electric" aperture point
    with E = -eta u / 2 (J = -2 E / eta); a unit magnetic current along u is a
    "magnetic" point with E = v / 2 (M = 2 E x n = v x n = u), and along v
    E = -u / 2. Each runs through the engine's per-point far-field (or
    near-field) model with the surface, the scene and the feed's structure
    blocking, so G carries the same shadowing, phase reference and
    propagator as the scattering models.
    """
    V.check_literal("model", model, PatternModel)
    if sum(x is not None for x in (directions, grid, points)) != 1:
        raise InputError("give exactly one of directions, grid or points")
    if points is None:
        if grid is not None:
            if not isinstance(grid, SphericalGrid) or grid.radius is not None:
                raise InputError("grid must be a far-field SphericalGrid (radius=None)")
            az, el = np.meshgrid(grid.az_deg, grid.el_deg)
            az, el = az.ravel(), el.ravel()
        else:
            d = np.asarray(directions, float)
            if d.ndim == 1:
                d = d.reshape(1, -1)
            if d.ndim != 2 or d.shape[1] != 2 or not np.all(np.isfinite(d)):
                raise InputError("directions must be (D, 2) azimuth, elevation in degrees")
            az, el = d[:, 0], d[:, 1]
        _, _, r, t, p = _look_vectors(az, el, "directions")
        dirs, pts, out_dirs, out_pts = r, np.zeros((0, 3)), r, None
        basis = np.stack([t, p], axis=1)                                      # (D, 2, 3): theta, phi
        outputs = "directions"
    else:
        pts = np.array(V.points3(points, "points"))
        dirs, out_dirs, out_pts = np.zeros((0, 3)), None, pts
        basis = np.broadcast_to(np.eye(3), (len(pts), 3, 3))
        outputs = "points"
    n = len(samples)
    if cells is None:
        cell_of = np.arange(n)
    else:
        c = np.asarray(cells).reshape(-1)
        if c.shape != (n,):
            raise InputError(f"cells must have one id per triangle ({n})")
        cell_of = np.unique(c, return_inverse=True)[1].ravel()
    idx = np.flatnonzero(ill["lit"])
    eta = medium.wave_impedance(f)
    sub = PointSet(samples.positions[idx], samples.normals[idx], samples.areas[idx], samples.origin)
    env_b = _blockers(mesh, environment, illumination, include_surface=False)
    uu, vv = u[idx], v[idx]
    runs = {"Ju": ("electric", -0.5 * eta * uu), "Jv": ("electric", -0.5 * eta * vv),
            "Mu": ("magnetic", 0.5 * vv), "Mv": ("magnetic", -0.5 * uu)}
    responses = {}
    for key, (rad, fld) in runs.items():
        Fd, Ep = _cell_responses(sv, sub, fld, mesh, env_b, dirs, pts, f, lam, medium, rad)
        responses[key] = Fd if outputs == "directions" else Ep
    amp = illumination.amplitude if isinstance(illumination, PlaneWave) else None
    return build_operator(model=model, outputs=outputs, directions=out_dirs, points=out_pts, basis=basis,
                          responses=responses, lit_index=idx, samples=samples, u=u, v=v,
                          incident=ill["e"], cos_theta=ill["cos"], plane=ill["plane"],
                          W=_power_metric(ill["cos"], ill["plane"]), eta=eta, radiator=radiator,
                          cell_of=cell_of, frequency=f, amplitude=amp, profile=profile)


def scattering_operator(surface: TriangleMesh | Surface, illumination: PlaneWave | Antenna, directions=None, *,
                        grid: Optional[SphericalGrid] = None, points=None, frequency: Optional[float] = None,
                        wavelength: Optional[float] = None, excitation: Optional[Excitation] = None,
                        environment: Optional[Environment] = None, medium: Medium = FREE_SPACE,
                        model: PatternModel = "aperture", cells=None,
                        reference_axis: Sequence[float] = (1.0, 0.0, 0.0), radiator: Radiator = "huygens",
                        scattering: int = 0, engine="auto", precision=None, memory_limit=None,
                        solver: Optional[Solver] = None) -> ScatteringOperator:
    """A differentiable operator for any illumination of a surface, without a design.

    The same as :meth:`HolographicProfile.operator`, for an illumination
    that is not the one a profile was designed for: one operator per radar
    look (each with its own :class:`PlaneWave` and backscatter direction) makes
    a multi-look RCS objective, with the design parameters shared. Parameters
    as :func:`holographic_beamforming` and :meth:`HolographicProfile.operator`.
    Use ``model="physical_optics"`` for radar cross sections: it includes the
    currents a matched surface would still carry (shadow and forward scatter)
    and the angle dependence of an impedance.
    """
    mesh = surface.mesh if isinstance(surface, Surface) else surface
    if not isinstance(mesh, TriangleMesh):
        raise InputError(f"surface must be a TriangleMesh or Surface; got {type(surface).__name__}")
    V.check_literal("radiator", radiator, Radiator)
    f, lam = V.frequency_and_wavelength(frequency, wavelength, medium.phase_velocity)
    samples = mesh.samples()
    u = _tangent_axes(samples.normals, np.asarray(reference_axis, float))
    v = np.cross(samples.normals, u)
    with _solver(solver, engine, precision, memory_limit) as sv:
        ill = _illuminate(sv, mesh, samples, u, v, illumination, excitation, environment, medium, f,
                          scattering)
        return _operator(sv, mesh, samples, u, v, ill, illumination, environment, medium, f, lam, radiator,
                         model, directions, grid, points, cells, None)


__all__ = ["PlaneWave", "Beam", "Focus", "Null", "MetatomLibrary", "HolographicProfile",
           "MetatomLayout", "holographic_beamforming", "select_metatoms", "unit_cells",
           "equivalent_impedance", "ScatteringOperator", "scattering_operator",
           "optimise_quantised_weights"]
