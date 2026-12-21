"""
Propagation media: the atmosphere, clouds and fog, rain, water, ice and building materials.

Every medium here is homogeneous, isotropic and non-magnetic, and is defined
by its complex relative permittivity as a function of frequency,
``eps_r(frequency)``, with exp(+j w t) so that loss is a negative imaginary
part. That one definition is what the rest of LyceanEM needs, so any of
these can be

* the background medium of a model: ``lem.scattering(..., medium=air)``;
* the backing of a :class:`~lyceanem.LayerStack`: ``backing=SeaWater()``;
* the material of a :class:`~lyceanem.Layer`: ``Layer(0.2, medium=BuildingMaterial("concrete"))``.

From eps_r follow the propagation constant gamma = alpha + j beta =
j (w / c0) n with n = sqrt(eps_r) and Re(gamma) >= 0, and the wave impedance
eta = eta0 / n [AEE §4.2-4.3]. :class:`~lyceanem.Medium` is the
frequency-independent case; :class:`DispersiveMedium` is the base class of
the frequency-dependent ones.

Dilute media (gases, cloud droplets, rain) are described by their complex
refractivity N = 1e6 (n - 1) = N' - j N'' in parts per million, the form
used by the ITU-R and by Liebe's millimetre-wave propagation model
[Liebe 1989; ITU-R P.676-13 §1, §3]. Refractivities of dilute constituents
add, so ``Atmosphere() + Cloud(0.5) + Rain(25)`` is foggy, rainy air.

What is here, and where it comes from
-------------------------------------
* :class:`Atmosphere`: oxygen and water vapour, line by line, with their
  phase dispersion [ITU-R P.676-13 Annex 1 §1, §3], on top of the static
  refractivity [ITU-R P.453-14 §1]. It replaces 0.1's
  ``calculate_atmospheric_propagation_constant``. ``Atmosphere.standard``
  takes temperature, pressure and humidity at an altitude from the ITU-R
  reference atmosphere [ITU-R P.835-7 Annex 1 §1];
  ``Atmosphere.from_relative_humidity`` uses the saturation vapour pressure of
  [ITU-R P.453-14 §1].
* :class:`Cloud`: liquid-water cloud or fog in the Rayleigh limit, with the
  double-Debye permittivity of water [ITU-R P.840-9 Annex 1 §2; Liebe et al.
  1991]. Its attenuation is exactly P.840's K_l rho_l.
* :class:`Rain`: specific attenuation k R^alpha [ITU-R P.838-3].
* :class:`Water`, :class:`SeaWater`, :class:`Ice`: pure water, sea water and
  pure ice [ITU-R P.527-6 Annex 1 §5.1].
* :class:`BuildingMaterial`: concrete, brick, plasterboard, wood, glass and
  the other materials of [ITU-R P.2040-4 Table 3].
* :func:`atmospheric_propagation_constant` and :func:`reference_atmosphere`:
  the propagation constant of air and the P.835 profiles as plain functions.

Conventions
-----------
SI units, as everywhere in LyceanEM: frequency in Hz, temperature in K,
lengths in m. Quantities the ITU-R tabulates in other units keep them and
say so in their names (``pressure_hpa``, ``water_vapour_density_g_m3``,
``rate_mm_h``, ``salinity_g_kg``). Attenuations in dB/km follow from alpha
exactly: 1000 * 20 log10(e) * alpha. The ITU-R rounds that conversion to
0.1820 f N'' (P.676 eq. 1), 0.02 % below the exact 0.18204 f N''; the
refractivities themselves are the ITU-R's.

Every method takes a scalar frequency or an array of frequencies and
returns the same shape. Nothing is cached and nothing depends on an engine,
so these are cheap to construct inside loops.
"""
from __future__ import annotations

import math
import os
import sys
import warnings
from dataclasses import dataclass
from typing import Tuple

import numpy as np

from .errors import InputError, PhysicsWarning
from .scene import C0, EPS0, MU0, Medium

ETA0 = math.sqrt(MU0 / EPS0)                    # ohms
_K_PER_GHZ = 2e9 * math.pi / C0                 # k0 per GHz, rad/m
_DB_PER_NEPER = 20.0 / math.log(10.0)           # 8.686 dB per neper (field)
#: dB/km per GHz per ppm of N'': the exact form of P.676 eq. (1)'s 0.1820
DB_KM_PER_GHZ_PPM = _K_PER_GHZ * 1e-6 * _DB_PER_NEPER * 1e3
#: deg/km per GHz per ppm of N': the exact form of P.676 eq. (24)'s 1.2008
DEG_KM_PER_GHZ_PPM = _K_PER_GHZ * 1e-6 * 1e3 * 180.0 / math.pi


_PACKAGE = os.path.dirname(os.path.abspath(__file__)) + os.sep


def _warn(message: str) -> None:
    """A PhysicsWarning at the first line outside the lyceanem package: the user's call."""
    level, frame = 2, sys._getframe(1)
    while frame is not None and os.path.abspath(frame.f_code.co_filename).startswith(_PACKAGE):
        frame, level = frame.f_back, level + 1
    warnings.warn(message, PhysicsWarning, stacklevel=level)


def _f_ghz(frequency) -> np.ndarray:
    f = np.asarray(frequency, dtype=float)
    if not np.all(np.isfinite(f)) or np.any(f <= 0):
        raise InputError(f"frequency must be positive and finite (Hz); got {frequency}")
    return f / 1e9


def _shape_like(frequency, value):
    """A Python complex/float for scalar input, an array otherwise."""
    if np.ndim(frequency) == 0:
        v = np.asarray(value).reshape(())
        return complex(v) if np.iscomplexobj(v) else float(v)
    return value


def _check_range(name: str, f_ghz: np.ndarray, lo: float, hi: float, source: str) -> None:
    if np.any(f_ghz < lo) or np.any(f_ghz > hi):
        _warn(f"{name} is defined from {lo:g} to {hi:g} GHz [{source}]; "
              f"evaluated at {np.min(f_ghz):.4g}-{np.max(f_ghz):.4g} GHz")


def _celsius(temperature: float, lo: float, hi: float, what: str, source: str) -> float:
    if not np.isfinite(temperature) or temperature <= 0:
        raise InputError(f"{what}: temperature is in kelvin and must be positive; got {temperature}")
    t = float(temperature) - 273.15
    if not lo <= t <= hi:
        _warn(f"{what} is defined from {lo:g} to {hi:g} degC [{source}]; got {t:.4g} degC")
    return t


# ----------------------------------------------------------------------------
# Base classes
# ----------------------------------------------------------------------------
class DispersiveMedium:
    """A homogeneous, isotropic, non-magnetic medium whose permittivity depends on frequency.

    Subclasses define :meth:`eps_r`; everything else follows from it
    [AEE §4.2-4.3]. Any object with the same methods can be passed as
    ``medium=`` to a model.
    """

    #: mu_r: every medium here is non-magnetic [ITU-R P.527-6 considering b); P.2040-4 §2.1.2.1]
    relative_permeability: complex = 1.0

    def eps_r(self, frequency):
        """Complex relative permittivity eps' - j eps'' at a frequency (Hz)."""
        raise NotImplementedError

    def mu_r(self, frequency):
        """Complex relative permeability (1 for every medium here)."""
        return _shape_like(frequency, np.ones(np.shape(frequency), complex))

    def refractive_index(self, frequency):
        """n = n' - j n'' = sqrt(eps_r mu_r), the branch with n'' >= 0 (passive)."""
        n = np.sqrt(np.asarray(self.eps_r(frequency), complex)
                    * np.asarray(self.mu_r(frequency), complex))
        n = np.where(n.real < 0, -n, n)
        return _shape_like(frequency, n)

    def propagation_constant(self, frequency):
        """gamma = alpha + j beta = j k0 n (1/m), with Re(gamma) >= 0 [AEE §4.3]."""
        k0 = 2 * math.pi * np.asarray(frequency, float) / C0
        g = 1j * k0 * np.asarray(self.refractive_index(frequency), complex)
        return _shape_like(frequency, np.where(g.real < 0, -g, g))

    def attenuation_constant(self, frequency):
        """alpha = Re(gamma) (Np/m)."""
        return _shape_like(frequency, np.real(self.propagation_constant(frequency)))

    def phase_constant(self, frequency):
        """beta = Im(gamma) (rad/m)."""
        return _shape_like(frequency, np.imag(self.propagation_constant(frequency)))

    def specific_attenuation(self, frequency):
        """Attenuation of the field (and of power) in dB/km: 1000 * 20 log10(e) * alpha."""
        return _shape_like(frequency, 1e3 * _DB_PER_NEPER * np.asarray(
            self.attenuation_constant(frequency)))

    def wave_impedance(self, frequency):
        """eta = eta0 sqrt(mu_r / eps_r) (ohms)."""
        z = ETA0 * np.sqrt(np.asarray(self.mu_r(frequency), complex)
                           / np.asarray(self.eps_r(frequency), complex))
        return _shape_like(frequency, np.where(z.real < 0, -z, z))

    def wavelength(self, frequency):
        """Wavelength in the medium, 2 pi / beta (m)."""
        return _shape_like(frequency, 2 * math.pi / np.asarray(self.phase_constant(frequency)))

    def frequency_for_wavelength(self, wavelength: float) -> float:
        """The frequency (Hz) whose wavelength in this medium is ``wavelength`` (m).

        Solves beta(f) = 2 pi / wavelength by Newton's method, starting from
        f = c0 / (n' wavelength) at the vacuum frequency; beta increases with
        frequency in every medium here, so the root is unique.
        """
        if not np.isfinite(wavelength) or wavelength <= 0:
            raise InputError(f"wavelength must be positive; got {wavelength}")
        target = 2 * math.pi / float(wavelength)
        f = C0 / float(wavelength)
        f = f / max(float(np.real(self.refractive_index(f))), 1e-3)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", PhysicsWarning)      # trial frequencies may leave a fit's range
            for _ in range(60):
                h = 1e-6 * f
                slope = (self.phase_constant(f + h) - self.phase_constant(f - h)) / (2 * h)
                if not slope > 0:
                    break
                step = (self.phase_constant(f) - target) / slope
                f = f - step if f - step > 0 else 0.5 * f
                if abs(step) <= 1e-13 * f:
                    return float(f)
        raise InputError(f"no frequency gives wavelength {wavelength} m in {self!r}")

    def at(self, frequency: float) -> Medium:
        """The frequency-independent :class:`~lyceanem.Medium` equal to this one at ``frequency``."""
        f = float(frequency)
        return Medium(relative_permittivity=complex(self.eps_r(f)),
                      relative_permeability=complex(self.mu_r(f)))

    @property
    def is_lossless(self) -> bool:
        """False: every medium here absorbs at some frequency."""
        return False


class DiluteMedium(DispersiveMedium):
    """A medium described by its complex refractivity N = 1e6 (n - 1) = N' - j N'' (ppm).

    For a dilute medium (gases, droplets, drops) the refractivities of the
    constituents add [Liebe 1989; ITU-R P.676-13 §1], so ``a + b`` is the
    mixture. n = 1 + 1e-6 N directly, which keeps the full precision of
    N'' (often below 1e-3 ppm) in alpha.
    """

    def refractivity(self, frequency):
        """Complex refractivity N' - j N'' in ppm."""
        raise NotImplementedError

    def refractive_index(self, frequency):
        return _shape_like(frequency, 1.0 + 1e-6 * np.asarray(self.refractivity(frequency), complex))

    def eps_r(self, frequency):
        n = np.asarray(self.refractive_index(frequency), complex)
        return _shape_like(frequency, n * n)

    def __add__(self, other) -> "Mixture":
        if not isinstance(other, DiluteMedium):
            return NotImplemented
        a = self.parts if isinstance(self, Mixture) else (self,)
        b = other.parts if isinstance(other, Mixture) else (other,)
        return Mixture(a + b)


@dataclass(frozen=True)
class Mixture(DiluteMedium):
    """Dilute media together: the sum of their complex refractivities [Liebe 1989]."""

    parts: Tuple[DiluteMedium, ...]

    def __post_init__(self) -> None:
        parts = tuple(self.parts)
        if not parts or not all(isinstance(p, DiluteMedium) for p in parts):
            raise InputError("a Mixture needs one or more dilute media (Atmosphere, Cloud, Rain)")
        object.__setattr__(self, "parts", parts)

    def refractivity(self, frequency):
        return _shape_like(frequency, sum(np.asarray(p.refractivity(frequency), complex)
                                          for p in self.parts))


# ----------------------------------------------------------------------------
# ITU-R P.676-13: attenuation by atmospheric gases (Annex 1, line by line)
# ----------------------------------------------------------------------------
# Table 1: f0 (GHz), a1..a6, oxygen. Table 2: f0 (GHz), b1..b6, water vapour; the
# last row (1780 GHz) is the pseudo-line that represents the wet continuum.
# Unchanged from P.676-12; checked row by row against P.676-13.
_OXYGEN_LINES = np.array([
    (50.474214, 0.975, 9.651, 6.69, 0, 2.566, 6.85),
    (50.987745, 2.529, 8.653, 7.17, 0, 2.246, 6.8),
    (51.503360, 6.193, 7.709, 7.64, 0, 1.947, 6.729),
    (52.021429, 14.32, 6.819, 8.11, 0, 1.667, 6.64),
    (52.542418, 31.24, 5.983, 8.58, 0, 1.388, 6.526),
    (53.066934, 64.29, 5.201, 9.06, 0, 1.349, 6.206),
    (53.595775, 124.6, 4.474, 9.55, 0, 2.227, 5.085),
    (54.130025, 227.3, 3.8, 9.96, 0, 3.17, 3.75),
    (54.671180, 389.7, 3.182, 10.37, 0, 3.558, 2.654),
    (55.221384, 627.1, 2.618, 10.89, 0, 2.56, 2.952),
    (55.783815, 945.3, 2.109, 11.34, 0, -1.172, 6.135),
    (56.264774, 543.4, 0.014, 17.03, 0, 3.525, -0.978),
    (56.363399, 1331.8, 1.654, 11.89, 0, -2.378, 6.547),
    (56.968211, 1746.6, 1.255, 12.23, 0, -3.545, 6.451),
    (57.612486, 2120.1, 0.91, 12.62, 0, -5.416, 6.056),
    (58.323877, 2363.7, 0.621, 12.95, 0, -1.932, 0.436),
    (58.446588, 1442.1, 0.083, 14.91, 0, 6.768, -1.273),
    (59.164204, 2379.9, 0.387, 13.53, 0, -6.561, 2.309),
    (59.590983, 2090.7, 0.207, 14.08, 0, 6.957, -0.776),
    (60.306056, 2103.4, 0.207, 14.15, 0, -6.395, 0.699),
    (60.434778, 2438, 0.386, 13.39, 0, 6.342, -2.825),
    (61.150562, 2479.5, 0.621, 12.92, 0, 1.014, -0.584),
    (61.800158, 2275.9, 0.91, 12.63, 0, 5.014, -6.619),
    (62.411220, 1915.4, 1.255, 12.17, 0, 3.029, -6.759),
    (62.486253, 1503, 0.083, 15.13, 0, -4.499, 0.844),
    (62.997984, 1490.2, 1.654, 11.74, 0, 1.856, -6.675),
    (63.568526, 1078, 2.108, 11.34, 0, 0.658, -6.139),
    (64.127775, 728.7, 2.617, 10.88, 0, -3.036, -2.895),
    (64.678910, 461.3, 3.181, 10.38, 0, -3.968, -2.59),
    (65.224078, 274, 3.8, 9.96, 0, -3.528, -3.68),
    (65.764779, 153, 4.473, 9.55, 0, -2.548, -5.002),
    (66.302096, 80.4, 5.2, 9.06, 0, -1.66, -6.091),
    (66.836834, 39.8, 5.982, 8.58, 0, -1.68, -6.393),
    (67.369601, 18.56, 6.818, 8.11, 0, -1.956, -6.475),
    (67.900868, 8.172, 7.708, 7.64, 0, -2.216, -6.545),
    (68.431006, 3.397, 8.652, 7.17, 0, -2.492, -6.6),
    (68.960312, 1.334, 9.65, 6.69, 0, -2.773, -6.65),
    (118.750334, 940.3, 0.01, 16.64, 0, -0.439, 0.079),
    (368.498246, 67.4, 0.048, 16.4, 0, 0, 0),
    (424.763020, 637.7, 0.044, 16.4, 0, 0, 0),
    (487.249273, 237.4, 0.049, 16, 0, 0, 0),
    (715.392902, 98.1, 0.145, 16, 0, 0, 0),
    (773.839490, 572.3, 0.141, 16.2, 0, 0, 0),
    (834.145546, 183.1, 0.145, 14.7, 0, 0, 0),
])
_WATER_VAPOUR_LINES = np.array([
    (22.235080, 0.1079, 2.144, 26.38, 0.76, 5.087, 1),
    (67.803960, 0.0011, 8.732, 28.58, 0.69, 4.93, 0.82),
    (119.995940, 0.0007, 8.353, 29.48, 0.7, 4.78, 0.79),
    (183.310087, 2.273, 0.668, 29.06, 0.77, 5.022, 0.85),
    (321.225630, 0.047, 6.179, 24.04, 0.67, 4.398, 0.54),
    (325.152888, 1.514, 1.541, 28.23, 0.64, 4.893, 0.74),
    (336.227764, 0.001, 9.825, 26.93, 0.69, 4.74, 0.61),
    (380.197353, 11.67, 1.048, 28.11, 0.54, 5.063, 0.89),
    (390.134508, 0.0045, 7.347, 21.52, 0.63, 4.81, 0.55),
    (437.346667, 0.0632, 5.048, 18.45, 0.6, 4.23, 0.48),
    (439.150807, 0.9098, 3.595, 20.07, 0.63, 4.483, 0.52),
    (443.018343, 0.192, 5.048, 15.55, 0.6, 5.083, 0.5),
    (448.001085, 10.41, 1.405, 25.64, 0.66, 5.028, 0.67),
    (470.888999, 0.3254, 3.597, 21.34, 0.66, 4.506, 0.65),
    (474.689092, 1.26, 2.379, 23.2, 0.65, 4.804, 0.64),
    (488.490108, 0.2529, 2.852, 25.86, 0.69, 5.201, 0.72),
    (503.568532, 0.0372, 6.731, 16.12, 0.61, 3.98, 0.43),
    (504.482692, 0.0124, 6.731, 16.12, 0.61, 4.01, 0.45),
    (547.676440, 0.9785, 0.158, 26, 0.7, 4.5, 1),
    (552.020960, 0.184, 0.158, 26, 0.7, 4.5, 1),
    (556.935985, 497, 0.159, 30.86, 0.69, 4.552, 1),
    (620.700807, 5.015, 2.391, 24.38, 0.71, 4.856, 0.68),
    (645.766085, 0.0067, 8.633, 18, 0.6, 4, 0.5),
    (658.005280, 0.2732, 7.816, 32.1, 0.69, 4.14, 1),
    (752.033113, 243.4, 0.396, 30.86, 0.68, 4.352, 0.84),
    (841.051732, 0.0134, 8.177, 15.9, 0.33, 5.76, 0.45),
    (859.965698, 0.1325, 8.055, 30.6, 0.68, 4.09, 0.84),
    (899.303175, 0.0547, 7.914, 29.85, 0.68, 4.53, 0.9),
    (902.611085, 0.0386, 8.429, 28.65, 0.7, 5.1, 0.95),
    (906.205957, 0.1836, 5.11, 24.08, 0.7, 4.7, 0.53),
    (916.171582, 8.4, 1.441, 26.73, 0.7, 5.15, 0.78),
    (923.112692, 0.0079, 10.293, 29, 0.7, 5, 0.8),
    (970.315022, 9.009, 1.919, 25.5, 0.64, 4.94, 0.67),
    (987.926764, 134.6, 0.257, 29.85, 0.68, 4.55, 0.9),
    (1780.000000, 17506, 0.952, 196.3, 2, 24.15, 5),
])


def _line_sum(f, f0, S, width, delta) -> np.ndarray:
    """sum_i S_i F_i(f) with the complex van Vleck-Weisskopf shape (ITU sign: Im = absorption).

        F_i = (f / f_i) [ (1 - j delta) / (f_i - f - j df) - (1 + j delta) / (f_i + f + j df) ]

    Its imaginary part is P.676-13 eq. (5) and its real part eq. (25c):

        Re = (f/f_i) [((f_i - f) + delta df) / ((f_i - f)^2 + df^2)
                      - ((f_i + f) + delta df) / ((f_i + f)^2 + df^2)],
        Im = (f/f_i) [(df - delta (f_i - f)) / ((f_i - f)^2 + df^2)
                      + (df - delta (f_i + f)) / ((f_i + f)^2 + df^2)].

    F_i(0) = 0, so the static refractivity of the lines is in N0 [ITU-R P.453-14].
    f is (F, 1) and the line parameters are (L,); the sum runs over lines.
    """
    F = (f / f0) * ((1 - 1j * delta) / (f0 - f - 1j * width)
                    - (1 + 1j * delta) / (f0 + f + 1j * width))
    return np.sum(S * F, axis=-1)


def _gas_refractivity(f_ghz, p, e, T):
    """(N_dry, N_wet): dispersive complex refractivities N'(f) + j N''(f) (ITU sign) in ppm.

    p dry pressure (hPa), e water vapour partial pressure (hPa), T (K),
    f (GHz, any shape) [ITU-R P.676-13 Annex 1 §1 eqs. (2)-(9), §3 eq. (25)].
    """
    f = np.asarray(f_ghz, float)[..., None]
    th = 300.0 / T
    # oxygen: line strength (3), width (6a) with the Zeeman term, interference correction (7)
    f0, a1, a2, a3, a4, a5, a6 = _OXYGEN_LINES.T
    S = a1 * 1e-7 * p * th ** 3 * np.exp(a2 * (1 - th))
    df = a3 * 1e-4 * (p * th ** (0.8 - a4) + 1.1 * e * th)
    df = np.sqrt(df * df + 2.25e-6)
    delta = (a5 + a6 * th) * 1e-4 * (p + e) * th ** 0.8
    N_ox = _line_sum(f, f0, S, df, delta)
    # dry continuum: Debye spectrum of oxygen below 10 GHz and pressure-induced nitrogen (8), (9), (25d)
    fd = f[..., 0]
    d = 5.6e-4 * (p + e) * th ** 0.8
    s0 = 6.14e-5 * p * th * th
    N_D = (-s0 * fd * fd / (fd * fd + d * d)
           + 1j * fd * p * th * th * (6.14e-5 / (d * (1 + (fd / d) ** 2))
                                      + 1.4e-12 * p * th ** 1.5 / (1 + 1.9e-5 * fd ** 1.5)))
    # water vapour: strength (3), width (6b) with the Doppler term, no interference correction
    f0, b1, b2, b3, b4, b5, b6 = _WATER_VAPOUR_LINES.T
    S = b1 * 1e-1 * e * th ** 3.5 * np.exp(b2 * (1 - th))
    df = b3 * 1e-4 * (p * th ** b4 + b5 * e * th ** b6)
    df = 0.535 * df + np.sqrt(0.217 * df * df + 2.1316e-12 * f0 * f0 / th)
    N_wv = _line_sum(f, f0, S, df, 0.0)
    return N_ox + N_D, N_wv


def static_refractivity(temperature: float, dry_pressure_hpa: float,
                        water_vapour_pressure_hpa: float) -> float:
    """Radio refractivity N0 = 77.6 p/T + 72 e/T + 3.75e5 e/T^2 (ppm) [ITU-R P.453-14 eqs. (1)-(4)].

    p is the dry-air pressure and e the water vapour pressure (hPa), T in K.
    The first term is the dry term, the other two the wet term.
    """
    T, p, e = float(temperature), float(dry_pressure_hpa), float(water_vapour_pressure_hpa)
    return 77.6 * p / T + 72.0 * e / T + 3.75e5 * e / (T * T)


def saturation_vapour_pressure(temperature: float, pressure_hpa: float = 1013.25,
                               over_ice: bool = False) -> float:
    """Saturation water vapour pressure e_s (hPa) over water or ice [ITU-R P.453-14 eqs. (9)-(10)].

        e_s = EF a exp[(b - t/d) t / (t + c)],   t in degC

    with the enhancement factor EF for moist air at total pressure P. Over
    water: -40 to +50 degC; over ice: -80 to 0 degC.
    """
    if over_ice:
        t = _celsius(temperature, -80.0, 0.0, "saturation over ice", "ITU-R P.453-14")
        a, b, c, d = 6.1115, 23.036, 279.82, 333.7
        EF = 1 + 1e-4 * (2.2 + pressure_hpa * (0.0383 + 6.4e-6 * t * t))
    else:
        t = _celsius(temperature, -40.0, 50.0, "saturation over water", "ITU-R P.453-14")
        a, b, c, d = 6.1121, 18.678, 257.14, 234.5
        EF = 1 + 1e-4 * (7.2 + pressure_hpa * (0.0320 + 5.9e-6 * t * t))
    return EF * a * math.exp((b - t / d) * t / (t + c))


@dataclass(frozen=True)
class Atmosphere(DiluteMedium):
    """Clear air: oxygen, nitrogen and water vapour [ITU-R P.676-13 Annex 1; ITU-R P.453-14].

    Parameters
    ----------
    temperature : K (default 288.15, 15 degC)
    pressure_hpa : total (barometric) pressure, hPa (default 1013.25). The
        dry-air pressure P.676 uses is ``pressure_hpa`` minus the water vapour
        pressure.
    water_vapour_density_g_m3 : g/m^3 (default 7.5, the ITU-R reference
        surface value [ITU-R P.835-7]). 0 is dry air.

    Notes
    -----
    The complex refractivity is

        N(f) = N0 + N'(f) - j N''(f)

    with N0 the static refractivity [ITU-R P.453-14], and N'(f), N''(f) the
    dispersive and absorptive parts of 44 oxygen lines, 35 water vapour
    lines (the last a pseudo-line for the wet continuum) and the dry
    continuum, summed line by line [ITU-R P.676-13 Annex 1 §1 eqs. (1)-(9),
    §3 eqs. (24)-(25); Liebe 1989]. Annex 1 covers 1 to 1000 GHz; below 1 GHz
    the result is still N0 plus the continuum tails, which is how the
    recommendation's own figures extend, but a warning says so.

    This is the corrected and completed form of LyceanEM 0.1's
    ``calculate_atmospheric_propagation_constant``, which raised a
    TypeError on every call. Its helpers used an older line table, took the
    water vapour pressure as 0.62 times the total pressure, counted the line
    shape's f/f_i twice and left out the dry continuum and the Zeeman and
    Doppler widths (1.0 dB/km of oxygen absorption at 60 GHz, against 14.5),
    and took pressure in Pa and the vapour density as a fraction of the
    saturation pressure in the refractivity (n - 1 = 0.085 at sea level,
    against 0.00032).

    Examples
    --------
    >>> air = Atmosphere()                       # 15 degC, 1013.25 hPa, 7.5 g/m^3
    >>> round(air.specific_attenuation(60e9), 1) # dB/km at the oxygen complex
    14.7
    >>> gamma = air.propagation_constant(5.8e9)  # alpha + j beta, 1/m
    """

    temperature: float = 288.15
    pressure_hpa: float = 1013.25
    water_vapour_density_g_m3: float = 7.5

    def __post_init__(self) -> None:
        for name in ("temperature", "pressure_hpa", "water_vapour_density_g_m3"):
            v = getattr(self, name)
            if not np.isfinite(v) or v < 0:
                raise InputError(f"Atmosphere.{name} must be finite and >= 0; got {v}")
            object.__setattr__(self, name, float(v))
        if self.temperature <= 0 or self.pressure_hpa <= 0:
            raise InputError("Atmosphere.temperature (K) and pressure_hpa must be positive")
        if self.water_vapour_pressure_hpa >= self.pressure_hpa:
            raise InputError(f"the water vapour pressure ({self.water_vapour_pressure_hpa:.4g} hPa) "
                             f"must be below the total pressure ({self.pressure_hpa:.4g} hPa)")

    # -- state -----------------------------------------------------------------------------
    @property
    def water_vapour_pressure_hpa(self) -> float:
        """e = rho T / 216.7 (hPa) [ITU-R P.676-13 eq. (4); ITU-R P.453-14 eq. (8)]."""
        return self.water_vapour_density_g_m3 * self.temperature / 216.7

    @property
    def dry_pressure_hpa(self) -> float:
        """p = P - e (hPa), the dry-air pressure of P.676."""
        return self.pressure_hpa - self.water_vapour_pressure_hpa

    @property
    def relative_humidity(self) -> float:
        """Relative humidity over water, percent [ITU-R P.453-14 eq. (9)]."""
        return 100.0 * self.water_vapour_pressure_hpa / saturation_vapour_pressure(
            self.temperature, self.pressure_hpa)

    @classmethod
    def from_relative_humidity(cls, relative_humidity: float, temperature: float = 288.15,
                               pressure_hpa: float = 1013.25, over_ice: bool = False) -> Atmosphere:
        """Air at a relative humidity (percent): e = H e_s / 100, rho = 216.7 e / T [ITU-R P.453-14]."""
        if not 0 <= relative_humidity <= 100:
            raise InputError(f"relative_humidity is in percent, 0 to 100; got {relative_humidity}")
        e = relative_humidity / 100.0 * saturation_vapour_pressure(temperature, pressure_hpa, over_ice)
        return cls(temperature, pressure_hpa, 216.7 * e / temperature)

    @classmethod
    def standard(cls, altitude: float = 0.0) -> Atmosphere:
        """Air at a geometric altitude (m) of the ITU-R mean annual global reference atmosphere.

        Temperature and pressure from the U.S. Standard Atmosphere 1976 and
        water vapour 7.5 exp(-h / 2 km) g/m^3 down to a mixing ratio of 2e-6
        [ITU-R P.835-7 Annex 1 §1]; see :func:`reference_atmosphere`.
        """
        T, P, rho = reference_atmosphere(altitude)
        return cls(float(T), float(P), float(rho))

    # -- refractivity ----------------------------------------------------------------------
    def static_refractivity(self) -> float:
        """N0, the non-dispersive refractivity (ppm) [ITU-R P.453-14]."""
        return static_refractivity(self.temperature, self.dry_pressure_hpa,
                                   self.water_vapour_pressure_hpa)

    def gas_refractivities(self, frequency):
        """(N_dry, N_water): the dispersive parts N'(f) - j N''(f) of dry air and of water vapour (ppm).

        N_dry holds the oxygen lines and the dry continuum, N_water the water
        vapour lines; neither includes N0. Their imaginary parts give P.676's
        gamma_o and gamma_w: ``-DB_KM_PER_GHZ_PPM * f_GHz * N.imag`` dB/km.
        """
        f = _f_ghz(frequency)
        _check_range("ITU-R P.676 Annex 1", f, 1.0, 1000.0, "ITU-R P.676-13")
        n_dry, n_wet = _gas_refractivity(f, self.dry_pressure_hpa, self.water_vapour_pressure_hpa,
                                         self.temperature)
        return _shape_like(frequency, np.conj(n_dry)), _shape_like(frequency, np.conj(n_wet))

    def refractivity(self, frequency):
        """N0 + N'(f) - j N''(f) (ppm)."""
        n_dry, n_wet = self.gas_refractivities(frequency)
        return _shape_like(frequency, self.static_refractivity() + np.asarray(n_dry)
                           + np.asarray(n_wet))

    def phase_dispersion(self, frequency):
        """The phase of the dispersive refractivity alone, deg/km [ITU-R P.676-13 §3 eq. (24)].

        P.676's sign: positive for a phase lead relative to a wave travelling
        at N0. Exact constant (1.20083) in place of the printed 1.2008.
        """
        f = _f_ghz(frequency)
        n_dry, n_wet = self.gas_refractivities(frequency)
        return _shape_like(frequency, -DEG_KM_PER_GHZ_PPM * f * np.real(np.asarray(n_dry)
                                                                         + np.asarray(n_wet)))


# ----------------------------------------------------------------------------
# ITU-R P.835-7: reference atmosphere
# ----------------------------------------------------------------------------
_R_EARTH_GP = 6356.766          # km, geopotential radius of the U.S. Standard Atmosphere 1976
_G_M_R = 34.1632                # g0 M0 / R*, K/km


def reference_atmosphere(altitude):
    """(T K, P hPa, rho g/m^3) of the ITU-R mean annual global reference atmosphere.

    ``altitude`` is geometric height above mean sea level in metres, 0 to
    100 km, scalar or array [ITU-R P.835-7 Annex 1 §1]:

    * up to 86 km, temperature and pressure in seven layers of geopotential
      height h' = 6356.766 h / (6356.766 + h), each with a constant lapse
      rate L and P = P_b (T_b / T)^(34.1632 / L) (or an exponential where
      L = 0), from the U.S. Standard Atmosphere 1976;
    * 86 to 100 km, the recommendation's fitted temperature and
      ln P = a0 + a1 h + a2 h^2 + a3 h^3 + a4 h^4;
    * water vapour rho = 7.5 exp(-h / 2 km) g/m^3 until the mixing ratio
      e / P falls to 2e-6, and rho = 2e-6 P 216.7 / T above.
    """
    h = np.asarray(altitude, float) / 1e3
    if not np.all(np.isfinite(h)) or np.any(h < 0) or np.any(h > 100):
        raise InputError(f"altitude must be 0 to 100e3 m (ITU-R P.835-7); got {altitude}")
    hp = _R_EARTH_GP * h / (_R_EARTH_GP + h)
    # layer base geopotential height, base temperature, base pressure, lapse rate (K/km')
    layers = [(0.0, 288.15, 1013.25, -6.5), (11.0, 216.65, 226.3226, 0.0),
              (20.0, 216.65, 54.74980, 1.0), (32.0, 228.65, 8.680422, 2.8),
              (47.0, 270.65, 1.109106, 0.0), (51.0, 270.65, 0.6694167, -2.8),
              (71.0, 214.65, 0.03956649, -2.0)]
    T = np.empty_like(h)
    P = np.empty_like(h)
    for i, (hb, Tb, Pb, L) in enumerate(layers):
        top = layers[i + 1][0] if i + 1 < len(layers) else np.inf
        m = (hp >= hb) & (hp < top) & (h <= 86.0)
        Ti = Tb + L * (hp[m] - hb)
        T[m] = Ti
        P[m] = Pb * np.exp(-_G_M_R * (hp[m] - hb) / Tb) if L == 0 else Pb * (Tb / Ti) ** (_G_M_R / L)
    up = h > 86.0
    if np.any(up):
        z = h[up]
        T[up] = np.where(z <= 91.0, 186.8673,
                         263.1905 - 76.3232 * np.sqrt(np.clip(1 - ((z - 91.0) / 19.9429) ** 2, 0, None)))
        P[up] = np.exp(95.571899 - 4.011801 * z + 6.424731e-2 * z ** 2 - 4.789660e-4 * z ** 3
                       + 1.340543e-6 * z ** 4)
    rho = np.maximum(7.5 * np.exp(-h / 2.0), 2e-6 * P * 216.7 / T)
    if np.ndim(altitude) == 0:
        return float(T), float(P), float(rho)
    return T, P, rho


def atmospheric_propagation_constant(frequency, temperature: float = 288.15,
                                     pressure_hpa: float = 1013.25,
                                     water_vapour_density_g_m3: float = 7.5):
    """gamma = alpha + j beta (Np/m, rad/m) of clear air [ITU-R P.676-13; ITU-R P.453-14].

    The 0.2 form of 0.1's ``calculate_atmospheric_propagation_constant``,
    in SI units (Hz, K); see :class:`Atmosphere`. Same as
    ``Atmosphere(temperature, pressure_hpa, water_vapour_density_g_m3).propagation_constant(frequency)``.
    """
    return Atmosphere(temperature, pressure_hpa, water_vapour_density_g_m3).propagation_constant(
        frequency)


# ----------------------------------------------------------------------------
# ITU-R P.840-9: clouds and fog
# ----------------------------------------------------------------------------
def _water_p840(f_ghz, T):
    """Double-Debye permittivity of liquid water, eps' - j eps'' [ITU-R P.840-9 eqs. (4)-(10)]."""
    th = 300.0 / T
    e0 = 77.66 + 103.3 * (th - 1)
    e1 = 0.0671 * e0
    e2 = 3.52
    fp = 20.20 - 146 * (th - 1) + 316 * (th - 1) ** 2
    fs = 39.8 * fp
    re = (e0 - e1) / (1 + (f_ghz / fp) ** 2) + (e1 - e2) / (1 + (f_ghz / fs) ** 2) + e2
    im = (f_ghz * (e0 - e1) / (fp * (1 + (f_ghz / fp) ** 2))
          + f_ghz * (e1 - e2) / (fs * (1 + (f_ghz / fs) ** 2)))
    return re - 1j * im


@dataclass(frozen=True)
class Cloud(DiluteMedium):
    """Liquid-water cloud or fog [ITU-R P.840-9 Annex 1 §2].

    Parameters
    ----------
    liquid_water_density_g_m3 : g/m^3. Typical values: 0.05 (medium fog,
        about 300 m visibility), 0.5 (thick fog, about 50 m) [ITU-R P.840-9
        §1], up to about 1-2 g/m^3 in cumulus.
    temperature : of the liquid water, K (default 288.15).

    Notes
    -----
    Droplets much smaller than the wavelength (below 0.1 mm) scatter in the
    Rayleigh limit, so a cloud is a dilute suspension of water spheres with
    the Clausius-Mossotti refractivity

        N = 1.5 rho_l (eps_w - 1) / (eps_w + 2)   (ppm, rho_l in g/m^3)

    [Liebe et al. 1991; van de Hulst 1957 ch. 6], eps_w from P.840's
    double-Debye model. Its imaginary part reproduces P.840's specific
    attenuation K_l rho_l exactly, K_l = 0.819 f / (eps''(1 + eta^2)) with
    eta = (2 + eps') / eps''; its real part is the matching phase. Valid
    1 to 200 GHz [ITU-R P.840-9 §1].
    """

    liquid_water_density_g_m3: float
    temperature: float = 288.15

    def __post_init__(self) -> None:
        if not np.isfinite(self.liquid_water_density_g_m3) or self.liquid_water_density_g_m3 < 0:
            raise InputError(f"liquid_water_density_g_m3 must be >= 0; got {self.liquid_water_density_g_m3}")
        if not np.isfinite(self.temperature) or self.temperature <= 0:
            raise InputError(f"Cloud.temperature is in kelvin and must be positive; got {self.temperature}")

    def water_permittivity(self, frequency):
        """eps_w = eps' - j eps'' of the droplets [ITU-R P.840-9 eqs. (4)-(10)]."""
        return _shape_like(frequency, _water_p840(_f_ghz(frequency), self.temperature))

    def specific_attenuation_coefficient(self, frequency):
        """K_l, (dB/km)/(g/m^3), exactly as P.840-9 eqs. (2)-(3) print it (0.819)."""
        ew = np.asarray(self.water_permittivity(frequency))
        eta = (2 + ew.real) / -ew.imag
        return _shape_like(frequency, 0.819 * _f_ghz(frequency) / (-ew.imag * (1 + eta * eta)))

    def refractivity(self, frequency):
        f = _f_ghz(frequency)
        _check_range("ITU-R P.840 (Rayleigh)", f, 1.0, 200.0, "ITU-R P.840-9")
        ew = _water_p840(f, self.temperature)
        return _shape_like(frequency, 1.5 * self.liquid_water_density_g_m3 * (ew - 1) / (ew + 2))


# ----------------------------------------------------------------------------
# ITU-R P.838-3: rain
# ----------------------------------------------------------------------------
# (a_j, b_j, c_j) rows, then (m, c): Tables 1-4 of P.838-3
_P838 = {
    "kH": ([(-5.33980, -0.10008, 1.13098), (-0.35351, 1.26970, 0.45400),
            (-0.23789, 0.86036, 0.15354), (-0.94158, 0.64552, 0.16817)], (-0.18961, 0.71147)),
    "kV": ([(-3.80595, 0.56934, 0.81061), (-3.44965, -0.22911, 0.51059),
            (-0.39902, 0.73042, 0.11899), (0.50167, 1.07319, 0.27195)], (-0.16398, 0.63297)),
    "aH": ([(-0.14318, 1.82442, -0.55187), (0.29591, 0.77564, 0.19822),
            (0.32177, 0.63773, 0.13164), (-5.37610, -0.96230, 1.47828),
            (16.1721, -3.29980, 3.43990)], (0.67849, -1.95537)),
    "aV": ([(-0.07771, 2.33840, -0.76284), (0.56727, 0.95545, 0.54039),
            (-0.20238, 1.14520, 0.26809), (-48.2991, 0.791669, 0.116226),
            (48.5833, 0.791459, 0.116479)], (-0.053739, 0.83433)),
}


def _p838_fit(name: str, lf: np.ndarray) -> np.ndarray:
    rows, (m, c) = _P838[name]
    s = sum(a * np.exp(-((lf - b) / cc) ** 2) for a, b, cc in rows) + m * lf + c
    return 10.0 ** s if name[0] == "k" else s


def rain_coefficients(frequency, elevation_deg: float = 0.0, tilt_deg: float = 45.0):
    """(k, alpha) of gamma_R = k R^alpha [ITU-R P.838-3 eqs. (2)-(5)].

    elevation_deg : path elevation theta. tilt_deg : polarisation tilt tau
    from horizontal (0 horizontal, 90 vertical, 45 circular).
    """
    f = _f_ghz(frequency)
    lf = np.log10(f)
    kH, kV = _p838_fit("kH", lf), _p838_fit("kV", lf)
    aH, aV = _p838_fit("aH", lf), _p838_fit("aV", lf)
    c = math.cos(math.radians(elevation_deg)) ** 2 * math.cos(math.radians(2 * tilt_deg))
    k = (kH + kV + (kH - kV) * c) / 2
    alpha = (kH * aH + kV * aV + (kH * aH - kV * aV) * c) / (2 * k)
    return _shape_like(frequency, k), _shape_like(frequency, alpha)


@dataclass(frozen=True)
class Rain(DiluteMedium):
    """Rain at a rate R (mm/h): specific attenuation gamma_R = k R^alpha [ITU-R P.838-3].

    Parameters
    ----------
    rate_mm_h : rain rate, mm/h (e.g. 5 moderate, 25 heavy, 100 tropical
        downpour).
    elevation_deg : elevation of the path (default 0, a horizontal link).
    tilt_deg : polarisation tilt from horizontal (default 45, which P.838
        uses for circular polarisation; 0 horizontal, 90 vertical).

    Notes
    -----
    The coefficients are P.838's fits, 1 to 1000 GHz. Rain is an
    effective medium for the coherent wave, whose extinction is the
    specific attenuation [van de Hulst 1957 ch. 4], so it enters here as
    N'' = gamma_R / (0.18204 f_GHz) with N' = 0: P.838 gives the attenuation
    and not the rain's small phase shift, nor its depolarisation, which is
    why one medium holds one polarisation.
    """

    rate_mm_h: float
    elevation_deg: float = 0.0
    tilt_deg: float = 45.0

    def __post_init__(self) -> None:
        if not np.isfinite(self.rate_mm_h) or self.rate_mm_h < 0:
            raise InputError(f"rate_mm_h must be >= 0; got {self.rate_mm_h}")
        if not -90 <= self.elevation_deg <= 90:
            raise InputError(f"elevation_deg must be -90 to 90; got {self.elevation_deg}")

    def refractivity(self, frequency):
        f = _f_ghz(frequency)
        _check_range("ITU-R P.838", f, 1.0, 1000.0, "ITU-R P.838-3")
        k, a = rain_coefficients(frequency, self.elevation_deg, self.tilt_deg)
        gamma = np.asarray(k) * self.rate_mm_h ** np.asarray(a)              # dB/km
        return _shape_like(frequency, -1j * gamma / (DB_KM_PER_GHZ_PPM * f))


# ----------------------------------------------------------------------------
# ITU-R P.527-6: water, sea water and ice
# ----------------------------------------------------------------------------
def _water_p527(f_ghz, t_c, salinity=0.0):
    """(eps' - j eps'' without conductivity) of pure or sea water [ITU-R P.527-6 eqs. (6)-(21)]."""
    th = 300.0 / (t_c + 273.15) - 1
    es = 77.66 + 103.3 * th
    e1 = 0.0671 * es
    einf = 3.52 - 7.52 * th
    f1 = 20.20 - 146.4 * th + 316 * th * th
    f2 = 39.8 * f1
    if salinity:
        S, T = salinity, t_c
        es = es * math.exp(-3.33330e-3 * S + 4.74868e-6 * S * S)
        f1 = f1 * (1 + S * (2.3232e-3 - 7.9208e-5 * T + 3.6764e-6 * T ** 2
                            + 3.5594e-7 * T ** 3 + 8.9795e-9 * T ** 4))
        e1 = e1 * math.exp(-6.28908e-3 * S + 1.76032e-4 * S * S - 9.22144e-5 * T * S)
        f2 = f2 * (1 + S * (-1.99723e-2 + 1.81176e-4 * T))
        einf = einf * (1 + S * (-2.04265e-3 + 1.57883e-4 * T))
    x1, x2 = f_ghz / f1, f_ghz / f2
    re = (es - e1) / (1 + x1 * x1) + (e1 - einf) / (1 + x2 * x2) + einf
    im = x1 * (es - e1) / (1 + x1 * x1) + x2 * (e1 - einf) / (1 + x2 * x2)
    return re - 1j * im


def sea_water_conductivity(temperature: float, salinity_g_kg: float = 35.0) -> float:
    """sigma_sw (S/m) of sea water [ITU-R P.527-6 eqs. (22)-(27)].

    sigma_35(T) R_15(S) R_T15(T, S): 4.2914 S/m at 15 degC and S = 35, the
    conductivity of standard sea water.
    """
    T, S = float(temperature) - 273.15, float(salinity_g_kg)
    s35 = 2.903602 + 8.607e-2 * T + 4.738817e-4 * T ** 2 - 2.991e-6 * T ** 3 + 4.3047e-9 * T ** 4
    r15 = S * (37.5109 + 5.45216 * S + 1.4409e-2 * S * S) / (1004.75 + 182.283 * S + S * S)
    a0 = (6.9431 + 3.2841 * S - 9.9486e-2 * S * S) / (84.850 + 69.024 * S + S * S)
    a1 = 49.843 - 0.2276 * S + 0.198e-2 * S * S
    return s35 * r15 * (1 + a0 * (T - 15) / (a1 + T))


@dataclass(frozen=True)
class Water(DispersiveMedium):
    """Pure (fresh) liquid water, double-Debye [ITU-R P.527-6 Annex 1 §5.1.1].

    temperature : K (default 293.15); the model covers -4 to 40 degC and
    up to 1000 GHz.
    """

    temperature: float = 293.15

    def eps_r(self, frequency):
        t = _celsius(self.temperature, -4.0, 40.0, "Water", "ITU-R P.527-6")
        return _shape_like(frequency, _water_p527(_f_ghz(frequency), t))


@dataclass(frozen=True)
class SeaWater(DispersiveMedium):
    """Sea water, double-Debye with salinity and ionic conductivity [ITU-R P.527-6 Annex 1 §5.1.2].

    Parameters
    ----------
    temperature : K (default 293.15); the model covers -4 to 40 degC.
    salinity_g_kg : g/kg (ppt), default 35; the model covers 0 to 40 g/kg.

    Notes
    -----
    Valid up to 1000 GHz. eps_r = eps_sw - j sigma_sw / (w eps0); P.527 prints the conductivity
    term as 18 sigma / f_GHz, here the exact 17.975 sigma / f_GHz.
    """

    temperature: float = 293.15
    salinity_g_kg: float = 35.0

    def __post_init__(self) -> None:
        if not 0 <= self.salinity_g_kg <= 40:
            _warn(f"SeaWater is defined for 0 to 40 g/kg [ITU-R P.527-6]; got {self.salinity_g_kg}")

    @property
    def conductivity(self) -> float:
        """sigma_sw, S/m."""
        return sea_water_conductivity(self.temperature, self.salinity_g_kg)

    def eps_r(self, frequency):
        t = _celsius(self.temperature, -4.0, 40.0, "SeaWater", "ITU-R P.527-6")
        f = _f_ghz(frequency)
        eps = _water_p527(f, t, self.salinity_g_kg)
        return _shape_like(frequency, eps - 1j * self.conductivity / (2 * math.pi * f * 1e9 * EPS0))


@dataclass(frozen=True)
class Ice(DispersiveMedium):
    """Pure ice [ITU-R P.527-6 Annex 1 §5.1.3].

        eps' = 3.1884 + 9.1e-4 t,   eps'' = A / f + B f   (t in degC, f in GHz)

    with A, B from the temperature (the Hufford/Matzler form that P.527
    adopts). temperature : K (default 263.15); -60 to 0 degC, up to 1000 GHz.
    """

    temperature: float = 263.15

    def eps_r(self, frequency):
        t = _celsius(self.temperature, -60.0, 0.0, "Ice", "ITU-R P.527-6")
        f = _f_ghz(frequency)
        T = t + 273.15
        th = 300.0 / T - 1
        tau = 335.0 / T
        A = (0.00504 + 0.0062 * th) * math.exp(-22.1 * th)
        B = (0.0207 / T) * math.exp(-tau) / (math.exp(-tau) - 1) ** 2 + 1.16e-11 * f * f \
            + math.exp(-9.963 + 0.0372 * t)
        return _shape_like(frequency, (3.1884 + 9.1e-4 * t) - 1j * (A / f + B * f))


# ----------------------------------------------------------------------------
# ITU-R P.2040-4: building materials
# ----------------------------------------------------------------------------
# name: rows of (a, b, c, d, f_lo GHz, f_hi GHz), in the order of Table 3.
# eps' = a f^b, sigma = c f^d (S/m), f in GHz. Rows of one name are separate
# measurements of the same class of material; the ranges are indicative,
# except for the three ground types, which must stay within 1-10 GHz.
_P2040 = {
    "concrete": [(5.24, 0, 0.0462, 0.7822, 1, 100), (5.17, 0, 0.0145, 1.0900, 110, 330)],
    "brick": [(3.91, 0, 0.0238, 0.16, 1, 40), (4.15, 0, 0.0006, 1.5712, 110, 330)],
    "plasterboard": [(2.73, 0, 0.0085, 0.9395, 1, 100), (2.56, 0, 0.0001, 1.7799, 110, 330),
                     (2.65, 0, 0.0002, 1.598, 100, 400)],
    "wood": [(1.99, 0, 0.0047, 1.0718, 0.001, 100), (1.82, 0, 0.0040, 1.0761, 110, 330),
             (2.1183, 0, 0.0055, 1.1113, 100, 400)],
    "glass": [(6.31, 0, 0.0036, 1.3394, 0.1, 100), (5.79, 0, 0.0004, 1.658, 220, 450),
              (6.5767, 0, 0.0012, 1.4697, 100, 400)],
    "clear_acrylic": [(2.58, 0, 0.0001, 1.6524, 110, 330)],
    "ceiling_board": [(1.48, 0, 0.0011, 1.0750, 1, 100), (1.52, 0, 0.0029, 1.029, 220, 450),
                      (1.2567, 0, 0.00013, 1.454, 100, 400)],
    "chipboard": [(2.58, 0, 0.0217, 0.7800, 1, 100), (2.16, 0, 0.0023, 1.359, 100, 200)],
    "plywood": [(2.71, 0, 0.33, 0, 1, 40), (1.94, 0, 0.0067, 0.9982, 110, 330),
                (2.17, 0, 0.0063, 1.045, 100, 400)],
    "marble": [(7.074, 0, 0.0055, 0.9262, 1, 60), (7.94, 0, 0.0001, 1.7330, 110, 330),
               (8.62, 0, 0.0027, 1.15, 100, 400)],
    "floorboard": [(3.66, 0, 0.0044, 1.3515, 50, 100), (5.27, 0, 2.22e-17, 7.3413, 220, 300),
                   (5.27, 0, 0.0003, 2.0298, 300, 400), (5.27, 0, 49.8726, 0, 400, 450),
                   (3.1575, 0, 0.001675, 1.32775, 100, 400)],
    "vinyl_tile": [(3.62, 0, 0.0051, 0.8422, 1, 40)],
    "carpet_tile": [(2.08, 0, 0.0009, 0.8200, 1, 40)],
    "asphalt_concrete": [(4.83, 0, 0.0108, 1.3969, 1, 40)],
    "metal": [(1, 0, 1e7, 0, 1, 100)],
    "very_dry_ground": [(3, 0, 0.00015, 2.52, 1, 10)],
    "medium_dry_ground": [(15, -0.1, 0.035, 1.63, 1, 10)],
    "wet_ground": [(30, -0.4, 0.15, 1.30, 1, 10)],
}
_GROUND = ("very_dry_ground", "medium_dry_ground", "wet_ground")


@dataclass(frozen=True)
class BuildingMaterial(DispersiveMedium):
    """A building material or ground type of ITU-R P.2040-4 Table 3.

        eps' = a f^b,   sigma = c f^d (S/m),   eps_r = eps' - j sigma / (w eps0)

    with f in GHz [ITU-R P.2040-4 eqs. (10)-(11), (57)-(58)]. P.2040 prints
    the conductivity term as 17.98 sigma / f_GHz; this is the exact form.

    Parameters
    ----------
    name : one of :meth:`names`, e.g. ``"concrete"``, ``"brick"``,
        ``"plasterboard"``, ``"wood"``, ``"glass"``, ``"wet_ground"``.
    variant : which row of the table for that name (default 0, the first
        listed, which for most materials is the 1-100 GHz fit). Use
        :meth:`for_frequency` to pick the row whose range covers a frequency.

    Notes
    -----
    Outside a row's indicative range a warning is given; the three ground
    types raise outside 1-10 GHz, as the recommendation requires. The
    materials are non-magnetic.
    """

    name: str
    variant: int = 0

    def __post_init__(self) -> None:
        key = self.name.strip().lower().replace(" ", "_").replace("-", "_")
        if key not in _P2040:
            raise InputError(f"unknown material {self.name!r}; ITU-R P.2040-4 has "
                             f"{', '.join(_P2040)}")
        if not 0 <= self.variant < len(_P2040[key]):
            raise InputError(f"{key} has rows 0 to {len(_P2040[key]) - 1}; got variant={self.variant}")
        object.__setattr__(self, "name", key)

    @staticmethod
    def names() -> list:
        """Every material in ITU-R P.2040-4 Table 3."""
        return list(_P2040)

    @staticmethod
    def rows(name: str) -> list:
        """The table rows for a material: dicts of a, b, c, d and frequency_range (Hz)."""
        m = BuildingMaterial(name)
        return [{"variant": i, "a": a, "b": b, "c": c, "d": d, "frequency_range": (lo * 1e9, hi * 1e9)}
                for i, (a, b, c, d, lo, hi) in enumerate(_P2040[m.name])]

    @classmethod
    def for_frequency(cls, name: str, frequency: float) -> BuildingMaterial:
        """The first row of ``name`` whose indicative range covers ``frequency`` (Hz)."""
        for row in cls.rows(name):
            lo, hi = row["frequency_range"]
            if lo <= frequency <= hi:
                return cls(name, row["variant"])
        raise InputError(f"no row of {name} in ITU-R P.2040-4 covers {frequency / 1e9:g} GHz")

    @property
    def frequency_range(self) -> Tuple[float, float]:
        """The row's indicative frequency range (Hz)."""
        lo, hi = _P2040[self.name][self.variant][4:]
        return lo * 1e9, hi * 1e9

    def conductivity(self, frequency):
        """sigma = c f^d (S/m)."""
        a, b, c, d, lo, hi = _P2040[self.name][self.variant]
        return _shape_like(frequency, c * _f_ghz(frequency) ** d)

    def eps_r(self, frequency):
        a, b, c, d, lo, hi = _P2040[self.name][self.variant]
        f = _f_ghz(frequency)
        if np.any(f < lo) or np.any(f > hi):
            msg = (f"{self.name} (row {self.variant}) is fitted from {lo:g} to {hi:g} GHz "
                   f"[ITU-R P.2040-4 Table 3]; evaluated at {np.min(f):.4g}-{np.max(f):.4g} GHz")
            if self.name in _GROUND:
                raise InputError(msg + "; the ground types must not be used outside 1-10 GHz")
            _warn(msg)
        return _shape_like(frequency, a * f ** b - 1j * c * f ** d / (2 * math.pi * f * 1e9 * EPS0))


__all__ = [
    "DispersiveMedium", "DiluteMedium", "Mixture", "Atmosphere", "Cloud", "Rain", "Water",
    "SeaWater", "Ice", "BuildingMaterial", "atmospheric_propagation_constant",
    "reference_atmosphere", "static_refractivity", "saturation_vapour_pressure",
    "rain_coefficients", "sea_water_conductivity", "DB_KM_PER_GHZ_PPM", "DEG_KM_PER_GHZ_PPM",
]
