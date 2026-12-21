"""
Surface materials: the local operators that turn incident fields into equivalent currents.

Each material is applied at every sample of a scattering surface in the
local tangent-plane (physical-optics) approximation [AEE §7.10-7.11; Knott
et al.]. A material belongs to a whole surface (:class:`PEC`,
:class:`Impedance`, :class:`TensorImpedance`, :class:`LayerStack`) or is
given triangle by triangle (:class:`CellImpedance`,
:class:`CellTensorImpedance`, :class:`CellMaterials`). Tabulated metasurface
cells (metatoms) are realised as one equivalent tensor impedance per
triangle by :mod:`lyceanem.holography`; transmission through slabs is
planned. See :doc:`/theory/surface_operators`.

:class:`Physics` selects which scattering mechanisms a model adds to
physical optics. Its defaults keep the fastest path: a mesh with no material
is a perfect conductor and carries electric currents only.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Mapping, Optional, Sequence

import numpy as np

from . import _validate as V
from .errors import InputError, NotSupportedError


@dataclass(frozen=True)
class PEC:
    """Perfect electric conductor: J = 2 n x H_inc on the lit side, M = 0 [AEE §7.10-7.11]."""

    def _core(self) -> dict:
        return {"type": "pec"}


@dataclass(frozen=True)
class Impedance:
    """Isotropic surface impedance (Leontovich boundary), ohms.

    E_tan = Zs H_tan x n, with oblique TE/TM wave impedances eta cos(theta) and
    eta / cos(theta) and the local angle taken from the Poynting vector
    [Senior & Volakis 1995; AEE §14.2-14.3]. Valid for surfaces whose
    interior is lossy or high-index (abs(N) >> 1). ``surface_impedance`` = 0 is
    a perfect conductor.
    """

    surface_impedance: complex

    def __post_init__(self) -> None:
        z = complex(self.surface_impedance)
        if not np.isfinite(z) or z.real < 0:
            raise InputError(f"surface_impedance must be finite with Re >= 0 (passive); got {z}")
        object.__setattr__(self, "surface_impedance", z)

    def _core(self) -> dict:
        return {"type": "impedance", "Zs": self.surface_impedance}


@dataclass(frozen=True, eq=False)
class CellImpedance:
    """A surface impedance for every triangle of a mesh, ohms.

    Parameters
    ----------
    surface_impedance : (T,) complex
        One Leontovich impedance per triangle, in the order of
        ``mesh.triangles``. 0 marks a perfectly conducting triangle.

    Each triangle is treated exactly as a surface of :class:`Impedance` with
    its own value (same boundary condition, same local TE/TM model [Senior &
    Volakis 1995; AEE §14.2-14.3]); triangles with impedance 0 use the PEC
    operator J = 2 n x H itself [AEE §7.10-7.11], so they also qualify for
    edge currents and creeping waves. The values travel with the samples into
    the fused kernels and are gathered per sample, so a surface with thousands
    of different cells costs the same as a uniform one.

    The boundary between cells of different impedance is a discontinuity that
    diffracts; that contribution is not modelled (see
    :doc:`/theory/surface_operators`).
    """

    surface_impedance: np.ndarray

    def __post_init__(self) -> None:
        z = np.array(self.surface_impedance, dtype=complex, copy=True)
        if z.ndim != 1 or z.size == 0:
            raise InputError(f"surface_impedance must be a 1-D array with one value per triangle; "
                             f"got shape {z.shape}")
        if not np.all(np.isfinite(z)) or np.any(z.real < 0):
            bad = int(np.flatnonzero(~np.isfinite(z) | (z.real < 0))[0])
            raise InputError(f"surface_impedance must be finite with Re >= 0 (passive); "
                             f"cell {bad} is {z[bad]}")
        z.flags.writeable = False
        object.__setattr__(self, "surface_impedance", z)

    def __len__(self) -> int:
        return len(self.surface_impedance)

    def __repr__(self) -> str:
        z = self.surface_impedance
        return f"CellImpedance({len(z)} cells, {int(np.sum(z == 0))} PEC)"

    @classmethod
    def uniform(cls, n_cells: int, surface_impedance: complex = 0.0) -> CellImpedance:
        """The same impedance on ``n_cells`` triangles (0 = PEC); a starting point to edit."""
        if int(n_cells) < 1:
            raise InputError(f"n_cells must be >= 1; got {n_cells}")
        return cls(np.full(int(n_cells), complex(surface_impedance)))

    @classmethod
    def from_ids(cls, ids, materials: Mapping) -> CellImpedance:
        """From an integer id per triangle and a table ``{id: material}``.

        ``ids`` is typically a gmsh physical-group or CAD-part tag stored as
        mesh cell data. Each table value is a :class:`PEC`, an
        :class:`Impedance` or a number (ohms). Every id present needs an
        entry.
        """
        ids = np.asarray(ids)
        if ids.ndim != 1 or ids.size == 0:
            raise InputError(f"ids must be a 1-D array with one id per triangle; got shape {ids.shape}")
        z = np.zeros(len(ids), complex)
        for key in np.unique(ids):
            k = key.item()
            if k not in materials:
                raise InputError(f"no material given for cell id {k!r}; ids present: "
                                 f"{np.unique(ids).tolist()}")
            z[ids == key] = _as_impedance(materials[k])
        return cls(z)

    def subset(self, index) -> CellImpedance:
        """The impedances of selected triangles (index array, slice or boolean mask)."""
        return CellImpedance(self.surface_impedance[index])

    @property
    def is_pec(self) -> np.ndarray:
        """Boolean (T,): triangles that are perfect conductors."""
        return self.surface_impedance == 0

    def _core(self) -> dict:
        return {"type": "cell_impedance", "Zs": self.surface_impedance}


def _as_impedance(material) -> complex:
    """Surface impedance (ohms) of a PEC, an Impedance or a plain number."""
    if isinstance(material, PEC):
        return 0.0
    if isinstance(material, Impedance):
        return material.surface_impedance
    if isinstance(material, (int, float, complex, np.number)) and not isinstance(material, bool):
        return Impedance(complex(material)).surface_impedance
    raise InputError(f"expected PEC, Impedance or an impedance in ohms; got {material!r}")


# ----------------------------------------------------------------------------
# Tensor impedances and layer stacks
# ----------------------------------------------------------------------------
_EPS0 = 8.8541878188e-12

# what every material reports per triangle: see _cells()
_KIND_PEC, _KIND_Z, _KIND_STACK = 0, 1, 2


def _tangent_axes(normals: np.ndarray, axis) -> np.ndarray:
    """Unit tangent u of every triangle: ``axis`` (3,) or (T, 3) with its normal part removed.

    Where the axis is along the normal an arbitrary tangent is used (only
    isotropic values make sense there).
    """
    a = np.broadcast_to(np.asarray(axis, float), normals.shape)
    u = a - np.sum(a * normals, axis=1, keepdims=True) * normals
    ln = np.linalg.norm(u, axis=1)
    bad = ln < 1e-6
    if bad.any():
        alt = np.where(np.abs(normals[:, 2:3]) < 0.9, [[0.0, 0.0, 1.0]], [[1.0, 0.0, 0.0]])
        alt = np.cross(normals, alt)
        u = np.where(bad[:, None], alt, u)
        ln = np.linalg.norm(u, axis=1)
    return u / ln[:, None]


def _check_tensor(z: np.ndarray, what: str) -> np.ndarray:
    """(..., 2, 2) complex, finite and passive: the Hermitian part of Z is positive semidefinite."""
    z = np.array(z, dtype=complex, copy=True)
    if z.shape[-2:] != (2, 2):
        raise InputError(f"{what} must have shape (..., 2, 2); got {z.shape}")
    if not np.all(np.isfinite(z)):
        raise InputError(f"{what} must be finite")
    herm = 0.5 * (z + np.conj(np.swapaxes(z, -1, -2)))
    if np.any(np.linalg.eigvalsh(herm) < -1e-9 * max(1.0, float(np.abs(z).max()))):
        raise InputError(f"{what} must be passive: Re(J^H Z J) >= 0 for every J")
    return z


def _normal_wavenumber(n2, nb2, s2, proper=False):
    """kz / k_b in a medium of n2 = eps_r mu_r, for a wave that arrives at sin^2(theta) = s2.

    The wave is incident from a background of nb2 = eps_b mu_b (k_b its
    wavenumber) at the real angle theta, so its tangential wavenumber is
    k_t = k_b sin(theta) and kz^2 = k0^2 (n2 - nb2 s2). Which square root
    is the wave that leaves the interface [Chew ch. 2]:

    * Lossless background: k_t is real, and the wave must decay away from
      the interface, Im(kz) <= 0 (an evanescent wave, or absorption in the
      medium). For a passive medium that root also carries power away.
    * Lossy background: k_t is complex, so the wave decays along the
      interface and need not decay away from it. The root is the one the
      Im(kz) <= 0 root turns into as the background's loss is switched on
      from zero, kz^2(tau) = k0^2 (n2 - (n' - j tau n'')^2 s2), tau from 0
      to 1. It leaves the Im(kz) <= 0 sheet where kz^2 crosses the positive
      real axis, which happens for a medium less lossy than the background
      below its critical angle. There the transmitted wave propagates away
      from the interface, Re(kz) > 0, and grows with depth, Im(kz) > 0: its
      planes of constant amplitude are those of the decaying incident wave.
      Beyond the critical angle the wave is evanescent and decays.

    Taking Im(kz) <= 0 always (as every release up to 0.2.2 did) returns,
    for that case, the wave that travels towards the interface, and a
    reflection coefficient above 1 in magnitude. The two roots differ only
    for a semi-infinite medium: a layer's response is even in kz.

    ``proper=True`` takes Im(kz) <= 0 whatever the background: the proper
    sheet, for a tangential wavenumber given as such (s2 = (k_t / k_b)^2,
    real k_t or the complex k_t of a pole search) rather than as an angle.
    """
    q = np.sqrt(n2 / nb2 - s2 + 0j)
    n_b = np.sqrt(nb2 + 0j)                                      # principal root: Re >= 0
    im = q.imag * n_b.real + q.real * n_b.imag                   # Im(kz) / k0
    re = q.real * n_b.real - q.imag * n_b.imag                   # Re(kz) / k0
    decaying = np.where((im > 0) | ((im == 0) & (re < 0)), -q, q)
    if proper or not (n_b.imag != 0 and np.imag(nb2) < 0):
        return decaying                                          # lossless background: k_t is real
    im2 = np.imag(n2) - np.imag(nb2) * s2                        # Im(kz^2) / k0^2 at the full loss
    up = im2 >= 0                                                # kz^2 reached or crossed the real axis
    tau = np.divide(np.imag(n2), np.imag(nb2) * s2, out=np.zeros_like(s2), where=up & (s2 > 0))
    forward = up & (np.real(n2) - s2 * (n_b.real ** 2 - (tau * n_b.imag) ** 2) > 0)   # on its positive half
    return np.where(forward, np.where(re < 0, -q, q), decaying)


@dataclass(frozen=True, eq=False)
class TensorImpedance:
    """Anisotropic surface impedance, ohms: E_tan = Z J with J = n x H the surface current.

    Parameters
    ----------
    impedance : (2, 2) complex
        [[z_uu, z_uv], [z_vu, z_vv]] in the tangent basis (u, v) of each
        triangle. It must be passive (its Hermitian part positive
        semidefinite); a reciprocal surface has z_uv = z_vu.
    axis : (3,) vector
        u is this direction with its component along the triangle's normal
        removed; v = n x u. Typical choices are the corrugation, strip or
        fibre direction of the surface.

    Models corrugated and strip-loaded surfaces, wire grids, anisotropic
    absorbers and unidirectional composites [Senior & Volakis 1995 §2;
    Hoppe & Rahmat-Samii 1995]. In the local plane-wave model the incident
    wave is a source 2 E_inc of internal impedance diag(eta cos(theta),
    eta / cos(theta)) in the (TM, TE) frame, loaded by Z rotated into that
    frame, so the off-diagonal terms couple the two polarisations. A scalar
    multiple of the identity is :class:`Impedance`.
    """

    impedance: np.ndarray
    axis: Sequence[float] = (1.0, 0.0, 0.0)

    def __post_init__(self) -> None:
        z = _check_tensor(self.impedance, "impedance")
        if z.shape != (2, 2):
            raise InputError(f"impedance must be a 2 x 2 matrix; got shape {z.shape}")
        z.flags.writeable = False
        a = np.array(self.axis, dtype=float).reshape(-1)
        if a.shape != (3,) or not np.linalg.norm(a) > 0:
            raise InputError(f"axis must be a non-zero 3-vector; got {self.axis!r}")
        a /= np.linalg.norm(a)
        a.flags.writeable = False
        object.__setattr__(self, "impedance", z)
        object.__setattr__(self, "axis", a)

    def _rotated(self, R: np.ndarray):
        return TensorImpedance(self.impedance, R @ self.axis)

    def _cells(self, mesh) -> dict:
        n = len(mesh)
        return {"kind": np.full(n, _KIND_Z), "Z": np.tile(self.impedance.reshape(1, 4), (n, 1)),
                "axis": _tangent_axes(mesh.normals, self.axis), "stack": np.full(n, -1), "stacks": []}


@dataclass(frozen=True)
class Layer:
    """One homogeneous layer of a :class:`LayerStack`.

    Parameters
    ----------
    thickness : metres
    relative_permittivity, relative_permeability : complex, with negative
        imaginary parts for loss (exp(+j w t)).
    conductivity : S/m, added as eps_r - j sigma / (w eps0).
    sheet_impedance : ohms per square, optional. A thin resistive or
        reactive sheet on the OUTER face of this layer (a Salisbury screen's
        377-ohm sheet, a circuit-analog or frequency-selective sheet at one
        frequency).
    medium : optional, a frequency-dependent material from
        :mod:`lyceanem.media` (e.g. ``BuildingMaterial("concrete")``,
        ``SeaWater()``) in place of the three constants above, which must
        then keep their defaults. The layer's eps_r and mu_r follow it at
        every frequency, including each bin of a time-domain model.
    """

    thickness: float
    relative_permittivity: complex = 1.0
    relative_permeability: complex = 1.0
    conductivity: float = 0.0
    sheet_impedance: Optional[complex] = None
    medium: Optional[object] = None

    def __post_init__(self) -> None:
        if not (np.isfinite(self.thickness) and self.thickness >= 0):
            raise InputError(f"Layer.thickness must be >= 0; got {self.thickness}")
        if complex(self.relative_permittivity).imag > 0 or complex(self.relative_permeability).imag > 0:
            raise InputError("a passive layer has Im(eps_r) <= 0 and Im(mu_r) <= 0 (exp(+j w t))")
        if self.conductivity < 0:
            raise InputError("Layer.conductivity must be >= 0")
        if self.sheet_impedance is not None and complex(self.sheet_impedance).real < 0:
            raise InputError("Layer.sheet_impedance must have Re >= 0 (passive)")
        if self.medium is not None:
            if not hasattr(self.medium, "eps_r"):
                raise InputError(f"Layer.medium must be a lyceanem.media medium or a Medium; "
                                 f"got {type(self.medium).__name__}")
            if (complex(self.relative_permittivity) != 1 or complex(self.relative_permeability) != 1
                    or self.conductivity != 0):
                raise InputError("give Layer either a medium or relative_permittivity, "
                                 "relative_permeability and conductivity, not both")

    def eps_r(self, frequency: float) -> complex:
        if self.medium is not None:
            return complex(self.medium.eps_r(frequency))
        return complex(self.relative_permittivity) - 1j * self.conductivity / (
            2 * math.pi * frequency * _EPS0)

    def mu_r(self, frequency: float) -> complex:
        if self.medium is not None:
            return _mu_r(self.medium, frequency)
        return complex(self.relative_permeability)


def _mu_r(medium, frequency: float) -> complex:
    """mu_r of a backing or layer medium: ``mu_r(f)`` where it has one."""
    if hasattr(medium, "mu_r"):
        return complex(medium.mu_r(frequency))
    return complex(medium.relative_permeability)


_C0 = 299792458.0
_ETA0 = 376.730313412


@dataclass(frozen=True, eq=False)
class TwoPort:
    """Reflection and transmission of a material for a wave incident on one side.

    One value per tangential wavenumber (or angle) asked for, for each
    polarisation. The coefficients relate tangential electric fields
    (exp(+j w t); a perfect conductor has Gamma = -1), so a bare interface
    and a sheet between equal media have T = 1 + Gamma.

    Attributes
    ----------
    gamma_te, gamma_tm : reflection coefficient at the face the wave arrives
        on.
    t_te, t_tm : tangential E leaving the far face, over the incident
        tangential E at the near face (0 for an opaque material).
    kz_in, kz_out : normal wavenumbers in the media on the arrival side and
        on the far side, rad/m; the phase of the transmitted wave beyond the
        far face is exp(-j kz_out z).
    z_in_te, z_in_tm, z_out_te, z_out_tm : wave impedances of those two
        media across the face, ohms: eta k / kz for TE, eta kz / k for TM.
    z_te, z_tm : input impedance of the face the wave arrives on, ohms: the
        ratio of tangential E to tangential H there, which is the Leontovich
        impedance that reflects as this material does at this tangential
        wavenumber. Unlike z_in (1 + Gamma) / (1 - Gamma) it is formed
        inside the first layer, so it stays accurate at grazing, where z_in
        is zero or infinite.
    thickness : distance between the two faces, metres.
    gamma_tm_from_te, gamma_te_from_tm : cross-polar reflection of an
        anisotropic face (:class:`TensorImpedance`): the TM tangential E
        reflected per unit incident TE tangential E, and the reverse. None
        for an isotropic material, which does not couple the two.

    Power per unit area of the face follows from these: incident
    Re(1 / z_in*) / 2 for unit tangential E, reflected abs(Gamma)^2 times
    that when the arrival medium is lossless, transmitted
    abs(T)^2 Re(1 / z_out*) / 2 [Orfanidis ch. 6-7].
    """

    gamma_te: np.ndarray
    gamma_tm: np.ndarray
    t_te: np.ndarray
    t_tm: np.ndarray
    kz_in: np.ndarray
    kz_out: np.ndarray
    z_in_te: np.ndarray
    z_in_tm: np.ndarray
    z_out_te: np.ndarray
    z_out_tm: np.ndarray
    z_te: np.ndarray
    z_tm: np.ndarray
    thickness: float = 0.0
    gamma_tm_from_te: Optional[np.ndarray] = None
    gamma_te_from_tm: Optional[np.ndarray] = None

    def reflection_matrix(self) -> np.ndarray:
        """(n, 2, 2) Jones matrix of the reflected tangential E in the order (TM, TE).

        Row TM, column TE is ``gamma_tm_from_te``. TM is the tangential
        direction of travel p and TE is s = n x p, the frame of
        ``core.physics.incidence_frame``.
        """
        cross = np.zeros(len(self.gamma_tm), complex)
        a = cross if self.gamma_tm_from_te is None else self.gamma_tm_from_te
        b = cross if self.gamma_te_from_tm is None else self.gamma_te_from_tm
        return np.stack([np.stack([self.gamma_tm, a], -1), np.stack([b, self.gamma_te], -1)], -2)


def _ladder(lines, thick, sheets, z_inc, far, sheet_far, k_inc, eta_inc, transmit=False):
    """Gamma (and T) of tangential E, TE and TM, for layers between an arrival medium and a far side.

    lines[j] = (q, z_te, z_tm) of layer j counted from the arrival side:
    kz / k_inc and the TE and TM wave impedances over eta_inc. sheets[j] is a
    sheet impedance (ohms) on the arrival-side face of layer j, or None;
    sheet_far one on the far medium's face. z_inc = (z_te, z_tm) of the
    arrival medium. far is "pec", "pmc" (a magnetic wall, used for the even
    half of a symmetric wall) or the (z_te, z_tm) of the half-space behind.

    Gamma is carried from the far side to the arrival side as described in
    :meth:`LayerStack.reflection`. T then follows in one forward pass
    [Chew ch. 2]: across each junction the tangential E is continuous,
    a (1 + Gamma_out) = a' (1 + Gamma_in), and where 1 + Gamma_in is small
    the continuity of tangential H gives the same ratio without the
    cancellation; through a layer the forward wave gains exp(-j kz d). No
    growing exponential is formed, so thick lossy layers are safe.
    """
    one = np.ones(len(z_inc[1]), complex)
    last = lines[-1][1:] if lines else z_inc
    if far == "pec":
        g = [-one, -np.ones(len(z_inc[1]), complex)]
    elif far == "pmc" and sheet_far is None:
        g = [one, np.ones(len(z_inc[1]), complex)]
    elif sheet_far is None:
        g = [(far[i] - last[i]) / (far[i] + last[i]) for i in range(2)]
    else:
        ys = eta_inc / complex(sheet_far)
        g = []
        for i in range(2):
            y = ys if far == "pmc" else 1.0 / far[i] + ys
            g.append((1 - last[i] * y) / (1 + last[i] * y))
    g_far = list(g)
    junctions = {}
    for j in range(len(lines) - 1, -1, -1):
        q, z_te, z_tm = lines[j]
        ph = np.exp(-2j * q * k_inc * thick[j])
        outer = z_inc if j == 0 else lines[j - 1][1:]
        for i, z in enumerate((z_te, z_tm)):
            gi = g[i] * ph
            g_in = gi
            if sheets[j] is not None:
                y = z * eta_inc / complex(sheets[j])
                gi = (2 * gi - y * (1 + gi)) / (2 + y * (1 + gi))
            r = (z - outer[i]) / (z + outer[i])
            g[i] = (r + gi) / (1 + r * gi)
            if transmit:
                junctions[j, i] = (g_in, g[i], z, outer[i])
    if not transmit:
        return g, None, None
    with np.errstate(divide="ignore", invalid="ignore"):
        if lines:                                                  # input admittance, from inside layer 0
            ys = 0.0 if sheets[0] is None else eta_inc / complex(sheets[0])
            y_in = [(1 - junctions[0, i][0]) / (junctions[0, i][2] * (1 + junctions[0, i][0])) + ys
                    for i in range(2)]
        else:
            ys = 0.0 if sheet_far is None else eta_inc / complex(sheet_far)
            y_in = [(np.inf if far == "pec" else 0.0 if far == "pmc" else 1.0 / far[i]) + ys + 0 * one
                    for i in range(2)]
    if isinstance(far, str):
        return g, [0 * one, 0 * one], y_in
    a = [one, one]
    with np.errstate(divide="ignore", invalid="ignore"):
        for j in range(len(lines)):
            through = np.exp(-1j * lines[j][0] * k_inc * thick[j])
            ys = 0.0 if sheets[j] is None else eta_inc / complex(sheets[j])
            for i in range(2):
                g_in, g_out, z, zo = junctions[j, i]
                by_e = (1 + g_out) / (1 + g_in)
                by_h = (1 - g_out) / zo / ((1 - g_in) / z + (1 + g_in) * ys)
                a[i] = a[i] * np.where(np.abs(1 + g_in) >= np.abs(1 - g_in), by_e, by_h) * through
    return g, [a[i] * (1 + g_far[i]) for i in range(2)], y_in


@dataclass(frozen=True, eq=False)
class LayerStack:
    """Layers on a backing: coatings, absorbers, screens, painted or composite skins.

    Parameters
    ----------
    layers : sequence of :class:`Layer`, the outermost (illuminated) first.
    backing : ``"pec"`` (default), ``"background"`` (the medium on the
        other side is the model's background again: a wall, a sheet, a
        radome skin; ``"free_space"`` is the older name for it), a
        :class:`~lyceanem.Medium` or a medium of :mod:`lyceanem.media` (a
        half-space, e.g. ``SeaWater()`` or ``BuildingMaterial("wet_ground")``).

    At its outer face a laterally uniform stack acts as one reflection
    coefficient per polarisation and angle, which contains every internal
    reflection exactly [Chew ch. 2; Orfanidis ch. 6-7; AEE §5.5]. Each layer
    is a TE or TM transmission-line section with kz / k = sqrt(n^2 -
    sin^2(theta)) (Snell's law) and the reflection coefficient of tangential
    E is carried outwards from the backing (``reflection``). The kernels
    tabulate it in cos(theta) at each frequency and read it per sample at the
    local angle of incidence, so, unlike one :class:`Impedance`, low-index
    layers (foam, spacers, Salisbury and Jaumann absorbers) are right at
    oblique incidence. Time-domain models tabulate every frequency.

    The models radiate the reflected side only: with a ``"background"`` or
    Medium backing the transmitted wave is not radiated yet, and the mesh
    still blocks rays. :meth:`two_port` gives the transmission itself. Valid where the surface's radius of curvature is large against the
    wavelength and the stack thickness, and the stack is uniform over the
    illuminated footprint; coated edges get no edge currents.
    """

    layers: Sequence[Layer]
    backing: object = "pec"

    def __post_init__(self) -> None:
        layers = tuple(self.layers)
        if not layers or any(not isinstance(x, Layer) for x in layers):
            raise InputError("LayerStack.layers must be a non-empty sequence of Layer objects")
        if not (self.backing in ("pec", "background", "free_space") if isinstance(self.backing, str)
                else hasattr(self.backing, "eps_r")):
            raise InputError('LayerStack.backing must be "pec", "background" or a Medium')
        object.__setattr__(self, "layers", layers)

    def reflection(self, frequency: float, cos_theta, eps_b: complex = 1.0, mu_b: complex = 1.0):
        """(Gamma_TE, Gamma_TM): reflection coefficients of tangential E at the outer face.

        cos_theta : cosine of the angle of incidence in the background medium
        (eps_b, mu_b relative; free space by default). A perfect conductor
        gives -1 for both polarisations. Many texts and ITU-R P.2040 define
        the TM coefficient with the opposite sign.

        With impedances relative to the background's and s^2 = sin^2(theta):

            kz_i / k = sqrt(n_i^2 - s^2),  n_i^2 = eps_i mu_i / (eps_b mu_b),  the outgoing root
            z_TE,i = (mu_i / mu_b) / (kz_i / k),     z_TM,i = (kz_i / k) / (eps_i / eps_b)
            z_TE,b = 1 / cos(theta),                 z_TM,b = cos(theta)

        and, walking outwards from the backing with Gamma referenced to the
        region in front of the current plane,

            through a layer:      Gamma <- Gamma exp(-2 j kz_i d)
            across a sheet Z_s:   Gamma <- (2 Gamma - y (1 + Gamma)) / (2 + y (1 + Gamma)),  y = z eta_b / Z_s
            across an interface:  Gamma <- (r + Gamma) / (1 + r Gamma),  r = (z_in - z_out) / (z_in + z_out)

        [Chew ch. 2; Orfanidis ch. 6-7]. Carrying Gamma rather than an input
        impedance never divides by 1 - Gamma, so an open circuit (a
        quarter-wave spacer on a conductor) is harmless.

        The outgoing root of kz is the one that decays away from the face,
        Im(kz) <= 0, in a lossless background. In a lossy background the
        wave's tangential wavenumber is complex and a wave leaving for a
        less lossy half-space grows with depth below the critical angle,
        while decaying along the face: see ``_normal_wavenumber``.
        """
        c = np.clip(np.atleast_1d(np.asarray(cos_theta, float)), 1e-6, 1.0)
        s2 = 1.0 - c * c
        k_b = 2 * math.pi * frequency * np.sqrt(complex(eps_b) * complex(mu_b)) / 299792458.0
        eta_b = 376.730313412 * np.sqrt(complex(mu_b) / complex(eps_b))
        z_out = (1.0 / c, c + 0j)                                   # background: TE, TM
        lines, far = self._lines(frequency, s2, eps_b, mu_b, z_out)
        g = _ladder(lines, [L.thickness for L in self.layers],
                    [L.sheet_impedance for L in self.layers], z_out, far, None, k_b, eta_b)[0]
        return g[0], g[1]

    @property
    def transmits(self) -> bool:
        """True when the backing is the medium on the other side, so a wave can cross the stack."""
        return self.backing in ("background", "free_space")

    @property
    def thickness(self) -> float:
        """Total thickness of the layers, metres."""
        return float(sum(L.thickness for L in self.layers))

    def _lines(self, frequency, s2, eps_b, mu_b, z_out, proper=False):
        """The layers as (kz / k, z_TE, z_TM) lines and the far side, for a wave arriving in (eps_b, mu_b)."""
        def line(eps, mu):
            q = _normal_wavenumber(eps * mu, eps_b * mu_b, s2, proper)
            return q, (mu / mu_b) / q, q / (eps / eps_b)           # kz/k, z_TE, z_TM

        lines = [line(L.eps_r(frequency), L.mu_r(frequency)) for L in self.layers]
        if self.backing == "pec":
            far = "pec"
        elif self.transmits:
            far = z_out
        else:
            far = line(complex(self.backing.eps_r(frequency)), _mu_r(self.backing, frequency))[1:]
        return lines, far

    def two_port(self, frequency: float, cos_theta, eps_b: complex = 1.0, mu_b: complex = 1.0,
                 side: Literal["front", "back"] = "front") -> TwoPort:
        """Reflection and transmission for a plane wave arriving on one side, as a :class:`TwoPort`.

        cos_theta : cosine of the angle of incidence in the medium the wave
        arrives in: the background (eps_b, mu_b relative) for ``"front"``,
        the medium behind the stack for ``"back"`` (the background again for
        ``backing="background"``, the backing :class:`~lyceanem.Medium`
        otherwise). ``"back"`` needs a backing that is not a conductor.

        ``gamma_te`` and ``gamma_tm`` of the front side are
        :meth:`reflection`. The transmission coefficients carry the stack's
        full phase, from the face the wave arrives on to the face it leaves
        by. For any stack, and checked for random ones in
        ``tests/test_two_port.py``: a reciprocal two-port, T_fb / z_b =
        T_bf / z_f at one tangential wavenumber; power is conserved by a
        lossless stack; a slab in one medium follows ITU-R P.2040's slab
        formulas (which define the TM reflection with the opposite sign).
        """
        c = np.clip(np.atleast_1d(np.asarray(cos_theta, float)), 1e-6, 1.0)
        return self._ports(frequency, 1.0 - c * c, c + 0j, eps_b, mu_b, side)

    def _ports(self, frequency, s2, q_in, eps_b, mu_b, side="front", proper=False, ends=None) -> TwoPort:
        """The two-port at sin^2 = s2 of the arrival medium, whose own kz / k is q_in.

        ``ends`` replaces the far side by a wall across the stack's
        mid-plane: see :meth:`SurfaceModel.bisection_impedances`.
        """
        V.check_literal("side", side, Literal["front", "back"])
        if side == "back" and self.backing == "pec":
            raise InputError('a LayerStack on a conductor has no back side: backing="pec"')
        eps_b, mu_b = complex(eps_b), complex(mu_b)
        layers = list(self.layers)
        sheets = [L.sheet_impedance for L in layers]
        sheet_far = None
        if self.transmits or self.backing == "pec":
            eps_f, mu_f = eps_b, mu_b                               # the far medium (unused for a conductor)
        else:
            eps_f, mu_f = complex(self.backing.eps_r(frequency)), _mu_r(self.backing, frequency)
        eps_i, mu_i = eps_b, mu_b                                   # the medium the wave arrives in
        if side == "back":
            eps_i, mu_i, eps_f, mu_f = eps_f, mu_f, eps_b, mu_b
            sheet_far = sheets[0]
            sheets = [None] + sheets[:0:-1]
            layers = layers[::-1]
        k_i = 2 * math.pi * frequency * np.sqrt(eps_i * mu_i) / _C0
        eta_i = _ETA0 * np.sqrt(mu_i / eps_i)
        z_in = (1.0 / q_in, q_in)

        def line(eps, mu):
            q = _normal_wavenumber(eps * mu, eps_i * mu_i, s2, proper)
            return q, (mu / mu_i) / q, q / (eps / eps_i)

        lines = [line(L.eps_r(frequency), L.mu_r(frequency)) for L in layers]
        thick = [L.thickness for L in layers]
        if ends is not None:
            lines, thick, sheets, far, sheet_far = ends(lines, thick, sheets)
            q_out, z_out = 0 * q_in, (0 * q_in, 0 * q_in)
        elif self.backing == "pec":
            far, q_out, z_out = "pec", 0 * q_in, (0 * q_in, 0 * q_in)
        elif eps_f == eps_i and mu_f == mu_i:
            far, q_out, z_out = z_in, q_in, z_in
        else:
            q_out, zt, zm = line(eps_f, mu_f)
            far = z_out = (zt, zm)
        g, t, y = _ladder(lines, thick, sheets, z_in, far, sheet_far, k_i, eta_i, transmit=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            return TwoPort(g[0], g[1], t[0], t[1], q_in * k_i, q_out * k_i, eta_i * z_in[0],
                           eta_i * z_in[1], eta_i * z_out[0], eta_i * z_out[1], eta_i / y[0], eta_i / y[1],
                           float(sum(thick)))

    def _rotated(self, R: np.ndarray):
        return self

    def _cells(self, mesh) -> dict:
        n = len(mesh)
        return {"kind": np.full(n, _KIND_STACK), "Z": np.zeros((n, 4), complex),
                "axis": _tangent_axes(mesh.normals, (1.0, 0.0, 0.0)), "stack": np.zeros(n, np.int64),
                "stacks": [self]}


class TabulatedStack:
    """A layered or metamaterial surface known by its reflection coefficient against frequency.

    Use it where a :class:`LayerStack` would go when the surface is known by
    measurement or by a unit-cell simulation rather than by its layers: an
    absorber, an artificial magnetic conductor, a frequency-selective
    surface. Every model reads it as it reads a layer stack, at each
    frequency of a sweep or a time-domain run.

    Parameters
    ----------
    frequencies : (F,) Hz, increasing. A model may run at any frequency
        from the first to the last (one value: at that frequency only).
    reflection : complex reflection coefficient at the surface.
        (F,) for normal-incidence data, used for both polarisations; or
        (F, A) with ``angles_deg``, for TE (E across the plane of
        incidence).
    reflection_tm : (F, A), the TM coefficients, with ``angles_deg``.
    angles_deg : (A,) angles of incidence from the normal, increasing,
        within 0 to below 90.
    transmission, transmission_tm : optional, the same shapes: the
        coefficient of a sheet that a wave can cross, with the same medium
        on both sides and the same response from either side.
    tm_convention : ``"tangential_e"`` (default), the convention of
        LayerStack and of Floquet-port S-parameters, in which a conductor
        has -1 for both polarisations and TE and TM agree at normal
        incidence; or ``"fresnel"``, the optics convention with the TM
        reflection of opposite sign (ITU-R P.2040 uses it).
    reference_distance : metres. The data's reference plane lies this far
        in front of the surface (a de-embedding length left in a
        simulation); the phase 2 k cos(theta) d is removed.
    thickness : metres between the faces of a sheet, for the record.

    Notes
    -----
    The data are for a surface in free space, exp(+j w t).

    *Between the data.* Linear in frequency, and in cos(theta), of the
    complex coefficients. Sample finely enough that they change little
    from one point to the next, above all near a resonance.

    *Beyond the data*: normal-incidence data at oblique angles, angles
    past the last one given (to grazing), and evanescent waves. There the
    surface keeps the equivalent impedance of the nearest data angle,
    Z_q = z_q (1 + Gamma_q) / (1 - Gamma_q) with z_q the wave impedance
    across the face, eta / cos(theta) for TE and eta cos(theta) for TM
    [Senior & Volakis 1995]. That is exact for a surface that is an
    impedance (thin, high-index or electrically dense cells), gives the
    right limits at grazing, and is an approximation for a thick or
    spatially dispersive structure: give data by angle for those. A sheet
    with transmission data is first split into its even and odd halves,
    Gamma + T and Gamma - T, each an opaque surface, and each keeps its
    impedance [Rojas & Pathak 1989].

    *In another background.* The impedances at the same tangential
    wavenumber are kept (lossless backgrounds only).

    The models radiate the reflected side only, as for a LayerStack;
    transmission data are returned by :meth:`two_port` and will be radiated
    when penetrable walls are.

    Examples
    --------
    >>> import numpy as np, lyceanem as lem
    >>> f = np.linspace(8e9, 12e9, 81)
    >>> absorber = lem.TabulatedStack(f, measured_gamma)                # normal incidence only
    >>> cell = lem.TabulatedStack(f, s11_te, s11_tm, angles_deg=[0, 15, 30, 45, 60])
    >>> target = lem.Surface(mesh, absorber)
    """

    def __init__(self, frequencies, reflection, reflection_tm=None, *, angles_deg=None,
                 transmission=None, transmission_tm=None,
                 tm_convention: Literal["tangential_e", "fresnel"] = "tangential_e",
                 reference_distance: float = 0.0, thickness: float = 0.0) -> None:
        V.check_literal("tm_convention", tm_convention, Literal["tangential_e", "fresnel"])
        f = np.atleast_1d(np.asarray(frequencies, float))
        if f.ndim != 1 or not np.all(np.isfinite(f)) or np.any(f <= 0) or np.any(np.diff(f) <= 0):
            raise InputError("frequencies must be positive and increasing (Hz)")
        if angles_deg is None:
            ang = np.zeros(1)
            if reflection_tm is not None or transmission_tm is not None:
                raise InputError("TM data need angles_deg; normal-incidence data serve both polarisations")
        else:
            ang = np.atleast_1d(np.asarray(angles_deg, float))
            if ang.ndim != 1 or np.any(np.diff(ang) <= 0) or ang[0] < 0 or ang[-1] >= 90:
                raise InputError("angles_deg must increase, from 0 or above to below 90")
            if reflection_tm is None and not (len(ang) == 1 and ang[0] == 0):
                raise InputError("data at oblique angles need reflection_tm as well")

        def table(x, name):
            x = np.asarray(x, complex)
            x = x.reshape(len(f), 1) if angles_deg is None and x.shape == (len(f),) else x
            if x.shape != (len(f), len(ang)):
                want = f"({len(f)},)" if angles_deg is None else f"({len(f)}, {len(ang)})"
                raise InputError(f"{name} must have shape {want}; got {np.shape(x)}")
            if not np.all(np.isfinite(x)):
                raise InputError(f"{name} must be finite")
            return x

        sign = -1.0 if tm_convention == "fresnel" else 1.0
        te = table(reflection, "reflection")
        tm = te.copy() if reflection_tm is None else sign * table(reflection_tm, "reflection_tm")
        t_te = None if transmission is None else table(transmission, "transmission")
        if transmission_tm is not None and t_te is None:
            raise InputError("transmission_tm needs transmission")
        t_tm = None if t_te is None else t_te.copy() if transmission_tm is None else table(
            transmission_tm, "transmission_tm")
        if t_te is not None and transmission_tm is None and not (len(ang) == 1 and ang[0] == 0):
            raise InputError("data at oblique angles need transmission_tm as well")
        cos = np.cos(np.radians(ang))
        if ang[0] == 0 and np.abs(te[:, 0] - tm[:, 0]).max() > 0.05:
            if np.abs(te[:, 0] + tm[:, 0]).max() <= 0.05:
                raise InputError('TE and TM reflection are opposite at normal incidence: the TM data '
                                 'look like the optics convention; pass tm_convention="fresnel"')
            raise InputError("TE and TM reflection differ at normal incidence: an anisotropic surface "
                             "is a TensorImpedance, not a TabulatedStack")
        if reference_distance:
            shift = np.exp(2j * math.pi * f[:, None] / _C0 * cos[None, :] * float(reference_distance))
            te, tm = te * shift * shift, tm * shift * shift
            if t_te is not None:
                t_te, t_tm = t_te * shift, t_tm * shift
        power = max(float((np.abs(g) ** 2 + (0 if t is None else np.abs(t) ** 2)).max())
                    for g, t in ((te, t_te), (tm, t_tm)))
        if power > 1.002:
            raise InputError(f"the data are not passive: reflected plus transmitted power reaches {power:.4f} "
                             "of the incident power")
        # stored against cos(theta), increasing
        self.frequencies, self.angles_deg = f, ang
        self._cos = cos[::-1].copy()
        self._te, self._tm = te[:, ::-1].copy(), tm[:, ::-1].copy()
        self._t_te = None if t_te is None else t_te[:, ::-1].copy()
        self._t_tm = None if t_tm is None else t_tm[:, ::-1].copy()
        self.thickness = float(thickness)
        for a in (self.frequencies, self.angles_deg, self._cos, self._te, self._tm):
            a.flags.writeable = False

    @property
    def transmits(self) -> bool:
        """True when transmission data were given: a sheet that a wave can cross."""
        return self._t_te is not None

    def __repr__(self) -> str:
        return (f"TabulatedStack({len(self.frequencies)} frequencies {self.frequencies[0]:g} to "
                f"{self.frequencies[-1]:g} Hz, {len(self.angles_deg)} angles to {self.angles_deg[-1]:g} deg"
                f"{', with transmission' if self.transmits else ''})")

    def _at(self, frequency: float):
        """The tables at one frequency: rows interpolated linearly."""
        f = self.frequencies
        x = float(frequency)
        if not f[0] * (1 - 1e-9) <= x <= f[-1] * (1 + 1e-9):
            raise InputError(f"frequency {x:g} Hz is outside the tabulated range "
                             f"{f[0]:g} to {f[-1]:g} Hz of this TabulatedStack")
        if len(f) == 1:
            return tuple(None if a is None else a[0] for a in (self._te, self._tm, self._t_te, self._t_tm))
        i = int(np.clip(np.searchsorted(f, x) - 1, 0, len(f) - 2))
        w = min(max((x - f[i]) / (f[i + 1] - f[i]), 0.0), 1.0)
        return tuple(None if a is None else (1 - w) * a[i] + w * a[i + 1]
                     for a in (self._te, self._tm, self._t_te, self._t_tm))

    def _opaque(self, g_te, g_tm, q, c, r):
        """One opaque surface (rows against cos) at kz / k = q in free space, seen from a background.

        In the background the wave has kz / k_b = c and the wave impedance
        is r times that of free space. Inside the data: interpolation.
        Outside: the impedance of the nearest data angle a,
        Gamma_TE = (q (1 + G) - a (1 - G)) / (q (1 + G) + a (1 - G)) and
        Gamma_TM = (a (1 + G) - q (1 - G)) / (a (1 + G) + q (1 - G)),
        which need no division by 1 - G.
        """
        cos = self._cos
        qr = np.real(q)
        low = (qr < cos[0]) | (np.imag(q) != 0)
        high = (qr > cos[-1]) & ~low
        x = np.clip(qr, cos[0], cos[-1])
        out = []
        for i, g in enumerate((g_te, g_tm)):
            val = np.interp(x, cos, g.real) + 1j * np.interp(x, cos, g.imag)
            for mask, a, ga in ((low, cos[0], g[0]), (high, cos[-1], g[-1])):
                if np.any(mask):
                    up, dn = (q * (1 + ga), a * (1 - ga)) if i == 0 else (a * (1 + ga), q * (1 - ga))
                    val = np.where(mask, (up - dn) / (up + dn), val)
            if r is not None:                                      # the same impedance, in the background
                up, dn = ((1 + val) * c, (1 - val) * r * q) if i == 0 else (q * (1 + val), r * c * (1 - val))
                val = (up - dn) / (up + dn)
            out.append(val)
        return out

    def _evaluate(self, frequency, c, eps_b=1.0, mu_b=1.0):
        """(Gamma_TE, Gamma_TM, T_TE, T_TM) for a wave with kz / k_b = c (complex beyond grazing)."""
        n2, r2 = complex(eps_b) * complex(mu_b), complex(mu_b) / complex(eps_b)
        c = np.atleast_1d(c)
        if abs(n2 - 1) < 1e-9 and abs(r2 - 1) < 1e-9:
            q, r = c, None
        else:
            if abs(n2.imag) > 1e-9 * abs(n2) or abs(r2.imag) > 1e-9 * abs(r2) or n2.real <= 0:
                raise NotSupportedError("a TabulatedStack holds data for a lossless medium: "
                                        "it cannot be used in a lossy background")
            q2 = 1 - n2.real * (1 - c * c)                         # same tangential wavenumber in free space
            q = np.sqrt(q2 + 0j)
            q = np.where(q.imag > 0, -q, q)
            q = q.real if np.all(np.abs(q.imag) < 1e-12) else q
            r = math.sqrt(r2.real)
        te, tm, t_te, t_tm = self._at(frequency)
        with np.errstate(divide="ignore", invalid="ignore"):
            if t_te is None:
                g = self._opaque(te, tm, q, c, r)
                return g[0], g[1], np.zeros(len(c), complex), np.zeros(len(c), complex)
            even = self._opaque(te + t_te, tm + t_tm, q, c, r)
            odd = self._opaque(te - t_te, tm - t_tm, q, c, r)
        return ((even[0] + odd[0]) / 2, (even[1] + odd[1]) / 2, (even[0] - odd[0]) / 2, (even[1] - odd[1]) / 2)

    def reflection(self, frequency: float, cos_theta, eps_b: complex = 1.0, mu_b: complex = 1.0):
        """(Gamma_TE, Gamma_TM) at cos_theta, as :meth:`LayerStack.reflection` returns them."""
        c = np.clip(np.atleast_1d(np.asarray(cos_theta, float)), 1e-6, 1.0)
        return self._evaluate(frequency, c, eps_b, mu_b)[:2]

    def two_port(self, frequency: float, cos_theta, eps_b: complex = 1.0, mu_b: complex = 1.0,
                 side: Literal["front", "back"] = "front") -> TwoPort:
        """Reflection and transmission as a :class:`TwoPort`, as :meth:`LayerStack.two_port` returns them.

        A sheet (transmission data given) is the same from both sides; an
        opaque surface has no back side.
        """
        c = np.clip(np.atleast_1d(np.asarray(cos_theta, float)), 1e-6, 1.0)
        return self._ports(frequency, c + 0j, eps_b, mu_b, side)

    def _ports(self, frequency, q_in, eps_b, mu_b, side="front") -> TwoPort:
        V.check_literal("side", side, Literal["front", "back"])
        if side == "back" and not self.transmits:
            raise InputError("an opaque TabulatedStack has no back side: give transmission data for a sheet")
        eps_b, mu_b = complex(eps_b), complex(mu_b)
        k = 2 * math.pi * frequency * np.sqrt(eps_b * mu_b) / _C0
        eta = _ETA0 * np.sqrt(mu_b / eps_b)
        g_te, g_tm, t_te, t_tm = self._evaluate(frequency, q_in if np.any(np.imag(q_in) != 0) else np.real(q_in),
                                                eps_b, mu_b)
        z_te, z_tm = eta / q_in, eta * q_in
        zero = np.zeros(len(q_in), complex)
        out = (q_in * k, z_te, z_tm) if self.transmits else (zero, zero, zero)
        with np.errstate(divide="ignore", invalid="ignore"):
            return TwoPort(g_te, g_tm, t_te, t_tm, q_in * k, out[0], z_te, z_tm, out[1], out[2],
                           z_te * (1 + g_te) / (1 - g_te), z_tm * (1 + g_tm) / (1 - g_tm), self.thickness)

    def _rotated(self, R: np.ndarray):
        return self

    def _cells(self, mesh) -> dict:
        n = len(mesh)
        return {"kind": np.full(n, _KIND_STACK), "Z": np.zeros((n, 4), complex),
                "axis": _tangent_axes(mesh.normals, (1.0, 0.0, 0.0)), "stack": np.zeros(n, np.int64),
                "stacks": [self]}


@dataclass(frozen=True, eq=False)
class CellTensorImpedance:
    """A tensor surface impedance for every triangle of a mesh, ohms.

    Parameters
    ----------
    impedance : (T, 2, 2) complex, one :class:`TensorImpedance` matrix per
        triangle in the order of ``mesh.triangles``; all zeros marks a
        perfectly conducting triangle.
    axis : (3,) or (T, 3), the u direction, shared or per triangle (a
        fibre or corrugation direction that follows the surface).
    """

    impedance: np.ndarray
    axis: np.ndarray = (1.0, 0.0, 0.0)

    def __post_init__(self) -> None:
        z = _check_tensor(self.impedance, "impedance")
        if z.ndim != 3 or len(z) == 0:
            raise InputError(f"impedance must have shape (T, 2, 2); got {z.shape}")
        z.flags.writeable = False
        a = np.array(self.axis, dtype=float)
        if a.shape not in ((3,), (len(z), 3)) or np.any(np.linalg.norm(a.reshape(-1, 3), axis=1) == 0):
            raise InputError(f"axis must be a non-zero vector (3,) or one per triangle {(len(z), 3)}")
        a = np.ascontiguousarray(np.broadcast_to(a, (len(z), 3)))
        a = a / np.linalg.norm(a, axis=1, keepdims=True)
        a.flags.writeable = False
        object.__setattr__(self, "impedance", z)
        object.__setattr__(self, "axis", a)

    def __len__(self) -> int:
        return len(self.impedance)

    def _rotated(self, R: np.ndarray):
        return CellTensorImpedance(self.impedance, self.axis @ R.T)

    def _cells(self, mesh) -> dict:
        z = self.impedance.reshape(-1, 4)
        kind = np.where(np.any(z != 0, axis=1), _KIND_Z, _KIND_PEC)
        return {"kind": kind, "Z": z, "axis": _tangent_axes(mesh.normals, self.axis),
                "stack": np.full(len(z), -1), "stacks": []}


@dataclass(frozen=True, eq=False)
class CellMaterials:
    """Any material per triangle, from an id per triangle and a table ``{id: material}``.

    Parameters
    ----------
    ids : (T,) integers, e.g. gmsh physical groups or CAD part tags.
    materials : ``{id: material}`` with :class:`PEC`, :class:`Impedance`,
        :class:`TensorImpedance`, :class:`LayerStack` or a number (ohms) for
        every id present.

    This is the general per-triangle assignment: a metal skin with a
    radar-absorbing coating on some panels, a tensor-impedance strip and a
    layered radome, all on one mesh. The kernels gather each sample's
    values and read each stack's table per sample, so the cost does not
    depend on how many materials there are.
    """

    ids: np.ndarray
    materials: Mapping

    def __post_init__(self) -> None:
        ids = np.array(self.ids).reshape(-1) if np.ndim(self.ids) == 1 else None
        if ids is None or ids.size == 0:
            raise InputError("ids must be a 1-D array with one id per triangle")
        table = {}
        for key in np.unique(ids):
            k = key.item()
            if k not in self.materials:
                raise InputError(f"no material given for cell id {k!r}; ids present: "
                                 f"{np.unique(ids).tolist()}")
            m = self.materials[k]
            if not isinstance(m, (PEC, Impedance, TensorImpedance, LayerStack, TabulatedStack)):
                m = Impedance(_as_impedance(m))
            table[k] = m
        ids.flags.writeable = False
        object.__setattr__(self, "ids", ids)
        object.__setattr__(self, "materials", table)

    def __len__(self) -> int:
        return len(self.ids)

    def __repr__(self) -> str:
        return f"CellMaterials({len(self.ids)} cells, {len(self.materials)} materials)"

    def _rotated(self, R: np.ndarray):
        return CellMaterials(self.ids, {k: m._rotated(R) for k, m in self.materials.items()})

    def _cells(self, mesh) -> dict:
        n = len(self.ids)
        out = {"kind": np.zeros(n, np.int64), "Z": np.zeros((n, 4), complex),
               "axis": _tangent_axes(mesh.normals, (1.0, 0.0, 0.0)), "stack": np.full(n, -1),
               "stacks": []}
        for k, m in self.materials.items():
            sel = self.ids == k
            part = m._cells(mesh)
            out["kind"][sel] = part["kind"][sel]
            out["Z"][sel] = part["Z"][sel]
            out["axis"][sel] = part["axis"][sel]
            if part["stacks"]:
                out["stack"][sel] = len(out["stacks"])
                out["stacks"].append(part["stacks"][0])
        return out


def _scalar_cells(mesh, zs) -> dict:
    """Per-triangle description of scalar impedances (0 = PEC)."""
    z = np.broadcast_to(np.asarray(zs, complex), (len(mesh),))
    Z = np.zeros((len(mesh), 4), complex)
    Z[:, 0] = Z[:, 3] = z
    return {"kind": np.where(z != 0, _KIND_Z, _KIND_PEC), "Z": Z,
            "axis": _tangent_axes(mesh.normals, (1.0, 0.0, 0.0)), "stack": np.full(len(mesh), -1),
            "stacks": []}


PEC._cells = lambda self, mesh: _scalar_cells(mesh, 0.0)
PEC._rotated = lambda self, R: self
Impedance._cells = lambda self, mesh: _scalar_cells(mesh, self.surface_impedance)
Impedance._rotated = lambda self, R: self
CellImpedance._cells = lambda self, mesh: _scalar_cells(mesh, self.surface_impedance)
CellImpedance._rotated = lambda self, R: self

# ----------------------------------------------------------------------------
# One material model for every mechanism: the response against tangential wavenumber
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class SurfaceWave:
    """A wave bound to a surface: a pole of its reflection coefficient beyond the background's k.

    kt : complex tangential wavenumber, rad/m (Im < 0 with loss).
    polarisation : ``"TM"`` (H across the direction of travel, carried by
        inductive surfaces and dielectric coatings) or ``"TE"``.
    """

    kt: complex
    polarisation: str


class SurfaceModel:
    """A surface material at one frequency in one background, against the tangential wavenumber k_t.

    Physical optics reads a material at real angles of incidence. Edge
    currents, creeping waves and surface waves need the same material at
    and beyond grazing (k_t >= k) and at complex k_t, and transmission needs
    both sides of it [Chew ch. 2; Senior & Volakis 1995]. This object is
    that one description; :meth:`LayerStack.reflection` and
    :meth:`LayerStack.two_port` are its values at real angles.

    Parameters
    ----------
    material : :class:`PEC`, :class:`Impedance`, :class:`TensorImpedance`
        or :class:`LayerStack`. One triangle of a :class:`CellImpedance` or
        :class:`CellTensorImpedance` is given by ``_surface_model(...,
        cell=i)`` of those classes, and :class:`CellMaterials` gives one
        model per material.
    frequency : Hz.
    eps_b, mu_b : relative permittivity and permeability of the background.

    Attributes
    ----------
    k, eta : wavenumber (rad/m) and wave impedance (ohms) of the background.
    edge_class : ``"pec"``, ``"impedance"`` (opaque: a Leontovich surface, a
        stack on a conductor or on a half-space), ``"tensor"`` (an
        anisotropic impedance) or ``"sheet"`` (a stack with the background
        behind it, which a wave can cross).
    symmetric : for a sheet, True when it is the same seen from either side,
        so that it splits into an even and an odd half
        (:meth:`bisection_impedances`).

    Every method takes k_t as a number or an array, real or complex, and
    uses the proper sheet: Im(kz) <= 0 in the background and in a half-space
    backing, so a wave beyond grazing is evanescent away from the surface.
    (At a real *angle* in a lossy background k_t is complex and the root is
    chosen differently: use :meth:`LayerStack.two_port` there.)

    A :class:`TensorImpedance` depends on the direction the wave travels
    along the surface as well. Every method takes ``phi_deg``, the angle of
    the tangential wavevector from the tensor's axis u, measured towards
    v = n x u (:meth:`angle_from_axis` finds it for a triangle). In the
    frame of that wave, TM along the direction of travel p and TE along
    s = n x p, the tensor is Z' = R^T Z R and the reflected tangential E is
    (Z' - Z_w)(Z' + Z_w)^-1 E_inc with Z_w = diag(eta kz / k, eta k / kz),
    whose off-diagonal terms couple TE and TM [Senior & Volakis 1995;
    Hoppe & Rahmat-Samii 1995]: the operator of ``core.physics.general_currents``.
    Other materials ignore ``phi_deg``.
    """

    def __init__(self, material, frequency: float, eps_b: complex = 1.0, mu_b: complex = 1.0) -> None:
        if not isinstance(material, (PEC, Impedance, TensorImpedance, LayerStack, TabulatedStack)):
            raise InputError(f"SurfaceModel takes a PEC, an Impedance, a TensorImpedance, a LayerStack or a "
                             f"TabulatedStack (one cell of a per-cell material); got {type(material).__name__}")
        self.material, self.frequency = material, float(frequency)
        self.eps_b, self.mu_b = complex(eps_b), complex(mu_b)
        self.k = complex(2 * math.pi * self.frequency * np.sqrt(self.eps_b * self.mu_b) / _C0)
        self.eta = complex(_ETA0 * np.sqrt(self.mu_b / self.eps_b))
        self.symmetric = False
        if isinstance(material, TabulatedStack):
            self.edge_class = "sheet" if material.transmits else "impedance"
            self.symmetric = material.transmits                      # its data are for either side
        elif isinstance(material, LayerStack):
            self.edge_class = "sheet" if material.transmits else "impedance"
            if material.transmits:
                desc = self._compact([(L.eps_r(self.frequency), L.mu_r(self.frequency)) for L in material.layers],
                                     [L.thickness for L in material.layers],
                                     [L.sheet_impedance for L in material.layers])
                self.symmetric = (desc[0] == desc[0][::-1] and desc[1] == desc[1][::-1]
                                  and desc[2] == desc[2][::-1])
        elif isinstance(material, TensorImpedance):
            self.edge_class = "tensor" if np.any(material.impedance != 0) else "pec"
        else:
            zs = 0.0 if isinstance(material, PEC) else material.surface_impedance
            self.edge_class = "pec" if zs == 0 else "impedance"

    def impedance_matrix(self, phi_deg=0.0) -> np.ndarray:
        """(..., 2, 2) impedance of the face in the (TM, TE) frame of a wave travelling at ``phi_deg``, ohms.

        E_tan = Z' J with J = n x H. For a :class:`TensorImpedance`
        Z' = R^T Z R; an isotropic impedance is the same in every frame.
        Defined for materials that are an impedance at every tangential
        wavenumber (not layer stacks: see :meth:`equivalent_impedance`).
        """
        m = self.material
        if isinstance(m, (LayerStack, TabulatedStack)):
            raise InputError(f"a {type(m).__name__} has no single impedance matrix: use equivalent_impedance(kt)")
        phi = np.radians(np.asarray(phi_deg, float))
        if not isinstance(m, TensorImpedance):
            zs = 0.0 if isinstance(m, PEC) else m.surface_impedance
            return zs * np.broadcast_to(np.eye(2), phi.shape + (2, 2)) + 0j
        c, sn = np.cos(phi), np.sin(phi)                             # p = c u + sn v, s = -sn u + c v
        (zuu, zuv), (zvu, zvv) = m.impedance
        cc, ss, cs = c * c, sn * sn, c * sn
        return np.stack([np.stack([zuu * cc + (zuv + zvu) * cs + zvv * ss,
                                   (zvv - zuu) * cs + zuv * cc - zvu * ss], -1),
                         np.stack([(zvv - zuu) * cs - zuv * ss + zvu * cc,
                                   zuu * ss - (zuv + zvu) * cs + zvv * cc], -1)], -2)

    def cross_coupling(self, phi_deg=0.0):
        """Size of the TE-TM coupling for a wave at ``phi_deg``: max off-diagonal over max diagonal of Z'.

        0 for isotropic materials and along a principal axis of a diagonal
        tensor. Edge and creeping-wave terms that keep only the diagonal
        impedances (:meth:`equivalent_impedance`) leave this much out.
        """
        z = np.abs(self.impedance_matrix(phi_deg))
        off = np.maximum(z[..., 0, 1], z[..., 1, 0])
        on = np.maximum(z[..., 0, 0], z[..., 1, 1])
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(off == 0, 0.0, off / on)

    def angle_from_axis(self, normal, direction) -> float:
        """``phi_deg`` of a direction on a face with unit ``normal``: its angle from u, towards v = n x u.

        u is the tensor's axis with its normal component removed, as the
        kernels take it for each triangle. 0 for materials without an axis.
        """
        if not isinstance(self.material, TensorImpedance):
            return 0.0
        n = np.asarray(normal, float)
        u = _tangent_axes(n[None, :], self.material.axis)[0]
        d = np.asarray(direction, float)
        return float(np.degrees(np.arctan2(d @ np.cross(n, u), d @ u)))

    @staticmethod
    def _compact(lines, thick, sheets):
        """Layers of zero thickness removed: (lines, thicknesses, the sheet at each of the n + 1 junctions)."""
        junction = [None if z is None else complex(z) for z in sheets] + [None]
        lines, thick = list(lines), list(thick)
        j = 0
        while j < len(lines):
            if thick[j] == 0:
                a, b = junction[j], junction.pop(j + 1)
                junction[j] = b if a is None else a if b is None else a * b / (a + b)
                del lines[j], thick[j]
            else:
                j += 1
        return lines, thick, junction

    def _spectral(self, kt):
        kt = np.atleast_1d(np.asarray(kt))
        s2 = (kt / self.k) ** 2
        if self.k.imag == 0 and not np.iscomplexobj(kt):
            s2 = s2.real
        q = _normal_wavenumber(self.eps_b * self.mu_b, self.eps_b * self.mu_b, s2, proper=True)
        return s2, np.where(q == 0, 1e-150, q)                       # exact grazing: its limit

    def two_port(self, kt, side: Literal["front", "back"] = "front", phi_deg=0.0, _ends=None) -> TwoPort:
        """The :class:`TwoPort` at tangential wavenumber k_t (rad/m), for a wave arriving on ``side``.

        ``phi_deg`` is the direction of travel along a :class:`TensorImpedance`
        (one value, or one per k_t); its two-port carries the cross-polar
        reflections as well.
        """
        s2, q = self._spectral(kt)
        m = self.material
        with np.errstate(divide="ignore", invalid="ignore"):
            if isinstance(m, TabulatedStack):
                return m._ports(self.frequency, q + 0j, self.eps_b, self.mu_b, side)
            if isinstance(m, LayerStack):
                if side == "back" and not m.transmits and m.backing != "pec":
                    # k_t is the same on both sides; the arrival medium is the backing
                    eps_f, mu_f = complex(m.backing.eps_r(self.frequency)), _mu_r(m.backing, self.frequency)
                    s2 = s2 * (self.eps_b * self.mu_b) / (eps_f * mu_f)
                    q = _normal_wavenumber(eps_f * mu_f, eps_f * mu_f, s2, proper=True)
                return m._ports(self.frequency, s2, q, self.eps_b, self.mu_b, side, proper=True, ends=_ends)
            if side != "front":
                raise InputError(f"a {type(m).__name__} has no back side")
            if self.edge_class == "tensor":
                z = self.impedance_matrix(np.broadcast_to(np.asarray(phi_deg, float), q.shape))
                z_pp, z_ps, z_sp, z_ss = z[:, 0, 0], z[:, 0, 1], z[:, 1, 0], z[:, 1, 1]
                z_te, z_tm = self.eta / q, self.eta * q
                a_pp, a_ss = z_pp + z_tm, z_ss * q + self.eta           # (Z' + Z_w), its TE row times kz / k
                det = a_pp * a_ss - z_ps * z_sp * q                     # finite at grazing
                zero = np.zeros(len(q), complex)
                return TwoPort(((z_ss * q - self.eta) * a_pp - z_ps * z_sp * q) / det,
                               ((z_pp - z_tm) * a_ss - z_ps * z_sp * q) / det, zero, zero, q * self.k, zero,
                               z_te, z_tm, zero, zero, z_ss + zero, z_pp + zero, 0.0,
                               2 * z_tm * z_ps * q / det, 2 * self.eta * z_sp / det)
            zs = 0.0 if isinstance(m, (PEC, TensorImpedance)) else m.surface_impedance
            z_te, z_tm = self.eta / q, self.eta * q
            zero = np.zeros(len(q), complex)
            g_te = zero - 1 if zs == 0 else (zs * q - self.eta) / (zs * q + self.eta)
            g_tm = zero - 1 if zs == 0 else (zs - z_tm) / (zs + z_tm)
            return TwoPort(g_te, g_tm, zero, zero, q * self.k, zero, z_te, z_tm, zero, zero,
                           zero + zs, zero + zs)

    def equivalent_impedance(self, kt, side: Literal["front", "back"] = "front", phi_deg=0.0):
        """(Z_TE, Z_TM), ohms: the Leontovich impedance with this material's reflection at k_t.

        Z_q = z_q (1 + Gamma_q) / (1 - Gamma_q) with z_q the background's wave
        impedance across the face, eta k / kz (TE) or eta kz / k (TM)
        [Senior & Volakis 1995], evaluated as the input impedance of
        the first layer so that it is exact at grazing. For an :class:`Impedance` it is the
        surface impedance itself at every k_t; for a stack it depends on k_t
        and on the polarisation, and at k_t = k it is the grazing impedance
        that a creeping wave meets. For a :class:`TensorImpedance` these
        are the diagonal terms of Z' at ``phi_deg``, Z_TM = p . Z p along the
        direction of travel and Z_TE = s . Z s across it;
        :meth:`cross_coupling` says how much the pair leaves out.
        """
        tp = self.two_port(kt, side, phi_deg)
        return tp.z_te, tp.z_tm

    def bisection_impedances(self, kt):
        """((Z_even_TE, Z_even_TM), (Z_odd_TE, Z_odd_TM)), ohms, of a symmetric sheet.

        A wall that is the same from both sides responds to any excitation
        as the sum of an even part, for which its mid-plane is a magnetic
        wall, and an odd part, for which it is an electric wall. Each half
        is an opaque impedance surface, so the wall's free edge is the sum
        of two impedance half-plane problems [Rojas & Pathak 1989; Senior &
        Volakis 1995]. The impedances are those of half the wall on
        each wall. With Gamma_e and Gamma_o their reflection coefficients,
        the wall has Gamma = (Gamma_e + Gamma_o) / 2 and T = (Gamma_e -
        Gamma_o) / 2. A resistive sheet R has Z_even = 2 R and Z_odd = 0.
        """
        if self.edge_class != "sheet" or not self.symmetric:
            raise InputError("bisection needs a LayerStack with backing=\"background\" that is "
                             "the same seen from either side")
        if isinstance(self.material, TabulatedStack):                 # Gamma_e = Gamma + T, Gamma_o = Gamma - T
            tp = self.two_port(kt)
            with np.errstate(divide="ignore", invalid="ignore"):
                return tuple((tp.z_in_te * (1 + g_te) / (1 - g_te), tp.z_in_tm * (1 + g_tm) / (1 - g_tm))
                             for g_te, g_tm in ((tp.gamma_te + tp.t_te, tp.gamma_tm + tp.t_tm),
                                                (tp.gamma_te - tp.t_te, tp.gamma_tm - tp.t_tm)))

        def half(wall):
            def ends(lines, thick, sheets):
                lines, thick, junction = self._compact(lines, thick, sheets)
                n = len(lines)
                m = n // 2
                if n % 2:
                    return lines[:m + 1], thick[:m] + [thick[m] / 2], junction[:m + 1], wall, None
                mid = junction[m]
                return lines[:m], thick[:m], junction[:m], wall, None if mid is None else 2 * mid
            tp = self.two_port(kt, _ends=ends)
            return tp.z_te, tp.z_tm

        return half("pmc"), half("pec")

    def surface_wave_modes(self, max_modes: int = 8, phi_deg: float = 0.0):
        """The bound surface waves of the face, as a list of :class:`SurfaceWave`, slowest first.

        These are the poles of the reflection coefficient on the proper
        sheet [Chew ch. 2]: beyond the background's k on a reactive face,
        and inside it on a mostly resistive one (a Zenneck wave, which
        decays quickly along the face). An
        :class:`Impedance` has them in closed form: a TM wave at
        k_t = k sqrt(1 - (Z / eta)^2) on an inductive surface (Im Z > 0) and
        a TE wave at k sqrt(1 - (eta / Z)^2) on a capacitive one. A
        :class:`TensorImpedance` has up to two for travel at ``phi_deg``,
        the roots in q = kz / k of det(Z' + Z_w) = 0,

            eta z_ss q^2 + (z_pp z_ss - z_ps z_sp + eta^2) q + eta z_pp = 0,

        that decay away from the face (Im q < 0); they are TM and TE along
        a principal axis and ``"hybrid"`` otherwise. For a
        stack, 1 / Gamma is searched along real k_t from k to the largest
        index in the stack and each minimum is polished by the secant method
        in the complex plane, so modes far from the real axis (heavy loss)
        and leaky modes are not found. A lossless background only.
        """
        if self.k.imag != 0 or self.edge_class == "pec" or isinstance(self.material, TabulatedStack):
            return []                                                # tabulated data stop at grazing
        m = self.material
        if isinstance(m, TensorImpedance):
            (z_pp, z_ps), (z_sp, z_ss) = self.impedance_matrix(float(phi_deg))
            plain = z_ps == 0 and z_sp == 0
            out = []
            for q in np.roots([self.eta * z_ss, z_pp * z_ss - z_ps * z_sp + self.eta ** 2, self.eta * z_pp]):
                if q.imag < -1e-14 * max(1.0, abs(q)):
                    kt = complex(self.k * np.sqrt(1 - q * q + 0j))
                    name = "hybrid" if not plain else "TM" if abs(z_pp + self.eta * q) <= abs(z_ss * q + self.eta) else "TE"
                    out.append(SurfaceWave(kt if kt.real >= 0 else -kt, name))
            return sorted(out, key=lambda w: -w.kt.real)[:max_modes]
        if isinstance(m, Impedance):
            zs, out = m.surface_impedance, []
            if zs.imag > 0:
                out.append(SurfaceWave(complex(self.k * np.sqrt(1 - (zs / self.eta) ** 2 + 0j)), "TM"))
            if zs.imag < 0:
                out.append(SurfaceWave(complex(self.k * np.sqrt(1 - (self.eta / zs) ** 2 + 0j)), "TE"))
            return out
        index = [abs(np.sqrt(L.eps_r(self.frequency) * L.mu_r(self.frequency) / (self.eps_b * self.mu_b)))
                 for L in m.layers]
        if not m.transmits and m.backing != "pec":
            index.append(abs(np.sqrt(complex(m.backing.eps_r(self.frequency)) * _mu_r(m.backing, self.frequency)
                                     / (self.eps_b * self.mu_b))))
        top = max(index)
        if top <= 1:
            return []
        u = 1 + (1.0002 * top - 1) * (np.arange(1, 6001) / 6000.0)
        found = []
        for i, name in enumerate(("TE", "TM")):
            def inverse(x, i=i):
                tp = self.two_port(np.atleast_1d(x) * self.k)
                return 1 / (tp.gamma_te, tp.gamma_tm)[i]

            f = np.abs(inverse(u))
            for n in np.flatnonzero((f[1:-1] < f[:-2]) & (f[1:-1] <= f[2:])) + 1:
                x0, x1 = complex(u[n]), complex(u[n]) + (u[1] - u[0]) * (0.2 + 0.1j)
                f0, f1 = complex(inverse(x0)[0]), complex(inverse(x1)[0])
                for _ in range(60):
                    if f1 == f0:
                        break
                    x0, x1, f0 = x1, x1 - f1 * (x1 - x0) / (f1 - f0), f1
                    f1 = complex(inverse(x1)[0])
                    if abs(x1 - x0) <= 1e-14 * abs(x1):
                        break
                if (np.isfinite(f1) and abs(f1) < 1e-8 and x1.real > 1 and x1.imag <= 1e-12
                        and x1.real < u[-1] and abs(x1 - u[n]) < 0.25 * (top - 1)
                        and all(abs(x1 * self.k - w.kt) > 1e-9 * abs(self.k) or w.polarisation != name
                                for w in found)):
                    found.append(SurfaceWave(complex(x1 * self.k), name))
        return sorted(found, key=lambda w: -w.kt.real)[:max_modes]


def _surface_model(self, frequency: float, eps_b: complex = 1.0, mu_b: complex = 1.0) -> SurfaceModel:
    """This material as a :class:`SurfaceModel` at a frequency, in a background (eps_b, mu_b)."""
    return SurfaceModel(self, frequency, eps_b, mu_b)


def _cell_surface_model(self, frequency: float, eps_b: complex = 1.0, mu_b: complex = 1.0, *,
                        cell: int) -> SurfaceModel:
    """The :class:`SurfaceModel` of one triangle of a per-cell material."""
    if isinstance(self, CellImpedance):
        return SurfaceModel(Impedance(self.surface_impedance[cell]), frequency, eps_b, mu_b)
    return SurfaceModel(TensorImpedance(self.impedance[cell], self.axis[cell]), frequency, eps_b, mu_b)


PEC._surface_model = Impedance._surface_model = LayerStack._surface_model = _surface_model
TensorImpedance._surface_model = TabulatedStack._surface_model = _surface_model
CellImpedance._surface_model = CellTensorImpedance._surface_model = _cell_surface_model
CellMaterials._surface_models = lambda self, frequency, eps_b=1.0, mu_b=1.0: {
    k: m._surface_model(frequency, eps_b, mu_b) for k, m in self.materials.items()}

Material = (PEC | Impedance | TensorImpedance | LayerStack | TabulatedStack | CellImpedance
            | CellTensorImpedance | CellMaterials)

MaterialMode = Literal["assigned", "pec"]


@dataclass(frozen=True)
class Physics:
    """Which scattering mechanisms a model includes beyond physical optics.

    The default, ``Physics()``, is the fastest path and the behaviour of
    every earlier release: physical optics on each surface's own material,
    where a mesh with no material is a perfect conductor (electric currents
    only, one fused kernel per hop), and no edge or creeping-wave terms.
    Everything else is opt-in.

    Parameters
    ----------
    materials : "assigned" (default) or "pec"
        ``"assigned"`` uses the material given to each surface or cell (PEC
        where none was given). ``"pec"`` ignores every assigned material
        and treats all surfaces as perfect conductors: the quickest way to
        get a first answer from a multi-material model.
    edges : bool
        Add the fringe field of sharp convex edges and open boundaries of
        PEC surfaces, as equivalent edge currents of the physical theory of
        diffraction [Michaeli 1984; Michaeli 1986a; Ufimtsev 2014]. Works in
        every model that has scattering. See :doc:`/theory/edges`.
    creeping : bool
        Replace the physical-optics current on smooth, convex PEC parts of
        the mesh by the Fock current: the transition across the shadow
        boundary and the creeping waves behind it [Fock 1965; Pathak et al.
        1980]. Works in every model that has scattering, for plane waves
        (the RCS models) and for the field of an antenna; the direct path is
        then no longer blocked by those parts, whose shadow is formed by
        their own current instead. See :doc:`/theory/creeping`.
    edge_turn_deg : float
        An interior mesh edge counts as a sharp edge when its two faces turn
        by more than this angle (default 20 degrees). Smooth facetted
        surfaces stay below it. The same angle separates smooth patches for
        creeping waves.
    samples_per_wavelength : float
        Samples per wavelength along edges (default 10) and launch points
        per mean mesh edge along shadow boundaries scale with it.
    creeping_threshold_db : float
        Creeping rays are followed until their current has decayed by this
        much (default 60 dB).
    """

    materials: MaterialMode = "assigned"
    edges: bool = False
    creeping: bool = False
    edge_turn_deg: float = 20.0
    samples_per_wavelength: float = 10.0
    creeping_threshold_db: float = 60.0

    def __post_init__(self) -> None:
        V.check_literal("materials", self.materials, MaterialMode)
        for name in ("edges", "creeping"):
            if not isinstance(getattr(self, name), (bool, np.bool_)):
                raise InputError(f"Physics.{name} must be True or False; got {getattr(self, name)!r}")
        if not 0.0 < float(self.edge_turn_deg) < 180.0:
            raise InputError(f"edge_turn_deg must be between 0 and 180; got {self.edge_turn_deg}")
        if not float(self.samples_per_wavelength) >= 2.0:
            raise InputError(f"samples_per_wavelength must be >= 2; got {self.samples_per_wavelength}")
        if not 20.0 <= float(self.creeping_threshold_db) <= 120.0:
            raise InputError(f"creeping_threshold_db must be within [20, 120]; "
                             f"got {self.creeping_threshold_db}")

    @property
    def is_default(self) -> bool:
        """True when nothing beyond physical optics on the assigned materials is requested."""
        return not self.edges and not self.creeping and self.materials == "assigned"


__all__ = ["PEC", "Impedance", "TensorImpedance", "Layer", "LayerStack", "CellImpedance",
           "CellTensorImpedance", "CellMaterials", "Material", "Physics", "TabulatedStack", "TwoPort", "SurfaceModel",
           "SurfaceWave"]
