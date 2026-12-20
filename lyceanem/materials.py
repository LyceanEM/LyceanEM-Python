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
from .errors import InputError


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


def _normal_wavenumber(n2, nb2, s2):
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
    """
    q = np.sqrt(n2 / nb2 - s2 + 0j)
    n_b = np.sqrt(nb2 + 0j)                                      # principal root: Re >= 0
    im = q.imag * n_b.real + q.real * n_b.imag                   # Im(kz) / k0
    re = q.real * n_b.real - q.imag * n_b.imag                   # Re(kz) / k0
    decaying = np.where((im > 0) | ((im == 0) & (re < 0)), -q, q)
    if not (n_b.imag != 0 and np.imag(nb2) < 0):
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
    """

    thickness: float
    relative_permittivity: complex = 1.0
    relative_permeability: complex = 1.0
    conductivity: float = 0.0
    sheet_impedance: Optional[complex] = None

    def __post_init__(self) -> None:
        if not (np.isfinite(self.thickness) and self.thickness >= 0):
            raise InputError(f"Layer.thickness must be >= 0; got {self.thickness}")
        if complex(self.relative_permittivity).imag > 0 or complex(self.relative_permeability).imag > 0:
            raise InputError("a passive layer has Im(eps_r) <= 0 and Im(mu_r) <= 0 (exp(+j w t))")
        if self.conductivity < 0:
            raise InputError("Layer.conductivity must be >= 0")
        if self.sheet_impedance is not None and complex(self.sheet_impedance).real < 0:
            raise InputError("Layer.sheet_impedance must have Re >= 0 (passive)")

    def eps_r(self, frequency: float) -> complex:
        return complex(self.relative_permittivity) - 1j * self.conductivity / (
            2 * math.pi * frequency * _EPS0)


@dataclass(frozen=True, eq=False)
class LayerStack:
    """Layers on a backing: coatings, absorbers, screens, painted or composite skins.

    Parameters
    ----------
    layers : sequence of :class:`Layer`, the outermost (illuminated) first.
    backing : ``"pec"`` (default), ``"free_space"`` or a
        :class:`~lyceanem.Medium` (a half-space, e.g. soil or concrete).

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

    Only the reflected side is modelled: with a ``"free_space"`` or Medium
    backing the transmitted wave is not radiated, and the mesh still blocks
    rays. Valid where the surface's radius of curvature is large against the
    wavelength and the stack thickness, and the stack is uniform over the
    illuminated footprint; coated edges get no edge currents.
    """

    layers: Sequence[Layer]
    backing: object = "pec"

    def __post_init__(self) -> None:
        layers = tuple(self.layers)
        if not layers or any(not isinstance(x, Layer) for x in layers):
            raise InputError("LayerStack.layers must be a non-empty sequence of Layer objects")
        if not (self.backing in ("pec", "free_space") if isinstance(self.backing, str)
                else hasattr(self.backing, "eps_r")):
            raise InputError('LayerStack.backing must be "pec", "free_space" or a Medium')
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

        def line(eps, mu):
            q = _normal_wavenumber(eps * mu, eps_b * mu_b, s2)
            return q, (mu / mu_b) / q, q / (eps / eps_b)           # kz/k, z_TE, z_TM

        z_out = (1.0 / c, c + 0j)                                   # background: TE, TM
        lines = [line(L.eps_r(frequency), complex(L.relative_permeability)) for L in self.layers]
        last = lines[-1]
        if self.backing == "pec":
            g = [-np.ones(len(c), complex), -np.ones(len(c), complex)]
        else:
            if self.backing == "free_space":
                zb = z_out
            else:
                zb = line(self.backing.eps_r(frequency), complex(self.backing.relative_permeability))[1:]
            g = [(zb[i] - last[1 + i]) / (zb[i] + last[1 + i]) for i in range(2)]
        for j in range(len(self.layers) - 1, -1, -1):
            L, (q, z_te, z_tm) = self.layers[j], lines[j]
            ph = np.exp(-2j * q * k_b * L.thickness)
            outer = z_out if j == 0 else lines[j - 1][1:]
            for i, z in enumerate((z_te, z_tm)):
                gi = g[i] * ph
                if L.sheet_impedance is not None:
                    y = z * eta_b / complex(L.sheet_impedance)
                    gi = (2 * gi - y * (1 + gi)) / (2 + y * (1 + gi))
                r = (z - outer[i]) / (z + outer[i])
                g[i] = (r + gi) / (1 + r * gi)
        return g[0], g[1]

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
            if not isinstance(m, (PEC, Impedance, TensorImpedance, LayerStack)):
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

Material = (PEC | Impedance | TensorImpedance | LayerStack | CellImpedance | CellTensorImpedance
            | CellMaterials)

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
           "CellTensorImpedance", "CellMaterials", "Material", "Physics"]
