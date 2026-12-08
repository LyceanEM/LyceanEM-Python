"""
Scene objects: antennas, scattering surfaces, environments and the propagation medium.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Literal, Sequence

import numpy as np

from . import _validate as V
from .errors import InputError
from .materials import PEC, Impedance, Material
from .primitives import PointSet, Pose, TriangleMesh

EPS0 = 8.8541878188e-12      # F/m, CODATA 2018
MU0 = 1.25663706127e-6       # H/m
C0 = 299792458.0             # m/s

Radiator = Literal["huygens", "electric", "magnetic"]


# ----------------------------------------------------------------------------
# Medium
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class Medium:
    """A homogeneous background medium.

    Parameters
    ----------
    relative_permittivity, relative_permeability : complex
        eps_r and mu_r. Under exp(+j w t) a lossy medium has Im(eps_r) <= 0.
    conductivity : float, S/m
        Added as eps_r - j sigma / (w eps0).

    The propagation constant is gamma = alpha + j beta = j w sqrt(mu eps) with
    Re(gamma) >= 0, and the wave impedance is eta = sqrt(mu / eps) [AEE §4.3].
    This replaces the separate ``alpha`` and ``beta`` arguments of LyceanEM
    0.1: both now follow from frequency and the material.
    """

    relative_permittivity: complex = 1.0
    relative_permeability: complex = 1.0
    conductivity: float = 0.0

    def eps_r(self, frequency: float) -> complex:
        """Complex relative permittivity at a frequency, conductivity included."""
        return complex(self.relative_permittivity) - 1j * self.conductivity / (
            2 * math.pi * frequency * EPS0)

    def propagation_constant(self, frequency: float) -> complex:
        """gamma = alpha + j beta (1/m)."""
        g = 1j * 2 * math.pi * frequency * np.sqrt(
            MU0 * complex(self.relative_permeability) * EPS0 * self.eps_r(frequency) + 0j)
        return complex(-g if g.real < 0 else g)

    def phase_constant(self, frequency: float) -> float:
        """beta = Im(gamma) (rad/m)."""
        return self.propagation_constant(frequency).imag

    def attenuation_constant(self, frequency: float) -> float:
        """alpha = Re(gamma) (Np/m)."""
        return self.propagation_constant(frequency).real

    def wave_impedance(self, frequency: float) -> complex:
        """eta = sqrt(mu / eps) (ohms)."""
        return complex(np.sqrt(MU0 * complex(self.relative_permeability)
                               / (EPS0 * self.eps_r(frequency)) + 0j))

    @property
    def phase_velocity(self) -> float:
        """c / sqrt(Re(eps_r mu_r)): converts between frequency and wavelength (m/s)."""
        return C0 / math.sqrt((complex(self.relative_permittivity)
                               * complex(self.relative_permeability)).real)

    @property
    def is_lossless(self) -> bool:
        return (self.conductivity == 0 and complex(self.relative_permittivity).imag == 0
                and complex(self.relative_permeability).imag == 0)


FREE_SPACE = Medium()


# ----------------------------------------------------------------------------
# Surfaces and environments
# ----------------------------------------------------------------------------
@dataclass(frozen=True, eq=False)
class Surface:
    """A scattering surface: a mesh and its material.

    When a model runs with ``scattering >= 1`` each triangle becomes one
    sample (centroid, normal, area) carrying physical-optics currents
    [AEE §7.10-7.11]; mesh it at lambda/10 or finer for accurate currents,
    lambda/4 at the coarsest.
    """

    mesh: TriangleMesh
    material: Material = field(default_factory=PEC)

    def __post_init__(self) -> None:
        if not isinstance(self.mesh, TriangleMesh):
            raise InputError(f"Surface.mesh must be a TriangleMesh; got {type(self.mesh).__name__}")
        if not isinstance(self.material, (PEC, Impedance)):
            raise InputError(f"unknown material {self.material!r}")

    def transformed(self, pose: Pose) -> Surface:
        return Surface(self.mesh.transformed(pose), self.material)


def _as_surface(obj) -> Surface:
    if isinstance(obj, Surface):
        return obj
    if isinstance(obj, TriangleMesh):
        return Surface(obj)
    raise InputError(f"expected a TriangleMesh or Surface; got {type(obj).__name__}")


@dataclass(frozen=True, eq=False)
class Environment:
    """Everything around the antennas.

    Parameters
    ----------
    blockers : meshes that block rays but do not scatter.
    scatterers : meshes (PEC) or :class:`~lyceanem.Surface` objects that block rays and,
        when a model runs with ``scattering >= 1``, carry induced currents.
    """

    blockers: Sequence[TriangleMesh] = ()
    scatterers: Sequence[TriangleMesh | Surface] = ()

    def __post_init__(self) -> None:
        b = tuple(self.blockers) if not isinstance(self.blockers, TriangleMesh) else (self.blockers,)
        for m in b:
            if not isinstance(m, TriangleMesh):
                raise InputError(f"blockers must be TriangleMesh objects; got {type(m).__name__}")
        s = (self.scatterers,) if isinstance(self.scatterers, (TriangleMesh, Surface)) else tuple(self.scatterers)
        object.__setattr__(self, "blockers", b)
        object.__setattr__(self, "scatterers", tuple(_as_surface(x) for x in s))

    def transformed(self, pose: Pose) -> Environment:
        return Environment(tuple(m.transformed(pose) for m in self.blockers),
                           tuple(s.transformed(pose) for s in self.scatterers))


# ----------------------------------------------------------------------------
# Antenna
# ----------------------------------------------------------------------------
@dataclass(frozen=True, eq=False)
class Antenna:
    """An aperture, the structure it sits on, and where it is.

    Parameters
    ----------
    aperture : PointSet with areas. Each point is a sample of the aperture
        field; excitations assign its field and the radiator model turns the
        field into equivalent currents.
    structure : TriangleMesh or Surface, optional. Blocks rays; with
        ``scattering >= 1`` it also scatters (PEC unless a Surface says
        otherwise).
    pose : Pose applied to aperture and structure together.
    radiator : how an aperture field E_a becomes currents at each point:

        * ``"huygens"`` (default): J = n x H_a = -E_t / eta, M = E_a x n, the
          surface-equivalence currents of a forward-travelling aperture wave
          [AEE §7.8; AT §12.2]. Radiates only the tangential field, forward.
        * ``"magnetic"``: J = 0, M = 2 E_a x n, the PEC-backed (image) form:
          Smythe's first-kind Rayleigh-Sommerfeld aperture [AEE §7.4; Smythe
          1947].
        * ``"electric"``: J = -2 E_a / eta, M = 0, an electric current element
          along E_a (the PMC-backed form). Radiates any field direction,
          including normal to the surface, like a short dipole.

        All three give the same broadside field for a tangential E_a.
    """

    aperture: PointSet
    structure: TriangleMesh | Surface | None = None
    pose: Pose = field(default_factory=Pose)
    radiator: Radiator = "huygens"

    def __post_init__(self) -> None:
        if not isinstance(self.aperture, PointSet):
            raise InputError(f"aperture must be a PointSet; got {type(self.aperture).__name__}")
        if self.aperture.areas is None:
            raise InputError("the aperture needs areas (PointSet(..., areas=...)): each point is "
                             "a quadrature node of the aperture integral")
        if self.structure is not None and not isinstance(self.structure, (TriangleMesh, Surface)):
            raise InputError("structure must be a TriangleMesh, a Surface or None")
        V.check_literal("radiator", self.radiator, Radiator)

    def rotated(self, *, x_deg: float = 0.0, y_deg: float = 0.0, z_deg: float = 0.0) -> Antenna:
        """A copy rotated about the global axes (applied after the current pose)."""
        return replace(self, pose=self.pose.rotated(x_deg=x_deg, y_deg=y_deg, z_deg=z_deg))

    def translated(self, offset: Sequence[float]) -> Antenna:
        """A copy translated after the current pose."""
        return replace(self, pose=self.pose.translated(offset))

    def moved(self, pose: Pose) -> Antenna:
        """A copy with ``pose`` applied after the current pose."""
        return replace(self, pose=self.pose.then(pose))

    def world_aperture(self) -> PointSet:
        """The aperture with the pose applied (a new object; nothing is written back)."""
        return self.aperture.transformed(self.pose)

    def world_structure(self) -> Surface | None:
        """The structure with the pose applied, as a Surface (PEC if given as a mesh)."""
        if self.structure is None:
            return None
        return _as_surface(self.structure).transformed(self.pose)


__all__ = ["Medium", "FREE_SPACE", "Surface", "Environment", "Antenna", "Radiator", "C0"]
