"""
Surface materials: the local operators that turn incident fields into equivalent currents.

Each material is applied at every sample of a scattering surface in the
local tangent-plane (physical-optics) approximation [AEE §7.10-7.11; Knott
et al.]. Planned additions are tensor impedances, layer stacks (RAM,
radomes, walls) and tabulated metasurface cells; see :doc:`/theory/surface_operators`.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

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


Material = PEC | Impedance

__all__ = ["PEC", "Impedance", "Material"]
