"""
LyceanEM 0.1 acceleration structures (temporary: removed in 0.3).

0.2 builds its ray-tracing structures itself and caches them in the
:class:`lyceanem.Solver`, so there is nothing to construct. These classes
exist so 0.1 scripts that build one and pass it to
``calculate_scattering(..., acceleration_structure=...)`` keep running: the
model ignores the argument. See :mod:`lyceanem.legacy`.
"""
from __future__ import annotations

from .. import legacy as L
from ..errors import NotSupportedError

_REPLACEMENT = ("nothing: LyceanEM 0.2 builds and caches its ray-tracing structures; reuse a "
                "lyceanem.Solver across calls")


@L.deprecated_class(_REPLACEMENT)
class Tile_acceleration_structure:
    """Placeholder for 0.1's tiled structure: keeps the mesh, builds nothing."""

    def __init__(self, blocking_mesh, n_cells=1):
        self.blocking_mesh = blocking_mesh
        self.n_cells = n_cells

    def calculate_scattering(self, *args, **kwargs):
        raise NotSupportedError("call lyceanem.models.frequency_domain.calculate_scattering, or "
                                "lyceanem.scattering(), instead of an acceleration structure")


@L.deprecated_class(_REPLACEMENT)
class Brute_Force_acceleration_structure:
    """Placeholder for 0.1's brute-force structure: keeps the mesh, builds nothing."""

    def __init__(self, blocking_mesh):
        self.blocking_mesh = blocking_mesh

    def calculate_scattering(self, *args, **kwargs):
        raise NotSupportedError("call lyceanem.models.frequency_domain.calculate_scattering, or "
                                "lyceanem.scattering(), instead of an acceleration structure")


__all__ = ["Tile_acceleration_structure", "Brute_Force_acceleration_structure"]
