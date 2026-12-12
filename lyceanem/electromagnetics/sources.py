"""
LyceanEM 0.1's source helpers (not carried into 0.2).

Sources in 0.2 are a :class:`lyceanem.Antenna` with a radiator model and an
excitation. This module exists to say so; see :mod:`lyceanem.legacy`.
"""
from .. import legacy as _L

__getattr__ = _L.not_carried(__name__, {}, default=(
    "describe sources with lyceanem.Antenna(aperture, radiator=...) and an excitation "
    "(lyceanem.Uniform, lyceanem.Steered, lyceanem.PerPoint)"))
