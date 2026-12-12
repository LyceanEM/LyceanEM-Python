"""
LyceanEM 0.1's NumPy record types for its ray tracer (not carried into 0.2).

0.2 engines take meshes and point sets directly, so ``triangle_t``,
``scattering_t`` and the other record types have no replacement. This module
exists to say so; see :mod:`lyceanem.legacy`.
"""
from . import legacy as _L

__getattr__ = _L.not_carried(__name__, {}, default=(
    "0.2 passes lyceanem.TriangleMesh and lyceanem.PointSet objects to its engines instead of "
    "record arrays"))
