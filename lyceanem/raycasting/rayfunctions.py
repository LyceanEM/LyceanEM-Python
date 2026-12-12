"""
LyceanEM 0.1's ray tracer (not carried into 0.2).

0.2 traces rays inside its engines (Mitsuba 3 with Dr.Jit, or a NumPy BVH),
so the 0.1 ray functions have no wrappers. This module exists to say so;
see :mod:`lyceanem.legacy`.
"""
from .. import legacy as _L

__getattr__ = _L.not_carried(__name__, {
    "visiblespace": "use lyceanem.aperture_projection(), or the aperture_projection wrapper in "
                    "lyceanem.models.frequency_domain",
}, default=("0.2 traces rays inside its engines; use the model functions (lyceanem.scattering, "
            "lyceanem.farfield, lyceanem.aperture_projection)"))
