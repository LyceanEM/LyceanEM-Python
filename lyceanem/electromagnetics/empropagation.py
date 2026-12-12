"""
LyceanEM 0.1's propagation kernels (not carried into 0.2).

0.2's kernels live in ``lyceanem.core`` and are reached through the model
functions, so the 0.1 kernels have no wrappers. This module exists to say
so; see :mod:`lyceanem.legacy`.
"""
from .. import legacy as _L

__getattr__ = _L.not_carried(__name__, {
    "calculate_conformalVectors": "use PointSet.local_frames(), or an excitation with "
                                  "frame='local' (lyceanem.Uniform, lyceanem.Steered)",
    "vector_mapping": "use PointSet.local_frames()",
}, default=("0.2's kernels are internal; use the model functions (lyceanem.scattering, "
            "lyceanem.farfield, lyceanem.coupling, lyceanem.time_domain.scattering)"))
