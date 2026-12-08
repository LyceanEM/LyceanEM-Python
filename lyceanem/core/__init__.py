"""
The engine core: physics, fused kernels and the array backends they run on.

Private to LyceanEM: the public API (``lyceanem.farfield`` and friends) is
the supported interface. Kept importable for validation and research code.

* ``physics``  point-current fields, far-field integrand, surface operators, media
* ``kernels``  fused hops, far fields, visibility cache, tile sources, RCS
* ``ops_numpy`` / ``ops_drjit``  the array interface for NumPy and Dr.Jit
"""
