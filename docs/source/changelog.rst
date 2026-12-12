Changelog
=========

0.2.0 (in development)
----------------------

New API
    Typed, immutable inputs (:class:`~lyceanem.PointSet`,
    :class:`~lyceanem.TriangleMesh`, :class:`~lyceanem.Pose`,
    :class:`~lyceanem.Antenna`, :class:`~lyceanem.Environment`,
    :class:`~lyceanem.SphericalGrid`, excitation recipes) and one result
    type per model, with analysis methods. SI units, degrees named
    ``*_deg``, keyword-only options, a single exception hierarchy.
New engine
    One set of fused kernels running on Dr.Jit (CUDA with OptiX, Metal,
    LLVM with Embree) or NumPy. Pure-Python package: ``pip install``
    everywhere, no compiled extension.
Physics
    Exact point-current propagator with near-field terms; physical-optics
    currents on PEC and impedance surfaces; up to three scattering orders
    (iterative physical optics); true far fields; time domain by
    frequency sweep with shared visibility; long paths with float64
    frames for space-to-ground links.
New models
    :func:`~lyceanem.coupling`, :func:`~lyceanem.monostatic_rcs`; element
    patterns with beamforming by weights; beam maps from the Gram matrix.
Memory
    Every model is chunked over outputs, scatter samples and batches to fit
    a memory budget (``memory_limit=``, :func:`~lyceanem.set_memory_limit`,
    ``LYCEANEM_MEMORY_LIMIT``, or half the available memory, cgroup and
    Slurm aware), halves a launch that runs out of memory, and frees its
    memory on return; :func:`~lyceanem.release_memory` and
    ``Solver.release()`` give back cached structures.
Plotting
    PyVista replaces matplotlib: interactive 3D scenes and meshes with
    normals, 3D patterns over the platform, azimuth-elevation maps, fields
    at points, and line graphs as PyVista charts. Every call returns its
    plotter or chart; ``to_pyvista()`` on geometry and results gives the
    PyVista datasets.
Documentation
    Rewritten user guide and theory with references; the eight examples
    rewritten for the new API; new examples for radar cross section and
    space-to-ground power beaming.
Deprecated
    The 0.1 functions and classes. They are kept through 0.2 as wrappers
    over the new API under their 0.1 import paths (``lyceanem.base_classes``,
    ``lyceanem.models``, ``lyceanem.geometry``, ``lyceanem.electromagnetics``,
    ``lyceanem.utility``, ``lyceanem.tests.reflectordata``), take and return
    meshio meshes as before, and emit
    :class:`~lyceanem.errors.LyceanEMDeprecationWarning`. They need meshio
    (``pip install lyceanem[legacy]``) and are removed in 0.3; see
    :doc:`legacy`. 0.1's ray tracer, kernels and record types
    (``lyceanem.raycasting``, ``empropagation``, ``base_types``) have no
    wrappers and say so when used.
Packaging
    Pure-Python wheel and a noarch conda package; versions from git tags
    (setuptools-scm). Development builds of the ``DrJit-OverHaul`` branch
    go to TestPyPI and the ``dev`` label of the lyceanem conda channel;
    ``python -m lyceanem`` checks an installation.

0.1.x
-----

See the release history on GitHub.
