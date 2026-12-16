Changelog
=========

0.2
---

The 0.2 series, released from ``master``: every push that changes the
package is published as the next 0.2.x, starting at 0.2.0. It replaces
0.1; ``pip install "lyceanem<0.2"`` keeps 0.1.131.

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
Edge currents, creeping waves, materials per triangle
    :class:`~lyceanem.Physics` selects scattering mechanisms beyond
    physical optics, per call or per :class:`~lyceanem.Solver`. The
    default is unchanged and stays the fastest path: physical optics, with
    every mesh a perfect conductor unless a material is assigned.
    ``Physics(edges=True)`` adds first-order edge diffraction as Michaeli
    equivalent edge currents on open boundaries and sharp convex edges, in
    every model with scattering (:doc:`theory/edges`).
    ``Physics(creeping=True)`` adds Fock transition and creeping-wave
    currents on the smooth convex PEC parts of any mesh, for plane waves
    and for the field of an antenna, in every model with scattering
    (:doc:`theory/creeping`).
    :func:`~lyceanem.multistatic_rcs` gives the bistatic scattering
    matrices for every pair of transmit and receive directions
    (:class:`~lyceanem.MultistaticScatteringMatrix`).
    :class:`~lyceanem.CellImpedance` and
    :meth:`lyceanem.Surface.from_meshio` assign a surface impedance to
    every triangle; ``Physics(materials="pec")`` ignores assigned
    materials. :class:`~lyceanem.TensorImpedance`,
    :class:`~lyceanem.CellTensorImpedance`, :class:`~lyceanem.LayerStack`
    (:class:`~lyceanem.Layer`) and :class:`~lyceanem.CellMaterials` add
    anisotropic impedances and layered coatings, per surface or per
    triangle, in every model with scattering. Edge currents and creeping
    waves remain perfectly conducting only; coated edges are reported by a
    :class:`~lyceanem.errors.PhysicsWarning`. Gallery example 12 shows the
    four kinds of material.
    :func:`~lyceanem.monostatic_rcs` accepts targets with mixed
    materials. New meshes :func:`lyceanem.mesh.sphere` and
    :func:`lyceanem.mesh.cylinder`.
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
    3D figures in the gallery, quick start and plotting guide have an
    Interactive Scene tab (vtk.js), as in PyVista's documentation. The
    gallery is built on a developer's computer (``docs/prebuild.py``) and
    published to the ``docs-gallery`` branch for Read the Docs.
    ``LYCEANEM_ENGINE`` (``numpy`` or ``drjit``) overrides the engine that
    ``engine="auto"`` picks.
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
    (setuptools-scm); every push to ``master`` is released to PyPI and the
    lyceanem conda channel, and development builds of any branch go to
    TestPyPI by hand; ``python -m lyceanem`` checks an installation.

0.1.x
-----

See the release history on GitHub.
