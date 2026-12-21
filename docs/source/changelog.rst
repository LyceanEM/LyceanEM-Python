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
Holographic beamforming on surfaces
    :func:`~lyceanem.holographic_beamforming` gives the amplitude and phase
    weights (and 2 x 2 reflection) a surface needs to turn a plane wave or
    the field of any :class:`~lyceanem.Antenna` into beams, foci and, by
    least squares, nulls. :func:`~lyceanem.select_metatoms` then puts the
    closest atom of a :class:`~lyceanem.MetatomLibrary` on every triangle
    or unit cell. Libraries hold tabulated, angle-dependent, layer-stack,
    impedance or ideal phase-state atoms. ``surface()`` realises either
    result as one equivalent tensor impedance per triangle, exact at the
    design incidence, for every scattering model. ``scattered_pattern`` gives
    the equivalent-aperture or physical-optics pattern. Also available as
    ``lyceanem.beamforming.holographic_beamforming``. User guide
    :doc:`user_guide/holography`, theory :doc:`theory/holography`, gallery
    examples 13 to 15.
    ``profile.operator`` and :func:`~lyceanem.holography.scattering_operator`
    give a :class:`~lyceanem.holography.ScatteringOperator`: the field as
    F_0 + sum G x, computed once by the engine (exact against the scattering
    models to machine precision) and evaluated without loops. Dr.Jit can then
    differentiate it in forward and reverse mode with respect to phases,
    reflections, impedances, continuous atom parameters or a softmax choice
    of atoms, for gradient-based optimisation.
    :func:`~lyceanem.optimise_quantised_weights` optimises the selection of
    quantised weights against the pattern itself, where
    :func:`~lyceanem.select_metatoms` rounds cell by cell. The allowed
    weights are a library (or an array of complex weights), or a phase
    range, an amplitude range and a quantisation level
    (:meth:`MetatomLibrary.quantised <lyceanem.MetatomLibrary.quantised>`).
    The pattern asked for is a list of target peaks, a list of target nulls
    (each with its position and an importance weight), a full target map of
    the far field (dB on a grid, or a pattern, with an optional weight map),
    the profile's own targets, or any function of an operator's fields. The
    search is exact coordinate descent on the scattering operator, never
    worse than rounding. Gallery example 15.
Propagation media from ITU-R Recommendations
    :mod:`lyceanem.media` defines frequency-dependent media that every
    model, :class:`~lyceanem.Layer` and :class:`~lyceanem.LayerStack`
    backing accepts: :class:`~lyceanem.media.Atmosphere` (gaseous
    absorption and dispersion line by line, ITU-R P.676-13, on the static
    refractivity of ITU-R P.453-14; reference atmosphere of ITU-R P.835-7;
    relative humidity), :class:`~lyceanem.media.Cloud` (cloud and fog,
    ITU-R P.840-9), :class:`~lyceanem.media.Rain` (ITU-R P.838-3),
    :class:`~lyceanem.media.Water`, :class:`~lyceanem.media.SeaWater` and
    :class:`~lyceanem.media.Ice` (ITU-R P.527-6), and
    :class:`~lyceanem.media.BuildingMaterial` (ITU-R P.2040-4). Dilute media
    add (``Atmosphere() + Rain(25)``). Time-domain models now evaluate the
    medium at every bin, which also allows conducting media there. 0.1's
    atmospheric functions are wrapped again, corrected. User guide
    :doc:`user_guide/media`.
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
Python versions
    Python 3.11 or later, tested on 3.11 to 3.15 on Linux, Windows and
    macOS. Python 3.10, which reached end of life in October 2026, is no
    longer supported; pip on 3.10 installs the newest release that still
    supported it.
Both sides of a layer stack
    :meth:`~lyceanem.LayerStack.two_port` gives reflection and transmission
    for a wave arriving on either side of a stack, and
    ``backing="background"`` names the medium on the other side
    (``"free_space"`` still works). :class:`~lyceanem.materials.SurfaceModel`
    is a material against tangential wavenumber, beyond grazing: equivalent
    impedances, the even and odd halves of a symmetric wall, and bound
    surface waves. It takes conductors, impedances, layer stacks and tensor
    impedances (with the direction of travel, and the cross-polar
    reflection), and single triangles of the per-cell materials. This is the shared material layer for transmission and
    for edge currents and creeping waves on materials; the models do not
    radiate the transmitted wave yet.
Materials from measured or simulated reflection
    :class:`~lyceanem.TabulatedStack` defines a surface by its complex
    reflection coefficient against frequency, at normal incidence or per
    angle and polarisation, with optional transmission for a sheet: a
    metamaterial absorber, an artificial magnetic conductor, a
    frequency-selective surface. It goes wherever a
    :class:`~lyceanem.LayerStack` does, including
    :class:`~lyceanem.CellMaterials`, and works in every model and at every
    bin of a time-domain run.
Fixed
    :class:`~lyceanem.LayerStack` in a lossy background medium, with a
    half-space backing that is less lossy (for example looking up from wet
    ground into air): the wave in the backing was taken on the root that
    decays with depth, which below the critical angle is the wave travelling
    back towards the interface, so the reflection coefficient could exceed 1
    in magnitude (3.0 in place of 0.33 for a soil of relative permittivity
    4 - 0.2j at normal incidence). The root is now the one the decaying
    wave turns into as the background's loss is switched on [Chew ch. 2].
    Results in a lossless background are unchanged, bit for bit.

0.1.x
-----

See the release history on GitHub.
