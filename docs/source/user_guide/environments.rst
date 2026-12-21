Environments and materials
==========================

Environments
------------

An :class:`~lyceanem.Environment` holds everything around the antennas:

.. code-block:: python

   env = lem.Environment(
       blockers=[building, mast],                    # block rays only
       scatterers=[plate, lem.Surface(ground, lem.Impedance(50 + 10j))],
   )

``blockers``
    Meshes that stop rays and do nothing else.
``scatterers``
    Meshes (PEC) or :class:`~lyceanem.Surface` objects. They stop rays
    and, when a model runs with ``scattering >= 1``, every triangle carries
    physical-optics currents that re-radiate.

An antenna's own structure belongs on the antenna
(``Antenna(structure=...)``); it blocks, and scatters when
``scattering >= 1``. To make a structure block without scattering, leave it
off the antenna and add it to ``blockers``, which is also cheaper.

Materials
---------

:class:`~lyceanem.PEC`
    Perfect electric conductor: :math:`\mathbf{J} = 2\hat{n}\times
    \mathbf{H}_{inc}` on the lit side, :math:`\mathbf{M} = 0`
    [AEE §7.10-7.11; Knott et al.].
:class:`~lyceanem.Impedance`
    A Leontovich surface :math:`\mathbf{E}_t = Z_s\,\mathbf{H}_t\times
    \hat{n}` with passive :math:`\mathrm{Re}(Z_s) \ge 0`, for lossy
    conductors, absorbers and thin coatings. The reflection follows the
    local TE/TM transmission-line model at the angle of incidence
    [Senior & Volakis 1995; AEE §5.3-5.4].
:class:`~lyceanem.CellImpedance`
    One impedance per triangle of the mesh, 0 for a perfectly conducting
    triangle. Use it when the material changes over a surface: absorber
    patches, a radome panel in a metal skin, a part exported with material
    tags.

:class:`~lyceanem.TensorImpedance`
    An anisotropic impedance :math:`\mathbf{E}_t = \mathbf{Z}\,\mathbf{J}`
    with a 2 x 2 matrix and an axis on the surface: corrugations, strip
    and wire grids, unidirectional composites. The off-diagonal terms
    couple the two polarisations [Senior & Volakis 1995; Hoppe &
    Rahmat-Samii 1995]. :class:`~lyceanem.CellTensorImpedance` holds one
    matrix per triangle.
:class:`~lyceanem.LayerStack`
    Layers (:class:`~lyceanem.Layer`: thickness, permittivity,
    permeability, conductivity, optional resistive sheet) on a metal,
    free-space or dielectric backing: coatings, Salisbury and Jaumann
    absorbers, magnetic absorbers, radome walls seen from outside. The
    reflection at every angle and frequency contains all internal
    reflections [Chew ch. 2; Orfanidis ch. 6-7], which one impedance cannot
    give for low-index layers.
:class:`~lyceanem.TabulatedStack`
    A surface known by its complex reflection coefficient against
    frequency, in place of a layer stack: measured at normal incidence, or
    simulated per angle and polarisation for a metamaterial cell. Between
    the data it interpolates; beyond them (other angles for
    normal-incidence data, towards grazing) it keeps the equivalent
    impedance of the nearest data. Optional transmission coefficients
    describe a sheet.
:class:`~lyceanem.CellMaterials`
    Any of the above per triangle, from an id per triangle and a table.

A mesh with no material is a perfect conductor. That is the fastest path
(electric currents only) and the default everywhere. Tensor impedances and
layer stacks work in every model with scattering (near field, far field,
coupling, RCS, time domain, several bounces). Edge currents and creeping
waves are computed for the perfectly conducting triangles only; with
``Physics(edges=True)`` a :class:`~lyceanem.errors.PhysicsWarning` counts
the coated edges that were left as physical optics. ::

    skin = lem.mesh.read("fuselage.stl")
    z = np.zeros(len(skin), complex)                 # PEC everywhere ...
    z[skin.centroids[:, 0] > 2.0] = 150 - 40j        # ... except aft of x = 2 m
    target = lem.Surface(skin, lem.CellImpedance(z))

    # or from the cell data of a mesh file (gmsh physical groups here)
    import meshio
    target = lem.Surface.from_meshio(meshio.read("fuselage.msh"), material_key="gmsh:physical",
                                     materials={1: lem.PEC(), 2: lem.Impedance(150 - 40j)})

    # a magnetic absorber on some panels and a strip-loaded panel; part_ids holds one tag per triangle
    ram = lem.LayerStack([lem.Layer(2e-3, relative_permittivity=7 - 0.6j, relative_permeability=1.6 - 1.4j)])
    grid = lem.TensorImpedance([[5.0, 0.0], [0.0, 900.0]], axis=(1, 0, 0))   # conducts along x
    target = lem.Surface(skin, lem.CellMaterials(part_ids, {1: lem.PEC(), 2: ram, 3: grid}))

    # a metamaterial known by its reflection coefficient: measured at normal incidence over a band,
    # or simulated per angle and polarisation (unit-cell S11 for TE and TM)
    absorber = lem.TabulatedStack(frequencies, measured_gamma)
    cell = lem.TabulatedStack(frequencies, s11_te, s11_tm, angles_deg=[0, 15, 30, 45, 60])
    target = lem.Surface(skin, lem.CellMaterials(part_ids, {1: lem.PEC(), 2: absorber}))

Scattering mechanisms
---------------------

:class:`~lyceanem.Physics` selects what a model adds to physical optics.
Pass it to any model (``physics=``) or to a :class:`~lyceanem.Solver`.

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Option
     - Effect
   * - ``Physics()`` (default)
     - Physical optics on the assigned materials; PEC where none is
       assigned. Nothing else: the fastest path.
   * - ``materials="pec"``
     - Treat every surface as a perfect conductor whatever material it was
       given: a quick first answer from a multi-material model.
   * - ``edges=True``
     - Add the fringe field of sharp convex edges and open boundaries of
       PEC surfaces (:doc:`/theory/edges`). Any model with scattering.
   * - ``creeping=True``
     - Fock transition and creeping-wave currents on smooth convex PEC
       parts (:doc:`/theory/creeping`). Any model with scattering; those
       parts then shadow by radiating, not by blocking rays.

::

    fast = lem.monostatic_rcs(target, az_deg=az, el_deg=0.0, frequency=10e9)
    full = lem.monostatic_rcs(target, az_deg=az, el_deg=0.0, frequency=10e9,
                              physics=lem.Physics(edges=True, creeping=True))

Scattering orders
-----------------

``scattering=n`` adds n orders of physical optics:

1. The sources illuminate every scattering sample (with shadowing): first
   order currents.
2. Order k radiates onto every sample to give order k + 1 (iterative
   physical optics [Obelleiro et al. 1995]).
3. The sum of all orders radiates to the observers.

Order 1 is enough for single reflections (ground bounce, a plate, a mast).
Order 2 captures dihedral and corner effects; order 3 cavities and
trihedrals. Each order after the first costs one sample-to-sample pass, and
the visibility between samples is traced once and reused.

Background medium
-----------------

:class:`~lyceanem.Medium` sets the material the waves travel through:

.. code-block:: python

   lem.FREE_SPACE                                   # default
   lem.Medium(relative_permittivity=2.1)            # PTFE-filled
   lem.Medium(relative_permittivity=80, conductivity=4.0)   # seawater, roughly

Media whose permittivity depends on frequency, defined from ITU-R
Recommendations (the atmosphere, fog, rain, fresh and sea water, ice,
building materials), are in :mod:`lyceanem.media` and work in every model
too: see :doc:`media`.

.. code-block:: python

   lem.media.Atmosphere()                           # clear air, ITU-R P.676 and P.453
   lem.media.SeaWater(temperature=288.15)           # ITU-R P.527

From frequency and the material follow the propagation constant
:math:`\gamma = \alpha + j\beta = j\omega\sqrt{\mu\varepsilon}` and the wave
impedance :math:`\eta = \sqrt{\mu/\varepsilon}` [AEE §4.3]. This replaces
the separate ``alpha`` and ``beta`` arguments of LyceanEM 0.1. Far fields
need a lossless medium; in a lossy one, evaluate fields at a distance
(a grid with a radius, or :func:`~lyceanem.scattering`).
