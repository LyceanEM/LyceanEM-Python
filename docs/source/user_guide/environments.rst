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
   lem.Medium(relative_permittivity=80, conductivity=4.0)   # seawater

From frequency and the material follow the propagation constant
:math:`\gamma = \alpha + j\beta = j\omega\sqrt{\mu\varepsilon}` and the wave
impedance :math:`\eta = \sqrt{\mu/\varepsilon}` [AEE §4.3]. This replaces
the separate ``alpha`` and ``beta`` arguments of LyceanEM 0.1. Far fields
need a lossless medium; in a lossy one, evaluate fields at a distance
(a grid with a radius, or :func:`~lyceanem.scattering`).
