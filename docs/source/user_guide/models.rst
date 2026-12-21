Models
======

Every model is a function that takes typed inputs and returns one result
type. The same keywords appear everywhere:

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Keyword
     - Meaning
   * - ``frequency`` or ``wavelength``
     - Exactly one; Hz or m, in the background medium.
   * - ``excitation``
     - :class:`~lyceanem.Uniform`, :class:`~lyceanem.Steered`,
       :class:`~lyceanem.PerPoint`.
   * - ``environment``
     - :class:`~lyceanem.Environment`, optional.
   * - ``scattering``
     - Orders of physical optics, 0 (default) to 3.
   * - ``line_of_sight``
     - Include the direct path (default True). False isolates the
       scattered field.
   * - ``medium``
     - :class:`~lyceanem.Medium` or a medium of :mod:`lyceanem.media`,
       default free space.
   * - ``physics``
     - :class:`~lyceanem.Physics`: edge currents, creeping waves and
       forced-PEC mode. Default: physical optics only, PEC where no
       material is assigned (see :doc:`environments`).
   * - ``engine``, ``precision``
     - See :doc:`engines`.
   * - ``memory_limit``
     - Working-memory budget, e.g. ``"8GB"``; the model is chunked to fit
       (see :doc:`engines`).

.. list-table::
   :header-rows: 1
   :widths: 30 30 40

   * - Function
     - Returns
     - For
   * - :func:`~lyceanem.farfield`
     - :class:`~lyceanem.FarfieldPattern`
     - The pattern of an excited antenna.
   * - :func:`~lyceanem.element_farfields`
     - :class:`~lyceanem.ElementPatterns`
     - The pattern of every element; beams by weighting.
   * - :func:`~lyceanem.scattering`
     - :class:`~lyceanem.FieldAtPoints`
     - E and H at observers, near or far.
   * - :func:`~lyceanem.coupling`
     - :class:`~lyceanem.CouplingMatrix`
     - Fields at every observer from every source point.
   * - :func:`lyceanem.time_domain.scattering`
     - :class:`~lyceanem.TimeSeries`
     - Waveforms at observers for a driving signal.
   * - :func:`~lyceanem.aperture_projection`
     - :class:`~lyceanem.ApertureProjection`
     - The directivity envelope of an aperture on a platform.
   * - :func:`~lyceanem.monostatic_rcs`
     - :class:`~lyceanem.ScatteringMatrix`
     - Radar cross section under plane-wave illumination.
   * - :func:`~lyceanem.multistatic_rcs`
     - :class:`~lyceanem.MultistaticScatteringMatrix`
     - Bistatic cross sections for every transmit and receive direction.

Far fields
----------

.. code-block:: python

   pattern = lem.farfield(antenna, excitation=exc, grid=lem.SphericalGrid.regular(1.0),
                          frequency=f)

With ``grid.radius=None`` (the default) the pattern is the true far field,
the limit :math:`r\to\infty` of :math:`r e^{jkr}\mathbf{E}`, evaluated with
the radiation integral and a shadow ray from every source along every
direction [AEE §6.7]. With a radius, the exact fields are evaluated on that
sphere and reported as :math:`r e^{jkr}\mathbf{E}`, so the two compare
directly; a :class:`~lyceanem.errors.NearFieldWarning` says when the radius
is inside :math:`2D^2/\lambda` of the aperture.

Grids
-----

.. code-block:: python

   lem.SphericalGrid.regular(2.0)                           # whole sphere, 2 deg
   lem.SphericalGrid.regular(az_step_deg=1, el_step_deg=5)
   lem.SphericalGrid(np.linspace(-60, 60, 121), np.array([0.0]))   # one cut
   grid.points(radius=3.0)                                  # the grid as observers

Directivity integrates the pattern over the grid with solid-angle weights
(trapezoid rule in :math:`\cos(\mathrm{el})\,d\mathrm{el}\,d\mathrm{az}`),
so it needs a full-sphere grid fine enough to resolve the beam.

Fields at points
----------------

.. code-block:: python

   fields = lem.scattering(antenna, sinks, excitation=exc, frequency=f,
                           environment=env, scattering=1)

Sources are an :class:`~lyceanem.Antenna`, or a bare
:class:`~lyceanem.PointSet` with areas (a Huygens aperture). The fields are
the exact fields of the equivalent currents, near-field terms included, at
any distance [AEE §6.2-6.6]. Sinks receive from every direction: only the
scene blocks.

Coupling
--------

:func:`~lyceanem.coupling` keeps every source point separate, with shape
(n_src, n_sink, 3). ``combine(weights)`` gives the fields for any weights,
so one run serves a whole beam sweep at the observers.

Time domain
-----------

.. code-block:: python

   series = lem.time_domain.scattering(antenna, sinks, excitation=exc,
                                       signal=waveform, sample_rate=23e9,
                                       environment=env, scattering=1)
   series.e.shape              # (n_sink, n_samples, 3)

The model runs at every FFT frequency in the waveform's band (or ``band=``)
in one sweep: rays are traced once and shared by every frequency, and only
the propagation constants change. The waveform multiplies the excitation's
aperture field, and the result is the inverse FFT of transfer function times
spectrum. The record is periodic: make it longer than the longest path delay
plus the waveform.

Aperture projection
-------------------

.. code-block:: python

   envelope = lem.aperture_projection(antenna, grid=grid, frequency=f)

The visible projected area of the aperture towards every direction, with
the structure's shadow removed, and the directivity it allows,
:math:`D_{max} = 4\pi A_{proj}/\lambda^2` [Hannan 1964; AT ch. 12]. No
fields are computed.

Radar cross section
-------------------

.. code-block:: python

   S = lem.monostatic_rcs(target, az_deg=0, el_deg=np.linspace(0, 90, 91),
                          frequency=10e9, scattering=2)
   S.rcs("VV")                  # dBsm

A plane wave from each look direction induces physical-optics currents on
the lit, unshadowed samples, further orders bounce them, and the far field
back along the look direction gives the scattering matrix in the
(H, V) = (:math:`\hat\phi, \hat\theta`) basis [Knott et al.; Lee & Pottier
2009]. Targets may mix materials, per surface or per triangle.

.. code-block:: python

   B = lem.multistatic_rcs(target, incident_az_deg=0, incident_el_deg=0,
                           az_deg=np.linspace(0, 180, 181), el_deg=0, frequency=10e9,
                           physics=lem.Physics(creeping=True))
   B.rcs("VV")                  # dBsm, (n_tx, n_rx)
   B.bistatic_angle_deg()       # 0 = backscatter, 180 = forward scatter

:func:`~lyceanem.multistatic_rcs` pairs every transmit direction with every
receive direction. The illumination is computed once per transmit direction.
By default a sample radiates only towards receivers it faces and sees
(``receive_shadowing=True``), the usual rule for complex targets; it has no
forward-scatter lobe. ``receive_shadowing=False`` lets the induced currents
radiate in free space, which keeps that lobe (:math:`4\pi A^2/\lambda^2` for
a plate). Rounded bodies need more than physical optics at bistatic angles:
with ``Physics(creeping=True)`` a sphere stays within 0.6 dB of the Mie
series out to 120 degrees and within 0.2 dB in forward scatter, where
physical optics is 5 dB off (:doc:`/theory/creeping`).

Reusing work
------------

A :class:`~lyceanem.Solver` holds an engine, a memory budget and a cache
of ray-tracing structures, keyed by the meshes and their poses. Use one
for sweeps, as a context manager so everything is released at the end:

.. code-block:: python

   with lem.Solver(engine="auto", memory_limit="8GB") as solver:
       for steer in directions:
           fields = solver.scattering(antenna, sinks,
                                      excitation=lem.Steered((0, 1, 0), steer),
                                      frequency=f, environment=env)

Each module-level function is a one-off Solver, released when it returns.
