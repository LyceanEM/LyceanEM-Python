Results
=======

Every model returns one result type with labelled shapes. Fields stay
complex; analysis is a method of the result.

.. list-table::
   :header-rows: 1
   :widths: 26 34 40

   * - Result
     - Data
     - Methods
   * - :class:`~lyceanem.FarfieldPattern`
     - ``e_theta``, ``e_phi`` (n_el, n_az)
     - ``directivity``, ``intensity``, ``radiated_power``,
       ``max_directivity``, ``peak_direction_deg``, ``plot``,
       ``to_pyvista``, ``to_meshio``
   * - :class:`~lyceanem.ElementPatterns`
     - ``e_theta``, ``e_phi`` (n_elements, n_el, n_az), ``positions``
     - ``beamform``, ``gram``
   * - :class:`~lyceanem.FieldAtPoints`
     - ``e``, ``h`` (n_sink, 3)
     - ``poynting``, ``power_density``, ``total_power``, ``directivity``,
       ``integrated``, ``plot``, ``to_pyvista``, ``to_meshio``
   * - :class:`~lyceanem.CouplingMatrix`
     - ``e``, ``h`` (n_src, n_sink, 3)
     - ``combine``
   * - :class:`~lyceanem.TimeSeries`
     - ``e`` (n_sink, n_samples, 3), ``sample_rate``
     - ``times``, ``integrated``
   * - :class:`~lyceanem.ApertureProjection`
     - ``projected_area`` (n_el, n_az)
     - ``directivity``, ``max_directivity``, ``plot``
   * - :class:`~lyceanem.ScatteringMatrix`
     - ``s`` (n_look, 2, 2), ``az_deg``, ``el_deg``
     - ``rcs``
   * - :class:`~lyceanem.MultistaticScatteringMatrix`
     - ``s`` (n_tx, n_rx, 2, 2), ``incident_az_deg``, ``incident_el_deg``, ``az_deg``, ``el_deg``
     - ``rcs``, ``bistatic_angle_deg``, ``monostatic``
   * - :class:`~lyceanem.DirectivityMap`
     - ``d_theta``, ``d_phi``, ``d_total`` (n_el, n_az)
     - ``directivity``, ``steering_efficiency``, ``plot``

Far-field quantities
--------------------

The far-field vector :math:`\mathbf{F}` is defined by
:math:`\mathbf{E} = \mathbf{F}e^{-jkr}/r`. Radiation intensity and
directivity follow [AT ch. 2]:

.. math::
   U = \frac{|F_\theta|^2 + |F_\phi|^2}{2\,\mathrm{Re}(\eta)}, \qquad
   P_{rad} = \oint U\, d\Omega, \qquad D = \frac{4\pi U}{P_{rad}}.

``directivity(component)`` takes ``"total"``, ``"theta"`` or ``"phi"``, and
``db=True`` returns dBi. The integral uses the grid's solid-angle weights;
on a partial grid directivity is relative to the power through it, and a
warning says so.

Fields at points
----------------

``poynting()`` is :math:`\frac{1}{2}\mathrm{Re}(\mathbf{E}\times
\mathbf{H}^*)`; ``power_density()`` its component along each sink's normal.
With sink areas, ``total_power()`` sums the flux, and ``directivity(center)``
gives :math:`4\pi R_i^2 (S\cdot n)_i/P` for sinks on a closed surface:
the measured-style directivity used to compare with chamber data.
``integrated()`` is :math:`\sum_i \mathbf{E}_i A_i`, the area-weighted
response LyceanEM 0.1 used for receiving apertures.

Superposition
-------------

Models are linear in the excitation, so element and coupling results
combine with weights instead of re-running:

.. code-block:: python

   elements.beamform(weights)          # == farfield(...) with those weights
   coupling.combine(weights)           # == scattering(...) with those weights

``ElementPatterns.gram()`` returns :math:`C` with
:math:`P_{rad}(\mathbf{w}) = \mathbf{w}^H C\,\mathbf{w}`, so the directivity
of any beam in any direction needs no pattern at all
(:func:`~lyceanem.beamforming.maximum_directivity_map`).

Export
------

``to_meshio()`` on patterns, fields and geometry writes meshio objects with
the keys LyceanEM 0.1 used (``Normals``, ``Area``, ``E(theta)-Real``,
``Ex-Real`` and so on), so ParaView and PyVista workflows carry over.
