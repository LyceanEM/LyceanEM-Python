Quick start
===========

This page builds a model in five steps: geometry, an antenna, an
excitation, a model and its result. Every step is one object, and every
object is immutable: methods that change something return a new object.

.. code-block:: python

   import numpy as np
   import lyceanem as lem

1. Geometry
-----------

A horn, 4 by 2 wavelengths at 10 GHz, from :mod:`lyceanem.mesh`. It returns
the body (a :class:`~lyceanem.TriangleMesh`) and the aperture (a
:class:`~lyceanem.PointSet` with normals and areas), centred on the origin
and facing +z.

.. code-block:: python

   frequency = 10e9
   wavelength = lem.C0 / frequency

   body, aperture = lem.mesh.horn(4 * wavelength, 2 * wavelength, 5 * wavelength,
                                  wall=0.5 * wavelength, flare_deg=10,
                                  spacing=wavelength / 4)
   print(aperture)        # PointSet(128 points, total area 0.00719 m^2)

Any mesh works the same way: :func:`lyceanem.mesh.read` reads files and
:func:`lyceanem.mesh.from_gmsh` converts a gmsh model.

2. An antenna
-------------

An :class:`~lyceanem.Antenna` joins the aperture and the structure it sits
on, and places them with a :class:`~lyceanem.Pose`. Here the horn is
tilted 30 degrees about y.

.. code-block:: python

   horn = lem.Antenna(aperture=aperture, structure=body).rotated(y_deg=30)

3. An excitation
----------------

An excitation is a recipe for the aperture field, resolved when the model
runs. :class:`~lyceanem.Uniform` gives every point the same field;
:class:`~lyceanem.Steered` adds phases that steer the beam;
:class:`~lyceanem.PerPoint` takes your own field at every point.

.. code-block:: python

   excitation = lem.Uniform(polarisation=(0, 1, 0), power=1.0)   # 1 W, along y

Polarisations are global (x, y, z) unless ``frame="local"`` is given, in
which case they are components along each point's (u, v, n) frame (see
:doc:`/user_guide/concepts`).

4. A model
----------

:func:`lyceanem.farfield` returns the far-field pattern on a
:class:`~lyceanem.SphericalGrid`.

.. code-block:: python

   grid = lem.SphericalGrid.regular(2.0)          # whole sphere, every 2 degrees
   pattern = lem.farfield(horn, excitation=excitation, grid=grid, frequency=frequency)

5. The result
-------------

Results carry their own analysis. Patterns are indexed [elevation, azimuth].

.. code-block:: python

   pattern.e_theta.shape                 # (91, 181)
   pattern.max_directivity()             # 20.3 dBi
   pattern.peak_direction_deg()          # (0.0, 60.0): tilted 30 deg from the zenith
   pattern.plot().show()                 # azimuth-elevation map in a PyVista window

.. lyceanem-figure:: quickstart_pattern_map
   :alt: Directivity of the tilted horn over azimuth and elevation

Plots are PyVista windows. Each plotting call returns the plotter, so
several views can share one window, and ``show(screenshot="pattern.png")``
saves an image. The horn and its beam in 3D:

.. code-block:: python

   pl = lem.plotting.plot_scene(horn)
   lem.plotting.plot_pattern_3d(pattern, dynamic_range_db=30, scale=0.3, plotter=pl)
   pl.show()

.. lyceanem-figure:: quickstart_horn_pattern
   :alt: The horn with its beam drawn as a 3D surface

In this documentation, 3D figures have an **Interactive Scene** tab: drag to
turn the view, scroll to zoom.

Fields at points
----------------

:func:`lyceanem.scattering` gives the complex E and H at any points: here a
line of observers 1 m away, with a metal plate in the way.

.. code-block:: python

   x = np.linspace(-1, 1, 201)
   line = lem.PointSet(np.column_stack([x, np.zeros_like(x), np.full_like(x, 1.0)]),
                       np.tile([0, 0, -1.0], (len(x), 1)))
   plate = lem.mesh.plate(0.2, 0.2, spacing=wavelength / 4).transformed(
       lem.Pose.from_translation((0.3, 0, 0.5)))
   fields = lem.scattering(horn, line, excitation=excitation, frequency=frequency,
                           environment=lem.Environment(blockers=[plate]))
   fields.e.shape                        # (201, 3)

   free = lem.scattering(horn, line, excitation=excitation, frequency=frequency)
   lem.plotting.line_chart(
       x, {"Free space": 20 * np.log10(np.linalg.norm(free.e, axis=1)),
           "Plate blocking": 20 * np.log10(np.linalg.norm(fields.e, axis=1) + 1e-12)},
       x_label="x (m) at z = 1 m", y_label="|E| (dBV/m)", y_range=(-10, 45)).show()

.. lyceanem-figure:: quickstart_fields_line
   :alt: Field strength along the line, in free space and with the plate in the way

Arrays and beams
----------------

:func:`lyceanem.element_farfields` models every aperture point as an
element in one run; any beam is then a weighted sum.

.. code-block:: python

   elements = lem.element_farfields(horn, excitation=excitation, grid=grid,
                                    frequency=frequency)
   weights = lem.beamforming.wavefront_weights(elements.positions, (0, 45),
                                               wavelength=wavelength)
   beam = elements.beamform(weights)
   beam.peak_direction_deg()             # (0.0, 46.0): the 2 deg grid point nearest 45

Next
----

* :doc:`/user_guide/index` explains every object and option.
* :doc:`/auto_examples/index` has complete scripts for each use case.
* :doc:`/theory/index` gives the physics, with references.
