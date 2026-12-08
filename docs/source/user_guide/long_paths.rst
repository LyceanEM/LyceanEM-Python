Long paths
==========

Space-to-ground links put a transmitter thousands of kilometres from its
receivers. A float32 coordinate 3,600 km from the origin is uncertain by
about 0.25 m, five wavelengths at 5.8 GHz, so positions cannot simply be
written in one global frame. LyceanEM gives each point set and mesh a frame
of its own.

Frames
------

``PointSet.origin`` and ``TriangleMesh.origin`` hold the global position of
the object's frame in float64; its positions are offsets from it.

.. code-block:: python

   satellite = lem.PointSet(local_positions, normals, areas, origin=(0, 0, 3_600e3))
   ground = lem.PointSet(ground_positions, ground_normals, origin=(0, 0, 0))
   fields = lem.scattering(satellite, ground, excitation=exc, frequency=5.8e9)

Between two frames the propagator uses a float64 path between block origins
and float32 offsets, with the path difference

.. math::
   R - R_0 = \frac{2R_0\,\hat{u}\cdot\mathbf{d} + |\mathbf{d}|^2}{R + R_0}

evaluated without subtractive cancellation, and :math:`\gamma R_0` reduced
modulo :math:`2\pi` in float64 [Higham ch. 1; Goldberg 1991].

Sub-blocks
----------

A large set is split into sub-blocks whose float64 origins sit at their
sample centroids. The block size keeps the float32 phase error below about
a degree:

.. math::
   L_{block} \approx 1024\,\mathrm{m} \times \frac{5.8\,\mathrm{GHz}}{f},

about 1 km at 5.8 GHz. Model functions choose it automatically.

Rules
-----

* Geometry in different frames can only be joined by free space: a model
  whose sources and sinks have different origins takes no environment.
  Put each scene (the ground station and its surroundings, the spacecraft
  and its structure) in its own frame.
* Keep each frame under about 15 km across; sub-blocks handle the rest.
* Steering phases use each point's offset in its own frame, so
  :class:`~lyceanem.Steered` stays accurate however far away the frame is.

Accuracy
--------

Against a direct float64 sum, frames agree to :math:`5\times10^{-8}` at
3,600 km, the float64 limit. In float32 on the GPU, a 3,600 km link at
5.8 GHz and 35 GHz stays within 0.33 degrees of phase in the main lobe.
Example 10 checks the power density at nadir against the link budget
:math:`S = PG/(4\pi R^2)` to five digits.

:ref:`sphx_glr_auto_examples_10_space_to_ground_link.py` plots the
footprint against the predicted first nulls.
