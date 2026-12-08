Visibility
==========

Physical optics puts currents only where a surface is lit, and an aperture
radiates only where nothing is in the way. LyceanEM decides both with two
tests for every (source, observer) pair.

Facing tests
------------

One-sided samples (apertures and scattering surfaces) radiate into, and are
lit from, the half space their normals face [AEE §7.11; Knott et al.]:

.. math::
   \hat{n}_s\cdot\hat{R} > 0 \quad\text{(source radiates towards the observer)},
   \qquad
   \hat{n}_o\cdot\hat{R} < 0 \quad\text{(observer lit from its front)}.

The tests also remove coincident and exactly grazing pairs. Sinks given to
:func:`~lyceanem.scattering` are two-sided: they receive from every
direction, and only the scene blocks.

Shadow rays
-----------

A pair that passes the facing tests is visible if the straight segment
between the points crosses no triangle of the scene. The ray starts a
tenth of a millimetre off a one-sided source along its normal and stops just
short of the observer, so neither point's own triangle blocks it: the usual
guard against rounding-induced self-intersection [PBRT ch. 6]. Every
triangle blocks from both sides.

Far-field directions use the same test with an infinite segment along the
direction.

Acceleration structures
-----------------------

The Dr.Jit engine traces rays with the backend's own bounding-volume
hierarchy: OptiX on NVIDIA GPUs, Embree on CPUs, Metal ray tracing on Apple
Silicon [Parker et al. 2010; Wald et al. 2014]. The NumPy engine sorts
triangles along a Morton curve and builds a fixed-branching hierarchy of
boxes over them [Karras 2012], traverses it level by level with slab tests
[Kay & Kajiya 1986], and tests the triangles of crossed leaves exactly
[Moller & Trumbore 1997]. Both give the same answer as testing every
triangle.

The visibility cache
--------------------

For hops whose geometry is the same for every batch (surface to surface in
a multi-bounce model, or every frequency of a time-domain model),
visibility is traced once into a bitmask, one bit per pair, and every later
hop reads bits instead of tracing rays. Results are identical either way.

What this is not
----------------

Visibility is binary: a ray is blocked or it is not. There is no
diffraction around edges of blockers, no transmission through them, and no
partial shadowing within a sample. Fields in deep shadow come only from the
scattering orders included.
