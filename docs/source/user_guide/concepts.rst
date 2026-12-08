Concepts and conventions
========================

The model in one paragraph
--------------------------

An :class:`~lyceanem.Antenna` is a set of aperture points, each with a
normal and an area, on a structure that blocks and scatters. An
:class:`~lyceanem.excitation.Excitation` gives the aperture field at each
point; the antenna's *radiator* turns it into equivalent electric and
magnetic currents. A model function propagates those currents to observers
or far-field directions, with shadowing by every mesh in the scene, and,
for ``scattering >= 1``, through physical-optics currents induced on the
scattering surfaces. The result is a typed object with the fields and
methods to analyse them.

Units
-----

SI throughout: metres, hertz, watts, volts per metre, ohms. Angles are in
degrees, and every argument that takes degrees says so in its name
(``az_deg``, ``direction_deg``, ``flare_deg``). Give a model either
``frequency`` or ``wavelength``, never both; the wavelength is the one in
the background medium.

Time convention
---------------

Fields are phasors under :math:`e^{+j\omega t}`, as in Balanis [AEE]. A
wave travelling along :math:`\hat{k}` varies as
:math:`e^{-j k \hat{k}\cdot\mathbf{r}}`, and a lossy medium has
:math:`\mathrm{Im}(\varepsilon_r) \le 0`.

Coordinates and directions
--------------------------

Directions are given by azimuth and elevation:

.. math::
   \hat{r}(\mathrm{az}, \mathrm{el}) = (\cos\mathrm{el}\cos\mathrm{az},\;
   \cos\mathrm{el}\sin\mathrm{az},\; \sin\mathrm{el}),

with azimuth from -180 to 180 degrees (from +x towards +y) and elevation
from -90 to 90 degrees (from the x-y plane towards +z). Far-field components
use the usual spherical angles :math:`\theta = 90^\circ - \mathrm{el}` and
:math:`\phi = \mathrm{az}`, so

.. math::
   \hat\theta = (\cos\theta\cos\phi,\; \cos\theta\sin\phi,\; -\sin\theta), \qquad
   \hat\phi = (-\sin\phi,\; \cos\phi,\; 0).

Patterns are arrays indexed **[elevation, azimuth]**, matching
``SphericalGrid.shape == (n_el, n_az)``. These are the conventions of
LyceanEM 0.1, unchanged.

Local frames
------------

Every point of a :class:`~lyceanem.PointSet` has a local frame
:math:`(\hat{u}, \hat{v}, \hat{n})`: :math:`\hat{n}` is its normal,

.. math::
   \hat{u} = \frac{\hat{z}\times\hat{n}}{|\hat{z}\times\hat{n}|}
   \quad(\text{or } \hat{x}\times\hat{n} \text{ when } \hat{n}\parallel\hat{z}),
   \qquad \hat{v} = \hat{n}\times\hat{u}.

An excitation with ``frame="local"`` gives its polarisation as
:math:`(u, v, n)` components, so a conformal array keeps its polarisation
tied to the surface, and the polarisation turns when the antenna turns.
:meth:`~lyceanem.PointSet.local_frames` returns the three vectors.

Poses
-----

A :class:`~lyceanem.Pose` is a rigid transform (rotation and translation)
held as a 4 by 4 matrix. Rotations are about the fixed global axes, applied
x, then y, then z:

.. code-block:: python

   lem.Pose.from_euler(x_deg=90)                    # rotate about x
   lem.Pose.from_euler(x_deg=90).rotated(z_deg=-90) # then about z
   pose.translated((2.5, 0, 0))                     # then move

``from_euler(x, y, z)`` equals SciPy's
``Rotation.from_euler("xyz", [x, y, z], degrees=True)``. Antennas, meshes,
point sets and environments all have ``transformed(pose)`` (antennas also
``rotated``, ``translated`` and ``moved``); each returns a new object.

Frames for long paths
---------------------

A point set or mesh also carries an ``origin``: the global float64 position
of its own frame. Leave it at zero for scenes a few kilometres across. For
space-to-ground links give each side its own origin, so only small offsets
reach single precision; see :doc:`long_paths`.

Immutability
------------

Geometry, antennas, environments, excitations, grids and results are frozen
dataclasses with read-only arrays. Nothing is modified in place, which is
what makes caching safe: a :class:`~lyceanem.Solver` reuses the ray-tracing
structure for meshes it has seen.

Errors and warnings
-------------------

Invalid input raises :class:`~lyceanem.errors.InputError` (a
``ValueError``) with a message naming the argument. Physics limits raise
:class:`~lyceanem.errors.NotSupportedError`, for example a far field in a
lossy medium. Warnings are subclasses of
:class:`~lyceanem.errors.LyceanEMWarning`:
:class:`~lyceanem.errors.NearFieldWarning` when a grid radius is inside
:math:`2D^2/\lambda`, :class:`~lyceanem.errors.PrecisionWarning` and
:class:`~lyceanem.errors.GeometryWarning`.
