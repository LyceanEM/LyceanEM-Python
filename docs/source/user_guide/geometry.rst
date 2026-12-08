Geometry
========

Two geometry types carry everything a model needs, and a third places them.

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Type
     - Holds
   * - :class:`~lyceanem.PointSet`
     - Positions (N, 3), unit normals (N, 3), optional areas (N,), and a
       frame origin. Apertures, observers and scatter samples.
   * - :class:`~lyceanem.TriangleMesh`
     - Vertices (V, 3) and triangles (T, 3), and a frame origin. Structures,
       blockers and scattering surfaces.
   * - :class:`~lyceanem.Pose`
     - A rigid transform; see :doc:`concepts`.

Point sets
----------

.. code-block:: python

   pts = lem.PointSet(positions, normals, areas=areas)
   pts.world_positions            # positions plus the frame origin, float64
   pts.local_frames()             # (u, v, n), each (N, 3)
   pts.transformed(pose)          # a new set
   pts.coarsened(spacing)         # merge into cells of edge `spacing`, area preserved
   lem.PointSet.merge([a, b])

Normals are normalised on construction. Areas are required for sources:
each aperture point is a quadrature node of the radiation integral with
weight equal to its area [Dunavant 1985]. Observers do not need areas, but
results that integrate over them do (``FieldAtPoints.total_power``).

Triangle meshes
---------------

.. code-block:: python

   mesh = lem.TriangleMesh(vertices, triangles)
   mesh.areas, mesh.normals, mesh.centroids   # per triangle
   mesh.samples()                             # one PointSet sample per triangle
   mesh.transformed(pose)
   mesh.flipped()                             # reverse every normal
   lem.TriangleMesh.merge([a, b])

Triangle normals follow the right-hand rule on the vertex order. Zero-area
triangles are dropped with a :class:`~lyceanem.errors.GeometryWarning`.

Normals matter in two places. A scattering surface carries currents only on
the side its normals face, and an aperture radiates only into the half
space its normals face. Rays are blocked by triangles from either side.

Making meshes
-------------

:mod:`lyceanem.mesh` makes simple shapes without gmsh:

.. code-block:: python

   lem.mesh.plate(0.3, 0.3, spacing=0.005)               # front face at z = 0, facing +z
   lem.mesh.plate(0.3, 0.3, spacing=0.005, thickness=6e-3)   # closed box
   lem.mesh.box(1.0, 0.5, 0.2, spacing=0.02, center=(0, 0, 0.1))
   body, aperture = lem.mesh.horn(58e-3, 58e-3, 128e-3, wall=2e-3, flare_deg=12,
                                  spacing=6e-3)
   aperture = lem.mesh.aperture_grid(0.1, 0.05, spacing=0.0125)

Files and CAD
-------------

.. code-block:: python

   mesh = lem.mesh.read("platform.stl")              # metres
   mesh = lem.mesh.read("platform.obj", scale=1e-3)  # millimetres to metres
   lem.mesh.check(mesh, wavelength=0.03)             # sizes, open edges, sampling

:func:`~lyceanem.mesh.read` uses meshio when installed and reads binary or
ASCII STL natively otherwise. For CAD, mesh with gmsh and convert:

.. code-block:: python

   import gmsh
   gmsh.initialize()
   gmsh.model.occ.importShapes("platform.step")
   gmsh.model.occ.synchronize()
   gmsh.option.setNumber("Mesh.MeshSizeMax", wavelength / 4)
   gmsh.model.mesh.generate(2)
   mesh = lem.mesh.from_gmsh()
   gmsh.finalize()

Meshio objects convert both ways with ``from_meshio`` and ``to_meshio``;
point sets read and write the ``Normals`` and ``Area`` point data that
LyceanEM 0.1 used.

How refine to mesh
----------------

.. list-table::
   :header-rows: 1
   :widths: 30 25 45

   * - Use
     - Spacing
     - Why
   * - Scattering surfaces
     - lambda/10 (lambda/2 at most)
     - Each triangle is one physical-optics sample. The centroid rule's
       error falls as the square of the spacing [Dunavant 1985]: on the
       plate test, 0.25 dB at lambda/10 and 0.06 dB at lambda/20.
   * - Apertures
     - lambda/4 to lambda/2
     - Points closer than lambda/2 give the right pattern everywhere;
       lambda/2 keeps grating lobes out of real space for any steering.
   * - Array elements
     - one point per element
     - :func:`~lyceanem.element_farfields` treats each aperture point as an
       element; coarsen a fine aperture with :meth:`~lyceanem.PointSet.coarsened`.
   * - Blockers only
     - whatever resolves the shape
     - Rays need the outline, not the wavelength.

Bundled data
------------

:func:`lyceanem.data.uav_demo` returns the UAV body and its conformal
aperture used throughout the examples.
