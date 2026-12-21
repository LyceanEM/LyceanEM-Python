Legacy API (LyceanEM 0.1)
=========================

Scripts written for LyceanEM 0.1 run on 0.2 without changes. The 0.1 import
paths are still there as wrappers: each converts its meshio arguments to the
0.2 types, calls the 0.2 model, and returns arrays and meshio meshes in the
shapes 0.1 used. Every call emits a
:class:`~lyceanem.errors.LyceanEMDeprecationWarning` that names the 0.2
replacement, once per line of your script.

The wrappers are temporary. They are removed in LyceanEM 0.3; move scripts
to the new API with :doc:`migration` before then.

.. code-block:: python

   # a 0.1 script, unchanged
   import numpy as np
   import lyceanem.tests.reflectordata as data
   from lyceanem.base_classes import structures, points, antenna_structures
   from lyceanem.models.frequency_domain import calculate_farfield

   wavelength = 3e8 / 10e9
   body = data.UAV_Demo(wavelength * 0.5)
   array = data.UAV_Demo_Aperture(wavelength * 0.5)
   antenna = antenna_structures(structures([body]), points([array]))
   Etheta, Ephi = calculate_farfield(
       antenna.export_all_points(), antenna.export_all_structures(),
       antenna.excitation_function(desired_e_vector=np.array([[0, 1.0, 0]])),
       az_range=np.linspace(-180, 180, 181), el_range=np.linspace(-90, 90, 91),
       wavelength=wavelength)

Installation
------------

The 0.1 API passes meshio meshes everywhere, and a few of its functions
return or draw PyVista objects::

   pip install "lyceanem[legacy]"

adds both. The conda package already depends on them.

Settings
--------

0.1 chose its engine with ``cuda=`` and its memory use with ``chunks=``. The
wrappers accept both and ignore them. What they run on is set once, in
:data:`lyceanem.legacy.settings`:

.. code-block:: python

   import lyceanem as lem

   lem.legacy.settings.engine = "numpy"         # "auto" (default), "drjit" or "numpy"
   lem.legacy.settings.memory_limit = "8GB"     # default: half the memory available
   lem.legacy.settings.radiator = "huygens"     # default "electric", see below

The wrappers share one :class:`~lyceanem.Solver`, so consecutive calls on
the same geometry reuse its ray-tracing structures.
:func:`lyceanem.legacy.release` frees them.

To silence the deprecation warnings while a script is being moved:

.. code-block:: python

   import warnings
   warnings.filterwarnings("ignore", category=lem.errors.LyceanEMDeprecationWarning)

What the wrappers keep, and what they change
--------------------------------------------

Names, argument order, array shapes and point-data keys are 0.1's. The
physics is 0.2's, so numbers differ from 0.1 wherever 0.2 corrected it
(:ref:`results-that-change`). The conventions below decide how a 0.1 call
maps onto a 0.2 model.

Amplitudes are RMS
    0.1 worked in RMS field amplitudes, with power density
    :math:`|E|^2/\eta`. 0.2 works in peak amplitudes,
    :math:`|E|^2/(2\eta)`. The models are linear, so the wrappers pass
    0.1's amplitudes straight through: ``excitation_function`` returns the
    values 0.1 returned (0.2's :class:`~lyceanem.Uniform` field divided by
    :math:`\sqrt{2}`), the fields that come back are RMS, and
    ``PoyntingVector`` uses :math:`|E|^2/\eta`. The power through a sphere
    around a source then equals the ``transmit_power`` asked for.

Sources are electric current elements
    A 0.1 source radiated the vector it was given with the component along
    each ray removed, whatever the surface normal. That is 0.2's
    ``"electric"`` radiator (:class:`~lyceanem.Antenna`), so the wrappers
    use it, and an excitation along the surface normal radiates as it did
    in 0.1. The rewritten examples use 0.2's default ``"huygens"`` radiator
    for tangential fields; the two agree at broadside and differ away from
    it (0.5 dB in the peak of the beam map of example 5). Set
    ``lem.legacy.settings.radiator`` to choose.

Scattering needs a surface
    0.1 scattered from a cloud of points. 0.2 induces physical-optics
    currents on triangles. ``scatter_points`` given as a triangle mesh,
    which is what ``meshedReflector`` returns, becomes the scattering
    surface and the solids in ``antenna_solid`` only block, as in 0.1. For a
    bare point cloud, or no ``scatter_points``, every solid scatters and a
    :class:`~lyceanem.errors.LyceanEMWarning` says so.

Patterns are true far fields
    ``calculate_farfield`` returns far-field vector components in volts
    (:math:`\mathbf{E} = \mathbf{F} e^{-jkr}/r`) and ignores
    ``farfield_distance``. Directivities compare with 0.1; absolute levels
    do not.

Pattern arrays are [elevation, azimuth]
    Flat pattern arrays and ``spherical_field`` points run azimuth fastest,
    so ``Etheta.reshape(len(el_range), len(az_range))`` is right, as the 0.1
    examples and ``antenna_pattern`` assume. Azimuths outside -180 to 180
    degrees and unsorted angles are accepted.

The medium follows the wavelength
    ``beta`` now defaults to :math:`2\pi/\lambda` for the ``wavelength``
    given; 0.1's default was :math:`2\pi` rad/m at every wavelength. Other
    values of ``alpha`` and ``beta`` are honoured through a
    :class:`~lyceanem.Medium` with that propagation constant.

Sinks receive from every direction
    0.1 weighted each arrival by the cosine to the sink's normal. 0.2's
    observers are points in space; sink normals are not used.

Shapes come from :mod:`lyceanem.mesh`
    ``meshedHorn``, ``meshedReflector`` and the UAV demonstration data need
    neither gmsh nor PyVista. Aperture points are cell centres with equal
    areas, where 0.1 placed points on the aperture's edges, and
    ``UAV_Demo`` returns the bundled mesh whatever resolution is asked for.

Arguments are not edited
    ``mesh_rotate``, ``mesh_translate``, ``mesh_transform``,
    ``compute_areas`` and ``compute_normals`` return new meshes. The
    functions that add field data to a mesh (``update_electric_fields``,
    ``PoyntingVector``, ``Directivity`` and their relatives) still edit and
    return it, as in 0.1.

Figures are PyVista
    ``PatternPlot`` and ``antenna_pattern.display_pattern`` draw with
    PyVista, show the figure as 0.1 did, and also return the plotter.

Wrapped names
-------------

.. list-table::
   :header-rows: 1
   :widths: 30 34 36

   * - 0.1 module
     - Names kept
     - Built on
   * - ``lyceanem.base_classes``
     - ``structures``, ``points``, ``antenna_structures``,
       ``antenna_pattern``, ``object3d``
     - :class:`~lyceanem.TriangleMesh`, :class:`~lyceanem.PointSet`,
       :class:`~lyceanem.Antenna`, :class:`~lyceanem.FarfieldPattern`
   * - ``lyceanem.models.frequency_domain``
     - ``aperture_projection``, ``calculate_farfield``,
       ``calculate_scattering``
     - :func:`~lyceanem.aperture_projection`, :func:`~lyceanem.farfield`,
       :func:`~lyceanem.element_farfields`, :func:`~lyceanem.scattering`,
       :func:`~lyceanem.coupling`
   * - ``lyceanem.models.time_domain``
     - ``calculate_scattering``
     - :func:`lyceanem.time_domain.scattering`
   * - ``lyceanem.models.acceleration_structures``
     - ``Tile_acceleration_structure``,
       ``Brute_Force_acceleration_structure`` (placeholders)
     - :class:`~lyceanem.Solver` caches the structures
   * - ``lyceanem.geometry.geometryfunctions``
     - ``mesh_rotate``, ``mesh_translate``, ``mesh_transform``,
       ``compute_areas``, ``compute_normals``, ``cell_centroids``,
       ``locate_cell_index``, ``theta_phi_r``,
       ``mesh_conversion_to_meshio``, ``axes_from_normal``,
       ``elevationtotheta``, ``thetatoelevation``
     - :class:`~lyceanem.Pose`, NumPy
   * - ``lyceanem.geometry.targets``
     - ``meshedHorn``, ``meshedReflector``, ``spherical_field``,
       ``rectReflector``, ``shapeTrapezoid``, ``gridedReflectorPoints``
     - :func:`lyceanem.mesh.horn`, :func:`lyceanem.mesh.plate`,
       :class:`~lyceanem.SphericalGrid`
   * - ``lyceanem.electromagnetics.emfunctions``
     - ``excitation_function``, ``update_electric_fields``,
       ``extract_electric_fields``, ``field_vectors``,
       ``field_magnitude_phase``, ``Exyz_to_EthetaEphi``,
       ``EthetaEphi_to_Exyz``, ``PoyntingVector``, ``Directivity``;
       ``oxygen_lines``, ``water_vapour_lines``,
       ``calculate_oxygen_attenuation``, ``calculate_water_vapor_attenuation``,
       ``calculate_total_gaseous_attenuation``, ``calculate_phase_constant``,
       ``calculate_atmospheric_propagation_constant``
     - :meth:`lyceanem.PointSet.local_frames`, NumPy;
       :class:`lyceanem.media.Atmosphere`
   * - ``lyceanem.electromagnetics.beamforming``
     - ``WavefrontWeights``, ``ArbitaryCoherenceWeights``, ``EGCWeights``,
       ``directivity_transform``, ``MaximumDirectivityMap``,
       ``Steering_Efficiency``, ``Beamform``, ``PatternPlot``,
       ``create_display_mesh``
     - :mod:`lyceanem.beamforming`, :class:`~lyceanem.FarfieldPattern`,
       :class:`~lyceanem.DirectivityMap`, :mod:`lyceanem.plotting`
   * - ``lyceanem.tests.reflectordata``
     - ``UAV_Demo``, ``UAV_Demo_Aperture``
     - :func:`lyceanem.data.uav_demo`
   * - ``lyceanem.utility.math_functions``
     - ``cart2pol``, ``pol2cart``, ``polar2cart``, ``cart2polar``,
       ``cart2sph``, ``sph2cart``, ``discrete_transmit_power``
     - NumPy
   * - ``lyceanem.utility.mesh_functions``
     - ``pyvista_to_meshio``, ``meshio_to_pyvista``, ``id_cells``,
       ``points2pointcloud``
     - meshio, PyVista

Names without a wrapper
-----------------------

These raise :class:`~lyceanem.errors.NotSupportedError` with a pointer to
what to use, on attribute access or ``from ... import``:

* everything in ``lyceanem.raycasting.rayfunctions``,
  ``lyceanem.electromagnetics.empropagation``,
  ``lyceanem.electromagnetics.sources`` and ``lyceanem.base_types``: 0.1's
  ray tracer, kernels and record types, replaced by the engines;
* ``base_classes.array_pattern``, and ``antenna_pattern``'s
  ``rotate_pattern``, ``resample_pattern`` and ``export_pyvista_object``;
* the gmsh-built reflectors of ``geometry.targets`` (``parabolic_reflector``
  and its relatives): mesh them with gmsh and :func:`lyceanem.mesh.from_gmsh`;
* in ``electromagnetics.beamforming``: quantised weights
  (``MaximumDirectivityMapDiscrete``, ``WeightTruncation``,
  ``phase_resolution`` of 12 bits or fewer), the OAM and time-delay
  helpers, and the animated and 2D plots;
* in ``electromagnetics.emfunctions``: ``fresnel_zone``, ``transform_em``
  and ``Meshio_Pattern``;
* ``multiE=True`` together with ``elements=True`` in
  ``calculate_scattering``.

Moving a script a piece at a time
---------------------------------

The converters the wrappers use are public, so 0.1 objects can be handed to
0.2 functions while a script is being moved:

.. code-block:: python

   import lyceanem as lem

   aperture = lem.legacy.to_point_set(array)             # meshio points -> PointSet
   solids = lem.legacy.to_triangle_meshes(blockers)      # structures -> [TriangleMesh, ...]
   antenna = lem.Antenna(aperture=aperture, structure=lem.TriangleMesh.merge(solids))
   pattern = lem.farfield(antenna, excitation=lem.Uniform((0, 1, 0), frame="local"),
                          grid=lem.SphericalGrid.regular(2.0), frequency=10e9)

   mesh = lem.legacy.from_point_set(aperture)            # and back, with 0.1's keys

``antenna_structures.to_antenna()`` and
``antenna_pattern.to_farfield_pattern()`` do the same for the 0.1 classes.

.. automodule:: lyceanem.legacy
   :no-members:

.. autoclass:: lyceanem.legacy.Settings

.. autofunction:: lyceanem.legacy.solver

.. autofunction:: lyceanem.legacy.release

.. autofunction:: lyceanem.legacy.to_point_set

.. autofunction:: lyceanem.legacy.to_triangle_meshes

.. autofunction:: lyceanem.legacy.from_point_set

.. autofunction:: lyceanem.legacy.from_triangle_mesh

Reference
---------

Models
~~~~~~

.. automodule:: lyceanem.models.frequency_domain
   :members: aperture_projection, calculate_farfield, calculate_scattering

.. automodule:: lyceanem.models.time_domain
   :members: calculate_scattering

Classes
~~~~~~~

.. automodule:: lyceanem.base_classes
   :members: structures, points, antenna_structures, antenna_pattern

Geometry
~~~~~~~~

.. automodule:: lyceanem.geometry.geometryfunctions
   :members:

.. automodule:: lyceanem.geometry.targets
   :members:

.. automodule:: lyceanem.tests.reflectordata
   :members:

Fields and beamforming
~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: lyceanem.electromagnetics.emfunctions
   :members:

.. automodule:: lyceanem.electromagnetics.beamforming
   :members:

Utilities
~~~~~~~~~

.. automodule:: lyceanem.utility.math_functions
   :members:

.. automodule:: lyceanem.utility.mesh_functions
   :members:

Checks
------

``tests/test_legacy.py`` compares every model wrapper with the 0.2 function
it calls and checks the 0.1 chain against theory: the broadside directivity
of a uniform aperture (:math:`4\pi A/\lambda^2`), a mirror against image
theory, :math:`e^{-\alpha R}` attenuation, the free-space delay of a pulse,
and the directivity of fields sampled on a sphere against the far-field
pattern (0.05 dB). The 0.1 examples 1, 2, 5, 6 and 7 run unchanged on the
wrappers, and examples 3 and 4 with fewer plate angles; example 8 needs its
measurement file and gmsh and was not run.

Removing the wrappers in 0.3
----------------------------

Delete ``lyceanem/legacy.py``, ``lyceanem/base_classes.py``,
``lyceanem/base_types.py`` and the packages ``lyceanem/models``,
``lyceanem/geometry``, ``lyceanem/electromagnetics``,
``lyceanem/raycasting``, ``lyceanem/utility`` and ``lyceanem/tests``; then
``tests/test_legacy.py``, ``tests/fake_meshio.py``, this page, the
``legacy`` extra in ``pyproject.toml`` and the ``legacy`` import in
``lyceanem/__init__.py``. Nothing else in the package imports them.
