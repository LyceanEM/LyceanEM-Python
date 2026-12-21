API reference
=============

Everything public is importable from ``lyceanem``. Modules under
``lyceanem.core`` are the engine internals: importable for research and
validation, but not part of the supported API.

.. currentmodule:: lyceanem

Geometry
--------

.. autosummary::
   :nosignatures:

   Pose
   PointSet
   TriangleMesh

.. autoclass:: lyceanem.Pose
   :members:

.. autoclass:: lyceanem.PointSet
   :members:

.. autoclass:: lyceanem.TriangleMesh
   :members:

Meshes and data
---------------

.. automodule:: lyceanem.mesh
   :members: plate, box, sphere, cylinder, horn, aperture_grid, read, from_gmsh, check

.. automodule:: lyceanem.data
   :members: uav_demo

Scene
-----

.. autoclass:: lyceanem.Antenna
   :members:

.. autoclass:: lyceanem.Environment
   :members:

.. autoclass:: lyceanem.Surface
   :members:

.. autoclass:: lyceanem.PEC

.. autoclass:: lyceanem.Impedance

.. autoclass:: lyceanem.CellImpedance
   :members:

.. autoclass:: lyceanem.TensorImpedance

.. autoclass:: lyceanem.CellTensorImpedance

.. autoclass:: lyceanem.Layer

.. autoclass:: lyceanem.LayerStack
   :members: reflection, two_port

.. autoclass:: lyceanem.TabulatedStack
   :members: reflection, two_port, transmits

.. autoclass:: lyceanem.materials.TwoPort

.. autoclass:: lyceanem.materials.SurfaceModel
   :members:

.. autoclass:: lyceanem.materials.SurfaceWave

.. autoclass:: lyceanem.CellMaterials

.. autoclass:: lyceanem.Physics
   :members:

.. autoclass:: lyceanem.Medium
   :members:

Propagation media
-----------------

.. automodule:: lyceanem.media
   :members: Atmosphere, Cloud, Rain, Water, SeaWater, Ice, BuildingMaterial, Mixture,
             DispersiveMedium, DiluteMedium, atmospheric_propagation_constant,
             reference_atmosphere, static_refractivity, saturation_vapour_pressure,
             rain_coefficients, sea_water_conductivity

Excitations and grids
---------------------

.. autoclass:: lyceanem.Uniform

.. autoclass:: lyceanem.Steered

.. autoclass:: lyceanem.PerPoint

.. autofunction:: lyceanem.excitation.direction_vector

.. autoclass:: lyceanem.SphericalGrid
   :members:

Models
------

.. autofunction:: lyceanem.farfield

.. autofunction:: lyceanem.element_farfields

.. autofunction:: lyceanem.scattering

.. autofunction:: lyceanem.coupling

.. autofunction:: lyceanem.time_domain.scattering

.. autofunction:: lyceanem.aperture_projection

.. autofunction:: lyceanem.monostatic_rcs

.. autofunction:: lyceanem.multistatic_rcs

.. autoclass:: lyceanem.Solver
   :members: farfield, element_farfields, scattering, coupling, aperture_projection,
             monostatic_rcs, multistatic_rcs, plan, release, clear_cache

Results
-------

.. autoclass:: lyceanem.FarfieldPattern
   :members:

.. autoclass:: lyceanem.ElementPatterns
   :members:

.. autoclass:: lyceanem.FieldAtPoints
   :members:

.. autoclass:: lyceanem.CouplingMatrix
   :members:

.. autoclass:: lyceanem.TimeSeries
   :members:

.. autoclass:: lyceanem.ApertureProjection
   :members:

.. autoclass:: lyceanem.MultistaticScatteringMatrix
   :members:

.. autoclass:: lyceanem.ScatteringMatrix
   :members:

.. autoclass:: lyceanem.DirectivityMap
   :members:

Beamforming
-----------

.. automodule:: lyceanem.beamforming
   :members: wavefront_weights, egc_weights, maximum_directivity_map

Holographic beamforming
-----------------------

.. autofunction:: lyceanem.holographic_beamforming

.. autofunction:: lyceanem.select_metatoms

.. autofunction:: lyceanem.optimise_quantised_weights

.. autoclass:: lyceanem.PlaneWave
   :members:

.. autoclass:: lyceanem.holography.Beam

.. autoclass:: lyceanem.holography.Focus

.. autoclass:: lyceanem.holography.Null

.. autoclass:: lyceanem.MetatomLibrary
   :members: phase_states, quantised, from_impedance, from_te_tm, from_layer_stacks, rotated, subset, at,
             angle_dependent

.. autoclass:: lyceanem.HolographicProfile
   :members:

.. autoclass:: lyceanem.MetatomLayout
   :members:

.. autofunction:: lyceanem.holography.unit_cells

.. autofunction:: lyceanem.holography.equivalent_impedance

.. autofunction:: lyceanem.holography.scattering_operator

.. autoclass:: lyceanem.holography.ScatteringOperator
   :members: field, from_reflection, from_phase, from_impedance, from_parameter, from_library,
             probabilities, power, intensity, rcs, initial_weights, to_layout

Plotting
--------

.. automodule:: lyceanem.plotting
   :members: plot_scene, plot_pattern, plot_pattern_3d, plot_map, plot_fields,
             line_chart, plot_cut, to_pyvista

Engines
-------

.. automodule:: lyceanem.engines
   :members: get_engine, available_engines, Engine

Memory
------

.. automodule:: lyceanem.memory
   :members: set_memory_limit, memory_limit, plan, MemoryPlan, release, parse_bytes,
             host_available_memory, gpu_available_memory

Errors and warnings
-------------------

.. automodule:: lyceanem.errors
   :members:
