Migrating from LyceanEM 0.1
===========================

LyceanEM 0.2 adds a typed API and a new engine. The 0.1 functions remain
through 0.2 as thin wrappers over the new API: old scripts run, and each
legacy call emits a :class:`~lyceanem.errors.LyceanEMDeprecationWarning`
naming its replacement. The wrappers are removed in 0.3. :doc:`legacy`
lists them, the conventions they follow and the settings they take; this
page shows how to write each 0.1 call in 0.2.

Old to new
----------

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - LyceanEM 0.1
     - LyceanEM 0.2
   * - ``from lyceanem.base_classes import points, structures, antenna_structures``
     - ``import lyceanem as lem``: :class:`~lyceanem.PointSet`,
       :class:`~lyceanem.TriangleMesh`, :class:`~lyceanem.Antenna`
   * - ``antenna_structures(structures([body]), points([array]))``
     - ``lem.Antenna(aperture=lem.PointSet.from_meshio(array), structure=lem.TriangleMesh.from_meshio(body))``
   * - ``antenna.rotate_antenna(matrix)`` (in place)
     - ``antenna = antenna.rotated(x_deg=..., y_deg=..., z_deg=...)`` or
       ``antenna.moved(pose)``, returning a new antenna
   * - ``GF.mesh_rotate(mesh, np.radians([90, 0, 0]))``,
       ``GF.mesh_translate(mesh, v)``
     - ``mesh.transformed(lem.Pose.from_euler(x_deg=90).translated(v))``
   * - ``antenna.excitation_function(desired_e_vector=v, transmit_power=p)``
     - ``lem.Uniform(polarisation=v, power=p, frame="local")``
   * - ``excitation_function(..., phase_shift="wavefront", steering_vector=s)``
     - ``lem.Steered(v, direction_deg=(az, el), frame="local")``
   * - ``calculate_farfield(pts, solids, exc, az_range=az, el_range=el, wavelength=w, ...)``
     - ``lem.farfield(antenna, excitation=exc, grid=lem.SphericalGrid(az, el), wavelength=w)``
   * - ``calculate_farfield(..., elements=True)``
     - ``lem.element_farfields(...)``, then ``.beamform(weights)``
   * - ``calculate_scattering(src, sink, solid, E, scatter_points=..., scattering=1)``
     - ``lem.scattering(antenna, sinks, excitation=..., environment=lem.Environment(scatterers=[...]), scattering=1)``
   * - ``calculate_scattering(..., elements=True)``
     - ``lem.coupling(...)``
   * - ``time_domain.calculate_scattering(src, sink, signal, solid, E, ...)``
     - ``lem.time_domain.scattering(antenna, sinks, excitation=..., signal=..., sample_rate=...)``
   * - ``frequency_domain.aperture_projection(array, environment, wavelength, az_range, elev_range)``
     - ``lem.aperture_projection(antenna, grid=..., wavelength=...)``
   * - ``antenna_pattern`` filled with ``Etheta.reshape(el_res, az_res)``
     - The returned :class:`~lyceanem.FarfieldPattern` (already shaped
       [elevation, azimuth])
   * - ``MaximumDirectivityMap(Et, Ep, array, wavelength, az, el)``
     - ``lem.beamforming.maximum_directivity_map(elements)``
   * - ``Steering_Efficiency(Dt, Dp, Dtot, del, daz, 4*pi)``
     - ``dmap.steering_efficiency(threshold_db=3)``
   * - ``WavefrontWeights``, ``EGCWeights``
     - ``lem.beamforming.wavefront_weights``, ``lem.beamforming.egc_weights``
   * - ``targets.meshedHorn(major, minor, length, edge, flare_rad, res)``
     - ``lem.mesh.horn(major, minor, length, wall=edge, flare_deg=..., spacing=res)``
   * - ``targets.meshedReflector(w, h, t, res, sides="front")``
     - ``lem.mesh.plate(w, h, spacing=res)`` (front face) or
       ``thickness=t`` (closed)
   * - ``lyceanem.tests.reflectordata.UAV_Demo(res)``
     - ``lem.data.uav_demo(aperture_spacing=res)``
   * - ``Directivity(PoyntingVector(mesh))`` on sampled fields
     - ``FieldAtPoints.directivity(center=...)``
   * - ``cuda=True`` / ``cuda=False``
     - ``engine="auto"``, ``"drjit"`` or ``"numpy"``
   * - ``alpha=a, beta=b``
     - ``medium=lem.Medium(...)``, or a medium of :mod:`lyceanem.media`;
       both constants follow from frequency and the material
   * - ``calculate_atmospheric_propagation_constant(f_GHz, T_C, P_hPa, rho)``
     - ``lem.media.Atmosphere(T_C + 273.15, P_hPa, rho).propagation_constant(f_GHz * 1e9)``,
       or ``medium=lem.media.Atmosphere(...)`` on the model
   * - ``farfield_distance=20``
     - ``SphericalGrid(radius=None)`` for the true far field, or a radius
       for fields at that distance
   * - ``chunks=n``
     - Automatic

.. _results-that-change:

Results that change
-------------------

These are corrections, so they apply through the wrappers as well. Each is
shown on the rewritten examples in the release notes.

Phase without ``beta``
    0.1 used a phase constant of :math:`2\pi` rad/m (a 1 m wavelength)
    when ``beta`` was not given. 0.2 takes it from the frequency or
    wavelength of the model.
Atmospheric propagation constant
    0.1's ``calculate_atmospheric_propagation_constant`` raised a
    ``TypeError`` on every call, and its helpers were wrong: an older line
    table, the line shape's :math:`f/f_i` counted twice, no dry continuum,
    the water vapour pressure taken as 0.62 times the total pressure
    (1.0 dB/km of oxygen absorption at 60 GHz instead of 14.5), and a
    refractivity with pressure in pascals (:math:`n - 1 = 0.085` at sea
    level instead of 0.00032). The wrappers return ITU-R P.676-13 and
    P.453-14 values, and the water vapour functions take a
    ``water_vapor_density`` (g/m³, default 7.5).
Scattered fields
    0.1 re-launched the tangential part of the field arriving at each
    scatter point, scaled by a scattering coefficient. 0.2 induces
    physical-optics currents (:math:`2\hat{n}\times\mathbf{H}` on
    conductors, or the impedance-surface currents) and radiates them with
    the full propagator, so reflections have the physical amplitude,
    polarisation and specular behaviour, and up to three bounces are
    available.
Far fields
    0.1 evaluated patterns at ``farfield_distance`` (2 m by default),
    often inside :math:`2D^2/\lambda`. 0.2 computes the true far field by
    default.
Occlusion
    One rule for every engine: a triangle blocks from both sides. Pairs
    that 0.1's CUDA engine skipped (sources and sinks with the same index)
    are tested.
Steering efficiency
    Weighted by solid angle instead of counting grid points.
Directivity of sampled fields
    Keeps sample areas already present instead of recomputing them.
Directivity of patterns
    ``directivity_transform`` and ``antenna_pattern.directivity`` integrate
    the pattern with the solid-angle element :math:`\cos(el)\,d el\,d az`;
    0.1 weighted its sum by the sine of the azimuth.
Received fields
    Observers receive from every direction. 0.1 multiplied each arrival
    by the cosine of its angle to the sink's normal.

Through the wrappers two conventions stay as they were in 0.1, so that
scripts keep their meaning: field amplitudes are RMS (the new API uses peak
amplitudes), and a source radiates the vector it is given like an electric
current element (the new API's default is a Huygens aperture). Both are
described in :doc:`legacy`.

Legacy examples
---------------

The 0.1 examples run on the wrappers: examples 1, 2, 5, 6 and 7 were run
unchanged, and examples 3 and 4 with fewer plate angles (each angle takes
about 8 s and 12 s on the NumPy engine with two CPU cores). They remain in
the 0.1 documentation. Each example in this gallery is the same study written
for 0.2.
