Examples
========

Each example is a script you can run as it is. They use the NumPy engine
when Dr.Jit is not installed, with resolutions chosen so most finish in
about a minute on a laptop; the time-domain channel takes about four
minutes and the 24 GHz frequency-domain channel about twenty, almost all
of it ray tests. With Dr.Jit the same scripts run in seconds, so raise the
resolutions freely.

The first eight are the LyceanEM 0.1 examples rewritten for the new API.
Examples 9 to 16 are new: radar cross section, space-to-ground power
beaming, edge and creeping-wave scattering, surface materials,
holographic metasurfaces with gradient-based optimisation and quantised
weights, and propagation media from ITU-R Recommendations. Example 14 needs Dr.Jit.

Every figure is a PyVista window: scenes, meshes and 3D patterns can be
turned and zoomed, and line graphs are PyVista charts. Each call returns
the plotter or chart, so ``.show(screenshot="figure.png")`` saves an
image instead. On these pages, 3D figures have a **Static Scene** and an
**Interactive Scene** tab (drag to turn, scroll to zoom); maps and line
graphs are images.

|gallery_build|

.. list-table::
   :header-rows: 1
   :widths: 10 90

   * - No.
     - Shows
   * - 1
     - Directivity envelope of the UAV's conformal aperture
   * - 2
     - Far field of the aperture on the UAV, in 2D and in 3D over the
       airframe
   * - 3
     - Received field as a plate turns through specular
   * - 4
     - Time of flight for the same channel, driven by a chirp
   * - 5
     - Beamforming and the maximum directivity map of the conformal array
   * - 6, 7
     - Polarisation of a point source and of a horn, and how both turn
       with the antenna
   * - 8
     - A 32-element panel against measured element patterns
   * - 9
     - Plate and dihedral RCS against closed-form physical optics and
       geometrical optics
   * - 10
     - Ground footprint of a beam from 3,600 km, broadside and steered
   * - 11
     - Edge currents, creeping waves and materials per triangle
   * - 12
     - Conductor, impedance, tensor impedance and layer stack on the same
       plate, and all four on one mesh
   * - 13
     - Holographic beamforming: a metasurface that sends a plate's specular
       return elsewhere, with 1-, 2- and 3-bit metatoms, and an offset-fed
       reflectarray
   * - 14
     - Optimising a metasurface with Dr.Jit's automatic differentiation:
       low monostatic RCS over 0-30 degrees of radar looks
   * - 15
     - Quantised weights, rounded and optimised: 1 to 3 bits, a restricted
       phase range with amplitude levels and a library of measured states,
       for target peaks and nulls with importance weights and for a full
       target map
   * - 16
     - Clear air, fog and rain from ITU-R Recommendations: specific
       attenuation, dispersion, altitude, a 60 GHz link and a concrete wall

Gallery
-------
