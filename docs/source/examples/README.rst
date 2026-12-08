Examples
========

Each example is a script you can run as it is. They use the NumPy engine
when Dr.Jit is not installed, with resolutions chosen so most finish in
about a minute on a laptop; the time-domain channel takes about four
minutes and the 24 GHz frequency-domain channel about twenty, almost all
of it ray tests. With Dr.Jit the same scripts run in seconds, so raise the
resolutions freely.

The first eight are the LyceanEM 0.1 examples rewritten for the new API.
Examples 9 and 10 are new and cover radar cross section and
space-to-ground power beaming.

Every figure is a PyVista window: scenes, meshes and 3D patterns can be
turned and zoomed, and line graphs are PyVista charts. Each call returns
the plotter or chart, so ``.show(screenshot="figure.png")`` saves an
image instead. Build the documentation with ``LYCEANEM_RUN_EXAMPLES=1``
to run the scripts and capture their figures in the gallery.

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

Gallery
-------
