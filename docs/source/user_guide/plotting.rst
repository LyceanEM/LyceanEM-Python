Plotting
========

:mod:`lyceanem.plotting` draws with `PyVista <https://docs.pyvista.org>`_
(``pip install "lyceanem[viz]"``). Scenes, meshes and 3D patterns open in
a window you can turn and zoom; maps and line graphs are flat views in
the same kind of window.

In this documentation, 3D figures (scenes, patterns drawn over the
antenna, fields at points) have a **Static Scene** tab and an
**Interactive Scene** tab, as in PyVista's own documentation: drag to turn
the view, scroll to zoom. Maps and line graphs are shown as images, because
the browser viewer does not draw PyVista charts, titles or multi-panel
windows.

Every function returns its :class:`pyvista.Plotter` or
:class:`pyvista.Chart2D` without showing it, so you can add to it first.
Call ``show()`` to open the window, or ``show(screenshot="figure.png")``
to save an image as well.

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Function
     - Draws
   * - :func:`~lyceanem.plotting.plot_scene`
     - Antennas, environments, meshes and point sets, with optional normals
   * - :func:`~lyceanem.plotting.plot_pattern`
     - A pattern as an azimuth-elevation map in dBi, with optional contours
       (``pattern.plot()``, ``projection.plot()``, ``dmap.plot()``)
   * - :func:`~lyceanem.plotting.plot_pattern_3d`
     - A pattern as a 3D surface, radius and colour in dBi, placed where
       you choose so it can sit over the antenna
   * - :func:`~lyceanem.plotting.plot_map`
     - Any 2D array over two axes, such as power against angle and time
   * - :func:`~lyceanem.plotting.plot_fields`
     - Fields at points, coloured by ``|E|`` or power density
       (``fields.plot()``)
   * - :func:`~lyceanem.plotting.line_chart`
     - Line graphs: several lines, marker series, styles, ranges
   * - :func:`~lyceanem.plotting.plot_cut`
     - A pattern cut at constant elevation or azimuth, as a line graph

Scenes and patterns together
----------------------------

Pass ``plotter=`` to draw into an existing window. Here the far field of
the horn from the :doc:`/getting_started/quickstart` sits over the horn,
with its aperture normals:

.. code-block:: python

   pl = lem.plotting.plot_scene(horn, normals=True)
   lem.plotting.plot_pattern_3d(pattern, dynamic_range_db=30, scale=0.3,
                                opacity=0.8, plotter=pl)
   pl.show()

.. lyceanem-figure:: plotting_scene_and_pattern
   :alt: The horn, its aperture normals and its beam as a 3D surface

``scale`` is the radius of the peak in metres and ``dynamic_range_db`` the
range from the peak to the origin; ``center`` moves the pattern.

Several views in one window
---------------------------

.. code-block:: python

   import pyvista as pv

   pl = pv.Plotter(shape=(1, 2), window_size=(1400, 500))
   pl.subplot(0, 0)
   lem.plotting.plot_pattern(pattern, component="theta", plotter=pl, title="E theta")
   pl.subplot(0, 1)
   lem.plotting.plot_pattern(pattern, component="phi", plotter=pl, title="E phi")
   pl.show()

A chart goes into a subplot with ``pl.add_chart(chart)``.

Line graphs
-----------

:func:`~lyceanem.plotting.line_chart` takes the x values and a mapping
from label to y values. A value can also be an ``(x, y)`` pair, for a
line with its own x values such as a reference level:

.. code-block:: python

   chart = lem.plotting.line_chart(
       angles, {"VV": rcs.rcs("VV"), "HH": rcs.rcs("HH"),
                "Reference": ([-40, 40], [level, level])},
       styles={"HH": "--", "Reference": ":"}, colors={"Reference": "black"},
       points={"Measured": (measured_angles, measured_rcs)},
       x_label="Angle (deg)", y_label="RCS (dBsm)", y_range=(-40, 15))
   chart.show()

Data for your own plots
-----------------------

``to_pyvista()`` on a :class:`~lyceanem.TriangleMesh`,
:class:`~lyceanem.PointSet`, :class:`~lyceanem.FarfieldPattern` or
:class:`~lyceanem.FieldAtPoints`, or :func:`~lyceanem.plotting.to_pyvista`
on an antenna or environment, gives the PyVista dataset with its data
arrays attached (areas, normals, directivity, fields), ready for any
PyVista filter or for saving with ``save("pattern.vtk")``. The array
builders :func:`~lyceanem.plotting.mesh_arrays`,
:func:`~lyceanem.plotting.pattern_surface_arrays` and
:func:`~lyceanem.plotting.map_arrays` return plain NumPy arrays and need
no PyVista.

Without a display
-----------------

On a cluster node or in a container, set ``pyvista.OFF_SCREEN = True``
and save screenshots. VTK 9.4 and later falls back to EGL, then OSMesa,
when there is no display, given the system library (``libegl1`` or
``libosmesa6`` on Debian and Ubuntu); or run under ``xvfb-run``. See
:ref:`installation`.

Interactive scenes for a web page
---------------------------------

A shown plotter can be saved as a vtk.js scene that a browser turns and
zooms, the format these pages use (needs ``pip install trame-pyvista``):

.. code-block:: python

   pl = lem.plotting.plot_scene(horn)
   pl.show(auto_close=False)
   pl.trame.export_vtksz("horn.vtksz")      # open with vtk.js's OfflineLocalView viewer
