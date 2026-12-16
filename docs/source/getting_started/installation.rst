.. _installation:

Installation
============

LyceanEM is a pure-Python package. The engines it runs on are ordinary
wheels from PyPI, so nothing needs compiling and no CUDA toolkit is needed.

.. code-block:: console

   $ pip install lyceanem              # NumPy engine, runs anywhere
   $ pip install "lyceanem[gpu]"       # adds Dr.Jit and Mitsuba (GPU and fast CPU)
   $ pip install "lyceanem[viz]"       # adds PyVista and meshio for plots and files
   $ pip install "lyceanem[all]"       # everything, including gmsh

Releases
--------

Every push to the ``master`` branch that changes the package is released
as the next 0.2.x on PyPI and on the conda channel, so the commands above
install the current 0.2. LyceanEM 0.1 stays available:

.. code-block:: console

   $ pip install "lyceanem<0.2"        # the last 0.1 release, 0.1.131

Run ``python -m lyceanem`` to check an installation.

Requirements
------------

* Python 3.11 or later; each release is tested on 3.11 to 3.15 on Linux,
  Windows and macOS
* NumPy 1.26 or later (NumPy 2 recommended)
* SciPy, for the examples that use it

Optional packages and what they add:

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Package
     - Adds
   * - ``drjit``, ``mitsuba``
     - The Dr.Jit engine: CUDA with OptiX on NVIDIA GPUs, Metal on Apple
       Silicon, LLVM with Embree on any CPU
   * - ``pyvista``
     - :mod:`lyceanem.plotting`: interactive 3D scenes, meshes, patterns
       and line graphs, and ``to_pyvista()`` on geometry and results
   * - ``meshio``
     - Reading and writing meshes in every format meshio supports;
       ``to_meshio()`` on geometry and results
   * - ``gmsh``
     - Meshing CAD geometry (:func:`lyceanem.mesh.from_gmsh`)

Plotting without a display
--------------------------

PyVista draws with VTK, which needs an OpenGL context. On a laptop or
workstation that is the desktop. On a cluster node or in a container
without a display, either render off screen and save the image:

.. code-block:: python

   import pyvista as pv
   pv.OFF_SCREEN = True
   pattern.plot().show(screenshot="pattern.png")

Since VTK 9.4 the one ``vtk`` wheel falls back by itself, when there is no
display, to EGL (GPU nodes) and then to OSMesa (software rendering); the
system needs the matching library, ``libegl1`` or ``libosmesa6`` on Debian
and Ubuntu, and ``VTK_DEFAULT_OPENGL_WINDOW`` forces a choice. (The separate
``vtk-osmesa`` and ``vtk-egl`` wheels of older VTK versions no longer
exist.) Or run under a virtual display with ``xvfb-run python script.py``.
In Jupyter, ``pip install "pyvista[jupyter]"`` gives interactive views in
the notebook.

Choosing an engine
------------------

.. code-block:: python

   import lyceanem as lem
   print(lem.available_engines())     # e.g. ['drjit', 'numpy']
   print(lem.get_engine())            # what engine="auto" picks

Every model function takes ``engine="auto"`` (the default), ``"drjit"`` or
``"numpy"``. ``"auto"`` uses Dr.Jit when it imports and NumPy otherwise.
See :doc:`/user_guide/engines` for precision and performance.

Development install
-------------------

.. code-block:: console

   $ git clone https://github.com/LyceanEM/LyceanEM-Python.git
   $ cd LyceanEM-Python
   $ pip install -e ".[all,test,docs]"
   $ pytest
   $ make -C docs html

Conda
-----

LyceanEM 0.1 was distributed through the ``lyceanem`` conda channel because
it shipped a compiled CUDA extension. From 0.2 the package itself is pure
Python; conda users can install it with pip inside their environment, and
the conda package will follow the PyPI release.
