LyceanEM
========

.. image:: _static/LY_logo_RGB_2000px.png
   :width: 300px
   :align: center
   :alt: LyceanEM logo

**LyceanEM** models electromagnetic propagation and scattering for antenna
arrays on real platforms. It is built for three kinds of work:

**Power beaming and interference**
    Fields from a transmitting aperture at receivers anywhere from the near
    field to thousands of kilometres away, including space-based solar power
    links, with blockage and reflections from the surroundings.

**Antenna arrays on arbitrary platforms**
    Rapid virtual prototyping: the pattern of every element as installed,
    beams for any weights without re-running the model, and the directivity
    a platform allows before any antenna is designed.

**Radar cross section**
    Monostatic polarimetric scattering matrices of meshed targets with
    physical optics and multiple bounces.

The models trace rays to decide what each surface sees and integrate the
exact fields of the equivalent currents on every sample, so they are
accurate in the near field and fast on large, sparse scenes. One set of
kernels runs on NVIDIA GPUs, Apple Silicon and any CPU through Dr.Jit, or
on plain NumPy.

.. code-block:: python

   import lyceanem as lem

   body, aperture = lem.data.uav_demo(aperture_spacing=0.015)
   antenna = lem.Antenna(aperture=aperture, structure=body)
   pattern = lem.farfield(antenna, excitation=lem.Uniform((0, 1, 0), frame="local"),
                          grid=lem.SphericalGrid.regular(2.0), frequency=10e9)
   print(f"{pattern.max_directivity():.1f} dBi")
   pattern.plot().show()

.. note::
   This documentation describes LyceanEM 0.2, the release that introduces
   the typed API and the Dr.Jit engine. Scripts written for 0.1 will keep
   working through 0.2 with deprecation warnings; see :doc:`migration`.
   The development builds do not include those wrappers yet.

.. toctree::
   :maxdepth: 2
   :caption: Getting started

   getting_started/installation
   getting_started/quickstart

.. toctree::
   :maxdepth: 2
   :caption: User guide

   user_guide/index

.. toctree::
   :maxdepth: 1
   :caption: Examples

   auto_examples/index

.. toctree::
   :maxdepth: 2
   :caption: Theory

   theory/index

.. toctree::
   :maxdepth: 2
   :caption: Reference

   api/index
   migration
   changelog
   contributing

Indices
-------

* :ref:`genindex`
* :ref:`search`
