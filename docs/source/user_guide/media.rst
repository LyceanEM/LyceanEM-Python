Propagation media
=================

:mod:`lyceanem.media` defines the material waves travel through from the
ITU-R Recommendations: clear air, clouds and fog, rain, fresh and sea water,
ice, and building materials. Every one is a homogeneous, non-magnetic
medium described by its complex relative permittivity at each frequency,
``eps_r(frequency)``, so the same object can be

* the background medium of any model (``medium=``);
* a :class:`~lyceanem.Layer` of a :class:`~lyceanem.LayerStack`
  (``Layer(thickness, medium=...)``), e.g. a wall or a wet radome skin;
* the backing half-space of a layer stack, e.g. the sea under a coating.

:class:`~lyceanem.Medium` stays the frequency-independent case. Every model
accepts either kind.

.. code-block:: python

   import lyceanem as lem
   from lyceanem import media

   air = media.Atmosphere()                                # 15 degC, 1013.25 hPa, 7.5 g/m^3
   air.specific_attenuation(60e9)                          # 14.7 dB/km
   air.propagation_constant(5.8e9)                         # alpha + j beta, 1/m

   field = lem.scattering(aperture, sinks, excitation=lem.Uniform((1, 0, 0)),
                          frequency=60e9, medium=air)

The media
---------

.. list-table::
   :header-rows: 1
   :widths: 24 40 36

   * - Class
     - What it models
     - Source and range
   * - :class:`~lyceanem.media.Atmosphere`
     - Oxygen, nitrogen and water vapour, line by line: absorption and
       dispersion on top of the static refractivity
     - ITU-R P.676-13 Annex 1 (1–1000 GHz), ITU-R P.453-14
   * - ``Atmosphere.standard(altitude)``
     - The mean annual global reference atmosphere at a height
     - ITU-R P.835-7 Annex 1 §1 (0–100 km)
   * - ``Atmosphere.from_relative_humidity``
     - Air at a relative humidity, over water or ice
     - ITU-R P.453-14
   * - :class:`~lyceanem.media.Cloud`
     - Liquid-water cloud or fog, Rayleigh droplets
     - ITU-R P.840-9 (1–200 GHz)
   * - :class:`~lyceanem.media.Rain`
     - Rain at a rate, for a path elevation and polarisation tilt
     - ITU-R P.838-3 (1–1000 GHz)
   * - :class:`~lyceanem.media.Water`, :class:`~lyceanem.media.SeaWater`,
       :class:`~lyceanem.media.Ice`
     - Fresh water, sea water with salinity and ionic conductivity, ice
     - ITU-R P.527-6 §5.1 (to 1000 GHz)
   * - :class:`~lyceanem.media.BuildingMaterial`
     - Concrete, brick, plasterboard, wood, glass, chipboard, plywood,
       marble, floorboard, tiles, asphalt, metal and three ground types
     - ITU-R P.2040-4 Table 3 (each row has its own range)

Units are SI except where the ITU-R tabulates otherwise, and then the name
says so: temperatures in kelvin, ``pressure_hpa``,
``water_vapour_density_g_m3``, ``liquid_water_density_g_m3``,
``rate_mm_h``, ``salinity_g_kg``. Every method takes one frequency or an
array.

Air, weather and altitude
-------------------------

.. code-block:: python

   media.Atmosphere(temperature=303.15, pressure_hpa=1005, water_vapour_density_g_m3=20)  # tropical
   media.Atmosphere.standard(altitude=3000.0)                     # 3 km, reference atmosphere
   media.Atmosphere.from_relative_humidity(80, temperature=283.15)
   media.Atmosphere(water_vapour_density_g_m3=0)                  # dry air

Gases, droplets and drops are dilute, so their complex refractivities
:math:`N = 10^6(n-1) = N' - jN''` add [Liebe 1989]. Adding dilute media
gives the mixture:

.. code-block:: python

   foggy = media.Atmosphere() + media.Cloud(liquid_water_density_g_m3=0.5)   # thick fog
   storm = media.Atmosphere() + media.Rain(rate_mm_h=25, tilt_deg=90)        # vertical polarisation

The propagation constant follows from the refractivity,
:math:`\gamma = \alpha + j\beta = jk_0(1 + 10^{-6}N)`, and the wave impedance
is :math:`\eta_0/n` [AEE §4.3]. Attenuations in dB/km are
:math:`1000 \cdot 20\log_{10}(e)\,\alpha`: the ITU-R prints this conversion
as :math:`0.1820 f N''`, rounded from :math:`0.18204 f N''`, so values here
are 0.02 % above the printed ones while the refractivities are the
recommendations' own.

Rain enters as attenuation only: P.838 gives the specific attenuation of
the coherent wave, which is its extinction [van de Hulst 1957], but not the
rain's phase shift or its depolarisation. One ``Rain`` therefore holds one
polarisation, chosen by ``tilt_deg`` (0 horizontal, 90 vertical, 45
circular).

Water and materials
-------------------

.. code-block:: python

   sea = media.SeaWater(temperature=288.15, salinity_g_kg=35)
   wall = lem.LayerStack([lem.Layer(0.2, medium=media.BuildingMaterial("concrete"))],
                         backing="free_space")
   coated_sea = lem.LayerStack([lem.Layer(1e-3, relative_permittivity=3.0)], backing=sea)

``BuildingMaterial.names()`` lists the materials. Some materials have
several rows in Table 3 (separate measurements, for different bands): the
first is the default and ``BuildingMaterial.for_frequency(name, f)`` picks
the first whose range covers ``f``. Outside a row's indicative range a
:class:`~lyceanem.errors.PhysicsWarning` is given; the three ground types
raise outside 1–10 GHz, as P.2040 requires.

In models
---------

A frequency-dependent medium works wherever a :class:`~lyceanem.Medium`
does:

* each frequency-domain model evaluates the medium at its frequency;
  ``wavelength=`` is the wavelength in the medium, and the frequency is
  found from :math:`\beta(f) = 2\pi/\lambda`;
* :func:`lyceanem.time_domain.scattering` uses the medium's propagation
  constant and impedance at every bin, so dispersion near an absorption
  line, or in water, shapes a pulse correctly (this also lifts 0.2's
  earlier restriction on conducting media in the time domain);
* ``medium.at(f)`` freezes it into a plain :class:`~lyceanem.Medium`.

Far fields (``grid.radius=None``) and radar cross sections are defined only
in a lossless medium, and every medium here absorbs: evaluate fields at a
distance instead.

The background medium is homogeneous. That is right for a terrestrial link,
a fog bank or a room, but not for an Earth–space path, where the air thins
with height: for a space-to-ground link, run the model in free space and
apply the path's gaseous attenuation separately (P.676 Annex 1 §2.2
integrates through the P.835 profile; it is not in LyceanEM yet).

Validation
----------

``tests/test_media.py`` checks the gaseous attenuation against the ITU-R
Study Group 3 validation examples for P.676-13 at 26 frequencies from 1 to
350 GHz (agreement to 1e-10), the rain coefficients against the P.838-3
examples, cloud attenuation against P.840's :math:`K_l\rho_l`, standard sea
water's conductivity (4.2914 S/m at 15 °C and 35 g/kg), the U.S. Standard
Atmosphere layer bases, and, through the solver, that a 60 GHz link loses
P.676's attenuation over 2 km and that a two-tone time-domain run in a
dispersive medium equals the frequency-domain runs.

From LyceanEM 0.1
-----------------

0.1's ``calculate_atmospheric_propagation_constant(frequency_GHz,
temperature_C, pressure_hPa, water_vapour_density)`` is
:func:`lyceanem.media.atmospheric_propagation_constant` in SI units, or
``media.Atmosphere(...).propagation_constant(f)``. The 0.1 names still run
through the legacy wrappers, with corrected results: see
:ref:`results-that-change`.
