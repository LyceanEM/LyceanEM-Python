:orphan:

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


.. raw:: html

  <div id='sg-tag-list' class='sphx-glr-tag-list'></div>


.. raw:: html

    <div class="sphx-glr-thumbnails">

.. thumbnail-parent-div-open

.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="How much directivity can a conformal array on a UAV reach in each direction, before any detailed antenna design? Aperture projection answers this from geometry alone.">

.. only:: html

  .. image:: /auto_examples/images/thumb/sphx_glr_01_aperture_projection_thumb.png
    :alt:

  :doc:`/auto_examples/01_aperture_projection`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Antenna Array Performance Envelope using Aperture Projection</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="The far-field pattern of the UAV&#x27;s conformal aperture with every point excited in phase and with the same local polarisation: an array without beamforming weights. The UAV body blocks the aperture&#x27;s radiation.">

.. only:: html

  .. image:: /auto_examples/images/thumb/sphx_glr_02_coherently_polarised_array_thumb.png
    :alt:

  :doc:`/auto_examples/02_coherently_polarised_array`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Modelling a Coherently Polarised Aperture</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="How well can the UAV&#x27;s conformal array steer? This example models the pattern of every element on the platform once, then forms a beam towards every direction of the grid by three open-loop methods and keeps the best: a map of the directivity the array can reach in each direction.">

.. only:: html

  .. image:: /auto_examples/images/thumb/sphx_glr_05_array_beamforming_thumb.png
    :alt:

  :doc:`/auto_examples/05_array_beamforming`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Array Beamforming</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="A small horn aperture, excited in each direction of its local (u, v, n) frame, before and after the horn is rotated. The local frame turns with the antenna, so the patterns turn with it.">

.. only:: html

  .. image:: /auto_examples/images/thumb/sphx_glr_06_farfield_polarisation_thumb.png
    :alt:

  :doc:`/auto_examples/06_farfield_polarisation`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Modelling Different Far-Field Polarisations</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="A larger rectangular horn, 3 by 1 wavelengths, excited along each direction of its local frame, then rotated 45 degrees about x and 45 about y. The beam and its polarisation turn with the antenna.">

.. only:: html

  .. image:: /auto_examples/images/thumb/sphx_glr_07_aperture_farfield_polarisation_thumb.png
    :alt:

  :doc:`/auto_examples/07_aperture_farfield_polarisation`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Modelling Different Far-Field Polarisations for an Aperture</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="The radar cross section of a flat plate and of a dihedral corner reflector, compared with closed-form physical-optics and geometrical-optics results.">

.. only:: html

  .. image:: /auto_examples/images/thumb/sphx_glr_09_monostatic_rcs_thumb.png
    :alt:

  :doc:`/auto_examples/09_monostatic_rcs`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Monostatic Radar Cross Section</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="A transmitting aperture in orbit, 3,600 km above a ground station, and the power density it delivers across the ground.">

.. only:: html

  .. image:: /auto_examples/images/thumb/sphx_glr_10_space_to_ground_link_thumb.png
    :alt:

  :doc:`/auto_examples/10_space_to_ground_link`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Space-to-Ground Power Beaming</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="Two horns and a rotating metal plate: the received field as the plate turns through the specular angle, at 24 GHz.">

.. only:: html

  .. image:: /auto_examples/images/thumb/sphx_glr_03_frequency_domain_channel_modelling_thumb.png
    :alt:

  :doc:`/auto_examples/03_frequency_domain_channel_modelling`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Modelling a Physical Channel in the Frequency Domain</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="The air, fog and rain a link passes through, and the walls it meets, from the ITU-R Recommendations in lyceanem.media. Each medium is defined by its complex permittivity at every frequency, so the same object sets the background medium of a model or the material of a layer.">

.. only:: html

  .. image:: /auto_examples/images/thumb/sphx_glr_16_propagation_media_thumb.png
    :alt:

  :doc:`/auto_examples/16_propagation_media`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Propagation Media from ITU-R Recommendations</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="The two-horn channel of the previous example driven by a chirp: received waveforms as the plate turns, a time-of-flight map, and the frequency response recovered from the waveforms.">

.. only:: html

  .. image:: /auto_examples/images/thumb/sphx_glr_04_time_domain_channel_modelling_thumb.png
    :alt:

  :doc:`/auto_examples/04_time_domain_channel_modelling`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Modelling a Physical Channel in the Time Domain</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="Physical optics is the default physics of every model, with each mesh a perfect conductor: the fastest path. lyceanem.Physics adds two mechanisms that physical optics lacks, and lyceanem.CellImpedance lets the material change from triangle to triangle.">

.. only:: html

  .. image:: /auto_examples/images/thumb/sphx_glr_11_edges_creeping_and_cell_materials_thumb.png
    :alt:

  :doc:`/auto_examples/11_edges_creeping_and_cell_materials`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Edge Currents, Creeping Waves and Materials per Triangle</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="Example 13 sent one radar look&#x27;s specular return elsewhere with a hologram, but gave the plate a flash at another angle. Here the design is optimised over many looks at once, by gradient descent with Dr.Jit&#x27;s reverse-mode automatic differentiation.">

.. only:: html

  .. image:: /auto_examples/images/thumb/sphx_glr_14_optimise_metasurface_thumb.png
    :alt:

  :doc:`/auto_examples/14_optimise_metasurface`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Optimising a Metasurface with Dr.Jit: Low RCS over a Span of Radar Looks</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="A 32-element panel array (8 by 4 patches, 43 mm apart, on a 345.5 by 170.5 mm ground plate) modelled on the measurement positions of an anechoic chamber, and compared with the measured element patterns.">

.. only:: html

  .. image:: /auto_examples/images/thumb/sphx_glr_08_array_validation_thumb.png
    :alt:

  :doc:`/auto_examples/08_array_validation`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Antenna Array Validation</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="A metal plate seen face-on is one of the brightest radar targets there is: all of its reflection goes straight back. A metasurface can send that energy somewhere harmless instead. Each unit cell reflects with its own phase, so the plate acts as a passive phased aperture (lyceanem.holography). This example works through the three steps:">

.. only:: html

  .. image:: /auto_examples/images/thumb/sphx_glr_13_holographic_metasurface_thumb.png
    :alt:

  :doc:`/auto_examples/13_holographic_metasurface`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Holographic Beamforming: a Metasurface that Sends the Specular Return Elsewhere</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="Every scattering surface carries a material. A mesh with none is a perfect conductor, which is the default and the fastest path. Three more are available, per surface or per triangle, in every model with scattering:">

.. only:: html

  .. image:: /auto_examples/images/thumb/sphx_glr_12_surface_materials_thumb.png
    :alt:

  :doc:`/auto_examples/12_surface_materials`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Surface Materials: Conductor, Impedance, Tensor Impedance and Layer Stacks</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="A real surface cannot set any reflection it likes. A digital metasurface has a few phase states per cell, often over less than a full circle, and sometimes two or three amplitude levels. Rounding every cell of an ideal design to its nearest state (lyceanem.select_metatoms) keeps the main beam, but the rounding errors of the cells add up in the sidelobes and fill in any null the design placed.">

.. only:: html

  .. image:: /auto_examples/images/thumb/sphx_glr_15_quantised_weights_thumb.png
    :alt:

  :doc:`/auto_examples/15_quantised_weights`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Quantised Weights: Keeping a Null with a Few Bits</div>
    </div>


.. thumbnail-parent-div-close

.. raw:: html

    </div>


.. toctree::
   :hidden:

   /auto_examples/01_aperture_projection
   /auto_examples/02_coherently_polarised_array
   /auto_examples/05_array_beamforming
   /auto_examples/06_farfield_polarisation
   /auto_examples/07_aperture_farfield_polarisation
   /auto_examples/09_monostatic_rcs
   /auto_examples/10_space_to_ground_link
   /auto_examples/03_frequency_domain_channel_modelling
   /auto_examples/16_propagation_media
   /auto_examples/04_time_domain_channel_modelling
   /auto_examples/11_edges_creeping_and_cell_materials
   /auto_examples/14_optimise_metasurface
   /auto_examples/08_array_validation
   /auto_examples/13_holographic_metasurface
   /auto_examples/12_surface_materials
   /auto_examples/15_quantised_weights


.. only:: html

  .. container:: sphx-glr-footer sphx-glr-footer-gallery

    .. container:: sphx-glr-download sphx-glr-download-python

      :download:`Download all examples in Python source code: auto_examples_python.zip </auto_examples/auto_examples_python.zip>`

    .. container:: sphx-glr-download sphx-glr-download-jupyter

      :download:`Download all examples in Jupyter notebooks: auto_examples_jupyter.zip </auto_examples/auto_examples_jupyter.zip>`


.. only:: html

 .. rst-class:: sphx-glr-signature

    `Gallery generated by Sphinx-Gallery <https://sphinx-gallery.github.io>`_
