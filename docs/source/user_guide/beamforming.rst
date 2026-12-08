Beamforming
===========

:mod:`lyceanem.beamforming` works on :class:`~lyceanem.ElementPatterns`, so
one model run serves every beam.

.. code-block:: python

   from lyceanem import beamforming

   elements = lem.element_farfields(antenna, excitation=exc, grid=grid, frequency=f)

   w = beamforming.wavefront_weights(elements.positions, (30, 10), wavelength=wl)
   w = beamforming.egc_weights(elements, (30, 10), component="theta")
   beam = elements.beamform(w)

   dmap = beamforming.maximum_directivity_map(elements)
   dmap.steering_efficiency(threshold_db=3)

Weights
-------

Wavefront (true time delay)
    :math:`w_i = e^{-jk\hat{s}\cdot\mathbf{r}_i}`. Adds every element in
    phase along :math:`\hat{s}` if the elements are identical and point the
    same way [AT §6.3; Mailloux 2017]. On a conformal array or a platform
    that shadows part of the aperture it is not the best choice.
Equal-gain combining
    :math:`w_i = e^{-j\arg E_{c,i}(\hat{s})}`: each element's own phase
    towards the target in component c, so orientation, shadowing and
    scattering are accounted for [Brennan 1959].
Your own
    Any complex vector; ``beamform`` applies it.

Maximum directivity map
-----------------------

For every direction of the grid, the best directivity any of the listed
weightings achieves in that direction:

.. math::
   D_c(\hat{s}) = \frac{4\pi\,|\sum_i w_i E_{c,i}(\hat{s})|^2}
   {2\,\mathrm{Re}(\eta)\,\mathbf{w}^H C\,\mathbf{w}},

with :math:`C` the Gram matrix of the element patterns
(:meth:`~lyceanem.ElementPatterns.gram`). Using :math:`C` for the radiated power means
no beam is formed on the grid, so the whole map costs a few matrix
products. LyceanEM 0.1's ``MaximumDirectivityMap`` formed every beam.

Steering efficiency
-------------------

``DirectivityMap.steering_efficiency(threshold_db)`` is the percentage of
the sphere where the map is within ``threshold_db`` of its peak, weighted by
solid angle (:math:`\cos(\mathrm{el})\,d\mathrm{el}\,d\mathrm{az}`).
LyceanEM 0.1 gave every grid point the same weight
:math:`d\mathrm{el}\,d\mathrm{az}`, which over-weights the poles, so values
from the two differ.

:ref:`sphx_glr_auto_examples_05_array_beamforming.py` draws the map for
the conformal array on the UAV with ``dmap.plot()``.
