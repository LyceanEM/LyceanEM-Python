The propagator
==============

Every model is built from one operation: the fields at observers from
electric and magnetic currents on a set of samples.

Equivalent currents
-------------------

By the surface equivalence principle, fields outside a closed surface are
those of the currents :math:`\mathbf{J} = \hat{n}\times\mathbf{H}` and
:math:`\mathbf{M} = \mathbf{E}\times\hat{n}` on it, radiating in the
background medium [AEE §7.8; Harrington ch. 3]. LyceanEM samples each
surface (an aperture, or the lit side of a scatterer) with points carrying
these currents times their area.

Point-current fields
--------------------

A point electric current :math:`\mathbf{J}A` and a point magnetic current
:math:`\mathbf{M}A` at distance :math:`R` along :math:`\hat{R}` give, in a
medium with propagation constant :math:`\gamma` and impedance :math:`\eta`
[AEE §6.2-6.6; Tai 1994]:

.. math::
   \mathbf{E} &= -\gamma\eta\,G\,[a\,\mathbf{J} - b\,(\mathbf{J}\cdot\hat{R})\hat{R}]
                 + \gamma\,c\,G\,(\hat{R}\times\mathbf{M}) \\
   \mathbf{H} &= -\frac{\gamma}{\eta}\,G\,[a\,\mathbf{M} - b\,(\mathbf{M}\cdot\hat{R})\hat{R}]
                 - \gamma\,c\,G\,(\hat{R}\times\mathbf{J})

with :math:`G = A\,e^{-\gamma R}/(4\pi R)`, :math:`x = \gamma R` and

.. math::
   a = 1 + \frac{1}{x} + \frac{1}{x^2}, \qquad
   b = 1 + \frac{3}{x} + \frac{3}{x^2}, \qquad
   c = 1 + \frac{1}{x}.

In a lossless medium :math:`\gamma = jk` and :math:`\gamma\eta = j\omega\mu`.
The terms in :math:`1/x^2`, :math:`1/x` and 1 are the near-field, induction
and radiation fields; they reduce to the infinitesimal-dipole fields of
[AT §4.2]. Keeping all of them makes the propagator valid from a fraction of
a wavelength to any range, so the same kernel serves coupling between
nearby antennas, surface-to-surface bounces and links of thousands of
kilometres. The magnetic-current terms follow from the electric ones by
duality [AEE §7.2].

The radiation integral
----------------------

The field at an observer is the sum over samples :math:`s` with area
:math:`A_s`,

.. math::
   \mathbf{E}(\mathbf{r}) = \sum_s v_s(\mathbf{r})\,
   \mathbf{E}_{pt}(\mathbf{J}_s A_s, \mathbf{M}_s A_s; \mathbf{r} - \mathbf{r}_s),

the midpoint (centroid) quadrature of the Stratton-Chu integral
[Stratton & Chu 1939; Dunavant 1985], with :math:`v_s` the visibility
(:doc:`visibility`). With :math:`\mathbf{J} = 0` and
:math:`\mathbf{M} = 2\mathbf{E}\times\hat{n}` it is Smythe's vector form of
the first-kind Rayleigh-Sommerfeld integral [Smythe 1947; Jackson §10.7],
the formulation LyceanEM 0.1 adapted. Obliquity factors come from the
currents and the dyadic terms, not from a receiver normal.

There is no far-field or Fresnel approximation anywhere in the propagator.
Its accuracy is set by sampling (:doc:`numerics`): the centroid rule's
error falls as the square of the sample spacing.

What is not included
--------------------

* Self and near-singular terms (an observer within a sample's own cell) are
  not integrated analytically; the facing tests exclude coplanar pairs
  instead [Wilton et al. 1984; Graglia 1993 for the analytic treatment].
* Mutual coupling between aperture elements is not modelled: each element
  radiates its own aperture field [Pozar 1994 for embedded patterns]. Use
  measured or full-wave embedded patterns through
  :class:`~lyceanem.PerPoint` where coupling matters.
