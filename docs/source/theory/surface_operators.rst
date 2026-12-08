Surface operators
=================

A scattering surface turns the field that reaches it into currents. Each
operator is a local tangent-plane model: every sample responds as if it were
part of an infinite plane under the local incident wave.

Perfect conductor
-----------------

Physical optics on the lit side [AEE §7.10-7.11; Knott et al.]:

.. math::
   \mathbf{J} = 2\,\hat{n}\times\mathbf{H}_{inc}, \qquad \mathbf{M} = 0,

and no current where the sample does not face the source or is shadowed.
The factor 2 is the tangential magnetic field at an infinite conducting
plane (incident plus reflected).

Impedance surface
-----------------

A Leontovich boundary :math:`\mathbf{E}_t = Z_s\,\mathbf{H}_t\times\hat{n}`
[Senior & Volakis 1995; AEE §14.2], with equivalent currents
:math:`\mathbf{J} = \hat{n}\times\mathbf{H}` and
:math:`\mathbf{M} = Z_s(\mathbf{J}\times\hat{n})`. The incident field splits
into TM and TE parts relative to the plane of incidence, each a
transmission line of transverse impedance
:math:`Z_{TM} = \eta\cos\theta` or :math:`Z_{TE} = \eta/\cos\theta` loaded
by :math:`Z_s` [AEE §5.3-5.4; Orfanidis ch. 7]:

.. math::
   J_p = \frac{2E_p}{Z_s + \eta\cos\theta}, \qquad
   J_s = \frac{2E_s}{Z_s + \eta/\cos\theta}.

:math:`Z_s = 0` recovers the conductor. The angle :math:`\theta` comes from
the local Poynting vector, so near-field illumination and later bounces need
no source direction. Validity: the Leontovich condition holds for high
index or high loss, with curvature radii much larger than the internal
wavelength [Senior & Volakis 1995].

Iterative physical optics
-------------------------

With ``scattering = N``, order 1 comes from the sources, and order
:math:`n+1` from the field radiated by order :math:`n`:

.. math::
   (\mathbf{J}, \mathbf{M})^{(n+1)} = \mathcal{L}\big[\mathbf{E}^{(n)}, \mathbf{H}^{(n)}\big],

and the observers see the sum of all orders [Obelleiro et al. 1995]. Each
order is one Jacobi sweep of the physical-optics operator without the
incident term, so the series is that operator's Neumann series truncated at
N terms. It converges for open, non-resonant geometries; deep cavities may
need more orders than three or a different method.

Accuracy
--------

On a dihedral corner reflector with 4-wavelength faces, two orders give
5.8 dBsm on the bisector against 7.6 dBsm from geometrical optics
(example 9). The difference is physical: at this size the first bounce's
field is truncated by the plate edges, which physical optics keeps and
geometrical optics drops; the two converge as the plates grow
[Griesser & Balanis 1987]. Physical optics has no edge diffraction, so
fields deep in shadow regions and far from specular directions are
underestimated [Ufimtsev 2014]; equivalent edge currents [Michaeli 1984]
are planned.

:ref:`sphx_glr_auto_examples_09_monostatic_rcs.py` compares one and two
bounces on a dihedral with the geometrical-optics level on the bisector.
