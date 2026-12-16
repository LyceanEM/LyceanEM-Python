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

Impedance per triangle
----------------------

:class:`~lyceanem.CellImpedance` gives every triangle of a mesh its own
surface impedance. Each sample is treated exactly as above with its own
:math:`Z_s`; the values are uploaded with the samples and gathered inside
the fused kernels, so a mesh with thousands of different cells costs the
same as a uniform one. A triangle with :math:`Z_s = 0` gets the PEC
operator :math:`2\hat{n}\times\mathbf{H}` itself, not the impedance
operator at zero impedance: the two agree for a locally plane wave, but the
PEC form needs no incidence direction and so stays exact under near-field
illumination.

The line between cells of different impedance is a discontinuity that
diffracts. That contribution is not modelled; where it matters, the
impedance should vary over several samples.

Tensor impedance and layer stacks
---------------------------------

The same local plane-wave model carries two more general surfaces; both use
one operator (``physics.general_currents``) that also holds PEC samples, so
a mesh can mix all of them.

*Tensor impedance* (:class:`~lyceanem.TensorImpedance`):
:math:`\mathbf{E}_t = \mathbf{Z}\,\mathbf{J}` with a 2 x 2 matrix in a
tangent basis fixed to the surface [Senior & Volakis 1995 §2; Hoppe &
Rahmat-Samii 1995]. The incident wave is a source :math:`2\mathbf{E}_{inc}`
of internal impedance :math:`\mathbf{Z}_w = \mathrm{diag}(\eta\cos\theta,
\eta/\cos\theta)` in the (TM, TE) frame, loaded by :math:`\mathbf{Z}`
rotated into that frame:

.. math::
   \mathbf{J} = 2(\mathbf{Z} + \mathbf{Z}_w)^{-1}\mathbf{E}_{inc}, \qquad
   \mathbf{E}_t = \mathbf{Z}\mathbf{J}, \qquad
   \mathbf{M} = \mathbf{E}_t\times\hat{n},

so the reflection matrix of tangential E is
:math:`(\mathbf{Z}-\mathbf{Z}_w)(\mathbf{Z}+\mathbf{Z}_w)^{-1}` and the
off-diagonal terms couple TE and TM.

*Layer stack* (:class:`~lyceanem.LayerStack`): each layer is a TE or TM
transmission-line section with :math:`k_z/k = \sqrt{n^2-\sin^2\theta}`,
and the reflection coefficient of tangential E is carried outwards from the
backing, through resistive sheets where present [Chew ch. 2; Orfanidis
ch. 6-7]. It is tabulated in :math:`\cos\theta` (257 points, linear
interpolation; 5e-6 in the checks below) for each frequency of the run, and read
per sample: :math:`\mathbf{J} = (1-\Gamma)\mathbf{E}_{inc}/Z_w`,
:math:`\mathbf{E}_t = (1+\Gamma)\mathbf{E}_{inc}` per polarisation. A time-domain
run uses the table of each frequency bin. Validity: laterally uniform
layers, radii of curvature large against the thickness and wavelength;
transmission through the stack is not modelled.

Checks (``tests/validate_physics.py``): the recursion gives the Fresnel
coefficients of a half-space (1e-16) and the earlier prototype's absorber
table; plates reproduce :math:`-\Gamma_{TE}`, :math:`-\Gamma_{TM}` of three
stacks at 30-60 degrees (5e-6) and the tensor reflection matrix for any axis
and plane of incidence (2e-13); a mesh with PEC, stack and tensor cells
equals its three parts run separately (1e-15, plane wave and near field);
3 x 10 wavelength impedance plates agree with an exact 2-D solution of the
two-sided impedance strip to 0.3 dB over the main lobe and 1.3 dB on the
first sidelobe. Beyond that the edges of the plate matter, and coated edges
have no edge term (:doc:`edges`).

Metatoms as equivalent impedances
---------------------------------

A unit cell characterised by its reflection of tangential E, R (2 x 2),
is realised with the tensor operator above by inverting
:math:`R = (\mathbf{Z}-\mathbf{Z}_w)(\mathbf{Z}+\mathbf{Z}_w)^{-1}` at the
cell's design angle and plane of incidence, in power-normalised (Cayley)
form: :math:`S = \mathbf{Z}_w^{-1/2}R\,\mathbf{Z}_w^{1/2}`,
:math:`\mathbf{z} = (I-S)^{-1}(I+S)`,
:math:`\mathbf{Z} = \mathbf{Z}_w^{1/2}\mathbf{z}\,\mathbf{Z}_w^{1/2}`.
The cell then reflects exactly R under its design illumination, and its
impedance is passive exactly when :math:`\|S\| \le 1`
(:func:`lyceanem.holography.equivalent_impedance`; see
:doc:`/user_guide/holography`).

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
underestimated [Ufimtsev 2014]. ``Physics(edges=True)`` adds first-order
edge diffraction as equivalent edge currents (:doc:`edges`), and
``Physics(creeping=True)`` the transition and creeping-wave currents of
smooth convex bodies (:doc:`creeping`).

:ref:`sphx_glr_auto_examples_09_monostatic_rcs.py` compares one and two
bounces on a dihedral with the geometrical-optics level on the bisector.
