Creeping waves
==============

Physical optics puts :math:`\mathbf{J} = 2\hat{n}\times\mathbf{H}_{inc}` on
the lit side of a body and nothing in its shadow, with a jump at the shadow
boundary. On a smooth convex body the true current changes continuously
across the boundary, in a band about one Fock length wide, and continues
into the shadow as creeping waves: surface rays that leave the shadow
boundary tangentially, follow geodesics and shed energy as they go
[Fock 1965; Keller & Levy 1959]. Their return adds the familiar ripple to
the radar cross section of spheres, cylinders and rounded bodies.

``Physics(creeping=True)`` replaces the physical-optics current on the
smooth convex, perfectly conducting parts of any triangle mesh by the Fock
current, in every model that has scattering::

    ball = lem.mesh.sphere(0.1, spacing=0.003)
    rcs = lem.monostatic_rcs(ball, az_deg=0.0, el_deg=0.0, frequency=10e9,
                             physics=lem.Physics(creeping=True))
    behind = lem.scattering(antenna, sinks, excitation=lem.Uniform((0, 1, 0)), frequency=10e9,
                            environment=lem.Environment(scatterers=[ball]), scattering=1,
                            physics=lem.Physics(creeping=True))

It is off by default, and everything that is not smooth and convex (flat
faces, sharp edges, concave regions, impedance cells) keeps its
physical-optics current exactly.

The current
-----------

A plane wave travelling along :math:`\hat{k}` with polarisation
:math:`\hat{e}` grazes the body at a point :math:`Q_1` of the shadow
boundary, where the normal is :math:`\hat{n}_1` and
:math:`\hat{b}_1 = \hat{k}\times\hat{n}_1`. The surface ray that starts
there has, at arc length :math:`s`, tangent :math:`\hat{t}`, binormal
:math:`\hat{b} = \hat{t}\times\hat{n}`, normal curvature
:math:`1/\rho_g` along :math:`\hat{t}`, :math:`m = (k\rho_g/2)^{1/3}` and
Fock parameter :math:`\xi = \int_0^s m/\rho_g\,ds'`. Its surface current is
[Pathak et al. 1980; Pathak et al. 1981]

.. math::
   \mathbf{J} = A\,D\,\frac{e^{-jk(\hat{k}\cdot Q_1 + s)}}{\eta}
   \Big[(\hat{e}\cdot\hat{n}_1)\,g(\xi)\,\hat{t}
        - \frac{j}{m}\,(\hat{e}\cdot\hat{b}_1)\,f(\xi)\,(\hat{b} + T\,\hat{t})\Big],

with the hard and soft Fock functions

.. math::
   g(\xi) = \frac{1}{\sqrt{\pi}}\int_\Gamma \frac{e^{-j\xi t}}{w_2'(t)}\,dt,
   \qquad
   f(\xi) = \frac{1}{\sqrt{\pi}}\int_\Gamma \frac{e^{-j\xi t}}{w_2(t)}\,dt,
   \qquad w_2 = \sqrt{\pi}\,(\mathrm{Bi} - j\,\mathrm{Ai})

[Fock 1965; Logan & Yee 1962; DLMF §9.2]. In the shadow they decay as
residue series; the first hard mode loses 0.88 nepers per unit
:math:`\xi`. The other factors are:

* :math:`D = |W(0)/W(s)|^{1/2}`, the spreading of the ray tube of width
  :math:`W`, times :math:`+j` for each caustic passed;
* :math:`A = (\rho_g(Q_1)/\rho_g(Q))^{1/6}`, the change of a creeping
  mode's surface amplitude when the curvature changes along the ray
  [Keller & Levy 1959];
* :math:`T = -(\hat{t}\cdot S\hat{b})/(\hat{t}\cdot S\hat{t})`, the torsion
  factor, with :math:`S` the shape operator. It is zero on a sphere; on a
  cylinder's helices it turns the soft current along the axis, as the exact
  solution requires.

On the lit side the same ray, continued back from :math:`Q_1`, supplies the
frame for the lit-side Fock form with :math:`\xi = m\,(\hat{k}\cdot\hat{n}) < 0`
and the incident phase:

.. math::
   \mathbf{J} = \frac{e^{-jk\hat{k}\cdot Q}}{\eta}
   \Big[(\hat{e}\cdot\hat{n}_1)\,\hat{g}(\xi)\,(\hat{n}\times\hat{b}_1)
        - \frac{j}{m}\,(\hat{e}\cdot\hat{b}_1)\,\hat{f}(\xi)\,(\hat{b} + T\,\hat{t})\Big],
   \qquad \hat{g} = g\,e^{-j\xi^3/3},\ \hat{f} = f\,e^{-j\xi^3/3}.

It meets the ray form at :math:`\xi = 0` and tends to physical optics as
:math:`\xi\to-\infty`. Between :math:`\xi = -4` and :math:`-5` it is blended
into :math:`2\hat{n}\times\mathbf{H}_{inc}`, and below that nothing changes.

Surface rays on a mesh
----------------------

``lyceanem.core.creeping.MeshBody`` prepares a mesh once:

* edge classes (as for :doc:`edges`): sharp edges, open boundaries and
  concave creases bound the smooth patches, and rays stop there;
* corner normals, the angle-weighted mean of the face normals around a
  vertex within each smooth fan [Thuermer & Wuethrich 1998; Max 1999];
* the shape operator of every face by least squares from the change of the
  corner normals along its edges [Rusinkiewicz 2004], smoothed over
  neighbouring faces. Its eigenvalues are the principal curvatures; faces
  with both non-negative and one positive are convex.

For each look the shadow boundary is the zero line of
:math:`\hat{n}\cdot\hat{k}` (interpolated from the corner normals) inside
the convex faces. Rays start on it, several per mesh edge, and march as
straightest geodesics: straight across a face, unfolded about the shared
edge into the next [Polthier & Schmies 1998]. Face by face, in closed form,
each ray integrates

.. math::
   \xi' = (k/2)^{1/3}\kappa^{2/3}, \qquad W'' + K\,W = 0,\quad W(0) = 1,\ W'(0) = 0,

the second being the Jacobi equation for the ray-tube width with Gaussian
curvature :math:`K` [do Carmo 1976 §5.5]. Neighbouring rays leave the shadow
boundary parallel, hence :math:`W'(0) = 0`; a sign change of :math:`W` is a
caustic. Taking :math:`W` from this equation, not from the spacing of the
traced rays, keeps the amplitude free of the bunching that facets cause.

Every segment of a ray inside a face gives one estimate of the current at
the face's sample point. Estimates from rays of the same family are
averaged; families are summed. Two rays belong to different families when
they were launched on opposite sides of the body (over the rear pole of a
sphere, from the two shadow lines of a cylinder) or differ by a caustic.

The field of an antenna
-----------------------

None of this needs a plane wave. With an antenna as the source the solver
computes, by three hops of the ordinary propagator, the incident field of
each excitation at the faces in free space, the shadowed field at the faces
and the shadowed field at the launch points. Then

* the direction of travel :math:`\hat{s}` at each face is that of the
  Poynting vector, and the shadow boundary is the zero line of
  :math:`\hat{n}\cdot\hat{s}`;
* the launch amplitudes are :math:`\eta\,\mathbf{H}\cdot\hat{b}_1` (hard) and
  :math:`\mathbf{E}\cdot\hat{b}_1` (soft) of the actual field, with its
  phase, amplitude and polarisation;
* the rays of a source at distance :math:`d` diverge as they arrive:
  :math:`W'(0) = 1/d` [Keller & Levy 1959]. An extended aperture is given
  its current-weighted centre for this one purpose.

One dominant local wave is assumed, as for impedance surfaces and edge
currents. Each batch has its own shadow boundary, so there is one trace per
excitation, per element (:func:`~lyceanem.coupling`,
:func:`~lyceanem.element_farfields`) and per frequency of a time-domain run.

Radiation and shadows
---------------------

The scattered field is the free-space radiation of the current on the whole
closed surface [AEE §7.8], so the shadow-side currents radiate too; that is
where the creeping return comes from. The faces that carry Fock currents
therefore follow surface equivalence instead of the ray rules of physical
optics:

* they radiate with no facing test, and freely through the body behind them
  (shadow rays are traced only in front of each face, against everything
  else in the scene);
* they do not block the direct path. The shadow behind a sphere is the
  field its lit-side current radiates forwards, plus the creeping waves, so
  the total field there is small and continuous, not zero with a sharp
  edge. The same forward radiation is the forward-scatter lobe of the
  bistatic RCS.

For :func:`~lyceanem.monostatic_rcs` this is the physical-optics result plus
the far field of the change of current. The ray tracing runs on the host in
double precision, vectorised over rays: about 0.8 s per look for 29,000
triangles.

Accuracy
--------

``tests/validate_physics.py``, NumPy engine:

.. list-table::
   :header-rows: 1
   :widths: 56 20 24

   * - Check
     - PO alone
     - PO + creeping
   * - Sphere mesh RCS against the Mie series, 25 sizes ka = 8-20
       [Bohren & Huffman 1983; AEE §11.8]
     - 1.08 dB max
     - 0.27 dB max (0.17 dB for ka >= 10)
   * - The same on a jittered and on a latitude-longitude mesh (also lit
       along its pole), ka = 14
     - 0.14 dB
     - 0.02 dB
   * - Cylinder mesh surface current against the exact series, k_t a = 10,
       incidence 90 and 60 degrees to the axis, down to -40 dB [AEE §11.5]
     - none in shadow
     - soft 0.55 dB, 3.6 deg; hard 1.03 dB, 5.7 deg
   * - Helical rays on a cylinder mesh: arc length, axial advance, Fock
       parameter
     -
     - within 0.3 %
   * - Fock functions: contour integral against the residue series
     -
     - 1.2e-14
   * - Bistatic RCS of sphere meshes against the Mie series, ka = 10 and
       16, both polarisations, bistatic angles 0-120 degrees
     - 6.1 dB, 4.8 dB max
     - 0.59 dB, 0.28 dB max
   * - The same in forward scatter (180 degrees)
     - no lobe
     - 0.17 dB, 0.10 dB
   * - Total field of a radial dipole at 3a from a sphere (ka = 12),
       observers at 2a, lit side, against the exact series
       [Harrington §6-9]
     - 0.60 dB
     - 0.21 dB (vector error -30 dB)
   * - The same in the geometric shadow, 131-160 degrees
     - no field
     - 0.50 dB (0.96 dB at 170 degrees, near the caustic)
   * - Source and observer 600 m away against the plane-wave result
     -
     - 1.2 %

Limits
------

* Perfectly conducting cells, first scattering order. Higher orders use
  the physical-optics currents.
* Bodies that carry Fock currents do not shadow each other's scattered
  field, and they shadow the direct field only through their own
  first-order radiation: two rounded bodies in line are not treated
  rigorously.
* An extended source has one effective centre for the divergence of its
  rays; the near-field check so far is the hard polarisation of a point
  source.
* Leading-order Fock theory: accurate from about ka = 8 upwards; the hard
  current deep in the shadow of a small body is up to 1 dB low.
* No uniform correction at caustics (the ray-tube width is floored there).
* Rays end at sharp edges, open boundaries and concave regions, where the
  surface is too flat (:math:`k\rho_g > 2000`) or too tightly curved
  (:math:`k\rho_g < 2`) along the ray, and after a second caustic.
  Diffraction of creeping waves at edges is not modelled.
* The amplitude factor :math:`A` is 1 on spheres and cylinders, so it has
  no exact check yet.
* In :func:`~lyceanem.monostatic_rcs` other objects shadow the incident
  path only; the other models also trace the return path in front of each
  face.
