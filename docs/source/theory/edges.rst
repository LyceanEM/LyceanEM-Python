Edge currents
=============

Physical optics integrates the uniform current
:math:`\mathbf{J} = 2\hat{n}\times\mathbf{H}_{inc}` up to the edge of every
lit face. The true current near an edge also has a non-uniform ("fringe")
part, and without it the edge-diffracted field is wrong: nulls that are too
deep, sidelobes off by several dB, nothing in the shadow of an edge. The
physical theory of diffraction adds the field of the fringe current
[Ufimtsev 2014]. LyceanEM adds it as equivalent edge currents along the
edges [Michaeli 1984; Michaeli 1986a]:

.. math::
   \text{field} = \text{PO surface integral} + \text{fringe field of the edges},

with no double counting, because the fringe current is the exact current of
the local wedge minus its physical-optics part.

Edge currents are off by default. Switch them on per call or per solver::

    rcs = lem.monostatic_rcs(target, az_deg=az, el_deg=0.0, frequency=10e9,
                             physics=lem.Physics(edges=True))

They work in every model that has scattering (``scattering >= 1``),
including the time domain.

Which edges
-----------

Each triangle mesh is welded and every mesh edge is classified by the angle
between its two faces (``lyceanem.core.topology.edge_table``):

* an edge with one triangle is an open boundary and is treated as a
  half-plane (exterior angle :math:`N\pi` with :math:`N = 2`);
* an interior edge whose faces turn by more than
  ``Physics.edge_turn_deg`` (20 degrees) the convex way is a wedge with
  :math:`1 < N < 2`;
* smooth facetted surfaces stay below the threshold and get no edges;
* concave creases are left to iterative physical optics, which already
  carries the reflections between their faces.

Scattering surfaces are merged before this step, so two parts that share a
seam do not show a false open edge. Only edges whose triangles are all
perfect conductors are kept. Each edge is cut into segments no longer than
:math:`\lambda` / ``Physics.samples_per_wavelength`` with one sample at each
mid-point (midpoint rule, as for the surface samples [Dunavant 1985]).

The fringe current moment
-------------------------

The canonical problem is a perfectly conducting wedge with edge tangent
:math:`\hat{t}`, lit by a plane wave travelling along :math:`\hat{s}'` at
angle :math:`\beta'` to the edge, with edge-parallel fields
:math:`E_t`, :math:`H_t` [AEE §13.3; Keller 1962]. Each face has its own
frame: :math:`\hat{x}_f` in the face pointing away from the edge, outward
normal :math:`\hat{n}_f`, and the source at azimuth :math:`\phi'`.
Michaeli's strip of current runs from the edge along the diffracted ray that
grazes the face, :math:`\hat{d} = \sin\beta'\,\hat{x}_f + \cos\beta'\,\hat{t}_f`
[Michaeli 1986a]. Integrating exact minus PO current along it gives the
fringe moment per unit length of edge, a vector in the face,

.. math::
   \mathbf{V}_f &= V_x\,\hat{x}_f + V_z\,\hat{t}_f, \\
   V_x &= \frac{j}{k\sin\beta'}\,H_t\,P_h, \qquad
   V_z = \frac{j}{k\sin^2\beta'}\Big[\frac{E_t}{\eta}\,P_s
          + \cos\beta'\,H_t\,\big(\mu P_h - \tfrac{2}{N} + 2U\big)\Big],

with two real functions of the geometry alone,

.. math::
   P_s &= 2\,[G(x-\phi') - G(x+\phi')], \qquad
   P_h = \frac{2\,[G(x-\phi') + G(x+\phi')]}{\sin x}, \\
   G(y) &= \frac{1}{2N}\cot\frac{y}{2N} - \frac{U}{2}\cot\frac{y}{2},
   \qquad \cos x = -\mu, \qquad
   \mu = \frac{\hat{s}\cdot\hat{d} - \cos^2\beta'}{\sin^2\beta'} .

:math:`\hat{s}` is the observation direction and :math:`U = 1` on a lit
face (the PO term, removed) and 0 on a shadowed one. The lit test is the one
the surface kernels use, so the fringe is exactly the complement of what
they integrate. The closed form comes from the Sommerfeld–Macdonald
representation of the wedge current [Sommerfeld 1896]; with :math:`U = 0`
and Michaeli's 1984 strip variable it reproduces his total-current
equivalent edge currents, eq. (31) of [Michaeli 1984]. The moment radiates
as a current element,
:math:`\mathbf{E} = -\gamma\eta\,G_0\,(\mathbf{V} - (\mathbf{V}\cdot\hat{R})\hat{R})\,dl`
with :math:`G_0 = e^{-\gamma R}/4\pi R` [AEE §6.6-6.7], which equals the
field of Michaeli's electric and magnetic line currents.

The incidence direction at each edge sample comes from the Poynting vector
of the field the sources put there, as for impedance surfaces, so near-field
illumination needs no source direction. Because that direction is taken
from the total field of each batch, the edge term of an array is close to,
but not exactly, the sum of the edge terms of its elements.

:math:`P_s` and :math:`P_h` have removable singularities at the shadow and
reflection boundaries and on the cone :math:`\mu = -1`. They are evaluated
in one of three algebraically identical forms chosen per sample (a product
form, a Laurent series with Bernoulli coefficients [DLMF 4.19.6] and its
binomial expansion), so single precision stays within about 1e-5 of double
precision there.

Kernels
-------

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Kernel (``lyceanem.core.edges``)
     - Use
   * - ``edge_monostatic``
     - Plane-wave RCS: incidence, fringe functions and radiation in one
       launch, shared by both polarisations.
   * - ``edge_incidence``
     - Incidence data at the edges from the fields of any source
       (``kernels.hop``, shadow rays included); every frequency of a sweep.
   * - ``edge_hop``
     - Fringe fields at observer points: exact distances, ray tests, batch
       tiles and long-path frames, as ``kernels.hop``.
   * - ``edge_far_field``
     - Fringe far-field vectors per direction, as ``kernels.far_field``.

Edge samples scale with perimeter, not area. A pair costs about six surface
pairs, so on a body a few wavelengths across the edges add a few percent to
a run.

Accuracy
--------

``tests/validate_physics.py``, NumPy engine:

.. list-table::
   :header-rows: 1
   :widths: 58 21 21

   * - Check
     - PO alone
     - PO + edges
   * - 3 x 10 wavelength plate against a 2-D moment method x
       :math:`2L^2/\lambda`, 0-86 degrees [Peterson et al. 1998]
     - nulls (> 20 dB)
     - 0.20 dB max
   * - The same plate, H along the edges, against the exact (dual) strip
       solution: first-order limit, see below
     - nulls; 12 dB mean to 60 degrees
     - 3.4 dB max to 30 degrees, 4.9 dB to 60 degrees (1.7 dB mean), wrong
       towards grazing
   * - 3 x 3 x 12 wavelength square cylinder (90-degree wedges) against the
       same method, 0-45 degrees
     - 10.7 dB max
     - 0.32 dB max
   * - Stable evaluation against the defining cotangent formula, 20,000
       random wedges
     -
     - 1.4e-12
   * - Point and far-field kernels against the plane-wave kernel, source
       400 m away
     -
     - 6.6e-4

The closed form itself was checked on the prototype against the exact
half-plane fringe current, Keller's wedge coefficients and Michaeli's
printed eq. (31) (1e-11 to 1e-12); the fringe functions are unchanged since.

Limits
------

* First order: source to edge to observer. Edge-to-edge (multiple)
  diffraction is missing. For E along the edges it is negligible (0.2 dB on
  a 3-wavelength plate). For H along the edges the wave diffracted at one
  edge crosses the plate to the other with little loss, and first order is
  good near broadside only: on the 3 x 10 wavelength plate the error against
  the exact solution is 3.4 dB within 30 degrees, 4.9 dB within 60 degrees
  and unbounded at grazing, where the exact return vanishes [Ufimtsev 2014
  ch. 5-6; Michaeli 1987]. Closed bodies with wedges are less affected.
  Edges are lit by the sources only, and their field does not excite other
  surfaces.
* Perfectly conducting wedges only. Edges that border a coated triangle
  (impedance, tensor impedance or layer stack) get no edge currents and a
  :class:`~lyceanem.errors.PhysicsWarning` counts them. A blend of the
  conducting and magnetic-wall fringe currents weighted by the face
  reflection coefficients (the equivalent of the heuristic coefficients of
  [Luebbers 1984]) was tried against the exact two-sided impedance strip
  and rejected: it tends to the conducting result near grazing for every
  impedance, 1.4 dB off at 20 ohms and 4 to 10 dB off at 100 to 377 ohms.
  Coated wedges need the Maliuzhinets solution [Senior & Volakis 1995
  ch. 4], which is not implemented. Without an edge term, impedance plates
  read 3 to 7 dB low in mean power 30-60 degrees off broadside.
* No concave wedges, no corner (vertex) diffraction; curved edges are
  straight segments, so their radius of curvature must be large against the
  wavelength.
* The field is capped near the Ufimtsev singularity (glancing incidence
  along a face, observation along its continuation) and near incidence
  along the edge.
