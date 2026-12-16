Holographic surfaces: derivations
=================================

This page derives every formula :mod:`lyceanem.holography` uses and lists the
checks that hold each one. Conventions as everywhere: exp(+jωt); tangential
fields are 2-vectors in each triangle's (u, v) frame, v = n × u; a perfect
conductor reflects tangential E with −I.

1. The hologram rule
--------------------

A recording plate exposed to a reference wave R and an object wave O records
the intensity

.. math::
   |O + R|^2 = |O|^2 + |R|^2 + O R^* + O^* R .

Lit again by R, the term :math:`O R^*` reproduces :math:`O |R|^2`, the object
wave [Gabor 1948]. A surface that can set its local reflection directly needs
only that term, divided by the reference intensity:

.. math::
   \Gamma = \frac{O R^*}{|R|^2} = \frac{O}{R}, \qquad
   \Gamma R = O .

So the reflected field is exactly the object wave wherever R ≠ 0, and the
O* R term (the conjugate image) never arises. On an impedance surface this is
the rule of [Fong et al. 2010]; on a horn-fed reflector it is phase
compensation, arg Γ = arg O − arg R [Huang & Encinar 2008].

*Phase only.* A lossless surface has |Γ| = 1. The closest unit-modulus
reflection to O/R is :math:`\Gamma = e^{j(\arg O - \arg R)}`.

*Free amplitude.* With a taper T ≥ 0 the wanted reflected field is
κ T O, and passivity |Γ| ≤ 1 fixes the largest κ:
:math:`\kappa = \min_i |R_i| / (T_i |O_i|)`. The minimum is taken over cells
lit within ``dynamic_range_db`` of the peak, so a grazing edge cell does not
scale the whole design down; cells below that level are clipped to |Γ| = 1.

**Checks.** Normal incidence on z = 0 with a beam at 30°: Γ = exp(−jk sin30° x)
to 1e-10. Oblique incidence from r̂ to a beam along ŝ:
Γ = exp(−jk(ŝ + r̂)·x) to 1e-10 (``test_oblique_plane_wave_removes_the_reference_phase``).

2. Reference and object waves
-----------------------------

*Plane wave.* From direction r̂ (towards the source),
:math:`\mathbf{E} = E_0\hat{e}\,e^{\gamma\hat{r}\cdot\mathbf{x}}` and
:math:`\mathbf{H} = -\hat{r}\times\mathbf{E}/\eta`, so R is the wave's own phase,
:math:`R = E_0 e^{\gamma \hat{r}\cdot\mathbf{x}}`. Which cells it reaches is
decided by the engine's own plane-wave PO kernel (facing test and shadow ray),
so the lit region is identical to :func:`~lyceanem.multistatic_rcs`.

*Feed.* The engine gives E and H at every centroid, with blocking. A vector
field has no single phase, so R is its component along the dominant tangential
polarisation ĉ: the principal eigenvector of the area-weighted covariance

.. math::
   C = \sum_i A_i\, \mathbf{e}_i \mathbf{e}_i^H, \qquad R_i = \hat{c}^H \mathbf{e}_i .

This maximises :math:`\sum A_i |R_i|^2`, so R vanishes only where the feed's
co-polar field does. The global phase of ĉ is arbitrary, and so is the common
phase of every hologram.

*Object waves.* A beam leaving along ŝ is :math:`O = a e^{-jk\hat{s}\cdot\mathbf{x}}`,
since its far field :math:`\sum_i O_i e^{+jk\hat{r}\cdot\mathbf{x}_i}` adds in phase
at r̂ = ŝ. A focus at :math:`\mathbf{x}_f` is :math:`O = a e^{+jk|\mathbf{x}-\mathbf{x}_f|}`,
the conjugate of the wave the point radiates [Goubau & Schwering 1961]. Targets
superpose. With ``polarisation=None`` the object field keeps the incident
polarisation, :math:`\mathbf{o} = O\,\mathbf{e}/R`, so the design is a scalar Γ.
Otherwise :math:`\mathbf{o} = O\,P_t\hat{p}`.

**Checks.** The feed-fed weights equal spherical-wave compensation,
:math:`e^{-jk(\hat{s}\cdot\mathbf{x} - |\mathbf{x}-\mathbf{x}_{feed}|)}`, within 5° RMS.
The residual is the feed's own phase pattern. A focus designed this way puts
the physical-optics field maximum within λ/4 of the point.

3. Passivity at oblique incidence: the power norm
-------------------------------------------------

Split a tangential field into TM (along p, the tangential direction of travel)
and TE (along s = n × p). The power a local plane wave carries through the
surface is

.. math::
   P = \frac{|E_p|^2}{2\eta\cos\theta} + \frac{|E_s|^2\cos\theta}{2\eta}
     = \frac{1}{2\eta}\,\mathbf{x}^H W \mathbf{x},\qquad
   W = \frac{\hat{p}\hat{p}^T}{\cos\theta} + \cos\theta\,\hat{s}\hat{s}^T = \eta Z_w^{-1}.

The TM line follows from :math:`H_t = E/\eta` and :math:`E_t = E\cos\theta`,
the TE line from :math:`E_t = E` and :math:`H_t = E\cos\theta/\eta`
[AEE §5.3-5.4]. A reflection is passive when it never increases P. With
:math:`S = Z_w^{-1/2} R Z_w^{1/2}` that means :math:`\|S\| \le 1`, which is not
:math:`\|R\| \le 1` when R couples TE and TM. Example: converting TE to TM with
|E_p| = |E_s| multiplies the power by :math:`1/\cos^2\theta`.

So every normalisation uses this norm. Phase-only sets
:math:`|\mathbf{t}|_W = |\mathbf{e}|_W`. A polarisation-changing target uses
the reflection of least power norm that maps e to t:

.. math::
   \min \|S\|\ \text{s.t.}\ S\mathbf{e}' = \mathbf{t}'\ (\mathbf{e}' = Z_w^{-1/2}\mathbf{e},\
   \mathbf{t}' = Z_w^{-1/2}\mathbf{t})
   \;\Rightarrow\; S = \frac{\mathbf{t}'\mathbf{e}'^H}{|\mathbf{e}'|^2}
   \;\Rightarrow\; R = \frac{\mathbf{t}\,\mathbf{e}^H W}{\mathbf{e}^H W \mathbf{e}},
   \qquad \|S\| = \frac{|\mathbf{t}|_W}{|\mathbf{e}|_W}.

**Checks.** TE in, TM out at 40°: ‖S‖ = 1 to 1e-12, the impedance realises
it exactly, and the plate returns all of the H power as V
(``test_oblique_polarisation_conversion_is_passive_and_realisable``).

4. Equivalent impedance (Cayley form)
-------------------------------------

The engine's tensor operator (``physics.general_currents``) drives each cell
as a source 2E of internal impedance :math:`Z_w = \eta(\cos\theta\,\hat{p}\hat{p}^T +
\hat{s}\hat{s}^T/\cos\theta)` loaded by Z: :math:`J = 2(Z + Z_w)^{-1}E`,
:math:`E_t = ZJ`. Hence

.. math::
   E_t = 2Z(Z+Z_w)^{-1}E = (I + R)E,\qquad R = (Z - Z_w)(Z + Z_w)^{-1}.

Write :math:`Z = Z_w^{1/2} z Z_w^{1/2}`. Then
:math:`R = Z_w^{1/2}(z - I)(z + I)^{-1}Z_w^{-1/2}`, i.e.
:math:`S = (z-I)(z+I)^{-1}`, which inverts to

.. math::
   z = (I - S)^{-1}(I + S),\qquad Z = Z_w^{1/2} z Z_w^{1/2}.

(z − I and (z + I)⁻¹ commute, being functions of z, so the order does not
matter.) This is the Cayley transform, which maps ‖S‖ ≤ 1 one-to-one onto
z + z^H ⪰ 0. Since :math:`Z_w^{1/2}` is real symmetric in a lossless medium,
Z is passive exactly when S is. Two limits matter. R = −I gives S = −I and
Z = 0 exactly, which the engine treats as PEC. An eigenvalue of S at +1 (a
magnetic wall) makes I − S singular. There S is scaled by 0.9999, which
bounds the smallest singular value of I − S at 1e-4 and costs 0.0009 dB.

**Checks.** 200 random passive tensors at random angles and planes:
:math:`(Z - Z_w)(Z+Z_w)^{-1} = R` to 1e-10, every Z passes
:class:`~lyceanem.CellTensorImpedance`'s passivity check, and active inputs
come back with ‖S‖ ≤ 1. A plate of one atom (0.8∠73°) returns
:math:`S/S_{PEC} = -\Gamma` at 30° incidence in H and V to 1e-12, with no
cross-polarisation.

5. Choosing metatoms
--------------------

For cell i with incident e, target t, and atom k realising
:math:`\mathbf{F}_{ik} = R_k\mathbf{e}_i`, the field metric with a common factor α is

.. math::
   E_{ik}(\alpha) = A_i|\mathbf{F}_{ik} - \alpha\mathbf{t}_i|_W^2
   = a_{ik} - 2\,\mathrm{Re}(\alpha^* b_{ik}) + |\alpha|^2 c_i,

with :math:`a = A\,\mathbf{F}^H W\mathbf{F}`, :math:`b = A\,\mathbf{t}^H W\mathbf{F}`,
:math:`c = A\,\mathbf{t}^H W\mathbf{t}`. Sums over the triangles of a unit cell
keep the same form, so a cell is one (a, b, c) row and the choice per cell is
an argmin over k. For a fixed choice, the best α is :math:`\sum b / \sum c`.
Alternating the two never increases the total error, which is Lloyd's
algorithm [Lloyd 1982]; it starts from the best of 36 phases of α at the
library's largest amplitude. α is a global factor, so it changes neither the
pattern shape nor the beam direction. Unlit cells carry a 1e-9 weight of the
co-polar reflection metric, which settles ties deterministically.

*Fidelity.* :math:`\rho = |\sum A\,\mathbf{t}^HW\mathbf{F}|^2 / (\sum A\,\mathbf{t}^HW\mathbf{t}\sum A\,\mathbf{F}^HW\mathbf{F})`.
For phase-only quantisation with b bits the phase error δ is close to uniform
on ±π/2^b, so

.. math::
   \rho \approx |\mathrm{E}[e^{j\delta}]|^2 = \mathrm{sinc}^2(\pi/2^b) = 0.405,\ 0.811,\ 0.950
   \quad (b = 1, 2, 3).

**Checks.** 0.42, 0.82 and 0.95 per triangle (within 4 %). The chosen atom is
the brute-force nearest one for every metric. In the 8λ example, λ/3 cells cut
3-bit fidelity to 0.84: the phase turns by 77° per cell. The broadside return
left after redirecting is the zeroth Floquet order, the area mean of Γ. It is
−21.6 dB for the 1- and 2-bit layouts, whose state counts happen to give the
same mean, and it vanishes for the balanced 3-bit layout.

6. Least squares with nulls
---------------------------

Rows :math:`A_{ti}` are the far (or near) field component of target t from
cell i reflecting its own incident field, computed through the engine with
blocking. Weighted Tikhonov least squares has the row-space solution

.. math::
   \min_{\mathbf{w}} \sum_t c_t|(A\mathbf{w})_t - d_t|^2 + \lambda\|\mathbf{w}\|^2
   \;\Rightarrow\; \mathbf{w} = A^H(AA^H + \lambda C^{-1})^{-1}\mathbf{d},

by the push-through identity :math:`(A^HCA + \lambda I)A^H = A^HC(AA^H + \lambda C^{-1})`.
Only a T × T system is solved. Starting from the holographic weights, each
step applies the minimum-norm correction
:math:`\mathbf{w} \leftarrow \mathbf{w} + A^H(AA^H+\lambda C^{-1})^{-1}(\mathbf{d} - A\mathbf{w})`,
then the constraint (|w| = 1 for phase-only). Beam rows keep their magnitudes
but take the achieved phases, since only relative levels are asked for. This
is alternating projection in the manner of [Gerchberg & Saxton 1972].

**Checks.** A null on the largest sidelobe of a 3λ plate goes at least 20 dB
deeper, with the beam within 1 dB. On a 5λ plate, a −12.8 dB sidelobe drops
to −41 dB phase-only (beam −0.37 dB), or is cancelled exactly with free
amplitude (beam −2.1 dB).

7. The differentiable operator
------------------------------

Fix the geometry and the illumination. Every model's currents then depend on
the design only through :math:`\mathbf{x}_i = R_i\mathbf{e}_i`:

* aperture (Huygens): :math:`J = -\mathbf{x}/\eta`, :math:`M = \mathbf{x}\times\hat{n}`;
  magnetic: :math:`M = 2\mathbf{x}\times\hat{n}`; electric: :math:`J = -2\mathbf{x}/\eta`;
* physical optics on a tensor impedance, from section 4:
  :math:`J = 2(Z+Z_w)^{-1}\mathbf{e} = Z_w^{-1}(I - R)\mathbf{e}` (because
  :math:`I - R = 2Z_w(Z+Z_w)^{-1}`) and :math:`M = ((I+R)\mathbf{e})\times\hat{n}`, so

  .. math::
     J = Z_w^{-1}\mathbf{e} - Z_w^{-1}\mathbf{x},\qquad
     M = \mathbf{e}\times\hat{n} + \mathbf{x}\times\hat{n}.

In (u, v), :math:`\mathbf{x}\times\hat{n} = X\mathbf{x}` with X = [[0, 1], [−1, 0]]
(:math:`\hat{u}\times\hat{n} = -\hat{v}`, :math:`\hat{v}\times\hat{n} = \hat{u}`).
Radiation is linear in (J, M). If :math:`A^J_i, A^M_i` are the fields of unit
currents along u and v at cell i, then

.. math::
   \mathbf{F} = \mathbf{F}_0 + \sum_i G_i\,\mathbf{x}_i,\qquad
   G_i = A^J_i K^J_i + A^M_i K^M_i,\qquad
   \mathbf{F}_0 = \sum_i A^J_i \mathbf{J}^0_i + A^M_i \mathbf{M}^0_i,

with :math:`K^J = -Z_w^{-1}, K^M = X, \mathbf{J}^0 = Z_w^{-1}\mathbf{e}, \mathbf{M}^0 = X\mathbf{e}`
for physical optics, and :math:`K^J = -I/\eta`, K^M = X, F₀ = 0 for the Huygens
aperture. F₀ is the field of a matched surface (R = 0): the shadow and forward
scatter. At normal incidence its backscatter vanishes, because
:math:`\eta J^0 + M^0\times\hat{n} = \mathbf{e} - \mathbf{e} = 0`.

:math:`A^J, A^M` are computed once with the engine. A unit electric current
along u is an "electric" aperture point with E = −ηû/2 (J = −2E/η). A unit
magnetic current along u is a "magnetic" point with E = v̂/2
(M = 2E × n = v̂ × n = û), and along v, E = −û/2. Each runs through the
per-point far-field or near-field model, with the surface, the scene and the
feed blocking. So G carries the engine's propagator, phase reference, facing
rule and shadowing. The cost is four per-point runs; storage is
32·C·D·N bytes for C components, D outputs and N triangles.

**Checks.** The operator equals the engine's own models to machine
precision. Aperture and physical optics agree with ``scattered_pattern`` to
2e-16 to 6e-16, for an oblique plane wave (``multistatic_rcs``) and for a
feed (``farfield``, scattering = 1). At near-field points, both match
``lem.scattering`` to 1e-12. ``from_impedance`` with random passive tensors
equals ``multistatic_rcs`` of the same ``CellTensorImpedance`` surface to
1e-12. A different radar look, through ``scattering_operator``, equals
``monostatic_rcs`` to 1e-10.

8. Gradients
------------

The engine's fused kernels loop over sources with ``dr.while_loop``. Dr.Jit
differentiates such loops in forward mode with no hint, but in reverse mode
it needs an iteration bound (``max_iterations``); without one it raises
[Dr.Jit API: while_loop; Jakob et al. 2022]. The operator therefore keeps the kernels off the
differentiated path. Once :math:`\mathbf{F}_0` and G are constants, a design
is evaluated as

.. math::
   F_c(d) = F_{0,c}(d) + \sum_i \sum_{a\in\{u,v\}} G_{c,a}(d,i)\, x_a(i),

which is a gather of x over lanes (d, i), a complex multiply, and a block sum
over i. Gather (reverse: scatter-add), arithmetic and block reductions are
differentiable in both modes. No loop and no ray test is involved. Complex
values travel as (real, imag) pairs of Float, so the derivative of a real
loss L is the ordinary real gradient with respect to the real parameters.
For a complex linear map y = Ax this gives :math:`\bar{x} = A^H\bar{y}`, with
:math:`\bar{z} = \partial L/\partial\,\mathrm{Re}\,z + j\,\partial L/\partial\,\mathrm{Im}\,z`.

The parameterisations add only local, smooth maps:

* phase and amplitude: :math:`\Gamma = a(\cos\phi + j\sin\phi)`, so
  :math:`\partial\mathbf{x}/\partial\phi = j\Gamma\mathbf{e}`;
* impedance: explicit 2 × 2 complex inverse, :math:`R = (Z - Z_w)\,\mathrm{adj}(Z+Z_w)/\det(Z+Z_w)`;
* continuous library parameter: linear interpolation between neighbouring
  atoms. The index comes from the detached value, and the weight
  :math:`w = \mathrm{clip}(u - \lfloor u\rfloor, 0, 1)` carries the derivative.
  The gradient is the family's local slope, and zero outside the table;
* soft selection: :math:`p_k = \mathrm{softmax}(l_k/T)` with the per-cell
  maximum subtracted (detached, so it changes nothing),
  :math:`\mathbf{x} = \sum_k p_k R_k\mathbf{e}`. As T → 0 this tends to the
  hard choice, so the logits' argmax is the layout to round to.

Unit cells map parameters to triangles with one more gather, whose adjoint
sums a cell's triangle gradients.

**Checks** (``tests/test_holography_ad.py``). Every parameterisation, under
both models and in reverse mode, matches central finite differences to
1e-5 relative (typically 1e-9). Forward mode matches finite differences and
equals ⟨reverse gradient, v⟩ to 1e-9. Per-cell gradients equal the sums of
per-triangle gradients. A 150-step Adam run on 81 cell phases takes the
broadside return 15 dB or more below its start, with the beam within 1 dB.
After ``with_weights``, the engine's ``scattered_pattern`` of the result
equals the operator to 1e-10.

On the stand-in: Dr.Jit could not be installed where this was written. The
Dr.Jit path runs on ``tests/fake_drjit.py``, a NumPy stand-in with genuine
forward and reverse AD for exactly the Dr.Jit functions the operator calls.
Those calls are ``Float``/``UInt32``/``Complex2f`` from NumPy arrays,
``gather``, ``block_sum``, ``block_reduce(Max)``, ``exp``, ``sincos``,
``floor``, ``minimum``, ``maximum``, ``detach``, ``real``, ``imag`` and
``sum``, the same set the engine itself uses (``core/ops_drjit.py``) plus
``block_reduce``. The stand-in is itself checked against hand-derived
derivatives. ``test_real_drjit_gradients`` repeats the gradient checks on
real Dr.Jit (LLVM, double precision) wherever it is installed.

9. Optimised selection of quantised weights
-------------------------------------------

Let cell g hold state :math:`k_g` out of K. With the operator of section 7,
any row of interest (a field component at a target) is

.. math::
   y_r = y_{0,r} + \sum_g T_g[k_g, r],\qquad
   T_g[k, r] = \sum_{i\in g}\sum_{a} A_{r,i,a}\,(R_k\mathbf{e}_i)_a ,

where :math:`A_r = \mathbf{c}_r^T G(d_r)` projects the operator's output
onto the wanted component and :math:`R_k\mathbf{e}_i` is state k's reflected
field on triangle i, read from the library at that triangle's angle. For a
beam or focus with no stated polarisation, :math:`\mathbf{c}` is the
polarisation the ideal profile radiates there; a null contributes one row
per component held at zero.

Changing one cell moves y by :math:`T_g[k'] - T_g[k_g]`. All K candidates for
cell g are therefore :math:`\mathbf{y} - T_g[k_g] + T_g`, a (K, R) array, and
the objective of each is exact, not a linearisation. One pass visits every
lit cell in random order and keeps a change only when the objective falls by
more than a relative tolerance. So the objective is non-increasing, and
since there are finitely many selections the search ends, at a selection no
single change improves (1-opt). This is the successive refinement used for
discrete phase shifts of reflecting surfaces [Wu & Zhang 2020], with a
general objective. A sweep costs cells × K × R complex additions; y is
recomputed from the selection after every sweep, so rounding does not
accumulate. The table T has cells × K × R entries; when that is too large,
each cell's part is computed from A and the library when it is visited.

*Targets and the objective.* A target is a group of rows; its field
magnitude is :math:`|F| = (\sum_{r} |y_r|^2)^{1/2}` over the group. The
default objective is

.. math::
   J = \frac{\sum_{p} w_p\,(|F_p| - d_p)^2 + \sum_{n} w_n |F_n|^2}{\sum_p w_p d_p^2}

over peaks p and nulls n. Only magnitudes enter for peaks, so their phases
stay free, as in section 6. While the peaks are below their levels,
:math:`\partial J/\partial|F_p| \propto -w_p(d_p - |F_p|)`, which favours
the peak with the largest weighted shortfall: the weights are importances,
and the levels :math:`d_p` set the balance. ``"power"`` replaces the first
sum by :math:`-\sum w_p|F_p|^2`.

* A beam or focus of the profile is one row, in its own polarisation, with
  :math:`d = |y^{ideal}|`, so J = 0 at the ideal design.
* A peak from a list is both field components at its direction. Its level is
  an equal share of the most the lit surface could send there:
  :math:`d_p = N_p^{-1/2}\sum_g \|\mathbf{a}_{g}\|`, where
  :math:`\mathbf{a}_g = \sum_{i\in g} G_i(\hat{d}_p)\,\mathbf{e}_i` is cell
  g's field at unit reflection and :math:`N_p` the number of peaks. The sum
  of norms is the triangle-inequality bound on
  :math:`\|\sum_g \Gamma_g\mathbf{a}_g\|` for :math:`|\Gamma_g| \le 1`,
  reached when every cell is phased for that direction; the factor
  :math:`N_p^{-1/2}` shares the power equally. The bound is not reachable
  with quantised states (2 bits: about -0.9 dB), so J > 0 and the peaks are
  pushed up in proportion to their weights.
* A null from a list is both components; :math:`w_n` multiplies its power. In
  units of the peak term, a null at a fraction L of a peak's power costs
  :math:`w_n L`, and a peak missing altogether costs :math:`w_p`.

*A target map.* For a map :math:`t_i \ge 0` (linear, from dB) on a grid, the
objective is

.. math::
   J = \frac{\sum_i w_i\,\Omega_i\,(|F_i| - s\,t_i)^2}{\sum_i w_i\,\Omega_i\,(s\,t_i)^2},
   \qquad s^2 = \frac{\sum_i w_i\Omega_i |F_i^{ideal}|^2}{\sum_i w_i\Omega_i t_i^2},

with :math:`\Omega_i` the solid angle of sample i
(:math:`\cos(el)\,\Delta el\,\Delta az`, trapezoid rule) and :math:`w_i`
the optional weight map. The scale s gives the map the power the ideal
profile radiates over the grid. Without it the objective would be free of
level, and a library with several amplitudes could match the shape with its
weak states, as rounding does. A row of samples at a pole has no solid angle
under the trapezoid rule; it is given the cap out to half a step,
:math:`1 - \cos(\Delta el/2)`, so a beam asked for exactly at the pole
still counts. A :class:`~lyceanem.FarfieldPattern` as the map is treated the
same way, so the ideal profile's own pattern has s = 1.

*Why rounding can be far off.* The rounding metric of section 5 allows a
common factor α, so a layout is judged by shape, not level. When the states
have several amplitudes, α can settle at the weak ones. The pattern-level
objective has no such freedom.

*Symmetry.* For unit-amplitude states around the full circle, stepping every
cell to its next state multiplies y by a constant phase, so J has K
equivalent optima. Which one is returned depends on the start.

**Checks** (``tests/test_holography_quantised.py``). The reported objective
equals an independent evaluation through the public operator, before and
after, to 1e-9, in both models. The history never rises. With 16 one-bit
cells, all 65,536 selections were enumerated: the result is 1-opt, a single
search is bounded by the rounded layout above and the global optimum below,
and 20 restarts reach the global optimum. The engine's own pattern shows the
null at least 10 dB deeper than rounding, with the beam within 0.5 dB, for
both models. The table and on-the-fly paths give the same selection. A range
with levels, the equivalent library and a typed-in array of weights give the
same objective. For lists of peaks and nulls and for maps, the reported
objective equals the formulas above evaluated through the public operator
(cells' unit-reflection fields, solid angles and scale computed
independently) to 1e-9. With two peaks, weights (10, 1) and (1, 10) each
bring the heavier peak more than 1 dB closer to its level; a null's depth
grows with its weight (1, 30, 1000), past 40 dB. A single peak the profile
was not designed for is reached within 1.5 dB of its bound with 2 bits, and
the engine's pattern peaks within 2 degrees of it. A map shifted by a
constant in dB, or weighted by a constant, gives the same selection; the
ideal pattern as the map has s = 1; a pole row has positive weight and a
full-sphere grid's weights sum to 4π within 1 %.
