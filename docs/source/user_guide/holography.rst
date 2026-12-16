Holographic beamforming on surfaces
===================================

:mod:`lyceanem.holography` designs passive surfaces (reflectarrays,
metasurfaces, holographic impedance surfaces) that turn an illuminating
wave into a wanted one. It does this in two steps: the reflection every
triangle needs, then the closest unit cell (metatom) from a library.
Either result can be scattered by the engine, so it fits into every other
model.

.. code-block:: python

   import lyceanem as lem
   from lyceanem import holography as HG

   plate = lem.mesh.plate(0.3, 0.3, spacing=wavelength / 6)
   radar = lem.PlaneWave((0, 90), "V")                     # from broadside

   profile = lem.holographic_beamforming(plate, radar, HG.Beam((0, 50)), frequency=f)
   profile.weights                  # complex reflection per triangle: amplitude and phase
   profile.amplitude, profile.phase_deg

   library = lem.MetatomLibrary.phase_states(4)            # 2-bit
   layout = profile.select(library, cells=HG.unit_cells(plate, wavelength / 3))
   layout.fidelity, layout.counts, layout.names

   layout.scattered_pattern(grid)                          # equivalent phased aperture
   layout.scattered_pattern(grid, model="physical_optics") # the engine's scattering
   lem.monostatic_rcs(layout.surface(), az_deg=az, el_deg=el, frequency=f)

The required reflection
-----------------------

At every triangle the illumination gives the incident tangential field
:math:`\mathbf{e}` and a scalar reference wave :math:`R`. The wanted
response gives the object wave :math:`O`. The reflection the triangle needs
is the hologram's interference term [Gabor 1948; Fong et al. 2010]:

.. math::
   \Gamma = \frac{O\,R^*}{|R|^2}.

The illumination is a :class:`~lyceanem.PlaneWave` from a direction (the
look-direction convention of :func:`~lyceanem.monostatic_rcs`) or any
:class:`~lyceanem.Antenna` with an excitation (a feed). The engine
computes its field at the triangle centroids, with shadowing by the
surface itself, the scene and the feed's structure. For a plane wave,
:math:`R` is the wave's own phase. For a feed it is the field's component
along its dominant tangential polarisation over the surface.

The response is a list of targets:

* :class:`~lyceanem.holography.Beam`: a wave leaving along a direction,
  :math:`O = a\,e^{-jk\hat{s}\cdot\mathbf{r}}`.
* :class:`~lyceanem.holography.Focus`: a converging wave,
  :math:`O = a\,e^{+jk|\mathbf{r}-\mathbf{r}_f|}`.
* :class:`~lyceanem.holography.Null`: a direction or point where the field
  should vanish (least squares only).

Several targets superpose. With ``polarisation=None`` (the default) a target
keeps the illumination's polarisation and the hologram is a scalar
reflection. Asking for another polarisation gives a tensor hologram: the
2 x 2 reflection of least power norm that turns the incident tangential
field into the wanted one (see `Passivity at oblique incidence`_).

``amplitude="phase_only"`` (default) gives :math:`|\Gamma| = 1`: the
surface reflects everything and steers it by phase, like a lossless
reflectarray. ``amplitude="free"`` follows the object wave's amplitude,
times an optional ``taper``. It is scaled so that the strongest reflection
over the well-lit triangles is 1.

``method="least_squares"`` fits scalar weights to the value of the field at
every target, nulls included. Each cell's reflected field is radiated
through the engine to every target, with blocking. The weights then solve
a Tikhonov-regularised weighted least-squares problem in its row-space
form, alternated with the amplitude constraint and with free beam phases
(Gerchberg-Saxton style [Gerchberg & Saxton 1972]), starting from the
holographic solution. On a 5 x 5 wavelength plate a null placed on a
-12.8 dB sidelobe falls below -40 dB with phase-only weights, for 0.4 dB
of beam gain.

Conventions: exp(+jωt). A reflection takes incident to reflected
tangential E in each triangle's (u, v) frame (u is ``reference_axis`` with
its normal part removed, v = n × u), the frame of
:class:`~lyceanem.CellTensorImpedance`. A perfect conductor is −I.

Metatom libraries
-----------------

:class:`~lyceanem.MetatomLibrary` holds the reflection of every unit cell
a surface can be built from:

* ``MetatomLibrary(reflection)``: normal-incidence data, scalar (K,) or
  tensor (K, 2, 2) in each atom's axes, optionally against frequency (K, F,
  …) with ``frequencies``. This is what a Floquet unit-cell simulation or a
  waveguide measurement gives; interpolation is linear in frequency.
* ``MetatomLibrary.from_te_tm(gamma_te, gamma_tm, cos_theta=...)``:
  isotropic atoms tabulated against the angle of incidence, read at each
  triangle's own angle and plane of incidence.
* ``MetatomLibrary.from_layer_stacks(stacks, frequencies=...)``: coatings
  as atoms, tabulated from :meth:`~lyceanem.LayerStack.reflection`.
* ``MetatomLibrary.from_impedance(Z)``: atoms given by surface impedance.
* ``MetatomLibrary.phase_states(n)``: ideal equally spaced phase states,
  the states of a b-bit coding metasurface for n = 2^b [Cui et al. 2014].
* ``library.rotated(angles_deg)``: every anisotropic atom at every in-plane
  rotation (geometric-phase designs).

Choosing metatoms
-----------------

:func:`~lyceanem.select_metatoms` (or ``profile.select``) assigns each
triangle, or each unit cell (``cells``, e.g. from
:func:`~lyceanem.holography.unit_cells`), the atom that minimises a summed
error:

``"field"`` (default)
    :math:`A\,|R_k\mathbf{e} - \alpha\mathbf{t}|_W^2`: the error in the
    reflected field, weighted by the illumination, polarisation-aware, in
    the local power norm W.
``"reflection"``
    :math:`A\,|g_k - \alpha\Gamma|^2` with :math:`g_k` the atom's co-polar
    reflection: nearest in the complex plane.
``"phase"``
    :math:`A\,|\mathbf{e}|_W^2\,\mathrm{wrap}(\arg g_k - \arg\alpha\Gamma)^2`:
    phase only.

The hologram's common phase and scale :math:`\alpha` do not change the
pattern, so they are free. :math:`\alpha` starts at the best of 36 phases
and is refined by alternating between assignment and its least-squares
value [Lloyd 1982]. ``layout.fidelity`` is the normalised correlation of
the realised and required reflected fields. For a planar aperture that is
the share of the realised power that goes into the intended pattern;
ideal b-bit phase states give about :math:`\mathrm{sinc}^2(\pi/2^b)`:
0.405, 0.811 and 0.950 for 1, 2 and 3 bits [Mailloux 2017]. The tests
check these values.

Optimising quantised weights
----------------------------

Rounding is the best choice for each cell on its own, but the pattern is a
sum over all cells, and their rounding errors add up where the design is
most delicate: in a null, in low sidelobes, or when the states do not cover
the full circle. :func:`~lyceanem.optimise_quantised_weights` (or
``profile.optimise_quantised``) chooses the states together, against the
pattern itself. The allowed weights are given in one of two ways:

.. code-block:: python

   # a phase range, an amplitude range and a quantisation level
   layout = lem.optimise_quantised_weights(profile, bits=2, cells=cells)
   layout = lem.optimise_quantised_weights(profile, phase_range_deg=(0, 270), amplitude_range=(0.5, 1.0),
                                           bits=2, amplitude_levels=2, cells=cells)

   # or a library of potential weights: complex values, or a MetatomLibrary
   layout = lem.optimise_quantised_weights(profile, measured_weights, cells=cells)
   layout = lem.optimise_quantised_weights(profile, library, cells=cells)

   layout.info        # objective before and after, per sweep, converged or not

``bits`` is the phase quantisation (2^bits levels; ``phase_levels`` sets the
number directly) and ``amplitude_levels`` the number of amplitude steps. A
full circle is divided into equal steps; a narrower range is covered from end
to end. :meth:`MetatomLibrary.quantised <lyceanem.MetatomLibrary.quantised>`
builds the same grid as a library, for :func:`~lyceanem.select_metatoms` or
the Dr.Jit methods.

What the pattern should be is given in one of three ways, or left to the
profile's own targets:

.. code-block:: python

   # target peaks and target nulls: (azimuth, elevation) or (azimuth, elevation, weight)
   layout = lem.optimise_quantised_weights(profile, bits=2, cells=cells,
                                           peaks=[(0, 60, 1.0), (180, 50, 3.0)],
                                           nulls=[(0, 75, 100.0), (90, 60)])

   # or a full target map of the far-field pattern, in dB on a grid (or a FarfieldPattern)
   layout = lem.optimise_quantised_weights(profile, bits=2, cells=cells, pattern=(grid, level_db),
                                           pattern_weight=weight)        # the weight map is optional

   layout.info["peak_levels_db"], layout.info["null_levels_db"]    # how each target came out

``peaks`` alone, ``nulls`` alone or both may be given. Whichever is left out
is taken from the profile: with only ``nulls``, the profile's beams and foci
stay the peaks. A weight is the importance of its target (default 1):

* every peak is asked for the same level, an equal share of the most the lit
  surface could send its way. Where the states cannot give every peak its
  level, a heavier peak is kept closer to it (with 2-bit states and two
  beams: -0.3 and -3.0 dB for weights 10 and 1, -1.3 and -1.6 dB for equal
  weights);
* a null's weight is what power left there costs. With weight 1, a null at
  the level of a peak costs as much as losing a peak; with weight 1000, a
  null 30 dB down does. Heavier nulls are driven deeper and the peaks pay
  for it.

A map gives the wanted level at every direction of a
:class:`~lyceanem.SphericalGrid`, shape ``grid.shape`` (elevation, azimuth).
Only its shape counts: its level is set so that it carries the power the
ideal profile radiates over the grid. Every direction counts by the solid
angle it stands for, times ``pattern_weight``. A map needs two rows per
direction, so keep its grid as coarse as the pattern's lobes allow.

The objective, with :math:`|F|` the field magnitude at a target and
:math:`d` the level asked of it, is evaluated through a
:class:`~lyceanem.holography.ScatteringOperator`:

``"match"`` (default)
    :math:`\big[\sum_{peaks} w_p(|F_p| - d_p)^2 + \sum_{nulls} w_n|F_n|^2\big] / \sum_p w_p d_p^2`
    for peaks and nulls, and
    :math:`\sum_i w_i(|F_i| - d_i)^2 / \sum_i w_i d_i^2` over the directions
    of a map. 0 means every target is met. For the profile's own beams and
    foci, :math:`d` is the level the ideal profile reaches, so relative beam
    levels are kept.
``"power"`` (peaks and nulls)
    :math:`\big[-\sum_{peaks} w_p|F_p|^2 + \sum_{nulls} w_n|F_n|^2\big] / \sum_p w_p d_p^2`:
    the most weighted power into the peaks.
a function, with ``operator=``
    any real function of an operator's fields: a sidelobe level over a cut or
    a grid, or, with one operator per radar look
    (:func:`~lyceanem.holography.scattering_operator`), a radar cross section
    over several looks with one shared selection.

The search is coordinate descent with exact moves. The fields at the targets
are affine in each cell's reflected field, so all K states of a cell are
tried with one rank-one update, and a change is kept only if the objective
falls [Wu & Zhang 2020]. It starts from the rounded layout, so it is never
worse than rounding, and it stops at a selection that no single-cell change
improves. That is a local optimum: the full problem has K^cells selections.
``restarts=`` adds searches from random selections and keeps the best. Use
it when the targets are far from what the profile was designed for, since
the rounded layout is then a poor start; or design the profile for them;
``start=`` takes any layout or indices, such as the argmax of logits
optimised with Dr.Jit (:meth:`~lyceanem.holography.ScatteringOperator.from_library`).

On a 6 x 6 wavelength plate with a beam and a null (gallery example 15), in
unit cells a third of a wavelength across:

.. list-table::
   :header-rows: 1
   :widths: 40 30 30

   * - States
     - Null, rounded
     - Null, optimised
   * - 1 bit
     - -11.3 dB
     - -34.7 dB
   * - 2 bits
     - -24.3 dB
     - -39.6 dB
   * - 3 bits
     - -34.4 dB
     - -52.6 dB
   * - 2 bits over 270 degrees, amplitudes 0.5 and 1
     - -24.3 dB (beam -7.1 dB)
     - -39.9 dB (beam -1.3 dB)

Levels are below the beam, from the engine's pattern; the ideal continuous
design has -41.1 dB. The beam changes by less than 0.6 dB in the first three
rows. In the last row rounding settles on the weak states, because closeness
up to a common scale does not see amplitude; the search sees the pattern.

Sample a custom objective's directions finely, and include everything that
matters: the search will use any direction left out.

Scattering by the result
------------------------

``scattered_pattern(grid, model="aperture")`` radiates each lit
triangle's reflected tangential field as a Huygens source (the profile's
``radiator``), shadowed by the surface, the scene and the feed. This is
the equivalent phased aperture of reflectarray analysis [Huang & Encinar
2008] and is fast.

``surface()`` turns a profile or layout into a :class:`~lyceanem.Surface`
with one equivalent tensor impedance per triangle. The engine's tensor
operator reflects :math:`R = (Z - Z_w)(Z + Z_w)^{-1}` with
:math:`Z_w = \eta(\cos\theta\,\hat{p}\hat{p}^T + \hat{s}\hat{s}^T/\cos\theta)`
in the local plane of incidence. :func:`~lyceanem.holography.equivalent_impedance`
inverts that relation through its power-normalised (Cayley) form,

.. math::
   S = Z_w^{-1/2} R\, Z_w^{1/2}, \qquad z = (I - S)^{-1}(I + S), \qquad Z = Z_w^{1/2} z\, Z_w^{1/2},

so each triangle reproduces its atom exactly at its design angle and plane
of incidence (tests: 1e-16 at 30 degrees, both polarisations, no
cross-polarisation). At other angles it follows the impedance model.
``scattered_pattern(grid, model="physical_optics")`` runs
:func:`~lyceanem.multistatic_rcs` (plane wave) or :func:`~lyceanem.farfield`
with ``scattering >= 1`` and ``line_of_sight=False`` (feed) on that surface.
At normal incidence the two models carry the same currents; on an 8 x 8
wavelength plate their beam peaks agree to 0.3 %.

``frequency=`` on ``surface`` and ``scattered_pattern`` re-reads the
library at another frequency (and recomputes the illumination for the
aperture model), for bandwidth studies.

Optimisation with Dr.Jit
------------------------

For a fixed geometry and illumination, the scattered field is affine in each
triangle's reflected field: :math:`\mathbf{F} = \mathbf{F}_0 + \sum_i G_i R_i\mathbf{e}_i`
in the aperture model and in single-bounce physical optics
(:doc:`/theory/holography`, section 7). ``profile.operator(...)``, or
:func:`~lyceanem.holography.scattering_operator` for any other illumination,
computes F₀ and G once with the engine, shadowing included. The
:class:`~lyceanem.holography.ScatteringOperator` then evaluates any design
with gathers, products and block sums only. Dr.Jit differentiates those in
forward and reverse mode. The engine's fused kernels, whose symbolic loops
need an iteration bound for reverse mode, are not on that path.

.. code-block:: python

   import drjit as dr
   Float = lem.get_engine("drjit").xp.Float      # the AD Float of LyceanEM's variant (CUDA, Metal, LLVM)

   cells = HG.unit_cells(plate, wavelength / 3)
   op = profile.operator([(0, 50), (0, 90)], model="physical_optics", cells=cells)
   w0 = op.initial_weights()                                # the hologram, per cell
   p0 = op.power(op.from_phase(np.angle(w0)))               # NumPy works too, same arithmetic
   phase = Float(np.angle(w0))
   goal = Float([-1.0 / p0[0], 30.0 / p0[0]])                # keep the beam, null broadside

   for it in range(200):
       dr.enable_grad(phase)
       loss = dr.sum(op.power(op.from_phase(phase)) * goal)
       dr.backward(loss)                                     # reverse mode
       phase = dr.detach(phase) - 0.05 * dr.grad(phase)      # or any optimiser

   tuned = profile.with_weights(np.exp(1j * phase.numpy()), cells=cells)
   tuned.scattered_pattern(grid, model="physical_optics")   # check with the engine
   tuned.select(library, cells=cells)                       # and realise it

Forward mode works the same way: ``dr.set_grad(phase, v)``,
``dr.forward_from(phase)``, then ``dr.grad(loss)`` is the directional
derivative. Design variables, all differentiable:

``field(x)``
    the reflected tangential field per triangle.
``from_reflection(gamma)``, ``from_phase(phase, amplitude)``
    an ideal reflection per cell.
``from_impedance(z)`` or ``from_impedance((z_uu, z_uv, z_vu, z_vv))``
    a surface impedance per cell, reflecting at each triangle's own angle
    exactly as :class:`~lyceanem.CellTensorImpedance` does in the engine.
``from_parameter(t, library, "length_mm")``
    a continuous parameter of a tabulated atom family (equally spaced),
    interpolated linearly, so the design stays realisable.
``from_library(logits, library, temperature)``
    a softmax over a library's atoms per cell. Lower the temperature as it
    converges, then round with ``op.to_layout(library, argmax)``.

``op.power``, ``op.intensity`` and ``op.rcs`` turn the fields into real
objectives. Every method also takes and returns NumPy arrays, through the
same arithmetic. For a radar-cross-section design over several looks, build
one operator per look with
``scattering_operator(surface, PlaneWave(look, pol), [look], model="physical_optics")``
and add the losses; ``from_impedance`` gives each look its own angle
dependence.

Limits: single bounce (no iterative PO, edges or creeping waves on the
differentiated path), fixed geometry (no derivatives with respect to the
mesh or the illumination). Memory is 32 bytes per output, component and
triangle, so build operators for the directions an objective needs rather
than for whole patterns.

Passivity at oblique incidence
------------------------------

At oblique incidence the TE and TM parts of a tangential field carry power
in different proportions (:math:`|E_p|^2/(2\eta\cos\theta)` and
:math:`|E_s|^2\cos\theta/(2\eta)`). A reflection that couples them is
passive only if it never increases that power norm, i.e.
:math:`\|S\| \le 1`, not :math:`\|R\| \le 1`. Phase-only and free
amplitude normalisation, the minimum-norm tensor of a polarisation-changing
target, and the ``"field"`` metric all use this norm, so a design is
always realisable. Where :math:`\|S\| > 1` (an active atom at some angle),
:func:`~lyceanem.holography.equivalent_impedance` clips the singular values
to 1. A reflection with an eigenvalue at +1 (a magnetic wall) has no finite
impedance, so it is scaled by ``max_reflection`` (0.9999 by default,
0.0009 dB).

Limits
------

The design and both scattering models are local: each cell responds as part
of an infinite periodic surface under the local incident wave (local
periodicity [Huang & Encinar 2008]), with no coupling between unlike
neighbours and no edge diffraction at cell or plate boundaries (see
:doc:`/theory/surface_operators`). Normal-incidence library data is used at
every angle. In the physical-optics model the angle dependence comes from
the equivalent impedance, which is exact at the design incidence only.
Away from it a design has returns of its own: a phase gradient
:math:`k\sin\theta_b` flashes back towards a radar at
:math:`2\sin\theta = \sin\theta_b`. Gallery example 13 shows this.
