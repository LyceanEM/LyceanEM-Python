References
==========

Short keys in square brackets throughout the documentation and the code
docstrings refer to these sources. The traceability table maps each
algorithm to its code, its physics, its sources and the test that checks it.

Balanis section numbers are those of *Advanced Engineering Electromagnetics*,
2nd edition (2012); they are the same in the 3rd edition (2024) for chapters
1–15 except chapter 8. Time convention throughout: exp(+jωt), as in Balanis.

Traceability
------------

.. list-table::
   :header-rows: 1
   :widths: 16 20 30 18 16

   * - Algorithm
     - Code
     - Physics
     - Sources
     - Checked by (tests/test_core.py unless noted)
   * - Medium constants
     - ``physics.Medium``
     - γ = jω√(με) = α + jβ, η = √(μ/ε), outgoing branch Re γ ≥ 0
     - AEE §2.8–2.9, §4.3, §6.6
     - Propagator test (lossy medium)
   * - Scalar Green's function, long-path phase
     - ``physics.spherical_wave``
     - e^(−γR)/(4πR); e^(−γR) = e^(−γR₀)·e^(−γ(R−R₀))
     - AEE §6.6, §15.5–15.7; Goldberg 1991
     - Long-path tests
   * - Point-current fields (the propagator)
     - ``physics.pair_coefficients``, ``radiate_with``, ``radiate_pair``
     - Fields of A and F potentials in closed form (dyadic Green's function, near-field terms kept); duality for the M terms
     - AEE §6.2–6.6, §7.2, §15.7; Tai 1994; Chew ch. 7; AT §4.2
     - Against the potentials by finite differences and Faraday's law: 3.5e-7
   * - Rayleigh–Sommerfeld / Stratton–Chu integral
     - ``kernels.hop`` with ``physics.pair_coefficients``
     - Surface equivalence; M = 2E × n̂ alone gives Smythe's first-kind RS; J and M give Stratton–Chu / Love
     - AEE §6.8, §7.4, §7.8; Smythe 1947; Stratton & Chu 1939; Jackson §10.5–10.7; Goodman ch. 3; Harrington ch. 3
     - Horn chain against PO pattern (0.29 dB); tile sources against explicit elements
   * - Surface quadrature
     - ``lyceanem.primitives.TriangleMesh.samples``, ``kernels.SampleSet``
     - Degree-1 (centroid) triangle rule, error O(h²)
     - Dunavant 1985
     - Plate error 0.253 → 0.063 dB as h halves (ratio 4.0)
   * - Far-field radiation
     - ``physics.far_field_term``, ``far_field_vector``
     - Radiation vectors N, L: E = −jk e^(−jkr)/(4πr) [ηN⊥ + L × r̂]
     - AEE §6.7; IEEE Std 145; AT §2.2.4
     - Plate RCS; tile aperture gain
   * - Plane wave
     - ``physics.plane_wave``
     - E = ê e^(−jk k̂·r), H = k̂ × E / η
     - AEE §4.2–4.3
     - Plate and impedance tests
   * - PEC physical optics
     - ``physics.pec_currents``, ``kernels.apply_operator``
     - J = 2 n̂ × H_inc on the lit side, M = 0
     - AEE §7.10–7.11; Knott et al.; Ufimtsev 2014
     - Analytic PO plate RCS (AEE §11.3): 0.25 dB at λ/10
   * - Impedance surface
     - ``physics.impedance_currents``
     - Leontovich E_t = Z_s H_t × n̂; local TE/TM transmission line, Z_TM = η cos θ, Z_TE = η / cos θ; angle from Poynting vector
     - Senior & Volakis 1995; AEE §5.3–5.4, §14.2–14.3; Orfanidis ch. 7
     - \|S/S_PEC\| = \|R_TM\|, \|R_TE\|: 4e-15
   * - Reaction (receive)
     - ``physics.reaction_term``, ``kernels.horn_monostatic``
     - ⟨a, b⟩ = ∫(E_a·J_b − H_a·M_b) dS; received voltage ∝ reaction by reciprocity
     - Rumsey 1954; AEE §7.5–7.6; Harrington ch. 3
     - Horn chain
   * - Huygens and PEC-screen apertures
     - ``geometry.horn_poses``, ``kernels.tile_elements``
     - J = n̂ × H_a = −e/η, M = e × n̂; or J = 0, M = 2e × n̂ by image theory
     - AEE §7.4, §7.8; AT §12.2, ch. 13; Smythe 1947
     - Horn chain; tiles against elements
   * - Illumination and facing tests
     - ``kernels._pair_geometry``, ``_facing``
     - PO lit region for one-sided surfaces (n̂_s·R̂ > 0, n̂_o·R̂ < 0)
     - AEE §7.11; Knott et al.
     - Occlusion and dihedral tests
   * - Shadow rays
     - ``ops_numpy.ray_occluded``, ``ops_drjit.ray_occluded``, ``kernels.build_visibility``
     - Segment–triangle intersection; BVH traversal; offset against self-intersection
     - Moller & Trumbore 1997; Parker et al. 2010; Wald et al. 2014; PBRT ch. 6
     - Blocker removes the return exactly; mask matches independent test on every pair
   * - Iterative physical optics
     - ``kernels.plane_wave_monostatic_multibounce``, ``horn_monostatic``
     - J⁽ⁿ⁺¹⁾ = L[E⁽ⁿ⁾, H⁽ⁿ⁾]; far field of the sum of orders (Jacobi iteration of a PO MFIE)
     - Obelleiro et al. 1995; Knott et al.; Griesser & Balanis 1987
     - Dihedral against independent PO-PO code (identical to 0.01 dB)
   * - Monostatic RCS and scattering matrix
     - ``kernels.plane_wave_monostatic``, ``_project_S``, ``Looks``
     - σ = 4π\|F·ê_rx\|²; (H, V) = (φ̂, θ̂) basis, BSA convention
     - AEE §4.4, §6.7, §11.3; Knott et al.; IEEE Std 1502; Lee & Pottier 2009
     - Broadside σ = 4πA²/λ² (1.80 dBsm); plate pattern
   * - Long paths: frames and sub-blocks
     - ``kernels.SampleSet``, ``_Paths``, ``_path_terms``, ``block_size_for``
     - Float64 path between block origins; R − R₀ = (2R₀ û·d + \|d\|²)/(R + R₀) avoids cancellation; γR₀ reduced mod 2π in float64
     - Higham ch. 1–2; Goldberg 1991
     - Frames = direct global sum (3e-11 at 40 m, 5e-8 at 3,600 km = float64 limit); float32 link at 5.8 and 35 GHz within 0.33° in the main lobe
   * - Tile (sub-array) sources
     - ``kernels.TileArray``, ``tile_hop``, ``physics.dirichlet``
     - Pattern multiplication: Huygens element × planar array factor; exact inter-tile sum for Fresnel-zone focusing; far field of each tile beyond 2D²/λ
     - AT §2.2.4, §6.2–6.3, §6.10, ch. 12; AEE §6.7, §7.8; Mailloux 2017; IEEE Std 145; Goubau & Schwering 1961
     - Against explicit elements through ``hop``: 3.8e-4 of peak; on-axis density = A²E²/(2ηλ²R²): ratio 1.000000
   * - Space-to-ground power beaming
     - ``docs/source/examples/10_space_to_ground_link.py``
     - Focused aperture peak A·P/(λR)² · sin(elevation); uniform-aperture first sidelobe −13.26 dB; beam collection
     - AT ch. 12; Goubau & Schwering 1961; Brown 1984; Glaser 1968
     - Example reproduces the nadir power density to 5 digits
   * - Split and block reductions
     - ``kernels.choose_split``, ``block_sum_c``
     - Two-level summation lowers float32 error
     - Higham ch. 4
     - Benchmark precision check
   * - Float32 emulation
     - ``ops_numpy.NumpyOps32``
     - Same arithmetic as the device in float32
     - Goldberg 1991; Higham ch. 2
     - Long-path float32 tests
   * - JIT kernels on CUDA, Metal, LLVM
     - ``ops_drjit.DrJitOps``
     - Tracing JIT, symbolic loops, opaque parameters
     - Jakob et al. 2022; Mitsuba 3
     - Engine-parity tests (skipped without Dr.Jit)
   * - Ray-test acceleration (NumPy)
     - ``ops_numpy.build_scene``, ``ray_occluded``
     - Morton-ordered linear BVH with fixed branching; slab test per level; exact triangle test at leaves
     - Karras 2012; Kay & Kajiya 1986; Moller & Trumbore 1997; PBRT
     - Equal to brute force on random rays (UAV and plate)
   * - Aperture radiators
     - ``lyceanem.solver.aperture_currents``
     - Huygens J = −E_t/η, M = E × n̂; magnetic J = 0, M = 2E × n̂; electric J = −2E/η
     - AEE §7.4, §7.8; AT §12.2; Smythe 1947
     - ``tests/test_api.py``: broadside equality of the three radiators
   * - Excitation power
     - ``lyceanem.excitation``
     - P = Σ\|E_rad\|²A/(2 Re η) for a forward aperture wave
     - AT ch. 12
     - ``tests/test_api.py``: aperture gain 4πA/λ²
   * - Far field on a grid
     - ``kernels.far_field``, ``lyceanem.solver.Solver.farfield``
     - Radiation integral per direction with facing test and shadow ray to infinity
     - AEE §6.7, §7.11
     - ``tests/test_api.py``: radius → ∞ limit, superposition, gain
   * - Directivity and radiated power
     - ``lyceanem.results.FarfieldPattern``, ``lyceanem.grids.SphericalGrid.solid_angle_weights``
     - U = \|F\|²/(2 Re η), D = 4πU/P; trapezoid rule in cos(el) d(el) d(az)
     - AT ch. 2
     - ``tests/test_api.py``: solid angle sums to 4π; gain
   * - Aperture projection
     - ``kernels.projected_area``, ``lyceanem.solver.aperture_projection``
     - D_max = 4πA_proj/λ² with visible projected area
     - Hannan 1964; AT ch. 12
     - ``tests/test_api.py``: plate A cos θ
   * - Beam maps
     - ``lyceanem.beamforming``, ``lyceanem.results.ElementPatterns.gram``
     - P(w) = wᴴCw from the Gram matrix; wavefront and equal-gain weights
     - AT ch. 2, §6.3; Mailloux 2017; Brennan 1959
     - ``tests/test_api.py``: Gram power equals pattern power
   * - Time domain
     - ``lyceanem.time_domain.scattering``, ``physics.MediumSweep``
     - e(t) = IFFT[H(f)S(f)] under exp(+jωt); visibility shared across frequencies
     - AEE §1.4; Oppenheim & Schafer
     - ``tests/test_api.py``: equals frequency domain at every bin
   * - Chunked evaluation and memory budget
     - ``lyceanem.memory``, ``lyceanem.solver.Solver``
     - Outputs are independent and the radiation sums are linear in the sources, so splitting observers, scatter samples, batches and source splits changes only the order of summation
     - Higham ch. 4 (summation order)
     - ``tests/test_memory.py``: chunked equals unchunked to 1e-9 for every model; simulated out-of-memory retry
   * - LyceanEM 0.1 wrappers
     - ``lyceanem.legacy`` and the 0.1 import paths (``lyceanem.models``, ``lyceanem.electromagnetics``, ``lyceanem.geometry``)
     - Linear models, so 0.1's RMS amplitudes pass through (S = \|E\|²/η); a 0.1 source as an electric current element J = −2E/η; vertex area rule (a third of each triangle); medium from α and β, ε_r = −(γ/k₀)²; wavefront and focusing phase weights
     - AEE §4.3, §6.7, §7.4, §7.10–7.11; AT ch. 2, §6.3, ch. 12; Dunavant 1985; Mailloux 2017; Brennan 1959; Hannan 1964; Goubau & Schwering 1961
     - ``tests/test_legacy.py``: every model wrapper equals the 0.2 model it calls; mirror against image theory within 15 %; e^(−αR) to 2e-3; directivity of fields sampled on a sphere against the far-field pattern to 0.05 dB; pulse delay R/c

Not yet implemented, with their grounding: equivalent edge currents [Michaeli
1984; Ufimtsev 2014]; facet (Gordon) integrals [Gordon 1975]; shooting and
bouncing rays [Ling et al. 1989]; layer stacks [AEE §5.5; Orfanidis ch. 6–7];
analytic near-singular integration [Wilton et al. 1984; Graglia 1993];
atmospheric and ionospheric path terms [ITU-R P.676, P.618, P.531]; embedded
element patterns [Pozar 1994].

Bibliography
------------

Books
~~~~~

**[AEE]** C. A. Balanis, *Advanced Engineering Electromagnetics*, 2nd ed., Wiley, 2012 (3rd ed., 2024).

**[AT]** C. A. Balanis, *Antenna Theory: Analysis and Design*, 4th ed., Wiley, 2016.

**[Harrington]** R. F. Harrington, *Time-Harmonic Electromagnetic Fields*, IEEE Press reissue, 2001; ch. 3 (equivalence, induction, reciprocity and reaction).

**[Jackson]** J. D. Jackson, *Classical Electrodynamics*, 3rd ed., Wiley, 1999; §10.5–10.7 (Kirchhoff, vector equivalents, Smythe–Kirchhoff formula; exp(−iωt)).

**[Goodman]** J. W. Goodman, *Introduction to Fourier Optics*, 4th ed., 2017; ch. 3 (Kirchhoff and Rayleigh–Sommerfeld diffraction).

**[Orfanidis]** S. J. Orfanidis, *Electromagnetic Waves and Antennas*, 2016, free online; ch. 6–7 (multilayers, oblique incidence, transverse impedance).

**[Tai 1994]** C.-T. Tai, *Dyadic Green Functions in Electromagnetic Theory*, 2nd ed., IEEE Press, 1994.

**[Chew]** W. C. Chew, *Waves and Fields in Inhomogeneous Media*, IEEE Press, 1995; ch. 7 (dyadic Green's functions).

**[Senior & Volakis 1995]** T. B. A. Senior and J. L. Volakis, *Approximate Boundary Conditions in Electromagnetics*, IEE, 1995.

**[Knott et al.]** E. F. Knott, J. F. Shaeffer and M. T. Tuley, *Radar Cross Section*, 2nd ed., Artech House, 1993 (SciTech reprint).

**[Knott, RCS Measurements 1993]** E. F. Knott, *Radar Cross Section Measurements*, Van Nostrand Reinhold, 1993 (SciTech reprint).

**[Ufimtsev 2014]** P. Ya. Ufimtsev, *Fundamentals of the Physical Theory of Diffraction*, 2nd ed., Wiley–IEEE, 2014.

**[Mailloux 2017]** R. J. Mailloux, *Phased Array Antenna Handbook*, 3rd ed., Artech House, 2017 (sub-arrays, grating and quantisation lobes).

**[Lee & Pottier 2009]** J.-S. Lee and E. Pottier, *Polarimetric Radar Imaging: From Basics to Applications*, CRC Press, 2009 (scattering matrix; BSA and FSA conventions).

**[Oppenheim & Schafer]** A. V. Oppenheim and R. W. Schafer, *Discrete-Time Signal Processing*, 3rd ed., Pearson, 2010 (DFT, circular convolution).

**[Higham]** N. J. Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed., SIAM, 2002; ch. 1–2 (cancellation, floating point), ch. 4 (summation).

**[PBRT]** M. Pharr, W. Jakob and G. Humphreys, *Physically Based Rendering*, 4th ed., MIT Press, 2023, free online; ray–triangle intersection, BVHs, ch. 6 on managing rounding error.

Papers
~~~~~~

**[Stratton & Chu 1939]** J. A. Stratton and L. J. Chu, "Diffraction theory of electromagnetic waves", *Physical Review* 56, 99–107, 1939.

**[Smythe 1947]** W. R. Smythe, "The double current sheet in diffraction", *Physical Review* 72, 1066–1070, 1947.

**[Rumsey 1954]** V. H. Rumsey, "Reaction concept in electromagnetic theory", *Physical Review* 94, 1483–1491, 1954.

**[Obelleiro et al. 1995]** F. Obelleiro-Basteiro, J. L. Rodríguez and R. J. Burkholder, "An iterative physical optics approach for analyzing the electromagnetic scattering by large open-ended cavities", *IEEE Trans. Antennas Propag.* 43(4), 356–361, 1995, doi:10.1109/8.376032. ✓

**[Griesser & Balanis 1987]** T. Griesser and C. A. Balanis, "Backscatter analysis of dihedral corner reflectors using physical optics and the physical theory of diffraction", *IEEE Trans. Antennas Propag.* 35(10), 1137ff., 1987. ✓

**[Michaeli 1984]** A. Michaeli, "Equivalent edge currents for arbitrary aspects of observation", *IEEE Trans. Antennas Propag.* 32(3), 252–258, 1984, doi:10.1109/TAP.1984.1143303. ✓

**[Gordon 1975]** W. B. Gordon, "Far-field approximations to the Kirchhoff–Helmholtz representations of scattered fields", *IEEE Trans. Antennas Propag.* 23(4), 590–592, 1975.

**[Ling et al. 1989]** H. Ling, R.-C. Chou and S.-W. Lee, "Shooting and bouncing rays: calculating the RCS of an arbitrarily shaped cavity", *IEEE Trans. Antennas Propag.* 37(2), 194–205, 1989.

**[Wilton et al. 1984]** D. R. Wilton, S. M. Rao, A. W. Glisson, D. H. Schaubert, O. M. Al-Bundak and C. M. Butler, "Potential integrals for uniform and linear source distributions on polygonal and polyhedral domains", *IEEE Trans. Antennas Propag.* 32(3), 276–281, 1984. ✓

**[Graglia 1993]** R. D. Graglia, "On the numerical integration of the linear shape functions times the 3-D Green's function or its gradient on a plane triangle", *IEEE Trans. Antennas Propag.* 41(10), 1448–1455, 1993. ✓

**[Pozar 1994]** D. M. Pozar, "The active element pattern", *IEEE Trans. Antennas Propag.* 42(8), 1994.

**[Hannan 1964]** P. W. Hannan, "The element-gain paradox for a phased-array antenna", *IEEE Trans. Antennas Propag.* 12(4), 423–433, 1964, doi:10.1109/TAP.1964.1138237. ✓

**[Brennan 1959]** D. G. Brennan, "Linear diversity combining techniques", *Proc. IRE* 47(6), 1075–1102, 1959, doi:10.1109/JRPROC.1959.287136. ✓

**[Dunavant 1985]** D. A. Dunavant, "High degree efficient symmetrical Gaussian quadrature rules for the triangle", *Int. J. Numer. Methods Eng.* 21, 1129–1148, 1985.

**[Moller & Trumbore 1997]** T. Möller and B. Trumbore, "Fast, minimum storage ray–triangle intersection", *Journal of Graphics Tools* 2(1), 21–28, 1997.

**[Kay & Kajiya 1986]** T. L. Kay and J. T. Kajiya, "Ray tracing complex scenes", *ACM SIGGRAPH Computer Graphics* 20(4), 269–278, 1986, doi:10.1145/15886.15916. ✓

**[Karras 2012]** T. Karras, "Maximizing parallelism in the construction of BVHs, octrees, and k-d trees", *Proc. High Performance Graphics*, 33–37, Eurographics, 2012, doi:10.2312/EGGH/HPG12/033-037. ✓

**[Goldberg 1991]** D. Goldberg, "What every computer scientist should know about floating-point arithmetic", *ACM Computing Surveys* 23(1), 5–48, 1991.

**[Parker et al. 2010]** S. G. Parker et al., "OptiX: a general purpose ray tracing engine", *ACM Trans. Graphics* 29(4), 2010.

**[Wald et al. 2014]** I. Wald, S. Woop, C. Benthin, G. S. Johnson and M. Ernst, "Embree: a kernel framework for efficient CPU ray tracing", *ACM Trans. Graphics* 33(4), 2014.

**[Jakob et al. 2022]** W. Jakob, S. Speierer, N. Roussel and D. Vicini, "Dr.Jit: a just-in-time compiler for differentiable rendering", *ACM Trans. Graphics* 41(4), 2022.

**[Mitsuba 3]** W. Jakob et al., Mitsuba 3 renderer, 2022, https://mitsuba-renderer.org.

**[Goubau & Schwering 1961]** G. Goubau and F. Schwering, "On the guided propagation of electromagnetic wave beams", *IRE Trans. Antennas Propag.* 9(3), 248–256, 1961. ✓

**[Brown 1984]** W. C. Brown, "The history of power transmission by radio waves", *IEEE Trans. Microw. Theory Tech.* 32(9), 1230–1242, 1984.

**[Glaser 1968]** P. E. Glaser, "Power from the Sun: its future", *Science* 162(3856), 857–861, 1968.

Standards
~~~~~~~~~

**[IEEE Std 145]** IEEE Standard for Definitions of Terms for Antennas, IEEE Std 145-2013 (field regions; far-field distance 2D²/λ).

**[IEEE Std 1502]** IEEE Recommended Practice for Radar Cross-Section Test Procedures, IEEE Std 1502-2020.

**[ITU-R P.676]** Attenuation by atmospheric gases.

**[ITU-R P.618]** Propagation data and prediction methods for Earth–space telecommunication systems (rain, scintillation).

**[ITU-R P.531]** Ionospheric effects on Earth–space paths (delay, scintillation, Faraday rotation).

Entries marked ✓ were checked against publisher or index records on
6 December 2026; Balanis section numbers were checked against published
tables of contents for the reading list. Other volume and page details are
from memory: check them before citing in a publication.
