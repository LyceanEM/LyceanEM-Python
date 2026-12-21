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
   * - Impedance per triangle
     - ``lyceanem.materials.CellImpedance``, ``kernels.apply_operator`` ("cell_impedance"), ``lyceanem.scene.Surface.from_meshio``
     - Leontovich operator with Z_s gathered per sample; Z_s = 0 cells use J = 2 n̂ × H itself
     - Senior & Volakis 1995; AEE §7.10–7.11, §14.2–14.3
     - ``tests/test_physics.py`` (cells): mixed plate = sum of its halves run separately, plane wave 1e-16 and near field 3e-15
   * - Tensor impedance and layer stacks
     - ``lyceanem.materials.TensorImpedance``, ``LayerStack``, ``CellTensorImpedance``, ``CellMaterials``; ``physics.general_currents``, ``incidence_frame``; ``kernels.prepare_material``
     - E_t = Z J: J = 2 (Z + Z_w)⁻¹ E_inc, Z_w = diag(η cos θ, η / cos θ) in the (TM, TE) frame; stack: generalised reflection coefficient of tangential E carried outwards layer by layer, tabulated in cos θ per frequency
     - Senior & Volakis 1995 §2; Hoppe & Rahmat-Samii 1995; Chew ch. 2; Orfanidis ch. 6–7; AEE §5.5
     - ``tests/test_physics.py`` (materials, impedance): Fresnel half-space 1e-16; plates = −Γ of three stacks 5e-6 and the tensor reflection matrix 2e-13; mixed mesh = its parts 1e-15; time domain = frequency domain 8e-14; impedance plates against the exact two-sided strip 0.3 dB (main lobe), 1.3 dB (first sidelobe)
   * - Two-ports of layer stacks and the spectral surface model
     - ``lyceanem.materials.LayerStack.two_port``, ``TwoPort``, ``_ladder``, ``_normal_wavenumber``, ``SurfaceModel``
     - Γ carried outwards from the far side and T forwards by continuity of tangential E (or H) at each junction, with no growing exponential; k_z on the root that leaves the interface, which in a lossy background is the decaying root continued as the loss is switched on; input impedance formed inside the first layer, exact at grazing; even and odd halves of a symmetric wall; surface-wave poles of Γ beyond k; tensor impedances by direction of travel, Γ = (Z′ − Z_w)(Z′ + Z_w)⁻¹ in the (TM, TE) frame of the wave, with their surface waves from det(Z′ + Z_w) = 0
     - Chew ch. 2; Orfanidis ch. 6–7; Senior & Volakis 1995; Hoppe & Rahmat-Samii 1995; Rojas & Pathak 1989; ITU-R P.2040-4
     - ``tests/test_two_port.py``: 240 random stacks against a chain-matrix cascade 1e-10; ITU-R P.2040 slab 1e-11; power and reciprocity 1e-11; grounded-slab TM₀ and TE₁ against their dispersion equations 1e-10; tensor reflection matrix against an independent construction 1e-11 and against a tensor plate through the solver 1e-9; ``tests/test_normal_wavenumber.py``: 0.2.2 bit for bit in lossless backgrounds; a buried line source seen from the air against its spectral integral, −37 dB (0 dB with the 0.2.2 root)
   * - Surfaces tabulated by their reflection coefficient
     - ``lyceanem.materials.TabulatedStack``, ``kernels.prepare_material``
     - Γ_TE, Γ_TM (and T) against frequency and angle, linear in f and cos θ; beyond the data the equivalent impedance of the nearest angle is kept, Γ_TE = (q(1+G) − a(1−G))/(q(1+G) + a(1−G)), Γ_TM = (a(1+G) − q(1−G))/(a(1+G) + q(1−G)); a sheet through its even and odd halves Γ ± T; the same tables as a layer stack in the kernels
     - Senior & Volakis 1995; Rojas & Pathak 1989; Chew ch. 2
     - ``tests/test_tabulated_stack.py``: equals the stack it was tabulated from through the solver, frequency and time domain, 1e-9; normal-incidence data = the impedance at every angle 1e-13; resistive sheet with transmission exact at every angle 1e-12; absorber tabulated to 60° within 5e-3 to grazing
   * - Exact 2-D references for impedance bodies
     - ``tests/validate_physics.py``: ``sheet_strip``, ``ibc_tm``, ``ibc_cylinder``
     - Two-sided impedance sheet = resistive sheet R = Z/2 + conductive sheet R* = 1/(2Z), decoupled on a plane; boundary integral equation for E_t = Z n̂ × H; cylinder series; other polarisation by duality Z → η²/Z
     - Senior & Volakis 1995 ch. 2–3; Harrington 1968 ch. 4; Peterson et al. 1998 §2
     - Integral equation = series 1e-4; optical theorem 1.5e-4; Z → 0 = PEC EFIE 0.013 dB
   * - Edge classification
     - ``topology.edge_table``, ``edges.edges_from_mesh``
     - Welded mesh; boundary edges as half-planes (N = 2), convex creases as wedges with exterior angle Nπ; midpoint samples along each edge
     - AEE §13.3; Keller 1962; Dunavant 1985
     - ``tests/test_physics.py`` (wedges): plate, box, capped and open cylinder, sphere
   * - Fringe functions of a wedge face
     - ``edges.fringe_coefficients``
     - P_s, P_h = residues of the Sommerfeld–Macdonald face current at cos w = −μ, minus the PO edge term on a lit face; three algebraically identical stable forms
     - Sommerfeld 1896; Michaeli 1986a; Ufimtsev 2014; DLMF 4.19.6, §24.2
     - ``tests/test_physics.py`` (fringe): defining cotangent formula 1.4e-12 over 20,000 wedges; float32 = float64 1.5e-6 at the removable singularities. On the prototype: exact half-plane current 1.1e-12, Keller cone 1.9e-12
   * - Fringe current moment and equivalent edge currents
     - ``edges.fringe_moment``, ``_face_moment``, ``michaeli_currents``, ``fringe_edge_currents``
     - Strip integral of (exact − PO) current along the grazing diffracted ray; V = V_x x̂_f + V_z t̂_f; I, M of Michaeli from the transverse part of V
     - Michaeli 1984; Michaeli 1986a; Knott 1985; Mitzner 1974; KP 1974
     - ``tests/test_physics.py`` (strip, square): PO + edges within 0.20 dB (plate) and 0.32 dB (square cylinder, N = 1.5) of a 2-D moment method. H along the edges of the plate against the exact dual strip: 3.4 dB to 30°, 4.9 dB to 60° (first-order limit). On the prototype: Michaeli 1984 eq. (31) to 1.2e-11
   * - Edge kernels
     - ``edges.edge_monostatic``, ``edge_incidence``, ``edge_hop``, ``edge_far_field``; ``lyceanem.solver.Solver._edge_incidence``
     - Far zone of each edge element: E = −γη G (V − (V·R̂)R̂) dl; incidence direction from the Poynting vector; first order (source → edge → observer)
     - Michaeli 1984 eq. (1); AEE §6.6–6.7, §7.11
     - ``tests/test_physics.py`` (chains): point and far-field kernels = plane-wave kernel to 6.6e-4 from 400 m; blocker removes the return; ``tests/test_engines.py`` cases edge_mono, edge_hop, edge_ff
   * - 2-D moment-method reference
     - ``tests/validate_physics.py: mom_tm``
     - TM EFIE on a PEC contour, pulse basis and point matching; σ_3D = σ_2D · 2L²/λ in the principal plane
     - Peterson et al. 1998 §2.1; AEE §12.2; Knott et al.
     - Reference only (independent of the package)
   * - Fock functions
     - ``creeping.fock_integral``, ``fock_residues``, ``fock_exact``, ``fock_GF``
     - g, f as contour integrals of exp(−jξt)/w₂′, 1/w₂ and as residue series over the zeros of Ai′, Ai; lit forms ĝ, f̂ = g, f · exp(−jξ³/3); table with PO limit and first residue
     - Fock 1965; Logan & Yee 1962; Pathak et al. 1980; DLMF §9.2, §9.9, §3.5
     - ``tests/test_physics.py`` (fock): contour = residues 1.2e-14; g(0) = 1.39938, |f(0)| = 0.77582; deep-lit limits; table 2.7e-6
   * - Smooth-surface geometry of a mesh
     - ``creeping.MeshBody``
     - Angle-weighted corner normals per smooth fan; shape operator per face by least squares on the edges; principal and Gaussian curvatures; convex faces
     - Thuermer & Wuethrich 1998; Max 1999; Rusinkiewicz 2004; do Carmo 1976
     - ``tests/test_physics.py`` (geometry): sphere curvatures within 1.6 %, cylinder within 0.4 %, box has no curved faces
   * - Surface-ray tracing
     - ``creeping.MeshBody.launch``, ``trace``, ``_jacobi``
     - Shadow boundary as the zero line of n̂·k̂; straightest geodesics unfolded across edges; ξ′ = (k/2)^(1/3) κ^(2/3); ray-tube width from the Jacobi equation W″ + K W = 0, W(0) = 1, W′(0) = 0; caustics as sign changes
     - Polthier & Schmies 1998; do Carmo 1976 §5.5; Keller & Levy 1959
     - ``tests/test_physics.py`` (geometry): helix arc length, axial advance and ξ on a cylinder mesh within 0.3 %; W = 1 on a developable surface
   * - Creeping-wave and transition currents
     - ``creeping.MeshBody.ray_currents``, ``lit_currents``, ``creeping_look``
     - J = A D e^(−jk(k̂·Q₁+s))/η [(ê·n̂₁) g(ξ) t̂ − j(ê·b̂₁) f(ξ)/m (b̂ + T t̂)]; lit form with ĝ, f̂ in the frame of the ray continued back; families summed, rays of a family averaged; blended into PO over ξ = −5…−4
     - Fock 1965; Pathak et al. 1980; Pathak et al. 1981; Keller & Levy 1959
     - ``tests/test_physics.py`` (cylinder): current on a cylinder mesh against the exact series at 90° and 60° incidence, soft ≤ 0.55 dB / 3.6°, hard ≤ 1.03 dB / 5.7° to −40 dB
   * - Creeping-wave RCS correction
     - ``creeping.creeping_monostatic``, ``lyceanem.solver.Solver.monostatic_rcs``
     - Far-zone radiation of J − J_PO over the changed faces with no facing test (surface equivalence on the closed surface); added to the PO scattering matrix
     - AEE §6.7, §7.8; Knott et al.
     - ``tests/test_physics.py`` (sphere, guards): sphere meshes against Mie, ka = 8–20: 0.27 dB max (PO alone 1.08 dB); jittered and lat-long meshes 0.02 dB at ka = 14; no change on a box; blocker removes the return
   * - Exact references for curved bodies
     - ``tests/validate_physics.py: mie_backscatter``, ``cylinder_series``
     - Mie series of a PEC sphere; eigenfunction series of the PEC circular cylinder for TM_z and TE_z at oblique incidence (transverse wavenumber k sin β)
     - Bohren & Huffman 1983 §4.4; AEE §11.5, §11.8
     - Reference only; Mie checked at ka = 1.03 (3.655 πa²) and ka → ∞ (πa²)
   * - Physics options and the PEC fast path
     - ``lyceanem.materials.Physics``, ``lyceanem.solver._material_core``
     - Default: PO on assigned materials, PEC where none (electric currents only, one fused kernel per hop); edges, creeping and forced PEC are opt-in
     - AEE §7.10–7.11; Knott et al.
     - ``tests/test_physics.py``: default run equals the PEC kernel bit for bit; forced PEC = PEC target
   * - Multistatic RCS
     - ``lyceanem.solver.Solver.multistatic_rcs``, ``lyceanem.results.MultistaticScatteringMatrix``, ``edges.plane_wave_at_edges``
     - Currents per transmit direction radiated to every receive direction; S = √(4π) F·ê_rx in the (φ̂, θ̂) basis of each antenna; receive shadowing (facing and shadow ray) or free radiation by surface equivalence
     - AEE §6.7, §7.8, §7.11; Knott et al.; Lee & Pottier 2009; IEEE Std 1502
     - ``tests/test_physics.py`` (bistatic): equal directions = monostatic_rcs to 1e-15; plate forward lobe 4πA²/λ²; sphere against the bistatic Mie series
   * - Fock currents for the field of a source
     - ``creeping.fock_current``, ``poynting_directions``, ``lyceanem.solver.Solver._fock_currents``, ``_CreepSet``
     - Shadow boundary from the Poynting direction of the incident field; launch amplitudes ηH·b̂₁ and E·b̂₁; diverging rays W′(0) = 1/d; lit-side amplitudes from the local field
     - Fock 1965; Pathak et al. 1980; Keller & Levy 1959; AEE ch. 1
     - ``tests/test_physics.py`` (source, dipole): far source = plane wave to 1.2 %; radial dipole near a sphere against the exact series, lit side 0.21 dB, shadow 0.50 dB
   * - Radiation of Fock currents and shadowing
     - ``kernels.SampleSet(back_free=True)``, ``kernels.hop``, ``kernels.far_field``, ``lyceanem.solver._Context.los_scene``
     - Surface equivalence on the closed body: no facing test, no shadow ray through the body's interior; the body's shadow and forward-scatter lobe are the radiation of its lit-side current
     - AEE §7.8; Harrington ch. 3; Knott et al.
     - ``tests/test_physics.py`` (bistatic, dipole): forward-scatter lobe of a sphere within 0.17 dB of Mie; total field in the shadow of a sphere
   * - Exact reference: dipole near a sphere
     - ``tests/validate_physics.py: radial_dipole_sphere``, ``mie_bistatic``
     - TM_r Debye potential of a radial dipole outside a PEC sphere; bistatic Mie amplitudes S₁, S₂
     - Harrington §6-9; Bohren & Huffman 1983 §4.4; DLMF §14.10
     - Reference only; the dipole series without the sphere equals the package's propagator to 4e-11
   * - Gaseous absorption and dispersion (clear air)
     - ``lyceanem.media.Atmosphere``, ``_gas_refractivity``, ``_line_sum``
     - N = N₀ + N′(f) − jN″(f): 44 O₂ and 35 H₂O van Vleck–Weisskopf lines (Zeeman and Doppler widths, O₂ interference), Debye and N₂ dry continuum; γ = jk₀(1 + 10⁻⁶N)
     - ITU-R P.676-13 Annex 1 §1, §3; Liebe 1989; AEE §4.3
     - ``tests/test_media.py``: ITU-R SG3 validation examples 1–350 GHz, γ_o and γ_w to 1e-10; 60 GHz link through the solver loses 2 km × P.676 to 1e-6
   * - Static refractivity and humidity
     - ``lyceanem.media.static_refractivity``, ``saturation_vapour_pressure``, ``Atmosphere.from_relative_humidity``
     - N₀ = 77.6 p/T + 72 e/T + 3.75×10⁵ e/T²; e = ρT/216.7; e_s with enhancement factor over water and ice
     - ITU-R P.453-14 §1
     - ``tests/test_media.py``: N₀ against the formula; humidity round trip
   * - Reference atmosphere
     - ``lyceanem.media.reference_atmosphere``, ``Atmosphere.standard``
     - U.S. Standard Atmosphere 1976 layers in geopotential height, fitted 86–100 km; ρ = 7.5 e^(−h/2 km) to a mixing ratio of 2×10⁻⁶
     - ITU-R P.835-7 Annex 1 §1
     - ``tests/test_media.py``: layer bases to 1e-5, continuity, vapour floor
   * - Clouds and fog
     - ``lyceanem.media.Cloud``
     - Clausius–Mossotti refractivity N = 1.5 ρ_l (ε_w − 1)/(ε_w + 2) of Rayleigh droplets with the double-Debye ε_w; Im N gives K_l ρ_l exactly
     - ITU-R P.840-9 Annex 1 §2; Liebe et al. 1991; van de Hulst 1957 ch. 6
     - ``tests/test_media.py``: K_l against an independent transcription to 1e-12; attenuation = K_l ρ_l
   * - Rain
     - ``lyceanem.media.Rain``, ``rain_coefficients``
     - γ_R = kR^α with k, α from the fits for path elevation and polarisation tilt; coherent-wave extinction as N″ (N′ = 0)
     - ITU-R P.838-3; van de Hulst 1957 ch. 4
     - ``tests/test_media.py``: ITU-R SG3 validation examples, k and α to 1e-6, γ_R to 1e-7
   * - Water, sea water, ice
     - ``lyceanem.media.Water``, ``SeaWater``, ``Ice``, ``sea_water_conductivity``
     - Double-Debye water with salinity corrections and ionic conductivity σ/(ωε₀); ice ε′ = 3.1884 + 9.1×10⁻⁴t, ε″ = A/f + Bf
     - ITU-R P.527-6 Annex 1 §5.1
     - ``tests/test_media.py``: σ(15 °C, 35) = 4.2914 S/m (standard sea water); static ε of water; conduction-dominated loss at 10 MHz
   * - Building materials
     - ``lyceanem.media.BuildingMaterial``
     - ε′ = af^b, σ = cf^d, ε_r = ε′ − jσ/(ωε₀); indicative ranges warn, ground types limited to 1–10 GHz
     - ITU-R P.2040-4 Table 3
     - ``tests/test_media.py``: concrete at 10 GHz; floorboard against MathWorks' P.2040-3 implementation
   * - Dispersive media in models
     - ``lyceanem._validate.frequency_and_wavelength``, ``physics.MediumSweep``, ``lyceanem.Layer(medium=...)``
     - Each model frequency uses ε_r(f), μ_r(f); a sweep carries γ and η per frequency (per-lane gather); wavelength from β(f) = 2π/λ by Newton's method
     - AEE §1.4, §4.3
     - ``tests/test_media.py``: two-tone time-domain run in a dispersive and in a conducting medium = frequency-domain runs to 1e-9; layer stack with a medium = constant layer at that frequency
   * - LyceanEM 0.1 wrappers
     - ``lyceanem.legacy`` and the 0.1 import paths (``lyceanem.models``, ``lyceanem.electromagnetics``, ``lyceanem.geometry``)
     - Linear models, so 0.1's RMS amplitudes pass through (S = \|E\|²/η); a 0.1 source as an electric current element J = −2E/η; vertex area rule (a third of each triangle); medium from α and β, ε_r = −(γ/k₀)²; wavefront and focusing phase weights
     - AEE §4.3, §6.7, §7.4, §7.10–7.11; AT ch. 2, §6.3, ch. 12; Dunavant 1985; Mailloux 2017; Brennan 1959; Hannan 1964; Goubau & Schwering 1961
     - ``tests/test_legacy.py``: every model wrapper equals the 0.2 model it calls; mirror against image theory within 15 %; e^(−αR) to 2e-3; directivity of fields sampled on a sphere against the far-field pattern to 0.05 dB; pulse delay R/c

Not yet implemented, with their grounding: multiple (edge-to-edge) and
corner diffraction and impedance wedges [Ufimtsev 2014; AEE ch. 14]; creeping
waves on impedance surfaces and with a uniform caustic correction
[Pathak et al. 1981]; facet (Gordon) integrals [Gordon
1975]; shooting and bouncing rays [Ling et al. 1989]; layer stacks
[AEE §5.5; Orfanidis ch. 6–7];
analytic near-singular integration [Wilton et al. 1984; Graglia 1993];
slant-path integration through a layered atmosphere [ITU-R P.676-13 Annex 1
§2.2; ITU-R P.835-7] and ionospheric path terms [ITU-R P.618, P.531]; embedded
element patterns [Pozar 1994].

Bibliography
------------

Books
~~~~~

**[AEE]** C. A. Balanis, *Advanced Engineering Electromagnetics*, 2nd ed., Wiley, 2012 (3rd ed., 2024).

**[AT]** C. A. Balanis, *Antenna Theory: Analysis and Design*, 4th ed., Wiley, 2016.

**[Harrington]** R. F. Harrington, *Time-Harmonic Electromagnetic Fields*, IEEE Press reissue, 2001; ch. 3 (equivalence, induction, reciprocity and reaction); §6-9 (dipole and conducting sphere).

**[Jackson]** J. D. Jackson, *Classical Electrodynamics*, 3rd ed., Wiley, 1999; §10.5–10.7 (Kirchhoff, vector equivalents, Smythe–Kirchhoff formula; exp(−iωt)).

**[Goodman]** J. W. Goodman, *Introduction to Fourier Optics*, 4th ed., 2017; ch. 3 (Kirchhoff and Rayleigh–Sommerfeld diffraction).

**[Orfanidis]** S. J. Orfanidis, *Electromagnetic Waves and Antennas*, 2016, free online; ch. 6–7 (multilayers, oblique incidence, transverse impedance).

**[Tai 1994]** C.-T. Tai, *Dyadic Green Functions in Electromagnetic Theory*, 2nd ed., IEEE Press, 1994.

**[Chew]** W. C. Chew, *Waves and Fields in Inhomogeneous Media*, IEEE Press, 1995; ch. 2 (planarly layered media, generalised reflection coefficients), ch. 7 (dyadic Green's functions).

**[Hoppe & Rahmat-Samii 1995]** D. J. Hoppe and Y. Rahmat-Samii, *Impedance Boundary Conditions in Electromagnetics*, Taylor & Francis, 1995.

**[Harrington 1968]** R. F. Harrington, *Field Computation by Moment Methods*, Macmillan, 1968; ch. 4 (pulse and point-matching solutions, charge by differences).

**[Kildal 1990]** P.-S. Kildal, "Artificially soft and hard surfaces in electromagnetics", *IEEE Trans. Antennas Propag.*, 38(10), 1537–1544, 1990.

**[Luebbers 1984]** R. J. Luebbers, "Finite conductivity uniform GTD versus knife edge diffraction in prediction of propagation path loss", *IEEE Trans. Antennas Propag.*, 32(1), 70–76, 1984.

**[Michaeli 1987]** A. Michaeli, "Equivalent currents for second-order diffraction by the edges of perfectly conducting polygonal surfaces", *IEEE Trans. Antennas Propag.*, 35(2), 183–190, 1987.

**[Senior & Volakis 1995]** T. B. A. Senior and J. L. Volakis, *Approximate Boundary Conditions in Electromagnetics*, IEE, 1995.

**[Rojas & Pathak 1989]** R. G. Rojas and P. H. Pathak, "Diffraction of EM waves by a dielectric/ferrite half-plane and related configurations", *IEEE Trans. Antennas Propag.* 37(6), 751–763, 1989, doi:10.1109/8.29362.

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

**[Michaeli 1986a]** A. Michaeli, "Elimination of infinities in equivalent edge currents, part I: fringe current components", *IEEE Trans. Antennas Propag.* 34(7), 912–918, 1986.

**[Keller 1962]** J. B. Keller, "Geometrical theory of diffraction", *J. Opt. Soc. Am.* 52(2), 116–130, 1962.

**[KP 1974]** R. G. Kouyoumjian and P. H. Pathak, "A uniform geometrical theory of diffraction for an edge in a perfectly conducting surface", *Proc. IEEE* 62(11), 1448–1461, 1974.

**[Sommerfeld 1896]** A. Sommerfeld, "Mathematische Theorie der Diffraction", *Math. Ann.* 47, 317–374, 1896.

**[Knott 1985]** E. F. Knott, "The relationship between Mitzner's ILDC and Michaeli's equivalent currents", *IEEE Trans. Antennas Propag.* 33(1), 112–114, 1985.

**[Mitzner 1974]** K. M. Mitzner, "Incremental length diffraction coefficients", Tech. Rep. AFAL-TR-73-296, Northrop Corp., 1974.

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

**[ITU-R P.676-13]** Recommendation ITU-R P.676-13 (08/2022), *Attenuation by atmospheric gases and related effects*, ITU, Geneva; Annex 1 §1 (line-by-line specific attenuation, Tables 1–2), §3 (dispersive effects). Earlier editions are cited as [ITU-R P.676].

**[ITU-R P.453-14]** Recommendation ITU-R P.453-14 (08/2019), *The radio refractive index: its formula and refractivity data*, ITU, Geneva; §1.

**[ITU-R P.835-7]** Recommendation ITU-R P.835-7 (08/2024), *Reference atmospheres*, ITU, Geneva; Annex 1 §1 (mean annual global reference atmosphere).

**[ITU-R P.838-3]** Recommendation ITU-R P.838-3 (03/2005), *Specific attenuation model for rain for use in prediction methods*, ITU, Geneva.

**[ITU-R P.840-9]** Recommendation ITU-R P.840-9 (08/2023), *Attenuation due to clouds and fog*, ITU, Geneva; Annex 1 §2.

**[ITU-R P.527-6]** Recommendation ITU-R P.527-6 (09/2021), *Electrical characteristics of the surface of the Earth*, ITU, Geneva; Annex 1 §5.1 (water, sea water, ice).

**[ITU-R P.2040-4]** Recommendation ITU-R P.2040-4 (09/2025), *Effects of building materials and structures on radio-wave propagation in the range of 1 MHz to 450 GHz*, ITU, Geneva; Table 3.

**[ITU-R P.676]** Attenuation by atmospheric gases (any edition).

**[ITU-R P.618]** Propagation data and prediction methods for Earth–space telecommunication systems (rain, scintillation).

**[ITU-R P.531]** Ionospheric effects on Earth–space paths (delay, scintillation, Faraday rotation).

**[Logan & Yee 1962]** N. A. Logan and K. S. Yee, "A mathematical model for diffraction by convex surfaces", in *Electromagnetic Waves*, R. E. Langer, ed., Univ. of Wisconsin Press, 1962, 139–180.

**[Keller & Levy 1959]** B. R. Levy and J. B. Keller, "Diffraction by a smooth object", *Comm. Pure Appl. Math.* 12(1), 159–209, 1959.

**[Pathak et al. 1980]** P. H. Pathak, W. D. Burnside and R. J. Marhefka, "A uniform GTD analysis of the diffraction of electromagnetic waves by a smooth convex surface", *IEEE Trans. Antennas Propag.* 28(5), 631–642, 1980.

**[Pathak et al. 1981]** P. H. Pathak, N. Wang, W. D. Burnside and R. G. Kouyoumjian, "A uniform GTD solution for the radiation from sources on a convex surface", *IEEE Trans. Antennas Propag.* 29(4), 609–622, 1981.

**[Polthier & Schmies 1998]** K. Polthier and M. Schmies, "Straightest geodesics on polyhedral surfaces", in *Mathematical Visualization*, H.-C. Hege and K. Polthier, eds., Springer, 1998, 135–150.

**[Thuermer & Wuethrich 1998]** G. Thürmer and C. A. Wüthrich, "Computing vertex normals from polygonal facets", *J. Graphics Tools* 3(1), 43–46, 1998.

**[Max 1999]** N. Max, "Weights for computing vertex normals from facet normals", *J. Graphics Tools* 4(2), 1–6, 1999.

**[Rusinkiewicz 2004]** S. Rusinkiewicz, "Estimating curvatures and their derivatives on triangle meshes", *Proc. 2nd Int. Symp. 3D Data Processing, Visualization and Transmission (3DPVT)*, 486–493, 2004.

**[Peterson et al. 1998]** A. F. Peterson, S. L. Ray and R. Mittra, *Computational Methods for Electromagnetics*, IEEE Press, 1998; §2.1 (TM scattering from PEC cylinders by the EFIE).

**[Fock 1965]** V. A. Fock, *Electromagnetic Diffraction and Propagation Problems*, Pergamon Press, 1965.

**[Liebe 1989]** H. J. Liebe, "MPM—an atmospheric millimeter-wave propagation model", *Int. J. Infrared Millim. Waves* 10(6), 631–650, 1989.

**[Liebe et al. 1991]** H. J. Liebe, G. A. Hufford and T. Manabe, "A model for the complex permittivity of water at frequencies below 1 THz", *Int. J. Infrared Millim. Waves* 12(7), 659–675, 1991.

**[van de Hulst 1957]** H. C. van de Hulst, *Light Scattering by Small Particles*, Wiley, 1957 (Dover, 1981); ch. 4 (extinction and the forward-scattering theorem), ch. 6 (particles small compared with the wavelength).

**[Bohren & Huffman 1983]** C. F. Bohren and D. R. Huffman, *Absorption and Scattering of Light by Small Particles*, Wiley, 1983; ch. 4 (Mie theory).

**[do Carmo 1976]** M. P. do Carmo, *Differential Geometry of Curves and Surfaces*, Prentice-Hall, 1976; §5.5 (Jacobi fields and conjugate points).

**[DLMF]** *NIST Digital Library of Mathematical Functions*, https://dlmf.nist.gov; §3.5 (quadrature), §4.19 (Laurent series of the cotangent), §9.2 and §9.9 (Airy functions and their zeros), §24.2 (Bernoulli numbers).


Entries marked ✓ were checked against publisher or index records on
6 December 2026; Balanis section numbers were checked against published
tables of contents for the reading list. Other volume and page details are
from memory: check them before citing in a publication.
