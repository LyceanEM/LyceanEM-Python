"""Holographic beamforming on surfaces: weights, metatom selection, equivalent impedance, patterns."""
import warnings

import numpy as np
import pytest

import lyceanem as lem
from lyceanem import holography as HG

F = 10e9
LAM = lem.C0 / F
K0 = 2 * np.pi / LAM
ETA = 376.730313412
NP = dict(frequency=F, engine="numpy")


@pytest.fixture(scope="module")
def plate():
    """A 4 x 4 wavelength plate in z = 0 facing +z, lambda/6 triangles."""
    return lem.mesh.plate(4 * LAM, 4 * LAM, spacing=LAM / 6)


@pytest.fixture(scope="module")
def steer(plate):
    """Plane wave from broadside, beam 30 degrees off broadside in the x-z plane."""
    return lem.holographic_beamforming(plate, lem.PlaneWave((0, 90), "V"), HG.Beam((0, 60)), **NP)


# ---------------------------------------------------------------- the required weights
def test_plane_wave_weights_are_the_phase_gradient(steer):
    """Gamma = O R* / |R|^2: on z = 0 under normal incidence, exp(-jk sin(30) x)."""
    x = steer.samples.world_positions[:, 0]
    want = np.exp(-1j * K0 * np.sin(np.radians(30)) * x)
    r = steer.weights * np.conj(want)
    assert steer.lit.all()
    assert np.allclose(steer.amplitude, 1.0, atol=1e-12)
    assert np.allclose(r, r[0], atol=1e-12)
    assert np.allclose(steer.reflection, steer.weights[:, None, None] * np.eye(2), atol=1e-15)
    assert np.allclose(steer.target, steer.weights[:, None] * steer.incident, atol=1e-15)


def test_oblique_plane_wave_removes_the_reference_phase(plate):
    """Incidence from (0, 60) to a beam at (180, 50): Gamma = exp(-jk (s - r) . x)."""
    p = lem.holographic_beamforming(plate, lem.PlaneWave((0, 60), "H"), HG.Beam((180, 50)), **NP)
    x = p.samples.world_positions
    r = lem.excitation.direction_vector((0, 60))
    s = lem.excitation.direction_vector((180, 50))
    want = np.exp(-1j * K0 * x @ (s + r))
    q = p.weights * np.conj(want)
    assert np.allclose(q, q[0], atol=1e-10)
    assert np.allclose(p.cos_theta, np.cos(np.radians(30)), atol=1e-12)


def test_back_lit_surface_is_dark(plate):
    with pytest.raises(lem.errors.InputError, match="reaches none"):
        lem.holographic_beamforming(plate, lem.PlaneWave((0, -90)), HG.Beam((0, 60)), **NP)


def test_free_amplitude_taper_and_passivity(plate):
    taper = lambda xyz: np.cos(np.pi * xyz[:, 0] / (4 * LAM)) ** 2       # noqa: E731
    p = lem.holographic_beamforming(plate, lem.PlaneWave((0, 90)), HG.Beam((0, 60)), amplitude="free",
                                    taper=taper, **NP)
    x = p.samples.world_positions[:, 0]
    assert p.amplitude.max() == pytest.approx(1.0)
    assert np.all(p.amplitude <= 1 + 1e-12)
    assert np.allclose(p.amplitude, taper(p.samples.world_positions) / taper(p.samples.world_positions).max(),
                       atol=1e-12)
    with pytest.raises(lem.errors.InputError):
        lem.holographic_beamforming(plate, lem.PlaneWave((0, 90)), HG.Beam((0, 60)), taper=taper, **NP)


def test_polarisation_conversion_is_a_tensor(plate):
    """A beam asked in the other polarisation needs a rank-one reflection that rotates E."""
    p = lem.holographic_beamforming(plate, lem.PlaneWave((0, 90), "V"), HG.Beam((0, 90), polarisation="H"),
                                    **NP)
    e, t = p.incident, p.target
    assert np.allclose(np.einsum("nab,nb->na", p.reflection, e), t, atol=1e-12)
    assert np.allclose(np.sum(np.conj(e) * t, axis=1), 0, atol=1e-12)        # cross-polar
    assert np.allclose(np.linalg.norm(t, axis=1), np.linalg.norm(e, axis=1))  # lossless
    assert np.allclose(np.linalg.svd(p.reflection, compute_uv=False)[:, 0], 1.0)


def test_oblique_polarisation_conversion_is_passive_and_realisable(plate):
    """TE in, TM out at 40 degrees: lossless in the power norm, so the impedance realises it exactly."""
    p = lem.holographic_beamforming(plate, lem.PlaneWave((0, 50), "H"), HG.Beam((180, 50), polarisation="V"),
                                    **NP)
    Zw, half = _wave_impedance(p.cos_theta, p.plane)
    S = np.linalg.inv(half) @ p.reflection @ half
    assert np.allclose(np.linalg.svd(S, compute_uv=False)[:, 0], 1.0, atol=1e-12)
    Z = HG.equivalent_impedance(p.reflection, p.cos_theta, p.plane)
    assert np.allclose((Z - Zw) @ np.linalg.inv(Z + Zw) @ p.incident[:, :, None], p.target[:, :, None],
                       atol=1e-6 * np.abs(p.incident).max())
    kw = dict(incident_az_deg=0, incident_el_deg=50, az_deg=180, el_deg=50, **NP)
    s = lem.multistatic_rcs(p.surface(), **kw).s[0, 0]
    s0 = lem.multistatic_rcs(plate, **kw).s[0, 0]
    assert abs(s[1, 0]) == pytest.approx(abs(s0[0, 0]), rel=1e-3)           # all of H comes back as V
    assert abs(s[0, 0]) < 1e-3 * abs(s0[0, 0])


# ---------------------------------------------------------------- patterns
def test_beam_points_where_asked_aperture_and_physical_optics(steer):
    grid = lem.SphericalGrid(np.array([-90.0, 0.0, 90.0, 180.0]), np.arange(0.0, 91.0, 2.0))
    a = steer.scattered_pattern(grid, engine="numpy")
    p = steer.scattered_pattern(grid, model="physical_optics", engine="numpy")
    assert a.peak_direction_deg() == (0.0, 60.0)
    assert p.peak_direction_deg() == (0.0, 60.0)
    # normal incidence: Huygens aperture of the reflected field = PO currents of the impedance surface
    ia, ip = a.intensity(), p.intensity()
    assert np.sqrt(ip.max() / ia.max()) == pytest.approx(1.0, abs=2e-3)


def test_focus_converges_on_the_point(plate):
    """A feed above the plate; the reflected field (physical optics on the realised surface) peaks at the focus."""
    feed = lem.Antenna(aperture=lem.mesh.aperture_grid(0.6 * LAM, 0.6 * LAM, spacing=LAM / 5),
                       pose=lem.Pose().rotated(x_deg=180).translated((-LAM, 0, 8 * LAM)))
    exc = lem.Uniform((1, 0, 0))
    f_pt = np.array([1.5 * LAM, 0.0, 5 * LAM])
    p = lem.holographic_beamforming(plate, feed, HG.Focus(f_pt), excitation=exc, **NP)
    line = np.array([[x, 0.0, f_pt[2]] for x in np.linspace(-1.5 * LAM, 4.5 * LAM, 25)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", lem.errors.LyceanEMWarning)
        fld = lem.scattering(feed, lem.PointSet(line, np.tile([0, 0, 1.0], (len(line), 1))),
                             excitation=exc, environment=lem.Environment(scatterers=[p.surface()]),
                             scattering=1, line_of_sight=False, **NP)
    mag = np.linalg.norm(fld.e, axis=1)
    assert abs(line[np.argmax(mag), 0] - f_pt[0]) <= 0.25 * LAM


# ---------------------------------------------------------------- equivalent impedance
@pytest.mark.parametrize("pol", ["H", "V"])
def test_equivalent_impedance_reproduces_the_atom_at_oblique_incidence(plate, pol):
    """S/S_PEC in the specular direction is -Gamma (PEC is -1), with no cross-polarisation."""
    prof = lem.holographic_beamforming(plate, lem.PlaneWave((0, 60), pol), HG.Beam((180, 60)), **NP)
    gam = 0.8 * np.exp(1j * np.radians(73.0))
    lay = prof.select(lem.MetatomLibrary(np.array([gam])))
    kw = dict(incident_az_deg=0, incident_el_deg=60, az_deg=180, el_deg=60, **NP)
    s = lem.multistatic_rcs(lay.surface(), **kw).s[0, 0]
    s0 = lem.multistatic_rcs(plate, **kw).s[0, 0]
    k = 0 if pol == "H" else 1
    assert s[k, k] / s0[k, k] == pytest.approx(-gam, abs=1e-12)
    assert abs(s[1 - k, k]) < 1e-12 * abs(s0[k, k])


def _wave_impedance(c, p):
    s = np.stack([-p[:, 1], p[:, 0]], -1)
    pp, ss = p[:, :, None] * p[:, None, :], s[:, :, None] * s[:, None, :]
    rc = np.sqrt(c)[:, None, None]
    return ETA * (rc ** 2 * pp + ss / rc ** 2), np.sqrt(ETA) * (rc * pp + ss / rc)


def test_equivalent_impedance_round_trip_and_limits():
    rng = np.random.default_rng(3)
    c = rng.uniform(0.2, 1.0, 200)
    ph = rng.uniform(0, 2 * np.pi, 200)
    p = np.stack([np.cos(ph), np.sin(ph)], -1)
    Zw, half = _wave_impedance(c, p)
    A = rng.normal(size=(200, 2, 2)) + 1j * rng.normal(size=(200, 2, 2))
    S = A / (1.05 * np.linalg.svd(A, compute_uv=False)[:, :1, None])          # passive in the power norm
    R = half @ S @ np.linalg.inv(half)                                        # tangential-E reflection
    Z = HG.equivalent_impedance(R, c, p)
    back = (Z - Zw) @ np.linalg.inv(Z + Zw)                                  # the engine's operator
    assert np.allclose(back, R, atol=1e-10)
    lem.CellTensorImpedance(Z)                                               # passes the passivity check
    Zx = HG.equivalent_impedance(half @ (1.5 * S) @ np.linalg.inv(half), c, p)   # active: clipped
    Sx = np.linalg.inv(half) @ ((Zx - Zw) @ np.linalg.inv(Zx + Zw)) @ half
    assert np.linalg.svd(Sx, compute_uv=False).max() <= 1 + 1e-9
    lem.CellTensorImpedance(Zx)
    assert np.array_equal(HG.equivalent_impedance(-np.eye(2)[None], [0.5], [[1.0, 0.0]]), np.zeros((1, 2, 2)))
    Zm = HG.equivalent_impedance(np.eye(2)[None], [1.0], [[1.0, 0.0]])        # magnetic wall: large, finite
    assert np.all(np.isfinite(Zm)) and abs(Zm[0, 0, 0]) > 1e6


def test_te_tm_atoms_follow_the_angle(plate):
    """A TE/TM table of an impedance gives that impedance's oblique return (to the table's interpolation)."""
    zs = 150.0 + 80j
    cs = np.linspace(0.1, 1.0, 181)
    lib = lem.MetatomLibrary.from_te_tm([(zs - ETA / cs) / (zs + ETA / cs)], [(zs - ETA * cs) / (zs + ETA * cs)],
                                        cos_theta=cs)
    prof = lem.holographic_beamforming(plate, lem.PlaneWave((0, 60), "V"), HG.Beam((180, 60)), **NP)
    kw = dict(incident_az_deg=0, incident_el_deg=60, az_deg=180, el_deg=60, **NP)
    s = lem.multistatic_rcs(prof.select(lib).surface(), **kw).s
    sz = lem.multistatic_rcs(lem.Surface(plate, lem.Impedance(zs)), **kw).s
    assert np.abs(s - sz).max() < 1e-5 * np.abs(sz).max()


# ---------------------------------------------------------------- metatom selection
@pytest.mark.parametrize("states, want", [(2, 0.405), (4, 0.811), (8, 0.950)])
def test_phase_quantisation_loss(steer, states, want):
    """b-bit phase states keep about sinc^2(pi / 2^b) of the hologram [Mailloux 2017]."""
    lay = steer.select(lem.MetatomLibrary.phase_states(states))
    assert lay.fidelity == pytest.approx(want, rel=0.04)
    assert lay.fidelity >= want - 0.01
    assert lay.rms_phase_error_deg <= 180 / states / np.sqrt(3) * 1.05      # uniform error on +-180/states


def test_selection_is_the_nearest_atom(steer):
    lib = lem.MetatomLibrary(0.9 * np.exp(1j * np.radians([-150, -80, 0, 40, 100])))
    for metric in ("field", "reflection", "phase"):
        lay = steer.select(lib, metric=metric)
        req = lay.reference * steer.weights
        g = lib.at(F)[:, 0, 0]
        if metric == "phase":
            err = np.abs(np.angle(g[None] * np.conj(req)[:, None]))
        else:
            err = np.abs(g[None] - req[:, None])
        assert np.array_equal(lay.index, np.argmin(err, axis=1)), metric


def test_reference_optimisation_helps(steer):
    lib = lem.MetatomLibrary.phase_states(2, offset_deg=37.0)
    fixed = steer.select(lib, optimise_reference=False)
    free = steer.select(lib)
    assert free.fidelity >= fixed.fidelity - 1e-12
    assert fixed.reference == 1.0


def test_unit_cells_hold_one_atom(plate, steer):
    cells = HG.unit_cells(plate, LAM / 3)
    assert cells.max() + 1 == 144 and len(cells) == len(plate)
    lay = steer.select(lem.MetatomLibrary.phase_states(8), cells=cells)
    for c in range(cells.max() + 1):
        assert len(np.unique(lay.index[cells == c])) == 1
    assert lay.fidelity > 0.85


def test_layout_on_mesh_and_pattern(steer):
    lay = steer.select(lem.MetatomLibrary.phase_states(4))
    grid = lem.SphericalGrid(np.array([0.0, 180.0]), np.arange(0.0, 91.0, 2.0))
    pq = lay.scattered_pattern(grid, engine="numpy")
    pi = steer.scattered_pattern(grid, engine="numpy")
    assert pq.peak_direction_deg() == (0.0, 60.0)
    loss = 10 * np.log10(pq.intensity().max() / pi.intensity().max())
    assert loss == pytest.approx(lay.quantisation_loss_db, abs=0.3)


def test_frequency_tabulated_library(steer):
    fr = np.array([9e9, 11e9])
    lib = lem.MetatomLibrary(np.array([[-1.0, 1j], [1j, -1.0]]), frequencies=fr, names=["a", "b"])
    assert np.allclose(lib.at(10e9)[:, 0, 0], [(-1 + 1j) / 2, (1j - 1) / 2])
    lay = steer.select(lib)
    assert np.allclose(lay.reflection_at(9e9), np.where(lay.index[:, None, None] == 0, -1.0, 1j) * np.eye(2))
    with pytest.raises(lem.errors.InputError, match="outside"):
        lib.at(12e9)
    with pytest.raises(lem.errors.InputError, match="only"):
        lem.MetatomLibrary([[-1.0]], frequencies=[9e9]).at(10e9)


# ---------------------------------------------------------------- library
def test_library_constructors_and_rotation():
    lib = lem.MetatomLibrary.phase_states(4, amplitude=0.9)
    assert len(lib) == 4 and np.allclose(np.abs(lib.at(F)[:, 0, 0]), 0.9)
    assert np.allclose(lib.parameters["phase_deg"], [0, 90, -180, -90])
    pec = lem.MetatomLibrary.from_impedance([0.0, ETA])
    assert np.allclose(pec.at(F), [-np.eye(2), np.zeros((2, 2))])
    aniso = lem.MetatomLibrary([[[-1, 0], [0, 1]]], names=["strip"]).rotated([0, 90])
    assert np.allclose(aniso.at(F)[1], [[1, 0], [0, -1]])
    assert aniso.names == ("strip @ 0 deg", "strip @ 90 deg")
    assert np.array_equal(aniso.parameters["rotation_deg"], [0.0, 90.0])
    sub = aniso.subset(1)
    assert len(sub) == 1 and np.allclose(sub.at(F)[0], [[1, 0], [0, -1]])
    stack = lem.LayerStack([lem.Layer(2e-3, relative_permittivity=4.0)])
    ls = lem.MetatomLibrary.from_layer_stacks([stack], frequencies=[F])
    te, tm = stack.reflection(F, [1.0])
    assert np.allclose(np.diag(ls.at(F)[0]), [tm[0], te[0]])
    with pytest.raises(lem.errors.InputError, match="passive"):
        lem.MetatomLibrary([1.2])
    with pytest.raises(lem.errors.InputError):
        ls.rotated([10.0])


# ---------------------------------------------------------------- feed and least squares
def test_feed_illumination_compensates_the_spherical_wave():
    plate = lem.mesh.plate(4 * LAM, 4 * LAM, spacing=LAM / 5)
    h = 4 * LAM
    feed = lem.Antenna(aperture=lem.mesh.aperture_grid(0.6 * LAM, 0.6 * LAM, spacing=LAM / 5),
                       pose=lem.Pose().rotated(x_deg=180).translated((0, 0, h)))
    p = lem.holographic_beamforming(plate, feed, HG.Beam((0, 70)), excitation=lem.Uniform((1, 0, 0)), **NP)
    x = p.samples.world_positions
    d = np.linalg.norm(x - [0, 0, h], axis=1)
    want = np.exp(-1j * K0 * (x @ lem.excitation.direction_vector((0, 70)) - d))
    q = p.weights * np.conj(want)
    q /= q[np.argmin(d)]
    w = np.linalg.norm(p.incident, axis=1) ** 2
    assert np.sqrt(np.sum(w * np.angle(q) ** 2) / w.sum()) < np.radians(5)
    grid = lem.SphericalGrid(np.array([0.0, 180.0]), np.arange(0.0, 91.0, 2.0))
    assert p.scattered_pattern(grid, engine="numpy").peak_direction_deg() == (0.0, 70.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", lem.errors.LyceanEMWarning)
        po = p.scattered_pattern(grid, model="physical_optics", engine="numpy")
    assert po.peak_direction_deg() == (0.0, 70.0)


def test_least_squares_places_a_null(plate, steer):
    cut = lem.SphericalGrid(np.array([0.0]), np.arange(0.0, 91.0, 1.0))
    base = np.maximum(steer.scattered_pattern(cut, engine="numpy").intensity()[:, 0], 1e-300)
    dB = 10 * np.log10(base / base.max())
    side = max((i for i in range(1, 90) if dB[i] > dB[i - 1] and dB[i] > dB[i + 1] and i != 60),
               key=lambda i: dB[i])
    ls = lem.holographic_beamforming(plate, lem.PlaneWave((0, 90), "V"),
                                     [HG.Beam((0, 60)), HG.Null((0, float(side)))],
                                     method="least_squares", **NP)
    assert np.allclose(ls.amplitude[ls.lit], 1.0)
    got = ls.scattered_pattern(cut, engine="numpy").intensity()[:, 0]
    assert 10 * np.log10(got[side] / got.max()) < dB[side] - 20
    assert 10 * np.log10(got[60] / base[60]) > -1.0


def test_input_errors(plate):
    pw = lem.PlaneWave((0, 90))
    E = lem.errors.InputError
    with pytest.raises(E, match="least_squares"):
        lem.holographic_beamforming(plate, pw, [HG.Beam((0, 60)), HG.Null((0, 80))], **NP)
    with pytest.raises(E, match="Beam or Focus"):
        lem.holographic_beamforming(plate, pw, HG.Null((0, 80)), method="least_squares", **NP)
    with pytest.raises(E, match="excitation"):
        lem.holographic_beamforming(plate, lem.Antenna(aperture=lem.mesh.aperture_grid(
            LAM, LAM, spacing=LAM / 4, z=LAM)), HG.Beam((0, 60)), **NP)
    with pytest.raises(E):
        lem.PlaneWave((0, 95))
    with pytest.raises(E):
        HG.Null()
    with pytest.raises(E, match="polarisation"):
        lem.PlaneWave((0, 90), "X")


# ---------------------------------------------------------------- engines
@pytest.mark.skipif("drjit" not in lem.available_engines(), reason="Dr.Jit engine not available")
def test_drjit_matches_numpy(plate):
    """Illumination, weights, layout and both pattern models agree between engines (float32: 2e-3)."""
    feed = lem.Antenna(aperture=lem.mesh.aperture_grid(0.6 * LAM, 0.6 * LAM, spacing=LAM / 5),
                       pose=lem.Pose().rotated(x_deg=180).translated((0, 0, 4 * LAM)))
    kw = dict(excitation=lem.Uniform((1, 0, 0)), frequency=F)
    grid = lem.SphericalGrid(np.array([0.0, 180.0]), np.arange(0.0, 91.0, 5.0))
    out = {}
    for eng in ("numpy", "drjit"):
        p = lem.holographic_beamforming(plate, feed, HG.Beam((0, 70)), engine=eng, **kw)
        lay = p.select(lem.MetatomLibrary.phase_states(4))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", lem.errors.LyceanEMWarning)
            out[eng] = (p.incident, lay.index, lay.scattered_pattern(grid, engine=eng).e_theta,
                        lay.scattered_pattern(grid, model="physical_optics", engine=eng).e_theta)
    a, b = out["numpy"], out["drjit"]
    assert np.abs(a[0] - b[0]).max() < 2e-3 * np.abs(a[0]).max()
    assert np.mean(a[1] == b[1]) > 0.99                    # ties at state boundaries may flip
    for x, y in zip(a[2:], b[2:]):
        assert np.abs(x - y).max() < 1e-2 * np.abs(x).max()
