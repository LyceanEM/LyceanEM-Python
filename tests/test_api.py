"""The public API: physics through the model functions, superposition, conventions, validation."""
import warnings

import numpy as np
import pytest

import lyceanem as lem
from lyceanem.core.ops_numpy import NumpyOps

F = 10e9
LAM = lem.C0 / F


@pytest.fixture(scope="module")
def square():
    """A 4 x 4 wavelength Huygens aperture sampled at lambda/4."""
    return lem.mesh.aperture_grid(4 * LAM, 4 * LAM, spacing=LAM / 4)


@pytest.fixture(scope="module")
def grid2():
    return lem.SphericalGrid.regular(2.0)


# ---------------------------------------------------------------- conventions
def test_direction_convention():
    assert np.allclose(lem.excitation.direction_vector((0, 0)), [1, 0, 0])
    assert np.allclose(lem.excitation.direction_vector((90, 0)), [0, 1, 0])
    assert np.allclose(lem.excitation.direction_vector((0, 90)), [0, 0, 1])


def test_theta_phi_vectors_orthonormal(grid2):
    t, p = grid2.theta_phi_vectors()
    r = grid2.directions()
    for a, b in ((t, p), (t, r), (p, r)):
        assert np.allclose(np.sum(a * b, -1), 0, atol=1e-12)
    # theta = 90 - el, phi = az: r = t x p ... right-handed (r, theta, phi)
    assert np.allclose(np.cross(r, t)[1:-1], p[1:-1], atol=1e-12)


def test_local_frames_match_legacy():
    n = np.array([[0, 0, 1.0], [-1, 0, 0], [0, -1, 0], [1, 1, 0]]) / np.array([[1], [1], [1], [np.sqrt(2)]])
    u, v, nn = lem.PointSet(np.zeros((4, 3)), n).local_frames()
    assert np.allclose(u[0], [0, -1, 0]) and np.allclose(v[0], [1, 0, 0])   # n = +z: u = x x n
    assert np.allclose(u[1], [0, -1, 0]) and np.allclose(v[1], [0, 0, 1])   # horn facing -x
    assert np.allclose(np.cross(u, v), nn)


def test_pose_matches_scipy_xyz():
    scipy = pytest.importorskip("scipy.spatial.transform")
    r = scipy.Rotation.from_euler("xyz", [30, -20, 75], degrees=True).as_matrix()
    assert np.allclose(lem.Pose.from_euler(30, -20, 75).matrix[:3, :3], r)


def test_solid_angle_weights_sum_to_4pi():
    for step in (1.0, 2.0, 5.0):
        assert lem.SphericalGrid.regular(step).coverage == pytest.approx(4 * np.pi, rel=2e-3)


# ---------------------------------------------------------------- far fields
def test_aperture_gain(square, grid2):
    p = lem.farfield(lem.Antenna(aperture=square), excitation=lem.Uniform((0, 1, 0)),
                     grid=grid2, frequency=F)
    theory = 10 * np.log10(4 * np.pi * (4 * LAM) ** 2 / LAM ** 2)
    assert p.max_directivity() == pytest.approx(theory, abs=0.3)
    assert p.peak_direction_deg()[1] == 90.0


def test_directivity_integrates_to_4pi(square, grid2):
    p = lem.farfield(lem.Antenna(aperture=square), excitation=lem.Uniform((1, 0, 0)),
                     grid=grid2, frequency=F)
    assert np.sum(p.directivity() * grid2.solid_angle_weights()) == pytest.approx(4 * np.pi, rel=1e-9)


def test_radiators_agree_at_broadside(square):
    g = lem.SphericalGrid(np.array([0.0]), np.array([90.0]))
    out = []
    for rad in ("huygens", "magnetic", "electric"):
        p = lem.farfield(lem.Antenna(aperture=square, radiator=rad), excitation=lem.Uniform((0, 1, 0)),
                         grid=g, frequency=F)
        out.append(complex(p.e_theta[0, 0] + p.e_phi[0, 0]))
    assert np.allclose(out, out[0], rtol=1e-9)


def test_finite_radius_tends_to_far_field(square):
    g = lem.SphericalGrid(np.linspace(-180, 180, 37), np.linspace(-90, 90, 19))
    far = lem.farfield(lem.Antenna(aperture=square), excitation=lem.Uniform((0, 1, 0)), grid=g,
                       frequency=F)
    near = lem.farfield(lem.Antenna(aperture=square), excitation=lem.Uniform((0, 1, 0)),
                        grid=lem.SphericalGrid(g.az_deg, g.el_deg, radius=5000.0), frequency=F)
    peak = np.abs(far.e_theta).max()
    assert np.abs(near.e_theta - far.e_theta).max() / peak < 1e-3


def test_near_field_warning(square):
    with pytest.warns(lem.errors.NearFieldWarning):
        lem.farfield(lem.Antenna(aperture=square), excitation=lem.Uniform((0, 1, 0)),
                     grid=lem.SphericalGrid(np.array([0.0]), np.array([90.0]), radius=0.5),
                     frequency=F)


def test_rotated_antenna_rotates_beam(square):
    g = lem.SphericalGrid.regular(2.0)
    p = lem.farfield(lem.Antenna(aperture=square).rotated(y_deg=30), excitation=lem.Uniform((0, 1, 0)),
                     grid=g, frequency=F)
    assert p.peak_direction_deg() == (0.0, 60.0)


def test_steered_excitation(square):
    g = lem.SphericalGrid.regular(2.0)
    p = lem.farfield(lem.Antenna(aperture=square), excitation=lem.Steered((0, 1, 0), (90, 60)),
                     grid=g, frequency=F)
    az, el = p.peak_direction_deg()
    assert (az, el) == (90.0, 60.0)


def test_structure_blocks(square):
    g = lem.SphericalGrid(np.array([0.0]), np.array([90.0]))
    lid = lem.mesh.plate(0.3, 0.3, spacing=0.05).transformed(lem.Pose.from_translation((0, 0, 0.2)))
    p = lem.farfield(lem.Antenna(aperture=square, structure=lid), excitation=lem.Uniform((0, 1, 0)),
                     grid=g, frequency=F)
    assert np.abs(p.e_theta).max() == 0 and np.abs(p.e_phi).max() == 0


# ---------------------------------------------------------------- superposition
def test_beamform_equals_farfield(square, grid2):
    exc = lem.Steered((1, 0, 0), (20, 70))
    ant = lem.Antenna(aperture=square)
    full = lem.farfield(ant, excitation=exc, grid=grid2, frequency=F)
    el = lem.element_farfields(ant, excitation=exc, grid=grid2, frequency=F)
    bf = el.beamform(np.ones(len(el)))
    assert np.allclose(bf.e_theta, full.e_theta) and np.allclose(bf.e_phi, full.e_phi)
    w = np.ones(len(el))
    assert np.real(w @ el.gram() @ w) == pytest.approx(full.radiated_power(), rel=1e-12)


def test_coupling_combine_equals_scattering(square):
    sinks = lem.SphericalGrid.regular(15.0).points(1.5)
    exc = lem.Uniform((0, 1, 0), frame="local")
    plate = lem.mesh.plate(0.2, 0.2, spacing=LAM / 3).transformed(
        lem.Pose.from_euler(x_deg=180).translated((0.1, 0, 0.6)))
    env = lem.Environment(scatterers=[plate])
    direct = lem.scattering(square, sinks, excitation=exc, frequency=F, environment=env, scattering=1)
    cp = lem.coupling(square, sinks, excitation=exc, frequency=F, environment=env, scattering=1)
    assert np.allclose(cp.combine(np.ones(len(square))).e, direct.e)


# ---------------------------------------------------------------- scattering
def test_mirror_against_image_theory():
    """A large plate reflects like the image source (tangential field reversed)."""
    ap = lem.mesh.aperture_grid(2 * LAM, 2 * LAM, spacing=LAM / 4)
    mirror = lem.mesh.plate(0.3, 0.3, spacing=LAM / 8).transformed(
        lem.Pose.from_euler(x_deg=180).translated((0, 0, 0.3)))
    sink = lem.PointSet(np.array([[0, 0, 0.15]]), np.array([[0, 0, 1.0]]))
    scat = lem.scattering(ap, sink, excitation=lem.Uniform((1, 0, 0)), frequency=F,
                          environment=lem.Environment(scatterers=[mirror]), scattering=1,
                          line_of_sight=False)
    image = lem.scattering(ap, lem.PointSet(np.array([[0, 0, 0.45]]), np.array([[0, 0, 1.0]])),
                           excitation=lem.Uniform((1, 0, 0)), frequency=F)
    ex, ex_img = scat.e[0, 0], -image.e[0, 0]
    assert abs(abs(ex) / abs(ex_img) - 1) < 0.02            # finite plate, PO truncation
    assert abs(np.angle(ex / ex_img, deg=True)) < 8


def test_observer_just_in_front_of_surface_is_not_shadowed():
    """Regression: offset shadow rays must stop before observers 1 um above a face."""
    f = 10e9
    body, ap = lem.mesh.horn(58e-3, 58e-3, 128e-3, wall=2e-3, flare_deg=12, spacing=LAM / 2)
    rx_pose = lem.Pose.from_euler(x_deg=90).translated((0, 1.4, 0))
    plate = lem.mesh.plate(0.3, 0.3, spacing=LAM / 2).transformed(
        lem.Pose.from_euler(y_deg=90).rotated(z_deg=45))
    tx = lem.Antenna(aperture=ap, pose=lem.Pose.from_euler(x_deg=90).rotated(z_deg=-90).translated((2.7, 0, 0)))
    env = lem.Environment(blockers=[body.transformed(rx_pose)], scatterers=[plate])
    fs = lem.scattering(tx, ap.transformed(rx_pose), excitation=lem.Uniform((0, 1, 0), frame="local"),
                        frequency=f, environment=env, scattering=1, line_of_sight=False)
    assert np.abs(fs.e).min() > 0


def test_rcs_plate_broadside():
    a = 5 * LAM
    S = lem.monostatic_rcs(lem.mesh.plate(a, a, spacing=LAM / 10), az_deg=0, el_deg=90, frequency=F)
    assert S.rcs("VV")[0] == pytest.approx(10 * np.log10(4 * np.pi * a ** 4 / LAM ** 2), abs=0.05)
    assert S.rcs("HV", db=False)[0] < 1e-20


def test_aperture_projection_cosine(square):
    g = lem.SphericalGrid(np.array([0.0]), np.array([0.0, 30, 60, 90]))
    pr = lem.aperture_projection(lem.Antenna(aperture=square), grid=g, frequency=F)
    assert np.allclose(pr.projected_area.ravel(), (4 * LAM) ** 2 * np.sin(np.radians(g.el_deg)))


# ---------------------------------------------------------------- time domain
def test_time_domain_equals_frequency_domain(square):
    fs, n, f0 = 40e9, 400, 10e9
    t = np.arange(n) / fs
    sinks = lem.PointSet(np.array([[0, 0, 0.5], [0.1, 0.05, 0.8]]), np.array([[0, 0, -1.0]] * 2))
    ts = lem.time_domain.scattering(square, sinks, excitation=lem.Uniform((1, 0, 0)),
                                    signal=np.cos(2 * np.pi * f0 * t), sample_rate=fs)
    fd = lem.scattering(square, sinks, excitation=lem.Uniform((1, 0, 0)), frequency=f0)
    ref = np.real(fd.e[:, None, :] * np.exp(2j * np.pi * f0 * t)[None, :, None])
    assert np.abs(ts.e - ref).max() / np.abs(ref).max() < 1e-10


# ---------------------------------------------------------------- long paths
def test_frames_match_single_frame():
    """Sources and sinks in different frames give the same fields as one global frame (float64)."""
    ap = lem.mesh.aperture_grid(0.3, 0.3, spacing=0.05)
    sinks_global = lem.PointSet(np.array([[5.0, 2.0, 1000.0], [-3.0, 0.0, 1001.0]]), np.tile([0, 0, -1.0], (2, 1)))
    sinks_framed = lem.PointSet(sinks_global.positions - [0, 0, 1000.0], sinks_global.normals,
                                origin=(0, 0, 1000.0))
    a = lem.scattering(ap, sinks_global, excitation=lem.Uniform((1, 0, 0)), frequency=F)
    b = lem.scattering(ap, sinks_framed, excitation=lem.Uniform((1, 0, 0)), frequency=F)
    assert np.allclose(a.e, b.e, rtol=1e-9, atol=0)


# ---------------------------------------------------------------- precision and engines
def test_single_precision_close_to_double(square, grid2):
    kw = dict(excitation=lem.Uniform((0, 1, 0)), grid=grid2, frequency=F)
    d = lem.farfield(lem.Antenna(aperture=square), engine="numpy", precision="double", **kw)
    s = lem.farfield(lem.Antenna(aperture=square), engine="numpy", precision="single", **kw)
    assert np.abs(s.e_theta - d.e_theta).max() / np.abs(d.e_theta).max() < 1e-5


def test_engine_selection():
    assert "numpy" in lem.available_engines()
    assert lem.get_engine("numpy").precision == "double"
    if "drjit" not in lem.available_engines():
        with pytest.raises(lem.errors.EngineUnavailableError):
            lem.get_engine("drjit")


def test_bvh_matches_brute_force():
    xp = NumpyOps()
    body, _ = lem.data.uav_demo()
    v, f = body.vertices, body.triangles
    scene = xp.build_scene(v, f)
    rng = np.random.default_rng(3)
    n = 3000
    o = rng.uniform(v.min(0) - 0.1, v.max(0) + 0.1, (n, 3))
    d = rng.normal(size=(n, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    tmax = rng.uniform(0, 1, n)
    hit = xp.ray_occluded(scene, tuple(o.T), tuple(d.T), tmax, np.ones(n, bool))
    tri = v[f]
    v0, e1, e2 = tri[:, 0], tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    ref = np.zeros(n, bool)
    for i in range(0, n, 100):
        oo, dd = o[i:i + 100, None], d[i:i + 100, None]
        p = np.cross(dd, e2[None])
        det = np.sum(e1[None] * p, -1)
        ok = np.abs(det) > 1e-14
        idet = np.where(ok, 1 / np.where(ok, det, 1), 0)
        tv = oo - v0[None]
        u = np.sum(tv * p, -1) * idet
        q = np.cross(tv, e1[None])
        vv = np.sum(dd * q, -1) * idet
        tt = np.sum(e2[None] * q, -1) * idet
        ref[i:i + 100] = (ok & (u >= 0) & (vv >= 0) & (u + vv <= 1) & (tt > 1e-9)
                          & (tt < tmax[i:i + 100, None])).any(1)
    assert np.array_equal(hit, ref)


# ---------------------------------------------------------------- validation
def test_input_errors(square):
    with pytest.raises(lem.errors.InputError):
        lem.farfield(lem.Antenna(aperture=square), excitation=lem.Uniform((0, 1, 0)),
                     grid=lem.SphericalGrid.regular(10.0), frequency=F, wavelength=LAM)
    with pytest.raises(lem.errors.InputError):
        lem.Antenna(aperture=lem.PointSet(np.zeros((1, 3)), [[0, 0, 1.0]]))     # no areas
    with pytest.raises(lem.errors.InputError):
        lem.Uniform((0, 0, 0))
    with pytest.raises(lem.errors.InputError):
        lem.Antenna(aperture=square, radiator="dipole")
    with pytest.raises(lem.errors.NotSupportedError):
        lem.farfield(lem.Antenna(aperture=square), excitation=lem.Uniform((0, 1, 0)),
                     grid=lem.SphericalGrid.regular(10.0), frequency=F, scattering=4)
    with pytest.raises(lem.errors.NotSupportedError):
        lem.farfield(lem.Antenna(aperture=square), excitation=lem.Uniform((0, 1, 0)),
                     grid=lem.SphericalGrid.regular(10.0), frequency=F,
                     medium=lem.Medium(conductivity=0.01))
    with pytest.raises(lem.errors.InputError):
        lem.excitation.Uniform((1, 0, 0), frame="world")


def test_normal_field_needs_electric_radiator(square):
    with pytest.raises(lem.errors.InputError, match="electric"):
        lem.farfield(lem.Antenna(aperture=square), excitation=lem.Uniform((0, 0, 1)),
                     grid=lem.SphericalGrid.regular(10.0), frequency=F)


def test_results_are_read_only(square):
    p = lem.farfield(lem.Antenna(aperture=square), excitation=lem.Uniform((0, 1, 0)),
                     grid=lem.SphericalGrid.regular(10.0), frequency=F)
    with pytest.raises(ValueError):
        p.e_theta[0, 0] = 1
    with pytest.raises(ValueError):
        square.positions[0, 0] = 1
