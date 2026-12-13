"""The LyceanEM 0.1 compatibility wrappers: 0.1 names, shapes and conventions on the 0.2 models.

Every model wrapper is compared with the 0.2 function it calls, and the
chain a 0.1 script follows (shapes, excitation, model, directivity) is
checked against theory: the aperture gain 4 pi A / lambda^2 [AT ch. 12],
free-space delay and exp(-alpha R) attenuation.

meshio and PyVista are replaced by the stand-ins in this folder where they
are not installed (fake_meshio.py, fake_pyvista.py).
"""
import importlib
import sys
import warnings

import numpy as np
import pytest

import lyceanem as lem
from lyceanem import legacy as L
from lyceanem.errors import InputError, LyceanEMDeprecationWarning, LyceanEMWarning, NotSupportedError

import fake_meshio
import fake_pyvista

F = 10e9
LAM = lem.C0 / F
K0 = 2 * np.pi / LAM


@pytest.fixture(autouse=True)
def legacy_environment(monkeypatch):
    """NumPy engine, stand-ins for missing packages, and deprecation warnings out of the way."""
    if importlib.util.find_spec("meshio") is None:
        monkeypatch.setitem(sys.modules, "meshio", fake_meshio)
    if importlib.util.find_spec("pyvista") is None:
        monkeypatch.setitem(sys.modules, "pyvista", fake_pyvista)
    fake_pyvista.shown.clear()
    monkeypatch.setattr(L.settings, "engine", "numpy")
    monkeypatch.setattr(L.settings, "precision", None)
    monkeypatch.setattr(L.settings, "radiator", "electric")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", LyceanEMDeprecationWarning)
        yield
    L.release()


def modules():
    import lyceanem.base_classes as BC
    import lyceanem.electromagnetics.beamforming as BM
    import lyceanem.electromagnetics.emfunctions as EM
    import lyceanem.geometry.geometryfunctions as GF
    import lyceanem.geometry.targets as TL
    import lyceanem.models.frequency_domain as FD
    import lyceanem.models.time_domain as TD
    return BC, BM, EM, GF, TL, FD, TD


@pytest.fixture
def horn():
    """A 3 x 1 wavelength horn as 0.1 built it: structure, aperture points, antenna object."""
    BC, _, _, _, TL, _, _ = modules()
    structure, aperture = TL.meshedHorn(3 * LAM, LAM, 4 * LAM, LAM, np.radians(10), LAM / 4)
    antenna = BC.antenna_structures(BC.structures([structure]), BC.points([aperture]))
    return structure, aperture, antenna


def new_antenna(aperture_mesh, radiator="electric"):
    return lem.Antenna(aperture=L.to_point_set(aperture_mesh), radiator=radiator)


# ---------------------------------------------------------------- the layer itself
def test_every_legacy_module_imports_and_says_it_is_temporary():
    for name in L._all_legacy_modules():
        module = importlib.import_module(name)
        assert "0.1" in module.__doc__, name


def test_wrappers_warn_once_at_the_callers_line():
    _, _, _, GF, TL, _, _ = modules()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        reflector, pts = TL.meshedReflector(0.1, 0.1, 0.01, 0.05, sides="front")    # one warning
        GF.mesh_rotate(pts, np.radians([0.0, 0.0, 10.0]))
    dep = [w for w in caught if issubclass(w.category, LyceanEMDeprecationWarning)]
    assert len(dep) == 2                       # meshedReflector calls gridedReflectorPoints quietly
    assert all(w.filename == __file__ for w in dep)
    assert "lyceanem.mesh.plate" in str(dep[0].message) and "0.3" in str(dep[0].message)
    assert issubclass(LyceanEMDeprecationWarning, DeprecationWarning)


def test_a_loop_of_legacy_calls_warns_once(horn):
    """Python shows a warning once per line unless the filters change in between."""
    _, _, _, GF, _, FD, _ = modules()
    structure, aperture, _ = horn
    sink = L.point_cloud([[0.0, 0.0, 1.0]])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("default")
        for k in range(3):
            moved = GF.mesh_translate(structure, [0.0, 0.0, -0.01 * k])
            FD.calculate_scattering(aperture, sink, moved, np.array([[0, 1.0, 0]]), wavelength=LAM,
                                    project_vectors=True)
    assert len(caught) == 2


def test_classes_warn_on_construction_and_their_methods_do_not(horn):
    BC = modules()[0]
    structure, aperture, _ = horn
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        antenna = BC.antenna_structures(BC.structures([structure]), BC.points([aperture]))
        n = len(caught)
        antenna.excitation_function(np.array([[0, 1.0, 0]]))
        antenna.rotate_antenna(np.radians([0, 0, 30.0]))
        antenna.export_all_points()
    assert n == 3 and len(caught) == 3
    assert all(w.filename == __file__ for w in caught)


def test_names_without_a_wrapper_explain_themselves():
    import lyceanem.raycasting.rayfunctions as RF
    BC, BM, EM, GF, TL, FD, _ = modules()
    with pytest.raises(NotSupportedError, match="traces rays inside its engines"):
        RF.workchunkingv2
    with pytest.raises(NotSupportedError, match="from_gmsh"):
        TL.parabolic_reflector
    with pytest.raises(NotSupportedError, match="element_farfields"):
        from lyceanem.base_classes import array_pattern  # noqa: F401
    with pytest.raises(NotSupportedError):
        BM.OAMWeights
    with pytest.raises(AttributeError):
        GF.no_such_function
    assert not hasattr(FD, "no_such_function")


def test_missing_meshio_gives_install_hint(monkeypatch):
    TL = modules()[4]
    monkeypatch.setitem(sys.modules, "meshio", None)
    with pytest.raises(ImportError, match="lyceanem\\[legacy\\]"):
        TL.meshedHorn(0.1, 0.1, 0.1, 0.01, 0.1, 0.02)


def test_shared_solver_reuses_meshes_and_follows_settings(horn, monkeypatch):
    structure, _, _ = horn
    a = L.to_triangle_meshes(structure)[0]
    assert L.to_triangle_meshes([structure])[0] is a           # same arrays, same object
    moved = modules()[3].mesh_translate(structure, [0, 0, 1e-3])
    assert L.to_triangle_meshes(moved)[0] is not a
    s = L.solver()
    assert L.solver() is s and s.engine.name == "numpy"
    FD = modules()[5]
    sink = L.point_cloud([[0.0, 0.0, 1.0]])
    for _ in range(2):                                         # same solids: one ray-tracing scene
        FD.calculate_scattering(horn[1], sink, structure, np.array([[0, 1.0, 0]]), wavelength=LAM,
                                project_vectors=True)
    assert len(s._scenes) == 1
    monkeypatch.setattr(L.settings, "precision", "single")
    assert L.solver() is not s and L.solver().engine.precision == "single"
    L.release()
    assert not L._mesh_cache


# ---------------------------------------------------------------- geometry
def test_mesh_rotate_matches_scipy_and_pose_and_leaves_its_input_alone():
    from scipy.spatial.transform import Rotation
    _, _, EM, GF, TL, _, _ = modules()
    _, pts = TL.meshedReflector(0.2, 0.1, 0.01, 0.05, sides="front")
    EM.update_electric_fields(pts, np.ones(len(pts.points)), 0 * pts.points[:, 0],
                              1j * np.ones(len(pts.points)))
    before = pts.points.copy(), pts.point_data["Normals"].copy()
    rotvec = np.radians([20.0, -35.0, 50.0])
    out = GF.mesh_rotate(pts, rotvec)
    R = Rotation.from_rotvec(rotvec).as_matrix()
    assert np.allclose(out.points, before[0] @ R.T)
    assert np.allclose(out.point_data["Normals"], before[1] @ R.T)
    assert np.allclose(out.cell_data["Normals"][0], np.tile(R[:, 2], (len(out.cells[0].data), 1)))
    assert np.allclose(EM.extract_electric_fields(out), np.tile([1, 0, 1j], (len(pts.points), 1)) @ R.T)
    assert np.array_equal(pts.points, before[0]) and np.array_equal(pts.point_data["Normals"], before[1])
    assert out.point_data["Ex-Real"].shape == pts.point_data["Ex-Real"].shape == (len(pts.points), 1)
    # one axis at a time is what lem.Pose does; a matrix and a centre are accepted
    single = GF.mesh_rotate(pts, np.radians([0.0, 90.0, 0.0]))
    assert np.allclose(single.points, lem.Pose.from_euler(y_deg=90).apply(pts.points))
    c = np.array([0.3, 0.0, 0.1])
    about = GF.mesh_rotate(pts, R, rotation_centre=c.reshape(3, 1))
    assert np.allclose(about.points, (before[0] - c) @ R.T + c)
    with pytest.raises(ValueError):
        GF.mesh_rotate(pts, np.zeros((2, 2)))


def test_moving_a_field_mesh_refreshes_its_spherical_data():
    _, _, EM, GF, TL, _, _ = modules()
    field = TL.spherical_field(np.linspace(-180, 180, 13), np.linspace(-90, 90, 7), field_radius=2.0)
    n = len(field.points)
    EM.update_electric_fields(field, np.zeros(n), np.zeros(n), np.ones(n))
    EM.Exyz_to_EthetaEphi(field)
    turned = GF.mesh_rotate(field, np.radians([90.0, 0.0, 0.0]))
    r, th, ph = L.spherical_coordinates(turned.points)
    assert np.allclose(turned.point_data["theta_(Radians)"], th)
    E = EM.extract_electric_fields(turned)
    assert np.allclose(E, np.tile([0, -1, 0], (n, 1)), atol=1e-12)        # z turned onto -y
    et = turned.point_data["E(theta)-Real"]
    assert np.allclose(et, -np.cos(th) * np.sin(ph), atol=1e-12)          # E . theta_hat again
    shifted = GF.mesh_translate(field, [0.0, 0.0, 1.0])
    assert np.allclose(shifted.point_data["Radial_Distance_(m)"],
                       np.linalg.norm(field.points + [0, 0, 1.0], axis=1))


def test_areas_and_normals():
    _, _, _, GF, TL, _, _ = modules()
    box = TL.rectReflector(0.3, 0.2, 0.1)
    bare = L.meshio().Mesh(box.points, [("triangle", box.cells[0].data)])
    with_data = GF.compute_normals(GF.compute_areas(bare))
    surface = 2 * (0.3 * 0.2 + 0.3 * 0.1 + 0.2 * 0.1)
    assert with_data.point_data["Area"].sum() == pytest.approx(surface)
    assert with_data.cell_data["Area"][0].sum() == pytest.approx(surface)
    assert np.allclose(np.linalg.norm(with_data.point_data["Normals"], axis=1), 1.0)
    centre = with_data.points.mean(axis=0)
    cells = GF.cell_centroids(with_data)
    outward = np.sum(cells.point_data["Normals"] * (cells.points - centre), axis=1)
    assert np.all(outward > 0)                                 # closed box, outward winding
    assert "Area" not in bare.point_data                       # the input was not edited
    assert GF.locate_cell_index(with_data) == 0
    quad = L.meshio().Mesh(np.array([[0, 0, 0], [2, 0, 0], [2, 1, 0], [0, 1, 0.0]]),
                           [("quad", np.array([[0, 1, 2, 3]]))])
    q = GF.compute_normals(GF.compute_areas(quad))
    assert q.cell_data["Area"][0][0] == pytest.approx(2.0) and np.allclose(q.point_data["Area"], 0.5)
    assert np.allclose(q.point_data["Normals"], [0, 0, 1])
    cloud = GF.compute_normals(L.point_cloud([[0, 0, 2.0], [3.0, 0, 0]]))
    assert np.allclose(cloud.point_data["Normals"], [[0, 0, 1], [1, 0, 0]])


def test_spherical_field_order_areas_and_angles():
    TL = modules()[4]
    az, el = np.linspace(-180, 180, 37), np.linspace(-90, 90, 19)
    field = TL.spherical_field(az, el, field_radius=3.0)
    pts = field.points.reshape(19, 37, 3)                      # [elevation, azimuth]
    assert np.allclose(pts, 3.0 * lem.SphericalGrid(az, el).directions())
    assert np.allclose(field.point_data["Normals"], -field.points / 3.0)      # inward by default
    assert field.point_data["Area"].sum() == pytest.approx(4 * np.pi * 9.0, rel=3e-3)   # 10 deg steps
    assert np.allclose(field.point_data["theta_(Radians)"].reshape(19, 37)[:, 0], np.radians(90 - el))
    assert np.allclose(field.point_data["phi_(Radians)"].reshape(19, 37)[0], np.radians(az))
    assert len(field.cells[0].data) == 2 * 18 * 36
    outward = TL.spherical_field(az, el, outward_normals=True)
    assert np.allclose(outward.point_data["Normals"], outward.points)
    # angles 0.2's grid does not take still work, with 0.1's flat-triangle areas
    wide = TL.spherical_field(np.linspace(0, 360, 73), el, True, 1.0)
    assert wide.point_data["Area"].sum() == pytest.approx(4 * np.pi, rel=2e-2)


def test_shapes_keep_their_0_1_form(horn):
    BC, _, _, _, TL, _, _ = modules()
    structure, aperture, _ = horn
    assert aperture.point_data["Area"].sum() == pytest.approx(3 * LAM * LAM)
    assert np.allclose(aperture.point_data["Normals"], [0, 0, 1])
    assert structure.cells[0].type == "triangle" and structure.points[:, 2].max() <= 1e-9
    reflector, pts = TL.meshedReflector(0.3, 0.3, 6e-3, LAM / 2, sides="front")
    assert reflector.points[:, 2].max() == pytest.approx(-TL.EPSILON)
    assert reflector.points[:, 2].min() == pytest.approx(-6e-3 - TL.EPSILON)
    assert np.allclose(pts.points[:, 2], 0) and pts.point_data["Area"].sum() == pytest.approx(0.09)
    assert len(L.triangles_of(pts)) > 0 and np.allclose(pts.point_data["Normals"], [0, 0, 1])
    centre = TL.gridedReflectorPoints(0.3, 0.2, 0.01, 0.05, sides="centres")
    assert len(centre.points) == 1 and centre.point_data["Area"][0] == pytest.approx(0.06)
    with pytest.raises(NotSupportedError):
        TL.meshedHorn(0.1, 0.1, 0.1, 0.01, 0.1, 0.02, sides="all")


def test_uav_demo_data():
    import lyceanem.tests.reflectordata as data
    body = data.UAV_Demo(LAM / 2)
    array = data.UAV_Demo_Aperture(LAM / 2)
    new_body, new_array = lem.data.uav_demo(aperture_spacing=LAM / 2)
    assert len(L.triangles_of(body)) == len(new_body)
    assert np.allclose(array.points, new_array.positions)
    assert np.allclose(array.point_data["Area"], new_array.areas)
    assert {"Normals", "Area"} <= set(body.point_data) and "Normals" in body.cell_data


def test_containers_move_and_export(horn):
    BC, _, _, GF, TL, _, _ = modules()
    structure, aperture, antenna = horn
    rot = np.radians([90.0, 0.0, 0.0])
    antenna.rotate_antenna(rot)
    antenna.translate_antenna(np.array([1.0, 2.0, 3.0]))
    expect = GF.mesh_translate(GF.mesh_rotate(aperture, rot), [1.0, 2.0, 3.0])
    out = antenna.export_all_points()
    assert np.allclose(out.points, expect.points)
    assert np.allclose(out.point_data["Normals"], [0, -1, 0])
    assert out.point_data["Area"].shape == (len(aperture.points), 1)        # as 0.1 exported it
    solids = antenna.export_all_structures()
    assert len(solids) == 1 and np.allclose(solids[0].points.mean(axis=0)[1], 2 + 2 * LAM, atol=LAM)
    two = BC.points([aperture, aperture])
    assert len(two.export_points().points) == 2 * len(aperture.points)
    assert len(two.export_points(point_index=[1]).points) == len(aperture.points)
    both = BC.structures([structure, TL.rectReflector(0.1, 0.1, 0.01)])
    merged = both.export_combined_meshio()
    assert len(merged.cells[0].data) == len(structure.cells[0].data) + 12
    posed = BC.structures([structure])
    posed.rotate_euler(0, 0, 90)
    assert np.allclose(L.to_triangle_meshes(posed)[0].vertices,
                       lem.Pose.from_euler(z_deg=90).apply(structure.points))
    new = antenna.to_antenna()
    assert isinstance(new, lem.Antenna) and len(new.aperture) == len(aperture.points)
    with pytest.raises(NotSupportedError):
        both.triangles_base_raycaster()


# ---------------------------------------------------------------- excitations
def test_excitation_function_is_the_0_2_excitation_in_rms(horn):
    _, _, EM, GF, _, _, _ = modules()
    _, aperture, antenna = horn
    turned = GF.mesh_rotate(aperture, np.radians([90.0, 0.0, 0.0]))         # normals along -y
    ps = L.to_point_set(turned)
    for pol in ((1, 0, 0), (0, 1, 0), (0.3, 1j, 0)):
        w = EM.excitation_function(turned, np.array([pol], complex), transmit_power=0.25)
        ref = lem.Uniform(pol, power=0.25, frame="local").resolve(
            ps, wavelength=LAM, radiator="electric", eta=L.ETA_LEGACY)
        assert np.allclose(w, ref / np.sqrt(2))                             # peak to RMS
        assert np.sum(np.sum(np.abs(w) ** 2, axis=1) * ps.areas) / L.ETA_LEGACY == pytest.approx(0.25)
    assert np.allclose(antenna.excitation_function(np.array([[0, 1.0, 0]])),
                       EM.excitation_function(aperture, np.array([[0, 1.0, 0]])))
    g = EM.excitation_function(aperture, np.array([[0, 0, 1.0]]), local_projection=False)
    assert np.allclose(g[:, :2], 0) and np.all(g[:, 2].real > 0)
    with pytest.raises(InputError):
        EM.excitation_function(aperture, np.array([[1.0, 0, 0]]), phase_shift="sideways")


def test_steering_weights(horn):
    _, BM, EM, _, _, _, _ = modules()
    _, aperture, _ = horn
    pos = aperture.points
    s = np.array([0.3, -0.2, 0.9])
    w = BM.WavefrontWeights(pos, s, LAM)
    # 0.1's formula, written out: phase of the extra path to a point 1e9 m away along s
    d = np.linalg.norm(pos - 1e9 * s, axis=1)
    old = np.exp(1j * K0 * (d - d.min()))
    assert np.allclose(w, old, atol=1e-4) and np.allclose(np.abs(w), 1)      # 1e9 m rounds to 1e-7 m
    az, el = np.degrees(np.arctan2(s[1], s[0])), np.degrees(np.arcsin(s[2] / np.linalg.norm(s)))
    new = lem.beamforming.wavefront_weights(pos, (az, el), wavelength=LAM)
    assert np.allclose(w * np.conj(w[0]), new * np.conj(new[0]))
    steered = EM.excitation_function(aperture, np.array([[0, 1.0, 0]]), phase_shift="wavefront",
                                     wavelength=LAM, steering_vector=s)
    ref = lem.Steered((0, 1, 0), direction_deg=(az, el), frame="local").resolve(
        L.to_point_set(aperture), wavelength=LAM, radiator="electric", eta=L.ETA_LEGACY)
    ratio = steered[:, 0] / ref[:, 0]
    assert np.allclose(np.abs(ratio), 1 / np.sqrt(2)) and np.allclose(ratio, ratio[0])
    focus = np.array([[0.0, 0.02, 0.3]])
    c = BM.ArbitaryCoherenceWeights(pos, focus, LAM)
    arrive = c.ravel() * np.exp(-1j * K0 * np.linalg.norm(pos - focus, axis=1))
    assert c.shape == (len(pos), 1) and abs(arrive.sum()) == pytest.approx(len(pos))


# ---------------------------------------------------------------- models
def test_calculate_farfield_is_lem_farfield_and_meets_the_aperture_gain(horn):
    BC, _, _, _, _, FD, _ = modules()
    _, aperture, antenna = horn
    az, el = np.linspace(-180, 180, 91), np.linspace(-90, 90, 46)
    w = antenna.excitation_function(np.array([[0, 1.0, 0]]), wavelength=LAM)
    et, ep = FD.calculate_farfield(antenna.export_all_points(), antenna, w, az_range=az,
                                   el_range=el, wavelength=LAM, farfield_distance=20,
                                   project_vectors=False, beta=K0)
    assert et.shape == ep.shape == (46 * 91,)
    ref = lem.farfield(new_antenna(aperture), excitation=lem.PerPoint(w),
                       grid=lem.SphericalGrid(az, el), wavelength=LAM, engine="numpy",
                       environment=lem.Environment(blockers=L.to_triangle_meshes(antenna)))
    assert np.allclose(et.reshape(46, 91), ref.e_theta) and np.allclose(ep.reshape(46, 91), ref.e_phi)
    # the 0.1 way to a directivity: antenna_pattern, then its directivity
    pattern = BC.antenna_pattern(azimuth_resolution=91, elevation_resolution=46)
    pattern.pattern[:, :, 0], pattern.pattern[:, :, 1] = et.reshape(46, 91), ep.reshape(46, 91)
    d_total = pattern.directivity()[2]
    i, j = np.unravel_index(np.argmax(d_total), d_total.shape)
    assert el[i] == pytest.approx(90.0)                                     # the horn faces +z
    # an electric-current sheet of area A has broadside directivity 4 pi A / lambda^2 x (2/2):
    # all three radiators agree at broadside [AT ch. 12]; 3 x 1 wavelengths -> 15.76 dBi
    assert 10 * np.log10(d_total.max()) == pytest.approx(10 * np.log10(4 * np.pi * 3.0), abs=0.6)


def test_calculate_farfield_takes_any_angle_order(horn):
    FD = modules()[5]
    _, aperture, _ = horn
    e = np.array([[0, 1.0, 0]])
    az, el = np.linspace(-180, 180, 13), np.linspace(-90, 90, 7)
    et, ep = FD.calculate_farfield(aperture, None, e, az_range=az, el_range=el, wavelength=LAM,
                                   project_vectors=True)
    az2, el2 = np.linspace(0, 360, 13), el[::-1]
    et2, ep2 = FD.calculate_farfield(aperture, None, e, az_range=az2, el_range=el2,
                                     wavelength=LAM, project_vectors=True)
    back = [int(np.argmin(np.abs(((az2 - a + 180) % 360) - 180))) for a in az]
    assert np.allclose(et2.reshape(7, 13)[::-1][:, back], et.reshape(7, 13))
    assert np.allclose(ep2.reshape(7, 13)[::-1][:, back], ep.reshape(7, 13))
    default = FD.calculate_farfield(aperture, None, e, wavelength=LAM)[0]
    assert default.shape == (19 * 19,)


def test_element_patterns_superpose_and_feed_the_beam_map(horn):
    _, BM, _, _, _, FD, _ = modules()
    _, aperture, antenna = horn
    az, el = np.linspace(-180, 180, 37), np.linspace(-90, 90, 19)
    w = antenna.excitation_function(np.array([[0, 1.0, 0]]), wavelength=LAM)
    args = (antenna.export_all_points(), antenna, w)
    kw = dict(az_range=az, el_range=el, wavelength=LAM)
    et_e, ep_e = FD.calculate_farfield(*args, elements=True, **kw)
    et, ep = FD.calculate_farfield(*args, **kw)
    n = len(aperture.points)
    assert et_e.shape == (n, 19 * 37) and np.allclose(et_e.sum(axis=0), et)
    assert np.allclose(ep_e.sum(axis=0), ep)
    Et, Ep = et_e.reshape(n, 19, 37), ep_e.reshape(n, 19, 37)
    dmap = BM.MaximumDirectivityMap(Et, Ep, aperture, LAM, az, el)
    elements = lem.ElementPatterns(lem.SphericalGrid(az, el), Et, Ep, F, aperture.points)
    ref = lem.beamforming.maximum_directivity_map(elements)
    assert dmap.shape == (19, 37, 3) and np.allclose(dmap[:, :, 2], ref.d_total)
    assert np.allclose(dmap[:, :, 0], ref.d_theta) and np.allclose(dmap[:, :, 1], ref.d_phi)
    part = BM.MaximumDirectivityMap(Et, Ep, aperture.points, LAM, az, el, az_index=[0, 5],
                                    elev_index=[9])
    assert part.shape == (1, 2, 3) and np.allclose(part[0, 1], dmap[9, 5])
    se = BM.Steering_Efficiency(dmap[:, :, 0], dmap[:, :, 1], dmap[:, :, 2],
                                np.radians(10), np.radians(10), 4 * np.pi)
    assert se[2] == pytest.approx(ref.steering_efficiency(threshold_db=3))
    assert 0 < se[2] < 100
    partial = BM.Steering_Efficiency(dmap[:, :, 0], dmap[:, :, 1], dmap[:, :, 2],
                                     np.radians(10), np.radians(10), 2 * np.pi)
    counted = np.sum(dmap[:, :, 2] >= dmap[:, :, 2].max() / 10 ** 0.3)
    assert partial[2] == pytest.approx(100 * counted * np.radians(10) ** 2 / (2 * np.pi))
    egc = BM.EGCWeights(Et, Ep, np.array([30.0, 20.0]), az_range=az, elev_range=el)
    assert np.allclose(egc, lem.beamforming.egc_weights(elements, (30, 20), component="theta"))
    with pytest.raises(NotSupportedError):
        BM.MaximumDirectivityMap(Et, Ep, aperture, LAM, az, el, phase_resolution=4)


def test_calculate_scattering_is_lem_scattering_and_coupling(horn):
    _, _, _, GF, TL, FD, _ = modules()
    _, aperture, antenna = horn
    w = antenna.excitation_function(np.array([[0, 1.0, 0]]), wavelength=LAM, transmit_power=2.0)
    sinks = GF.mesh_translate(TL.gridedReflectorPoints(0.1, 0.1, 0.01, 0.05, "front"), [0, 0.02, 0.6])
    ex, ey, ez = FD.calculate_scattering(aperture, sinks, antenna, w, wavelength=LAM, beta=K0,
                                         cuda=True, chunks=4)
    env = lem.Environment(blockers=L.to_triangle_meshes(antenna))
    ref = lem.scattering(new_antenna(aperture), L.to_point_set(sinks, role="sinks"),
                         excitation=lem.PerPoint(w), wavelength=LAM, environment=env,
                         engine="numpy")
    assert ex.shape == (len(sinks.points),)
    assert np.allclose(np.stack([ex, ey, ez], 1), ref.e)
    cx, cy, cz = FD.calculate_scattering(aperture, sinks, antenna, w, wavelength=LAM, elements=True)
    assert cx.shape == (len(aperture.points), len(sinks.points))
    assert np.allclose(cx.sum(axis=0), ex) and np.allclose(cy.sum(axis=0), ey)
    # one vector in the local frame is the per-point field it stands for
    one = FD.calculate_scattering(aperture, sinks, None, np.array([[0, 1.0, 0]]), wavelength=LAM,
                                  project_vectors=True)
    ps = L.to_point_set(aperture)
    full = FD.calculate_scattering(aperture, sinks, None, ps.local_frames()[1], wavelength=LAM)
    assert np.allclose(one, full)
    rows = np.array([[1.0, 0, 0], [0, 1.0, 0]])
    mx, my, mz = FD.calculate_scattering(aperture, sinks, None, rows, wavelength=LAM, multiE=True)
    assert mx.shape == (2, len(sinks.points)) and np.allclose([mx[1], my[1], mz[1]], one)
    with pytest.raises(InputError):
        FD.calculate_scattering(aperture, sinks, None, np.ones((5, 3)), wavelength=LAM)


def test_solids_block_and_scatter_points_scatter(horn):
    BC, _, _, GF, TL, FD, _ = modules()
    _, aperture, _ = horn
    e = np.array([[0, 1.0, 0]])
    sink = L.point_cloud([[0.0, 0.0, 1.0]], [[0, 0, -1.0]])
    clear = FD.calculate_scattering(aperture, sink, None, e, wavelength=LAM, project_vectors=True)
    wall, _ = TL.meshedReflector(0.6, 0.6, 0.01, 0.1, sides="front")
    wall = GF.mesh_translate(wall, [0, 0, 0.5])
    shadowed = FD.calculate_scattering(aperture, sink, BC.structures([wall]), e, wavelength=LAM,
                                       project_vectors=True)
    assert np.linalg.norm(clear) > 0 and np.linalg.norm(shadowed) == 0
    # a mirror beside the path: the scattered field is the 0.2 model's, from the triangles given
    plate, pts = TL.meshedReflector(0.6, 0.6, 0.01, LAM / 4, sides="front")
    turn = np.radians([-90.0, 0.0, 0.0])                                  # face +y
    plate, pts = (GF.mesh_translate(GF.mesh_rotate(m, turn), [0, -0.3, 0.5]) for m in (plate, pts))
    got = FD.calculate_scattering(aperture, sink, BC.structures([plate]), e, scatter_points=pts,
                                  wavelength=LAM, scattering=1, los=False, project_vectors=True)
    mirror = L.scatter_surface(pts)
    assert np.allclose(mirror.normals, [0, 1, 0])
    ps = L.to_point_set(aperture)
    ref = lem.scattering(lem.Antenna(aperture=ps, radiator="electric"),
                         L.to_point_set(sink, role="sinks"),
                         excitation=lem.PerPoint(ps.local_frames()[1]),
                         wavelength=LAM, scattering=1, line_of_sight=False, engine="numpy",
                         environment=lem.Environment(blockers=L.to_triangle_meshes(plate),
                                                     scatterers=[mirror]))
    assert np.allclose(np.stack(got, 1), ref.e)
    # image theory for a conducting plane [AEE §7.4]: the reflection at r is minus the mirrored
    # direct field at the mirror image of r. The plate spans about three Fresnel zones each way,
    # so its edges leave a ripple of a few per cent.
    image = L.point_cloud([[0.0, -0.6, 1.0]], [[0, 0, -1.0]])
    direct = np.array(FD.calculate_scattering(aperture, image, None, e, wavelength=LAM,
                                              project_vectors=True)).ravel()
    expect = -np.array([1, -1, 1]) * direct
    assert np.linalg.norm(np.ravel(got) - expect) < 0.15 * np.linalg.norm(expect)
    # reversed winding is put right from the normals; a bare cloud makes every solid scatter
    flipped = L.meshio().Mesh(pts.points, [("triangle", pts.cells[0].data[:, ::-1])],
                              point_data={"Normals": pts.point_data["Normals"]})
    assert np.allclose(L.scatter_surface(flipped).normals, [0, 1, 0])
    cloud = L.point_cloud(pts.points, pts.point_data["Normals"], pts.point_data["Area"])
    with pytest.warns(LyceanEMWarning, match="every solid"):
        FD.calculate_scattering(aperture, sink, BC.structures([plate]), e, scatter_points=cloud,
                                wavelength=LAM, scattering=1, los=False, project_vectors=True)
    with pytest.raises(InputError):
        FD.calculate_scattering(aperture, sink, None, e, wavelength=LAM, scattering=1)


def test_alpha_and_beta_set_the_medium(horn):
    FD = modules()[5]
    _, aperture, _ = horn
    e = np.array([[0, 1.0, 0]])
    R = 300 * LAM
    sink = L.point_cloud([[0.0, 0.0, R]], [[0, 0, -1.0]])
    kw = dict(wavelength=LAM, project_vectors=True)
    free = np.array(FD.calculate_scattering(aperture, sink, None, e, **kw))
    same = np.array(FD.calculate_scattering(aperture, sink, None, e, beta=K0, **kw))
    assert np.allclose(free, same)
    alpha = 0.05
    lossy = np.array(FD.calculate_scattering(aperture, sink, None, e, alpha=alpha, beta=K0, **kw))
    # far from the aperture every path is close to R long: exp(-alpha R) [AEE §4.3]
    assert np.linalg.norm(lossy) / np.linalg.norm(free) == pytest.approx(np.exp(-alpha * R), rel=2e-3)
    medium, wave = L.medium(alpha, K0, LAM)
    assert medium.propagation_constant(wave["frequency"]) == pytest.approx(alpha + 1j * K0, rel=1e-9)
    dense = np.array(FD.calculate_scattering(aperture, sink, None, e, beta=2 * K0, **kw))
    phase = np.angle(dense[0] / free[0])                                   # local v is global x
    assert np.exp(1j * phase) == pytest.approx(np.exp(-1j * K0 * R), abs=0.05)   # k doubles
    with pytest.raises(NotSupportedError):                                 # no far field with loss
        FD.calculate_farfield(aperture, None, e, alpha=alpha, **kw)
    with pytest.warns(LyceanEMWarning, match="ignored"):
        FD.calculate_scattering(aperture, sink, None, e, permittivity=2 * 8.854e-12, **kw)


def test_aperture_projection_is_the_projected_area(horn):
    BC, _, _, GF, TL, FD, _ = modules()
    _, aperture, antenna = horn
    az, el = np.linspace(-180, 180, 37), np.linspace(-90, 90, 19)
    envelope, pcd = FD.aperture_projection(aperture, wavelength=LAM, az_range=az, elev_range=el,
                                           farfield_distance=5.0)
    area = 3 * LAM * LAM
    assert envelope.shape == (19, 37)
    # a flat aperture facing +z projects A sin(el) upwards and nothing downwards [Hannan 1964]
    expect = 4 * np.pi * area * np.clip(np.sin(np.radians(el)), 0, None) / LAM ** 2
    assert np.allclose(envelope, expect[:, None] * np.ones(37), atol=1e-9 * expect.max())
    assert np.allclose(pcd.point_data["Projected_Area"].reshape(19, 37) * 4 * np.pi / LAM ** 2, envelope)
    assert np.allclose(np.linalg.norm(pcd.points, axis=1), 5.0)
    assert pcd.point_data["Directivity_Envelope_(dBi)"].max() == pytest.approx(10 * np.log10(4 * np.pi * 3))
    # a triangle mesh works as the aperture too, and a structure in front shadows it
    face = TL.gridedReflectorPoints(3 * LAM, LAM, 0.0, LAM / 2, "front")
    from_triangles, _ = FD.aperture_projection(face, wavelength=LAM, az_range=az, elev_range=el)
    assert np.allclose(from_triangles, envelope, atol=1e-9 * expect.max())
    lid = GF.mesh_translate(TL.rectReflector(1.0, 1.0, 0.01), [0, 0, 0.2])
    shadowed, _ = FD.aperture_projection(aperture, environment=BC.structures([lid]),
                                         wavelength=LAM, az_range=az, elev_range=el)
    assert shadowed[-1].max() == 0 and shadowed.max() < envelope.max()


def test_time_domain_wrapper(horn):
    _, _, _, _, _, _, TD = modules()
    _, aperture, _ = horn
    fs, n = 80e9, 256
    t = np.arange(48) / fs
    pulse = np.sin(2 * np.pi * F * t) * np.hanning(len(t))
    R = 0.45
    sinks = L.point_cloud([[0.0, 0.0, R], [0.0, 0.01, R]], [[0, 0, -1.0]] * 2)
    e = np.array([[0, 1.0, 0]])
    ex, ey, ez, wake = TD.calculate_scattering(aperture, sinks, pulse, None, e, wavelength=LAM,
                                               sampling_freq=fs, num_samples=n, los=True)
    assert ex.shape == ey.shape == ez.shape == (n,)
    ps = L.to_point_set(aperture)
    ref = lem.time_domain.scattering(
        lem.Antenna(aperture=ps, radiator="electric"), L.to_point_set(sinks, role="sinks"),
        excitation=lem.PerPoint(ps.local_frames()[1]),
        signal=pulse, sample_rate=fs, num_samples=n, engine="numpy")
    assert np.allclose(np.stack([ex, ey, ez], 1), ref.e.sum(axis=0))
    nearest = np.min(np.linalg.norm(sinks.points[:, None, :] - aperture.points[None], axis=2))
    assert wake == pytest.approx(nearest / lem.C0)
    # the pulse arrives after the free-space delay: its envelope peaks at R / c + half its length
    energy = ex ** 2 + ey ** 2 + ez ** 2
    centre = np.sum(np.arange(n) * energy) / np.sum(energy) / fs
    assert centre == pytest.approx(R / lem.C0 + t[-1] / 2, abs=2 / F)
    # 0.1's default leaves the line of sight out: with no scattering nothing arrives
    dark = TD.calculate_scattering(aperture, sinks, pulse, None, e, wavelength=LAM,
                                   sampling_freq=fs, num_samples=n)
    assert np.all(dark[0] == 0) and dark[3] == 0.0
    per = TD.calculate_scattering(aperture, sinks, pulse, None, e, wavelength=LAM, elements=True,
                                  sampling_freq=fs, num_samples=n, los=True)
    assert per[0].shape == (len(aperture.points), 2, n)
    assert np.allclose(per[0].sum(axis=(0, 1)), ex, atol=1e-9 * np.abs(ex).max())
    with pytest.raises(InputError):
        TD.calculate_scattering(aperture, sinks, pulse, None, e, num_samples=10, los=True)


# ---------------------------------------------------------------- fields on meshes
def test_sampled_fields_give_the_pattern_directivity(horn):
    """0.1's validation chain: fields on a sphere, PoyntingVector, Directivity (example 08)."""
    _, _, EM, _, TL, FD, _ = modules()
    _, aperture, antenna = horn
    az, el = np.linspace(-180, 180, 91), np.linspace(-90, 90, 46)
    R = 400 * LAM                                               # 2 D^2 / lambda = 20 wavelengths
    sphere = TL.spherical_field(az, el, outward_normals=True, field_radius=R)
    w = antenna.excitation_function(np.array([[0, 1.0, 0]]), wavelength=LAM, transmit_power=1.0)
    ex, ey, ez = FD.calculate_scattering(antenna.export_all_points(), sphere, antenna, w,
                                         wavelength=LAM)
    field = EM.field_magnitude_phase(EM.Directivity(EM.PoyntingVector(
        EM.update_electric_fields(sphere, ex, ey, ez))))
    assert field.point_data["Ex-Real"].shape == (len(sphere.points), 1)
    d = field.point_data["D(Total)"].reshape(46, 91)
    et, ep = FD.calculate_farfield(antenna.export_all_points(), antenna, w, az_range=az,
                                   el_range=el, wavelength=LAM)
    from lyceanem.electromagnetics.beamforming import directivity_transform
    ref = directivity_transform(et.reshape(46, 91), ep.reshape(46, 91), az, el)
    assert 10 * np.log10(d.max()) == pytest.approx(10 * np.log10(ref[3][2]), abs=0.05)
    assert np.allclose(d, ref[2], atol=2e-2 * ref[2].max())
    assert np.allclose(field.point_data["D(theta)"] + field.point_data["D(phi)"], d.ravel())
    # RMS amplitudes in, RMS out: |E|^2 / eta summed over the sphere is the transmit power
    # asked of excitation_function [AT ch. 2], to the accuracy of a 4 degree grid (0.95 W here)
    s = field.point_data["Poynting_Vector_(Magnitude_(W/m2))"].ravel()
    power = np.sum(s * field.point_data["Area"])
    assert power == pytest.approx(1.0, rel=0.1)
    assert np.allclose(field.point_data["Ey-Magnitude"], np.abs(ey))
    # areas already on the mesh are kept (0.1 recomputed them)
    assert np.allclose(field.point_data["Area"], sphere.point_data["Area"])
    back = EM.EthetaEphi_to_Exyz(L.copy_mesh(field))
    radial = np.sum(EM.extract_electric_fields(field) * field.points / R, axis=1)
    assert np.allclose(EM.extract_electric_fields(back),
                       EM.extract_electric_fields(field) - radial[:, None] * field.points / R)
    assert np.allclose(EM.field_vectors(field), np.abs(EM.extract_electric_fields(field)))


def test_poynting_with_h_and_beamform():
    _, BM, EM, _, _, _, _ = modules()
    cloud = L.point_cloud(np.eye(3), np.eye(3))
    EM.update_electric_fields(cloud, [1.0, 0, 0], [0, 2.0, 0], [0, 0, 0])
    for name, v in (("Hx", [0, 0, 0]), ("Hy", [1 / 377.0, 0, 0]), ("Hz", [0, 0, 0])):
        cloud.point_data[f"{name}-Real"], cloud.point_data[f"{name}-Imag"] = np.array(v), np.zeros(3)
    s = EM.PoyntingVector(cloud).point_data["Poynting_Vector_(Magnitude_(W/m2))"]
    assert s.shape == (3, 1) and s[0, 0] == pytest.approx(1 / 377.0) and s[1, 0] == 0
    a, b = L.point_cloud(np.eye(3), np.eye(3)), L.point_cloud(np.eye(3), np.eye(3))
    EM.update_electric_fields(a, [1, 0, 0], [0, 1, 0], [0, 0, 1])
    EM.update_electric_fields(b, [1j, 0, 0], [0, 0, 0], [0, 0, 2])
    total = BM.Beamform([a, b], np.array([1.0, 1j]))
    assert np.allclose(EM.extract_electric_fields(total), np.diag([1 - 1, 1, 1 + 2j]))
    assert total.point_data["Ex-Real"].shape == (3,)


def test_antenna_pattern_class():
    BC = modules()[0]
    p = BC.antenna_pattern(azimuth_resolution=73, elevation_resolution=37, arbitary_pattern=True)
    assert p.pattern.shape == (37, 73, 2) and p.az_mesh.shape == (37, 73)
    assert np.allclose(p.directivity()[2], 1.0, atol=5e-3)                  # isotropic
    half = BC.antenna_pattern(73, 37, arbitary_pattern=True, arbitary_pattern_type="zhalfspace")
    assert half.directivity()[3][2] == pytest.approx(2.0, rel=5e-2)         # half the sphere
    before = p.pattern.copy()
    p.transmute_pattern("ExEyEz")
    assert p.pattern.shape == (37, 73, 3) and p.arbitary_pattern_format == "ExEyEz"
    assert np.allclose(np.sum(np.abs(p.pattern) ** 2, axis=-1), 1.0, atol=1e-6)
    p.transmute_pattern("Etheta/Ephi")
    assert np.allclose(p.pattern, before, atol=1e-6)
    assert np.allclose(p.cartesian_points(), lem.SphericalGrid(p.az_mesh[0], p.elev_mesh[:, 0])
                       .directions().reshape(-1, 3), atol=1e-6)
    mesh = half.pattern_mesh()
    assert mesh.point_data["D(Total)"].max() == pytest.approx(2.0, rel=5e-2)
    assert isinstance(half.to_farfield_pattern(), lem.FarfieldPattern)
    with pytest.raises(NotSupportedError):
        BC.antenna_pattern(file_location="pattern.dat")
    with pytest.raises(NotSupportedError):
        half.rotate_pattern(np.eye(3))


# ---------------------------------------------------------------- plotting and PyVista
@pytest.fixture
def fake(monkeypatch):
    monkeypatch.setitem(sys.modules, "pyvista", fake_pyvista)
    fake_pyvista.shown.clear()
    return fake_pyvista


def test_pattern_plots_draw_with_pyvista(fake):
    BC, BM, _, _, _, _, _ = modules()
    p = BC.antenna_pattern(azimuth_resolution=37, elevation_resolution=19, arbitary_pattern=True,
                           arbitary_pattern_type="xhalfspace")
    for kind in ("Polar", "Contour", "Cartesian-Surf"):
        pl = BM.PatternPlot(np.abs(p.pattern[:, :, 0]) + 1e-3, p.az_mesh, p.elev_mesh,
                            plottype=kind, title_text=kind)
        assert isinstance(pl, fake.Plotter)
    BM.PatternPlot(np.ones((19, 37)), p.az_mesh, p.elev_mesh, logtype="power", plot_max=10.0,
                   pattern_min=-30, plottype="Contour")
    assert len(p.display_pattern()) == 2
    p.display_pattern(desired_pattern="Power", plottype="Contour")
    p.display_pattern(desired_pattern="Ephi")
    assert len(fake.shown) == 8
    with pytest.raises(InputError):
        BM.PatternPlot(np.ones((19, 37)), p.az_mesh, p.elev_mesh, plottype="Pie")
    with pytest.raises(InputError):
        p.display_pattern(desired_pattern="Ex")


def test_display_mesh_and_pyvista_conversions(fake, horn):
    BC, BM, _, _, TL, _, _ = modules()
    from lyceanem.utility import mesh_functions as MSH
    structure, aperture, antenna = horn
    sphere = TL.spherical_field(np.linspace(-180, 180, 37), np.linspace(-90, 90, 19), True, 2.0)
    d = 1e-3 + np.clip(sphere.points[:, 2], 0, None) ** 2                   # a beam along +z
    sphere.point_data["D(Total)"] = d
    display = BM.create_display_mesh(sphere, label="D(Total)", field_radius=0.5, dynamic_range=30)
    r = np.linalg.norm(display.points, axis=1)
    assert r.max() == pytest.approx(0.5) and r.min() == pytest.approx(0.0, abs=1e-12)
    level = display.point_data["Gain (dB)"]
    assert np.allclose(r, 0.5 * (np.clip(level - level.max(), -30, 0) + 30) / 30)
    assert display.n_cells == len(sphere.cells[0].data)
    with pytest.raises(InputError):
        BM.create_display_mesh(sphere, label="nothing")
    poly = MSH.meshio_to_pyvista(structure)
    assert poly.n_points == len(structure.points) and "Normals" in poly.cell_data
    apertures, solids = antenna.pyvista_export()
    assert apertures[0].n_points == len(aperture.points) and solids[0].n_cells == poly.n_cells
    cells = MSH.id_cells(np.array([3, 0, 1, 2, 4, 0, 1, 2, 3, 3, 1, 2, 3]))
    assert [(k, len(c)) for k, c in cells] == [("triangle", 2), ("quad", 1)]
    cloud = MSH.points2pointcloud(np.array([[1.0, 0, 0], [-1.0, 0, 0]]))
    assert np.allclose(cloud.point_data["Normals"], [[1, 0, 0], [-1, 0, 0]])


def test_pyvista_points_work_as_an_aperture(fake):
    """Example 08 passes a PyVista PolyData of element positions straight to the 0.1 functions."""
    _, _, EM, _, TL, FD, _ = modules()
    x, y = np.meshgrid(np.linspace(-0.03, 0.03, 4), np.linspace(-0.015, 0.015, 2))
    elements = fake.PolyData(np.column_stack([x.ravel(), y.ravel(), np.full(x.size, 1e-6)]))
    elements.point_data["Area"] = np.full(elements.n_points, 0.02 ** 2)
    elements.point_data["Normals"] = np.tile([0.0, 0, 1], (elements.n_points, 1))
    weights = EM.excitation_function(elements, np.array([1.0, 0.0, 0]), wavelength=LAM,
                                     phase_shift="wavefront", steering_vector=np.array([0, 0, 1]))
    assert weights.shape == (8, 3) and np.allclose(weights, weights[0])     # broadside: equal phase
    sphere = TL.spherical_field(np.linspace(-180, 180, 19), np.linspace(-90, 90, 10), True, 5.0)
    ex, ey, ez = FD.calculate_scattering(aperture_coords=elements, sink_coords=sphere,
                                         antenna_solid=None, desired_E_axis=weights,
                                         wavelength=LAM, scattering=0, project_vectors=False,
                                         beta=K0)
    assert ex.shape == (190,) and np.argmax(np.abs(ey)) >= 171              # peak on the +z row


# ---------------------------------------------------------------- small helpers
def test_math_helpers():
    from lyceanem.utility import math_functions as MF
    GF = modules()[3]
    az, el, r = MF.cart2sph(*MF.sph2cart(0.3, -0.4, 2.0))
    assert (az, el, r) == pytest.approx((0.3, -0.4, 2.0))
    assert np.allclose(MF.sph2cart(np.radians(30), np.radians(20), 1.0),
                       lem.excitation.direction_vector((30, 20)))
    th, ph, rr = MF.cart2polar(*MF.polar2cart(0.3, 1.1, 2.0))
    assert (th, ph, rr) == pytest.approx((0.3, 1.1, 2.0))
    assert MF.pol2cart(*MF.cart2pol(3.0, 4.0)) == pytest.approx((3.0, 4.0))
    assert np.allclose(GF.thetatoelevation(GF.elevationtotheta(np.array([-30.0, 0, 45]))),
                       [-30, 0, 45])
    w = MF.discrete_transmit_power(np.array([[1.0, 0, 0], [0, 0, 0], [0, 2j, 0]]),
                                   np.array([1.0, 1.0, 0.5]), transmit_power=3.0)
    assert np.sum(np.sum(np.abs(w) ** 2, axis=1) * [1.0, 1.0, 0.5]) / L.ETA_LEGACY == pytest.approx(3.0)
    assert np.all(w[1] == 0)
    R = GF.axes_from_normal(np.array([0.0, 0.0, 2.0]), boresight_along="x")
    assert np.allclose(R @ [1, 0, 0], [0, 0, 1])
