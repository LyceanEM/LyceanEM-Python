"""Per-cell impedance, edge currents and creeping waves: physics checks and the public API.

The physics checks live in validate_physics.py (exact series and moment-method
references, see REFERENCES.md); the tests below them cover the API around
:class:`lyceanem.Physics`, :class:`lyceanem.CellImpedance` and the defaults.
"""
from types import SimpleNamespace

import numpy as np
import pytest

import lyceanem as lem
import validate_physics as V
from lyceanem.core import kernels as K
from lyceanem.core import physics as P

F = 10e9
LAM = lem.C0 / F


def _checked(fn, *args):
    n0 = len(V.results)
    out = fn(*args)
    new = V.results[n0:]
    assert new, f"{fn.__name__} made no checks"
    assert all(new), f"{fn.__name__}: {new.count(False)} of {len(new)} checks failed (see output)"
    return out


@pytest.mark.parametrize("name", sorted(V.ALL))
def test_validation(name):
    _checked(V.ALL[name])


# ---------------------------------------------------------------- defaults
def test_physics_defaults_are_po_on_pec():
    ph = lem.Physics()
    assert (ph.materials, ph.edges, ph.creeping, ph.is_default) == ("assigned", False, False, True)
    assert not lem.Physics(edges=True).is_default
    assert lem.Solver("numpy").physics == lem.Physics()


@pytest.mark.parametrize("kwargs", [dict(materials="glass"), dict(edges=1), dict(creeping="yes"),
                                    dict(edge_turn_deg=0.0), dict(samples_per_wavelength=1.0),
                                    dict(creeping_threshold_db=5.0)])
def test_physics_rejects_bad_options(kwargs):
    with pytest.raises(lem.errors.InputError):
        lem.Physics(**kwargs)


def test_default_run_is_the_pec_fast_path():
    """With no physics argument the result is the single fused PEC kernel, bit for bit."""
    m = lem.mesh.plate(4 * LAM, 3 * LAM, spacing=LAM / 6)
    az, el = np.array([0.0, 25.0]), np.array([90.0, 50.0])
    got = lem.monostatic_rcs(m, az_deg=az, el_deg=el, frequency=F, engine="numpy")
    xp = lem.get_engine("numpy", "double").xp
    pts = m.samples()
    a, e = np.radians(az), np.radians(el)
    r = np.stack([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)], -1)
    th = np.pi / 2 - e
    t = np.stack([np.cos(th) * np.cos(a), np.cos(th) * np.sin(a), -np.sin(th)], -1)
    p = np.stack([-np.sin(a), np.cos(a), np.zeros_like(a)], -1)
    ref = K.plane_wave_monostatic(xp, xp.build_scene(m.vertices, m.triangles),
                                  K.SampleSet(xp, pts.positions, pts.normals, pts.areas, len(pts)),
                                  K.Looks(xp, r, t, p), P.Medium(xp, F), {"type": "pec"})
    assert np.array_equal(got.s, ref)
    same = lem.monostatic_rcs(m, az_deg=az, el_deg=el, frequency=F, engine="numpy", physics=lem.Physics())
    assert np.array_equal(same.s, got.s)


def test_solver_physics_and_per_call_override():
    m = lem.mesh.plate(3 * LAM, 3 * LAM, spacing=LAM / 6)
    kw = dict(az_deg=[20.0], el_deg=[40.0], frequency=F)
    with lem.Solver("numpy", physics=lem.Physics(edges=True)) as solver:
        on = solver.monostatic_rcs(m, **kw).s
        off = solver.monostatic_rcs(m, physics=lem.Physics(), **kw).s
    assert np.array_equal(off, lem.monostatic_rcs(m, engine="numpy", **kw).s)
    assert np.abs(on - off).max() > 1e-3 * np.abs(off).max()
    with pytest.raises(lem.errors.InputError):
        lem.Solver("numpy", physics="edges")


# ---------------------------------------------------------------- materials API
def test_cell_impedance_construction():
    c = lem.CellImpedance.from_ids([1, 1, 2, 3], {1: lem.PEC(), 2: lem.Impedance(100 + 5j), 3: 50})
    assert np.array_equal(c.surface_impedance, [0, 0, 100 + 5j, 50])
    assert np.array_equal(c.is_pec, [True, True, False, False]) and len(c) == 4
    assert np.array_equal(c.subset([2, 3]).surface_impedance, [100 + 5j, 50])
    assert np.all(lem.CellImpedance.uniform(3, 20.0).surface_impedance == 20.0)
    assert not c.surface_impedance.flags.writeable
    for bad in ([[1.0, 2.0]], [], [-1.0], [np.nan]):
        with pytest.raises(lem.errors.InputError):
            lem.CellImpedance(bad)
    with pytest.raises(lem.errors.InputError):
        lem.CellImpedance.from_ids([1, 4], {1: lem.PEC()})
    with pytest.raises(lem.errors.InputError):
        lem.CellImpedance.from_ids([1], {1: "copper"})


def test_surface_checks_cell_count_and_keeps_cells_when_moved():
    m = lem.mesh.plate(0.1, 0.1, spacing=0.05)
    with pytest.raises(lem.errors.InputError):
        lem.Surface(m, lem.CellImpedance.uniform(len(m) + 1, 10.0))
    z = np.arange(len(m), dtype=float)
    s = lem.Surface(m, lem.CellImpedance(z)).transformed(lem.Pose().translated([1.0, 0, 0]))
    assert np.array_equal(s.cell_impedance(), z)
    assert np.all(lem.Surface(m).cell_impedance() == 0)
    assert np.all(lem.Surface(m, lem.Impedance(30.0)).cell_impedance() == 30.0)


def _fake_meshio():
    """A stand-in with the attributes of meshio.Mesh that Surface.from_meshio reads."""
    m = lem.mesh.plate(0.1, 0.1, spacing=0.05)
    n = len(m)
    tri = np.asarray(m.triangles)
    cells = [SimpleNamespace(type="line", data=np.array([[0, 1]])),
             SimpleNamespace(type="triangle", data=tri[: n // 2]),
             SimpleNamespace(type="triangle", data=tri[n // 2:])]
    ids = np.r_[np.full(n // 2, 7), np.full(n - n // 2, 9)]
    zs = np.linspace(0.0, 70.0, n)
    data = {"gmsh:physical": [np.array([1]), ids[: n // 2], ids[n // 2:]],
            "zs": [np.array([0.0]), zs[: n // 2], zs[n // 2:]]}
    return SimpleNamespace(points=np.asarray(m.vertices) * 1000.0, cells=cells, cell_data=data), n, zs


def test_surface_from_meshio_cell_data():
    mesh, n, zs = _fake_meshio()
    s = lem.Surface.from_meshio(mesh, impedance_key="zs", scale=1e-3)
    assert len(s.mesh) == n and np.allclose(s.cell_impedance(), zs)
    assert np.isclose(np.ptp(s.mesh.vertices[:, 0]), 0.1)
    s = lem.Surface.from_meshio(mesh, material_key="gmsh:physical", materials={7: lem.PEC(), 9: 120.0})
    assert np.array_equal(np.unique(s.cell_impedance()), [0.0, 120.0])
    assert isinstance(lem.Surface.from_meshio(mesh).material, lem.PEC)
    for kw in (dict(impedance_key="nope"), dict(material_key="gmsh:physical"),
               dict(impedance_key="zs", material_key="gmsh:physical", materials={})):
        with pytest.raises(lem.errors.InputError):
            lem.Surface.from_meshio(mesh, **kw)


def test_rcs_accepts_mixed_materials():
    a = lem.mesh.plate(3 * LAM, 3 * LAM, spacing=LAM / 5)
    b = a.transformed(lem.Pose().translated([4 * LAM, 0, 0]))
    env = lem.Environment(scatterers=[a, lem.Surface(b, lem.Impedance(100.0))])
    s = lem.monostatic_rcs(env, az_deg=[0.0], el_deg=[80.0], frequency=F, engine="numpy").s
    parts = sum(lem.monostatic_rcs(x, az_deg=[0.0], el_deg=[80.0], frequency=F, engine="numpy").s
                for x in env.scatterers)
    assert np.allclose(s, parts, rtol=1e-10, atol=1e-14)


# ---------------------------------------------------------------- edges and creeping in the models
@pytest.fixture(scope="module")
def installed():
    """A small aperture in front of a plate reflector, and sinks off to the side."""
    ap = lem.mesh.aperture_grid(LAM, LAM, spacing=LAM / 2).transformed(
        lem.Pose().rotated(y_deg=180.0).translated([0.0, 0.0, 6 * LAM]))
    plate = lem.mesh.plate(4 * LAM, 4 * LAM, spacing=LAM / 6)
    sinks = lem.PointSet([[0.3, 0.0, 0.2], [0.0, 0.4, 0.1], [0.2, 0.2, 0.3]], [[0, 0, 1.0]] * 3)
    return ap, lem.Environment(scatterers=[plate]), sinks


def test_edges_change_every_scattering_model(installed):
    ap, env, sinks = installed
    E = lem.Physics(edges=True)
    kw = dict(excitation=lem.Uniform((0, 1, 0)), frequency=F, environment=env, scattering=1,
              engine="numpy")
    a, b = lem.scattering(ap, sinks, **kw), lem.scattering(ap, sinks, physics=E, **kw)
    assert np.all(np.isfinite(b.e)) and np.all(np.isfinite(b.h))
    assert 1e-4 < np.abs(b.e - a.e).max() / np.abs(a.e).max() < 0.5
    c = lem.coupling(ap, sinks, physics=E, **kw)
    assert c.e.shape == (len(ap), len(sinks), 3)
    assert np.allclose(c.e.sum(0), b.e, rtol=0.05, atol=0.02 * np.abs(b.e).max())
    grid = lem.SphericalGrid.regular(15.0)
    fa = lem.farfield(lem.Antenna(aperture=ap), grid=grid, **kw)
    fb = lem.farfield(lem.Antenna(aperture=ap), grid=grid, physics=E, **kw)
    assert np.all(np.isfinite(fb.e_theta)) and np.abs(fb.e_phi - fa.e_phi).max() > 0
    ep = lem.element_farfields(lem.Antenna(aperture=ap), grid=grid, physics=E, **kw)
    assert ep.e_theta.shape[0] == len(ap)
    # no scattering, no edges: nothing changes
    kw0 = dict(kw, scattering=0)
    assert np.array_equal(lem.scattering(ap, sinks, physics=E, **kw0).e, lem.scattering(ap, sinks, **kw0).e)


def test_edges_in_time_domain(installed):
    ap, env, sinks = installed
    n, fs = 64, 4 * F
    sig = np.sin(2 * np.pi * F * np.arange(n) / fs) * np.hanning(n)
    kw = dict(excitation=lem.Uniform((0, 1, 0)), signal=sig, sample_rate=fs, environment=env,
              scattering=1, line_of_sight=False, num_samples=128, engine="numpy")
    a = lem.time_domain.scattering(ap, sinks, **kw)
    b = lem.time_domain.scattering(ap, sinks, physics=lem.Physics(edges=True), **kw)
    assert np.all(np.isfinite(b.e)) and np.abs(b.e - a.e).max() > 1e-4 * np.abs(a.e).max()


def test_creeping_in_every_scattering_model():
    """A small aperture beside a sphere: every model runs with Fock currents and lights the shadow."""
    a = 1.5 * LAM
    env = lem.Environment(scatterers=[lem.mesh.sphere(a, spacing=LAM / 8)])
    ap = lem.mesh.aperture_grid(LAM, LAM, spacing=LAM / 2).transformed(
        lem.Pose().rotated(y_deg=-90.0).translated([4 * a, 0.0, 0.0]))          # at +x, facing -x
    sinks = lem.PointSet([[-2.5 * a, 0.3 * a, 0.0], [0.0, 3 * a, 0.0]], [[1.0, 0, 0]] * 2)   # shadow, lit
    C = lem.Physics(creeping=True)
    kw = dict(excitation=lem.Uniform((0, 1, 0)), frequency=F, environment=env, scattering=1, engine="numpy")
    po, cr = lem.scattering(ap, sinks, **kw), lem.scattering(ap, sinks, physics=C, **kw)
    assert np.abs(po.e[0]).max() == 0.0 and np.abs(cr.e[0]).max() > 0.0       # the geometric shadow
    assert np.all(np.isfinite(cr.e)) and np.all(np.isfinite(cr.h))
    assert np.abs(cr.e[1] - po.e[1]).max() < 0.2 * np.abs(po.e[1]).max()      # a correction in the lit region
    c = lem.coupling(ap, sinks, physics=C, **kw)
    assert np.allclose(c.e.sum(0), cr.e, rtol=0.1, atol=0.05 * np.abs(cr.e).max())
    grid = lem.SphericalGrid.regular(20.0)
    fa = lem.farfield(lem.Antenna(aperture=ap), grid=grid, **kw)
    fb = lem.farfield(lem.Antenna(aperture=ap), grid=grid, physics=C, **kw)
    assert np.all(np.isfinite(fb.e_theta)) and np.abs(fb.e_phi - fa.e_phi).max() > 0
    ep = lem.element_farfields(lem.Antenna(aperture=ap), grid=grid, physics=C, **kw)
    assert ep.e_phi.shape[0] == len(ap) and np.all(np.isfinite(ep.e_phi))
    n, fs = 32, 4 * F
    sig = np.sin(2 * np.pi * F * np.arange(n) / fs) * np.hanning(n)
    td = lem.time_domain.scattering(ap, sinks, excitation=lem.Uniform((0, 1, 0)), signal=sig, sample_rate=fs,
                                    environment=env, scattering=1, num_samples=64, band=(0.9 * F, 1.1 * F),
                                    physics=C, engine="numpy")
    assert np.all(np.isfinite(td.e)) and np.abs(td.e[0]).max() > 0
    # no smooth convex faces: the option changes nothing
    flat = dict(kw, environment=lem.Environment(scatterers=[lem.mesh.plate(4 * LAM, 4 * LAM, spacing=LAM / 4)]))
    assert np.array_equal(lem.scattering(ap, sinks, physics=C, **flat).e, lem.scattering(ap, sinks, **flat).e)


def test_multistatic_rcs_api():
    plate = lem.mesh.plate(3 * LAM, 3 * LAM, spacing=LAM / 5)
    env = lem.Environment(scatterers=[plate, lem.Surface(plate.transformed(lem.Pose().translated([4 * LAM, 0, 0])),
                                                         lem.Impedance(150.0))])
    res = lem.multistatic_rcs(env, incident_az_deg=[0.0, 0.0], incident_el_deg=[90.0, 60.0],
                              az_deg=[0.0, 180.0, 90.0], el_deg=[60.0, 60.0, 20.0], frequency=F, engine="numpy")
    assert res.s.shape == (2, 3, 2, 2) and res.rcs("HH").shape == (2, 3)
    assert np.allclose(res.bistatic_angle_deg()[1], [0.0, 60.0, 72.77], atol=0.01)
    mono = lem.monostatic_rcs(env, az_deg=[0.0], el_deg=[60.0], frequency=F, engine="numpy")
    assert np.allclose(res.monostatic().s, mono.s, rtol=1e-10, atol=1e-14)
    # the specular direction of the tilted wave is the strongest of the three
    assert np.argmax(res.rcs("VV", db=False)[1]) == 1
    # free radiation keeps the forward lobe that receive shadowing removes (below the plates)
    kw = dict(incident_az_deg=[0.0], incident_el_deg=[90.0], az_deg=[0.0], el_deg=[-90.0], frequency=F,
              engine="numpy")
    assert lem.multistatic_rcs(plate, **kw).rcs("VV", db=False)[0, 0] == 0.0
    fwd = lem.multistatic_rcs(plate, receive_shadowing=False, **kw).rcs("VV", db=False)[0, 0]
    assert abs(fwd / (4 * np.pi * (3 * LAM) ** 4 / LAM ** 2) - 1) < 0.02            # 4 pi A^2 / lambda^2
    two = lem.multistatic_rcs(plate, scattering=2, physics=lem.Physics(edges=True), **dict(kw, el_deg=[40.0]))
    assert np.all(np.isfinite(two.s))
    with pytest.raises(lem.errors.InputError):
        lem.multistatic_rcs(plate, incident_az_deg=0.0, incident_el_deg=95.0, az_deg=0.0, el_deg=0.0,
                            frequency=F, engine="numpy")
    with pytest.raises(lem.errors.InputError):
        lem.multistatic_rcs(plate, scattering=0, **kw)
    with pytest.raises(lem.errors.InputError):
        res.rcs("XY")


def test_edges_and_creeping_together_on_a_capped_cylinder():
    cyl = lem.mesh.cylinder(1.5 * LAM, 5 * LAM, spacing=LAM / 6)
    kw = dict(az_deg=[0.0, 30.0], el_deg=[0.0, 40.0], frequency=F, engine="numpy")
    po = lem.monostatic_rcs(cyl, **kw).s
    both = lem.monostatic_rcs(cyl, physics=lem.Physics(edges=True, creeping=True), **kw).s
    e = lem.monostatic_rcs(cyl, physics=lem.Physics(edges=True), **kw).s
    c = lem.monostatic_rcs(cyl, physics=lem.Physics(creeping=True), **kw).s
    assert np.all(np.isfinite(both))
    assert np.allclose(both - po, (e - po) + (c - po), rtol=1e-9, atol=1e-12)     # the terms add


# ---------------------------------------------------------------- meshes
def test_sphere_and_cylinder_meshes():
    s = lem.mesh.sphere(0.1, spacing=0.02, center=(1.0, 0.0, 0.0))
    c = s.centroids - [1.0, 0, 0]
    assert lem.mesh.check(s)["open_edges"] == 0 and s.edge_lengths.max() <= 0.02
    assert np.all(np.sum(s.normals * c, 1) > 0) and np.allclose(np.linalg.norm(s.vertices - [1.0, 0, 0], axis=1), 0.1)
    assert 0.97 < s.areas.sum() / (4 * np.pi * 0.01) < 1.0
    cy = lem.mesh.cylinder(0.05, 0.2, spacing=0.01)
    assert lem.mesh.check(cy)["open_edges"] == 0
    side = np.abs(cy.normals[:, 2]) < 0.5
    assert np.all(np.sum(cy.normals[side, :2] * cy.centroids[side, :2], 1) > 0)
    assert np.all(cy.normals[~side, 2] * cy.centroids[~side, 2] > 0)
    assert lem.mesh.check(lem.mesh.cylinder(0.05, 0.2, spacing=0.01, caps=False))["open_edges"] > 0
    with pytest.raises(lem.errors.InputError):
        lem.mesh.sphere(-1.0, spacing=0.1)


# ---------------------------------------------------------------- tensor impedances, layer stacks, per-cell materials
def test_tensor_and_layer_construction():
    t = lem.TensorImpedance([[100, 5j], [5j, 300]], (0, 0, 2.0))
    assert np.allclose(t.axis, (0, 0, 1)) and not t.impedance.flags.writeable
    for bad in (np.eye(3), [[-50, 0], [0, 50]], [[np.nan, 0], [0, 1]]):
        with pytest.raises(lem.errors.InputError):
            lem.TensorImpedance(bad)
    with pytest.raises(lem.errors.InputError):
        lem.TensorImpedance(np.eye(2), (0, 0, 0))
    for kw in (dict(thickness=-1e-3), dict(thickness=1e-3, relative_permittivity=2 + 1j),
               dict(thickness=1e-3, sheet_impedance=-5.0)):
        with pytest.raises(lem.errors.InputError):
            lem.Layer(**kw)
    with pytest.raises(lem.errors.InputError):
        lem.LayerStack([])
    with pytest.raises(lem.errors.InputError):
        lem.LayerStack([lem.Layer(1e-3)], backing="wood")
    te, tm = lem.LayerStack([lem.Layer(1e-3, 3.0)]).reflection(F, [1.0, 0.5])
    assert te.shape == tm.shape == (2,) and np.allclose(np.abs(te), 1) and np.allclose(te[0], tm[0])
    air = lem.LayerStack([lem.Layer(5e-3)], backing="free_space").reflection(F, 0.7)
    assert np.allclose(air, 0, atol=1e-12)


def test_cell_materials_and_surface():
    m = lem.mesh.plate(0.1, 0.1, spacing=0.05)
    n = len(m)
    ids = np.arange(n) % 3
    stack = lem.LayerStack([lem.Layer(2e-3, 4 - 1j)])
    table = {0: lem.PEC(), 1: stack, 2: lem.TensorImpedance(np.diag([50.0, 500.0]))}
    s = lem.Surface(m, lem.CellMaterials(ids, table))
    assert np.array_equal(s.pec_cells(), ids == 0)
    with pytest.raises(lem.errors.InputError):
        s.cell_impedance()                                  # not a scalar impedance per cell
    with pytest.raises(lem.errors.InputError):
        lem.Surface(m, lem.CellMaterials(ids[:-1], table))
    with pytest.raises(lem.errors.InputError):
        lem.CellMaterials(ids, {0: lem.PEC()})
    with pytest.raises(lem.errors.InputError):
        lem.CellTensorImpedance(np.zeros((n, 3, 2)))
    z = np.zeros((n, 2, 2), complex)
    z[1:] = np.diag([80.0, 120.0])
    assert np.array_equal(lem.Surface(m, lem.CellTensorImpedance(z)).pec_cells(), np.arange(n) == 0)
    # scalar entries only: stays on the cheaper per-cell scalar path
    plain = lem.Surface(m, lem.CellMaterials(ids, {0: lem.PEC(), 1: 100.0, 2: lem.Impedance(30j + 5)}))
    assert np.array_equal(np.unique(plain.cell_impedance()), [0, 5 + 30j, 100])
    mesh, n2, _ = _fake_meshio()
    got = lem.Surface.from_meshio(mesh, material_key="gmsh:physical", materials={7: stack, 9: lem.PEC()})
    assert isinstance(got.material, lem.CellMaterials) and got.pec_cells().sum() == n2 - n2 // 2


def test_general_materials_in_every_model(installed):
    ap, env, sinks = installed
    plate = env.scatterers[0].mesh
    half = plate.centroids[:, 0] > 0
    coated = lem.Surface(plate, lem.CellMaterials(half.astype(int), {
        0: lem.LayerStack([lem.Layer(3e-3, 5 - 2j, 1.5 - 1j)]), 1: lem.TensorImpedance([[60, 20], [20, 700]], (1, 1, 0))}))
    env2 = lem.Environment(scatterers=[coated])
    kw = dict(excitation=lem.Uniform((0, 1, 0)), frequency=F, scattering=1, line_of_sight=False, engine="numpy")
    a, b = lem.scattering(ap, sinks, environment=env, **kw).e, lem.scattering(ap, sinks, environment=env2, **kw).e
    assert np.all(np.isfinite(b)) and np.abs(b).max() < np.abs(a).max() and not np.allclose(a, b)
    ff = lem.farfield(lem.Antenna(aperture=ap), grid=lem.SphericalGrid.regular(30.0), environment=env2, **kw)
    assert np.all(np.isfinite(ff.e_theta)) and np.all(np.isfinite(ff.e_phi))
    mono = lem.monostatic_rcs(env2, az_deg=[0.0, 40.0], el_deg=[70.0, 50.0], frequency=F, engine="numpy")
    multi = lem.multistatic_rcs(env2, incident_az_deg=[0.0, 40.0], incident_el_deg=[70.0, 50.0],
                                az_deg=[0.0, 40.0], el_deg=[70.0, 50.0], frequency=F, engine="numpy")
    assert np.allclose(multi.monostatic().s, mono.s, rtol=1e-9, atol=1e-12)
    forced = lem.monostatic_rcs(env2, az_deg=[0.0], el_deg=[70.0], frequency=F, engine="numpy",
                                physics=lem.Physics(materials="pec"))
    assert np.allclose(forced.s, lem.monostatic_rcs(env, az_deg=[0.0], el_deg=[70.0], frequency=F, engine="numpy").s)
    two = lem.scattering(ap, sinks, environment=env2, **dict(kw, scattering=2)).e
    assert np.all(np.isfinite(two))


def test_coated_edges_warn_and_stay_po():
    m = lem.mesh.plate(3 * LAM, 3 * LAM, spacing=LAM / 5)
    s = lem.Surface(m, lem.Impedance(150.0))
    kw = dict(az_deg=[0.0], el_deg=[50.0], frequency=F, engine="numpy")
    with pytest.warns(lem.errors.PhysicsWarning, match="impedance wedges are not modelled"):
        e = lem.monostatic_rcs(s, physics=lem.Physics(edges=True), **kw).s
    assert np.array_equal(e, lem.monostatic_rcs(s, **kw).s)


def test_multibounce_rcs_builds_no_creeping_context(monkeypatch):
    """Creeping waves are added once by monostatic_rcs; the bounce orders need no creeping set."""
    import lyceanem.solver as S
    built = []
    real = S._CreepSet
    monkeypatch.setattr(S, "_CreepSet", lambda *a, **k: built.append(1) or real(*a, **k))
    ball = lem.mesh.sphere(1.0 * LAM, spacing=LAM / 6)
    kw = dict(az_deg=[0.0, 40.0], el_deg=[0.0, 0.0], frequency=F, scattering=2, engine="numpy")
    po = lem.monostatic_rcs(ball, **kw).s
    cr = lem.monostatic_rcs(ball, physics=lem.Physics(creeping=True), **kw).s
    assert not built
    assert np.all(np.isfinite(cr)) and np.abs(cr - po).max() > 1e-3 * np.abs(po).max()
