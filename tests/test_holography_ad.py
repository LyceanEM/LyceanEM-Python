"""The differentiable scattering operator: exactness against the engine, and Dr.Jit gradients in both modes.

The Dr.Jit path runs on ``fake_drjit`` (a NumPy stand-in with forward and
reverse AD for the functions that path calls) everywhere, and on real
Dr.Jit (LLVM, double precision) where it is installed.
"""
import sys
import warnings
import zlib

import numpy as np
import pytest

import fake_drjit
import lyceanem as lem
from lyceanem import holography as HG

F = 10e9
LAM = lem.C0 / F
NP = dict(frequency=F, engine="numpy")
LOOKS = [(0.0, 60.0), (0.0, 90.0), (180.0, 40.0), (30.0, 75.0), (90.0, 50.0)]
WEIGHTS = np.array([1.0, -3.0, -0.5, 2.0, -1.0])           # a signed objective: sum_d w_d |F_d|^2


@pytest.fixture(scope="module")
def plate():
    return lem.mesh.plate(3 * LAM, 3 * LAM, spacing=LAM / 5)


@pytest.fixture(scope="module")
def profile(plate):
    return lem.holographic_beamforming(plate, lem.PlaneWave((20, 70), "V"), HG.Beam((0, 60)), **NP)


@pytest.fixture(scope="module")
def ops(profile):
    return {m: profile.operator(LOOKS, model=m, engine="numpy") for m in ("aperture", "physical_optics")}


@pytest.fixture
def dr(monkeypatch):
    monkeypatch.setitem(sys.modules, "drjit", fake_drjit)
    return fake_drjit


def _rel(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return np.abs(a - b).max() / max(np.abs(b).max(), 1e-300)


# ---------------------------------------------------------------- exact against the engine
@pytest.mark.parametrize("model", ["aperture", "physical_optics"])
def test_operator_equals_engine_patterns(profile, model):
    lay = profile.select(lem.MetatomLibrary.phase_states(4, offset_deg=45))
    grid = lem.SphericalGrid(np.array([0.0, 90.0, 180.0]), np.arange(0.0, 91.0, 10.0))
    op = profile.operator(grid=grid, model=model, engine="numpy")
    ft, fp = op.field(np.einsum("nab,nb->na", lay.reflection, profile.incident))
    ref = lay.scattered_pattern(grid, model=model, engine="numpy")
    scale = np.abs(np.r_[ref.e_theta.ravel(), ref.e_phi.ravel()]).max()
    assert np.abs(ft - ref.e_theta.ravel()).max() < 1e-12 * scale
    assert np.abs(fp - ref.e_phi.ravel()).max() < 1e-12 * scale


def test_operator_at_points_with_a_feed(plate):
    """Near fields: aperture model = Huygens sources through lem.scattering; PO = the realised surface."""
    feed = lem.Antenna(aperture=lem.mesh.aperture_grid(0.6 * LAM, 0.6 * LAM, spacing=LAM / 5),
                       pose=lem.Pose().rotated(x_deg=180).translated((0, 0, 4 * LAM)))
    exc = lem.Uniform((1, 0, 0))
    prof = lem.holographic_beamforming(plate, feed, HG.Focus((LAM, 0, 5 * LAM)), excitation=exc, **NP)
    pts = np.array([[x, 0.3 * LAM, 5 * LAM] for x in np.linspace(-LAM, 2 * LAM, 7)])
    sinks = lem.PointSet(pts, np.tile([0, 0, 1.0], (len(pts), 1)))
    x = prof.target
    ea = x[:, :1] * prof.u + x[:, 1:] * prof.v
    want = lem.scattering(lem.Antenna(aperture=prof.samples, structure=plate), sinks,
                          excitation=lem.PerPoint(ea), **NP).e
    got = np.stack(prof.operator(points=pts, engine="numpy").field(x), -1)
    assert _rel(got, want) < 1e-12
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", lem.errors.LyceanEMWarning)
        want = lem.scattering(feed, sinks, excitation=exc, environment=lem.Environment(scatterers=[prof.surface()]),
                              scattering=1, line_of_sight=False, **NP).e
    got = np.stack(prof.operator(points=pts, model="physical_optics", engine="numpy").field(x), -1)
    assert _rel(got, want) < 1e-9


def test_impedance_parameterisation_equals_the_engine(plate, profile, ops):
    """from_impedance(Z) = multistatic_rcs of Surface(mesh, CellTensorImpedance(Z)), oblique incidence."""
    rng = np.random.default_rng(0)
    n = len(plate)
    Z = np.zeros((n, 2, 2), complex)
    Z[:, 0, 0] = rng.uniform(5, 400, n) + 1j * rng.uniform(-300, 300, n)
    Z[:, 1, 1] = rng.uniform(5, 400, n) + 1j * rng.uniform(-300, 300, n)
    Z[:, 0, 1] = Z[:, 1, 0] = rng.uniform(-3, 3, n) + 1j * rng.uniform(-50, 50, n)
    got = ops["physical_optics"].from_impedance((Z[:, 0, 0], Z[:, 0, 1], Z[:, 1, 0], Z[:, 1, 1]))
    surf = lem.Surface(plate, lem.CellTensorImpedance(Z, axis=profile.u))
    az, el = np.array(LOOKS).T
    s = lem.multistatic_rcs(surf, incident_az_deg=20, incident_el_deg=70, az_deg=az, el_deg=el, **NP).s[0]
    hv = lem.PlaneWave((20, 70), "V").hv() / np.sqrt(4 * np.pi)
    assert _rel(got[0], s[:, 1, :] @ hv) < 1e-12 and _rel(got[1], s[:, 0, :] @ hv) < 1e-12


def test_parameterisations_agree(profile, ops):
    op = ops["physical_optics"]
    rng = np.random.default_rng(1)
    n = op.n_parameters
    phi, amp = rng.uniform(-np.pi, np.pi, n), rng.uniform(0.2, 1.0, n)
    g = amp * np.exp(1j * phi)
    a = op.from_phase(phi, amp)
    b = op.from_reflection(g)
    c = op.field(g[:, None] * profile.incident)
    for x, y in zip(a, b):
        assert _rel(x, y) < 1e-13
    for x, y in zip(b, c):
        assert _rel(x, y) < 1e-13
    lib = lem.MetatomLibrary(0.9 * np.exp(1j * np.radians([-150.0, -90.0, -30.0, 30.0])),
                             parameters={"size": [1.0, 2.0, 3.0, 4.0]})
    for k in range(4):                                   # on the table the parameter gives the atom
        x = op.from_parameter(np.full(n, k + 1.0), lib, "size")
        y = op.from_reflection(np.full(n, lib.at(F)[k, 0, 0]))
        assert _rel(x[0], y[0]) < 1e-13
    mid = op.from_parameter(np.full(n, 2.25), lib, "size")
    want = op.from_reflection(np.full(n, 0.75 * lib.at(F)[1, 0, 0] + 0.25 * lib.at(F)[2, 0, 0]))
    assert _rel(mid[0], want[0]) < 1e-13
    onehot = np.full((n, 4), -60.0)
    onehot[:, 2] = 60.0
    assert _rel(op.from_library(onehot, lib)[0], op.from_reflection(np.full(n, lib.at(F)[2, 0, 0]))[0]) < 1e-12
    p = op.probabilities(rng.normal(size=(n, 4)), temperature=0.5)
    assert np.allclose(p.sum(axis=1), 1.0)


def test_soft_choice_rounds_to_a_layout(profile, ops):
    op = ops["aperture"]
    lib = lem.MetatomLibrary.phase_states(4, offset_deg=45)
    rng = np.random.default_rng(2)
    atoms = rng.integers(0, 4, op.n_parameters)
    logits = np.full((op.n_parameters, 4), -50.0)
    logits[np.arange(op.n_parameters), atoms] = 50.0
    lay = op.to_layout(lib, atoms)
    want = op.field(np.einsum("nab,nb->na", lay.reflection, profile.incident))
    got = op.from_library(logits, lib)
    assert _rel(got[0], want[0]) < 1e-12


# ---------------------------------------------------------------- the Dr.Jit path
def _loss_numpy(op, fields):
    return float(np.sum(WEIGHTS * op.power(fields)))


def _loss(dr, op, fields):
    return dr.sum(op.power(fields) * dr.Float64(WEIGHTS))


@pytest.mark.parametrize("model", ["aperture", "physical_optics"])
def test_drjit_path_equals_numpy(dr, ops, model):
    op = ops[model]
    rng = np.random.default_rng(3)
    phi = rng.uniform(-np.pi, np.pi, op.n_parameters)
    a = op.from_phase(phi)
    b = op.from_phase(dr.Float64(phi))
    for x, y in zip(a, b):
        assert isinstance(y, dr.Complex2f64)
        assert _rel(np.asarray(dr.real(y).numpy()) + 1j * np.asarray(dr.imag(y).numpy()), x) < 1e-13
    c = op.from_phase(dr.Float(phi))                       # single precision, as on a GPU
    assert isinstance(c[0], dr.Complex2f)
    assert _rel(np.asarray(dr.real(c[0]).numpy()) + 1j * np.asarray(dr.imag(c[0]).numpy()), a[0]) < 1e-5


PARAMS = ["phase", "amplitude", "impedance_re", "impedance_im", "parameter", "logits"]


def _setup(name, op, rng):
    """(initial host values, function(values as Float64 or numpy) -> fields)."""
    n = op.n_parameters
    lib = lem.MetatomLibrary(np.exp(1j * np.radians(np.linspace(-170, 170, 9))) * np.linspace(0.6, 1.0, 9),
                             parameters={"length_mm": np.linspace(2.0, 6.0, 9)})
    if name == "phase":
        return rng.uniform(-np.pi, np.pi, n), lambda x: op.from_phase(x)
    if name == "amplitude":
        ph = rng.uniform(-np.pi, np.pi, n)
        return rng.uniform(0.3, 0.9, n), lambda x: op.from_phase(ph, x)
    if name == "impedance_re":
        xi = rng.uniform(-300, 300, n)
        return rng.uniform(20, 300, n), lambda x: op.from_impedance((x, xi))
    if name == "impedance_im":
        r = rng.uniform(20, 300, n)
        return rng.uniform(-300, 300, n), lambda x: op.from_impedance((r, x))
    if name == "parameter":                               # stay off the table's knots (kinks)
        k = rng.integers(0, 8, n)
        return 2.0 + 0.5 * (k + rng.uniform(0.1, 0.9, n)), lambda x: op.from_parameter(x, lib, "length_mm")
    if name == "logits":
        def f(x):
            return op.from_library(x if not isinstance(x, np.ndarray) else x.reshape(n, 9), lib, temperature=0.7)
        return rng.normal(size=n * 9), f
    raise KeyError(name)


def _wrap(dr, name, x):
    """Host values to the Dr.Jit argument the parameterisation takes."""
    return dr.Float64(x)


def _numpy_loss(op, f, x):
    return _loss_numpy(op, f(x))


@pytest.mark.parametrize("model", ["aperture", "physical_optics"])
@pytest.mark.parametrize("name", PARAMS)
def test_reverse_mode_matches_finite_differences(dr, ops, model, name):
    op = ops[model]
    rng = np.random.default_rng(zlib.crc32(f"{model}/{name}".encode()))
    x0, f = _setup(name, op, rng)
    x = _wrap(dr, name, x0)
    dr.enable_grad(x)
    loss = _loss(dr, op, f(x))
    assert float(loss.numpy()[0]) == pytest.approx(_numpy_loss(op, f, x0), rel=1e-12)
    dr.backward(loss)
    g = dr.grad(x).numpy()
    for i in rng.choice(len(x0), 6, replace=False):
        h = 1e-6 * max(1.0, abs(x0[i]))
        xp, xm = x0.copy(), x0.copy()
        xp[i] += h
        xm[i] -= h
        fd = (_numpy_loss(op, f, xp) - _numpy_loss(op, f, xm)) / (2 * h)
        assert g[i] == pytest.approx(fd, rel=1e-5, abs=1e-9 * np.abs(g).max())


@pytest.mark.parametrize("model", ["aperture", "physical_optics"])
@pytest.mark.parametrize("name", ["phase", "impedance_im", "logits"])
def test_forward_mode_matches_reverse_and_finite_differences(dr, ops, model, name):
    op = ops[model]
    rng = np.random.default_rng(7)
    x0, f = _setup(name, op, rng)
    v = rng.normal(size=len(x0))
    x = _wrap(dr, name, x0)
    dr.enable_grad(x)
    dr.set_grad(x, dr.Float64(v))
    loss = _loss(dr, op, f(x))
    dr.forward_from(x)
    jvp = float(dr.grad(loss).numpy()[0])
    h = 1e-6
    fd = (_numpy_loss(op, f, x0 + h * v) - _numpy_loss(op, f, x0 - h * v)) / (2 * h)
    assert jvp == pytest.approx(fd, rel=1e-5)
    x2 = _wrap(dr, name, x0)
    dr.enable_grad(x2)
    dr.backward(_loss(dr, op, f(x2)))
    assert jvp == pytest.approx(float(np.dot(dr.grad(x2).numpy(), v)), rel=1e-9)


def test_gradients_per_unit_cell(dr, plate, profile):
    """With cells, a cell's gradient is the sum over its triangles."""
    cells = HG.unit_cells(plate, LAM / 2)
    op_c = profile.operator(LOOKS, model="physical_optics", cells=cells, engine="numpy")
    op_t = profile.operator(LOOKS, model="physical_optics", engine="numpy")
    rng = np.random.default_rng(4)
    phc = rng.uniform(-np.pi, np.pi, op_c.n_parameters)
    x = dr.Float64(phc)
    dr.enable_grad(x)
    dr.backward(_loss(dr, op_c, op_c.from_phase(x)))
    gc = dr.grad(x).numpy()
    xt = dr.Float64(phc[op_c.cell_of])
    dr.enable_grad(xt)
    dr.backward(_loss(dr, op_t, op_t.from_phase(xt)))
    gt = np.bincount(op_c.cell_of, weights=dr.grad(xt).numpy())
    assert np.allclose(gc, gt, rtol=1e-10, atol=1e-12 * np.abs(gt).max())


def test_optimisation_places_a_null_and_the_engine_agrees(dr, plate, profile):
    """Gradient descent on per-cell phases from the hologram: the null deepens, the beam holds."""
    cells = HG.unit_cells(plate, LAM / 3)
    op = profile.operator([(0.0, 60.0), (0.0, 90.0)], model="physical_optics", cells=cells, engine="numpy")
    phase = np.angle(op.initial_weights())
    p0 = op.power(op.from_phase(phase))
    target = np.array([-1.0 / p0[0], 30.0 / p0[0]])           # keep the beam, kill broadside
    lr, m, s = 0.05, np.zeros_like(phase), np.zeros_like(phase)
    for it in range(1, 151):                                   # Adam, written out
        x = dr.Float64(phase)
        dr.enable_grad(x)
        dr.backward(dr.sum(op.power(op.from_phase(x)) * dr.Float64(target)))
        g = dr.grad(x).numpy()
        m = 0.9 * m + 0.1 * g
        s = 0.999 * s + 0.001 * g * g
        phase = phase - lr * (m / (1 - 0.9 ** it)) / (np.sqrt(s / (1 - 0.999 ** it)) + 1e-12)
    p1 = op.power(op.from_phase(phase))
    assert 10 * np.log10(p1[1] / p0[1]) < -15
    assert 10 * np.log10(p1[0] / p0[0]) > -1.0
    w = np.exp(1j * phase)
    tuned = profile.with_weights(w, cells=cells)
    grid = lem.SphericalGrid(np.array([0.0]), np.array([60.0, 90.0]))
    eng = tuned.scattered_pattern(grid, model="physical_optics", engine="numpy").intensity()[:, 0]
    assert np.allclose(eng, op.intensity(op.from_phase(phase)), rtol=1e-10)


# ---------------------------------------------------------------- real Dr.Jit
def _real_drjit():
    try:
        import drjit
        import drjit.llvm.ad as m
        m.Float64(np.zeros(2))
        return drjit, m
    except Exception:
        return None


@pytest.mark.skipif(_real_drjit() is None, reason="Dr.Jit (LLVM backend) not available")
@pytest.mark.parametrize("name", PARAMS)
def test_real_drjit_gradients(ops, name):
    dr, m = _real_drjit()
    op = ops["physical_optics"]
    rng = np.random.default_rng(11)
    x0, f = _setup(name, op, rng)
    x = m.Float64(x0)
    dr.enable_grad(x)
    loss = dr.sum(op.power(f(x)) * m.Float64(WEIGHTS))
    dr.backward(loss)
    g = np.asarray(dr.grad(x).numpy())
    v = rng.normal(size=len(x0))
    h = 1e-6
    fd = (_numpy_loss(op, f, x0 + h * v) - _numpy_loss(op, f, x0 - h * v)) / (2 * h)
    assert float(np.dot(g, v)) == pytest.approx(fd, rel=1e-5)
    x2 = m.Float64(x0)
    dr.enable_grad(x2)
    dr.set_grad(x2, m.Float64(v))
    loss2 = dr.sum(op.power(f(x2)) * m.Float64(WEIGHTS))
    dr.forward_from(x2)
    assert float(np.asarray(dr.grad(loss2).numpy()).reshape(-1)[0]) == pytest.approx(fd, rel=1e-5)


def test_another_radar_look_with_the_same_design(plate, profile):
    """scattering_operator for a look the design was not made for: exact against monostatic_rcs."""
    lay = profile.select(lem.MetatomLibrary.phase_states(4, offset_deg=45))
    surf = lay.surface()
    Z = surf.material.impedance
    for look, pol in (((40.0, 50.0), "H"), ((-30.0, 65.0), "V")):
        op = HG.scattering_operator(plate, lem.PlaneWave(look, pol), [look], model="physical_optics", **NP)
        got = op.from_impedance((Z[:, 0, 0], Z[:, 0, 1], Z[:, 1, 0], Z[:, 1, 1]))
        s = lem.monostatic_rcs(surf, az_deg=look[0], el_deg=look[1], **NP).s[0]
        k = 0 if pol == "H" else 1
        sigma = 4 * np.pi * (abs(got[0][0]) ** 2 + abs(got[1][0]) ** 2)
        assert sigma == pytest.approx(abs(s[0, k]) ** 2 + abs(s[1, k]) ** 2, rel=1e-10)
        assert float(op.rcs(got)[0]) == pytest.approx(sigma, rel=1e-12)


def test_the_stand_in_differentiates_correctly(dr):
    """fake_drjit itself: gather, block_sum, exp, sincos, minimum against hand-derived derivatives."""
    a = np.array([0.3, -1.2, 2.0, 0.7])
    x = dr.Float64(a)
    dr.enable_grad(x)
    idx = dr.UInt32(np.array([2, 0, 0, 1, 3, 3]))
    s, c = dr.sincos(dr.gather(dr.Float64, x, idx))
    y = dr.sum(dr.block_sum(dr.exp(s) * c, 2) * dr.Float64(np.array([1.0, 2.0, 3.0])))
    dr.backward(y)
    w = np.array([1, 1, 2, 2, 3, 3])
    d = np.exp(np.sin(a[[2, 0, 0, 1, 3, 3]])) * (np.cos(a[[2, 0, 0, 1, 3, 3]]) ** 2 - np.sin(a[[2, 0, 0, 1, 3, 3]]))
    want = np.zeros(4)
    np.add.at(want, [2, 0, 0, 1, 3, 3], w * d)
    assert np.allclose(dr.grad(x).numpy(), want, rtol=1e-12)
    x2 = dr.Float64(a)
    dr.enable_grad(x2)
    y2 = dr.sum(dr.minimum(x2 * x2, 1.0))
    dr.set_grad(x2, dr.Float64(np.ones(4)))
    dr.forward_from(x2)
    assert dr.grad(y2).numpy()[0] == pytest.approx(np.sum(np.where(a * a <= 1.0, 2 * a, 0.0)))


def test_library_caches_do_not_go_stale(ops):
    """A new library must never pick up the cached constants of an earlier one (ids are reused)."""
    op = ops["aperture"]
    n = op.n_parameters
    for k in (4, 9, 3, 9, 4):
        lib = lem.MetatomLibrary(np.exp(1j * np.linspace(-3.0, 3.0, k)))
        logits = np.full((n, k), -60.0)
        logits[:, -1] = 60.0
        got = op.from_library(logits, lib)[0]
        assert _rel(got, op.from_reflection(np.full(n, lib.at(F)[-1, 0, 0]))[0]) < 1e-12
        del lib
