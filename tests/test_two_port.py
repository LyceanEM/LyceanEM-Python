"""The shared material layer: two-ports of layer stacks and the spectral surface model.

Independent references: an ABCD (chain-matrix) cascade [Orfanidis ch. 6-7],
the slab formulas of ITU-R P.2040, power conservation and reciprocity, and
the dispersion equations of a grounded dielectric slab [AEE ch. 8].
"""
import numpy as np
import pytest
from scipy.optimize import brentq

import lyceanem as lem
from lyceanem.errors import InputError
from lyceanem.materials import SurfaceModel, TwoPort

F = 10e9
LAM = lem.C0 / F
K0 = 2 * np.pi / LAM
ETA0 = 376.730313412


def abcd(stack, frequency, kt, eps_b=1.0, mu_b=1.0):
    """(Gamma_TE, Gamma_TM, T_TE, T_TM) of tangential E by chain matrices, front side, real k_t.

    Each layer is [[cos d, j Z sin d], [j sin d / Z, cos d]] with d = kz t and
    each sheet [[1, 0], [1 / Z_s, 1]]; the cascade ends on the far medium's
    wave impedance. Written independently of the package's recursion.
    """
    k0 = 2 * np.pi * frequency / lem.C0
    kt = np.asarray(kt, float)

    def medium(eps, mu):
        kz = np.sqrt(eps * mu * k0 ** 2 - kt ** 2 + 0j)
        kz = np.where(kz.imag > 0, -kz, kz)
        w_mu, w_eps = k0 * ETA0 * mu, k0 / ETA0 * eps                 # omega mu, omega eps
        return kz, w_mu / kz, kz / w_eps                              # kz, Z_TE, Z_TM

    _, zf_te, zf_tm = medium(eps_b, mu_b)
    if stack.backing == "pec":
        far = None
    elif stack.backing in ("background", "free_space"):
        far = (zf_te, zf_tm)
    else:
        far = medium(complex(stack.backing.eps_r(frequency)), complex(stack.backing.mu_r(frequency)))[1:]
    out = []
    for pol in range(2):
        A, B, C, D = (np.ones(len(kt), complex), np.zeros(len(kt), complex),
                      np.zeros(len(kt), complex), np.ones(len(kt), complex))
        for L in stack.layers:
            if L.sheet_impedance is not None:
                A, C = A + B / L.sheet_impedance, C + D / L.sheet_impedance
            kz, z_te, z_tm = medium(L.eps_r(frequency), L.mu_r(frequency))
            z, d = (z_te, z_tm)[pol], kz * L.thickness
            c, s = np.cos(d), np.sin(d)
            A, B, C, D = A * c + B * 1j * s / z, A * 1j * z * s + B * c, C * c + D * 1j * s / z, C * 1j * z * s + D * c
        z0 = (zf_te, zf_tm)[pol]
        if far is None:                                               # short circuit behind
            out.append(((B - D * z0) / (B + D * z0), np.zeros(len(kt), complex)))
        else:
            zl = far[pol]
            den = A + B / zl + C * z0 + D * z0 / zl
            out.append(((A + B / zl - C * z0 - D * z0 / zl) / den, 2 / den))
    return out[0][0], out[1][0], out[0][1], out[1][1]


def random_stack(rng, backing):
    layers = []
    for _ in range(rng.integers(1, 5)):
        eps = rng.uniform(1, 9) - 1j * rng.choice([0.0, rng.uniform(0, 1.5)])
        mu = rng.choice([1.0, rng.uniform(1, 2) - 1j * rng.uniform(0, 0.5)])
        layers.append(lem.Layer(rng.uniform(0, 0.6) * LAM, eps, mu, 0.0, rng.choice([None, None, 377.0, 90 - 150j])))
    return lem.LayerStack(layers, backing=backing)


@pytest.mark.parametrize("backing", ["pec", "background", lem.Medium(3.2 - 0.4j), lem.Medium(2.0)])
def test_two_port_against_a_chain_matrix_cascade(backing):
    rng = np.random.default_rng(11)
    cos_t = np.linspace(0.02, 1.0, 37)
    for _ in range(60):
        stack = random_stack(rng, backing)
        for eps_b in (1.0, 2.2):
            tp = stack.two_port(F, cos_t, eps_b)
            kt = K0 * np.sqrt(eps_b) * np.sqrt(1 - cos_t ** 2)
            ref = abcd(stack, F, kt, eps_b)
            for got, want in zip((tp.gamma_te, tp.gamma_tm, tp.t_te, tp.t_tm), ref):
                assert np.allclose(got, want, rtol=1e-10, atol=1e-12)
            # the front reflection is LayerStack.reflection itself
            g = stack.reflection(F, cos_t, eps_b)
            assert np.array_equal(tp.gamma_te, g[0]) and np.array_equal(tp.gamma_tm, g[1])
            # the input impedance is the Leontovich impedance with this reflection
            assert np.allclose((tp.z_te - tp.z_in_te) / (tp.z_te + tp.z_in_te), tp.gamma_te, rtol=1e-9, atol=1e-11)
            assert np.allclose((tp.z_tm - tp.z_in_tm) / (tp.z_tm + tp.z_in_tm), tp.gamma_tm, rtol=1e-9, atol=1e-11)


def test_identities_of_a_two_port():
    """Bare interface and sheet: T = 1 + Gamma. Lossless: power in = power out. Either side: reciprocal."""
    cos_t = np.linspace(0.05, 1.0, 20)
    glass = lem.Medium(6.3)
    bare = lem.LayerStack([lem.Layer(0.0)], backing=glass).two_port(F, cos_t)
    assert np.allclose(bare.t_te, 1 + bare.gamma_te, rtol=1e-13) and np.allclose(bare.t_tm, 1 + bare.gamma_tm, rtol=1e-13)
    n = np.sqrt(6.3)
    kz = np.sqrt(n * n - (1 - cos_t ** 2))
    assert np.allclose(bare.gamma_te, (cos_t - kz) / (cos_t + kz), rtol=1e-13)          # Fresnel [AEE §5.3]
    assert np.allclose(bare.kz_out, K0 * kz, rtol=1e-13)
    sheet = lem.LayerStack([lem.Layer(0.0, sheet_impedance=120 + 40j)], backing="background").two_port(F, cos_t)
    assert np.allclose(sheet.t_te, 1 + sheet.gamma_te, rtol=1e-13) and np.allclose(sheet.t_tm, 1 + sheet.gamma_tm, rtol=1e-13)

    rng = np.random.default_rng(3)
    for backing in ("background", glass):
        for _ in range(40):
            layers = [lem.Layer(rng.uniform(0.01, 0.7) * LAM, rng.uniform(1, 10), rng.choice([1.0, 1.7]))
                      for _ in range(rng.integers(1, 5))]
            stack = lem.LayerStack(layers, backing=backing)
            tp = stack.two_port(F, cos_t)
            for g, t, zi, zo in ((tp.gamma_te, tp.t_te, tp.z_in_te, tp.z_out_te),
                                 (tp.gamma_tm, tp.t_tm, tp.z_in_tm, tp.z_out_tm)):
                assert np.allclose(np.abs(g) ** 2 + np.abs(t) ** 2 * (zi / zo).real, 1.0, rtol=1e-11)
            # reciprocity at one tangential wavenumber: T_fb / z_b = T_bf / z_f
            model = stack._surface_model(F)
            kt = K0 * np.sqrt(1 - cos_t ** 2)
            f, b = model.two_port(kt, "front"), model.two_port(kt, "back")
            assert np.allclose(f.t_te / f.z_out_te, b.t_te / b.z_out_te, rtol=1e-11)
            assert np.allclose(f.t_tm / f.z_out_tm, b.t_tm / b.z_out_tm, rtol=1e-11)
            assert np.allclose(b.z_in_te, f.z_out_te) and np.allclose(b.kz_out, f.kz_in)
    # the back side of a real angle in the backing: LayerStack.two_port(side="back")
    stack = lem.LayerStack([lem.Layer(0.2 * LAM, 3.0, sheet_impedance=300.0), lem.Layer(0.1 * LAM, 5.0)], backing=glass)
    back = stack.two_port(F, cos_t, side="back")
    kt = K0 * n * np.sqrt(1 - cos_t ** 2)
    ref = stack._surface_model(F).two_port(kt, "back")
    assert np.allclose(back.gamma_te, ref.gamma_te, rtol=1e-12) and np.allclose(back.t_tm, ref.t_tm, rtol=1e-12, atol=1e-14)
    total = kt > K0                                                  # beyond the critical angle: evanescent in the air
    assert np.all(back.kz_out[total].imag < 0) and np.all(np.abs(back.gamma_te[total]) < 1)   # the sheet absorbs
    plain = lem.LayerStack([lem.Layer(0.2 * LAM, 3.0), lem.Layer(0.1 * LAM, 5.0)], backing=glass)
    assert np.allclose(np.abs(plain.two_port(F, cos_t, side="back").gamma_tm[total]), 1.0, rtol=1e-12)
    with pytest.raises(InputError, match="no back side"):
        lem.LayerStack([lem.Layer(1e-3, 3.0)]).two_port(F, 1.0, side="back")


@pytest.mark.parametrize("eps", [2.73 - 0.14j, 5.24 - 0.69j, 3.91 - 0.19j])
def test_slab_follows_itu_r_p2040(eps):
    """A slab in air: the single-layer coefficients of ITU-R P.2040 (TM reflection of opposite sign)."""
    d = 0.2
    cos_t = np.linspace(0.05, 1.0, 30)
    s2 = 1 - cos_t ** 2
    root = np.sqrt(eps - s2)
    q = 2 * np.pi * d / LAM * root
    for pol, r1 in (("te", (cos_t - root) / (cos_t + root)), ("tm", (eps * cos_t - root) / (eps * cos_t + root))):
        R = r1 * (1 - np.exp(-2j * q)) / (1 - r1 ** 2 * np.exp(-2j * q))
        T = (1 - r1 ** 2) * np.exp(-1j * q) / (1 - r1 ** 2 * np.exp(-2j * q))
        tp = lem.LayerStack([lem.Layer(d, eps)], backing="background").two_port(F, cos_t)
        sign = 1 if pol == "te" else -1
        assert np.allclose(getattr(tp, "gamma_" + pol), sign * R, rtol=1e-11, atol=1e-13)
        assert np.allclose(getattr(tp, "t_" + pol), T, rtol=1e-11, atol=0)
    # "free_space" is the older name of the same backing; a 5 m lossy wall neither overflows nor leaks
    old = lem.LayerStack([lem.Layer(d, eps)], backing="free_space").two_port(F, cos_t)
    assert np.array_equal(old.t_te, tp.t_te) and tp.thickness == d
    thick = lem.LayerStack([lem.Layer(5.0, eps)], backing="background").two_port(F, cos_t)
    assert np.all(np.isfinite(thick.t_te)) and np.abs(thick.t_te).max() < 1e-15
    assert np.allclose(thick.gamma_te, (cos_t - root) / (cos_t + root), rtol=1e-12)


def test_surface_model_at_and_beyond_grazing():
    k = K0
    kt = np.array([0.0, 0.5 * k, k, 1.3 * k, 3.0 * k])
    # an impedance is itself at every tangential wavenumber; a conductor is 0
    z = lem.Impedance(80 + 120j)._surface_model(F)
    assert z.edge_class == "impedance" and np.allclose(z.equivalent_impedance(kt), 80 + 120j)
    assert lem.PEC()._surface_model(F).edge_class == "pec" and lem.Impedance(0)._surface_model(F).edge_class == "pec"
    assert np.all(lem.PEC()._surface_model(F).two_port(kt).gamma_tm == -1)
    # a grounded layer: Z_TM = j eta (kz / (eps k)) tan(kz d), Z_TE = j eta (mu k / kz) tan(kz d)  [Chew ch. 2]
    eps, mu, d = 4 - 1.5j, 1.2 - 0.3j, 0.1 * LAM
    coat = lem.LayerStack([lem.Layer(d, eps, mu)])._surface_model(F)
    assert coat.edge_class == "impedance" and not coat.symmetric
    kz = np.sqrt(eps * mu * k * k - kt ** 2)
    z_te, z_tm = coat.equivalent_impedance(kt)
    assert np.allclose(z_tm, 1j * ETA0 * kz / (eps * k) * np.tan(kz * d), rtol=1e-12)
    assert np.allclose(z_te, 1j * ETA0 * mu * k / kz * np.tan(kz * d), rtol=1e-12)
    # at real angles the model is LayerStack.two_port
    cos_t = np.array([1.0, 0.7, 0.2])
    a = coat.two_port(k * np.sqrt(1 - cos_t ** 2))
    b = coat.material.two_port(F, cos_t)
    assert np.allclose(a.gamma_te, b.gamma_te, rtol=1e-12) and np.allclose(a.gamma_tm, b.gamma_tm, rtol=1e-12)
    assert isinstance(a, TwoPort) and np.all(a.t_te == 0)
    with pytest.raises(InputError):
        SurfaceModel(lem.CellImpedance.uniform(3, 50.0), F)          # per cell: _surface_model(..., cell=i)
    with pytest.raises(InputError, match="equivalent_impedance"):
        coat.impedance_matrix()
    assert np.allclose(z.cross_coupling([0.0, 40.0]), 0.0)


def _jones(Z, axis, n, p, kt, eta=ETA0, k=K0):
    """(Z' - Z_w)(Z' + Z_w)^-1 in (TM, TE), built from vectors: independent of the package's rotation."""
    u = axis - (axis @ n) * n
    u = u / np.linalg.norm(u)
    v, s = np.cross(n, u), np.cross(n, p)
    R = np.array([[u @ p, u @ s], [v @ p, v @ s]])
    q = np.sqrt(1 - (kt / k) ** 2 + 0j)
    q = -q if q.imag > 0 else q
    Zw = np.diag([eta * q, eta / q])
    Zp = R.T @ Z @ R
    return (Zp - Zw) @ np.linalg.inv(Zp + Zw), Zp


def test_tensor_impedance_in_the_surface_model():
    """An anisotropic face against k_t and the direction of travel [Senior & Volakis 1995; Hoppe & Rahmat-Samii 1995]."""
    rng = np.random.default_rng(5)
    n = np.array([0.0, 0.0, 1.0])
    kts = K0 * np.array([0.0, 0.4, 0.9, 1.3, 2.5])
    for _ in range(40):
        a = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
        Z = 150 * (a @ a.conj().T) + 1j * 200 * (lambda b: b + b.T)(rng.normal(size=(2, 2)))   # passive: Hermitian part >= 0
        if rng.random() < 0.3:
            Z = Z + 60 * np.array([[0, 1], [-1, 0]]) * rng.normal()                             # not reciprocal
        axis = rng.normal(size=3)
        m = lem.TensorImpedance(Z, axis)._surface_model(F)
        assert m.edge_class == "tensor"
        for kt in kts:
            ang = rng.uniform(0, 2 * np.pi)
            p = np.array([np.cos(ang), np.sin(ang), 0.0])
            phi = m.angle_from_axis(n, p)
            G, Zp = _jones(Z, axis, n, p, kt)
            tp = m.two_port(kt, phi_deg=phi)
            assert np.allclose(tp.reflection_matrix()[0], G, rtol=1e-11, atol=1e-12)
            assert np.allclose(m.impedance_matrix(phi), Zp, rtol=1e-12, atol=1e-10)
            assert np.allclose(m.equivalent_impedance(kt, phi_deg=phi), [[Zp[1, 1]], [Zp[0, 0]]], rtol=1e-12)
            assert m.cross_coupling(phi) == pytest.approx(max(abs(Zp[0, 1]), abs(Zp[1, 0])) / max(abs(Zp[0, 0]), abs(Zp[1, 1])))

    # an isotropic tensor is an Impedance in every direction; a diagonal one is two of them on its axes
    kt = K0 * np.array([0.0, 0.5, 1.0, 1.7])
    iso = lem.TensorImpedance(np.eye(2) * (140 - 35j), (0.3, 1, 0))._surface_model(F).two_port(kt, phi_deg=63.0)
    ref = lem.Impedance(140 - 35j)._surface_model(F).two_port(kt)
    assert np.allclose(iso.gamma_te, ref.gamma_te, rtol=1e-13) and np.allclose(iso.gamma_tm, ref.gamma_tm, rtol=1e-13)
    assert np.abs(iso.gamma_tm_from_te).max() < 1e-13 and ref.gamma_tm_from_te is None
    assert np.array_equal(ref.reflection_matrix()[:, 0, 1], np.zeros(4))
    strips = lem.TensorImpedance(np.diag([20 + 300j, 900.0]), (1, 0, 0))._surface_model(F)
    along, across = strips.two_port(kt, phi_deg=0.0), strips.two_port(kt, phi_deg=90.0)
    zu, zv = (lem.Impedance(z)._surface_model(F).two_port(kt) for z in (20 + 300j, 900.0))
    assert np.allclose(along.gamma_tm, zu.gamma_tm) and np.allclose(along.gamma_te, zv.gamma_te)
    assert np.allclose(across.gamma_tm, zv.gamma_tm) and np.allclose(across.gamma_te, zu.gamma_te)
    assert np.all(np.isfinite(along.reflection_matrix()))             # including exact grazing

    # a lossless face returns all the power, a reciprocal one is symmetric in power waves
    X = np.array([[250.0, 90.0], [90.0, -400.0]])
    tp = lem.TensorImpedance(1j * X, (1, 0.4, 0))._surface_model(F).two_port(K0 * np.array([0.2, 0.7]), phi_deg=28.0)
    for i in range(2):
        G = tp.reflection_matrix()[i]
        Yw = np.diag([1 / tp.z_in_tm[i].real, 1 / tp.z_in_te[i].real])
        assert np.allclose(G.conj().T @ Yw @ G, Yw, rtol=1e-12, atol=1e-18)
        assert tp.gamma_tm_from_te[i] / tp.z_in_tm[i] == pytest.approx(tp.gamma_te_from_tm[i] / tp.z_in_te[i], rel=1e-12)

    # surface waves: det(Z' + Z_w) = 0 at each pole; along the axes of a diagonal tensor the closed forms
    Z = np.array([[30 + 260j, 10 - 25j], [10 - 25j, 15 - 700j]])
    m = lem.TensorImpedance(Z, (1, 0, 0))._surface_model(F)
    for phi in (0.0, 15.0, 25.0):                                     # inductive along u, capacitive along v
        waves = m.surface_wave_modes(phi_deg=phi)
        assert len(waves) == 2 and all(w.polarisation == "hybrid" for w in waves)
        for w in waves:
            q = np.sqrt(1 - (w.kt / K0) ** 2)
            q = -q if q.imag > 0 else q
            Zp = m.impedance_matrix(phi)
            assert abs(np.linalg.det(Zp + np.diag([ETA0 * q, ETA0 / q]))) < 1e-8 * ETA0 ** 2
    assert m.surface_wave_modes(phi_deg=90.0) == []                   # and none for travel along v
    waves = {w.polarisation: w.kt for w in strips.surface_wave_modes(phi_deg=0.0)}
    assert list(waves) == ["TM"]                                      # inductive along the strips; resistive across
    assert waves["TM"] == pytest.approx(lem.Impedance(20 + 300j)._surface_model(F).surface_wave_modes()[0].kt, rel=1e-12)
    assert strips.surface_wave_modes(phi_deg=90.0) == []              # TE needs a capacitive face

    # per-cell materials: one model per triangle, or per material
    cells = lem.CellTensorImpedance(np.stack([Z, np.zeros((2, 2)), np.eye(2) * 75.0]), (0.0, 1.0, 0.0))
    one = cells._surface_model(F, cell=0)
    assert np.allclose(one.two_port(kt, phi_deg=40.0).reflection_matrix(),
                       lem.TensorImpedance(Z, (0, 1, 0))._surface_model(F).two_port(kt, phi_deg=40.0).reflection_matrix())
    assert cells._surface_model(F, cell=1).edge_class == "pec" and np.all(cells._surface_model(F, cell=1).two_port(kt).gamma_te == -1)
    scalar = lem.CellImpedance(np.array([0.0, 50.0, 30 + 80j]))
    assert [scalar._surface_model(F, cell=i).edge_class for i in range(3)] == ["pec", "impedance", "impedance"]
    assert np.allclose(scalar._surface_model(F, cell=2).equivalent_impedance(kt), 30 + 80j)
    mixed = lem.CellMaterials(np.array([0, 1, 1, 2]), {0: lem.PEC(), 1: lem.Impedance(50.0),
                                                       2: lem.TensorImpedance(Z, (1, 0, 0))})._surface_models(F)
    assert [mixed[i].edge_class for i in (0, 1, 2)] == ["pec", "impedance", "tensor"]


def test_tensor_surface_model_is_the_operator_of_the_models():
    """A tensor plate's specular return over a conductor's: the model's Jones matrix, as the kernels apply it."""
    import validate_physics as V
    plate = lem.mesh.plate(6 * V.LAM, 6 * V.LAM, spacing=V.LAM / 8)
    Z = np.array([[120 - 40j, 30 + 10j], [30 + 10j, 400 + 90j]])
    th, az, ang = 50.0, 70.0, 35.0
    axis = np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang)), 0.0])
    s = V._specular(lem.Surface(plate, lem.TensorImpedance(Z, axis)), th, az)
    sp = V._specular(plate, th, az)
    m = lem.TensorImpedance(Z, axis)._surface_model(V.F0)
    travel = -np.array([np.cos(np.radians(az)), np.sin(np.radians(az)), 0.0])
    cth = np.cos(np.radians(th))
    G = m.two_port(2 * np.pi / V.LAM * np.sin(np.radians(th)), phi_deg=m.angle_from_axis([0, 0, 1.0], travel)).reflection_matrix()[0]
    got = [abs(s[1, 1] / sp[1, 1]), abs(s[0, 0] / sp[0, 0]), abs(s[0, 1] / sp[0, 0]), abs(s[1, 0] / sp[0, 0])]
    assert np.allclose(got, [abs(G[0, 0]), abs(G[1, 1]), abs(G[1, 0]) * cth, abs(G[0, 1]) / cth], atol=1e-9)


def test_bisection_of_symmetric_sheets():
    """Even and odd halves of a wall: Gamma = (Ge + Go) / 2 and T = (Ge - Go) / 2 [Rojas & Pathak 1989]."""
    kt = K0 * np.array([0.0, 0.3, 0.8, 0.999, 1.4])
    sheet = lem.LayerStack([lem.Layer(0.0, sheet_impedance=200.0)], backing="background")._surface_model(F)
    assert sheet.edge_class == "sheet" and sheet.symmetric
    even, odd = sheet.bisection_impedances(kt)
    assert np.allclose(even, 400.0) and np.allclose(odd, 0.0)        # a resistive sheet: 2 R and a conductor
    skin, core = lem.Layer(1e-3, 4.2 - 0.06j), lem.Layer(8e-3, 1.1 - 0.002j)
    walls = [lem.LayerStack([lem.Layer(7e-3, 4.2 - 0.06j)], backing="background"),            # monolithic
             lem.LayerStack([skin, core, skin], backing="background"),                          # A-sandwich
             lem.LayerStack([skin, core, skin, core, skin], backing="background"),             # C-sandwich
             lem.LayerStack([lem.Layer(2e-3, 3.0), lem.Layer(2e-3, 3.0, sheet_impedance=150 - 80j)],
                            backing="background")]                                              # sheet at the middle
    for wall in walls:
        m = wall._surface_model(F)
        assert m.symmetric
        tp = m.two_port(kt)
        (ze_te, ze_tm), (zo_te, zo_tm) = m.bisection_impedances(kt)
        for g, t, zw, ze, zo in ((tp.gamma_te, tp.t_te, tp.z_in_te, ze_te, zo_te),
                                 (tp.gamma_tm, tp.t_tm, tp.z_in_tm, ze_tm, zo_tm)):
            ge, go = (ze - zw) / (ze + zw), (zo - zw) / (zo + zw)
            assert np.allclose(g, (ge + go) / 2, rtol=1e-10, atol=1e-12)
            assert np.allclose(t, (ge - go) / 2, rtol=1e-10, atol=1e-12)
    lopsided = lem.LayerStack([skin, core], backing="background")._surface_model(F)
    assert lopsided.edge_class == "sheet" and not lopsided.symmetric
    with pytest.raises(InputError, match="same seen from either side"):
        lopsided.bisection_impedances(kt)


def test_surface_waves():
    """Poles beyond k: closed forms for an impedance, the dispersion equations for a grounded slab [AEE ch. 8]."""
    k = K0
    tm = lem.Impedance(30 + 200j)._surface_model(F).surface_wave_modes()
    assert [w.polarisation for w in tm] == ["TM"]
    assert tm[0].kt == pytest.approx(k * np.sqrt(1 - ((30 + 200j) / ETA0) ** 2), rel=1e-14) and tm[0].kt.imag < 0
    te = lem.Impedance(10 - 500j)._surface_model(F).surface_wave_modes()
    assert [w.polarisation for w in te] == ["TE"]
    assert abs(1 / lem.Impedance(10 - 500j)._surface_model(F).two_port(te[0].kt).gamma_te[0]) < 1e-12
    assert lem.Impedance(100.0)._surface_model(F).surface_wave_modes() == []
    assert lem.PEC()._surface_model(F).surface_wave_modes() == []

    eps = 2.55

    def tm_mode(beta, d):                                            # eps a = kz tan(kz d), a = sqrt(beta^2 - k^2)
        kz = np.sqrt(eps * k * k - beta * beta)
        return eps * np.sqrt(beta * beta - k * k) - kz * np.tan(kz * d)

    def te_mode(beta, d):                                            # a = -kz cot(kz d)
        kz = np.sqrt(eps * k * k - beta * beta)
        return np.sqrt(beta * beta - k * k) + kz / np.tan(kz * d)

    thin = lem.LayerStack([lem.Layer(0.1 * LAM, eps)])._surface_model(F).surface_wave_modes()
    assert [w.polarisation for w in thin] == ["TM"]                  # TM0 only: TE1 is cut off below 0.2 lambda
    beta = brentq(tm_mode, k * (1 + 1e-9), k * np.sqrt(eps) * (1 - 1e-9), args=(0.1 * LAM,), xtol=1e-14, rtol=1e-15)
    assert thin[0].kt.real == pytest.approx(beta, rel=1e-10) and abs(thin[0].kt.imag) < 1e-10 * k
    thick = lem.LayerStack([lem.Layer(0.3 * LAM, eps)])._surface_model(F).surface_wave_modes()
    assert sorted(w.polarisation for w in thick) == ["TE", "TM"]
    kz_cut = np.pi / (2 * 0.3 * LAM)                                 # TE1 lives above kz d = pi / 2
    b_te = brentq(te_mode, k * (1 + 1e-9), np.sqrt(eps * k * k - kz_cut ** 2) * (1 - 1e-9), args=(0.3 * LAM,),
                  xtol=1e-14, rtol=1e-15)
    b_tm = brentq(tm_mode, np.sqrt(eps * k * k - kz_cut ** 2) * (1 + 1e-9), k * np.sqrt(eps) * (1 - 1e-9),
                  args=(0.3 * LAM,), xtol=1e-14, rtol=1e-15)
    got = {w.polarisation: w.kt for w in thick}
    assert got["TE"].real == pytest.approx(b_te, rel=1e-10) and got["TM"].real == pytest.approx(b_tm, rel=1e-10)
    # loss moves the pole below the real axis; a wall in air guides waves too (they are found, as poles)
    lossy = lem.LayerStack([lem.Layer(0.1 * LAM, eps - 0.05j)])._surface_model(F).surface_wave_modes()
    assert len(lossy) == 1 and lossy[0].kt.imag < 0 and lossy[0].kt.real == pytest.approx(beta, rel=1e-2)
    assert abs(1 / lem.LayerStack([lem.Layer(0.1 * LAM, eps - 0.05j)])._surface_model(F).two_port(lossy[0].kt).gamma_tm[0]) < 1e-8
