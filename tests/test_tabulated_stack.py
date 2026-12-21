"""TabulatedStack: a surface defined by its reflection coefficient against frequency (and angle).

References: the layer stacks and impedances it is tabulated from, whose own
tests are in ``test_two_port.py`` and ``test_physics.py``.
"""
import numpy as np
import pytest

import lyceanem as lem
from lyceanem import core
from lyceanem.errors import InputError, NotSupportedError

ETA0 = 376.730313412
FREQS = np.linspace(8e9, 12e9, 41)
RAM = lem.LayerStack([lem.Layer(2e-3, 7 - 0.6j, 1.6 - 1.4j)])                   # a magnetic absorber on metal
SALISBURY = lem.LayerStack([lem.Layer(7.5e-3, sheet_impedance=ETA0)])           # resonant at 10 GHz


def tabulate(stack, angles_deg, freqs=FREQS, **kw):
    c = np.cos(np.radians(angles_deg))
    g = np.array([stack.reflection(f, c) for f in freqs])
    return lem.TabulatedStack(freqs, g[:, 0], g[:, 1], angles_deg=angles_deg, **kw)


def mirror_fields(material, frequency=None, signal=None, medium=lem.FREE_SPACE):
    """A small aperture over a 4-wavelength plate of the material: the scattered field at two points."""
    lam = lem.C0 / 10e9
    ap = lem.mesh.aperture_grid(lam, lam, spacing=lam / 4)
    plate = lem.mesh.plate(4 * lam, 4 * lam, spacing=lam / 5).transformed(
        lem.Pose.from_euler(x_deg=180).translated([0, 0, 0.3]))
    sinks = lem.PointSet(np.array([[0.02, 0, 0.1], [-0.03, 0.01, 0.15]]), np.array([[0, 0, 1.0]] * 2))
    kw = dict(excitation=lem.Uniform((1, 0, 0)), scattering=1, line_of_sight=False, medium=medium,
              environment=lem.Environment(scatterers=[lem.Surface(plate, material)]))
    if signal is None:
        return lem.scattering(ap, sinks, frequency=frequency, **kw).e
    return lem.time_domain.scattering(ap, sinks, signal=signal, sample_rate=40e9, **kw).e


def test_data_by_angle_reproduce_the_stack_they_came_from():
    angles = np.arange(0.0, 81.0, 2.5)
    for stack in (RAM, SALISBURY):
        tab = tabulate(stack, angles)
        c = np.cos(np.radians(angles))
        for f in (FREQS[0], FREQS[17], FREQS[-1]):                    # at the data: exact
            for got, want in zip(tab.reflection(f, c), stack.reflection(f, c)):
                assert np.allclose(got, want, rtol=0, atol=1e-12)
        between = np.cos(np.radians([1.0, 21.3, 47.7, 78.9]))         # between angles and frequencies
        for got, want in zip(tab.reflection(10.03e9, between), stack.reflection(10.03e9, between)):
            assert np.abs(got - want).max() < 5e-3                    # set by the 2.5 degree, 0.1 GHz data
    # past the last angle the surface keeps its impedance: good for a thin, dense absorber, and right at grazing
    tab = tabulate(RAM, np.arange(0.0, 61.0, 5.0))
    far = np.cos(np.radians([65.0, 75.0, 85.0, 89.0]))
    for got, want in zip(tab.reflection(10e9, far), RAM.reflection(10e9, far)):
        assert np.abs(got - want).max() < 5e-3
    te, tm = tab.reflection(10e9, [0.0])
    assert te[0] == pytest.approx(-1, abs=1e-4) and tm[0] == pytest.approx(1, abs=1e-4)
    assert "41 frequencies" in repr(tab) and not tab.transmits


@pytest.mark.parametrize("z", [120 + 60j, 30 - 400j, 0.0, np.inf])
def test_normal_incidence_data_act_as_an_impedance(z):
    """Gamma(f) alone: the surface impedance eta (1 + Gamma) / (1 - Gamma) at every angle, both polarisations."""
    g0 = 1.0 if np.isinf(z) else (z - ETA0) / (z + ETA0)             # +1: a magnetic conductor; -1: a conductor
    tab = lem.TabulatedStack(FREQS, np.full(len(FREQS), g0))
    c = np.array([1.0, 0.8, 0.3, 0.01])
    te, tm = tab.reflection(9.3e9, c)
    if np.isinf(z):
        assert np.allclose(te, 1.0) and np.allclose(tm, 1.0)
    else:
        assert np.allclose(te, (z * c - ETA0) / (z * c + ETA0), rtol=1e-13, atol=1e-15)
        assert np.allclose(tm, (z - ETA0 * c) / (z + ETA0 * c), rtol=1e-13, atol=1e-15)
        # in another lossless background the impedance is kept
        eta_b = ETA0 / np.sqrt(2.1)
        te, tm = tab.reflection(9.3e9, c, eps_b=2.1)
        assert np.allclose(te, (z * c - eta_b) / (z * c + eta_b), rtol=1e-12, atol=1e-14)
        assert np.allclose(tm, (z - eta_b * c) / (z + eta_b * c), rtol=1e-12, atol=1e-14)
    model = tab._surface_model(9.3e9)
    assert model.edge_class == "impedance" and model.surface_wave_modes() == []
    if np.isfinite(z) and z != 0:
        k = 2 * np.pi * 9.3e9 / lem.C0
        assert np.allclose(model.equivalent_impedance(k * np.array([0.0, 0.6, 1.5])), z, rtol=1e-10)


def test_in_the_models_a_tabulated_stack_is_the_stack():
    """Through the solver, frequency and time domain, on the kernels' own angle grid: the same fields."""
    grid = np.degrees(np.arccos(np.clip(np.linspace(0.0, 1.0, core.physics.N_THETA), 1e-6, 1.0)))[::-1]
    freqs = np.arange(8e9, 12.01e9, 0.5e9)
    tab = tabulate(RAM, grid, freqs)
    for f in (9e9, 11.5e9):
        ref = mirror_fields(RAM, f)
        assert np.abs(mirror_fields(tab, f) - ref).max() < 1e-9 * np.abs(ref).max()
    # between frequency samples: linear interpolation of data 0.5 GHz apart
    ref = mirror_fields(RAM, 10.2e9)
    assert np.abs(mirror_fields(tab, 10.2e9) - ref).max() < 2e-2 * np.abs(ref).max()    # 0.8 % here
    # every bin of a time-domain run reads the table at its own frequency
    t = np.arange(400) / 40e9
    sig = np.cos(2 * np.pi * 9e9 * t) + np.cos(2 * np.pi * 11e9 * t)
    ref = mirror_fields(RAM, signal=sig)
    assert np.abs(ref).max() > 0 and np.abs(mirror_fields(tab, signal=sig) - ref).max() < 1e-9 * np.abs(ref).max()
    with pytest.raises(InputError, match="outside the tabulated range"):
        mirror_fields(tab, 13e9)
    # normal-incidence data against the impedance they stand for (the table's own interpolation, 1e-3)
    z = 150 + 80j
    flat = lem.TabulatedStack(freqs, np.full(len(freqs), (z - ETA0) / (z + ETA0)))
    ref = mirror_fields(lem.Impedance(z), 10e9)
    assert np.abs(mirror_fields(flat, 10e9) - ref).max() < 2e-3 * np.abs(ref).max()
    # per-cell use, and a lossy background is refused
    plate = lem.mesh.plate(0.1, 0.1, spacing=0.02)
    mixed = lem.CellMaterials(np.arange(len(plate)) % 2, {0: lem.PEC(), 1: tab})
    assert lem.Surface(plate, mixed).material is mixed
    with pytest.raises(NotSupportedError, match="lossless"):
        mirror_fields(tab, 10e9, medium=lem.Medium(1.0, conductivity=0.01))


def test_conventions_and_reference_plane():
    angles = np.array([0.0, 20.0, 40.0, 60.0])
    c = np.cos(np.radians(angles))
    g = np.array([RAM.reflection(f, c) for f in FREQS])
    ours = lem.TabulatedStack(FREQS, g[:, 0], g[:, 1], angles_deg=angles)
    optics = lem.TabulatedStack(FREQS, g[:, 0], -g[:, 1], angles_deg=angles, tm_convention="fresnel")
    assert np.array_equal(ours.reflection(10e9, c)[1], optics.reflection(10e9, c)[1])
    with pytest.raises(InputError, match='tm_convention="fresnel"'):
        lem.TabulatedStack(FREQS, g[:, 0], -g[:, 1], angles_deg=angles)
    # a conductor simulated with its reference plane 30 mm in front of it
    d = 0.03
    k = 2 * np.pi * FREQS[:, None] / lem.C0
    port = -np.exp(-2j * k * c[None, :] * d)
    plate = lem.TabulatedStack(FREQS, port, port, angles_deg=angles, reference_distance=d)
    assert np.allclose(plate.reflection(9.7e9, c), -1.0, atol=1e-12)


def test_a_sheet_with_transmission_data():
    """Reflection and transmission of a wall in air; the even and odd halves carry it beyond the data."""
    r = 200.0
    g0, t0 = -ETA0 / (2 * r + ETA0), 2 * r / (2 * r + ETA0)          # a resistive sheet at normal incidence
    tab = lem.TabulatedStack(FREQS, np.full(41, g0), transmission=np.full(41, t0))
    sheet = lem.LayerStack([lem.Layer(0.0, sheet_impedance=r)], backing="background")
    c = np.array([1.0, 0.7, 0.2, 0.01])
    got, want = tab.two_port(10e9, c), sheet.two_port(10e9, c)
    for name in ("gamma_te", "gamma_tm", "t_te", "t_tm", "kz_out", "z_out_te"):
        assert np.allclose(getattr(got, name), getattr(want, name), rtol=1e-12, atol=1e-14)   # exact at every angle
    back = tab.two_port(10e9, c, side="back")
    assert np.array_equal(back.t_te, got.t_te) and tab.transmits
    model = tab._surface_model(10e9)
    assert model.edge_class == "sheet" and model.symmetric
    even, odd = model.bisection_impedances(2 * np.pi * 10e9 / lem.C0 * np.array([0.0, 0.5]))
    assert np.allclose(even, 2 * r, rtol=1e-10) and np.allclose(odd, 0.0, atol=1e-9)

    # a radome skin tabulated to 60 degrees
    skin = lem.LayerStack([lem.Layer(1.5e-3, 4.2 - 0.06j)], backing="background")
    angles = np.arange(0.0, 61.0, 5.0)
    ca = np.cos(np.radians(angles))
    tp = [skin.two_port(f, ca) for f in FREQS]
    tab = lem.TabulatedStack(FREQS, [p.gamma_te for p in tp], [p.gamma_tm for p in tp], angles_deg=angles,
                             transmission=[p.t_te for p in tp], transmission_tm=[p.t_tm for p in tp],
                             thickness=1.5e-3)
    got, want = tab.two_port(FREQS[10], ca), skin.two_port(FREQS[10], ca)
    assert np.allclose(got.t_tm, want.t_tm, atol=1e-12) and np.allclose(got.gamma_te, want.gamma_te, atol=1e-12)
    far = np.cos(np.radians([70.0, 80.0]))
    got, want = tab.two_port(10e9, far), skin.two_port(10e9, far)
    assert max(np.abs(got.t_te - want.t_te).max(), np.abs(got.gamma_tm - want.gamma_tm).max()) < 0.05   # 20 deg past the data
    assert got.thickness == 1.5e-3
    with pytest.raises(InputError, match="no back side"):
        tabulate(RAM, angles).two_port(10e9, 1.0, side="back")


def test_tabulated_stack_checks_its_inputs():
    g = np.full(41, -0.3 + 0.1j)
    with pytest.raises(InputError, match="increasing"):
        lem.TabulatedStack(FREQS[::-1], g)
    with pytest.raises(InputError, match="shape"):
        lem.TabulatedStack(FREQS, g[:5])
    with pytest.raises(InputError, match="reflection_tm"):
        lem.TabulatedStack(FREQS, np.tile(g[:, None], (1, 2)), angles_deg=[0.0, 30.0])
    with pytest.raises(InputError, match="below 90"):
        lem.TabulatedStack(FREQS, np.tile(g[:, None], (1, 2)), np.tile(g[:, None], (1, 2)), angles_deg=[0.0, 90.0])
    with pytest.raises(InputError, match="not passive"):
        lem.TabulatedStack(FREQS, 1.2 * np.ones(41))
    with pytest.raises(InputError, match="TensorImpedance"):
        lem.TabulatedStack(FREQS, g[:, None], 0.5 * g[:, None], angles_deg=[0.0])
    with pytest.raises(InputError, match="angles_deg"):
        lem.TabulatedStack(FREQS, g, g)
    one = lem.TabulatedStack([10e9], [-0.5])                          # one frequency: usable there only
    assert one.reflection(10e9, 1.0)[0][0] == pytest.approx(-0.5)
    with pytest.raises(InputError, match="outside"):
        one.reflection(10.5e9, 1.0)
