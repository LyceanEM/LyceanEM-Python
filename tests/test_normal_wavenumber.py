"""The root of the normal wavenumber in layer stacks: which wave leaves the interface.

Exact references: the Fresnel coefficients, and the spectral (Sommerfeld)
integral of a line source in a half-space [Chew ch. 2; AEE ch. 11].
"""
import numpy as np
import pytest
from scipy.special import hankel2

import lyceanem as lem
from lyceanem.materials import _normal_wavenumber

F = 1e9
LAM = lem.C0 / F
K0 = 2 * np.pi / LAM


def reflection_0_2_2(stack, frequency, cos_theta, eps_b=1.0, mu_b=1.0):
    """LayerStack.reflection as released in 0.2.2: Im(kz / k_b) <= 0 in every medium."""
    c = np.clip(np.atleast_1d(np.asarray(cos_theta, float)), 1e-6, 1.0)
    s2 = 1.0 - c * c
    k_b = 2 * np.pi * frequency * np.sqrt(complex(eps_b) * complex(mu_b)) / 299792458.0
    eta_b = 376.730313412 * np.sqrt(complex(mu_b) / complex(eps_b))

    def line(eps, mu):
        q = np.sqrt(eps * mu / (eps_b * mu_b) - s2 + 0j)
        q = np.where(q.imag > 0, -q, q)
        q = np.where((q.imag == 0) & (q.real < 0), -q, q)
        return q, (mu / mu_b) / q, q / (eps / eps_b)

    z_out = (1.0 / c, c + 0j)
    lines = [line(L.eps_r(frequency), complex(L.relative_permeability)) for L in stack.layers]
    last = lines[-1]
    if stack.backing == "pec":
        g = [-np.ones(len(c), complex), -np.ones(len(c), complex)]
    else:
        zb = z_out if stack.backing == "free_space" else line(
            stack.backing.eps_r(frequency), complex(stack.backing.relative_permeability))[1:]
        g = [(zb[i] - last[1 + i]) / (zb[i] + last[1 + i]) for i in range(2)]
    for j in range(len(stack.layers) - 1, -1, -1):
        L, (q, z_te, z_tm) = stack.layers[j], lines[j]
        ph = np.exp(-2j * q * k_b * L.thickness)
        outer = z_out if j == 0 else lines[j - 1][1:]
        for i, z in enumerate((z_te, z_tm)):
            gi = g[i] * ph
            if L.sheet_impedance is not None:
                y = z * eta_b / complex(L.sheet_impedance)
                gi = (2 * gi - y * (1 + gi)) / (2 + y * (1 + gi))
            r = (z - outer[i]) / (z + outer[i])
            g[i] = (r + gi) / (1 + r * gi)
    return g[0], g[1]


def random_stacks(rng, n):
    for _ in range(n):
        layers = []
        for _ in range(rng.integers(1, 5)):
            eps = rng.uniform(1, 12) - 1j * rng.choice([0.0, rng.uniform(0, 3)])
            mu = rng.choice([1.0, rng.uniform(1, 3) - 1j * rng.uniform(0, 1)])
            sheet = rng.choice([None, None, 377.0, 120 - 60j])
            layers.append(lem.Layer(rng.uniform(0, 0.2), eps, mu, rng.choice([0.0, 0.05]), sheet))
        backing = rng.choice(["pec", "free_space", "medium", "metal", "double_negative"])
        backing = {"medium": lem.Medium(rng.uniform(1, 20) - 1j * rng.choice([0.0, rng.uniform(0, 5)])),
                   "metal": lem.Medium(-12 - 1.5j),
                   "double_negative": lem.Medium(-2 - 0.1j, -1.5 - 0.2j)}.get(backing, backing)
        yield lem.LayerStack(layers, backing=backing)


def test_a_lossless_background_is_unchanged():
    """Real tangential wavenumber: the decaying root, bit for bit as in 0.2.2 (any passive backing)."""
    rng = np.random.default_rng(7)
    cos_t = np.r_[np.linspace(0, 1, 41), rng.uniform(0, 1, 20)]
    for stack in random_stacks(rng, 200):
        for eps_b, mu_b in ((1.0, 1.0), (2.1, 1.0), (4.0, 1.5)):
            new = stack.reflection(F, cos_t, eps_b, mu_b)
            old = reflection_0_2_2(stack, F, cos_t, eps_b, mu_b)
            assert np.array_equal(new[0], old[0]) and np.array_equal(new[1], old[1])
    # a backward-wave (double-negative) half-space: phase towards the interface, power away, decaying
    q = _normal_wavenumber((-2 - 0.1j) * (-1.5 - 0.2j), 1.0, np.array([0.0, 0.5, 0.99]))
    assert np.all(q.real < 0) and np.all(q.imag < 0) and np.all((q / (-1.5 - 0.2j)).real > 0)


@pytest.mark.parametrize("eps_soil", [4 - 0.2j, 15 - 1.5j, 5.24 - 0.69j, 2.53 - 0.001j])
def test_a_wave_leaving_a_lossy_medium_for_air(eps_soil):
    """Looking up from lossy ground: the Fresnel coefficients with the root that leaves the interface.

    0.2.2 took the root that decays into the air, which below the critical
    angle is the wave coming back: |Gamma| = 3.0 at normal incidence for
    eps_r = 4 - 0.2j, against 0.33.
    """
    n1 = np.sqrt(eps_soil)
    crit = np.degrees(np.arcsin(1 / n1.real))
    deg = np.r_[np.linspace(0, crit - 1.5, 30), np.linspace(crit + 1.5, 89.5, 30)]
    c = np.cos(np.radians(deg))
    up = lem.LayerStack([lem.Layer(0.0, eps_soil)], backing=lem.Medium(1.0))
    g_te, g_tm = up.reflection(F, c, eps_b=eps_soil)
    kz = np.sqrt(1 - eps_soil * (1 - c * c) + 0j)                # in the air, over k0
    kz = np.where(deg < crit, np.where(kz.real < 0, -kz, kz), np.where(kz.imag > 0, -kz, kz))
    assert np.allclose(g_te, (n1 * c - kz) / (n1 * c + kz), rtol=1e-12, atol=1e-13)
    assert np.allclose(g_tm, (kz * eps_soil - n1 * c) / (kz * eps_soil + n1 * c), rtol=1e-12, atol=1e-13)
    assert abs(g_te[0]) == pytest.approx(abs((n1 - 1) / (n1 + 1)), rel=1e-12)       # normal incidence
    assert np.all(np.abs(g_te[deg < crit - 5]) < 1) and np.all(np.abs(g_tm[deg < crit - 5]) < 1)
    old = np.abs(reflection_0_2_2(up, F, c, eps_soil)[0])
    assert old[0] > 1.5 or eps_soil.imag > -0.01                 # what this replaces
    # the same medium on both sides reflects nothing, and a lossless one is as before
    same = lem.LayerStack([lem.Layer(0.01, eps_soil)], backing=lem.Medium(eps_soil))
    assert np.abs(same.reflection(F, c, eps_b=eps_soil)).max() < 1e-12


def _gauss(a, b, panels, order=16):
    x, w = np.polynomial.legendre.leggauss(order)
    e = np.linspace(a, b, panels + 1)
    h = 0.5 * np.diff(e)[:, None]
    return (h * x + 0.5 * (e[:-1] + e[1:])[:, None]).ravel(), (h * w).ravel()


def buried_line_source(k1, k2, depth, x, z):
    """Field in a lossless upper half-space (k2) of a line source ``depth`` below it in k1 (E along the source).

    (1 / pi) int T exp(-j kx x - j kz1 depth - j kz2 z) / kz1 dkx over real kx, T = 2 kz1 / (kz1 + kz2),
    Im(kz) <= 0: the spectral form of H0^(2)(k rho), to which it reduces for k1 = k2 [Chew ch. 2].
    """
    t, wt = _gauss(0, np.pi / 2, 400)
    u, wu = _gauss(0, np.arcsinh(45 / (k2 * z.min())), 400)
    kx = np.r_[k2 * np.sin(t), k2 * np.cosh(u)]
    w = np.r_[wt * k2 * np.cos(t), wu * k2 * np.sinh(u)]
    kz2 = np.r_[k2 * np.cos(t), -1j * k2 * np.sinh(u)]
    kz1 = np.sqrt(k1 * k1 - kx * kx + 0j)
    kz1 = np.where(kz1.imag > 0, -kz1, kz1)
    f = 2 / (kz1 + kz2) * np.exp(-1j * kz1 * depth) * w
    return (2 / np.pi) * (f * np.cos(np.outer(x, kx)) * np.exp(-1j * np.outer(z, kz2))).sum(1)


def seen_from_the_air(eps_soil, depth, x, z, reflection):
    """Kirchhoff integral over the interface with the local plane-wave transmission [AEE §7.8-7.10].

    At each interface point the buried source's field is taken as a plane
    wave from the source's direction; the transmitted field 1 + Gamma and
    its normal derivative -j kz2 (1 + Gamma), kz2 = kz1 (1 - Gamma) / (1 +
    Gamma), radiate into the air. This is the model LyceanEM uses for a
    penetrable surface, in two dimensions.
    """
    k1 = K0 * np.sqrt(eps_soil)
    dx = 2 * np.pi / k1.real / 12
    half = 14 * LAM
    xs = np.arange(-half, half + dx / 2, dx)
    taper = 0.5 - 0.5 * np.cos(np.pi * np.clip((half - np.abs(xs)) / (2 * LAM), 0, 1))
    R = np.hypot(xs, depth)
    cos_i = depth / R
    stack = lem.LayerStack([lem.Layer(0.0, eps_soil)], backing=lem.Medium(1.0))
    g = reflection(stack, F, cos_i, eps_soil)[0]
    kz2 = k1 * cos_i * (1 - g) / (1 + g)
    e_t = (1 + g) * hankel2(0, k1 * R) * taper
    r = np.hypot(x[:, None] - xs[None, :], z[:, None])
    return dx * (e_t * (kz2 * hankel2(0, K0 * r) / 4 + K0 * hankel2(1, K0 * r) * z[:, None] / r / 4j)).sum(1)


@pytest.mark.parametrize("eps_soil", [4 - 0.2j, 15 - 1.5j])
def test_a_buried_line_source_seen_from_the_air(eps_soil):
    """The root rule against an exact solution: a source 10 wavelengths deep, observers above the ground.

    The local plane-wave model improves with depth (its error here falls
    from -26 and -16 dB at 3 wavelengths to -37 and -27 dB at 10), which is
    the sign of the right root. With the 0.2.2 root the error stays at 0 dB.
    """
    depth = 10 * LAM
    z = np.repeat([1.0, 3.0], 4) * LAM
    x = np.tile([0.0, 0.5, 1.0, 1.5], 2) * z                     # up to 56 degrees from the vertical
    exact = buried_line_source(K0 * np.sqrt(eps_soil), K0, depth, x, z)
    one = buried_line_source(K0, K0, depth, x, z)                 # the reference itself: no interface
    assert np.allclose(one, hankel2(0, K0 * np.hypot(x, z + depth)), rtol=1e-8)

    new = seen_from_the_air(eps_soil, depth, x, z, lambda st, *a: st.reflection(*a))
    old = seen_from_the_air(eps_soil, depth, x, z, reflection_0_2_2)

    def err(m):
        return 20 * np.log10(np.linalg.norm(m - exact) / np.linalg.norm(exact))

    assert err(new) < -24
    assert np.abs(20 * np.log10(np.abs(new) / np.abs(exact))).max() < 0.4
    assert err(old) > -3                                          # the 0.2.2 root: wrong by its own size
