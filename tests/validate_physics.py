"""
Validation of per-cell impedance, edge currents and creeping waves (NumPy engine).

Run:  python tests/validate_physics.py [names], or through pytest (tests/test_physics.py)

Every check compares against an independent reference: an exact series or
moment-method solution written here in plain NumPy/SciPy that shares no code
with the package, a defining formula evaluated directly, or an equivalent
model built another way. Sources use the keys of REFERENCES.md.

 1. cells     per-cell impedance against per-surface materials (uniform,
              half-and-half, PEC cells, forced PEC) [Senior & Volakis 1995]
 2. wedges    edge extraction on a plate, box, capped cylinder and sphere
 3. fringe    stable evaluation of P_s, P_h against the defining cotangent
              formula; float32 against float64 at the removable singularities
              [Michaeli 1986a; DLMF 4.19.6]
 4. strip     3 x 10 wavelength plate, PO + edge currents against a 2-D
              moment method [Peterson et al. 1998]
 5. square    3 x 3 x 12 wavelength square cylinder (90-degree wedges) against
              the same moment method
 6. chains    the point, far-field and plane-wave edge kernels against each
              other; blockers; impedance cells carry no edges
 7. fock      Fock functions: contour against residues, table, limits
              [Fock 1965; Logan & Yee 1962]
 8. geometry  curvature of sphere and cylinder meshes; helical surface rays
              (pitch, Fock parameter, torsion) [Rusinkiewicz 2004; Polthier &
              Schmies 1998]
 9. cylinder  surface current of a cylinder mesh at normal and oblique
              incidence against the exact eigenfunction series [AEE §11.5]
10. sphere    RCS of sphere meshes (geodesic, jittered, lat-long) against the
              Mie series [AEE §11.8; Bohren & Huffman 1983]
11. guards    creeping waves change nothing on flat bodies or behind blockers
12. bistatic  multistatic_rcs: sphere meshes against the bistatic Mie series,
              forward scatter, and the monostatic limit [Bohren & Huffman 1983]
13. source    creeping waves for the field of a source: a far source and a far
              observer against the plane-wave result
14. dipole    total field of a radial dipole near a sphere mesh, in the lit
              region and in the shadow, against the exact series [Harrington
              1961 §6-9]
15. materials layer stacks and tensor impedances: reflection recursion against
              closed forms; plates against the analytic reflection matrix;
              per-cell assignment; time domain [Chew ch. 2; Senior & Volakis 1995]
16. impedance exact 2-D references for impedance bodies (sheet pair, boundary
              integral equation, cylinder series) checked against each other;
              impedance plates against them; the limits of the edge term for
              the hard polarisation and at coated edges [Senior & Volakis 1995]
"""
import functools
import os
import sys
import warnings

import numpy as np
from scipy.special import h2vp, hankel2, jv, jvp, spherical_jn, spherical_yn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import lyceanem as lem  # noqa: E402
from lyceanem.core import creeping as CR, edges as ED  # noqa: E402
from lyceanem.core.ops_numpy import NumpyOps, NumpyOps32  # noqa: E402

xp = NumpyOps()
ETA = 376.730313412
LAM = 0.03
F0 = lem.C0 / LAM
results = []


def report(name, ok, detail=""):
    results.append(bool(ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  {detail}")


def rel(a, b):
    return float(np.abs(np.asarray(a) - np.asarray(b)).max() / max(np.abs(np.asarray(b)).max(), 1e-300))


# ---------------------------------------------------------------- references
def mom_tm(xc, yc, dl, k, phis):
    """Backscatter echo width of a PEC contour, E along the axis (TM), by the 2-D EFIE.

    Pulse basis, point matching, self term from the small-argument Hankel
    function [Peterson et al. 1998 §2.1; AEE §12.2]. phis: directions towards
    the radar in the (x, y) plane.
    """
    d = np.hypot(xc[:, None] - xc[None, :], yc[:, None] - yc[None, :])
    np.fill_diagonal(d, 1.0)
    Z = (k * ETA / 4) * dl[None, :] * hankel2(0, k * d)
    Z[np.diag_indices(len(xc))] = (k * ETA / 4) * dl * (1 - 2j / np.pi * (np.log(1.781072418 * k * dl / 4) - 1))
    out = []
    for ph in phis:
        e = np.exp(1j * k * (xc * np.cos(ph) + yc * np.sin(ph)))
        out.append(k * ETA ** 2 / 4 * abs(np.sum(np.linalg.solve(Z, e) * dl * e)) ** 2)
    return np.array(out)


def _psi(k, dl, m):
    """int_{-dl/2}^{dl/2} H0^(2)(k |m dl - u|) du for integer offsets m; m = 0 from the small-argument form."""
    m = np.abs(np.asarray(m))
    x, w = np.polynomial.legendre.leggauss(24)
    val = (hankel2(0, k * np.abs(m[..., None] * dl - 0.5 * dl * x)) * (0.5 * dl * w)).sum(-1)
    return np.where(m == 0, dl * (1 - 2j / np.pi * (np.log(1.781072418 * k * dl / 4) - 1)), val)


def sheet_strip(W, k, Z, phi_in, phi_out=None, n=600):
    """Far-field amplitudes (electric part, magnetic part) of a flat strip with face impedance Z on both sides.

    E along the axis; the strip lies on y = 0, |x| < W/2; phi_in (one angle)
    and phi_out (array, default backscatter) are measured from the x axis.
    The two-sided impedance sheet is a resistive sheet R = Z/2 carrying J_z
    and a magnetically conductive sheet R* = 1/(2Z) carrying M_x, and on a
    plane the two do not couple [Senior & Volakis 1995 ch. 2-3]:

        (k eta/4) int J H0 dx' + (Z/2) J          = E_z^inc
        (k/(4 eta)) (int M H0 dx' + k^-2 d/dx int M' H0 dx') + M/(2Z) = H_x^inc

    Pulses and point matching; the charge term by differences on a grid
    shifted half a cell [Harrington 1968 ch. 4; Peterson et al. 1998 §2.1-2.4].
    Echo width = (k/4) |a_e + a_m|^2. Z -> 0 is the PEC strip with E along the
    axis; Z -> inf is, by duality, the PEC strip with H along the axis; in
    general H along the axis is this solution with Z -> eta^2 / Z.
    """
    dl = W / n
    xc, xn = (np.arange(n) + 0.5) * dl - W / 2, np.arange(1, n) * dl - W / 2
    A0, B0 = _sheet_operators(W, k, n)
    phi_in = np.atleast_1d(phi_in)[None, :]
    J = np.linalg.solve(A0 + np.eye(n) * Z / 2, np.exp(1j * k * xc[:, None] * np.cos(phi_in)))
    M = np.linalg.solve(B0 + np.eye(n - 1) / (2 * Z),
                        -np.sin(phi_in) * np.exp(1j * k * xn[:, None] * np.cos(phi_in)) / ETA)
    if phi_out is None:                                    # backscatter, one value per incidence
        return (ETA * (J * np.exp(1j * k * xc[:, None] * np.cos(phi_in))).sum(0) * dl,
                np.sin(phi_in[0]) * (M * np.exp(1j * k * xn[:, None] * np.cos(phi_in))).sum(0) * dl)
    po = np.atleast_1d(phi_out)[:, None]
    return (ETA * (J[:, 0] * np.exp(1j * k * xc * np.cos(po))).sum(-1) * dl,
            np.sin(po[:, 0]) * (M[:, 0] * np.exp(1j * k * xn * np.cos(po))).sum(-1) * dl)


@functools.lru_cache(maxsize=4)
def _sheet_operators(W, k, n):
    """The electric and magnetic sheet operators of ``sheet_strip`` without their impedance terms."""
    dl = W / n
    c = np.arange(n)
    Pc = _psi(k, dl, c)[np.abs(c[:, None] - c[None, :])]
    D = np.zeros((n, n - 1))                               # M'(cell c) = (M_{c+1} - M_c) / dl, M = 0 at the ends
    D[c[1:], c[:-1]] -= 1.0 / dl
    D[c[:-1], c[:-1]] += 1.0 / dl
    Phi = Pc @ D
    return (k * ETA / 4) * Pc, (k / (4 * ETA)) * (Pc[1:, 1:] + (Phi[1:] - Phi[:-1]) / (dl * k * k))


def strip_echo(W, k, Z, th, n=600):
    """Backscatter echo width of the two-sided impedance strip at angles th (rad) from its normal."""
    return k / 4 * np.abs(sum(sheet_strip(W, k, Z, np.pi / 2 - np.asarray(th), n=n))) ** 2


def ibc_tm(xc, yc, nx, ny, dl, k, Z, phi):
    """Backscatter echo width of a closed contour with E_tan = Z n x H, E along the axis.

    Unknown J_z with M = Z J_z (z x n); the field of M is a double-layer
    potential with jump M/2 [Peterson et al. 1998 §2.5; Senior & Volakis 1995 ch. 2]:

        E^inc = (k eta/4) int J H0 dl' + (Z/2) J - Z PV int (k/4j) H1(kR) (R.n') J dl'

    and the echo width is (k/4) |int J (eta - Z s.n') exp(jk s.r') dl'|^2.
    """
    dx, dy = xc[:, None] - xc[None, :], yc[:, None] - yc[None, :]
    d = np.hypot(dx, dy)
    np.fill_diagonal(d, 1.0)
    A = (k * ETA / 4) * dl[None, :] * hankel2(0, k * d)
    A[np.diag_indices(len(xc))] = (k * ETA / 4) * dl * (1 - 2j / np.pi * (np.log(1.781072418 * k * dl / 4) - 1))
    Kd = (k / 4j) * hankel2(1, k * d) * (dx * nx[None, :] + dy * ny[None, :]) / d * dl[None, :]
    np.fill_diagonal(Kd, 0.0)
    e = np.exp(1j * k * (xc * np.cos(phi) + yc * np.sin(phi)))
    J = np.linalg.solve(A + np.eye(len(xc)) * Z / 2 - Z * Kd, e)
    return k / 4 * abs(np.sum(J * (ETA - Z * (np.cos(phi) * nx + np.sin(phi) * ny)) * e * dl)) ** 2


def ibc_cylinder(a, k, Z):
    """Backscatter echo width of a circular cylinder with E_tan = Z n x H, E along the axis.

    E_z = sum j^-n [J_n + c_n H_n^(2)] exp(jn phi) with E_z = (Z / (j eta)) dE_z/d(k rho) on the surface
    [Harrington 1961 §5-9; Senior & Volakis 1995 ch. 2]; sigma = (4/k) |sum (-1)^n c_n|^2.
    """
    n = np.arange(-int(k * a + 12 * (k * a) ** (1 / 3) + 12), int(k * a + 12 * (k * a) ** (1 / 3) + 12) + 1)
    q = Z / (1j * ETA)
    c = -(jv(n, k * a) - q * jvp(n, k * a)) / (hankel2(n, k * a) - q * h2vp(n, k * a))
    return 4 / k * abs(np.sum((-1.0) ** n * c)) ** 2


def mie_backscatter(x):
    """sigma / (pi a^2) of a PEC sphere, x = ka [Bohren & Huffman 1983 §4.4 with m -> inf; AEE §11.8]."""
    n = np.arange(1, int(x + 4 * x ** (1 / 3) + 10) + 1)
    jn, djn = spherical_jn(n, x), spherical_jn(n, x, derivative=True)
    yn, dyn = spherical_yn(n, x), spherical_yn(n, x, derivative=True)
    hn, dhn = jn + 1j * yn, djn + 1j * dyn
    an = (jn + x * djn) / (hn + x * dhn)
    bn = jn / hn
    return abs(np.sum((-1.0) ** n * (2 * n + 1) * (an - bn))) ** 2 / x ** 2


def mie_bistatic(x, theta):
    """(sigma_perp, sigma_par) / (pi a^2) of a PEC sphere at scattering angle theta from forward.

    S1, S2 of [Bohren & Huffman 1983 §4.4] with a_n = psi'/xi', b_n = psi/xi (m -> inf);
    perp / par: E perpendicular / parallel to the scattering plane.
    """
    n = np.arange(1, int(x + 4 * x ** (1 / 3) + 10) + 1)
    jn, djn = spherical_jn(n, x), spherical_jn(n, x, derivative=True)
    yn, dyn = spherical_yn(n, x), spherical_yn(n, x, derivative=True)
    hn, dhn = jn + 1j * yn, djn + 1j * dyn
    an, bn = (jn + x * djn) / (hn + x * dhn), jn / hn
    mu = np.cos(np.atleast_1d(theta))
    pi_ = np.zeros((len(n) + 1, len(mu)))
    tau = np.zeros_like(pi_)
    pi_[1] = 1.0
    for m in range(2, len(n) + 1):
        pi_[m] = ((2 * m - 1) / (m - 1)) * mu * pi_[m - 1] - (m / (m - 1)) * pi_[m - 2]
    for m in range(1, len(n) + 1):
        tau[m] = m * mu * pi_[m] - (m + 1) * pi_[m - 1]
    c = ((2 * n + 1) / (n * (n + 1)))[:, None]
    S1 = np.sum(c * (an[:, None] * pi_[1:] + bn[:, None] * tau[1:]), 0)
    S2 = np.sum(c * (an[:, None] * tau[1:] + bn[:, None] * pi_[1:]), 0)
    return 4 * np.abs(S1) ** 2 / x ** 2, 4 * np.abs(S2) ** 2 / x ** 2


def _legendre(N, x):
    """P_n(x) and P_n'(x) for n = 0..N by the three-term recurrence [DLMF §14.10]."""
    P = np.zeros(N + 1)
    P[0], P[1] = 1.0, x
    for n in range(1, N):
        P[n + 1] = ((2 * n + 1) * x * P[n] - n * P[n - 1]) / (n + 1)
    dP = np.zeros(N + 1)
    n = np.arange(1, N + 1)
    dP[1:] = n * (P[:-1] - x * P[1:]) / (1 - x * x)
    return P, dP


def radial_dipole_sphere(k, a, d, r, theta, Il=1.0, sphere=True):
    """E_r, E_theta of a radial electric dipole (moment Il at distance d on the z axis) outside a
    PEC sphere of radius a, at points (r, theta) with a <= r < d.

    TM_r potential with Schelkunoff functions J_n(x) = x j_n(x), H_n(x) = x h_n^(2)(x)
    [Harrington 1961 §6-9]:
      A_r = Il / (4 pi j k d^2) sum_n (2n+1) H_n(kd) [J_n(kr) + c_n H_n(kr)] P_n(cos theta),
      c_n = -J_n'(ka) / H_n'(ka),
      E_r = n(n+1) A_r,n / (j w eps r^2),   E_theta = (1 / (j w eps r)) d^2 A_r / dr dtheta.
    sphere=False drops c_n: the dipole in free space, which test_dipole compares with the
    package's own propagator to fix the normalisation.
    """
    N = int(k * d + 6 * (k * d) ** (1 / 3) + 12)
    n = np.arange(0, N + 1)

    def J(x):
        return x * spherical_jn(n, x), spherical_jn(n, x) + x * spherical_jn(n, x, derivative=True)

    def H(x):
        h = spherical_jn(n, x) - 1j * spherical_yn(n, x)
        dh = spherical_jn(n, x, derivative=True) - 1j * spherical_yn(n, x, derivative=True)
        return x * h, h + x * dh

    Hd = H(k * d)[0]
    c = -J(k * a)[1] / H(k * a)[1] if sphere else np.zeros(N + 1)
    C = Il / (4 * np.pi * 1j * k * d * d)
    jwe = 1j * k / ETA
    Er = np.zeros(len(r), complex)
    Et = np.zeros(len(r), complex)
    for i, (ri, ti) in enumerate(zip(r, theta)):
        Jr, dJr = J(k * ri)
        Hr, dHr = H(k * ri)
        P_, dP = _legendre(N, np.cos(ti))
        w = (2 * n + 1) * Hd
        Er[i] = C / jwe * np.sum(w * n * (n + 1) / ri ** 2 * (Jr + c * Hr) * P_)
        Et[i] = C / (jwe * ri) * np.sum(w * k * (dJr + c * dHr) * (-np.sin(ti) * dP))
    return Er, Et


def cylinder_series(x, phi):
    """sum_n j^-n e^{jn phi} / H_n(x) and the same with H_n' (x = k_t a) [AEE §11.5]."""
    n = np.arange(-int(x + 12 * x ** (1 / 3) + 10), int(x + 12 * x ** (1 / 3) + 10) + 1)[:, None]
    e = (-1j) ** n * np.exp(1j * n * phi)
    return np.sum(e / hankel2(n, x), 0), np.sum(e / h2vp(n, x), 0)


# ---------------------------------------------------------------- 1. per-cell impedance
def test_cells():
    m = lem.mesh.plate(4 * LAM, 3 * LAM, spacing=LAM / 6)
    kw = dict(az_deg=[0.0, 20.0, 40.0], el_deg=[90.0, 60.0, 35.0], frequency=F0, engine="numpy")
    zs = 140 - 35j
    a = lem.monostatic_rcs(lem.Surface(m, lem.Impedance(zs)), **kw).s
    b = lem.monostatic_rcs(lem.Surface(m, lem.CellImpedance.uniform(len(m), zs)), **kw).s
    # one cell differs in the 12th digit, so the values are gathered per sample
    z2 = np.full(len(m), zs)
    z2[0] = zs * (1 + 1e-12)
    assert z2[0] != z2[1]
    c = lem.monostatic_rcs(lem.Surface(m, lem.CellImpedance(z2)), **kw).s
    report("cells: uniform CellImpedance = Impedance (plane wave)", max(rel(b, a), rel(c, a)) < 1e-10,
           f"{max(rel(b, a), rel(c, a)):.1e}")

    left = m.centroids[:, 0] < 0
    tri = m.triangles
    two = lem.Environment(scatterers=[
        lem.Surface(lem.TriangleMesh(m.vertices, tri[left]), lem.PEC()),
        lem.Surface(lem.TriangleMesh(m.vertices, tri[~left]), lem.Impedance(zs))])
    one = lem.Surface(m, lem.CellImpedance(np.where(left, 0.0, zs)))
    # single-bounce PO is additive over the two halves, each run alone on its uniform path
    parts = sum(lem.monostatic_rcs(x, **kw).s for x in two.scatterers)
    e = rel(lem.monostatic_rcs(one, **kw).s, parts)
    report("cells: half PEC / half impedance plate = sum of the two halves run separately", e < 1e-10,
           f"{e:.1e}")
    e = rel(lem.monostatic_rcs(one, scattering=2, **kw).s, lem.monostatic_rcs(two, scattering=2, **kw).s)
    report("cells: per-cell values = the same materials given per surface, scattering=2", e < 1e-10,
           f"{e:.1e}")
    pec = lem.monostatic_rcs(m, **kw).s
    forced = lem.monostatic_rcs(one, physics=lem.Physics(materials="pec"), **kw).s
    report("cells: Physics(materials='pec') = PEC target", rel(forced, pec) == 0.0, f"{rel(forced, pec):.1e}")
    mixed = lem.monostatic_rcs(one, **kw).s
    report("cells: mixed plate differs from PEC and from uniform impedance",
           rel(mixed, pec) > 1e-2 and rel(mixed, a) > 1e-2)

    # near-field illumination: a PEC cell of a mixed surface carries the PO current exactly
    ap = lem.mesh.aperture_grid(2 * LAM, 2 * LAM, spacing=LAM / 2).transformed(
        lem.Pose().rotated(y_deg=160.0).translated([0.03, 0.0, 0.2]))      # 20 cm above, facing the plate
    snk = lem.PointSet([[0.05, 0.02, 0.3], [-0.2, 0.1, 0.25]], [[0, 0, 1.0]] * 2)
    kn = dict(excitation=lem.Uniform((0, 1, 0)), frequency=F0, scattering=1, line_of_sight=False,
              engine="numpy")
    def near(surfaces):
        return lem.scattering(ap, snk, environment=lem.Environment(scatterers=surfaces), **kn).e

    e_pec = near([m])
    e_mixed = near([one])
    e_parts = near([two.scatterers[0]]) + near([two.scatterers[1]])
    report("cells: mixed plate under near-field illumination = PEC half + impedance half run separately "
           "(PEC cells carry J = 2 n x H exactly)", rel(e_mixed, e_parts) < 1e-12 and np.abs(e_pec).max() > 0,
           f"{rel(e_mixed, e_parts):.1e}")
    e_u = near([lem.Surface(m, lem.CellImpedance(z2))])
    e_i = near([lem.Surface(m, lem.Impedance(zs))])
    report("cells: uniform CellImpedance = Impedance (near field, E and M currents)",
           rel(e_u, e_i) < 1e-10 and rel(e_i, e_pec) > 1e-2, f"{rel(e_u, e_i):.1e}")


# ---------------------------------------------------------------- 2. wedge extraction
def test_wedges():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pl = ED.edges_from_mesh(*_vf(lem.mesh.plate(0.09, 0.3, spacing=LAM / 8)), LAM / 10)
        bx = ED.edges_from_mesh(*_vf(lem.mesh.box(0.2, 0.3, 0.1, spacing=LAM / 4)), LAM / 10)
        cy = ED.edges_from_mesh(*_vf(lem.mesh.cylinder(0.05, 0.2, spacing=LAM / 8)), LAM / 10)
        sp = ED.edges_from_mesh(*_vf(lem.mesh.sphere(0.05, spacing=LAM / 8)), LAM / 10)
        op = ED.edges_from_mesh(*_vf(lem.mesh.cylinder(0.05, 0.2, spacing=LAM / 8, caps=False)), LAM / 10)
    report("wedges: plate rim is a half-plane of the right length",
           np.all(pl["N"] == 2.0) and abs(pl["length"].sum() - 0.78) < 1e-9 and pl["length"].max() <= LAM / 10 + 1e-12,
           f"{len(pl['N'])} samples, {pl['length'].sum():.3f} m")
    report("wedges: box has twelve 90-degree edges", np.allclose(bx["N"], 1.5) and abs(bx["length"].sum() - 2.4) < 1e-9,
           f"N = {np.unique(np.round(bx['N'], 6))}, {bx['length'].sum():.3f} m")
    rim = 2 * 2 * np.pi * 0.05
    report("wedges: capped cylinder has two rims and no edges on its side",
           np.allclose(cy["N"], 1.5, atol=0.02) and abs(cy["length"].sum() / rim - 1) < 0.01,
           f"{cy['length'].sum():.4f} m of {rim:.4f}")
    report("wedges: open cylinder rims are half-planes",
           np.all(op["N"] == 2.0) and abs(op["length"].sum() / rim - 1) < 0.01)
    report("wedges: a smooth sphere has none", len(sp["N"]) == 0, str(sp["stats"]))
    t, xa, na = pl["t"], pl["xa"], pl["na"]
    ok = np.allclose(np.cross(xa, na), t) and np.allclose(np.sum(pl["bisector"] * pl["xa"], 1), -1.0)
    report("wedges: frames are right-handed and the half-plane bisector points off the rim", ok)
    half = ED.edges_from_mesh(*_vf(lem.mesh.box(0.2, 0.3, 0.1, spacing=LAM / 4)), LAM / 10,
                              face_ok=lem.mesh.box(0.2, 0.3, 0.1, spacing=LAM / 4).centroids[:, 2] < 0.049)
    report("wedges: edges touching a non-PEC face are dropped", abs(half["length"].sum() - 1.4) < 1e-9,
           f"{half['length'].sum():.3f} m kept of 2.4")


def _vf(mesh):
    return mesh.vertices, mesh.triangles


# ---------------------------------------------------------------- 3. fringe functions
def _fringe_direct(N, phip, lit, mu):
    """P_s, P_h from the defining formula in complex128 (no special cases)."""
    x = np.arccos(-mu + 0j)

    def G(y):
        return 1 / (2 * N * np.tan(y / (2 * N))) - lit / (2 * np.tan(y / 2))

    ps = 2 * (G(x - phip) - G(x + phip))
    ph = 2 * (G(x - phip) + G(x + phip)) / np.sin(x)
    return ps, ph


def test_fringe():
    rng = np.random.default_rng(3)
    n = 20000
    N = rng.uniform(1.05, 2.0, n)
    phip = rng.uniform(0.02, 1.0, n) * N * np.pi
    lit = phip < np.pi
    mu = rng.uniform(-3.0, 0.999, n)
    ps, ph = ED.fringe_coefficients(xp, N, phip, lit, mu)
    rs, rh = _fringe_direct(N, phip, lit.astype(float), mu)
    x = np.arccos(-mu + 0j)
    away = (np.abs(x - phip) > 0.05) & (np.abs(x) > 0.05)          # where the direct form is trustworthy
    e = max(np.abs(ps - rs)[away].max() / np.abs(rs[away]).max(), np.abs(ph - rh)[away].max() / np.abs(rh[away]).max())
    report("fringe: stable forms = defining cotangent formula (20,000 random wedges, mu from -3 to 1)",
           e < 1e-9 and np.abs(rs.imag[away]).max() < 1e-9,
           f"{e:.1e}; imaginary part {np.abs(rs.imag[away]).max():.1e}")
    # removable singularities: x -> phi' on a lit face and mu -> -1
    phs = rng.uniform(0.2, 3.0, 4000)
    mus = -np.cos(phs + rng.uniform(-1e-4, 1e-4, 4000))
    mus[::2] = -1.0 + rng.uniform(-1e-5, 1e-5, 2000)
    Ns = rng.uniform(1.2, 2.0, 4000)
    p64 = ED.fringe_coefficients(xp, Ns, phs, phs < np.pi, mus)
    x32 = NumpyOps32()
    p32 = ED.fringe_coefficients(x32, x32.f(Ns), x32.f(phs), phs < np.pi, x32.f(mus))
    fin = all(np.all(np.isfinite(a)) for a in p64 + p32)
    # compare at the float32-rounded inputs so only the evaluation is tested
    p64r = ED.fringe_coefficients(xp, np.float64(x32.f(Ns)), np.float64(x32.f(phs)), phs < np.pi,
                                  np.float64(x32.f(mus)))
    e32 = max(np.abs(a - b).max() / np.abs(b).max() for a, b in zip(p32, p64r))
    report("fringe: finite at the removable singularities; float32 = float64", fin and e32 < 1e-4,
           f"{e32:.1e}")


# ---------------------------------------------------------------- 4, 5. moment-method references
def test_strip():
    W, L = 3 * LAM, 10 * LAM
    k = 2 * np.pi / LAM
    th = np.radians(np.arange(0.0, 87.0, 2.0))
    n = 600
    xc = (np.arange(n) + 0.5) / n * W - W / 2
    ref = 10 * np.log10(mom_tm(xc, np.zeros(n), np.full(n, W / n), k, np.pi / 2 - th) * 2 * L ** 2 / LAM)
    m = lem.mesh.plate(W, L, spacing=LAM / 10)
    kw = dict(az_deg=0.0, el_deg=90 - np.degrees(th), frequency=F0, engine="numpy")
    po = lem.monostatic_rcs(m, **kw)
    pe = lem.monostatic_rcs(m, physics=lem.Physics(edges=True), **kw)
    e_po = np.abs(po.rcs("HH") - ref).max()
    e_hh, e_vv = np.abs(pe.rcs("HH") - ref).max(), np.abs(pe.rcs("VV") - ref).max()
    report("strip: 3 x 10 wavelength plate, PO + edge currents against 2-D MoM x 2L^2/lambda (E along the edges)",
           e_hh < 0.3 and e_po > 5.0, f"{e_hh:.2f} dB max over 0-86 deg (PO alone {min(e_po, 99):.1f} dB)")
    # H along the edges: the exact reference is the dual (magnetic) sheet problem. First-order
    # edge currents leave out the wave that crosses the plate from edge to edge, which this
    # polarisation supports [Ufimtsev 2014 ch. 5-6; Michaeli 1987]
    ref_v = 10 * np.log10(strip_echo(W, k, 1e12, th) * 2 * L ** 2 / LAM)
    d_pe, d_po = np.abs(pe.rcs("VV") - ref_v), np.abs(np.minimum(po.rcs("VV"), 99) - ref_v)
    near, mid = np.degrees(th) <= 30, np.degrees(th) <= 60
    report("strip: H along the edges against the exact dual reference: first-order limit "
           "(no edge-to-edge interaction)", d_pe[near].max() < 4.0 and d_pe[mid].mean() < d_po[mid].mean(),
           f"{d_pe[near].max():.1f} dB max to 30 deg, {d_pe[mid].max():.1f} dB to 60 deg, "
           f"{d_pe.max():.0f} dB towards grazing (mean to 60 deg {d_pe[mid].mean():.1f} dB, PO alone "
           f"{d_po[mid].mean():.1f} dB)")
    return pe


def test_square():
    W, L = 3 * LAM, 12 * LAM
    k = 2 * np.pi / LAM
    n = 240
    s = (np.arange(n) + 0.5) / n * W - W / 2
    o = np.full(n, W / 2)
    ang = np.radians(np.arange(0.0, 46.0, 3.0))
    ref = 10 * np.log10(mom_tm(np.r_[s, o, -s, -o], np.r_[-o, s, o, -s], np.full(4 * n, W / n), k, ang)
                        * 2 * L ** 2 / LAM)
    box = lem.mesh.box(W, W, L, spacing=LAM / 8)
    kw = dict(az_deg=np.degrees(ang), el_deg=0.0, frequency=F0, engine="numpy")
    e_po = np.abs(lem.monostatic_rcs(box, **kw).rcs("VV") - ref).max()
    e_pe = np.abs(lem.monostatic_rcs(box, physics=lem.Physics(edges=True), **kw).rcs("VV") - ref).max()
    report("square: 3 x 3 x 12 wavelength square cylinder (N = 1.5 wedges), PO + edge currents against 2-D MoM",
           e_pe < 0.45 and e_po > 5.0, f"{e_pe:.2f} dB max over 0-45 deg (PO alone {e_po:.1f} dB)")


# ---------------------------------------------------------------- 6. kernel chains
def test_chains():
    W, L = 3 * LAM, 10 * LAM
    m = lem.mesh.plate(W, L, spacing=LAM / 10)
    E = lem.Physics(edges=True)
    worst = 0.0
    for thd in (24.0, 40.0):
        th = np.radians(thd)
        r = np.array([np.sin(th), 0, np.cos(th)])
        R = 400.0
        kw = dict(az_deg=0.0, el_deg=90 - thd, frequency=F0, engine="numpy")
        s0 = lem.monostatic_rcs(m, **kw).s[0]
        s1 = lem.monostatic_rcs(m, physics=E, **kw).s[0]
        src = lem.PointSet([R * r], [-r], areas=[1e-4])
        snk = lem.PointSet([R * r], [-r])
        env = lem.Environment(scatterers=[m])
        grid = lem.SphericalGrid(az_deg=[0.0, 5.0], el_deg=[80 - thd, 90 - thd])
        for pol, idx in (((0, 1, 0), (0, 0)), ((np.cos(th), 0, -np.sin(th)), (1, 1))):
            kn = dict(excitation=lem.Uniform(pol), frequency=F0, environment=env, scattering=1,
                      line_of_sight=False, engine="numpy")
            pv = np.array(pol, float)
            rp = (lem.scattering(src, snk, physics=E, **kn).e[0] @ pv) / (lem.scattering(src, snk, **kn).e[0] @ pv)
            fa, fb = lem.farfield(lem.Antenna(aperture=src), grid=grid, **kn), lem.farfield(
                lem.Antenna(aperture=src), grid=grid, physics=E, **kn)
            rf = (fb.e_phi[1, 0] / fa.e_phi[1, 0]) if idx == (0, 0) else (fb.e_theta[1, 0] / fa.e_theta[1, 0])
            rs = s1[idx] / s0[idx]
            worst = max(worst, abs(rp - rs) / abs(rs), abs(rf - rs) / abs(rs))
    report("chains: (PO + edges) / PO from a source 400 m away, at points and in the far field, "
           "= the plane-wave kernel", worst < 5e-3, f"{worst:.1e}")

    blk = lem.mesh.plate(1.0, 1.0, spacing=0.25).transformed(lem.Pose().translated([0.0, 0.0, 0.5]))
    env = lem.Environment(scatterers=[m], blockers=[blk])
    s = lem.monostatic_rcs(env, az_deg=[0.0, 30.0], el_deg=[90.0, 60.0], frequency=F0, engine="numpy",
                           physics=E).s
    report("chains: a blocker between radar and plate removes the edge returns", np.abs(s).max() == 0.0)
    imp = lem.Surface(m, lem.Impedance(200.0))
    kw = dict(az_deg=[10.0], el_deg=[50.0], frequency=F0, engine="numpy")
    d = rel(lem.monostatic_rcs(imp, physics=E, **kw).s, lem.monostatic_rcs(imp, **kw).s)
    report("chains: impedance surfaces carry no edge currents", d == 0.0)


# ---------------------------------------------------------------- 7. Fock functions
def test_fock():
    xi = np.linspace(1.0, 5.0, 41)
    gi, fi = CR.fock_integral(xi)
    gr, fr = CR.fock_residues(xi)
    e = max(np.abs(gi - gr).max(), np.abs(fi - fr).max())
    report("fock: contour integral = 60-term residue series, xi = 1-5", e < 1e-10, f"{e:.1e}")
    g0, f0 = CR.fock_integral(0.0)
    ok = abs(g0[0] - 1.39938) < 2e-5 and abs(f0[0] - 0.77582 * np.exp(1j * np.pi / 3)) < 2e-5
    report("fock: g(0) = 1.39938, f(0) = 0.77582 exp(j pi/3) [Logan & Yee 1962]", ok,
           f"{g0[0].real:.5f}{g0[0].imag:+.1e}j, |f(0)| = {abs(f0[0]):.5f}")
    x = np.array([-4.0, -5.0, -6.0])
    g, f = CR.fock_integral(x)
    lim_g = g * np.exp(-1j * x ** 3 / 3) / (2 * (1 - 1j / (4 * x ** 3)))
    lim_f = 1j * f * np.exp(-1j * x ** 3 / 3) / x / (2 * (1 + 1j / (4 * x ** 3)))
    e = max(np.abs(lim_g - 1).max(), np.abs(lim_f - 1).max())
    report("fock: deep-lit limits g^ -> 2 (1 - j/4xi^3), j f^/xi -> 2 (1 + j/4xi^3)", e < 2e-3, f"{e:.1e}")
    rng = np.random.default_rng(5)
    x = np.concatenate([rng.uniform(-8, 14, 3000), [CR.XI_MIN, CR.XI_MAX, 0.0]])
    G, Fk = CR.fock_GF(x)
    Ge, Fe = CR.fock_GF_exact(x)
    e = max(np.abs(G - Ge).max() / 2, (np.abs(Fk - Fe) / np.maximum(np.abs(Fe), 1e-3)).max())
    report("fock: table, PO limit and first residue = exact evaluation, xi = -8 to 14", e < 2e-5, f"{e:.1e}")


# ---------------------------------------------------------------- 8. mesh geometry and rays
def test_geometry():
    a = 0.1
    sp = lem.mesh.sphere(a, spacing=a / 12)
    b = CR.MeshBody(*_vf(sp))
    e = max(np.abs(b.kmin * a - 1).max(), np.abs(b.kmax * a - 1).max(), np.abs(b.K * a * a - 1).max())
    report("geometry: sphere mesh curvatures 1/a, K = 1/a^2", e < 0.03 and b.ok.all(), f"within {100 * e:.1f}%")
    cy = lem.mesh.cylinder(a, 0.6, spacing=a / 12)
    b = CR.MeshBody(*_vf(cy))
    side = np.abs(b.nf[:, 2]) < 0.5
    e = max(np.abs(b.kmax[side] * a - 1).max(), np.abs(b.kmin[side] * a).max(), np.abs(b.K[side] * a * a).max())
    report("geometry: cylinder side curvatures (1/a, 0), caps flat and excluded",
           e < 0.03 and b.ok[side].all() and not b.ok[~side].any(), f"within {100 * e:.1f}%")
    bx = CR.MeshBody(*_vf(lem.mesh.box(0.1, 0.1, 0.1, spacing=0.02)))
    report("geometry: a box has no convex curved faces", not bx.ok.any())

    # helical rays at 60 degrees to the axis: pitch, Fock parameter, torsion direction
    beta = np.radians(60.0)
    k = 10.0 / (a * np.sin(beta))
    k_hat = np.array([np.sin(beta), 0.0, np.cos(beta)])
    la = b.launch(k_hat, b.h / 4)
    seg, kn1 = b.trace(k, la, CR.xi_stop(60.0), k_hat)
    q, pm = la["q"][seg["ray"]], seg["pm"]
    dphi = np.abs(np.angle(np.exp(1j * (np.arctan2(pm[:, 1], pm[:, 0]) - np.arctan2(q[:, 1], q[:, 0])))))
    sel = (seg["s"] < 0.8 * np.pi * a / np.sin(beta)) & (dphi > 0.3)
    e_s = np.abs(seg["s"][sel] * np.sin(beta) / (a * dphi[sel]) - 1).max()
    e_z = np.abs((pm[sel, 2] - q[sel, 2]) / (seg["s"][sel] * np.cos(beta)) - 1).max()
    e_x = np.abs(seg["xi"][sel] / ((0.5 * k * np.sin(beta) * a) ** (1 / 3) * dphi[sel]) - 1).max()
    t = seg["t"][sel]
    bb = np.cross(t, b.nf[seg["face"][sel]])
    vs = bb + (-np.sum(seg["St"][sel] * bb, 1) / seg["kn"][sel])[:, None] * t
    e_t = np.abs(np.abs(vs[:, 2]) * np.sin(beta) - 1).max() + np.abs(vs[:, :2]).max() * np.sin(beta)
    report("geometry: helical rays on a cylinder mesh: arc length, axial advance, Fock parameter, "
           "soft current along the axis", max(e_s, e_z, e_x) < 0.02 and e_t < 0.06,
           f"{100 * e_s:.2f}%, {100 * e_z:.2f}%, {100 * e_x:.2f}%, {100 * e_t:.1f}%")
    report("geometry: ray-tube width stays 1 on a developable surface", np.abs(seg["W"] - 1).max() < 0.02,
           f"{np.abs(seg['W'] - 1).max():.1e}")


# ---------------------------------------------------------------- 9. cylinder currents
def total_current(body, k, k_hat, e):
    """PO current as the kernels use it plus the creeping correction, per face (F, n_pol, 3)."""
    idx, dJ = CR.creeping_look(xp, None, body, -k_hat, e, k, ETA)
    J = np.zeros((body.n_faces, len(e), 3), complex)
    J[idx] = dJ
    on = (body.nf @ (-k_hat)) > 0
    ph = np.exp(-1j * k * (body.pos @ k_hat))
    J[on] += 2 * ph[on, None, None] * np.cross(body.nf[on][:, None, :], np.cross(k_hat, e)[None] / ETA)
    return J


def test_cylinder():
    a, kta = 0.1, 10.0
    for bdeg in (90.0, 60.0):
        beta = np.radians(bdeg)
        k = kta / (a * np.sin(beta))
        lam = 2 * np.pi / k
        L = 2 * a * np.pi / np.tan(beta) + 8 * lam if bdeg < 89 else 8 * lam
        body = CR.MeshBody(*_vf(lem.mesh.cylinder(a, L, spacing=lam / 10, caps=False)))
        k_hat = np.array([np.sin(beta), 0.0, np.cos(beta)])
        e = np.array([[-np.cos(beta), 0.0, np.sin(beta)], [0.0, 1.0, 0.0]])      # TM_z, TE_z
        J = total_current(body, k, k_hat, e)
        mid = np.abs(body.pos[:, 2]) < lam / 2
        c = body.pos[mid]
        phi = np.arctan2(c[:, 1], c[:, 0])
        zph = np.exp(-1j * k * np.cos(beta) * c[:, 2])
        s_tm, s_te = cylinder_series(kta, phi)
        jz = (2 / (np.pi * a * k * ETA * np.sin(beta))) * s_tm * zph             # TM_z: axial current
        hz = -(2j / (np.pi * kta)) * (np.sin(beta) / ETA) * s_te * zph           # TE_z: J_phi = -H_z
        phih = np.stack([-np.sin(phi), np.cos(phi), 0 * phi], 1)
        for nm, mod, ex, tol in (("soft (TM_z)", J[mid, 0, 2], jz, 0.7),
                                 ("hard (TE_z)", -(J[mid, 1] * phih).sum(1), hz, 1.2)):
            sel = 20 * np.log10(np.abs(ex) / np.abs(ex).max()) > -40
            err = np.abs(20 * np.log10(np.abs(mod[sel]) / np.abs(ex[sel]))).max()
            dph = np.abs(np.degrees(np.angle(mod[sel] / ex[sel]))).max()
            report(f"cylinder: k_t a = 10, incidence {bdeg:.0f} deg, {nm} current against the exact series to -40 dB",
                   err < tol and dph < 7.0, f"{err:.2f} dB, {dph:.1f} deg over {sel.sum()} faces")
        xpol = (np.abs((J[mid, 0] * phih).sum(1)) / np.abs(jz).max()).max()
        report(f"cylinder: incidence {bdeg:.0f} deg, TM_z current has no azimuthal part", xpol < 0.02, f"{xpol:.1e}")


# ---------------------------------------------------------------- 10. sphere RCS
def _uv_sphere(a, h):
    nt, npi = int(np.ceil(np.pi * a / h)), int(np.ceil(2 * np.pi * a / h))
    th = np.linspace(0, np.pi, nt + 1)[1:-1]
    ph = np.arange(npi) * 2 * np.pi / npi
    v = [[0, 0, a]] + [[a * np.sin(t) * np.cos(p), a * np.sin(t) * np.sin(p), a * np.cos(t)]
                       for t in th for p in ph] + [[0, 0, -a]]
    tri = [[0, 1 + j, 1 + (j + 1) % npi] for j in range(npi)]
    for i in range(nt - 2):
        for j in range(npi):
            a0, a1 = 1 + i * npi + j, 1 + i * npi + (j + 1) % npi
            tri += [[a0, a0 + npi, a1 + npi], [a0, a1 + npi, a1]]
    last, base = len(v) - 1, 1 + (nt - 2) * npi
    tri += [[last, base + (j + 1) % npi, base + j] for j in range(npi)]
    return lem.TriangleMesh(np.array(v, float), np.array(tri))


def test_sphere(kas=np.arange(8.0, 20.01, 0.5)):
    a = 0.1
    C = lem.Physics(creeping=True)
    e_po, e_cr, xpol = [], [], []
    for ka in kas:
        lam = 2 * np.pi * a / ka
        m = lem.mesh.sphere(a, spacing=lam / 10)
        kw = dict(az_deg=[11.0], el_deg=[7.0], frequency=lem.C0 / lam, engine="numpy")
        ref = 10 * np.log10(mie_backscatter(ka) * np.pi * a * a)
        po, cr = lem.monostatic_rcs(m, **kw), lem.monostatic_rcs(m, physics=C, **kw)
        e_po.append(po.rcs("VV")[0] - ref)
        e_cr.append([cr.rcs("VV")[0] - ref, cr.rcs("HH")[0] - ref])
        xpol.append(cr.rcs("HV")[0] - cr.rcs("VV")[0])
    e_po, e_cr = np.abs(e_po).max(), np.abs(e_cr).max()
    report(f"sphere: geodesic mesh, {len(kas)} sizes ka = {kas[0]:g}-{kas[-1]:g}, RCS against Mie",
           e_cr < 0.35 and e_po > 0.9,
           f"PO + creeping {e_cr:.2f} dB max (PO alone {e_po:.2f} dB); cross-pol {max(xpol):.0f} dB")

    ka = 14.0
    lam = 2 * np.pi * a / ka
    ref = 10 * np.log10(mie_backscatter(ka) * np.pi * a * a)
    m = lem.mesh.sphere(a, spacing=lam / 10)
    rng = np.random.default_rng(1)
    vj = m.vertices + rng.normal(size=m.vertices.shape) * 0.12 * lam / 10
    mj = lem.TriangleMesh(vj / np.linalg.norm(vj, axis=1, keepdims=True) * a, m.triangles)
    kw = dict(frequency=lem.C0 / lam, engine="numpy", physics=C)
    ej = np.abs(lem.monostatic_rcs(mj, az_deg=[0.0, 40.0], el_deg=[0.0, 25.0], **kw).rcs("VV") - ref).max()
    eu = np.abs(lem.monostatic_rcs(_uv_sphere(a, lam / 10), az_deg=[0.0, 0.0, 30.0], el_deg=[0.0, 90.0, 45.0],
                                   **kw).rcs("HH") - ref).max()
    po = abs(lem.monostatic_rcs(m, az_deg=[0.0], el_deg=[0.0], frequency=lem.C0 / lam,
                                engine="numpy").rcs("VV")[0] - ref)
    report("sphere: jittered and lat-long meshes (also lit along the pole), ka = 14", max(ej, eu) < 0.1,
           f"{ej:.2f}, {eu:.2f} dB (PO alone {po:.2f} dB)")


# ---------------------------------------------------------------- 11. guards
def test_guards():
    C = lem.Physics(creeping=True)
    kw = dict(az_deg=[0.0, 30.0, 80.0], el_deg=[0.0, 20.0, 5.0], frequency=F0, engine="numpy")
    box = lem.mesh.box(0.1, 0.12, 0.08, spacing=LAM / 6)
    d = rel(lem.monostatic_rcs(box, physics=C, **kw).s, lem.monostatic_rcs(box, **kw).s)
    report("guards: creeping waves change nothing on a box", d == 0.0)
    sph = lem.mesh.sphere(0.05, spacing=LAM / 8)
    blk = lem.mesh.plate(0.3, 0.3, spacing=0.1).transformed(lem.Pose().rotated(y_deg=90).translated([0.5, 0, 0]))
    env = lem.Environment(scatterers=[sph], blockers=[blk])
    kw = dict(az_deg=[0.0, 180.0], el_deg=[0.0, 0.0], frequency=F0, engine="numpy")
    a, b = lem.monostatic_rcs(env, **kw).s, lem.monostatic_rcs(env, physics=C, **kw).s
    report("guards: a blocker between radar and sphere removes the whole return; the open look changes",
           np.abs(b[0]).max() == 0.0 and np.abs(a[1] - b[1]).max() > 1e-4)
    z = np.where(sph.centroids[:, 2] > 0, 200.0, 0.0)
    mixed = lem.Surface(sph, lem.CellImpedance(z))
    forced = lem.monostatic_rcs(mixed, physics=lem.Physics(creeping=True, materials="pec"), **kw).s
    report("guards: creeping + forced PEC on a mixed sphere = PEC sphere with creeping",
           rel(forced, lem.monostatic_rcs(sph, physics=C, **kw).s) == 0.0)


# ---------------------------------------------------------------- 12. multistatic RCS
def test_bistatic():
    a = 0.1
    C = lem.Physics(creeping=True)
    beta = np.arange(0.0, 181.0, 4.0)
    for ka in (10.0, 16.0):
        lam = 2 * np.pi * a / ka
        m = lem.mesh.sphere(a, spacing=lam / 10)
        kw = dict(incident_az_deg=[0.0], incident_el_deg=[0.0], az_deg=beta, el_deg=0.0, wavelength=lam,
                  engine="numpy")
        s1, s2 = mie_bistatic(ka, np.radians(180 - beta))
        ref = 10 * np.log10(np.stack([s1, s2]) * np.pi * a * a)            # VV (perp), HH (par)

        def err(res):
            return np.abs(np.stack([res.rcs("VV")[0], res.rcs("HH")[0]]) - ref)

        e_po, e_cr = err(lem.multistatic_rcs(m, **kw)), err(lem.multistatic_rcs(m, physics=C, **kw))
        e_fr = err(lem.multistatic_rcs(m, receive_shadowing=False, **kw))
        w = beta <= 120
        report(f"bistatic: sphere ka = {ka:g} against Mie, bistatic angles 0-120 deg, both polarisations",
               e_cr[:, w].max() < 0.7 and e_po[:, w].max() > 2.0,
               f"PO + creeping {e_cr[:, w].max():.2f} dB max (PO alone {e_po[:, w].max():.1f} dB); "
               f"all angles to forward scatter {e_cr.max():.2f} dB")
        report(f"bistatic: sphere ka = {ka:g}, forward-scatter lobe (180 deg)",
               e_cr[:, -1].max() < 0.3 and e_fr[:, -1].max() < 0.5 and e_po[:, -1].min() > 50,
               f"creeping {e_cr[:, -1].max():.2f} dB, PO radiating freely {e_fr[:, -1].max():.2f} dB, "
               "PO with receive shadowing has no lobe")
    cyl = lem.mesh.cylinder(1.5 * LAM, 5 * LAM, spacing=LAM / 6)
    worst = 0.0
    for ph in (lem.Physics(), lem.Physics(edges=True), lem.Physics(edges=True, creeping=True)):
        mono = lem.monostatic_rcs(cyl, az_deg=[0.0, 30.0], el_deg=[10.0, 40.0], frequency=F0,
                                  engine="numpy", physics=ph)
        mul = lem.multistatic_rcs(cyl, incident_az_deg=[0.0, 30.0], incident_el_deg=[10.0, 40.0],
                                  az_deg=[0.0, 30.0, 60.0], el_deg=[10.0, 40.0, 0.0], frequency=F0,
                                  engine="numpy", physics=ph)
        worst = max(worst, rel(mul.monostatic().s, mono.s))
    report("bistatic: equal transmit and receive directions = monostatic_rcs (PO, edges, edges + creeping)",
           worst < 1e-10, f"{worst:.1e}")


# ---------------------------------------------------------------- 13. creeping waves, source illumination
def test_source():
    a, ka, R = 0.1, 12.0, 600.0
    lam = 2 * np.pi * a / ka
    m = lem.mesh.sphere(a, spacing=lam / 10)
    env = lem.Environment(scatterers=[m])
    C = lem.Physics(creeping=True)
    ri = np.array([1.0, 0, 0])
    worst = 0.0
    for beta in (0.0, 50.0, 110.0, 160.0):
        b = np.radians(beta)
        ro = np.array([np.cos(b), np.sin(b), 0])
        src, snk = lem.PointSet([R * ri], [-ri], areas=[1e-4]), lem.PointSet([R * ro], [-ro])
        kwm = dict(incident_az_deg=[0.0], incident_el_deg=[0.0], az_deg=[beta], el_deg=[0.0],
                   wavelength=lam, engine="numpy")
        mu, mc = lem.multistatic_rcs(m, **kwm).s[0, 0], lem.multistatic_rcs(m, physics=C, **kwm).s[0, 0]
        for pol, idx, erx in (((0, 0, 1.0), (1, 1), np.array([0, 0, 1.0])),
                              ((0, 1.0, 0), (0, 0), np.array([-np.sin(b), np.cos(b), 0]))):
            kn = dict(excitation=lem.Uniform(pol), wavelength=lam, environment=env, scattering=1,
                      line_of_sight=False, engine="numpy")
            rp = ((lem.scattering(src, snk, physics=C, **kn).e[0] @ erx)
                  / (lem.scattering(src, snk, **kn).e[0] @ erx))
            worst = max(worst, abs(rp - mc[idx] / mu[idx]) / abs(mc[idx] / mu[idx]))
    report("source: (Fock current) / (PO) scattered field for a source and observer 600 m away, "
           "bistatic angles 0-160 deg = the plane-wave result", worst < 0.02, f"{worst:.1e}")


# ---------------------------------------------------------------- 14. dipole near a sphere
def test_dipole():
    a, ka = 0.1, 12.0
    lam = 2 * np.pi * a / ka
    k, d, ro, A = 2 * np.pi / lam, 3 * a, 2 * a, 1e-4
    th = np.radians(np.arange(20.0, 171.0, 5.0))
    r = np.full(len(th), ro)
    rh = np.stack([np.sin(th), 0 * th, np.cos(th)], 1)
    thh = np.stack([np.cos(th), 0 * th, -np.sin(th)], 1)
    src = lem.Antenna(aperture=lem.PointSet([[0, 0, d]], [[0, 0, -1.0]], areas=[A]), radiator="electric")
    snk = lem.PointSet(ro * rh, rh)
    ex = lem.PerPoint(np.array([[0, 0, 1.0]]))
    Il = -2 * A / ETA                                   # the electric radiator: J = -2 E / eta
    e0 = lem.scattering(src, snk, excitation=ex, wavelength=lam, engine="numpy").e
    Er, Et = radial_dipole_sphere(k, a, d, r, th, Il, sphere=False)
    e = np.abs(e0 - (Er[:, None] * rh + Et[:, None] * thh)).max() / np.abs(e0).max()
    report("dipole: the series for the dipole alone = the package's propagator (fixes the reference)",
           e < 1e-8, f"{e:.1e}")
    Er, Et = radial_dipole_sphere(k, a, d, r, th, Il)
    exact = Er[:, None] * rh + Et[:, None] * thh
    env = lem.Environment(scatterers=[lem.mesh.sphere(a, spacing=lam / 10)])
    kw = dict(excitation=ex, wavelength=lam, environment=env, scattering=1, engine="numpy")
    po = lem.scattering(src, snk, **kw).e
    cr = lem.scattering(src, snk, physics=lem.Physics(creeping=True), **kw).e
    mag = np.linalg.norm(exact, axis=1)
    e_po = 20 * np.log10(np.linalg.norm(po, axis=1) / mag + 1e-30)
    e_cr = 20 * np.log10(np.linalg.norm(cr, axis=1) / mag)
    v_cr = 20 * np.log10(np.linalg.norm(cr - exact, axis=1) / mag)
    v_po = 20 * np.log10(np.linalg.norm(po - exact, axis=1) / mag + 1e-30)
    edge = np.degrees(np.arccos(a / d) + np.arccos(a / ro))              # geometric shadow starts here
    lit, sh = np.degrees(th) < edge, (np.degrees(th) > edge) & (np.degrees(th) <= 160)
    report("dipole: total field of a radial dipole at 3a near a sphere (ka = 12), observers at 2a, lit side",
           np.abs(e_cr[lit]).max() < 0.3 and v_cr[lit].max() < -28 and v_po[lit].max() > -15,
           f"|E| within {np.abs(e_cr[lit]).max():.2f} dB, vector error {v_cr[lit].max():.0f} dB "
           f"(PO alone {np.abs(e_po[lit]).max():.2f} dB, {v_po[lit].max():.0f} dB)")
    report(f"dipole: the same in the geometric shadow, {edge:.0f}-160 deg (PO alone: no field)",
           np.abs(e_cr[sh]).max() < 0.6 and e_po[sh].max() < -100,
           f"|E| within {np.abs(e_cr[sh]).max():.2f} dB, down to "
           f"{20 * np.log10(mag[sh].min() / np.abs(e0).max()):.0f} dB relative to the direct field; "
           f"{abs(e_cr[-1]):.2f} dB at 170 deg, near the caustic on the axis")


# ---------------------------------------------------------------- 15. layer stacks and tensor impedances
def _specular(surface, th, az=0.0, **kw):
    """Bistatic scattering matrix of a target in the specular direction of a plate in the x-y plane."""
    return lem.multistatic_rcs(surface, incident_az_deg=[az], incident_el_deg=[90 - th], az_deg=[az + 180.0],
                               el_deg=[90 - th], frequency=F0, engine="numpy", **kw).s[0, 0]


def test_materials():
    stacks = {"Salisbury screen": lem.LayerStack([lem.Layer(LAM / 4, sheet_impedance=ETA)]),
              "magnetic RAM": lem.LayerStack([lem.Layer(2e-3, 7 - 0.6j, 1.6 - 1.4j)]),
              "lossy foam": lem.LayerStack([lem.Layer(9e-3, 1.6 - 0.6j)])}
    # the recursion against closed forms
    c = np.cos(np.radians([0.0, 40.0, 70.0]))
    half = lem.LayerStack([lem.Layer(0.0)], backing=lem.Medium(relative_permittivity=4.0))
    te, tm = half.reflection(F0, c)
    ct = np.sqrt(1 - (1 - c * c) / 4)
    e = max(np.abs(te - (c - 2 * ct) / (c + 2 * ct)).max(), np.abs(tm - (ct - 2 * c) / (ct + 2 * c)).max())
    report("materials: half-space reflection = Fresnel coefficients (tangential-E convention) [AEE §5.3]",
           e < 1e-12, f"{e:.1e}")
    te, tm = lem.LayerStack([lem.Layer(3e-3, 4.0)]).reflection(F0, c)
    sal = stacks["Salisbury screen"].reflection(F0, 1.0)
    slab = lem.LayerStack([lem.Layer(LAM / (4 * np.sqrt(2.0)), 2.0)], backing=lem.Medium(relative_permittivity=4.0))
    report("materials: lossless layer on PEC |Gamma| = 1; Salisbury screen and quarter-wave match reflect nothing "
           "at normal incidence [Orfanidis ch. 6]",
           max(np.abs(np.abs(te) - 1).max(), np.abs(np.abs(tm) - 1).max()) < 1e-12 and abs(sal[0][0]) < 1e-12
           and abs(slab.reflection(F0, 1.0)[0][0]) < 1e-12)
    ram_db = 20 * np.log10(np.abs(np.array(stacks["magnetic RAM"].reflection(F0, np.cos(np.radians([0, 30, 45, 60, 75]))))))
    ref = np.array([[-19.1, -17.5, -13.6, -8.9, -4.3], [-19.1, -18.6, -15.1, -10.0, -4.9]])
    report("materials: magnetic absorber (2 mm, eps 7-0.6j, mu 1.6-1.4j) = the earlier prototype's table, 0-75 deg",
           np.abs(ram_db - ref).max() < 0.06, f"{np.abs(ram_db - ref).max():.2f} dB")

    # plates in the specular direction against the reflection coefficients
    m = lem.mesh.plate(6 * LAM, 6 * LAM, spacing=LAM / 8)
    worst = 0.0
    for th in (30.0, 45.0, 60.0):
        sp = _specular(m, th)
        for st in stacks.values():
            s = _specular(lem.Surface(m, st), th)
            te, tm = st.reflection(F0, np.cos(np.radians(th)))
            worst = max(worst, abs(s[0, 0] / sp[0, 0] + te[0]), abs(s[1, 1] / sp[1, 1] + tm[0]))
    report("materials: plates with three layer stacks, specular return / PEC = -Gamma_TE, -Gamma_TM at 30-60 deg",
           worst < 2e-5, f"{worst:.1e}")
    Zt = np.array([[120 - 40j, 30 + 10j], [30 + 10j, 400 + 90j]])
    worst = 0.0
    for th, az in ((30.0, 0.0), (60.0, 0.0), (50.0, 70.0)):
        cth = np.cos(np.radians(th))
        sp = _specular(m, th, az)
        for ang in (0.0, 35.0, 110.0):
            ax = np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang)), 0.0])
            s = _specular(lem.Surface(m, lem.TensorImpedance(Zt, ax)), th, az)
            p = -np.array([np.cos(np.radians(az)), np.sin(np.radians(az)), 0.0])      # tangential direction of travel
            sd, v = np.cross([0, 0, 1.0], p), np.cross([0, 0, 1.0], ax)
            R = np.array([[ax @ p, ax @ sd], [v @ p, v @ sd]])
            Zp = R.T @ Zt @ R
            Zw = np.diag([ETA * cth, ETA / cth])
            G = (Zp - Zw) @ np.linalg.inv(Zp + Zw)                                   # tangential E, (TM, TE)
            got = [abs(s[1, 1] / sp[1, 1]), abs(s[0, 0] / sp[0, 0]), abs(s[0, 1] / sp[0, 0]), abs(s[1, 0] / sp[0, 0])]
            worst = max(worst, np.abs(np.array(got) - [abs(G[0, 0]), abs(G[1, 1]), abs(G[1, 0]) * cth,
                                                       abs(G[0, 1]) / cth]).max())
    report("materials: tensor-impedance plate, co- and cross-polar specular returns = (Z - Z_w)(Z + Z_w)^-1 "
           "for any axis and plane of incidence", worst < 1e-9, f"{worst:.1e}")
    iso = rel(_specular(lem.Surface(m, lem.TensorImpedance(np.eye(2) * (140 - 35j), (0.3, 1, 0))), 40.0),
              _specular(lem.Surface(m, lem.Impedance(140 - 35j)), 40.0))
    report("materials: isotropic tensor = Impedance", iso < 1e-12, f"{iso:.1e}")

    # per cell: thirds of the plate PEC, layer stack and tensor = the three parts run separately
    x = m.centroids[:, 0]
    ids = np.where(x < -LAM, 1, np.where(x < LAM, 2, 3))
    table = {1: lem.PEC(), 2: stacks["magnetic RAM"], 3: lem.TensorImpedance(Zt, (1.0, 1.0, 0.0))}
    mixed = lem.Surface(m, lem.CellMaterials(ids, table))
    parts = [lem.Surface(lem.TriangleMesh(m.vertices, m.triangles[ids == k]), table[k]) for k in (1, 2, 3)]
    e = rel(_specular(mixed, 35.0, 20.0), sum(_specular(q, 35.0, 20.0) for q in parts))
    report("materials: CellMaterials (PEC, layer stack, tensor on one mesh) = the three parts run separately",
           e < 1e-10 and np.array_equal(mixed.pec_cells(), ids == 1), f"{e:.1e}")
    ap = lem.mesh.aperture_grid(2 * LAM, 2 * LAM, spacing=LAM / 2).transformed(
        lem.Pose().rotated(y_deg=160.0).translated([0.03, 0.0, 0.2]))
    snk = lem.PointSet([[0.05, 0.02, 0.3], [-0.2, 0.1, 0.25]], [[0, 0, 1.0]] * 2)
    kn = dict(excitation=lem.Uniform((0, 1, 0)), frequency=F0, scattering=1, line_of_sight=False, engine="numpy")
    near = lambda surfaces: lem.scattering(ap, snk, environment=lem.Environment(scatterers=surfaces), **kn).e  # noqa: E731
    e = rel(near([mixed]), sum(near([q]) for q in parts))
    report("materials: the same under near-field illumination", e < 1e-10, f"{e:.1e}")
    Zc = np.tile(Zt, (len(m), 1, 1))
    e = rel(_specular(lem.Surface(m, lem.CellTensorImpedance(Zc, (1.0, 1.0, 0.0))), 35.0, 20.0),
            _specular(lem.Surface(m, lem.TensorImpedance(Zt, (1.0, 1.0, 0.0))), 35.0, 20.0))
    turned = lem.Surface(m, lem.TensorImpedance(Zt, (1.0, 0.0, 0.0))).transformed(lem.Pose().rotated(z_deg=90.0))
    e2 = rel(_specular(turned, 35.0, 110.0), _specular(lem.Surface(m, lem.TensorImpedance(Zt, (1.0, 0.0, 0.0))), 35.0, 20.0))
    report("materials: CellTensorImpedance = TensorImpedance; the axis turns with the surface", max(e, e2) < 1e-9,
           f"{e:.1e}, {e2:.1e}")
    E = lem.Physics(edges=True)
    d = rel(_specular(mixed, 35.0, 20.0, physics=E) - _specular(mixed, 35.0, 20.0),
            _specular(parts[0], 35.0, 20.0, physics=E) - _specular(parts[0], 35.0, 20.0))
    report("materials: on the mixed plate only the edges of the PEC cells carry edge currents "
           "(the seams to coated cells and the coated rims carry none)", d > 1e-3,
           "the PEC third alone has one more open edge")

    # time domain: two tones, the stack's response differs between them
    fs, n = 40e9, 400
    t = np.arange(n) / fs
    f1, f2 = 8e9, 12e9
    sig = np.cos(2 * np.pi * f1 * t) + np.cos(2 * np.pi * f2 * t)
    env = lem.Environment(scatterers=[lem.Surface(lem.mesh.plate(4 * LAM, 4 * LAM, spacing=LAM / 5), stacks["lossy foam"])])
    kw = dict(excitation=lem.Uniform((0, 1, 0)), environment=env, scattering=1, line_of_sight=False, engine="numpy")
    ts = lem.time_domain.scattering(ap, snk, signal=sig, sample_rate=fs, **kw)
    fd = [lem.scattering(ap, snk, frequency=f, **kw).e for f in (f1, f2)]
    ref = sum(np.real(e_[:, None, :] * np.exp(2j * np.pi * f * t)[None, :, None]) for e_, f in zip(fd, (f1, f2)))
    g1, g2 = (abs(stacks["lossy foam"].reflection(f, 1.0)[0][0]) for f in (f1, f2))
    e = np.abs(ts.e - ref).max() / np.abs(ref).max()
    report("materials: time domain with a layer stack = the frequency-domain results at both tones",
           e < 1e-9 and abs(g1 - g2) > 0.05, f"{e:.1e} (|Gamma| {g1:.2f} and {g2:.2f})")


# ---------------------------------------------------------------- 16. impedance bodies against full-wave references
def test_impedance():
    k = 2 * np.pi / LAM
    # the references against each other
    worst = 0.0
    for Z in (100.0, 50 + 80j):
        est = []
        for n in (300, 600):
            t = (np.arange(n) + 0.5) * 2 * np.pi / n
            est.append(ibc_tm(LAM * np.cos(t), LAM * np.sin(t), np.cos(t), np.sin(t),
                              np.full(n, 2 * np.pi * LAM / n), k, Z, 0.3))
        worst = max(worst, abs((2 * est[1] - est[0]) / ibc_cylinder(LAM, k, Z) - 1))
    report("impedance: boundary integral equation (extrapolated in mesh size) = cylinder series, ka = 2 pi",
           worst < 5e-3, f"{worst:.1e}")
    W = 3 * LAM
    po = np.linspace(0, 2 * np.pi, 1441)[:-1]
    worst = 0.0
    for Z in (200j, 1e-9, 1e12):
        for phi in (np.pi / 2, np.radians(40.0)):
            a = sum(sheet_strip(W, k, Z, phi, po))
            f = sum(sheet_strip(W, k, Z, phi, [phi + np.pi]))[0]
            worst = max(worst, abs(np.mean(k / 4 * np.abs(a) ** 2) / f.real - 1))
    n = 600
    xc = (np.arange(n) + 0.5) / n * W - W / 2
    th = np.radians([0.0, 30.0, 60.0])
    e = np.abs(10 * np.log10(strip_echo(W, k, 1e-9, th) / mom_tm(xc, 0 * xc, np.full(n, W / n), k, np.pi / 2 - th))).max()
    report("impedance: sheet-pair strip: scattered power = extinction for lossless sheets (optical theorem), "
           "electric part = PEC EFIE as Z -> 0", worst < 2e-3 and e < 0.03, f"{worst:.1e}, {e:.3f} dB")

    # impedance plates: main lobe and first sidelobes against the exact strip
    L = 10 * LAM
    m = lem.mesh.plate(W, L, spacing=LAM / 10)
    lobe = np.radians([0.0, 2.0, 4.0, 6.0, 13.0, 14.0, 15.0])
    wide = np.radians(np.arange(30.0, 61.0, 1.0))
    th = np.r_[lobe, wide]
    kw = dict(az_deg=0.0, el_deg=90 - np.degrees(th), frequency=F0, engine="numpy")
    worst, side, gap = 0.0, 0.0, []
    for Z in (100.0, 1000.0, 50 + 80j):
        r = lem.monostatic_rcs(lem.Surface(m, lem.Impedance(Z)), **kw)
        for pol, zz in (("HH", Z), ("VV", ETA ** 2 / Z)):
            ref = 10 * np.log10(strip_echo(W, k, zz, th) * 2 * L ** 2 / LAM)
            got = r.rcs(pol).ravel()
            worst = max(worst, np.abs(got - ref)[:4].max())
            side = max(side, np.abs(got - ref)[4: len(lobe)].max())
            gap.append(10 * np.log10(np.mean(10 ** (got[len(lobe):] / 10)) / np.mean(10 ** (ref[len(lobe):] / 10))))
    report("impedance: 3 x 10 wavelength impedance plates (100, 1000, 50+80j ohm), both polarisations, "
           "against the exact strip over the main lobe (0-6 deg) and the first sidelobe (13-15 deg)",
           worst < 0.5 and side < 1.5, f"{worst:.2f} dB and {side:.2f} dB max")
    print(f"[INFO] impedance plates away from the main lobe (mean power over 30-60 deg): PO has no edge term at "
          f"coated edges and reads {-max(gap):.1f} to {-min(gap):.1f} dB low, depending on impedance and polarisation")


ALL = {"impedance": test_impedance, "materials": test_materials, "bistatic": test_bistatic, "source": test_source, "dipole": test_dipole, "cells": test_cells, "wedges": test_wedges, "fringe": test_fringe, "strip": test_strip,
       "square": test_square, "chains": test_chains, "fock": test_fock, "geometry": test_geometry,
       "cylinder": test_cylinder, "sphere": test_sphere, "guards": test_guards}

if __name__ == "__main__":
    for name in (sys.argv[1:] or ALL):
        ALL[name]()
    print(f"\n{sum(results)}/{len(results)} checks passed")
