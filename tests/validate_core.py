"""
Validation of the shared physics and kernels with the NumPy backend.

The Dr.Jit backend runs exactly these kernels; only the array operations
differ. Run:  python tests/validate_core.py [test names], or through pytest (tests/test_core.py)

Every check compares against an independent reference: a closed-form
result from the literature, an independent plain-NumPy implementation that
shares no kernel code, or a float64 computation for float32 checks. Sources
use the keys of REFERENCES.md.

 1. propagator  E, H against the vector potentials A, F (finite differences)
                and Faraday's law [AEE §6.2-6.6, §1.2-1.7]
 2. plane       PEC plate RCS against the analytic PO result [AEE §11.3;
                Knott et al.]; quadrature convergence [Dunavant 1985]
 3. impedance   plate RCS ratio against Leontovich reflection coefficients
                [Senior & Volakis 1995; AEE §14.3]
 4. horn        near-field horn chain with reaction against the PO pattern
                [Rumsey 1954; AEE §7.6, §11.3]
 5. occlusion   shadow rays [Moller & Trumbore 1997]
 6. dihedral    two-bounce IPO against independent PO-PO code; GO closed form
                for reference [Obelleiro et al. 1995; Knott et al.; Griesser &
                Balanis 1987]
 7. tiles       visibility mask against an independent facing + ray test;
                tiled and cached hops against the plain hop
 8. longpath    frames against a direct global sum; tile sources against
                explicit elements; aperture gain [AT ch. 12]; float32 against
                float64 at 3,600 km [Goldberg 1991; Higham ch. 1-2]
"""
import os
import sys
import time
import warnings

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from lyceanem.core.ops_numpy import NumpyOps, NumpyOps32
from lyceanem.core import geometry as Geo, kernels as K, physics as P  # noqa: E402

xp = NumpyOps()
c0 = 299792458.0
results = []


def report(name, ok, detail=""):
    results.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  {detail}")


def db(x):
    return 10 * np.log10(np.maximum(np.abs(x), 1e-300))


# ---------------------------------------------------------------- 1. propagator
def test_propagator():
    """Propagator against potentials and Faraday's law (lossless and lossy media).

    Reference [AEE §6.2-6.6]: with A = mu J w G0 and F = eps M w G0,
        E = -gamma eta [G0 J - (grad grad G0) . J / gamma^2] w - grad G0 x M w
        H = -(gamma/eta) [G0 M - (grad grad G0) . M / gamma^2] w + grad G0 x J w
    with grad and grad grad G0 by central finite differences (independent of
    the closed-form A, B, C terms). Then curl E = -gamma eta H (Faraday,
    exp(+j w t)) [AEE §1.2-1.7] is checked on the kernel's own E. Points from
    0.1 lambda to 30 lambda cover near, intermediate and far zones.
    """
    rng = np.random.default_rng(3)
    for eps_r in (1.0, 2.6 - 0.4j):
        med = P.Medium(xp, 2.56e9, eps_r=eps_r)
        g, eta = med.gamma_c, med.eta_c
        J = rng.normal(size=3) + 1j * rng.normal(size=3)
        M = (rng.normal(size=3) + 1j * rng.normal(size=3)) * 300
        w = 1.7e-4

        def fields(r):
            R = np.linalg.norm(r)
            E, H = P.radiate_pair(xp, tuple(r), R, tuple(J), tuple(M), w, med)
            return np.array(E), np.array(H)

        def G(r):
            R = np.linalg.norm(r)
            return np.exp(-g * R) / (4 * np.pi * R)

        h = 1e-5
        eye = np.eye(3)
        worst = 0.0
        for r in (np.array([0.05, 0.03, 0.08]), np.array([0.4, -0.2, 0.1]), np.array([3.0, 1.0, -2.0])):
            grad = np.array([(G(r + h * e) - G(r - h * e)) / (2 * h) for e in eye])
            hess = np.array([[(G(r + h * a + h * b) - G(r + h * a - h * b) - G(r - h * a + h * b)
                               + G(r - h * a - h * b)) / (4 * h * h) for b in eye] for a in eye])
            E_ref = (-g * eta * (G(r) * J - hess @ J / g ** 2) - np.cross(grad, M)) * w
            H_ref = (-(g / eta) * (G(r) * M - hess @ M / g ** 2) + np.cross(grad, J)) * w
            E, H = fields(r)
            worst = max(worst, np.abs(E - E_ref).max() / np.abs(E_ref).max(),
                        np.abs(H - H_ref).max() / np.abs(H_ref).max())
            # Faraday's law on the kernel's own E: curl E = -gamma eta H
            dE = [(fields(r + h * e)[0] - fields(r - h * e)[0]) / (2 * h) for e in eye]
            curl = np.array([dE[1][2] - dE[2][1], dE[2][0] - dE[0][2], dE[0][1] - dE[1][0]])
            worst = max(worst, np.abs(curl + g * eta * H).max() / np.abs(g * eta * H).max())
        report(f"propagator E, H vs potentials and Faraday (eps_r={eps_r})", worst < 1e-5,
               f"max rel err {worst:.1e}")


# ---------------------------------------------------------------- 2-3. plane-wave PO
f0 = 2.56e9
lam = c0 / f0
L, W = 0.1524 * 7 / 4, 0.1524                      # Austin IIB plate face
verts, faces = Geo.plate(L, W, lam / 10)
pos, nrm, area = Geo.centroid_samples(verts, faces)
target = K.SampleSet(xp, pos, nrm, area, len(pos))
scene = xp.build_scene(verts, faces)
phi = np.radians(np.arange(0, 90, 1.0))
r_hat, t_hat, p_hat = Geo.spherical_frame(np.full_like(phi, np.pi / 2), phi)
looks = K.Looks(xp, r_hat, t_hat, p_hat)
med0 = P.Medium(xp, f0)
k0 = 2 * np.pi / lam


def analytic_plate(ph):
    """PO monostatic RCS of a rectangular PEC plate in its principal plane.

    sigma = 4 pi (L W)^2 / lambda^2 cos^2(phi) sinc^2(k L sin phi), the
    physical-optics result for a plate of length L (in the scan plane) and
    width W [AEE §11.3; Knott et al.]. np.sinc(x) = sin(pi x)/(pi x).
    """
    x = k0 * L * np.sin(ph)
    return 4 * np.pi * (L * W) ** 2 / lam ** 2 * np.cos(ph) ** 2 * np.sinc(x / np.pi) ** 2


def test_plane_wave_pec():
    """Plane-wave PO plate: pattern, convergence, cross-pol and broadside level.

    The plate is the face of the Austin RCS Benchmark Suite IIB plate (AP-S
    2018 benchmark paper; see the reading list). The kernel's centroid sum is
    the midpoint rule applied to the same PO integral, so the residual must
    fall as h^2 [Dunavant 1985], and broadside must equal 4 pi A^2 / lambda^2
    [AEE §11.3; Knott et al.].
    """
    t0 = time.perf_counter()
    S = K.plane_wave_monostatic(xp, None, target, looks, med0, {"type": "pec"})
    dt = time.perf_counter() - t0
    ref = analytic_plate(phi)
    mask = db(ref) > db(ref).max() - 30
    for name, s in (("HH", S[:, 0, 0]), ("VV", S[:, 1, 1])):
        err = np.abs(db(np.abs(s) ** 2) - db(ref))[mask].max()
        report(f"plane-wave PEC plate {name} vs analytic PO (lambda/10)", err < 0.3,
               f"max err {err:.3f} dB (within 30 dB of peak), {len(pos)} samples, {dt:.2f} s")
    # the residual is centroid-quadrature error: it must fall ~4x per halving of h
    v2, f2 = Geo.plate(L, W, lam / 20)
    p2, n2, a2 = Geo.centroid_samples(v2, f2)
    S2 = K.plane_wave_monostatic(xp, None, K.SampleSet(xp, p2, n2, a2, len(p2)), looks, med0,
                                 {"type": "pec"})
    e1 = np.abs(db(np.abs(S[:, 0, 0]) ** 2) - db(ref))[mask].max()
    e2 = np.abs(db(np.abs(S2[:, 0, 0]) ** 2) - db(ref))[mask].max()
    report("plate error converges at second order (lambda/10 -> lambda/20)", e1 / e2 > 3.5,
           f"{e1:.3f} -> {e2:.3f} dB, ratio {e1 / e2:.1f}")
    xpol = np.abs(S[:, 0, 1]).max() / np.abs(S[:, 0, 0]).max()
    report("plane-wave PEC plate cross-pol", xpol < 1e-6, f"|HV|/|HH| max {xpol:.1e}")
    sigma0 = db(np.abs(S[0, 0, 0]) ** 2)
    report("broadside RCS = 4 pi A^2 / lambda^2", abs(sigma0 - db(analytic_plate(0.0))) < 0.05,
           f"{sigma0:.2f} dBsm")
    return S


def test_impedance(S_pec):
    """Impedance plate: the PO return scales by the impedance-plane reflection coefficient.

    For a flat plate the PO integral factors into (reflection coefficient) x
    (PEC result), with R_TM = (Zs - eta cos)/(Zs + eta cos) for H-pol (E in
    the plane of incidence) and R_TE = (Zs - eta/cos)/(Zs + eta/cos) for V-pol
    [Senior & Volakis 1995; AEE §14.3]. Checks the Poynting-vector angle and
    the oblique TE/TM split of ``physics.impedance_currents``.
    """
    Zs = 140.0 - 35.0j
    S = K.plane_wave_monostatic(xp, None, target, looks, med0, {"type": "impedance", "Zs": Zs})
    eta = P.Medium(xp, f0).eta_c
    ct = np.cos(phi)
    R_tm = (Zs - eta * ct) / (Zs + eta * ct)          # H-pol: E in plane of incidence
    R_te = (Zs - eta / ct) / (Zs + eta / ct)          # V-pol: E normal to it
    ok = np.abs(S_pec[:, 0, 0]) > 1e-3 * np.abs(S_pec[:, 0, 0]).max()
    e_h = np.abs(np.abs(S[:, 0, 0] / S_pec[:, 0, 0]) - np.abs(R_tm))[ok].max()
    e_v = np.abs(np.abs(S[:, 1, 1] / S_pec[:, 1, 1]) - np.abs(R_te))[ok].max()
    report("impedance plate: |S/S_pec| = |R_TM|, |R_TE| (Poynting angle, oblique Zm)",
           max(e_h, e_v) < 1e-6, f"max err H {e_h:.1e}, V {e_v:.1e}")


# ---------------------------------------------------------------- 4. near-field horn chain
def test_horn_chain(S_pec):
    """Near-field horn sweep with reaction against the plane-wave PO pattern.

    A 0.58 m Huygens aperture at 20 m radiates through the near-field hop;
    PO currents re-radiate to the horn and the reaction with the horn's own
    currents gives the received signal [Rumsey 1954; AEE §7.5-7.6]. 20 m is
    beyond the far-field distance 2 D^2 / lambda of both the horn (about
    11 m) and the plate (about 1.6 m) at 2.56 GHz [IEEE Std 145], so the
    normalised pattern must follow the plate's plane-wave PO pattern
    [AEE §11.3] to within the remaining finite-range error.
    """
    ax, ay, a_area = Geo.horn_aperture(0.58, 0.58, lam / 2)
    phis = np.radians(np.arange(0, 90, 2.0))
    hp, hn, hw, Jh, Mh = Geo.horn_poses(np.full_like(phis, np.pi / 2), phis, 20.0, ax, ay, a_area)
    horn = K.SampleSet(xp, hp, hn, hw, len(ax), geom_div=2)
    t0 = time.perf_counter()
    # scene=None: a lone plate cannot occlude itself for facing pairs, and the
    # NumPy ray test is brute force; test_occlusion covers the ray path.
    V = K.horn_monostatic(xp, None, target, horn, K.upload_currents(xp, Jh),
                          K.upload_currents(xp, Mh), len(phis), med0, {"type": "pec"})
    dt = time.perf_counter() - t0
    ref = analytic_plate(phis)
    mask = db(ref) > db(ref).max() - 30
    for name, v in (("HH", V[:, 0, 0]), ("VV", V[:, 1, 1])):
        rel = db(np.abs(v) ** 2) - db(np.abs(v[0]) ** 2)
        err = np.abs(rel - (db(ref) - db(ref[0])))[mask].max()
        report(f"horn chain (20 m, near-field kernel, reaction) {name} vs PO pattern", err < 0.5,
               f"max err {err:.2f} dB, {len(phis)} angles x 2 pols in 2 launches, {dt:.1f} s")


# ---------------------------------------------------------------- 5. occlusion
def test_occlusion():
    """Shadow rays: a blocker between radar and plate removes the return exactly.

    PO currents exist only on lit, unshadowed samples [AEE §7.11]; the
    NumPy backend's Moller-Trumbore test [Moller & Trumbore 1997] must find
    the blocker for every sample, and an open scene must match scene=None.
    """
    bv, bf = Geo.rect_mesh((0.5, -0.4, -0.4), (0, 0.8, 0), (0, 0, 0.8), 4, 4)   # blocker at x = 0.5
    sc = xp.build_scene(*Geo.merge((verts, faces), (bv, bf)))
    few = np.radians(np.array([0.0, 10.0, 20.0]))
    r, t, p = Geo.spherical_frame(np.full(3, np.pi / 2), few)
    lk = K.Looks(xp, r, t, p)
    S_open = K.plane_wave_monostatic(xp, xp.build_scene(verts, faces), target, lk, med0, {"type": "pec"})
    S_block = K.plane_wave_monostatic(xp, sc, target, lk, med0, {"type": "pec"})
    report("ray test: blocker removes the return, open scene keeps it",
           np.abs(S_block).max() == 0 and np.allclose(S_open, K.plane_wave_monostatic(
               xp, None, target, lk, med0, {"type": "pec"})),
           f"|S| blocked {np.abs(S_block).max():.1e}, open {np.abs(S_open[:, 0, 0]).max():.2e}")


# ---------------------------------------------------------------- 6. multi-bounce dihedral
def po_po_dihedral_reference(P_, N_, A_, rhat, e, k, eta):
    """Independent plain-NumPy PO-PO double bounce (no kernel code shared).

    First bounce J1 = 2 n x H_inc on lit samples; second bounce
    J2 = 2 n x H(J1) with the far-zone-plus-induction magnetic field of each
    point current, -(jk + 1/R) G R x J1 (the exact H of an electric current
    [AEE §6.2-6.6]); far field of J1 + J2 [AEE §6.7]; sigma = 4 pi |F . e|^2.
    The PO-PO formulation follows [Knott et al.; Griesser & Balanis 1987].
    """
    khat = -rhat
    E = e[None, :] * np.exp(-1j * k * (P_ @ khat))[:, None]
    H = np.cross(khat, E) / eta
    J1 = 2 * np.cross(N_, H) * ((N_ @ rhat) > 0)[:, None]
    d = P_[:, None, :] - P_[None, :, :]
    R = np.linalg.norm(d, axis=2)
    np.fill_diagonal(R, 1.0)
    Rh = d / R[..., None]
    face = ((np.einsum("sk,osk->os", N_, Rh) > 0) & (np.einsum("ok,osk->os", N_, Rh) < 0))
    G = np.exp(-1j * k * R) / (4 * np.pi * R)
    fac = -(1j * k + 1 / R) * G * face * A_[None, :]
    J2 = 2 * np.cross(N_, np.einsum("os,osk->ok", fac, np.cross(Rh, J1[None, :, :])))
    Jt = J1 + J2
    Jp = Jt - (Jt @ rhat)[:, None] * rhat
    F = (-1j * k * eta / (4 * np.pi)) * np.sum(
        Jp * (np.exp(1j * k * (P_ @ rhat)) * A_ * ((N_ @ rhat) > 0))[:, None], 0)
    return 4 * np.pi * abs(F @ e) ** 2


def test_dihedral():
    """Two-bounce iterative PO on a 90-degree dihedral against independent PO-PO code.

    [Obelleiro et al. 1995] for the iteration; the GO-PO closed form
    8 pi (a b)^2 / lambda^2 [Knott et al.] is printed for orientation. At
    2.6 wavelengths PO-PO sits 1.6-1.8 dB below it, as the independent code
    confirms; the shortfall is physical (edge truncation of the first-bounce
    field), not a kernel error [Griesser & Balanis 1987].
    """
    a = b = 0.3
    dv, df = Geo.dihedral(a, b, lam / 6)
    dp, dn, da = Geo.centroid_samples(dv, df)
    tgt = K.SampleSet(xp, dp, dn, da, len(dp))
    ph = np.radians(np.array([40.0, 45.0, 50.0]))
    r, t, p = Geo.spherical_frame(np.full(3, np.pi / 2), ph)
    lk = K.Looks(xp, r, t, p)
    t0 = time.perf_counter()
    # No occlusion inside a 90-degree dihedral at these angles; scene=None keeps NumPy fast.
    S2 = K.plane_wave_monostatic_multibounce(xp, None, tgt, lk, med0, {"type": "pec"}, n_bounces=2)
    dt = time.perf_counter() - t0
    errs, txt = [], []
    for i, name in enumerate("HV"):
        e = p[1] if name == "H" else t[1]
        ref = db(po_po_dihedral_reference(dp, dn, da, r[1], e, k0, med0.eta_c.real))
        got = db(np.abs(S2[1, i, i]) ** 2)
        errs.append(abs(got - ref))
        txt.append(f"{name}{name} {got:.2f} vs {ref:.2f}")
    go = db(8 * np.pi * (a * b) ** 2 / lam ** 2)
    report("dihedral 45 deg, 2 bounces vs independent PO-PO", max(errs) < 0.05,
           f"{', '.join(txt)} dBsm; GO-PO closed form {go:.2f} dBsm (PO-PO sits lower at "
           f"{a / lam:.1f} wavelengths); {len(dp)} samples, {dt:.1f} s")


# ---------------------------------------------------------------- 7. batch tiles and visibility cache
def brute_force_visibility(pos, nrm, verts, faces, r_min=1e-5):
    """Independent pair visibility: facing tests plus a ray for every pair (plain NumPy)."""
    n = len(pos)
    d = pos[:, None, :] - pos[None, :, :]                 # [obs, src]: src -> obs
    R = np.linalg.norm(d, axis=2)
    Rh = d / np.maximum(R, r_min)[..., None]
    cand = ((R > r_min) & (np.einsum("sk,osk->os", nrm, Rh) > 0)
            & (np.einsum("ok,osk->os", nrm, Rh) < 0))
    o_idx, s_idx = np.nonzero(cand)
    sc = xp.build_scene(verts, faces)
    hit = xp.ray_occluded(sc, tuple(pos[s_idx].T), tuple(Rh[o_idx, s_idx].T),
                          R[o_idx, s_idx] * (1 - 1e-5), np.ones(len(o_idx), bool))
    vis = np.zeros((n, n), bool)
    vis[o_idx[~hit], s_idx[~hit]] = True
    return vis, cand


def unpack_mask(words, n_obs, n_src):
    """Expand a visibility mask into a boolean (n_obs, n_src) matrix."""
    w = np.asarray(words, np.uint32).reshape(n_obs, -1)
    bits = np.unpackbits(w.view(np.uint8).reshape(n_obs, -1, 4), axis=2, bitorder="little")
    return bits.reshape(n_obs, -1)[:, :n_src].astype(bool)


def test_tiling_and_cache():
    """Visibility mask and batch tiles change nothing but cost.

    The mask must match an independent facing + ray test on every pair of a
    scene with real occlusion, and tiled or cached hops must equal the plain
    hop to rounding; a two-bounce horn sweep must be identical with and
    without the cache. No new physics: these are exactness checks.
    """
    cv, cf = Geo.city_block(4.0, 2, 1.0, 1.0, 0.45)       # 522 faces: not a multiple of 32
    cp, cn, ca = Geo.centroid_samples(cv, cf)
    n = len(cp)
    tgt = K.SampleSet(xp, cp, cn, ca, n)
    sc = xp.build_scene(cv, cf)
    rng = np.random.default_rng(7)
    n_batch = 4
    J = K.upload_currents(xp, rng.normal(size=(n_batch * n, 3)) + 1j * rng.normal(size=(n_batch * n, 3)))
    M = K.upload_currents(xp, 300 * (rng.normal(size=(n_batch * n, 3))
                                     + 1j * rng.normal(size=(n_batch * n, 3))))
    med = P.Medium(xp, 1e9)

    t0 = time.perf_counter()
    vis = K.build_visibility(xp, sc, tgt, tgt)
    t_vis = time.perf_counter() - t0
    ref_vis, cand = brute_force_visibility(cp, cn, cv, cf)
    got_vis = unpack_mask(xp.words_to_numpy(vis.words), n, n)
    blocked = 1 - ref_vis.sum() / cand.sum()
    report("visibility mask matches independent facing + ray test for every pair",
           np.array_equal(got_vis, ref_vis) and blocked > 0.1,
           f"{n} x {n} pairs, {ref_vis.sum()} visible, {100 * blocked:.0f}% of facing pairs "
           f"blocked, {vis.nbytes} bytes, {t_vis:.1f} s")

    base = np.array(K.hop(xp, sc, tgt, J, M, tgt, n_batch, med, n_tile=1))
    for label, kw in (("tile 2, rays", dict(n_tile=2)), ("tile 4, rays", dict(n_tile=4)),
                      ("tile 4, cached", dict(n_tile=4, vis=vis)),
                      ("tile 1, cached, no split", dict(n_tile=1, vis=vis, n_split=1))):
        got = np.array(K.hop(xp, sc, tgt, J, M, tgt, n_batch, med, **kw))
        err = np.abs(got - base).max() / np.abs(base).max()
        report(f"hop {label} = hop tile 1 with rays", err < 1e-12, f"max rel diff {err:.1e}")

    # a full sweep: two bounces with and without the cache
    ax, ay, aa = Geo.horn_aperture(0.3, 0.3, 0.1)
    phis = np.radians(np.array([10.0, 35.0]))
    hp, hn, hw, Jh, Mh = Geo.horn_poses(np.full(2, np.radians(60.0)), phis, 15.0, ax, ay, aa)
    horn = K.SampleSet(xp, hp, hn, hw, len(ax), geom_div=2)
    args = (xp, sc, tgt, horn, K.upload_currents(xp, Jh), K.upload_currents(xp, Mh), 2, med,
            {"type": "pec"})
    V_c = K.horn_monostatic(*args, n_bounces=2, cache_visibility=True)
    V_r = K.horn_monostatic(*args, n_bounces=2, cache_visibility=False)
    err = np.abs(V_c - V_r).max() / np.abs(V_r).max()
    report("horn sweep, 2 bounces: cached visibility = inline rays", err < 1e-12,
           f"max rel diff {err:.1e}")


# ---------------------------------------------------------------- 8. long paths and tile sources
def long_link(f, R_link=3.6e6, elev=30.0, rx_size=15e3, tx_size=1e3, n_side=20, n_rand=1500,
              n_line=801, seed=5):
    """Space-to-ground link: tiled transmitter at R_link, focused on a rectenna at the origin.

    Inter-tile weights exp(+j k |focus - c_t|) (float64 on the host) focus
    the beam [AT ch. 6; Goubau & Schwering 1961]; tiles are lambda/2 Huygens
    sub-arrays [AT ch. 12].
    """
    lam = c0 / f
    k = 2 * np.pi / lam
    el = np.radians(elev)
    C_tx = R_link * np.array([np.cos(el), 0.0, np.sin(el)])
    n_t = -C_tx / np.linalg.norm(C_tx)
    u_t = np.cross([0, 1.0, 0], n_t)
    u_t /= np.linalg.norm(u_t)
    v_t = np.cross(n_t, u_t)
    pitch = tx_size / n_side
    g = (np.arange(n_side) - (n_side - 1) / 2) * pitch
    GX, GY = (a.ravel() for a in np.meshgrid(g, g, indexing="ij"))
    centres = GX[:, None] * u_t + GY[:, None] * v_t
    rng = np.random.default_rng(seed)
    rx = np.c_[rng.uniform(-rx_size / 2, rx_size / 2, (n_rand, 2)), rng.uniform(-30, 30, n_rand)]
    line = np.c_[np.linspace(-1500, 1500, n_line), np.zeros(n_line), np.zeros(n_line)]
    rx = np.vstack([line, rx])
    wts = np.exp(1j * np.mod(k * np.linalg.norm(-(C_tx + centres), axis=1), 2 * np.pi))[None]
    return dict(centres=centres, n_t=np.tile(n_t, (len(centres), 1)), u=np.tile(u_t, (len(centres), 1)),
                n_el=int(round(pitch / (lam / 2))), C_tx=C_tx, rx=rx, wts=wts, steer=-C_tx[None], lam=lam)


def run_link(ops, L, f, block_tx, block_rx):
    """E at the rectenna points for one backend and block size (warnings silenced)."""
    tiles = K.TileArray(ops, L["centres"], L["n_t"], L["u"], L["n_el"], L["n_el"], L["lam"] / 2,
                        L["lam"] / 2, (1 / np.sqrt(2), -1j / np.sqrt(2)), origin=L["C_tx"], block=block_tx)
    n = len(L["rx"])
    obs = K.SampleSet(ops, L["rx"], np.tile([0, 0, 1.0], (n, 1)), np.ones(n), n, facing=False,
                      block=block_rx)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        E, _ = K.tile_hop(ops, tiles, K.upload_weights(ops, L["wts"]),
                          K.upload_directions(ops, L["steer"]), obs, 1, P.Medium(ops, f))
    return np.array([np.asarray(e, complex) for e in E])


def test_long_paths():
    """Frames, sub-blocks and tile sources.

    (a) The long-path algebra must equal a direct float64 sum in global
        coordinates to the float64 phase limit of the reference.
    (b) Tile sources must equal explicit Huygens elements radiated through
        the full near-field hop, to the tile far-field approximation error.
    (c) On-axis power density of a uniform aperture,
        S = A^2 |E_a|^2 / (2 eta lambda^2 R^2), i.e. gain 4 pi A / lambda^2
        times P / (4 pi R^2) with P = A |E_a|^2 / (2 eta) [AT ch. 12], at
        3,600 km in float32.
    (d) A 3,600 km link at 30 deg elevation onto a 15 km rectenna: float32 with
        sub-blocks against float64, at 5.8 and 35 GHz; one origin per mesh
        printed for comparison [Goldberg 1991; Higham ch. 1-2].
    (e) Plain float32 world coordinates, for contrast: float32 spacing near
        3.6e6 m is 0.25 m, five wavelengths at 5.8 GHz.
    """
    # (a) path algebra: frames + blocks vs a direct float64 sum in global coordinates
    rng = np.random.default_rng(4)
    f = 5.8e9
    med = P.Medium(xp, f)
    for R_link in (40.0, 3.6e6):
        C_s = np.array([300.0, -200.0, R_link])
        ps = rng.uniform(-400, 400, (300, 3)) * [1, 1, 0.05]
        ns = np.tile([0, 0, -1.0], (300, 1))
        ws = rng.uniform(0.5, 1.5, 300) * 1e-4
        J = rng.normal(size=(300, 3)) + 1j * rng.normal(size=(300, 3))
        Mc = 300 * (rng.normal(size=(300, 3)) + 1j * rng.normal(size=(300, 3)))
        po = rng.uniform(-3000, 3000, (200, 3)) * [1, 1, 0.01]
        src = K.SampleSet(xp, ps, ns, ws, 300, origin=C_s, block=250.0, facing=False)
        obs = K.SampleSet(xp, po, np.tile([0, 0, 1.0], (200, 1)), np.ones(200), 200, block=700.0,
                          facing=False)
        E, H = K.hop(xp, None, src, K.upload_currents(xp, J), K.upload_currents(xp, Mc), obs, 1, med)
        d = po[:, None, :] - (C_s + ps)[None, :, :]
        R = np.linalg.norm(d, axis=2)
        Eref, Href = P.radiate_pair(xp, tuple(np.moveaxis(d, 2, 0)), R, tuple(J.T[:, None, :]),
                                    tuple(Mc.T[:, None, :]), ws[None, :], med)
        Eref = np.array([e.sum(axis=1) for e in Eref])
        Href = np.array([h.sum(axis=1) for h in Href])
        err = max(np.abs(np.array(E) - Eref).max() / np.abs(Eref).max(),
                  np.abs(np.array(H) - Href).max() / np.abs(Href).max())
        # the float64 reference holds k R to ~1e-16 k R: 5e-8 rad at 3,600 km
        report(f"frames + blocks = direct global sum (float64, {R_link / 1e3:g} km)",
               err < 1e-8 * max(1.0, R_link / 1e4),
               f"max rel diff {err:.1e} (float64 phase limit of the reference "
               f"{1.1e-16 * 2 * np.pi * f / c0 * R_link:.0e} rad), {src.n_blocks} x {obs.n_blocks} blocks")

    # (b) tile sources vs explicit Huygens elements through the near-field hop
    lam = c0 / f
    k = 2 * np.pi / lam
    th = {"centres": np.array([[0, 0, 0.0], [0.3, 0.1, 0.05]]),
          "normals": np.array([[0, 0, -1.0], [0.1, 0.05, -1]]), "u": np.array([[1.0, 0, 0], [1, 0.2, 0]]),
          "nx": 8, "ny": 6, "dx": lam / 2, "dy": 0.6 * lam, "pol": (1 / np.sqrt(2), -1j / np.sqrt(2))}
    steer = np.array([0.05, -0.03, -1.0])
    wts = np.array([1.0, 0.7 * np.exp(0.4j)])
    o_tx = np.array([10.0, -20.0, 1000.0])
    tiles = K.TileArray(xp, th["centres"], th["normals"], th["u"], th["nx"], th["ny"], th["dx"],
                        th["dy"], th["pol"], origin=o_tx)
    op = np.c_[rng.uniform(-60, 60, (200, 2)), rng.uniform(-2, 2, 200)]
    obs = K.SampleSet(xp, op, np.tile([0, 0, 1.0], (200, 1)), np.ones(200), 200, facing=False)
    E, H = K.tile_hop(xp, tiles, K.upload_weights(xp, wts[None]), K.upload_directions(xp, steer[None]),
                      obs, 1, med)
    p, n, a, Je, Me = K.tile_elements(th, wts, steer, k)
    els = K.SampleSet(xp, p, n, a, len(p), facing=False, origin=o_tx)
    E2, H2 = K.hop(xp, None, els, K.upload_currents(xp, Je), K.upload_currents(xp, Me), obs, 1, med)
    err = max(np.abs(np.array(E) - np.array(E2)).max() / np.abs(np.array(E2)).max(),
              np.abs(np.array(H) - np.array(H2)).max() / np.abs(np.array(H2)).max())
    report("tile sources (array factor x Huygens element) = explicit elements via hop", err < 1e-3,
           f"err / peak {err:.1e} at 1 km (tile far field from {tiles.far_field_distance(lam):.1f} m), "
           "tilted tiles, CP, steered")
    st2 = np.array([[0.05, -0.03, -1.0], [-0.04, 0.02, -1.0]])
    E, H = K.tile_hop(xp, tiles, K.upload_weights(xp, wts[None]), K.upload_directions(xp, st2),
                      obs, 1, med, steer_per_tile=True)
    p, n, a, Je, Me = K.tile_elements(th, wts, st2, k)
    els = K.SampleSet(xp, p, n, a, len(p), facing=False, origin=o_tx)
    E2, H2 = K.hop(xp, None, els, K.upload_currents(xp, Je), K.upload_currents(xp, Me), obs, 1, med)
    err = max(np.abs(np.array(E) - np.array(E2)).max() / np.abs(np.array(E2)).max(),
              np.abs(np.array(H) - np.array(H2)).max() / np.abs(np.array(H2)).max())
    report("tile sources with per-tile steering = explicit elements via hop", err < 1e-3,
           f"err / peak {err:.1e}")

    # (c) aperture gain: on-axis power density of one tile at 3,600 km, float32 with frames
    x32 = NumpyOps32()
    big = K.TileArray(x32, [[0, 0, 0.0]], [[0, 0, -1.0]], [[1.0, 0, 0]], 386, 386, lam / 2, lam / 2,
                      origin=[0, 0, 3.6e6])
    gnd = K.SampleSet(x32, [[0, 0, 0.0]], [[0, 0, 1.0]], [1.0], 1, facing=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        E, H = K.tile_hop(x32, big, K.upload_weights(x32, [[1.0]]),
                          K.upload_directions(x32, [[0, 0, -1.0]]), gnd, 1, P.Medium(x32, f))
    E = np.array([np.asarray(e, complex) for e in E])[:, 0]
    H = np.array([np.asarray(h, complex) for h in H])[:, 0]
    S = 0.5 * np.real(np.cross(E, np.conj(H)))[2]
    S_ref = big.area ** 2 / (2 * P.Medium(xp, f).eta_c.real * lam ** 2 * 3.6e6 ** 2)
    report("on-axis power density = A^2 |E_a|^2 / (2 eta lambda^2 R^2) at 3,600 km (float32)",
           abs(-S / S_ref - 1) < 1e-4, f"ratio {-S / S_ref:.6f}, tile {big.diameter:.1f} m")

    # (d) 3,600 km link, 30 deg elevation, 15 km rectenna: float32 vs float64
    for f in (5.8e9, 35e9):
        L = long_link(f)
        t0 = time.perf_counter()
        ref = run_link(xp, L, f, None, None)
        mag = np.linalg.norm(ref, axis=0)
        main = mag > mag.max() / np.sqrt(10)
        weak = (mag < mag.max() * 10 ** (-1.5)) & (mag > 0)
        stats = {}
        b = K.block_size_for(f)
        for label, blk in (("single", None), ("blocks", b)):
            got = run_link(x32, L, f, blk, blk)
            err = np.linalg.norm(got - ref, axis=0)
            ph = np.degrees(np.abs(np.angle(np.sum(got * np.conj(ref), axis=0))))
            stats[label] = (err.max() / mag.max(), ph[main].max(), np.median(err[weak] / mag[weak]))
        s, bl = stats["single"], stats["blocks"]
        report(f"3,600 km link at {f / 1e9:g} GHz, 15 km rectenna, float32 with {b:.0f} m blocks",
               bl[0] < 1e-2 and bl[1] < 1.0 and bl[2] < 5e-2,
               f"err/peak {bl[0]:.1e}, main-lobe phase {bl[1]:.2f} deg, median rel err below -30 dB "
               f"{bl[2]:.1e} (one origin per mesh: {s[0]:.1e}, {s[1]:.2f} deg, {s[2]:.1e}); "
               f"{time.perf_counter() - t0:.1f} s")
    # for contrast: plain float32 world coordinates
    ps = np.array([1200.0, -800.0, 3.6e6]) + rng.uniform(-500, 500, (20000, 3)) * [1, 1, 0.01]
    po = rng.uniform(-7500, 7500, (20000, 3)) * [1, 1, 0.002]
    R64 = np.linalg.norm(po - ps, axis=1)
    R32 = np.linalg.norm(po.astype(np.float32) - ps.astype(np.float32), axis=1).astype(float)
    e = np.degrees(np.abs(np.angle(np.exp(-1j * 2 * np.pi * 5.8e9 / c0 * (R32 - R64)))))
    report("plain float32 world coordinates fail at 3,600 km (why frames are needed)",
           np.sqrt(np.mean(e ** 2)) > 30, f"rms phase error {np.sqrt(np.mean(e ** 2)):.0f} deg at 5.8 GHz")


if __name__ == "__main__":
    # optional: python tests/validate_core.py propagator plane impedance horn occlusion dihedral
    #           tiles longpath
    want = set(sys.argv[1:]) or {"propagator", "plane", "impedance", "horn", "occlusion", "dihedral",
                                 "tiles", "longpath"}
    if "propagator" in want:
        test_propagator()
    S_pec = test_plane_wave_pec() if want & {"plane", "impedance", "horn"} else None
    if "impedance" in want:
        test_impedance(S_pec)
    if "horn" in want:
        test_horn_chain(S_pec)
    if "occlusion" in want:
        test_occlusion()
    if "dihedral" in want:
        test_dihedral()
    if "tiles" in want:
        test_tiling_and_cache()
    if "longpath" in want:
        test_long_paths()
    print(f"\n{sum(results)}/{len(results)} checks passed")
