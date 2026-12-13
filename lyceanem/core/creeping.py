"""
Creeping waves on smooth convex perfect conductors: Fock surface currents on
arbitrary triangle meshes.

Physical optics puts J = 2 n x H_inc on the lit side of a body and nothing in
its shadow, with a jump at the shadow boundary. On a smooth convex body the
true current changes continuously across the boundary (the Fock transition
region, a band about one Fock length wide) and continues into the shadow as
creeping waves: surface rays that leave the shadow boundary tangentially,
follow geodesics and shed energy as they go [Fock 1965; Keller & Levy 1959].
This module computes that current on the smooth convex PEC parts of a mesh,

    lit side, deep        J = 2 n x H_inc                     (physical optics, unchanged)
    lit side, transition  J = PO corrected by Fock functions  (Pathak's lit form)
    shadow side           J = sum of creeping rays            (Fock functions)

and radiates the DIFFERENCE from physical optics, so the result adds to the
PO kernels of ``kernels.py`` without double counting and leaves every other
part of the mesh (flat faces, sharp edges, concave regions, impedance cells)
exactly as physical optics has it.

Reference keys are listed in full in REFERENCES.md.

Fock functions (time dependence exp(+j w t))
--------------------------------------------
With w2(t) = sqrt(pi) [Bi(t) - j Ai(t)] = 2 sqrt(pi) exp(-j pi/6) Ai(t exp(-j 2 pi/3))
[DLMF 9.2.11],

    g(xi) = (1/sqrt(pi)) int_G exp(-j xi t) / w2'(t) dt     (hard: H along the binormal)
    f(xi) = (1/sqrt(pi)) int_G exp(-j xi t) / w2(t) dt      (soft: E along the binormal)

along a contour G from infinity at arg t = -5 pi/6 through 0 to +infinity
[Fock 1965; Logan & Yee 1962; Pathak et al. 1980]. Closing G in the lower half
plane gives the residue series (zeros of w2 and w2' at t = |a_n| exp(-j pi/3)
and |a'_n| exp(-j pi/3), with a_n, a'_n the zeros of Ai and Ai' [DLMF §9.9];
w2'' = t w2 [DLMF 9.2.1]):

    g(xi) = sum_n exp(-j xi |a'_n| e^{-j pi/3}) / (|a'_n| Ai(a'_n))
    f(xi) = e^{j pi/3} sum_n exp(-j xi |a_n| e^{-j pi/3}) / Ai'(a_n)

Each term decays as exp(-(sqrt(3)/2) |a| xi): 0.882 xi (hard) and 2.025 xi
(soft) nepers for the first modes. SciPy's ``airy`` mis-evaluates complex
arguments with Im z = -0.0 on the negative real axis; arguments are
normalised with ``+ 0.0j`` first. ``fock_GF`` evaluates both from a table
(step 1/512, relative interpolation error < 5e-6), with the physical-optics
limit below xi = -5 and the first residue term above xi = 10.

Surface current of one ray
--------------------------
Let a plane wave E = e exp(-jk k.r), H = (k x e)/eta hit the body. A surface
ray starts at Q1 on the shadow boundary (n1 . k = 0) along t1 = k, with
binormal b1 = t1 x n1. The incident field splits there into a hard part
(H along b1, amplitude H.b1 = e.n1 / eta) and a soft part (E along b1,
amplitude e.b1). Along the geodesic, with arc length s from Q1, normal
curvature kappa = 1 / rho_g in the ray direction, m = (k rho_g / 2)^(1/3) and
the Fock parameter xi = int_0^s m / rho_g ds', the surface current is

    J = A D exp(-jk (k.Q1 + s)) (1/eta) [ (e.n1) g(xi) t  - j (e.b1)/m f(xi) (b + T t) ]

with t the ray tangent and b = t x n at the observation point, and
[Pathak et al. 1980; Pathak et al. 1981; Keller & Levy 1959]

* D = |W(0) / W(s)|^(1/2) the divergence factor of the surface ray tube of
  width W, times +j for each caustic crossed (the geometrical-optics phase
  advance for exp(+j w t));
* A = (rho_g(Q1) / rho_g(Q))^(1/6), the adiabatic change of a creeping
  mode's surface amplitude when the curvature changes along the ray (its
  power flux scales as |amplitude|^2 times the boundary-layer thickness,
  which is proportional to rho_g^(1/3));
* T = -(t.S b) / (t.S t) the torsion factor of the geodesic, S the shape
  operator. T vanishes on a sphere; on a cylinder's helices it makes the
  soft current axial, as the exact solution requires.

On the lit side (k . n < 0) the current is the local incident field times
the lit-side Fock functions [Pathak et al. 1980], with xi = m (k . n):

    J = exp(-jk k.Q) (1/eta) [ (e.n1) g^(xi) (n x b1) - j (e.b1)/m f^(xi) (b1 + T t) ]
    g^ = g exp(-j xi^3/3) -> 2,   f^ = f exp(-j xi^3/3) -> -2 j xi   (xi -> -inf)

with n1, b1 the launch vectors and t, T, m those of the surface ray that
passes through the point on its way to the shadow boundary (the creeping
rays continued backwards onto the lit side). On a sphere that frame is the
plane of incidence; on a cylinder at oblique incidence it is the helix
frame, in which the exact solution separates into TE_z and TM_z. The form
equals the ray form at xi = 0 and tends to 2 n x H_inc as xi -> -inf on both
bodies. Over -5 <= xi <= -4 the whole current is blended into 2 n x H_inc
with a smoothstep, and nothing is changed below xi = -5, so the correction
vanishes away from the transition band on any surface.

Surface rays on a triangle mesh
-------------------------------
``MeshBody`` prepares the geometry once per mesh:

* Connectivity and edge classes from ``topology.edge_table``. Sharp edges
  (faces turning by more than ``turn_deg``), open boundaries and concave
  creases bound the smooth patches: rays stop there (edge-diffracted creeping
  waves are not modelled).
* Corner normals: the angle-weighted mean of the face normals around a
  vertex [Thuermer & Wuethrich 1998], taken separately for each smooth fan of
  faces so that creases stay sharp [Max 1999 for the weights' accuracy].
* The shape operator S of every face by least squares from the change of the
  corner normals along the triangle's edges [Rusinkiewicz 2004], smoothed
  over neighbouring faces of the same patch. Its eigenvalues are the
  principal curvatures; faces with kappa_min >= 0 (within tolerance) and
  kappa_max > 0 are convex.

For each look, ``trace`` finds the shadow boundary as the zero line of
n_corner . k inside each convex PEC face and launches rays from points on it,
``launch_density`` per mean edge length. Each ray is a straightest geodesic:
it crosses a face in a straight line and is unfolded about the shared edge
into the next face [Polthier & Schmies 1998]. Along the way it integrates,
face by face and in closed form,

    xi' = (k/2)^(1/3) kappa^(2/3),        W'' + K W = 0,  W(0) = 1,  W'(0) = 0,

the second being the Jacobi equation for the ray-tube width with K the
Gaussian curvature [do Carmo 1976 §5.5]: neighbouring rays leave the shadow
boundary parallel (they all point along k), so W'(0) = 0. A sign change of W
is a caustic. Using W from the Jacobi equation, not from the spacing of
traced rays, keeps the amplitude free of the bunching that facets cause.

Deposition. Every ray segment inside a face gives one estimate of the
current at the face's sample point, extrapolated along the ray (phase,
xi and W to first order). Rays are grouped per face into families by their
sense relative to the projected incidence direction and by whether they have
passed a caustic; the estimates of one family are averaged (weighted by
segment length) and the families are summed. On a sphere the two families
are the rays arriving directly from the nearer shadow boundary and those
that have passed the rear pole.

Illumination by a source
------------------------
Nothing above needs a plane wave. For the field of an antenna
(``fock_current``) the direction of travel at each face is the direction of
the Poynting vector of the incident field in free space, the shadow boundary
is the zero line of n . s for that direction field, and the hard and soft
launch amplitudes are eta H . b1 and E . b1 of the actual field at the
launch point, which carry its phase, amplitude and polarisation. The rays
of a source at distance d diverge as they arrive, which the Jacobi equation
takes as W'(0) = 1/d [Keller & Levy 1959]. On the lit side the amplitudes
are H . b1 and E . b1 of the local field, with b1 made perpendicular to the
local direction of travel. One dominant local wave is assumed, as for
impedance surfaces and edge currents.

Radiation
---------
The scattered field is the free-space radiation of J over the closed surface
(surface equivalence with M = 0 on a PEC [AEE §7.8]), so unlike the PO
kernels there is no facing test at reception: the shadow-side currents
radiate too, and that is where the creeping-wave contribution comes from.
``creeping_monostatic`` radiates J - J_PO back to the radar with the
far-zone integral [AEE §6.7], where J_PO is exactly what
``kernels.plane_wave_monostatic`` uses, and returns S as
``kernels._project_S`` (BSA) [Knott et al.; Lee & Pottier 2009]. For other
receive directions and for observer points the solver radiates the whole
Fock current of these faces through the kernels, as a sample set that has no
facing test and traces shadow rays only in front of each face
(``kernels.SampleSet(back_free=True)``): behind a face the path runs through
the body, which is free space in the equivalent problem. The direct field is
then not blocked by these faces either; the shadow of the body is the field
its lit-side current radiates forwards. The ray tracing is done on the host
in float64: per look (or per source and frequency) one trace, vectorised
over rays.

Validation (tests/validate_creeping.py; summary in :doc:`/theory/creeping`)
----------------------------------------------------------------------------
Fock functions: contour integral against the residue series. PEC sphere
meshes: monostatic and bistatic RCS against the Mie series [AEE §11.8; Bohren
& Huffman 1983]; total field of a radial dipole near the sphere, lit side and
shadow, against the exact series [Harrington §6-9]. Cylinder mesh: surface
current against the exact series at normal and oblique incidence [AEE §11.5];
surface-ray geometry (helix pitch, xi, torsion) against the analytic values.

Limits
------
PEC cells only; first scattering order; an extended source is given one
effective point for the divergence of its rays (exact for a point source);
bodies that carry Fock currents do not shadow each other's scattered field;
leading-order Fock theory (on a sphere the creeping return is somewhat low in amplitude,
though in phase); no uniform caustic correction (W is floored near a
caustic); rays end at sharp edges, open boundaries, concave regions, where
the curvature along the ray is too small (k rho_g > 2000) or too large
(k rho_g < 2), and after a second caustic; occlusion by other objects is
tested on the incident path only. The amplitude factor A has no closed-form
check on the sphere or cylinder (it is 1 there).
"""
from __future__ import annotations

import functools
import math

import numpy as np

from . import topology as T

XI_MIN = -5.0            # below: physical optics, G = 2, F = -2 j xi
XI_BLEND = 1.0           # Fock -> PO smoothstep over [XI_MIN, XI_MIN + XI_BLEND]
XI_MAX = 10.0            # at and above: first residue term only (others < 1e-6 relative)
XI_STEP = 1.0 / 512.0    # table step; linear interpolation error < 5e-6 relative
K_RHO_MAX = 2000.0       # rays need k rho_g below this (else the surface is locally flat)
K_RHO_MIN = 2.0          # ... and above this (else Fock theory does not apply)
LIFT = 0.05              # shadow rays of the model start this fraction of a mesh edge off the surface
GRAZING = 0.3            # |n . s| below this: near grazing, where facets clip rays from the surface
_SQ3_2 = 0.5 * math.sqrt(3.0)


# ----------------------------------------------------------------------------
# Fock functions (host, float64)
# ----------------------------------------------------------------------------
def _airy(z):
    """Ai, Ai' of complex z, with signed zeros normalised (SciPy pitfall, see module doc)."""
    from scipy import special
    z = np.asarray(z, dtype=complex) + 0.0j
    a, ap, _, _ = special.airy(z)
    return a, ap


def w2(t):
    """Fock's w2(t) = sqrt(pi)(Bi - j Ai) = 2 sqrt(pi) exp(-j pi/6) Ai(t exp(-j 2pi/3)) [DLMF 9.2.11]."""
    a, _ = _airy(np.asarray(t) * np.exp(-2j * np.pi / 3))
    return 2.0 * math.sqrt(math.pi) * np.exp(-1j * np.pi / 6) * a


def w2p(t):
    """Derivative of w2: 2 sqrt(pi) exp(-j 5pi/6) Ai'(t exp(-j 2pi/3))."""
    _, ap = _airy(np.asarray(t) * np.exp(-2j * np.pi / 3))
    return 2.0 * math.sqrt(math.pi) * np.exp(-5j * np.pi / 6) * ap


@functools.lru_cache(maxsize=None)
def airy_zeros(n):
    """(a_n, a'_n, Ai'(a_n), Ai(a'_n)) for n = 1..N [DLMF §9.9]."""
    from scipy import special
    a, ap, ai_ap, aip_a = special.ai_zeros(n)     # SciPy order: a, a', Ai(a'), Ai'(a)
    return a, ap, aip_a, ai_ap


@functools.lru_cache(maxsize=None)
def _contour(R=50.0, n_pan=150, q=16):
    """Nodes, weights and 1/w2, 1/w2' on the contour (inf e^{-j5pi/6} -> 0 -> +inf), cut at |t| = R.

    Composite Gauss-Legendre panels clustered at 0 [DLMF §3.5]. On the ray
    the integrand falls as exp(-0.47 |t|^1.5) against growth
    exp(|xi| |t| / 2), so R = 50 is converged to 1e-12 for xi >= -5.
    """
    x, w = np.polynomial.legendre.leggauss(q)
    edges = np.linspace(0.0, 1.0, n_pan + 1) ** 2 * R
    r = np.concatenate([0.5 * (b - a) * x + 0.5 * (a + b) for a, b in zip(edges[:-1], edges[1:])])
    wr = np.concatenate([0.5 * (b - a) * w for a, b in zip(edges[:-1], edges[1:])])
    e = np.exp(-5j * np.pi / 6)
    tau = np.concatenate([r * e, r])
    wt = np.concatenate([-wr * e, wr])            # the ray runs inwards
    return tau, wt, 1.0 / w2(tau), 1.0 / w2p(tau)


def fock_integral(xi):
    """g(xi), f(xi) by quadrature along the Fock contour; accurate for -5 <= xi <= 5."""
    tau, wt, iw2, iw2p = _contour()
    xi = np.atleast_1d(np.asarray(xi, float))
    g = np.empty(xi.shape, complex)
    f = np.empty(xi.shape, complex)
    for s in range(0, len(xi), 256):
        E = np.exp(-1j * xi[s:s + 256, None] * tau[None, :]) * wt[None, :]
        g[s:s + 256] = (E * iw2p).sum(1) / math.sqrt(math.pi)
        f[s:s + 256] = (E * iw2).sum(1) / math.sqrt(math.pi)
    return g, f


def fock_residues(xi, n_modes=60):
    """g(xi), f(xi) by their residue series (shadow side, xi > 0)."""
    a, ap, aip_a, ai_ap = airy_zeros(n_modes)
    xi = np.atleast_1d(np.asarray(xi, float))[:, None]
    rot = np.exp(-1j * np.pi / 3)
    g = (np.exp(-1j * xi * np.abs(ap) * rot) / (np.abs(ap) * ai_ap)).sum(1)
    f = np.exp(1j * np.pi / 3) * (np.exp(-1j * xi * np.abs(a) * rot) / aip_a).sum(1)
    return g, f


def fock_exact(xi):
    """Reference g, f: contour integral for xi < 1.5, 60-term residue series above."""
    xi = np.atleast_1d(np.asarray(xi, float))
    g = np.empty(xi.shape, complex)
    f = np.empty(xi.shape, complex)
    lo = xi < 1.5
    if lo.any():
        g[lo], f[lo] = fock_integral(xi[lo])
    if (~lo).any():
        g[~lo], f[~lo] = fock_residues(xi[~lo])
    return g, f


def smoothstep(xi):
    """0 at XI_MIN, 1 at XI_MIN + XI_BLEND, C1 in between: the Fock -> PO blend weight."""
    t = np.clip((np.asarray(xi, float) - XI_MIN) / XI_BLEND, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def fock_GF_exact(xi):
    """(G, F) = (g^, f^) for xi < 0 and (g, f) for xi >= 0, by ``fock_exact`` (slow reference).

    g^ = g exp(-j xi^3/3), f^ = f exp(-j xi^3/3), blended into their PO limits
    2 and -2 j xi over [XI_MIN, XI_MIN + XI_BLEND] and equal to them below.
    """
    xi = np.atleast_1d(np.asarray(xi, float))
    G = np.empty(xi.shape, complex)
    F = np.empty(xi.shape, complex)
    lit = xi < 0
    deep = xi < XI_MIN
    tr = lit & ~deep
    G[deep], F[deep] = 2.0, -2j * xi[deep]
    if tr.any():
        g, f = fock_exact(xi[tr])
        ph = np.exp(-1j * xi[tr] ** 3 / 3.0)
        w = smoothstep(xi[tr])
        G[tr] = 2.0 + w * (g * ph - 2.0)
        F[tr] = -2j * xi[tr] + w * (f * ph + 2j * xi[tr])
    if (~lit).any():
        G[~lit], F[~lit] = fock_exact(xi[~lit])
    return G, F


@functools.lru_cache(maxsize=None)
def _table():
    """(G, F) on XI_MIN <= xi <= XI_MAX, step XI_STEP (7681 points, about 0.5 s once)."""
    n = int(round((XI_MAX - XI_MIN) / XI_STEP)) + 1
    G, F = fock_GF_exact(XI_MIN + XI_STEP * np.arange(n))
    return G, F


def fock_GF(xi):
    """(G, F) of xi: table with linear interpolation, PO limit below XI_MIN, first residue above XI_MAX."""
    xi = np.asarray(xi, float)
    Gt, Ft = _table()
    u = np.clip((xi - XI_MIN) / XI_STEP, 0.0, len(Gt) - 1.000001)
    i0 = u.astype(np.int64)
    w = u - i0
    G = Gt[i0] * (1.0 - w) + Gt[i0 + 1] * w
    F = Ft[i0] * (1.0 - w) + Ft[i0 + 1] * w
    below, above = xi < XI_MIN, xi >= XI_MAX
    if below.any():
        G = np.where(below, 2.0, G)
        F = np.where(below, -2j * xi, F)
    if above.any():
        a, ap, aip_a, ai_ap = airy_zeros(1)
        rot = np.exp(-1j * np.pi / 3)
        xr = np.maximum(xi, XI_MAX)
        G = np.where(above, np.exp(-1j * xr * abs(ap[0]) * rot) / (abs(ap[0]) * ai_ap[0]), G)
        F = np.where(above, np.exp(1j * np.pi / 3) * np.exp(-1j * xr * abs(a[0]) * rot) / aip_a[0], F)
    return G, F


def xi_stop(threshold_db):
    """xi at which the slowest (first hard) creeping mode has decayed by threshold_db."""
    return threshold_db * math.log(10.0) / 20.0 / (_SQ3_2 * abs(airy_zeros(1)[1][0]))


# ----------------------------------------------------------------------------
# Mesh geometry
# ----------------------------------------------------------------------------
def _unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-300)


def _dot(a, b):
    return np.einsum("...k,...k->...", a, b)


class MeshBody:
    """Smooth-surface geometry of a triangle mesh for surface-ray tracing (host, float64).

    Parameters
    ----------
    vertices, faces : the mesh (any shape: aircraft, reflector, building).
    face_ok : optional boolean (F,), e.g. "this triangle is a perfect
        conductor"; other faces carry no Fock current and stop rays.
    turn_deg : faces turning by more than this across an edge are separate
        smooth patches (the same angle marks sharp edges for edge currents).
    lift : sample points are centroid + lift * normal, as
        ``TriangleMesh.samples`` (so the PO current subtracted here has the
        phase the PO kernels use).

    Attributes (per face unless noted): ``P`` corner positions (F, 3, 3),
    ``nf`` face normal, ``nc`` corner normals (F, 3, 3), ``ns`` smooth normal
    at the centroid, ``S`` shape operator as a symmetric 3 x 3 tensor in the
    tangent plane (positive curvature = convex), ``kmin``, ``kmax`` principal
    curvatures, ``K`` Gaussian curvature, ``ok`` convex PEC faces, ``adj``
    neighbour across each edge within the same smooth convex patch (-1
    elsewhere), ``pos`` sample points, ``area``; ``h`` the median edge length.
    """

    def __init__(self, vertices, faces, face_ok=None, turn_deg=20.0, lift=1e-4, smooth_passes=2):
        tab = T.edge_table(vertices, faces, turn_deg)
        v, f, nf = tab["v"], tab["f"], tab["nrm"]
        F = len(f)
        P = v[f]
        self.n_faces, self.P, self.nf = F, P, nf
        cr = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
        self.area = 0.5 * np.linalg.norm(cr, axis=1)
        self.pos = P.mean(axis=1) + lift * nf
        e = np.roll(P, -1, axis=1) - P
        self.h = float(np.median(np.linalg.norm(e, axis=2)))

        smooth_he = tab["kind"][tab["edge_of"]] == T.SMOOTH               # (F, 3)
        adj = np.where(smooth_he, tab["adj"], -1)

        # corner normals: angle-weighted over each smooth fan [Thuermer & Wuethrich 1998]
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        sm = tab["kind"] == T.SMOOTH
        h0, h1 = tab["he"][sm, 0], tab["he"][sm, 1]
        f0, j0, f1, j1 = h0 % F, h0 // F, h1 % F, h1 // F
        rows = np.concatenate([3 * f0 + j0, 3 * f0 + (j0 + 1) % 3])
        cols = np.concatenate([3 * f1 + (j1 + 1) % 3, 3 * f1 + j1])
        graph = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(3 * F, 3 * F))
        _, lab = connected_components(graph, directed=False)
        a1 = _unit(e)                                                     # corner j -> j + 1
        a2 = _unit(-np.roll(e, 1, axis=1))                                # corner j -> j - 1
        ang = np.arccos(np.clip(_dot(a1, a2), -1.0, 1.0))                 # (F, 3)
        acc = np.zeros((lab.max() + 1, 3))
        np.add.at(acc, lab, (ang[:, :, None] * nf[:, None, :]).reshape(-1, 3))
        nc = _unit(acc[lab]).reshape(F, 3, 3)
        self.nc = nc
        self._fan, self._n_fan = lab, int(lab.max()) + 1
        self.ns = _unit(nc.sum(axis=1))

        # shape operator by least squares on the edges [Rusinkiewicz 2004]
        u = _unit(e[:, 0])
        w = np.cross(nf, u)
        dn = np.roll(nc, -1, axis=1) - nc
        du, dv = _dot(e, u[:, None, :]), _dot(e, w[:, None, :])           # (F, 3)
        bu, bv = _dot(dn, u[:, None, :]), _dot(dn, w[:, None, :])
        z = np.zeros_like(du)
        A = np.concatenate([np.stack([du, dv, z], -1), np.stack([z, du, dv], -1)], axis=1)   # (F, 6, 3)
        rhs = np.concatenate([bu, bv], axis=1)
        AtA = np.einsum("fki,fkj->fij", A, A) + 1e-30 * np.eye(3)
        abc = np.linalg.solve(AtA, np.einsum("fki,fk->fi", A, rhs)[..., None])[..., 0]
        uu = u[:, :, None] * u[:, None, :]
        ww = w[:, :, None] * w[:, None, :]
        uw = u[:, :, None] * w[:, None, :]
        S = (abc[:, 0, None, None] * uu + abc[:, 1, None, None] * (uw + np.swapaxes(uw, 1, 2))
             + abc[:, 2, None, None] * ww)
        proj = np.eye(3) - nf[:, :, None] * nf[:, None, :]
        for _ in range(int(smooth_passes)):                               # within smooth patches
            num = self.area[:, None, None] * S
            den = self.area.copy()
            for j in range(3):
                g = adj[:, j]
                has = g >= 0
                num[has] += self.area[g[has], None, None] * S[g[has]]
                den[has] += self.area[g[has]]
            S = proj @ (num / den[:, None, None]) @ proj
        self.S = S
        tr = np.trace(S, axis1=1, axis2=2)
        self.K = 0.5 * (tr * tr - np.einsum("fij,fji->f", S, S))
        disc = np.sqrt(np.maximum(0.25 * tr * tr - self.K, 0.0))
        self.kmin, self.kmax = 0.5 * tr - disc, 0.5 * tr + disc
        convex = (self.kmax > 0.0) & (self.kmin >= -0.25 * self.kmax)
        ok = convex if face_ok is None else convex & np.asarray(face_ok, bool)
        self.ok = ok
        self.adj = np.where((adj >= 0) & ok[np.maximum(adj, 0)], adj, -1)
        self.stats = dict(tab["stats"], convex_faces=int(convex.sum()), ok_faces=int(ok.sum()))

    # -- one illumination -----------------------------------------------------------
    def corner_directions(self, s_face):
        """Incidence direction at every face corner, (F, 3, 3), from per-face directions.

        Area-weighted mean of the directions of the convex PEC faces in each
        smooth fan (the same fans as the corner normals), so the direction
        field is continuous across faces and its zero line with the normals
        can be located inside a face.
        """
        if s_face.ndim == 1:
            return np.broadcast_to(s_face, (self.n_faces, 3, 3))
        w = np.where(self.ok, self.area, 0.0)
        acc = np.zeros((self._n_fan, 3))
        np.add.at(acc, self._fan, np.repeat(w[:, None] * s_face, 3, axis=0))
        return _unit(acc[self._fan]).reshape(self.n_faces, 3, 3)

    def launch(self, s_face, spacing):
        """Launch points on the shadow boundary of an incident wave.

        s_face : the wave's direction of travel, one unit vector (3,) for a
        plane wave or one per face (F, 3) for the field of a nearby source
        (its Poynting direction). The boundary is the zero line of
        u = n_corner . s_corner inside each convex PEC face (u is taken
        linear over the face). Returns a dict: face, q (point), s (direction
        there), n1 (surface normal, made perpendicular to s), b1 = s x n1,
        t (s projected into the face).
        """
        s_face = np.asarray(s_face, float)
        okf = self.ok                                # faces the field does not reach launch nothing
        if s_face.ndim == 2:
            okf = okf & (np.einsum("fk,fk->f", s_face, s_face) > 0.25)
        sc = self.corner_directions(s_face)
        u = _dot(self.nc, sc)                                             # (F, 3)
        sh = u >= 0.0
        fi = np.flatnonzero(okf & sh.any(axis=1) & ~sh.all(axis=1))
        if len(fi) == 0:
            z = np.zeros((0, 3))
            return {"face": fi, "q": z, "s": z, "n1": z, "b1": z, "t": z}
        s = sh[fi]
        one = s.sum(axis=1) == 1                                          # the lone corner is in shadow
        lone = np.argmax(np.where(one[:, None], s, ~s), axis=1)
        ar = np.arange(len(fi))
        P, U, NC, SC = self.P[fi], u[fi], self.nc[fi], sc[fi]

        def cut(ja, jb):
            w = (U[ar, ja] / (U[ar, ja] - U[ar, jb]))[:, None]
            return tuple(A[ar, ja] + w * (A[ar, jb] - A[ar, ja]) for A in (P, NC, SC))

        qa, na, sa = cut(lone, (lone + 1) % 3)
        qb, nb, sb = cut(lone, (lone + 2) % 3)
        L = np.linalg.norm(qb - qa, axis=1)
        n_l = np.maximum(1, np.ceil(L / spacing).astype(np.int64))
        rep = np.repeat(ar, n_l)
        first = np.cumsum(n_l) - n_l
        fr = ((np.arange(len(rep)) - first[rep] + 0.5) / n_l[rep])[:, None]
        q = qa[rep] + fr * (qb - qa)[rep]
        sd = _unit(sa[rep] + fr * (sb - sa)[rep])
        n1 = na[rep] + fr * (nb - na)[rep]
        n1 = _unit(n1 - _dot(n1, sd)[:, None] * sd)
        face = fi[rep]
        nf = self.nf[face]
        t = _unit(sd - _dot(nf, sd)[:, None] * nf)
        return {"face": face, "q": q, "s": sd, "n1": n1, "b1": np.cross(sd, n1), "t": t}

    def trace(self, k, launch, stop_xi, s_face, max_steps=None, backward=False, dW0=None):
        """March straightest geodesics from the launch points; returns the ray segments.

        backward=False: into the shadow, until xi exceeds stop_xi or a second
        caustic. backward=True: the same geodesics continued back onto the
        lit side (for the lit-side Fock form), until the lit-side argument
        m (s . n) falls below XI_MIN, the ray passes the specular region
        (its launch normal no longer on the face's side) or meets a caustic.
        dW0 : initial slope of the ray-tube width, (n_ray,): 0 for a plane
        wave, 1 / (distance to the source) for a point source, whose rays
        diverge as they arrive [Keller & Levy 1959].

        One row per (ray, face crossed): ray index, face, mid-point pm, unit
        direction t, length tau and, at the mid-point, arc length s, Fock
        parameter xi with its slope dxi, ray-tube width W with its slope dW,
        caustics crossed, normal curvature kn and S t. Also kn1, the normal
        curvature at each launch point.
        """
        s_face = np.asarray(s_face, float)
        n_ray = len(launch["face"])
        f = launch["face"].copy()
        p = launch["q"].copy()
        t = -launch["t"] if backward else launch["t"].copy()
        ray = np.arange(n_ray)
        s = np.zeros(n_ray)
        xi = np.zeros(n_ray)
        W = np.ones(n_ray)
        dW = np.zeros(n_ray) if dW0 is None or backward else np.array(dW0, float)
        cnt = np.zeros(n_ray, np.int64)
        kn1 = np.einsum("ri,rij,rj->r", t, self.S[f], t) if n_ray else np.zeros(0)
        c13 = (0.5 * k) ** (1.0 / 3.0)
        k_lo, k_hi = k / K_RHO_MAX, k / K_RHO_MIN
        if max_steps is None:
            max_steps = int(6 * math.sqrt(self.n_faces)) + 100
        out = []
        for _ in range(max_steps):
            if len(f) == 0:
                break
            Pf, n = self.P[f], self.nf[f]
            e = np.roll(Pf, -1, axis=1) - Pf
            m = np.cross(e, n[:, None, :])                                # outward, in plane
            den = np.einsum("rjk,rk->rj", m, t)
            num = np.einsum("rjk,rjk->rj", m, Pf - p[:, None, :])
            with np.errstate(divide="ignore", invalid="ignore"):
                tau_j = np.where(den > 1e-12 * np.linalg.norm(m, axis=2), np.maximum(num, 0.0) / den,
                                 np.inf)
            j = np.argmin(tau_j, axis=1)
            ar = np.arange(len(f))
            tau = tau_j[ar, j]
            St = np.einsum("rij,rj->ri", self.S[f], t)
            kn = _dot(St, t)
            good = np.isfinite(tau) & (kn > k_lo) & (kn < k_hi)
            dxi = c13 * np.maximum(kn, 0.0) ** (2.0 / 3.0)
            Kg = self.K[f]
            Wm, dWm = _jacobi(W, dW, Kg, 0.5 * tau)
            cm = cnt + (Wm * W < 0.0)
            if good.any():
                g_ = good
                out.append((ray[g_], f[g_], (p + 0.5 * tau[:, None] * t)[g_], t[g_], tau[g_],
                            (s + 0.5 * tau)[g_], (xi + 0.5 * dxi * tau)[g_], dxi[g_], Wm[g_], dWm[g_],
                            cm[g_], kn[g_], St[g_]))
            W2, dW2 = _jacobi(W, dW, Kg, tau)
            cnt = cnt + (W2 * W < 0.0)
            W, dW = W2, dW2
            tau0 = np.where(good, tau, 0.0)
            s = s + tau0
            xi = xi + dxi * tau0
            p = p + tau0[:, None] * t
            g = self.adj[f, j]
            eh = _unit(e[ar, j])
            mf = np.cross(eh, n)
            gg = np.maximum(g, 0)
            ng = self.nf[gg]
            t = _unit(_dot(t, eh)[:, None] * eh + _dot(t, mf)[:, None] * np.cross(eh, ng))
            if backward:
                sg = s_face if s_face.ndim == 1 else s_face[gg]
                cn = _dot(self.ns[gg], sg)
                side = _dot(launch["n1"][ray], self.ns[gg] - cn[:, None] * sg)
                with np.errstate(divide="ignore", invalid="ignore"):
                    xl = (0.5 * k / kn) ** (1.0 / 3.0) * cn
                keep = good & (g >= 0) & (cnt < 1) & (side > -0.2) & (xl > XI_MIN - 0.5)
            else:
                keep = good & (g >= 0) & (xi < stop_xi) & (cnt < 2)
            f, p, t, ray = g[keep], p[keep], t[keep], ray[keep]
            s, xi, W, dW, cnt = s[keep], xi[keep], W[keep], dW[keep], cnt[keep]
        names = ("ray", "face", "pm", "t", "tau", "s", "xi", "dxi", "W", "dW", "cnt", "kn", "St")
        if not out:
            empty = {nm: np.zeros((0, 3)) if nm in ("pm", "t", "St") else np.zeros(0) for nm in names}
            empty["ray"] = empty["face"] = empty["cnt"] = np.zeros(0, np.int64)
            return empty, kn1
        return {nm: np.concatenate([o[i] for o in out]) for i, nm in enumerate(names)}, kn1

    def _dir(self, s_face, face):
        """Incidence direction at the given faces."""
        s_face = np.asarray(s_face, float)
        return np.broadcast_to(s_face, (len(face), 3)) if s_face.ndim == 1 else s_face[face]

    def _far_side(self, s_face, launch, ray, face):
        """True where a ray was launched on the far side of the body from the face.

        The part of a surface normal perpendicular to the incidence direction
        points away from the body's shadow axis. A ray whose launch normal n1
        agrees with that of the face comes from the near shadow boundary; one
        whose n1 opposes it has come round the far side (over the rear pole
        of a sphere, from the opposite shadow line of a cylinder). The two
        are different waves at the same point and are summed, not averaged.
        """
        ns, sd = self.ns[face], self._dir(s_face, face)
        ref = ns - _dot(ns, sd)[:, None] * sd
        return _dot(launch["n1"][ray], ref) < 0.0

    def ray_currents(self, k, eta, launch, seg, kn1, amp_h, amp_s, s_face):
        """Creeping-ray current J (F, n_exc, 3) at the sample points, and the faces that have one.

        amp_h, amp_s : (n_ray, n_exc) complex launch amplitudes of the hard
        and soft parts, eta H . b1 and E . b1 of the incident field at the
        launch point (for a plane wave (e . n1) and (e . b1) times
        exp(-jk k . Q1)); zero for rays whose launch point does not see the
        source. Implements the ray formula of the module docstring with
        first-order extrapolation from each segment's mid-point to the
        face's sample point, family-wise averaging and the lit-side rule (on
        lit faces only rays launched on the far side count; the near ones
        are the lit form's job).
        """
        F, n_exc = self.n_faces, amp_h.shape[1]
        if len(seg["face"]) == 0:
            return np.zeros((F, n_exc, 3), complex), np.zeros(F, bool)
        fc, r, t = seg["face"], seg["ray"], seg["t"]
        nf = self.nf[fc]
        d = _dot(self.pos[fc] - seg["pm"], t)
        s_c = seg["s"] + d
        xi_c = seg["xi"] + seg["dxi"] * d
        W_c = seg["W"] + seg["dW"] * d
        cap = np.maximum(np.abs(seg["dW"]) * 2.0 / (math.pi * k), 1e-4)   # no uniform caustic correction
        D = 1.0 / np.sqrt(np.maximum(np.abs(W_c), cap))
        kn = seg["kn"]
        amp = D * (kn / kn1[r]) ** (1.0 / 6.0) * (1j) ** seg["cnt"] * np.exp(-1j * k * s_c)
        G, Fk = fock_GF(xi_c)
        m = (0.5 * k / kn) ** (1.0 / 3.0)
        b = np.cross(t, nf)
        vs = b + (-_dot(seg["St"], b) / kn)[:, None] * t                  # b + T t
        ch = amp * G / eta
        cs = amp * (-1j * Fk / m) / eta
        Jr = (amp_h[r][:, :, None] * (ch[:, None] * t)[:, None, :]
              + amp_s[r][:, :, None] * (cs[:, None] * vs)[:, None, :])    # (n_seg, n_exc, 3)
        far = self._far_side(s_face, launch, r, fc)
        fam = far.astype(np.int64) + 2 * np.minimum(seg["cnt"], 1)
        lit = _dot(self.ns[fc], self._dir(s_face, fc)) < 0.0
        use = ~lit | far
        idx = (4 * fc + fam)[use]
        w = seg["tau"][use]
        acc = np.zeros((4 * F, n_exc, 3), complex)
        wsum = np.zeros(4 * F)
        np.add.at(acc, idx, w[:, None, None] * Jr[use])
        np.add.at(wsum, idx, w)
        hit = wsum > 0.0
        acc[hit] /= wsum[hit, None, None]
        return acc.reshape(F, 4, n_exc, 3).sum(axis=1), hit.reshape(F, 4).any(axis=1)

    def lit_change(self, k, eta, launch, seg, s_face, E_f, H_f):
        """Change of the lit-side current from physical optics on the transition band.

        seg : segments of the BACKWARD rays (``trace(..., backward=True)``):
        each lit point is described in the frame of the surface ray that
        passes through it on its way to the shadow boundary (module
        docstring, lit form). E_f, H_f : the incident field at the sample
        point of every face, (F, n_exc, 3) complex; only the band is read.
        With b1 the ray's launch binormal made perpendicular to the local
        incidence direction, the hard and soft amplitudes are H . b1 and
        E . b1 of the local field, so the form holds for the field of a
        nearby source as well as for a plane wave.

        Returns (faces, dJ (n, n_exc, 3)) with dJ = w (J_fock - J_po),
        J_po = 2 n_s x H on the smooth normal and w the smoothstep of xi:
        zero at and below xi = XI_MIN on any surface. Segments of one face
        are averaged, weighted by their length.
        """
        n_exc = E_f.shape[1]
        fc, r = seg["face"], seg["ray"]
        if len(fc) == 0:
            return np.zeros(0, np.int64), np.zeros((0, n_exc, 3), complex)
        ns, nf, sd = self.ns[fc], self.nf[fc], self._dir(s_face, fc)
        cn = _dot(ns, sd)
        kn = seg["kn"]
        m = (0.5 * k / kn) ** (1.0 / 3.0)
        xi = m * cn
        use = (cn < 0.0) & (xi > XI_MIN) & ~self._far_side(s_face, launch, r, fc)
        fc, r, ns, nf, sd, cn, kn, m, xi = (a[use] for a in (fc, r, ns, nf, sd, cn, kn, m, xi))
        tf = -seg["t"][use]                                               # forward tangent
        b = np.cross(tf, nf)
        T = -_dot(-seg["St"][use], b) / kn
        b1 = launch["b1"][r]
        b1 = _unit(b1 - _dot(b1, sd)[:, None] * sd)                       # perpendicular to the local ray
        G, Fk = fock_GF(xi)
        Hb = np.einsum("sek,sk->se", H_f[fc], b1)                         # hard amplitude (n_seg, n_exc)
        Eb = np.einsum("sek,sk->se", E_f[fc], b1)                         # soft amplitude
        J_f = ((Hb * G[:, None])[:, :, None] * np.cross(ns, b1)[:, None, :]
               + (Eb * (-1j * Fk / (m * eta))[:, None])[:, :, None] * (b + T[:, None] * tf)[:, None, :])
        J_po = 2.0 * np.cross(ns[:, None, :], H_f[fc])
        dJ = smoothstep(xi)[:, None, None] * (J_f - J_po)
        w = seg["tau"][use]
        acc = np.zeros((self.n_faces, n_exc, 3), complex)
        wsum = np.zeros(self.n_faces)
        np.add.at(acc, fc, w[:, None, None] * dJ)
        np.add.at(wsum, fc, w)
        faces = np.flatnonzero(wsum > 0.0)
        return faces, acc[faces] / wsum[faces, None, None]

    def fock_parts(self, k, eta, s_face, launch, amp_h, amp_s, E_f, H_f, stop_xi, dW0=None):
        """The two changes from physical optics for one illumination.

        Returns (J_rays (F, n_exc, 3), hit (F,) bool, band (n,), dJ_band (n, n_exc, 3)):
        the creeping-ray current where rays arrive, and the lit-side change
        on the transition band. The caller adds them to the PO current it
        keeps and removes any PO current left on faces that the smooth normal
        puts in shadow.
        """
        seg, kn1 = self.trace(k, launch, stop_xi, s_face, dW0=dW0)
        J_r, hit = self.ray_currents(k, eta, launch, seg, kn1, amp_h, amp_s, s_face)
        seg_b, _ = self.trace(k, launch, 0.0, s_face, backward=True)
        band, dJ_b = self.lit_change(k, eta, launch, seg_b, s_face, E_f, H_f)
        return J_r, hit, band, dJ_b


def _jacobi(W, dW, K, h):
    """Advance W'' + K W = 0 by h with constant K (closed form; K of either sign)."""
    x = K * h * h
    r = np.sqrt(np.abs(x))
    pos = x > 1e-12
    neg = x < -1e-12
    c = np.where(pos, np.cos(r), np.where(neg, np.cosh(r), 1.0 - 0.5 * x))
    with np.errstate(divide="ignore", invalid="ignore"):
        sc = np.where(pos, np.sin(r) / r, np.where(neg, np.sinh(r) / r, 1.0 - x / 6.0))
    sn = h * sc
    return W * c + dW * sn, -K * W * sn + dW * c


# ----------------------------------------------------------------------------
# Plane-wave illumination: the change from physical optics, and its far field
# ----------------------------------------------------------------------------
def _occluded(xp, scene, origins, direction):
    """Boolean (n,): the ray from each origin along ``direction`` hits the scene (host in, host out)."""
    n = len(origins)
    if scene is None or n == 0:
        return np.zeros(n, bool)
    o = tuple(xp.f(origins[:, c]) for c in range(3))
    d = tuple(xp.f(np.full(n, float(direction[c]))) for c in range(3))
    hit = xp.ray_occluded(scene, o, d, 1e30, xp.arange(n) < n)
    return np.asarray(xp.to_numpy(xp.select(hit, 1.0, 0.0))) > 0.5


def creeping_look(xp, scene, body, r, e_pol, k, eta, threshold_db=60.0, launch_density=4.0):
    """Current change J - J_PO on the body for one plane wave: (faces, dJ (n, n_pol, 3)).

    r : unit vector towards the source (the wave travels along k = -r);
    e_pol : (n_pol, 3) unit incident polarisations. J is the Fock current of
    the module docstring; J_PO is what the PO kernels put on the same faces:
    2 n x H_inc on the face normal where the face normal sees the source and
    the shadow ray from the sample point is clear, zero elsewhere. Near
    grazing (|n . k| < GRAZING) that rule is replaced by the model's own: lit
    where the smooth normal faces the source and a ray started LIFT mesh
    edges off the surface is clear, which a convex body's own facets cannot
    block while other objects still can.
    """
    r = np.asarray(r, float)
    k_hat = -r
    e_pol = np.atleast_2d(np.asarray(e_pol, float))
    F, n_pol = body.n_faces, len(e_pol)
    la = body.launch(k_hat, body.h / launch_density)
    if len(la["face"]) == 0:
        return np.zeros(0, np.int64), np.zeros((0, n_pol, 3), complex)
    seen = ~_occluded(xp, scene, la["q"] + LIFT * body.h * la["n1"], r)
    ph1 = (np.exp(-1j * k * (la["q"] @ k_hat)) * seen)[:, None]
    ph = np.exp(-1j * k * (body.pos @ k_hat))[:, None, None]
    E_f = ph * e_pol[None]                                                  # (F, n_pol, 3)
    H_f = ph * (np.cross(k_hat, e_pol) / eta)[None]
    J_r, hit, band, dJ_b = body.fock_parts(k, eta, k_hat, la, (la["n1"] @ e_pol.T) * ph1,
                                           (la["b1"] @ e_pol.T) * ph1, E_f, H_f, xi_stop(threshold_db))
    dJ = np.zeros((F, n_pol, 3), complex)
    dJ[hit] += J_r[hit]
    # Lit side. Near grazing the body's own facets clip the kernels' shadow rays, and the flat
    # normal disagrees with the smooth one about which faces are lit. There the model decides:
    # a face is lit if its smooth normal says so and a ray lifted off the facets is clear.
    facing = (body.nf @ r) > 0.0
    cn = body.ns @ k_hat
    lit_s = cn < 0.0
    near = body.ok & (np.abs(cn) < GRAZING)
    in_band = np.zeros(F, bool)
    in_band[band] = True
    occ_k = np.zeros(F, bool)                      # the kernels' ray: from the sample point
    tk = np.flatnonzero(facing & (near | in_band))
    occ_k[tk] = _occluded(xp, scene, body.pos[tk], r)
    occ_l = np.zeros(F, bool)                      # the model's ray: lifted off the facets
    tl = np.flatnonzero(near & lit_s)
    occ_l[tl] = _occluded(xp, scene, body.pos[tl] + LIFT * body.h * body.ns[tl], r)
    po_on = facing & ~occ_k
    vis = np.where(near, lit_s & ~occ_l, po_on)
    fix = np.flatnonzero(near & (vis != po_on))    # put PO where the model is lit, remove it where not
    sign = vis[fix].astype(float) - po_on[fix].astype(float)
    dJ[fix] += sign[:, None, None] * 2.0 * np.cross(body.nf[fix][:, None, :], H_f[fix])
    dJ[band] += np.where(vis[band][:, None, None], dJ_b, 0.0)
    changed = hit.copy()
    changed[band] = True
    changed[fix] = True
    idx = np.flatnonzero(changed)
    return idx, dJ[idx]


def creeping_monostatic(xp, scene, body, r, t, p, med, threshold_db=60.0, launch_density=4.0):
    """Creeping-wave and transition-region correction S_c[look, rx, tx]; add to the PO result.

    r, t, p : (n_look, 3) unit vectors towards the radar and its V (theta)
    and H (phi) polarisations, as ``kernels.Looks``. For each look the
    current change of ``creeping_look`` is radiated back along r over all
    changed faces with no facing test (surface equivalence on the closed
    surface [AEE §7.8]):

        F_tx = sum_f (-jk / 4 pi) A_f eta (dJ - (dJ.r) r) exp(+jk r.p_f),   S = sqrt(4 pi) F_tx . e_rx

    [AEE §6.7; Knott et al.], in the (H = phi, V = theta) BSA basis of
    ``kernels._project_S`` [Lee & Pottier 2009]. Host, float64.
    """
    k = float(med.k_value)
    eta = complex(med.eta_c)
    r, t, p = (np.atleast_2d(np.asarray(a, float)) for a in (r, t, p))
    S = np.zeros((len(r), 2, 2), complex)
    if not body.ok.any():
        return S
    c = math.sqrt(4.0 * math.pi)
    for i in range(len(r)):
        idx, dJ = creeping_look(xp, scene, body, r[i], np.stack([p[i], t[i]]), k, eta,
                                threshold_db, launch_density)
        if len(idx) == 0:
            continue
        coef = (-1j * k / (4.0 * math.pi)) * body.area[idx] * np.exp(1j * k * (body.pos[idx] @ r[i]))
        Jp = dJ - (dJ @ r[i])[:, :, None] * r[i]
        Fv = eta * np.einsum("f,fpk->pk", coef, Jp)                       # (tx, 3)
        S[i, 0, :] = c * (Fv @ p[i])
        S[i, 1, :] = c * (Fv @ t[i])
    return S


# ----------------------------------------------------------------------------
# Illumination by the field of a source
# ----------------------------------------------------------------------------
def poynting_directions(E, H):
    """Unit direction of Re(E x H*) per row, (n, 3); zero where the field vanishes [AEE ch. 1]."""
    S = np.real(np.cross(E, np.conj(H)))
    n = np.linalg.norm(S, axis=1, keepdims=True)
    return np.where(n > 0.0, S / np.maximum(n, 1e-300), 0.0)


def fock_current(body, k, eta, s_face, launch, E_launch, H_launch, E_f, H_f, source_point=None,
                 threshold_db=60.0):
    """Fock current J (F, 3) on the convex PEC faces of the body for the incident field of a source.

    The inputs describe one illumination (one excitation at one frequency):

    s_face          direction of travel of the incident field at every face, (F, 3), from
                    its Poynting vector in free space (``poynting_directions``);
    launch          ``body.launch(s_face, spacing)``;
    E_launch, H_launch   the incident field at the launch points, (n_ray, 3), zero where the
                    source is hidden;
    E_f, H_f        the incident field at the face sample points, (F, 3), zero where the
                    source is hidden (shadow rays lifted off the facets, as ``creeping_look``);
    source_point    (3,) effective position of the source, or None for a plane wave.

    J = 2 n x H on the faces the smooth normal turns towards the wave, plus
    the lit-side Fock change on the transition band, plus the creeping rays.
    The launch amplitudes are eta H . b1 (hard) and E . b1 (soft) of the
    actual field, which carry its phase, amplitude and polarisation. The
    rays of a source at distance d from the launch point diverge on arrival,
    which enters the Jacobi equation as W'(0) = 1/d [Keller & Levy 1959];
    for an extended aperture the current-weighted centre of the aperture
    stands in for the source point.
    """
    lit_s = body.ok & (_dot(body.ns, s_face) < 0.0)
    J = np.where(lit_s[:, None], 2.0 * np.cross(body.nf, H_f), 0.0).astype(complex)
    if len(launch["face"]) == 0:
        return J
    b1 = launch["b1"]
    amp_h = eta * _dot(H_launch, b1)[:, None]
    amp_s = _dot(E_launch, b1)[:, None]
    dW0 = None
    if source_point is not None:
        dW0 = 1.0 / np.maximum(np.linalg.norm(launch["q"] - np.asarray(source_point, float), axis=1), 1e-9)
    J_r, hit, band, dJ_b = body.fock_parts(k, eta, s_face, launch, amp_h, amp_s, E_f[:, None, :],
                                           H_f[:, None, :], xi_stop(threshold_db), dW0)
    J[hit] += J_r[hit, 0]
    J[band] += dJ_b[:, 0]
    return J
