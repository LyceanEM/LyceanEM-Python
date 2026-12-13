"""
Equivalent edge currents (EEC): physics, wedge geometry and fused kernels.

Physical optics (PO) integrates the uniform current J = 2 n x H_inc up to the
edge of every lit face. The true current near an edge also has a non-uniform
("fringe") part, and PO alone gets the edge-diffracted field wrong: wrong
polarisation dependence, wrong nulls and sidelobes, nothing into the shadow
of the edge. The physical theory of diffraction adds the field of the fringe
current [Ufimtsev 2014]. This module provides it as equivalent edge currents
placed along the edges [Michaeli 1984; Michaeli 1986a], so

    field = (PO surface integral, kernels.py) + (fringe field of the edges, here)

with no double counting: the fringe current is exact minus PO by construction.

Reference keys are listed in full in REFERENCES.md.

What is here
------------
* ``fringe_coefficients``: the two polarisation-independent functions P_s,
  P_h of one wedge face (the backbone of every edge kernel).
* ``fringe_moment``: the fringe current moment per unit edge length V (a
  complex 3-vector in the faces' planes) for given incidence, incident fields
  and observation direction. Its transverse part is what radiates.
* ``fringe_edge_currents`` / ``michaeli_currents``: the same as Michaeli's
  pair of equivalent edge currents (I electric, M magnetic, along the edge).
* ``edges_from_mesh`` / ``Edges``: wedge extraction from a triangle mesh (open
  boundaries as half-planes, sharp convex creases as wedges) and the device
  arrays.
* ``edge_monostatic``: plane-wave monostatic edge term S_edge[look, rx, tx],
  one kernel; add it to ``kernels.plane_wave_monostatic``.
* ``edge_incidence``: incidence data at the edges from fields computed by
  ``kernels.hop`` (any source: aperture, array element, every frequency of a
  sweep).
* ``edge_hop`` / ``edge_far_field``: the fringe field at observer points
  (exact distances, ray tests, batch tiles, long-path frames) and in far-field
  directions, one kernel each.

Derivation of the fringe current moment
---------------------------------------
Canonical problem: a perfectly conducting wedge with straight edge along t,
exterior angle N pi (1 < N <= 2; N = 2 is a half-plane), lit by a plane wave
travelling along s' with E_t = E . t, H_t = H . t at the edge. Each face is
described in its own right-handed frame (x_f, n_f, t_f = x_f x n_f): x_f lies
in the face pointing away from the edge, n_f is the outward normal, and the
exterior is 0 < phi < N pi measured from x_f towards n_f. With
cos(beta') = s'.t_f and the source direction at azimuth phi' in that frame,
the E_z (soft) and H_z (hard) problems separate, with transverse wavenumber
k_t = k sin(beta') [AEE §13.3; Keller 1962; KP 1974].

Michaeli's incremental strip runs from the edge along the "ray coordinate" of
the diffracted ray that grazes the face, d = sin(beta') x_f + cos(beta') t_f
[Michaeli 1986a]. The fringe moment of face f is the strip integral of
(exact - PO) current,

    V_f = int_0^inf [J_exact - J_PO](x) exp(j k_t mu x) dx,
    mu  = (s.d - cos^2 beta') / sin^2 beta'   (cos alpha = mu in Michaeli's notation),

with the observation direction s entering only through mu. Writing the exact
face current with the Sommerfeld-Macdonald integral of the wedge field and
doing the x integral first leaves a meromorphic integrand whose only captured
poles are at cos w = -mu [Sommerfeld 1896; AEE §13.3]. The result, derived
for this module and checked numerically (see Validation), is

    V_f = V_x x_f + V_z t_f
    V_x = (j / (k sin b')) H_t P_h
    V_z = (j / (k sin^2 b')) [ E_t P_s / eta
                               + cos b' H_t (mu P_h - 2/N + 2 U) ]
    P_s = 2 [G(x - phi') - G(x + phi')]
    P_h = 2 [G(x - phi') + G(x + phi')] / sin x
    G(y) = cot(y / 2N) / 2N - U cot(y / 2) / 2,     cos x = -mu,

with x = pi - alpha and U = 1 when the face is lit (the PO term; 0 in its
shadow). U and the PO current use exactly the lit test of the surface kernels,
n_f . (-s') > 0, so the fringe is the complement of what kernels.py
integrates. The term -2/N + 2U comes from the oblique coupling of H_z into
J_z; its -2/N part cancels between the two faces of a wedge.

Relation to Michaeli's papers (x = pi - alpha in his notation). With U = 0
(total current) and his 1984 strip variable mu_1 = sin b cos phi / sin b'
= s.x_f / sin b' [Michaeli 1984, eqs. (25), (30)], which belongs to a strip
normal to the edge, in place of mu, these moments give through
``michaeli_currents`` exactly his total-current EECs for arbitrary aspects
[Michaeli 1984, eq. (31)], including the H_t term of the electric current
off the Keller cone (tested to 1e-11). The two strip variables agree on the
Keller cone. The U terms are the PO edge contributions
sin phi' / (cos alpha + cos phi'): subtracting them cancels the infinity of
the 1984 currents at the shadow and reflection boundaries, and the ray
coordinate confines the remaining one to the grazing direction s = d
[Michaeli 1986a]. For mu < -1 (x = j t) P_s and P_h stay real.

Radiation. A moment V dl at the edge point radiates, in the far zone of the
element (k R >> 1, the only regime where EECs are defined),

    E = -gamma eta G (V - (V.R)R) dl,   H = -gamma G (R x V) dl,
    G = exp(-gamma R) / (4 pi R)

[AEE §6.6-6.7]. Its transverse part equals the field of Michaeli's line
currents I t and M t with I = (V.t - cos b (s.V)) / sin^2 b and
M = -eta V.(s x t) / sin^2 b [Michaeli 1984, eqs. (1), (11)-(13)]. The
kernels radiate V directly, which needs no 1/sin b at observation along the
edge and gives the same field everywhere else.

Singularities. The radiated fringe field is finite for every incidence and
observation except observation along the continuation of a glancing incident
ray (the Ufimtsev singularity) [Michaeli 1986a]. The moment components grow
as (1 - mu)^(-1/2) when s approaches d while their transverse combination
stays finite; mu is capped at 1 - 1e-6 there.

Float32 accuracy. The removable singularities (mu -> -cos phi' on a lit face,
and mu -> -1, a whole cone of directions) would cost digits if evaluated as
written. ``fringe_coefficients`` evaluates P_s, P_h in real arithmetic in one
of three algebraically identical forms, chosen per element:
  A. product form, sin^2 A - sin^2 B = sin(A + B) sin(A - B): no cancellation
     at mu -> -1 or for any shadowed face;
  B. lit face, |x - phi'| < 0.5: the cancelling pair cot(y/2N)/2N - cot(y/2)/2
     by its Laurent series with Bernoulli coefficients [DLMF 4.19.6, §24.2];
  C. lit face, phi' + |x| < 1.5: binomial expansion of the same series in
     x^2 (real for both real and imaginary x).

Edge geometry. ``edges_from_mesh`` takes every boundary edge (one triangle)
as a half-plane (N = 2) and every interior edge whose faces turn by more than
``min_turn_deg`` as a convex wedge (1 < N < 2); see ``topology.edge_table``.
Concave creases (N < 1) are not modelled: iterative PO already carries the
reflections between their faces. Smooth facetted surfaces fall below the turn
threshold and correctly get no edges. Only edges whose faces are all perfect
conductors are kept (``face_ok``). Each edge is split into segments of length
<= ``max_length`` with one sample at each midpoint (midpoint rule, error
O(h^2), like the surface samples [Dunavant 1985]).

Validation (tests/validate_edges.py; summary in :doc:`/theory/edges`)
---------------------------------------------------------------------
Closed form against the exact half-plane fringe current (Sommerfeld solution
in Faddeeva form [DLMF 7.2.3]) integrated along the ray coordinate; Keller's
wedge coefficient minus the PO edge coefficient on the Keller cone [Keller
1962; KP 1974]; Michaeli's printed eq. (31) [Michaeli 1984]; a 3-wavelength
strip and a 3 x 10 wavelength plate against an independent 2-D moment method
[Peterson et al. 1998]; float32 against float64 at the switches.

Limits
------
* First order: incident -> edge -> observer. Edge-to-edge (multiple)
  diffraction is not included; it matters for H parallel to the edge at
  oblique incidence. Edge -> surface -> observer paths are not added either.
* PEC wedges; impedance wedges (Maliuzhinets [AEE ch. 14]) are future work.
* Convex wedges and half-planes; no concave creases, no corner (vertex)
  diffraction. Curved edges are approximated by straight segments (radius of
  curvature >> lambda).
* The field is capped near the Ufimtsev singularity and near incidence along
  the edge (sin b' >= SB_MIN).

Cost. Per (edge sample, observer, batch) about 6 times a surface pair of
``kernels.hop``; edge samples scale with perimeter, not area.

Conventions as physics.py: exp(+j w t), complex vectors as 3-tuples, real
x complex through ``rmul``.
"""
import math
import warnings
from fractions import Fraction

import numpy as np

from . import kernels as K
from . import physics as P
from . import topology as T

TWO_PI = 2.0 * math.pi
MU_MAX = 1.0 - 1e-6        # cap at the grazing (s = d) direction, see module docstring
SB_MIN = 1e-3              # floor on sin(beta'): incidence within 0.06 deg of the edge
LIFT = 1e-4                # m: edge samples are lifted this far along the exterior bisector
_TINY = 1e-30
_N_SERIES = 8              # terms of the Laurent-series forms B and C


# ----------------------------------------------------------------------------
# Series coefficients (exact, at import)
# ----------------------------------------------------------------------------
def _bernoulli_even(n_terms):
    """|B_2|, |B_4|, ... |B_2n| as Fractions (Akiyama-Tanigawa algorithm) [DLMF §24.2]."""
    out, m_max = [], 2 * n_terms
    a = [Fraction(0)] * (m_max + 1)
    for m in range(m_max + 1):
        a[m] = Fraction(1, m + 1)
        for j in range(m, 0, -1):
            a[j - 1] = j * (a[j - 1] - a[j])
        if m >= 2 and m % 2 == 0:
            out.append(abs(a[0]))
    return out


# g(y) = cot(y/2N)/2N - cot(y/2)/2 = sum_k c_k y^(2k-1), c_k = |B_2k| / (2k)! (1 - N^-2k)
# [DLMF 4.19.6; DLMF §24.2]; converges for |y| < 2 pi.
_C_BASE = [float(b / math.factorial(2 * k)) for k, b in enumerate(_bernoulli_even(_N_SERIES), 1)]


def _series_coeffs(xp, N):
    """c_k(N) for k = 1.._N_SERIES (backend arrays)."""
    r = xp.rcp(N * N)
    rk, out = r, []
    for base in _C_BASE:
        out.append((1.0 - rk) * base)
        rk = rk * r
    return out


def _g_series(c, y):
    """g(y) = sum_k c_k y^(2k-1) by Horner in y^2 (real y)."""
    y2 = y * y
    acc = c[-1]
    for ck in reversed(c[:-1]):
        acc = acc * y2 + ck
    return acc * y


def _even_odd_series(c, X, phip):
    """E, O with g(phi'+x) + g(phi'-x) = 2E and (g(phi'+x) - g(phi'-x)) / x = 2O, X = x^2.

    Binomial expansion of each term of the series: real for real x and for
    imaginary x (X < 0), and free of cancellation as x -> 0.
    """
    n = len(c)
    Xp = [1.0]
    for _ in range(n - 1):
        Xp.append(Xp[-1] * X)
    Pp = [1.0]
    for _ in range(2 * n - 1):
        Pp.append(Pp[-1] * phip)
    E = O = 0.0
    for k in range(1, n + 1):
        m = 2 * k - 1
        e = o = 0.0
        for j in range(0, m + 1):
            term = float(math.comb(m, j)) * Pp[m - j]
            if j % 2 == 0:
                e = e + term * Xp[j // 2]
            else:
                o = o + term * Xp[(j - 1) // 2]
        E = E + c[k - 1] * e
        O = O + c[k - 1] * o
    return E, O


def _sinc(xp, z):
    """sin(z)/z, with its Taylor series for |z| < 0.1."""
    z2 = z * z
    small = xp.abs(z) < 0.1
    s, _ = xp.sincos(z)
    big = s * xp.rcp(xp.select(small, 1.0, z))
    ser = 1.0 - z2 * (1.0 / 6.0 - z2 * (1.0 / 120.0 - z2 * (1.0 / 5040.0)))
    return xp.select(small, ser, big)


def _sinhc(xp, z):
    """sinh(z)/z, with its Taylor series for |z| < 0.1 (no exp cancellation)."""
    z2 = z * z
    small = xp.abs(z) < 0.1
    ez = xp.exp(z)
    big = (ez - xp.rcp(ez)) * 0.5 * xp.rcp(xp.select(small, 1.0, z))
    ser = 1.0 + z2 * (1.0 / 6.0 + z2 * (1.0 / 120.0 + z2 * (1.0 / 5040.0)))
    return xp.select(small, ser, big)


def _guard(xp, d):
    """Keep a denominator away from 0 (only reached where another form is selected)."""
    return xp.select(xp.abs(d) < _TINY, _TINY, d)


# ----------------------------------------------------------------------------
# The fringe functions of one wedge face
# ----------------------------------------------------------------------------
def fringe_coefficients(xp, N, phip, lit, mu):
    """P_s, P_h of one face: real, polarisation independent (see the module docstring).

    N    : exterior wedge angle / pi (1 < N <= 2), per element
    phip : incidence azimuth phi' in the face frame, radians in [0, N pi]
    lit  : boolean, face lit (n_f . (-s') > 0): subtracts the PO edge term
    mu   : cos(alpha) = (s.d - cos^2 b') / sin^2 b' (capped at MU_MAX here)

    With cos x = -mu (x = pi - alpha in [0, pi], or x = j t for mu < -1),
        P_s = 2 [G(x - phi') - G(x + phi')],
        P_h = 2 [G(x - phi') + G(x + phi')] / sin x,
        G(y) = cot(y/2N)/2N - U cot(y/2)/2.
    These are the residues at cos w = -mu of the Sommerfeld-Macdonald
    representation of the face current [Sommerfeld 1896; AEE §13.3], minus
    the PO edge term for a lit face [Michaeli 1986a; Ufimtsev 2014].

    Evaluation (all forms algebraically identical, see module docstring):
    A (default) with a = 1/2N, D_a = sin^2(a phi') - sin^2(a x):
        P_s = -2 [a sin(2a phi')/D_N - U (sin phi'/2)/D_1]
        P_h = -2 [a (sin(2a x)/sin x)/D_N - U (1/2)/D_1],  D_1 = -(cos phi' + mu)/2
      exact at mu -> -1 and for shadowed faces.
    B (lit, real x, |x - phi'| < 0.5): G(x - phi') by its Laurent series
      [DLMF 4.19.6], G(x + phi') directly.
    C (lit, phi' + |x| < 1.5): both by the binomially expanded series in x^2.
    """
    mu = xp.select(mu > MU_MAX, MU_MAX, mu)
    litf = xp.select(lit, 1.0, 0.0)
    aN = 0.5 * xp.rcp(N)
    cplx = mu < -1.0

    # x for mu in [-1, 1]: real, in [0, pi]
    sx = xp.sqrt(xp.maximum((1.0 - mu) * (1.0 + mu), 0.0))
    x = xp.atan2(sx, -mu)
    # x = j t for mu < -1: t = acosh(-mu), series near mu = -1 (no log(1 + small) loss)
    eps = xp.maximum(-1.0 - mu, 0.0)
    t_log = xp.log(xp.maximum(-mu + xp.sqrt(xp.maximum(mu * mu - 1.0, 0.0)), 1.0))
    t_ser = xp.sqrt(2.0 * eps) * (1.0 - eps * (1.0 / 12.0 - eps * (3.0 / 160.0 - eps * (5.0 / 896.0))))
    t = xp.select(cplx, xp.select(eps < 1e-2, t_ser, t_log), 0.0)
    x = xp.select(cplx, 0.0, x)

    # real functions of x valid on both branches
    X = xp.select(cplx, -t * t, x * x)                           # x^2
    sinc_x = xp.select(cplx, _sinhc(xp, t), _sinc(xp, x))        # sin(x)/x
    sa, _ = xp.sincos(aN * x)
    sha = aN * t * _sinhc(xp, aN * t)                            # sinh(a t)
    S_N = xp.select(cplx, -sha * sha, sa * sa)                   # sin^2(a x)
    R_N = 2.0 * aN * xp.select(cplx, _sinhc(xp, 2.0 * aN * t), _sinc(xp, 2.0 * aN * x)) \
        * xp.rcp(sinc_x)                                         # sin(2 a x) / sin(x)

    # form A: product form
    sp, cp = xp.sincos(aN * phip)
    s1, c1 = xp.sincos(phip)
    D_N = _guard(xp, sp * sp - S_N)
    D_1 = _guard(xp, -0.5 * (c1 + mu))
    iDN, iD1 = xp.rcp(D_N), xp.rcp(D_1)
    Ps_A = -2.0 * (aN * 2.0 * sp * cp * iDN - litf * 0.5 * s1 * iD1)
    Ph_A = -2.0 * (aN * R_N * iDN - litf * 0.5 * iD1)

    # form B: lit, real x near phi'
    c = _series_coeffs(xp, N)
    g_d = _g_series(c, x - phip)                                 # G(x - phi') (lit)
    wp = phip + x
    sw, cw = xp.sincos(aN * wp)
    sh, ch = xp.sincos(0.5 * wp)
    Gp = aN * cw * xp.rcp(_guard(xp, sw)) - 0.5 * ch * xp.rcp(_guard(xp, sh))
    Ps_B = 2.0 * (g_d - Gp)
    Ph_B = 2.0 * (g_d + Gp) * xp.rcp(_guard(xp, sx))

    # form C: lit, phi' and |x| small
    E, O = _even_odd_series(c, X, phip)
    Ps_C = -4.0 * E
    Ph_C = 4.0 * O * xp.rcp(sinc_x)

    absx = xp.select(cplx, t, x)
    use_C = lit & (phip + absx < 1.5)
    use_B = lit & ~use_C & ~cplx & (xp.abs(x - phip) < 0.5)
    Ps = xp.select(use_C, Ps_C, xp.select(use_B, Ps_B, Ps_A))
    Ph = xp.select(use_C, Ph_C, xp.select(use_B, Ph_B, Ph_A))
    return Ps, Ph


def _face_geometry(xp, k_hat, t_f, x_f, n_f):
    """lit, phi', cos b', sin b' of one face for incidence along k_hat (= s').

    phi' is the azimuth of the source direction -s' in the face frame, from
    x_f towards n_f, in [0, 2 pi). The lit test n_f . (-s') > 0 is the one the
    PO surface kernels use [AEE §7.11], so the subtracted PO term matches
    what kernels.py integrates. sin b' is floored at SB_MIN.
    """
    r_in = (-k_hat[0], -k_hat[1], -k_hat[2])
    yn = P.dot(r_in, n_f)
    lit = yn > 0.0
    cb = P.dot(k_hat, t_f)
    sb = xp.sqrt(xp.maximum(1.0 - cb * cb, SB_MIN * SB_MIN))
    phip = xp.atan2(yn, P.dot(r_in, x_f))
    phip = xp.select(phip < 0.0, phip + TWO_PI, phip)
    return lit, phip, cb, sb


def _face_incidence(xp, k_hat, E, H, t_f, x_f, n_f):
    """``_face_geometry`` plus the edge-parallel incident fields E_t = E . t_f, H_t = H . t_f."""
    lit, phip, cb, sb = _face_geometry(xp, k_hat, t_f, x_f, n_f)
    return lit, phip, cb, sb, P.cdot_r(xp, E, t_f), P.cdot_r(xp, H, t_f)


def _mu_from(xp, s_x, s_t, cb, sb):
    """mu = (s.d - cos^2 b') / sin^2 b', s.d = sin b' s.x_f + cos b' s.t_f, capped at MU_MAX."""
    mu = (sb * s_x + cb * s_t - cb * cb) * xp.rcp(sb * sb)
    return xp.select(mu > MU_MAX, MU_MAX, mu)


def _face_mu(xp, s, t_f, x_f, cb, sb):
    """mu of one face for observation s, d = sin b' x_f + cos b' t_f [Michaeli 1986a]."""
    return _mu_from(xp, P.dot(s, x_f), P.dot(s, t_f), cb, sb)


def _face_moment(xp, Ps, Ph, mu, cb, sb, N, lit, Et, Ht, t_f, x_f, med):
    """V_f = V_x x_f + V_z t_f from P_s, P_h (module docstring), complex 3-vector.

    j/k is written -1/gamma so a lossy background continues analytically
    (gamma = jk when lossless) [AEE §4.3].
    """
    inv_sb = xp.rcp(sb)
    c1 = P.rmul(xp, -med.inv_gamma, inv_sb)                       # j / (k sin b')
    c2 = P.rmul(xp, c1, inv_sb)                                    # j / (k sin^2 b')
    litf = xp.select(lit, 1.0, 0.0)
    Vx = c1 * P.rmul(xp, Ht, Ph)
    hz = cb * (mu * Ph - 2.0 * xp.rcp(N) + 2.0 * litf)
    Vz = c2 * (P.rmul(xp, Et * med.inv_eta, Ps) + P.rmul(xp, Ht, hz))
    return tuple(P.rmul(xp, Vx, x_f[k]) + P.rmul(xp, Vz, t_f[k]) for k in range(3))


def _wedge_visible(s, na, nb):
    """Direction s leaves the edge into the exterior (not into the wedge behind both faces)."""
    return ~((P.dot(s, na) < 0.0) & (P.dot(s, nb) < 0.0))


def fringe_moment(xp, wedge, k_hat, E, H, s, med):
    """Fringe current moment per unit edge length V (complex 3-vector, A), both faces.

    wedge : (t, xa, na, xb, nb, N) with t = xa x na the edge tangent, xa / xb the
            in-face directions away from the edge, na / nb the outward normals
            (so xb x nb = -t) and N the exterior angle / pi
    k_hat : incidence direction s' (unit); E, H : incident fields at the edge point
    s     : observation direction (unit)

    V = V_A + V_B, each the Michaeli ray-coordinate strip integral of the
    canonical fringe current of one face (module docstring) [Michaeli 1986a;
    Ufimtsev 2014]. Zero if neither face is lit (incidence from inside the
    wedge: the edge is in its own shadow) or if s points into the wedge.
    The far field of the edge element is -gamma eta G (V - (V.s)s) dl.
    """
    t, xa, na, xb, nb, N = wedge
    tb = (-t[0], -t[1], -t[2])
    out = None
    any_lit = None
    for t_f, x_f, n_f in ((t, xa, na), (tb, xb, nb)):
        lit, phip, cb, sb, Et, Ht = _face_incidence(xp, k_hat, E, H, t_f, x_f, n_f)
        mu = _face_mu(xp, s, t_f, x_f, cb, sb)
        Ps, Ph = fringe_coefficients(xp, N, phip, lit, mu)
        V = _face_moment(xp, Ps, Ph, mu, cb, sb, N, lit, Et, Ht, t_f, x_f, med)
        out = V if out is None else tuple(a + b for a, b in zip(out, V))
        any_lit = lit if any_lit is None else any_lit | lit
    keep = any_lit & _wedge_visible(s, na, nb)
    zero = xp.czero()
    return tuple(xp.select(keep, c, zero) for c in out)


def michaeli_currents(xp, V, t, s, med):
    """Michaeli's equivalent edge currents (I, M) along t that radiate like the moment V.

    Projecting eta s x (s x V) = eta I s x (s x t) + M s x t [Michaeli 1984,
    eq. (11), with V for his K] onto the two transverse directions gives his
    eq. (13),
        I = (V.t - cos b (s.V)) / sin^2 b,   M = -eta V.(s x t) / sin^2 b,
    cos b = s.t; the EEC field is E = jk G [eta I s x (s x t) + M s x t] dl
    [Michaeli 1984, eq. (1); AEE §6.7]. Singular (as any line current) for s
    along t.
    """
    cb = P.dot(s, t)
    inv = xp.rcp(xp.maximum(1.0 - cb * cb, _TINY))
    Vt = P.cdot_r(xp, V, t)
    Vs = P.cdot_r(xp, V, s)
    I = P.rmul(xp, Vt - P.rmul(xp, Vs, cb), inv)                  # noqa: E741
    M = P.rmul(xp, -med.eta * P.cdot_r(xp, V, P.cross(s, t)), inv)
    return I, M


def fringe_edge_currents(xp, wedge, k_hat, E, H, s, med):
    """Michaeli fringe EECs (I [A], M [V]) for one observation direction.

    ``fringe_moment`` followed by ``michaeli_currents``. These are the fringe
    (PTD) equivalent edge currents of [Michaeli 1986a]: added to the PO
    surface integral they give the PTD field [Ufimtsev 2014; Knott 1985 for
    the equivalence with Mitzner's ILDC, Mitzner 1974].
    """
    return michaeli_currents(xp, fringe_moment(xp, wedge, k_hat, E, H, s, med), wedge[0], s, med)


# ----------------------------------------------------------------------------
# Wedge geometry (host) and device arrays
# ----------------------------------------------------------------------------
_COLS = ("pos", "t", "xa", "na", "xb", "nb", "N", "length", "bisector")


def edges_from_mesh(vertices, faces, max_length, min_turn_deg=20.0, weld_tol=1e-9, face_ok=None):
    """Wedge edges of a triangle mesh, split into midpoint samples (host, float64).

    Boundary edges (one triangle) become half-planes, N = 2. Interior edges
    shared by two consistently oriented triangles become wedges with exterior
    angle N pi when 1 + min_turn_deg/180 <= N (convex, sharp). Concave
    creases, nearly flat edges, edges with inconsistent orientation and
    non-manifold edges are skipped and counted (``topology.edge_table``).
    Coincident vertices (within weld_tol x the mesh size) are merged first,
    so meshes concatenated part by part share their seams.

    face_ok : optional boolean (F,), e.g. "this triangle is a perfect
        conductor". An edge is kept only if every triangle on it qualifies:
        the canonical wedge here is PEC on both faces.

    Returns a dict of arrays (one row per sample): pos (on the edge), t, xa,
    na, xb, nb (unit vectors, see ``fringe_moment``), N, length (quadrature
    weight), bisector (direction phi = N pi / 2, into the exterior), plus
    'stats'. Vectorised: no Python loop over edges.
    """
    tab = T.edge_table(vertices, faces, min_turn_deg, weld_tol)
    v = tab["v"]
    keep = (tab["kind"] == T.BOUNDARY) | (tab["kind"] == T.WEDGE)
    stats = dict(tab["stats"])
    if face_ok is not None:
        ok = np.asarray(face_ok, bool)
        f0 = tab["face_of"][tab["he"][:, 0]]
        f1 = tab["face_of"][np.maximum(tab["he"][:, 1], 0)]
        good = ok[f0] & np.where(tab["he"][:, 1] >= 0, ok[f1], True)
        stats["not_pec"] = int(np.sum(keep & ~good))
        keep &= good
    if stats["inconsistent"] or stats["nonmanifold"]:
        warnings.warn(f"edge extraction skipped {stats['inconsistent']} inconsistently oriented and "
                      f"{stats['nonmanifold']} non-manifold mesh edges", stacklevel=2)
    idx = np.flatnonzero(keep)
    stats["kept"] = len(idx)
    if len(idx) == 0:
        z = np.zeros((0, 3))
        return dict(pos=z, t=z, xa=z, na=z, xb=z, nb=z, N=np.zeros(0), length=np.zeros(0),
                    bisector=z, stats=stats)
    pa, pb = v[tab["a"][idx]], v[tab["b"][idx]]
    L = np.linalg.norm(pb - pa, axis=1)
    n_seg = np.maximum(1, np.ceil(L / max_length - 1e-9).astype(np.int64))
    rep = np.repeat(np.arange(len(idx)), n_seg)
    first = np.cumsum(n_seg) - n_seg
    frac = (np.arange(len(rep)) - first[rep] + 0.5) / n_seg[rep]
    e = idx[rep]
    N = tab["N"][e]
    xa, na = tab["xa"][e], tab["na"][e]
    bis = np.cos(N * np.pi / 2)[:, None] * xa + np.sin(N * np.pi / 2)[:, None] * na
    return dict(pos=pa[rep] + frac[:, None] * (pb - pa)[rep], t=tab["t"][e], xa=xa, na=na,
                xb=tab["xb"][e], nb=tab["nb"][e], N=N, length=(L / n_seg)[rep], bisector=bis,
                stats=stats)


def subset(host, lo, hi):
    """Rows [lo, hi) of an ``edges_from_mesh`` result."""
    out = {k: host[k][lo:hi] for k in _COLS}
    out["stats"] = host.get("stats", {})
    return out


class Edges:
    """Edge samples and their wedge frames, resident on the device.

    ``samples`` is a ``kernels.SampleSet`` whose positions are the edge points
    lifted by ``lift`` along the exterior bisector, normals are the bisector,
    weights are the segment lengths and facing is off. The lifted points are
    ray origins and observation points for ``kernels.hop`` (so shadow rays do
    not graze the edge's own faces [PBRT ch. 6]); phase uses the exact edge
    point, position - lift * bisector. Frames and sub-blocks work as for any
    SampleSet (origin, block), so edges join long-path hops unchanged.
    """

    def __init__(self, xp, host, lift=LIFT, origin=None, block=None):
        self.n = len(host["N"])
        self.lift = float(lift)
        pos = host["pos"] + self.lift * host["bisector"]
        self.samples = K.SampleSet(xp, pos, host["bisector"], host["length"], self.n,
                                   facing=False, origin=origin, block=block)
        up = lambda a: tuple(xp.f(a[:, k]) for k in range(3))    # noqa: E731
        self.t, self.xa, self.na = up(host["t"]), up(host["xa"]), up(host["na"])
        self.xb, self.nb = up(host["xb"]), up(host["nb"])
        self.N = xp.f(host["N"])

    def wedge(self, xp, i, active=True):
        """Gathered (t, xa, na, xb, nb, N) of samples i (N >= 1 also in masked-off lanes, which gather 0)."""
        g3 = lambda a: K.gather3(xp, a, i, active)              # noqa: E731
        return (g3(self.t), g3(self.xa), g3(self.na), g3(self.xb), g3(self.nb),
                xp.maximum(xp.gather_f(self.N, i, active), 1.0))


# ----------------------------------------------------------------------------
# Plane-wave monostatic edge term
# ----------------------------------------------------------------------------
def edge_monostatic(xp, scene, edges, looks, med, n_split=None):
    """Fringe term S_edge[look, rx, tx] for unit plane waves; add to ``kernels.plane_wave_monostatic``.

    One kernel. Each lane handles one look (and a share of the edges when the
    loop is split) and both transmit polarisations: the shadow ray, mu, the
    fringe functions P_s, P_h and the face frames are computed once per
    (look, edge sample) and serve both polarisations; only E_t, H_t differ.

    Physics: plane wave from r (s' = -r) [AEE §4.2]; an edge sample
    contributes if one of its faces is lit and its shadow ray towards the
    radar is clear (lit-region rule of the PO kernels [AEE §7.11]); the fringe
    moment for s = r (``fringe_moment``) radiates by the far-zone integral
    with weight = segment length [AEE §6.7]; S as ``kernels._project_S``
    (BSA, sqrt(4 pi) F . e_rx) [Knott et al.; Lee & Pottier 2009]. PEC only.
    """
    n_look, n_e = looks.n, edges.n
    if n_e == 0:
        return np.zeros((n_look, 2, 2), complex)
    if n_split is None:
        n_split = K.choose_split(xp, n_look, n_e)
    lane = xp.arange(n_look * n_split)
    look = lane // n_split
    s0 = lane - look * n_split
    r, t_l, p_l = K._look_frame(xp, looks, look)
    k_hat = (-r[0], -r[1], -r[2])
    zero = xp.czero()
    S = edges.samples
    lift = edges.lift

    def cond(i, *acc):
        return i < n_e

    def body(i, *acc):
        active = i < n_e
        pl = K.gather3(xp, S.pos, i, active)
        bis = K.gather3(xp, S.nrm, i, active)
        w = xp.gather_f(S.w, i, active)
        pe = tuple(pl[k] - bis[k] * lift for k in range(3))
        t, xa, na, xb, nb, N = edges.wedge(xp, i, active)
        tb = (-t[0], -t[1], -t[2])
        faces = ((t, xa, na), (tb, xb, nb))
        geo, lits = [], []                                  # shared by both polarisations
        for t_f, x_f, n_f in faces:
            lit, phip, cb, sb = _face_geometry(xp, k_hat, t_f, x_f, n_f)
            mu = _face_mu(xp, r, t_f, x_f, cb, sb)
            Ps, Ph = fringe_coefficients(xp, N, phip, lit, mu)
            geo.append((Ps, Ph, mu, cb, sb, lit))
            lits.append(lit)
        cand = active & (lits[0] | lits[1])
        vis = cand if scene is None else cand & ~xp.ray_occluded(scene, pl, r, K.BIG, cand)
        new = []
        for tx, e in enumerate((p_l, t_l)):                        # H then V, same ray
            E, H = P.plane_wave(xp, pe, k_hat, e, med)
            V = None
            for (t_f, x_f, _), (Ps, Ph, mu, cb, sb, lit) in zip(faces, geo):
                Vf = _face_moment(xp, Ps, Ph, mu, cb, sb, N, lit, P.cdot_r(xp, E, t_f),
                                  P.cdot_r(xp, H, t_f), t_f, x_f, med)
                V = Vf if V is None else tuple(a + b for a, b in zip(V, Vf))
            dF = P.far_field_term(xp, r, pe, V, None, w, med)
            new += [acc[3 * tx + k] + xp.select(vis, dF[k], zero) for k in range(3)]
        return (i + n_split, *new)

    state = (s0,) + tuple(xp.zeros_c(n_look * n_split) for _ in range(6))
    F = xp.while_loop(state, cond, body)[1:]
    if n_split > 1:
        F = tuple(xp.block_sum_c(f, n_split) for f in F)
    return K._project_S(xp, looks, (F[0:3], F[3:6]))


# ----------------------------------------------------------------------------
# Near-field form: incident fields at the edges -> fringe fields anywhere
# ----------------------------------------------------------------------------
_INC = ("litf", "phip", "cb", "sb", "Et", "Ht")


class EdgeIncidence:
    """Per (batch, edge sample) incidence data for both faces, on the device (index b * n + i).

    For each face: lit (float 0/1), phi', cos b', sin b', E_t and H_t, all
    independent of the observer, so the radiating kernels gather them instead
    of recomputing the Poynting direction and angles for every pair.
    ``to_host`` / ``from_host`` move the data through the host so incidence
    can be computed in chunks of edge samples and radiated in one piece.
    """

    def __init__(self, n_batch, n, faces):
        self.n_batch, self.n = int(n_batch), int(n)
        self.faces = faces                     # two tuples (litf, phip, cb, sb, Et, Ht)

    def to_host(self, xp):
        """Two dicts of (n_batch, n) arrays, one per face."""
        return [{name: np.asarray(xp.to_numpy(a)).reshape(self.n_batch, self.n).copy()
                 for name, a in zip(_INC, face)} for face in self.faces]

    @classmethod
    def from_host(cls, xp, host):
        nb, n = host[0]["litf"].shape
        faces = [tuple((xp.c if name in ("Et", "Ht") else xp.f)(face[name].ravel())
                       for name in _INC) for face in host]
        return cls(nb, n, faces)

    @staticmethod
    def empty_host(n_batch, n):
        return [{name: np.zeros((n_batch, n), complex if name in ("Et", "Ht") else float)
                 for name in _INC} for _ in range(2)]


def edge_incidence(xp, edges, E, H, n_batch, med):
    """Incidence data at every (batch, edge sample) from incident fields E, H (lane b * n + i).

    E, H are the fields at the lifted edge points, e.g. from
    ``kernels.hop(xp, scene, src, J, M, edges.samples, n_batch, med)`` (shadow
    rays included). The local incidence direction is the Poynting direction
    Re(E x H*) [AEE ch. 1], as for impedance surfaces: one dominant local wave
    is assumed. The fields are moved from the lifted point back to the edge
    with exp(+jk lift s'.b). One elementwise kernel; with a frequency sweep
    every batch uses its own k.
    """
    n = edges.n
    lane = xp.arange(n_batch * n)
    b = lane // n
    i = lane - b * n
    med_l = med.at(xp, b)
    bis = K.gather3(xp, edges.samples.nrm, i)
    Hc = (xp.conj(H[0]), xp.conj(H[1]), xp.conj(H[2]))
    Sv = (xp.real(E[1] * Hc[2] - E[2] * Hc[1]),
          xp.real(E[2] * Hc[0] - E[0] * Hc[2]),
          xp.real(E[0] * Hc[1] - E[1] * Hc[0]))
    s_norm = xp.sqrt(P.dot(Sv, Sv))
    has = s_norm > 0.0
    inv = xp.rcp(xp.maximum(s_norm, _TINY))
    k_hat = tuple(c * inv for c in Sv)
    sn, cs = xp.sincos(med_l.k * (edges.lift * P.dot(k_hat, bis)))
    ph = xp.cplx(cs, sn)
    E = tuple(c * ph for c in E)
    H = tuple(c * ph for c in H)
    t, xa, na, xb, nb, N = edges.wedge(xp, i)
    tb = (-t[0], -t[1], -t[2])
    faces, lits = [], []
    for t_f, x_f, n_f in ((t, xa, na), (tb, xb, nb)):
        lit, phip, cb, sb, Et, Ht = _face_incidence(xp, k_hat, E, H, t_f, x_f, n_f)
        faces.append([lit, phip, cb, sb, Et, Ht])
        lits.append(lit)
    on = has & (lits[0] | lits[1])                 # else the edge is in its own shadow
    zero = xp.czero()
    out = []
    for lit, phip, cb, sb, Et, Ht in faces:
        litf = xp.select(lit, 1.0, 0.0)
        out.append((litf, phip, cb, sb, xp.select(on, Et, zero), xp.select(on, Ht, zero)))
    xp.eval(*[a for f in out for a in f])
    return EdgeIncidence(n_batch, n, out)


def plane_wave_at_edges(xp, scene, edges, looks, med):
    """Unit plane waves at the lifted edge points: E, H in lane order (look * 2 + tx) * n + i.

    tx = 0 is H (phi_hat), 1 is V (theta_hat) of each look, the batch layout
    of ``kernels.plane_wave_currents``. Zero where the ray from the edge
    point towards the source is blocked [AEE §4.2, §7.11]. Feed the result
    to ``edge_incidence`` to radiate the fringe field to other directions
    (bistatic RCS) with ``edge_far_field``.
    """
    n, n_look = edges.n, looks.n
    lane = xp.arange(2 * n_look * n)
    b = lane // n
    i = lane - b * n
    look = b // 2
    is_h = (b - look * 2) == 0
    r, t, p = K._look_frame(xp, looks, look)
    k_hat = (-r[0], -r[1], -r[2])
    pl = K.gather3(xp, edges.samples.pos, i)
    e = tuple(xp.select(is_h, p[c], t[c]) for c in range(3))
    E, H = P.plane_wave(xp, pl, k_hat, e, med)
    if scene is not None:
        vis = ~xp.ray_occluded(scene, pl, r, K.BIG, lane == lane)
        zero = xp.czero()
        E = tuple(xp.select(vis, c, zero) for c in E)
        H = tuple(xp.select(vis, c, zero) for c in H)
    return E, H


def _batch_moment(xp, edges_frames, mus_geo, inc, ib, active, N, med):
    """Fringe moment V of one batch at one edge sample for the observation geometry in mus_geo."""
    V = None
    for (t_f, x_f), (sx_f, st_f), fdat in zip(edges_frames, mus_geo, inc.faces):
        litf, phip, cb, sb = (xp.gather_f(fdat[k], ib, active) for k in range(4))
        Et, Ht = xp.gather_c(fdat[4], ib, active), xp.gather_c(fdat[5], ib, active)
        sb = xp.maximum(sb, SB_MIN)               # masked-off lanes gather 0
        lit = litf > 0.5
        mu = _mu_from(xp, sx_f, st_f, cb, sb)
        Ps, Ph = fringe_coefficients(xp, N, phip, lit, mu)
        Vf = _face_moment(xp, Ps, Ph, mu, cb, sb, N, lit, Et, Ht, t_f, x_f, med)
        V = Vf if V is None else tuple(a + c for a, c in zip(V, Vf))
    return V


def edge_hop(xp, scene, edges, inc, obs, n_batch, med, n_split=None, r_min=1e-5, n_tile=None):
    """Fringe fields (E, H) at every (batch, observer) from illuminated edges. One kernel.

    inc : ``edge_incidence`` for the same n_batch. Lane order of the result
          b * obs.n + o, as ``kernels.hop``.
    Each lane is a (batch tile, observer, split); per pair the distance, unit
    vector, exterior and facing tests and the shadow ray are evaluated once
    per tile; mu, P_s, P_h depend on each batch's incidence and are evaluated
    per batch. Between frames or blocks the phase uses the float64
    block-to-block path (``kernels._Paths``) exactly as ``kernels.hop``; a
    frequency sweep runs one batch per lane with its own constants.

    Physics: E_b(o) = sum_e v(e, o) (-gamma eta) G (V_b - (V_b.R)R) w_e and
    H_b(o) = sum_e v(e, o) (-gamma) G (R x V_b) w_e, with V_b the fringe moment
    for s = R (``fringe_moment``), G = exp(-gamma R)/(4 pi R), w_e the segment
    length: the far zone of each edge element, the regime in which EECs are
    defined [Michaeli 1984; AEE §6.6-6.7]. v: the observer is outside the
    wedge, faces the edge if one-sided, and the segment between them is
    clear [AEE §7.11].
    """
    src = edges.samples
    n_obs, n_e = obs.n, edges.n
    if med.per_batch:
        n_tile = 1
    if n_tile is None:
        n_tile = K.choose_tile(n_batch, src, obs)
    K._check_tile(n_tile, n_batch, src, obs)
    K._check_scene_frames(scene, src, obs)
    long_path = K._uses_paths(src, obs)
    if long_path:
        paths = K._Paths(xp, src, obs, med)
        K._phase_error_warning(src, obs, med)
    n_groups = n_batch // n_tile
    n_out = n_groups * n_obs
    if n_split is None:
        n_split = K.choose_split(xp, n_out, n_e)
    n_lanes = n_out * n_split

    lane = xp.arange(n_lanes)
    q = lane // n_split
    s0 = lane - q * n_split
    g = q // n_obs
    o = q - g * n_obs
    b0 = g * n_tile
    og = obs.geom_index(b0, o)
    no = K.gather3(xp, obs.nrm, og)
    trace = scene is not None
    if long_path:
        lo = K.gather3(xp, obs.lpos, og)
        bo = None if obs.blk is None else xp.gather_u(obs.blk, og)
    if not long_path or trace:
        po = K.gather3(xp, obs.pos, og)
    lift = edges.lift
    med_l = med.at(xp, b0)
    neg_gamma = -med_l.gamma
    zero = xp.czero()

    def cond(i, *acc):
        return i < n_e

    def body(i, *acc):
        active = i < n_e
        bis = K.gather3(xp, src.nrm, i, active)
        w = xp.gather_f(src.w, i, active)
        if not long_path or trace:
            pl = K.gather3(xp, src.pos, i, active)
        if long_path:
            ls = K.gather3(xp, src.lpos, i, active)
            ls = tuple(ls[k] - bis[k] * lift for k in range(3))
            bs = None if src.blk is None else xp.gather_u(src.blk, i, active)
            Rs, Rh, dR, ref, R = K._path_geometry(xp, paths, ls, lo, bs, bo, active, r_min, b0)
            cand = active & (R > r_min)
        else:
            pe = tuple(pl[k] - bis[k] * lift for k in range(3))
            d = (po[0] - pe[0], po[1] - pe[1], po[2] - pe[2])
            R = xp.sqrt(P.dot(d, d))
            Rs = xp.maximum(R, r_min)
            inv = xp.rcp(Rs)
            Rh = tuple(c * inv for c in d)
            cand = active & (R > r_min)
            dR = ref = None
        t, xa, na, xb, nb, N = edges.wedge(xp, i, active)
        cand = cand & _wedge_visible(Rh, na, nb)
        if obs.facing:
            cand = cand & (P.dot(no, Rh) < 0.0)
        v = cand & ~xp.ray_occluded(scene, pl, Rh, Rs * (1.0 - 1e-5), cand) if trace else cand

        G = P.rmul(xp, P.spherical_wave(xp, Rs, med_l, dR, ref), w * P.INV_4PI)
        cE = G * med_l.neg_gamma_eta
        cH = G * neg_gamma
        tb = (-t[0], -t[1], -t[2])
        frames = ((t, xa), (tb, xb))
        mus_geo = [(P.dot(Rh, x_f), P.dot(Rh, t_f)) for t_f, x_f in frames]
        new = []
        for j in range(n_tile):
            V = _batch_moment(xp, frames, mus_geo, inc, (b0 + j) * n_e + i, active, N, med_l)
            VR = P.cdot_r(xp, V, Rh)
            RxV = P.rcross_c(xp, Rh, V)
            dE = tuple(cE * (V[k] - P.rmul(xp, VR, Rh[k])) for k in range(3))
            dH = tuple(cH * RxV[k] for k in range(3))
            a = acc[6 * j: 6 * j + 6]
            new += [a[k] + xp.select(v, val, zero) for k, val in enumerate(dE + dH)]
        return (i + n_split, *new)

    state = (s0,) + tuple(xp.zeros_c(n_lanes) for _ in range(6 * n_tile))
    out = xp.while_loop(state, cond, body)[1:]
    if n_split > 1:
        out = tuple(xp.block_sum_c(f, n_split) for f in out)
    fields = tuple(K.interleave_c(xp, [out[6 * j + k] for j in range(n_tile)], n_groups, n_obs)
                   for k in range(6))
    return fields[:3], fields[3:]


def edge_far_field(xp, scene, edges, inc, dirs, n_batch, med, n_split=None, n_tile=None,
                   origin=(0.0, 0.0, 0.0)):
    """Far-field vectors F[b, d] of the fringe currents for every direction d. One kernel.

    F_b(r_d) = sum_e v(e, d) (-jk / 4 pi) w_e eta (V_b - (V_b.r_d) r_d) exp(+jk r_d . (p_e - origin))
    with V_b the fringe moment for observation along r_d and E = F exp(-jkr)/r
    [AEE §6.7; Michaeli 1984, eq. (1)]: the layout and conventions of
    ``kernels.far_field``, so the two results add. v: r_d leaves the edge into
    the exterior of the wedge and, with a scene, the ray from the lifted edge
    point along r_d is clear. Lossless background (real k).
    """
    n_dir, n_e = K.len_of(xp, dirs[0]), edges.n
    src = edges.samples
    if med.per_batch:
        n_tile = 1
    if n_tile is None:
        n_tile = K.choose_tile(n_batch, src, src)
    if n_batch % n_tile:
        raise ValueError(f"n_tile={n_tile} must divide n_batch={n_batch}")
    n_groups = n_batch // n_tile
    n_out = n_groups * n_dir
    if n_split is None:
        n_split = K.choose_split(xp, n_out, n_e)
    n_lanes = n_out * n_split
    lane = xp.arange(n_lanes)
    q = lane // n_split
    s0 = lane - q * n_split
    g = q // n_dir
    d = q - g * n_dir
    b0 = g * n_tile
    r = K.gather3(xp, dirs, d)
    med_l = med.at(xp, b0)
    ox, oy, oz = (float(c) for c in origin)
    lift = edges.lift
    zero = xp.czero()

    def cond(i, *acc):
        return i < n_e

    def body(i, *acc):
        active = i < n_e
        pl = K.gather3(xp, src.pos, i, active)
        bis = K.gather3(xp, src.nrm, i, active)
        w = xp.gather_f(src.w, i, active)
        t, xa, na, xb, nb, N = edges.wedge(xp, i, active)
        cand = active & _wedge_visible(r, na, nb)
        v = cand if scene is None else cand & ~xp.ray_occluded(scene, pl, r, K.BIG, cand)
        pe = (pl[0] - bis[0] * lift - ox, pl[1] - bis[1] * lift - oy, pl[2] - bis[2] * lift - oz)
        coef = P.far_field_coef(xp, r, pe, w, med_l)
        tb = (-t[0], -t[1], -t[2])
        frames = ((t, xa), (tb, xb))
        mus_geo = [(P.dot(r, x_f), P.dot(r, t_f)) for t_f, x_f in frames]
        new = []
        for j in range(n_tile):
            V = _batch_moment(xp, frames, mus_geo, inc, (b0 + j) * n_e + i, active, N, med_l)
            br = P.ff_bracket(xp, r, V, None, med_l)
            a = acc[3 * j: 3 * j + 3]
            new += [a[k] + xp.select(v, coef * br[k], zero) for k in range(3)]
        return (i + n_split, *new)

    state = (s0,) + tuple(xp.zeros_c(n_lanes) for _ in range(3 * n_tile))
    out = xp.while_loop(state, cond, body)[1:]
    if n_split > 1:
        out = tuple(xp.block_sum_c(f, n_split) for f in out)
    return tuple(K.interleave_c(xp, [out[3 * j + k] for j in range(n_tile)], n_groups, n_dir)
                 for k in range(3))
