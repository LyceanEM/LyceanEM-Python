"""
Backend-agnostic physics for the LyceanEM Dr.Jit prototype.

Every function takes ``xp``, a small backend object (``DrJitOps``,
``NumpyOps`` or ``NumpyOps32``), so exactly the same expressions run as GPU
kernels under Dr.Jit and as the NumPy references used for testing.

What is here, and where it comes from
-------------------------------------
Reference keys are listed in full in REFERENCES.md.

* ``Medium``: complex propagation constant and wave impedance of a
  homogeneous, possibly lossy medium [AEE §2.8-2.9, §4.2-4.3].
* ``spherical_wave``: the scalar Helmholtz Green's function exp(-gamma R)/R,
  with an optional float64 reference path for long links [AEE §6.6,
  §15.5-15.7; Goldberg 1991].
* ``pair_coefficients`` / ``radiate_with`` / ``radiate_pair``: exact fields of
  point electric and magnetic currents (the dyadic Green's function, all
  near-field terms kept). With magnetic currents only, M = 2 E x n, this is the
  first-kind Rayleigh-Sommerfeld integral in Smythe's vector form; with J and
  M it is the Stratton-Chu / Love equivalence integral [AEE §6.2-6.6, §7.2,
  §7.8, §15.7; Tai 1994; Smythe 1947; Stratton & Chu 1939; Jackson §10.5-10.7;
  Goodman ch. 3].
* ``far_field_term`` / ``far_field_vector``: far-zone radiation vectors N, L
  [AEE §6.7].
* ``dirichlet``: array factor of a uniform, centred linear array; planar
  arrays use the product of two [AT §6.3, §6.10].
* ``plane_wave``: uniform plane wave [AEE §4.2-4.3].
* ``pec_currents``: physical-optics currents on a perfect conductor [AEE
  §7.10-7.11; Knott et al.; Ufimtsev 2014].
* ``impedance_currents``: Leontovich surface impedance with oblique TE/TM wave
  impedances (local tangent-plane, transmission-line model) [Senior & Volakis
  1995; AEE §5.3-5.4, §14.2-14.3; Orfanidis ch. 7].
* ``reaction_term``: Rumsey's reaction, used as the received signal [Rumsey
  1954; AEE §7.5-7.6; Harrington ch. 3].

Conventions
-----------
* Time dependence exp(+j w t), as in Balanis; propagation exp(-gamma R),
  gamma = alpha + j beta. Physics texts using exp(-i w t) (Jackson, Born and
  Wolf) need j -> -i.
* Vectors are 3-tuples. Real vectors hold backend Float arrays (or Python
  floats); complex vectors hold backend complex arrays.
* Currents J (A/m) and M (V/m) are surface densities; ``w`` is the quadrature
  weight (area, m^2) of the sample, so J w and M w are point-current moments.
* Complex x real products go through ``rmul`` and complex + real through
  ``radd``, so nothing depends on how a backend broadcasts a real scalar into a
  complex type.
"""
import math

INV_4PI = 1.0 / (4.0 * math.pi)


# ----------------------------------------------------------------------------
# Small vector / complex helpers (no physics; kept explicit so every backend
# sees the same arithmetic)
# ----------------------------------------------------------------------------
def rmul(xp, z, r):
    """complex z times real r."""
    return xp.cplx(xp.real(z) * r, xp.imag(z) * r)


def radd(xp, z, r):
    """complex z plus real r."""
    return xp.cplx(xp.real(z) + r, xp.imag(z))


def cinv(xp, z):
    """1 / z for complex z, as conj(z) / |z|^2."""
    re, im = xp.real(z), xp.imag(z)
    s = xp.rcp(re * re + im * im)
    return xp.cplx(re * s, -im * s)


def dot(a, b):
    """Real (or bilinear) dot product of two 3-tuples."""
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a, b):
    """Cross product of two 3-tuples."""
    return (a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def cdot_r(xp, c, r):
    """complex vector . real vector."""
    return rmul(xp, c[0], r[0]) + rmul(xp, c[1], r[1]) + rmul(xp, c[2], r[2])


def cdot_c(c, d):
    """complex vector . complex vector, bilinear (no conjugate), as reactions require."""
    return c[0] * d[0] + c[1] * d[1] + c[2] * d[2]


def rcross_c(xp, r, c):
    """real vector x complex vector."""
    return (rmul(xp, c[2], r[1]) - rmul(xp, c[1], r[2]),
            rmul(xp, c[0], r[2]) - rmul(xp, c[2], r[0]),
            rmul(xp, c[1], r[0]) - rmul(xp, c[0], r[1]))


def cvec_rscale(xp, c, r):
    """complex vector times real scalar."""
    return (rmul(xp, c[0], r), rmul(xp, c[1], r), rmul(xp, c[2], r))


def rvec_cscale(xp, r, z):
    """real vector times complex scalar -> complex vector."""
    return (rmul(xp, z, r[0]), rmul(xp, z, r[1]), rmul(xp, z, r[2]))


# ----------------------------------------------------------------------------
# Medium
# ----------------------------------------------------------------------------
class Medium:
    """Constants of a homogeneous, isotropic, possibly lossy medium, as backend values.

    With eps = eps0 eps_r and mu = mu0 mu_r complex (losses in the imaginary
    parts, exp(+j w t) convention, so Im eps_r <= 0 for a passive medium):

        gamma = j w sqrt(mu eps) = alpha + j beta,   eta = sqrt(mu / eps)

    [AEE §4.3 (TEM waves in lossy media), §2.8-2.9 (material parameters)]. The
    square-root branch is chosen with alpha = Re(gamma) >= 0, so exp(-gamma R)
    decays away from the source (the outgoing, radiation-condition solution,
    [AEE §6.6]).

    Every constant is passed to kernels as an opaque value (a kernel
    parameter rather than a literal), so changing frequency or material does
    not force Dr.Jit to recompile [Jakob et al. 2022].
    """

    def __init__(self, xp, frequency, eps_r=1.0, mu_r=1.0):
        eps0, mu0 = 8.8541878188e-12, 1.25663706127e-6        # CODATA 2018 values
        w = 2.0 * math.pi * frequency
        eps = eps0 * complex(eps_r)
        mu = mu0 * complex(mu_r)
        gamma = 1j * w * (mu * eps) ** 0.5
        if gamma.real < 0:                      # decaying, outgoing branch
            gamma = -gamma
        eta = (mu / eps) ** 0.5
        self.frequency = frequency
        self.k_value = gamma.imag                 # real wavenumber beta, Python float
        self.k = xp.opaque_f(gamma.imag)          # same, as a kernel parameter
        self.gamma_c = gamma
        self.eta_c = eta
        self.alpha = xp.opaque_f(gamma.real)
        self.beta = xp.opaque_f(gamma.imag)
        self.gamma = xp.opaque_c(gamma)
        self.inv_gamma = xp.opaque_c(1.0 / gamma)
        self.neg_gamma_eta = xp.opaque_c(-gamma * eta)          # = -j w mu
        self.neg_gamma_over_eta = xp.opaque_c(-gamma / eta)     # = -j w eps
        self.eta = xp.opaque_c(eta)
        self.inv_eta = xp.opaque_c(1.0 / eta)

    per_batch = False

    def at(self, xp, b):
        """The constants seen by lanes of batch b: the same for every batch here."""
        return self


class MediumSweep:
    """One medium at several frequencies: batch b of a kernel runs at frequencies[b].

    Same attributes as ``Medium`` (gamma, eta and the derived products), held
    as device arrays indexed by batch; ``at(xp, b)`` gathers the values for
    the lanes of each batch. Used for wideband and time-domain results, where
    geometry and visibility are shared by every frequency and only the
    propagation constants change [AEE §4.3]. With exp(+j w t), each frequency
    is an independent time-harmonic solution, and a time series follows by
    inverse Fourier transform of the sampled transfer function. A dispersive
    medium (eps_r, mu_r per frequency) has gamma and eta per batch too.
    """

    per_batch = True

    def __init__(self, xp, frequencies, eps_r=1.0, mu_r=1.0):
        """``eps_r`` and ``mu_r``: one value, or one per frequency (a dispersive medium)."""
        import numpy as np
        eps0, mu0 = 8.8541878188e-12, 1.25663706127e-6
        f = np.atleast_1d(np.asarray(frequencies, dtype=float))
        w = 2.0 * math.pi * f
        eps = eps0 * np.broadcast_to(np.asarray(eps_r, dtype=complex), f.shape)
        mu = mu0 * np.broadcast_to(np.asarray(mu_r, dtype=complex), f.shape)
        gamma = 1j * w * np.sqrt(mu * eps + 0j)
        gamma = np.where(gamma.real < 0, -gamma, gamma)
        eta = np.sqrt(mu / eps + 0j)
        self.frequencies = f
        self.frequency = float(f.max())
        self.k_value = float(gamma.imag.max())
        self.gamma_h = gamma                      # host copies, complex128
        self.eta_h = eta
        self.eta_c = complex(eta[int(np.argmax(f))])     # at the top frequency, for host-side set-up
        self.alpha_a = xp.f(gamma.real)
        self.beta_a = xp.f(gamma.imag)
        self.gamma_a = xp.c(gamma)
        self.inv_gamma_a = xp.c(1.0 / gamma)
        self.neg_gamma_eta_a = xp.c(-gamma * eta)
        self.neg_gamma_over_eta_a = xp.c(-gamma / eta)
        # a dispersive medium has its own impedance at each frequency, gathered per lane;
        # otherwise one opaque value serves every batch
        self.uniform_eta = bool(np.all(eta == eta[0]))
        if self.uniform_eta:
            self.eta = xp.opaque_c(complex(eta[0]))
            self.inv_eta = xp.opaque_c(1.0 / complex(eta[0]))
        else:
            self.eta = self.inv_eta = None
            self.eta_a = xp.c(eta)
            self.inv_eta_a = xp.c(1.0 / eta)

    def at(self, xp, b):
        return _MediumAt(xp, self, b)


class _MediumAt:
    """Constants of a MediumSweep gathered for one batch index per lane."""

    per_batch = False

    def __init__(self, xp, sweep, b):
        self.alpha = xp.gather_f(sweep.alpha_a, b)
        self.beta = xp.gather_f(sweep.beta_a, b)
        self.k = self.beta
        self.gamma = xp.gather_c(sweep.gamma_a, b)
        self.inv_gamma = xp.gather_c(sweep.inv_gamma_a, b)
        self.neg_gamma_eta = xp.gather_c(sweep.neg_gamma_eta_a, b)
        self.neg_gamma_over_eta = xp.gather_c(sweep.neg_gamma_over_eta_a, b)
        if sweep.uniform_eta:
            self.eta = sweep.eta
            self.inv_eta = sweep.inv_eta
        else:
            self.eta = xp.gather_c(sweep.eta_a, b)
            self.inv_eta = xp.gather_c(sweep.inv_eta_a, b)
        self.frequency = sweep.frequency
        self.k_value = sweep.k_value
        self.eta_c = sweep.eta_c

    def at(self, xp, b):
        return self


# ----------------------------------------------------------------------------
# Propagator: fields of point electric and magnetic currents
# ----------------------------------------------------------------------------
def spherical_wave(xp, R, med, dR=None, ref=None):
    """exp(-gamma R) / R: the scalar Helmholtz Green's function times 4 pi.

    G0(R) = exp(-gamma R) / (4 pi R) solves (nabla^2 - gamma^2) G0 = -delta
    with the radiation condition [AEE §6.6, §15.5-15.7].

    Long paths: the caller may pass dR = R - R0 (small, float32) and
    ref = exp(-gamma R0) (computed in float64 on the host, with gamma R0
    reduced modulo 2 pi). Then exp(-gamma R) = ref * exp(-gamma dR), and the
    phase never needs gamma R itself in float32. At R = 3.6e6 m float32 values
    are 0.25 m apart, 5 wavelengths at 5.8 GHz, so gamma R in float32 carries
    no phase information at all [Goldberg 1991; Higham ch. 1-2]. The
    amplitude 1/R only needs relative precision and uses R directly.
    """
    inv_R = xp.rcp(R)
    x = R if dR is None else dR
    s, c = xp.sincos(med.beta * x)
    amp = xp.exp(-med.alpha * x) * inv_R
    g = xp.cplx(c * amp, -s * amp)
    return g if ref is None else g * ref


def pair_coefficients(xp, R, w, med, has_J=True, has_M=True, dR=None, ref=None):
    """The batch-independent part of the propagator for one source-observer pair.

    Physics. A point electric current J w at the source gives the magnetic
    vector potential A = mu J w G0(R), and a point magnetic current M w gives
    the electric vector potential F = eps M w G0(R) [AEE §6.2-6.6]. The fields

        E = -j w A + grad(div A) / (j w mu eps) - curl(F) / eps
        H = -j w F + grad(div F) / (j w mu eps) + curl(A) / mu

    evaluated in closed form (equivalently, the electric and magnetic dyadic
    Green's functions [AEE §15.7; Tai 1994; Chew ch. 7]) are, with
    x = gamma R, unit vector R = R_vec / R and G = w exp(-gamma R) / (4 pi R),

        A = 1 + 1/x + 1/x^2,   B = 1 + 3/x + 3/x^2,   C = 1 + 1/x
        E = -gamma eta G [A J - B (J.R)R] + gamma C G (R x M)
        H = -(gamma/eta) G [A M - B (M.R)R] - gamma C G (R x J)

    since gamma eta = j w mu and gamma / eta = j w eps. The J -> H and
    M -> E, H terms follow from the J -> E term by duality (E -> H, H -> -E,
    J -> M, M -> -J, eta -> 1/eta) [AEE §7.2]. A, B and C hold the
    near-field (1/x^2), induction (1/x) and radiation (1) terms; they reduce
    to the infinitesimal-dipole fields of [AT §4.2]. Keeping all of them is
    what makes the kernel valid from a fraction of a wavelength to any range;
    the far-field form (A = B = C = 1 with the radial term dropped) is
    ``far_field_term``.

    Relation to Rayleigh-Sommerfeld. Summing these fields over the samples of
    a surface with equivalent currents J = n x H, M = E x n is the
    Stratton-Chu / Love equivalence integral [AEE §7.8; Stratton & Chu 1939;
    Harrington ch. 3]. With M = 2 E x n and J = 0 (the PEC-screen image
    [AEE §7.4]) it is Smythe's vector form of the first-kind
    Rayleigh-Sommerfeld integral [Smythe 1947; Jackson §10.7; Goodman ch. 3],
    the lineage of LyceanEM's adaptation. Obliquity comes from the currents,
    not from a receiver normal.

    Everything computed here depends only on R, the weight and the medium, so
    a lane that handles several batches (angles, polarisations) computes it
    once per pair; ``radiate_with`` then applies each batch's currents.
    dR, ref: long-path phase, see ``spherical_wave``.

    Validated against the potentials (by finite differences) and Faraday's law
    in tests/validate_numpy.py: max relative error 3.5e-7.
    """
    inv_R = xp.rcp(R)
    G = rmul(xp, spherical_wave(xp, R, med, dR, ref), w * INV_4PI)

    ix = rmul(xp, med.inv_gamma, inv_R)       # 1/(gamma R)
    ix2 = ix * ix
    GA = G * radd(xp, ix + ix2, 1.0)                    # G (1 + 1/x + 1/x^2)
    GB = G * radd(xp, rmul(xp, ix + ix2, 3.0), 1.0)     # G (1 + 3/x + 3/x^2)
    GgC = G * (med.gamma * radd(xp, ix, 1.0))           # gamma G (1 + 1/x)
    co = {}
    if has_J:
        co["eJa"], co["eJb"], co["hJ"] = med.neg_gamma_eta * GA, med.neg_gamma_eta * GB, -GgC
    if has_M:
        co["hMa"], co["hMb"], co["eM"] = (med.neg_gamma_over_eta * GA,
                                          med.neg_gamma_over_eta * GB, GgC)
    return co


def radiate_with(xp, Rh, co, J, M):
    """Per-batch part of the propagator: apply currents J, M to the pair coefficients.

    Evaluates E = co_eJa J - co_eJb (J.R)R + co_eM (R x M) and
    H = co_hMa M - co_hMb (M.R)R + co_hJ (R x J); see ``pair_coefficients``.
    """
    E = [None, None, None]
    H = [None, None, None]
    if J is not None:
        bJ = co["eJb"] * cdot_r(xp, J, Rh)
        RxJ = rcross_c(xp, Rh, J)
        for k in range(3):
            E[k] = co["eJa"] * J[k] - rmul(xp, bJ, Rh[k])
            H[k] = co["hJ"] * RxJ[k]
    if M is not None:
        bM = co["hMb"] * cdot_r(xp, M, Rh)
        RxM = rcross_c(xp, Rh, M)
        for k in range(3):
            e_m = co["eM"] * RxM[k]
            h_m = co["hMa"] * M[k] - rmul(xp, bM, Rh[k])
            E[k] = e_m if E[k] is None else E[k] + e_m
            H[k] = h_m if H[k] is None else H[k] + h_m
    return tuple(E), tuple(H)


def radiate_pair(xp, d, R, J, M, w, med):
    """E and H at an observer from one source sample (``pair_coefficients`` + ``radiate_with``).

    d : real vector from source to observer, R = |d| (> 0)
    J, M : complex 3-vectors (either may be None)
    w : quadrature weight of the source sample
    """
    inv_R = xp.rcp(R)
    Rh = (d[0] * inv_R, d[1] * inv_R, d[2] * inv_R)
    co = pair_coefficients(xp, R, w, med, J is not None, M is not None)
    return radiate_with(xp, Rh, co, J, M)


def far_field_term(xp, r_hat, r_src, J, M, w, med):
    """Contribution of one sample to the far-field vector F, with E = F exp(-jkr)/r.

        F = (-jk / 4 pi) w [eta (J - (J.r)r) + M x r] exp(+jk r.r')

    This is the far-zone form of the radiation integrals with the radiation
    vectors N = int J exp(jk r.r') dS and L = int M exp(jk r.r') dS:
    E_theta = -jk (L_phi + eta N_theta) / 4 pi, E_phi = jk (L_theta - eta N_phi)
    / 4 pi, times exp(-jkr)/r [AEE §6.7]. In vector form
    (M x r)_theta = L_phi and (M x r)_phi = -L_theta, which gives the bracket
    above. Valid for r much larger than the source extent and 2 D^2 / lambda
    [IEEE Std 145; AT §2.2.4]. Lossless background assumed (real k).

    RCS follows as sigma = 4 pi |F . e_rx|^2 / |E_inc|^2 [Knott et al.;
    IEEE Std 1502].
    """
    k = med.k
    phase = dot(r_hat, r_src) * k
    s, c = xp.sincos(phase)
    a = w * k * INV_4PI
    coef = xp.cplx(s * a, -c * a)            # (-j)(c + j s) k w / 4 pi
    return tuple(coef * o for o in _ff_bracket(xp, r_hat, J, M, med))


def far_field_coef(xp, r_hat, r_src, w, med):
    """(-jk / 4 pi) w exp(+jk r.r'): the batch-independent factor of ``far_field_term`` [AEE §6.7]."""
    phase = dot(r_hat, r_src) * med.k
    s, c = xp.sincos(phase)
    a = w * med.k * INV_4PI
    return xp.cplx(s * a, -c * a)


def ff_bracket(xp, r_hat, J, M, med):
    """eta (J - (J.r)r) + M x r (see ``far_field_term``); entries are None where J and M are both None."""
    return _ff_bracket(xp, r_hat, J, M, med)


def far_field_vector(xp, r_hat, J, M, w, med):
    """``far_field_term`` with the source at the phase reference: (-jk / 4 pi) w [eta J_perp + M x r].

    Used for element patterns inside ``kernels.tile_hop`` [AEE §6.7].
    """
    a = w * med.k * INV_4PI
    coef = xp.cplx(0.0 * a, -a)
    return tuple(coef * o for o in _ff_bracket(xp, r_hat, J, M, med))


def _ff_bracket(xp, r_hat, J, M, med):
    """eta (J - (J.r)r) + M x r: the transverse source term of the far-field vector."""
    out = [None, None, None]
    if J is not None:
        Jr = cdot_r(xp, J, r_hat)
        for i in range(3):
            out[i] = med.eta * (J[i] - rmul(xp, Jr, r_hat[i]))
    if M is not None:
        Mxr = rcross_c(xp, r_hat, M)          # r x M
        for i in range(3):
            t = -Mxr[i]                       # M x r
            out[i] = t if out[i] is None else out[i] + t
    return out


def dirichlet(xp, N, psi):
    """Array factor of N equal elements, centred on the origin: sin(N psi / 2) / sin(psi / 2).

    For elements at x_m = (m - (N - 1)/2) d with progressive phase
    -k d u0 m, sum_m exp(j k x_m (u - u0)) = sin(N psi/2) / sin(psi/2) with
    psi = k d (u - u0) [AT §6.3]; centring makes it real. A rectangular
    planar array has AF = AF_x AF_y [AT §6.10], and the pattern of an array
    of identical elements is element pattern x array factor (pattern
    multiplication) [AT §6.2]. Peaks (value +-N) recur at psi = 2 pi m: these
    are the grating lobes when d > lambda / 2 [AT ch. 6; Mailloux 2017].
    Near psi = 2 pi m the ratio is replaced by its limit,
    N cos(N psi / 2) / cos(psi / 2) (L'Hopital).
    """
    s, c = xp.sincos(psi * 0.5)
    sN, cN = xp.sincos(psi * (0.5 * N))
    small = xp.abs(s) < 1e-6
    return xp.select(small, cN * xp.rcp(c) * float(N), sN * xp.rcp(xp.select(small, 1.0, s)))


def plane_wave(xp, r, k_hat, e_pol, med):
    """Unit-amplitude uniform plane wave travelling along k_hat.

        E = e exp(-jk k.r),   H = (k x e) / eta exp(-jk k.r),   e . k = 0

    [AEE §4.2-4.3]. Lossless background (real k), as used for far-field
    illumination in RCS.
    """
    s, c = xp.sincos(-med.k * dot(k_hat, r))
    ph = xp.cplx(c, s)
    E = rvec_cscale(xp, e_pol, ph)
    h = cross(k_hat, e_pol)
    H = rvec_cscale(xp, h, ph * med.inv_eta)
    return E, H


# ----------------------------------------------------------------------------
# Surface operators: incident fields -> equivalent currents
# ----------------------------------------------------------------------------
def pec_currents(xp, n, E, H):
    """Physical-optics currents on a perfect conductor: J = 2 n x H_inc, M = 0.

    The surface equivalence principle puts J = n x H_tot and M = E_tot x n on
    a closed surface [AEE §7.8]. On a PEC, E_tan = 0 so M = 0, and in the
    tangent-plane approximation the reflected tangential H equals the
    incident one, so H_tot,tan = 2 H_inc,tan on the illuminated side and the
    current is zero in shadow (the physical-optics approximation [AEE
    §7.10-7.11; Knott et al.; Ufimtsev 2014]). The kernels apply the
    illumination (facing and ray) tests; this function is the local operator.
    PO omits edge (fringe) currents, which PTD or equivalent edge currents add
    [Ufimtsev 2014; Michaeli 1984].
    """
    J = cvec_rscale(xp, rcross_c(xp, n, H), 2.0)
    return J, None


def impedance_currents(xp, n, E, H, Zs, med, cos_min=1e-3):
    """Isotropic surface impedance (Leontovich) with oblique TE/TM wave impedances.

    Boundary condition. A Leontovich (standard) impedance boundary relates the
    total tangential fields by E_tan = Zs H_tan x n, i.e. n x E = -Zs H_tan
    [Senior & Volakis 1995; AEE §14.2]. Equivalent currents [AEE §7.8]:
    J = n x H_tot and M = E_tot x n = Zs (J x n), since J x n = H_tan.

    Local plane-wave (tangent-plane) model. Each sample treats the incident
    field as a plane wave on an infinite impedance plane, split into TM
    (E in the plane of incidence, along p) and TE (along s = n x p). Each
    polarisation is a transmission line of transverse wave impedance
    Z_TM = eta cos(theta) or Z_TE = eta / cos(theta) loaded by Zs [AEE §5.3-5.4;
    Orfanidis ch. 7]. With E_p, E_s the tangential incident components, the
    total tangential magnetic field (the current) is

        J_p = 2 E_p / (Zs + eta cos(theta)),   J_s = 2 E_s / (Zs + eta / cos(theta))

    i.e. H_tot = H_inc (1 - Gamma) with Gamma = (Zs - Z_w)/(Zs + Z_w), which is
    the impedance-plane reflection coefficient of [AEE §14.3; Senior & Volakis
    1995].
    Zs = 0 recovers J = 2 n x H_inc (``pec_currents``) for both
    polarisations, with the same sign.

    Incidence direction. theta comes from the local Poynting vector
    Re(E x H*) [AEE ch. 1], so near-field illumination (a horn at finite
    range, a second bounce) needs no source direction. This assumes one
    dominant local wave; where several waves of similar strength meet, the
    angle is a weighted average and the split is approximate. cos(theta) is
    floored at cos_min to keep grazing incidence finite.

    Validity: Leontovich holds for |N| >> 1 or high loss, and curvature radii
    much larger than the skin depth / internal wavelength [Senior & Volakis
    1995]. Low-index layers need the full layer-stack reflection,
    planned for a later release [AEE §5.5; Orfanidis ch. 6-7]. Validated: |S/S_PEC| against
    |R_TM|, |R_TE| on a plate, error 4e-15 (tests/validate_numpy.py).
    """
    # local incidence direction from the Poynting vector Re(E x H*)
    Hc = (xp.conj(H[0]), xp.conj(H[1]), xp.conj(H[2]))
    S = (xp.real(E[1] * Hc[2] - E[2] * Hc[1]),
         xp.real(E[2] * Hc[0] - E[0] * Hc[2]),
         xp.real(E[0] * Hc[1] - E[1] * Hc[0]))
    s_norm = xp.sqrt(dot(S, S))
    inv_s = xp.rcp(xp.maximum(s_norm, 1e-30))
    k_hat = (S[0] * inv_s, S[1] * inv_s, S[2] * inv_s)
    kn = dot(k_hat, n)
    cos_t = xp.maximum(-kn, cos_min)

    # tangential plane-of-incidence direction p, with a fallback at normal
    # incidence (where TE and TM coincide and any tangential p will do)
    kt = (k_hat[0] - kn * n[0], k_hat[1] - kn * n[1], k_hat[2] - kn * n[2])
    kt_norm = xp.sqrt(dot(kt, kt))
    ax = xp.select(xp.abs(n[2]) < 0.9, 1.0, 0.0)          # use z unless n ~ z
    a = (1.0 - ax, 0.0 * ax, ax)                            # (1,0,0) or (0,0,1)
    u = cross(n, a)
    inv_u = xp.rsqrt(xp.maximum(dot(u, u), 1e-30))
    u = (u[0] * inv_u, u[1] * inv_u, u[2] * inv_u)
    use_kt = kt_norm > 1e-6
    inv_kt = xp.rcp(xp.maximum(kt_norm, 1e-30))
    p = tuple(xp.select(use_kt, kt[i] * inv_kt, u[i]) for i in range(3))
    s_dir = cross(n, p)

    # transmission-line currents for each polarisation
    Ep = cdot_r(xp, E, p)                                   # tangential TM component
    Es = cdot_r(xp, E, s_dir)                               # TE component
    g_p = rmul(xp, cinv(xp, Zs + rmul(xp, med.eta, cos_t)), 2.0)            # 2 / (Zs + Z_TM)
    g_s = rmul(xp, cinv(xp, Zs + rmul(xp, med.eta, xp.rcp(cos_t))), 2.0)    # 2 / (Zs + Z_TE)
    Jp = g_p * Ep
    Js = g_s * Es
    J = tuple(rmul(xp, Jp, p[i]) + rmul(xp, Js, s_dir[i]) for i in range(3))
    # M = E_tot x n = Zs (J x n)
    Jxn = (rmul(xp, J[1], n[2]) - rmul(xp, J[2], n[1]),
           rmul(xp, J[2], n[0]) - rmul(xp, J[0], n[2]),
           rmul(xp, J[0], n[1]) - rmul(xp, J[1], n[0]))
    M = tuple(Zs * c for c in Jxn)
    return J, M


N_THETA = 257            # samples of cos(theta) in a layer-stack table: interpolation error < 1e-3


def incidence_frame(xp, n, E, H, cos_min=1e-3):
    """Local plane-of-incidence frame of a field at a surface: (p, s, cos_theta, E_p, E_s).

    The direction of travel is that of the Poynting vector Re(E x H*)
    [AEE ch. 1]; p is its tangential part (the TM direction), s = n x p (TE),
    cos_theta = -k . n floored at cos_min, and E_p, E_s are the tangential
    incident components. At normal incidence any tangential p will do. The
    construction of ``impedance_currents``, shared by the general operator.
    """
    Hc = (xp.conj(H[0]), xp.conj(H[1]), xp.conj(H[2]))
    S = (xp.real(E[1] * Hc[2] - E[2] * Hc[1]),
         xp.real(E[2] * Hc[0] - E[0] * Hc[2]),
         xp.real(E[0] * Hc[1] - E[1] * Hc[0]))
    inv_s = xp.rcp(xp.maximum(xp.sqrt(dot(S, S)), 1e-30))
    k_hat = (S[0] * inv_s, S[1] * inv_s, S[2] * inv_s)
    kn = dot(k_hat, n)
    cos_t = xp.maximum(-kn, cos_min)
    kt = (k_hat[0] - kn * n[0], k_hat[1] - kn * n[1], k_hat[2] - kn * n[2])
    kt_norm = xp.sqrt(dot(kt, kt))
    ax = xp.select(xp.abs(n[2]) < 0.9, 1.0, 0.0)
    a = (1.0 - ax, 0.0 * ax, ax)
    u = cross(n, a)
    inv_u = xp.rsqrt(xp.maximum(dot(u, u), 1e-30))
    u = (u[0] * inv_u, u[1] * inv_u, u[2] * inv_u)
    use_kt = kt_norm > 1e-6
    inv_kt = xp.rcp(xp.maximum(kt_norm, 1e-30))
    p = tuple(xp.select(use_kt, kt[i] * inv_kt, u[i]) for i in range(3))
    s_dir = cross(n, p)
    return p, s_dir, cos_t, cdot_r(xp, E, p), cdot_r(xp, E, s_dir)


def general_currents(xp, n, E, H, mat, idx, med, active=True, batch=None):
    """Equivalent currents on samples that are PEC, tensor-impedance or layer-stack cells.

    ``mat`` holds, per sample (gathered with ``idx``): kind (0 PEC, 1
    impedance tensor, 2 layer stack), the tensor Z = [[z_uu, z_uv], [z_vu,
    z_vv]] in the cell's tangent basis (u, v = n x u), the axis u, and the
    row of the stack's reflection table. With E_p, E_s the tangential
    incident field in the plane-of-incidence frame (``incidence_frame``) and
    the wave impedances Z_w = diag(eta cos(theta), eta / cos(theta)):

    * tensor impedance, boundary condition E_tan = Z J with J = n x H
      [Senior & Volakis 1995 §2]: the incident wave is a source 2 E_inc of
      internal impedance Z_w loaded by Z (rotated into the (p, s) frame), so
      J = 2 (Z + Z_w)^-1 E_inc and E_tan = Z J. A scalar Z gives
      ``impedance_currents``; off-diagonal terms couple TE and TM.
    * layer stack: the reflection coefficients of tangential E at the outer
      face, Gamma_TM and Gamma_TE, read from a table in cos(theta) (linear
      interpolation) that contains every internal reflection [Chew ch. 2;
      Orfanidis ch. 6-7]: E_tan = (1 + Gamma) E_inc and
      J = (1 - Gamma) E_inc / Z_w per polarisation.
    * PEC: J = 2 n x H, M = 0 (``pec_currents``).

    In all cases M = E_tan x n [AEE §7.8]. ``batch`` is the batch index of
    each lane when the table has one block per frequency.
    """
    kind = xp.gather_f(mat["kind"], idx, active)
    p, s_dir, cos_t, Ep, Es = incidence_frame(xp, n, E, H)
    z_tm = rmul(xp, med.eta, cos_t)
    z_te = rmul(xp, med.eta, xp.rcp(cos_t))

    # tensor impedance in the (p, s) frame
    u = tuple(xp.gather_f(a, idx, active) for a in mat["axis"])
    c, sn = dot(u, p), -dot(u, s_dir)                 # p = c u + sn v with v = n x u
    zuu, zuv, zvu, zvv = (xp.gather_c(a, idx, active) for a in mat["Z"])
    cc, ss, cs = c * c, sn * sn, c * sn
    z_pp = rmul(xp, zuu, cc) + rmul(xp, zuv + zvu, cs) + rmul(xp, zvv, ss)
    z_ps = rmul(xp, zvv - zuu, cs) + rmul(xp, zuv, cc) - rmul(xp, zvu, ss)
    z_sp = rmul(xp, zvv - zuu, cs) - rmul(xp, zuv, ss) + rmul(xp, zvu, cc)
    z_ss = rmul(xp, zuu, ss) - rmul(xp, zuv + zvu, cs) + rmul(xp, zvv, cc)
    a_pp, a_ss = z_pp + z_tm, z_ss + z_te
    inv_det = rmul(xp, cinv(xp, a_pp * a_ss - z_ps * z_sp), 2.0)
    Jp_t = (a_ss * Ep - z_ps * Es) * inv_det
    Js_t = (a_pp * Es - z_sp * Ep) * inv_det
    Etp_t = z_pp * Jp_t + z_ps * Js_t
    Ets_t = z_sp * Jp_t + z_ss * Js_t

    # layer stack: table look-up in cos(theta)
    row = xp.gather_f(mat["row"], idx, active)
    if batch is not None:
        row = row + batch * float(mat["rows_per_batch"])
    t = cos_t * float(N_THETA - 1)
    t = -xp.maximum(-t, -(float(N_THETA - 1) - 1e-4))
    i0 = xp.to_index(t)
    w1 = t - i0
    base = xp.to_index(row * float(N_THETA)) + i0
    stack = kind > 1.5
    g_tm = (rmul(xp, xp.gather_c(mat["g_tm"], base, stack), 1.0 - w1)
            + rmul(xp, xp.gather_c(mat["g_tm"], base + 1, stack), w1))
    g_te = (rmul(xp, xp.gather_c(mat["g_te"], base, stack), 1.0 - w1)
            + rmul(xp, xp.gather_c(mat["g_te"], base + 1, stack), w1))
    Jp_l = (Ep - g_tm * Ep) * cinv(xp, z_tm)
    Js_l = (Es - g_te * Es) * cinv(xp, z_te)
    Etp_l = Ep + g_tm * Ep
    Ets_l = Es + g_te * Es

    Jp = xp.select(stack, Jp_l, Jp_t)
    Js = xp.select(stack, Js_l, Js_t)
    Etp = xp.select(stack, Etp_l, Etp_t)
    Ets = xp.select(stack, Ets_l, Ets_t)
    pec = kind < 0.5
    zero = xp.czero()
    J_pec, _ = pec_currents(xp, n, E, H)
    J = tuple(xp.select(pec, J_pec[i], rmul(xp, Jp, p[i]) + rmul(xp, Js, s_dir[i])) for i in range(3))
    # M = E_tan x n, with p x n = -s and s x n = p
    M = tuple(xp.select(pec, zero, rmul(xp, Ets, p[i]) - rmul(xp, Etp, s_dir[i])) for i in range(3))
    return J, M


def reaction_term(xp, E, H, J_rx, M_rx, w):
    """Reaction of a field with a receiving source: (E . J_rx - H . M_rx) w, bilinear.

    Rumsey's reaction <a, b> = int (E_a . J_b - H_a . M_b) dS [Rumsey 1954;
    AEE §7.6; Harrington ch. 3]. By reciprocity [AEE §7.5] the voltage at a
    receiving antenna's terminals is proportional to the reaction of the
    incident field with the antenna's own transmitting currents, so summing
    this over the horn aperture gives the received signal up to a constant
    that cancels in normalised patterns and RCS calibration.
    """
    val = None
    if J_rx is not None:
        val = cdot_c(E, J_rx)
    if M_rx is not None:
        t = cdot_c(H, M_rx)
        val = -t if val is None else val - t
    return rmul(xp, val, w)
