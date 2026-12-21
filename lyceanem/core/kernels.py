"""
Fused kernels, written once against the backend interface (``xp``).

Algorithms and their grounding (keys in REFERENCES.md)
------------------------------------------------------
* Discretised radiation integral: the field at each observer is the sum over
  source samples of the exact point-current fields (``physics.pair_coefficients``)
  weighted by the sample area, i.e. the Stratton-Chu / Love equivalence
  integral, or Smythe's first-kind Rayleigh-Sommerfeld integral for
  magnetic-only currents, by midpoint quadrature [AEE §6.8, §7.8; Stratton &
  Chu 1939; Smythe 1947; Dunavant 1985].
* Physical optics with iterative bounces: illuminated samples carry the
  operator currents (PEC or impedance); each further bounce re-applies the
  operator to the field radiated by the previous currents, J^(n+1) = L[E^(n),
  H^(n)], and the far field radiates the sum of all orders. This is iterative
  physical optics with one Jacobi sweep per bounce [Obelleiro et al. 1995;
  AEE §7.10-7.11; Knott et al.].
* Illumination and visibility: PO currents exist only where the surface is lit
  (facing tests n.k < 0 at the receiver side, n.R > 0 at the source side) and
  unshadowed (a shadow ray to the source finds no triangle) [AEE §7.11;
  Knott et al.]. Rays use the backend's BVH (OptiX or Embree under Dr.Jit,
  brute force Moller-Trumbore in NumPy) [Parker et al. 2010; Wald et al. 2014;
  Moller & Trumbore 1997; PBRT].
* Monostatic RCS: sigma = 4 pi |F . e_rx|^2 for unit incident field, with F
  the far-field vector of the induced currents [AEE §6.7, §11.3; Knott et al.;
  IEEE Std 1502]; scattering matrix in the (H = phi, V = theta) basis, BSA
  convention [Lee & Pottier 2009].
* Near-field radar (horn) sweep: received signal = reaction of the scattered
  field with the receiving horn's own aperture currents [Rumsey 1954; AEE
  §7.5-7.6].
* Long paths: a float64 path between block origins plus float32 local
  offsets, with R - R0 evaluated without subtractive cancellation [Higham
  ch. 1; Goldberg 1991].
* Tile sources: a large array as sub-arrays, each radiating as one patterned
  point source (pattern multiplication: Huygens element x array factor); the
  sum over tiles is exact, so receivers may sit in the Fresnel zone of the
  whole aperture [AT §6.2-6.3, §6.10, ch. 12; Mailloux 2017; IEEE Std 145].
* Split reductions: when a hop has few outputs the source loop is split
  across lanes and the partial sums are added with a block sum, which is
  also a two-level (more accurate) summation [Higham ch. 4].

Each hop is ONE device kernel. Every lane is a (batch tile, observer, split)
triple and loops over the source samples. Inside the loop it gathers the
source, decides visibility once (facing tests plus a ray, or one bit from a
cached visibility mask), evaluates the batch-independent propagator
coefficients once, and then applies the currents of every batch in its tile.
Surface operators and reactions are elementwise epilogues that Dr.Jit fuses
into the same launch. Nothing returns to the host until an observable is
requested.

Batch axis and tiles
--------------------
``b`` indexes everything that changes between otherwise identical runs: look
angle, transmit polarisation (and, by extension, frequency). A tile is
``n_tile`` consecutive batches handled by one lane, so one ray test and one
set of Green's-function terms serve all of them. Tiles never straddle a
change of geometry (``n_tile`` divides every non-zero ``geom_div``).

Visibility cache
----------------
For a hop whose source and observer geometry are shared by all batches
(target to target), visibility is fixed: the radar moves, the target does
not. ``build_visibility`` traces every pair once into a bitmask (1 bit per
pair, 125 MB for 31,623 x 31,623 samples) and every later hop, bounce and
frequency reads bits instead of tracing rays.

Sample-set indexing
-------------------
Geometry is either shared by all batches (``geom_div = 0``: index ``i``) or
changes every ``geom_div`` batches (index ``(b // geom_div) * n + i``), e.g. a
horn that moves with the look angle but not with polarisation. Currents are
always per batch: index ``b * n + i``.
"""
import math
import warnings

import numpy as np

from . import physics as P
from ..errors import LyceanEMWarning, NearFieldWarning, PrecisionWarning

BIG = 1e30
MAX_TILE = 4                    # batches per lane; more saves rays, costs registers
MAX_VIS_BYTES = 2 << 30         # skip the visibility cache above 2 GiB


MAX_PATH_TABLE_BYTES = 256 << 20
RAY_OFFSET = 1e-4               # m: shadow rays leave one-sided samples this far along the normal


def _ray_origin(ps, ns, facing):
    """Shadow-ray origin: the sample, pushed RAY_OFFSET along its normal if it is one-sided.

    Apertures often sit exactly on their structure. Starting the ray a
    little off the surface, on the side it radiates into, stops it hitting
    the sample's own triangle: the standard offset guard against
    self-intersection [PBRT ch. 6]. Only the ray moves; phase uses the
    sample position itself.
    """
    if not facing:
        return ps
    return tuple(p + RAY_OFFSET * n for p, n in zip(ps, ns))


def _ray_length(Rs, facing):
    """Shadow-ray length for a pair at distance Rs: stop short of the observer.

    The ray stops 1e-5 R short of the observer so the observer's own
    triangle never counts; when the origin was pushed RAY_OFFSET off the
    source (``_ray_origin``) the ray is shortened by the same amount, so it
    cannot run past an observer sitting just in front of a surface (an
    aperture point 1 um above its horn's mouth face, say).
    """
    L = Rs * (1.0 - 1e-5)
    return L - RAY_OFFSET if facing else L


def block_size_for(frequency, max_phase_deg=1.0):
    """Sub-block edge (m) keeping the float32 path-phase error below max_phase_deg.

    Error model. Within a block, float32 offsets of size |d| carry rounding of
    about 6e-8 |d| [Goldberg 1991], and the path difference R - R0 inherits a
    few times that along the path direction, so the phase error is roughly
    k |d_parallel| x 1e-7: proportional to frequency x block size. Calibrated
    (empirically, tests/validate_numpy.py and the study in the README) on a
    3,600 km link with a 15 km receiver at 10-30 deg elevation, the worst case
    because the receiver then lies along the path: 1 km blocks give about
    1.1 deg at 5.8 GHz. Near nadir the error is 10-100x smaller.
    """
    return 1024.0 * (max_phase_deg / 1.1) * (5.8e9 / frequency)


class SampleSet:
    """Positions, normals and weights of a sample set, resident on the device.

    Frames: ``pos`` are float64 coordinates in the set's own frame, whose
    origin sits at ``origin`` (float64, global; frames are translated, not
    rotated). The set is split into sub-blocks of edge ``block`` metres (one
    block if None). Each block keeps a float64 origin at its sample centroid on
    the host, and the device holds only float32 offsets from it (``lpos``).
    A hop between two sets adds a float64 block-to-block path, so phase stays
    accurate however far apart the frames are (see ``block_size_for``).
    ``pos`` itself (float32, frame coordinates) is kept for ray tests and
    plane-wave / far-field phase, which work within one frame.

    Radiation rules as a source: ``facing=True`` samples radiate only into
    their front half-space (the PO rule for one-sided surfaces [AEE §7.11]).
    ``facing=False`` samples radiate everywhere, with shadow rays in every
    direction. ``back_free=True`` (with facing off) marks samples on a closed
    body whose current stands for the whole body by surface equivalence
    [AEE §7.8]: towards directions behind the sample (n . R < 0) the path
    runs through the body's interior, which is free space in the equivalent
    problem, so no shadow ray is traced there; in front of it rays are traced
    as usual. Used for Fock (creeping-wave) currents.

    Quadrature: each sample is a midpoint (centroid) quadrature node with
    weight ``w`` = area [Dunavant 1985]. Block origins at sample centroids
    keep offsets, and so float32 rounding, as small as possible [Higham
    ch. 1-2].
    """

    def __init__(self, xp, pos, nrm, w, n, geom_div=0, facing=True, origin=None, block=None,
                 back_free=False):
        pos, nrm, w = np.asarray(pos, float), np.asarray(nrm, float), np.asarray(w, float)
        self.n, self.geom_div, self.facing = int(n), int(geom_div), bool(facing)
        self.back_free = bool(back_free)
        self.origin = np.zeros(3) if origin is None else np.asarray(origin, float).reshape(3)
        self.pos = tuple(xp.f(pos[:, k]) for k in range(3))
        self.nrm = tuple(xp.f(nrm[:, k]) for k in range(3))
        self.w = xp.f(w)

        if block is None:
            blk = np.zeros(len(pos), np.int64)
            centres = pos.mean(axis=0, keepdims=True)
        else:
            cell = np.floor((pos - pos.min(axis=0)) / float(block)).astype(np.int64)
            _, blk = np.unique(cell, axis=0, return_inverse=True)
            blk = blk.ravel()
            centres = np.zeros((blk.max() + 1, 3))
            np.add.at(centres, blk, pos)
            centres /= np.bincount(blk)[:, None]
        local = pos - centres[blk]
        self.n_blocks = len(centres)
        self.block_origins = self.origin + centres          # float64, global, host only
        self.lpos = tuple(xp.f(local[:, k]) for k in range(3))
        self.blk = xp.u32(blk) if self.n_blocks > 1 else None
        self.radius = float(np.linalg.norm(local, axis=1).max()) if len(local) else 0.0

    def geom_index(self, b, i):
        """Index of sample i for batch b (geometry shared, or changing every geom_div batches)."""
        return i if self.geom_div == 0 else (b // self.geom_div) * self.n + i


def same_frame(a, b):
    """True if two sample sets share a frame origin (so ray tests can use frame coordinates)."""
    return np.array_equal(a.origin, b.origin)


class _Paths:
    """Float64 reference paths between the blocks of two sample sets, for one hop.

    For blocks (s, o): D0 = B_o - B_s, R0 = |D0|, u = D0 / R0, and
    ref = exp(-gamma R0) with gamma R0 reduced modulo 2 pi in float64.
    One block pair: passed as opaque constants. Several: uploaded as tables
    indexed s * n_bo + o.

    Precision: float64 holds gamma R0 to ~1e-16 gamma R0 (5e-8 rad at
    3,600 km and 5.8 GHz); the modular reduction happens before rounding to
    the device's complex64, so ref carries its phase to float32 precision
    whatever R0 is [Goldberg 1991]. The device works only with R - R0.
    """

    def __init__(self, xp, src, obs, med, max_bytes=MAX_PATH_TABLE_BYTES):
        D = obs.block_origins[None, :, :] - src.block_origins[:, None, :]
        R0 = np.linalg.norm(D, axis=2)
        u = np.divide(D, R0[..., None], out=np.zeros_like(D), where=R0[..., None] > 0)
        # one reference phasor per block pair, or per (block pair, frequency) for a sweep
        g = np.atleast_1d(med.gamma_h if med.per_batch else complex(med.gamma_c))
        ref = (np.exp(-g.real[None, :] * R0.reshape(-1, 1))
               * np.exp(-1j * np.mod(g.imag[None, :] * R0.reshape(-1, 1), 2 * np.pi)))
        self.n_bo = obs.n_blocks
        self.n_f = len(g)
        self.per_batch = bool(med.per_batch)
        self.single = R0.size == 1
        self.R0_min = float(R0.min())
        if self.single:
            self.u = tuple(xp.opaque_f(u[0, 0, k]) for k in range(3))
            self.R0 = xp.opaque_f(R0[0, 0])
            self.ref = xp.c(ref.ravel()) if self.per_batch else xp.opaque_c(ref[0, 0])
            return
        nbytes = (16 + 8 * self.n_f) * R0.size
        if nbytes > max_bytes:
            raise ValueError(f"path table of {src.n_blocks} x {obs.n_blocks} blocks needs "
                             f"{nbytes / 2**20:.0f} MiB; use a larger block size")
        self.u = tuple(xp.f(u[..., k].ravel()) for k in range(3))
        self.R0 = xp.f(R0.ravel())
        self.ref = xp.c(ref.ravel())


def _path_terms(xp, paths, ls, lo, bs, bo, active, b=None):
    """Distance, unit vector and R - R0 for local offsets ls (source) and lo (observer).

    With R_vec = R0 u + d and d = lo - ls,
        R^2 = R0^2 + 2 R0 u.d + |d|^2
        R - R0 = (R^2 - R0^2) / (R + R0) = (2 R0 u.d + |d|^2) / (R + R0)
    The second form never subtracts two nearly equal large numbers, so float32
    holds R - R0 to ~1e-7 of |d| rather than of R: the standard rewrite that
    removes subtractive cancellation [Higham ch. 1]. R itself (from the sum of
    squares) is accurate to ~1e-7 relative, enough for 1/R and the near-field
    terms; a rounding error in R0 cancels to first order between numerator
    and denominator. For a frequency sweep the reference phasor also depends
    on the batch b: ref index t * n_f + b.
    """
    d = (lo[0] - ls[0], lo[1] - ls[1], lo[2] - ls[2])
    if paths.single:
        u, R0 = paths.u, paths.R0
        ref = xp.gather_c(paths.ref, b, active) if paths.per_batch else paths.ref
    else:
        t = (0 if bs is None else bs * paths.n_bo) + (0 if bo is None else bo)
        u = gather3(xp, paths.u, t, active)
        R0 = xp.gather_f(paths.R0, t, active)
        ref = xp.gather_c(paths.ref, t * paths.n_f + b if paths.per_batch else t, active)
    num = R0 * (2.0 * P.dot(u, d)) + P.dot(d, d)
    R = xp.sqrt(xp.maximum(R0 * R0 + num, 0.0))
    return d, u, R0, ref, R, num


def _path_geometry(xp, paths, ls, lo, bs, bo, active, r_min, b=None):
    """(Rs, Rh, dR, ref, R) for the long-path formulation.

    Rs = max(R, r_min); unit vector Rh = (R0 u + d) / Rs (a direction error of
    ~1e-7 rad, harmless for amplitudes and polarisation); dR = R - R0
    (``_path_terms``); ref = exp(-gamma R0) from the host.
    """
    d, u, R0, ref, R, num = _path_terms(xp, paths, ls, lo, bs, bo, active, b)
    Rs = xp.maximum(R, r_min)
    dR = num * xp.rcp(Rs + R0)
    inv = xp.rcp(Rs)
    Rh = tuple((u[k] * R0 + d[k]) * inv for k in range(3))
    return Rs, Rh, dR, ref, R


def _uses_paths(src, obs):
    """Local hop (one frame, one shared block): plain float32 frame coordinates suffice."""
    return not (same_frame(src, obs) and src.n_blocks == 1 and obs.n_blocks == 1
                and np.array_equal(src.block_origins, obs.block_origins))


def _phase_error_warning(src, obs, med):
    """Warn when single-block sets are large enough for float32 offsets to cost phase."""
    big = [s for s in (src, obs) if s.n_blocks == 1]
    if not big:
        return
    est = 1.5 * (med.frequency / 5.8e9) * sum(s.radius for s in big) / 1448.0
    if est > 2.0:
        warnings.warn(f"single-block sample sets of radius {', '.join(f'{s.radius:.0f}' for s in big)} m "
                      f"may give ~{est:.0f} deg of float32 phase error at {med.frequency / 1e9:.2f} GHz "
                      f"(worst-case geometry); pass block={block_size_for(med.frequency):.0f}",
                      PrecisionWarning, stacklevel=3)


def upload_currents(xp, C):
    """Complex (N, 3) currents to three device arrays (or None)."""
    if C is None:
        return None
    C = np.asarray(C, complex)
    return tuple(xp.c(C[:, k]) for k in range(3))


def gather3(xp, arrs, idx, active=True):
    """Gather a real 3-vector stored as three arrays."""
    return tuple(xp.gather_f(a, idx, active) for a in arrs)


def gather3c(xp, arrs, idx, active=True):
    """Gather a complex 3-vector stored as three arrays (None passes through)."""
    if arrs is None:
        return None
    return tuple(xp.gather_c(a, idx, active) for a in arrs)


def choose_split(xp, n_out, n_src):
    """Split the source loop across lanes when there are too few outputs to fill the device.

    Each output's sum over sources becomes n_split partial sums added by a
    block sum. Besides filling the GPU, the two-level sum lowers the float32
    rounding bound from ~N eps to ~(N / n_split + n_split) eps [Higham ch. 4].
    """
    return int(max(1, min(n_src, xp.target_lanes // max(n_out, 1), 1024)))


def choose_tile(n_batch, src, obs, max_tile=MAX_TILE):
    """Largest tile <= max_tile that divides n_batch and every non-zero geom_div.

    No physics: batches in one tile share geometry, so one ray test and one
    set of Green's-function terms serve them all.
    """
    for t in range(max(1, min(max_tile, n_batch)), 0, -1):
        if n_batch % t == 0 and all(gd % t == 0 for gd in (src.geom_div, obs.geom_div) if gd):
            return t
    return 1


def _check_tile(n_tile, n_batch, src, obs):
    """Reject tiles that would straddle a change of geometry."""
    if n_tile < 1 or n_batch % n_tile:
        raise ValueError(f"n_tile={n_tile} must divide n_batch={n_batch}")
    for gd in (src.geom_div, obs.geom_div):
        if gd and gd % n_tile:
            raise ValueError(f"n_tile={n_tile} must divide geom_div={gd}")


def interleave_c(xp, parts, n_groups, n_inner):
    """Merge per-tile outputs into batch order.

    parts[j] is indexed g * n_inner + o; the result is indexed
    (g * n_tile + j) * n_inner + o, the layout every other kernel expects.
    """
    n_tile = len(parts)
    if n_tile == 1:
        return parts[0]
    n_part = n_groups * n_inner
    lane = xp.arange(n_part)
    g = lane // n_inner
    o = lane - g * n_inner
    re, im = xp.zeros_f(n_part * n_tile), xp.zeros_f(n_part * n_tile)
    for j, z in enumerate(parts):
        idx = (g * n_tile + j) * n_inner + o
        xp.scatter(re, xp.real(z), idx)
        xp.scatter(im, xp.imag(z), idx)
    return xp.cplx(re, im)


def apply_operator(xp, material, n, E, H, med, idx=None, active=True, batch=None):
    """Surface operator: incident (E, H) -> equivalent currents (J, M) at each sample.

    "pec": physical optics, J = 2 n x H [AEE §7.10-7.11]. "impedance":
    Leontovich surface with oblique TE/TM wave impedances [Senior & Volakis
    1995; AEE §14.2-14.3]. "cell_impedance": the same Leontovich operator
    with one impedance per sample, gathered with ``idx`` (the sample index
    of each lane within the material's array); samples whose impedance is
    exactly 0 get the PEC operator itself, so a PEC cell of a mixed surface
    carries the same current as a cell of an all-PEC surface for any
    illumination (the impedance operator at Zs = 0 equals it only for a
    locally plane wave). See ``physics.pec_currents`` and
    ``physics.impedance_currents``.
    """
    kind = material.get("type", "pec")
    if kind == "pec":
        return P.pec_currents(xp, n, E, H)
    if kind == "impedance":
        return P.impedance_currents(xp, n, E, H, material["_Zs"], med)
    if kind == "cell_impedance":
        if idx is None:
            raise ValueError("a cell_impedance material needs the sample index of each lane")
        Zs = xp.gather_c(material["_Zs"], idx, active)
        Jp, _ = P.pec_currents(xp, n, E, H)
        Ji, Mi = P.impedance_currents(xp, n, E, H, Zs, med)
        pec = (xp.abs(xp.real(Zs)) + xp.abs(xp.imag(Zs))) == 0.0
        zero = xp.czero()
        return (tuple(xp.select(pec, a, b) for a, b in zip(Jp, Ji)),
                tuple(xp.select(pec, zero, m) for m in Mi))
    if kind == "general":
        if idx is None:
            raise ValueError("a general material needs the sample index of each lane")
        return P.general_currents(xp, n, E, H, material["_dev"], idx, med, active, batch)
    raise ValueError(f"unknown material type {kind!r}")


def prepare_material(xp, material, med=None):
    """Copy a material dict, turning its constants into kernel parameters.

    One impedance becomes an opaque scalar (changing it does not recompile
    [Jakob et al. 2022]); per-cell impedances become a device array that the
    operator gathers per sample. A "general" material (tensor impedances and
    layer stacks, see ``physics.general_currents``) uploads its per-sample
    arrays and tabulates each stack's reflection coefficients at the
    frequency, or at every frequency of a sweep, of ``med``.
    """
    m = dict(material)
    if m.get("type") == "impedance":
        m["_Zs"] = xp.opaque_c(m["Zs"])
    elif m.get("type") == "cell_impedance":
        m["_Zs"] = xp.c(np.asarray(m["Zs"], complex))
    elif m.get("type") == "general" and "_dev" not in m:
        if med is None:
            raise ValueError("a general material needs the medium to tabulate its layer stacks")
        sweep = getattr(med, "per_batch", False)
        freqs = np.atleast_1d(med.frequencies if sweep else med.frequency)
        gammas = np.atleast_1d(med.gamma_h if sweep else med.gamma_c)
        etas = np.broadcast_to(med.eta_h if sweep else med.eta_c, gammas.shape)
        stacks = m["stacks"]
        cos_t = np.linspace(0.0, 1.0, P.N_THETA)
        g_te = np.zeros((len(freqs), max(len(stacks), 1), P.N_THETA), complex)
        g_tm = np.zeros_like(g_te)
        for b, (f, g, eta) in enumerate(zip(freqs, gammas, etas)):
            w = 2.0 * math.pi * f                                   # background eps_r, mu_r from gamma, eta
            mu_b = g * eta / (1j * w * 1.25663706127e-6)
            eps_b = g / (1j * w * 8.8541878188e-12 * eta)
            for k, st in enumerate(stacks):
                g_te[b, k], g_tm[b, k] = st.reflection(f, cos_t, eps_b, mu_b)
        Z = np.asarray(m["Z"], complex)
        axis = np.asarray(m["axis"], float)
        m["_dev"] = {"kind": xp.f(np.asarray(m["kind"], float)),
                     "Z": tuple(xp.c(Z[:, k]) for k in range(4)),
                     "axis": tuple(xp.f(axis[:, k]) for k in range(3)),
                     "row": xp.f(np.maximum(np.asarray(m["stack"]), 0).astype(float)),
                     "rows_per_batch": max(len(stacks), 1),
                     "g_te": xp.c(g_te.ravel()), "g_tm": xp.c(g_tm.ravel())}
    return m


def has_magnetic(material):
    """True if the material's operator returns magnetic currents (anything but PEC)."""
    return material.get("type", "pec") != "pec"


def lane_sample(xp, n, n_batch):
    """Sample index o of every lane in the (batch, sample) layout b * n + o."""
    lane = xp.arange(n_batch * n)
    return lane - (lane // n) * n


def add_vec(a, b):
    """Sum of two complex 3-vectors, either of which may be None (superposition of bounce orders)."""
    if a is None:
        return b
    if b is None:
        return a
    return tuple(x + y for x, y in zip(a, b))


def _pair_geometry(xp, ps, ns, po, no, active, r_min, src_facing, obs_facing):
    """Separation, clamped distance, unit vector and the facing / distance candidate mask.

    Facing tests: a source sample radiates only into its front half-space
    (n_s . R > 0) and an observer sample is illuminated only from its front
    (n_o . R < 0). These are the PO lit-region conditions for one-sided
    surfaces [AEE §7.11; Knott et al.]; they also drop self pairs and exactly
    grazing pairs (dot = 0), which would otherwise give singular or
    meaningless second-bounce fields. r_min excludes coincident samples.
    """
    d = (po[0] - ps[0], po[1] - ps[1], po[2] - ps[2])
    R = xp.sqrt(P.dot(d, d))
    Rs = xp.maximum(R, r_min)
    inv = xp.rcp(Rs)
    Rh = (d[0] * inv, d[1] * inv, d[2] * inv)
    cand = active & (R > r_min)
    if src_facing:
        cand = cand & (P.dot(ns, Rh) > 0.0)
    if obs_facing:
        cand = cand & (P.dot(no, Rh) < 0.0)
    return d, Rs, Rh, cand


# ----------------------------------------------------------------------------
# Visibility cache: one bit per (observer, source) pair
# ----------------------------------------------------------------------------
class Visibility:
    """Bitmask of visible pairs: bit (s & 31) of word o * n_words + (s >> 5).

    One bit per (observer, source) pair: 1 if the pair passes the facing and
    distance tests and the straight segment between them is unoccluded.
    Valid for every batch, bounce and frequency of a fixed geometry, since
    geometric visibility does not depend on them.
    """

    def __init__(self, words, n_obs, n_src, r_min, src_facing, obs_facing):
        self.words = words
        self.n_obs, self.n_src = int(n_obs), int(n_src)
        self.n_words = (self.n_src + 31) // 32
        self.r_min, self.src_facing, self.obs_facing = r_min, src_facing, obs_facing

    @property
    def nbytes(self):
        return 4 * self.n_obs * self.n_words


def visibility_bytes(n_obs, n_src):
    """Size of a visibility mask in bytes (one bit per pair, padded to 32-bit words)."""
    return 4 * n_obs * ((n_src + 31) // 32)


def build_visibility(xp, scene, src, obs, r_min=1e-5):
    """Trace every (observer, source) pair once; one kernel, no per-pair storage beyond the bits.

    Each lane owns one 32-bit word: one observer and 32 consecutive sources.
    The facing and minimum-distance tests are folded into the bits, so a hop
    that reads the mask skips them too.

    Shadow rays run from the source sample towards the observer and stop
    1e-5 R short of it, so the observer's own triangle (its sample is lifted
    1e-4 m off it) is not counted as an occluder: the usual offset guard
    against rounding-induced self-intersection [PBRT ch. 6]. Rays use the
    backend's BVH [Parker et al. 2010; Wald et al. 2014].
    """
    if src.geom_div or obs.geom_div:
        raise ValueError("the visibility cache needs geometry shared by all batches")
    if not same_frame(src, obs):
        raise ValueError("the visibility cache needs both sample sets in one frame")
    n_obs, n_src = obs.n, src.n
    n_words = (n_src + 31) // 32
    n_lanes = n_obs * n_words
    lane = xp.arange(n_lanes)
    o = lane // n_words
    base = (lane - o * n_words) * 32
    po = gather3(xp, obs.pos, o)
    no = gather3(xp, obs.nrm, o)

    def cond(j, word):
        return j < 32

    def body(j, word):
        i = base + j
        active = (j < 32) & (i < n_src)
        ps = gather3(xp, src.pos, i, active)
        ns = gather3(xp, src.nrm, i, active)
        _, Rs, Rh, cand = _pair_geometry(xp, ps, ns, po, no, active, r_min,
                                         src.facing, obs.facing)
        o_ray = _ray_origin(ps, ns, src.facing)
        vis = cand if scene is None else cand & ~xp.ray_occluded(
            scene, o_ray, Rh, _ray_length(Rs, src.facing), cand)
        return j + 1, xp.set_bit(word, j, vis)

    words = xp.while_loop((xp.zeros_u(n_lanes), xp.zeros_u(n_lanes)), cond, body)[1]
    xp.eval(words)
    return Visibility(words, n_obs, n_src, r_min, src.facing, obs.facing)


def visibility_for(xp, scene, src, obs, enabled=True, max_bytes=MAX_VIS_BYTES, r_min=1e-5):
    """A visibility cache when it is valid and fits in memory, else None (rays traced inline).

    Valid only for geometry shared by all batches in one frame (target to
    target). Results are identical either way; the cache only saves rays.
    """
    if not enabled or scene is None or src.geom_div or obs.geom_div:
        return None
    nbytes = visibility_bytes(obs.n, src.n)
    if nbytes > max_bytes:
        warnings.warn(f"visibility mask would need {nbytes / 2**30:.1f} GiB "
                      f"(> {max_bytes / 2**30:.1f} GiB); tracing rays inline instead",
                      LyceanEMWarning, stacklevel=3)
        return None
    return build_visibility(xp, scene, src, obs, r_min)


def _check_vis(vis, src, obs, r_min):
    """Make sure a visibility cache matches the hop it is used in."""
    if src.geom_div or obs.geom_div:
        raise ValueError("a visibility cache only applies to geometry shared by all batches")
    if (vis.n_obs, vis.n_src) != (obs.n, src.n):
        raise ValueError(f"visibility cache is {vis.n_obs} x {vis.n_src}, hop is {obs.n} x {src.n}")
    if (vis.r_min, vis.src_facing, vis.obs_facing) != (r_min, src.facing, obs.facing):
        raise ValueError("visibility cache was built with different facing / r_min settings")


# ----------------------------------------------------------------------------
# The fused hop: visibility + propagation in one kernel
# ----------------------------------------------------------------------------
def _facing(xp, cand, ns, no, Rh, src_facing, obs_facing):
    """PO facing tests (see ``_pair_geometry``) for the long-path formulation."""
    if src_facing:
        cand = cand & (P.dot(ns, Rh) > 0.0)
    if obs_facing:
        cand = cand & (P.dot(no, Rh) < 0.0)
    return cand


def _check_scene_frames(scene, src, obs):
    """Ray tests need one common float32 frame; hops between frames are free space."""
    if scene is not None and not same_frame(src, obs):
        raise ValueError("ray tests need both sample sets in one frame; a hop between frames "
                         "(e.g. space to ground) is free space: pass scene=None")


def hop(xp, scene, src, J, M, obs, n_batch, med, n_split=None, r_min=1e-5, n_tile=None,
        vis=None):
    """Fields (E, H) at every (batch, observer) from source currents (J, M).

    One kernel (plus a tiny reorder when n_tile > 1). Lane order of the result:
    b * obs.n + o.
    n_tile : batches per lane (default: ``choose_tile``). Rays and Green's terms
             are computed once per pair per tile.
    vis    : optional ``Visibility``; when given, no rays are traced.
    Between different frames or blocks the phase uses the float64 block-to-block
    path plus float32 offsets (``_Paths``); within one block, plain coordinates.

    Physics: for every observer o and batch b,
        E_b(o) = sum_s v(s, o) [E of point currents J_b(s) w_s, M_b(s) w_s at s]
    and likewise H, with the exact point-current fields of
    ``physics.pair_coefficients`` and v the visibility (facing tests and
    shadow ray). This is midpoint quadrature of the Stratton-Chu / Love
    equivalence integral [AEE §6.8, §7.8; Stratton & Chu 1939], or of Smythe's
    first-kind Rayleigh-Sommerfeld integral when only M = 2 E x n is given
    [Smythe 1947]. It holds at any range: there is no far-field or Fresnel
    approximation, so it serves near-field coupling, bounce-to-bounce
    transfer and long links alike. Accuracy is set by the sampling: the
    midpoint rule converges as h^2 [Dunavant 1985], and lambda/10 sampling
    gives about 0.25 dB on the plate test. Self and near-singular terms
    (R comparable to a cell) are not integrated analytically; the facing
    tests exclude coplanar pairs instead [Wilton et al. 1984; Graglia 1993
    for the analytic treatment].
    """
    n_obs, n_src = obs.n, src.n
    if med.per_batch:                 # each batch has its own frequency: nothing to share
        if n_tile not in (None, 1):
            raise ValueError("a frequency sweep runs one batch per lane (n_tile=1)")
        n_tile = 1
    if n_tile is None:
        n_tile = choose_tile(n_batch, src, obs)
    _check_tile(n_tile, n_batch, src, obs)
    _check_scene_frames(scene, src, obs)
    if vis is not None:
        _check_vis(vis, src, obs, r_min)
    long_path = _uses_paths(src, obs)
    if long_path:
        paths = _Paths(xp, src, obs, med)
        _phase_error_warning(src, obs, med)
    n_groups = n_batch // n_tile
    n_out = n_groups * n_obs
    if n_split is None:
        n_split = choose_split(xp, n_out, n_src)
    n_lanes = n_out * n_split

    lane = xp.arange(n_lanes)
    q = lane // n_split                       # flat (tile, observer)
    s0 = lane - q * n_split                   # this lane's first source
    g = q // n_obs
    o = q - g * n_obs
    b0 = g * n_tile                           # first batch of the tile
    og = obs.geom_index(b0, o)
    no = gather3(xp, obs.nrm, og)
    use_rays = vis is None
    trace = use_rays and scene is not None
    if long_path:
        lo = gather3(xp, obs.lpos, og)
        bo = None if obs.blk is None else xp.gather_u(obs.blk, og)
    if not long_path or trace:
        po = gather3(xp, obs.pos, og)
    src_geom_base = None if src.geom_div == 0 else (b0 // src.geom_div) * n_src
    has_J, has_M = J is not None, M is not None
    med_l = med.at(xp, b0)                 # per-lane constants for a sweep, else med itself
    zero = xp.czero()

    def cond(i, *acc):
        return i < n_src

    def body(i, *acc):
        active = i < n_src
        ig = i if src_geom_base is None else src_geom_base + i
        ns = gather3(xp, src.nrm, ig, active)
        w = xp.gather_f(src.w, ig, active)
        if not long_path or trace:
            ps = gather3(xp, src.pos, ig, active)
        if long_path:
            ls = gather3(xp, src.lpos, ig, active)
            bs = None if src.blk is None else xp.gather_u(src.blk, ig, active)
            Rs, Rh, dR, ref, R = _path_geometry(xp, paths, ls, lo, bs, bo, active, r_min, b0)
            cand = _facing(xp, active & (R > r_min), ns, no, Rh,
                           src.facing and use_rays, obs.facing and use_rays)
        else:
            _, Rs, Rh, cand = _pair_geometry(xp, ps, ns, po, no, active, r_min,
                                             src.facing and use_rays, obs.facing and use_rays)
            dR = ref = None
        if not use_rays:
            word = xp.gather_u(vis.words, o * vis.n_words + (i >> 5), active)
            v = active & xp.has_bit(word, i & 31)
        elif trace:
            test = cand & (P.dot(ns, Rh) > 0.0) if src.back_free else cand
            v = cand & ~xp.ray_occluded(scene, _ray_origin(ps, ns, src.facing), Rh,
                                        _ray_length(Rs, src.facing), test)
        else:
            v = cand

        co = P.pair_coefficients(xp, Rs, w, med_l, has_J, has_M, dR, ref)   # once per pair
        new = []
        for j in range(n_tile):                                   # every batch in the tile
            ic = (b0 + j) * n_src + i
            dE, dH = P.radiate_with(xp, Rh, co, gather3c(xp, J, ic, active),
                                    gather3c(xp, M, ic, active))
            a = acc[6 * j: 6 * j + 6]
            new += [a[k] + xp.select(v, val, zero) for k, val in enumerate(dE + dH)]
        return (i + n_split, *new)

    state = (s0,) + tuple(xp.zeros_c(n_lanes) for _ in range(6 * n_tile))
    out = xp.while_loop(state, cond, body)[1:]
    if n_split > 1:
        out = tuple(xp.block_sum_c(f, n_split) for f in out)
    fields = tuple(interleave_c(xp, [out[6 * j + k] for j in range(n_tile)], n_groups, n_obs)
                   for k in range(6))
    return fields[:3], fields[3:]


# ----------------------------------------------------------------------------
# Tile sources: sub-arrays radiating as patterned point sources
# ----------------------------------------------------------------------------
class TileArray:
    """Rectangular sub-arrays (tiles), each radiating as one point source with a pattern.

    Each tile is nx x ny Huygens elements of spacing dx, dy in its (u, v)
    plane, normal n, aperture field ``pol[0] u + pol[1] v`` (V/m, complex, so
    (1, -1j)/sqrt(2) is circular). Its far-field vector is the element pattern
    times the array factor, steered within the tile towards a per-batch
    direction; a per-batch, per-tile complex weight sets the inter-tile phase
    (focusing) and amplitude taper. Valid beyond each tile's far-field distance
    2 D^2 / lambda (about 4-8 km for 10 m tiles at 5.8 GHz); the sum over tiles
    is exact, so the receiver may sit in the Fresnel zone of the whole aperture.

    Grounding: pattern multiplication [AT §6.2] (tile pattern = Huygens
    element pattern [AT ch. 12; AEE §7.8] x planar array factor [AT §6.3,
    §6.10]) and the far-field boundary 2 D^2 / lambda [IEEE Std 145; AT
    §2.2.4]. Sub-array decomposition and its grating (quantisation) lobes:
    [Mailloux 2017]. Mutual coupling between elements is not modelled; the
    elements are isolated Huygens sources [Pozar 1994 for embedded patterns].
    """

    def __init__(self, xp, centres, normals, u_axes, nx, ny, dx, dy, pol=(1.0, 0.0),
                 origin=None, block=None, facing=True):
        centres, normals = np.asarray(centres, float), np.asarray(normals, float)
        normals = normals / np.linalg.norm(normals, axis=1, keepdims=True)
        u = np.asarray(u_axes, float)
        u = u - np.sum(u * normals, axis=1, keepdims=True) * normals
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        self.n = len(centres)
        self.samples = SampleSet(xp, centres, normals, np.ones(self.n), self.n,
                                 facing=facing, origin=origin, block=block)
        self.u = tuple(xp.f(u[:, k]) for k in range(3))
        self.nx, self.ny, self.dx, self.dy = int(nx), int(ny), float(dx), float(dy)
        self.pol = (complex(pol[0]), complex(pol[1]))
        self.diameter = float(np.hypot(nx * dx, ny * dy))
        self.area = nx * dx * ny * dy

    def far_field_distance(self, wavelength):
        """2 D^2 / lambda for the tile diagonal D [IEEE Std 145]."""
        return 2.0 * self.diameter ** 2 / wavelength


def upload_weights(xp, weights):
    """Per-batch, per-tile complex weights, shape (n_batch, n_tiles)."""
    return xp.c(np.asarray(weights, complex).ravel())


def upload_directions(xp, dirs):
    """Unit direction vectors (N, 3) to three device arrays (normalised on the host)."""
    dirs = np.asarray(dirs, float)
    dirs = dirs / np.linalg.norm(dirs, axis=1, keepdims=True)
    return tuple(xp.f(dirs[:, k]) for k in range(3))


def tile_hop(xp, tiles, weights, steer, obs, n_batch, med, n_split=None, r_min=1e-3,
             n_tile=None, steer_per_tile=False):
    """Fields (E, H) at every (batch, observer) from a TileArray. One kernel, no ray tests.

    weights : ``upload_weights`` of shape (n_batch, n_tiles)
    steer   : ``upload_directions`` of shape (n_batch, 3), the direction every tile
              steers its own beam to (global frame), or with steer_per_tile=True
              shape (n_batch * n_tiles, 3), one direction per tile (e.g. each
              tile at the focus). Shared steering approximates a focusing phase
              piecewise-linearly, which raises the tile-lattice grating lobes.
    Lane order of the result: b * obs.n + o.

    Physics: each tile t radiates
        E_t(r) = a_bt AF_t(r_hat) F_e(r_hat) exp(-gamma R) / R,   H_t = r_hat x E_t / eta
    with F_e the far-field vector of one Huygens element (J = -e/eta,
    M = e x n, area dx dy) [AEE §6.7, §7.8], AF_t the product of two
    Dirichlet kernels steered to s (progressive phase -k x.s within the tile)
    [AT §6.3, §6.10], and the exact distance R from the long-path
    formulation. The tile's near-field terms are dropped (far zone of each
    tile); the inter-tile sum keeps exact distances and phases, which is what
    a Fresnel-zone (focused) beam needs [AT §2.2.4; Goubau & Schwering 1961].
    Validated against explicit Huygens elements through ``hop`` (3.8e-4 of
    peak) and against the on-axis aperture gain 4 pi A / lambda^2 [AT ch. 12].
    Array-factor arguments carry ~1e-7 of direction error, so float32 is good
    for tiles up to about 1 km across at 5.8 GHz (phase error k D x 6e-8).
    """
    src = tiles.samples
    n_obs, n_src = obs.n, src.n
    lam = 2 * np.pi / med.k_value
    paths = _Paths(xp, src, obs, med)
    if paths.R0_min - src.radius - obs.radius < tiles.far_field_distance(lam):
        warnings.warn(f"observers may be closer than the tile far-field distance "
                      f"{tiles.far_field_distance(lam):.0f} m; tile patterns are not valid there",
                      NearFieldWarning, stacklevel=3)
    _phase_error_warning(src, obs, med)
    if n_tile is None:
        n_tile = choose_tile(n_batch, src, obs)
    _check_tile(n_tile, n_batch, src, obs)
    n_groups = n_batch // n_tile
    n_out = n_groups * n_obs
    if n_split is None:
        n_split = choose_split(xp, n_out, n_src)
    n_lanes = n_out * n_split

    lane = xp.arange(n_lanes)
    q = lane // n_split
    s0 = lane - q * n_split
    g = q // n_obs
    o = q - g * n_obs
    b0 = g * n_tile
    lo = gather3(xp, obs.lpos, o)
    bo = None if obs.blk is None else xp.gather_u(obs.blk, o)
    sdir = None if steer_per_tile else [gather3(xp, steer, b0 + j) for j in range(n_tile)]
    pol_u, pol_v = xp.opaque_c(tiles.pol[0]), xp.opaque_c(tiles.pol[1])
    neg_inv_eta = xp.opaque_c(-1.0 / med.eta_c)
    kdx, kdy = med.k * tiles.dx, med.k * tiles.dy
    zero = xp.czero()

    def cond(i, *acc):
        return i < n_src

    def body(i, *acc):
        active = i < n_src
        lt = gather3(xp, src.lpos, i, active)
        bt = None if src.blk is None else xp.gather_u(src.blk, i, active)
        nt = gather3(xp, src.nrm, i, active)
        ut = gather3(xp, tiles.u, i, active)
        vt = P.cross(nt, ut)
        Rs, Rh, dR, ref, R = _path_geometry(xp, paths, lt, lo, bt, bo, active, r_min)
        v = active & (R > r_min)
        if src.facing:
            v = v & (P.dot(nt, Rh) > 0.0)

        # element far-field vector (Huygens: J = -e/eta, M = e x n), once per pair
        e = tuple(P.rmul(xp, pol_u, ut[k]) + P.rmul(xp, pol_v, vt[k]) for k in range(3))
        Je = tuple(c * neg_inv_eta for c in e)
        Me = tuple(-c for c in P.rcross_c(xp, nt, e))
        Fe = P.far_field_vector(xp, Rh, Je, Me, tiles.dx * tiles.dy, med)
        Hf = tuple(c * med.inv_eta for c in P.rcross_c(xp, Rh, Fe))
        gw = P.spherical_wave(xp, Rs, med, dR, ref)
        ux, uy = P.dot(Rh, ut), P.dot(Rh, vt)

        new = []
        for j in range(n_tile):
            s = gather3(xp, steer, (b0 + j) * n_src + i, active) if steer_per_tile else sdir[j]
            af = (P.dirichlet(xp, tiles.nx, (ux - P.dot(s, ut)) * kdx)
                  * P.dirichlet(xp, tiles.ny, (uy - P.dot(s, vt)) * kdy))
            a = xp.gather_c(weights, (b0 + j) * n_src + i, active)
            c = a * P.rmul(xp, gw, af)
            vals = tuple(c * f for f in Fe) + tuple(c * h for h in Hf)
            acc_j = acc[6 * j: 6 * j + 6]
            new += [acc_j[k] + xp.select(v, vals[k], zero) for k in range(6)]
        return (i + n_split, *new)

    state = (s0,) + tuple(xp.zeros_c(n_lanes) for _ in range(6 * n_tile))
    out = xp.while_loop(state, cond, body)[1:]
    if n_split > 1:
        out = tuple(xp.block_sum_c(f, n_split) for f in out)
    fields = tuple(interleave_c(xp, [out[6 * j + k] for j in range(n_tile)], n_groups, n_obs)
                   for k in range(6))
    return fields[:3], fields[3:]


def tile_elements(tiles_host, weights, steer_dir, k):
    """Explicit Huygens elements equivalent to a tile array, for one batch (host, float64).

    tiles_host: dict with centres, normals, u, nx, ny, dx, dy, pol; steer_dir is one
    direction or one per tile. Returns
    positions, normals, areas, J, M. Used to validate ``tile_hop`` with ``hop``.

    Each element carries Huygens currents J = -e/eta, M = e x n [AEE §7.8;
    AT §12.2] times the tile weight and the steering phase exp(-j k x_m . s)
    [AT §6.3]. Radiated through the full near-field propagator, they give an
    independent reference for the array-factor model.
    """
    c, n, u = (np.asarray(tiles_host[x], float) for x in ("centres", "normals", "u"))
    n = n / np.linalg.norm(n, axis=1, keepdims=True)
    u = u - np.sum(u * n, 1, keepdims=True) * n
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    v = np.cross(n, u)
    nx, ny, dx, dy = (tiles_host[x] for x in ("nx", "ny", "dx", "dy"))
    pu, pv = tiles_host["pol"]
    s_all = np.asarray(steer_dir, float).reshape(-1, 3)
    s_all = np.broadcast_to(s_all / np.linalg.norm(s_all, axis=1, keepdims=True), (len(c), 3))
    mx = (np.arange(nx) - (nx - 1) / 2) * dx
    my = (np.arange(ny) - (ny - 1) / 2) * dy
    MX, MY = (a.ravel() for a in np.meshgrid(mx, my, indexing="ij"))
    pos, nrm, J, M = [], [], [], []
    eta = 376.730313412
    for t in range(len(c)):
        offs = MX[:, None] * u[t] + MY[:, None] * v[t]
        phase = np.exp(-1j * k * (offs @ s_all[t])) * weights[t]
        e = pu * u[t] + pv * v[t]
        pos.append(c[t] + offs)
        nrm.append(np.repeat(n[t][None], len(offs), 0))
        J.append(-(e / eta)[None] * phase[:, None])
        M.append(np.cross(e, n[t])[None] * phase[:, None])
    pos, nrm, J, M = (np.vstack(x) for x in (pos, nrm, J, M))
    return pos, nrm, np.full(len(pos), dx * dy), J, M


# ----------------------------------------------------------------------------
# Far field over a grid of directions, projected area, materials per sample
# ----------------------------------------------------------------------------
def far_field(xp, scene, src, J, M, dirs, n_batch, med, n_split=None, n_tile=None,
              origin=(0.0, 0.0, 0.0)):
    """Far-field vectors F[b, d] of per-batch currents, for every direction d. One kernel.

    F_b(r_d) = sum_s v(s, d) (-jk/4 pi) w_s [eta J_perp + M x r_d] exp(+jk r_d . (p_s - origin))
    with E = F exp(-jkr)/r [AEE §6.7]. v is the visibility of direction d
    from sample s: the facing test n_s . r_d > 0 (sources radiate into their
    front half-space) and, with a scene, a shadow ray from p_s along r_d to
    infinity [AEE §7.11]. Lossless background (real k), as far fields require.
    Lane order of the result: b * n_dir + d. Directions are three device
    arrays; positions are frame coordinates and the phase reference is
    ``origin`` in the same frame.
    """
    n_dir, n_src = len_of(xp, dirs[0]), src.n
    if med.per_batch:
        n_tile = 1
    if n_tile is None:
        n_tile = choose_tile(n_batch, src, src)
    if n_batch % n_tile or (src.geom_div and src.geom_div % n_tile):
        raise ValueError(f"n_tile={n_tile} must divide n_batch and geom_div")
    n_groups = n_batch // n_tile
    n_out = n_groups * n_dir
    if n_split is None:
        n_split = choose_split(xp, n_out, n_src)
    n_lanes = n_out * n_split
    lane = xp.arange(n_lanes)
    q = lane // n_split
    s0 = lane - q * n_split
    g = q // n_dir
    d = q - g * n_dir
    b0 = g * n_tile
    r = gather3(xp, dirs, d)
    med_l = med.at(xp, b0)
    src_geom_base = None if src.geom_div == 0 else (b0 // src.geom_div) * n_src
    ox, oy, oz = (float(c) for c in origin)
    zero = xp.czero()

    def cond(i, *acc):
        return i < n_src

    def body(i, *acc):
        active = i < n_src
        ig = i if src_geom_base is None else src_geom_base + i
        ps = gather3(xp, src.pos, ig, active)
        ns = gather3(xp, src.nrm, ig, active)
        w = xp.gather_f(src.w, ig, active)
        cand = active & (P.dot(ns, r) > 0.0) if src.facing else active
        test = cand & (P.dot(ns, r) > 0.0) if src.back_free else cand
        v = cand if scene is None else cand & ~xp.ray_occluded(scene, _ray_origin(ps, ns, src.facing),
                                                               r, BIG, test)
        coef = P.far_field_coef(xp, r, (ps[0] - ox, ps[1] - oy, ps[2] - oz), w, med_l)
        new = []
        for j in range(n_tile):
            ic = (b0 + j) * n_src + i
            br = P.ff_bracket(xp, r, gather3c(xp, J, ic, active), gather3c(xp, M, ic, active), med_l)
            a = acc[3 * j: 3 * j + 3]
            new += [a[k] + xp.select(v, coef * br[k], zero) for k in range(3)]
        return (i + n_split, *new)

    state = (s0,) + tuple(xp.zeros_c(n_lanes) for _ in range(3 * n_tile))
    out = xp.while_loop(state, cond, body)[1:]
    if n_split > 1:
        out = tuple(xp.block_sum_c(f, n_split) for f in out)
    return tuple(interleave_c(xp, [out[3 * j + k] for j in range(n_tile)], n_groups, n_dir)
                 for k in range(3))


def projected_area(xp, scene, src, dirs, n_split=None):
    """Visible projected area of an aperture towards every direction. One kernel.

    A_proj(r_d) = sum_s w_s max(0, n_s . r_d) v(s, d), the area of the
    aperture seen from direction d with shadowing by the scene. Hannan's
    effective-area bound then gives the maximum directivity
    D_max = 4 pi A_proj / lambda^2 for a uniformly excited, phase-steered
    aperture [AT ch. 12; Hannan 1964].
    """
    n_dir, n_src = len_of(xp, dirs[0]), src.n
    if n_split is None:
        n_split = choose_split(xp, n_dir, n_src)
    lane = xp.arange(n_dir * n_split)
    d = lane // n_split
    s0 = lane - d * n_split
    r = gather3(xp, dirs, d)

    def cond(i, acc):
        return i < n_src

    def body(i, acc):
        active = i < n_src
        ps = gather3(xp, src.pos, i, active)
        ns = gather3(xp, src.nrm, i, active)
        w = xp.gather_f(src.w, i, active)
        c = P.dot(ns, r)
        cand = active & (c > 0.0)
        v = cand if scene is None else cand & ~xp.ray_occluded(scene, _ray_origin(ps, ns, True),
                                                               r, BIG, cand)
        return i + n_split, acc + xp.select(v, w * c, 0.0)

    out = xp.while_loop((s0, xp.zeros_f(n_dir * n_split)), cond, body)[1]
    return xp.block_sum_f(out, n_split) if n_split > 1 else out


def apply_materials(xp, materials, mat_id, n, E, H, med):
    """Surface operators for samples with mixed materials: each operator, then select by id.

    materials: list of prepared material dicts; mat_id: per-lane material
    index (device UInt32) or None for a single material. Each operator is
    the local tangent-plane model of ``apply_operator`` [AEE §7.10-7.11;
    Senior & Volakis 1995].
    """
    if len(materials) == 1:
        return apply_operator(xp, materials[0], n, E, H, med)
    J = M = None
    zero = xp.czero()
    for k, mat in enumerate(materials):
        Jk, Mk = apply_operator(xp, mat, n, E, H, med)
        sel = mat_id == k
        pick = lambda new, old: tuple(xp.select(sel, a, (zero if old is None else b))  # noqa: E731
                                      for a, b in zip(new, old or (None,) * 3))
        if Jk is not None:
            J = pick(Jk, J)
        if Mk is not None:
            M = pick(Mk, M)
    return J, M


def len_of(xp, a):
    """Length of a device or host array."""
    try:
        return len(a)
    except TypeError:
        return int(xp.to_numpy(a).shape[0])


def lane_normals(xp, obs, n_batch):
    """Observer normals laid out per (batch, observer), for the surface operator."""
    lane = xp.arange(n_batch * obs.n)
    b = lane // obs.n
    o = lane - b * obs.n
    return gather3(xp, obs.nrm, obs.geom_index(b, o))


# ----------------------------------------------------------------------------
# Near-field monostatic sweep: horn -> target (-> target ...) -> horn
# ----------------------------------------------------------------------------
def horn_monostatic(xp, scene, target, horn, J_horn, M_horn, n_pose, med, material,
                    n_pol=2, n_bounces=1, cache_visibility=True, max_vis_bytes=MAX_VIS_BYTES):
    """Reaction V[pose, rx, tx] for a horn that moves to each look direction.

    Launches: one hop per bounce order (each with its surface operator fused),
    then one hop back to the horn with the reaction and reduction fused. With
    two or more bounces the target-to-target visibility is traced once and
    shared by every bounce, pose and polarisation.

    Physics: the horn aperture radiates its Huygens currents into the target
    (near-field hop, no far-field assumption), the surface operator gives PO
    currents, further bounces apply iterative PO [Obelleiro et al. 1995], and
    the scattered field is received by reaction with the horn's own currents,
    V_rx,tx = sum over aperture (E . J_rx - H . M_rx) w [Rumsey 1954; AEE
    §7.5-7.6]. This models a chamber or near-field measurement directly
    instead of assuming plane-wave illumination [Knott, RCS Measurements 1993].
    """
    n_batch = n_pose * n_pol
    material = prepare_material(xp, material, med)
    nt = lane_normals(xp, target, n_batch)

    oi = lane_sample(xp, target.n, n_batch)

    E, H = hop(xp, scene, horn, J_horn, M_horn, target, n_batch, med)
    J, M = apply_operator(xp, material, nt, E, H, med, oi)
    J_tot, M_tot = J, M
    vis = visibility_for(xp, scene, target, target, cache_visibility and n_bounces >= 2,
                         max_vis_bytes)
    for _ in range(2, n_bounces + 1):
        xp.eval(*(J or ()), *(M or ()))
        E, H = hop(xp, scene, target, J, M, target, n_batch, med, vis=vis)
        J, M = apply_operator(xp, material, nt, E, H, med, oi)
        J_tot, M_tot = add_vec(J_tot, J), add_vec(M_tot, M)
    xp.eval(*(J_tot or ()), *(M_tot or ()))

    E2, H2 = hop(xp, scene, target, J_tot, M_tot, horn, n_batch, med)

    n_h = horn.n
    lane = xp.arange(n_batch * n_h)
    b = lane // n_h
    k = lane - b * n_h
    pose = b // n_pol
    w = xp.gather_f(horn.w, pose * n_h + k)
    outs = []
    for rx in range(n_pol):
        idx = (pose * n_pol + rx) * n_h + k
        val = P.reaction_term(xp, E2, H2, gather3c(xp, J_horn, idx),
                              gather3c(xp, M_horn, idx), w)
        re, im = xp.zeros_f(n_batch), xp.zeros_f(n_batch)
        xp.scatter_add(re, xp.real(val), b)
        xp.scatter_add(im, xp.imag(val), b)
        outs += [re, im]
    xp.eval(*outs)
    V = np.zeros((n_pose, n_pol, n_pol), complex)       # [pose, rx, tx]
    for rx in range(n_pol):
        v = xp.to_numpy(outs[2 * rx]) + 1j * xp.to_numpy(outs[2 * rx + 1])
        V[:, rx, :] = v.reshape(n_pose, n_pol)
    return V


# ----------------------------------------------------------------------------
# Plane-wave (far-field) monostatic RCS
# ----------------------------------------------------------------------------
class Looks:
    """Look directions and their H (phi_hat) / V (theta_hat) polarisations, on the device.

    The (H, V) = (phi_hat, theta_hat) basis with the same vectors for transmit
    and receive is the backscatter-alignment (BSA) convention [Lee & Pottier
    2009; AEE §4.4].
    """

    def __init__(self, xp, r, t, p):
        self.n = len(r)
        self.r = tuple(xp.f(r[:, k]) for k in range(3))
        self.t = tuple(xp.f(t[:, k]) for k in range(3))
        self.p = tuple(xp.f(p[:, k]) for k in range(3))


def _look_frame(xp, looks, look):
    """(r, theta, phi) unit vectors of the given looks."""
    return gather3(xp, looks.r, look), gather3(xp, looks.t, look), gather3(xp, looks.p, look)


def plane_wave_monostatic(xp, scene, target, looks, med, material, n_split=None):
    """Single-bounce PO RCS: incidence, visibility, operator and radiation in ONE kernel.

    Each lane handles one look and both transmit polarisations, so the
    illumination ray is traced once per (look, sample). ``material`` may be
    PEC, one impedance or one impedance per sample ("cell_impedance",
    gathered inside the loop).
    Returns S[look, rx, tx] (complex, sqrt(m^2), phase referenced to the origin);
    sigma = |S|^2.

    Physics: plane-wave incidence from r (k = -r), PO currents on lit,
    unshadowed samples (``apply_operator``), and the far-zone radiation
    integral back along r (``physics.far_field_term``). With unit incident
    field, sigma = lim 4 pi r^2 |E_s|^2 = 4 pi |F . e_rx|^2 [AEE §6.7, §11.3;
    Knott et al.; IEEE Std 1502]. Validated against the analytic PO plate
    RCS, 4 pi A^2 / lambda^2 cos^2 sinc^2 [AEE §11.3].
    """
    material = prepare_material(xp, material, med)
    n_look, n_t = looks.n, target.n
    if n_split is None:
        n_split = choose_split(xp, n_look, n_t)
    lane = xp.arange(n_look * n_split)
    look = lane // n_split
    s0 = lane - look * n_split
    r, t, p = _look_frame(xp, looks, look)
    k_hat = (-r[0], -r[1], -r[2])
    zero = xp.czero()

    def cond(i, *acc):
        return i < n_t

    def body(i, *acc):
        active = i < n_t
        pos = gather3(xp, target.pos, i, active)
        n = gather3(xp, target.nrm, i, active)
        w = xp.gather_f(target.w, i, active)
        cand = active & (P.dot(n, r) > 0.0)
        vis = cand if scene is None else cand & ~xp.ray_occluded(scene, pos, r, BIG, cand)
        new = []
        for tx, e in enumerate((p, t)):                 # H then V, same ray
            E, H = P.plane_wave(xp, pos, k_hat, e, med)
            Jc, Mc = apply_operator(xp, material, n, E, H, med, i, active)
            dF = P.far_field_term(xp, r, pos, Jc, Mc, w, med)
            new += [acc[3 * tx + k] + xp.select(vis, dF[k], zero) for k in range(3)]
        return (i + n_split, *new)

    state = (s0,) + tuple(xp.zeros_c(n_look * n_split) for _ in range(6))
    F = xp.while_loop(state, cond, body)[1:]
    if n_split > 1:
        F = tuple(xp.block_sum_c(f, n_split) for f in F)
    return _project_S(xp, looks, (F[0:3], F[3:6]))


def plane_wave_currents(xp, scene, target, looks, med, material):
    """Illuminated currents J, M per (batch, sample); one ray per (look, sample) for both pols.

    First-order PO currents (``apply_operator``) where n . r > 0 and the
    shadow ray towards the source is clear [AEE §7.10-7.11; Knott et al.].
    """
    material = prepare_material(xp, material, med)
    n_look, n_t = looks.n, target.n
    lane = xp.arange(n_look * n_t)
    look = lane // n_t
    o = lane - look * n_t
    r, t, p = _look_frame(xp, looks, look)
    k_hat = (-r[0], -r[1], -r[2])
    pos = gather3(xp, target.pos, o)
    n = gather3(xp, target.nrm, o)
    cand = P.dot(n, r) > 0.0
    vis = cand if scene is None else cand & ~xp.ray_occluded(scene, pos, r, BIG, cand)
    zero = xp.czero()
    Js, Ms = [], []
    for e in (p, t):
        E, H = P.plane_wave(xp, pos, k_hat, e, med)
        Jc, Mc = apply_operator(xp, material, n, E, H, med, o)
        Js.append(None if Jc is None else tuple(xp.select(vis, c, zero) for c in Jc))
        Ms.append(None if Mc is None else tuple(xp.select(vis, c, zero) for c in Mc))
    merge = lambda C: None if C[0] is None else tuple(          # noqa: E731
        interleave_c(xp, [C[0][k], C[1][k]], n_look, n_t) for k in range(3))
    return merge(Js), merge(Ms)


def far_field_monostatic(xp, scene, target, looks, J, M, med, n_split=None):
    """Radiate per-batch currents back along each look direction (one kernel, one ray per pair).

    Far-zone radiation integral of the currents [AEE §6.7], restricted to
    samples that see the receiver (facing test and shadow ray): the PO
    reception condition, by reciprocity the same lit region as for
    transmission [AEE §7.5; Knott et al.].
    """
    n_look, n_t = looks.n, target.n
    if n_split is None:
        n_split = choose_split(xp, n_look, n_t)
    lane = xp.arange(n_look * n_split)
    look = lane // n_split
    s0 = lane - look * n_split
    r, _, _ = _look_frame(xp, looks, look)
    zero = xp.czero()

    def cond(i, *acc):
        return i < n_t

    def body(i, *acc):
        active = i < n_t
        pos = gather3(xp, target.pos, i, active)
        n = gather3(xp, target.nrm, i, active)
        w = xp.gather_f(target.w, i, active)
        cand = active & (P.dot(n, r) > 0.0)
        vis = cand if scene is None else cand & ~xp.ray_occluded(scene, pos, r, BIG, cand)
        new = []
        for tx in range(2):
            ic = (look * 2 + tx) * n_t + i
            dF = P.far_field_term(xp, r, pos, gather3c(xp, J, ic, active),
                                  gather3c(xp, M, ic, active), w, med)
            new += [acc[3 * tx + k] + xp.select(vis, dF[k], zero) for k in range(3)]
        return (i + n_split, *new)

    state = (s0,) + tuple(xp.zeros_c(n_look * n_split) for _ in range(6))
    F = xp.while_loop(state, cond, body)[1:]
    if n_split > 1:
        F = tuple(xp.block_sum_c(f, n_split) for f in F)
    return _project_S(xp, looks, (F[0:3], F[3:6]))


def plane_wave_monostatic_multibounce(xp, scene, target, looks, med, material, n_bounces=2,
                                      cache_visibility=True, max_vis_bytes=MAX_VIS_BYTES):
    """PO with iterative bounces: currents kernel, (n_bounces - 1) hops, far-field kernel.

    The target-to-target visibility is traced once and reused by every bounce,
    look and polarisation.

    Iterative physical optics: J^(1) from the incident wave, J^(n+1) from the
    field radiated by J^(n) through the near-field hop, and the far field of
    J^(1) + ... + J^(N) [Obelleiro et al. 1995]. Each order is one Jacobi
    sweep without the incident term, so the series is the Neumann series of
    the PO (magnetic-field-integral-equation-like) operator truncated at N
    terms; it converges when the bounce operator's norm is below 1, which
    typically holds for open, non-resonant geometries and can fail for deep
    cavities [Obelleiro et al. 1995]. Validated on a dihedral against an
    independent PO-PO computation. The GO closed form 8 pi (ab)^2 / lambda^2
    [Knott et al.] sits 1.6-1.8 dB higher at 2.6 wavelengths: at that size the
    plate-to-plate transfer is not yet geometric, and PO-PO includes the edge
    truncation of the first-bounce field that GO-PO omits; the two approach
    each other as the plates grow [Griesser & Balanis 1987].
    """
    mat = prepare_material(xp, material, med)
    n_batch = 2 * looks.n
    J, M = plane_wave_currents(xp, scene, target, looks, med, material)
    J_tot, M_tot = J, M
    nt = lane_normals(xp, target, n_batch)
    oi = lane_sample(xp, target.n, n_batch)
    vis = visibility_for(xp, scene, target, target, cache_visibility and n_bounces >= 2,
                         max_vis_bytes)
    for _ in range(2, n_bounces + 1):
        xp.eval(*(J or ()), *(M or ()))
        E, H = hop(xp, scene, target, J, M, target, n_batch, med, vis=vis)
        J, M = apply_operator(xp, mat, nt, E, H, med, oi)
        J_tot, M_tot = add_vec(J_tot, J), add_vec(M_tot, M)
    xp.eval(*(J_tot or ()), *(M_tot or ()))
    return far_field_monostatic(xp, scene, target, looks, J_tot, M_tot, med)


def _project_S(xp, looks, F_tx):
    """S[look, rx, tx] from the far-field vectors F_tx[tx] (each indexed by look).

    S_rx,tx = sqrt(4 pi) F_tx . e_rx with e_H = phi_hat, e_V = theta_hat, so
    sigma = |S|^2 for unit incident field [Knott et al.; Lee & Pottier 2009].
    """
    _, t, p = _look_frame(xp, looks, xp.arange(looks.n))
    c = math.sqrt(4.0 * math.pi)
    out = []
    for F in F_tx:
        out += [P.cdot_r(xp, F, p), P.cdot_r(xp, F, t)]
    xp.eval(*out)
    S = np.zeros((looks.n, 2, 2), complex)
    for tx in range(2):
        S[:, 0, tx] = c * xp.to_numpy(out[2 * tx])
        S[:, 1, tx] = c * xp.to_numpy(out[2 * tx + 1])
    return S
