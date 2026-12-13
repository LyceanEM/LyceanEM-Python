"""
NumPy implementation of the backend interface.

Used to validate the shared kernels without a GPU. It mirrors Dr.Jit's
semantics where they matter: masked loop iterations, masked gathers that
return zero, block sums and scatter-adds. Ray tests are brute force
(Moller-Trumbore over every triangle [Moller & Trumbore 1997]), so keep
occluder meshes small here.

``NumpyOps`` computes in float64 and is the accuracy reference.
``NumpyOps32`` computes in float32 / complex64 with float32 constants, as the
GPU does, so float32 effects (long-path phase, accumulation) can be measured
on the CPU against float64 [Goldberg 1991; Higham ch. 2]. NumPy >= 2 keeps
float32 through arithmetic with Python scalars (NEP 50).
"""
import numpy as np


class NumpyOps:
    name = "numpy"
    target_lanes = 1 << 18          # lanes per loop iteration before splitting stops
    on_gpu = False
    bytes_per_lane = 1100           # measured peak working memory per lane, float64 (tracemalloc)
    ray_pairs = 3_000_000           # (ray, box) pairs per step of the ray test; set by the memory plan
    max_lanes = 1 << 19             # beyond this, larger launches run slower (cache misses)

    # --- memory ---------------------------------------------------------------
    def available_memory(self):
        """Host memory this process may still use (cgroup and Slurm aware), or None."""
        from ..memory import host_available_memory
        return host_available_memory()

    def release(self):
        """Return freed heap pages to the operating system where the C library allows it.

        NumPy's large arrays are memory-mapped and go back on free; glibc's
        ``malloc_trim`` also returns the fragmented small-block heap.
        """
        try:
            import ctypes
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except (OSError, AttributeError):
            pass

    # --- array creation and conversion -------------------------------------
    def f(self, a):
        return np.asarray(a, dtype=np.float64)

    def u32(self, a):
        return np.asarray(a, dtype=np.int64)

    def c(self, a):
        return np.asarray(a, dtype=np.complex128)

    def to_numpy(self, x):
        return np.asarray(x)

    def opaque_f(self, v):
        return float(v)

    def opaque_c(self, z):
        return complex(z)

    def arange(self, n):
        return np.arange(n, dtype=np.int64)

    def zeros_f(self, n):
        return np.zeros(n, dtype=np.float64)

    def zeros_c(self, n):
        return np.zeros(n, dtype=np.complex128)

    def czero(self):
        return 0.0 + 0.0j

    # --- complex -------------------------------------------------------------
    def cplx(self, re, im):
        return np.asarray(re) + 1j * np.asarray(im)

    def real(self, z):
        return np.real(z)

    def imag(self, z):
        return np.imag(z)

    def conj(self, z):
        return np.conj(z)

    # --- math --------------------------------------------------------------
    def rcp(self, x):
        return 1.0 / x

    def sqrt(self, x):
        return np.sqrt(x)

    def rsqrt(self, x):
        return 1.0 / np.sqrt(x)

    def sincos(self, x):
        return np.sin(x), np.cos(x)

    def exp(self, x):
        return np.exp(x)

    def log(self, x):
        """Natural logarithm of a positive real array (edge-current fringe functions)."""
        return np.log(x)

    def to_index(self, x):
        """A non-negative real array truncated to integer indices (table look-ups)."""
        return np.asarray(x).astype(np.int64)

    def atan2(self, y, x):
        """Four-quadrant arctangent, radians in (-pi, pi] (edge-current wedge angles)."""
        return np.arctan2(y, x)

    def select(self, m, a, b):
        return np.where(m, a, b)

    def maximum(self, a, b):
        return np.maximum(a, b)

    def abs(self, x):
        return np.abs(x)

    # --- memory ------------------------------------------------------------
    def gather_f(self, src, idx, active=True):
        idx = np.asarray(idx)
        out = src[np.clip(idx, 0, len(src) - 1)]
        return np.where(active, out, 0.0)

    gather_c = gather_f

    def scatter_add(self, target, value, idx):
        np.add.at(target, np.asarray(idx), np.broadcast_to(value, np.shape(idx)))

    def scatter(self, target, value, idx):
        target[np.asarray(idx)] = np.broadcast_to(value, np.shape(idx))

    def block_sum_f(self, x, block):
        return np.asarray(x).reshape(-1, block).sum(axis=1)

    block_sum_c = block_sum_f

    # --- 32-bit words (visibility masks) -------------------------------------
    def zeros_u(self, n):
        return np.zeros(n, dtype=np.int64)

    def gather_u(self, src, idx, active=True):
        idx = np.asarray(idx)
        out = src[np.clip(idx, 0, len(src) - 1)]
        return np.where(active, out, 0)

    def set_bit(self, word, j, cond):
        return np.where(cond, word | np.left_shift(np.int64(1), j), word)

    def has_bit(self, word, j):
        return (np.right_shift(word, j) & 1) == 1

    def words_to_numpy(self, words):
        return np.asarray(words, dtype=np.uint32)

    def eval(self, *args):
        pass

    def sync(self):
        pass

    # --- control flow -------------------------------------------------------
    def while_loop(self, state, cond, body):
        """Masked loop: lanes whose condition is false keep their state.

        Same semantics as Dr.Jit's symbolic ``dr.while_loop`` [Jakob et al.
        2022]: every lane iterates until its own condition fails.
        """
        state = tuple(np.asarray(s) for s in state)
        while True:
            active = np.asarray(cond(*state))
            if not active.any():
                return state
            new = body(*state)
            state = tuple(np.where(active, n, o) for n, o in zip(new, state))

    # --- geometry -----------------------------------------------------------
    def build_scene(self, vertices, faces, leaf=4, branch=4):
        """A bounding-volume hierarchy over triangles in Morton order, with fixed branching.

        Triangles are sorted along a Morton (Z-order) curve of their
        centroids, so consecutive triangles are spatially close, grouped into
        leaves of ``leaf`` triangles, and the leaves into a tree in which
        every node holds ``branch`` consecutive children, each level with
        axis-aligned boxes [PBRT, BVH construction; Karras 2012 for
        Morton-ordered (linear) BVHs]. Padding triangles are degenerate and
        never hit.
        """
        v = np.asarray(vertices, dtype=np.float64)
        f = np.asarray(faces, dtype=np.int64)
        tri = v[f]                                            # (T, 3, 3)
        cen = tri.mean(axis=1)
        lo, hi = cen.min(axis=0), cen.max(axis=0)
        q = ((cen - lo) / np.maximum(hi - lo, 1e-30) * 1023).astype(np.int64)
        order = np.argsort(_morton3(q[:, 0], q[:, 1], q[:, 2]), kind="stable")
        tri = tri[order]
        n_leaf = max(1, -(-len(tri) // leaf))
        levels = 0
        while n_leaf > 64 * branch ** levels:
            levels += 1
        n_leaf = -(-n_leaf // branch ** levels) * branch ** levels
        pad = n_leaf * leaf - len(tri)
        if pad:
            tri = np.concatenate([tri, np.repeat(tri[-1:, :1, :], 3, axis=1).repeat(pad, axis=0)])
        v0 = tri[:, 0]
        e1, e2 = tri[:, 1] - v0, tri[:, 2] - v0
        corners = tri.reshape(n_leaf, leaf * 3, 3)
        boxes = [(corners.min(axis=1) - 1e-9, corners.max(axis=1) + 1e-9)]   # leaves first
        for _ in range(levels):
            blo, bhi = boxes[-1]
            m = len(blo) // branch
            boxes.append((blo.reshape(m, branch, 3).min(axis=1), bhi.reshape(m, branch, 3).max(axis=1)))
        return {"v0": tuple(v0.T.copy()), "e1": tuple(e1.T.copy()), "e2": tuple(e2.T.copy()),
                "leaf": leaf, "branch": branch, "boxes": boxes[::-1]}             # root level first

    def _build_scene(self, vertices, faces):
        return self.build_scene(vertices, faces)

    @staticmethod
    def _slab(o, inv, lo, hi, tmax):
        """Ray-box slab test [Kay & Kajiya 1986] for matched (ray, box) pairs: arrays (n, 3)."""
        ta = (lo - o) * inv
        tb = (hi - o) * inv
        ta = np.where(np.isnan(ta), -np.inf, ta)
        tb = np.where(np.isnan(tb), np.inf, tb)
        tnear = np.minimum(ta, tb).max(axis=-1)
        tfar = np.maximum(ta, tb).min(axis=-1)
        return (tnear <= tfar) & (tfar > 0.0) & (tnear < tmax)

    def ray_occluded(self, scene, o, d, tmax, active):
        """True where the segment o + t d, 0 < t < tmax, hits any triangle.

        Traversal, level by level from the root: every (ray, node) pair whose
        box the ray crosses expands to the node's children [Kay & Kajiya 1986
        slab test; PBRT]: t0 = (lo - o)/d, t1 = (hi - o)/d per axis; the ray
        crosses the box if max(min(t0, t1)) <= min(max(t0, t1)) and the
        interval overlaps (0, tmax). Then Moller-Trumbore ray-triangle
        intersection [Moller & Trumbore 1997] for the triangles of crossed
        leaves: solve o + t d = v0 + u e1 + v e2 by Cramer's rule with
        p = d x e2, det = e1 . p, q = (o - v0) x e1; a hit needs u >= 0,
        v >= 0, u + v <= 1 and 1e-9 < t < tmax. Parallel rays
        (|det| <= 1e-14) never hit. Results equal the brute-force test exactly.
        """
        n = max(np.size(a) for a in (*o, *d, tmax, active))
        O = np.stack([np.broadcast_to(np.asarray(a, np.float64), (n,)) for a in o], -1)
        D = np.stack([np.broadcast_to(np.asarray(a, np.float64), (n,)) for a in d], -1)
        T = np.broadcast_to(np.asarray(tmax, np.float64), (n,))
        act = np.broadcast_to(active, (n,))
        hit = np.zeros(n, dtype=bool)
        lanes = np.flatnonzero(act)
        if lanes.size == 0:
            return hit
        boxes, B, leaf = scene["boxes"], scene["branch"], scene["leaf"]
        v0x, v0y, v0z = scene["v0"]
        e1x, e1y, e1z = scene["e1"]
        e2x, e2y, e2z = scene["e2"]
        n_root = len(boxes[0][0])
        budget = int(self.ray_pairs)
        chunk = max(256, budget // (n_root * 4))
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            for s0 in range(0, len(lanes), chunk):
                L = lanes[s0:s0 + chunk]
                o_, t_ = O[L], T[L]
                inv = 1.0 / D[L]
                # root level: every ray against every root box
                r = np.repeat(np.arange(len(L)), n_root)
                node = np.tile(np.arange(n_root), len(L))
                for lvl, (blo, bhi) in enumerate(boxes):
                    if lvl:
                        r = np.repeat(r, B)
                        node = (node[:, None] * B + np.arange(B)[None]).ravel()
                    keep = np.zeros(r.size, bool)
                    for p0 in range(0, r.size, budget):
                        sl = slice(p0, p0 + budget)
                        rr, nn = r[sl], node[sl]
                        keep[sl] = self._slab(o_[rr], inv[rr], blo[nn], bhi[nn], t_[rr])
                    r, node = r[keep], node[keep]
                    if r.size == 0:
                        break
                if r.size == 0:
                    continue
                # triangles of crossed leaves
                step = max(1, budget // leaf)
                for p0 in range(0, r.size, step):
                    rr = np.repeat(r[p0:p0 + step], leaf)
                    ti = (node[p0:p0 + step, None] * leaf + np.arange(leaf)[None]).ravel()
                    still = ~hit[L[rr]]
                    rr, ti = rr[still], ti[still]
                    if rr.size == 0:
                        continue
                    ox, oy, oz = o_[rr, 0], o_[rr, 1], o_[rr, 2]
                    dx, dy, dz = D[L[rr], 0], D[L[rr], 1], D[L[rr], 2]
                    ax_, ay_, az_ = e1x[ti], e1y[ti], e1z[ti]
                    bx_, by_, bz_ = e2x[ti], e2y[ti], e2z[ti]
                    px, py, pz = dy * bz_ - dz * by_, dz * bx_ - dx * bz_, dx * by_ - dy * bx_
                    det = ax_ * px + ay_ * py + az_ * pz
                    ok = np.abs(det) > 1e-14
                    idet = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
                    tx, ty, tz = ox - v0x[ti], oy - v0y[ti], oz - v0z[ti]
                    u = (tx * px + ty * py + tz * pz) * idet
                    qx, qy, qz = ty * az_ - tz * ay_, tz * ax_ - tx * az_, tx * ay_ - ty * ax_
                    vv = (dx * qx + dy * qy + dz * qz) * idet
                    tt = (bx_ * qx + by_ * qy + bz_ * qz) * idet
                    h = ok & (u >= 0) & (vv >= 0) & (u + vv <= 1) & (tt > 1e-9) & (tt < t_[rr])
                    if h.any():
                        hit[L[np.unique(rr[h])]] = True
        return hit


def _morton3(x, y, z):
    """Interleave the bits of three 10-bit integers (Morton / Z-order code)."""
    def spread(a):
        a = a & 0x3FF
        a = (a | (a << 16)) & 0x030000FF
        a = (a | (a << 8)) & 0x0300F00F
        a = (a | (a << 4)) & 0x030C30C3
        a = (a | (a << 2)) & 0x09249249
        return a
    return spread(x) | (spread(y) << 1) | (spread(z) << 2)


class NumpyOps32(NumpyOps):
    """NumpyOps in float32 / complex64: the GPU's precision, on the CPU.

    Used to measure float32 effects (long-path phase, accumulation) against
    the float64 NumpyOps. NumPy >= 2 keeps float32 through mixed arithmetic
    with Python scalars, and constants are float32 scalars, as on the device.
    """

    name = "numpy32"
    bytes_per_lane = 600            # measured peak working memory per lane, float32

    def f(self, a):
        return np.asarray(a, dtype=np.float32)

    def c(self, a):
        return np.asarray(a, dtype=np.complex64)

    def opaque_f(self, v):
        return np.float32(v)

    def opaque_c(self, z):
        return np.complex64(z)

    def zeros_f(self, n):
        return np.zeros(n, dtype=np.float32)

    def zeros_c(self, n):
        return np.zeros(n, dtype=np.complex64)

    def czero(self):
        return np.complex64(0)
