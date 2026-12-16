"""
Differentiable scattering of holographic surfaces: gradients with Dr.Jit for optimisation.

Why a separate operator
-----------------------
For a fixed surface geometry and illumination, every model of this package
radiates currents that depend on the design only through each triangle's
reflected tangential field x_i = R_i e_i (R_i the 2 x 2 reflection, e_i the
incident tangential field):

* aperture model (Huygens): J_i = -x_i / eta, M_i = x_i x n_i
  [AEE §7.8; AT §12.2];
* physical optics on a tensor impedance (single bounce): with
  R = (Z - Z_w)(Z + Z_w)^-1 the engine's operator (``physics.general_currents``)
  gives J_i = Z_w^-1 (I - R_i) e_i and M_i = ((I + R_i) e_i) x n_i
  [Senior & Volakis 1995 §2], i.e. J_i = Z_w^-1 e_i - Z_w^-1 x_i and
  M_i = e_i x n_i + x_i x n_i.

The radiated field is linear in the currents, so in both cases

    F(d) = F_0(d) + sum_i G_i(d) x_i,

with F_0 the field of the design-independent part of the currents (zero for
the aperture model; the "matched-surface" currents, which form the shadow and
forward scatter, for physical optics) and G_i(d) a 2 x 2 complex matrix per
triangle and output (field components at a direction or a point).
:func:`~lyceanem.holography.scattering_operator` computes F_0 and G once with
the engine: shadowing by the surface and the scene, the exact propagator, the
same phase reference and lit region as the scattering models. After that the
field of any design is a gather, a multiply and a block sum. Those are
differentiable by Dr.Jit in forward and reverse mode. The engine's fused
kernels use symbolic loops (``dr.while_loop``), whose reverse-mode
derivative needs an iteration bound in released Dr.Jit, so they are not on
the differentiated path.

Parameterisations (all differentiable): the reflection or field per cell
(:meth:`ScatteringOperator.from_reflection`, :meth:`~ScatteringOperator.field`),
phase and amplitude (:meth:`~ScatteringOperator.from_phase`), surface
impedance, scalar or tensor (:meth:`~ScatteringOperator.from_impedance`), a
continuous design parameter of a tabulated metatom family
(:meth:`~ScatteringOperator.from_parameter`), and a softmax relaxation of
the choice among a library's atoms (:meth:`~ScatteringOperator.from_library`).

Arrays
------
Every method takes NumPy arrays (and returns complex NumPy arrays) or Dr.Jit
arrays of any backend (CUDA, LLVM, Metal, AD or not). With Dr.Jit, real
parameters are ``Float`` (or ``Float64``), complex ones ``Complex2f``
(``Complex2f64``) or a ``(real, imag)`` tuple; results are ``Complex2f`` of the
same precision. Constants are uploaded once per array type and cached. The
NumPy and Dr.Jit paths run the same arithmetic.
"""
from __future__ import annotations

import importlib
import sys
from typing import Optional

import numpy as np

from .errors import InputError

_X = np.array([[0.0, 1.0], [-1.0, 0.0]])            # x -> x x n in (u, v): (x_v, -x_u)


# ----------------------------------------------------------------------------
# Array backends: the few primitives the evaluation needs
# ----------------------------------------------------------------------------
class _NumpyBackend:
    key = "numpy"
    is_drjit = False

    def const(self, a):
        return np.asarray(a, dtype=np.float64)

    def index(self, a):
        return np.asarray(a, dtype=np.int64)

    def gather(self, src, idx):
        return np.asarray(src)[idx]

    def block_sum(self, x, n):
        return np.asarray(x).reshape(-1, n).sum(axis=1)

    def block_max(self, x, n):
        return np.asarray(x).reshape(-1, n).max(axis=1)

    def exp(self, x):
        return np.exp(x)

    def sincos(self, x):
        return np.sin(x), np.cos(x)

    def floor(self, x):
        return np.floor(x)

    def minimum(self, a, b):
        return np.minimum(a, b)

    def maximum(self, a, b):
        return np.maximum(a, b)

    def detach(self, x):
        return x

    def to_index(self, x):
        return np.asarray(x).astype(np.int64)

    def length(self, x):
        return np.size(x)

    def is_array(self, x):
        return isinstance(x, np.ndarray) and x.ndim > 0

    def complex_out(self, re, im):
        return np.asarray(re) + 1j * np.asarray(im)

    def parts(self, z):
        if isinstance(z, tuple):
            return z
        z = np.asarray(z)
        return z.real, z.imag


class _DrJitBackend:
    """Dr.Jit arrays of one ``Float`` type (and its module's ``UInt32`` and ``Complex2f``)."""

    is_drjit = True

    def __init__(self, dr, Float):
        self.dr, self.Float, self.key = dr, Float, Float
        mod = importlib.import_module(Float.__module__)
        self.double = "64" in Float.__name__
        self.dtype = np.float64 if self.double else np.float32
        self.UInt32 = mod.UInt32
        self.Complex = getattr(mod, "Complex2f64" if self.double else "Complex2f", None)

    def const(self, a):
        a = np.asarray(a, dtype=np.float64).reshape(-1)
        return self.Float(np.ascontiguousarray(a, dtype=self.dtype))

    def index(self, a):
        return self.UInt32(np.ascontiguousarray(np.asarray(a).reshape(-1), dtype=np.uint32))

    def gather(self, src, idx):
        return self.dr.gather(self.Float, src, idx)

    def block_sum(self, x, n):
        return self.dr.block_sum(x, n)

    def block_max(self, x, n):
        return self.dr.block_reduce(self.dr.ReduceOp.Max, x, n)

    def exp(self, x):
        return self.dr.exp(x)

    def sincos(self, x):
        return self.dr.sincos(x)

    def floor(self, x):
        return self.dr.floor(x)

    def minimum(self, a, b):
        return self.dr.minimum(a, b)

    def maximum(self, a, b):
        return self.dr.maximum(a, b)

    def detach(self, x):
        return self.dr.detach(x)

    def to_index(self, x):
        return self.UInt32(x)

    def length(self, x):
        return len(x)

    def is_array(self, x):
        return isinstance(x, self.dr.ArrayBase)

    def complex_out(self, re, im):
        return self.Complex(re, im) if self.Complex is not None else (re, im)

    def parts(self, z):
        if isinstance(z, tuple):
            return z
        if "Complex" in type(z).__name__:
            return self.dr.real(z), self.dr.imag(z)
        return z, 0.0 * z


_NUMPY = _NumpyBackend()


def _flatten(values):
    for v in values:
        if isinstance(v, (tuple, list)):
            yield from _flatten(v)
        else:
            yield v


def _backend(*values):
    """Dr.Jit if any argument is a Dr.Jit array (its Float type decides the backend), else NumPy."""
    dr = sys.modules.get("drjit")
    if dr is not None:
        for v in _flatten(values):
            if isinstance(v, dr.ArrayBase):
                if "Complex" in type(v).__name__:
                    v = dr.real(v)
                if "Float" not in type(v).__name__:
                    raise InputError(f"Dr.Jit parameters must be Float or Complex arrays; got {type(v).__name__}")
                return _DrJitBackend(dr, type(v))
    return _NUMPY


# complex arithmetic on (re, im) pairs: the same code for NumPy arrays, Dr.Jit arrays and floats
def _cadd(a, b):
    return a[0] + b[0], a[1] + b[1]


def _csub(a, b):
    return a[0] - b[0], a[1] - b[1]


def _cmul(a, b):
    return a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]


def _crmul(a, r):
    return a[0] * r, a[1] * r


def _cinv(a):
    d = a[0] * a[0] + a[1] * a[1]
    return a[0] / d, -a[1] / d


# ----------------------------------------------------------------------------
# The operator
# ----------------------------------------------------------------------------
class ScatteringOperator:
    """F = F_0 + sum_i G_i x_i for one surface, illumination and set of outputs; see the module notes.

    Build it with :meth:`HolographicProfile.operator` or
    :func:`~lyceanem.holography.scattering_operator`. Every design method
    returns a tuple of field components, one complex value per output:
    (E_theta, E_phi) far-field vectors in volts (E = F exp(-jkr) / r) for
    directions, or (E_x, E_y, E_z) in V/m for points.

    Attributes
    ----------
    model : ``"aperture"`` or ``"physical_optics"``
    outputs : ``"directions"`` or ``"points"``
    directions : (D, 3) unit vectors, or None
    points : (D, 3) metres, or None
    n_parameters : number of design cells (triangles, or unit cells if
        ``cells`` was given)
    cell_of : (N,) the cell of every triangle
    G : (D, C, N, 2) complex, F_0 : (D, C) complex (host copies)
    """

    def __init__(self, *, model: str, outputs: str, directions, points, G: np.ndarray, F0: np.ndarray,
                 incident: np.ndarray, Zw: np.ndarray, lit: np.ndarray, areas: np.ndarray,
                 cell_of: np.ndarray, frequency: float, eta: complex, amplitude: Optional[float],
                 cos_theta: np.ndarray, plane: np.ndarray, profile=None) -> None:
        self.model, self.outputs = model, outputs
        self.directions = None if directions is None else np.asarray(directions, float)
        self.points = None if points is None else np.asarray(points, float)
        self.G = np.asarray(G, complex)
        self.F0 = np.asarray(F0, complex)
        self.n_out, self.n_comp, self.n_triangles = self.G.shape[:3]
        self.incident = np.asarray(incident, complex)
        self.Zw = np.asarray(Zw, complex)
        self.lit = np.asarray(lit, bool)
        self.areas = np.asarray(areas, float)
        self.cell_of = np.asarray(cell_of, np.int64)
        self.n_parameters = int(self.cell_of.max()) + 1
        self.frequency = float(frequency)
        self.eta = complex(eta)
        self.amplitude = amplitude
        self.cos_theta, self.plane = np.asarray(cos_theta, float), np.asarray(plane, float)
        self.profile = profile
        self._cache: dict = {}
        self._identity_cells = np.array_equal(self.cell_of, np.arange(self.n_triangles))

    def __repr__(self) -> str:
        return (f"ScatteringOperator({self.model}, {self.n_out} {self.outputs}, {self.n_triangles} triangles, "
                f"{self.n_parameters} parameters)")

    @property
    def components(self) -> tuple:
        return ("theta", "phi") if self.outputs == "directions" else ("x", "y", "z")

    # -- constants, uploaded once per backend ------------------------------------
    def _const(self, bk, key, make):
        cache = self._cache.setdefault(bk.key, {})
        if key not in cache:
            cache[key] = make()
        return cache[key]

    def _cpair(self, bk, key, values):
        return self._const(bk, key, lambda: (bk.const(np.real(values)), bk.const(np.imag(values))))

    # -- inputs ----------------------------------------------------------------
    def _real(self, bk, v, n, what):
        if bk.is_drjit and bk.is_array(v):
            if bk.length(v) not in (1, n):
                raise InputError(f"{what} has {bk.length(v)} values; expected {n}")
            return v
        a = np.asarray(v, float)
        if a.ndim == 0:
            return float(a)
        a = a.reshape(-1)
        if a.size != n:
            raise InputError(f"{what} has {a.size} values; expected {n}")
        return bk.const(a)

    def _complex(self, bk, v, n, what):
        if isinstance(v, tuple):
            if len(v) != 2:
                raise InputError(f"{what} as a tuple must be (real, imag)")
            return self._real(bk, v[0], n, what), self._real(bk, v[1], n, what)
        if bk.is_drjit and bk.is_array(v):
            re, im = bk.parts(v)
            return self._real(bk, re, n, what), self._real(bk, im, n, what)
        a = np.asarray(v, complex)
        if a.ndim == 0:
            return float(a.real), float(a.imag)
        a = a.reshape(-1)
        if a.size != n:
            raise InputError(f"{what} has {a.size} values; expected {n}")
        return bk.const(a.real), bk.const(a.imag)

    def _to_triangles(self, bk, x):
        """Per-cell values (real, or a (re, im) pair) to per-triangle values."""
        if self._identity_cells:
            return x
        idx = self._const(bk, "cell_of", lambda: bk.index(self.cell_of))
        g = lambda a: a if isinstance(a, float) or bk.length(a) == 1 else bk.gather(a, idx)   # noqa: E731
        return (g(x[0]), g(x[1])) if isinstance(x, tuple) else g(x)

    def _incident(self, bk):
        return (self._cpair(bk, "e_u", self.incident[:, 0]), self._cpair(bk, "e_v", self.incident[:, 1]))

    # -- evaluation --------------------------------------------------------------
    def _radiate(self, bk, xu, xv):
        n = self.n_triangles
        lane_i = self._const(bk, "lane_i", lambda: bk.index(np.tile(np.arange(n), self.n_out)))
        out = []
        for c in range(self.n_comp):
            acc = None
            for a, xa in enumerate((xu, xv)):
                g = self._cpair(bk, ("G", c, a), self.G[:, c, :, a].reshape(-1))
                xg = (xa[0] if isinstance(xa[0], float) else bk.gather(xa[0], lane_i),
                      xa[1] if isinstance(xa[1], float) else bk.gather(xa[1], lane_i))
                p = _cmul(g, xg)
                acc = p if acc is None else _cadd(acc, p)
            s = (bk.block_sum(acc[0], n), bk.block_sum(acc[1], n))
            f0 = self._cpair(bk, ("F0", c), self.F0[:, c])
            out.append(bk.complex_out(*_cadd(s, f0)))
        return tuple(out)

    def field(self, x):
        """Fields for a reflected tangential field x per triangle.

        x : NumPy (N, 2) complex in each triangle's (u, v), or a Dr.Jit pair
        (x_u, x_v) of Complex arrays (or (re, im) tuples) of length N.
        """
        bk = _backend(x)
        n = self.n_triangles
        if bk.is_drjit:
            if not (isinstance(x, (tuple, list)) and len(x) == 2):
                raise InputError("with Dr.Jit, x must be a pair (x_u, x_v)")
            xu, xv = self._complex(bk, x[0], n, "x_u"), self._complex(bk, x[1], n, "x_v")
            return self._radiate(bk, xu, xv)
        if isinstance(x, (tuple, list)):
            x = np.stack([np.asarray(x[0], complex), np.asarray(x[1], complex)], -1)
        a = np.asarray(x, complex)
        if a.shape != (n, 2):
            raise InputError(f"x must have shape ({n}, 2); got {a.shape}")
        xu = (bk.const(a[:, 0].real), bk.const(a[:, 0].imag))
        xv = (bk.const(a[:, 1].real), bk.const(a[:, 1].imag))
        return self._radiate(bk, xu, xv)

    def from_reflection(self, gamma):
        """Fields for a scalar (co-polar) reflection per cell: x = gamma e.

        gamma : (n_parameters,) complex, or a scalar.
        """
        bk = _backend(gamma)
        g = self._to_triangles(bk, self._complex(bk, gamma, self.n_parameters, "gamma"))
        eu, ev = self._incident(bk)
        return self._radiate(bk, _cmul(g, eu), _cmul(g, ev))

    def from_phase(self, phase, amplitude=1.0):
        """Fields for gamma = amplitude exp(j phase) per cell (phase in radians).

        The usual parameterisation of a lossless (phase-only) design; amplitude
        may be a scalar or one value per cell, and both may carry gradients.
        """
        bk = _backend(phase, amplitude)
        ph = self._real(bk, phase, self.n_parameters, "phase")
        amp = self._real(bk, amplitude, self.n_parameters, "amplitude")
        if isinstance(ph, float):
            s, c = np.sin(ph), np.cos(ph)
        else:
            s, c = bk.sincos(ph)
        g = self._to_triangles(bk, (c * amp, s * amp))
        eu, ev = self._incident(bk)
        return self._radiate(bk, _cmul(g, eu), _cmul(g, ev))

    def from_impedance(self, impedance):
        """Fields for a surface impedance per cell (ohms, E_t = Z J).

        impedance : a scalar Z per cell (isotropic), or a tuple
        (z_uu, z_uv, z_vu, z_vv) of per-cell values (tensor in (u, v)).
        Each triangle reflects R = (Z - Z_w)(Z + Z_w)^-1 at its own angle and
        plane of incidence, exactly as :class:`~lyceanem.CellTensorImpedance`
        does in the engine [Senior & Volakis 1995 §2]. A passive impedance
        (Re >= 0) keeps Z + Z_w invertible.
        """
        n = self.n_parameters
        if isinstance(impedance, (tuple, list)) and len(impedance) == 4:
            bk = _backend(impedance)
            Z = [self._to_triangles(bk, self._complex(bk, z, n, "impedance")) for z in impedance]
        else:
            bk = _backend(impedance)
            z = self._to_triangles(bk, self._complex(bk, impedance, n, "impedance"))
            Z = [z, (0.0, 0.0), (0.0, 0.0), z]
        zw = [self._cpair(bk, ("Zw", k), self.Zw[:, k // 2, k % 2]) for k in range(4)]
        A = [_csub(Z[k], zw[k]) for k in range(4)]
        B = [_cadd(Z[k], zw[k]) for k in range(4)]
        idet = _cinv(_csub(_cmul(B[0], B[3]), _cmul(B[1], B[2])))
        e0, e1 = self._incident(bk)
        y0 = _cmul(_csub(_cmul(B[3], e0), _cmul(B[1], e1)), idet)          # (Z + Z_w)^-1 e
        y1 = _cmul(_csub(_cmul(B[0], e1), _cmul(B[2], e0)), idet)
        x0 = _cadd(_cmul(A[0], y0), _cmul(A[1], y1))                         # (Z - Z_w)(Z + Z_w)^-1 e
        x1 = _cadd(_cmul(A[2], y0), _cmul(A[3], y1))
        return self._radiate(bk, x0, x1)

    # -- metatom libraries ---------------------------------------------------------
    def _library_fields(self, library, order=None):
        """R_k e per triangle and atom, (N, K, 2), in the order ``order`` of the atoms.

        Caches are keyed by ``id(library)``; the library is kept referenced
        here so that its id cannot be reused by another object while the
        cached constants exist.
        """
        self._cache.setdefault("libraries", {})[id(library)] = library
        key = ("RE", id(library), None if order is None else tuple(order))
        if key not in self._cache.setdefault("host", {}):
            R = library._in_cells(self.frequency, self.cos_theta, self.plane)          # (1|N, K, 2, 2)
            R = np.broadcast_to(R, (self.n_triangles,) + R.shape[1:])
            RE = np.einsum("nkab,nb->nka", R, self.incident)
            self._cache["host"][key] = RE if order is None else RE[:, order]
        return self._cache["host"][key]

    def from_parameter(self, value, library, parameter: str):
        """Fields for a continuous design parameter per cell, read from a tabulated atom family.

        ``library.parameters[parameter]`` must be equally spaced once sorted
        (a sweep of patch length, bias voltage, rotation, ...). Each cell's
        reflection is interpolated linearly between the two neighbouring
        atoms, so the gradient is the local slope of the family's response.
        Values outside the table are clamped (zero gradient there).
        """
        if parameter not in library.parameters:
            raise InputError(f"the library has no parameter {parameter!r}; it has {sorted(library.parameters)}")
        p = np.asarray(library.parameters[parameter], float)
        order = np.argsort(p, kind="stable")
        ps = p[order]
        if len(ps) < 2:
            raise InputError("from_parameter needs at least two atoms")
        step = np.diff(ps)
        if not np.all(step > 0) or np.ptp(step) > 1e-6 * abs(step.mean()):
            raise InputError(f"parameter {parameter!r} must be equally spaced and distinct across the atoms")
        K, n = len(ps), self.n_triangles
        bk = _backend(value)
        RE = self._library_fields(library, order)
        t = self._to_triangles(bk, self._real(bk, value, self.n_parameters, "value"))
        if isinstance(t, float):
            t = bk.const(np.full(n, t))
        u = (t - float(ps[0])) / float(step.mean())
        i0f = bk.minimum(bk.maximum(bk.floor(bk.detach(u)), 0.0), float(K - 2))
        w = bk.minimum(bk.maximum(u - i0f, 0.0), 1.0)
        base = self._const(bk, ("tri_base", K), lambda: bk.index(np.arange(n) * K)) + bk.to_index(i0f)
        x = []
        for a in range(2):
            re, im = self._cpair(bk, ("RE", id(library), parameter, a), RE[:, :, a].reshape(-1))
            v0 = (bk.gather(re, base), bk.gather(im, base))
            v1 = (bk.gather(re, base + 1), bk.gather(im, base + 1))
            x.append(_cadd(v0, _crmul(_csub(v1, v0), w)))
        return self._radiate(bk, x[0], x[1])

    def probabilities(self, logits, temperature: float = 1.0):
        """Softmax over atoms per cell: p_ck = exp(l_ck / T) / sum_k exp(l_ck / T).

        logits : NumPy (n_parameters, K) or a Dr.Jit Float of length
        n_parameters * K, cell-major. Returns the same layout.
        """
        bk = _backend(logits)
        if not bk.is_drjit:
            l = np.asarray(logits, float)
            if l.ndim != 2 or l.shape[0] != self.n_parameters:
                raise InputError(f"logits must have shape ({self.n_parameters}, K); got {l.shape}")
            K = l.shape[1]
            l = bk.const(l.reshape(-1))
        else:
            K = bk.length(logits) // self.n_parameters
            if K * self.n_parameters != bk.length(logits):
                raise InputError("logits must have n_parameters * K values (cell-major)")
            l = logits
        cell = self._const(bk, ("lane_cell", K), lambda: bk.index(np.arange(self.n_parameters * K) // K))
        m = bk.gather(bk.block_max(bk.detach(l), K), cell)             # stabilises exp; no gradient needed
        ez = bk.exp((l - m) * (1.0 / float(temperature)))
        p = ez / bk.gather(bk.block_sum(ez, K), cell)
        return p if bk.is_drjit else np.asarray(p).reshape(self.n_parameters, K)

    def from_library(self, logits, library, temperature: float = 1.0):
        """Fields for a soft (softmax) choice of atoms per cell: x = sum_k p_k R_k e.

        A continuous relaxation of :func:`~lyceanem.holography.select_metatoms`:
        optimise the logits, lower ``temperature`` as the optimisation goes, then
        take the most probable atom per cell (:meth:`to_layout`).
        """
        bk = _backend(logits)
        K = len(library)
        p = self.probabilities(logits, temperature)
        if not bk.is_drjit:
            if np.asarray(p).shape[1] != K:
                raise InputError(f"logits have {np.asarray(p).shape[1]} columns for {K} atoms")
            p = bk.const(np.asarray(p).reshape(-1))
        elif bk.length(p) != self.n_parameters * K:
            raise InputError(f"logits must have n_parameters * {K} values")
        RE = self._library_fields(library)
        tri = self._const(bk, ("tri_lane", K), lambda: bk.index(
            (self.cell_of[:, None] * K + np.arange(K)[None, :]).reshape(-1)))
        pt = bk.gather(p, tri)
        x = []
        for a in range(2):
            re, im = self._cpair(bk, ("RE", id(library), None, a), RE[:, :, a].reshape(-1))
            x.append((bk.block_sum(re * pt, K), bk.block_sum(im * pt, K)))
        return self._radiate(bk, x[0], x[1])

    # -- objectives ----------------------------------------------------------------
    def power(self, fields):
        """sum_c |F_c|^2 per output (real, differentiable)."""
        bk = _backend(fields)
        tot = None
        for f in fields:
            re, im = bk.parts(f)
            p = re * re + im * im
            tot = p if tot is None else tot + p
        return tot

    def intensity(self, fields):
        """Radiation intensity |F|^2 / (2 Re eta) per direction, W/sr [AT ch. 2]."""
        if self.outputs != "directions":
            raise InputError("intensity is defined for directions")
        return self.power(fields) * (1.0 / (2.0 * self.eta.real))

    def rcs(self, fields):
        """Bistatic radar cross section 4 pi |F|^2 / |E_inc|^2 per direction, m^2 (plane-wave illumination)."""
        if self.outputs != "directions" or self.amplitude is None:
            raise InputError("rcs needs a plane-wave illumination and directions")
        return self.power(fields) * (4.0 * np.pi / self.amplitude ** 2)

    # -- back to the design tools ------------------------------------------------------
    def initial_weights(self) -> np.ndarray:
        """The profile's co-polar weights averaged over each cell, unit modulus, (n_parameters,).

        The mean is weighted by area and incident power.
        """
        if self.profile is None:
            raise InputError("this operator was built without a profile")
        w = self.areas * np.sum(np.abs(self.incident) ** 2, axis=1)
        num = np.bincount(self.cell_of, weights=w * self.profile.weights.real, minlength=self.n_parameters) \
            + 1j * np.bincount(self.cell_of, weights=w * self.profile.weights.imag, minlength=self.n_parameters)
        den = np.bincount(self.cell_of, weights=w, minlength=self.n_parameters)
        out = np.where(den > 0, num / np.where(den > 0, den, 1.0), 1.0)
        return out / np.maximum(np.abs(out), 1e-300)

    def to_layout(self, library, atoms):
        """A :class:`~lyceanem.MetatomLayout` with the given atom per cell (e.g. the argmax of optimised logits).

        Use it to check an optimised design with the engine's full models
        (``scattered_pattern``, ``surface``).
        """
        from .holography import MetatomLayout
        if self.profile is None:
            raise InputError("this operator was built without a profile")
        a = _host(atoms).astype(np.int64).reshape(-1)
        if a.size != self.n_parameters or a.min() < 0 or a.max() >= len(library):
            raise InputError(f"atoms must give one atom index (0..{len(library) - 1}) per cell")
        index = a[self.cell_of]
        p = self.profile
        R = library._in_cells(p.frequency, p.cos_theta, p.plane, index=index)
        cells = None if self._identity_cells else self.cell_of
        return MetatomLayout(p, library, index, cells, 1.0 + 0j, R, "optimised")


def _host(x) -> np.ndarray:
    """A NumPy copy of a NumPy or Dr.Jit array (real or complex)."""
    dr = sys.modules.get("drjit")
    if dr is not None and isinstance(x, dr.ArrayBase):
        if "Complex" in type(x).__name__:
            return np.asarray(dr.real(x).numpy(), float) + 1j * np.asarray(dr.imag(x).numpy(), float)
        return np.asarray(x.numpy())
    if isinstance(x, tuple) and len(x) == 2:
        return _host(x[0]) + 1j * _host(x[1])
    return np.asarray(x)


def build_operator(*, model: str, outputs: str, directions, points, basis, responses: dict, lit_index,
                   samples, u, v, incident, cos_theta, plane, W, eta, radiator: str, cell_of,
                   frequency: float, amplitude, profile=None) -> ScatteringOperator:
    """Assemble F_0 and G from the engine's responses to unit currents (see the module notes).

    responses : {"Ju", "Jv", "Mu", "Mv"}: (n_lit, D, 3) fields of a unit
    electric or magnetic current along u or v at each lit triangle.
    basis : (D, C, 3) output components.
    """
    n = len(samples)
    idx = np.asarray(lit_index)
    AJ = np.stack([responses["Ju"], responses["Jv"]], axis=-1)          # (m, D, 3, 2)
    AM = np.stack([responses["Mu"], responses["Mv"]], axis=-1)
    m = len(idx)
    I2 = np.eye(2)
    e = np.asarray(incident, complex)[idx]
    if model == "aperture":
        KJ = {"huygens": -I2 / eta, "magnetic": 0 * I2, "electric": -2 * I2 / eta}[radiator]
        KM = {"huygens": _X, "magnetic": 2 * _X, "electric": 0 * _X}[radiator]
        KJ = np.broadcast_to(KJ, (m, 2, 2)).astype(complex)
        KM = np.broadcast_to(KM, (m, 2, 2)).astype(complex)
        J0 = np.zeros((m, 2), complex)
        M0 = np.zeros((m, 2), complex)
    else:
        Zwi = np.asarray(W, float)[idx] / eta                             # Z_w^-1
        KJ = -Zwi
        KM = np.broadcast_to(_X, (m, 2, 2)).astype(complex)
        J0 = np.einsum("nab,nb->na", Zwi, e)
        M0 = e @ _X.T
    Gc = np.einsum("ndkb,nba->ndka", AJ, KJ) + np.einsum("ndkb,nba->ndka", AM, KM)   # (m, D, 3, 2)
    F0 = np.einsum("ndkb,nb->dk", AJ, J0) + np.einsum("ndkb,nb->dk", AM, M0)          # (D, 3)
    D, C = basis.shape[0], basis.shape[1]
    G = np.zeros((D, C, n, 2), complex)
    G[:, :, idx, :] = np.einsum("dck,ndka->dcna", basis, Gc)
    F0p = np.einsum("dck,dk->dc", basis, F0)
    Zw = np.linalg.inv(np.asarray(W, float)) * eta                       # (N, 2, 2)
    return ScatteringOperator(model=model, outputs=outputs, directions=directions, points=points, G=G, F0=F0p,
                              incident=incident, Zw=Zw, lit=np.zeros(n, bool) if m == 0 else
                              np.isin(np.arange(n), idx), areas=samples.areas, cell_of=cell_of,
                              frequency=frequency, eta=eta, amplitude=amplitude, cos_theta=cos_theta,
                              plane=plane, profile=profile)


__all__ = ["ScatteringOperator"]
