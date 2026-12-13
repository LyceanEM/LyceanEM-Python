"""
Dr.Jit + Mitsuba implementation of the backend interface.

Everything here is a thin mapping onto Dr.Jit array operations. Kernels are
traced lazily: a whole hop (loop over sources, ray test, propagator, surface
operator, reduction) becomes one GPU kernel when its outputs are evaluated,
and data stay on the device between hops. Only the final observables are
copied back with ``to_numpy``.

Backends: CUDA (OptiX ray tracing on RT cores), Metal (Apple Silicon, Metal
ray tracing) or LLVM (CPU, Embree), chosen by the Mitsuba variant.

References (keys in REFERENCES.md): Dr.Jit's tracing JIT, symbolic loops and
opaque parameters [Jakob et al. 2022]; Mitsuba 3 scenes and ``ray_test``
[Mitsuba 3]; OptiX BVH traversal and ray-triangle tests on RT cores [Parker
et al. 2010]; Embree on the CPU [Wald et al. 2014]. Geometry and ray tests are
float32 on every backend, which is why long paths use frames
(``kernels.SampleSet``) [Goldberg 1991].

Points to confirm on the first run with a real install (they could not be
executed where this prototype was written):
  * ``Scene.ray_test(ray, active=...)`` keyword name.
  * The ``mi.Mesh`` constructor: the tensor form is tried first, then the
    older vertex_count/face_count form.
  * The Complex2f type is taken from the module that defines ``mi.Float``.
"""
import importlib

import numpy as np


class DrJitOps:
    name = "drjit"
    target_lanes = 1 << 20          # aim for about a million lanes per launch
    bytes_per_lane = 256            # estimate: lane state, gathered geometry, accumulators (float32)
    ray_pairs = 0                   # rays are traced by the backend's own BVH
    max_lanes = 1 << 24             # 16M lanes per launch fill any current GPU

    def __init__(self, variants=("cuda_ad_rgb", "metal_ad_rgb", "llvm_ad_rgb")):
        import drjit as dr
        import mitsuba as mi
        mi.set_variant(*variants)    # first available variant wins
        self.dr, self.mi = dr, mi
        self.variant = mi.variant()
        mod = None
        try:
            mod = importlib.import_module(mi.Float.__module__)
        except Exception:
            pass
        if mod is None or not hasattr(mod, "Complex2f"):
            prefix = self.variant.split("_")[0]          # cuda / metal / llvm
            mod = getattr(getattr(dr, prefix), "ad")
        self.mod = mod
        self.Float, self.UInt32, self.Bool = mod.Float, mod.UInt32, mod.Bool
        self.Complex = mod.Complex2f
        self.on_gpu = self.variant.split("_")[0] in ("cuda", "metal")

    # --- memory ---------------------------------------------------------------
    def available_memory(self):
        """Free device memory: NVML on CUDA (if pynvml is installed), host memory on LLVM/Metal."""
        from ..memory import gpu_available_memory, host_available_memory
        if self.variant.startswith("cuda"):
            return gpu_available_memory()
        return host_available_memory()            # LLVM, and Metal's unified memory

    def release(self):
        """Finish queued work and return Dr.Jit's cached allocations to the driver.

        Dr.Jit keeps freed blocks in an allocation cache for reuse;
        ``flush_malloc_cache`` hands them back, so other processes (and the
        next model) see the memory as free [Dr.Jit API: flush_malloc_cache].
        """
        self.dr.sync_thread()
        self.dr.flush_malloc_cache()

    # --- array creation and conversion -------------------------------------
    def f(self, a):
        return self.Float(np.ascontiguousarray(a, dtype=np.float32))

    def u32(self, a):
        return self.UInt32(np.ascontiguousarray(a, dtype=np.uint32))

    def c(self, a):
        a = np.asarray(a, dtype=np.complex64)
        return self.Complex(self.f(a.real), self.f(a.imag))

    def to_numpy(self, x):
        if isinstance(x, self.Complex):
            return (np.asarray(self.dr.real(x).numpy(), dtype=np.float64)
                    + 1j * np.asarray(self.dr.imag(x).numpy(), dtype=np.float64))
        return np.asarray(x.numpy())

    def opaque_f(self, v):
        # opaque = passed to the kernel as a parameter, not baked in as a literal
        return self.dr.opaque(self.Float, float(v))

    def opaque_c(self, z):
        z = complex(z)
        return self.Complex(self.opaque_f(z.real), self.opaque_f(z.imag))

    def arange(self, n):
        return self.dr.arange(self.UInt32, n)

    def zeros_f(self, n):
        return self.dr.zeros(self.Float, n)

    def zeros_c(self, n):
        return self.dr.zeros(self.Complex, n)

    def czero(self):
        return self.dr.zeros(self.Complex, 1)

    # --- complex -------------------------------------------------------------
    def cplx(self, re, im):
        return self.Complex(re, im)

    def real(self, z):
        return self.dr.real(z)

    def imag(self, z):
        return self.dr.imag(z)

    def conj(self, z):
        return self.dr.conj(z)

    # --- math --------------------------------------------------------------
    def rcp(self, x):
        return self.dr.rcp(x)

    def sqrt(self, x):
        return self.dr.sqrt(x)

    def rsqrt(self, x):
        return self.dr.rsqrt(x)

    def sincos(self, x):
        return self.dr.sincos(x)

    def exp(self, x):
        return self.dr.exp(x)

    def log(self, x):
        """Natural logarithm of a positive real array (edge-current fringe functions)."""
        return self.dr.log(x)

    def to_index(self, x):
        """A non-negative real array truncated to integer indices (table look-ups)."""
        return self.UInt32(x)

    def atan2(self, y, x):
        """Four-quadrant arctangent, radians in (-pi, pi] (edge-current wedge angles)."""
        return self.dr.atan2(y, x)

    def select(self, m, a, b):
        return self.dr.select(m, a, b)

    def maximum(self, a, b):
        return self.dr.maximum(a, b)

    def abs(self, x):
        return self.dr.abs(x)

    # --- memory ------------------------------------------------------------
    def gather_f(self, src, idx, active=True):
        return self.dr.gather(self.Float, src, idx, active)

    def gather_c(self, src, idx, active=True):
        return self.dr.gather(self.Complex, src, idx, active)

    def scatter_add(self, target, value, idx):
        self.dr.scatter_add(target, value, idx)

    def scatter(self, target, value, idx):
        self.dr.scatter(target, value, idx)

    def block_sum_f(self, x, block):
        return self.dr.block_sum(x, block)

    def block_sum_c(self, z, block):
        return self.Complex(self.dr.block_sum(self.dr.real(z), block),
                            self.dr.block_sum(self.dr.imag(z), block))

    # --- 32-bit words (visibility masks) -------------------------------------
    def zeros_u(self, n):
        return self.dr.zeros(self.UInt32, n)

    def gather_u(self, src, idx, active=True):
        return self.dr.gather(self.UInt32, src, idx, active)

    def set_bit(self, word, j, cond):
        return self.dr.select(cond, word | (self.UInt32(1) << j), word)

    def has_bit(self, word, j):
        return ((word >> j) & 1) == 1

    def words_to_numpy(self, words):
        return np.asarray(words.numpy(), dtype=np.uint32)

    def eval(self, *args):
        self.dr.eval(*args)

    def sync(self):
        # wait for queued kernels, so wall-clock timings measure the work
        self.dr.sync_thread()

    # --- control flow -------------------------------------------------------
    def while_loop(self, state, cond, body):
        # Symbolic loop: traced once, compiled into the enclosing kernel.
        return self.dr.while_loop(state, cond, body)

    # --- geometry -----------------------------------------------------------
    def build_scene(self, vertices, faces):
        """Mitsuba scene holding one triangle mesh; the backend builds its BVH once here."""
        mi = self.mi
        V = np.ascontiguousarray(vertices, dtype=np.float32)
        F = np.ascontiguousarray(faces, dtype=np.uint32)
        try:
            mesh = mi.Mesh("lyceanem", faces=self.mod.TensorXu(F),
                           positions=self.mod.TensorXf(V))
        except Exception:
            mesh = mi.Mesh("lyceanem", vertex_count=len(V), face_count=len(F),
                           has_vertex_normals=False, has_vertex_texcoords=False)
            params = mi.traverse(mesh)
            params["vertex_positions"] = self.Float(V.ravel())
            params["faces"] = self.UInt32(F.ravel())
            params.update()
        return mi.load_dict({"type": "scene", "lyceanem": mesh})

    def ray_occluded(self, scene, o, d, tmax, active):
        """True where the segment o + t d, 0 < t < tmax, is blocked by any triangle.

        A shadow ray: ``Scene.ray_test`` stops at the first hit, cheaper than
        a closest-hit query. Traversal and intersection run in the BVH of the
        backend (OptiX on RT cores, Embree, or Metal) [Parker et al. 2010;
        Wald et al. 2014; PBRT].
        """
        mi = self.mi
        ray = mi.Ray3f(o=mi.Point3f(*o), d=mi.Vector3f(*d))
        ray.maxt = tmax
        return scene.ray_test(ray, active=active)
