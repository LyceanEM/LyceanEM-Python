"""
Model functions: far fields, fields at points, coupling, aperture projection and RCS.

Each function takes typed inputs (:mod:`lyceanem.primitives`,
:mod:`lyceanem.scene`, :mod:`lyceanem.excitation`, :mod:`lyceanem.grids`)
and returns one result object (:mod:`lyceanem.results`). The module-level
functions create a one-off :class:`~lyceanem.Solver`; create a Solver yourself to
reuse ray-tracing structures across calls (sweeps over angle or beam).

What a model computes
---------------------
1. The excitation is resolved against the aperture at the model frequency,
   and the antenna's radiator turns the aperture field into equivalent
   currents J, M on the aperture points [AEE §7.8; AT §12.2].
2. ``line_of_sight``: the currents radiate directly to the observers (or
   directions), with shadowing by every mesh in the scene. Near-field
   observers use the exact point-current fields, far-field directions the
   radiation integral [AEE §6.7-6.8].
3. ``scattering = n``: the same currents illuminate every scattering
   surface; physical-optics currents are induced (per material, which may
   differ from triangle to triangle), and each further order re-radiates
   them onto the surfaces (iterative PO [Obelleiro et al. 1995]). The sum
   of all orders radiates to the observers [AEE §7.10-7.11; Knott et al.].
4. ``physics``: :class:`~lyceanem.Physics` adds, on request, the fringe
   field of sharp edges (equivalent edge currents [Michaeli 1984, 1986a])
   to any model with scattering, and puts Fock transition and
   creeping-wave currents on smooth convex parts [Fock 1965; Pathak et al.
   1980], for plane waves and for the field of an antenna. The default is
   physical optics alone, and a mesh with no material is a perfect
   conductor: the fastest path.

Every step runs as fused kernels on the chosen engine
(:mod:`lyceanem.engines`); see :doc:`/theory/index` for the physics and
:doc:`/user_guide/engines` for performance.
"""
from __future__ import annotations

import warnings
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import Optional, Sequence

import numpy as np

from . import _validate as V
from . import memory as M
from .core import creeping as CR
from .core import edges as ED
from .core import kernels as K
from .core import physics as P
from .engines import Engine, EngineName, Precision, get_engine
from .errors import InputError, NearFieldWarning, NotSupportedError, PhysicsWarning
from .excitation import Excitation
from .grids import SphericalGrid
from .materials import Physics
from .primitives import Pose, PointSet, TriangleMesh
from .results import (ApertureProjection, CouplingMatrix, ElementPatterns, FarfieldPattern,
                      FieldAtPoints, MultistaticScatteringMatrix, ScatteringMatrix)
from .scene import C0, FREE_SPACE, Antenna, Environment, Medium, Surface, _as_surface


# ----------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------
def aperture_currents(E: np.ndarray, aperture: PointSet, radiator: str, eta: complex):
    """Equivalent currents (J, M) per unit area for an aperture field E (N, 3).

    * huygens:  J = n x H = -E_t / eta, M = E x n (forward-travelling aperture
      wave, H = n x E / eta) [AEE §7.8; AT §12.2]
    * magnetic: J = 0, M = 2 E x n (PEC-backed aperture, image theory;
      Smythe's first-kind Rayleigh-Sommerfeld form) [AEE §7.4; Smythe 1947]
    * electric: J = -2 E / eta, M = 0 (PMC-backed: an electric current
      element along E)

    All three radiate F = -(jk/4 pi) sum 2 E_t A exp(jk r.r') at broadside.
    """
    n = aperture.normals
    if radiator == "huygens":
        Et = E - np.sum(E * n, axis=1, keepdims=True) * n
        return -Et / eta, np.cross(E, n)
    if radiator == "magnetic":
        return None, 2.0 * np.cross(E, n)
    if radiator == "electric":
        return -2.0 * E / eta, None
    raise InputError(f"unknown radiator {radiator!r}")


def _core_medium(xp, medium: Medium, frequency: float):
    """The medium's constants at one frequency, for the kernels (any ``lyceanem.media`` medium too)."""
    return P.Medium(xp, frequency, eps_r=complex(medium.eps_r(frequency)),
                    mu_r=complex(medium.mu_r(frequency)))


def _check_scattering(scattering: int, engine: Engine) -> int:
    if isinstance(scattering, bool) or int(scattering) != scattering or scattering < 0:
        raise InputError(f"scattering must be a non-negative integer; got {scattering!r}")
    if scattering > engine.max_scattering:
        raise NotSupportedError(f"scattering={scattering}: the {engine.name} engine supports up to "
                                f"{engine.max_scattering} scattering orders")
    return int(scattering)


def _extent(points: np.ndarray, center=(0.0, 0.0, 0.0)) -> float:
    """Largest distance of any point from ``center``."""
    if len(points) == 0:
        return 0.0
    return float(np.linalg.norm(points - np.asarray(center, float), axis=1).max())


def _to_host3(xp, vec) -> np.ndarray:
    """Three device arrays to one (n, 3) complex host array."""
    xp.eval(*vec)
    return np.stack([np.asarray(xp.to_numpy(c)) for c in vec], axis=-1).astype(complex)


def _material_core(surfaces: list, physics: Physics) -> tuple[dict, np.ndarray]:
    """One kernel material for a list of surfaces, and which samples are perfect conductors.

    All perfect conductors (or ``Physics(materials="pec")``): the PEC
    operator, electric currents only: the fast path. One scalar impedance
    everywhere: a single opaque constant. Scalar impedances that differ:
    one per sample, gathered inside the kernels ("cell_impedance"). Tensor
    impedances or layer stacks anywhere: the general operator, with every
    sample's tensor, axis and stack table row ("general").
    """
    n = sum(len(s.mesh) for s in surfaces)
    if physics.materials == "pec":
        return {"type": "pec"}, np.ones(n, bool)
    parts = [s.material._cells(s.mesh) for s in surfaces]
    kind = np.concatenate([c["kind"] for c in parts])
    Z = np.concatenate([c["Z"] for c in parts])
    pec = kind == 0
    if pec.all():
        return {"type": "pec"}, pec
    scalar = (kind < 2) & (Z[:, 1] == 0) & (Z[:, 2] == 0) & (Z[:, 0] == Z[:, 3])
    if scalar.all():
        zs = Z[:, 0]
        if np.all(zs == zs[0]):
            return {"type": "impedance", "Zs": complex(zs[0])}, pec
        return {"type": "cell_impedance", "Zs": zs.copy()}, pec
    stacks, rows = [], []
    for c in parts:                                    # one table row per distinct stack object
        row = np.full(len(c["kind"]), -1)
        for j, st in enumerate(c["stacks"]):
            if not any(st is other for other in stacks):
                stacks.append(st)
            row[c["stack"] == j] = next(i for i, other in enumerate(stacks) if other is st)
        rows.append(row)
    return {"type": "general", "kind": kind, "Z": Z, "axis": np.concatenate([c["axis"] for c in parts]),
            "stack": np.concatenate(rows), "stacks": stacks}, pec


def _chunk_core(core: dict, lo: int, hi: int) -> dict:
    """The material of samples [lo, hi)."""
    if core["type"] == "cell_impedance":
        return {"type": "cell_impedance", "Zs": core["Zs"][lo:hi]}
    if core["type"] == "general":
        return dict(core, **{k: core[k][lo:hi] for k in ("kind", "Z", "axis", "stack")})
    return core


def _edge_host(surfaces: list, pec: np.ndarray, wavelength: float, physics: Physics) -> dict:
    """Edge samples of the scattering surfaces (host arrays; see ``edges.edges_from_mesh``).

    pec : boolean per triangle, True for perfect conductors.

    The surfaces are merged first so that parts sharing a seam do not show a
    false open edge there. Only edges between perfectly conducting triangles
    are kept [Michaeli 1984]; a PhysicsWarning reports the edges left out
    (coated wedges need the Maliuzhinets solution [Senior & Volakis 1995
    ch. 4], which is not implemented).
    """
    mesh = TriangleMesh.merge([s.mesh for s in surfaces])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        host = ED.edges_from_mesh(mesh.vertices, mesh.triangles,
                                  wavelength / physics.samples_per_wavelength,
                                  physics.edge_turn_deg, face_ok=pec)
    skipped = host["stats"].get("not_pec", 0)
    if skipped:
        warnings.warn(f"{skipped} edges border cells that are not perfect conductors and get no edge currents: "
                      "impedance wedges are not modelled, so those edges are physical optics only",
                      PhysicsWarning, stacklevel=2)
    return host


_CTX_SCENE = object()        # "use the context's own scene" for the chunked stages


def _look_vectors(az_deg, el_deg, what: str = "el_deg"):
    """Unit vectors r (towards the antenna), theta_hat and phi_hat for azimuth / elevation in degrees.

    (H, V) = (phi_hat, theta_hat) at each direction is the polarisation basis
    of the scattering matrices [Lee & Pottier 2009; AEE §4.4].
    """
    az, el = np.broadcast_arrays(np.atleast_1d(np.asarray(az_deg, float)),
                                 np.atleast_1d(np.asarray(el_deg, float)))
    az, el = az.ravel(), el.ravel()
    if np.any(np.abs(el) > 90):
        raise InputError(f"{what} must be within [-90, 90]")
    a, e = np.radians(az), np.radians(el)
    r = np.stack([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)], -1)
    th = np.pi / 2 - e
    t = np.stack([np.cos(th) * np.cos(a), np.cos(th) * np.sin(a), -np.sin(th)], -1)
    p = np.stack([-np.sin(a), np.cos(a), np.zeros_like(a)], -1)
    return az, el, r, t, p


def _source_centre(positions: np.ndarray, areas: np.ndarray, J, Mc, eta: complex) -> np.ndarray:
    """Current-weighted centre of a set of source points, (3,).

    Stands in for the source point when the divergence of the rays arriving
    at a shadow boundary is needed (``creeping.fock_current``); exact for a
    single point.
    """
    w = np.zeros(len(positions))
    if J is not None:
        w = w + np.linalg.norm(J, axis=1)
    if Mc is not None:
        w = w + np.linalg.norm(Mc, axis=1) / abs(eta)
    w = w * areas
    if not w.sum() > 0:
        return positions.mean(axis=0)
    return (w[:, None] * positions).sum(axis=0) / w.sum()


class _CreepSet:
    """The smooth convex PEC faces of the scatterers, which carry Fock currents.

    These faces are treated by surface equivalence on the closed surface
    [AEE §7.8]: their current (physical optics corrected by the Fock
    functions on the lit side, creeping waves in the shadow) radiates with
    no facing test and freely through the body behind it, and they do not
    block the direct field or each other's scattered field; their shadow is
    the field their own lit-side current radiates forwards. ``scene`` is
    therefore the ray-tracing structure of everything else (None if there is
    nothing else), and it shadows these currents only in front of each face
    (``kernels.SampleSet(back_free=True)``).
    """

    def __init__(self, xp, surfaces: list, pec: np.ndarray, others: list, physics: Physics, origin):
        mesh = TriangleMesh.merge([s.mesh for s in surfaces])
        self.body = CR.MeshBody(mesh.vertices, mesh.triangles, face_ok=pec,
                                turn_deg=physics.edge_turn_deg)
        self.idx = np.flatnonzero(self.body.ok)
        self.n = len(self.idx)
        self.density = physics.samples_per_wavelength / 2.5
        self.threshold = physics.creeping_threshold_db
        self.samples, self.scene = None, None
        if self.n:
            b = self.body
            self.samples = K.SampleSet(xp, b.pos[self.idx], b.ns[self.idx], b.area[self.idx], self.n,
                                       facing=False, origin=origin, back_free=True)
            parts = list(others)
            if not b.ok.all():
                parts.append(TriangleMesh(mesh.vertices, mesh.triangles[~b.ok], mesh.origin))
            if parts:
                m = TriangleMesh.merge(parts)
                self.scene = xp.build_scene(m.vertices, m.triangles)


def _n_samples(geo) -> int:
    """Scatter samples a run will create (one per triangle of every scattering surface)."""
    return sum(len(s.mesh) for s in geo.surfaces)


@dataclass
class _Geometry:
    """Everything one model run needs, in world coordinates."""

    aperture: PointSet
    J: Optional[np.ndarray]
    M: Optional[np.ndarray]
    occluder_keys: tuple
    occluders: list
    surfaces: list


class _Context:
    """State shared by the chunked launches of one model.

    Holds the scene, the memory plan, the scatter samples (on the host, with
    their materials), the edge samples when edge currents are on, and any
    visibility masks worth keeping. A mask is kept
    only for a hop that runs more than once with the same geometry (every
    frequency chunk of a time-domain model, every bounce order, every batch
    chunk) and only while the masks fit in ``plan.vis_bytes``; otherwise
    rays are traced inline, with identical results.
    """

    def __init__(self, solver: "Solver", plan: M.MemoryPlan, scene, surfaces: list,
                 frequency: float, repeats: int = 1, physics: Optional[Physics] = None,
                 wavelength: Optional[float] = None, occluders: Optional[list] = None) -> None:
        self.solver, self.xp, self.plan, self.scene = solver, solver.xp, plan, scene
        self.frequency, self.repeats = frequency, max(1, int(repeats))
        self.vis: dict = {}
        self.vis_used = 0
        self.use_vis = scene is not None
        self.n_scat = 0
        self.n_edge = 0
        self.creep = None
        self.physics = physics if physics is not None else Physics()
        if surfaces:
            ps = PointSet.merge([s.mesh.samples() for s in surfaces])
            self.scat_ps, self.n_scat = ps, len(ps)
            self.core, self.pec = _material_core(surfaces, self.physics)
            self.has_M = K.has_magnetic(self.core)
            self._mat = (None if self.core["type"] in ("cell_impedance", "general")
                         else K.prepare_material(self.xp, self.core))
            self.scat_block = solver._block(ps, frequency)
            self.scat_src = K.SampleSet(self.xp, ps.positions, ps.normals, ps.areas, len(ps),
                                        facing=True, origin=ps.origin, block=self.scat_block)
            if self.physics.edges:
                lam = wavelength if wavelength is not None else C0 / frequency
                self.edge_host = _edge_host(surfaces, self.pec, lam, self.physics)
                self.n_edge = len(self.edge_host["N"])
                self.edge_origin = ps.origin
                if self.n_edge:
                    self.edges = ED.Edges(self.xp, self.edge_host, origin=ps.origin)
            if self.physics.creeping:
                own = [s.mesh for s in surfaces]
                others = [m for m in (occluders or []) if all(m is not o for o in own)]
                cs = _CreepSet(self.xp, surfaces, self.pec, others, self.physics, ps.origin)
                self.creep = cs if cs.n else None

    @property
    def los_scene(self):
        """What blocks the direct path: everything but the faces that carry Fock currents."""
        return self.scene if self.creep is None else self.creep.scene

    def material(self, lo: int, hi: int, med=None) -> dict:
        """The prepared kernel material of scatter samples [lo, hi) (layer stacks tabulated for med)."""
        if self._mat is not None:
            return self._mat
        return K.prepare_material(self.xp, _chunk_core(self.core, lo, hi), med)

    def drop_caches(self) -> None:
        """Forget visibility masks and stop making new ones (after an out-of-memory)."""
        self.vis.clear()
        self.vis_used = 0
        self.use_vis = False

    def visibility(self, key, src, obs, uses: int, nb: int = 1, per_batch: bool = False):
        """A visibility mask for a hop, if it saves ray passes and fits the budget.

        Without a mask the hop traces every pair once per tile of batches
        (once per batch in a frequency sweep), and again every time it runs
        (``uses``). A mask traces every pair once. It is kept when that
        saves at least one pass.
        """
        if not self.use_vis or src.geom_div or obs.geom_div or not K.same_frame(src, obs):
            return None
        tile = 1 if per_batch else K.choose_tile(nb, src, obs)
        if uses * -(-nb // tile) < 2:
            return None
        if key in self.vis:
            return self.vis[key]
        nbytes = K.visibility_bytes(obs.n, src.n)
        lanes = obs.n * ((src.n + 31) // 32)
        if self.vis_used + nbytes > self.plan.vis_bytes or lanes > self.plan.lanes:
            return None
        v = K.build_visibility(self.xp, self.scene, src, obs)
        self.vis[key] = v
        self.vis_used += nbytes
        return v

    def scatter_obs(self, lo: int, hi: int):
        """Scatter samples [lo, hi) as one-sided observers."""
        ps = self.scat_ps
        return K.SampleSet(self.xp, ps.positions[lo:hi], ps.normals[lo:hi], ps.areas[lo:hi],
                           hi - lo, facing=True, origin=ps.origin, block=self.scat_block)


# ----------------------------------------------------------------------------
# Solver
# ----------------------------------------------------------------------------
class Solver:
    """Runs models on one engine, in chunks that fit a memory budget, and caches ray tracing.

    Parameters
    ----------
    engine : "auto" (default), "drjit" or "numpy"; see :func:`lyceanem.engines.get_engine`
    precision : "single", "double" or None (the engine's native precision)
    memory_limit : working-memory budget per model, in bytes or as a string
        such as ``"8GB"``; None takes :func:`lyceanem.memory.set_memory_limit`,
        then ``LYCEANEM_MEMORY_LIMIT``, then half the memory available (see
        :mod:`lyceanem.memory`).
    free_memory : free transient memory after every model call (default
        True); cached ray-tracing structures are kept until :meth:`~lyceanem.Solver.release`.
    physics : :class:`~lyceanem.Physics`, the scattering mechanisms every
        model on this solver includes unless the call gives its own. The
        default is physical optics on the assigned materials (PEC where none
        is assigned), with no edge or creeping-wave terms.

    Every model splits its outputs (sinks, directions, looks, scatter
    samples) and batches (elements, frequencies) into launches that fit the
    budget, and halves a launch that still runs out of memory. Use it as a
    context manager to give everything back at the end::

        with lem.Solver(memory_limit="16GB") as solver:
            for steer in directions:
                ...

    The ray-tracing cache is keyed by the identity of the meshes and the
    poses applied to them. Meshes are immutable, so a sweep that reuses the
    same objects (moving a beam, changing frequency) builds each structure
    once.
    """

    def __init__(self, engine: EngineName = "auto", precision: Optional[Precision] = None, *,
                 memory_limit: M.MemoryLimit = None, free_memory: bool = True,
                 physics: Optional[Physics] = None) -> None:
        self.physics = self._check_physics(physics) or Physics()
        self.engine = get_engine(engine, precision)
        self.memory_limit = M.parse_bytes(memory_limit)
        self.free_memory = bool(free_memory)
        self._scenes: dict = {}

    def __repr__(self) -> str:
        return f"Solver({self.engine!r}, {len(self._scenes)} cached scenes)"

    def __enter__(self) -> "Solver":
        return self

    def __exit__(self, *exc) -> None:
        self.release()

    @property
    def xp(self):
        return self.engine.xp

    @staticmethod
    def _check_physics(physics):
        if physics is not None and not isinstance(physics, Physics):
            raise InputError(f"physics must be a lyceanem.Physics; got {type(physics).__name__}")
        return physics

    def _physics(self, physics: Optional[Physics]) -> Physics:
        """The physics options of one call: its own, else the solver's."""
        return self._check_physics(physics) or self.physics

    def plan(self) -> M.MemoryPlan:
        """The memory plan models on this solver use now (budget, lanes per launch, caps)."""
        return M.plan(self.engine, self.memory_limit)

    def clear_cache(self) -> None:
        """Drop cached ray-tracing structures."""
        self._scenes.clear()

    def release(self) -> None:
        """Drop cached ray-tracing structures and return all freed memory to the driver or OS."""
        self._scenes.clear()
        M.free_transient(self.xp)

    @contextmanager
    def _running(self):
        """Engine settings for one model, and transient memory freed afterwards."""
        plan = self.plan()
        xp = self.xp
        old_pairs = xp.ray_pairs
        if plan.ray_pairs:
            xp.ray_pairs = plan.ray_pairs
        try:
            yield plan
        finally:
            xp.ray_pairs = old_pairs
            if self.free_memory:
                M.free_transient(xp)

    # -- geometry -------------------------------------------------------------
    def _scene(self, keys: tuple, meshes: list):
        """Ray-tracing structure for the union of ``meshes`` (None if there are none)."""
        if not meshes:
            return None
        hit = self._scenes.get(keys)
        if hit is None:
            m = TriangleMesh.merge(meshes)
            if len(self._scenes) >= 8:
                self._scenes.clear()
            hit = (meshes, self.xp.build_scene(m.vertices, m.triangles))
            self._scenes[keys] = hit
        return hit[1]

    def _geometry(self, antenna: Antenna, excitation: Excitation, environment, scattering: int,
                  wavelength: float, eta: complex) -> _Geometry:
        if not isinstance(antenna, Antenna):
            raise InputError(f"expected an Antenna; got {type(antenna).__name__}")
        env = environment if environment is not None else Environment()
        if not isinstance(env, Environment):
            raise InputError(f"environment must be an Environment; got {type(env).__name__}")
        ap = antenna.world_aperture()
        E = np.asarray(excitation.resolve(ap, wavelength=wavelength, radiator=antenna.radiator,
                                          eta=eta), dtype=complex)
        if E.shape != (len(ap), 3):
            raise InputError(f"excitation gave fields of shape {E.shape}; expected ({len(ap)}, 3)")
        J, Mc = aperture_currents(E, ap, antenna.radiator, eta)

        ident = Pose().matrix.tobytes()
        keys, occ, surfaces = [], [], []
        if antenna.structure is not None:
            surf = antenna.world_structure()
            orig = antenna.structure.mesh if isinstance(antenna.structure, Surface) else antenna.structure
            keys.append((id(orig), antenna.pose.matrix.tobytes()))
            occ.append(surf.mesh)
            surfaces.append(surf)
        for m in env.blockers:
            keys.append((id(m), ident))
            occ.append(m)
        for s in env.scatterers:
            keys.append((id(s.mesh), ident))
            occ.append(s.mesh)
            surfaces.append(s)
        for m in occ:
            if not np.array_equal(m.origin, ap.origin):
                raise NotSupportedError("meshes must share the sources' frame origin; geometry in "
                                        "different frames can only be joined by free space")
        return _Geometry(ap, J, Mc, tuple(keys), occ, surfaces if scattering else [])

    @staticmethod
    def _block(points: PointSet, frequency: float):
        """Sub-block size for long paths (None when the set is small enough)."""
        b = K.block_size_for(frequency)
        return b if _extent(points.positions, points.positions.mean(axis=0)) > 0.5 * b else None

    def _sources(self, geo: _Geometry, per_point: bool, b0: int, b1: int, block=None):
        """Device sample set and currents: the whole aperture, or points [b0, b1) as batches."""
        xp, ap = self.xp, geo.aperture
        sl = slice(b0, b1) if per_point else slice(0, len(ap))
        n = sl.stop - sl.start
        src = K.SampleSet(xp, ap.positions[sl], ap.normals[sl], ap.areas[sl],
                          1 if per_point else n, geom_div=1 if per_point else 0,
                          facing=True, origin=ap.origin, block=None if per_point else block)
        J = None if geo.J is None else K.upload_currents(xp, geo.J[sl])
        Mc = None if geo.M is None else K.upload_currents(xp, geo.M[sl])
        return src, J, Mc, (n if per_point else 1)

    @staticmethod
    def _centres(geo: _Geometry, per_point: bool, b0: int, b1: int, eta: complex) -> np.ndarray:
        """Effective source point of each batch, (nb, 3): the point itself, or the aperture's centre."""
        ap = geo.aperture
        if per_point:
            return ap.positions[b0:b1]
        return _source_centre(ap.positions, ap.areas, geo.J, geo.M, eta)[None]

    @staticmethod
    def _batch_step(plan: M.MemoryPlan, n_batch: int, n_out: int, n_scat: int,
                    n_edge: int = 0) -> int:
        """Batches per chunk: lanes for the widest stage, and induced currents, within budget."""
        if n_batch <= 1:
            return 1
        widest = max(n_out, n_scat, n_edge, 1)
        by_lanes = plan.lanes // min(widest, plan.lanes)
        by_currents = plan.current_bytes // (n_scat * 96) if n_scat else n_batch
        return int(max(1, min(n_batch, by_lanes, by_currents)))

    # -- chunked stages -------------------------------------------------------
    def _scatter_currents(self, ctx: _Context, src, J, Mc, nb: int, med, uses: int, key):
        """Induced currents at every scatter sample, host arrays (nb, n_scat, 3), chunked.

        One near-field hop into each chunk of samples, with the surface
        operator of each sample's material (PEC, one impedance, or one
        impedance per sample gathered by index) applied in the same pass
        [AEE §7.10-7.11; Senior & Volakis 1995].
        """
        xp, n = self.xp, ctx.n_scat
        Jh = np.zeros((nb, n, 3), complex)
        Mh = np.zeros((nb, n, 3), complex) if ctx.has_M else None

        def run(lo, hi):
            obs = ctx.scatter_obs(lo, hi)
            m = hi - lo
            vis = ctx.visibility((key, lo, hi), src, obs, uses, nb, med.per_batch)
            E, H = K.hop(xp, ctx.scene, src, J, Mc, obs, nb, med,
                         n_split=ctx.plan.split(nb * m, src.n), vis=vis)
            lane = xp.arange(nb * m)
            b = lane // m
            o = lane - b * m
            nt = K.gather3(xp, obs.nrm, o)
            med_op = med.at(xp, b) if med.per_batch else med
            Jc, Mcc = K.apply_operator(xp, ctx.material(lo, hi, med), nt, E, H, med_op, o,
                                       batch=b if med.per_batch else None)
            jh = None if Jc is None else _to_host3(xp, Jc).reshape(nb, m, 3)
            mh = None if Mcc is None else _to_host3(xp, Mcc).reshape(nb, m, 3)
            if jh is not None:
                Jh[:, lo:hi] = jh
            if Mh is not None and mh is not None:
                Mh[:, lo:hi] = mh

        M.run_chunked(n, ctx.plan.per_chunk(nb), run, xp, what="scatter samples",
                      on_oom=ctx.drop_caches)
        return Jh, Mh

    def _bounces(self, ctx: _Context, src, J, Mc, nb: int, med, n_orders: int, uses_first: int,
                 key, host: bool = False):
        """Summed induced currents of every scattering order, uploaded for the final hop.

        Order 1 from the source currents, order n+1 from order n (iterative
        PO [Obelleiro et al. 1995]). Each order's currents pass through the
        host, so only one chunk of fields is on the device at a time.
        host=True returns the host arrays instead: (J_total, M_total,
        J_first_order), each (nb, n_scat, 3).
        """
        xp = self.xp
        Jh, Mh = self._scatter_currents(ctx, src, J, Mc, nb, med, uses_first, (key, "scat"))
        J1 = Jh
        Jt = Jh.copy()
        Mt = None if Mh is None else Mh.copy()
        for _ in range(2, n_orders + 1):
            Jd = K.upload_currents(xp, Jh.reshape(-1, 3))
            Md = None if Mh is None else K.upload_currents(xp, Mh.reshape(-1, 3))
            Jh, Mh = self._scatter_currents(ctx, ctx.scat_src, Jd, Md, nb, med,
                                            ctx.repeats * (n_orders - 1), ("scat", "scat"))
            del Jd, Md
            Jt += Jh
            if Mh is not None:
                Mt = Mh.copy() if Mt is None else Mt + Mh
        if host:
            return Jt, Mt, J1
        J_up = K.upload_currents(xp, Jt.reshape(-1, 3))
        M_up = None if Mt is None else K.upload_currents(xp, Mt.reshape(-1, 3))
        return J_up, M_up

    # -- creeping waves for the field of a source -------------------------------------
    def _fields_at(self, ctx: _Context, src, J, Mc, nb: int, med, pos: np.ndarray, scene):
        """E, H (nb, n, 3) of the source currents at points, on the host, chunked.

        pos is (n, 3) for points shared by all batches or (nb, n, 3) for a
        different set per batch. The points receive from every direction;
        ``scene`` shadows them (None: free space).
        """
        xp = self.xp
        per_batch = pos.ndim == 3
        n = pos.shape[-2]
        E = np.zeros((nb, n, 3), complex)
        H = np.zeros((nb, n, 3), complex)
        up = np.tile([0.0, 0.0, 1.0], (n * (nb if per_batch else 1), 1)).reshape(-1, n, 3)

        def run(lo, hi):
            m = hi - lo
            if per_batch:
                obs = K.SampleSet(xp, pos[:, lo:hi].reshape(-1, 3), up[:, lo:hi].reshape(-1, 3),
                                  np.ones(nb * m), m, geom_div=1, facing=False,
                                  origin=ctx.scat_ps.origin)
            else:
                obs = K.SampleSet(xp, pos[lo:hi], up[0, lo:hi], np.ones(m), m, facing=False,
                                  origin=ctx.scat_ps.origin)
            e, h = K.hop(xp, scene, src, J, Mc, obs, nb, med,
                         n_split=ctx.plan.split(nb * m, src.n))
            E[:, lo:hi] = _to_host3(xp, e).reshape(nb, m, 3)
            H[:, lo:hi] = _to_host3(xp, h).reshape(nb, m, 3)

        M.run_chunked(n, ctx.plan.per_chunk(nb), run, xp, what="creeping-wave samples",
                      on_oom=ctx.drop_caches)
        return E, H

    def _fock_currents(self, ctx: _Context, src, J, Mc, nb: int, med, centres: np.ndarray) -> np.ndarray:
        """Fock currents on the creeping set for every batch, host (nb, n_c, 3).

        Three hops from the sources, then one surface-ray trace per batch on
        the host (``creeping.fock_current``):

        1. the free-space field at the faces, whose Poynting vector gives the
           local direction of travel and so the shadow boundary of each batch;
        2. the shadowed field at the faces, for the lit side;
        3. the shadowed field at each batch's launch points, for the creeping rays.

        The shadow rays of 2 and 3 end a twentieth of a mesh edge off the
        surface (so a convex body's own facets cannot clip them near
        grazing) and the fields are moved back to the surface along the
        direction of travel. ``centres`` (nb, 3) are the effective source
        points. Each frequency of a sweep is traced at its own wavenumber.
        """
        cs = ctx.creep
        body, idx = cs.body, cs.idx
        F = body.n_faces
        lift = CR.LIFT * body.h
        E0, H0 = self._fields_at(ctx, src, J, Mc, nb, med, body.pos[idx], None)
        Es, Hs = self._fields_at(ctx, src, J, Mc, nb, med, body.pos[idx] + lift * body.ns[idx],
                                 ctx.scene)
        ks = [float(med.gamma_h[b].imag) if med.per_batch else float(med.k_value) for b in range(nb)]
        launches = []
        for b in range(nb):
            s_face = np.zeros((F, 3))
            s_face[idx] = CR.poynting_directions(E0[b], H0[b])
            back = np.exp(1j * ks[b] * lift * np.sum(s_face[idx] * body.ns[idx], axis=1))[:, None]
            Es[b] *= back
            Hs[b] *= back
            launches.append((s_face, body.launch(s_face, body.h / cs.density)))
        del E0, H0
        out = np.zeros((nb, cs.n, 3), complex)
        n_max = max(len(la["face"]) for _, la in launches)
        pl = np.broadcast_to(body.pos[idx[0]], (nb, max(n_max, 1), 3)).copy()
        for b, (_, la) in enumerate(launches):
            pl[b, :len(la["face"])] = la["q"] + lift * la["n1"]
        El, Hl = self._fields_at(ctx, src, J, Mc, nb, med, pl, ctx.scene)
        etas = [complex(med.eta_h[b]) if med.per_batch else complex(med.eta_c) for b in range(nb)]
        Ef = np.zeros((F, 3), complex)
        Hf = np.zeros((F, 3), complex)
        for b, (s_face, la) in enumerate(launches):
            n = len(la["face"])
            Ef[idx], Hf[idx] = Es[b], Hs[b]
            # the launch point sits on the shadow boundary, where the lift is across the ray:
            # no phase to move back
            out[b] = CR.fock_current(body, ks[b], etas[b], s_face, la, El[b, :n], Hl[b, :n], Ef, Hf,
                                     centres[b], cs.threshold)[idx]
        return out

    def _scattered(self, ctx: _Context, src, J, Mc, nb: int, med, n_orders: int, uses_first: int,
                   key, centres):
        """Currents that radiate the scattered field: (J, M) on all samples and J on the creeping set.

        Without creeping waves: the summed PO currents of every order,
        uploaded, and None. With them: the first-order PO current on the
        smooth convex PEC faces is taken out of the sum and returned
        separately as the Fock current, to be radiated without a facing test
        (``_CreepSet``).
        """
        xp = self.xp
        if ctx.creep is None:
            Jt, Mt = self._bounces(ctx, src, J, Mc, nb, med, n_orders, uses_first, key)
            return Jt, Mt, None
        Jt, Mt, J1 = self._bounces(ctx, src, J, Mc, nb, med, n_orders, uses_first, key, host=True)
        Jc = self._fock_currents(ctx, src, J, Mc, nb, med, centres)
        Jt[:, ctx.creep.idx] -= J1[:, ctx.creep.idx]
        J_up = K.upload_currents(xp, Jt.reshape(-1, 3))
        M_up = None if Mt is None else K.upload_currents(xp, Mt.reshape(-1, 3))
        return J_up, M_up, K.upload_currents(xp, Jc.reshape(-1, 3))

    def _to_points(self, ctx: _Context, src, J, Mc, nb: int, med, sinks: PointSet, E_out,
                   H_out, b0: int, uses: int, key, scene=_CTX_SCENE) -> None:
        """Add the fields of (J, M) at the sinks into E_out[b0:b0+nb] (and H_out), chunked.

        ``scene`` replaces the context's scene for the shadow rays (and then
        no visibility mask is used).
        """
        xp, n = self.xp, len(sinks)
        blk = self._block(sinks, ctx.frequency)
        own = scene is _CTX_SCENE or scene is ctx.scene
        scene = ctx.scene if own else scene

        def run(lo, hi):
            sl = slice(lo, hi)
            obs = K.SampleSet(xp, sinks.positions[sl], sinks.normals[sl], np.ones(hi - lo),
                              hi - lo, facing=False, origin=sinks.origin, block=blk)
            vis = ctx.visibility((key, "sink", lo, hi), src, obs, uses, nb, med.per_batch) if own else None
            e, h = K.hop(xp, scene, src, J, Mc, obs, nb, med,
                         n_split=ctx.plan.split(nb * (hi - lo), src.n), vis=vis)
            eh = _to_host3(xp, e).reshape(nb, hi - lo, 3)
            hh = None if H_out is None else _to_host3(xp, h).reshape(nb, hi - lo, 3)
            E_out[b0:b0 + nb, sl] += eh
            if H_out is not None:
                H_out[b0:b0 + nb, sl] += hh

        M.run_chunked(n, ctx.plan.per_chunk(nb), run, xp, what="sinks", on_oom=ctx.drop_caches)

    def _to_directions(self, ctx: _Context, src, J, Mc, nb: int, med, dirs: np.ndarray, F_out,
                       b0: int, origin, scene=_CTX_SCENE) -> None:
        """Add the far-field vectors of (J, M) into F_out[b0:b0+nb], chunked over directions."""
        xp = self.xp
        scene = ctx.scene if scene is _CTX_SCENE else scene

        def run(lo, hi):
            d = K.upload_directions(xp, dirs[lo:hi])
            F = K.far_field(xp, scene, src, J, Mc, d, nb, med,
                            n_split=ctx.plan.split(nb * (hi - lo), src.n), origin=origin)
            F_out[b0:b0 + nb, lo:hi] += _to_host3(xp, F).reshape(nb, hi - lo, 3)

        M.run_chunked(len(dirs), ctx.plan.per_chunk(nb), run, xp, what="directions",
                      on_oom=ctx.drop_caches)

    # -- edge currents -----------------------------------------------------------
    def _edge_incidence(self, ctx: _Context, src, J, Mc, nb: int, med, uses: int, key):
        """Incidence data of the source field at every edge sample, chunked over edges.

        One near-field hop from the sources to each chunk of (lifted) edge
        points, shadow rays included, then the local incidence direction and
        edge-parallel field components (``edges.edge_incidence``). First
        order: the edges are lit by the sources, not by other scatterers
        [Michaeli 1986a].
        """
        xp, n = self.xp, ctx.n_edge
        host = ED.EdgeIncidence.empty_host(nb, n)

        def run(lo, hi):
            sub = ED.Edges(xp, ED.subset(ctx.edge_host, lo, hi), origin=ctx.edge_origin)
            vis = ctx.visibility((key, "edge", lo, hi), src, sub.samples, uses, nb, med.per_batch)
            E, H = K.hop(xp, ctx.scene, src, J, Mc, sub.samples, nb, med,
                         n_split=ctx.plan.split(nb * (hi - lo), src.n), vis=vis)
            part = ED.edge_incidence(xp, sub, E, H, nb, med).to_host(xp)
            for face, got in zip(host, part):
                for name, a in got.items():
                    face[name][:, lo:hi] = a

        M.run_chunked(n, ctx.plan.per_chunk(nb), run, xp, what="edge samples",
                      on_oom=ctx.drop_caches)
        return ED.EdgeIncidence.from_host(xp, host)

    def _edges_to_points(self, ctx: _Context, inc, nb: int, med, sinks: PointSet, E_out, H_out,
                         b0: int) -> None:
        """Add the fringe fields of the edges at the sinks into E_out[b0:b0+nb] (and H_out)."""
        xp = self.xp
        blk = self._block(sinks, ctx.frequency)

        def run(lo, hi):
            sl = slice(lo, hi)
            obs = K.SampleSet(xp, sinks.positions[sl], sinks.normals[sl], np.ones(hi - lo),
                              hi - lo, facing=False, origin=sinks.origin, block=blk)
            e, h = ED.edge_hop(xp, ctx.scene, ctx.edges, inc, obs, nb, med,
                               n_split=ctx.plan.split(nb * (hi - lo), ctx.n_edge))
            E_out[b0:b0 + nb, sl] += _to_host3(xp, e).reshape(nb, hi - lo, 3)
            if H_out is not None:
                H_out[b0:b0 + nb, sl] += _to_host3(xp, h).reshape(nb, hi - lo, 3)

        M.run_chunked(len(sinks), ctx.plan.per_chunk(nb), run, xp, what="sinks",
                      on_oom=ctx.drop_caches)

    def _edges_to_directions(self, ctx: _Context, inc, nb: int, med, dirs: np.ndarray, F_out,
                             b0: int, origin) -> None:
        """Add the far-field vectors of the edges' fringe currents into F_out[b0:b0+nb]."""
        xp = self.xp

        def run(lo, hi):
            d = K.upload_directions(xp, dirs[lo:hi])
            F = ED.edge_far_field(xp, ctx.scene, ctx.edges, inc, d, nb, med,
                                  n_split=ctx.plan.split(nb * (hi - lo), ctx.n_edge),
                                  origin=origin)
            F_out[b0:b0 + nb, lo:hi] += _to_host3(xp, F).reshape(nb, hi - lo, 3)

        M.run_chunked(len(dirs), ctx.plan.per_chunk(nb), run, xp, what="directions",
                      on_oom=ctx.drop_caches)

    # -- core runs ---------------------------------------------------------------
    def _run_directions(self, geo, dirs, med, frequency, scattering, line_of_sight, per_point,
                        plan, physics=None, wavelength=None):
        """Far-field vectors F (n_batch, n_dir, 3) for unit directions (n_dir, 3)."""
        xp = self.xp
        scene = self._scene(geo.occluder_keys, geo.occluders)
        origin = -geo.aperture.origin                  # phase reference: the global origin
        n_b = len(geo.aperture) if per_point else 1
        n_scat = _n_samples(geo) if scattering else 0
        M.check_result_size(n_b * len(dirs) * 3 * 16, "far-field result")
        F = np.zeros((n_b, len(dirs), 3), complex)
        ctx = _Context(self, plan, scene, geo.surfaces if scattering else [], frequency,
                       physics=physics, wavelength=wavelength, occluders=geo.occluders)
        step = self._batch_step(plan, n_b, len(dirs), n_scat, ctx.n_edge)
        ctx.repeats = -(-n_b // step)

        def run_batch(b0, b1):
            F[b0:b1] = 0
            src, J, Mc, nb = self._sources(geo, per_point, b0, b1)
            if line_of_sight:
                self._to_directions(ctx, src, J, Mc, nb, med, dirs, F, b0, origin,
                                    scene=ctx.los_scene)
            if scattering and ctx.n_scat:
                Jt, Mt, Jc = self._scattered(ctx, src, J, Mc, nb, med, scattering, 1, "ap",
                                             self._centres(geo, per_point, b0, b1, med.eta_c))
                self._to_directions(ctx, ctx.scat_src, Jt, Mt, nb, med, dirs, F, b0, origin)
                if Jc is not None:
                    self._to_directions(ctx, ctx.creep.samples, Jc, None, nb, med, dirs, F, b0,
                                        origin, scene=ctx.creep.scene)
                if ctx.n_edge:
                    inc = self._edge_incidence(ctx, src, J, Mc, nb, med, 1, "ap")
                    self._edges_to_directions(ctx, inc, nb, med, dirs, F, b0, origin)

        M.run_chunked(n_b, step, run_batch, xp, what="batches", on_oom=ctx.drop_caches)
        return F

    def _run_points(self, geo, sinks: PointSet, med, frequency, scattering, line_of_sight,
                    per_point, plan, want_h: bool = True, physics=None, wavelength=None):
        """Fields E, H (n_batch, n_sink, 3) at the sinks (two-sided observers)."""
        xp = self.xp
        long_path = not np.array_equal(sinks.origin, geo.aperture.origin)
        scene = self._scene(geo.occluder_keys, geo.occluders)
        if long_path and scene is not None:
            raise NotSupportedError("sources and sinks are in different frames: only free space "
                                    "can join them (leave environment and structure empty)")
        n_b = len(geo.aperture) if per_point else 1
        n_scat = _n_samples(geo) if scattering else 0
        M.check_result_size(n_b * len(sinks) * 3 * 16 * (2 if want_h else 1), "field result")
        E = np.zeros((n_b, len(sinks), 3), complex)
        H = np.zeros((n_b, len(sinks), 3), complex) if want_h else None
        ctx = _Context(self, plan, scene, geo.surfaces if scattering else [], frequency,
                       physics=physics, wavelength=wavelength, occluders=geo.occluders)
        step = self._batch_step(plan, n_b, len(sinks), n_scat, ctx.n_edge)
        ctx.repeats = -(-n_b // step)
        blk_s = self._block(geo.aperture, frequency)

        def run_batch(b0, b1):
            E[b0:b1] = 0
            if H is not None:
                H[b0:b1] = 0
            src, J, Mc, nb = self._sources(geo, per_point, b0, b1, block=blk_s)
            if line_of_sight:
                self._to_points(ctx, src, J, Mc, nb, med, sinks, E, H, b0, 1, "ap",
                                scene=ctx.los_scene)
            if scattering and ctx.n_scat:
                Jt, Mt, Jc = self._scattered(ctx, src, J, Mc, nb, med, scattering, 1, "ap",
                                             self._centres(geo, per_point, b0, b1, med.eta_c))
                self._to_points(ctx, ctx.scat_src, Jt, Mt, nb, med, sinks, E, H, b0,
                                ctx.repeats, "scat")
                if Jc is not None:
                    self._to_points(ctx, ctx.creep.samples, Jc, None, nb, med, sinks, E, H, b0,
                                    ctx.repeats, "creep", scene=ctx.creep.scene)
                if ctx.n_edge:
                    inc = self._edge_incidence(ctx, src, J, Mc, nb, med, 1, "ap")
                    self._edges_to_points(ctx, inc, nb, med, sinks, E, H, b0)

        M.run_chunked(n_b, step, run_batch, xp, what="batches", on_oom=ctx.drop_caches)
        return E, H

    def _pattern_fields(self, geo, grid, med, frequency, wavelength, scattering, line_of_sight,
                        per_point, medium, plan, physics=None):
        """(E_theta, E_phi) arrays (n_batch, n_el, n_az) of far-field vectors on a grid."""
        t, p = grid.theta_phi_vectors()
        if grid.radius is None:
            if not medium.is_lossless:
                raise NotSupportedError("a far field (grid.radius=None) needs a lossless medium; "
                                        "give the grid a radius to evaluate fields at a distance")
            F = self._run_directions(geo, grid.directions().reshape(-1, 3), med, frequency,
                                     scattering, line_of_sight, per_point, plan, physics,
                                     wavelength)
        else:
            r = grid.radius
            D = 2 * _extent(geo.aperture.world_positions)
            if r < 2 * D ** 2 / wavelength:
                warnings.warn(f"grid radius {r:.3g} m is inside the far-field distance "
                              f"2D^2/lambda = {2 * D ** 2 / wavelength:.3g} m of the aperture "
                              f"(D = {D:.3g} m about the origin)", NearFieldWarning, stacklevel=3)
            obs = grid.points(r)
            F, _ = self._run_points(geo, obs, med, frequency, scattering, line_of_sight,
                                    per_point, plan, want_h=False, physics=physics,
                                    wavelength=wavelength)
            F *= r * np.exp(1j * medium.phase_constant(frequency) * r)
        nb = F.shape[0]
        F = F.reshape(nb, *grid.shape, 3)
        return np.einsum("bijk,ijk->bij", F, t), np.einsum("bijk,ijk->bij", F, p)

    # -- public models ------------------------------------------------------------
    def farfield(self, antenna: Antenna, *, excitation: Excitation, grid: SphericalGrid,
                 frequency: Optional[float] = None, wavelength: Optional[float] = None,
                 environment: Optional[Environment] = None, scattering: int = 0,
                 line_of_sight: bool = True, medium: Medium = FREE_SPACE,
                 physics: Optional[Physics] = None) -> FarfieldPattern:
        """Far-field pattern of an excited antenna; see :func:`lyceanem.farfield`."""
        f, lam = V.frequency_and_wavelength(frequency, wavelength, medium)
        sc = _check_scattering(scattering, self.engine)
        ph = self._physics(physics)
        with self._running() as plan:
            med = _core_medium(self.xp, medium, f)
            geo = self._geometry(antenna, excitation, environment, sc, lam, med.eta_c)
            et, ep = self._pattern_fields(geo, grid, med, f, lam, sc, line_of_sight, False,
                                          medium, plan, ph)
            return FarfieldPattern(grid, et[0], ep[0], f, med.eta_c)

    def element_farfields(self, antenna: Antenna, *, excitation: Excitation, grid: SphericalGrid,
                          frequency: Optional[float] = None, wavelength: Optional[float] = None,
                          environment: Optional[Environment] = None, scattering: int = 0,
                          line_of_sight: bool = True, medium: Medium = FREE_SPACE,
                          physics: Optional[Physics] = None) -> ElementPatterns:
        """One pattern per aperture point; see :func:`lyceanem.element_farfields`."""
        f, lam = V.frequency_and_wavelength(frequency, wavelength, medium)
        sc = _check_scattering(scattering, self.engine)
        ph = self._physics(physics)
        with self._running() as plan:
            med = _core_medium(self.xp, medium, f)
            geo = self._geometry(antenna, excitation, environment, sc, lam, med.eta_c)
            et, ep = self._pattern_fields(geo, grid, med, f, lam, sc, line_of_sight, True,
                                          medium, plan, ph)
            return ElementPatterns(grid, et, ep, f, geo.aperture.world_positions, med.eta_c)

    def scattering(self, sources: Antenna | PointSet, sinks: PointSet, *, excitation: Excitation,
                   frequency: Optional[float] = None, wavelength: Optional[float] = None,
                   environment: Optional[Environment] = None, scattering: int = 0,
                   line_of_sight: bool = True, medium: Medium = FREE_SPACE,
                   physics: Optional[Physics] = None) -> FieldAtPoints:
        """Fields at points; see :func:`lyceanem.scattering`."""
        antenna = _as_antenna(sources)
        _check_sinks(sinks)
        f, lam = V.frequency_and_wavelength(frequency, wavelength, medium)
        sc = _check_scattering(scattering, self.engine)
        ph = self._physics(physics)
        with self._running() as plan:
            med = _core_medium(self.xp, medium, f)
            geo = self._geometry(antenna, excitation, environment, sc, lam, med.eta_c)
            E, H = self._run_points(geo, sinks, med, f, sc, line_of_sight, False, plan,
                                    physics=ph, wavelength=lam)
            return FieldAtPoints(sinks, E[0], H[0], f)

    def coupling(self, sources: Antenna | PointSet, sinks: PointSet, *, excitation: Excitation,
                 frequency: Optional[float] = None, wavelength: Optional[float] = None,
                 environment: Optional[Environment] = None, scattering: int = 0,
                 line_of_sight: bool = True, medium: Medium = FREE_SPACE,
                 physics: Optional[Physics] = None) -> CouplingMatrix:
        """Fields at every sink from every source point; see :func:`lyceanem.coupling`."""
        antenna = _as_antenna(sources)
        _check_sinks(sinks)
        f, lam = V.frequency_and_wavelength(frequency, wavelength, medium)
        sc = _check_scattering(scattering, self.engine)
        ph = self._physics(physics)
        with self._running() as plan:
            med = _core_medium(self.xp, medium, f)
            geo = self._geometry(antenna, excitation, environment, sc, lam, med.eta_c)
            E, H = self._run_points(geo, sinks, med, f, sc, line_of_sight, True, plan,
                                    physics=ph, wavelength=lam)
            return CouplingMatrix(geo.aperture, sinks, E, H, f)

    def aperture_projection(self, antenna: Antenna, *, grid: SphericalGrid,
                            frequency: Optional[float] = None, wavelength: Optional[float] = None,
                            environment: Optional[Environment] = None,
                            medium: Medium = FREE_SPACE) -> ApertureProjection:
        """Visible projected aperture area per direction; see :func:`lyceanem.aperture_projection`."""
        f, lam = V.frequency_and_wavelength(frequency, wavelength, medium)
        from .excitation import PerPoint
        with self._running() as plan:
            geo = self._geometry(antenna, PerPoint(np.zeros((len(antenna.aperture), 3))),
                                 environment, 0, lam, 376.730313412)
            xp = self.xp
            scene = self._scene(geo.occluder_keys, geo.occluders)
            ap = geo.aperture
            src = K.SampleSet(xp, ap.positions, ap.normals, ap.areas, len(ap), facing=True)
            dirs = grid.directions().reshape(-1, 3)
            A = np.zeros(len(dirs))

            def run(lo, hi):
                d = K.upload_directions(xp, dirs[lo:hi])
                a = K.projected_area(xp, scene, src, d, n_split=plan.split(hi - lo, src.n))
                A[lo:hi] = np.asarray(xp.to_numpy(a), float)

            M.run_chunked(len(dirs), plan.lanes, run, xp, what="directions")
            return ApertureProjection(grid, A.reshape(grid.shape), f, lam)

    def monostatic_rcs(self, target: TriangleMesh | Surface | Environment, *, az_deg, el_deg,
                       frequency: Optional[float] = None, wavelength: Optional[float] = None,
                       scattering: int = 1, medium: Medium = FREE_SPACE,
                       physics: Optional[Physics] = None) -> ScatteringMatrix:
        """Plane-wave monostatic scattering matrix; see :func:`lyceanem.monostatic_rcs`."""
        f, lam = V.frequency_and_wavelength(frequency, wavelength, medium)
        sc = _check_scattering(scattering, self.engine)
        ph = self._physics(physics)
        if sc < 1:
            raise InputError("monostatic_rcs needs scattering >= 1")
        if not medium.is_lossless:
            raise NotSupportedError("RCS is defined in a lossless background medium")
        if isinstance(target, Environment):
            surfaces, blockers = list(target.scatterers), list(target.blockers)
        else:
            surfaces, blockers = [_as_surface(target)], []
        if not surfaces:
            raise InputError("the target has no scattering surfaces")
        az, el, r, t, p = _look_vectors(az_deg, el_deg)
        S = np.zeros((len(az), 2, 2), complex)
        with self._running() as plan:
            xp = self.xp
            meshes = [s.mesh for s in surfaces] + blockers
            scene = self._scene(tuple((id(m), b"") for m in meshes), meshes)
            med = _core_medium(xp, medium, f)
            core, pec = _material_core(surfaces, ph)
            if sc == 1:
                pts = PointSet.merge([s.mesh.samples() for s in surfaces])
                tgt = K.SampleSet(xp, pts.positions, pts.normals, pts.areas, len(pts), facing=True)

                def run(lo, hi):
                    looks = K.Looks(xp, r[lo:hi], t[lo:hi], p[lo:hi])
                    S[lo:hi] = K.plane_wave_monostatic(xp, scene, tgt, looks, med, core,
                                                       n_split=plan.split(hi - lo, tgt.n))

                M.run_chunked(len(az), plan.lanes, run, xp, what="looks")
            else:
                self._rcs_multibounce(plan, scene, surfaces, med, ph, sc, r, t, p, f, S)
            if ph.edges:
                self._rcs_edges(plan, scene, surfaces, pec, med, ph, lam, r, t, p, S)
            if ph.creeping:
                mesh = TriangleMesh.merge([s.mesh for s in surfaces])
                body = CR.MeshBody(mesh.vertices, mesh.triangles, face_ok=pec,
                                   turn_deg=ph.edge_turn_deg)
                S += CR.creeping_monostatic(xp, scene, body, r, t, p, med,
                                            threshold_db=ph.creeping_threshold_db,
                                            launch_density=ph.samples_per_wavelength / 2.5)
        return ScatteringMatrix(az, el, S, f)

    def multistatic_rcs(self, target: TriangleMesh | Surface | Environment, *, incident_az_deg,
                        incident_el_deg, az_deg, el_deg, frequency: Optional[float] = None,
                        wavelength: Optional[float] = None, scattering: int = 1,
                        medium: Medium = FREE_SPACE, physics: Optional[Physics] = None,
                        receive_shadowing: bool = True) -> MultistaticScatteringMatrix:
        """Bistatic scattering matrices for every transmit / receive pair; see :func:`lyceanem.multistatic_rcs`."""
        f, lam = V.frequency_and_wavelength(frequency, wavelength, medium)
        sc = _check_scattering(scattering, self.engine)
        ph = self._physics(physics)
        if sc < 1:
            raise InputError("multistatic_rcs needs scattering >= 1")
        if not medium.is_lossless:
            raise NotSupportedError("RCS is defined in a lossless background medium")
        if isinstance(target, Environment):
            surfaces, blockers = list(target.scatterers), list(target.blockers)
        else:
            surfaces, blockers = [_as_surface(target)], []
        if not surfaces:
            raise InputError("the target has no scattering surfaces")
        iaz, iel, r, t, p = _look_vectors(incident_az_deg, incident_el_deg, "incident_el_deg")
        oaz, oel, ro, to, po = _look_vectors(az_deg, el_deg)
        n_tx, n_rx = len(iaz), len(oaz)
        M.check_result_size(n_tx * n_rx * 4 * 16, "multistatic result")
        S = np.zeros((n_tx, n_rx, 2, 2), complex)
        with self._running() as plan:
            xp = self.xp
            meshes = [s.mesh for s in surfaces] + blockers
            scene = self._scene(tuple((id(m), b"") for m in meshes), meshes)
            med = _core_medium(xp, medium, f)
            n_t = sum(len(s.mesh) for s in surfaces)
            step = self._batch_step(plan, 2 * n_tx, max(n_t, n_rx), n_t) // 2 or 1
            ctx = _Context(self, plan, scene, surfaces, f, repeats=-(-n_tx // max(1, step)),
                           physics=ph, wavelength=lam, occluders=meshes)
            tgt = ctx.scat_src
            free = None if receive_shadowing else K.SampleSet(
                xp, ctx.scat_ps.positions, ctx.scat_ps.normals, ctx.scat_ps.areas, n_t, facing=False)
            rx_scene = scene if receive_shadowing else None
            cs = ctx.creep
            c = np.sqrt(4.0 * np.pi)

            def run(lo, hi):
                nl = hi - lo
                nb = 2 * nl
                looks = K.Looks(xp, r[lo:hi], t[lo:hi], p[lo:hi])
                J1 = np.zeros((nb, n_t, 3), complex)
                Mh = np.zeros((nb, n_t, 3), complex) if ctx.has_M else None

                def lit(s0, s1):
                    sub = ctx.scatter_obs(s0, s1)
                    Jc, Mcc = K.plane_wave_currents(xp, scene, sub, looks, med,
                                                    _chunk_core(ctx.core, s0, s1))
                    J1[:, s0:s1] = _to_host3(xp, Jc).reshape(nb, s1 - s0, 3)
                    if Mh is not None and Mcc is not None:
                        Mh[:, s0:s1] = _to_host3(xp, Mcc).reshape(nb, s1 - s0, 3)

                M.run_chunked(n_t, plan.per_chunk(nl), lit, xp, what="target samples",
                              on_oom=ctx.drop_caches)
                Jh = J1
                Jt, Mt = J1.copy(), (None if Mh is None else Mh.copy())
                for _ in range(2, sc + 1):
                    Jd = K.upload_currents(xp, Jh.reshape(-1, 3))
                    Md = None if Mh is None else K.upload_currents(xp, Mh.reshape(-1, 3))
                    Jh, Mh = self._scatter_currents(ctx, tgt, Jd, Md, nb, med,
                                                    ctx.repeats * (sc - 1), ("scat", "scat"))
                    del Jd, Md
                    Jt += Jh
                    if Mh is not None:
                        Mt = Mh.copy() if Mt is None else Mt + Mh
                Jc_up = None
                if cs is not None:                 # Fock currents replace first-order PO on the creeping set
                    Jc = J1[:, cs.idx].copy()
                    pos = np.searchsorted(cs.idx, np.arange(n_t))
                    for i in range(nl):
                        idx, dJ = CR.creeping_look(xp, scene, cs.body, r[lo + i],
                                                   np.stack([p[lo + i], t[lo + i]]), med.k_value,
                                                   complex(med.eta_c), cs.threshold, cs.density)
                        Jc[2 * i:2 * i + 2, pos[idx]] += np.transpose(dJ, (1, 0, 2))
                    Jt[:, cs.idx] -= J1[:, cs.idx]
                    if receive_shadowing:
                        Jc_up = K.upload_currents(xp, Jc.reshape(-1, 3))
                    else:                           # everything radiates freely: put them back in
                        Jt[:, cs.idx] += Jc
                Fv = np.zeros((nb, n_rx, 3), complex)
                J_up = K.upload_currents(xp, Jt.reshape(-1, 3))
                M_up = None if Mt is None else K.upload_currents(xp, Mt.reshape(-1, 3))
                self._to_directions(ctx, tgt if receive_shadowing else free, J_up, M_up, nb, med, ro,
                                    Fv, 0, (0.0, 0.0, 0.0), scene=rx_scene)
                if Jc_up is not None:
                    self._to_directions(ctx, cs.samples, Jc_up, None, nb, med, ro, Fv, 0,
                                        (0.0, 0.0, 0.0), scene=cs.scene)
                if ctx.n_edge:
                    E, H = ED.plane_wave_at_edges(xp, scene, ctx.edges, looks, med)
                    inc = ED.edge_incidence(xp, ctx.edges, E, H, nb, med)
                    ctx_scene, ctx.scene = ctx.scene, rx_scene
                    try:
                        self._edges_to_directions(ctx, inc, nb, med, ro, Fv, 0, (0.0, 0.0, 0.0))
                    finally:
                        ctx.scene = ctx_scene
                Fv = Fv.reshape(nl, 2, n_rx, 3)                                  # [look, tx, rx dir, xyz]
                S[lo:hi, :, 0, :] = c * np.einsum("ltdk,dk->ldt", Fv, po)
                S[lo:hi, :, 1, :] = c * np.einsum("ltdk,dk->ldt", Fv, to)

            M.run_chunked(n_tx, step, run, xp, what="incident directions", on_oom=ctx.drop_caches)
        return MultistaticScatteringMatrix(iaz, iel, oaz, oel, S, f)

    def _rcs_edges(self, plan, scene, surfaces, pec, med, physics, lam, r, t, p, S) -> None:
        """Add the plane-wave fringe term of the target's edges to S, in look chunks.

        First-order equivalent edge currents on open boundaries and sharp
        convex edges between PEC triangles [Michaeli 1984; Michaeli 1986a];
        one fused kernel per chunk (``edges.edge_monostatic``).
        """
        xp = self.xp
        host = _edge_host(surfaces, pec, lam, physics)
        if len(host["N"]) == 0:
            return
        edges = ED.Edges(xp, host)

        def run(lo, hi):
            looks = K.Looks(xp, r[lo:hi], t[lo:hi], p[lo:hi])
            S[lo:hi] += ED.edge_monostatic(xp, scene, edges, looks, med,
                                           n_split=plan.split(hi - lo, edges.n))

        M.run_chunked(len(r), plan.lanes, run, xp, what="looks")

    def _rcs_multibounce(self, plan, scene, surfaces, med, physics, n_orders, r, t, p, f,
                         S) -> None:
        """Iterative-PO RCS in look chunks: currents, chunked bounces, far field back.

        Per chunk of looks: plane-wave PO currents (chunked over target
        samples), then n_orders - 1 bounces through the chunked hop
        machinery, then the far field back along each look
        [Obelleiro et al. 1995; Knott et al.].
        """
        xp = self.xp
        n_look = len(r)
        n_t = sum(len(s.mesh) for s in surfaces)
        step = self._batch_step(plan, 2 * n_look, n_t, n_t) // 2 or 1
        # edge and creeping-wave terms are added by monostatic_rcs itself: build neither here
        ctx = _Context(self, plan, scene, surfaces, f, repeats=-(-n_look // max(1, step)),
                       physics=replace(physics, edges=False, creeping=False))
        tgt = ctx.scat_src

        def run(lo, hi):
            nl = hi - lo
            nb = 2 * nl
            looks = K.Looks(xp, r[lo:hi], t[lo:hi], p[lo:hi])
            Jh = np.zeros((nb, n_t, 3), complex)
            Mh = np.zeros((nb, n_t, 3), complex) if ctx.has_M else None

            def lit(s0, s1):
                sub = ctx.scatter_obs(s0, s1)
                Jc, Mcc = K.plane_wave_currents(xp, scene, sub, looks, med,
                                                _chunk_core(ctx.core, s0, s1))
                jh = None if Jc is None else _to_host3(xp, Jc).reshape(nb, s1 - s0, 3)
                mh = None if Mcc is None else _to_host3(xp, Mcc).reshape(nb, s1 - s0, 3)
                if jh is not None:
                    Jh[:, s0:s1] = jh
                if Mh is not None and mh is not None:
                    Mh[:, s0:s1] = mh

            M.run_chunked(n_t, plan.per_chunk(nl), lit, xp, what="target samples",
                          on_oom=ctx.drop_caches)
            Jt, Mt = Jh.copy(), (None if Mh is None else Mh.copy())
            for _ in range(2, n_orders + 1):
                Jd = K.upload_currents(xp, Jh.reshape(-1, 3))
                Md = None if Mh is None else K.upload_currents(xp, Mh.reshape(-1, 3))
                Jh, Mh = self._scatter_currents(ctx, tgt, Jd, Md, nb, med,
                                                ctx.repeats * (n_orders - 1), ("scat", "scat"))
                del Jd, Md
                Jt += Jh
                if Mh is not None:
                    Mt = Mh.copy() if Mt is None else Mt + Mh
            J_up = K.upload_currents(xp, Jt.reshape(-1, 3))
            M_up = None if Mt is None else K.upload_currents(xp, Mt.reshape(-1, 3))
            S[lo:hi] = K.far_field_monostatic(xp, scene, tgt, looks, J_up, M_up, med,
                                              n_split=plan.split(nl, n_t))

        M.run_chunked(n_look, step, run, xp, what="looks", on_oom=ctx.drop_caches)


def _as_antenna(sources) -> Antenna:
    if isinstance(sources, Antenna):
        return sources
    if isinstance(sources, PointSet):
        return Antenna(aperture=sources)
    raise InputError(f"sources must be an Antenna or a PointSet; got {type(sources).__name__}")


def _check_sinks(sinks) -> None:
    if not isinstance(sinks, PointSet):
        raise InputError(f"sinks must be a PointSet; got {type(sinks).__name__}")


# ----------------------------------------------------------------------------
# Module-level functions: one call, one result
# ----------------------------------------------------------------------------
def farfield(antenna: Antenna, *, excitation: Excitation, grid: SphericalGrid,
             frequency: Optional[float] = None, wavelength: Optional[float] = None,
             environment: Optional[Environment] = None, scattering: int = 0,
             line_of_sight: bool = True, medium: Medium = FREE_SPACE, physics: Optional[Physics] = None,
             engine: EngineName = "auto", precision: Optional[Precision] = None,
             memory_limit: M.MemoryLimit = None) -> FarfieldPattern:
    """Far-field pattern of an antenna, optionally with its structure and environment.

    Parameters
    ----------
    antenna : Antenna
    excitation : Excitation
        Aperture field recipe (:class:`~lyceanem.excitation.Uniform`,
        :class:`~lyceanem.excitation.Steered`, :class:`~lyceanem.excitation.PerPoint`).
    grid : SphericalGrid
        Directions. ``radius=None`` gives the true far field (r to infinity);
        a radius evaluates the exact fields on a sphere and reports
        r exp(jkr) E, with a :class:`~lyceanem.errors.NearFieldWarning`
        inside 2D^2/lambda.
    frequency, wavelength : exactly one (Hz or m, in the medium).
    environment : Environment, optional
        Blockers and scatterers around the antenna.
    scattering : int
        Scattering orders: 0 (line of sight only, default) to 3. The antenna
        structure and environment scatterers carry physical-optics currents.
    line_of_sight : bool
        Include the direct path (False leaves only scattered fields).
    medium : Medium
        Background medium (free space by default).
    physics : :class:`~lyceanem.Physics`, optional
        What to add to physical optics: ``Physics(edges=True)`` adds the
        fringe field of sharp edges and open boundaries of the scatterers
        (first order, lit by the antenna). ``Physics(creeping=True)``
        puts the Fock current (transition band and creeping waves) on smooth
        convex PEC parts, which then cast their shadow through their own
        radiation instead of blocking rays: fields behind a rounded body
        and its effect on a pattern become finite and continuous.
        ``Physics(materials="pec")`` treats every surface as a perfect
        conductor whatever material it was given. Default: physical optics on the assigned materials, PEC where
        none is assigned.
    engine, precision : see :func:`lyceanem.engines.get_engine`.
    memory_limit : working-memory budget, in bytes or e.g. ``"8GB"``; default
        automatic (see :mod:`lyceanem.memory`). The model is chunked to fit,
        and all its memory is freed when it returns.

    Returns
    -------
    FarfieldPattern
        E_theta, E_phi with shape ``grid.shape`` = (n_el, n_az).
    """
    with Solver(engine, precision, memory_limit=memory_limit) as solver:
        return solver.farfield(
            antenna, excitation=excitation, grid=grid, frequency=frequency, wavelength=wavelength,
            environment=environment, scattering=scattering, line_of_sight=line_of_sight, medium=medium,
            physics=physics)


def element_farfields(antenna: Antenna, *, excitation: Excitation, grid: SphericalGrid,
                      frequency: Optional[float] = None, wavelength: Optional[float] = None,
                      environment: Optional[Environment] = None, scattering: int = 0,
                      line_of_sight: bool = True, medium: Medium = FREE_SPACE, physics: Optional[Physics] = None,
                      engine: EngineName = "auto",
                      precision: Optional[Precision] = None,
             memory_limit: M.MemoryLimit = None) -> ElementPatterns:
    """The pattern of every aperture point, each radiating alone with its share of the excitation.

    Same parameters as :func:`~lyceanem.farfield`. Every aperture point is one element:
    coarsen a fine aperture first (:meth:`~lyceanem.PointSet.coarsened`) if you want
    elements at a given spacing. ``ElementPatterns.beamform(w)`` gives the
    pattern for any complex weights w; with all weights 1 it equals
    :func:`~lyceanem.farfield` with the same excitation.
    """
    with Solver(engine, precision, memory_limit=memory_limit) as solver:
        return solver.element_farfields(
            antenna, excitation=excitation, grid=grid, frequency=frequency, wavelength=wavelength,
            environment=environment, scattering=scattering, line_of_sight=line_of_sight, medium=medium,
            physics=physics)


def scattering(sources: Antenna | PointSet, sinks: PointSet, *, excitation: Excitation,
               frequency: Optional[float] = None, wavelength: Optional[float] = None,
               environment: Optional[Environment] = None, scattering: int = 0,
               line_of_sight: bool = True, medium: Medium = FREE_SPACE, physics: Optional[Physics] = None,
               engine: EngineName = "auto", precision: Optional[Precision] = None,
             memory_limit: M.MemoryLimit = None) -> FieldAtPoints:
    """Complex E and H at observer points from an excited antenna (exact near-field propagation).

    Parameters as :func:`~lyceanem.farfield`, plus

    sources : Antenna, or a PointSet with areas (a bare aperture, Huygens radiator).
    sinks : PointSet
        Observer points, in global coordinates. They receive from every
        direction; only the scene blocks. A sink set with a different frame
        origin from the sources is joined by free space with the long-path
        formulation (:doc:`/user_guide/long_paths`).

    Returns
    -------
    FieldAtPoints
        ``e`` and ``h`` of shape (n_sink, 3).
    """
    with Solver(engine, precision, memory_limit=memory_limit) as solver:
        return solver.scattering(
            sources, sinks, excitation=excitation, frequency=frequency, wavelength=wavelength,
            environment=environment, scattering=scattering, line_of_sight=line_of_sight, medium=medium,
            physics=physics)


def coupling(sources: Antenna | PointSet, sinks: PointSet, *, excitation: Excitation,
             frequency: Optional[float] = None, wavelength: Optional[float] = None,
             environment: Optional[Environment] = None, scattering: int = 0,
             line_of_sight: bool = True, medium: Medium = FREE_SPACE, physics: Optional[Physics] = None,
             engine: EngineName = "auto", precision: Optional[Precision] = None,
             memory_limit: M.MemoryLimit = None) -> CouplingMatrix:
    """Fields at every sink from every source point separately: (n_src, n_sink, 3).

    Same parameters as :func:`~lyceanem.scattering`. ``CouplingMatrix.combine(w)``
    gives the fields for any source weights; with all weights 1 it equals
    :func:`~lyceanem.scattering` with the same excitation.
    """
    with Solver(engine, precision, memory_limit=memory_limit) as solver:
        return solver.coupling(
            sources, sinks, excitation=excitation, frequency=frequency, wavelength=wavelength,
            environment=environment, scattering=scattering, line_of_sight=line_of_sight, medium=medium,
            physics=physics)


def aperture_projection(antenna: Antenna, *, grid: SphericalGrid,
                        frequency: Optional[float] = None, wavelength: Optional[float] = None,
                        environment: Optional[Environment] = None, medium: Medium = FREE_SPACE,
                        engine: EngineName = "auto",
                        precision: Optional[Precision] = None,
             memory_limit: M.MemoryLimit = None) -> ApertureProjection:
    """Visible projected aperture area towards every grid direction, and the directivity it allows.

    A_proj(r) = sum_i A_i max(0, n_i . r) v_i(r), with v_i = 0 where the
    antenna structure or the environment shadows point i, and
    D_max = 4 pi A_proj / lambda^2 [AT ch. 12; Hannan 1964]. No fields are
    computed, so it is the fastest way to compare installation positions.
    """
    with Solver(engine, precision, memory_limit=memory_limit) as solver:
        return solver.aperture_projection(
            antenna, grid=grid, frequency=frequency, wavelength=wavelength, environment=environment,
            medium=medium)


def monostatic_rcs(target: TriangleMesh | Surface | Environment, *, az_deg, el_deg,
                   frequency: Optional[float] = None, wavelength: Optional[float] = None,
                   scattering: int = 1, medium: Medium = FREE_SPACE, physics: Optional[Physics] = None,
                   engine: EngineName = "auto",
                   precision: Optional[Precision] = None,
             memory_limit: M.MemoryLimit = None) -> ScatteringMatrix:
    """Monostatic polarimetric scattering matrix under plane-wave illumination.

    Parameters
    ----------
    target : TriangleMesh (PEC), Surface, or Environment (scatterers carry
        currents, blockers only shadow). Surfaces may have different
        materials, per surface or per triangle.
    az_deg, el_deg : look directions (towards the radar), broadcast together.
    scattering : 1 (physical optics, default) to 3 (iterative PO bounces).
    physics : :class:`~lyceanem.Physics`, optional
        ``Physics(edges=True)`` adds first-order edge diffraction
        (equivalent edge currents) and ``Physics(creeping=True)`` the Fock
        transition and creeping-wave currents on smooth convex PEC parts of
        the target; both apply to the first scattering order. For separate
        transmit and receive directions see :func:`~lyceanem.multistatic_rcs`. The default is
        physical optics alone: the fastest path.

    Returns
    -------
    ScatteringMatrix
        ``s`` of shape (n_look, 2, 2), index [look, rx, tx] with H = phi_hat,
        V = theta_hat; ``rcs("VV")`` gives sigma in dBsm [Knott et al.;
        IEEE Std 1502].
    """
    with Solver(engine, precision, memory_limit=memory_limit) as solver:
        return solver.monostatic_rcs(
            target, az_deg=az_deg, el_deg=el_deg, frequency=frequency, wavelength=wavelength,
            scattering=scattering, medium=medium,
            physics=physics)


def multistatic_rcs(target: TriangleMesh | Surface | Environment, *, incident_az_deg,
                    incident_el_deg, az_deg, el_deg, frequency: Optional[float] = None,
                    wavelength: Optional[float] = None, scattering: int = 1,
                    medium: Medium = FREE_SPACE, physics: Optional[Physics] = None,
                    receive_shadowing: bool = True, engine: EngineName = "auto",
                    precision: Optional[Precision] = None,
                    memory_limit: M.MemoryLimit = None) -> MultistaticScatteringMatrix:
    """Bistatic polarimetric scattering matrices for every pair of transmit and receive directions.

    A unit plane wave arrives from each transmit direction, induces currents
    on the target (as :func:`~lyceanem.monostatic_rcs`), and the currents
    radiate to every receive direction, so one call gives a bistatic cut, a
    full bistatic map or the returns of a network of receivers. The
    illumination is computed once per transmit direction and shared by all
    receive directions.

    Parameters
    ----------
    target : TriangleMesh (PEC), Surface, or Environment (scatterers carry
        currents, blockers only shadow).
    incident_az_deg, incident_el_deg : directions towards the transmitters,
        broadcast together to n_tx directions.
    az_deg, el_deg : directions towards the receivers, broadcast together to
        n_rx directions. Every transmit direction is paired with every
        receive direction.
    scattering : 1 (default) to 3 scattering orders.
    physics : :class:`~lyceanem.Physics`, optional
        ``edges=True`` adds first-order edge diffraction towards each
        receiver. ``creeping=True`` puts the Fock current (transition band
        and creeping waves) on the smooth convex PEC parts and radiates it
        from the whole closed surface, which is what makes the bistatic RCS
        of rounded bodies accurate at wide angles and in forward scatter
        (sphere against the Mie series: within 0.6 dB out to 120 degrees
        where physical optics is off by 5 dB). Default: physical optics.
    receive_shadowing : bool
        True (default): a sample radiates only towards receivers it faces
        and sees, as in every other model. That is the usual bistatic
        physical-optics rule for complex targets and it removes returns that
        another part of the target would block; it also removes the forward
        scatter lobe. False: the induced currents radiate in free space
        (surface equivalence [AEE §7.8]), which keeps the forward lobe
        (the target's shadow) and suits single convex bodies and flat
        plates. Faces carrying Fock currents always radiate freely.

    Returns
    -------
    MultistaticScatteringMatrix
        ``s`` of shape (n_tx, n_rx, 2, 2), index [tx direction, rx
        direction, rx polarisation, tx polarisation] with H = phi_hat and
        V = theta_hat of each antenna's direction; ``rcs("VV")`` gives the
        bistatic sigma in dBsm, (n_tx, n_rx) [Knott et al.; IEEE Std 1502].
        For equal directions the entry is the monostatic matrix.
    """
    with Solver(engine, precision, memory_limit=memory_limit) as solver:
        return solver.multistatic_rcs(
            target, incident_az_deg=incident_az_deg, incident_el_deg=incident_el_deg, az_deg=az_deg,
            el_deg=el_deg, frequency=frequency, wavelength=wavelength, scattering=scattering,
            medium=medium, physics=physics, receive_shadowing=receive_shadowing)


__all__ = ["Solver", "farfield", "element_farfields", "scattering", "coupling",
           "aperture_projection", "monostatic_rcs", "multistatic_rcs", "aperture_currents"]
