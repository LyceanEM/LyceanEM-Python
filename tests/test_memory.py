"""Memory handling: chunked models equal unchunked ones, out-of-memory retry, release, limits."""
import gc
import tracemalloc
import warnings

import numpy as np
import pytest

import lyceanem as lem
from lyceanem import memory as M
from lyceanem.core import kernels as K

F = 10e9
LAM = lem.C0 / F
TINY = "1MB"            # 1024 lanes per launch: hundreds of chunks on these models


@pytest.fixture(scope="module")
def aperture():
    return lem.mesh.aperture_grid(2 * LAM, 2 * LAM, spacing=LAM / 3)


@pytest.fixture(scope="module")
def mirror():
    """A plate facing the aperture, so first and second orders are both non-zero."""
    return lem.mesh.plate(0.12, 0.12, spacing=LAM / 3).transformed(
        lem.Pose.from_euler(x_deg=180).rotated(y_deg=20).translated((0.02, 0, 0.25)))


@pytest.fixture(scope="module")
def corner():
    b = 3 * LAM
    face = lem.mesh.plate(b, b, spacing=LAM / 4)
    return lem.Environment(scatterers=[
        face.transformed(lem.Pose.from_translation((b / 2, 0, 0))),
        face.transformed(lem.Pose.from_euler(y_deg=90).translated((0, 0, b / 2)))])


def _close(a, b, rtol=1e-9):
    a, b = np.asarray(a), np.asarray(b)
    return np.abs(a - b).max() <= rtol * max(np.abs(b).max(), 1e-300)


def test_plan_is_small_for_a_tiny_limit():
    plan = M.plan(lem.get_engine("numpy"), TINY)
    assert plan.lanes == 1024 and plan.limit == 10 ** 6
    assert plan.per_chunk(10) == 102 and plan.split(100, 50) == 10


def test_farfield_chunked_equals_unchunked(aperture, mirror):
    kw = dict(excitation=lem.Uniform((0, 1, 0)), grid=lem.SphericalGrid.regular(6.0), frequency=F,
              environment=lem.Environment(scatterers=[mirror]), scattering=2)
    ant = lem.Antenna(aperture=aperture)
    big = lem.farfield(ant, **kw)
    small = lem.farfield(ant, memory_limit=TINY, **kw)
    assert _close(small.e_theta, big.e_theta) and _close(small.e_phi, big.e_phi)


def test_element_patterns_chunked_equal_unchunked(aperture, mirror):
    kw = dict(excitation=lem.Uniform((1, 0, 0)), grid=lem.SphericalGrid.regular(10.0), frequency=F,
              environment=lem.Environment(scatterers=[mirror]), scattering=2)
    ant = lem.Antenna(aperture=aperture)
    big = lem.element_farfields(ant, **kw)
    small = lem.element_farfields(ant, memory_limit=TINY, **kw)
    assert _close(small.e_theta, big.e_theta) and _close(small.e_phi, big.e_phi)


def test_coupling_chunked_equals_unchunked(aperture, mirror):
    sinks = lem.SphericalGrid.regular(20.0).points(1.0)
    kw = dict(excitation=lem.Uniform((0, 1, 0)), frequency=F,
              environment=lem.Environment(scatterers=[mirror]), scattering=1)
    big = lem.coupling(aperture, sinks, **kw)
    small = lem.coupling(aperture, sinks, memory_limit=TINY, **kw)
    assert _close(small.e, big.e) and _close(small.h, big.h)


def test_time_domain_chunked_equals_unchunked(aperture, mirror):
    fs, n = 40e9, 200
    t = np.arange(n) / fs
    pulse = np.exp(-((t - 1e-9) / 0.15e-9) ** 2) * np.cos(2 * np.pi * F * t)
    sinks = lem.PointSet(np.array([[0, 0, 0.12], [0.03, 0.0, 0.1]]), np.tile([0, 0, 1.0], (2, 1)))
    kw = dict(excitation=lem.Uniform((1, 0, 0)), signal=pulse, sample_rate=fs,
              environment=lem.Environment(scatterers=[mirror]), scattering=2)
    big = lem.time_domain.scattering(aperture, sinks, **kw)
    small = lem.time_domain.scattering(aperture, sinks, memory_limit=TINY, **kw)
    assert _close(small.e, big.e)


def test_rcs_chunked_equals_kernel(corner):
    el = np.linspace(10, 80, 15)
    solver = lem.Solver(memory_limit=TINY)
    for order in (1, 2):
        chunked = solver.monostatic_rcs(corner, az_deg=0.0, el_deg=el, frequency=F, scattering=order)
        whole = lem.monostatic_rcs(corner, az_deg=0.0, el_deg=el, frequency=F, scattering=order)
        assert _close(chunked.s, whole.s, rtol=1e-8)
    # and the solver's chunked bounces equal the single-launch kernel
    xp = solver.xp
    surfaces = list(corner.scatterers)
    pts = lem.PointSet.merge([s.mesh.samples() for s in surfaces])
    m = lem.TriangleMesh.merge([s.mesh for s in surfaces])
    scene = xp.build_scene(m.vertices, m.triangles)
    tgt = K.SampleSet(xp, pts.positions, pts.normals, pts.areas, len(pts))
    a, e = np.zeros_like(el), np.radians(el)
    r = np.stack([np.cos(e), np.zeros_like(e), np.sin(e)], -1)
    th = np.pi / 2 - e
    tv = np.stack([np.cos(th), np.zeros_like(e), -np.sin(th)], -1)
    pv = np.tile([0.0, 1.0, 0.0], (len(el), 1))
    from lyceanem.core import physics as P
    S = K.plane_wave_monostatic_multibounce(xp, scene, tgt, K.Looks(xp, r, tv, pv),
                                            P.Medium(xp, F), {"type": "pec"}, n_bounces=2)
    chunked = solver.monostatic_rcs(corner, az_deg=0.0, el_deg=el, frequency=F, scattering=2)
    assert _close(chunked.s, S, rtol=1e-8)


def test_aperture_projection_chunked_equals_unchunked(aperture, mirror):
    ant = lem.Antenna(aperture=aperture, structure=mirror)
    g = lem.SphericalGrid.regular(5.0)
    big = lem.aperture_projection(ant, grid=g, frequency=F)
    small = lem.aperture_projection(ant, grid=g, frequency=F, memory_limit="200kB")
    assert np.allclose(small.projected_area, big.projected_area)


# ---------------------------------------------------------------- out of memory
def test_out_of_memory_retries_with_smaller_chunks(aperture, monkeypatch):
    """A hop that fails above 300 lanes still gives the right answer, with a warning."""
    sinks = lem.SphericalGrid.regular(10.0).points(1.0)
    ref = lem.scattering(aperture, sinks, excitation=lem.Uniform((0, 1, 0)), frequency=F)
    real_hop = K.hop
    calls = {"failed": 0}

    def fussy_hop(xp, scene, src, J, Mc, obs, n_batch, med, **kw):
        if n_batch * obs.n > 300:
            calls["failed"] += 1
            raise MemoryError("simulated device out of memory")
        return real_hop(xp, scene, src, J, Mc, obs, n_batch, med, **kw)

    monkeypatch.setattr(K, "hop", fussy_hop)
    with pytest.warns(lem.errors.LyceanEMWarning, match="out of memory"):
        out = lem.scattering(aperture, sinks, excitation=lem.Uniform((0, 1, 0)), frequency=F)
    assert calls["failed"] >= 1
    assert _close(out.e, ref.e) and _close(out.h, ref.h)


def test_engine_error_text_counts_as_out_of_memory():
    assert M.is_out_of_memory(RuntimeError("jit_malloc(): out of memory!"))
    assert M.is_out_of_memory(MemoryError())
    assert not M.is_out_of_memory(RuntimeError("index out of range"))


def test_gives_up_with_device_memory_error(aperture, monkeypatch):
    def broken(*a, **k):
        raise MemoryError("simulated")

    monkeypatch.setattr(K, "far_field", broken)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(lem.errors.DeviceMemoryError):
            lem.farfield(lem.Antenna(aperture=aperture), excitation=lem.Uniform((0, 1, 0)),
                         grid=lem.SphericalGrid.regular(30.0), frequency=F)


def test_non_memory_errors_are_not_retried(aperture, monkeypatch):
    def broken(*a, **k):
        raise ValueError("a real bug")

    monkeypatch.setattr(K, "far_field", broken)
    with pytest.raises(ValueError, match="a real bug"):
        lem.farfield(lem.Antenna(aperture=aperture), excitation=lem.Uniform((0, 1, 0)),
                     grid=lem.SphericalGrid.regular(30.0), frequency=F)


def test_result_too_large_fails_early(aperture, monkeypatch):
    monkeypatch.setattr(M, "host_available_memory", lambda: 10 << 20)
    sinks = lem.SphericalGrid.regular(1.0).points(1.0)
    with pytest.raises(MemoryError, match="host memory"):
        lem.coupling(aperture, sinks, excitation=lem.Uniform((0, 1, 0)), frequency=F)


# ---------------------------------------------------------------- release
def test_memory_returns_after_a_model(aperture, mirror):
    ant = lem.Antenna(aperture=aperture)
    kw = dict(excitation=lem.Uniform((0, 1, 0)), grid=lem.SphericalGrid.regular(4.0), frequency=F,
              environment=lem.Environment(scatterers=[mirror]), scattering=2)
    lem.farfield(ant, **kw)                        # warm caches and imports
    gc.collect()
    tracemalloc.start()
    base = tracemalloc.get_traced_memory()[0]
    pattern = lem.farfield(ant, **kw)
    gc.collect()
    after, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    kept = after - base - pattern.e_theta.nbytes - pattern.e_phi.nbytes
    assert peak - base > 5 * (1 << 20)             # the model really used memory...
    assert kept < 1 << 20                          # ...and gave it back


def test_solver_context_releases_scenes(aperture, mirror):
    with lem.Solver() as solver:
        solver.farfield(lem.Antenna(aperture=aperture, structure=mirror),
                        excitation=lem.Uniform((0, 1, 0)), grid=lem.SphericalGrid.regular(30.0),
                        frequency=F)
        assert len(solver._scenes) == 1
    assert len(solver._scenes) == 0


# ---------------------------------------------------------------- limits
def test_limit_precedence(monkeypatch):
    eng = lem.get_engine("numpy")
    monkeypatch.setenv(M.ENV_VAR, "3GB")
    assert M.memory_limit(eng) == 3 * 10 ** 9
    lem.set_memory_limit("2GiB")
    try:
        assert M.memory_limit(eng) == 2 << 30
        assert M.memory_limit(eng, "100MB") == 10 ** 8
        assert lem.Solver(memory_limit=12345678).plan().limit == 12345678
    finally:
        lem.set_memory_limit(None)
    monkeypatch.delenv(M.ENV_VAR)
    assert M.memory_limit(eng) >= 64 << 20


@pytest.mark.parametrize("text,value", [("8GB", 8 * 10 ** 9), ("512 MiB", 512 << 20),
                                        ("1.5e9", 1500000000), ("2g", 2 * 10 ** 9)])
def test_parse_bytes(text, value):
    assert M.parse_bytes(text) == value


def test_parse_bytes_rejects_nonsense():
    for bad in ("lots", "-1GB", 0, "8 parsecs"):
        with pytest.raises(lem.errors.InputError):
            M.parse_bytes(bad)


def test_slurm_and_cgroup_limits_are_respected(monkeypatch):
    monkeypatch.setenv("SLURM_MEM_PER_NODE", "1024")
    assert M.host_available_memory() <= 1 << 30
