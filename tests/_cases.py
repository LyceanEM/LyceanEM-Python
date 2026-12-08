"""Shared test cases: the same kernels run through two backends and compared.

These check that two backends compute the same thing; the physics itself is
validated against analytic and independent references in validate_core.py
(see REFERENCES.md). The cases cover every kernel path: plane-wave PO (PEC,
impedance, blocked), two-bounce IPO, the horn chain, visibility masks, tiled
and cached hops, a long-path hop across frames and a tile array.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from lyceanem.core import geometry as Geo, kernels as K, physics as P  # noqa: E402

LAM = 299792458.0 / 2.56e9
L, W = 0.1524 * 7 / 4, 0.1524


def run_cases(xp):
    verts, faces = Geo.plate(L, W, LAM / 6)
    bv, bf = Geo.rect_mesh((0.5, -0.4, -0.4), (0, 0.8, 0), (0, 0, 0.8), 2, 2)
    pos, nrm, area = Geo.centroid_samples(verts, faces)
    phis = np.radians(np.array([0.0, 7.0, 15.0, 30.0]))
    r, t, p = Geo.spherical_frame(np.full_like(phis, np.pi / 2), phis)
    ax, ay, aa = Geo.horn_aperture(0.58, 0.58, LAM / 2)
    hp, hn, hw, Jh, Mh = Geo.horn_poses(np.full_like(phis, np.pi / 2), phis, 20.0, ax, ay, aa)

    tgt = K.SampleSet(xp, pos, nrm, area, len(pos))
    horn = K.SampleSet(xp, hp, hn, hw, len(ax), geom_div=2)
    looks = K.Looks(xp, r, t, p)
    med = P.Medium(xp, 2.56e9)
    sc = xp.build_scene(verts, faces)
    sc_blocked = xp.build_scene(*Geo.merge((verts, faces), (bv, bf)))

    # target-to-target hop in a scene with occlusion: rays inline, tiled, and from the cache
    cv, cf = Geo.city_block(4.0, 2, 1.0, 1.0, 0.7)
    cp, cn, ca = Geo.centroid_samples(cv, cf)
    city = K.SampleSet(xp, cp, cn, ca, len(cp))
    sc_city = xp.build_scene(cv, cf)
    rng = np.random.default_rng(11)
    Jc = K.upload_currents(xp, rng.normal(size=(2 * len(cp), 3)) + 1j * rng.normal(size=(2 * len(cp), 3)))
    vis = K.build_visibility(xp, sc_city, city, city)
    hop_out = lambda **kw: np.array([xp.to_numpy(c) for c in sum(          # noqa: E731
        K.hop(xp, sc_city, city, Jc, None, city, 2, med, **kw), ())])

    # long paths: blocked J/M sources in a frame 50 km away, and a tile array
    lp = rng.uniform(-300, 300, (40, 3)) * [1, 1, 0.05]
    far = K.SampleSet(xp, lp, np.tile([0, 0, -1.0], (40, 1)), np.full(40, 1e-4), 40,
                      origin=[200.0, 0.0, 5e4], block=150.0, facing=False)
    gp = rng.uniform(-800, 800, (60, 3)) * [1, 1, 0.02]
    gnd = K.SampleSet(xp, gp, np.tile([0, 0, 1.0], (60, 1)), np.ones(60), 60, block=400.0, facing=False)
    Jl = K.upload_currents(xp, rng.normal(size=(80, 3)) + 1j * rng.normal(size=(80, 3)))
    g = (np.arange(4) - 1.5) * 20.0
    cen = np.c_[np.repeat(g, 4), np.tile(g, 4), np.zeros(16)]
    tiles = K.TileArray(xp, cen, np.tile([0, 0, -1.0], (16, 1)), np.tile([1.0, 0, 0], (16, 1)),
                        30, 30, 0.06, 0.06, (0.7, -0.7j), origin=[0, 300.0, 5e4], block=40.0)
    wts = np.exp(1j * rng.uniform(0, 2 * np.pi, (2, 16)))
    flat = lambda EH: np.array([xp.to_numpy(c) for c in sum(EH, ())])  # noqa: E731
    return {
        "long_hop": flat(K.hop(xp, None, far, Jl, None, gnd, 2, med)),
        "tile_hop": flat(K.tile_hop(xp, tiles, K.upload_weights(xp, wts),
                                    K.upload_directions(xp, [[0, -0.006, -1.0], [0.004, 0, -1.0]]),
                                    gnd, 2, med)),
        "vis_words": xp.words_to_numpy(vis.words).astype(float),
        "hop_rays": hop_out(n_tile=1),
        "hop_tiled": hop_out(n_tile=2),
        "hop_cached": hop_out(n_tile=2, vis=vis),
        "pw_pec": K.plane_wave_monostatic(xp, sc, tgt, looks, med, {"type": "pec"}),
        "pw_imp": K.plane_wave_monostatic(xp, sc, tgt, looks, med,
                                          {"type": "impedance", "Zs": 140 - 35j}),
        "pw_blocked": K.plane_wave_monostatic(xp, sc_blocked, tgt, looks, med, {"type": "pec"}),
        "pw_2b": K.plane_wave_monostatic_multibounce(xp, sc, tgt, looks, med, {"type": "pec"}, 2),
        "horn": K.horn_monostatic(xp, sc, tgt, horn, K.upload_currents(xp, Jh),
                                  K.upload_currents(xp, Mh), len(phis), med, {"type": "pec"}),
    }


def compare(ref, got, label, tol=1e-4):
    ok_all = True
    for key in ref:
        a, b = ref[key], got[key]
        scale = np.abs(a).max()
        err = np.abs(a - b).max() / scale if scale > 0 else np.abs(b).max()
        ok = err < tol
        ok_all &= ok
        print(f"[{'PASS' if ok else 'FAIL'}] {label} vs NumpyOps: {key:10s} max rel diff {err:.1e}")
    return ok_all
