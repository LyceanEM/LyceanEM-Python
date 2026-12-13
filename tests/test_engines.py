"""The Dr.Jit engine against the NumPy engine on the same kernel cases.

Skipped unless Dr.Jit and Mitsuba import and a variant starts (CUDA, Metal
or LLVM). CI runs these on the LLVM (CPU) variant; on a GPU machine run
``pytest tests/test_engines.py`` to check the CUDA or Metal variant.

Dr.Jit computes in float32, so results are compared to a relative 2e-3 of
each case's largest value (float32 carries about 7 digits; the cases sum
hundreds to thousands of terms). Visibility bits can differ for rays that
graze an edge, so the mask is compared by the fraction of bits that agree.
"""
import numpy as np
import pytest

import lyceanem as lem
from _cases import run_cases

pytestmark = pytest.mark.skipif("drjit" not in lem.available_engines(),
                                reason="Dr.Jit engine not available")

TOL = 2e-3


@pytest.fixture(scope="module")
def results():
    ref = run_cases(lem.get_engine("numpy", "double").xp)
    got = run_cases(lem.get_engine("drjit").xp)
    return ref, got


@pytest.mark.parametrize("case", ["long_hop", "tile_hop", "hop_rays", "hop_tiled", "hop_cached",
                                  "pw_pec", "pw_imp", "pw_blocked", "pw_2b", "horn",
                                  "pw_cell", "pw_general", "edge_mono", "edge_hop", "edge_ff", "edge_pw_ff",
                                  "ff_back_free", "hop_back_free"])
def test_case_matches_numpy(results, case):
    ref, got = results
    a, b = np.asarray(ref[case]), np.asarray(got[case])
    assert a.shape == b.shape
    err = np.abs(a - b).max() / np.abs(a).max()
    assert err < TOL, f"{case}: max relative difference {err:.1e}"


def test_visibility_mask_matches_numpy(results):
    ref, got = results
    a = np.unpackbits(np.asarray(ref["vis_words"], np.uint64).view(np.uint8))
    b = np.unpackbits(np.asarray(got["vis_words"], np.uint64).view(np.uint8))
    assert np.mean(a == b) > 0.999


def test_farfield_matches_numpy():
    wavelength = lem.C0 / 10e9
    ap = lem.mesh.aperture_grid(4 * wavelength, 4 * wavelength, spacing=wavelength / 4)
    kw = dict(excitation=lem.Uniform((0, 1, 0)), grid=lem.SphericalGrid.regular(3.0), frequency=10e9)
    d_np = lem.farfield(lem.Antenna(aperture=ap), engine="numpy", **kw).directivity(db=True)
    d_dr = lem.farfield(lem.Antenna(aperture=ap), engine="drjit", **kw).directivity(db=True)
    main = d_np > d_np.max() - 20
    assert np.abs(d_dr - d_np)[main].max() < 0.05
