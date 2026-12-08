"""The engine core against closed forms and independent references (see validate_core.py)."""
import pytest

import validate_core as V


def _checked(fn, *args):
    n0 = len(V.results)
    out = fn(*args)
    new = V.results[n0:]
    assert new, f"{fn.__name__} made no checks"
    assert all(new), f"{fn.__name__}: {new.count(False)} of {len(new)} checks failed (see output)"
    return out


@pytest.fixture(scope="module")
def s_pec():
    return _checked(V.test_plane_wave_pec)


def test_propagator():
    _checked(V.test_propagator)


def test_plane_wave_pec(s_pec):
    assert s_pec is not None


def test_impedance(s_pec):
    _checked(V.test_impedance, s_pec)


def test_horn_chain(s_pec):
    _checked(V.test_horn_chain, s_pec)


def test_occlusion():
    _checked(V.test_occlusion)


def test_dihedral():
    _checked(V.test_dihedral)


def test_tiling_and_cache():
    _checked(V.test_tiling_and_cache)


@pytest.mark.slow
def test_long_paths():
    _checked(V.test_long_paths)
