"""Example 08's measurement branch, on a synthetic measurement file.

The real file (``Panel_Array_Measurements.hdf5`` from https://osf.io/64yaj/)
is not in the repository, so this builds one of the same layout: an
azimuth-elevation scan on a 2 m sphere that repeats the poles at every
azimuth, triangulated with a convex hull, which uses each repeated point
once. Before the fix, the unused copies got zero area and ``PointSet``
refused them ("areas must be positive and finite").
"""
import runpy
import sys
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "docs" / "source" / "examples" / "08_array_validation.py"


def _scan():
    from scipy.spatial import ConvexHull
    az, el = np.meshgrid(np.radians(np.arange(-180, 181, 15)), np.radians(np.arange(-90, 91, 15)))
    pos = 2.0 * np.column_stack([(np.cos(el) * np.cos(az)).ravel(),
                                 (np.cos(el) * np.sin(az)).ravel(), np.sin(el).ravel()])
    return pos, ConvexHull(pos).simplices


def _fake_h5py(pos, tri, nan_row=None):
    n = len(pos)
    rng = np.random.default_rng(1)
    fields = {}
    for i in range(32):
        e = rng.normal(size=(n, 3)) + 1j * rng.normal(size=(n, 3))
        if nan_row is not None:
            e[nan_row] = np.nan
        fields[f"Element {i}"] = np.column_stack([np.zeros((n, 2)), e])
    data = {"Sample Positions": {"Field Positions": pos, "Triangles": tri}, "Fields": fields,
            "Metadata": {"Element Positions": np.zeros((32, 3)),
                         "Frequency (Hz)": np.float64(3.5e9)}}

    class File(dict):
        def __init__(self, path, mode="r"):
            super().__init__(data)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    return types.SimpleNamespace(File=File)


@pytest.fixture
def stand_ins(monkeypatch, tmp_path):
    sys.path.insert(0, str(ROOT / "tests"))
    import fake_pyvista
    monkeypatch.setitem(sys.modules, "pyvista", fake_pyvista)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "Panel_Array_Measurements.hdf5").touch()
    return monkeypatch


def test_samples_on_no_triangle_are_left_out(stand_ins, capsys):
    pos, tri = _scan()
    used = np.zeros(len(pos), bool)
    used[tri.ravel()] = True
    assert not used.all()                                   # the scan has unused repeats
    stand_ins.setitem(sys.modules, "h5py", _fake_h5py(pos, tri))
    out = runpy.run_path(str(EXAMPLE), run_name="__main__")
    assert len(out["sinks"]) == used.sum() == out["measured"].shape[1]
    assert np.all(out["sinks"].areas > 0)
    # the areas kept still cover the whole triangulated surface
    total = sum(np.linalg.norm(np.cross(pos[b] - pos[a], pos[c] - pos[a])) / 2 for a, b, c in tri)
    assert out["sinks"].areas.sum() == pytest.approx(total)
    assert f"{np.count_nonzero(~used)} of {len(pos)} sample positions" in capsys.readouterr().out


def test_samples_without_a_finite_field_are_left_out(stand_ins):
    pos, tri = _scan()
    used = np.zeros(len(pos), bool)
    used[tri.ravel()] = True
    row = int(np.flatnonzero(used)[0])
    stand_ins.setitem(sys.modules, "h5py", _fake_h5py(pos, tri, nan_row=row))
    out = runpy.run_path(str(EXAMPLE), run_name="__main__")
    assert len(out["sinks"]) == used.sum() - 1
    assert np.isfinite(out["measured"]).all()
