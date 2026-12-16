"""Plotting: array builders, every plotting path through a PyVista stand-in, and real renders.

The stand-in (fake_pyvista.py) checks call signatures and array sizes
without VTK. The ``real`` tests render off screen and run only where PyVista
is installed.
"""
import importlib
import sys

import numpy as np
import pytest

import lyceanem as lem
from lyceanem import plotting as P

import fake_pyvista

F = 10e9
LAM = lem.C0 / F


@pytest.fixture(scope="module")
def models():
    body, ap = lem.mesh.horn(2 * LAM, LAM, 3 * LAM, wall=LAM / 4, flare_deg=10, spacing=LAM / 2)
    ant = lem.Antenna(aperture=ap, structure=body).rotated(y_deg=20)
    grid = lem.SphericalGrid.regular(10.0)
    pattern = lem.farfield(ant, excitation=lem.Uniform((0, 1, 0)), grid=grid, frequency=F)
    env = lem.Environment(blockers=[lem.mesh.box(0.1, 0.1, 0.1, spacing=0.05, center=(0.3, 0, 0))],
                          scatterers=[lem.mesh.plate(0.1, 0.1, spacing=0.05)])
    sinks = lem.SphericalGrid.regular(30.0).points(1.0)
    fields = lem.scattering(ant, sinks, excitation=lem.Uniform((0, 1, 0)), frequency=F)
    envelope = lem.aperture_projection(ant, grid=grid, frequency=F)
    elements = lem.element_farfields(ant, excitation=lem.Uniform((0, 1, 0)), grid=grid, frequency=F)
    dmap = lem.beamforming.maximum_directivity_map(elements)
    return dict(body=body, ap=ap, ant=ant, pattern=pattern, env=env, fields=fields,
                envelope=envelope, dmap=dmap)


# ---------------------------------------------------------------- array builders
def test_mesh_arrays_round_trip():
    m = lem.mesh.box(1, 2, 3, spacing=0.5)
    pts, faces = P.mesh_arrays(m)
    f = faces.reshape(-1, 4)
    assert np.all(f[:, 0] == 3) and np.array_equal(f[:, 1:], m.triangles)
    assert np.allclose(pts, m.vertices)


def test_pattern_surface_puts_peak_at_scale(models):
    p = models["pattern"]
    X, Y, Z, d = P.pattern_surface_arrays(p, dynamic_range_db=20, scale=2.0, center=(1, 0, 0))
    r = np.sqrt((X - 1) ** 2 + Y ** 2 + Z ** 2)
    i = np.unravel_index(np.argmax(d), d.shape)
    assert r[i] == pytest.approx(2.0) and r.min() >= 0 and d.min() >= d.max() - 20
    az, el = p.peak_direction_deg()
    dirn = lem.excitation.direction_vector((az, el))
    assert np.allclose(np.array([X[i] - 1, Y[i], Z[i]]) / 2.0, dirn, atol=1e-9)


def test_map_arrays_clip_and_shape():
    X, Y, Z, v = P.map_arrays([0, 1, 2], [10, 20], np.array([[1, -np.inf, 5], [np.nan, 2, 3]]),
                              clim=(0, 4))
    assert X.shape == (2, 3) and np.all(Z == 0)
    assert v.min() == 0 and v.max() == 4
    with pytest.raises(ValueError):
        P.map_arrays([0, 1], [0, 1, 2], np.zeros((2, 2)), clim=(0, 1))


# ---------------------------------------------------------------- through the stand-in
@pytest.fixture
def fake(monkeypatch):
    monkeypatch.setitem(sys.modules, "pyvista", fake_pyvista)
    fake_pyvista.shown.clear()
    return fake_pyvista


def test_to_pyvista_every_type(fake, models):
    m = models
    poly = P.to_pyvista(m["body"])
    assert poly.n_cells == len(m["body"]) and "Area" in poly.cell_data
    pts = P.to_pyvista(m["ap"])
    assert pts.n_points == len(m["ap"]) and "Normals" in pts.point_data
    assert set(P.to_pyvista(m["ant"])) == {"structure", "aperture"}
    assert set(P.to_pyvista(m["env"])) == {"blocker 0", "scatterer 0"}
    for r in (m["pattern"], m["envelope"], m["dmap"]):
        g = P.to_pyvista(r)
        assert g.n_points == r.grid.size
    f = P.to_pyvista(m["fields"])
    assert "|E| (dBV/m)" in f.point_data
    with pytest.raises(TypeError):
        P.to_pyvista(42)


def test_scene_pattern_map_chart(fake, models):
    m = models
    pl = P.plot_scene(m["ant"], m["env"], normals=True, title="scene")
    assert len(pl.actors) >= 4
    P.plot_pattern_3d(m["pattern"], scale=0.2, plotter=pl)
    pl.show()
    for r in (m["pattern"], m["envelope"], m["dmap"]):
        r.plot(contours=[0, 5, 10]).show()
    for c in ("theta", "phi"):
        m["pattern"].plot(component=c).show()
    m["fields"].plot().show()
    P.plot_cut(m["pattern"]).show()
    P.plot_cut(m["pattern"], az_deg=0, components=("total",)).show()
    chart = P.line_chart(np.arange(5), {"a": np.arange(5), "b": np.ones(5)}, x_label="x",
                         y_label="y", y_range=(-1, 6), x_range=(0, 4),
                         points={"marks": ([1, 2], [3, 4])}, styles={"b": "--"})
    chart.show()
    assert len(fake.shown) == 10


def test_subplots(fake, models):
    pl = fake.Plotter(shape=(1, 3))
    for i, c in enumerate(("total", "theta", "phi")):
        pl.subplot(0, i)
        P.plot_pattern(models["pattern"], component=c, plotter=pl)
    pl.subplot(0, 2)
    pl.add_chart(P.plot_cut(models["pattern"]))
    pl.show()


def test_plotters_record_what_they_show(fake, models):
    """The documentation build reads ``_lyceanem_view`` to decide which figures get a 3D viewer."""
    m = models
    assert P.plot_scene(m["ant"])._lyceanem_view == "3d"
    assert P.plot_pattern_3d(m["pattern"])._lyceanem_view == "3d"
    assert m["fields"].plot()._lyceanem_view == "3d"
    assert m["pattern"].plot()._lyceanem_view == "map"
    assert P.plot_map([0, 1], [0, 1], np.eye(2))._lyceanem_view == "map"
    pl = P.plot_scene(m["ant"])
    P.plot_pattern_3d(m["pattern"], plotter=pl)
    assert pl._lyceanem_view == "3d"                      # a pattern over its antenna
    P.plot_pattern(m["pattern"], plotter=pl)
    P.plot_scene(m["ant"], plotter=pl)
    assert pl._lyceanem_view == "map"                     # a map anywhere keeps it a map
    assert not hasattr(fake.Plotter(), "_lyceanem_view")  # plotters made elsewhere carry nothing
    with pytest.raises(AttributeError):                  # PyVista refuses new public attributes
        fake.Plotter().lyceanem_view = "3d"


def test_bad_inputs_are_caught_by_the_stand_in(fake):
    with pytest.raises(ValueError):
        P.line_chart([0, 1, 2], {"a": [1, 2]})
    with pytest.raises(ValueError):
        P.line_chart([0, 1], {"a": [1, 2]}, styles={"a": "~"})
    with pytest.raises(TypeError):
        fake.Plotter().add_mesh(fake.PolyData(np.zeros((1, 3))), colour="red")


def test_missing_pyvista_gives_install_hint(monkeypatch, models):
    monkeypatch.setitem(sys.modules, "pyvista", None)
    with pytest.raises(ImportError, match="lyceanem\\[viz\\]"):
        P.plot_scene(models["body"])


# ---------------------------------------------------------------- real PyVista
@pytest.fixture
def real_pv():
    pv = pytest.importorskip("pyvista")
    pv.OFF_SCREEN = True
    return pv


def _image(pl):
    img = pl.screenshot(return_img=True)
    pl.close()
    return np.asarray(img)


def test_real_scene_and_pattern_render(real_pv, models):
    img = _image(P.plot_pattern_3d(models["pattern"], scale=0.2,
                                   plotter=P.plot_scene(models["ant"], models["env"])))
    assert img.ndim == 3 and img.std() > 0
    img = _image(models["pattern"].plot(contours=[0, 10]))
    assert img.std() > 0


def test_real_chart_renders(real_pv, models):
    pl = real_pv.Plotter()
    pl.add_chart(P.plot_cut(models["pattern"]))
    assert _image(pl).std() > 0
