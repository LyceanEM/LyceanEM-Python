"""The documentation tools: the gallery scraper's choices, the figure directive's rst,
the gallery check, and a publish-then-fetch round trip through a local git remote.

None of this needs Sphinx, PyVista or a network; the scraper runs against a
small stand-in for the parts of PyVista it touches.
"""
import hashlib
import inspect
import json
import shutil
import subprocess
import sys
import types
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "docs"))
sys.path.insert(0, str(ROOT / "docs" / "source" / "_ext"))

import check_gallery  # noqa: E402
import fetch_gallery  # noqa: E402
import lyceanem_figures  # noqa: E402
import lyceanem_scraper as S  # noqa: E402
import lyceanem_viewer  # noqa: E402
import prebuild  # noqa: E402

HAVE_GIT = shutil.which("git") is not None


# ---------------------------------------------------------------- scraper decisions
class _Renderer:
    def __init__(self, charts=0):
        self._charts = list(range(charts)) if charts else None


class _Plotter:
    def __init__(self, view="3d", shape=(1, 1), charts=0, scene=b"PK\x03\x04scene"):
        self._lyceanem_view = view
        self.shape = shape
        self.renderers = [_Renderer(charts)]
        self.last_vtksz = scene
        self.screenshots = []

    def screenshot(self, path):
        Path(path).write_bytes(b"\x89PNG")
        self.screenshots.append(path)


def test_block_markers_follow_pyvista():
    assert not S.block_is_static("pl.show()", {})
    assert S.block_is_static("x = 1\n  PYVISTA_GALLERY_FORCE_STATIC = True\n", {})
    assert S.block_is_static("pl.show()", {"PYVISTA_GALLERY_FORCE_STATIC_IN_DOCUMENT": True})
    assert not S.block_is_static("PYVISTA_GALLERY_FORCE_STATIC = False",
                                 {"PYVISTA_GALLERY_FORCE_STATIC_IN_DOCUMENT": True})


def test_only_single_panel_3d_views_with_a_scene_are_interactive():
    assert S.decide(_Plotter(), block_static=False) == (True, "interactive")
    cases = {
        "marked static": dict(plotter=_Plotter(), block_static=True),
        "multi-panel": dict(plotter=_Plotter(shape=(1, 3)), block_static=False),
        "chart": dict(plotter=_Plotter(charts=1), block_static=False),
        "view 'map'": dict(plotter=_Plotter(view="map"), block_static=False),
        "view None": dict(plotter=_Plotter(view=None), block_static=False),
    }
    for reason, kw in cases.items():
        assert S.decide(kw.pop("plotter"), **kw) == (False, reason)
    assert S.decide(_Plotter(scene=None), block_static=False)[1].startswith("no scene")
    big = S.decide(_Plotter(scene=b"x" * 2000), block_static=False, max_bytes=1000)
    assert big[0] is False and big[1].startswith("scene")
    assert S.decide(_Plotter(view="map"), block_static=False, views=("3d", "map"))[0]


def _fake_pyvista(monkeypatch, plotters):
    calls = {}
    pv = types.ModuleType("pyvista")
    pv.BUILDING_GALLERY = True
    pv.plotting = types.SimpleNamespace(plotter=types.SimpleNamespace(
        _ALL_PLOTTERS={i: p for i, p in enumerate(plotters)}))
    pv.close_all = lambda: calls.setdefault("closed", True)
    sg = types.ModuleType("pyvista.plotting.utilities.sphinx_gallery")

    def html_rst(names, src_dir):
        calls["names"], calls["src_dir"] = list(names), src_dir
        return "RST"
    sg.html_rst = html_rst
    monkeypatch.setitem(sys.modules, "pyvista", pv)
    monkeypatch.setitem(sys.modules, "pyvista.plotting", types.ModuleType("pyvista.plotting"))
    monkeypatch.setitem(sys.modules, "pyvista.plotting.utilities",
                        types.ModuleType("pyvista.plotting.utilities"))
    monkeypatch.setitem(sys.modules, "pyvista.plotting.utilities.sphinx_gallery", sg)
    return pv, calls


def test_scraper_writes_images_and_scenes_per_figure(monkeypatch, tmp_path):
    scene, chart, panel = _Plotter(), _Plotter(view=None, charts=1), _Plotter(shape=(1, 2))
    pv, calls = _fake_pyvista(monkeypatch, [scene, chart, panel])
    paths = iter(str(tmp_path / f"sphx_glr_ex_{i:03}.png") for i in range(1, 10))
    scraper = S.LyceanEMScraper()
    globs = {"PYVISTA_GALLERY_FORCE_STATIC": False}
    out = scraper(("code", "pl.show()", 1),
                  {"image_path_iterator": paths, "example_globals": globs}, {"src_dir": "SRC"})
    assert out == "RST" and calls["closed"] and calls["src_dir"] == "SRC"
    names = [Path(n).name for n in calls["names"]]
    assert names == ["sphx_glr_ex_001.vtksz", "sphx_glr_ex_002.png", "sphx_glr_ex_003.png"]
    assert (tmp_path / "sphx_glr_ex_001.vtksz").read_bytes() == scene.last_vtksz
    for i in (1, 2, 3):                       # Sphinx-Gallery needs the PNG of every figure
        assert (tmp_path / f"sphx_glr_ex_{i:03}.png").is_file()
    assert [r for _, r in scraper.decisions] == ["interactive", "chart", "multi-panel"]
    assert "PYVISTA_GALLERY_FORCE_STATIC" not in globs


def test_viewer_paths_are_written_relative_to_the_page(monkeypatch, tmp_path):
    gallery = tmp_path / "auto_examples"
    rst = ("\n.. tab-set::\n\n   .. tab-item:: Interactive Scene\n\n"
           f"       .. offlineviewer:: {gallery}/images/sphx_glr_ex_001.vtksz\n\n")
    out = S.portable_viewer_paths(rst, gallery)
    assert "       .. offlineviewer:: images/sphx_glr_ex_001.vtksz\n" in out
    assert str(tmp_path) not in out
    # the scraper does it for every figure, using the example's copy beside its page
    pv, calls = _fake_pyvista(monkeypatch, [_Plotter()])
    import sys as _sys
    _sys.modules["pyvista.plotting.utilities.sphinx_gallery"].html_rst = \
        lambda names, src: "".join(f".. offlineviewer:: {n}\n" for n in names)
    (gallery / "images").mkdir(parents=True)
    paths = iter([str(gallery / "images" / "sphx_glr_ex_001.png")])
    out = S.LyceanEMScraper()(("code", "pl.show()", 1),
                              {"image_path_iterator": paths, "example_globals": {},
                               "target_file": str(gallery / "ex.py")}, {"src_dir": str(tmp_path)})
    assert out == ".. offlineviewer:: images/sphx_glr_ex_001.vtksz\n"


def test_scraper_refuses_outside_a_gallery_build(monkeypatch):
    pv, _ = _fake_pyvista(monkeypatch, [])
    pv.BUILDING_GALLERY = False
    with pytest.raises(RuntimeError, match="BUILDING_GALLERY"):
        S.LyceanEMScraper()(("code", "", 1), {"example_globals": {}}, {"src_dir": "."})


def test_reset_takes_the_when_argument_and_reprs_are_stable():
    assert list(inspect.signature(S.ResetPyVista()).parameters) == ["gallery_conf", "fname", "when"]
    assert repr(S.LyceanEMScraper()) == repr(S.LyceanEMScraper())
    assert repr(S.ResetPyVista()) == repr(S.ResetPyVista())


# ---------------------------------------------------------------- user-guide figures
def test_figure_rst_for_each_case(tmp_path):
    figs, doc = tmp_path / "_figures", tmp_path / "getting_started"
    figs.mkdir(), doc.mkdir()
    assert "Figure not built" in lyceanem_figures.figure_rst("a", figs, doc)
    (figs / "a.png").write_bytes(b"png")
    assert lyceanem_figures.figure_rst("a", figs, doc, alt="Alt") == \
        ".. image:: ../_figures/a.png\n   :alt: Alt\n"
    (figs / "a.vtksz").write_bytes(b"zip")
    rst = lyceanem_figures.figure_rst("a", figs, doc, alt="Alt")
    assert ".. tab-set::" in rst and "   .. tab-item:: Static Scene" in rst
    assert "      .. image:: ../_figures/a.png\n         :alt: Alt\n" in rst
    assert "      .. offlineviewer:: ../_figures/a.vtksz" in rst


def test_figure_dependencies_are_only_files_that_exist(tmp_path):
    """A missing dependency makes Sphinx re-read the page in every build (and, in a PDF
    build after the HTML one, run the viewer where it cannot work)."""
    (tmp_path / "map.png").write_bytes(b"png")
    (tmp_path / "scene.png").write_bytes(b"png")
    (tmp_path / "scene.vtksz").write_bytes(b"zip")
    assert [p.name for p in lyceanem_figures.figure_files("map", tmp_path)] == ["map.png"]
    assert [p.name for p in lyceanem_figures.figure_files("scene", tmp_path)] == \
        ["scene.png", "scene.vtksz"]
    assert lyceanem_figures.figure_files("none", tmp_path) == []


def test_viewer_finds_a_scene_written_with_another_computers_path(tmp_path):
    (tmp_path / "images").mkdir()
    (tmp_path / "images" / "sphx_glr_01_a_001.vtksz").write_bytes(b"zip")
    find = lyceanem_viewer.scene_path
    assert find("images/sphx_glr_01_a_001.vtksz", tmp_path) == "images/sphx_glr_01_a_001.vtksz"
    windows = r"C:\Users\lycea\LyceanEM\docs\source\auto_examples\images\sphx_glr_01_a_001.vtksz"
    assert find(windows, tmp_path) == "images/sphx_glr_01_a_001.vtksz"
    assert find("/home/someone/auto_examples/images/sphx_glr_01_a_001.vtksz", tmp_path) == \
        "images/sphx_glr_01_a_001.vtksz"
    assert find(r"C:\elsewhere\missing.vtksz", tmp_path) == r"C:\elsewhere\missing.vtksz"


def test_viewer_iframe_only_in_the_html_builds():
    assert lyceanem_viewer.viewer_mode("html", True) == "iframe"
    assert lyceanem_viewer.viewer_mode("dirhtml", True) == "iframe"
    assert lyceanem_viewer.viewer_mode("html", False) == "missing"
    for builder in ("latex", "epub", "singlehtml", "texinfo", "text", "man"):
        assert lyceanem_viewer.viewer_mode(builder, True) == "offline"


# ---------------------------------------------------------------- gallery check
def test_md5_matches_sphinx_gallery_and_ignores_line_endings(tmp_path):
    lf, crlf = tmp_path / "lf.py", tmp_path / "crlf.py"
    lf.write_bytes(b"import numpy\nprint(1)\n")
    crlf.write_bytes(b"import numpy\r\nprint(1)\r\n")
    assert check_gallery.md5_text(lf) == check_gallery.md5_text(crlf) == \
        hashlib.md5(b"import numpy\nprint(1)\n").hexdigest()


def _gallery(tmp_path):
    ex, gal = tmp_path / "examples", tmp_path / "auto_examples"
    (gal / "images").mkdir(parents=True), ex.mkdir()
    for name in ("01_a", "02_b", "03_c"):
        (ex / f"{name}.py").write_text(f"print('{name}')\n")
    (gal / "01_a.py.md5").write_text(check_gallery.md5_text(ex / "01_a.py"))
    (gal / "02_b.py.md5").write_text("0" * 32)                                  # edited since
    for i in (1, 2):
        (gal / "images" / f"sphx_glr_01_a_{i:03}.png").write_bytes(b"png")
    with zipfile.ZipFile(gal / "images" / "sphx_glr_01_a_001.vtksz", "w") as z:
        z.writestr("index.json", "{}")
    (gal / "01_a.rst").write_text(
        ".. tab-set::\n\n   .. tab-item:: Interactive Scene\n\n"
        "       .. offlineviewer:: /x/images/sphx_glr_01_a_001.vtksz\n".replace(
            "/x/", str(gal) + "/") +
        "\n**Total running time of the script:** (1 minutes 2.500 seconds)\n")
    (gal / "01_a.cost.json").write_text(json.dumps({"time": 62.5, "memory": 0}))
    return ex, gal


def test_examples_status_and_report(tmp_path):
    ex, gal = _gallery(tmp_path)
    rst = gal / "01_a.rst"
    rst.write_text(rst.read_text().replace(str(gal) + "/", ""))      # relative, as written now
    rows = {r.name: r for r in check_gallery.examples_status(ex, gal)}
    assert [rows[n].state for n in ("01_a", "02_b", "03_c")] == ["current", "stale", "not built"]
    assert (rows["01_a"].figures, rows["01_a"].interactive, rows["01_a"].seconds) == (2, 1, 62.5)
    assert rows["01_a"].problems == []
    text, errors, warnings = check_gallery.report(gallery=gal, examples=ex,
                                                  figures=tmp_path / "none")
    assert errors == [] and len(warnings) == 2 and "| 01_a | current | 2 | 1 | 62 |" in text
    _, errors, _ = check_gallery.report(gallery=gal, examples=ex, figures=tmp_path / "none",
                                        require_complete=True)
    assert len(errors) == 2
    (gal / "images" / "sphx_glr_01_a_001.vtksz").write_bytes(b"not a zip")
    assert "not a vtk.js archive" in check_gallery.examples_status(ex, gal)[0].problems[0]
    big = check_gallery.examples_status(ex, gal, max_bytes=3)[0].problems
    assert any("over the" in p for p in big)


def test_absolute_scene_paths_are_errors(tmp_path):
    ex, gal = _gallery(tmp_path)       # its 01_a page names its scene by absolute path
    problems = check_gallery.examples_status(ex, gal)[0].problems
    assert len(problems) == 1 and "absolute" in problems[0]
    rst = gal / "01_a.rst"
    rst.write_text(rst.read_text().replace(str(gal) + "/", ""))
    assert check_gallery.examples_status(ex, gal)[0].problems == []
    for ref, absolute in ((r"C:\a\b.vtksz", True), (r"\\server\share\b.vtksz", True),
                          ("/a/b.vtksz", True), ("images/b.vtksz", False), ("b.vtksz", False)):
        assert check_gallery.is_absolute(ref) is absolute, ref


def test_a_gallery_without_scenes_fails_when_scenes_are_expected(tmp_path):
    ex, gal = _gallery(tmp_path)
    rst = gal / "01_a.rst"
    rst.write_text(rst.read_text().replace(str(gal) + "/", ""))
    _, errors, _ = check_gallery.report(gallery=gal, examples=ex, figures=tmp_path / "none",
                                        min_interactive=1)
    assert errors == []
    rst.write_text("no viewer here")
    _, errors, _ = check_gallery.report(gallery=gal, examples=ex, figures=tmp_path / "none",
                                        min_interactive=1)
    assert any("nest-asyncio2" in e for e in errors)


def test_html_check_finds_missing_viewer_and_scene(tmp_path):
    html = tmp_path / "html"
    (html / "_static").mkdir(parents=True), (html / "_images").mkdir()
    (html / "_static" / "index.html").write_text("viewer")
    (html / "_images" / "ok.vtksz").write_bytes(b"zip")
    (html / "page.html").write_text(
        "<iframe src='_static/index.html?fileURL=../_images/ok.vtksz' width='100%'></iframe>"
        "<iframe src='_static/index.html?fileURL=../_images/gone.vtksz'></iframe>")
    count, problems = check_gallery.html_status(html)
    assert count == 2 and len(problems) == 1 and "gone.vtksz" in problems[0]


# ---------------------------------------------------------------- fetch and publish
def test_release_tags_look_for_their_own_gallery_first():
    assert fetch_gallery.candidate_refs("v0.2.0") == ["refs/tags/gallery-v0.2.0",
                                                      "refs/heads/docs-gallery"]
    assert fetch_gallery.candidate_refs("0.2.1rc1")[0] == "refs/tags/gallery-0.2.1rc1"
    for branch in ("master", "DrJit-OverHaul", "latest", None, ""):
        assert fetch_gallery.candidate_refs(branch) == ["refs/heads/docs-gallery"]


def test_docs_extra_pins_are_read_and_checked():
    reqs = prebuild.docs_requirements()
    if not reqs:
        pytest.skip("no TOML reader (Python 3.10 without tomli)")
    assert any(r.startswith("pyvista") for r in reqs) and any("trame-pyvista" in r for r in reqs)
    problems = prebuild.version_problems({"pyvista": "0.43.0", "sphinx": "8.0"})
    assert any(p.startswith("pyvista 0.43.0") for p in problems)


def _run(*args, cwd):
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True)


@pytest.mark.skipif(not HAVE_GIT, reason="needs git")
def test_publish_then_fetch_round_trip(tmp_path, monkeypatch):
    remote = tmp_path / "remote.git"
    _run("init", "-q", "--bare", str(remote), cwd=tmp_path)
    # what prebuild would publish
    built = tmp_path / "built"
    gal, figs = built / "docs/source/auto_examples", built / "docs/source/_figures"
    (gal / "images").mkdir(parents=True), figs.mkdir(parents=True)
    (gal / "01_a.rst").write_text("rst")
    (gal / "images" / "sphx_glr_01_a_001.png").write_bytes(b"png")
    (gal / "auto_examples_python.zip").write_bytes(b"left out")
    (figs / "quick.png").write_bytes(b"png")
    record = {"commit": "abc1234def", "date": "2026-12-13", "engine": "numpy"}
    (gal / "BUILD_INFO.json").write_text(json.dumps(record))
    monkeypatch.setattr(prebuild, "GALLERY", gal)
    monkeypatch.setattr(prebuild, "FIGURES", figs)
    monkeypatch.setattr(prebuild, "REPO", built)
    real_git = prebuild.git
    monkeypatch.setattr(prebuild, "git", lambda *a, **k: str(remote)
                        if a[:2] == ("remote", "get-url") else real_git(*a, **k))
    assert prebuild.publish(record, "origin", "v0.2.0") == 0

    # a checkout of the code, with the gallery ignored as in the real repository
    work = tmp_path / "work"
    work.mkdir()
    _run("init", "-q", cwd=work)
    (work / ".gitignore").write_text("docs/source/auto_examples/\ndocs/source/_figures/\n")
    _run("add", ".gitignore", cwd=work)
    _run("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "code", cwd=work)
    _run("remote", "add", "origin", str(remote), cwd=work)
    monkeypatch.setattr(fetch_gallery, "REPO", work)
    assert fetch_gallery.fetch("v0.2.0") == 0
    assert (work / "docs/source/auto_examples/01_a.rst").read_text() == "rst"
    assert (work / "docs/source/_figures/quick.png").is_file()
    assert not (work / "docs/source/auto_examples/auto_examples_python.zip").exists()
    status = subprocess.run(["git", "status", "--porcelain"], cwd=work, capture_output=True,
                            text=True).stdout
    assert status == ""                                   # index untouched, files ignored
    assert fetch_gallery.fetch(None) == 1                 # an existing gallery needs --force
    assert fetch_gallery.fetch(None, force=True) == 0     # the branch, as for "latest"
    branch = subprocess.run(["git", "ls-remote", str(remote)], capture_output=True,
                            text=True).stdout
    assert "refs/heads/docs-gallery" in branch and "refs/tags/gallery-v0.2.0" in branch


@pytest.mark.skipif(not HAVE_GIT, reason="needs git")
def test_dirty_files_lists_changed_paths_whole(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    (repo / "lyceanem").mkdir(parents=True)
    (repo / "docs" / "source" / "auto_examples").mkdir(parents=True)
    (repo / "lyceanem" / "a.py").write_text("a = 1\n")
    (repo / ".gitignore").write_text("docs/source/auto_examples/\n")
    _run("init", "-q", cwd=repo)
    _run("add", ".", cwd=repo)
    _run("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "x", cwd=repo)
    monkeypatch.setattr(prebuild, "REPO", repo)
    assert prebuild.dirty_files() == []
    (repo / "lyceanem" / "a.py").write_text("a = 2\n")                    # " M lyceanem/a.py"
    (repo / "docs" / "source" / "auto_examples" / "x.rst").write_text("ignored")
    (repo / "docs" / "source" / "new.rst").write_text("untracked")
    assert prebuild.dirty_files() == ["lyceanem/a.py", "docs/source/new.rst"]
