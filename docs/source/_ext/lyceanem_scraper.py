"""
Sphinx-Gallery image scraper for LyceanEM: PyVista figures, interactive where vtk.js can show them.

PyVista's own ``DynamicScraper`` gives every figure of a code block the same
treatment: a static image, or a static image plus an interactive vtk.js
scene. This scraper decides per figure, so the examples need no markers:

* 3D views made by :mod:`lyceanem.plotting` (``plotter._lyceanem_view ==
  "3d"``: scenes, 3D patterns, fields at points) get a "Static Scene" tab and
  an "Interactive Scene" tab;
* maps (``"map"``), line graphs (PyVista charts), multi-panel plotters,
  plotters made outside :mod:`lyceanem.plotting` and scenes larger than
  ``max_bytes`` get the static image only.

vtk.js, which draws the interactive tab, does not show chart plots, titles,
text, legends or more than one panel of a multi-panel window (PyVista keeps
all of these static in its own documentation), which is why those stay
images. PyVista's markers still work for one-off overrides:
``PYVISTA_GALLERY_FORCE_STATIC_IN_DOCUMENT = True`` (whole example) and a
line ``PYVISTA_GALLERY_FORCE_STATIC = True`` or ``= False`` (one block),
written between ``# sphinx_gallery_start_ignore`` and
``# sphinx_gallery_end_ignore``.

Written against PyVista 0.49 (``pyvista.plotting.utilities.sphinx_gallery``).
It reads ``pyvista.plotting.plotter._ALL_PLOTTERS``, ``Plotter.last_vtksz``
and ``Renderer._charts``, which are internal: the ``docs`` extra pins PyVista
to one minor version, and ``tests/test_docs_tools.py`` checks the logic.
"""
from __future__ import annotations

import os
import re
import shutil
from pathlib import Path

FORCE_STATIC = "PYVISTA_GALLERY_FORCE_STATIC"
FORCE_STATIC_IN_DOCUMENT = "PYVISTA_GALLERY_FORCE_STATIC_IN_DOCUMENT"
DEFAULT_VIEWS = ("3d",)
DEFAULT_MAX_BYTES = 8 * 2**20

_NOT_BUILDING = ("pyvista.BUILDING_GALLERY must be True while the gallery is built: "
                 "docs/source/conf.py sets it when PyVista is installed")


def block_is_static(block_source: str, example_globals: dict) -> bool:
    """Whether PyVista's markers ask for static images in this block.

    A line ``PYVISTA_GALLERY_FORCE_STATIC = True`` / ``= False`` in the block
    wins; otherwise ``PYVISTA_GALLERY_FORCE_STATIC_IN_DOCUMENT`` in the
    example's globals; otherwise interactive is allowed.
    """
    lines = [line.strip() for line in block_source.splitlines()]
    if f"{FORCE_STATIC} = True" in lines:
        return True
    if f"{FORCE_STATIC} = False" in lines:
        return False
    return bool(example_globals.get(FORCE_STATIC_IN_DOCUMENT, False))


def has_charts(plotter) -> bool:
    """True when any renderer of ``plotter`` holds a PyVista chart (a line graph)."""
    for renderer in getattr(plotter, "renderers", ()) or ():
        charts = getattr(renderer, "_charts", None)
        if charts is not None and len(charts) > 0:
            return True
    return False


def decide(plotter, *, block_static: bool, views=DEFAULT_VIEWS,
           max_bytes: int = DEFAULT_MAX_BYTES) -> tuple[bool, str]:
    """``(interactive, reason)`` for one figure; ``reason`` says why it is static."""
    if block_static:
        return False, "marked static"
    if tuple(getattr(plotter, "shape", (1, 1))) != (1, 1):
        return False, "multi-panel"
    if has_charts(plotter):
        return False, "chart"
    view = getattr(plotter, "_lyceanem_view", None)
    if view not in views:
        return False, f"view {view!r}"
    scene = getattr(plotter, "last_vtksz", None)
    if not scene:
        return False, "no scene exported (is trame-pyvista installed?)"
    if len(scene) > max_bytes:
        return False, f"scene {len(scene) / 2**20:.1f} MB > {max_bytes / 2**20:.1f} MB"
    return True, "interactive"


_VIEWER_LINE = re.compile(r"^([ \t]*\.\. offlineviewer:: )(\S[^\n]*?)[ \t]*$", re.MULTILINE)


def portable_viewer_paths(rst: str, page_dir) -> str:
    """Make every ``offlineviewer`` path in ``rst`` relative to the page's folder.

    PyVista writes the absolute path it is given, which only the computer that
    built the gallery can find; the prebuilt gallery is read on Read the Docs.
    """
    def relative(match):
        path = match.group(2)
        try:
            rel = Path(os.path.relpath(path, page_dir)).as_posix()
        except ValueError:                       # another drive on Windows
            return match.group(0)
        return match.group(1) + rel
    return _VIEWER_LINE.sub(relative, rst)


def _process_events(plotter) -> None:
    """Let a pending camera or actor change land before the screenshot (as PyVista does)."""
    iren = getattr(plotter, "iren", None)
    if iren is not None and getattr(iren, "initialized", False):
        app = getattr(plotter, "app", None)
        if app is not None:
            app.processEvents()
        plotter.update()


class LyceanEMScraper:
    """Pass an instance in ``sphinx_gallery_conf["image_scrapers"]``.

    Parameters
    ----------
    views : tuple of str
        Values of ``plotter._lyceanem_view`` that get an interactive tab.
        ``("3d",)`` by default; ``("3d", "map")`` makes maps interactive too.
    max_bytes : int
        Scenes larger than this stay static, to keep pages light.
    """

    def __init__(self, views=DEFAULT_VIEWS, max_bytes: int = DEFAULT_MAX_BYTES):
        self.views = tuple(views)
        self.max_bytes = int(max_bytes)
        self.decisions: list[tuple[str, str]] = []     # (image path, reason), for the build log
        try:
            import pyvista as pv
            pv._GALLERY_STATIC_SCRAPER = False          # newer PyVista: let show() export scenes
        except ImportError:
            pass

    def __repr__(self) -> str:                          # stable, so Sphinx's config cache holds
        return f"<LyceanEMScraper views={self.views} max_bytes={self.max_bytes}>"

    def __call__(self, block, block_vars, gallery_conf) -> str:
        import pyvista as pv
        from pyvista.plotting.utilities.sphinx_gallery import html_rst

        if not pv.BUILDING_GALLERY:
            raise RuntimeError(_NOT_BUILDING)
        example_globals = block_vars["example_globals"]
        static = block_is_static(block[1], example_globals)
        example_globals.pop(FORCE_STATIC, None)        # a block marker applies to its block only
        names = []
        for plotter in list(pv.plotting.plotter._ALL_PLOTTERS.values()):
            _process_events(plotter)
            base = str(Path(next(block_vars["image_path_iterator"])).with_suffix(""))
            gif = getattr(plotter, "_gif_filename", None)
            if gif:
                shutil.move(gif, base + ".gif")
                names.append(base + ".gif")
                continue
            plotter.screenshot(base + ".png")
            interactive, reason = decide(plotter, block_static=static, views=self.views,
                                         max_bytes=self.max_bytes)
            self.decisions.append((base + ".png", reason))
            if interactive:
                Path(base + ".vtksz").write_bytes(plotter.last_vtksz)
                names.append(base + ".vtksz")
            else:
                names.append(base + ".png")
        pv.close_all()
        if not names:
            return ""
        target = block_vars.get("target_file")       # the example's copy, beside its page
        page_dir = Path(target).parent if target else Path(names[0]).parent.parent
        return portable_viewer_paths(html_rst(names, gallery_conf["src_dir"]), page_dir)


class ResetPyVista:
    """``reset_modules`` entry: close every plotter and restore the documentation theme."""

    def __init__(self, theme: str = "document", window_size=(1024, 640)):
        self.theme = theme
        self.window_size = tuple(window_size)

    def __repr__(self) -> str:
        return f"<ResetPyVista theme={self.theme!r} window_size={self.window_size}>"

    def __call__(self, gallery_conf, fname, when):
        import pyvista as pv
        pv.close_all()
        pv.set_plot_theme(self.theme)
        pv.global_theme.window_size = list(self.window_size)
