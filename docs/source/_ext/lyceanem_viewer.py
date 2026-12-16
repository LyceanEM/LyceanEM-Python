"""
The ``offlineviewer`` directive, safe for every builder.

The interactive scenes (Sphinx-Gallery output and ``.. lyceanem-figure::``)
are written as ``.. offlineviewer:: scene.vtksz``. PyVista's directive
(``pyvista.ext.viewer_directive``) embeds vtk.js's viewer page in an iframe,
and to find that page it asks the builder for the current page's address
while the page is read. Only HTML builders can answer then: the LaTeX
builder raises ``sphinx.errors.NoUri``, which the directive does not catch,
so a PDF build stops ("NoUri: ('getting_started/quickstart', None)").

This module registers ``offlineviewer`` so that:

* the ``html`` and ``dirhtml`` builders get PyVista's iframe, as before;
* every other builder (PDF, ePub, the single-page HTML download) gets one
  line saying the 3D view is interactive in the online documentation (an
  iframe cannot work there: no web server, and for ePub no scripts);
* a build without PyVista and trame (``pip install -e ".[docs]"`` not run)
  gets a line saying what to install, instead of failing.

A scene path that does not exist (an absolute path written on the computer
that built the gallery) is looked up by file name in ``images/`` beside the
page, so galleries published before the scraper wrote relative paths work.
"""
from __future__ import annotations

INTERACTIVE_BUILDERS = ("html", "dirhtml")
OFFLINE_NOTE = ("The interactive 3D view of this figure is in the online documentation; "
                "the image shows the same scene.")
MISSING_NOTE = ("The interactive scene is not available in this build: install the docs extra "
                "(pip install -e \".[docs]\") for PyVista and trame-pyvista.")


def scene_path(arg: str, page_dir) -> str:
    """The scene path to use for an ``offlineviewer`` argument on a page in ``page_dir``.

    The argument as written when it exists. Otherwise (an absolute path from the
    computer that built the gallery, Windows or not) the file of the same name
    in ``images/`` beside the page, or beside the page itself, as a relative path.
    """
    from pathlib import Path, PureWindowsPath
    page_dir = Path(page_dir)
    if not PureWindowsPath(arg).drive and (page_dir / arg).is_file():
        return arg
    name = PureWindowsPath(arg).name               # splits on / and on \
    for rel in (f"images/{name}", name):
        if (page_dir / rel).is_file():
            return rel
    return arg


def viewer_mode(builder_name: str, have_viewer: bool) -> str:
    """``"iframe"`` (PyVista's viewer), ``"offline"`` (a note) or ``"missing"`` (install hint)."""
    if builder_name not in INTERACTIVE_BUILDERS:
        return "offline"
    return "iframe" if have_viewer else "missing"


def setup(app):
    from docutils import nodes
    from docutils.parsers.rst import Directive
    from sphinx.errors import NoUri
    from sphinx.util import logging

    logger = logging.getLogger(__name__)
    try:
        from pyvista.ext.viewer_directive import OfflineViewerDirective as Base
    except ImportError as exc:          # no PyVista or no trame_vtk
        logger.info(f"lyceanem_viewer: PyVista's viewer is unavailable ({exc})")
        Base = None

    def note(text):
        para = nodes.paragraph()
        para += nodes.emphasis(text=text)
        return [para]

    class OfflineViewer(Base or Directive):
        required_arguments = 1
        optional_arguments = 0
        final_argument_whitespace = True
        has_content = True

        def run(self):
            builder = self.state.document.settings.env.app.builder
            mode = viewer_mode(builder.name, Base is not None)
            if mode == "offline":
                return note(OFFLINE_NOTE)
            if mode == "missing":
                return note(MISSING_NOTE)
            from pathlib import Path
            page_dir = Path(self.state.document.current_source).parent
            self.arguments[0] = scene_path(self.arguments[0], page_dir)
            try:
                return super().run()
            except NoUri:                   # a builder without page addresses: no iframe
                return note(OFFLINE_NOTE)

    app.add_directive("offlineviewer", OfflineViewer, override=True)
    return {"version": "1.0", "parallel_read_safe": True, "parallel_write_safe": True}
