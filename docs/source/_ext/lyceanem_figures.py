"""
The ``lyceanem-figure`` directive: a prebuilt figure with Static and Interactive tabs.

The gallery's figures are reused between builds by Sphinx-Gallery; figures
in the user guide are made the same way, ahead of time, by
``docs/make_figures.py``, which writes ``docs/source/_figures/<name>.png`` and,
for 3D views, ``<name>.vtksz``. In an rst page::

    .. lyceanem-figure:: quickstart_horn_pattern
       :alt: The horn and its beam

gives the same "Static Scene" / "Interactive Scene" tabs as the gallery when
both files exist, the image alone when only the PNG exists, and a one-line
note when neither does (a build without prebuilt figures). The tabs need
``sphinx_design`` and the ``offlineviewer`` directive of ``lyceanem_viewer``.
"""
from __future__ import annotations

import os
from pathlib import Path

FIGURES_DIR = "_figures"
MISSING = ("(Figure not built in this copy of the documentation: "
           "run ``python docs/prebuild.py``.)")


def figure_files(name: str, figures_dir: Path) -> list[Path]:
    """The files of figure ``name`` that exist: its PNG and, for a 3D view, its scene."""
    return [p for p in (Path(figures_dir) / f"{name}.png", Path(figures_dir) / f"{name}.vtksz")
            if p.is_file()]


def figure_rst(name: str, figures_dir: Path, doc_dir: Path, alt: str = "") -> str:
    """The rst for figure ``name``, with paths relative to the page in ``doc_dir``."""
    png = Path(figures_dir) / f"{name}.png"
    scene = Path(figures_dir) / f"{name}.vtksz"
    if not png.is_file():
        return f"*{MISSING}*\n" if not scene.is_file() else ""
    rel_png = Path(os.path.relpath(png, doc_dir)).as_posix()
    alt_line = f"   :alt: {alt}\n" if alt else ""
    if not scene.is_file():
        return f".. image:: {rel_png}\n{alt_line}"
    rel_scene = Path(os.path.relpath(scene, doc_dir)).as_posix()
    alt_line = f"         :alt: {alt}\n" if alt else ""
    return ("\n.. tab-set::\n\n"
            "   .. tab-item:: Static Scene\n\n"
            f"      .. image:: {rel_png}\n{alt_line}\n"
            "   .. tab-item:: Interactive Scene\n\n"
            f"      .. offlineviewer:: {rel_scene}\n\n")


def setup(app):
    from docutils import nodes
    from docutils.parsers.rst import directives
    from docutils.statemachine import StringList
    from sphinx.util.docutils import SphinxDirective

    class LyceanEMFigure(SphinxDirective):
        required_arguments = 1
        optional_arguments = 0
        has_content = False
        option_spec = {"alt": directives.unchanged}

        def run(self):
            name = self.arguments[0].strip()
            figures_dir = Path(self.env.srcdir) / FIGURES_DIR
            doc_dir = Path(self.env.doc2path(self.env.docname)).parent
            # Only files that exist: Sphinx re-reads a page whose dependency is missing in
            # every build, so a static figure (no .vtksz) would make its page always outdated.
            for path in figure_files(name, figures_dir):
                self.env.note_dependency(str(path))
            rst = figure_rst(name, figures_dir, doc_dir, self.options.get("alt", ""))
            if not rst:
                return []
            container = nodes.container()
            source = self.get_source_info()[0]
            self.state.nested_parse(StringList(rst.splitlines(), source=source),
                                    self.content_offset, container)
            return container.children

    app.add_directive("lyceanem-figure", LyceanEMFigure)
    return {"version": "1.0", "parallel_read_safe": True, "parallel_write_safe": True}
