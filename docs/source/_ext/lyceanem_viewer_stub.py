"""
A stand-in ``offlineviewer`` directive for builds without trame.

The real directive (``pyvista.ext.viewer_directive``) imports ``trame_vtk`` to
find the vtk.js viewer page. ``conf.py`` loads this stub instead when trame
is missing, so pages holding prebuilt interactive scenes still build: the
Static Scene tab shows its image, and the Interactive Scene tab says what to
install. Install the ``docs`` extra (``pip install -e ".[docs]"``) to get the
real viewer.
"""
from __future__ import annotations

NOTE = ("The interactive scene is not available in this build: "
        "install the docs extra (pip install -e \".[docs]\") for trame-pyvista.")


def setup(app):
    from docutils import nodes
    from docutils.parsers.rst import Directive

    class OfflineViewerStub(Directive):
        required_arguments = 1
        final_argument_whitespace = True
        has_content = True

        def run(self):
            return [nodes.paragraph(text=NOTE)]

    app.add_directive("offlineviewer", OfflineViewerStub)
    return {"version": "1.0", "parallel_read_safe": True, "parallel_write_safe": True}
