# Configuration file for the Sphinx documentation builder.
# https://www.sphinx-doc.org/en/master/usage/configuration.html

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))          # document the package in this checkout

try:
    import tomllib
    with open(ROOT / "pyproject.toml", "rb") as f:
        release = tomllib.load(f)["project"]["version"]
except (FileNotFoundError, KeyError, ImportError):
    release = "0.2.0.dev0"
version = ".".join(release.split(".")[:2])

# -- Project information -----------------------------------------------------
project = "LyceanEM"
copyright = "2026, Timothy Pelham"
author = "Timothy Pelham"

# -- General configuration ---------------------------------------------------
extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.intersphinx",
    "sphinx.ext.viewcode",
    "sphinx.ext.mathjax",
    "sphinx_gallery.gen_gallery",
]
templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]
source_suffix = ".rst"
master_doc = "index"
default_role = "code"

# autodoc: the public namespace only; Dr.Jit and Mitsuba are optional
autodoc_mock_imports = ["drjit", "mitsuba", "meshio", "gmsh"]
autodoc_default_options = {"members": True, "member-order": "bysource",
                           "undoc-members": False, "show-inheritance": False}
autodoc_typehints = "description"
autosummary_generate = True
napoleon_numpy_docstring = True
napoleon_google_docstring = False

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "scipy": ("https://docs.scipy.org/doc/scipy/", None),
    "pyvista": ("https://docs.pyvista.org/", None),
}

# -- Sphinx-Gallery and interactive figures --------------------------------------
# Examples run only when LYCEANEM_RUN_EXAMPLES=1: on your own computer, through
# ``python docs/prebuild.py`` (see the "Building the documentation" section of
# contributing.rst). Read the Docs never runs them: it fetches the prebuilt
# gallery from the ``docs-gallery`` branch (docs/fetch_gallery.py), and
# Sphinx-Gallery reuses each example's saved output while the script's checksum
# matches the one saved with it. An example changed since then shows its code
# without figures until the gallery is rebuilt.
#
# 3D figures get a "Static Scene" and an "Interactive Scene" tab, as in
# PyVista's documentation; maps, line graphs and multi-panel windows stay
# images (docs/source/_ext/lyceanem_scraper.py says why). Set
# LYCEANEM_INTERACTIVE_MAPS=1 to give maps the interactive tab too.
DOCS = Path(__file__).resolve().parent
sys.path.insert(0, str(DOCS / "_ext"))

import importlib.util
import json

RUN_EXAMPLES = os.environ.get("LYCEANEM_RUN_EXAMPLES", "0") == "1"
try:
    import pyvista
except ImportError:
    pyvista = None
HAVE_VIEWER = importlib.util.find_spec("trame_vtk") is not None
HAVE_DESIGN = importlib.util.find_spec("sphinx_design") is not None

extensions.append("lyceanem_figures")
if HAVE_DESIGN:
    extensions.append("sphinx_design")
# PyVista's offlineviewer, made safe for every builder: the PDF, ePub and single-page builds
# get a note in place of the 3D viewer, and a build without trame gets an install hint
extensions.append("lyceanem_viewer")

from lyceanem_scraper import LyceanEMScraper, ResetPyVista  # noqa: E402

VIEWS = ("3d", "map") if os.environ.get("LYCEANEM_INTERACTIVE_MAPS", "0") == "1" else ("3d",)
MAX_SCENE_MB = float(os.environ.get("LYCEANEM_MAX_SCENE_MB", "8"))
if pyvista is not None:
    pyvista.OFF_SCREEN = True
    pyvista.BUILDING_GALLERY = True
    os.environ["PYVISTA_BUILDING_GALLERY"] = "true"
    pyvista.set_plot_theme("document")
    pyvista.global_theme.window_size = [1024, 640]

sphinx_gallery_conf = {
    "examples_dirs": ["./examples"],
    "gallery_dirs": ["./auto_examples"],     # keep: blog posts link to auto_examples/*.html
    # Which examples run (a regular expression on the path), e.g. "0[19]_" while trying things out
    "filename_pattern": os.environ.get("LYCEANEM_EXAMPLES", r"\.py"),
    "download_all_examples": True,
    "remove_config_comments": True,
    "backreferences_dir": None,
    "run_stale_examples": False,               # reuse saved output while the checksum matches
    "image_scrapers": ((LyceanEMScraper(views=VIEWS, max_bytes=int(MAX_SCENE_MB * 2**20)),)
                       if pyvista is not None else ()),
    "reset_modules": (ResetPyVista(),) if pyvista is not None else (),
    "plot_gallery": RUN_EXAMPLES and pyvista is not None,
    "abort_on_example_error": os.environ.get("LYCEANEM_ABORT_ON_ERROR", "0") == "1",
}


def _gallery_build_line() -> str:
    """One line for the gallery page: where the figures came from (docs/prebuild.py writes it)."""
    try:
        info = json.loads((DOCS / "auto_examples" / "BUILD_INFO.json").read_text())
    except (OSError, ValueError):
        return ("The figures have not been built in this copy of the documentation; the "
                "examples show their code only.")
    engine = info.get("engine", "?")
    device = info.get("device") or ""
    engine = f"{engine} ({device})" if device and device != engine else engine
    commit, full = info.get("commit", "?")[:10], (info.get("full_commit") or "")[:10]
    if full and full != commit:
        line = (f"Figures computed with the {engine} engine: every example at commit {full} "
                f"({info.get('full_date', '?')}), examples changed since then at commit "
                f"{commit} ({info.get('date', '?')}).")
    else:
        line = (f"Figures computed from commit {commit} on {info.get('date', '?')} with the "
                f"{engine} engine.")
    built = info.get("versions", {}).get("trame-vtk")
    if built and HAVE_VIEWER:
        from importlib.metadata import version
        here = version("trame-vtk")
        if here.split(".")[:2] != built.split(".")[:2]:
            print(f"WARNING: the gallery's scenes were exported with trame-vtk {built}; this "
                  f"build has trame-vtk {here}. Check that the Interactive Scene tabs load.",
                  file=sys.stderr)
    return line


def _rst_escape(text: str) -> str:
    for ch in "\\*`|_":
        text = text.replace(ch, "\\" + ch)
    return text


rst_epilog = f"\n.. |gallery_build| replace:: {_rst_escape(_gallery_build_line())}\n"

# -- HTML output -----------------------------------------------------------------
html_theme = "sphinx_rtd_theme"
html_logo = "_static/LY_logo_RGB_2000px.jpg"
html_theme_options = {"logo_only": True}
html_show_sphinx = False
html_static_path = ["_static"]
html_context = {
    "github_user": "LyceanEM",
    "github_repo": "LyceanEM-Python",
    "github_version": "master",
    "doc_path": "docs/source",
}

# -- LaTeX output ------------------------------------------------------------------
latex_engine = "xelatex"
latex_elements = {"papersize": "a4paper", "pointsize": "10pt"}
latex_documents = [
    (master_doc, "LyceanEM.tex", "LyceanEM Documentation", "Timothy Pelham", "manual"),
]
