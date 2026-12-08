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

# -- Sphinx-Gallery ------------------------------------------------------------
# Examples run on the NumPy engine in about a minute each. Set
# LYCEANEM_RUN_EXAMPLES=1 to execute them during the build; otherwise the
# gallery shows code only. Figures are PyVista windows, captured off screen
# by PyVista's scraper: on a headless machine this needs VTK's OSMesa or EGL
# build, or a virtual display (``xvfb-run make html``).
RUN_EXAMPLES = os.environ.get("LYCEANEM_RUN_EXAMPLES", "0") == "1"
try:
    import pyvista
except ImportError:
    pyvista = None
if pyvista is not None and RUN_EXAMPLES:
    pyvista.OFF_SCREEN = True
    pyvista.BUILDING_GALLERY = True
    os.environ["PYVISTA_BUILDING_GALLERY"] = "true"
    pyvista.set_plot_theme("document")
    pyvista.global_theme.window_size = [1024, 640]

sphinx_gallery_conf = {
    "examples_dirs": ["./examples"],
    "gallery_dirs": ["./auto_examples"],
    "filename_pattern": r"\.py",
    "download_all_examples": True,
    "remove_config_comments": True,
    "backreferences_dir": None,
    "run_stale_examples": False,
    "image_scrapers": ("pyvista",) if pyvista is not None else (),
    "plot_gallery": RUN_EXAMPLES and pyvista is not None,
}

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
