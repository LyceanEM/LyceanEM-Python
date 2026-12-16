Contributing
============

Setup
-----

.. code-block:: console

   $ git clone https://github.com/LyceanEM/LyceanEM-Python.git
   $ cd LyceanEM-Python
   $ pip install -e ".[all,test,docs]"
   $ pytest                       # NumPy engine; Dr.Jit tests run if it is installed
   $ python docs/prebuild.py      # the documentation, examples run (see below)

Where things live
-----------------

``lyceanem/``
    The public API: one module per concept (``primitives``, ``scene``,
    ``excitation``, ``grids``, ``solver``, ``results``, ``beamforming``,
    ``time_domain``, ``mesh``, ``plotting``).
``lyceanem/core/``
    The engine: ``physics`` (formulas), ``kernels`` (fused loops written
    once against an array interface), ``ops_numpy`` and ``ops_drjit``
    (the two implementations of that interface).
``tests/``
    ``test_core.py`` checks the physics against closed forms; ``test_api.py``
    checks the public API, superposition and conventions.
``docs/source/examples/``
    Gallery scripts; each must run in about a minute on the NumPy engine.
``docs/prebuild.py``, ``docs/make_figures.py``, ``docs/source/_ext/``
    The documentation's figures: built on a developer's computer and
    published for Read the Docs (below).

Rules
-----

* Every formula cites its source with a key from ``REFERENCES.md`` in the
  docstring of the code that implements it, and every new algorithm adds a
  row to the traceability table with the test that checks it.
* New kernels are written once against the array interface and tested on
  NumPy in float64 and float32.
* Public functions take keyword-only options, SI units and ``*_deg``
  angles, validate their inputs and raise :mod:`lyceanem.errors`
  exceptions.
* Inputs and results are frozen dataclasses with read-only arrays.
* Pull requests run the tests (``.github/workflows/ci.yml``) on every
  supported Python, 3.11 to 3.15, on Linux, Windows and macOS. The versions
  are listed once, in ``.github/workflows/python-versions.yml``; when a new
  Python is released, add it there and its classifier to ``pyproject.toml``.

Building the documentation
--------------------------

The examples run on your own computer, not on Read the Docs: the full
gallery takes about 40 minutes on the NumPy engine, more than a Read the
Docs build allows. ``docs/prebuild.py`` runs them, checks the result and,
with ``--publish``, pushes it to the branch ``docs-gallery``, which Read the
Docs copies in before every build (``docs/fetch_gallery.py``,
``.readthedocs.yml``). Sphinx-Gallery reuses an example's output while the
script is unchanged; an example edited since the last publish shows its
code without figures until the next one.

.. code-block:: console

   $ pip install -e ".[docs,test]"
   $ python docs/prebuild.py --examples "0[19]_" --serve   # two examples, then preview
   $ python docs/prebuild.py --full                       # every example
   $ python docs/prebuild.py --full --publish             # and publish for Read the Docs
   $ python docs/prebuild.py --full --publish --tag v0.2.0   # for a release's docs

Commit first: the figures are stamped with the commit they come from, and
``--publish`` refuses uncommitted changes. Rebuild with ``--full`` after
changes in ``lyceanem/`` that can move results; the CI ``docs`` job lists
such changes since the last full build. Preview through a web server
(``--serve``, or ``python -m http.server -d docs/_build/html``): opened as
files, the Interactive Scene tabs stay blank.

3D figures made with :mod:`lyceanem.plotting` get an Interactive Scene tab;
maps, line graphs and multi-panel windows stay images
(``docs/source/_ext/lyceanem_scraper.py``). To keep one figure static, put
these lines in its code block::

   # sphinx_gallery_start_ignore
   PYVISTA_GALLERY_FORCE_STATIC = True
   # sphinx_gallery_end_ignore

Figures for rst pages are made by ``docs/make_figures.py`` and placed with
``.. lyceanem-figure:: <name>``; their code repeats the code on the page,
so change both together.

Releases
--------

Every push to ``master`` that changes the package is a release
(``.github/workflows/publish.yml``): the tests, then the next version of
the series set in that workflow (``SERIES: "0.2"``), one patch above every
``v0.2.*`` tag and every 0.2 release on PyPI (0.2.0 first), tagged
``vX.Y.Z`` on the commit, published to PyPI and the ``main`` label of the
``lyceanem`` conda channel, given a GitHub release with generated notes,
and installed and checked on Linux and Windows on the oldest and newest
supported Python. Pushes that only
change ``docs/``, ``paper/`` or Markdown files make no release. To start
0.3 or 1.0, change ``SERIES``.

macOS is checked in a separate run, ``.github/workflows/release-macos.yml``
("Release - macOS checks"), which the release starts once PyPI has the new
version and does not wait for: it runs the tests on macOS on the release
tag, every supported Python in turn in one job, and installs and checks
the release from PyPI and from conda on the oldest and newest. GitHub's
macOS runners are often short, and this way that can never hold back PyPI
or the next release; a job that gets no runner fails after about 15
minutes, and "Re-run failed jobs" tries again. A failure there means the
release has a problem on macOS, to fix in the next release. To check a
release again, start "Release - macOS checks" from the Actions tab with
the version.

If a release fails after its tag was pushed, re-run the workflow for that
commit: it finds the tag and publishes the same version. Pushing a new
commit instead releases the next number, leaving the failed one unused.

``.github/workflows/dev-release.yml``, started by hand from the Actions
tab, publishes a development build (``X.Y.Z.devN``) of any branch to
TestPyPI and the ``dev`` label of the conda channel, to try a change
before it reaches ``master``.
