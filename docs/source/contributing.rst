Contributing
============

Setup
-----

.. code-block:: console

   $ git clone https://github.com/LyceanEM/LyceanEM-Python.git
   $ cd LyceanEM-Python
   $ pip install -e ".[all,test,docs]"
   $ pytest                       # NumPy engine; Dr.Jit tests run if it is installed
   $ make -C docs html            # LYCEANEM_RUN_EXAMPLES=1 to execute the gallery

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
* Pull requests run the tests (``.github/workflows/ci.yml``).

Releases
--------

Versions come from git tags through setuptools-scm.

Development builds
    Every push to ``DrJit-OverHaul`` runs ``.github/workflows/dev-release.yml``:
    the tests, then a build numbered ``0.2.0.devN`` (N counts commits since
    the last tag), published to TestPyPI and to the ``dev`` label of the
    ``lyceanem`` conda channel, then installed on Linux, Windows and macOS
    and checked with ``python -m lyceanem``.
Releases
    Publishing a GitHub release tagged ``vX.Y.Z`` runs
    ``.github/workflows/publish.yml``: the tests, then PyPI and the ``main``
    label of the conda channel.
