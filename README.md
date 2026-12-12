# LyceanEM

[![PyPI version](https://badge.fury.io/py/lyceanem.svg)](https://pypi.org/project/lyceanem/)
[![Downloads](https://static.pepy.tech/personalized-badge/lyceanem?period=total&units=international_system&left_color=black&right_color=brightgreen&left_text=Downloads)](https://pepy.tech/project/lyceanem)
[![status](https://joss.theoj.org/papers/618868c0e8d7e1f7ae6b9f0b4e1e5a2a/status.svg)](https://joss.theoj.org/papers/618868c0e8d7e1f7ae6b9f0b4e1e5a2a)

![LyceanEM Logo](docs/source/_static/LY_logo_RGB_2000px.png)

LyceanEM models electromagnetic propagation and scattering for antenna
arrays on platforms, power beaming (including space-to-ground links of
thousands of kilometres) and radar cross section. It combines aperture
projection, ray-traced visibility and physical-optics surface currents with
exact near- and far-field propagation, in the frequency and time domains.

LyceanEM 0.2 is a pure-Python package with a typed API. Its kernels run on
[Dr.Jit](https://github.com/mitsuba-renderer/drjit) with Mitsuba 3 ray
tracing (CUDA with OptiX on NVIDIA GPUs, Metal on Apple Silicon, LLVM with
Embree on any CPU) or on NumPy, so nothing needs compiling and no CUDA
toolkit is needed.

```python
import lyceanem as lem

body, aperture = lem.data.uav_demo(aperture_spacing=0.015)
antenna = lem.Antenna(aperture=aperture, structure=body)
pattern = lem.farfield(antenna, excitation=lem.Uniform((0, 1, 0), frame="local"),
                       grid=lem.SphericalGrid.regular(2.0), frequency=10e9)
print(f"{pattern.max_directivity():.1f} dBi")
pattern.plot().show()
```

## Installation

```
pip install lyceanem                 # NumPy engine, runs anywhere
pip install "lyceanem[gpu]"          # adds Dr.Jit and Mitsuba (GPU and fast CPU)
pip install "lyceanem[viz]"          # adds PyVista and meshio for plots and files
pip install "lyceanem[legacy]"       # adds what scripts written for LyceanEM 0.1 need
pip install "lyceanem[all]"          # everything, including gmsh
conda install -c lyceanem -c conda-forge lyceanem
```

`python -m lyceanem` checks an installation: it prints the version and the
engines that start, and compares a small model with theory on each engine.

### Development builds of 0.2

Until 0.2 is released, PyPI and the conda channel's main label carry
0.1.131. Development builds of 0.2 come from the `DrJit-OverHaul` branch:

```
# pip: dependencies from PyPI, then LyceanEM alone from TestPyPI
pip install "numpy>=1.26" "scipy>=1.10" pyvista meshio
pip install --pre --no-deps -i https://test.pypi.org/simple/ lyceanem

# conda: the dev label of the lyceanem channel
conda create -n lem-dev -c lyceanem/label/dev -c conda-forge python=3.12 lyceanem
```

Add `pip install drjit mitsuba` for the Dr.Jit engine.

### Scripts written for LyceanEM 0.1

The 0.1 API (`lyceanem.base_classes`, `lyceanem.models.frequency_domain`,
`calculate_farfield` and the rest) is kept through 0.2 as wrappers over the
new API, so existing scripts run unchanged and emit a deprecation warning
that names each replacement. The wrappers are removed in 0.3. See "Legacy
API" and the migration guide in the documentation.

## Documentation

[documentation.lyceanem.com](https://documentation.lyceanem.com/en/latest/):
installation, a user guide, the physics with references, the API, a
migration guide from 0.1 and ten examples. `REFERENCES.md` lists the
sources behind each algorithm.

## Development

```
pip install -e ".[test,viz]"
python -m pytest -m "not slow"              # the slow mark is the long-path check
python docs/source/examples/01_aperture_projection.py
pip install -e ".[docs]" && make -C docs html
```

Tests: `tests/test_core.py` (physics against closed forms and independent
references), `tests/test_api.py` (public API), `tests/test_memory.py`
(chunking, out-of-memory retry, release), `tests/test_plotting.py` (with
`fake_pyvista.py`, a signature-checking stand-in for PyVista),
`tests/test_legacy.py` (the 0.1 wrappers against the new API and theory,
with `fake_meshio.py` where meshio is missing) and `tests/test_engines.py`
(Dr.Jit against NumPy, skipped without Dr.Jit).

## Citation

If you use LyceanEM in an academic project, please cite:

T. G. Pelham, [LyceanEM: A python package for virtual prototyping of antenna
arrays, time and frequency domain channel modelling](https://doi.org/10.21105/joss.05234),
Journal of Open Source Software 8(86), 5234 (2023).

## Resources

* Code: [github.com/LyceanEM/LyceanEM-Python](https://github.com/LyceanEM/LyceanEM-Python)
* Documentation: [documentation.lyceanem.com](https://documentation.lyceanem.com/en/latest/index.html)
* License: GPL-3.0, see [LICENSE.txt](LICENSE.txt)
