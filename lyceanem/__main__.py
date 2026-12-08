"""Installation check: ``python -m lyceanem``.

Prints the LyceanEM, Python and NumPy versions and the engines that start
here, then models a uniform 4 x 4 wavelength aperture at 10 GHz on each
engine. Its broadside directivity must match the aperture formula
:math:`D = 4\\pi A/\\lambda^2` [Balanis, Antenna Theory, 4th ed., ch. 12]
to 0.3 dB, and every engine must agree with the NumPy double-precision
result to 0.05 dB. Exit status 0 means every check passed.

``python -m lyceanem --engine numpy`` checks one engine only.
"""
from __future__ import annotations

import argparse
import platform
import sys
import time

import numpy as np

import lyceanem as lem

FREQUENCY = 10e9
SIDE_WAVELENGTHS = 4.0
TOLERANCE_THEORY_DB = 0.3
TOLERANCE_ENGINES_DB = 0.05


def _model(engine: str, precision: str | None):
    wavelength = lem.C0 / FREQUENCY
    side = SIDE_WAVELENGTHS * wavelength
    aperture = lem.mesh.aperture_grid(side, side, spacing=wavelength / 4)
    t0 = time.perf_counter()
    pattern = lem.farfield(lem.Antenna(aperture=aperture), excitation=lem.Uniform((0, 1, 0)),
                           grid=lem.SphericalGrid.regular(2.0), frequency=FREQUENCY,
                           engine=engine, precision=precision)
    return pattern, time.perf_counter() - t0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m lyceanem", description=__doc__.split("\n")[0])
    parser.add_argument("--engine", choices=("all", "numpy", "drjit"), default="all",
                        help="engine to check (default: every engine that starts)")
    args = parser.parse_args(argv)

    print(f"LyceanEM {lem.__version__}")
    print(f"Python {platform.python_version()} on {platform.platform()}")
    print(f"NumPy {np.__version__}")
    engines = lem.available_engines()
    for name in engines:
        print(f"engine {name}: {lem.get_engine(name)!r}")
    if args.engine != "all":
        if args.engine not in engines:
            print(f"FAIL: engine {args.engine!r} is not available here")
            return 1
        engines = [args.engine]

    theory = 10 * np.log10(4 * np.pi * SIDE_WAVELENGTHS ** 2)
    ok = True
    reference, seconds = _model("numpy", "double")
    d_ref = reference.max_directivity()
    passed = abs(d_ref - theory) < TOLERANCE_THEORY_DB
    ok &= passed
    print(f"[{'PASS' if passed else 'FAIL'}] numpy double: {d_ref:.2f} dBi, "
          f"aperture formula {theory:.2f} dBi ({seconds:.1f} s)")
    for name in engines:
        if name == "numpy":
            continue
        pattern, seconds = _model(name, None)
        d = pattern.max_directivity()
        worst = np.max(np.abs(pattern.directivity(db=True).clip(-40) -
                              reference.directivity(db=True).clip(-40))[reference.directivity(db=True) > d_ref - 20])
        passed = abs(d - d_ref) < TOLERANCE_ENGINES_DB and worst < 0.5
        ok &= passed
        print(f"[{'PASS' if passed else 'FAIL'}] {name}: {d:.2f} dBi, peak differs by "
              f"{abs(d - d_ref):.3f} dB, worst within 20 dB of the peak {worst:.3f} dB "
              f"({seconds:.1f} s, first run includes compilation)")
    print("All checks passed." if ok else "Some checks failed.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
