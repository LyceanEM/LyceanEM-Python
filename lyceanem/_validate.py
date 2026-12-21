"""Input checks shared by every public constructor: validate once, store read-only copies."""
from __future__ import annotations

from typing import get_args

import numpy as np

from .errors import GeometryError, InputError


def _readonly(a: np.ndarray) -> np.ndarray:
    a.flags.writeable = False
    return a


def points3(value, name: str, n: int | None = None, allow_empty: bool = False) -> np.ndarray:
    """Copy to a read-only float64 (N, 3) array of finite values."""
    arr = np.array(value, dtype=np.float64, copy=True)
    if arr.ndim == 1 and arr.size == 3:
        arr = arr.reshape(1, 3)
    if arr.ndim != 2 or arr.shape[1] != 3 or (len(arr) == 0 and not allow_empty):
        raise InputError(f"{name} must have shape (N, 3) with N > 0; got {arr.shape}")
    if n is not None and len(arr) != n:
        raise InputError(f"{name} must have {n} rows; got {len(arr)}")
    bad = ~np.isfinite(arr).all(axis=1)
    if bad.any():
        raise InputError(f"{name} has a non-finite value in row {int(np.argmax(bad))}")
    return _readonly(arr)


def unit_vectors(value, name: str, n: int) -> np.ndarray:
    """Copy to read-only unit vectors (N, 3); zero vectors are an error."""
    arr = np.array(points3(value, name, n))
    norm = np.linalg.norm(arr, axis=1)
    if (norm == 0).any():
        raise InputError(f"{name} has a zero vector in row {int(np.argmax(norm == 0))}")
    return _readonly(arr / norm[:, None])


def positive(value, name: str, n: int) -> np.ndarray:
    """Copy to a read-only float64 (N,) array of positive finite values."""
    arr = np.array(value, dtype=np.float64, copy=True).reshape(-1)
    if len(arr) != n:
        raise InputError(f"{name} must have {n} values; got {len(arr)}")
    if not (np.isfinite(arr).all() and (arr > 0).all()):
        raise InputError(f"{name} must be positive and finite")
    return _readonly(arr)


def triangles(value, n_vertices: int) -> np.ndarray:
    """Copy to read-only int32 (T, 3) indices into the vertex array."""
    tri = np.array(value, dtype=np.int64, copy=True)
    if tri.ndim != 2 or tri.shape[1] != 3:
        raise GeometryError(f"triangles must have shape (T, 3); got {tri.shape}")
    if tri.size and (tri.min() < 0 or tri.max() >= n_vertices):
        raise GeometryError(f"triangle indices must lie in [0, {n_vertices}); "
                            f"got {tri.min()} to {tri.max()}")
    return _readonly(tri.astype(np.int32))


def check_literal(name: str, value: object, alias: object) -> None:
    """Raise InputError unless value is one of the options of a Literal alias."""
    allowed = get_args(alias)
    if value not in allowed:
        raise InputError(f"{name}={value!r}; expected one of {', '.join(map(repr, allowed))}")


def frequency_and_wavelength(frequency: float | None, wavelength: float | None,
                             medium) -> tuple[float, float]:
    """Exactly one of frequency (Hz) or wavelength (m, in the medium); returns both.

    ``medium`` is a :class:`~lyceanem.Medium` or a medium of
    :mod:`lyceanem.media` (anything with ``wavelength`` and
    ``frequency_for_wavelength``), or a phase velocity in m/s.
    """
    if (frequency is None) == (wavelength is None):
        raise InputError("give exactly one of frequency or wavelength")
    if frequency is not None and not frequency > 0:
        raise InputError(f"frequency must be positive; got {frequency}")
    if wavelength is not None and not wavelength > 0:
        raise InputError(f"wavelength must be positive; got {wavelength}")
    if isinstance(medium, (int, float)):
        if frequency is not None:
            return float(frequency), medium / float(frequency)
        return medium / float(wavelength), float(wavelength)
    if not (hasattr(medium, "eps_r") and hasattr(medium, "wavelength")):
        raise InputError(f"medium must be a lyceanem.Medium or a lyceanem.media medium; "
                         f"got {type(medium).__name__}")
    if frequency is not None:
        return float(frequency), float(medium.wavelength(float(frequency)))
    return float(medium.frequency_for_wavelength(float(wavelength))), float(wavelength)
