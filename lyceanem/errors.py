"""
Exceptions and warnings raised by LyceanEM.

Every exception derives from :class:`~lyceanem.errors.LyceanEMError` and from the matching
built-in, so ``except ValueError`` or ``except MemoryError`` handlers keep
working. Warnings derive from :class:`~lyceanem.errors.LyceanEMWarning` (or
``DeprecationWarning``) and are raised with a stack level that points at the
caller's line. Nothing in LyceanEM prints; progress goes to :mod:`logging`.
"""
from __future__ import annotations


class LyceanEMError(Exception):
    """Base class of every LyceanEM exception."""


class InputError(LyceanEMError, ValueError):
    """An argument has the wrong shape, type, range or combination."""


class GeometryError(LyceanEMError, ValueError):
    """A mesh or point set is invalid (indices out of range, non-finite values, no area)."""


class EngineUnavailableError(LyceanEMError, RuntimeError):
    """The requested engine cannot run here (missing package, driver or device)."""


class EngineError(LyceanEMError, RuntimeError):
    """The engine failed while running a model."""


class DeviceMemoryError(LyceanEMError, MemoryError):
    """The device ran out of memory; reduce the problem or let the engine chunk it."""


class NotSupportedError(LyceanEMError, NotImplementedError):
    """The request is valid but this engine or version does not support it."""


class LyceanEMWarning(UserWarning):
    """Base class of LyceanEM warnings."""


class NearFieldWarning(LyceanEMWarning):
    """A pattern was requested at a range inside the Fraunhofer distance 2 D^2 / lambda."""


class GeometryWarning(LyceanEMWarning):
    """A mesh is usable but suspicious (coarse sampling, degenerate triangles, open surfaces)."""


class PhysicsWarning(LyceanEMWarning):
    """A requested physics option does not cover part of the scene (e.g. edge currents at coated edges)."""


class PrecisionWarning(LyceanEMWarning):
    """Float32 rounding may limit accuracy for this geometry or frequency."""


class LyceanEMDeprecationWarning(DeprecationWarning):
    """A legacy name or argument will be removed in a later release."""


__all__ = [
    "LyceanEMError", "InputError", "GeometryError", "EngineUnavailableError", "EngineError",
    "DeviceMemoryError", "NotSupportedError", "LyceanEMWarning", "NearFieldWarning",
    "GeometryWarning", "PhysicsWarning", "PrecisionWarning", "LyceanEMDeprecationWarning",
]
