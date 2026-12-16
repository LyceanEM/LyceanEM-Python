"""
Engines: the backends the model functions run on.

Every engine runs the same kernels (``lyceanem.core.kernels``), written once
against a small array interface. Two implementations exist:

``"drjit"``
    Dr.Jit with Mitsuba 3 ray tracing: CUDA with OptiX on NVIDIA GPUs, Metal
    on Apple Silicon, LLVM with Embree on any CPU. Each hop is fused into one
    kernel. float32 on every backend [Jakob et al. 2022; Parker et al. 2010;
    Wald et al. 2014].
``"numpy"``
    The same kernels evaluated with NumPy, float64 by default. The accuracy
    reference and the fallback when Dr.Jit is not installed; fine for the
    examples and for small problems, slow for large ones. ``precision="single"``
    emulates the GPU's float32.

``"auto"`` picks Dr.Jit when it imports, otherwise NumPy. The environment
variable ``LYCEANEM_ENGINE`` (``"numpy"`` or ``"drjit"``) overrides that
choice for every model left on ``"auto"``, without editing scripts; the
documentation build uses it to run the gallery on a chosen engine.

Every engine follows one occlusion rule: a triangle blocks a ray whichever
side the ray meets it from ("two-sided").
"""
from __future__ import annotations

import importlib.util
import os
from dataclasses import dataclass
from typing import Any, Literal, Optional

from ..errors import EngineUnavailableError, InputError

EngineName = Literal["auto", "drjit", "numpy"]
Precision = Literal["single", "double"]


@dataclass(frozen=True, eq=False)
class Engine:
    """A ready-to-use backend.

    Attributes
    ----------
    name : "drjit" or "numpy"
    precision : "single" or "double"
    xp : the array interface the kernels run on
    occlusion : the occlusion rule, always "two-sided"
    max_scattering : highest scattering order the engine supports
    detail : backend detail, e.g. the Mitsuba variant ("cuda_ad_rgb")
    """

    name: str
    precision: str
    xp: Any
    occlusion: str = "two-sided"
    max_scattering: int = 3
    detail: str = ""

    def __repr__(self) -> str:
        d = f", {self.detail}" if self.detail else ""
        return f"Engine({self.name}, {self.precision}{d})"


def _drjit_installed() -> bool:
    return (importlib.util.find_spec("drjit") is not None
            and importlib.util.find_spec("mitsuba") is not None)


def _auto_engine(precision: Optional[str]) -> str:
    """The engine ``"auto"`` resolves to: ``LYCEANEM_ENGINE`` if set, else Dr.Jit when it imports.

    ``precision="double"`` always resolves to NumPy (Dr.Jit runs single only).
    """
    forced = os.environ.get("LYCEANEM_ENGINE", "").strip().lower()
    if forced not in ("", "auto", "numpy", "drjit"):
        raise InputError(f"LYCEANEM_ENGINE={forced!r}; expected 'auto', 'drjit' or 'numpy'")
    if precision == "double" or forced == "numpy":
        return "numpy"
    if forced == "drjit":
        return "drjit"
    return "drjit" if _drjit_installed() else "numpy"


_cache: dict = {}


def get_engine(name: EngineName = "auto", precision: Optional[Precision] = None) -> Engine:
    """Return an engine by name.

    Parameters
    ----------
    name : "auto", "drjit" or "numpy"
    precision : "single" or "double"; None takes the engine's native precision
        (single for Dr.Jit, double for NumPy). Dr.Jit runs single only.

    Raises
    ------
    EngineUnavailableError
        if ``"drjit"`` is requested but Dr.Jit or Mitsuba cannot be imported.
    """
    if name not in ("auto", "drjit", "numpy"):
        raise InputError(f"engine={name!r}; expected 'auto', 'drjit' or 'numpy'")
    if precision not in (None, "single", "double"):
        raise InputError(f"precision={precision!r}; expected 'single', 'double' or None")
    if name == "auto":
        name = _auto_engine(precision)
    key = (name, precision)
    if key in _cache:
        return _cache[key]
    if name == "drjit":
        if precision == "double":
            raise InputError("the Dr.Jit engine runs in single precision; use engine='numpy' "
                             "for double")
        if not _drjit_installed():
            raise EngineUnavailableError(
                "engine='drjit' needs the drjit and mitsuba packages: pip install lyceanem[gpu]")
        try:
            from ..core.ops_drjit import DrJitOps
            xp = DrJitOps()
        except Exception as exc:          # no usable variant, driver problems, ...
            raise EngineUnavailableError(f"Dr.Jit could not start: {exc}") from exc
        eng = Engine("drjit", "single", xp, detail=xp.variant)
    else:
        from ..core.ops_numpy import NumpyOps, NumpyOps32
        single = precision == "single"
        eng = Engine("numpy", "single" if single else "double",
                     NumpyOps32() if single else NumpyOps())
    _cache[key] = eng
    return eng


def available_engines() -> list[str]:
    """Names of the engines that can run here ("numpy" always)."""
    out = []
    if _drjit_installed():
        try:
            get_engine("drjit")
            out.append("drjit")
        except EngineUnavailableError:
            pass
    return out + ["numpy"]


__all__ = ["Engine", "get_engine", "available_engines", "EngineName", "Precision"]
