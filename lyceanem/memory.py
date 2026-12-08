"""
Memory: how large models are split into launches, and how memory is given back.

Every model divides its work into chunks so that no kernel launch needs more
than a memory budget, and gives its working memory back when it finishes.

Budget
------
The budget is the working memory one model may use on its engine's device
(the GPU for Dr.Jit on CUDA, host RAM for NumPy, LLVM and Metal). It is, in
order of precedence:

1. ``Solver(memory_limit=...)`` or the ``memory_limit=`` keyword of a model
   function;
2. :func:`~lyceanem.memory.set_memory_limit` for the whole process;
3. the ``LYCEANEM_MEMORY_LIMIT`` environment variable (e.g. ``"8GB"``);
4. automatic: half of the memory available to this process. On the host that
   respects cgroup and Slurm limits, so a cluster job plans within its own
   allocation rather than the node's. On an NVIDIA GPU it uses NVML's free
   memory when ``pynvml`` is installed, else 4 GiB.

Plan
----
The budget is shared out between kernel lanes (half), visibility bitmasks
(a quarter), induced surface currents (a sixth) and long-path tables. Each
launch then gets at most ``lanes`` lanes: a lane is one (batch, output,
source split) work item, and costs about ``bytes_per_lane`` while it runs
(measured on the NumPy engine: 1.0 kB in float64 and 0.55 kB in float32;
an estimate of 256 B for Dr.Jit), capped where bigger launches stop paying
(512k lanes on NumPy, 16M on Dr.Jit). Outputs (observers, directions, looks,
scatter samples) and batches (elements, frequencies) are chunked to fit.

Retry
-----
If a launch still runs out of memory, the chunk is halved and retried after
freeing cached memory, down to a single output; only then does the model
raise :class:`~lyceanem.errors.DeviceMemoryError`. On Linux the kernel may
kill a process that over-commits host memory without raising anything, so
the NumPy engine relies on planning rather than retry; keep the budget
honest on shared nodes.

Release
-------
Solvers free transient memory after every model call. :func:`~lyceanem.memory.release`
(or ``Solver.release()``, or leaving a ``with Solver() as s:`` block)
additionally drops cached ray-tracing structures and, on Dr.Jit, returns
the allocator's cached blocks to the driver (``drjit.flush_malloc_cache``).
"""
from __future__ import annotations

import gc
import os
import re
import warnings
from dataclasses import dataclass
from typing import Callable, Optional, Union

from .errors import DeviceMemoryError, InputError, LyceanEMWarning

ENV_VAR = "LYCEANEM_MEMORY_LIMIT"
DEFAULT_GPU_BYTES = 4 << 30
DEFAULT_HOST_BYTES = 4 << 30
AUTO_FRACTION = 0.5

_UNITS = {"": 1, "b": 1,
          "k": 10 ** 3, "kb": 10 ** 3, "m": 10 ** 6, "mb": 10 ** 6,
          "g": 10 ** 9, "gb": 10 ** 9, "t": 10 ** 12, "tb": 10 ** 12,
          "ki": 2 ** 10, "kib": 2 ** 10, "mi": 2 ** 20, "mib": 2 ** 20,
          "gi": 2 ** 30, "gib": 2 ** 30, "ti": 2 ** 40, "tib": 2 ** 40}

_override: Optional[int] = None

MemoryLimit = Union[int, float, str, None]


def parse_bytes(value: MemoryLimit) -> Optional[int]:
    """Bytes from an int or a string such as ``"8GB"``, ``"512 MiB"`` or ``"1.5e9"``; None stays None."""
    if value is None:
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if value <= 0:
            raise InputError(f"memory limit must be positive; got {value}")
        return int(value)
    if isinstance(value, str):
        m = re.fullmatch(r"\s*([0-9]*\.?[0-9]+(?:[eE][+-]?[0-9]+)?)\s*([A-Za-z]*)\s*", value)
        if m and m.group(2).lower() in _UNITS:
            n = float(m.group(1)) * _UNITS[m.group(2).lower()]
            if n > 0:
                return int(n)
    raise InputError(f"cannot read a memory size from {value!r}; use bytes or e.g. '8GB', '512MiB'")


def set_memory_limit(limit: MemoryLimit) -> None:
    """Set the working-memory budget for every model in this process (None: automatic)."""
    global _override
    _override = parse_bytes(limit)


def _read(path: str) -> Optional[str]:
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return None


def _cgroup_limit() -> Optional[int]:
    """Memory left under this process's cgroup limit (v2 or v1), if there is one."""
    lines = (_read("/proc/self/cgroup") or "").splitlines()
    for line in lines:                                   # cgroup v2: "0::/path"
        parts = line.split(":", 2)
        if len(parts) == 3 and parts[0] == "0":
            base = "/sys/fs/cgroup" + parts[2]
            lim, cur = _read(base + "/memory.max"), _read(base + "/memory.current")
            if lim and lim != "max" and cur:
                return max(0, int(lim) - int(cur))
    for line in lines:                                   # cgroup v1: "N:memory:/path"
        parts = line.split(":", 2)
        if len(parts) == 3 and "memory" in parts[1].split(","):
            base = "/sys/fs/cgroup/memory" + parts[2]
            lim = _read(base + "/memory.limit_in_bytes")
            cur = _read(base + "/memory.usage_in_bytes")
            if lim and cur and int(lim) < 1 << 60:
                return max(0, int(lim) - int(cur))
    return None


def _slurm_limit() -> Optional[int]:
    """The job's memory from Slurm's environment (MB), if set."""
    per_node = os.environ.get("SLURM_MEM_PER_NODE")
    if per_node and per_node.isdigit():
        return int(per_node) << 20
    per_cpu, cpus = os.environ.get("SLURM_MEM_PER_CPU"), os.environ.get("SLURM_CPUS_ON_NODE")
    if per_cpu and per_cpu.isdigit() and cpus and cpus.isdigit():
        return int(per_cpu) * int(cpus) << 20
    return None


def host_available_memory() -> Optional[int]:
    """Host memory this process can still use: the smallest of MemAvailable, cgroup and Slurm limits."""
    found = []
    meminfo = _read("/proc/meminfo")
    if meminfo:
        m = re.search(r"^MemAvailable:\s+(\d+)\s+kB", meminfo, re.M)
        if m:
            found.append(int(m.group(1)) << 10)
    if not found:
        try:
            found.append(os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
        except (ValueError, OSError, AttributeError):
            pass
    for extra in (_cgroup_limit(), _slurm_limit()):
        if extra is not None:
            found.append(extra)
    return min(found) if found else None


def gpu_available_memory() -> Optional[int]:
    """Free memory on the first visible NVIDIA GPU from NVML (needs pynvml), else None."""
    try:
        import pynvml
    except ImportError:
        return None
    try:
        pynvml.nvmlInit()
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip()
        handle = (pynvml.nvmlDeviceGetHandleByIndex(int(visible)) if visible.isdigit()
                  else pynvml.nvmlDeviceGetHandleByUUID(visible))
        return int(pynvml.nvmlDeviceGetMemoryInfo(handle).free)
    except Exception:
        return None
    finally:
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass


def memory_limit(engine, explicit: MemoryLimit = None) -> int:
    """The working-memory budget in bytes for a model on ``engine``."""
    for v in (explicit, _override, os.environ.get(ENV_VAR)):
        b = parse_bytes(v) if v not in (None, "") else None
        if b is not None:
            return b
    avail = engine.xp.available_memory()
    if avail is None:
        avail = DEFAULT_GPU_BYTES / AUTO_FRACTION if engine.xp.on_gpu else DEFAULT_HOST_BYTES / AUTO_FRACTION
    return int(max(64 << 20, AUTO_FRACTION * avail))


@dataclass(frozen=True)
class MemoryPlan:
    """How one model shares out its memory budget.

    Attributes
    ----------
    limit : working-memory budget (bytes)
    bytes_per_lane : estimated device memory per running lane
    lanes : most lanes in one kernel launch
    vis_bytes : most memory kept in visibility bitmasks during a model
    current_bytes : most memory for induced surface currents of one batch chunk
    table_bytes : most memory for one long-path table
    ray_pairs : (ray, box) pairs per step of the NumPy ray test
    """

    limit: int
    bytes_per_lane: int
    lanes: int
    vis_bytes: int
    current_bytes: int
    table_bytes: int
    ray_pairs: int

    def per_chunk(self, lanes_per_item: int, cap: Optional[int] = None) -> int:
        """Items per launch when each item needs ``lanes_per_item`` lanes (at least 1)."""
        n = max(1, self.lanes // max(1, int(lanes_per_item)))
        return n if cap is None else max(1, min(n, int(cap)))

    def split(self, n_out_lanes: int, n_src: int) -> int:
        """Source splits per output so a launch stays within ``lanes`` (1 to 1024)."""
        return int(max(1, min(n_src, self.lanes // max(1, n_out_lanes), 1024)))


def plan(engine, limit: MemoryLimit = None) -> MemoryPlan:
    """The memory plan for a model on ``engine`` with an optional explicit budget."""
    total = memory_limit(engine, limit)
    bpl = int(engine.xp.bytes_per_lane)
    ray_bytes = 0 if engine.xp.on_gpu else min(total // 20, 200 << 20)
    lanes_bytes = total // 2 - ray_bytes
    lanes = min(int(lanes_bytes // bpl), int(getattr(engine.xp, "max_lanes", 1 << 24)))
    return MemoryPlan(limit=total, bytes_per_lane=bpl,
                      lanes=int(max(1024, lanes)),
                      vis_bytes=total // 4, current_bytes=total // 6,
                      table_bytes=max(1 << 20, total // 20),
                      ray_pairs=int(max(1 << 16, ray_bytes // 64)) if ray_bytes else 0)


_OOM_TEXT = ("out of memory", "out_of_memory", "memory allocation", "bad_alloc", "jit_malloc",
             "cannot allocate memory")


def is_out_of_memory(exc: BaseException) -> bool:
    """True for MemoryError and for engine errors that report an allocation failure."""
    if isinstance(exc, MemoryError):
        return True
    text = str(exc).lower()
    return isinstance(exc, RuntimeError) and any(t in text for t in _OOM_TEXT)


def free_transient(xp) -> None:
    """Collect garbage and return cached allocations to the engine's driver."""
    gc.collect()
    xp.release()


def release(engine=None) -> None:
    """Free cached memory: of one engine, or of every engine started in this process.

    Drops unreachable arrays, then returns the allocator cache to the driver
    (Dr.Jit) or the operating system (NumPy). Ray-tracing structures cached
    by a live :class:`~lyceanem.Solver` are kept until ``Solver.release()``.
    """
    from .engines import _cache
    engines = [engine] if engine is not None else list(_cache.values())
    gc.collect()
    for e in engines:
        e.xp.release()


def run_chunked(n_items: int, step: int, run: Callable[[int, int], None], xp, *,
                what: str = "outputs", on_oom: Optional[Callable[[], None]] = None) -> int:
    """Call ``run(lo, hi)`` over [0, n_items) in chunks of ``step``, halving on out-of-memory.

    ``run`` must write its results only when it completes (so a retried
    chunk is not counted twice). Returns the final chunk size, which later
    stages can reuse.
    """
    lo, step = 0, max(1, int(step))
    while lo < n_items:
        hi = min(n_items, lo + step)
        try:
            run(lo, hi)
        except Exception as exc:
            if not is_out_of_memory(exc):
                raise
            if on_oom is not None:
                on_oom()
            free_transient(xp)
            if hi - lo <= 1:
                raise DeviceMemoryError(
                    f"out of memory on {getattr(xp, 'name', 'the engine')} with a single "
                    f"{what[:-1] if what.endswith('s') else what} per launch; lower the problem "
                    f"size or raise the memory limit") from exc
            step = max(1, (hi - lo) // 2)
            warnings.warn(f"out of memory with {hi - lo} {what} per launch; retrying with {step}",
                          LyceanEMWarning, stacklevel=2)
            continue
        lo = hi
    return step


def check_result_size(nbytes: int, what: str) -> None:
    """Raise MemoryError early when a result cannot fit in host memory."""
    avail = host_available_memory()
    if avail is not None and nbytes > 0.8 * avail:
        raise MemoryError(f"the {what} needs {nbytes / 2**30:.1f} GiB of host memory but only "
                          f"{avail / 2**30:.1f} GiB is available; reduce the number of sinks, "
                          f"directions or elements, or split the model")


__all__ = ["set_memory_limit", "memory_limit", "plan", "MemoryPlan", "release", "parse_bytes",
           "host_available_memory", "gpu_available_memory", "is_out_of_memory", "run_chunked",
           "ENV_VAR"]
