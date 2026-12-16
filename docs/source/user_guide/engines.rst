Engines and performance
=======================

Engines
-------

One set of kernels, written once, runs on two engines:

``"drjit"``
    `Dr.Jit <https://github.com/mitsuba-renderer/drjit>`_ with Mitsuba 3
    ray tracing [Jakob et al. 2022]. CUDA with OptiX ray tracing on NVIDIA
    GPUs (RT cores where present), Metal on Apple Silicon, LLVM with Embree
    on any CPU [Parker et al. 2010; Wald et al. 2014]. Each hop (visibility,
    propagation, surface operator, reduction) compiles into one kernel, and
    data stay on the device between hops. Single precision.
``"numpy"``
    The same kernels evaluated with NumPy, double precision by default. The
    accuracy reference, and the fallback when Dr.Jit is not installed. Rays
    use a bounding-volume hierarchy over Morton-ordered triangles
    [Karras 2012] with exact Moller-Trumbore tests. Good for the examples
    and small models; large models want Dr.Jit.

``engine="auto"`` (the default everywhere) picks Dr.Jit when it imports and
NumPy otherwise. Setting the environment variable ``LYCEANEM_ENGINE`` to
``numpy`` or ``drjit`` overrides that choice for every model left on
``"auto"``, without editing the script. ``precision="double"`` selects NumPy in float64;
``engine="numpy", precision="single"`` emulates the GPU's float32 on the CPU,
useful to check single-precision effects.

.. code-block:: python

   lem.get_engine("auto")          # Engine(drjit, single, cuda_ad_rgb) on a GPU machine
   lem.available_engines()
   solver = lem.Solver(engine="numpy", precision="double")

Every engine applies the same occlusion rule (a triangle blocks from both
sides) and supports three scattering orders.

How the work scales
-------------------

A model's cost is the number of (source, observer) pairs in each hop:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Model
     - Pairs
   * - Far field, ``scattering=0``
     - aperture points x directions
   * - Fields at points
     - aperture points x sinks
   * - ``scattering=1``
     - aperture x samples + samples x observers
   * - each further order
     - samples x samples (visibility traced once)
   * - Element patterns, coupling
     - as above; the elements are batches sharing the ray work where the
       geometry allows
   * - Time domain
     - pairs x frequencies; rays traced once for all frequencies

The NumPy engine evaluates a few million pairs per second on one core, ray
tests included; the examples are sized for it. Dr.Jit runs every pair as
its own GPU lane, so the same models run orders of magnitude faster, and
models with :math:`10^9` pairs and more become routine.

Memory
------

Every model is chunked so that no launch needs more than a memory budget,
and it gives its working memory back when it returns.

.. code-block:: python

   lem.farfield(..., memory_limit="8GB")             # one model
   solver = lem.Solver(memory_limit="16GB")          # every model on this solver
   lem.set_memory_limit("4GB")                       # the whole process
   # or: export LYCEANEM_MEMORY_LIMIT=8GB

Without a limit, the budget is half the memory available to the process.
On the host that respects cgroup and Slurm limits, so a cluster job plans
within its own allocation. On an NVIDIA GPU it uses NVML's free memory when
``pynvml`` is installed, else 4 GiB.

How the budget is used
~~~~~~~~~~~~~~~~~~~~~~

Half of it goes to kernel lanes: a lane is one (batch, output, source split)
work item, costing about 1.0 kB on NumPy in float64 (measured), 0.55 kB in
float32, and an estimated 256 B on Dr.Jit. The rest holds visibility masks,
induced surface currents and long-path tables. From this the model chooses:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Chunked over
     - When
   * - Sinks, directions, looks
     - Always, so a million observers need no more memory than a thousand.
   * - Scatter samples
     - Each bounce order fills the induced currents one chunk of samples at
       a time; the currents pass through host memory between orders.
   * - Elements, frequencies
     - Element patterns, coupling and time-domain sweeps run as many
       batches per launch as fit, sharing ray work where geometry allows.
   * - Visibility masks
     - Kept only when they save ray passes (bounce orders, frequency
       chunks, batch tiles) and only while they fit their share.

If a launch still runs out of memory, the chunk is halved and retried,
with a :class:`~lyceanem.errors.LyceanEMWarning`; at a single output it
raises :class:`~lyceanem.errors.DeviceMemoryError`. A result too large for
host memory (a huge coupling matrix, say) fails at the start with a
``MemoryError`` naming its size. On Linux an over-committing process can be
killed without an exception, so on shared nodes keep the limit honest
rather than relying on retries.

As a check, three million sinks from a 64-point aperture on the NumPy
engine peaked at 1.0 GiB of memory with the default budget, 0.69 GiB with
``memory_limit="500MB"``, and 3.1 GiB before chunking, with identical
fields.

Freeing memory
~~~~~~~~~~~~~~

Each model frees its transient memory when it returns. A
:class:`~lyceanem.Solver` keeps its ray-tracing structures for the next
call until you release it:

.. code-block:: python

   with lem.Solver() as solver:          # everything is released on exit
       ...
   solver.release()                       # or explicitly
   lem.release_memory()                   # every engine in the process

On Dr.Jit, releasing also returns the allocator's cached blocks to the
driver (``drjit.flush_malloc_cache``), so other processes see the memory as
free.

Single precision
----------------

The GPU computes in float32. Phase is accurate because every kernel works
with distances measured from nearby origins: within a scene, coordinates
are a few kilometres at most; between frames, the path is float64 and only
offsets are float32 (:doc:`long_paths`). Sums over many sources are split
into partial sums, which bounds rounding error [Higham ch. 4]. The test
suite compares float32 and float64 results on every model.
