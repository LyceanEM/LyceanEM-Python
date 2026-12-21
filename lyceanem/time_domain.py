"""
Time-domain fields by frequency sweep and inverse FFT.

Under exp(+j w t) every frequency is an independent time-harmonic solution,
so a real excitation waveform s(t) produces fields

    e(t) = IFFT[ H(f) S(f) ],

with S the spectrum of s and H the transfer function from the aperture to
each sink [AEE §1.4; Oppenheim & Schafer]. LyceanEM computes H at every FFT
bin in the band in one sweep: geometry and visibility are traced once and
shared by every frequency, and only the propagation constants change per
batch (``core.physics.MediumSweep``). A dispersive medium
(:mod:`lyceanem.media`) or a conducting one has its own propagation
constant and wave impedance at every bin.

The record is periodic (circular convolution): make ``num_samples`` long
enough that every path delay plus the waveform fits, or the late arrivals
wrap round to the start.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from .core import kernels as K
from .core import physics as P
from .engines import EngineName, Precision
from .errors import InputError, NotSupportedError
from .excitation import Excitation
from .materials import Physics
from .primitives import PointSet
from .results import TimeSeries
from .scene import FREE_SPACE, Antenna, Environment, Medium
from . import memory as M
from .memory import check_result_size
from .solver import (Solver, _Context, _as_antenna, _check_scattering, _check_sinks, _source_centre,
                     aperture_currents)


def scattering(sources: Antenna | PointSet, sinks: PointSet, *, excitation: Excitation,
               signal: Sequence[float], sample_rate: float,
               environment: Optional[Environment] = None, scattering: int = 0,
               line_of_sight: bool = True, medium: Medium = FREE_SPACE,
               num_samples: Optional[int] = None, band: Optional[tuple[float, float]] = None,
               physics: Optional[Physics] = None,
               solver: Optional[Solver] = None, engine: EngineName = "auto",
               precision: Optional[Precision] = None,
               memory_limit: M.MemoryLimit = None) -> TimeSeries:
    """Real-valued E(t) at the sinks for an aperture driven by a waveform.

    Parameters
    ----------
    sources, sinks, excitation, environment, scattering, line_of_sight, medium :
        as :func:`lyceanem.scattering`. The excitation is resolved at every
        frequency, so :class:`~lyceanem.excitation.Steered` steers with true
        time delay.
    signal : (n,) real waveform. The aperture field is ``signal(t)`` times the
        excitation's field, so a unit-amplitude sinusoid carries the
        excitation's ``power``.
    sample_rate : Hz
    num_samples : length of the record (default ``len(signal)``); the signal
        is zero-padded to it.
    band : (f_low, f_high) Hz to model; default every positive-frequency bin
        where the signal spectrum exceeds 1e-6 of its peak.
    physics : :class:`~lyceanem.Physics`, optional. ``Physics(edges=True)`` adds
        the fringe field of the scatterers' edges at every frequency (the
        edge samples are spaced for the highest one);
        ``Physics(creeping=True)`` the Fock currents of smooth convex PEC
        parts, with one surface-ray trace per frequency. Default physical
        optics only.
    solver : reuse a :class:`~lyceanem.Solver` (and its cached scenes and
        memory limit); otherwise a one-off solver is made and released.
    memory_limit : working-memory budget for a one-off solver (see
        :mod:`lyceanem.memory`). Frequencies and sinks are chunked to fit.

    Returns
    -------
    TimeSeries
        ``e`` of shape (n_sink, num_samples, 3) in V/m.
    """
    s = np.asarray(signal, float).reshape(-1)
    n = len(s) if num_samples is None else int(num_samples)
    if n < len(s):
        raise InputError("num_samples must be at least len(signal)")
    if not sample_rate > 0:
        raise InputError("sample_rate must be positive")
    antenna = _as_antenna(sources)
    _check_sinks(sinks)
    own = solver is None
    solver = solver or Solver(engine, precision, memory_limit=memory_limit)
    try:
        return _run(solver, antenna, sinks, excitation, s, n, sample_rate, environment,
                    scattering, line_of_sight, medium, band, physics)
    finally:
        if own:
            solver.release()


def _run(solver, antenna, sinks, excitation, s, n, sample_rate, environment, scattering,
         line_of_sight, medium, band, physics=None) -> TimeSeries:
    """The sweep, in frequency chunks and sink chunks sized by the solver's memory plan."""
    xp = solver.xp
    sc = _check_scattering(scattering, solver.engine)
    ph = solver._physics(physics)

    S = np.fft.rfft(s, n)
    f_all = np.fft.rfftfreq(n, 1.0 / sample_rate)
    if band is None:
        keep = (f_all > 0) & (np.abs(S) > 1e-6 * np.abs(S).max())
    else:
        keep = (f_all >= band[0]) & (f_all <= band[1]) & (f_all > 0)
    bins = np.flatnonzero(keep)
    if bins.size == 0:
        raise InputError("no frequency bins to model: check band and signal")
    freqs = f_all[bins]
    n_sink = len(sinks)
    check_result_size(n_sink * (len(freqs) * 3 * 16 + n * 3 * 8), "time-domain result")

    with solver._running() as plan:
        # geometry once, at the top frequency (only the currents depend on frequency)
        f_top = float(freqs.max())
        eta = complex(medium.wave_impedance(f_top))
        lam_top = float(medium.wavelength(f_top))
        geo = solver._geometry(antenna, excitation, environment, sc, lam_top, eta)
        ap = geo.aperture
        scene = solver._scene(geo.occluder_keys, geo.occluders)
        if not np.array_equal(sinks.origin, ap.origin) and scene is not None:
            raise NotSupportedError("sources and sinks in different frames need free space")
        src = K.SampleSet(xp, ap.positions, ap.normals, ap.areas, len(ap), facing=True,
                          origin=ap.origin, block=solver._block(ap, f_top))
        n_scat = sum(len(x.mesh) for x in geo.surfaces) if sc else 0
        # every hop's geometry is shared by all frequency chunks, so visibility masks pay off
        ctx = _Context(solver, plan, scene, geo.surfaces if sc else [], f_top, physics=ph,
                       wavelength=lam_top, occluders=geo.occluders)
        step = solver._batch_step(plan, len(freqs), n_sink, n_scat, ctx.n_edge)
        ctx.repeats = -(-len(freqs) // step)
        H_f = np.zeros((len(freqs), n_sink, 3), complex)

        def run(c0, c1):
            H_f[c0:c1] = 0
            fc = freqs[c0:c1]
            nb = len(fc)
            # the medium at every frequency of the chunk: gamma and eta per batch, so a
            # dispersive or conducting medium is exact bin by bin [AEE §1.4, §4.3]
            med = P.MediumSweep(xp, fc, eps_r=np.asarray(medium.eps_r(fc), complex),
                                mu_r=np.asarray(medium.mu_r(fc), complex))
            Js, Ms, centres = [], [], []
            for b, f in enumerate(fc):                 # currents per frequency (b * N + i)
                eta_f = complex(med.eta_h[b])
                E = np.asarray(excitation.resolve(ap, wavelength=float(medium.wavelength(f)),
                                                  radiator=antenna.radiator, eta=eta_f), complex)
                J, Mc = aperture_currents(E, ap, antenna.radiator, eta_f)
                Js.append(J)
                Ms.append(Mc)
                if ctx.creep is not None:
                    centres.append(_source_centre(ap.positions, ap.areas, J, Mc, eta_f))
            J = None if Js[0] is None else K.upload_currents(xp, np.concatenate(Js))
            Mc = None if Ms[0] is None else K.upload_currents(xp, np.concatenate(Ms))
            del Js, Ms
            out = H_f[c0:c1]
            if line_of_sight:
                solver._to_points(ctx, src, J, Mc, nb, med, sinks, out, None, 0, ctx.repeats, "ap",
                                  scene=ctx.los_scene)
            if sc and ctx.n_scat:
                Jt, Mt, Jc = solver._scattered(ctx, src, J, Mc, nb, med, sc, ctx.repeats, "ap",
                                               np.array(centres))
                solver._to_points(ctx, ctx.scat_src, Jt, Mt, nb, med, sinks, out, None, 0,
                                  ctx.repeats, "scat")
                if Jc is not None:                     # one surface-ray trace per frequency
                    solver._to_points(ctx, ctx.creep.samples, Jc, None, nb, med, sinks, out, None, 0,
                                      ctx.repeats, "creep", scene=ctx.creep.scene)
                if ctx.n_edge:
                    inc = solver._edge_incidence(ctx, src, J, Mc, nb, med, ctx.repeats, "ap")
                    solver._edges_to_points(ctx, inc, nb, med, sinks, out, None, 0)

        M.run_chunked(len(freqs), step, run, xp, what="frequencies", on_oom=ctx.drop_caches)

    # spectrum times transfer function, inverse FFT, a chunk of sinks at a time
    e_t = np.empty((n_sink, n, 3))
    per = max(1, int(plan.limit // 4 // max(1, len(f_all) * 3 * 16)))
    Sb = S[bins][:, None]
    for k0 in range(0, n_sink, per):
        k1 = min(n_sink, k0 + per)
        spec = np.zeros((k1 - k0, len(f_all), 3), complex)
        spec[:, bins, :] = np.transpose(H_f[:, k0:k1], (1, 0, 2)) * Sb[None]
        e_t[k0:k1] = np.fft.irfft(spec, n, axis=1)
    return TimeSeries(sinks, e_t, float(sample_rate), freqs)


__all__ = ["scattering"]
