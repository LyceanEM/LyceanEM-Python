"""
LyceanEM 0.1 time-domain model (temporary: removed in 0.3).

A wrapper over :func:`lyceanem.time_domain.scattering` that keeps 0.1 scripts
running; see :mod:`lyceanem.legacy` and :doc:`/migration`. 0.2 computes the
waveforms by frequency sweep and inverse FFT [Oppenheim & Schafer], where
0.1 delayed the excitation along every ray, so the record is periodic: make
``num_samples`` long enough for the longest delay plus the excitation.
"""
from __future__ import annotations

import numpy as np

from .. import legacy as L
from .. import time_domain as TD
from ..errors import InputError
from ..excitation import PerPoint
from .frequency_domain import _setup


@L.deprecated("lyceanem.time_domain.scattering(antenna, sinks, excitation=..., signal=..., "
              "sample_rate=...)")
def calculate_scattering(aperture_coords, sink_coords, excitation_function, antenna_solid,
                         desired_E_axis, scatter_points=None, wavelength=1.0, scattering=0,
                         elements=False, sampling_freq=1e9, los=False, num_samples=10000,
                         antenna_axes=None, project_vectors=True, alpha=0.0, beta=None):
    """Time-domain field at the sinks for an aperture driven by a waveform.

    Parameters
    ----------
    aperture_coords, sink_coords : meshio.Mesh
        Source points (``Normals`` and ``Area`` point data) and observer points.
    excitation_function : (n,) real array
        The waveform driving the aperture, sampled at ``sampling_freq``.
    antenna_solid, scatter_points, scattering :
        as :func:`lyceanem.models.frequency_domain.calculate_scattering`.
    desired_E_axis : (3,) or (N, 3)
        The aperture field at unit waveform amplitude. With
        ``project_vectors`` (the default here, as in 0.1) it is read in each
        point's local (u, v, n) frame.
    wavelength : metres; sets the medium together with ``alpha`` and ``beta``
    elements : keep sources and sinks apart instead of summing them
    sampling_freq : Hz
    los : include the direct path. The default is False, as in 0.1: with
        ``scattering=0`` that leaves nothing to compute.
    num_samples : length of the record; the waveform is zero-padded to it

    Returns
    -------
    Ex, Ey, Ez : float arrays
        (num_samples,), summed over sources and sinks as 0.1 did; or
        (sources, sinks, num_samples) with ``elements``, which runs the
        model once per source point.
    WakeTimes : float
        The shortest geometric delay from a source to a sink in seconds,
        directly or by way of one scatter sample, without testing for
        blockage.
    """
    signal = np.asarray(excitation_function, float).reshape(-1)
    n = int(num_samples)
    if len(signal) > n:
        raise InputError(f"the excitation has {len(signal)} samples but num_samples is {n}")
    sinks = L.to_point_set(sink_coords, role="sinks")
    antenna, aperture, fields, kw = _setup(aperture_coords, antenna_solid, desired_E_axis,
                                           scatter_points, wavelength, scattering, los,
                                           project_vectors, antenna_axes, alpha, beta)
    for key in ("wavelength", "frequency"):
        kw.pop(key, None)
    solver = L.solver()

    def run(e_field):
        return TD.scattering(antenna, sinks, excitation=PerPoint(e_field), signal=signal,
                             sample_rate=float(sampling_freq), num_samples=n, solver=solver,
                             **kw).e

    wake = L.wake_time(aperture, sinks, kw["environment"], kw["scattering"],
                       kw["line_of_sight"], kw["medium"].phase_velocity)
    if not elements:
        e = run(fields).sum(axis=0)                          # (num_samples, 3)
        return e[:, 0], e[:, 1], e[:, 2], wake
    e = np.zeros((len(aperture), len(sinks), n, 3))
    for i in range(len(aperture)):
        one = np.zeros_like(fields)
        one[i] = fields[i]
        e[i] = run(one)
    return e[..., 0], e[..., 1], e[..., 2], wake


__all__ = ["calculate_scattering"]
