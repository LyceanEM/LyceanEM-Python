"""
Beamforming: weights for element patterns, and beam maps over a grid.

All functions work on :class:`~lyceanem.ElementPatterns`, so one model run
(:func:`lyceanem.element_farfields`) serves any number of beams [AT §6.2;
Mailloux 2017].

Holographic beamforming of passive surfaces (reflectarrays, metasurfaces)
is :func:`holographic_beamforming`, :func:`select_metatoms` and
:func:`optimise_quantised_weights`, from :mod:`lyceanem.holography`.
"""
from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np

from .errors import InputError
from .excitation import direction_vector
from .holography import holographic_beamforming, optimise_quantised_weights, select_metatoms
from .results import DirectivityMap, ElementPatterns

_METHODS = ("wavefront", "egc_theta", "egc_phi")


def wavefront_weights(positions: np.ndarray, direction_deg: Sequence[float], *,
                      wavelength: float) -> np.ndarray:
    """Phase-only weights w_i = exp(-j k s . r_i) that steer a beam to (azimuth, elevation).

    True-time-delay (wavefront) steering: contributions from every element
    arrive in phase along s in the far field, F(s) = sum_i w_i F_i(s)
    exp(jk s.r_i) [AT §6.3; Mailloux 2017]. Ignores the element patterns, so
    on a conformal array it is not the best choice in every direction (see
    :func:`~lyceanem.beamforming.egc_weights`).
    """
    p = np.asarray(positions, float).reshape(-1, 3)
    s = direction_vector(direction_deg)
    return np.exp(-1j * 2 * np.pi / wavelength * (p @ s))


def _nearest(grid, direction_deg) -> tuple[int, int]:
    az, el = (float(x) for x in direction_deg)
    i = int(np.argmin(np.abs(grid.el_deg - el)))
    d = (grid.az_deg - az + 180) % 360 - 180
    return i, int(np.argmin(np.abs(d)))


def egc_weights(elements: ElementPatterns, direction_deg: Sequence[float], *,
                component: str = "theta") -> np.ndarray:
    """Equal-gain-combining weights: unit amplitude, the conjugate phase of each element there.

    w_i = exp(-j arg E_c,i(d)) for component c ('theta' or 'phi') at the grid
    point nearest d. Every element then adds in phase in that component, so
    the embedded element patterns, shadowing and scattering included, set
    the steering [Brennan 1959 (equal-gain combining); Mailloux 2017].
    """
    if component not in ("theta", "phi"):
        raise InputError("component must be 'theta' or 'phi'")
    i, j = _nearest(elements.grid, direction_deg)
    e = (elements.e_theta if component == "theta" else elements.e_phi)[:, i, j]
    return np.exp(-1j * np.angle(e))


def maximum_directivity_map(elements: ElementPatterns, *,
                            methods: Iterable[str] = _METHODS) -> DirectivityMap:
    """For every direction of the elements' grid, the best directivity any listed method reaches there.

    For each command direction d and each method (``"wavefront"``,
    ``"egc_theta"``, ``"egc_phi"``), the weights w(d) are formed and the
    directivity of the resulting beam *in direction d* is::

        D_c(d) = 4 pi U_c(d) / P_rad = 4 pi |sum_i w_i E_c,i(d)|^2 / (2 Re(eta) w^H C w),

    with C the Gram matrix of the element patterns (``ElementPatterns.gram``),
    so P_rad = w^H C w without forming any beam [AT ch. 2]. The map keeps the
    largest value over methods, per component. Replaces LyceanEM 0.1's
    ``MaximumDirectivityMap``, which formed every beam on the full grid.

    Needs a full-sphere grid, so P_rad is the total radiated power.
    """
    methods = tuple(methods)
    bad = [m for m in methods if m not in _METHODS]
    if bad or not methods:
        raise InputError(f"methods must be drawn from {_METHODS}; got {methods}")
    if not elements.grid.is_full_sphere:
        raise InputError("maximum_directivity_map needs element patterns on a full-sphere grid")
    g = elements.grid
    n_e = len(elements)
    Et = elements.e_theta.reshape(n_e, -1)               # (n_e, n_dir)
    Ep = elements.e_phi.reshape(n_e, -1)
    C = elements.gram()
    re_eta2 = 2 * np.real(elements.eta)
    k = 2 * np.pi * elements.frequency / 299792458.0
    dirs = g.directions().reshape(-1, 3)
    best = {c: np.zeros(g.size) for c in ("theta", "phi", "total")}
    for m in methods:
        if m == "wavefront":
            W = np.exp(-1j * k * (dirs @ elements.positions.T))          # (n_dir, n_e)
        elif m == "egc_theta":
            W = np.exp(-1j * np.angle(Et.T))
        else:
            W = np.exp(-1j * np.angle(Ep.T))
        P = np.real(np.einsum("di,ij,dj->d", np.conj(W), C, W))
        Ut = np.abs(np.einsum("di,id->d", W, Et)) ** 2 / re_eta2
        Up = np.abs(np.einsum("di,id->d", W, Ep)) ** 2 / re_eta2
        for c, U in (("theta", Ut), ("phi", Up), ("total", Ut + Up)):
            best[c] = np.maximum(best[c], 4 * np.pi * U / np.maximum(P, 1e-300))
    shape = g.shape
    return DirectivityMap(g, best["theta"].reshape(shape), best["phi"].reshape(shape),
                          best["total"].reshape(shape))


__all__ = ["wavefront_weights", "egc_weights", "maximum_directivity_map", "holographic_beamforming",
           "select_metatoms", "optimise_quantised_weights"]
