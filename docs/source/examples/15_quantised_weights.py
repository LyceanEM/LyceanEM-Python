"""
Quantised Weights: Keeping a Null with a Few Bits
=================================================

A real surface cannot set any reflection it likes. A digital metasurface has
a few phase states per cell, often over less than a full circle, and
sometimes two or three amplitude levels. Rounding every cell of an ideal
design to its nearest state (:func:`lyceanem.select_metatoms`) keeps the
main beam, but the rounding errors of the cells add up in the sidelobes and
fill in any null the design placed.

:func:`lyceanem.optimise_quantised_weights` chooses the states together. The
field at the targets is a sum of one term per cell, so every state of a cell
can be tried exactly, and a change is kept only when the pattern gets closer
to the ideal one. The allowed states are given as a library of weights, or as
a phase range, an amplitude range and a quantisation level. What the pattern
should be is given by the design's own targets, by lists of target peaks and
nulls with an importance weight each, or by a full target map.
"""
import numpy as np

import lyceanem as lem
from lyceanem import holography as HG

# sphinx_gallery_thumbnail_number = 1

frequency = 10e9
wavelength = lem.C0 / frequency

# %%
# The ideal design: a beam and a null
# -----------------------------------
# A 6 x 6 wavelength plate lit from broadside, a beam 30 degrees off
# broadside, and a null on the largest sidelobe of the plain hologram
# (``method="least_squares"``). These weights are continuous in phase.

plate = lem.mesh.plate(6 * wavelength, 6 * wavelength, spacing=wavelength / 6)
cells = HG.unit_cells(plate, wavelength / 3)
wave = lem.PlaneWave((0.0, 90.0), "V")
el = np.arange(0.0, 90.01, 0.5)
cut = lem.SphericalGrid(np.array([0.0]), el)


def level_db(design, reference=None):
    """Pattern in the x-z plane, dB relative to ``reference`` (default its own peak)."""
    i = np.maximum(design.scattered_pattern(cut).intensity()[:, 0], 1e-30)
    return 10 * np.log10(i / (i.max() if reference is None else reference))


hologram = lem.holographic_beamforming(plate, wave, HG.Beam((0.0, 60.0)), frequency=frequency)
h = level_db(hologram)
lobes = [i for i in range(1, len(el) - 1) if h[i] > h[i - 1] and h[i] > h[i + 1] and abs(el[i] - 60) > 5]
null_el = float(el[max(lobes, key=lambda i: h[i])])
ideal = lem.holographic_beamforming(plate, wave, [HG.Beam((0.0, 60.0)), HG.Null((0.0, null_el))],
                                    frequency=frequency, method="least_squares")
peak = ideal.scattered_pattern(cut).intensity().max()
i_null = int(np.argmin(np.abs(el - null_el)))
print(f"largest sidelobe of the hologram: {h[i_null]:.1f} dB at {90 - null_el:.1f} degrees from broadside; "
      f"with the null: {level_db(ideal, peak)[i_null]:.1f} dB")

# %%
# Rounded and optimised, for one to three bits
# --------------------------------------------
# ``bits=b`` asks for 2**b phase states around the full circle at unit
# amplitude. The search starts from the rounded layout and can only improve
# on it. ``info`` records the objective before and after: 0 would mean "as
# good as the ideal design at its targets".

lines = {"Ideal (continuous)": level_db(ideal, peak)}
for bits in (1, 2, 3):
    library = lem.MetatomLibrary.quantised(bits=bits)
    rounded = ideal.select(library, cells=cells)
    optimised = lem.optimise_quantised_weights(ideal, bits=bits, cells=cells)
    r, o = level_db(rounded, peak), level_db(optimised, peak)
    info = optimised.info
    print(f"{bits}-bit: null {r[i_null] - r.max():6.1f} dB rounded, {o[i_null] - o.max():6.1f} dB optimised "
          f"(below the beam); beam {r.max():+.2f} and {o.max():+.2f} dB on the ideal; objective "
          f"{info['start']:.4f} -> {info['objective']:.4f} in {info['sweeps']} sweeps, {info['changes']} changes")
    if bits == 2:
        lines["2-bit, rounded"], lines["2-bit, optimised"] = r, o

lem.plotting.line_chart(90 - el[::-1], {k: np.maximum(v[::-1], -60) for k, v in lines.items()},
                        points={"Null": ([90 - null_el], [-60.0])},
                        x_label="Angle from broadside in the x-z plane (deg)",
                        y_label="Level relative to the ideal beam (dB)", y_range=(-60, 0),
                        styles={"Ideal (continuous)": "--"}, colors={"Ideal (continuous)": "black"},
                        title="Beam at 30 degrees with a null: 2-bit states").show()

# %%
# Target peaks and nulls, with importance weights
# -----------------------------------------------
# The targets can also be given directly, as ``(azimuth, elevation)`` or
# ``(azimuth, elevation, weight)``. Here the plain hologram (no null in its
# design) gets two nulls. A null's weight says what power left there costs:
# with weight 1, a null at the level of the beam costs as much as losing the
# beam; with weight 1000, a null 30 dB down already does. The heavier null
# is driven deeper, and the beam pays a little for it.

second_null = (180.0, 60.0)                               # the mirror direction of the beam
check = hologram.operator([(0.0, 60.0), (0.0, null_el), second_null])


def at_targets(layout):
    """Power at the beam and the two nulls, dB relative to the ideal hologram's beam."""
    f = check.field(np.einsum("nab,nb->na", layout.reflection, hologram.incident))
    ideal_f = check.field(np.array(hologram.target))
    p = np.abs(f[0]) ** 2 + np.abs(f[1]) ** 2
    return 10 * np.log10(np.maximum(p, 1e-30) / (np.abs(ideal_f[0][0]) ** 2 + np.abs(ideal_f[1][0]) ** 2))


b, n1, n2 = at_targets(hologram.select(lem.MetatomLibrary.quantised(bits=2), cells=cells))
print(f"2-bit, rounded:                 beam {b:+.2f} dB, nulls {n1 - b:6.1f} and {n2 - b:6.1f} dB below it")
for w1, w2 in ((1, 1), (1000, 1), (1000, 1000)):
    layout = lem.optimise_quantised_weights(hologram, bits=2, cells=cells,
                                            nulls=[(0.0, null_el, w1), (*second_null, w2)])
    b, n1, n2 = at_targets(layout)
    print(f"2-bit, null weights {w1:4d} and {w2:4d}: beam {b:+.2f} dB, "
          f"nulls {n1 - b:6.1f} and {n2 - b:6.1f} dB below it")

# %%
# Peaks work the same way. Two beams are asked of a surface designed for
# both; each is asked for an equal share of the power, and the weights say
# which one to favour where the states cannot serve both. ``info`` reports
# every peak against its share.

two_beams = [HG.Beam((0.0, 60.0)), HG.Beam((180.0, 50.0))]
split = lem.holographic_beamforming(plate, wave, two_beams, frequency=frequency)
for w1, w2 in ((1, 1), (10, 1), (1, 10)):
    layout = lem.optimise_quantised_weights(split, bits=2, cells=cells,
                                            peaks=[(0.0, 60.0, w1), (180.0, 50.0, w2)])
    levels = layout.info["peak_levels_db"]
    print(f"peak weights {w1:2d} and {w2:2d}: {levels[0]:+.2f} and {levels[1]:+.2f} dB against an equal share")

# %%
# A restricted phase range with amplitude levels
# ----------------------------------------------
# Resonant cells rarely cover the full circle. Here the states span 270
# degrees in four steps, at amplitudes 0.5 and 1: eight states. Rounding
# measures how close each cell is to the ideal up to a common scale, and
# settles on the weak states, 6 dB down. The search works on the pattern
# itself and takes the strong ones.

states = dict(phase_range_deg=(0.0, 270.0), amplitude_range=(0.5, 1.0), bits=2, amplitude_levels=2)
library = lem.MetatomLibrary.quantised((0.0, 270.0), (0.5, 1.0), bits=2, amplitude_levels=2)
print("states:", ", ".join(library.names))
rounded = ideal.select(library, cells=cells)
optimised = lem.optimise_quantised_weights(ideal, cells=cells, **states)
for name, layout in (("rounded", rounded), ("optimised", optimised)):
    p = level_db(layout, peak)
    print(f"{name:9s}: beam {p.max():+.2f} dB on the ideal, null {p[i_null] - p.max():6.1f} dB below the beam, "
          f"cells per state {np.round(layout.counts / (len(plate) / (cells.max() + 1))).astype(int).tolist()}")

# %%
# A library of measured states, and the sidelobes as the objective
# ----------------------------------------------------------------
# The states can be any library: here five weights whose amplitude falls
# near resonance, as measured cells do. The objective can be any function of
# the fields of a :class:`~lyceanem.holography.ScatteringOperator`: here the
# strongest level outside the main lobe over the whole cut, relative to the
# beam, instead of one null. Sample the directions finely: the search will
# use any gap between them. The objective covers this cut only, so levels
# elsewhere on the sphere are free to rise; use ``grid=`` for a region.

measured = np.array([0.95, 0.80, 0.62, 0.80, 0.95]) * np.exp(1j * np.radians([-140.0, -75.0, 0.0, 75.0, 140.0]))
operator = ideal.operator(np.column_stack([np.zeros_like(el), el]), cells=cells)
beam = int(np.argmin(np.abs(el - 60.0)))
outside = np.abs(el - 60.0) > 12.0


def peak_sidelobe(fields):
    """Strongest power outside the main lobe over the power in the beam."""
    power = np.sum(np.abs(fields) ** 2, axis=-1)
    return np.max(power[..., outside], axis=-1) / power[..., beam]


rounded = ideal.select(lem.MetatomLibrary(measured), cells=cells)
low_sidelobe = lem.optimise_quantised_weights(ideal, measured, objective=peak_sidelobe, operator=operator)
info = low_sidelobe.info
print(f"peak sidelobe from the operator: {10 * np.log10(info['start']):.1f} dB rounded, "
      f"{10 * np.log10(info['objective']):.1f} dB optimised, in {info['sweeps']} sweeps")
curves = {"Rounded": level_db(rounded), "Optimised for sidelobes": level_db(low_sidelobe)}
for name, p in curves.items():
    print(f"{name:24s} peak sidelobe from the engine's pattern {p[outside].max() - p[beam]:6.1f} dB")
lem.plotting.line_chart(90 - el[::-1], {k: np.maximum(v[::-1], -50) for k, v in curves.items()},
                        x_label="Angle from broadside in the x-z plane (deg)", y_label="Relative level (dB)",
                        y_range=(-50, 0), title="Five measured states: rounded and optimised for sidelobes").show()

# %%
# A full target map
# -----------------
# The whole pattern can be the target: a map of the wanted level in dB over
# a grid of directions (or a :class:`~lyceanem.FarfieldPattern`). Only its
# shape counts. Here the map is a main lobe at the beam and -30 dB everywhere
# else on the hemisphere, so the search trades a little of the beam for lower
# sidelobes in every direction, not only in one cut. ``pattern_weight`` would
# stress parts of the map. A map costs more than a few targets (two rows per
# direction), so its grid is kept as coarse as the lobes allow.

grid = lem.SphericalGrid(np.arange(-180.0, 180.1, 15.0), np.arange(0.0, 90.1, 5.0))
away = np.degrees(np.arccos(np.clip(grid.directions() @ lem.excitation.direction_vector((0.0, 60.0)), -1, 1)))
target_db = np.maximum(-12.0 * (away / 9.0) ** 2, -30.0)
library = lem.MetatomLibrary.quantised(bits=2)
rounded = hologram.select(library, cells=cells)
mapped = lem.optimise_quantised_weights(hologram, library, cells=cells, pattern=(grid, target_db))
info = mapped.info
print(f"{grid.size} directions: objective {info['start']:.3f} -> {info['objective']:.3f} in {info['sweeps']} sweeps; "
      f"RMS difference from the map {info['pattern_rms_error_db']:.1f} dB")
shown = {}
ideal_peak = hologram.scattered_pattern(grid).intensity().max()
for name, layout in (("Ideal (continuous)", hologram), ("2-bit, rounded", rounded),
                     ("2-bit, matched to the map", mapped)):
    i = layout.scattered_pattern(grid).intensity()
    shown[name] = 10 * np.log10(np.maximum(i, 1e-30) / i.max())
    print(f"{name:26s} strongest sidelobe on the grid {shown[name][away > 14].max():6.1f} dB, "
          f"beam {10 * np.log10(i.max() / ideal_peak):+.2f} dB on the ideal")
lem.plotting.plot_map(grid.az_deg, grid.el_deg, target_db, x_label="Azimuth (deg)", y_label="Elevation (deg)",
                      scalar_label="dB", clim=(-40, 0), title="Target map").show()
lem.plotting.plot_map(grid.az_deg, grid.el_deg, np.maximum(shown["2-bit, matched to the map"], -40),
                      x_label="Azimuth (deg)", y_label="Elevation (deg)", scalar_label="dB", clim=(-40, 0),
                      title="2-bit states matched to the map").show()
