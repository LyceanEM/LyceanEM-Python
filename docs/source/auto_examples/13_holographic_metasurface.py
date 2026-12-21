"""
Holographic Beamforming: a Metasurface that Sends the Specular Return Elsewhere
===============================================================================

A metal plate seen face-on is one of the brightest radar targets there is:
all of its reflection goes straight back. A metasurface can send that
energy somewhere harmless instead. Each unit cell reflects with its own
phase, so the plate acts as a passive phased aperture
(:mod:`lyceanem.holography`). This example works through the three steps:

1. :func:`lyceanem.holographic_beamforming`: the reflection each triangle
   needs, from the incident (reference) wave and the wanted (object) wave
   [Gabor 1948; Fong et al. 2010].
2. :func:`lyceanem.select_metatoms`: the nearest atom of a library on each
   unit cell, here ideal 1-, 2- and 3-bit phase states [Cui et al. 2014].
3. ``layout.surface()``: the realised design as a
   :class:`~lyceanem.Surface` with one equivalent tensor impedance per
   triangle, so every scattering model (here
   :func:`~lyceanem.multistatic_rcs` and :func:`~lyceanem.monostatic_rcs`)
   can be run on it.

A last section feeds a reflectarray from a horn-like aperture instead of a
plane wave.
"""
import numpy as np
import pyvista as pv

import lyceanem as lem
from lyceanem import holography as HG

frequency = 10e9
wavelength = lem.C0 / frequency

# %%
# The required reflection
# -----------------------
# An 8 x 8 wavelength plate in z = 0 faces a radar at broadside. The
# object wave is a beam 40 degrees off broadside in the x-z plane. With
# phase-only weights (the default) every triangle reflects everything,
# with phase exp(-jk sin(40) x): a uniform phase gradient [Huang & Encinar 2008].

plate = lem.mesh.plate(8 * wavelength, 8 * wavelength, spacing=wavelength / 6)
radar = lem.PlaneWave((0.0, 90.0), "V")
profile = lem.holographic_beamforming(plate, radar, HG.Beam((0.0, 50.0)), frequency=frequency)
print(profile)

# %%
# Metatoms
# --------
# Ideal b-bit libraries have 2**b equally spaced phase states. The triangles
# are grouped into unit cells a third of a wavelength across
# (:func:`~lyceanem.holography.unit_cells`), so each cell holds one atom.
# ``fidelity`` is the share of the reflected power that stays in the
# intended hologram. With an atom per triangle it approaches the ideal
# quantisation figure sinc^2(pi / 2^b): 0.405, 0.811 and 0.950 [Mailloux
# 2017]. Cells a third of a wavelength across add a sampling loss of their
# own, because the required phase turns by 360 sin(40) / 3 = 77 degrees
# from one cell to the next.

cells = HG.unit_cells(plate, wavelength / 3)
layouts = {}
for b in (1, 2, 3):
    library = lem.MetatomLibrary.phase_states(2 ** b)
    layouts[f"{b}-bit"] = layout = profile.select(library, cells=cells)
    per_triangle = profile.select(library)
    print(f"{b}-bit: {cells.max() + 1} cells, fidelity {layout.fidelity:.3f} "
          f"({layout.quantisation_loss_db:.2f} dB; {per_triangle.fidelity:.3f} with an atom per triangle), "
          f"rms phase error {layout.rms_phase_error_deg:.1f} deg, atoms used {layout.counts.tolist()}")

pl = pv.Plotter(shape=(1, 2), window_size=(1300, 550))
for col, (poly, name, title) in enumerate(
        ((profile.to_pyvista(), "Phase (deg)", "Required phase"),
         (layouts["2-bit"].to_pyvista(), "Realised phase (deg)", "2-bit metatoms, one per cell"))):
    pl.subplot(0, col)
    pl.add_mesh(poly, scalars=name, cmap="twilight", clim=(-180, 180),
                scalar_bar_args={"title": "Phase (deg)"})
    pl.add_title(title, font_size=12)
    pl.view_xy()
pl.show()

# %%
# Where the energy goes
# ---------------------
# Bistatic RCS in the x-z plane for the radar's V polarisation, by physical
# optics on the realised surfaces. Each triangle's equivalent impedance
# reproduces its atom's reflection exactly at the design incidence
# (:func:`~lyceanem.holography.equivalent_impedance`). The metal plate's
# lobe at broadside moves to 40 degrees. One bit cannot tell a phase
# gradient from its mirror image, so half the power goes to -40 degrees;
# two and three bits suppress that lobe. What is left at broadside is the
# zeroth Floquet order, the area mean of the reflection coefficient: it
# vanishes when the states are used in balanced numbers, as the 3-bit
# layout does here.

el = np.arange(0.0, 90.01, 0.5)
theta = np.r_[el - 90, (90 - el[::-1])[1:]]                            # angle from broadside in x-z


def bistatic(target):
    """Bistatic VV RCS (dBsm) over theta from -90 to 90 degrees, radar at broadside."""
    out = []
    for az in (180.0, 0.0):
        s = lem.multistatic_rcs(target, incident_az_deg=0.0, incident_el_deg=90.0, az_deg=az, el_deg=el,
                                frequency=frequency).rcs("VV")[0]
        out.append(s if az == 180.0 else s[::-1][1:])
    return np.maximum(np.concatenate(out), -60.0)


lines = {"Metal plate": bistatic(plate), "Ideal hologram": bistatic(profile.surface())}
lines.update({name: bistatic(layout.surface()) for name, layout in layouts.items()})
lem.plotting.line_chart(theta, lines, x_label="Angle from broadside in the x-z plane (deg)",
                        y_label="Bistatic RCS, VV (dBsm)", y_range=(-40, 25),
                        styles={"Ideal hologram": "--"}, colors={"Metal plate": "black"},
                        title="Radar at broadside, 8 x 8 wavelength plate, 10 GHz").show()

back = {name: line[np.argmin(np.abs(theta))] for name, line in lines.items()}
for name, value in back.items():
    print(f"{name:15s} monostatic return at broadside {value:6.1f} dBsm "
          f"({value - back['Metal plate']:+.1f} dB on the metal plate)")

# %%
# The aperture view
# -----------------
# ``scattered_pattern`` gives the same answer as a far-field pattern. With
# ``model="aperture"`` each triangle's reflected tangential field radiates
# as a Huygens source, the "equivalent phased aperture" of reflectarray
# design. With ``model="physical_optics"`` the engine scatters the
# radar's wave off the realised surface. At normal incidence the two are
# the same currents, so they agree closely.

grid = lem.SphericalGrid(np.array([0.0, 180.0]), el)
for model in ("aperture", "physical_optics"):
    p = layouts["2-bit"].scattered_pattern(grid, model=model)
    print(f"2-bit, {model:16s}: peak at {p.peak_direction_deg()}, |F| = {np.sqrt(p.intensity().max()):.4g}")

# %%
# A hologram has a flash of its own
# ---------------------------------
# Away from broadside the radar sees the phase gradient too. A gradient of
# k sin(40) sends a wave from angle t to the direction whose sine is
# sin(40) - sin(t), which returns to the radar where 2 sin(t) = sin(40),
# at about 18.7 degrees. That angle now carries the flash that broadside
# had. A design for a span of threat angles puts the beam outside every
# such return, or uses several beams or nulls (``method="least_squares"``
# with :class:`~lyceanem.holography.Null`). Away from the design incidence
# the surface follows the impedance model's angle dependence.

look = np.arange(0.0, 45.01, 0.5)
looks = dict(az_deg=0.0, el_deg=90 - look, frequency=frequency)
mono = {"Metal plate": lem.monostatic_rcs(plate, **looks).rcs("VV"),
        "2-bit metasurface": lem.monostatic_rcs(layouts["2-bit"].surface(), **looks).rcs("VV")}
flash = np.degrees(np.arcsin(np.sin(np.radians(40)) / 2))
at_flash = mono["2-bit metasurface"][np.argmin(np.abs(look - flash))]
lem.plotting.line_chart(look, {k: np.maximum(v, -60) for k, v in mono.items()},
                        points={"2 sin(t) = sin(40)": ([flash], [at_flash])},
                        x_label="Radar angle from broadside in the x-z plane (deg)",
                        y_label="Monostatic RCS, VV (dBsm)", y_range=(-40, 25),
                        colors={"Metal plate": "black"},
                        title="Monostatic RCS against look angle").show()

# %%
# A reflectarray fed by a horn
# ----------------------------
# The illumination can be any :class:`~lyceanem.Antenna`. The engine
# computes the feed's field at every triangle, shadowing included, and the
# hologram removes the spherical phase of the feed while adding the beam's
# phase. Here a small aperture 5 wavelengths above the plate, offset to
# -x and looking at the plate's centre, is turned into a broadside beam,
# away from the feed's specular direction (about 22 degrees on the +x side).
# The feed's direct radiation is left out of the scattered pattern.

feed_aperture = lem.mesh.aperture_grid(0.8 * wavelength, 0.8 * wavelength, spacing=wavelength / 5)
feed_pose = lem.Pose().rotated(x_deg=180).rotated(y_deg=-22).translated((-2 * wavelength, 0, 5 * wavelength))
feed = lem.Antenna(aperture=feed_aperture, pose=feed_pose)
reflectarray = lem.holographic_beamforming(plate, feed, HG.Beam((0.0, 90.0)),
                                           excitation=lem.Uniform((1, 0, 0)), frequency=frequency)
fed = reflectarray.select(lem.MetatomLibrary.phase_states(4), cells=cells)
cut = lem.SphericalGrid(np.array([0.0, 180.0]), el)
patterns = {"Ideal, aperture model": reflectarray.scattered_pattern(cut),
            "2-bit, aperture model": fed.scattered_pattern(cut),
            "2-bit, physical optics": fed.scattered_pattern(cut, model="physical_optics")}
peak = max(np.sqrt(p.intensity().max()) for p in patterns.values())


def relative_db(p):
    """Field level over theta from -90 to 90 degrees, dB relative to the strongest pattern."""
    i = p.intensity()
    mag = np.sqrt(np.r_[i[:, 1], i[::-1, 0][1:]])
    return np.maximum(20 * np.log10(np.maximum(mag, 1e-30) / peak), -40)


lem.plotting.line_chart(
    theta, {k: relative_db(p) for k, p in patterns.items()},
    x_label="Angle from broadside in the x-z plane (deg)", y_label="Relative level (dB)", y_range=(-40, 0),
    styles={"Ideal, aperture model": "--"}, title="Offset-fed 2-bit reflectarray, broadside beam").show()
print(f"horn-fed 2-bit layout: fidelity {fed.fidelity:.3f}, beam at "
      f"{patterns['2-bit, physical optics'].peak_direction_deg()} (azimuth, elevation)")
