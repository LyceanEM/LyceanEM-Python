"""
Space-to-Ground Power Beaming
==============================

A transmitting aperture in orbit, 3,600 km above a ground station, and the
power density it delivers across the ground.

Distances this large defeat single-precision coordinates: at 5.8 GHz a
float32 position 3,600 km from the origin is uncertain by a quarter of a
metre, five wavelengths. LyceanEM therefore gives each point set its own
frame: ``PointSet.origin`` holds the frame's position in float64, the
points themselves hold small offsets from it, and the path between frames
is evaluated in float64 without cancellation [Higham ch. 1; Goldberg 1991].
The same script runs unchanged in single precision on the GPU engine.
"""
import numpy as np

import lyceanem as lem

frequency = 5.8e9
wavelength = lem.C0 / frequency
altitude = 3_600e3

# %%
# The transmitter
# ---------------
# A 4 m square aperture, sampled at half a wavelength (about 24,000 points),
# facing down. Its frame sits at the satellite's position.

side = 4.0
aperture = lem.mesh.aperture_grid(side, side, spacing=wavelength / 2)
facing_down = lem.Pose.from_euler(x_deg=180)
satellite = lem.PointSet(facing_down.apply(aperture.positions), facing_down.rotate(aperture.normals),
                         aperture.areas, origin=(0.0, 0.0, altitude))
print(satellite, "frame origin", satellite.origin)

# %%
# The ground
# ----------
# Receivers every 250 m along a 120 km line through the ground station, in
# a frame at the station. The Earth's curvature is ignored here.

x = np.linspace(-60e3, 60e3, 481)
ground = lem.PointSet(np.column_stack([x, np.zeros_like(x), np.zeros_like(x)]),
                      np.tile([0.0, 0.0, 1.0], (len(x), 1)), origin=(0.0, 0.0, 0.0))

# %%
# Fields on the ground
# --------------------
# 1 W in the aperture, polarised along x, with no steering (the beam points
# at nadir). Space and ground are in different frames, so there is no
# environment: they are joined by free space.

field = lem.scattering(satellite, ground, excitation=lem.Uniform((1, 0, 0), power=1.0),
                       frequency=frequency)
S = -field.power_density()            # power flowing down through the ground (W/m^2)

# %%
# Check against the link budget
# -----------------------------
# At nadir the ground is far beyond the aperture's far-field distance
# (2D^2/lambda, about 1.2 km here), so the power density is
# :math:`S = P G / (4 \pi R^2)` with :math:`G = 4 \pi A/\lambda^2`
# [AT ch. 2, ch. 12].

G = 4 * np.pi * side ** 2 / wavelength ** 2
S_nadir = 1.0 * G / (4 * np.pi * altitude ** 2)
print(f"Gain {10 * np.log10(G):.1f} dBi")
print(f"Power density at nadir: model {S[len(x) // 2]:.4e} W/m^2, link budget {S_nadir:.4e} W/m^2")

# %%
# The beam footprint is the aperture's far-field pattern projected onto the
# ground: the first nulls of a uniform square aperture are at
# :math:`\sin\theta = \lambda / D`.

null = altitude * np.tan(np.arcsin(wavelength / side))
footprint = 10 * np.log10(S / S.max())
nulls_km = np.array([-null, null]) / 1e3
lem.plotting.line_chart(
    x / 1e3, {"Model": footprint},
    points={"Predicted first nulls": (nulls_km, np.interp(nulls_km, x / 1e3, footprint))},
    x_label="Ground distance from nadir (km)", y_label="Power density (dB, normalised)",
    y_range=(-40, 1), title="Ground footprint from 3,600 km at 5.8 GHz").show()

# %%
# Steering
# --------
# A ``Steered`` excitation points the beam at a ground point 30 km away. The
# steering phases use each point's offset in its own frame, so they stay
# accurate however far the frame is from the origin.

target = np.array([30e3, 0.0, -altitude])
az = np.degrees(np.arctan2(target[1], target[0]))
el = np.degrees(np.arcsin(target[2] / np.linalg.norm(target)))
steered = lem.scattering(satellite, ground,
                         excitation=lem.Steered((1, 0, 0), direction_deg=(az, el)),
                         frequency=frequency)
S2 = -steered.power_density()
print(f"Steered beam peak at {x[np.argmax(S2)] / 1e3:.2f} km (target 30 km)")
lem.plotting.line_chart(
    x / 1e3, {"Broadside": footprint, "Steered to 30 km": 10 * np.log10(S2 / S.max())},
    x_label="Ground distance from nadir (km)",
    y_label="Power density (dB, relative to broadside peak)", y_range=(-40, 1),
    title="Broadside and steered footprints").show()
