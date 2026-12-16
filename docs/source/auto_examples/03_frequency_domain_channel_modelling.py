"""
Modelling a Physical Channel in the Frequency Domain
=====================================================

Two horns and a rotating metal plate: the received field as the plate turns
through the specular angle, at 24 GHz.

The transmitting horn radiates to the receiving horn's aperture directly
(line of sight) and by reflection from the plate. With ``scattering=1`` the
plate carries physical-optics currents induced by the horn's field, which
then radiate to the receiver [AEE §7.10]. Both horn bodies block rays.
"""
import numpy as np

import lyceanem as lem

# %%
# Frequency and mesh resolution
# -----------------------------

frequency = 24e9
wavelength = lem.C0 / frequency
spacing = wavelength / 2

# %%
# Horns
# -----
# :func:`lyceanem.mesh.horn` returns the horn body and its aperture points,
# with the aperture centred on the origin facing +z. A 58 x 58 mm aperture,
# 128 mm long, with 2 mm walls and a 12 degree flare.

horn_body, horn_aperture = lem.mesh.horn(58e-3, 58e-3, 128e-3, wall=2e-3, flare_deg=12.0,
                                         spacing=spacing)

# %%
# Positions
# ---------
# A :class:`~lyceanem.Pose` chains rotations and translations. Rotating 90
# degrees about x points the horn along -y; a further -90 degrees about z
# points it along -x. The transmitter sits 2.529 m along +x facing the
# origin, the receiver 1.609 m along +y facing the origin.

tx_pose = lem.Pose.from_euler(x_deg=90).rotated(z_deg=-90).translated((2.529, 0, 0))
rx_pose = lem.Pose.from_euler(x_deg=90).translated((0, 1.609, 0))

transmitter = lem.Antenna(aperture=horn_aperture, pose=tx_pose)
receiver_points = horn_aperture.transformed(rx_pose)
horn_bodies = [horn_body.transformed(tx_pose), horn_body.transformed(rx_pose)]

# %%
# Scattering plate
# ----------------
# A 0.3 m square plate, front face only (it scatters from the front and
# blocks from both sides). It starts facing +x with its face 29 mm from the
# origin, then turns about z; at 45 degrees it reflects the transmitter into
# the receiver.

plate = lem.mesh.plate(0.3, 0.3, spacing=spacing)
plate_base = lem.Pose.from_euler(y_deg=90).translated((29e-3, 0, 0))


def plate_at(angle_deg):
    return plate.transformed(plate_base.rotated(z_deg=angle_deg))


env = lem.Environment(blockers=horn_bodies, scatterers=[plate_at(45.0)])
lem.plotting.plot_scene(transmitter, env, receiver_points,
                        title="Horns and plate at 45 deg").show()

# %%
# Polarisation
# ------------
# The transmitter is vertically polarised. In each aperture point's local
# frame (u, v, n), v is +z for this orientation, so ``Uniform((0, 1, 0),
# frame="local")`` gives a vertical field, as in LyceanEM 0.1. The horn
# radiates 0.25 W.

excitation = lem.Uniform((0, 1, 0), power=0.25, frame="local")

# %%
# One plate angle
# ---------------
# :func:`lyceanem.scattering` returns the complex E and H at every sink.

fields = lem.scattering(transmitter, receiver_points, excitation=excitation,
                        frequency=frequency, environment=env, scattering=1)
print(fields.e.shape)
print("area-weighted response (Ex, Ey, Ez):", np.round(fields.integrated(), 6))

# %%
# Rotating the plate
# ------------------
# A :class:`~lyceanem.Solver` keeps the engine between calls. The plate
# turns from 0 to 90 degrees in 1 degree steps; at each angle the response
# is the area-weighted sum of the field over the receiving aperture, as in
# LyceanEM 0.1. On the NumPy engine this loop takes about twenty minutes
# (a million shadow rays per angle); on Dr.Jit, seconds.

solver = lem.Solver()
angles = np.linspace(0, 90, 91)
response = np.zeros((len(angles), 3), complex)
for i, a in enumerate(angles):
    env = lem.Environment(blockers=horn_bodies, scatterers=[plate_at(a)])
    response[i] = solver.scattering(transmitter, receiver_points, excitation=excitation,
                                    frequency=frequency, environment=env,
                                    scattering=1).integrated()

# %%
# Line of sight on its own, for reference (the plate still blocks it where
# it lies across the path).

los = np.array([solver.scattering(transmitter, receiver_points, excitation=excitation,
                                  frequency=frequency,
                                  environment=lem.Environment(blockers=horn_bodies + [plate_at(a)]),
                                  scattering=0).integrated() for a in angles[::10]])

# %%
# Normalised response
# -------------------

# :func:`lyceanem.plotting.line_chart` draws line graphs with PyVista's
# charts; ``points`` adds marker series.

level = 20 * np.log10(np.abs(response) + 1e-30)
top = level.max()
chart = lem.plotting.line_chart(
    angles - 45, {name: level[:, k] - top for k, name in enumerate(("Ex", "Ey", "Ez"))},
    points={"Ez, line of sight only":
            (angles[::10] - 45, 20 * np.log10(np.abs(los[:, 2]) + 1e-30) - top)},
    x_label="Plate angle from specular (deg)", y_label="Normalised level (dB)",
    x_range=(-45, 45), y_range=(-60, 0), title="Received field vs plate angle, 24 GHz")
chart.show()
