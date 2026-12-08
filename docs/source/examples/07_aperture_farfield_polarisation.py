"""
Modelling Different Far-Field Polarisations for an Aperture
============================================================

A larger rectangular horn, 3 by 1 wavelengths, excited along each direction
of its local frame, then rotated 45 degrees about x and 45 about y. The
beam and its polarisation turn with the antenna.
"""
import numpy as np
import pyvista as pv

import lyceanem as lem

frequency = 10e9
wavelength = lem.C0 / frequency
grid = lem.SphericalGrid.regular(az_step_deg=2.0, el_step_deg=2.5)

# %%
# Horn
# ----
# 3 lambda wide (x), 1 lambda high (y), 4 lambda long, with 1 lambda walls
# and a 10 degree flare.

body, aperture = lem.mesh.horn(3 * wavelength, wavelength, 4 * wavelength, wall=wavelength,
                               flare_deg=10.0, spacing=wavelength / 2)
horn = lem.Antenna(aperture=aperture, structure=body)
lem.plotting.plot_scene(horn, title="3 x 1 wavelength horn").show()


def patterns(antenna, title):
    pl = pv.Plotter(shape=(1, 3), window_size=(1600, 450))
    for i, (name, pol) in enumerate((("u", (1, 0, 0)), ("v", (0, 1, 0)), ("n", (0, 0, 1)))):
        radiator = "electric" if name == "n" else "huygens"
        a = lem.Antenna(aperture=antenna.aperture, structure=antenna.structure,
                        pose=antenna.pose, radiator=radiator)
        p = lem.farfield(a, excitation=lem.Uniform(pol, frame="local"), grid=grid,
                         frequency=frequency)
        pl.subplot(0, i)
        lem.plotting.plot_pattern(p, dynamic_range_db=30, plotter=pl,
                                  title=f"{title}, {name}: {p.max_directivity():.1f} dBi")
    pl.show()


# %%
# Facing +z
# ---------
# u is -y and v is +x here. The aperture is three times wider in x, so the
# beam is three times narrower in the x-z plane.

patterns(horn, "Horn facing +z")

# %%
# Rotated
# -------
# ``Pose.from_euler`` applies rotations about the fixed x, y and z axes in
# that order, like ``scipy``'s ``Rotation.from_euler("xyz", ...)``.

turned = horn.moved(lem.Pose.from_euler(x_deg=45, y_deg=45))
boresight = turned.pose.rotate(np.array([0.0, 0.0, 1.0]))
az = np.degrees(np.arctan2(boresight[1], boresight[0]))
el = np.degrees(np.arcsin(boresight[2]))
print(f"Boresight now at (az, el) = ({az:.1f}, {el:.1f}) deg")
patterns(turned, "Horn rotated 45 deg about x, then 45 deg about y")
