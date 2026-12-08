"""
Modelling Different Far-Field Polarisations
============================================

A small horn aperture, excited in each direction of its local (u, v, n)
frame, before and after the horn is rotated. The local frame turns with the
antenna, so the patterns turn with it.

At 10 GHz a 58 mm square aperture sampled at half a wavelength has 16
points, close to a point source with a horn body behind it.
"""
import numpy as np
import pyvista as pv

import lyceanem as lem

frequency = 10e9
wavelength = lem.C0 / frequency
grid = lem.SphericalGrid.regular(5.0)

body, aperture = lem.mesh.horn(58e-3, 58e-3, 128e-3, wall=2e-3, flare_deg=12.0,
                               spacing=wavelength / 2)
horn = lem.Antenna(aperture=aperture, structure=body)

# %%
# Local frames
# ------------
# Every point has unit vectors (u, v, n): n is the normal, u = z x n
# (x x n when n is along z) and v = n x u. For this horn, facing +z,
# u = -y and v = +x.

u, v, n = aperture.local_frames()
print("u", u[0], "v", v[0], "n", n[0])

# %%
# Three polarisations
# -------------------
# u and v are tangential, so the default Huygens radiator (a forward
# aperture wave) radiates them. A field along the normal does not radiate as
# an aperture field; ``radiator="electric"`` models it as an electric current
# along the normal, like a short monopole.


def three_patterns(antenna, title):
    pl = pv.Plotter(shape=(1, 3), window_size=(1600, 450))
    for i, (name, pol) in enumerate((("u", (1, 0, 0)), ("v", (0, 1, 0)), ("n", (0, 0, 1)))):
        a = antenna if name != "n" else lem.Antenna(aperture=antenna.aperture,
                                                     structure=antenna.structure,
                                                     pose=antenna.pose, radiator="electric")
        p = lem.farfield(a, excitation=lem.Uniform(pol, frame="local"), grid=grid,
                         frequency=frequency)
        pl.subplot(0, i)
        lem.plotting.plot_pattern(
            p, dynamic_range_db=30, plotter=pl,
            title=f"{title}, {name}: {p.max_directivity():.1f} dBi at {p.peak_direction_deg()}")
    pl.show()


three_patterns(horn, "Horn facing +z")

# %%
# Rotated horn
# ------------
# ``rotated`` returns a new antenna; the original is unchanged. Rotating 90
# degrees about x points the horn along -y, and the u, v, n frame turns with
# it.

turned = horn.rotated(x_deg=90)
u2, v2, n2 = turned.world_aperture().local_frames()
print("after rotation: u", np.round(u2[0], 3), "v", np.round(v2[0], 3), "n", np.round(n2[0], 3))
three_patterns(turned, "Horn rotated 90 deg about x")
