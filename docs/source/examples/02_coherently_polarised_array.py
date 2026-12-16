"""
Modelling a Coherently Polarised Aperture
==========================================

The far-field pattern of the UAV's conformal aperture with every point
excited in phase and with the same local polarisation: an array without
beamforming weights. The UAV body blocks the aperture's radiation.

:func:`lyceanem.farfield` returns a :class:`~lyceanem.FarfieldPattern`
holding :math:`E_\\theta` and :math:`E_\\phi` on the grid; directivity,
radiated power and plots are methods of the result.
"""
import numpy as np
import pyvista as pv

import lyceanem as lem

# sphinx_gallery_thumbnail_number = 3

frequency = 10e9
wavelength = lem.C0 / frequency

body, aperture = lem.data.uav_demo(aperture_spacing=wavelength / 2)
antenna = lem.Antenna(aperture=aperture, structure=body)

# %%
# Excitation
# ----------
# ``Uniform`` gives every point the same field. With ``frame="local"`` the
# polarisation is given in each point's (u, v, n) frame, so it follows the
# curved surface; (0, 1, 0) is the v direction. This is what LyceanEM 0.1's
# ``excitation_function`` did by default. The aperture carries 1 W.

excitation = lem.Uniform(polarisation=(0, 1, 0), power=1.0, frame="local")

# %%
# Far field
# ---------
# ``SphericalGrid.regular(3.0)`` covers the whole sphere every 3 degrees.
# With no radius the pattern is the true far field.

grid = lem.SphericalGrid.regular(3.0)
pattern = lem.farfield(antenna, excitation=excitation, grid=grid, frequency=frequency)

print(f"E_theta shape {pattern.e_theta.shape} (elevation x azimuth)")
print(f"Peak directivity {pattern.max_directivity():.1f} dBi "
      f"towards (az, el) = {pattern.peak_direction_deg()} deg")
print(f"Radiated power {pattern.radiated_power():.3f} W of the 1 W aperture power")

# %%
# About half of the power is missing because the aperture wraps round the
# nose: rays from points facing the body are blocked, and with
# ``scattering=0`` blocked rays are simply dropped. ``scattering=1`` would add
# the body's reflections, at the cost of sampling all 11,886 triangles.

# %%
# Plots
# -----

# Every plotting function returns a PyVista plotter; ``show()`` opens it.

pattern.plot(dynamic_range_db=40).show()

# %%
# The two polarisations side by side: pass a subplot of one plotter.

pl = pv.Plotter(shape=(1, 2), window_size=(1400, 500))
pl.subplot(0, 0)
lem.plotting.plot_pattern(pattern, component="theta", plotter=pl, title="E_theta directivity")
pl.subplot(0, 1)
lem.plotting.plot_pattern(pattern, component="phi", plotter=pl, title="E_phi directivity")
pl.show()

# %%
# The pattern in 3D over the UAV: ``scale`` sets how far out the peak is
# drawn (here 0.6 m, a little beyond the wing tips).

pl = lem.plotting.plot_scene(antenna)
lem.plotting.plot_pattern_3d(pattern, dynamic_range_db=30, scale=0.6, opacity=0.8, plotter=pl)
pl.show()

# %%
# Export
# ------
# ``pattern.to_pyvista()`` gives the 3D pattern surface as a PyVista
# dataset (``.save("pattern.vts")`` for ParaView); ``pattern.to_meshio()``
# gives the grid as points on a sphere with E(theta), E(phi) and D(Total)
# point data, the format LyceanEM 0.1 used.
