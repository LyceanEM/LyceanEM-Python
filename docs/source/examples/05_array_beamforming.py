"""
Array Beamforming
==================

How well can the UAV's conformal array steer? This example models the
pattern of every element on the platform once, then forms a beam towards
every direction of the grid by three open-loop methods and keeps the best:
a map of the directivity the array can reach in each direction.

:func:`lyceanem.element_farfields` returns an
:class:`~lyceanem.ElementPatterns`; any set of weights is then a weighted
sum, so no further ray tracing is needed [AT §6.2; Mailloux 2017].
"""
import numpy as np

import lyceanem as lem

# sphinx_gallery_thumbnail_number = 2
from lyceanem import beamforming

frequency = 10e9
wavelength = lem.C0 / frequency

# %%
# Elements
# --------
# Each aperture point is one element, so the aperture is coarsened to half a
# wavelength.

body, aperture = lem.data.uav_demo(aperture_spacing=wavelength / 2)
antenna = lem.Antenna(aperture=aperture, structure=body)
print(f"{len(aperture)} elements")

# %%
# Element patterns
# ----------------
# 2 degrees in azimuth and 5 in elevation, over the whole sphere. The
# excitation fixes each element's polarisation and amplitude: here the local
# v direction, normalised to 1 W across the whole array.

grid = lem.SphericalGrid.regular(az_step_deg=2.0, el_step_deg=5.0)
elements = lem.element_farfields(antenna, excitation=lem.Uniform((0, 1, 0), frame="local"),
                                 grid=grid, frequency=frequency)
print(elements.e_theta.shape, "(element, elevation, azimuth)")

# %%
# One beam
# --------
# Weights steer a beam; ``beamform`` applies them. Here wavefront (true time
# delay) weights steer to azimuth -90 degrees, elevation 20 degrees.

w = beamforming.wavefront_weights(elements.positions, (-90, 20), wavelength=wavelength)
beam = elements.beamform(w)
print(f"Wavefront beam: {beam.max_directivity():.1f} dBi towards {beam.peak_direction_deg()}")
beam.plot(title="Wavefront weights steered to (-90, 20)").show()

# %%
# The same beam in 3D over the UAV.

pl = lem.plotting.plot_scene(antenna)
lem.plotting.plot_pattern_3d(beam, dynamic_range_db=25, scale=0.5, opacity=0.8, plotter=pl)
pl.show()

# %%
# Equal-gain combining uses each element's own phase towards the target, so
# it accounts for the platform: shadowing, element orientation and
# polarisation.

w_egc = beamforming.egc_weights(elements, (-90, 20), component="theta")
print(f"EGC beam: {elements.beamform(w_egc).max_directivity():.1f} dBi")

# %%
# Maximum directivity map
# -----------------------
# For every grid direction, the best directivity there from wavefront,
# EGC-theta or EGC-phi weights. The map uses the Gram matrix of the element
# patterns for the radiated power, so it never forms the beams on the grid.

dmap = beamforming.maximum_directivity_map(elements)
dmap.plot(dynamic_range_db=30).show()

print(f"Maximum directivity {10 * np.log10(dmap.d_total.max()):.1f} dBi")
print(f"Steering efficiency {dmap.steering_efficiency(threshold_db=3):.1f}% of the sphere "
      "within 3 dB of the peak")
