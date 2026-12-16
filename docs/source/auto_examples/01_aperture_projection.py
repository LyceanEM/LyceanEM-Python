"""
Antenna Array Performance Envelope using Aperture Projection
=============================================================

How much directivity can a conformal array on a UAV reach in each direction,
before any detailed antenna design? Aperture projection answers this from
geometry alone.

For a planar aperture of area :math:`A`, Hannan's bound gives the maximum
directivity at broadside,

.. math::
    D_{max} = \\dfrac{4 \\pi A}{\\lambda^{2}}.

:func:`lyceanem.aperture_projection` applies it in every direction: the
aperture's area projected towards a direction, with the parts shadowed by
the platform removed, sets the best directivity a uniformly excited,
phase-steered aperture can have there [Hannan 1964; AT ch. 12]. No fields
are computed, so it is the quickest way to compare installation positions.
"""
import numpy as np

import lyceanem as lem

# %%
# Frequency and geometry
# ----------------------
# The UAV and its conformal array region are bundled with LyceanEM. The
# aperture is coarsened to points at most half a wavelength apart, as in the
# LyceanEM 0.1 example.

frequency = 10e9
wavelength = lem.C0 / frequency

body, aperture = lem.data.uav_demo(aperture_spacing=wavelength / 2)
antenna = lem.Antenna(aperture=aperture, structure=body)
print(body)
print(aperture)

# :func:`lyceanem.plotting.plot_scene` draws meshes, antennas and point sets
# in one PyVista window; ``normals=True`` adds the aperture normals.

lem.plotting.plot_scene(antenna, normals=True, title="UAV with conformal aperture").show()

# %%
# Aperture projection
# -------------------
# Directions are a regular grid over the whole sphere, here every 5 degrees
# in azimuth and elevation. The body blocks rays from the aperture.

grid = lem.SphericalGrid.regular(5.0)
envelope = lem.aperture_projection(antenna, grid=grid, frequency=frequency)

print(f"Maximum directivity {envelope.max_directivity():.1f} dBi")
print(f"Planar bound for the same area {10 * np.log10(4 * np.pi * aperture.areas.sum() / wavelength**2):.1f} dBi")

# %%
# The envelope
# ------------
# The result holds the projected area and the directivity bound on the grid,
# indexed [elevation, azimuth]. ``plot`` draws it as a map in dBi; the
# contours are every 3 dB.

d = envelope.directivity(db=True)
envelope.plot(dynamic_range_db=40,
              contours=np.arange(np.floor(d.max()) - 30, d.max(), 3)).show()
