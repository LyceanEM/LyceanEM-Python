"""Render one of each kind of LyceanEM plot to PNG files with real PyVista.

Used by the "plotting" job in ci.yml, which runs it under a headless
display and uploads the folder as the ``plot-previews`` artifact, so the
figures can be looked at without a local PyVista install.

Usage: python .github/scripts/render_previews.py OUTPUT_FOLDER
"""
import os
import sys

import numpy as np
import pyvista as pv

import lyceanem as lem

pv.OFF_SCREEN = True
out = sys.argv[1] if len(sys.argv) > 1 else "plot-previews"
os.makedirs(out, exist_ok=True)

frequency = 10e9
wavelength = lem.C0 / frequency
body, aperture = lem.mesh.horn(4 * wavelength, 2 * wavelength, 5 * wavelength,
                               wall=0.5 * wavelength, flare_deg=10, spacing=wavelength / 4)
horn = lem.Antenna(aperture=aperture, structure=body).rotated(y_deg=30)
excitation = lem.Uniform(polarisation=(0, 1, 0))
pattern = lem.farfield(horn, excitation=excitation, grid=lem.SphericalGrid.regular(2.0),
                       frequency=frequency)


def save(obj, name):
    path = os.path.join(out, name)
    obj.show(screenshot=path)
    print("wrote", path)


save(lem.plotting.plot_scene(horn, normals=True, title="Horn, rotated 30 deg about y"),
     "01_scene.png")
save(pattern.plot(dynamic_range_db=40, title="Directivity (dBi)"), "02_pattern_map.png")
pl = lem.plotting.plot_scene(horn)
lem.plotting.plot_pattern_3d(pattern, dynamic_range_db=30, scale=0.3, opacity=0.8, plotter=pl)
save(pl, "03_pattern_3d.png")
save(lem.plotting.plot_cut(pattern, el_deg=0.0), "04_cut_chart.png")

x = np.linspace(-1, 1, 201)
line = lem.PointSet(np.column_stack([x, np.zeros_like(x), np.full_like(x, 1.0)]),
                    np.tile([0, 0, -1.0], (len(x), 1)))
fields = lem.scattering(horn, line, excitation=excitation, frequency=frequency)
save(fields.plot(title="|E| on a line 1 m above the horn"), "05_fields.png")
save(lem.plotting.line_chart(x, {"|E|": 20 * np.log10(np.linalg.norm(fields.e, axis=1))},
                             x_label="x (m)", y_label="|E| (dBV/m)", title="Line chart"),
     "06_line_chart.png")

uav_body, uav_aperture = lem.data.uav_demo(aperture_spacing=0.03)
save(lem.plotting.plot_scene(lem.Antenna(aperture=uav_aperture, structure=uav_body),
                             title="UAV demo model"), "07_uav_scene.png")
