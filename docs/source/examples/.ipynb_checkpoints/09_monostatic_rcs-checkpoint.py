"""
Monostatic Radar Cross Section
===============================

The radar cross section of a flat plate and of a dihedral corner reflector,
compared with closed-form physical-optics and geometrical-optics results.

:func:`lyceanem.monostatic_rcs` illuminates the target with a plane wave
from each look direction, induces physical-optics currents on the lit,
unshadowed surface, and radiates them back to the radar. Each extra
scattering order re-radiates the currents onto the target (iterative
physical optics [Obelleiro et al. 1995]). The result is the polarimetric
scattering matrix, with :math:`\\sigma = |S|^2` [Knott et al.; IEEE Std 1502].
"""
import numpy as np

import lyceanem as lem

frequency = 10e9
wavelength = lem.C0 / frequency
k = 2 * np.pi / wavelength

# %%
# Flat plate
# ----------
# A 5 by 5 wavelength plate in the x-y plane, facing +z, sampled at a tenth
# of a wavelength. Looks sweep in the x-z plane from broadside (elevation
# 90) to grazing.

a = 5 * wavelength
plate = lem.mesh.plate(a, a, spacing=wavelength / 10)
theta = np.linspace(0, 60, 121)                    # angle from broadside
S = lem.monostatic_rcs(plate, az_deg=0.0, el_deg=90 - theta, frequency=frequency)

# %%
# The physical-optics plate result in this plane is
# :math:`\sigma = 4 \pi A^2/\lambda^2 \cos^2\theta \, \mathrm{sinc}^2(k a \sin\theta)`
# [AEE §11.3].

x = k * a * np.sin(np.radians(theta))
po = 4 * np.pi * a ** 4 / wavelength ** 2 * np.cos(np.radians(theta)) ** 2 * np.sinc(x / np.pi) ** 2

lem.plotting.line_chart(
    theta,
    {"VV, LyceanEM": S.rcs("VV"), "HH, LyceanEM": S.rcs("HH"),
     "Physical optics, closed form": 10 * np.log10(po + 1e-30)},
    styles={"HH, LyceanEM": "--", "Physical optics, closed form": ":"},
    colors={"Physical optics, closed form": "black"},
    x_label="Angle from broadside (deg)", y_label="RCS (dBsm)", y_range=(-40, 15),
    title="5 x 5 wavelength plate, 10 GHz").show()

# %%
# Dihedral
# --------
# Two 4 by 4 wavelength plates meeting at a right angle along the y axis,
# opening towards +x. A single bounce sees each face as a plate; the strong,
# broad return of a corner reflector needs the second bounce.

b = 4 * wavelength
face = lem.mesh.plate(b, b, spacing=wavelength / 5)
a_face = face.transformed(lem.Pose.from_translation((b / 2, 0, 0)))            # z = 0, facing +z
b_face = face.transformed(lem.Pose.from_euler(y_deg=90).translated((0, 0, b / 2)))  # x = 0, facing +x
c_face = face.transformed(lem.Pose.from_euler(x_deg=90).translated((b / 2, -b / 2, b / 2)))  # y = 0, facing +y
dihedral = lem.Environment(scatterers=[a_face, b_face])
trihedral = lem.Environment(scatterers=[a_face, b_face,c_face])
lem.plotting.plot_scene(dihedral, normals=True, title="Dihedral").show()
lem.plotting.plot_scene(trihedral, normals=True, title="Trihedral").show()

# %%
# Looks sweep in the x-z plane across the opening, from the bisector
# (elevation 45) to 40 degrees either side.

el = np.linspace(5, 85, 81)
solver = lem.Solver()
one = solver.monostatic_rcs(dihedral, az_deg=0.0, el_deg=el, frequency=frequency, scattering=1)
two = solver.monostatic_rcs(dihedral, az_deg=0.0, el_deg=el, frequency=frequency, scattering=2)
tri_two = solver.monostatic_rcs(trihedral, az_deg=0.0, el_deg=el, frequency=frequency, scattering=2)

# %%
# Geometrical optics gives :math:`\sigma = 8 \pi (b^2)^2/\lambda^2` on the
# bisector for a dihedral of square faces [Knott et al.]; at four
# wavelengths physical optics sits a little below it, because the first
# bounce's field is truncated by the plate edges [Griesser & Balanis 1987].

go = 10 * np.log10(8 * np.pi * b ** 4 / wavelength ** 2)
lem.plotting.line_chart(
    el - 45,
    {"1 bounce (VV)": one.rcs("VV"),"1 bounce (HH)": one.rcs("HH"), "2 bounces (VV)": two.rcs("VV"),
     "2 bounces (HH)": two.rcs("HH"),"GO, bisector": ([-40, 40], [go, go])},
    styles={"2 bounces (HH)": "--", "GO, bisector": ":"}, colors={"GO, bisector": "black"},
    x_label="Angle from the bisector (deg)", y_label="RCS (dBsm)", y_range=(-20, 25),
    title="Dihedral corner reflector, 4 x 4 wavelength faces").show()
print(f"Bisector: 2 bounces {two.rcs('VV')[40]:.1f} dBsm, GO {go:.1f} dBsm")

go_tri=10 * np.log10(12 * np.pi * b ** 4 / wavelength ** 2)
lem.plotting.line_chart(
    el - 45,
    {"2 bounces (VV)": tri_two.rcs("VV"),
     "2 bounces (HH)": tri_two.rcs("HH"),"GO, bisector": ([-40, 40], [go_tri, go_tri])},
    styles={"GO, bisector": ":"}, colors={"GO, bisector": "black"},
    x_label="Angle from the bisector (deg)", y_label="RCS (dBsm)", y_range=(-20, 25),
    title="Trihedral corner reflector, 4 x 4 wavelength faces").show()
print(f"Dihedral Bisector: 2 bounces {two.rcs('VV')[40]:.1f} dBsm, GO {go:.1f} dBsm")
print(f"Trihedral Bisector: 2 bounces {tri_two.rcs('VV')[40]:.1f} dBsm, GO {go_tri:.1f} dBsm")