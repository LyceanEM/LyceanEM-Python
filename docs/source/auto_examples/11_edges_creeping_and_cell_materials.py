"""
Edge Currents, Creeping Waves and Materials per Triangle
=========================================================

Physical optics is the default physics of every model, with each mesh a
perfect conductor: the fastest path. :class:`lyceanem.Physics` adds two
mechanisms that physical optics lacks, and
:class:`lyceanem.CellImpedance` lets the material change from triangle to
triangle.

* ``Physics(edges=True)``: the fringe field of sharp edges and open
  boundaries, as equivalent edge currents [Michaeli 1984; Michaeli 1986a].
* ``Physics(creeping=True)``: the Fock transition and creeping-wave
  currents of smooth convex bodies [Fock 1965; Pathak et al. 1980].
"""
import numpy as np
from scipy.special import spherical_jn, spherical_yn

import lyceanem as lem

# sphinx_gallery_thumbnail_number = 4

frequency = 10e9
wavelength = lem.C0 / frequency

# %%
# A plate, with and without its edges
# -----------------------------------
# A 3 by 10 wavelength plate, cut across its short side. Physical optics
# gives deep nulls between the sidelobes; the edge currents fill them in and
# correct the sidelobe levels. The default call and the call with
# ``Physics()`` are the same computation.

plate = lem.mesh.plate(3 * wavelength, 10 * wavelength, spacing=wavelength / 10)
theta = np.linspace(0, 85, 171)
looks = dict(az_deg=0.0, el_deg=90 - theta, frequency=frequency)
po = lem.monostatic_rcs(plate, **looks)
ptd = lem.monostatic_rcs(plate, physics=lem.Physics(edges=True), **looks)

lem.plotting.line_chart(
    theta, {"Physical optics (default)": po.rcs("HH"), "With edge currents": ptd.rcs("HH")},
    styles={"Physical optics (default)": "--"},
    x_label="Angle from broadside (deg)", y_label="RCS, HH (dBsm)", y_range=(-40, 15),
    title="3 x 10 wavelength plate, 10 GHz").show()

# %%
# A sphere against the Mie series
# -------------------------------
# The exact backscatter of a conducting sphere oscillates about
# :math:`\pi a^2` as the creeping wave that travels round the back goes in
# and out of phase with the specular return [AEE §11.8; Bohren & Huffman
# 1983]. Physical optics has no creeping wave; ``Physics(creeping=True)``
# traces surface rays over the mesh itself, so the same call works on any
# smooth convex part of any mesh.


def mie_backscatter(x):
    """sigma / (pi a^2) of a conducting sphere, x = ka."""
    n = np.arange(1, int(x + 4 * x ** (1 / 3) + 10) + 1)
    jn, djn = spherical_jn(n, x), spherical_jn(n, x, derivative=True)
    yn, dyn = spherical_yn(n, x), spherical_yn(n, x, derivative=True)
    hn, dhn = jn + 1j * yn, djn + 1j * dyn
    return abs(np.sum((-1.0) ** n * (2 * n + 1) * ((jn + x * djn) / (hn + x * dhn) - jn / hn))) ** 2 / x ** 2


radius = 0.1
ka = np.arange(8.0, 16.01, 0.5)
exact, optics, fock = [], [], []
for x in ka:
    lam = 2 * np.pi * radius / x
    ball = lem.mesh.sphere(radius, spacing=lam / 10)
    one = dict(az_deg=0.0, el_deg=0.0, wavelength=lam)
    exact.append(10 * np.log10(mie_backscatter(x) * np.pi * radius ** 2))
    optics.append(lem.monostatic_rcs(ball, **one).rcs("VV")[0])
    fock.append(lem.monostatic_rcs(ball, physics=lem.Physics(creeping=True), **one).rcs("VV")[0])

lem.plotting.line_chart(
    ka, {"Mie series": np.array(exact), "Physical optics (default)": np.array(optics),
         "With creeping waves": np.array(fock)},
    styles={"Mie series": ":", "Physical optics (default)": "--"}, colors={"Mie series": "black"},
    x_label="ka", y_label="RCS (dBsm)", title="Conducting sphere, radius 0.1 m").show()

# %%
# Bistatic cross section of the sphere
# ------------------------------------
# :func:`lyceanem.multistatic_rcs` pairs transmit directions with receive
# directions. Away from backscatter the creeping waves and the transition
# region matter more, and the Fock current radiating from the whole sphere
# also gives the forward-scatter lobe at 180 degrees. Physical optics with
# the default receive shadowing has neither.

lam = 2 * np.pi * radius / 12.0
ball = lem.mesh.sphere(radius, spacing=lam / 10)
bistatic = np.linspace(0, 180, 91)
pair = dict(incident_az_deg=0.0, incident_el_deg=0.0, az_deg=bistatic, el_deg=0.0, wavelength=lam)
lem.plotting.line_chart(
    bistatic,
    {"Physical optics (default)": lem.multistatic_rcs(ball, **pair).rcs("VV")[0],
     "With creeping waves": lem.multistatic_rcs(ball, physics=lem.Physics(creeping=True), **pair).rcs("VV")[0]},
    styles={"Physical optics (default)": "--"},
    x_label="Bistatic angle (deg)", y_label="RCS, VV (dBsm)", y_range=(-30, 15),
    title="Conducting sphere, ka = 12").show()

# %%
# A capped cylinder with an absorbing band
# ----------------------------------------
# The cylinder has both: two sharp rims and a smooth curved side. Each
# triangle carries its own surface impedance: zero (a perfect conductor)
# except for a band round the middle. Edge currents and creeping waves act
# on the conducting triangles only, and ``Physics(materials="pec")`` gives
# the all-metal answer from the same model.

can = lem.mesh.cylinder(1.5 * wavelength, 6 * wavelength, spacing=wavelength / 8)
z = np.zeros(len(can), complex)
z[np.abs(can.centroids[:, 2]) < wavelength] = 250 - 60j            # ohms
target = lem.Surface(can, lem.CellImpedance(z))
lem.plotting.plot_scene(target.mesh, title="Capped cylinder").show()

el = np.linspace(0, 90, 91)                   # 0 is broadside to the axis, 90 looks at the cap
sweep = dict(az_deg=0.0, el_deg=el, frequency=frequency)
full = lem.Physics(edges=True, creeping=True)
lem.plotting.line_chart(
    el,
    {"Physical optics, metal (default physics, forced PEC)":
        lem.monostatic_rcs(target, physics=lem.Physics(materials="pec"), **sweep).rcs("VV"),
     "Edges + creeping, metal":
        lem.monostatic_rcs(target, physics=lem.Physics(edges=True, creeping=True, materials="pec"),
                           **sweep).rcs("VV"),
     "Edges + creeping, with the absorbing band": lem.monostatic_rcs(target, physics=full, **sweep).rcs("VV")},
    styles={"Physical optics, metal (default physics, forced PEC)": "--"},
    x_label="Elevation from broadside (deg)", y_label="RCS, VV (dBsm)",
    title="Capped cylinder, 10 GHz").show()
