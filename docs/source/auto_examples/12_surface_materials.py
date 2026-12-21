"""
Surface Materials: Conductor, Impedance, Tensor Impedance and Layer Stacks
===========================================================================

Every scattering surface carries a material. A mesh with none is a perfect
conductor, which is the default and the fastest path. Three more are
available, per surface or per triangle, in every model with scattering:

* :class:`lyceanem.Impedance`: one isotropic surface impedance
  [Senior & Volakis 1995].
* :class:`lyceanem.TensorImpedance`: an anisotropic impedance with an axis
  on the surface, for corrugations, strip-loaded surfaces and
  unidirectional composites [Hoppe & Rahmat-Samii 1995].
* :class:`lyceanem.LayerStack`: layers on a backing, with the reflection at
  every angle and frequency including all internal reflections
  [Chew ch. 2; Orfanidis ch. 6-7].

This example puts each on the same plate, then shows what separates them:
the angle and frequency response of a layered absorber, the polarisation
coupling of a tensor surface, and all four on one mesh.
"""
import numpy as np

import lyceanem as lem

# sphinx_gallery_thumbnail_number = 6

frequency = 10e9
wavelength = lem.C0 / frequency
eta = 376.730313412                      # impedance of free space, ohms

# %%
# Four materials
# --------------
# The conductor needs no object. The isotropic impedance is a 200 ohm
# resistive surface. The tensor impedance stands for a skin of fibres laid
# along x: 5 ohms along the fibres (``axis``) and 250 ohms across them
# (illustrative values). The layer stack is a 2 mm magnetic absorber on
# metal. An impedance surface is opaque: a large value does not make it
# transparent, it makes it reflect with the opposite sign (a magnetic wall),
# and it absorbs most near 377 ohms.

resistive = lem.Impedance(200.0)
fibres = lem.TensorImpedance([[5.0, 0.0], [0.0, 250.0]], axis=(1, 0, 0))
absorber = lem.LayerStack([lem.Layer(2e-3, relative_permittivity=7 - 0.6j,
                                     relative_permeability=1.6 - 1.4j)])        # backing="pec"

plate = lem.mesh.plate(6 * wavelength, 6 * wavelength, spacing=wavelength / 8)
targets = {
    "Perfect conductor": plate,                                  # no material: the PEC fast path
    "Impedance, 200 ohm": lem.Surface(plate, resistive),
    "Fibre skin (tensor)": lem.Surface(plate, fibres),
    "Magnetic absorber (stack)": lem.Surface(plate, absorber),
}

# %%
# Monostatic RCS of the plate in the x-z plane. H polarisation is along y
# (across the fibres) and V is in the plane of the cut (along the fibres at
# broadside), so the fibre skin looks like metal to V and absorbs most of
# H. The other three do not tell the two polarisations apart at broadside.

theta = np.linspace(0, 40, 81)
looks = dict(az_deg=0.0, el_deg=90 - theta, frequency=frequency)
rcs = {name: lem.monostatic_rcs(target, **looks) for name, target in targets.items()}

for pol in ("HH", "VV"):
    lem.plotting.line_chart(
        theta, {name: r.rcs(pol) for name, r in rcs.items()},
        x_label="Angle from broadside (deg)", y_label=f"RCS, {pol} (dBsm)", y_range=(-40, 20),
        title=f"6 x 6 wavelength plate, 10 GHz, {pol}").show()

pec0 = rcs["Perfect conductor"].rcs("HH")[0]
for name, r in rcs.items():
    print(f"{name:28s} broadside, relative to the conductor: HH {r.rcs('HH')[0] - pec0:6.1f} dB, "
          f"VV {r.rcs('VV')[0] - pec0:6.1f} dB")

# %%
# Reflection against angle: why a stack is not one impedance
# ----------------------------------------------------------
# A Salisbury screen is a 377 ohm resistive sheet a quarter wavelength in
# front of metal. At normal incidence it presents exactly 377 ohms, so
# ``Impedance(eta)`` reflects nothing there either. Away from normal the
# spacer is no longer a quarter wave along the refracted path and the two
# part company. The bistatic return in the specular direction, relative to
# the bare plate, is the reflection coefficient; ``LayerStack.reflection``
# gives the same number in closed form.

salisbury = lem.LayerStack([lem.Layer(wavelength / 4, sheet_impedance=eta)])
angles = np.arange(0.0, 71.0, 5.0)
specular = dict(incident_az_deg=0.0, incident_el_deg=90 - angles, az_deg=180.0, el_deg=90 - angles,
                frequency=frequency)


def specular_return(target, pol):
    """RCS in the specular direction for each angle of incidence, dBsm."""
    return np.diagonal(lem.multistatic_rcs(target, **specular).rcs(pol))


bare = {pol: specular_return(plate, pol) for pol in ("HH", "VV")}
lines, exact = {}, {}
for label, material in (("Salisbury screen (stack)", salisbury), ("Impedance, 377 ohm", lem.Impedance(eta))):
    for pol, name in (("HH", "TE"), ("VV", "TM")):
        lines[f"{label}, {name}"] = specular_return(lem.Surface(plate, material), pol) - bare[pol]
gamma_te, gamma_tm = salisbury.reflection(frequency, np.cos(np.radians(angles[1:])))
exact["Stack, closed form"] = (np.r_[angles[1:], angles[1:]],
                               20 * np.log10(np.abs(np.r_[gamma_te, gamma_tm])))

lem.plotting.line_chart(
    angles, lines, points=exact,
    styles={"Impedance, 377 ohm, TE": "--", "Impedance, 377 ohm, TM": "--"},
    x_label="Angle of incidence (deg)", y_label="Specular return relative to metal (dB)",
    y_range=(-50, 0), title="Salisbury screen against a single impedance").show()

# %%
# Reflection against frequency
# ----------------------------
# The stack's table is rebuilt at each frequency, so a sweep or a
# time-domain run sees the absorber's bandwidth. The screen is a quarter
# wave (7.5 mm) at 10 GHz only. The magnetic absorber is about a quarter of
# that thickness, is tuned near 9 GHz and covers a similar band. Its
# constants are held fixed over frequency here, which real materials do not
# do: give each frequency its own :class:`~lyceanem.Layer` values for a
# dispersive material.

frequencies = np.linspace(4e9, 16e9, 25)
small = lem.mesh.plate(4 * wavelength, 4 * wavelength, spacing=lem.C0 / 16e9 / 6)
sweep = {"Salisbury screen": [], "Magnetic absorber": []}
for f in frequencies:
    broadside = dict(az_deg=0.0, el_deg=90.0, frequency=f)
    metal = lem.monostatic_rcs(small, **broadside).rcs("HH")[0]
    for name, material in (("Salisbury screen", salisbury), ("Magnetic absorber", absorber)):
        sweep[name].append(lem.monostatic_rcs(lem.Surface(small, material), **broadside).rcs("HH")[0] - metal)

lem.plotting.line_chart(
    frequencies / 1e9, sweep, x_label="Frequency (GHz)", y_label="Broadside RCS relative to metal (dB)",
    y_range=(-50, 0), title="Two absorbers on a metal plate").show()

# %%
# A tensor surface turns the polarisation
# ---------------------------------------
# A corrugated surface with grooves a quarter wavelength deep is a short
# circuit along the grooves and close to an open circuit across them
# [Kildal 1990]. Both reflect everything, with opposite signs. A field at
# 45 degrees to the grooves has equal parts of each, so one part comes back
# reversed and the return is in the other polarisation: a twist reflector.
# The axis is a property of the surface: it turns with the mesh when a
# :class:`~lyceanem.Surface` is moved.

axis_angle = np.arange(0.0, 181.0, 7.5)
co, cross = [], []
for a in np.radians(axis_angle):
    corrugated = lem.TensorImpedance([[0.0, 0.0], [0.0, 20000j]], axis=(np.cos(a), np.sin(a), 0.0))
    r = lem.monostatic_rcs(lem.Surface(small, corrugated), az_deg=0.0, el_deg=90.0, frequency=frequency)
    co.append(r.rcs("VV")[0])
    cross.append(max(r.rcs("HV")[0], -100.0))            # exactly zero along and across the grooves
metal = lem.monostatic_rcs(small, az_deg=0.0, el_deg=90.0, frequency=frequency).rcs("VV")[0]

lem.plotting.line_chart(
    axis_angle, {"Co-polarised (VV)": co, "Cross-polarised (HV)": cross,
                 "Metal plate": (axis_angle[[0, -1]], [metal, metal])},
    styles={"Metal plate": ":"}, colors={"Metal plate": "black"},
    x_label="Groove direction from the x axis (deg)", y_label="Broadside RCS (dBsm)",
    y_range=(-30, 15), title="Corrugated surface at broadside, 10 GHz").show()

# %%
# All four on one mesh
# --------------------
# :class:`lyceanem.CellMaterials` takes an id per triangle and a table of
# materials, which is how a part exported with material tags is used
# (:meth:`lyceanem.Surface.from_meshio` builds the same thing from the cell
# data of a mesh file). Here the quadrants of a plate get one material each.
# The kernels gather each triangle's material inside the same fused pass, so
# the mixed plate costs one run.

panel = lem.mesh.plate(8 * wavelength, 8 * wavelength, spacing=wavelength / 8)
x, y = panel.centroids[:, 0], panel.centroids[:, 1]
ids = np.where(x < 0, 0, 1) + np.where(y < 0, 0, 2)                # 0..3, one per quadrant
table = {0: lem.PEC(), 1: resistive, 2: fibres, 3: absorber}
mixed = lem.Surface(panel, lem.CellMaterials(ids, table))

plotter = None
for quadrant, colour in enumerate(("lightgrey", "tan", "steelblue", "dimgrey")):
    part = lem.TriangleMesh(panel.vertices, panel.triangles[ids == quadrant])
    plotter = lem.plotting.plot_scene(part, plotter=plotter, mesh_color=colour, show_edges=True,
                                      title="Conductor, impedance, fibre skin and absorber")
plotter.show()

# %%
# The scattering is linear in the currents and physical optics treats each
# triangle on its own, so the mixed plate equals its four quadrants run
# separately and added. ``Physics(materials="pec")`` ignores the assigned
# materials, for a quick metal-only run of the same scene.

theta = np.linspace(0, 40, 81)
looks = dict(az_deg=30.0, el_deg=90 - theta, frequency=frequency)
together = lem.monostatic_rcs(mixed, **looks)
parts = sum(lem.monostatic_rcs(lem.Surface(lem.TriangleMesh(panel.vertices, panel.triangles[ids == q]),
                                           table[q]), **looks).s for q in range(4))
metal = lem.monostatic_rcs(mixed, physics=lem.Physics(materials="pec"), **looks)
print(f"mixed plate against the sum of its quadrants: {np.abs(together.s - parts).max() / np.abs(parts).max():.1e}")

lem.plotting.line_chart(
    theta, {"Four materials, HH": together.rcs("HH"), "Four materials, VV": together.rcs("VV"),
            "Four materials, HV": together.rcs("HV"), "All metal (materials='pec')": metal.rcs("HH")},
    styles={"All metal (materials='pec')": "--"},
    x_label="Angle from broadside (deg), cut at 30 deg azimuth", y_label="RCS (dBsm)", y_range=(-30, 30),
    title="8 x 8 wavelength plate with four materials").show()

# %%
# Limits
# ------
# All of these are local reflection models: each triangle responds to the
# field that arrives there as an infinite flat sheet of its material would.
# The line between two materials and the rim of a coated plate are not
# treated as diffracting edges, and ``Physics(edges=True)`` and
# ``Physics(creeping=True)`` act on the perfectly conducting triangles
# only (a :class:`~lyceanem.errors.PhysicsWarning` counts the coated edges
# left out). Away from the main lobe and first sidelobes of a coated plate
# the missing edge term matters (:doc:`../theory/edges`). A stack is seen in
# reflection only: nothing is transmitted through it.
