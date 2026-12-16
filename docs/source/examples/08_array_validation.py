"""
Antenna Array Validation
=========================

A 32-element panel array (8 by 4 patches, 43 mm apart, on a 345.5 by
170.5 mm ground plate) modelled on the measurement positions of an anechoic
chamber, and compared with the measured element patterns.

The measurements are in ``Panel_Array_Measurements.hdf5`` from
https://osf.io/64yaj/ (place it next to this script; reading it needs
``h5py``). Without the file the example models the panel on a sphere of
sample points instead and skips the comparison.
"""
from pathlib import Path

import numpy as np

import lyceanem as lem

MEASUREMENTS = Path("Panel_Array_Measurements.hdf5")


def load_measurements(path):
    """Measured element fields (n_element, n_point, 3), sample positions and areas, frequency.

    Each sample gets a third of the area of every triangle of the measurement
    surface that meets there. A sample on no triangle of non-zero area (a
    repeated position, such as a pole an azimuth-elevation scan visits at
    every azimuth, which the triangulation uses once) stands for no part of
    the surface, so it is left out. LyceanEM 0.1 kept such samples with zero
    area, where they added nothing to the radiated power either.
    """
    import h5py
    with h5py.File(path, "r") as f:
        positions = f["Sample Positions"]["Field Positions"][:, :]
        triangles = f["Sample Positions"]["Triangles"][:, :]
        n = f["Metadata"]["Element Positions"][:].shape[0]
        fields = np.stack([f["Fields"][f"Element {i}"][:, 2:] for i in range(n)])
        frequency = float(f["Metadata"]["Frequency (Hz)"][()])
    surface = lem.TriangleMesh(positions, triangles)
    areas = np.zeros(len(positions))
    np.add.at(areas, surface.triangles.ravel(), np.repeat(surface.areas / 3, 3))
    keep = (areas > 0) & np.isfinite(fields).all(axis=(0, 2))
    if not keep.all():
        print(f"{np.count_nonzero(~keep)} of {len(keep)} sample positions are on no triangle "
              "of the measurement surface (or have no finite field) and are left out")
    return fields[:, keep], positions[keep], areas[keep], frequency


# %%
# Measurements or a sphere of samples
# -----------------------------------
# The sample normals point away from the centre of the sample positions, as
# in LyceanEM 0.1, so the power through each sample is S . n.

if MEASUREMENTS.exists():
    measured, sample_positions, sample_areas, frequency = load_measurements(MEASUREMENTS)
    centre = sample_positions.mean(axis=0)
    sinks = lem.PointSet(sample_positions, sample_positions - centre, areas=sample_areas)
else:
    print(f"{MEASUREMENTS} not found: modelling on a 2 m sphere without comparison")
    measured = None
    frequency = 3.5e9                      # 43 mm is half a wavelength at 3.5 GHz
    centre = np.zeros(3)
    sinks = lem.SphericalGrid.regular(3.0).points(2.0)
wavelength = lem.C0 / frequency

# %%
# The panel
# ---------
# Element points in the same order as the measurement file (rows of 8
# along x), 1 um above a 5 mm thick plate meshed at half a wavelength.

x, y = np.meshgrid(np.linspace(-0.1505, 0.1505, 8), np.linspace(-0.0645, 0.0645, 4))
element_positions = np.column_stack([x.ravel(), y.ravel(), np.full(x.size, 1e-6)])
elements = lem.PointSet(element_positions, np.tile([0.0, 0.0, 1.0], (32, 1)),
                        areas=np.full(32, 43e-3 ** 2))
plate = lem.mesh.box(345.5e-3, 170.5e-3, 5e-3, spacing=wavelength / 2, center=(0, 0, -2.5e-3))
panel = lem.Antenna(aperture=elements, structure=plate)
lem.plotting.plot_scene(panel, normals=True, title="32-element panel").show()

# %%
# Excitation
# ----------
# Every element polarised along its local u axis (-y for a panel facing
# +z) and steered to broadside with wavefront phases.

excitation = lem.Steered((1, 0, 0), direction_deg=(0, 90), frame="local")

# %%
# Model
# -----
# :func:`lyceanem.coupling` gives the field of every element at every sink,
# so the array field for any weights is a weighted sum, just as for the
# measured element patterns.

coupling = lem.coupling(panel, sinks, excitation=excitation, frequency=frequency)
weights = np.ones(32)
simulated = coupling.combine(weights)
D_sim = simulated.directivity(center=centre)
print(f"Simulated maximum directivity {10 * np.log10(D_sim.max()):.1f} dBi")

# %%
# The same result comes from :func:`lyceanem.scattering` in one call.

direct = lem.scattering(panel, sinks, excitation=excitation, frequency=frequency)
print("coupling.combine == scattering:", np.allclose(direct.e, simulated.e))

# %%
# Comparison with the measurements
# --------------------------------
# The measured array pattern is the same weighted sum of the measured element
# fields. Only E was measured; in the far field H = n x E / eta along the
# outward normal. Directivity uses each sample's area on the measurement
# surface.

if measured is not None:
    e_meas = np.tensordot(weights, measured, 1)
    meas = lem.FieldAtPoints(sinks, e_meas, np.cross(sinks.normals, e_meas) / 376.730313412,
                             frequency)
    D_meas = meas.directivity(center=centre)
    print(f"Measured maximum directivity {10 * np.log10(D_meas.max()):.1f} dBi")
    print(f"Correlation {np.corrcoef(D_sim, D_meas)[0, 1]:.3f} between measurement and simulation")
else:
    grid = lem.SphericalGrid.regular(3.0)
    d = 10 * np.log10(np.maximum(D_sim.reshape(grid.shape), 1e-6))
    top = float(np.ceil(d.max()))
    lem.plotting.plot_map(grid.az_deg, grid.el_deg, d, x_label="Azimuth (deg)",
                          y_label="Elevation (deg)", scalar_label="Directivity (dBi)",
                          clim=(top - 40, top), contours=np.arange(top - 40, top, 3),
                          title=f"Panel directivity on a 2 m sphere, peak {d.max():.1f} dBi").show()

# %%
# The simulated field on the measurement sphere, in 3D.

simulated.plot(title="Simulated |E| on the 2 m measurement sphere").show()
