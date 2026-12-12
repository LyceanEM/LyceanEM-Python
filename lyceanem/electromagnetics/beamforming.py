"""
LyceanEM 0.1 beamforming and pattern display functions (temporary: removed in 0.3).

Wrappers over :mod:`lyceanem.beamforming`, :mod:`lyceanem.results` and
:mod:`lyceanem.plotting` that keep 0.1 scripts running; see
:mod:`lyceanem.legacy`. Patterns here are arrays indexed
[elevation, azimuth], or [element, elevation, azimuth] for element patterns,
with angles in degrees.

Figures are drawn with PyVista (0.1 used matplotlib): each plotting function
shows its figure, as before, and also returns the plotter.
"""
from __future__ import annotations

import numpy as np

from .. import beamforming as B
from .. import legacy as L
from ..errors import InputError, NotSupportedError
from ..grids import SphericalGrid
from ..results import DirectivityMap, ElementPatterns, FarfieldPattern
from ..scene import C0


def _grid(az_range, elev_range, n_az: int, n_el: int) -> SphericalGrid:
    az = np.linspace(-180.0, 180.0, n_az) if az_range is None else np.asarray(az_range, float)
    el = np.linspace(-90.0, 90.0, n_el) if elev_range is None else np.asarray(elev_range, float)
    return SphericalGrid(az.reshape(-1), el.reshape(-1))


def _elements(Etheta, Ephi, az_range, elev_range, positions=None, wavelength=1.0):
    et, ep = np.asarray(Etheta, complex), np.asarray(Ephi, complex)
    if et.ndim != 3 or et.shape != ep.shape:
        raise InputError("Etheta and Ephi must both have shape (elements, elevations, azimuths); "
                         f"got {et.shape} and {ep.shape}")
    grid = _grid(az_range, elev_range, et.shape[2], et.shape[1])
    if grid.shape != et.shape[1:]:
        raise InputError(f"the patterns have shape {et.shape[1:]} but the angle ranges give "
                         f"{grid.shape} (elevations, azimuths)")
    pos = np.zeros((len(et), 3)) if positions is None else np.asarray(positions, float)
    return ElementPatterns(grid, et, ep, C0 / float(wavelength), pos)


@L.deprecated("lyceanem.beamforming.wavefront_weights(positions, (az, el), wavelength=...)")
def WavefrontWeights(source_coords, steering_vector, wavelength):
    """Phase weights that steer a beam along a Cartesian steering vector.

    w_i = exp(-j k (s . r_i - max_j s . r_j)) for the unit vector s: every
    element is delayed to the wavefront through the element furthest along s
    [AT §6.3; Mailloux 2017]. These are
    :func:`lyceanem.beamforming.wavefront_weights` with the phase reference
    0.1 used (its far point at 1e9 m), so the weights match 0.1's to within
    the rounding of that distance. A zero steering vector focuses on the
    origin, as it did in 0.1.

    Parameters
    ----------
    source_coords : (N, 3) element positions in metres
    steering_vector : (3,) direction (any length)
    wavelength : metres

    Returns
    -------
    (N,) complex weights of unit magnitude
    """
    pos = np.asarray(source_coords, float).reshape(-1, 3)
    s = np.asarray(steering_vector, float).reshape(-1)
    if s.size != 3:
        raise InputError("steering_vector must have three components")
    length = float(np.linalg.norm(s))
    if length == 0:
        return ArbitaryCoherenceWeights(pos, np.zeros((1, 3)), wavelength).reshape(-1)
    s = s / length
    az, el = np.degrees(np.arctan2(s[1], s[0])), np.degrees(np.arcsin(np.clip(s[2], -1, 1)))
    w = B.wavefront_weights(pos, (az, el), wavelength=float(wavelength))
    return w / w[int(np.argmax(pos @ s))]


@L.deprecated("numpy: exp(2j pi (d - d.min()) / wavelength) for distances d to the focus")
def ArbitaryCoherenceWeights(source_coords, target_coord, wavelength):
    """Phase weights that add every element in phase at a target point (near-field focus).

    w_i = exp(+j k (d_i - min d)) with d_i the distance from element i to the
    target: each element is advanced by its extra path, the conjugate of the
    free-space phase exp(-j k d_i), which focuses the aperture in its Fresnel
    zone [Mailloux 2017; Goubau & Schwering 1961]. Returns (N, 1) complex, as
    0.1 did.
    """
    pos = np.asarray(source_coords, float).reshape(-1, 3)
    d = np.linalg.norm(pos - np.asarray(target_coord, float).reshape(1, 3), axis=1)
    return np.exp(2j * np.pi * (d - d.min()) / float(wavelength)).reshape(-1, 1)


@L.deprecated("lyceanem.beamforming.egc_weights(elements, (az, el), component=...)")
def EGCWeights(Etheta, Ephi, command_angles, polarization_switch="Etheta", az_range=None,
               elev_range=None):
    """Equal-gain-combining weights for a command direction [Brennan 1959].

    Parameters
    ----------
    Etheta, Ephi : (elements, elevations, azimuths) complex element patterns
    command_angles : (azimuth, elevation) in degrees
    polarization_switch : ``"Etheta"`` (default) or ``"Ephi"``
    az_range, elev_range : the patterns' angles in degrees (default: the full
        sphere in equal steps)

    Returns
    -------
    (elements,) complex weights: unit magnitude, the conjugate phase of each
    element's pattern at the grid point nearest the command direction.
    """
    elements = _elements(Etheta, Ephi, az_range, elev_range)
    component = "theta" if polarization_switch == "Etheta" else "phi"
    return B.egc_weights(elements, np.asarray(command_angles, float).reshape(-1)[:2],
                         component=component)


@L.deprecated("FarfieldPattern.directivity()")
def directivity_transform(Etheta, Ephi, az_range=None, elev_range=None,
                          total_solid_angle=4 * np.pi):
    """Directivity of a pattern given as E(theta), E(phi) arrays [elevation, azimuth].

    D = total_solid_angle * U / P, with U the radiation intensity and P its
    integral over the grid by the trapezoid rule in cos(el) d el d az
    (:meth:`lyceanem.FarfieldPattern.radiated_power`) [AT ch. 2]. 0.1 weighted
    its sum by sin(azimuth), which is not the solid-angle element; this is
    one of the corrections of 0.2.

    Returns
    -------
    Dtheta, Dphi, Dtot : arrays [elevation, azimuth]
    Dmax : (3,) the maximum of each
    """
    et, ep = np.asarray(Etheta, complex), np.asarray(Ephi, complex)
    grid = _grid(az_range, elev_range, et.shape[1], et.shape[0])
    pattern = FarfieldPattern(grid, et, ep, 1.0)
    power = pattern.radiated_power()
    if not power > 0:
        raise InputError("directivity_transform needs a non-zero pattern")
    d = [float(total_solid_angle) * pattern.intensity(c) / power for c in ("theta", "phi", "total")]
    return d[0], d[1], d[2], np.array([x.max() for x in d])


@L.deprecated("lyceanem.beamforming.maximum_directivity_map(lyceanem.element_farfields(...))")
def MaximumDirectivityMap(Etheta, Ephi, source_coords, wavelength, az_range=None, elev_range=None,
                          az_index=None, elev_index=None, forming="Total",
                          total_solid_angle=4 * np.pi, phase_resolution=24):
    """The best directivity reached when the array is steered to every direction of its grid.

    A wrapper over :func:`lyceanem.beamforming.maximum_directivity_map`:
    wavefront and both equal-gain weight sets are tried for every command
    direction and the largest directivity in that direction is kept, per
    component. 0.1 kept the three components of whichever weight set won on
    ``forming``; here each component is its own maximum, so the ``forming``
    component is the same and the other two are never lower.

    Parameters
    ----------
    Etheta, Ephi : (elements, elevations, azimuths) complex element patterns
        on a full-sphere grid
    source_coords : meshio.Mesh of element positions (or an (N, 3) array)
    wavelength : metres
    az_range, elev_range : the patterns' angles in degrees
    az_index, elev_index : optional indices of the command directions to return
    forming : ``"Total"``, ``"Etheta"`` or ``"Ephi"``
    phase_resolution : bits; values of 12 or fewer asked 0.1 to quantise the
        weights, which 0.2 does not do

    Returns
    -------
    (elevations, azimuths, 3) float array: D(theta), D(phi), D(total).
    """
    if forming not in ("Total", "Etheta", "Ephi"):
        raise InputError("forming must be 'Total', 'Etheta' or 'Ephi'")
    if phase_resolution <= 12:
        raise NotSupportedError("quantised weights (phase_resolution <= 12) are not available in "
                                "LyceanEM 0.2; form the beams with ElementPatterns.beamform()")
    if not np.isclose(total_solid_angle, 4 * np.pi):
        raise NotSupportedError("MaximumDirectivityMap needs patterns on the full sphere in "
                                "LyceanEM 0.2 (total_solid_angle = 4 pi)")
    pos = np.asarray(source_coords.points if L.is_mesh(source_coords) else source_coords, float)
    elements = _elements(Etheta, Ephi, az_range, elev_range, pos.reshape(-1, 3), wavelength)
    dmap = B.maximum_directivity_map(elements)
    out = np.stack([dmap.d_theta, dmap.d_phi, dmap.d_total], axis=-1)
    if elev_index is not None:
        out = out[np.asarray(elev_index, int)]
    if az_index is not None:
        out = out[:, np.asarray(az_index, int)]
    return out


@L.deprecated("DirectivityMap.steering_efficiency(threshold_db=3)")
def Steering_Efficiency(Dtheta, Dphi, Dtot, first_dimension_angle, second_dimension_angle,
                        angular_coverage):
    """Percentage of the sphere where a beam map is within 3 dB of its peak.

    For maps over the full sphere (``angular_coverage`` = 4 pi) this is
    :meth:`lyceanem.DirectivityMap.steering_efficiency`: directions are
    weighted by solid angle, cos(el) d el d az, on a regular grid of the
    maps' shape. 0.1 gave every grid point the same weight, which
    over-counts the poles. For partial coverage 0.1's rule is kept: points
    within 3 dB times the cell size ``first_dimension_angle *
    second_dimension_angle`` (radians), over ``angular_coverage``.

    Returns
    -------
    setheta, sephi, setot : percentages for D(theta), D(phi) and D(total)
    """
    maps = [np.abs(np.asarray(d, float)) for d in (Dtheta, Dphi, Dtot)]
    if np.isclose(angular_coverage, 4 * np.pi) and maps[2].ndim == 2:
        n_el, n_az = maps[2].shape
        dmap = DirectivityMap(SphericalGrid(np.linspace(-180.0, 180.0, n_az),
                                            np.linspace(-90.0, 90.0, n_el)), *maps)
        return tuple(dmap.steering_efficiency(threshold_db=3.0, component=c)
                     for c in ("theta", "phi", "total"))
    cell = float(first_dimension_angle) * float(second_dimension_angle)
    out = []
    for d in maps:
        with np.errstate(divide="ignore"):
            level = 10 * np.log10(d)
        out.append(100.0 * np.sum(level >= np.nanmax(level) - 3) * cell / float(angular_coverage))
    return tuple(out)


@L.deprecated("ElementPatterns.beamform(weights) or CouplingMatrix.combine(weights)")
def Beamform(Antennas, weights):
    """The field of an array from the sampled fields of its elements and complex weights.

    Parameters
    ----------
    Antennas : list of meshio meshes sharing their points, each with
        ``Ex-Real`` ... ``Ez-Imag`` point data for one element
    weights : one complex weight per element

    Returns
    -------
    meshio.Mesh with the points, cells and ``Normals`` of the first element
    and the weighted sum of the fields.
    """
    from .emfunctions import extract_electric_fields, update_electric_fields
    w = np.asarray(weights, complex).reshape(-1)
    if len(w) != len(Antennas):
        raise InputError(f"{len(w)} weights for {len(Antennas)} element fields")
    total = sum(w[i] * extract_electric_fields(a) for i, a in enumerate(Antennas))
    m = L.meshio()
    first = Antennas[0]
    out = m.Mesh(np.asarray(first.points, float), [(k, d) for k, d in L._blocks(first)])
    if "Normals" in first.point_data:
        out.point_data["Normals"] = np.asarray(first.point_data["Normals"])
    update_electric_fields(out, total[:, 0], total[:, 1], total[:, 2])
    for key in list(out.point_data):
        if key != "Normals":
            out.point_data[key] = out.point_data[key].ravel()
    return out


@L.deprecated("lyceanem.plotting.plot_pattern(), plot_pattern_3d() or plot_map()")
def PatternPlot(data, az, elev, pattern_min=-40, plot_max=0.0, plottype="Polar",
                logtype="amplitude", ticknum=6, title_text=None):
    """Plot a pattern in dB over azimuth and elevation, and show it.

    Parameters
    ----------
    data : (elevations, azimuths) array, amplitude or power
    az, elev : the angles of every entry in degrees (meshgrids, as in 0.1)
    pattern_min : lowest level shown, dB
    plot_max : highest level shown; 0 (default) normalises to the peak
    plottype : ``"Polar"`` (a 3D surface whose radius is the level),
        ``"Contour"`` or ``"Cartesian-Surf"`` (both a flat map)
    logtype : ``"amplitude"`` (20 log10) or ``"power"`` (10 log10)
    ticknum : accepted for compatibility; PyVista chooses the ticks
    title_text : str, optional

    Returns
    -------
    pyvista.Plotter, after showing it (0.1 returned None).
    """
    from .. import plotting as P
    values = np.abs(np.asarray(data))
    az, elev = np.asarray(az, float), np.asarray(elev, float)
    if values.ndim != 2 or az.shape != values.shape or elev.shape != values.shape:
        raise InputError("data, az and elev must share one (elevations, azimuths) shape")
    with np.errstate(divide="ignore"):
        level = (10.0 if logtype == "power" else 20.0) * np.log10(values)
    if plot_max == 0.0:
        level = level - np.nanmax(level[np.isfinite(level)]) if np.isfinite(level).any() else level
        label = "Normalised level (dB)"
    else:
        label = "Level (dB)"
    lo, hi = float(pattern_min), float(plot_max)
    level = np.clip(np.nan_to_num(level, nan=lo, neginf=lo), lo, hi)
    if plottype == "Polar":
        pv = L.pyvista()
        r = (level - lo) / max(hi - lo, 1e-12)
        A, E = np.radians(az), np.radians(elev)
        grid = pv.StructuredGrid(r * np.cos(E) * np.cos(A), r * np.cos(E) * np.sin(A),
                                 r * np.sin(E))
        grid.point_data[label] = level.ravel(order="F")
        pl = pv.Plotter()
        pl.add_mesh(grid, scalars=label, clim=[lo, hi], smooth_shading=True,
                    scalar_bar_args={"title": label, "vertical": True})
        pl.add_axes()
        if title_text:
            pl.add_title(str(title_text), font_size=12)
    elif plottype in ("Contour", "Cartesian-Surf"):
        pl = P.plot_map(az[0, :], elev[:, 0], level, x_label="Azimuth (deg)",
                        y_label="Elevation (deg)", scalar_label=label, clim=(lo, hi),
                        contours=np.arange(hi - 3.0, lo, -3.0) if plottype == "Contour" else None,
                        title=None if title_text is None else str(title_text))
    else:
        raise InputError("plottype must be 'Polar', 'Cartesian-Surf' or 'Contour'")
    pl.show()
    return pl


@L.deprecated("lyceanem.plotting.plot_pattern_3d() or FarfieldPattern.to_pyvista()")
def create_display_mesh(field_data, field_radius=1.0, label="Poynting_Vector_(Magnitude_(W/m2))",
                        log_type="power", plot_max=None, dynamic_range=40):
    """A PyVista surface whose radius shows a quantity in dB, for plotting a sampled pattern.

    Every point moves along its ``Normals`` to a distance proportional to
    its level above (peak - ``dynamic_range``), the peak at ``field_radius``
    from the centre of the mesh. (0.1 divided by the scale floor in dB
    instead of the dynamic range, so its radii depended on ``plot_max``.)

    Parameters
    ----------
    field_data : meshio.Mesh with triangles, ``Normals`` and ``label`` point data
    field_radius : radius of the peak (m)
    label : the point data to show; two columns are read as real and imaginary parts
    log_type : ``"power"`` (10 log10) or ``"amplitude"`` (20 log10)
    plot_max : accepted for compatibility; set the colour limits when plotting
    dynamic_range : dB shown below the peak

    Returns
    -------
    pyvista.PolyData with the mesh's point data plus ``Normed Power`` and ``Gain (dB)``.
    """
    from ..utility.mesh_functions import meshio_to_pyvista
    if label not in field_data.point_data:
        raise InputError(f"field_data has no point data {label!r}")
    if "Normals" not in field_data.point_data:
        raise InputError("create_display_mesh needs point_data['Normals']")
    if log_type not in ("power", "amplitude"):
        raise InputError("log_type must be 'power' or 'amplitude'")
    mesh = meshio_to_pyvista(field_data)
    values = np.asarray(mesh.point_data[label])
    if values.ndim > 1 and values.shape[1] > 1:
        values = np.abs(values[:, 0] + 1j * values[:, 1])
    with np.errstate(divide="ignore", invalid="ignore"):
        level = (20.0 if log_type == "amplitude" else 10.0) * np.log10(values.ravel().astype(float))
    if np.nanmax(level) <= 0.0:
        level = level - np.nanmax(level)
    span = float(dynamic_range)
    if not span > 0:
        raise InputError("dynamic_range must be positive")
    relative = np.nan_to_num(level - np.nanmax(level), nan=-span, neginf=-span)
    radius = (np.clip(relative, -span, 0.0) + span) / span * float(field_radius)
    pts = np.asarray(mesh.points, float)
    centre = 0.5 * (pts.min(axis=0) + pts.max(axis=0))
    mesh.point_data["Normed Power"] = radius
    mesh.point_data["Gain (dB)"] = level
    mesh.points = centre + np.asarray(mesh.point_data["Normals"], float) * radius.reshape(-1, 1)
    return mesh


_NO_WRAPPER = "it has no wrapper in 0.2"
__getattr__ = L.not_carried(__name__, {
    "TimeDelayWeights": "lyceanem.Steered steers with true time delay in "
                        "lyceanem.time_domain.scattering()",
    "TimeDelayBeamform": "lyceanem.Steered steers with true time delay in "
                         "lyceanem.time_domain.scattering()",
    "shift_slice": _NO_WRAPPER,
    "OAMWeights": "orbital-angular-momentum helpers were not carried into 0.2",
    "OAMFourier": "orbital-angular-momentum helpers were not carried into 0.2",
    "OAMFourierCartesian": "orbital-angular-momentum helpers were not carried into 0.2",
    "OAMFourierSpherical": "orbital-angular-momentum helpers were not carried into 0.2",
    "MaximumDirectivityMapDiscrete": "quantised weights are not available in 0.2; use "
                                     "ElementPatterns.beamform() with your own weights",
    "MaximumfieldMapDiscrete": "quantised weights are not available in 0.2; use "
                               "ElementPatterns.beamform() with your own weights",
    "WeightTruncation": "quantise with numpy: round numpy.angle(w) to the phase step",
    "AnimatedPlot": "animate with PyVista from lyceanem.plotting figures",
    "AnimatedPatterns": "animate with PyVista from lyceanem.plotting figures",
    "PatternPlot2D": "use lyceanem.plotting.plot_cut() or lyceanem.plotting.line_chart()",
    "point_directivity": _NO_WRAPPER, "EqualGainCombiningGPU": _NO_WRAPPER,
    "GPUBeamformingMap": _NO_WRAPPER,
})

__all__ = ["WavefrontWeights", "ArbitaryCoherenceWeights", "EGCWeights", "directivity_transform",
           "MaximumDirectivityMap", "Steering_Efficiency", "Beamform", "PatternPlot",
           "create_display_mesh"]
