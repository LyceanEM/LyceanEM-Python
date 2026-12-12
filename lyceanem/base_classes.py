"""
LyceanEM 0.1 container classes (temporary: removed in 0.3).

``structures``, ``points``, ``antenna_structures`` and ``antenna_pattern``
keep 0.1 scripts running; see :mod:`lyceanem.legacy`. They hold meshio
meshes and are edited in place, as in 0.1. Their 0.2 replacements are
immutable: :class:`lyceanem.TriangleMesh`, :class:`lyceanem.PointSet`,
:class:`lyceanem.Antenna` and :class:`lyceanem.FarfieldPattern`.
"""
from __future__ import annotations

import numpy as np

from . import legacy as L
from .errors import InputError, NotSupportedError
from .grids import SphericalGrid
from .results import FarfieldPattern


class object3d:
    """Base of the 0.1 classes: a 4 x 4 pose applied when geometry is exported."""

    def __init__(self):
        self.pose = np.eye(4)

    def _set_pose(self, rotation: np.ndarray, replace: bool) -> np.ndarray:
        transform = np.eye(4)
        transform[:3, :3] = rotation
        self.pose = transform if replace else self.pose @ transform
        return self.pose

    def rotate_euler(self, x, y, z, degrees=True, replace=True):
        """Set (or post-multiply) the pose by a rotation about x, then y, then z (extrinsic)."""
        from scipy.spatial.transform import Rotation
        return self._set_pose(Rotation.from_euler("xyz", [x, y, z], degrees=degrees).as_matrix(),
                              replace)

    def rotate_matrix(self, new_axes, replace=True):
        """Set (or post-multiply) the pose by a 3 x 3 rotation matrix."""
        from scipy.spatial.transform import Rotation
        return self._set_pose(Rotation.from_matrix(np.asarray(new_axes, float)).as_matrix(),
                              replace)

    def _posed(self, mesh):
        """``mesh`` with this object's pose applied (the mesh itself for the identity)."""
        if np.allclose(self.pose, np.eye(4)):
            return mesh
        from .geometry.geometryfunctions import mesh_transform
        return mesh_transform(mesh, self.pose, False)


def _rotate(meshes: list, rotation, centre) -> None:
    from .geometry.geometryfunctions import mesh_rotate
    for i, mesh in enumerate(meshes):
        if mesh is not None:
            meshes[i] = mesh_rotate(mesh, np.asarray(rotation, float), centre)


def _translate(meshes: list, vector) -> None:
    from .geometry.geometryfunctions import mesh_translate
    for i, mesh in enumerate(meshes):
        if mesh is not None:
            meshes[i] = mesh_translate(mesh, vector)


@L.deprecated_class("lyceanem.PointSet (PointSet.from_meshio(mesh), PointSet.merge([...]))")
class points(object3d):
    """A collection of meshio point clouds that move together (0.1's aperture container).

    Parameters
    ----------
    points : list of meshio.Mesh, each with ``Normals`` (and usually ``Area``) point data
    """

    def __init__(self, points=None):
        super().__init__()
        self.points = [p for p in (points or []) if p is not None]

    def remove_points(self, deletion_index):
        """Remove the point clouds at these list positions."""
        for i in sorted((int(k) for k in deletion_index), reverse=True):
            self.points.pop(i)

    def add_points(self, new_points):
        """Append a meshio point cloud."""
        self.points.append(new_points)

    def create_points(self, points, normals):
        """Append a point cloud made from (N, 3) positions and normals."""
        self.add_points(L.point_cloud(np.asarray(points, float).reshape(-1, 3),
                                      np.asarray(normals, float).reshape(-1, 3)))

    def rotate_points(self, rotation_vector, rotation_centre=None):
        """Rotate every point cloud by a rotation vector (radians) or 3 x 3 matrix, in place."""
        _rotate(self.points, rotation_vector, rotation_centre)

    def translate_points(self, vector):
        """Translate every point cloud by a vector (metres), in place."""
        _translate(self.points, vector)

    def export_points(self, point_index=None):
        """One meshio point cloud of the selected clouds (default all), pose applied.

        Point data present on every selected cloud is concatenated; data with
        one value per point comes back with shape (N, 1), as in 0.1.
        """
        chosen = self.points if point_index is None else [self.points[int(i)] for i in point_index]
        if not chosen:
            raise InputError("this points object is empty")
        xyz = np.concatenate([np.asarray(m.points, float).reshape(-1, 3) for m in chosen])
        data = {}
        for key in chosen[0].point_data.keys():
            if all(key in m.point_data for m in chosen):
                parts = [np.asarray(m.point_data[key]) for m in chosen]
                data[key] = np.concatenate([p.reshape(-1, 1) if p.ndim < 2 else p for p in parts])
        combined = L.meshio().Mesh(xyz, L.vertex_cells(len(xyz)), point_data=data)
        return self._posed(combined)


@L.deprecated_class("lyceanem.TriangleMesh (TriangleMesh.from_meshio(mesh)) in an "
                    "lyceanem.Environment or as an Antenna structure")
class structures(object3d):
    """A collection of meshio triangle meshes that move together (0.1's solids container).

    Parameters
    ----------
    solids : list of meshio.Mesh
    """

    def __init__(self, solids=None):
        super().__init__()
        self.solids = [s for s in (solids or []) if s is not None]

    def remove_structure(self, deletion_index):
        """Remove the solids at these list positions."""
        for i in sorted((int(k) for k in deletion_index), reverse=True):
            self.solids.pop(i)

    def add_structure(self, new_solids):
        """Append a meshio triangle mesh."""
        self.solids.append(new_solids)

    def rotate_structures(self, rotation_matrix, rotation_centre=None):
        """Rotate every solid by a rotation vector (radians) or 3 x 3 matrix, in place."""
        _rotate(self.solids, rotation_matrix, rotation_centre)

    def translate_structures(self, vector):
        """Translate every solid by a vector (metres), in place."""
        _translate(self.solids, vector)

    def _world_solids(self) -> list:
        return [self._posed(s) for s in self.solids]

    def export_combined_meshio(self):
        """One meshio triangle mesh of every solid, pose applied, with point and cell normals."""
        tm = L.to_triangle_meshes(self)
        if not tm:
            raise InputError("this structures object holds no triangle meshes")
        return L.from_triangle_mesh(L.TriangleMesh.merge(tm))

    def triangles_base_raycaster(self):
        raise NotSupportedError("0.1's triangle_t arrays fed its ray tracer; LyceanEM 0.2 takes "
                                "the meshes themselves (lyceanem.legacy.to_triangle_meshes)")


@L.deprecated_class("lyceanem.Antenna(aperture=PointSet, structure=TriangleMesh)")
class antenna_structures(object3d):
    """An antenna in 0.1 form: aperture points and the structure they sit on, moving together.

    Parameters
    ----------
    structures : :class:`structures`
    points : :class:`points`
    """

    def __init__(self, structures, points):
        super().__init__()
        self.structures = structures
        self.points = points

    def export_all_points(self, point_index=None):
        """The aperture as one meshio point cloud in global coordinates."""
        return self._posed(self.points.export_points(point_index=point_index))

    def excitation_function(self, desired_e_vector, point_index=None, phase_shift="none",
                            wavelength=1.0, steering_vector=None, transmit_power=1.0,
                            local_projection=True):
        """Aperture field for a polarisation, a beam and a transmit power.

        See :func:`lyceanem.electromagnetics.emfunctions.excitation_function`,
        which this calls with the antenna's exported points.
        """
        from .electromagnetics.emfunctions import excitation_function
        return excitation_function(self.export_all_points(point_index), desired_e_vector,
                                   phase_shift=phase_shift, wavelength=wavelength,
                                   steering_vector=steering_vector, transmit_power=transmit_power,
                                   local_projection=local_projection)

    def _world_solids(self) -> list:
        return [self._posed(s) for s in self.structures._world_solids()]

    def export_all_structures(self):
        """The structure's solids as a list of meshio meshes in global coordinates.

        0.1 wrote the transformed meshes back into the antenna, so a pose
        other than the identity was applied again on every call; here the
        stored meshes are left alone.
        """
        return self._world_solids()

    def rotate_antenna(self, rotation_vector, rotation_centre=None):
        """Rotate structure and aperture together, in place (rotation vector or 3 x 3 matrix)."""
        self.structures.rotate_structures(rotation_vector, rotation_centre)
        self.points.rotate_points(rotation_vector, rotation_centre)

    def translate_antenna(self, translation_vector):
        """Translate structure and aperture together, in place."""
        self.structures.translate_structures(translation_vector)
        self.points.translate_points(translation_vector)

    def pyvista_export(self):
        """(aperture meshes, structure meshes) as lists of PyVista PolyData."""
        from .utility.mesh_functions import meshio_to_pyvista
        return ([meshio_to_pyvista(self.export_all_points())],
                [meshio_to_pyvista(s) for s in self.export_all_structures()])

    def to_antenna(self):
        """This antenna as a 0.2 :class:`lyceanem.Antenna` (the first step of migrating a script)."""
        solids = L.to_triangle_meshes(self)
        return L.Antenna(aperture=L.to_point_set(self.export_all_points()),
                         structure=L.TriangleMesh.merge(solids) if solids else None)


@L.deprecated_class("lyceanem.FarfieldPattern, as lyceanem.farfield() returns it")
class antenna_pattern(object3d):
    """A far-field pattern on a regular azimuth-elevation grid, in 0.1 form.

    Parameters
    ----------
    azimuth_resolution, elevation_resolution : number of azimuths over
        [-180, 180] and of elevations over [-90, 90] degrees
    pattern_frequency : Hz
    arbitary_pattern : fill the pattern on construction
    arbitary_pattern_type : ``"isotropic"``, ``"xhalfspace"``, ``"yhalfspace"``
        or ``"zhalfspace"``
    arbitary_pattern_format : ``"Etheta/Ephi"`` or ``"ExEyEz"``

    Attributes
    ----------
    pattern : (elevations, azimuths, 2 or 3) complex array, edited in place
    az_mesh, elev_mesh : the angles of every entry in degrees
    """

    def __init__(self, azimuth_resolution=37, elevation_resolution=37, pattern_frequency=1e9,
                 arbitary_pattern=False, arbitary_pattern_type="isotropic",
                 arbitary_pattern_format="Etheta/Ephi", file_location=None):
        super().__init__()
        if file_location is not None:
            raise NotSupportedError("antenna_pattern never read pattern files; fill .pattern, or "
                                    "build a lyceanem.FarfieldPattern")
        if arbitary_pattern_format not in ("Etheta/Ephi", "ExEyEz"):
            raise InputError("arbitary_pattern_format must be 'Etheta/Ephi' or 'ExEyEz'")
        self.azimuth_resolution = int(azimuth_resolution)
        self.elevation_resolution = int(elevation_resolution)
        self.pattern_frequency = pattern_frequency
        self.arbitary_pattern_type = arbitary_pattern_type
        self.arbitary_pattern_format = arbitary_pattern_format
        self.field_radius = 1.0
        self.az_mesh, self.elev_mesh = np.meshgrid(
            np.linspace(-180, 180, self.azimuth_resolution),
            np.linspace(-90, 90, self.elevation_resolution))
        self.pattern = np.zeros((self.elevation_resolution, self.azimuth_resolution,
                                 2 if arbitary_pattern_format == "Etheta/Ephi" else 3),
                                dtype=np.complex64)
        if arbitary_pattern:
            self.initilise_pattern()

    def initilise_pattern(self):
        """Fill the first component with 1 everywhere, or over a half space.

        ``"yhalfspace"`` fills azimuths above 0 (positive y); 0.1 filled
        azimuths above 90 degrees.
        """
        az, el = self.az_mesh[0, :], self.elev_mesh[:, 0]
        kind = self.arbitary_pattern_type
        if kind == "isotropic":
            self.pattern[:, :, 0] = 1.0
        elif kind == "xhalfspace":
            self.pattern[:, np.abs(az) < 90, 0] = 1.0
        elif kind == "yhalfspace":
            self.pattern[:, az > 0, 0] = 1.0
        elif kind == "zhalfspace":
            self.pattern[el > 0, :, 0] = 1.0
        else:
            raise InputError(f"unknown arbitary_pattern_type {kind!r}")

    def _unit_vectors(self):
        grid = SphericalGrid(self.az_mesh[0, :], self.elev_mesh[:, 0])
        return grid.theta_phi_vectors()

    def transmute_pattern(self, desired_format="Etheta/Ephi"):
        """Convert the pattern between ``"Etheta/Ephi"`` and ``"ExEyEz"``, in place.

        E = E_theta theta_hat + E_phi phi_hat and its projections, with the
        unit vectors of :meth:`lyceanem.SphericalGrid.theta_phi_vectors`
        [AEE §6.7]. A radial component is dropped going to E(theta), E(phi).
        """
        if desired_format not in ("Etheta/Ephi", "ExEyEz"):
            raise NotSupportedError("antenna_pattern converts between 'Etheta/Ephi' and 'ExEyEz'")
        if desired_format == self.arbitary_pattern_format:
            return
        t, p = self._unit_vectors()
        if desired_format == "ExEyEz":
            new = self.pattern[:, :, 0:1] * t + self.pattern[:, :, 1:2] * p
        else:
            new = np.stack([np.sum(self.pattern * t, axis=-1), np.sum(self.pattern * p, axis=-1)],
                           axis=-1)
        self.pattern = new.astype(np.complex64)
        self.arbitary_pattern_format = desired_format

    def cartesian_points(self):
        """(N, 3) positions of the pattern points on the sphere of ``field_radius``."""
        grid = SphericalGrid(self.az_mesh[0, :], self.elev_mesh[:, 0])
        return (self.field_radius * grid.directions().reshape(-1, 3)).astype(np.float32)

    def to_farfield_pattern(self) -> FarfieldPattern:
        """The pattern as a 0.2 :class:`lyceanem.FarfieldPattern` (E(theta), E(phi))."""
        if self.arbitary_pattern_format == "Etheta/Ephi":
            et, ep = self.pattern[:, :, 0], self.pattern[:, :, 1]
        else:
            t, p = self._unit_vectors()
            et, ep = np.sum(self.pattern * t, axis=-1), np.sum(self.pattern * p, axis=-1)
        return FarfieldPattern(SphericalGrid(self.az_mesh[0, :], self.elev_mesh[:, 0]), et, ep,
                               float(self.pattern_frequency))

    def directivity(self):
        """Directivity of the pattern: D(theta), D(phi), D(total) and their maxima (3,).

        :meth:`lyceanem.FarfieldPattern.directivity` on the pattern's grid
        (4 pi U / P_rad, P_rad by the trapezoid rule in solid angle) [AT ch. 2].
        """
        pattern = self.to_farfield_pattern()
        d = [pattern.directivity(c) for c in ("theta", "phi", "total")]
        return d[0], d[1], d[2], np.array([x.max() for x in d])

    def pattern_mesh(self):
        """The pattern on a sphere as a meshio mesh with fields and directivity point data.

        Points follow :func:`lyceanem.geometry.targets.spherical_field`
        (azimuth fastest), with ``Ex-Real`` ... ``Ez-Imag``, the Poynting
        magnitude and ``D(theta)``, ``D(phi)``, ``D(Total)``.
        """
        from .electromagnetics.emfunctions import Directivity, PoyntingVector, update_electric_fields
        from .geometry.targets import spherical_field
        mesh = spherical_field(self.az_mesh[0, :], self.elev_mesh[:, 0], outward_normals=True,
                               field_radius=self.field_radius)
        if self.arbitary_pattern_format == "Etheta/Ephi":
            t, p = self._unit_vectors()
            xyz = self.pattern[:, :, 0:1] * t + self.pattern[:, :, 1:2] * p
        else:
            xyz = self.pattern
        update_electric_fields(mesh, xyz[:, :, 0].ravel(), xyz[:, :, 1].ravel(),
                               xyz[:, :, 2].ravel())
        for key in ("Ex-Real", "Ex-Imag", "Ey-Real", "Ey-Imag", "Ez-Real", "Ez-Imag"):
            mesh.point_data[key] = mesh.point_data[key].ravel()
        return Directivity(PoyntingVector(mesh))

    def display_pattern(self, plottype="Polar", desired_pattern="both", pattern_min=-40,
                        plot_max=0, plotengine="pyvista"):
        """Show the pattern with :func:`lyceanem.electromagnetics.beamforming.PatternPlot`.

        ``desired_pattern`` is ``"both"`` (one figure per component), a
        component name (``"Etheta"``, ``"Ephi"``, or ``"Ex"``, ``"Ey"``,
        ``"Ez"`` for a Cartesian pattern) or ``"Power"``. Figures are PyVista
        whatever ``plotengine`` says.
        """
        from .electromagnetics.beamforming import PatternPlot
        names = ("Etheta", "Ephi") if self.arbitary_pattern_format == "Etheta/Ephi" else \
            ("Ex", "Ey", "Ez")
        common = dict(pattern_min=pattern_min, plot_max=plot_max, plottype=plottype)
        if desired_pattern == "Power":
            power = np.sum(np.abs(self.pattern) ** 2, axis=-1)
            return PatternPlot(power, self.az_mesh, self.elev_mesh, logtype="power",
                               title_text="Power Pattern", **common)
        wanted = names if desired_pattern == "both" else (desired_pattern,)
        if any(w not in names for w in wanted):
            raise InputError(f"desired_pattern must be 'both', 'Power' or one of {names}")
        return [PatternPlot(self.pattern[:, :, names.index(w)], self.az_mesh, self.elev_mesh,
                            title_text=w, **common) for w in wanted]

    def rotate_pattern(self, rotation_matrix=None):
        raise NotSupportedError("antenna_pattern.rotate_pattern is not available in LyceanEM 0.2: "
                                "rotate the antenna (Antenna.rotated) and compute the pattern again")

    def resample_pattern(self, old_points, old_pattern, new_points):
        raise NotSupportedError("antenna_pattern.resample_pattern is not available in LyceanEM "
                                "0.2: compute the pattern on the grid you need")

    def resample_pattern_angular(self, new_azimuth_resolution, new_elevation_resolution):
        raise NotSupportedError("antenna_pattern.resample_pattern_angular is not available in "
                                "LyceanEM 0.2: compute the pattern on the grid you need")

    def export_pyvista_object(self):
        raise NotSupportedError("use lyceanem.plotting.to_pyvista(pattern.to_farfield_pattern())")


__getattr__ = L.not_carried(__name__, {
    "array_pattern": "use lyceanem.element_farfields() and ElementPatterns.beamform()",
})

__all__ = ["object3d", "points", "structures", "antenna_structures", "antenna_pattern"]
