"""
Geometry primitives: point sets, triangle meshes and rigid poses.

All three are immutable. Constructors validate once and store read-only
float64 copies; methods such as :meth:`~lyceanem.PointSet.transformed` return new
objects and never edit their inputs. Units are SI (metres); angles carry a
``_deg`` suffix.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np

from . import _validate as V
from .errors import GeometryError, GeometryWarning, InputError


# ----------------------------------------------------------------------------
# Pose
# ----------------------------------------------------------------------------
def _rot(axis: int, deg: float) -> np.ndarray:
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    i, j = [(1, 2), (2, 0), (0, 1)][axis]
    m = np.eye(3)
    m[i, i], m[i, j], m[j, i], m[j, j] = c, -s, s, c
    return m


@dataclass(frozen=True, eq=False)
class Pose:
    """A rigid transform: rotation then translation, as a 4 x 4 matrix.

    Poses compose left to right: ``a.then(b)`` applies ``a`` first. Rotations
    are about the global axes through the origin, as in the legacy
    ``mesh_rotate`` with single-axis rotation vectors.

    Examples
    --------
    >>> pose = Pose().rotated(x_deg=90).rotated(z_deg=-90).translated((2.529, 0, 0))
    """

    matrix: np.ndarray = field(default_factory=lambda: np.eye(4))

    def __post_init__(self) -> None:
        m = np.array(self.matrix, dtype=np.float64, copy=True)
        if m.shape != (4, 4):
            raise InputError(f"Pose matrix must be 4 x 4; got {m.shape}")
        r = m[:3, :3]
        if not np.allclose(r @ r.T, np.eye(3), atol=1e-9) or not np.isclose(np.linalg.det(r), 1.0):
            raise InputError("Pose rotation part must be a proper rotation (orthonormal, det +1)")
        m.flags.writeable = False
        object.__setattr__(self, "matrix", m)

    @classmethod
    def from_euler(cls, x_deg: float = 0.0, y_deg: float = 0.0, z_deg: float = 0.0) -> Pose:
        """Rotate about global x, then global y, then global z (extrinsic xyz, degrees)."""
        m = np.eye(4)
        m[:3, :3] = _rot(2, z_deg) @ _rot(1, y_deg) @ _rot(0, x_deg)
        return cls(m)

    @classmethod
    def from_translation(cls, offset: Sequence[float]) -> Pose:
        """Translate by ``offset`` (metres)."""
        m = np.eye(4)
        m[:3, 3] = np.asarray(offset, dtype=float).reshape(3)
        return cls(m)

    def then(self, other: Pose) -> Pose:
        """This pose followed by ``other``."""
        return Pose(other.matrix @ self.matrix)

    def rotated(self, *, x_deg: float = 0.0, y_deg: float = 0.0, z_deg: float = 0.0) -> Pose:
        """This pose followed by a rotation about the global axes."""
        return self.then(Pose.from_euler(x_deg, y_deg, z_deg))

    def translated(self, offset: Sequence[float]) -> Pose:
        """This pose followed by a translation."""
        return self.then(Pose.from_translation(offset))

    def inverse(self) -> Pose:
        return Pose(np.linalg.inv(self.matrix))

    def apply(self, xyz: np.ndarray) -> np.ndarray:
        """Transform positions (N, 3)."""
        return np.asarray(xyz, float) @ self.matrix[:3, :3].T + self.matrix[:3, 3]

    def rotate(self, v: np.ndarray) -> np.ndarray:
        """Rotate directions (N, 3) (no translation)."""
        return np.asarray(v, float) @ self.matrix[:3, :3].T

    @property
    def is_identity(self) -> bool:
        return bool(np.allclose(self.matrix, np.eye(4)))


# ----------------------------------------------------------------------------
# PointSet
# ----------------------------------------------------------------------------
@dataclass(frozen=True, eq=False)
class PointSet:
    """Points with unit normals and optional areas: apertures, scatter samples, observers.

    Parameters
    ----------
    positions : (N, 3) array, metres, in the set's frame
    normals : (N, 3) array, normalised on construction
    areas : (N,) array of m^2, optional. Sources need areas: each point is a
        quadrature node of the aperture integral with weight ``areas[i]``
        [Dunavant 1985]. Observers do not.
    origin : (3,) float64, the global position of the set's frame origin.
        Leave at zero for scenes a few kilometres across; for long paths
        (space to ground) give each set its own origin so only small offsets
        reach float32 (see :doc:`/user_guide/long_paths`).
    """

    positions: np.ndarray
    normals: np.ndarray
    areas: np.ndarray | None = None
    origin: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def __post_init__(self) -> None:
        pos = V.points3(self.positions, "positions")
        object.__setattr__(self, "positions", pos)
        object.__setattr__(self, "normals", V.unit_vectors(self.normals, "normals", len(pos)))
        if self.areas is not None:
            object.__setattr__(self, "areas", V.positive(self.areas, "areas", len(pos)))
        org = np.array(self.origin, dtype=np.float64, copy=True).reshape(3)
        org.flags.writeable = False
        object.__setattr__(self, "origin", org)

    def __len__(self) -> int:
        return len(self.positions)

    def __repr__(self) -> str:
        a = "" if self.areas is None else f", total area {self.areas.sum():.4g} m^2"
        return f"PointSet({len(self)} points{a})"

    @property
    def world_positions(self) -> np.ndarray:
        """Positions in global coordinates (frame origin added), float64."""
        return self.positions + self.origin

    def transformed(self, pose: Pose) -> PointSet:
        """A new set with the pose applied in its frame (positions and normals)."""
        return PointSet(pose.apply(self.positions), pose.rotate(self.normals), self.areas,
                        self.origin)

    def with_areas(self, areas: np.ndarray | float) -> PointSet:
        """A copy with new areas (a scalar applies to every point)."""
        a = np.broadcast_to(np.asarray(areas, float), (len(self),))
        return PointSet(self.positions, self.normals, a, self.origin)

    def local_frames(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Local (u, v, n) unit vectors at every point, each (N, 3).

        Convention (unchanged from LyceanEM 0.1, ``vector_mapping``): n is the
        normal; u = z x n / norm(z x n), or x x n / norm(x x n) when n is parallel to z;
        v = n x u. Polarisations given with ``frame="local"`` are (u, v, n)
        components, so they follow the surface and rotate with the antenna.
        """
        n = self.normals
        z = np.array([0.0, 0.0, 1.0])
        x = np.array([1.0, 0.0, 0.0])
        u = np.cross(z, n)
        par = np.linalg.norm(u, axis=1) < 1e-12
        if par.any():
            u[par] = np.cross(x, n[par])
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        v = np.cross(n, u)
        return u, v, n

    def coarsened(self, spacing: float) -> PointSet:
        """Merge points into cells of edge ``spacing``: area-weighted positions and normals.

        Useful to bring a finely meshed aperture to the sampling a model needs
        (lambda/4 to lambda/2 for array elements). Points in one cell with
        opposing normals are kept apart by also binning on the normal octant.
        Total area is preserved.
        """
        if self.areas is None:
            raise InputError("coarsened() needs areas")
        p, n, a = self.positions, self.normals, self.areas
        cell = np.floor((p - p.min(axis=0)) / float(spacing)).astype(np.int64)
        octant = (n > 0).astype(np.int64) @ np.array([1, 2, 4])
        key = np.column_stack([cell, octant])
        _, inv = np.unique(key, axis=0, return_inverse=True)
        inv = inv.ravel()
        m = inv.max() + 1
        area = np.bincount(inv, weights=a, minlength=m)
        pos = np.column_stack([np.bincount(inv, weights=a * p[:, k], minlength=m) for k in range(3)])
        nrm = np.column_stack([np.bincount(inv, weights=a * n[:, k], minlength=m) for k in range(3)])
        return PointSet(pos / area[:, None], nrm, area, self.origin)

    @staticmethod
    def merge(sets: Iterable[PointSet]) -> PointSet:
        """Concatenate point sets that share a frame origin."""
        sets = list(sets)
        if not sets:
            raise InputError("merge() needs at least one PointSet")
        if any(not np.array_equal(s.origin, sets[0].origin) for s in sets):
            raise InputError("merge() needs point sets with the same frame origin")
        areas = None
        if all(s.areas is not None for s in sets):
            areas = np.concatenate([s.areas for s in sets])
        return PointSet(np.concatenate([s.positions for s in sets]),
                        np.concatenate([s.normals for s in sets]), areas, sets[0].origin)

    @classmethod
    def from_meshio(cls, mesh) -> PointSet:
        """Points, ``Normals`` and optional ``Area`` from a meshio mesh (LyceanEM 0.1 keys)."""
        pd = mesh.point_data
        if "Normals" not in pd:
            raise InputError("mesh is missing point_data['Normals']")
        return cls(np.asarray(mesh.points), np.asarray(pd["Normals"]),
                   None if "Area" not in pd else np.asarray(pd["Area"]))

    def to_pyvista(self):
        """A PyVista PolyData; see :func:`lyceanem.plotting.to_pyvista`."""
        from .plotting import to_pyvista
        return to_pyvista(self)

    def to_meshio(self):
        """A meshio point cloud with ``Normals`` and ``Area`` point data (needs meshio)."""
        import meshio
        pd = {"Normals": np.array(self.normals)}
        if self.areas is not None:
            pd["Area"] = np.array(self.areas)
        return meshio.Mesh(np.array(self.world_positions),
                           [("vertex", np.arange(len(self)).reshape(-1, 1))], point_data=pd)


# ----------------------------------------------------------------------------
# TriangleMesh
# ----------------------------------------------------------------------------
@dataclass(frozen=True, eq=False)
class TriangleMesh:
    """A triangulated surface: vertices (V, 3) in metres and triangles (T, 3) indices.

    Triangle winding sets the face normal by the right-hand rule; that side is
    lit and radiates in physical optics. Meshes block rays from both sides.
    Zero-area triangles are dropped with a :class:`~lyceanem.errors.GeometryWarning`.
    """

    vertices: np.ndarray
    triangles: np.ndarray
    origin: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def __post_init__(self) -> None:
        import warnings
        v = V.points3(self.vertices, "vertices")
        t = V.triangles(self.triangles, len(v))
        cr = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
        bad = np.linalg.norm(cr, axis=1) == 0
        if bad.any():
            warnings.warn(f"dropping {int(bad.sum())} zero-area triangles", GeometryWarning,
                          stacklevel=3)
            t = t[~bad]
            t.flags.writeable = False
        if len(t) == 0:
            raise GeometryError("mesh has no triangles with non-zero area")
        object.__setattr__(self, "vertices", v)
        object.__setattr__(self, "triangles", t)
        org = np.array(self.origin, dtype=np.float64, copy=True).reshape(3)
        org.flags.writeable = False
        object.__setattr__(self, "origin", org)

    def __len__(self) -> int:
        return len(self.triangles)

    def __repr__(self) -> str:
        return f"TriangleMesh({len(self)} triangles, area {self.areas.sum():.4g} m^2)"

    def _corners(self):
        t = self.triangles
        return self.vertices[t[:, 0]], self.vertices[t[:, 1]], self.vertices[t[:, 2]]

    @property
    def areas(self) -> np.ndarray:
        """Triangle areas (T,), m^2."""
        v0, v1, v2 = self._corners()
        return 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)

    @property
    def normals(self) -> np.ndarray:
        """Unit face normals (T, 3) by the right-hand rule."""
        v0, v1, v2 = self._corners()
        cr = np.cross(v1 - v0, v2 - v0)
        return cr / np.linalg.norm(cr, axis=1, keepdims=True)

    @property
    def centroids(self) -> np.ndarray:
        v0, v1, v2 = self._corners()
        return (v0 + v1 + v2) / 3.0

    @property
    def edge_lengths(self) -> np.ndarray:
        """All triangle edge lengths (3T,)."""
        v0, v1, v2 = self._corners()
        return np.concatenate([np.linalg.norm(v1 - v0, axis=1), np.linalg.norm(v2 - v1, axis=1),
                               np.linalg.norm(v0 - v2, axis=1)])

    def samples(self, lift: float = 1e-4) -> PointSet:
        """One sample per triangle: centroid lifted along the normal, normal, area.

        The centroid rule is the degree-1 triangle quadrature [Dunavant
        1985], error O(h^2); the lift (default 0.1 mm) keeps shadow rays from
        hitting the sample's own triangle [PBRT ch. 6].
        """
        n = self.normals
        return PointSet(self.centroids + lift * n, n, self.areas, self.origin)

    def transformed(self, pose: Pose) -> TriangleMesh:
        """A new mesh with the pose applied in its frame."""
        return TriangleMesh(pose.apply(self.vertices), self.triangles, self.origin)

    def flipped(self) -> TriangleMesh:
        """The same surface with every normal reversed."""
        return TriangleMesh(self.vertices, self.triangles[:, ::-1], self.origin)

    @staticmethod
    def merge(meshes: Iterable[TriangleMesh]) -> TriangleMesh:
        """One mesh from several that share a frame origin (indices offset correctly)."""
        meshes = list(meshes)
        if not meshes:
            raise InputError("merge() needs at least one TriangleMesh")
        if any(not np.array_equal(m.origin, meshes[0].origin) for m in meshes):
            raise InputError("merge() needs meshes with the same frame origin")
        verts, tris, off = [], [], 0
        for m in meshes:
            verts.append(m.vertices)
            tris.append(m.triangles.astype(np.int64) + off)
            off += len(m.vertices)
        return TriangleMesh(np.concatenate(verts), np.concatenate(tris), meshes[0].origin)

    @classmethod
    def from_meshio(cls, mesh) -> TriangleMesh:
        """Every triangle block of a meshio mesh."""
        blocks = [np.asarray(b.data) for b in mesh.cells if b.type == "triangle"]
        if not blocks:
            raise GeometryError("meshio mesh has no triangle cells")
        return cls(np.asarray(mesh.points), np.vstack(blocks))

    def to_pyvista(self):
        """A PyVista PolyData; see :func:`lyceanem.plotting.to_pyvista`."""
        from .plotting import to_pyvista
        return to_pyvista(self)

    def to_meshio(self):
        """A meshio triangle mesh with face ``Normals`` and ``Area`` cell data (needs meshio)."""
        import meshio
        return meshio.Mesh(np.array(self.vertices + self.origin), [("triangle", np.array(self.triangles))],
                           cell_data={"Normals": [self.normals], "Area": [self.areas]})


__all__ = ["Pose", "PointSet", "TriangleMesh"]
