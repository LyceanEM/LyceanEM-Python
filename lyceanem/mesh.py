"""
Meshes: simple shapes, file input and checks.

Shapes here are structured triangulations, made without gmsh, so they work
on any install. For anything else, mesh with gmsh and convert with
:func:`~lyceanem.mesh.from_gmsh`, or read a file with :func:`~lyceanem.mesh.read` (STL, OBJ, PLY, VTK, ...
through meshio; binary and ASCII STL are read natively when meshio is
missing).

Sampling. Every triangle of a scattering surface becomes one sample. Mesh
scatterers at lambda/10 or finer for accurate physical-optics currents;
lambda/4 is the coarsest that still gives usable patterns. Apertures can be
coarser (lambda/2 for array elements), see :meth:`~lyceanem.PointSet.coarsened`.
"""
from __future__ import annotations

import struct
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from .errors import GeometryError, InputError
from .primitives import PointSet, TriangleMesh


# ----------------------------------------------------------------------------
# Structured shapes
# ----------------------------------------------------------------------------
def sphere(radius: float, *, spacing: float, center: Sequence[float] = (0.0, 0.0, 0.0)) -> TriangleMesh:
    """A geodesic sphere: an icosahedron with every face split into nu^2 triangles.

    Vertices lie on the sphere and normals point outwards. ``nu`` is chosen
    so that no edge is longer than ``spacing``. The triangles are nearly
    equilateral and the mesh has no poles, which suits surface-ray tracing
    (creeping waves) and makes it the reference shape for validation against
    the Mie series [Bohren & Huffman 1983].
    """
    a, h = float(radius), _check_spacing(spacing)
    if not a > 0:
        raise InputError(f"radius must be positive; got {radius}")
    g = (1.0 + 5.0 ** 0.5) / 2.0
    v = np.array([[-1, g, 0], [1, g, 0], [-1, -g, 0], [1, -g, 0], [0, -1, g], [0, 1, g],
                  [0, -1, -g], [0, 1, -g], [g, 0, -1], [g, 0, 1], [-g, 0, -1], [-g, 0, 1]], float)
    v /= np.linalg.norm(v[0])
    f = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4],
                  [11, 10, 2], [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8],
                  [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]])
    # the longest edge of the projected subdivision is about 1.26 x (icosahedron edge / nu)
    nu = max(1, int(np.ceil(1.27 * 1.0515 * a / h)))
    ij = [(i, j) for i in range(nu + 1) for j in range(nu + 1 - i)]
    index = {p: n for n, p in enumerate(ij)}
    bary = np.array([[nu - i - j, i, j] for i, j in ij], float) / nu
    tri = [[index[i, j], index[i + 1, j], index[i, j + 1]] for i in range(nu) for j in range(nu - i)]
    tri += [[index[i + 1, j], index[i + 1, j + 1], index[i, j + 1]]
            for i in range(nu) for j in range(nu - i - 1)]
    tri = np.array(tri)
    parts = []
    for face in f:
        pts = bary @ v[face]
        parts.append((pts / np.linalg.norm(pts, axis=1, keepdims=True), tri))
    m = _join(parts)
    return TriangleMesh(m.vertices * a + np.asarray(center, float), m.triangles)


def cylinder(radius: float, length: float, *, spacing: float, caps: bool = True) -> TriangleMesh:
    """A circular cylinder along z, centred on the origin, normals outwards.

    The side is a structured grid of nearly square cells split into
    triangles; ``caps=True`` closes both ends with triangle fans refined
    towards the rim. With caps the rims are sharp 90-degree edges; without
    them they are open boundaries.
    """
    a, L, h = float(radius), float(length), _check_spacing(spacing)
    if not (a > 0 and L > 0):
        raise InputError("radius and length must be positive")
    n_phi = max(8, int(np.ceil(2 * np.pi * a / h)))
    n_z = _cells(L, h)
    phi = np.arange(n_phi) * (2 * np.pi / n_phi)
    z = np.linspace(-L / 2, L / 2, n_z + 1)
    ring = np.stack([a * np.cos(phi), a * np.sin(phi)], 1)
    verts = np.concatenate([np.c_[ring, np.full(n_phi, zz)] for zz in z])
    i0 = np.arange(n_phi)
    i1 = (i0 + 1) % n_phi
    tris = []
    for k in range(n_z):
        lo, hi = k * n_phi, (k + 1) * n_phi
        tris.append(np.stack([lo + i0, lo + i1, hi + i1], 1))
        tris.append(np.stack([lo + i0, hi + i1, hi + i0], 1))
    parts = [(verts, np.concatenate(tris))]
    if caps:
        n_r = max(1, int(np.ceil(a / h)))
        radii = a * np.arange(n_r, 0, -1) / n_r
        for zz, up in ((L / 2, True), (-L / 2, False)):
            rings = [np.c_[ring * (rr / a), np.full(n_phi, zz)] for rr in radii]
            v = np.concatenate(rings + [np.array([[0.0, 0.0, zz]])])
            t = []
            for k in range(n_r - 1):
                lo, hi = k * n_phi, (k + 1) * n_phi
                t.append(np.stack([lo + i0, hi + i1, lo + i1], 1))
                t.append(np.stack([lo + i0, hi + i0, hi + i1], 1))
            c = n_r * n_phi
            lo = (n_r - 1) * n_phi
            t.append(np.stack([lo + i0, np.full(n_phi, c), lo + i1], 1))
            t = np.concatenate(t)
            parts.append((v, t[:, ::-1] if up else t))
    return _join(parts)


def _grid_patch(origin, u, v, nu: int, nv: int):
    """Vertices and triangles of the parallelogram origin + s u + t v, nu x nv cells.

    Triangles are wound so their normal is u x v.
    """
    origin, u, v = (np.asarray(a, float) for a in (origin, u, v))
    s = np.linspace(0.0, 1.0, nu + 1)
    t = np.linspace(0.0, 1.0, nv + 1)
    S, T = np.meshgrid(s, t, indexing="ij")
    verts = origin + S[..., None] * u + T[..., None] * v
    idx = np.arange((nu + 1) * (nv + 1)).reshape(nu + 1, nv + 1)
    a, b = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel()
    c, d = idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()
    tris = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
    return verts.reshape(-1, 3), tris


def _cells(length: float, spacing: float) -> int:
    return max(1, int(np.ceil(length / spacing - 1e-9)))


def _join(parts):
    """One mesh from (vertices, triangles) parts, welding coincident vertices along shared edges."""
    verts, tris, off = [], [], 0
    for v, t in parts:
        verts.append(v)
        tris.append(t + off)
        off += len(v)
    v, t = np.vstack(verts), np.vstack(tris)
    key = np.round(v / max(np.abs(v).max(), 1e-30), 9)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    return TriangleMesh(v[first], inv.ravel()[t])


def _check_spacing(spacing: float) -> float:
    if not spacing > 0:
        raise InputError(f"spacing must be positive; got {spacing}")
    return float(spacing)


def plate(width: float, height: float, *, spacing: float, thickness: float = 0.0) -> TriangleMesh:
    """A rectangular plate centred on the origin, front face in z = 0 facing +z.

    Parameters
    ----------
    width, height : extent along x and y (m)
    spacing : largest triangle leg (m)
    thickness : 0 (default) gives a single front face, which scatters from
        its front only and blocks rays from both sides; a positive thickness
        gives a closed box extending to z = -thickness.
    """
    h = _check_spacing(spacing)
    nx, ny = _cells(width, h), _cells(height, h)
    front = _grid_patch((-width / 2, -height / 2, 0), (width, 0, 0), (0, height, 0), nx, ny)
    if thickness <= 0:
        return _join([front])
    return box(width, height, thickness, spacing=spacing, center=(0, 0, -thickness / 2))


def box(width: float, depth: float, height: float, *, spacing: float,
        center: Sequence[float] = (0.0, 0.0, 0.0)) -> TriangleMesh:
    """A closed box of the given x, y, z extents, outward normals."""
    h = _check_spacing(spacing)
    c = np.asarray(center, float)
    lo = c - np.array([width, depth, height]) / 2
    W, D, H = (np.array(x, float) for x in ([width, 0, 0], [0, depth, 0], [0, 0, height]))
    n = {k: _cells(L, h) for k, L in zip("xyz", (width, depth, height))}
    parts = [
        _grid_patch(lo + H, W, D, n["x"], n["y"]),          # top    (+z)
        _grid_patch(lo, D, W, n["y"], n["x"]),              # bottom (-z)
        _grid_patch(lo + D, H, W, n["z"], n["x"]),          # +y
        _grid_patch(lo, W, H, n["x"], n["z"]),              # -y
        _grid_patch(lo + W, D, H, n["y"], n["z"]),          # +x
        _grid_patch(lo, H, D, n["z"], n["y"]),              # -x
    ]
    return _join(parts)


def aperture_grid(width: float, height: float, *, spacing: float, z: float = 0.0) -> PointSet:
    """Aperture points on a rectangle centred on the origin in the plane z, facing +z.

    Cell-centred points (midpoint rule) with equal areas summing to
    width x height [Dunavant 1985], at most ``spacing`` apart.
    """
    h = _check_spacing(spacing)
    nx, ny = _cells(width, h), _cells(height, h)
    x = (np.arange(nx) + 0.5) * width / nx - width / 2
    y = (np.arange(ny) + 0.5) * height / ny - height / 2
    X, Y = np.meshgrid(x, y, indexing="ij")
    pos = np.column_stack([X.ravel(), Y.ravel(), np.full(X.size, float(z))])
    nrm = np.repeat([[0.0, 0.0, 1.0]], len(pos), axis=0)
    return PointSet(pos, nrm, np.full(len(pos), width * height / (nx * ny)))


def horn(width: float, height: float, length: float, *, wall: float, flare_deg: float,
         spacing: float) -> tuple[TriangleMesh, PointSet]:
    """A rectangular horn as a solid body behind its aperture, plus the aperture points.

    Replaces LyceanEM 0.1's ``meshedHorn``. The aperture (width along x,
    height along y) is centred on the origin facing +z; the body is a closed
    frustum from z = 0 back to z = -length, ``wall`` wider than the aperture
    on every side at the mouth and narrowing by sin(flare) towards the back.
    The body blocks rays and, if used as a structure with ``scattering >= 1``,
    scatters; the aperture carries the excitation.

    Returns
    -------
    body : TriangleMesh
    aperture : PointSet with areas, cell-centred at most ``spacing`` apart, 1 um in front of the body
    """
    h = _check_spacing(spacing)
    if min(width, height, length) <= 0 or wall < 0:
        raise InputError("horn dimensions must be positive (wall may be 0)")
    sx, sy = width / 2 + wall, height / 2 + wall
    f = np.sin(np.radians(flare_deg))
    F = np.array([[-sx, -sy, 0], [sx, -sy, 0], [sx, sy, 0], [-sx, sy, 0]], float)
    B = F * np.array([1 - f, 1 - f, 0]) + np.array([0, 0, -length])
    quads = [(F[0], F[1], F[2], F[3]),                            # mouth face, +z
             (B[0], B[3], B[2], B[1])]                            # back face, -z
    for i in range(4):                                            # sides, outward
        j = (i + 1) % 4
        quads.append((F[i], B[i], B[j], F[j]))
    body = _join([_bilinear_patch(*q, spacing=h) for q in quads])
    return body, aperture_grid(width, height, spacing=h, z=1e-6)


def _bilinear_patch(p00, p10, p11, p01, *, spacing: float):
    """A quadrilateral p00-p10-p11-p01 meshed by bilinear interpolation; normal (p10-p00) x (p01-p00)."""
    p00, p10, p11, p01 = (np.asarray(x, float) for x in (p00, p10, p11, p01))
    nu = _cells(max(np.linalg.norm(p10 - p00), np.linalg.norm(p11 - p01)), spacing)
    nv = _cells(max(np.linalg.norm(p01 - p00), np.linalg.norm(p11 - p10)), spacing)
    S, T = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1), indexing="ij")
    P = (((1 - S) * (1 - T))[..., None] * p00 + (S * (1 - T))[..., None] * p10
         + (S * T)[..., None] * p11 + ((1 - S) * T)[..., None] * p01)
    idx = np.arange((nu + 1) * (nv + 1)).reshape(nu + 1, nv + 1)
    i0, i1 = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel()
    i2, i3 = idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()
    tris = np.concatenate([np.stack([i0, i1, i2], 1), np.stack([i0, i2, i3], 1)])
    return P.reshape(-1, 3), tris


# ----------------------------------------------------------------------------
# File input
# ----------------------------------------------------------------------------
def _read_stl(path: Path) -> TriangleMesh:
    data = path.read_bytes()
    if len(data) >= 84:
        n = struct.unpack("<I", data[80:84])[0]
        if 84 + 50 * n == len(data):
            rec = np.frombuffer(data[84:], dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)),
                                                            ("a", "<u2")]), count=n)
            return _from_soup(rec["v"].astype(np.float64))
    text = data.decode("ascii", errors="replace")
    if not text.lstrip().lower().startswith("solid"):
        raise GeometryError(f"{path} is not a recognisable STL file")
    vals = [line.split()[1:4] for line in text.splitlines() if line.strip().startswith("vertex")]
    v = np.asarray(vals, float)
    if len(v) % 3:
        raise GeometryError(f"{path}: vertex count is not a multiple of 3")
    return _from_soup(v.reshape(-1, 3, 3))


def _from_soup(tri: np.ndarray) -> TriangleMesh:
    """Triangle soup (T, 3, 3) to an indexed mesh, merging identical vertices."""
    flat = tri.reshape(-1, 3)
    uniq, inv = np.unique(flat, axis=0, return_inverse=True)
    return TriangleMesh(uniq, inv.reshape(-1, 3))


def read(path, *, scale: float = 1.0) -> TriangleMesh:
    """Read a triangle mesh from a file. ``scale`` converts its units to metres (0.001 for mm).

    Uses meshio when installed (every format it reads), otherwise the
    built-in STL reader.
    """
    p = Path(path)
    if not p.exists():
        raise InputError(f"no such file: {p}")
    try:
        import meshio
    except ImportError:
        meshio = None
    if meshio is not None:
        m = TriangleMesh.from_meshio(meshio.read(p))
    elif p.suffix.lower() == ".stl":
        m = _read_stl(p)
    else:
        raise InputError(f"reading {p.suffix} files needs meshio: pip install meshio")
    if scale != 1.0:
        m = TriangleMesh(m.vertices * scale, m.triangles)
    return m


def from_gmsh(model=None) -> TriangleMesh:
    """The triangles of the current gmsh model (after ``gmsh.model.mesh.generate(2)``).

    Parameters
    ----------
    model : the ``gmsh.model`` object; default ``gmsh.model``.
    """
    import gmsh
    model = model or gmsh.model
    tags, coords, _ = model.mesh.getNodes()
    if len(tags) == 0:
        raise GeometryError("the gmsh model has no nodes; call gmsh.model.mesh.generate(2) first")
    xyz = np.asarray(coords, float).reshape(-1, 3)
    index = {int(t): i for i, t in enumerate(tags)}
    tris = []
    types, _, nodes = model.mesh.getElements(dim=2)
    for ty, nd in zip(types, nodes):
        if ty == 2:                                   # 3-node triangle
            tris.append(np.vectorize(index.get)(np.asarray(nd, np.int64)).reshape(-1, 3))
    if not tris:
        raise GeometryError("the gmsh model has no 3-node triangles")
    return TriangleMesh(xyz, np.vstack(tris))


def check(mesh: TriangleMesh, *, wavelength: Optional[float] = None) -> dict:
    """Mesh statistics and warnings relevant to a model.

    Returns a dict with triangle count, total area, edge lengths, open edges,
    and, if ``wavelength`` is given, the edge length in wavelengths with a
    note on whether it suits scattering (<= lambda/4).
    """
    tri = np.sort(mesh.triangles, axis=1)
    edges = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [0, 2]]])
    _, counts = np.unique(edges, axis=0, return_counts=True)
    e = mesh.edge_lengths
    out = {"triangles": len(mesh), "area_m2": float(mesh.areas.sum()),
           "edge_median_m": float(np.median(e)), "edge_max_m": float(e.max()),
           "open_edges": int(np.sum(counts == 1)), "non_manifold_edges": int(np.sum(counts > 2))}
    if wavelength is not None:
        out["edge_max_wavelengths"] = float(e.max() / wavelength)
        out["ok_for_scattering"] = bool(e.max() <= wavelength / 4)
    return out


__all__ = ["plate", "box", "sphere", "cylinder", "horn", "aperture_grid", "read", "from_gmsh",
           "check"]
