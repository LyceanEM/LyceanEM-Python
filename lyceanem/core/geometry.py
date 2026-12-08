"""
Host-side geometry: test meshes, sample sets and horn apertures (NumPy).

Everything here runs once per scene on the CPU; the results are uploaded to
the device a single time and reused for every angle, frequency and hop.

Physics grounding (keys in REFERENCES.md)
-----------------------------------------
* Surface sampling: one sample per triangle at its centroid, weighted by the
  triangle area, is the degree-1 (midpoint) triangle quadrature rule
  [Dunavant 1985]. For the smooth integrands of the radiation integral its
  error falls as h^2, which the plate test confirms (0.253 -> 0.063 dB when h
  halves). Higher-order Dunavant points are the upgrade path.
* Spherical unit vectors (r, theta, phi) and the H = phi, V = theta
  polarisation basis follow [AEE §4.4, §6.7] and the backscatter
  alignment convention of [Lee & Pottier 2009].
* Horn apertures radiate through equivalent currents on the aperture plane
  (surface equivalence, Huygens' principle) [AEE §7.8; AT ch. 12-13].
"""
import numpy as np

ETA0 = 376.730313412


# ----------------------------------------------------------------------------
# Meshes
# ----------------------------------------------------------------------------
def rect_mesh(origin, u, v, nu, nv):
    """Triangulated rectangle origin + a u + b v, a, b in [0, 1]; normal = u x v.

    nu x nv cells, two triangles each, consistently wound so every face
    normal is u x v / |u x v| (right-hand rule): the side that is lit and
    radiates.
    """
    origin, u, v = (np.asarray(x, float) for x in (origin, u, v))
    a = np.linspace(0, 1, nu + 1)
    b = np.linspace(0, 1, nv + 1)
    A, B = np.meshgrid(a, b, indexing="ij")
    verts = origin + A.reshape(-1, 1) * u + B.reshape(-1, 1) * v
    idx = np.arange((nu + 1) * (nv + 1)).reshape(nu + 1, nv + 1)
    q0, q1 = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel()
    q2, q3 = idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()
    faces = np.concatenate([np.stack([q0, q1, q2], 1), np.stack([q0, q2, q3], 1)])
    return verts, faces


def plate(length_y, width_z, h):
    """One-sided plate in the x = 0 plane, normal +x, centred on the origin, mesh size <= h.

    Used for the analytic PO plate RCS test [AEE §11.3; Knott et al.].
    """
    ny, nz = max(1, int(np.ceil(length_y / h))), max(1, int(np.ceil(width_z / h)))
    return rect_mesh((0, -length_y / 2, -width_z / 2), (0, length_y, 0), (0, 0, width_z), ny, nz)


def dihedral(a, b, h):
    """90-degree dihedral, fold along z, faces in y = 0 (normal +y) and x = 0 (normal +x).

    Faces a (along the fold-normal direction) by b (along the fold). Its
    double-bounce return at 45 deg tests the multi-bounce hop: GO-PO closed
    form sigma = 8 pi (a b)^2 / lambda^2 [Knott et al.], PO-PO analysis in
    [Griesser & Balanis 1987].
    """
    na, nb = max(1, int(np.ceil(a / h))), max(1, int(np.ceil(b / h)))
    v1, f1 = rect_mesh((0, 0, -b / 2), (0, 0, b), (a, 0, 0), nb, na)     # normal +y
    v2, f2 = rect_mesh((0, 0, -b / 2), (0, a, 0), (0, 0, b), na, nb)     # normal +x
    return np.vstack([v1, v2]), np.vstack([f1, f2 + len(v1)])


def box(centre_xy, footprint, height, h):
    """Open-bottomed box (4 walls and a roof) standing on z = 0, outward normals.

    A building-like occluder for visibility tests; no physics beyond geometry.
    """
    cx, cy = centre_xy
    f, H = footprint, height
    nf, nh = max(1, int(np.ceil(f / h))), max(1, int(np.ceil(H / h)))
    x0, y0 = cx - f / 2, cy - f / 2
    X, Y, Z = np.array([f, 0, 0]), np.array([0, f, 0]), np.array([0, 0, H])
    return merge(
        rect_mesh((x0, y0, 0), Z, Y, nh, nf),            # -x wall
        rect_mesh((x0 + f, y0, 0), Y, Z, nf, nh),        # +x wall
        rect_mesh((x0, y0, 0), X, Z, nf, nh),            # -y wall
        rect_mesh((x0, y0 + f, 0), Z, X, nh, nf),        # +y wall
        rect_mesh((x0, y0, H), X, Y, nf, nf),            # roof
    )


def city_block(extent, n_side, footprint, height, h):
    """Ground plane (normal +z) with an n_side x n_side grid of boxes: a scene with occlusion.

    Walls see each other and the ground across the streets; other boxes block
    many of those paths. Used for the visibility tests and the benchmark.
    """
    n = max(1, int(np.ceil(extent / h)))
    parts = [rect_mesh((-extent / 2, -extent / 2, 0), (extent, 0, 0), (0, extent, 0), n, n)]
    pitch = extent / n_side
    for ix in range(n_side):
        for iy in range(n_side):
            c = (-extent / 2 + (ix + 0.5) * pitch, -extent / 2 + (iy + 0.5) * pitch)
            parts.append(box(c, footprint, height, h))
    return merge(*parts)


def city_block_with_n_faces(n_faces, extent=20.0, n_side=4, footprint=3.0, height=6.0):
    """city_block with its mesh spacing chosen to give close to n_faces triangles.

    Face count scales as 1 / h^2, so four fixed-point updates of h land within
    a few per cent of the target (used to size the 1e9-pair benchmark).
    """
    h = extent / 10
    for _ in range(4):                                   # faces scale as 1 / h^2
        v, f = city_block(extent, n_side, footprint, height, h)
        h *= np.sqrt(len(f) / n_faces)
    return city_block(extent, n_side, footprint, height, h)


def merge(*meshes):
    """Concatenate (vertices, faces) meshes, offsetting face indices."""
    verts, faces, off = [], [], 0
    for v, f in meshes:
        verts.append(v)
        faces.append(f + off)
        off += len(v)
    return np.vstack(verts), np.vstack(faces)


def centroid_samples(vertices, faces, lift=1e-4):
    """Face centroids lifted along the face normal, face normals and areas.

    Centroid + area is the degree-1 triangle quadrature rule [Dunavant 1985]:
    int_T f dS ~ A_T f(centroid), error O(h^2) for smooth f.
    The lift (default 0.1 mm) moves each sample off its own triangle so a
    shadow ray leaving it does not hit the face it sits on, a standard guard
    against self-intersection from rounding [PBRT ch. 6, rounding error].
    It must stay much smaller than a wavelength; 1e-4 m is lambda/500 at
    5.8 GHz.
    """
    v0, v1, v2 = (vertices[faces[:, i]] for i in range(3))
    cr = np.cross(v1 - v0, v2 - v0)
    area = 0.5 * np.linalg.norm(cr, axis=1)
    n = cr / (2 * area[:, None])
    pos = (v0 + v1 + v2) / 3 + lift * n
    return pos, n, area


# ----------------------------------------------------------------------------
# Look directions and polarisations
# ----------------------------------------------------------------------------
def spherical_frame(theta, phi):
    """r_hat, theta_hat, phi_hat for arrays of (theta, phi) in radians, each (N, 3).

    r = (sin t cos p, sin t sin p, cos t), theta = (cos t cos p, cos t sin p,
    -sin t), phi = (-sin p, cos p, 0): the standard spherical unit vectors,
    in which far-field components are written [AEE §6.7]. Polarisation H is
    phi_hat and V is theta_hat [AEE §4.4].
    """
    th, ph = np.asarray(theta, float), np.asarray(phi, float)
    st, ct, sp, cp = np.sin(th), np.cos(th), np.sin(ph), np.cos(ph)
    r = np.stack([st * cp, st * sp, ct], -1)
    t = np.stack([ct * cp, ct * sp, -st], -1)
    p = np.stack([-sp, cp, np.zeros_like(sp)], -1)
    return r, t, p


# ----------------------------------------------------------------------------
# Horn aperture
# ----------------------------------------------------------------------------
def horn_aperture(width, height, spacing):
    """Local (x, y) grid over a rectangular aperture and the cell areas.

    Cell-centred (midpoint) sampling of the aperture integral [Dunavant 1985
    in 1-D form]; lambda/2 spacing or finer keeps the aperture's own grating
    lobes out of visible space [AT ch. 6].
    """
    nx, ny = max(1, int(round(width / spacing))), max(1, int(round(height / spacing)))
    x = (np.arange(nx) + 0.5) * width / nx - width / 2
    y = (np.arange(ny) + 0.5) * height / ny - height / 2
    X, Y = np.meshgrid(x, y, indexing="ij")
    return X.ravel(), Y.ravel(), np.full(X.size, (width / nx) * (height / ny))


def horn_poses(theta, phi, distance, ax, ay, area, eta=ETA0, huygens=True):
    """Horn apertures facing the origin from each look direction.

    Returns positions (n_pose*n_h, 3), normals, areas, and currents J, M for
    polarisations [H, V] laid out as ((pose*2 + pol)*n_h + k, 3). H is along
    phi_hat, V along theta_hat (aperture local x and y axes); the aperture
    normal n points at the target.

    Huygens source (default). Surface equivalence on the aperture plane gives
    J = n x H_a and M = E_a x n [AEE §7.8; AT §12.2]. Taking the aperture field
    as a local plane wave leaving along n, H_a = (n x E_a)/eta, so with
    E_a = e (tangential): J = n x (n x e)/eta = -e/eta and M = e x n. This
    pair radiates forward only (cardioid element pattern, null directly
    behind) [AT ch. 12].

    huygens=False: the PEC-screen form. Image theory doubles M and cancels J
    [AEE §7.4, §7.8], giving J = 0, M = 2 e x n: the first-kind
    Rayleigh-Sommerfeld aperture in Smythe's vector form [Smythe 1947;
    Goodman ch. 3].

    The aperture field is uniform here; a TE10 horn has a cosine taper across
    the H-plane and quadratic phase from flare [AT ch. 13], which change the
    pattern but not the method. The validation compares the horn chain with a
    PO pattern computed for the same uniform aperture.
    """
    r, t, p = spherical_frame(theta, phi)
    n_pose, n_h = len(r), len(ax)
    centre = distance * r
    pos = (centre[:, None, :] + ax[None, :, None] * p[:, None, :]
           + ay[None, :, None] * t[:, None, :]).reshape(-1, 3)
    nrm = np.repeat(-r, n_h, axis=0)
    w = np.tile(area, n_pose)
    J = np.zeros((n_pose, 2, n_h, 3), complex)
    M = np.zeros((n_pose, 2, n_h, 3), complex)
    for q, e in enumerate((p, t)):
        e_k = np.repeat(e[:, None, :], n_h, axis=1)
        n_k = np.repeat(-r[:, None, :], n_h, axis=1)
        if huygens:
            J[:, q] = -e_k / eta
            M[:, q] = np.cross(e_k, n_k)
        else:
            M[:, q] = 2 * np.cross(e_k, n_k)
    return pos, nrm, w, J.reshape(-1, 3), M.reshape(-1, 3)


# ----------------------------------------------------------------------------
# LyceanEM / meshio interop
# ----------------------------------------------------------------------------
def triangles_from_meshio(mesh):
    """(vertices, faces) from a meshio.Mesh, keeping every triangle block (gmsh -> meshio path)."""
    faces = [np.asarray(b.data) for b in mesh.cells if b.type == "triangle"]
    if not faces:
        raise ValueError("mesh has no triangle cells")
    return np.asarray(mesh.points, dtype=float), np.vstack(faces)


def samples_from_meshio(mesh, lift=1e-4):
    """Centroid samples (pos, normals, areas) plus (vertices, faces) for the ray-tracing scene.

    Sampling as ``centroid_samples`` [Dunavant 1985].
    """
    v, f = triangles_from_meshio(mesh)
    pos, nrm, area = centroid_samples(v, f, lift)
    return pos, nrm, area, v, f
