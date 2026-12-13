"""
Mesh connectivity shared by the edge-current and creeping-wave modules (host, float64).

A triangle mesh arrives as vertices and index triples, often assembled part
by part so that neighbouring parts repeat the vertices along their seam.
``edge_table`` welds coincident vertices, groups the three half-edges of
every triangle by the mesh edge they lie on, and classifies each edge by the
angle between its two faces:

* boundary: one triangle (an open edge: the rim of a plate or shell);
* wedge: two consistently oriented triangles whose exterior angle N pi
  exceeds pi by more than ``min_turn_deg`` (a sharp convex edge);
* concave: exterior angle below pi by more than ``min_turn_deg``;
* smooth: everything in between (a facetted smooth surface);
* skipped: inconsistent winding or three and more triangles (non-manifold).

The exterior angle is measured in the frame of the first face, from its
in-face direction x_a (away from the edge) through its outward normal n_a to
the second face's in-face direction x_b: N pi = atan2(x_b . n_a, x_b . x_a)
mod 2 pi, so N = 1 is flat, 1 < N <= 2 convex (N = 2 a half-plane) and N < 1
concave, the wedge convention of [AEE §13.3; Keller 1962].

Half-edge h = j * F + f is the edge from corner j to corner (j + 1) % 3 of
triangle f.
"""
from __future__ import annotations

import numpy as np

BOUNDARY, WEDGE, CONCAVE, SMOOTH, SKIPPED = 0, 1, 2, 3, 4


def weld(vertices, faces, tol=1e-9):
    """Merge vertices closer than ``tol`` x the mesh size; returns (vertices, faces)."""
    v = np.asarray(vertices, float)
    f = np.asarray(faces, np.int64)
    if not tol:
        return v, f
    q = np.round(v / (tol * max(np.ptp(v, axis=0).max(), 1e-30))).astype(np.int64)
    _, first, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
    return v[first], inv.ravel()[f]


def _unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-300)


def edge_table(vertices, faces, min_turn_deg=20.0, weld_tol=1e-9):
    """Welded mesh, face normals and one classified record per mesh edge.

    Returns a dict:
      v, f, nrm        welded vertices (V, 3), triangles (F, 3), unit face normals (F, 3)
      a, b             end vertices of every edge (E,), a < b
      kind             BOUNDARY / WEDGE / CONCAVE / SMOOTH / SKIPPED per edge (E,)
      N                exterior angle / pi (2 for boundaries, nan when skipped)
      he               half-edges of the edge's faces (E, 2); -1 where there is no second face
      xa, na, xb, nb   in-face directions away from the edge and outward normals of the
                       two faces (for a boundary x_b = x_a, n_b = -n_a: the back of the sheet)
      t                edge tangent x_a x n_a (so x_b x n_b = -t)
      adj              neighbour across each half-edge (F, 3), -1 at boundaries and skipped edges
      edge_of          edge index of each half-edge (F, 3)
      stats            counts by kind
    """
    v, f = weld(vertices, faces, weld_tol)
    F = len(f)
    p0, p1, p2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    nrm = _unit(np.cross(p1 - p0, p2 - p0))

    he_v = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])           # (3F, 2)
    third = np.concatenate([f[:, 2], f[:, 0], f[:, 1]])
    face_of = np.tile(np.arange(F), 3)
    key = np.sort(he_v, axis=1)
    order = np.lexsort((key[:, 1], key[:, 0]))
    ks = key[order]
    new = np.r_[True, np.any(ks[1:] != ks[:-1], axis=1)]
    starts = np.flatnonzero(new)
    counts = np.diff(np.r_[starts, len(ks)])
    E = len(starts)
    edge_sorted = np.cumsum(new) - 1
    edge_of_he = np.empty(3 * F, np.int64)
    edge_of_he[order] = edge_sorted

    a, b = ks[starts, 0], ks[starts, 1]
    h0 = order[starts]
    two = counts == 2
    h1 = np.where(two, order[np.minimum(starts + 1, len(order) - 1)], -1)

    d = _unit(v[b] - v[a])

    def in_face(h):
        w = v[third[h]] - v[a]
        return _unit(w - np.sum(w * d, axis=1, keepdims=True) * d)

    xa, na = in_face(h0), nrm[face_of[h0]]
    t = np.cross(xa, na)
    xb, nb = xa.copy(), -na
    xb[two], nb[two] = in_face(h1)[two], nrm[face_of[h1[two]]]

    kind = np.full(E, SKIPPED, np.int64)
    N = np.full(E, np.nan)
    kind[counts == 1] = BOUNDARY
    N[counts == 1] = 2.0
    consistent = two & (np.sum(np.cross(xb, nb) * t, axis=1) < -0.5)
    phi_b = np.mod(np.arctan2(np.sum(xb * na, axis=1), np.sum(xb * xa, axis=1)), 2 * np.pi)
    Nn = phi_b / np.pi
    turn = min_turn_deg / 180.0
    N[consistent] = Nn[consistent]
    kind[consistent] = SMOOTH
    kind[consistent & (Nn >= 1.0 + turn)] = WEDGE
    kind[consistent & (Nn <= 1.0 - turn)] = CONCAVE

    adj = np.full(3 * F, -1, np.int64)
    ok = consistent
    adj[h0[ok]] = face_of[h1[ok]]
    adj[h1[ok]] = face_of[h0[ok]]
    stats = {"boundary": int(np.sum(kind == BOUNDARY)), "wedge": int(np.sum(kind == WEDGE)),
             "concave": int(np.sum(kind == CONCAVE)), "smooth": int(np.sum(kind == SMOOTH)),
             "inconsistent": int(np.sum(two & ~consistent)), "nonmanifold": int(np.sum(counts > 2))}
    return {"v": v, "f": f, "nrm": nrm, "a": a, "b": b, "kind": kind, "N": N,
            "he": np.stack([h0, h1], 1), "xa": xa, "na": na, "xb": xb, "nb": nb, "t": t,
            "adj": adj.reshape(3, F).T.copy(), "edge_of": edge_of_he.reshape(3, F).T.copy(),
            "face_of": face_of, "stats": stats}
