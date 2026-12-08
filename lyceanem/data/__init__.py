"""
Example data bundled with LyceanEM.

The UAV model is the one used by LyceanEM's examples since 0.1: a small
fixed-wing UAV body and a conformal array region on its nose, stored as STL
in metres.
"""
from __future__ import annotations

from importlib import resources
from typing import Optional

from ..primitives import PointSet, TriangleMesh


def _stl(name: str) -> TriangleMesh:
    from ..mesh import _read_stl
    with resources.as_file(resources.files("lyceanem.data") / name) as p:
        return _read_stl(p)


def uav_demo(aperture_spacing: Optional[float] = None) -> tuple[TriangleMesh, PointSet]:
    """The UAV body and its conformal aperture.

    Parameters
    ----------
    aperture_spacing : metres, optional
        Coarsen the aperture to points at most this far apart
        (:meth:`~lyceanem.PointSet.coarsened`); lambda/2 is the usual choice for
        array elements. None keeps one point per triangle of the bundled
        mesh (about 3 mm apart, 2,906 points).

    Returns
    -------
    body : TriangleMesh (11,886 triangles)
    aperture : PointSet with areas and outward normals (total 0.0189 m^2)
    """
    body = _stl("uav_body.stl")
    ap = _stl("uav_array.stl").samples(lift=0.0)
    if aperture_spacing is not None:
        ap = ap.coarsened(aperture_spacing)
    return body, ap


__all__ = ["uav_demo"]
