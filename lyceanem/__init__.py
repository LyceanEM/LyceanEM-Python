"""
LyceanEM: electromagnetics for antenna arrays on platforms, power beaming and RCS.

Quick start::

    import lyceanem as lem

    body, aperture = lem.data.uav_demo(aperture_spacing=0.015)
    antenna = lem.Antenna(aperture=aperture, structure=body)
    pattern = lem.farfield(antenna, excitation=lem.Uniform((0, 1, 0)),
                           grid=lem.SphericalGrid.regular(2.0), frequency=10e9)
    pattern.max_directivity()          # dBi

Everything public is importable from here. Units are SI (metres, hertz,
watts) with angles in degrees named ``*_deg``.

Scripts written for LyceanEM 0.1 keep running through 0.2: the 0.1 import
paths are wrappers over this API (:mod:`lyceanem.legacy`), removed in 0.3.
"""
from . import (beamforming, data, engines, errors, excitation, holography, legacy, media, memory,
               mesh, plotting, time_domain)
from .engines import available_engines, get_engine
from .excitation import PerPoint, Steered, Uniform
from .grids import SphericalGrid
from .holography import (HolographicProfile, MetatomLayout, MetatomLibrary, PlaneWave,
                         holographic_beamforming, optimise_quantised_weights, select_metatoms)
from .memory import release as release_memory
from .memory import set_memory_limit
from .materials import (PEC, CellImpedance, CellMaterials, CellTensorImpedance, Impedance, Layer,
                        LayerStack, Physics, TabulatedStack, TensorImpedance)
from .primitives import PointSet, Pose, TriangleMesh
from .results import (ApertureProjection, CouplingMatrix, DirectivityMap, ElementPatterns,
                      FarfieldPattern, FieldAtPoints, MultistaticScatteringMatrix, ScatteringMatrix,
                      TimeSeries)
from .scene import C0, FREE_SPACE, Antenna, Environment, Medium, Surface
from .solver import (Solver, aperture_projection, coupling, element_farfields, farfield,
                     monostatic_rcs, multistatic_rcs, scattering)

try:                                   # written by setuptools-scm at build/install time
    from ._version import version as __version__
except ImportError:                    # a source checkout that was never installed
    __version__ = "0.0.0+unknown"

__all__ = [
    # geometry
    "Pose", "PointSet", "TriangleMesh", "mesh", "data", "plotting",
    # scene
    "Antenna", "Environment", "Surface", "PEC", "Impedance", "TensorImpedance", "Layer", "LayerStack",
    "TabulatedStack",
    "CellImpedance", "CellTensorImpedance", "CellMaterials", "Physics", "Medium",
    "FREE_SPACE", "C0", "media",
    # excitations and grids
    "excitation", "Uniform", "Steered", "PerPoint", "SphericalGrid",
    # models
    "Solver", "farfield", "element_farfields", "scattering", "coupling", "aperture_projection",
    "monostatic_rcs", "multistatic_rcs", "time_domain", "beamforming",
    # holographic beamforming on surfaces
    "holography", "holographic_beamforming", "select_metatoms", "optimise_quantised_weights",
    "PlaneWave", "MetatomLibrary",
    "HolographicProfile", "MetatomLayout",
    # results
    "FarfieldPattern", "ElementPatterns", "FieldAtPoints", "CouplingMatrix", "TimeSeries",
    "ApertureProjection", "ScatteringMatrix", "MultistaticScatteringMatrix", "DirectivityMap",
    # engines, memory and errors
    "engines", "get_engine", "available_engines", "memory", "set_memory_limit", "release_memory",
    "errors",
    # LyceanEM 0.1 compatibility, removed in 0.3
    "legacy",
]
