"""
A stand-in for meshio's in-memory mesh, for machines where meshio cannot be installed.

The LyceanEM 0.1 compatibility wrappers pass ``meshio.Mesh`` objects around
but never read or write files. This module provides ``Mesh`` and
``CellBlock`` with the constructor checks of meshio 5.3 (``_mesh.py``):
point data must have one row per point, cell data one array per cell block
with one row per cell, and cell types must be known. It reads and writes
nothing. Where meshio is installed the tests use it instead.

Install it with ``sys.modules["meshio"] = fake_meshio``.
"""
from __future__ import annotations

import copy

import numpy as np

__version__ = "5.3.5+stand-in"

topological_dimension = {"vertex": 0, "line": 1, "triangle": 2, "quad": 2, "tetra": 3,
                         "hexahedron": 3, "wedge": 3, "pyramid": 3}


class CellBlock:
    def __init__(self, cell_type, data, tags=None):
        if cell_type not in topological_dimension:
            raise KeyError(cell_type)
        self.type = cell_type
        self.data = np.asarray(data)
        self.dim = topological_dimension[cell_type]
        self.tags = [] if tags is None else tags

    def __repr__(self):
        return f"<meshio CellBlock, type: {self.type}, num cells: {len(self.data)}, tags: {self.tags}>"

    def __len__(self):
        return len(self.data)


class Mesh:
    def __init__(self, points, cells, point_data=None, cell_data=None, field_data=None,
                 point_sets=None, cell_sets=None, gmsh_periodic=None, info=None):
        self.points = np.asarray(points)
        if isinstance(cells, dict):
            cells = list(cells.items())
        self.cells = []
        for block in cells:
            if isinstance(block, tuple):
                cell_type, data = block
                block = CellBlock(cell_type, np.asarray(data))
            self.cells.append(block)
        self.point_data = {} if point_data is None else point_data
        self.cell_data = {} if cell_data is None else cell_data
        self.field_data = {} if field_data is None else field_data
        self.point_sets = {} if point_sets is None else point_sets
        self.cell_sets = {} if cell_sets is None else cell_sets
        self.gmsh_periodic = gmsh_periodic
        self.info = info
        for key, item in self.point_data.items():
            self.point_data[key] = np.asarray(item)
            if len(self.point_data[key]) != len(self.points):
                raise ValueError(f"len(points) = {len(self.points)}, "
                                 f'but len(point_data["{key}"]) = {len(self.point_data[key])}')
        for key, data in self.cell_data.items():
            if len(data) != len(cells):
                raise ValueError(f"Incompatible cell data '{key}'. {len(cells)} cell blocks, but "
                                 f"'{key}' has {len(data)} blocks.")
            for k in range(len(data)):
                data[k] = np.asarray(data[k])
                if len(data[k]) != len(self.cells[k]):
                    raise ValueError(f"Incompatible cell data. Cell block {k} ('{self.cells[k].type}') "
                                     f"has length {len(self.cells[k])}, but corresponding "
                                     f"cell data item has length {len(data[k])}.")

    def __repr__(self):
        lines = ["<meshio mesh object>", f"  Number of points: {len(self.points)}"]
        lines += [f"  Number of cells:"] + [f"    {b.type}: {len(b)}" for b in self.cells]
        if self.point_data:
            lines.append(f"  Point data: {', '.join(self.point_data.keys())}")
        if self.cell_data:
            lines.append(f"  Cell data: {', '.join(self.cell_data.keys())}")
        return "\n".join(lines)

    def copy(self):
        return copy.deepcopy(self)

    @property
    def cells_dict(self):
        out = {}
        for block in self.cells:
            out.setdefault(block.type, []).append(block.data)
        return {k: np.concatenate(v) for k, v in out.items()}


def read(filename, file_format=None):
    raise NotImplementedError("the meshio stand-in reads no files; install meshio")


def write(filename, mesh, file_format=None, **kwargs):
    raise NotImplementedError("the meshio stand-in writes no files; install meshio")
