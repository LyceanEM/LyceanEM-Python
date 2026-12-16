"""
A signature-checking stand-in for PyVista, for machines where VTK cannot be installed.

It renders nothing. It exists so the plotting code and the gallery scripts
can be run end to end without PyVista: every method LyceanEM calls is
declared here with the parameter names of PyVista 0.46-0.49, so a misspelt
keyword, a wrong argument count or an unknown line or marker style raises
TypeError or ValueError, and dataset arrays are checked against the number
of points or cells. It does not check what PyVista would draw; the real
off-screen tests in test_plotting.py do that where PyVista is installed.

Install it with ``sys.modules["pyvista"] = fake_pyvista``.
"""
from __future__ import annotations

import numpy as np

OFF_SCREEN = False
BUILDING_GALLERY = False
shown: list = []            # one entry per show(): ("plotter", plotter) or ("chart", chart)

LINE_STYLES = {"", "-", "--", ":", "-.", "-.."}                 # Pen.LINE_STYLES
MARKER_STYLES = {"", "x", "+", "s", "o", "d"}                   # ScatterPlot2D.MARKER_STYLES

_ADD_MESH = {"color", "style", "scalars", "clim", "show_edges", "edge_color", "point_size",
             "line_width", "opacity", "flip_scalars", "lighting", "n_colors",
             "interpolate_before_map", "cmap", "label", "reset_camera", "scalar_bar_args",
             "show_scalar_bar", "multi_colors", "name", "texture", "render_points_as_spheres",
             "render_lines_as_tubes", "smooth_shading", "split_sharp_edges", "ambient", "diffuse",
             "specular", "specular_power", "nan_color", "nan_opacity", "culling", "rgb",
             "categories", "silhouette", "use_transparency", "below_color", "above_color",
             "annotations", "pickable", "preference", "log_scale", "pbr", "metallic", "roughness",
             "render", "user_matrix", "component", "emissive", "copy_mesh", "backface_params",
             "show_vertices", "edge_opacity"}
_SCALAR_BAR = {"title", "mapper", "n_labels", "italic", "bold", "title_font_size",
               "label_font_size", "color", "font_family", "shadow", "width", "height",
               "position_x", "position_y", "vertical", "interactive", "fmt", "use_opacity",
               "outline", "nan_annotation", "below_label", "above_label", "background_color",
               "n_colors", "fill", "render", "theme", "unconstrained_font_size"}
_SHOW_BOUNDS = {"mesh", "bounds", "axes_ranges", "show_xaxis", "show_yaxis", "show_zaxis",
                "show_xlabels", "show_ylabels", "show_zlabels", "bold", "font_size",
                "font_family", "color", "xtitle", "ytitle", "ztitle", "n_xlabels", "n_ylabels",
                "n_zlabels", "use_2d", "grid", "location", "ticks", "all_edges", "corner_factor",
                "fmt", "minor_ticks", "padding", "use_3d_text", "render"}
_SHOW = {"title", "window_size", "interactive", "auto_close", "interactive_update", "full_screen",
         "screenshot", "return_img", "cpos", "jupyter_backend", "return_viewer", "return_cpos",
         "before_close_callback"}
_PLOTTER = {"off_screen", "notebook", "shape", "groups", "row_weights", "col_weights", "border",
            "border_color", "border_width", "window_size", "line_smoothing",
            "polygon_smoothing", "lighting", "theme", "image_scale"}


def _check(kwargs, allowed, where):
    bad = set(kwargs) - set(allowed)
    if bad:
        raise TypeError(f"{where}() got unexpected keyword arguments {sorted(bad)}")


class _Arrays(dict):
    def __init__(self, owner, size_attr):
        super().__init__()
        self._owner, self._size_attr = owner, size_attr

    def __setitem__(self, key, value):
        a = np.asarray(value)
        n = getattr(self._owner, self._size_attr)
        if len(a) != n:
            raise ValueError(f"array {key!r} has {len(a)} entries; the dataset has {n} "
                             f"{self._size_attr[2:]}")
        super().__setitem__(key, a)


class _DataSet:
    def __init__(self, points):
        self.points = np.asarray(points, float).reshape(-1, 3)
        self.point_data = _Arrays(self, "n_points")
        self.cell_data = _Arrays(self, "n_cells")

    @property
    def n_points(self):
        return len(self.points)

    @property
    def bounds(self):
        if not self.n_points:
            return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        lo, hi = self.points.min(0), self.points.max(0)
        return (lo[0], hi[0], lo[1], hi[1], lo[2], hi[2])

    def contour(self, isosurfaces=10, scalars=None, compute_normals=False,
                compute_gradients=False, compute_scalars=True, rng=None, preference="point",
                method="contour", progress_bar=False):
        if scalars is not None and scalars not in self.point_data:
            raise KeyError(f"no point array {scalars!r}")
        return PolyData(self.points[: min(4, self.n_points)])

    def save(self, filename, binary=True, texture=None, compression="zlib"):
        return None


class PolyData(_DataSet):
    def __init__(self, var_inp=None, faces=None, n_faces=None, lines=None, n_lines=None,
                 strips=None, n_strips=None, deep=False, force_ext=None, force_float=True,
                 verts=None, n_verts=None):
        super().__init__(np.zeros((0, 3)) if var_inp is None else var_inp)
        self._n_cells = self.n_points
        if faces is not None:
            f = np.asarray(faces)
            k, n = 0, 0
            while k < len(f):
                size = int(f[k])
                ids = f[k + 1:k + 1 + size]
                if len(ids) != size or (size and (ids.min() < 0 or ids.max() >= self.n_points)):
                    raise ValueError("invalid face array")
                k += size + 1
                n += 1
            self._n_cells = n

    @property
    def n_cells(self):
        return self._n_cells


class StructuredGrid(_DataSet):
    def __init__(self, uinput=None, y=None, z=None, *args, deep=False, **kwargs):
        x, y, z = (np.asarray(a, float) for a in (uinput, y, z))
        if not (x.shape == y.shape == z.shape):
            raise ValueError("x, y and z must have the same shape")
        self.dimensions = x.shape + (1,) * (3 - x.ndim)
        super().__init__(np.column_stack([x.ravel(order="F"), y.ravel(order="F"),
                                          z.ravel(order="F")]))

    @property
    def n_cells(self):
        d = [max(1, n - 1) for n in self.dimensions]
        return int(np.prod(d))


class MultiBlock(dict):
    def __setitem__(self, key, value):
        if not isinstance(value, _DataSet):
            raise TypeError("MultiBlock entries must be datasets")
        super().__setitem__(key, value)


class _Axis:
    def __init__(self):
        self.log_scale = False
        self.label = ""
        self.tick_locations = None


class Chart2D:
    def __init__(self, *, size=(1, 1), loc=(0, 0), x_label="x", y_label="y", grid=True):
        self.x_label, self.y_label, self.grid = x_label, y_label, grid
        self.title = ""
        self.legend_visible = True
        self._x_range = self._y_range = None
        self.x_axis, self.y_axis = _Axis(), _Axis()
        self.plots = []

    def _xy(self, x, y):
        x, y = np.asarray(x, float).ravel(), np.asarray(y, float).ravel()
        if len(x) != len(y):
            raise ValueError(f"x has {len(x)} values and y has {len(y)}")
        return x, y

    def line(self, x, y, *, color="b", width=1.0, style="-", label=""):
        if style not in LINE_STYLES:
            raise ValueError(f"line style {style!r} not in {sorted(LINE_STYLES)}")
        self.plots.append(("line", *self._xy(x, y), label))
        return self.plots[-1]

    def scatter(self, x, y, *, color="b", size=10, style="o", label=""):
        if style not in MARKER_STYLES:
            raise ValueError(f"marker style {style!r} not in {sorted(MARKER_STYLES)}")
        self.plots.append(("scatter", *self._xy(x, y), label))
        return self.plots[-1]

    def _range(self, val):
        if val is not None and len(val) != 2:
            raise ValueError("a range needs two values")
        return None if val is None else [float(v) for v in val]

    @property
    def x_range(self):
        return self._x_range

    @x_range.setter
    def x_range(self, val):
        self._x_range = self._range(val)

    @property
    def y_range(self):
        return self._y_range

    @y_range.setter
    def y_range(self, val):
        self._y_range = self._range(val)

    def show(self, *, interactive=True, off_screen=None, full_screen=None, screenshot=None,
             window_size=None, notebook=None, background="w", dev_kwargs=None):
        shown.append(("chart", self))


class _Camera:
    def zoom(self, value):
        return None


class Plotter:
    def __init__(self, **kwargs):
        _check(kwargs, _PLOTTER, "Plotter")
        self.shape = tuple(kwargs.get("shape", (1, 1)))
        self.actors, self.charts, self.calls = [], [], []
        self.camera = _Camera()
        self._closed = False
        self._frozen = True

    def __setattr__(self, key, value):
        # PyVista 0.45+ (``_NoNewAttrMixin``): after construction a plotter takes new
        # attributes only when their names start with "_".
        if (self.__dict__.get("_frozen") and not key.startswith("_")
                and key not in self.__dict__ and not hasattr(type(self), key)):
            raise AttributeError(f"Attribute {key!r} does not exist and cannot be added to "
                                 f"class 'Plotter'")
        object.__setattr__(self, key, value)

    def _log(self, name, **kw):
        if self._closed:
            raise RuntimeError("this plotter has been closed")
        self.calls.append((name, kw))

    def add_mesh(self, mesh, **kwargs):
        _check(kwargs, _ADD_MESH, "add_mesh")
        if not isinstance(mesh, (_DataSet, MultiBlock)):
            raise TypeError(f"add_mesh needs a dataset, not {type(mesh).__name__}")
        sb = kwargs.get("scalar_bar_args") or {}
        _check(sb, _SCALAR_BAR, "scalar_bar_args")
        s = kwargs.get("scalars")
        if isinstance(s, str) and s not in mesh.point_data and s not in mesh.cell_data:
            raise KeyError(f"no array {s!r} on the mesh")
        clim = kwargs.get("clim")
        if clim is not None and (len(clim) != 2 or not clim[0] < clim[1]):
            raise ValueError(f"clim must be two increasing values, got {clim}")
        self._log("add_mesh", **kwargs)
        self.actors.append(mesh)
        return mesh

    def add_points(self, points, style="points", **kwargs):
        pts = points if isinstance(points, _DataSet) else PolyData(points)
        return self.add_mesh(pts, style=style, **kwargs)

    def add_arrows(self, cent, direction, mag=1, **kwargs):
        c, d = np.asarray(cent, float), np.asarray(direction, float)
        if c.shape != d.shape or c.ndim != 2 or c.shape[1] != 3:
            raise ValueError("cent and direction must both be (n, 3)")
        return self.add_mesh(PolyData(c), **kwargs)

    def add_axes_at_origin(self, x_color=None, y_color=None, z_color=None, xlabel="X",
                           ylabel="Y", zlabel="Z", line_width=2, labels_off=False):
        self._log("add_axes_at_origin")

    def add_axes(self, interactive=None, line_width=2, color=None, x_color=None, y_color=None,
                 z_color=None, xlabel="X", ylabel="Y", zlabel="Z", labels_off=False,
                 box=None, box_args=None, viewport=(0, 0, 0.2, 0.2), **kwargs):
        self._log("add_axes")

    def add_title(self, title, font_size=18, color=None, font=None, shadow=False):
        if not isinstance(title, str):
            raise TypeError("title must be a string")
        self._log("add_title", title=title)

    def add_text(self, text, position="upper_left", font_size=18, color=None, font=None,
                 shadow=False, name=None, viewport=False, orientation=0.0, font_file=None, *,
                 render=True):
        self._log("add_text", text=text)

    def show_bounds(self, **kwargs):
        _check(kwargs, _SHOW_BOUNDS, "show_bounds")
        self._log("show_bounds", **kwargs)

    def show_grid(self, **kwargs):
        _check(kwargs, _SHOW_BOUNDS, "show_grid")
        self._log("show_grid", **kwargs)

    def view_xy(self, negative=False, render=True, bounds=None):
        self._log("view_xy")

    def view_isometric(self, negative=False, render=True, bounds=None):
        self._log("view_isometric")

    def subplot(self, index_row, index_column=None):
        if not (0 <= index_row < self.shape[0]) or (
                index_column is not None and not 0 <= index_column < self.shape[1]):
            raise IndexError(f"subplot ({index_row}, {index_column}) outside shape {self.shape}")
        self._log("subplot")

    def link_views(self, views=0):
        self._log("link_views")

    def add_chart(self, chart, *charts):
        for c in (chart, *charts):
            if not isinstance(c, Chart2D):
                raise TypeError("add_chart needs charts")
            self.charts.append(c)

    def show(self, **kwargs):
        _check(kwargs, _SHOW, "show")
        self._log("show", **kwargs)
        shown.append(("plotter", self))
        self._closed = True

    def screenshot(self, filename=None, transparent_background=None, return_img=True,
                   window_size=None, scale=None):
        self._log("screenshot")

    def close(self, render=False):
        self._closed = True


def set_plot_theme(theme):
    return None


def from_meshio(mesh):
    """PolyData with the points, triangles and point data of a meshio mesh (PyVista returns an
    UnstructuredGrid; the 0.1 examples only pass the result to ``add_mesh``)."""
    faces = [np.concatenate([[3], t]) for b in mesh.cells if b.type == "triangle" for t in b.data]
    poly = PolyData(mesh.points, faces=np.concatenate(faces) if faces else None)
    for key, value in mesh.point_data.items():
        poly.point_data[key] = value
    return poly
