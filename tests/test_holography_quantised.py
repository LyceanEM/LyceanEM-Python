"""Optimised selection of quantised weights: the state grid, the search and its guarantees."""
import itertools
import sys

import numpy as np
import pytest

import fake_drjit
import lyceanem as lem
from lyceanem import holography as HG

F = 10e9
LAM = lem.C0 / F
NP = dict(frequency=F, engine="numpy")
E = lem.errors.InputError


@pytest.fixture(scope="module")
def plate():
    return lem.mesh.plate(4 * LAM, 4 * LAM, spacing=LAM / 6)


@pytest.fixture(scope="module")
def cells(plate):
    return HG.unit_cells(plate, LAM / 3)


@pytest.fixture(scope="module")
def design(plate):
    """A beam 30 degrees off broadside with a null on the hologram's largest sidelobe (least squares)."""
    pw = lem.PlaneWave((0, 90), "V")
    cut = lem.SphericalGrid(np.array([0.0]), np.arange(0.0, 91.0, 1.0))
    holo = lem.holographic_beamforming(plate, pw, HG.Beam((0, 60)), **NP)
    base = np.maximum(holo.scattered_pattern(cut, engine="numpy").intensity()[:, 0], 1e-300)
    side = max((i for i in range(1, 90) if base[i] > base[i - 1] and base[i] > base[i + 1] and i != 60),
               key=lambda i: base[i])
    ls = lem.holographic_beamforming(plate, pw, [HG.Beam((0, 60)), HG.Null((0, float(side)))],
                                     method="least_squares", **NP)
    return ls, side, cut


def _levels(obj, side, cut, model="aperture"):
    """(beam power, null power) from the engine's own pattern."""
    i = obj.scattered_pattern(cut, model=model, engine="numpy").intensity()[:, 0]
    return i[60], max(i[side], 1e-300)


def _match(profile, layouts, model="aperture", cells=None):
    """The "match" objective of layouts, from the public operator and the definition in the docstring."""
    dirs = [t.direction_deg for t in profile.targets]
    op = profile.operator(dirs, model=model, cells=cells, engine="numpy")
    ideal = np.stack(op.field(np.array(profile.target)), -1)
    out = []
    for lay in layouts:
        f = np.stack(op.field(np.einsum("nab,nb->na", lay.reflection, profile.incident)), -1)
        j, scale = 0.0, 0.0
        for d, t in enumerate(profile.targets):
            if isinstance(t, HG.Null):
                j += t.weight * np.sum(np.abs(f[d]) ** 2)
            else:
                pol = np.conj(ideal[d]) / np.linalg.norm(ideal[d])
                level = abs(pol @ ideal[d])
                j += (abs(pol @ f[d]) - level) ** 2
                scale += level ** 2
        out.append(j / scale)
    return out


# ---------------------------------------------------------------- the quantised grid
def test_quantised_grid():
    full = lem.MetatomLibrary.quantised(bits=2)
    ref = lem.MetatomLibrary.phase_states(4)
    assert np.allclose(full.at(F), ref.at(F)) and full.names == ref.names
    lib = lem.MetatomLibrary.quantised((0, 270), (0.5, 1.0), bits=2, amplitude_levels=3)
    assert len(lib) == 12
    assert np.allclose(lib.parameters["amplitude"], np.repeat([0.5, 0.75, 1.0], 4))
    assert np.allclose(lib.parameters["phase_deg"], np.tile([0.0, 90.0, -180.0, -90.0], 3))
    g = lib.at(F)[:, 0, 0]
    assert np.allclose(g, np.repeat([0.5, 0.75, 1.0], 4) * np.tile([1, 1j, -1, -1j], 3))
    assert lib.names[0] == "0.5 @ 0 deg" and lib.names[-1] == "1 @ -90 deg"
    part = lem.MetatomLibrary.quantised((-45, 45), phase_levels=3)
    assert np.allclose(part.parameters["phase_deg"], [-45, 0, 45])
    one = lem.MetatomLibrary.quantised(amplitude_range=(0.3, 0.8), phase_levels=2)
    assert np.allclose(np.abs(one.at(F)[:, 0, 0]), 0.8)                       # one level: the high end
    absorb = lem.MetatomLibrary.quantised(amplitude_range=(0.0, 1.0), phase_levels=4, amplitude_levels=2)
    assert len(absorb) == 5 and np.count_nonzero(np.abs(absorb.at(F)[:, 0, 0]) == 0) == 1
    for bad in (dict(), dict(bits=2, phase_levels=4), dict(bits=2, phase_range_deg=(0, 400)),
                dict(bits=2, amplitude_range=(0.5, 1.2)), dict(bits=1.5), dict(phase_levels=0),
                dict(bits=2, phase_range_deg=(30, 30)), dict(bits=2, amplitude_levels=0)):
        with pytest.raises(E):
            lem.MetatomLibrary.quantised(**bad)


# ---------------------------------------------------------------- guarantees of the search
@pytest.mark.parametrize("model", ["aperture", "physical_optics"])
def test_objective_never_rises_and_is_reported_truthfully(design, cells, model):
    ls, _, _ = design
    lib = lem.MetatomLibrary.quantised(bits=2)
    near = ls.select(lib, cells=cells)
    opt = lem.optimise_quantised_weights(ls, lib, cells=cells, model=model, engine="numpy")
    info = opt.info
    assert info["converged"] and info["winner"] == 0 and info["states"] == 4 and info["cells"] == 144
    assert np.all(np.diff(info["history"]) <= 1e-12)
    assert info["history"][0] == info["start"] and info["history"][-1] == info["objective"]
    j_near, j_opt = _match(ls, [near, opt], model=model, cells=cells)
    assert info["start"] == pytest.approx(j_near, rel=1e-9)
    assert info["objective"] == pytest.approx(j_opt, rel=1e-9)
    assert j_opt < 0.6 * j_near
    for c in range(cells.max() + 1):
        assert len(np.unique(opt.index[cells == c])) == 1
    assert opt.metric == "optimised (match)" and opt.library is lib


def test_no_single_change_improves_and_brute_force_bounds_it():
    """16 cells of 1-bit states: all 65,536 selections enumerated."""
    plate = lem.mesh.plate(2 * LAM, 2 * LAM, spacing=LAM / 4)
    cells = HG.unit_cells(plate, LAM / 2)
    assert cells.max() + 1 == 16
    prof = lem.holographic_beamforming(plate, lem.PlaneWave((0, 90), "V"),
                                       [HG.Beam((0, 60)), HG.Null((180, 60))], method="least_squares", **NP)
    lib = lem.MetatomLibrary.quantised(bits=1)
    op = prof.operator([(0, 60), (180, 60)], cells=cells, engine="numpy")
    ideal = np.stack(op.field(np.array(prof.target)), -1)
    pol = np.conj(ideal[0]) / np.linalg.norm(ideal[0])
    level = abs(pol @ ideal[0])
    g = lib.at(F)[:, 0, 0]
    T = np.zeros((16, 2, 3), complex)                    # rows: beam, null theta, null phi
    for c in range(16):
        for k in range(2):
            f = np.stack(op.from_reflection(np.where(np.arange(16) == c, g[k], 0.0)), -1)
            T[c, k] = [pol @ f[0], f[1, 0], f[1, 1]]

    def objective(sel):
        y = T[np.arange(16), sel].sum(axis=-2)
        return ((np.abs(y[..., 0]) - level) ** 2 + 10.0 * np.sum(np.abs(y[..., 1:]) ** 2, axis=-1)) / level ** 2

    every = np.array(list(itertools.product((0, 1), repeat=16)))
    values = objective(every)
    best = values.min()
    near = prof.select(lib, cells=cells)
    opt = lem.optimise_quantised_weights(prof, lib, cells=cells, engine="numpy")
    many = lem.optimise_quantised_weights(prof, lib, cells=cells, restarts=20, engine="numpy")
    first = np.array([np.flatnonzero(cells == c)[0] for c in range(16)])
    sel = np.array(opt.index)[first]
    assert opt.info["objective"] == pytest.approx(float(objective(sel)), rel=1e-9)
    for c in range(16):                                  # 1-opt: flipping any one cell does not help
        flipped = sel.copy()
        flipped[c] ^= 1
        assert objective(flipped) >= opt.info["objective"] * (1 - 1e-9)
    assert best <= many.info["objective"] * (1 + 1e-9) <= opt.info["objective"] * (1 + 1e-9)
    assert opt.info["objective"] <= float(objective(np.array(near.index)[first])) * (1 + 1e-9)
    assert many.info["objective"] == pytest.approx(best, rel=1e-9)       # here the search finds the optimum


# ---------------------------------------------------------------- what it buys
def test_optimisation_restores_a_null_that_rounding_fills(design, cells):
    ls, side, cut = design
    lib = lem.MetatomLibrary.quantised(bits=2)
    near = ls.select(lib, cells=cells)
    opt = ls.optimise_quantised(lib, cells=cells, engine="numpy")
    b0, n0 = _levels(near, side, cut)
    b1, n1 = _levels(opt, side, cut)
    assert 10 * np.log10(n1 / b1) < 10 * np.log10(n0 / b0) - 10       # the engine's pattern, not the operator
    assert abs(10 * np.log10(b1 / b0)) < 0.5
    po = lem.optimise_quantised_weights(ls, lib, cells=cells, model="physical_optics", engine="numpy")
    b2, n2 = _levels(po, side, cut, model="physical_optics")
    b3, n3 = _levels(near, side, cut, model="physical_optics")
    assert 10 * np.log10(n2 / b2) < 10 * np.log10(n3 / b3) - 10


def test_restricted_range_with_amplitude_levels(design, cells):
    """0-270 degrees and two amplitude levels: rounding settles on the weak states; the search does not."""
    ls, side, cut = design
    kw = dict(phase_range_deg=(0, 270), amplitude_range=(0.5, 1.0), bits=2, amplitude_levels=2)
    lib = lem.MetatomLibrary.quantised((0, 270), (0.5, 1.0), bits=2, amplitude_levels=2)
    near = ls.select(lib, cells=cells)
    opt = lem.optimise_quantised_weights(ls, cells=cells, engine="numpy", **kw)
    assert len(opt.library) == 8
    b0, _ = _levels(near, side, cut)
    b1, n1 = _levels(opt, side, cut)
    assert 10 * np.log10(b1 / b0) > 3.0
    assert 10 * np.log10(n1 / b1) < -30
    power = lem.optimise_quantised_weights(ls, cells=cells, objective="power", engine="numpy", **kw)
    assert _levels(power, side, cut)[0] >= b1 * (1 - 1e-9)                      # "power" favours the beam
    assert np.all(np.abs(power.realised_weights[ls.lit]) > 0.99)                # and so the strong states


def test_library_array_and_range_are_the_same_search(design, cells):
    ls, _, _ = design
    a = lem.optimise_quantised_weights(ls, bits=2, cells=cells, engine="numpy")
    b = lem.optimise_quantised_weights(ls, lem.MetatomLibrary.quantised(bits=2), cells=cells, engine="numpy")
    c = lem.optimise_quantised_weights(ls, np.array([1, 1j, -1, -1j]), cells=cells, engine="numpy")
    assert np.array_equal(a.index, b.index)
    # the same states typed in by hand differ in the last bit, and |y| does not change when every
    # cell steps to its next phase state together, so compare what is defined: the objective
    assert c.info["objective"] == pytest.approx(a.info["objective"], rel=1e-6)
    assert c.info["start"] == pytest.approx(a.info["start"], rel=1e-6)
    lazy = lem.optimise_quantised_weights(ls, bits=2, cells=cells, max_elements=1, engine="numpy")
    assert np.array_equal(a.index, lazy.index)                                  # table or on the fly
    assert lazy.info["objective"] == pytest.approx(a.info["objective"], rel=1e-12)


def test_starts_and_restarts(design, cells, monkeypatch):
    ls, _, _ = design
    lib = lem.MetatomLibrary.quantised(bits=2)
    near = ls.select(lib, cells=cells)
    base = lem.optimise_quantised_weights(ls, lib, cells=cells, engine="numpy")
    first = np.array([np.flatnonzero(np.unique(cells, return_inverse=True)[1].ravel() == c)[0]
                      for c in range(cells.max() + 1)])
    for start in (near, np.array(near.index), np.array(near.index)[first]):
        again = lem.optimise_quantised_weights(ls, lib, cells=cells, start=start, engine="numpy")
        assert np.array_equal(again.index, base.index)
    monkeypatch.setitem(sys.modules, "drjit", fake_drjit)                       # e.g. an argmax from Dr.Jit
    again = lem.optimise_quantised_weights(ls, lib, cells=cells, engine="numpy",
                                           start=fake_drjit.UInt32(np.array(near.index)[first]))
    assert np.array_equal(again.index, base.index)
    zeros = lem.optimise_quantised_weights(ls, lib, cells=cells, start=np.zeros(144, int), engine="numpy")
    assert zeros.info["start"] > base.info["start"] and zeros.info["objective"] < 0.2 * zeros.info["start"]
    r1 = lem.optimise_quantised_weights(ls, lib, cells=cells, restarts=3, seed=5, engine="numpy")
    r2 = lem.optimise_quantised_weights(ls, lib, cells=cells, restarts=3, seed=5, engine="numpy")
    assert np.array_equal(r1.index, r2.index) and r1.info["winner"] == r2.info["winner"]
    assert r1.info["objective"] <= lem.optimise_quantised_weights(ls, lib, cells=cells, seed=5,
                                                                  engine="numpy").info["objective"] + 1e-15
    one = lem.optimise_quantised_weights(ls, lib, cells=cells, sweeps=1, engine="numpy")
    assert one.info["sweeps"] == 1 and base.info["objective"] <= one.info["objective"] <= one.info["start"]


# ---------------------------------------------------------------- custom objectives
def test_custom_objective_over_a_sidelobe_region(design, cells):
    """Beam power against the strongest level outside the main lobe, on a cut of directions."""
    ls, _, _ = design
    el = np.arange(0.0, 91.0, 3.0)
    op = ls.operator(np.column_stack([np.zeros_like(el), el]), cells=cells, engine="numpy")
    ib = int(np.argmin(np.abs(el - 60.0)))
    outside = np.abs(el - 60.0) > 15.0

    def sidelobe_ratio(fields):
        p = np.sum(np.abs(fields) ** 2, axis=-1)
        return np.max(p[..., outside], axis=-1) / p[..., ib]

    lib = lem.MetatomLibrary.quantised(bits=2)
    near = ls.select(lib, cells=cells)
    opt = lem.optimise_quantised_weights(ls, lib, objective=sidelobe_ratio, operator=op, engine="numpy")
    j = [float(sidelobe_ratio(np.stack(op.field(np.einsum("nab,nb->na", x.reflection, ls.incident)), -1)))
         for x in (near, opt)]
    assert opt.info["start"] == pytest.approx(j[0], rel=1e-9)
    assert opt.info["objective"] == pytest.approx(j[1], rel=1e-9)
    assert 10 * np.log10(j[1] / j[0]) < -3.0
    assert opt.metric == "optimised (sidelobe_ratio)" and np.array_equal(opt.cells, op.cell_of)


def test_several_radar_looks_share_one_selection(plate, cells):
    """Mean monostatic RCS over three looks, each with its own operator, with 2-bit states."""
    looks = [(0.0, 90.0), (0.0, 80.0), (0.0, 70.0)]
    prof = lem.holographic_beamforming(plate, lem.PlaneWave(looks[0], "V"), HG.Beam((0, 50)), **NP)
    ops = [HG.scattering_operator(plate, lem.PlaneWave(look, "V"), [look], model="physical_optics", cells=cells,
                                  **NP) for look in looks]

    def mean_rcs(fields):
        return sum(np.sum(np.abs(f) ** 2, axis=(-2, -1)) for f in fields) * (4 * np.pi / len(fields))

    lib = lem.MetatomLibrary.quantised(bits=2)
    opt = lem.optimise_quantised_weights(prof, lib, objective=mean_rcs, operator=ops, engine="numpy")
    first = np.array([np.flatnonzero(ops[0].cell_of == c)[0] for c in range(ops[0].n_parameters)])
    gamma = lib.at(F)[np.array(opt.index)[first], 0, 0]
    check = sum(float(op.rcs(op.from_reflection(gamma))[0]) for op in ops) / 3
    assert opt.info["objective"] == pytest.approx(check, rel=1e-9)
    pec = sum(float(op.rcs(op.from_reflection(-1.0))[0]) for op in ops) / 3
    assert 10 * np.log10(opt.info["objective"] / pec) < -20
    assert opt.info["objective"] < opt.info["start"]


# ---------------------------------------------------------------- inputs
def test_input_errors(design, cells, plate):
    ls, _, _ = design
    lib = lem.MetatomLibrary.quantised(bits=2)
    op = ls.operator([(0, 60)], cells=cells, engine="numpy")
    f = lambda fields: np.sum(np.abs(fields) ** 2, axis=(-2, -1))            # noqa: E731
    with pytest.raises(E, match="quantisation level"):
        lem.optimise_quantised_weights(ls, engine="numpy")
    with pytest.raises(E, match="not both"):
        lem.optimise_quantised_weights(ls, lib, bits=2, engine="numpy")
    with pytest.raises(E, match="not both"):
        lem.optimise_quantised_weights(ls, lib, phase_range_deg=(0, 180), engine="numpy")
    with pytest.raises(E, match="objective"):
        lem.optimise_quantised_weights(ls, lib, objective="gain", engine="numpy")
    with pytest.raises(E, match="operator"):
        lem.optimise_quantised_weights(ls, lib, objective=f, engine="numpy")
    with pytest.raises(E, match="operator"):
        lem.optimise_quantised_weights(ls, lib, operator=op, engine="numpy")
    with pytest.raises(E, match="cells differ"):
        lem.optimise_quantised_weights(ls, lib, objective=f, operator=op, cells=np.arange(len(plate)),
                                       engine="numpy")
    with pytest.raises(E, match="one finite real value"):
        lem.optimise_quantised_weights(ls, lib, objective=lambda x: 1.0, operator=op, engine="numpy")
    with pytest.raises(E, match="start"):
        lem.optimise_quantised_weights(ls, lib, cells=cells, start=np.zeros(7, int), engine="numpy")
    with pytest.raises(E, match="outside"):
        lem.optimise_quantised_weights(ls, lib, cells=cells, start=np.full(144, 4), engine="numpy")
    with pytest.raises(E, match="within one cell"):
        lem.optimise_quantised_weights(ls, lib, cells=cells, start=np.arange(len(plate)) % 4, engine="numpy")
    with pytest.raises(E, match="shape"):
        lem.optimise_quantised_weights(ls, np.ones((3, 2)), engine="numpy")


def test_mixed_targets_and_idempotence(plate, cells):
    """A polarised beam, a focus and a null at a point: directions and points in one objective."""
    targets = [HG.Beam((0, 60), polarisation="theta"), HG.Focus((LAM, 0.0, 6 * LAM), amplitude=0.5),
               HG.Null(point=(-2 * LAM, 0.0, 6 * LAM), polarisation=(1, 0, 0))]
    prof = lem.holographic_beamforming(plate, lem.PlaneWave((0, 90), "V"), targets, method="least_squares", **NP)
    opt = lem.optimise_quantised_weights(prof, bits=2, cells=cells, engine="numpy")
    assert opt.info["converged"] and opt.info["objective"] < opt.info["start"]
    again = lem.optimise_quantised_weights(prof, opt.library, cells=cells, start=opt, engine="numpy")
    assert again.info["changes"] == 0 and np.array_equal(again.index, opt.index)
    assert again.info["start"] == pytest.approx(opt.info["objective"], rel=1e-12)
    # the null point's x component, from Huygens sources through the engine, falls against rounding
    near = prof.select(opt.library, cells=cells)
    sink = lem.PointSet(np.array([[-2 * LAM, 0.0, 6 * LAM], [LAM, 0.0, 6 * LAM]]), np.tile([0, 0, 1.0], (2, 1)))

    def at_points(layout):
        x = np.einsum("nab,nb->na", layout.reflection, prof.incident)
        ea = x[:, :1] * prof.u + x[:, 1:] * prof.v
        return lem.scattering(lem.Antenna(aperture=prof.samples, structure=plate), sink,
                              excitation=lem.PerPoint(ea), **NP).e

    e_near, e_opt = at_points(near), at_points(opt)
    assert abs(e_opt[0, 0]) / np.linalg.norm(e_opt[1]) < 0.5 * abs(e_near[0, 0]) / np.linalg.norm(e_near[1])


# ---------------------------------------------------------------- targets given directly
def _unit_fields(op):
    """Field of each cell alone at unit reflection, (cells, D, C), through the public operator (aperture model)."""
    out = np.zeros((op.n_parameters, op.n_out, op.n_comp), complex)
    for g in range(op.n_parameters):
        out[g] = np.stack(op.from_reflection(np.where(np.arange(op.n_parameters) == g, 1.0, 0.0)), -1)
    return out


def _peaks_nulls_objective(profile, cells, layouts, peaks, nulls):
    """"match" for lists of (az, el, weight), from the definition in the docstring."""
    dirs = [p[:2] for p in peaks] + [q[:2] for q in nulls]
    op = profile.operator(dirs, cells=cells, engine="numpy")
    level = np.linalg.norm(_unit_fields(op), axis=2).sum(axis=0)[:len(peaks)] / np.sqrt(len(peaks))
    wp, wq = np.array([p[2] for p in peaks]), np.array([q[2] for q in nulls])
    out = []
    for lay in layouts:
        f = np.stack(op.field(np.einsum("nab,nb->na", lay.reflection, profile.incident)), -1)
        mag = np.linalg.norm(f, axis=1)
        out.append((np.sum(wp * (mag[:len(peaks)] - level) ** 2) + np.sum(wq * mag[len(peaks):] ** 2))
                   / np.sum(wp * level ** 2))
    return out, level


def test_peak_and_null_lists_follow_their_definition(plate, cells):
    prof = lem.holographic_beamforming(plate, lem.PlaneWave((0, 90), "V"), [HG.Beam((0, 60)), HG.Beam((180, 50))],
                                       **NP)
    lib = lem.MetatomLibrary.quantised(bits=2)
    peaks = [(0.0, 60.0, 1.0), (180.0, 50.0, 3.0)]
    nulls = [(0.0, 80.0, 20.0), (90.0, 60.0, 5.0)]
    near = prof.select(lib, cells=cells)
    opt = lem.optimise_quantised_weights(prof, lib, peaks=peaks, nulls=nulls, cells=cells, engine="numpy")
    (j0, j1), level = _peaks_nulls_objective(prof, cells, [near, opt], peaks, nulls)
    assert opt.info["start"] == pytest.approx(j0, rel=1e-9)
    assert opt.info["objective"] == pytest.approx(j1, rel=1e-9)
    assert j1 < j0 and np.all(np.diff(opt.info["history"]) <= 1e-12)
    assert opt.metric == "optimised (match (peaks and nulls))"
    # the reported levels: each peak against its own level, each null against the mean peak level
    op = prof.operator([p[:2] for p in peaks] + [q[:2] for q in nulls], cells=cells, engine="numpy")
    mag = np.linalg.norm(np.stack(op.field(np.einsum("nab,nb->na", opt.reflection, prof.incident)), -1), axis=1)
    assert np.allclose(opt.info["peak_levels_db"], 20 * np.log10(mag[:2] / level), atol=1e-9)
    assert np.allclose(opt.info["null_levels_db"], 10 * np.log10(mag[2:] ** 2 / np.mean(level ** 2)), atol=1e-9)
    # one (az, el), a list of mixed tuples and an array are the same targets; the weight defaults to 1
    a = lem.optimise_quantised_weights(prof, lib, peaks=[(0, 60), (180, 50, 1.0)], cells=cells, engine="numpy")
    b = lem.optimise_quantised_weights(prof, lib, peaks=np.array([[0, 60, 1.0], [180, 50, 1.0]]), cells=cells,
                                       engine="numpy")
    assert np.array_equal(a.index, b.index) and len(a.info["null_levels_db"]) == 0
    c = lem.optimise_quantised_weights(prof, lib, nulls=(0, 80), cells=cells, engine="numpy")
    assert len(c.info["null_levels_db"]) == 1 and len(c.info["peak_levels_db"]) == 2   # the profile's beams stay


def test_weights_set_the_importance_of_peaks_and_nulls(plate, cells, design):
    lib = lem.MetatomLibrary.quantised(bits=2)                    # two bits cannot serve both peaks fully
    prof = lem.holographic_beamforming(plate, lem.PlaneWave((0, 90), "V"), [HG.Beam((0, 60)), HG.Beam((180, 50))],
                                       **NP)
    first = lem.optimise_quantised_weights(prof, lib, peaks=[(0, 60, 10), (180, 50, 1)], cells=cells,
                                           engine="numpy").info["peak_levels_db"]
    second = lem.optimise_quantised_weights(prof, lib, peaks=[(0, 60, 1), (180, 50, 10)], cells=cells,
                                            engine="numpy").info["peak_levels_db"]
    assert first[0] > second[0] + 1.0 and second[1] > first[1] + 1.0
    # a heavier null is a deeper null; the profile's beam is kept as the peak
    _, side, cut = design
    holo = lem.holographic_beamforming(plate, lem.PlaneWave((0, 90), "V"), HG.Beam((0, 60)), **NP)
    lib2 = lem.MetatomLibrary.quantised(bits=2)
    depth = []
    for w in (1.0, 30.0, 1000.0):
        lay = lem.optimise_quantised_weights(holo, lib2, nulls=[(0.0, float(side), w)], cells=cells, engine="numpy")
        beam, null = _levels(lay, side, cut)
        depth.append(10 * np.log10(null / beam))
        assert lay.info["peak_levels_db"][0] > -3.0
    assert depth[0] > depth[1] > depth[2] and depth[2] < -40
    b0, n0 = _levels(holo.select(lib2, cells=cells), side, cut)
    assert depth[0] < 10 * np.log10(n0 / b0) - 5


def test_a_peak_the_profile_was_not_designed_for(plate, cells):
    """Ask for a beam elsewhere: the search moves it, to within quantisation loss of the most the surface can send."""
    prof = lem.holographic_beamforming(plate, lem.PlaneWave((0, 90), "V"), HG.Beam((0, 60)), **NP)
    opt = lem.optimise_quantised_weights(prof, bits=2, peaks=[(90.0, 50.0)], cells=cells, engine="numpy")
    assert opt.info["start"] > 0.9 and opt.info["peak_levels_db"][0] > -1.5
    grid = lem.SphericalGrid(np.array([0.0, 90.0, 180.0]), np.arange(0.0, 91.0, 2.0))
    pat = opt.scattered_pattern(grid, engine="numpy")
    az, el = pat.peak_direction_deg()                    # the element pattern draws the maximum 2 degrees up
    assert az == 90.0 and abs(el - 50.0) <= 2.0
    asked = pat.intensity()[list(grid.el_deg).index(50.0), 1]
    assert 10 * np.log10(asked / pat.intensity().max()) > -0.5


def _map_weights(grid):
    """Solid angle of every sample; a pole row stands for the cap out to half a step."""
    def trapezoid(x):
        w = np.zeros(len(x))
        w[:-1] += np.diff(x) / 2
        w[1:] += np.diff(x) / 2
        return w
    el = np.radians(grid.el_deg)
    we = trapezoid(el) * np.cos(el)
    if grid.el_deg[-1] == 90.0:
        we[-1] = 1 - np.cos((el[-1] - el[-2]) / 2)
    return we[:, None] * trapezoid(np.radians(grid.az_deg))[None, :]


@pytest.fixture(scope="module")
def map_case(plate, cells):
    prof = lem.holographic_beamforming(plate, lem.PlaneWave((0, 90), "V"), HG.Beam((0, 60)), **NP)
    grid = lem.SphericalGrid(np.arange(-180.0, 181.0, 30.0), np.arange(0.0, 91.0, 10.0))
    op = prof.operator(grid=grid, cells=cells, engine="numpy")
    away = np.degrees(np.arccos(np.clip(grid.directions() @ lem.excitation.direction_vector((0, 60)), -1, 1)))
    level_db = np.maximum(-12.0 * (away / 12.0) ** 2, -30.0)      # a main lobe and a -30 dB floor
    return prof, grid, op, level_db


def test_target_map_follows_its_definition(map_case, cells):
    prof, grid, op, level_db = map_case
    lib = lem.MetatomLibrary.quantised(bits=2)
    near = prof.select(lib, cells=cells)
    opt = lem.optimise_quantised_weights(prof, lib, pattern=(grid, level_db), cells=cells, engine="numpy")
    w = _map_weights(grid).ravel()
    ideal = np.linalg.norm(np.stack(op.field(np.array(prof.target)), -1), axis=1)
    t = 10 ** (level_db.ravel() / 20)
    t = t * np.sqrt(np.sum(w * ideal ** 2) / np.sum(w * t ** 2))    # the power the ideal profile puts on the grid
    j = []
    for lay in (near, opt):
        mag = np.linalg.norm(np.stack(op.field(np.einsum("nab,nb->na", lay.reflection, prof.incident)), -1), axis=1)
        j.append(np.sum(w * (mag - t) ** 2) / np.sum(w * t ** 2))
    assert opt.info["start"] == pytest.approx(j[0], rel=1e-9)
    assert opt.info["objective"] == pytest.approx(j[1], rel=1e-9)
    assert j[1] < 0.8 * j[0] and opt.info["converged"] and opt.metric == "optimised (match (pattern))"
    assert opt.info["pattern_scale"] == pytest.approx(t.max() / 10 ** (level_db.max() / 20), rel=1e-12)
    assert 0 < opt.info["pattern_rms_error_db"] < 40
    assert w[-1] > 0 and np.isclose(_map_weights(lem.SphericalGrid.regular(10.0)).sum(), 4 * np.pi, rtol=0.01)
    # only the map's shape counts, and a constant weight changes nothing
    shifted = lem.optimise_quantised_weights(prof, lib, pattern=(grid, level_db + 7.0), cells=cells,
                                             pattern_weight=np.full(grid.shape, 3.0), engine="numpy")
    assert np.array_equal(shifted.index, opt.index)


def test_a_pattern_as_the_target_map(map_case, cells):
    prof, grid, op, _ = map_case
    lib = lem.MetatomLibrary.quantised(bits=2)
    ideal = prof.scattered_pattern(grid, engine="numpy")           # a FarfieldPattern: the ideal pattern itself
    a = lem.optimise_quantised_weights(prof, lib, pattern=ideal, cells=cells, engine="numpy")
    assert a.info["pattern_scale"] == pytest.approx(1.0, rel=1e-9)  # it already carries the ideal's power
    assert a.info["objective"] < a.info["start"]
    with np.errstate(divide="ignore"):
        as_db = 10 * np.log10(ideal.intensity())
    b = lem.optimise_quantised_weights(prof, lib, pattern=(grid, as_db), cells=cells, engine="numpy")
    assert np.array_equal(a.index, b.index)
    # weight only the main lobe: directions with no weight do not count
    lobe = (ideal.intensity() > 0.1 * ideal.intensity().max()).astype(float)
    c = lem.optimise_quantised_weights(prof, lib, pattern=ideal, pattern_weight=lobe, cells=cells, engine="numpy")
    w = (_map_weights(grid) * lobe).ravel()
    t = np.sqrt(np.abs(ideal.e_theta) ** 2 + np.abs(ideal.e_phi) ** 2).ravel()      # volts; its scale stays 1
    mag = np.linalg.norm(np.stack(op.field(np.einsum("nab,nb->na", c.reflection, prof.incident)), -1), axis=1)
    assert c.info["objective"] == pytest.approx(np.sum(w * (mag - t) ** 2) / np.sum(w * t ** 2), rel=1e-9)


def test_target_input_errors(map_case, cells, plate):
    prof, grid, op, level_db = map_case
    kw = dict(bits=2, cells=cells, engine="numpy")
    f = lambda fields: np.sum(np.abs(fields) ** 2, axis=(-2, -1))            # noqa: E731
    for bad, match in ((dict(peaks=[(0, 60)], pattern=(grid, level_db)), "not both"),
                       (dict(pattern=(grid, level_db), objective="power"), "match"),
                       (dict(pattern_weight=np.ones(grid.shape)), "goes with pattern"),
                       (dict(pattern=(grid, level_db[:-1])), "shape"),
                       (dict(pattern=(grid, level_db), pattern_weight=np.zeros(grid.shape)), "pattern_weight"),
                       (dict(pattern=(lem.SphericalGrid(grid.az_deg, grid.el_deg, radius=5.0), level_db)), "far-field"),
                       (dict(pattern=level_db), "SphericalGrid"),
                       (dict(peaks=[(0, 60, -1.0)]), "positive"),
                       (dict(peaks=[(0, 95)]), "elevation"),
                       (dict(nulls=[(0, 60, 1, 2)]), "azimuth, elevation"),
                       (dict(nulls=[]), "empty"),
                       (dict(peaks=[(0, -60)]), "nothing can be sent"),
                       (dict(peaks=[(0, 60)], objective=f, operator=op), "function")):
        with pytest.raises(E, match=match):
            lem.optimise_quantised_weights(prof, **{**kw, **bad})
