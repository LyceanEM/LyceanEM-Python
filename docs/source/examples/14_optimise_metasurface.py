"""
Optimising a Metasurface with Dr.Jit: Low RCS over a Span of Radar Looks
========================================================================

Example 13 sent one radar look's specular return elsewhere with a hologram,
but gave the plate a flash at another angle. Here the design is optimised
over many looks at once, by gradient descent with Dr.Jit's reverse-mode
automatic differentiation.

* One :class:`~lyceanem.holography.ScatteringOperator` per radar look
  (:func:`~lyceanem.holography.scattering_operator`): the engine computes,
  once, how every unit cell's reflected field reaches that look's receiver
  (single-bounce physical optics, shadowing included).
* The design variable is a lossless reactive impedance per cell,
  Z = jX. Each look then sees its own reflection
  (Z - Z_w)(Z + Z_w)^-1 at its own angle (``from_impedance``). The surface
  reflects everything, so the energy is redistributed rather than absorbed.
* The objective is the mean monostatic RCS over the looks, relative to the
  metal plate's broadside RCS. Dr.Jit differentiates it through the
  operator, which has no loops, in reverse mode (and in forward mode: see
  the check below).

The result is verified with the engine's own
:func:`~lyceanem.monostatic_rcs` on a :class:`~lyceanem.CellImpedance`
surface. Needs Dr.Jit (``pip install "lyceanem[gpu]"``).
"""
import drjit as dr
import numpy as np

import lyceanem as lem
from lyceanem import holography as HG

# sphinx_gallery_thumbnail_number = 2

Float = lem.get_engine("drjit").xp.Float          # the AD Float of LyceanEM's variant (CUDA, Metal or LLVM)

frequency = 10e9
wavelength = lem.C0 / frequency
plate = lem.mesh.plate(6 * wavelength, 6 * wavelength, spacing=wavelength / 6)
cells = HG.unit_cells(plate, wavelength / 4)
print(f"{len(plate)} triangles in {cells.max() + 1} unit cells")

# %%
# One operator per look
# ---------------------
# V polarisation, a look every degree from broadside to 30 degrees in the x-z
# plane. Sample the span densely: with hundreds of free cells, a handful of
# looks would just get exact nulls at those angles and nothing in between.
# Each operator holds the backscatter direction of its own look.

looks = [(0.0, 90.0 - t) for t in np.arange(0.0, 30.1, 1.0)]
ops = [HG.scattering_operator(plate, lem.PlaneWave(look, "V"), [look], frequency=frequency,
                              model="physical_optics", cells=cells) for look in looks]
pec = np.array([op.rcs(op.from_impedance(np.zeros(op.n_parameters)))[0] for op in ops])
print(f"metal plate, monostatic RCS: {10 * np.log10(pec[0]):.1f} dBsm at broadside, "
      f"{10 * np.log10(pec[5:].max()):.1f} dBsm at most beyond 5 degrees")

# %%
# The objective and its gradient
# ------------------------------
# Z = jX with X per cell, in ohms. Start from a mildly random reactance so
# the cells are not all alike.


def objective(X):
    """Mean RCS over the looks relative to the metal plate at broadside (differentiable in X).

    A fixed reference: the metal plate has exact nulls at some looks (30
    degrees for this plate), so dividing look by look would blow up there.
    """
    total = 0.0
    for op in ops:
        total = total + op.rcs(op.from_impedance((0.0, X))) * (1.0 / pec[0] / len(ops))
    return dr.sum(total)


rng = np.random.default_rng(1)
X = Float(rng.normal(0.0, 50.0, ops[0].n_parameters))

# forward mode: the directional derivative along v equals <reverse gradient, v>
dr.enable_grad(X)
v = Float(rng.normal(size=ops[0].n_parameters))
dr.set_grad(X, v)
loss = objective(X)
dr.forward_from(X)
jvp = dr.grad(loss).numpy()[0]
X = dr.detach(X)
dr.enable_grad(X)
dr.backward(objective(X))
print(f"forward-mode derivative {jvp:.6e}, reverse-mode <grad, v> {np.dot(dr.grad(X).numpy(), v.numpy()):.6e}")

# %%
# Optimise
# --------
# Adam, written out so that it works with any Dr.Jit version. The reactance
# is kept within +-2 kOhm.

x = dr.detach(X).numpy().astype(float)
m, s, history = np.zeros_like(x), np.zeros_like(x), []
for it in range(1, 301):
    X = Float(x)
    dr.enable_grad(X)
    loss = objective(X)
    dr.backward(loss)
    g = dr.grad(X).numpy().astype(float)
    m = 0.9 * m + 0.1 * g
    s = 0.999 * s + 0.001 * g * g
    x = np.clip(x - 20.0 * (m / (1 - 0.9 ** it)) / (np.sqrt(s / (1 - 0.999 ** it)) + 1e-12), -2000, 2000)
    history.append(10 * np.log10(float(loss.numpy()[0])))
print(f"mean RCS relative to the metal plate at broadside: {history[0]:.1f} dB at the start, "
      f"{history[-1]:.1f} dB after {len(history)} steps")
lem.plotting.line_chart(np.arange(1, len(history) + 1), {"Mean over looks": history},
                        x_label="Iteration", y_label="Mean RCS / metal at broadside (dB)",
                        title="Adam on the cell reactances").show()

# %%
# Check with the engine
# ---------------------
# The optimised reactances on the plate as a CellImpedance surface, through
# the engine's own monostatic model, every half degree: between the design
# looks as well as on them, and beyond the band. The surface is lossless, so
# the energy has to go somewhere: the peak over the band falls by about
# 30 dB, and the return outside it rises a little. This is single-bounce
# physical optics. Edge diffraction, which ``Physics(edges=True)`` adds for
# metal edges only, sets a floor that this model does not show.

surface = lem.Surface(plate, lem.CellImpedance(1j * x[cells]))
theta = np.arange(0.0, 45.1, 0.5)
mono = {"Metal plate": lem.monostatic_rcs(plate, az_deg=0.0, el_deg=90 - theta, frequency=frequency).rcs("VV"),
        "Optimised metasurface": lem.monostatic_rcs(surface, az_deg=0.0, el_deg=90 - theta,
                                                    frequency=frequency).rcs("VV")}
predicted = [10 * np.log10(op.rcs(op.from_impedance((0.0, x)))[0]) for op in ops]
lem.plotting.line_chart(theta, {k: np.maximum(v, -40) for k, v in mono.items()},
                        points={"Operator, design looks": (90 - np.array(looks)[:, 1], np.maximum(predicted, -40))},
                        x_label="Radar angle from broadside in the x-z plane (deg)",
                        y_label="Monostatic RCS, VV (dBsm)", y_range=(-40, 25), colors={"Metal plate": "black"},
                        title="Optimised for 0-30 degrees").show()
at_looks = mono["Optimised metasurface"][np.searchsorted(theta, 90 - np.array(looks)[:, 1])]
print(f"operator against engine at the design looks: largest difference "
      f"{np.max(np.abs(at_looks - np.array(predicted))):.1e} dB")
band = theta <= 30.0
for name, rcs in mono.items():
    print(f"{name:22s} largest monostatic RCS over 0-30 degrees (every 0.5 degree): {rcs[band].max():6.1f} dBsm; "
          f"over 31-45 degrees: {rcs[~band].max():6.1f} dBsm")
