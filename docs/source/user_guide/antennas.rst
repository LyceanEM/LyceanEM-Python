Antennas and excitations
========================

Antennas
--------

.. code-block:: python

   antenna = lem.Antenna(aperture=points, structure=body, pose=pose, radiator="huygens")
   antenna = antenna.rotated(x_deg=90).translated((2.5, 0, 0))

``aperture``
    A :class:`~lyceanem.PointSet` with areas. Each point samples the
    aperture field.
``structure``
    Optional :class:`~lyceanem.TriangleMesh` or :class:`~lyceanem.Surface`.
    It always blocks rays; with ``scattering >= 1`` it also carries induced
    currents (PEC unless a Surface gives another material).
``pose``
    Applied to aperture and structure together. ``world_aperture()`` and
    ``world_structure()`` return the placed geometry.
``radiator``
    How an aperture field becomes currents.

Radiators
---------

An aperture field :math:`\mathbf{E}_a` at a point with normal
:math:`\hat{n}` becomes equivalent currents per unit area by the surface
equivalence principle [AEE §7.8; AT §12.2]:

.. list-table::
   :header-rows: 1
   :widths: 14 30 56

   * - Radiator
     - Currents
     - Use
   * - ``"huygens"``
     - :math:`\mathbf{J} = -\mathbf{E}_t/\eta,\ \mathbf{M} = \mathbf{E}_a\times\hat{n}`
     - Default. A forward-travelling aperture wave
       (:math:`\mathbf{H} = \hat{n}\times\mathbf{E}/\eta`): horns, arrays
       of patches, any aperture that radiates forwards.
   * - ``"magnetic"``
     - :math:`\mathbf{J} = 0,\ \mathbf{M} = 2\mathbf{E}_a\times\hat{n}`
     - An aperture in a conducting screen, by image theory: Smythe's
       first-kind Rayleigh-Sommerfeld form [AEE §7.4; Smythe 1947].
   * - ``"electric"``
     - :math:`\mathbf{J} = -2\mathbf{E}_a/\eta,\ \mathbf{M} = 0`
     - An electric current element along :math:`\mathbf{E}_a`. The only one
       that radiates a field normal to the surface, like a monopole.

For a tangential field all three give the same far field at broadside,
:math:`\mathbf{F} = -\frac{jk}{4\pi}\sum_i 2\mathbf{E}_{t,i} A_i
e^{jk\hat{r}\cdot\mathbf{r}_i}`. They differ away from broadside: the
Huygens pattern falls as :math:`(1+\cos\theta)/2`, the magnetic one keeps
:math:`\cos\theta` in one plane and 1 in the other, the electric one the
reverse. Every radiator radiates only into the half space its normals face.

Excitations
-----------

An excitation is resolved against the placed aperture when a model runs,
at the model's wavelength.

.. code-block:: python

   lem.Uniform(polarisation=(0, 1, 0), power=1.0)                     # global y
   lem.Uniform((1, -1j, 0), frame="local")                            # circular, (u, v) frame
   lem.Steered((1, 0, 0), direction_deg=(30, 10), frame="local")      # beam to az 30, el 10
   lem.PerPoint(fields)                                               # your own (N, 3) field

:class:`~lyceanem.Uniform`
    Same polarisation, amplitude and phase everywhere.
:class:`~lyceanem.Steered`
    Uniform amplitude with the true-time-delay phase
    :math:`e^{-jk\hat{s}\cdot\mathbf{r}_i}` that adds every point in phase
    along :math:`\hat{s}` [AT §6.3]. Resolved per frequency, so time-domain
    models steer with true time delay.
:class:`~lyceanem.PerPoint`
    Used as given, without normalisation.

``power`` normalises the field so the aperture carries that power,

.. math::
   P = \sum_i \frac{|\mathbf{E}_{\mathrm{rad},i}|^2 A_i}{2\,\mathrm{Re}(\eta)},

where :math:`\mathbf{E}_{\mathrm{rad}}` is the part of the field the radiator
radiates (tangential for Huygens and magnetic, all of it for electric). For
an electrically large aperture this is the radiated power; small apertures
radiate a little less, and ``FarfieldPattern.radiated_power()`` gives the
exact figure.

Local polarisation
------------------

``frame="local"`` gives the polarisation in each point's
:math:`(\hat{u}, \hat{v}, \hat{n})` frame (:doc:`concepts`). For an aperture
facing +z, :math:`\hat{u} = -\hat{y}` and :math:`\hat{v} = +\hat{x}`; for
one facing -x (a horn pointing back along x), :math:`\hat{u} = -\hat{y}` and
:math:`\hat{v} = +\hat{z}`. LyceanEM 0.1's ``excitation_function``
interpreted polarisations this way by default, so ``frame="local"``
reproduces old scripts.
