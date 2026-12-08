Far fields
==========

Radiation integral
------------------

Far from the sources, :math:`R \approx r - \hat{r}\cdot\mathbf{r}_s` in the
phase and :math:`R \approx r` in the amplitude, and only the radiation
terms survive. The field becomes
:math:`\mathbf{E} = \mathbf{F}\,e^{-jkr}/r` with the far-field vector
[AEE §6.7]

.. math::
   \mathbf{F}(\hat{r}) = -\frac{jk}{4\pi}\sum_s v_s(\hat{r})\,A_s
   \big[\eta\,\mathbf{J}_{s,\perp} + \mathbf{M}_s\times\hat{r}\big]\,
   e^{jk\hat{r}\cdot\mathbf{r}_s},

where :math:`\mathbf{J}_\perp` is the part of :math:`\mathbf{J}` transverse
to :math:`\hat{r}` and :math:`v_s` the visibility along :math:`\hat{r}`.
:func:`~lyceanem.farfield` evaluates this directly for every grid direction;
the phase reference is the global origin.

Directivity
-----------

.. math::
   U(\hat{r}) = \frac{|F_\theta|^2 + |F_\phi|^2}{2\,\mathrm{Re}(\eta)},\qquad
   D(\hat{r}) = \frac{4\pi\,U(\hat{r})}{\oint U\,d\Omega}

[AT ch. 2]. The integral is the trapezoid rule over the grid with weights
:math:`\cos(\mathrm{el})\,\Delta\mathrm{el}\,\Delta\mathrm{az}`; a 2 degree
grid integrates a 20 dBi beam to better than 0.1 dB.

Far-field distance
------------------

The far field is the limit :math:`r\to\infty`. At a finite distance the
phase error across an aperture of size :math:`D` is below
:math:`\pi/8` beyond :math:`2D^2/\lambda` [IEEE Std 145; AT §2.2.4].
A :class:`~lyceanem.SphericalGrid` with a radius evaluates the exact fields
there instead, and warns inside :math:`2D^2/\lambda`.

Aperture projection
-------------------

A uniformly excited planar aperture of area :math:`A` has broadside
directivity :math:`4\pi A/\lambda^2`, the most any aperture of that area
reaches for large apertures [AT ch. 12]; Hannan showed the same bound
governs each element of a large phased array, scaled by the projected area
when scanned [Hannan 1964]. LyceanEM applies it direction by direction with
the visible projected area,

.. math::
   A_{proj}(\hat{r}) = \sum_i A_i\,\max(0, \hat{n}_i\cdot\hat{r})\,v_i(\hat{r}),
   \qquad D_{max}(\hat{r}) = \frac{4\pi A_{proj}(\hat{r})}{\lambda^2}.

It is an envelope, not a pattern: small or strongly curved apertures can
exceed it slightly through edge effects, and real arrays fall below it
through element patterns and mutual coupling.

Radar cross section
-------------------

Under a unit plane wave the monostatic scattering matrix is
:math:`S_{rx,tx} = \sqrt{4\pi}\,\mathbf{F}_{tx}\cdot\hat{e}_{rx}`, with
:math:`\hat{e}_H = \hat\phi` and :math:`\hat{e}_V = \hat\theta` for both
transmit and receive (backscatter alignment), so
:math:`\sigma = |S|^2` [Knott et al.; IEEE Std 1502; Lee & Pottier 2009]. For
a flat plate this reproduces the closed-form physical-optics result
:math:`4\pi A^2/\lambda^2\,\cos^2\theta\,\mathrm{sinc}^2(ka\sin\theta)`
[AEE §11.3] (example 9).
