Numerics
========

Sampling
--------

Each sample is a node of the centroid quadrature rule on its triangle, exact
for linear integrands, with error proportional to the square of the
triangle size [Dunavant 1985]. On a plate at normal incidence the error in
radar cross section is 0.25 dB at :math:`\lambda/10` and 0.06 dB at
:math:`\lambda/20`: halving the spacing divides the error by four, as the
rule predicts. Apertures are smooth fields and converge at
:math:`\lambda/4` to :math:`\lambda/2`.

Single precision
----------------

GPUs compute in float32, with a relative rounding of about
:math:`6\times10^{-8}` [Goldberg 1991]. Phase is the sensitive quantity: a
path of length :math:`R` carries a phase error of about
:math:`kR\times10^{-7}`. LyceanEM keeps every float32 distance short:

* within a frame, coordinates are offsets from the frame origin, a few
  kilometres at most;
* between frames and between sub-blocks, the path is float64 on the host
  and only the offsets are float32 (:doc:`/user_guide/long_paths`);
* sums over many sources are split into partial sums added at the end,
  which lowers the rounding bound from about :math:`N\epsilon` to about
  :math:`(N/n + n)\epsilon` for :math:`n` parts [Higham ch. 4].

``engine="numpy", precision="single"`` reproduces the GPU arithmetic on the
CPU, so single-precision effects can be measured against the float64
reference.

Linearity
---------

Every model is linear in the excitation. Element patterns, coupling
matrices and time series rely on it: one run per element (sharing the ray
work) gives every beam by superposition, and one sweep over frequency gives
every waveform by inverse FFT [Oppenheim & Schafer].

Validation
----------

The test suite checks, on both engines where available:

* the propagator against the potentials by finite differences and against
  Faraday's law (relative error :math:`3.5\times10^{-7}`);
* plate radar cross section against closed-form physical optics;
* impedance-plate reflection against the TE and TM reflection coefficients
  (:math:`4\times10^{-15}`);
* aperture gain against :math:`4\pi A/\lambda^2`, element superposition
  against direct models, coupling against fields at points;
* time-domain results against frequency-domain results at every bin;
* long paths against a direct float64 sum;
* the ray tests against brute force on every pair;
* coordinate and polarisation conventions against LyceanEM 0.1.
