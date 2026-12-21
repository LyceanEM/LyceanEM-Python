"""
Modelling a Physical Channel in the Time Domain
================================================

The two-horn channel of the previous example driven by a chirp: received
waveforms as the plate turns, a time-of-flight map, and the frequency
response recovered from the waveforms.

:func:`lyceanem.time_domain.scattering` takes the excitation waveform,
models the channel at every FFT frequency in the waveform's band in one
sweep (rays are traced once and shared by every frequency), and returns the
real fields :math:`e(t)` at the receiver by inverse FFT [AEE §1.4].
"""
import numpy as np
from scipy.signal import chirp

import lyceanem as lem

# %%
# Sampling
# --------
# 23 GHz sampling and a 40 ns record (LyceanEM 0.1 used 100 ns; the longest
# path here takes about 14 ns, so 40 ns holds every arrival and the pulse,
# and the NumPy engine needs fewer frequencies). The geometry is meshed at
# half a wavelength at 10 GHz, the top of the chirp.

sample_rate = 23e9
record = 40e-9
num_samples = int(record * sample_rate)
model_frequency = 10e9
wavelength = lem.C0 / model_frequency

# %%
# Geometry
# --------
# As in the frequency-domain example, with the transmitter at 2.695 m and
# the receiver at 1.427 m.

horn_body, horn_aperture = lem.mesh.horn(58e-3, 58e-3, 128e-3, wall=2e-3, flare_deg=12.0,
                                         spacing=wavelength / 2)
tx_pose = lem.Pose.from_euler(x_deg=90).rotated(z_deg=-90).translated((2.695, 0, 0))
rx_pose = lem.Pose.from_euler(x_deg=90).translated((0, 1.427, 0))
transmitter = lem.Antenna(aperture=horn_aperture, pose=tx_pose)
receiver_points = horn_aperture.transformed(rx_pose)
horn_bodies = [horn_body.transformed(tx_pose), horn_body.transformed(rx_pose)]

plate = lem.mesh.plate(0.3, 0.3, spacing=wavelength / 2)
plate_base = lem.Pose.from_euler(y_deg=90).translated((29e-3, 0, 0))

# %%
# Excitation waveform
# -------------------
# A 5 ns linear chirp from 2 to 10 GHz with a little noise, scaled for
# 10 mW into 50 ohms. The waveform multiplies the aperture field of the
# excitation, here vertical polarisation normalised to 1 W, so the chirp
# amplitude sets the radiated power.

rng = np.random.default_rng(0)
pulse_time = 5e-9
t_pulse = np.arange(int(pulse_time * sample_rate)) / sample_rate
impedance = 50.0
v_peak = np.sqrt(2 * 0.01 * impedance)
signal = v_peak * chirp(t_pulse, f0=2e9, t1=pulse_time, f1=10e9, method="linear")
signal = signal + rng.normal(0, 1e-4, len(signal))
excitation = lem.Uniform((0, 1, 0), power=1.0, frame="local")

# %%
# Rotating the plate
# ------------------
# Every 2 degrees from 0 to 90. One Solver keeps the engine; each call
# traces its rays once for all 320 frequencies in the 2-10 GHz band.

solver = lem.Solver()
angles = np.linspace(0, 90, 46)
e = np.zeros((len(angles), num_samples, 3))
for i, a in enumerate(angles):
    env = lem.Environment(blockers=horn_bodies,
                          scatterers=[plate.transformed(plate_base.rotated(z_deg=a))])
    series = lem.time_domain.scattering(
        transmitter, receiver_points, excitation=excitation, signal=signal,
        sample_rate=sample_rate, num_samples=num_samples, band=(2e9, 10e9),
        environment=env, scattering=1, solver=solver)
    e[i] = series.integrated() / horn_aperture.areas.sum()     # mean field over the aperture

times = series.times
print(f"{len(series.frequencies)} frequencies modelled from "
      f"{series.frequencies[0] / 1e9:.2f} to {series.frequencies[-1] / 1e9:.2f} GHz")

# %%
# Receiver noise is added to the received waveforms.

e = e + rng.normal(0, 1e-5, e.shape)

# %%
# Time of flight
# --------------
# Received power in the vertical (z) field against plate angle and time. The
# line-of-sight arrival comes first; the plate reflection follows and is
# strongest at the specular angle.

# :func:`lyceanem.plotting.plot_map` draws any 2D array over two axes; here
# the first 30 ns of the record.

p = 10 * np.log10(e[..., 2] ** 2 / impedance + 1e-30)
first = times <= 30e-9
lem.plotting.plot_map(angles - 45, times[first] * 1e9, (p - p.max())[:, first].T,
                      x_label="Plate angle from specular (deg)", y_label="Time of flight (ns)",
                      scalar_label="Received power (dB)", clim=(-80, 0),
                      title="Received power vs time for a rotating plate").show()

# %%
# Frequency response at 10 GHz
# ----------------------------
# Dividing the received spectrum by the excitation spectrum gives the
# transfer function. A frequency-domain run at 10 GHz gives the same
# numbers directly; the two agree because both are the same model.

freqs = np.fft.rfftfreq(num_samples, 1 / sample_rate)
k = int(np.argmin(np.abs(freqs - model_frequency)))
S = np.fft.rfft(signal, num_samples)[k]
H = np.fft.rfft(e, axis=1)[:, k, :] / S

direct = np.array([solver.scattering(
    transmitter, receiver_points, excitation=excitation, frequency=freqs[k],
    environment=lem.Environment(blockers=horn_bodies,
                                scatterers=[plate.transformed(plate_base.rotated(z_deg=a))]),
    scattering=1).integrated() / horn_aperture.areas.sum() for a in angles[::5]])

level = 20 * np.log10(np.abs(H) + 1e-30)
top = level[:, 2].max()
lem.plotting.line_chart(
    angles - 45,
    {f"{name} (from waveforms)": level[:, c] - top for c, name in enumerate(("Ex", "Ey", "Ez"))},
    points={"Ez (frequency domain)":
            (angles[::5] - 45, 20 * np.log10(np.abs(direct[:, 2])) - top)},
    x_label="Plate angle from specular (deg)", y_label="Normalised level (dB)",
    x_range=(-45, 45), y_range=(-60, 2), title=f"S21 at {freqs[k] / 1e9:.2f} GHz").show()
