"""
Propagation Media from ITU-R Recommendations
=============================================

The air, fog and rain a link passes through, and the walls it meets, from
the ITU-R Recommendations in :mod:`lyceanem.media`. Each medium is defined
by its complex permittivity at every frequency, so the same object sets the
background medium of a model or the material of a layer.

* Clear air: oxygen and water vapour line by line [ITU-R P.676-13] on the
  static refractivity [ITU-R P.453-14].
* Fog and cloud [ITU-R P.840-9], rain [ITU-R P.838-3].
* Building materials [ITU-R P.2040-4]; water, sea water and ice
  [ITU-R P.527-6].
"""
import numpy as np

import lyceanem as lem
from lyceanem import media

# %%
# Clear air, fog and rain
# -----------------------
# Sea-level air (15 degC, 1013.25 hPa, 7.5 g/m^3 of water vapour) has the
# 22 GHz water vapour line, the oxygen complex at 60 GHz, the 118.75 GHz
# oxygen line and the 183 GHz water line. Dilute media add, so fog and rain
# are added to the air. P.840's fog model holds to 200 GHz.

f = np.linspace(1e9, 350e9, 3491)
air = media.Atmosphere()
fog = air + media.Cloud(liquid_water_density_g_m3=0.5)          # thick fog, about 50 m visibility
rain = air + media.Rain(rate_mm_h=25.0)                          # heavy rain, circular polarisation
f_fog = f[f <= 200e9]                                            # P.840's Rayleigh limit
lem.plotting.line_chart(
    f / 1e9, {"Clear air": np.log10(air.specific_attenuation(f)),
              "Air and thick fog": (f_fog / 1e9, np.log10(fog.specific_attenuation(f_fog))),
              "Air and 25 mm/h rain": np.log10(rain.specific_attenuation(f))},
    x_label="Frequency (GHz)", y_label="log10 specific attenuation (dB/km)",
    title="Specific attenuation at sea level").show()

for name, medium in (("clear air", air), ("thick fog", fog), ("25 mm/h rain", rain)):
    print(f"{name:>13}: {medium.specific_attenuation(5.8e9):.4f} dB/km at 5.8 GHz, "
          f"{medium.specific_attenuation(94e9):.2f} dB/km at 94 GHz")

# %%
# The phase of air
# ----------------
# Air is slower than vacuum: n - 1 is about 320 parts per million at sea
# level [ITU-R P.453-14], so 1 km of air holds about a third of a metre
# more path than 1 km of vacuum. Near the absorption lines the refractive
# index also changes with frequency [ITU-R P.676-13 §3].

N = air.refractivity(f)
lem.plotting.line_chart(f / 1e9, {"N' (ppm)": N.real}, x_label="Frequency (GHz)",
                        y_label="Refractivity N' (ppm)", title="Dispersion of sea-level air").show()
excess = air.phase_constant(5.8e9) / (2 * np.pi * 5.8e9 / lem.C0) - 1
print(f"Excess path over 1 km at 5.8 GHz: {1e3 * excess:.3f} m")

# %%
# Altitude
# --------
# The ITU-R reference atmosphere gives temperature, pressure and water
# vapour up to 100 km [ITU-R P.835-7]. The air thins with height, and so
# does its attenuation.

h = np.linspace(0, 30e3, 61)
att = [media.Atmosphere.standard(x).specific_attenuation(60e9) for x in h]
lem.plotting.line_chart(h / 1e3, {"60 GHz": np.log10(att)}, x_label="Altitude (km)",
                        y_label="log10 specific attenuation (dB/km)",
                        title="60 GHz attenuation in the reference atmosphere").show()

# %%
# A 60 GHz link through air
# -------------------------
# The medium goes straight into a model. A small aperture sends to two
# receivers 1 km and 3 km away; between them the field falls by the
# spreading loss (9.5 dB) and by 2 km of oxygen absorption.

wavelength = lem.C0 / 60e9
aperture = lem.mesh.aperture_grid(2 * wavelength, 2 * wavelength, spacing=wavelength / 4)
receivers = lem.PointSet(np.array([[0, 0, 1e3], [0, 0, 3e3]]), np.tile([0, 0, -1.0], (2, 1)))
field = lem.scattering(aperture, receivers, excitation=lem.Uniform((1, 0, 0)), frequency=60e9,
                       medium=air)
drop = 20 * np.log10(np.linalg.norm(field.e[0]) / np.linalg.norm(field.e[1]))
print(f"Field drop from 1 km to 3 km: {drop:.2f} dB = 9.54 dB spreading + "
      f"{drop - 20 * np.log10(3):.2f} dB absorption (P.676: {2 * air.specific_attenuation(60e9):.2f} dB)")

# %%
# A concrete wall
# ---------------
# A 20 cm concrete wall as a layer stack with air behind it [ITU-R P.2040-4].
# The concrete's permittivity and conductivity follow the frequency, so the
# same stack serves a 5.8 GHz and a 28 GHz model.

wall = lem.LayerStack([lem.Layer(0.2, medium=media.BuildingMaterial("concrete"))],
                      backing="free_space")
angles = np.linspace(0, 89, 90)
cos_t = np.cos(np.radians(angles))
lines = {}
for f0 in (5.8e9, 28e9):
    te, tm = wall.reflection(f0, cos_t)
    lines[f"TE {f0 / 1e9:g} GHz"] = 20 * np.log10(np.abs(te))
    lines[f"TM {f0 / 1e9:g} GHz"] = 20 * np.log10(np.abs(tm))
lem.plotting.line_chart(angles, lines, x_label="Angle of incidence (deg)",
                        y_label="|Reflection coefficient| (dB)", y_range=(-40, 1),
                        styles={k: "--" for k in lines if k.startswith("TM")},
                        title="20 cm concrete wall").show()
