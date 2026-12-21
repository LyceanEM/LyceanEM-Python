"""Propagation media (lyceanem.media): ITU-R validation data, physics identities and the models."""
import math
import warnings

import numpy as np
import pytest

import lyceanem as lem
from lyceanem import media
from lyceanem.errors import InputError, LyceanEMDeprecationWarning, PhysicsWarning

# ITU-R Study Group 3 validation examples for P.676-13 (CG-3M3J-13-ValEx): dry-air pressure
# 1013.25 hPa, T = 288.15 K, rho = 7.5 g/m^3; f (GHz), gamma_o and gamma_w (dB/km).
P676_13 = [
    (1, 0.00538865816791, 5.0904617325e-05),
    (5, 0.00740042625629, 0.00131345892117),
    (10, 0.00822441670271, 0.00597412524548),
    (15, 0.00961892430115, 0.0194394217584),
    (22, 0.0131302229654, 0.174207033337),
    (23, 0.0138472778555, 0.1804416981),
    (30, 0.0214496842395, 0.0723748630252),
    (45, 0.100080758154, 0.0934004704645),
    (50, 0.277268638531, 0.11115854727),
    (54, 2.21154202637, 0.127361672749),
    (57, 10.0652376721, 0.140613831254),
    (60, 14.6234747965, 0.154841840636),
    (63, 10.8310875114, 0.170254841545),
    (66, 1.96661794477, 0.187577774155),
    (70, 0.304105097147, 0.209887930364),
    (90, 0.0388697110724, 0.341973394422),
    (100, 0.0336254420781, 0.424433522673),
    (118, 1.13486620187, 0.605921952594),
    (119, 1.30637904078, 0.617993479947),
    (150, 0.0143469132743, 1.10921762592),
    (183, 0.0127339088359, 27.6650083142),
    (200, 0.013723561133, 2.87482447792),
    (250, 0.0187538874498, 3.07798974788),
    (300, 0.025759576282, 5.2213290411),
    (325, 0.0300989585941, 37.8621105311),
    (350, 0.0368056270505, 10.1226731395),
]

# ITU-R SG3 validation examples for P.838-3: elevation (deg), f (GHz), R (mm/h), tilt (deg),
# k, alpha, gamma_R (dB/km).
P838_3 = [
    (31.07699124, 14.25, 26.48052, 0, 0.03975488, 1.12418043, 1.58130839),
    (31.07699124, 29, 26.48052, 0, 0.22106804, 0.95320005, 5.02180189),
    (48.24117054, 14.25, 63.62668149, 90, 0.04226474, 1.07871664, 3.72901264),
    (48.24117054, 29, 63.62668149, 90, 0.21517927, 0.93116621, 10.28699163),
]

ITU_DB_KM = 0.1820                      # P.676 eq. (1) as printed


def k0(f):
    return 2 * math.pi * f / lem.C0


# ---------------------------------------------------------------- the atmosphere (P.676, P.453)
def test_gases_match_the_itu_validation_examples():
    f, g_o, g_w = np.array(P676_13).T
    e = 7.5 * 288.15 / 216.7
    air = media.Atmosphere(288.15, 1013.25 + e, 7.5)          # total pressure = dry + vapour
    assert air.dry_pressure_hpa == pytest.approx(1013.25, rel=1e-15)
    n_dry, n_wet = air.gas_refractivities(f * 1e9)
    assert np.allclose(-ITU_DB_KM * f * n_dry.imag, g_o, rtol=1e-10, atol=0)
    assert np.allclose(-ITU_DB_KM * f * n_wet.imag, g_w, rtol=1e-10, atol=0)
    # the medium's alpha is the exact form of eq. (1): 0.18204 f N''
    assert media.DB_KM_PER_GHZ_PPM == pytest.approx(0.18204, abs=1e-5)
    assert np.allclose(air.specific_attenuation(f * 1e9),
                       (g_o + g_w) * media.DB_KM_PER_GHZ_PPM / ITU_DB_KM, rtol=1e-10)


def test_propagation_constant_follows_the_refractivity():
    air = media.Atmosphere()
    f = np.array([1e9, 5.8e9, 22.235e9, 60e9, 183e9])
    N = air.refractivity(f)
    n_dry, n_wet = air.gas_refractivities(f)
    assert np.allclose(N, air.static_refractivity() + n_dry + n_wet, rtol=1e-15)
    g = air.propagation_constant(f)
    assert np.allclose(g, 1j * k0(f) * (1 + 1e-6 * N), rtol=1e-14)        # gamma = j k0 n
    assert np.all(g.real > 0) and np.all(N.imag < 0)                      # passive: Im eps < 0
    assert np.allclose(air.eps_r(f), (1 + 1e-6 * N) ** 2, rtol=1e-15)
    assert np.allclose(air.wave_impedance(f), media.ETA0 / (1 + 1e-6 * N), rtol=1e-12)
    # scalar in, scalar out
    assert isinstance(air.propagation_constant(5.8e9), complex)
    assert isinstance(air.specific_attenuation(5.8e9), float)


def test_static_refractivity_is_p453():
    air = media.Atmosphere(288.15, 1013.25, 7.5)
    e = 7.5 * 288.15 / 216.7
    p = 1013.25 - e
    N0 = 77.6 * p / 288.15 + 72 * e / 288.15 + 3.75e5 * e / 288.15 ** 2
    assert air.static_refractivity() == pytest.approx(N0, rel=1e-14)
    assert 300 < N0 < 330                                                # sea-level air
    # 0.1 evaluated N with pressure in Pa, giving n - 1 = 0.085 at sea level
    beta = air.phase_constant(5.8e9)
    assert beta / k0(5.8e9) - 1 == pytest.approx(1e-6 * N0, rel=1e-3)
    assert beta / k0(5.8e9) - 1 < 4e-4


def test_phase_dispersion_has_the_itu_form():
    air = media.Atmosphere()
    f = np.array([20e9, 58e9, 61e9, 118.75e9])
    n_dry, n_wet = air.gas_refractivities(f)
    phi = air.phase_dispersion(f)
    assert np.allclose(phi, -1.20083 * f / 1e9 * (n_dry + n_wet).real, rtol=1e-5)
    # the dispersive part vanishes at low frequency (N'(0) = 0, the statics are in N0)
    n_dry, n_wet = air.gas_refractivities(1e9)
    assert abs((n_dry + n_wet).real) < 1e-3 * air.static_refractivity()


def test_dry_air_and_out_of_range_warning():
    dry = media.Atmosphere(water_vapour_density_g_m3=0.0)
    assert dry.water_vapour_pressure_hpa == 0
    assert np.imag(dry.gas_refractivities(22.235e9)[1]) == 0
    with pytest.warns(PhysicsWarning, match="1 to 1000 GHz"):
        dry.propagation_constant(0.5e9)


def test_relative_humidity_and_saturation():
    es = media.saturation_vapour_pressure(293.15, 1013.25)
    assert es == pytest.approx(23.38 * 1.0042, rel=2e-3)                 # 23.38 hPa at 20 degC, EF
    air = media.Atmosphere.from_relative_humidity(50, 293.15, 1013.25)
    assert air.relative_humidity == pytest.approx(50, rel=1e-12)
    assert air.water_vapour_density_g_m3 == pytest.approx(216.7 * 0.5 * es / 293.15, rel=1e-12)
    with pytest.raises(InputError):
        media.Atmosphere.from_relative_humidity(120)


def test_atmosphere_checks_its_inputs():
    with pytest.raises(InputError):
        media.Atmosphere(pressure_hpa=-1)
    with pytest.raises(InputError):
        media.Atmosphere(temperature=0)
    with pytest.raises(InputError):                     # vapour pressure above the total
        media.Atmosphere(300, 10, 100)
    with pytest.raises(InputError):
        media.Atmosphere().propagation_constant(-1e9)


# ---------------------------------------------------------------- reference atmosphere (P.835)
def test_reference_atmosphere_is_the_us_standard_atmosphere():
    T, P, rho = media.reference_atmosphere(0.0)
    assert (T, P, rho) == (288.15, 1013.25, 7.5)
    assert media.Atmosphere.standard(0.0) == media.Atmosphere()
    # layer bases, at geometric heights of the geopotential heights 11, 20, 32, 47, 51, 71 km'
    Hp = np.array([11.0, 20.0, 32.0, 47.0, 51.0, 71.0])
    z = 6356.766 * Hp / (6356.766 - Hp) * 1e3
    T, P, _ = media.reference_atmosphere(z)
    assert np.allclose(T, [216.65, 216.65, 228.65, 270.65, 270.65, 214.65], atol=1e-9)
    assert np.allclose(P, [226.3226, 54.74980, 8.680422, 1.109106, 0.6694167, 0.03956649],
                       rtol=1e-5)         # USSA76 layer bases are rounded to ~1e-5
    # continuous, and pressure falls with height
    h = np.linspace(0, 100e3, 20001)
    T, P, rho = media.reference_atmosphere(h)
    assert np.all(np.diff(P) < 0)
    assert np.max(np.abs(np.diff(np.log(P)))) < 2e-3
    # water vapour: 7.5 exp(-h / 2 km) down to a mixing ratio of 2e-6, then the floor
    e = rho * T / 216.7
    high = h > 40e3
    assert np.allclose(e[high] / P[high], 2e-6, rtol=1e-12)
    low = h < 10e3
    assert np.allclose(rho[low], 7.5 * np.exp(-h[low] / 2e3), rtol=1e-12)
    with pytest.raises(InputError):
        media.reference_atmosphere(101e3)


# ---------------------------------------------------------------- clouds and fog (P.840)
@pytest.mark.parametrize("f_ghz, t_c, K_l", [
    (10, 0, 0.09255038228522226), (30, 0, 0.770833923796623), (100, 0, 4.888008390677107),
    (30, 20, 0.4698508949220375), (150, 10, 7.62338376848503)])
def test_cloud_attenuation_is_p840(f_ghz, t_c, K_l):
    fog = media.Cloud(0.5, t_c + 273.15)
    assert fog.specific_attenuation_coefficient(f_ghz * 1e9) == pytest.approx(K_l, rel=1e-12)
    # the Clausius-Mossotti refractivity reproduces K_l rho_l (exact constant for 0.1820)
    assert fog.specific_attenuation(f_ghz * 1e9) == pytest.approx(
        0.5 * K_l * media.DB_KM_PER_GHZ_PPM / ITU_DB_KM, rel=1e-12)
    assert np.real(fog.refractivity(f_ghz * 1e9)) > 0                  # water droplets slow the wave


# ---------------------------------------------------------------- rain (P.838)
@pytest.mark.parametrize("row", P838_3)
def test_rain_matches_the_itu_validation_examples(row):
    el, f, R, tau, k, a, g = row
    kk, aa = media.rain_coefficients(f * 1e9, el, tau)
    assert kk == pytest.approx(k, rel=1e-6) and aa == pytest.approx(a, rel=1e-6)
    assert media.Rain(R, el, tau).specific_attenuation(f * 1e9) == pytest.approx(g, rel=1e-7)


def test_dilute_media_add():
    f = np.array([10e9, 30e9])
    air, fog, rain = media.Atmosphere(), media.Cloud(0.1), media.Rain(25.0)
    wet = air + fog + rain
    assert isinstance(wet, media.Mixture) and len(wet.parts) == 3
    assert np.allclose(wet.refractivity(f), air.refractivity(f) + fog.refractivity(f)
                       + rain.refractivity(f), rtol=1e-15)
    assert np.allclose(wet.specific_attenuation(f), air.specific_attenuation(f)
                       + fog.specific_attenuation(f) + rain.specific_attenuation(f), rtol=1e-9)
    assert np.real(rain.refractivity(f)).tolist() == [0.0, 0.0]          # P.838 gives no phase
    with pytest.raises(TypeError):
        air + media.Water()                                              # not dilute


# ---------------------------------------------------------------- water, ice, materials (P.527, P.2040)
def test_water_and_sea_water():
    assert media.sea_water_conductivity(288.15, 35.0) == pytest.approx(4.2914, rel=1e-4)  # PSS-78
    eps = media.Water(293.15).eps_r(1e6)
    assert eps.real == pytest.approx(77.66 + 103.3 * (300 / 293.15 - 1), rel=1e-6)
    sea = media.SeaWater(293.15, 35.0)
    eps = sea.eps_r(10e6)                         # ionic conduction dominates the loss at 10 MHz
    assert -eps.imag * 2 * math.pi * 10e6 * lem.scene.EPS0 / sea.conductivity == \
        pytest.approx(1.0, rel=1e-3)
    assert 60 < sea.eps_r(1e9).real < 75
    f = np.array([1e9, 10e9, 100e9])
    assert np.all(np.diff(media.Water(293.15).eps_r(f).real) < 0)       # relaxation
    assert np.all(media.SeaWater().eps_r(f).imag < 0)


def test_ice():
    eps = media.Ice(263.15).eps_r(np.array([1e9, 10e9, 100e9]))
    assert np.allclose(eps.real, 3.1884 - 9.1e-4 * 10)
    assert np.all((-eps.imag > 1e-5) & (-eps.imag < 1e-2))


def test_building_materials():
    concrete = media.BuildingMaterial("concrete")
    sigma = 0.0462 * 10 ** 0.7822
    assert concrete.eps_r(10e9) == pytest.approx(5.24 - 1j * sigma / (2 * math.pi * 10e9 * lem.scene.EPS0))
    assert concrete.conductivity(10e9) == pytest.approx(sigma)
    # MathWorks' P.2040-3 implementation: floorboard at 9 GHz, sigma = 0.085726 S/m
    floor = media.BuildingMaterial("floorboard")
    with pytest.warns(PhysicsWarning, match="50 to 100 GHz"):
        assert floor.conductivity(9e9) == pytest.approx(0.085726, rel=1e-5)
        floor.eps_r(9e9)
    with pytest.raises(InputError, match="1-10 GHz"):
        media.BuildingMaterial("wet ground").eps_r(20e9)
    assert media.BuildingMaterial("Wet-Ground").name == "wet_ground"
    assert media.BuildingMaterial.for_frequency("glass", 300e9).variant == 1
    assert media.BuildingMaterial.for_frequency("glass", 30e9).frequency_range == (0.1e9, 100e9)
    assert {"concrete", "brick", "plasterboard", "wood", "glass", "metal"} <= set(
        media.BuildingMaterial.names())
    with pytest.raises(InputError):
        media.BuildingMaterial("unobtainium")


@pytest.mark.parametrize("med", [media.Atmosphere(), media.Atmosphere() + media.Rain(50),
                                 media.SeaWater(), media.BuildingMaterial("brick"), media.Ice()])
def test_every_medium_keeps_the_interface(med):
    f = 10e9
    n = med.refractive_index(f)
    assert med.propagation_constant(f) == pytest.approx(1j * k0(f) * n, rel=1e-12)
    assert med.wave_impedance(f) == pytest.approx(media.ETA0 / n, rel=1e-12)
    assert med.wavelength(f) == pytest.approx(2 * math.pi / med.phase_constant(f), rel=1e-15)
    assert med.frequency_for_wavelength(med.wavelength(f)) == pytest.approx(f, rel=1e-11)
    snap = med.at(f)
    assert isinstance(snap, lem.Medium)
    assert snap.propagation_constant(f) == pytest.approx(med.propagation_constant(f), rel=1e-12)
    assert not med.is_lossless


# ---------------------------------------------------------------- in the models
@pytest.fixture(scope="module")
def small():
    lam = lem.C0 / 60e9
    return lem.mesh.aperture_grid(2 * lam, 2 * lam, spacing=lam / 4)


def test_scattering_in_air_attenuates_by_p676(small):
    f = 60e9
    sinks = lem.PointSet(np.array([[0, 0, 1000.0], [0, 0, 3000.0]]), np.tile([0, 0, -1.0], (2, 1)))
    kw = dict(excitation=lem.Uniform((1, 0, 0)), frequency=f)
    air = media.Atmosphere()
    vac = lem.scattering(small, sinks, **kw)
    wet = lem.scattering(small, sinks, medium=air, **kw)
    # far field on both sinks: the extra loss between them is 2 km of specific attenuation
    loss = 20 * np.log10(np.linalg.norm(wet.e[1]) / np.linalg.norm(wet.e[0])) \
        - 20 * np.log10(np.linalg.norm(vac.e[1]) / np.linalg.norm(vac.e[0]))
    assert -loss == pytest.approx(2.0 * air.specific_attenuation(f), rel=1e-6)
    assert 25 < -loss < 35                                               # about 14.7 dB/km at 60 GHz
    # the same as the frozen medium at this frequency, and wavelength= finds the same frequency
    same = lem.scattering(small, sinks, medium=air.at(f), **kw)
    assert np.allclose(wet.e, same.e, rtol=1e-12, atol=0)
    by_lam = lem.scattering(small, sinks, medium=air, excitation=lem.Uniform((1, 0, 0)),
                            wavelength=air.wavelength(f))
    assert by_lam.frequency == pytest.approx(f, rel=1e-11)
    assert np.allclose(by_lam.e, wet.e, rtol=1e-9)


def test_far_field_and_rcs_need_a_lossless_medium(small):
    with pytest.raises(lem.errors.NotSupportedError):
        lem.farfield(lem.Antenna(aperture=small), excitation=lem.Uniform((0, 1, 0)),
                     grid=lem.SphericalGrid.regular(30.0), frequency=60e9, medium=media.Atmosphere())


@pytest.mark.parametrize("medium", [media.Atmosphere() + media.Cloud(1.0), lem.Medium(conductivity=0.02)])
def test_time_domain_in_a_dispersive_medium_equals_frequency_domain(medium):
    """Two tones through a medium whose gamma and eta differ between them: each bin is exact."""
    lam = lem.C0 / 10e9
    ap = lem.mesh.aperture_grid(2 * lam, 2 * lam, spacing=lam / 4)
    fs, n = 40e9, 400
    f1, f2 = 8e9, 12e9                                                   # bins 80 and 120
    t = np.arange(n) / fs
    sinks = lem.PointSet(np.array([[0, 0, 0.5], [0.1, 0.05, 0.8]]), np.array([[0, 0, -1.0]] * 2))
    sig = np.cos(2 * np.pi * f1 * t) + 0.5 * np.cos(2 * np.pi * f2 * t)
    ts = lem.time_domain.scattering(ap, sinks, excitation=lem.Uniform((1, 0, 0)), signal=sig,
                                    sample_rate=fs, medium=medium)
    ref = 0
    for f, a in ((f1, 1.0), (f2, 0.5)):
        fd = lem.scattering(ap, sinks, excitation=lem.Uniform((1, 0, 0)), frequency=f, medium=medium)
        ref = ref + a * np.real(fd.e[:, None, :] * np.exp(2j * np.pi * f * t)[None, :, None])
    assert np.abs(ts.e - ref).max() / np.abs(ref).max() < 1e-9


@pytest.mark.parametrize("material", ["impedance", "stack"])
@pytest.mark.parametrize("medium", [media.Atmosphere() + media.Cloud(2.0), lem.Medium(conductivity=0.02)])
def test_time_domain_scattering_in_a_dispersive_medium_equals_frequency_domain(material, medium):
    """A mirror in a dispersive medium: eta per bin reaches the surface operators and layer stacks."""
    lam = lem.C0 / 10e9
    ap = lem.mesh.aperture_grid(lam, lam, spacing=lam / 4)
    mirror = lem.mesh.plate(4 * lam, 4 * lam, spacing=lam / 5).transformed(
        lem.Pose.from_euler(x_deg=180).translated([0, 0, 0.3]))
    mat = (lem.Impedance(150.0) if material == "impedance" else
           lem.LayerStack([lem.Layer(lam / 8, medium=media.BuildingMaterial("glass"))]))
    env = lem.Environment(scatterers=[lem.Surface(mirror, mat)])
    fs, n = 40e9, 400
    f1, f2 = 9e9, 11e9
    t = np.arange(n) / fs
    sinks = lem.PointSet(np.array([[0.02, 0, 0.1], [-0.03, 0.01, 0.15]]), np.array([[0, 0, 1.0]] * 2))
    sig = np.cos(2 * np.pi * f1 * t) + np.cos(2 * np.pi * f2 * t)
    kw = dict(excitation=lem.Uniform((1, 0, 0)), environment=env, scattering=1,
              line_of_sight=False, medium=medium)
    ts = lem.time_domain.scattering(ap, sinks, signal=sig, sample_rate=fs, **kw)
    ref = sum(np.real(lem.scattering(ap, sinks, frequency=f, **kw).e[:, None, :]
                      * np.exp(2j * np.pi * f * t)[None, :, None]) for f in (f1, f2))
    assert np.abs(ref).max() > 0
    assert np.abs(ts.e - ref).max() / np.abs(ref).max() < 1e-9


def test_layers_and_backings_take_media():
    f, cos_t = 5e9, np.linspace(0.05, 1, 7)
    concrete = media.BuildingMaterial("concrete")
    a = lem.LayerStack([lem.Layer(0.2, medium=concrete)], backing=media.SeaWater())
    b = lem.LayerStack([lem.Layer(0.2, relative_permittivity=concrete.eps_r(f))],
                       backing=lem.Medium(relative_permittivity=media.SeaWater().eps_r(f)))
    for x, y in zip(a.reflection(f, cos_t), b.reflection(f, cos_t)):
        assert np.allclose(x, y, rtol=1e-13, atol=0)
    with pytest.raises(InputError):
        lem.Layer(0.1, relative_permittivity=4.0, medium=concrete)
    with pytest.raises(InputError):
        lem.Layer(0.1, medium="concrete")


# ---------------------------------------------------------------- LyceanEM 0.1 names
def test_legacy_atmosphere_wrappers():
    import lyceanem.electromagnetics.emfunctions as EM
    with pytest.warns(LyceanEMDeprecationWarning):
        g = EM.calculate_atmospheric_propagation_constant(5.8, 15.0, 1013.25, 7.5)
    assert g == media.Atmosphere(288.15, 1013.25, 7.5).propagation_constant(5.8e9)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", LyceanEMDeprecationWarning)
        assert len(EM.oxygen_lines()) == 44 and len(EM.water_vapour_lines()) == 35
        f = np.array([22.235, 60.0])
        total = EM.calculate_total_gaseous_attenuation(f, 1013.25, 15.0, 7.5)
        db = EM.calculate_oxygen_attenuation(f, 1013.25, 15.0, 7.5) \
            + EM.calculate_water_vapor_attenuation(f, 1013.25, 15.0, 7.5)
        assert np.allclose(total * 1e3 * 20 / np.log(10), db, rtol=1e-12)
        assert EM.calculate_phase_constant(5.8, 15.0, 1013.25, 7.5) == pytest.approx(g.imag)
