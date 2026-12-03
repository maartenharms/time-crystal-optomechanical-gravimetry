"""Unit tests verifying scaling laws, quantum/thermal limits, isolation, and link budgets."""

import numpy as np
import pytest

from tcog_sim.benchmarks import (
    COMMERCIAL_BASELINES,
    evaluate_baseline_link,
    minimum_mass_for_target_asd,
    uq_2026_reference_check,
)
from tcog_sim.constants import G, HBAR, K_B
from tcog_sim.models import (
    AdditiveFloorReadout,
    Environment,
    GradiometerConfig,
    IsolationStack,
    MechanicalSensor,
    QuantumLimitedReadout,
    ReadoutModel,
    Transmitter,
)
from tcog_sim.physics import (
    dipole_delta_g,
    effective_bandwidth_hz,
    evaluate_link_budget,
    ggn_psd,
    isolated_seismic_psd,
    pendulum_transmissibility,
    quadrupole_delta_g,
    raw_seismic_psd,
    receiver_noise_breakdown,
    required_integration_time_s,
    rotor_mechanics,
    signal_rms,
    sql_acceleration_psd,
    thermal_acceleration_psd,
    transmitter_delta_g,
)


def test_asymptotic_scaling_dipole_and_quadrupole() -> None:
    """Verify exact 1/r^3 dipole and 1/r^4 quadrupole asymptotic scaling and prefactors."""
    mass = 1800.0
    half_span = 2.5
    r1, r2 = 500.0, 1000.0

    dg_d1 = dipole_delta_g(mass, half_span, r1)
    dg_d2 = dipole_delta_g(mass, half_span, r2)
    slope_dipole = np.log(dg_d2 / dg_d1) / np.log(r2 / r1)
    assert abs(slope_dipole - (-3.0)) < 0.01

    dipole_asym = 4.0 * G * mass * half_span / (r2**3)
    assert np.isclose(dg_d2, dipole_asym, rtol=1e-4)

    dg_q1 = quadrupole_delta_g(mass, half_span, r1)
    dg_q2 = quadrupole_delta_g(mass, half_span, r2)
    slope_quad = np.log(dg_q2 / dg_q1) / np.log(r2 / r1)
    assert abs(slope_quad - (-4.0)) < 0.01

    quad_asym = 4.5 * G * mass * (half_span**2) / (r2**4)
    assert np.isclose(dg_q2, quad_asym, rtol=1e-4)


def test_validation_and_singularity_guards() -> None:
    """Verify invalid parameters and r <= half_span singularities raise ValueError."""
    with pytest.raises(ValueError):
        dipole_delta_g(1800.0, 2.5, 2.5)
    with pytest.raises(ValueError):
        quadrupole_delta_g(1800.0, 2.5, 2.0)
    with pytest.raises(ValueError):
        Transmitter(mass_kg=-1.0)
    with pytest.raises(ValueError):
        MechanicalSensor(quality_factor=0.0)
    with pytest.raises(ValueError):
        MechanicalSensor(temperature_k=-0.1)
    with pytest.raises(ValueError):
        effective_bandwidth_hz(0.0)


def test_rotor_mechanics_values() -> None:
    """Verify symmetric dumbbell carrier/spin relation and centrifugal loads."""
    tx_1hz = Transmitter(mass_kg=1800.0, span_m=5.0, carrier_freq_hz=1.0, mode="quadrupole")
    rm_1 = rotor_mechanics(tx_1hz)
    assert np.isclose(rm_1.mech_freq_hz, 0.5)
    assert np.isclose(rm_1.rpm, 30.0)
    assert np.isclose(rm_1.tip_speed_m_s, 2.5 * np.pi)
    assert np.isclose(rm_1.centrifugal_force_n, 900.0 * (np.pi**2) * 2.5)

    tx_10hz = Transmitter(mass_kg=1800.0, span_m=5.0, carrier_freq_hz=10.0, mode="quadrupole")
    rm_10 = rotor_mechanics(tx_10hz)
    assert np.isclose(rm_10.mech_freq_hz, 5.0)
    assert np.isclose(rm_10.rpm, 300.0)
    assert np.isclose(rm_10.centrifugal_force_n, 100.0 * rm_1.centrifugal_force_n)
    assert np.isclose(rm_10.rotational_energy_j, 0.5 * 1800.0 * (2.5**2) * ((10.0 * np.pi) ** 2))

    with pytest.raises(ValueError):
        rotor_mechanics(Transmitter(mode="dipole"))


def test_thermal_and_sql_identities() -> None:
    """Verify thermal scaling, free-mass SQL limit, and on-resonance thermal/SQL ratio."""
    s_10mk = MechanicalSensor(test_mass_kg=1e-3, temperature_k=0.01, resonant_freq_hz=1.0, quality_factor=1e6)
    s_02mk = MechanicalSensor(test_mass_kg=1e-3, temperature_k=0.2e-3, resonant_freq_hz=1.0, quality_factor=1e6)

    asd_10 = np.sqrt(thermal_acceleration_psd(s_10mk))
    asd_02 = np.sqrt(thermal_acceleration_psd(s_02mk))
    assert np.isclose(asd_02 / asd_10, np.sqrt(0.2 / 10.0), rtol=1e-12)

    # Free-mass SQL limit at omega >> omega_0
    f_high = 1000.0
    omega_high = 2.0 * np.pi * f_high
    sql_high = sql_acceleration_psd(f_high, s_10mk)
    sql_free = 2.0 * HBAR * (omega_high**2) / s_10mk.test_mass_kg
    assert np.isclose(sql_high, sql_free, rtol=1e-4)

    # On-resonance ratio S_th / S_SQL(omega_0) == 2 * k_B * T / (hbar * omega_0)
    omega_0 = 2.0 * np.pi * s_10mk.resonant_freq_hz
    ratio = thermal_acceleration_psd(s_10mk) / sql_acceleration_psd(s_10mk.resonant_freq_hz, s_10mk)
    expected_ratio = (2.0 * K_B * s_10mk.temperature_k) / (HBAR * omega_0)
    assert np.isclose(ratio, expected_ratio, rtol=1e-12)


def test_pendulum_isolation_regimes() -> None:
    """Verify DC unity, resonance amplification, and both viscous roll-off regimes."""
    stack = IsolationStack(stages=4, natural_freq_hz=0.5, damping_ratio=0.15)

    # Low-frequency DC limit T_N -> 1
    assert np.isclose(pendulum_transmissibility(1e-3, stack), 1.0, rtol=1e-4)

    # Resonance amplification near f_0
    assert pendulum_transmissibility(0.5, stack) > 1.0

    # Intermediate regime 1 << u << 1/(2*zeta) ~ 3.33 -> near f^-2 per stage (f^-8 for 4 stages)
    # Using small damping to cleanly isolate the undamped u^-2 regime
    light_stack = IsolationStack(stages=4, natural_freq_hz=0.5, damping_ratio=1e-3)
    t_a = pendulum_transmissibility(5.0, light_stack)
    t_b = pendulum_transmissibility(10.0, light_stack)
    slope_mid = np.log(t_b / t_a) / np.log(10.0 / 5.0)
    assert abs(slope_mid - (-8.0)) < 0.05

    # Viscous high-frequency asymptote u >> 1/(2*zeta) -> T_1 ~ 2*zeta/u -> f^-1 per stage (f^-4 for 4 stages)
    t_hi_a = pendulum_transmissibility(500.0, stack)
    t_hi_b = pendulum_transmissibility(1000.0, stack)
    slope_hi = np.log(t_hi_b / t_hi_a) / np.log(1000.0 / 500.0)
    assert abs(slope_hi - (-4.0)) < 0.02


def test_readout_protocol_and_gradiometer() -> None:
    """Verify ReadoutModel protocol, orbital noise removal, and gradiometer CMRR math."""
    sensor = MechanicalSensor(test_mass_kg=1e-3, temperature_k=0.2e-3, resonant_freq_hz=1.0, quality_factor=1e6)
    stack = IsolationStack()
    env_earth = Environment(terrestrial=True)
    env_orbit = Environment(terrestrial=False)

    q_readout = QuantumLimitedReadout(sql_factor=1.0)
    a_readout = AdditiveFloorReadout(asd_m_s2_rt_hz=1e-12)
    assert isinstance(q_readout, ReadoutModel)
    assert isinstance(a_readout, ReadoutModel)

    # Orbital mode removes seismic and GGN completely
    bd_orbit = receiver_noise_breakdown(1.0, sensor, env_orbit, stack)
    assert bd_orbit["seismic_raw"] == 0.0
    assert bd_orbit["seismic_isolated"] == 0.0
    assert bd_orbit["ggn"] == 0.0

    # Gradiometer in orbit doubles uncorrelated local PSD
    grad = GradiometerConfig(enabled=True, baseline_m=2.0, cmrr=100.0)
    bd_orbit_grad = receiver_noise_breakdown(1.0, sensor, env_orbit, stack, grad=grad)
    assert np.isclose(bd_orbit_grad["total"], 2.0 * bd_orbit["total"], rtol=1e-12)

    # Terrestrial gradiometer suppresses GGN+seismic by CMRR^2
    bd_earth = receiver_noise_breakdown(1.0, sensor, env_earth, stack)
    bd_earth_grad = receiver_noise_breakdown(1.0, sensor, env_earth, stack, grad=grad)
    expected = 2.0 * (bd_earth["thermal"] + bd_earth["sql"]) + (bd_earth["seismic_isolated"] + bd_earth["ggn"]) / (100.0**2)
    assert np.isclose(bd_earth_grad["total"], expected, rtol=1e-12)

    # Differential signal is strictly smaller than single-sensor signal and shrinks as dx -> 0
    tx = Transmitter()
    res_single = evaluate_link_budget(tx, 50.0, 60.0, sensor, env_earth, stack)
    res_grad = evaluate_link_budget(tx, 50.0, 60.0, sensor, env_earth, stack, grad=grad)
    res_grad_small = evaluate_link_budget(
        tx, 50.0, 60.0, sensor, env_earth, stack, grad=GradiometerConfig(enabled=True, baseline_m=0.1, cmrr=100.0)
    )
    assert res_grad.delta_g_peak_to_peak_m_s2 < res_single.delta_g_peak_to_peak_m_s2
    assert res_grad_small.delta_g_peak_to_peak_m_s2 < res_grad.delta_g_peak_to_peak_m_s2


def test_link_budget_roundtrip_and_array_scaling() -> None:
    """Verify closed-form integration time round-trip and classical/Heisenberg array scaling."""
    tx = Transmitter(carrier_freq_hz=3.0)
    sensor = MechanicalSensor(test_mass_kg=1e-3, temperature_k=0.2e-3)
    env = Environment(terrestrial=True)
    stack = IsolationStack()

    bd = receiver_noise_breakdown(tx.carrier_freq_hz, sensor, env, stack)
    dg = float(transmitter_delta_g(tx, 50.0))
    tau_req = required_integration_time_s(dg, float(bd["total"]), target_snr_db=6.0)
    res = evaluate_link_budget(tx, 50.0, tau_req, sensor, env, stack)
    assert np.isclose(res.snr_db, 6.0, atol=1e-9)

    res_1 = evaluate_link_budget(tx, 50.0, 60.0, sensor, env, stack, n_receivers=1)
    res_10_cl = evaluate_link_budget(tx, 50.0, 60.0, sensor, env, stack, n_receivers=10, array_mode="classical")
    res_10_he = evaluate_link_budget(tx, 50.0, 60.0, sensor, env, stack, n_receivers=10, array_mode="heisenberg")
    assert np.isclose(res_10_cl.snr_db - res_1.snr_db, 10.0, atol=1e-9)
    assert np.isclose(res_10_he.snr_db - res_1.snr_db, 20.0, atol=1e-9)


def test_crossover_solver_and_benchmarks() -> None:
    """Verify minimum_mass_for_target_asd exact round-trip and baseline evaluations."""
    target_asd = COMMERCIAL_BASELINES["gwr_iosg"].asd_m_s2_rt_hz
    m_min = minimum_mass_for_target_asd(
        target_asd=target_asd,
        freq_hz=3.0,
        temperature_k=0.2e-3,
        quality_factor=1e6,
        resonant_freq_hz=1.0,
        include_sql=True,
    )
    sensor = MechanicalSensor(
        test_mass_kg=m_min,
        temperature_k=0.2e-3,
        resonant_freq_hz=1.0,
        quality_factor=1e6,
        include_sql=True,
    )
    achieved_asd = np.sqrt(thermal_acceleration_psd(sensor) + sql_acceleration_psd(3.0, sensor))
    assert np.isclose(achieved_asd, target_asd, rtol=1e-12)

    uq = uq_2026_reference_check()
    assert 1e-7 < uq["estimated_axial_delta_g_m_s2"] < 1e-5

    tx = Transmitter(carrier_freq_hz=1.0)
    bl = evaluate_baseline_link(tx, 50.0, 60.0, COMMERCIAL_BASELINES["exail_aqg"].asd_m_s2_rt_hz)
    assert bl.total_noise_asd_m_s2_rt_hz > COMMERCIAL_BASELINES["exail_aqg"].asd_m_s2_rt_hz
