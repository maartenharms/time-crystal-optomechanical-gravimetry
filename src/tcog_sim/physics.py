"""Pure headless physics models for near-field gravitational telemetry."""

from __future__ import annotations

from typing import Literal

import numpy as np

from tcog_sim.constants import G, HBAR, K_B
from tcog_sim.models import (
    Environment,
    GradiometerConfig,
    IsolationStack,
    LinkBudgetResult,
    MechanicalSensor,
    ReadoutModel,
    RotorMechanics,
    Transmitter,
)


def _format_output(value: np.ndarray | float, is_scalar: bool) -> np.ndarray | float:
    return float(np.asarray(value).item()) if is_scalar else np.asarray(value, dtype=float)


def dipole_delta_g(
    mass_kg: float,
    half_span_m: float,
    distance_m: np.ndarray | float,
) -> np.ndarray | float:
    """Exact on-axis peak-to-peak Newtonian shift (m/s^2) for a dipole counterweight.

    Delta g = G*M/(r - h)^2 - G*M/(r + h)^2, where h = Delta_d / 2.
    """
    if mass_kg <= 0.0:
        raise ValueError("mass_kg must be positive.")
    if half_span_m <= 0.0:
        raise ValueError("half_span_m must be positive.")
    r = np.asarray(distance_m, dtype=float)
    if np.any(r <= half_span_m):
        raise ValueError("distance_m must strictly exceed half_span_m.")
    dg = (G * mass_kg / (r - half_span_m) ** 2) - (G * mass_kg / (r + half_span_m) ** 2)
    return _format_output(dg, np.ndim(distance_m) == 0)


def quadrupole_delta_g(
    mass_kg: float,
    radius_m: float,
    distance_m: np.ndarray | float,
) -> np.ndarray | float:
    """Exact on-axis peak-to-peak Newtonian shift (m/s^2) for a spinning dumbbell.

    Two point masses of M/2 separated by 2*R; compares aligned vs. transverse orientations:
    Delta g = [G*(M/2)/(r - R)^2 + G*(M/2)/(r + R)^2] - G*M*r / (r^2 + R^2)^(3/2).
    """
    if mass_kg <= 0.0:
        raise ValueError("mass_kg must be positive.")
    if radius_m <= 0.0:
        raise ValueError("radius_m must be positive.")
    r = np.asarray(distance_m, dtype=float)
    if np.any(r <= radius_m):
        raise ValueError("distance_m must strictly exceed radius_m.")
    aligned = (G * (0.5 * mass_kg) / (r - radius_m) ** 2) + (
        G * (0.5 * mass_kg) / (r + radius_m) ** 2
    )
    transverse = (G * mass_kg * r) / ((r**2 + radius_m**2) ** 1.5)
    dg = aligned - transverse
    return _format_output(dg, np.ndim(distance_m) == 0)


def transmitter_delta_g(
    tx: Transmitter,
    distance_m: np.ndarray | float,
) -> np.ndarray | float:
    """Compute exact peak-to-peak on-axis Newtonian shift for a Transmitter."""
    if tx.mode == "dipole":
        return dipole_delta_g(tx.mass_kg, tx.half_span_m, distance_m)
    return quadrupole_delta_g(tx.mass_kg, tx.half_span_m, distance_m)


def signal_rms(delta_g_peak_to_peak: np.ndarray | float) -> np.ndarray | float:
    """RMS signal amplitude for a sinusoidal carrier with peak-to-peak swing Delta g."""
    rms = np.asarray(delta_g_peak_to_peak, dtype=float) / (2.0 * np.sqrt(2.0))
    return _format_output(rms, np.ndim(delta_g_peak_to_peak) == 0)


def rotor_mechanics(tx: Transmitter) -> RotorMechanics:
    """Compute structural and rotational loads for a symmetric dumbbell quadrupole."""
    if tx.mode != "quadrupole":
        raise ValueError("rotor_mechanics is only defined for mode='quadrupole'.")
    r_arm = tx.half_span_m
    f_mech = 0.5 * tx.carrier_freq_hz
    omega_mech = 2.0 * np.pi * f_mech
    rpm = 60.0 * f_mech
    tip_speed = omega_mech * r_arm
    centrifugal_force = 0.5 * tx.mass_kg * (omega_mech**2) * r_arm
    tensile_stress = centrifugal_force / tx.bar_cross_section_m2
    rotational_energy = 0.5 * tx.mass_kg * (r_arm**2) * (omega_mech**2)
    return RotorMechanics(
        mech_freq_hz=float(f_mech),
        rpm=float(rpm),
        tip_speed_m_s=float(tip_speed),
        centrifugal_force_n=float(centrifugal_force),
        tensile_stress_pa=float(tensile_stress),
        rotational_energy_j=float(rotational_energy),
    )


def thermal_acceleration_psd(sensor: MechanicalSensor) -> float:
    """One-sided thermal Brownian acceleration PSD (m^2/s^4/Hz): 4*k_B*T*omega_0/(m*Q)."""
    omega_0 = 2.0 * np.pi * sensor.resonant_freq_hz
    return float((4.0 * K_B * sensor.temperature_k * omega_0) / (sensor.test_mass_kg * sensor.quality_factor))


def sql_acceleration_psd(
    freq_hz: np.ndarray | float,
    sensor: MechanicalSensor,
) -> np.ndarray | float:
    """One-sided mechanical Standard Quantum Limit acceleration PSD (m^2/s^4/Hz)."""
    f = np.asarray(freq_hz, dtype=float)
    if np.any(f <= 0.0):
        raise ValueError("freq_hz must be positive.")
    omega = 2.0 * np.pi * f
    omega_0 = 2.0 * np.pi * sensor.resonant_freq_hz
    psd = (2.0 * HBAR / sensor.test_mass_kg) * np.sqrt(
        (omega_0**2 - omega**2) ** 2 + (omega * omega_0 / sensor.quality_factor) ** 2
    )
    return _format_output(psd, np.ndim(freq_hz) == 0)


def raw_seismic_psd(
    freq_hz: np.ndarray | float,
    env: Environment,
) -> np.ndarray | float:
    """One-sided raw underground seismic acceleration PSD (m^2/s^4/Hz)."""
    f = np.asarray(freq_hz, dtype=float)
    if np.any(f <= 0.0):
        raise ValueError("freq_hz must be positive.")
    if not env.terrestrial:
        zeros = np.zeros_like(f, dtype=float)
        return _format_output(zeros, np.ndim(freq_hz) == 0)
    asd = env.seismic_ref_asd * np.minimum(env.seismic_cap_factor, f**env.seismic_slope)
    psd = asd**2
    return _format_output(psd, np.ndim(freq_hz) == 0)


def pendulum_transmissibility(
    freq_hz: np.ndarray | float,
    stack: IsolationStack,
) -> np.ndarray | float:
    """Amplitude transmissibility T_N(f) of an N-stage damped vacuum pendulum stack."""
    f = np.asarray(freq_hz, dtype=float)
    if np.any(f <= 0.0):
        raise ValueError("freq_hz must be positive.")
    if stack.stages == 0:
        ones = np.ones_like(f, dtype=float)
        return _format_output(ones, np.ndim(freq_hz) == 0)
    u = f / stack.natural_freq_hz
    zeta = stack.damping_ratio
    t1 = np.sqrt((1.0 + (2.0 * zeta * u) ** 2) / ((1.0 - u**2) ** 2 + (2.0 * zeta * u) ** 2))
    tn = t1**stack.stages
    return _format_output(tn, np.ndim(freq_hz) == 0)


def isolated_seismic_psd(
    freq_hz: np.ndarray | float,
    env: Environment,
    stack: IsolationStack,
) -> np.ndarray | float:
    """Mechanically isolated seismic acceleration PSD (m^2/s^4/Hz)."""
    seis = np.asarray(raw_seismic_psd(freq_hz, env), dtype=float)
    tn = np.asarray(pendulum_transmissibility(freq_hz, stack), dtype=float)
    psd = seis * (tn**2)
    return _format_output(psd, np.ndim(freq_hz) == 0)


def ggn_psd(
    freq_hz: np.ndarray | float,
    env: Environment,
) -> np.ndarray | float:
    """Unshieldable terrestrial Gravity-Gradient Noise (GGN) PSD (m^2/s^4/Hz)."""
    f = np.asarray(freq_hz, dtype=float)
    if np.any(f <= 0.0):
        raise ValueError("freq_hz must be positive.")
    if not env.terrestrial:
        zeros = np.zeros_like(f, dtype=float)
        return _format_output(zeros, np.ndim(freq_hz) == 0)
    asd = env.ggn_ref_asd * (f**-2)
    psd = asd**2
    return _format_output(psd, np.ndim(freq_hz) == 0)


def receiver_noise_breakdown(
    freq_hz: np.ndarray | float,
    sensor: MechanicalSensor,
    env: Environment,
    stack: IsolationStack,
    grad: GradiometerConfig | None = None,
    readout_model: ReadoutModel | None = None,
) -> dict[str, np.ndarray | float]:
    """Compute one-sided acceleration PSD breakdown (m^2/s^4/Hz) for a receiver pod."""
    f = np.asarray(freq_hz, dtype=float)
    if np.any(f <= 0.0):
        raise ValueError("freq_hz must be positive.")
    is_scalar = np.ndim(freq_hz) == 0

    th_val = thermal_acceleration_psd(sensor)
    thermal = np.full_like(f, th_val, dtype=float)
    if readout_model is not None:
        sql = np.zeros_like(f, dtype=float)
        readout = np.full_like(f, sensor.readout_asd_floor**2, dtype=float) + np.asarray(
            readout_model.acceleration_psd(f, sensor), dtype=float
        )
    else:
        sql = (
            np.asarray(sql_acceleration_psd(f, sensor), dtype=float)
            if sensor.include_sql
            else np.zeros_like(f, dtype=float)
        )
        readout = np.full_like(f, sensor.readout_asd_floor**2, dtype=float)

    seis_raw = np.asarray(raw_seismic_psd(f, env), dtype=float)
    seis_iso = np.asarray(isolated_seismic_psd(f, env, stack), dtype=float)
    ggn = np.asarray(ggn_psd(f, env), dtype=float)

    if grad is not None and grad.enabled:
        cmrr2 = grad.cmrr**2
        local_psd = 2.0 * (thermal + sql + readout)
        env_psd = (seis_iso + ggn) / cmrr2
        total = local_psd + env_psd
    else:
        total = thermal + sql + readout + seis_iso + ggn

    return {
        "thermal": _format_output(thermal, is_scalar),
        "sql": _format_output(sql, is_scalar),
        "readout": _format_output(readout, is_scalar),
        "seismic_raw": _format_output(seis_raw, is_scalar),
        "seismic_isolated": _format_output(seis_iso, is_scalar),
        "ggn": _format_output(ggn, is_scalar),
        "total": _format_output(total, is_scalar),
    }


def effective_bandwidth_hz(integration_time_s: float) -> float:
    """Coherent integration narrowband noise bandwidth B = 1 / (2 * tau)."""
    if integration_time_s <= 0.0:
        raise ValueError("integration_time_s must be positive.")
    return float(0.5 / integration_time_s)


def evaluate_link_budget(
    tx: Transmitter,
    distance_m: float,
    integration_time_s: float,
    sensor: MechanicalSensor,
    env: Environment,
    stack: IsolationStack,
    grad: GradiometerConfig | None = None,
    n_receivers: int = 1,
    array_mode: Literal["classical", "heisenberg"] = "classical",
    readout_model: ReadoutModel | None = None,
) -> LinkBudgetResult:
    """Evaluate gravitational telemetry SNR and Shannon capacity for a given link."""
    if n_receivers < 1:
        raise ValueError("n_receivers must be >= 1.")
    if array_mode not in ("classical", "heisenberg"):
        raise ValueError(f"Invalid array_mode {array_mode!r}; expected 'classical' or 'heisenberg'.")

    dg1 = float(transmitter_delta_g(tx, distance_m))
    if grad is not None and grad.enabled:
        dg2 = float(transmitter_delta_g(tx, distance_m + grad.baseline_m))
        dg_eff = abs(dg1 - dg2)
    else:
        dg_eff = dg1

    g_rms = float(signal_rms(dg_eff))
    breakdown = receiver_noise_breakdown(
        tx.carrier_freq_hz,
        sensor=sensor,
        env=env,
        stack=stack,
        grad=grad,
        readout_model=readout_model,
    )
    total_psd = float(breakdown["total"])
    total_asd = float(np.sqrt(total_psd))
    bandwidth = effective_bandwidth_hz(integration_time_s)
    sigma_noise = float(np.sqrt(total_psd * bandwidth))

    array_gain = np.sqrt(float(n_receivers)) if array_mode == "classical" else float(n_receivers)
    snr_amp = (g_rms / sigma_noise) * array_gain
    snr_power = float(snr_amp**2)
    snr_db = float(10.0 * np.log10(snr_power))
    capacity_bps = bandwidth * np.log2(1.0 + snr_power)
    capacity_bpm = float(60.0 * capacity_bps)

    return LinkBudgetResult(
        distance_m=float(distance_m),
        carrier_freq_hz=float(tx.carrier_freq_hz),
        delta_g_peak_to_peak_m_s2=float(dg_eff),
        g_rms_m_s2=g_rms,
        total_noise_asd_m_s2_rt_hz=total_asd,
        bandwidth_hz=bandwidth,
        sigma_noise_m_s2=sigma_noise,
        snr_linear=snr_power,
        snr_db=snr_db,
        capacity_bits_per_min=capacity_bpm,
        integration_time_s=float(integration_time_s),
    )


def required_integration_time_s(
    delta_g_pp: float,
    total_noise_psd: float,
    target_snr_db: float = 6.0,
    n_receivers: int = 1,
    array_mode: Literal["classical", "heisenberg"] = "classical",
) -> float:
    """Closed-form coherent integration time (s) required to reach target_snr_db."""
    if delta_g_pp <= 0.0:
        raise ValueError("delta_g_pp must be positive.")
    if total_noise_psd <= 0.0:
        raise ValueError("total_noise_psd must be positive.")
    if n_receivers < 1:
        raise ValueError("n_receivers must be >= 1.")
    if array_mode not in ("classical", "heisenberg"):
        raise ValueError(f"Invalid array_mode {array_mode!r}.")

    g_rms = float(signal_rms(delta_g_pp))
    target_power_snr = 10.0 ** (target_snr_db / 10.0)
    array_power_gain = float(n_receivers) if array_mode == "classical" else float(n_receivers**2)
    tau = (target_power_snr * total_noise_psd) / (2.0 * (g_rms**2) * array_power_gain)
    return float(tau)
