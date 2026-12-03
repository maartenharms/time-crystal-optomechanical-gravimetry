"""Verified real-world gravimeter baselines and mass-crossover solvers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from tcog_sim.constants import HBAR, K_B
from tcog_sim.models import Environment, LinkBudgetResult, Transmitter
from tcog_sim.physics import (
    dipole_delta_g,
    effective_bandwidth_hz,
    ggn_psd,
    signal_rms,
    transmitter_delta_g,
)


@dataclass(frozen=True)
class InstrumentBaseline:
    """Reference specifications for commercial and orbital gravimeters/accelerometers."""

    name: str
    asd_m_s2_rt_hz: float
    nyquist_freq_hz: float | None
    notes: str

    def __post_init__(self) -> None:
        if self.asd_m_s2_rt_hz <= 0.0:
            raise ValueError("asd_m_s2_rt_hz must be positive.")
        if self.nyquist_freq_hz is not None and self.nyquist_freq_hz <= 0.0:
            raise ValueError("nyquist_freq_hz must be positive when set.")


COMMERCIAL_BASELINES: dict[str, InstrumentBaseline] = {
    "exail_aqg": InstrumentBaseline(
        name="Exail AQG (Commercial Cold-Atom)",
        asd_m_s2_rt_hz=5.0e-7,
        nyquist_freq_hz=0.925,
        notes="500 nm/s^2/sqrt(Hz) specified short-term sensitivity; ~1.85 Hz discrete cycling rate.",
    ),
    "lab_cold_atom": InstrumentBaseline(
        name="Lab Cold-Atom Gravimeter",
        asd_m_s2_rt_hz=1.0e-8,
        nyquist_freq_hz=1.0,
        notes="State-of-the-art isolated laboratory atom-interferometer benchmark (~10 nm/s^2/sqrt(Hz)).",
    ),
    "gwr_iosg": InstrumentBaseline(
        name="GWR iOSG (Superconducting)",
        asd_m_s2_rt_hz=5.5e-10,
        nyquist_freq_hz=None,
        notes="<0.3 (nm/s^2)^2/Hz observatory PSD (<0.55 nm/s^2/sqrt(Hz)), continuous relative readout.",
    ),
    "lisa_pathfinder": InstrumentBaseline(
        name="LISA Pathfinder (Orbital Drag-Free)",
        asd_m_s2_rt_hz=1.0e-14,
        nyquist_freq_hz=None,
        notes="Conservative orbital drag-free benchmark (achieved ~1.7e-15 m/s^2/sqrt(Hz) in mHz band).",
    ),
}


def uq_2026_reference_check() -> dict[str, float | str]:
    """Sanity check for UQ Nov 2026 Science Advances elevator counterweight demo.

    Published facts: 1.8-tonne (1800 kg) counterweight, ~70 cm brick wall, ~1 bit/min ("GRAVITY").
    Center-to-center distance (1.5 m) and vertical half-stroke (1.5 m, 3 m stroke) are
    geometric estimates for the axial scale check.
    """
    mass_kg = 1800.0
    r_est_m = 1.5
    half_stroke_est_m = 1.0  # conservative 2 m stroke so r > h holds cleanly
    dg_axial = float(dipole_delta_g(mass_kg, half_stroke_est_m, r_est_m))
    return {
        "published_mass_kg": mass_kg,
        "published_wall_thickness_m": 0.70,
        "published_rate_bits_per_min": 1.0,
        "estimated_center_distance_m": r_est_m,
        "estimated_half_stroke_m": half_stroke_est_m,
        "estimated_axial_delta_g_m_s2": dg_axial,
        "note": "Axial dipole approximation for order-of-magnitude check; real shaft geometry is off-axis.",
    }


def minimum_mass_for_target_asd(
    target_asd: float,
    freq_hz: float,
    temperature_k: float,
    quality_factor: float,
    resonant_freq_hz: float | None = None,
    include_sql: bool = True,
) -> float:
    """Closed-form minimum test mass m_min (kg) so thermal + SQL ASD equals target_asd."""
    if target_asd <= 0.0:
        raise ValueError("target_asd must be positive.")
    if freq_hz <= 0.0:
        raise ValueError("freq_hz must be positive.")
    if temperature_k <= 0.0:
        raise ValueError("temperature_k must be positive.")
    if quality_factor <= 0.0:
        raise ValueError("quality_factor must be positive.")

    f0 = freq_hz if resonant_freq_hz is None else resonant_freq_hz
    if f0 <= 0.0:
        raise ValueError("resonant_freq_hz must be positive.")

    omega = 2.0 * np.pi * freq_hz
    omega_0 = 2.0 * np.pi * f0

    c_th = (4.0 * K_B * temperature_k * omega_0) / quality_factor
    c_sql = (
        2.0
        * HBAR
        * np.sqrt((omega_0**2 - omega**2) ** 2 + (omega * omega_0 / quality_factor) ** 2)
        if include_sql
        else 0.0
    )
    return float((c_th + c_sql) / (target_asd**2))


def evaluate_baseline_link(
    tx: Transmitter,
    distance_m: float,
    integration_time_s: float,
    baseline_asd: float,
    env: Environment | None = None,
    include_ggn: bool = True,
) -> LinkBudgetResult:
    """Evaluate link budget for a commercial/lab gravimeter baseline."""
    if baseline_asd <= 0.0:
        raise ValueError("baseline_asd must be positive.")
    if env is None:
        env = Environment(terrestrial=include_ggn)

    dg_pp = float(transmitter_delta_g(tx, distance_m))
    g_rms = float(signal_rms(dg_pp))
    inst_psd = baseline_asd**2
    env_ggn_psd = float(ggn_psd(tx.carrier_freq_hz, env)) if include_ggn else 0.0
    total_psd = inst_psd + env_ggn_psd
    total_asd = float(np.sqrt(total_psd))

    bandwidth = effective_bandwidth_hz(integration_time_s)
    sigma_noise = float(np.sqrt(total_psd * bandwidth))
    snr_amp = g_rms / sigma_noise
    snr_power = float(snr_amp**2)
    snr_db = float(10.0 * np.log10(snr_power))
    capacity_bpm = float(60.0 * bandwidth * np.log2(1.0 + snr_power))

    return LinkBudgetResult(
        distance_m=float(distance_m),
        carrier_freq_hz=float(tx.carrier_freq_hz),
        delta_g_peak_to_peak_m_s2=dg_pp,
        g_rms_m_s2=g_rms,
        total_noise_asd_m_s2_rt_hz=total_asd,
        bandwidth_hz=bandwidth,
        sigma_noise_m_s2=sigma_noise,
        snr_linear=snr_power,
        snr_db=snr_db,
        capacity_bits_per_min=capacity_bpm,
        integration_time_s=float(integration_time_s),
    )
