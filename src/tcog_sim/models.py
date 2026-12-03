"""Frozen dataclasses and readout protocol for near-field gravimetry simulation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable

import numpy as np

from tcog_sim.constants import HBAR


@dataclass(frozen=True)
class Transmitter:
    """Near-field mechanical gravitational transmitter configuration."""

    mass_kg: float = 1800.0
    span_m: float = 5.0
    carrier_freq_hz: float = 1.0
    mode: Literal["dipole", "quadrupole"] = "quadrupole"
    bar_cross_section_m2: float = 0.01

    def __post_init__(self) -> None:
        if self.mass_kg <= 0.0:
            raise ValueError("mass_kg must be positive.")
        if self.span_m <= 0.0:
            raise ValueError("span_m must be positive.")
        if self.carrier_freq_hz <= 0.0:
            raise ValueError("carrier_freq_hz must be positive.")
        if self.mode not in ("dipole", "quadrupole"):
            raise ValueError(f"Invalid mode {self.mode!r}; expected 'dipole' or 'quadrupole'.")
        if self.bar_cross_section_m2 <= 0.0:
            raise ValueError("bar_cross_section_m2 must be positive.")

    @property
    def half_span_m(self) -> float:
        """Half-stroke h for dipole or arm radius R for symmetric dumbbell quadrupole."""
        return 0.5 * self.span_m


@dataclass(frozen=True)
class RotorMechanics:
    """Structural and rotational mechanics summary for a spinning dumbbell quadrupole."""

    mech_freq_hz: float
    rpm: float
    tip_speed_m_s: float
    centrifugal_force_n: float
    tensile_stress_pa: float
    rotational_energy_j: float


@dataclass(frozen=True)
class IsolationStack:
    """N-stage cascaded vacuum pendulum vibration isolation parameters."""

    stages: int = 4
    natural_freq_hz: float = 0.5
    damping_ratio: float = 0.15

    def __post_init__(self) -> None:
        if self.stages < 0:
            raise ValueError("stages must be non-negative.")
        if self.natural_freq_hz <= 0.0:
            raise ValueError("natural_freq_hz must be positive.")
        if self.damping_ratio <= 0.0:
            raise ValueError("damping_ratio must be positive.")


@dataclass(frozen=True)
class MechanicalSensor:
    """Macroscopic cryogenic mechanical test-mass resonator."""

    test_mass_kg: float = 1e-3
    temperature_k: float = 0.01
    resonant_freq_hz: float = 1.0
    quality_factor: float = 1e6
    readout_asd_floor: float = 0.0
    include_sql: bool = True

    def __post_init__(self) -> None:
        if self.test_mass_kg <= 0.0:
            raise ValueError("test_mass_kg must be positive.")
        if self.temperature_k <= 0.0:
            raise ValueError("temperature_k must be positive.")
        if self.resonant_freq_hz <= 0.0:
            raise ValueError("resonant_freq_hz must be positive.")
        if self.quality_factor <= 0.0:
            raise ValueError("quality_factor must be positive.")
        if self.readout_asd_floor < 0.0:
            raise ValueError("readout_asd_floor must be non-negative.")


@runtime_checkable
class ReadoutModel(Protocol):
    """Plug-in interface for displacement/phase readout acceleration PSD (Stage 2 ready)."""

    def acceleration_psd(
        self, freq_hz: np.ndarray | float, sensor: MechanicalSensor
    ) -> np.ndarray | float:
        """Return excess one-sided acceleration PSD (m^2/s^4/Hz) from readout chain."""
        ...


@dataclass(frozen=True)
class QuantumLimitedReadout:
    """Linear continuous displacement readout scaled relative to the mechanical SQL."""

    sql_factor: float = 1.0

    def __post_init__(self) -> None:
        if self.sql_factor < 0.0:
            raise ValueError("sql_factor must be non-negative.")

    def acceleration_psd(
        self, freq_hz: np.ndarray | float, sensor: MechanicalSensor
    ) -> np.ndarray | float:
        omega = 2.0 * np.pi * np.asarray(freq_hz, dtype=float)
        if np.any(omega <= 0.0):
            raise ValueError("freq_hz must be positive.")
        omega_0 = 2.0 * np.pi * sensor.resonant_freq_hz
        sql_psd = (2.0 * HBAR / sensor.test_mass_kg) * np.sqrt(
            (omega_0**2 - omega**2) ** 2 + (omega * omega_0 / sensor.quality_factor) ** 2
        )
        result = self.sql_factor * sql_psd
        return float(result) if np.ndim(freq_hz) == 0 else result


@dataclass(frozen=True)
class AdditiveFloorReadout:
    """Constant additive acceleration ASD floor (m/s^2/sqrt(Hz)) for instrument baselines."""

    asd_m_s2_rt_hz: float

    def __post_init__(self) -> None:
        if self.asd_m_s2_rt_hz < 0.0:
            raise ValueError("asd_m_s2_rt_hz must be non-negative.")

    def acceleration_psd(
        self, freq_hz: np.ndarray | float, sensor: MechanicalSensor
    ) -> np.ndarray | float:
        psd_val = self.asd_m_s2_rt_hz**2
        if np.ndim(freq_hz) == 0:
            return float(psd_val)
        return np.full_like(np.asarray(freq_hz, dtype=float), psd_val, dtype=float)


@dataclass(frozen=True)
class Environment:
    """Seismic and unshieldable Gravity-Gradient Noise (GGN) environment model."""

    seismic_ref_asd: float = 1e-8
    seismic_cap_factor: float = 5.0
    seismic_slope: float = -1.2
    ggn_ref_asd: float = 3e-11
    terrestrial: bool = True

    def __post_init__(self) -> None:
        if self.seismic_ref_asd < 0.0:
            raise ValueError("seismic_ref_asd must be non-negative.")
        if self.seismic_cap_factor <= 0.0:
            raise ValueError("seismic_cap_factor must be positive.")
        if self.ggn_ref_asd < 0.0:
            raise ValueError("ggn_ref_asd must be non-negative.")


@dataclass(frozen=True)
class GradiometerConfig:
    """Dual-sensor differential gradiometer geometry and common-mode rejection."""

    enabled: bool = False
    baseline_m: float = 2.0
    cmrr: float = 100.0

    def __post_init__(self) -> None:
        if self.baseline_m <= 0.0:
            raise ValueError("baseline_m must be positive.")
        if self.cmrr < 1.0:
            raise ValueError("cmrr must be >= 1.0.")


@dataclass(frozen=True)
class LinkBudgetResult:
    """Complete gravitational telemetry link-budget evaluation at a fixed range."""

    distance_m: float
    carrier_freq_hz: float
    delta_g_peak_to_peak_m_s2: float
    g_rms_m_s2: float
    total_noise_asd_m_s2_rt_hz: float
    bandwidth_hz: float
    sigma_noise_m_s2: float
    snr_linear: float
    snr_db: float
    capacity_bits_per_min: float
    integration_time_s: float
