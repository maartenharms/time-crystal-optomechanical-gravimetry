"""Headless sub-mK superfluid Helium-3 time-crystal optomechanical readout model.

Grounded in Makinen et al. (2025, Nature Communications, DOI 10.1038/s41467-025-64673-8)
and standard continuous-measurement cavity-optomechanics noise theory (Clerk et al. 2010;
Aspelmeyer et al. 2014). Uses one-sided PSDs consistent with ``tcog_sim.physics``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from tcog_sim.constants import (
    G_EARTH,
    HBAR,
    HE3_DENSITY_KG_M3,
    HE3_SURFACE_TENSION_N_M,
    HE3_TC_ZERO_BAR_K,
)
from tcog_sim.models import MechanicalSensor
from tcog_sim.physics import sql_acceleration_psd


def _format_output(value: np.ndarray | float, is_scalar: bool) -> np.ndarray | float:
    return float(np.asarray(value).item()) if is_scalar else np.asarray(value, dtype=float)


def is_superfluid_he3_zero_bar(temperature_k: float) -> bool:
    """Return True if temperature_k is strictly below the 0-bar superfluid 3He Tc (0.93 mK)."""
    if temperature_k <= 0.0:
        raise ValueError("temperature_k must be positive.")
    return bool(temperature_k < HE3_TC_ZERO_BAR_K)


@dataclass(frozen=True)
class He3TimeCrystalConfig:
    """Superfluid Helium-3-B continuous magnon time-crystal readout parameters."""

    larmor_freq_hz: float = 833e3
    linewidth_hz: float = 0.5
    magnon_number: float = 1e12
    linear_coupling_rad_s_m: float = 0.0
    quadratic_coupling_rad_s_m2: float = 2.0 * np.pi * 1e10
    bias_displacement_m: float = 1e-3
    readout_efficiency: float = 1e-3
    technical_freq_noise_asd_hz: float = 0.0

    def __post_init__(self) -> None:
        if self.larmor_freq_hz <= 0.0:
            raise ValueError("larmor_freq_hz must be positive.")
        if self.linewidth_hz <= 0.0:
            raise ValueError("linewidth_hz must be positive.")
        if self.magnon_number <= 0.0:
            raise ValueError("magnon_number must be positive.")
        if not (0.0 < self.readout_efficiency <= 1.0):
            raise ValueError("readout_efficiency must lie in (0, 1].")
        if self.technical_freq_noise_asd_hz < 0.0:
            raise ValueError("technical_freq_noise_asd_hz must be non-negative.")

    @property
    def kappa_rad_s(self) -> float:
        """Time-crystal energy/amplitude decay rate kappa = 2*pi*linewidth_hz (rad/s)."""
        return float(2.0 * np.pi * self.linewidth_hz)

    @property
    def effective_coupling_rad_s_m(self) -> float:
        """Linearized frequency-displacement pull G_eff = G_1 + G_2 * x_0 (rad s^-1 m^-1)."""
        return float(
            self.linear_coupling_rad_s_m + self.quadratic_coupling_rad_s_m2 * self.bias_displacement_m
        )


@dataclass(frozen=True)
class He3TimeCrystalReadout:
    """Dispersive continuous time-crystal optomechanical readout implementing ReadoutModel."""

    config: He3TimeCrystalConfig = He3TimeCrystalConfig()

    def imprecision_displacement_psd(
        self, freq_hz: np.ndarray | float
    ) -> np.ndarray | float:
        """One-sided displacement imprecision PSD S_x^imp(omega) (m^2 / Hz)."""
        f = np.asarray(freq_hz, dtype=float)
        if np.any(f <= 0.0):
            raise ValueError("freq_hz must be positive.")
        is_scalar = np.ndim(freq_hz) == 0

        g_eff = abs(self.config.effective_coupling_rad_s_m)
        if g_eff == 0.0:
            inf_arr = np.full_like(f, np.inf, dtype=float)
            return _format_output(inf_arr, is_scalar)

        omega = 2.0 * np.pi * f
        kappa = self.config.kappa_rad_s
        eta = self.config.readout_efficiency
        n_m = self.config.magnon_number

        quantum_imp = (kappa * (1.0 + 4.0 * (omega / kappa) ** 2)) / (
            8.0 * eta * (g_eff**2) * n_m
        )
        tech_imp = ((2.0 * np.pi * self.config.technical_freq_noise_asd_hz) ** 2) / (g_eff**2)
        return _format_output(quantum_imp + tech_imp, is_scalar)

    def backaction_force_psd(self, freq_hz: np.ndarray | float) -> np.ndarray | float:
        """One-sided quantum back-action force PSD S_F^BA(omega) (N^2 / Hz)."""
        f = np.asarray(freq_hz, dtype=float)
        if np.any(f <= 0.0):
            raise ValueError("freq_hz must be positive.")
        is_scalar = np.ndim(freq_hz) == 0

        g_eff = abs(self.config.effective_coupling_rad_s_m)
        omega = 2.0 * np.pi * f
        kappa = self.config.kappa_rad_s
        n_m = self.config.magnon_number

        ba = (8.0 * (HBAR**2) * (g_eff**2) * n_m) / (
            kappa * (1.0 + 4.0 * (omega / kappa) ** 2)
        )
        return _format_output(ba, is_scalar)

    def acceleration_psd_components(
        self,
        freq_hz: np.ndarray | float,
        sensor: MechanicalSensor,
    ) -> dict[str, np.ndarray | float]:
        """Return imprecision, backaction, total readout PSD, SQL PSD, and SQL ASD ratio."""
        f = np.asarray(freq_hz, dtype=float)
        if np.any(f <= 0.0):
            raise ValueError("freq_hz must be positive.")
        is_scalar = np.ndim(freq_hz) == 0

        omega = 2.0 * np.pi * f
        omega_0 = 2.0 * np.pi * sensor.resonant_freq_hz
        inv_suscept_sq = (omega_0**2 - omega**2) ** 2 + (omega * omega_0 / sensor.quality_factor) ** 2

        sx_imp = np.asarray(self.imprecision_displacement_psd(f), dtype=float)
        sf_ba = np.asarray(self.backaction_force_psd(f), dtype=float)

        sa_imp = sx_imp * inv_suscept_sq
        sa_ba = sf_ba / (sensor.test_mass_kg**2)
        total = sa_imp + sa_ba
        sql_psd = np.asarray(sql_acceleration_psd(f, sensor), dtype=float)
        sql_asd_ratio = np.sqrt(total / sql_psd)

        return {
            "imprecision": _format_output(sa_imp, is_scalar),
            "backaction": _format_output(sa_ba, is_scalar),
            "total": _format_output(total, is_scalar),
            "sql_psd": _format_output(sql_psd, is_scalar),
            "sql_asd_ratio": _format_output(sql_asd_ratio, is_scalar),
        }

    def acceleration_psd(
        self,
        freq_hz: np.ndarray | float,
        sensor: MechanicalSensor,
    ) -> np.ndarray | float:
        """Total one-sided readout acceleration PSD (ReadoutModel protocol)."""
        return self.acceleration_psd_components(freq_hz, sensor)["total"]

    def optimal_coupling_rad_s_m(
        self,
        freq_hz: float,
        sensor: MechanicalSensor,
    ) -> float:
        """Closed-form G_eff,opt balancing quantum imprecision and back-action at freq_hz."""
        if freq_hz <= 0.0:
            raise ValueError("freq_hz must be positive.")
        omega = 2.0 * np.pi * freq_hz
        omega_0 = 2.0 * np.pi * sensor.resonant_freq_hz
        kappa = self.config.kappa_rad_s
        inv_suscept_mag = np.sqrt(
            (omega_0**2 - omega**2) ** 2 + (omega * omega_0 / sensor.quality_factor) ** 2
        )
        num = sensor.test_mass_kg * kappa * (1.0 + 4.0 * (omega / kappa) ** 2) * inv_suscept_mag
        den = 8.0 * HBAR * self.config.magnon_number * np.sqrt(self.config.readout_efficiency)
        return float(np.sqrt(num / den))


@dataclass(frozen=True)
class He3SurfaceCell:
    """Cylindrical superfluid Helium-3 cell supporting free-surface gravity-capillary modes."""

    radius_m: float = 3e-3
    depth_m: float = 5e-3
    bessel_root: float = 1.8411837813406593
    density_kg_m3: float = HE3_DENSITY_KG_M3
    surface_tension_n_m: float = HE3_SURFACE_TENSION_N_M

    def __post_init__(self) -> None:
        if self.radius_m <= 0.0:
            raise ValueError("radius_m must be positive.")
        if self.depth_m <= 0.0:
            raise ValueError("depth_m must be positive.")
        if self.bessel_root <= 0.0:
            raise ValueError("bessel_root must be positive.")
        if self.density_kg_m3 <= 0.0:
            raise ValueError("density_kg_m3 must be positive.")
        if self.surface_tension_n_m < 0.0:
            raise ValueError("surface_tension_n_m must be non-negative.")


def surface_wave_gravity_response(
    cell: He3SurfaceCell,
    delta_g_m_s2: float,
    g0: float = G_EARTH,
) -> dict[str, float]:
    """Compute gravity-capillary surface mode frequency and linear gravity responsivity."""
    if g0 <= 0.0:
        raise ValueError("g0 must be positive.")
    k = cell.bessel_root / cell.radius_m
    grav_term = g0 * k
    cap_term = (cell.surface_tension_n_m / cell.density_kg_m3) * (k**3)
    tanh_kd = float(np.tanh(k * cell.depth_m))
    omega_m = float(np.sqrt((grav_term + cap_term) * tanh_kd))
    mode_freq_hz = omega_m / (2.0 * np.pi)
    df_dg = (k * tanh_kd) / (4.0 * np.pi * omega_m)
    delta_f_hz = df_dg * delta_g_m_s2
    return {
        "mode_freq_hz": float(mode_freq_hz),
        "wavenumber_m_inv": float(k),
        "gravity_fraction": float(grav_term / (grav_term + cap_term)),
        "df_dg_hz_per_m_s2": float(df_dg),
        "delta_f_hz": float(delta_f_hz),
        "fractional_freq_shift": float(delta_f_hz / mode_freq_hz),
    }
