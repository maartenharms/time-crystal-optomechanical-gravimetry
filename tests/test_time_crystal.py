"""Unit tests for Stage 2 sub-mK superfluid He-3 time-crystal optomechanical readout."""

import numpy as np
import pytest

from tcog_sim.constants import G_EARTH, HBAR
from tcog_sim.models import (
    Environment,
    GradiometerConfig,
    IsolationStack,
    MechanicalSensor,
    ReadoutModel,
    Transmitter,
)
from tcog_sim.physics import (
    evaluate_link_budget,
    receiver_noise_breakdown,
    sql_acceleration_psd,
)
from tcog_sim.time_crystal import (
    He3SurfaceCell,
    He3TimeCrystalConfig,
    He3TimeCrystalReadout,
    is_superfluid_he3_zero_bar,
    surface_wave_gravity_response,
)


def test_readout_protocol_and_no_sql_double_count() -> None:
    """Verify He3TimeCrystalReadout satisfies ReadoutModel and prevents SQL double-counting."""
    cfg = He3TimeCrystalConfig()
    readout = He3TimeCrystalReadout(cfg)
    assert isinstance(readout, ReadoutModel)

    sensor = MechanicalSensor(test_mass_kg=1e-3, temperature_k=0.2e-3, resonant_freq_hz=3.0, quality_factor=1e6)
    env = Environment(terrestrial=False)
    stack = IsolationStack()

    bd = receiver_noise_breakdown(3.0, sensor, env, stack, readout_model=readout)
    assert bd["sql"] == 0.0
    assert np.isclose(bd["readout"], readout.acceleration_psd(3.0, sensor), rtol=1e-12)

    tx = Transmitter(carrier_freq_hz=3.0)
    res = evaluate_link_budget(
        tx=tx,
        distance_m=50.0,
        integration_time_s=60.0,
        sensor=sensor,
        env=Environment(terrestrial=True),
        stack=stack,
        grad=GradiometerConfig(enabled=True, baseline_m=2.0, cmrr=100.0),
        readout_model=readout,
    )
    assert np.isfinite(res.snr_db)


def test_heisenberg_uncertainty_product() -> None:
    """Verify S_x^imp * S_F^BA == hbar^2 / eta across frequencies and linewidths."""
    for eta in (1e-3, 0.1, 1.0):
        for lw in (0.05, 0.5, 5.0):
            readout = He3TimeCrystalReadout(
                He3TimeCrystalConfig(linewidth_hz=lw, readout_efficiency=eta)
            )
            freqs = np.array([0.2, 1.0, 3.0, 10.0])
            sx = readout.imprecision_displacement_psd(freqs)
            sf = readout.backaction_force_psd(freqs)
            assert np.allclose(sx * sf, (HBAR**2) / eta, rtol=1e-12)


def test_optimal_coupling_achieves_sql_over_sqrt_eta() -> None:
    """Verify optimal_coupling_rad_s_m hits exact SQL / sqrt(eta) minimum."""
    eta = 1e-3
    sensor = MechanicalSensor(test_mass_kg=1e-3, temperature_k=0.2e-3, resonant_freq_hz=1.0, quality_factor=1e6)
    base_cfg = He3TimeCrystalConfig(readout_efficiency=eta, linewidth_hz=0.5, magnon_number=1e12)
    base_ro = He3TimeCrystalReadout(base_cfg)

    for f_c in (1.0, 3.0, 10.0):
        g_opt = base_ro.optimal_coupling_rad_s_m(f_c, sensor)
        opt_ro = He3TimeCrystalReadout(
            He3TimeCrystalConfig(
                readout_efficiency=eta,
                linewidth_hz=0.5,
                magnon_number=1e12,
                linear_coupling_rad_s_m=g_opt,
                quadratic_coupling_rad_s_m2=0.0,
                bias_displacement_m=0.0,
            )
        )
        comp = opt_ro.acceleration_psd_components(f_c, sensor)
        assert np.isclose(comp["imprecision"], comp["backaction"], rtol=1e-12)
        expected_total = sql_acceleration_psd(f_c, sensor) / np.sqrt(eta)
        assert np.isclose(comp["total"], expected_total, rtol=1e-12)

        # Perturbing coupling by 2x up or down strictly increases total PSD
        ro_up = He3TimeCrystalReadout(
            He3TimeCrystalConfig(
                readout_efficiency=eta,
                linewidth_hz=0.5,
                magnon_number=1e12,
                linear_coupling_rad_s_m=2.0 * g_opt,
                quadratic_coupling_rad_s_m2=0.0,
                bias_displacement_m=0.0,
            )
        )
        ro_dn = He3TimeCrystalReadout(
            He3TimeCrystalConfig(
                readout_efficiency=eta,
                linewidth_hz=0.5,
                magnon_number=1e12,
                linear_coupling_rad_s_m=0.5 * g_opt,
                quadratic_coupling_rad_s_m2=0.0,
                bias_displacement_m=0.0,
            )
        )
        assert ro_up.acceleration_psd(f_c, sensor) > comp["total"]
        assert ro_dn.acceleration_psd(f_c, sensor) > comp["total"]


def test_quadratic_zero_bias_and_bias_linearization() -> None:
    """Verify unbiased quadratic coupling yields infinite imprecision and bias restores G_eff."""
    cfg_zero = He3TimeCrystalConfig(linear_coupling_rad_s_m=0.0, bias_displacement_m=0.0)
    assert cfg_zero.effective_coupling_rad_s_m == 0.0
    ro_zero = He3TimeCrystalReadout(cfg_zero)
    assert np.isinf(ro_zero.imprecision_displacement_psd(3.0))

    cfg_biased = He3TimeCrystalConfig(
        linear_coupling_rad_s_m=0.0,
        quadratic_coupling_rad_s_m2=2.0 * np.pi * 1e10,
        bias_displacement_m=1e-3,
    )
    assert np.isclose(cfg_biased.effective_coupling_rad_s_m, 2.0 * np.pi * 1e7, rtol=1e-12)


def test_resonant_enhancement_and_linewidth_rolloff() -> None:
    """Verify resonant mechanical tuning and CTC linewidth roll-off behavior."""
    ro = He3TimeCrystalReadout(He3TimeCrystalConfig())  # G_eff/(2*pi) = 1e7 Hz/m, lw = 0.5 Hz
    s_broad = MechanicalSensor(test_mass_kg=1e-3, temperature_k=0.2e-3, resonant_freq_hz=1.0, quality_factor=1e6)
    s_res = MechanicalSensor(test_mass_kg=1e-3, temperature_k=0.2e-3, resonant_freq_hz=3.0, quality_factor=1e6)

    asd_broad = np.sqrt(ro.acceleration_psd(3.0, s_broad))
    asd_res = np.sqrt(ro.acceleration_psd(3.0, s_res))
    assert asd_broad / asd_res > 1e5

    ro_wide = He3TimeCrystalReadout(He3TimeCrystalConfig(linewidth_hz=2.0))
    ro_narrow = He3TimeCrystalReadout(He3TimeCrystalConfig(linewidth_hz=0.02))
    assert ro_narrow.imprecision_displacement_psd(3.0) > ro_wide.imprecision_displacement_psd(3.0)


def test_surface_cell_and_superfluid_regime() -> None:
    """Verify He3 surface-wave mode dispersion and 0-bar superfluid Tc check."""
    cell = He3SurfaceCell()
    resp = surface_wave_gravity_response(cell, delta_g_m_s2=5.41563784291501e-13)
    assert 10.0 <= resp["mode_freq_hz"] <= 15.0

    # Zero surface tension limit: df/f == 0.5 * dg/g
    cell_grav_only = He3SurfaceCell(surface_tension_n_m=0.0)
    dg = 1e-6
    resp_grav = surface_wave_gravity_response(cell_grav_only, delta_g_m_s2=dg, g0=G_EARTH)
    assert np.isclose(resp_grav["fractional_freq_shift"], 0.5 * dg / G_EARTH, rtol=1e-12)

    assert is_superfluid_he3_zero_bar(0.2e-3) is True
    assert is_superfluid_he3_zero_bar(0.01) is False
    with pytest.raises(ValueError):
        He3TimeCrystalConfig(readout_efficiency=0.0)
