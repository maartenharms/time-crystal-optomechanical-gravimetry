"""Run full parameter sweeps and export verified metrics to outputs/metrics.json."""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tcog_sim.benchmarks import (
    COMMERCIAL_BASELINES,
    evaluate_baseline_link,
    minimum_mass_for_target_asd,
    uq_2026_reference_check,
)
from tcog_sim.constants import A36_STEEL_YIELD_PA, CFRP_TENSILE_PA, TI6AL4V_YIELD_PA
from tcog_sim.models import (
    Environment,
    GradiometerConfig,
    IsolationStack,
    MechanicalSensor,
    Transmitter,
)
from tcog_sim.physics import (
    dipole_delta_g,
    evaluate_link_budget,
    ggn_psd,
    quadrupole_delta_g,
    receiver_noise_breakdown,
    required_integration_time_s,
    rotor_mechanics,
)
from tcog_sim.time_crystal import (
    He3SurfaceCell,
    He3TimeCrystalConfig,
    He3TimeCrystalReadout,
    is_superfluid_he3_zero_bar,
    surface_wave_gravity_response,
)


def _eval_pod_record(
    label: str,
    tx: Transmitter,
    distance_m: float,
    tau_s: float,
    sensor: MechanicalSensor,
    env: Environment,
    stack: IsolationStack,
    grad: GradiometerConfig | None = None,
    n_receivers: int = 1,
    array_mode: str = "classical",
) -> dict:
    res = evaluate_link_budget(
        tx=tx,
        distance_m=distance_m,
        integration_time_s=tau_s,
        sensor=sensor,
        env=env,
        stack=stack,
        grad=grad,
        n_receivers=n_receivers,
        array_mode=array_mode,  # type: ignore[arg-type]
    )
    tau_6db = required_integration_time_s(
        delta_g_pp=res.delta_g_peak_to_peak_m_s2,
        total_noise_psd=res.total_noise_asd_m_s2_rt_hz**2,
        target_snr_db=6.0,
        n_receivers=n_receivers,
        array_mode=array_mode,  # type: ignore[arg-type]
    )
    bd = receiver_noise_breakdown(tx.carrier_freq_hz, sensor, env, stack, grad=grad)
    return {
        "label": label,
        **asdict(res),
        "tau_for_6db_s": tau_6db,
        "tau_for_6db_min": tau_6db / 60.0,
        "tau_for_6db_hr": tau_6db / 3600.0,
        "noise_asd_breakdown": {k: float(v**0.5) for k, v in bd.items()},
    }


def main() -> None:
    env_earth = Environment(terrestrial=True)
    env_orbit = Environment(terrestrial=False)
    stack = IsolationStack(stages=4, natural_freq_hz=0.5, damping_ratio=0.15)

    sensor_10mk = MechanicalSensor(
        test_mass_kg=1e-3,
        temperature_k=0.01,
        resonant_freq_hz=1.0,
        quality_factor=1e6,
        include_sql=True,
    )
    sensor_02mk = MechanicalSensor(
        test_mass_kg=1e-3,
        temperature_k=0.2e-3,
        resonant_freq_hz=1.0,
        quality_factor=1e6,
        include_sql=True,
    )
    grad_100 = GradiometerConfig(enabled=True, baseline_m=2.0, cmrr=100.0)
    grad_1000 = GradiometerConfig(enabled=True, baseline_m=2.0, cmrr=1000.0)

    # Scenario 0: UQ Nov 2026 Elevator Reference
    uq_ref = uq_2026_reference_check()

    # Scenario 1: 50-meter solid-rock kill test at 1.0 Hz, 3.0 Hz, and 5.0 Hz (tau = 60 s)
    kill_test_50m: dict[str, dict] = {}
    for fc in (1.0, 3.0, 5.0):
        tx = Transmitter(mass_kg=1800.0, span_m=5.0, carrier_freq_hz=fc, mode="quadrupole")
        dg_dipole_50m = float(dipole_delta_g(tx.mass_kg, tx.half_span_m, 50.0))
        dg_quad_50m = float(quadrupole_delta_g(tx.mass_kg, tx.half_span_m, 50.0))

        baselines = {}
        for key, bl in COMMERCIAL_BASELINES.items():
            include_ggn = key != "lisa_pathfinder"
            res = evaluate_baseline_link(
                tx=tx,
                distance_m=50.0,
                integration_time_s=60.0,
                baseline_asd=bl.asd_m_s2_rt_hz,
                env=env_earth if include_ggn else env_orbit,
                include_ggn=include_ggn,
            )
            tau_6db = required_integration_time_s(
                delta_g_pp=res.delta_g_peak_to_peak_m_s2,
                total_noise_psd=res.total_noise_asd_m_s2_rt_hz**2,
                target_snr_db=6.0,
            )
            baselines[key] = {
                "name": bl.name,
                "nyquist_freq_hz": bl.nyquist_freq_hz,
                "above_nyquist": bool(bl.nyquist_freq_hz is not None and fc > bl.nyquist_freq_hz),
                **asdict(res),
                "tau_for_6db_s": tau_6db,
                "tau_for_6db_min": tau_6db / 60.0,
                "tau_for_6db_hr": tau_6db / 3600.0,
            }

        pods = {
            "single_10mk": _eval_pod_record(
                "Single Cryo Mechanical Pod (1 g, 10 mK, Q=1e6)", tx, 50.0, 60.0, sensor_10mk, env_earth, stack
            ),
            "single_02mk": _eval_pod_record(
                "Single Sub-mK Cryo Pod (1 g, 0.2 mK, Q=1e6)", tx, 50.0, 60.0, sensor_02mk, env_earth, stack
            ),
            "grad_02mk_cmrr100": _eval_pod_record(
                "Dual-Sensor Gradiometer (0.2 mK, dx=2 m, CMRR=100)",
                tx,
                50.0,
                60.0,
                sensor_02mk,
                env_earth,
                stack,
                grad=grad_100,
            ),
            "grad_02mk_cmrr1000": _eval_pod_record(
                "Dual-Sensor Gradiometer (0.2 mK, dx=2 m, CMRR=1000)",
                tx,
                50.0,
                60.0,
                sensor_02mk,
                env_earth,
                stack,
                grad=grad_1000,
            ),
            "orbital_02mk": _eval_pod_record(
                "Zero-G Orbital Drag-Free Pod (1 g, 0.2 mK)", tx, 50.0, 60.0, sensor_02mk, env_orbit, stack
            ),
        }

        kill_test_50m[f"{fc:.1f}_hz"] = {
            "carrier_freq_hz": fc,
            "dipole_delta_g_50m_m_s2": dg_dipole_50m,
            "quadrupole_delta_g_50m_m_s2": dg_quad_50m,
            "quadrupole_to_dipole_ratio_50m": dg_quad_50m / dg_dipole_50m,
            "baselines": baselines,
            "pods": pods,
        }

    # Distance checkpoints at fc = 3.0 Hz, tau = 60 s
    tx_3hz = Transmitter(mass_kg=1800.0, span_m=5.0, carrier_freq_hz=3.0, mode="quadrupole")
    distance_checkpoints = []
    for r in (10.0, 25.0, 50.0, 100.0, 200.0):
        distance_checkpoints.append(
            {
                "distance_m": r,
                "quadrupole_delta_g_m_s2": float(quadrupole_delta_g(tx_3hz.mass_kg, tx_3hz.half_span_m, r)),
                "single_02mk_snr_db": evaluate_link_budget(tx_3hz, r, 60.0, sensor_02mk, env_earth, stack).snr_db,
                "grad_cmrr100_snr_db": evaluate_link_budget(
                    tx_3hz, r, 60.0, sensor_02mk, env_earth, stack, grad=grad_100
                ).snr_db,
                "orbital_02mk_snr_db": evaluate_link_budget(tx_3hz, r, 60.0, sensor_02mk, env_orbit, stack).snr_db,
                "gwr_iosg_snr_db": evaluate_baseline_link(
                    tx_3hz, r, 60.0, COMMERCIAL_BASELINES["gwr_iosg"].asd_m_s2_rt_hz, env_earth, True
                ).snr_db,
                "exail_aqg_snr_db": evaluate_baseline_link(
                    tx_3hz, r, 60.0, COMMERCIAL_BASELINES["exail_aqg"].asd_m_s2_rt_hz, env_earth, True
                ).snr_db,
            }
        )

    # Scenario 2: Rotor structural mechanics sweep
    rotor_sweep = []
    for fc in (0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 10.0):
        tx_f = Transmitter(mass_kg=1800.0, span_m=5.0, carrier_freq_hz=fc, mode="quadrupole")
        rm = rotor_mechanics(tx_f)
        rotor_sweep.append(
            {
                "carrier_freq_hz": fc,
                "mech_freq_hz": rm.mech_freq_hz,
                "rpm": rm.rpm,
                "tip_speed_m_s": rm.tip_speed_m_s,
                "centrifugal_force_kn": rm.centrifugal_force_n / 1e3,
                "tensile_stress_mpa": rm.tensile_stress_pa / 1e6,
                "rotational_energy_mj": rm.rotational_energy_j / 1e6,
                "exceeds_a36_steel_yield": rm.tensile_stress_pa > A36_STEEL_YIELD_PA,
                "exceeds_ti6al4v_yield": rm.tensile_stress_pa > TI6AL4V_YIELD_PA,
                "exceeds_cfrp_limit": rm.tensile_stress_pa > CFRP_TENSILE_PA,
                "ggn_asd_m_s2_rt_hz": float(np.sqrt(ggn_psd(fc, env_earth))),
            }
        )

    # Scenario 3: Mass-mismatch crossover benchmarks
    mass_crossover = {}
    for fc in (1.0, 3.0):
        ggn_asd_fc = float(np.sqrt(ggn_psd(fc, env_earth)))
        targets = {
            "exail_aqg": COMMERCIAL_BASELINES["exail_aqg"].asd_m_s2_rt_hz,
            "lab_cold_atom": COMMERCIAL_BASELINES["lab_cold_atom"].asd_m_s2_rt_hz,
            "gwr_iosg": COMMERCIAL_BASELINES["gwr_iosg"].asd_m_s2_rt_hz,
            "terrestrial_ggn": ggn_asd_fc,
        }
        fc_entry = {}
        for temp_label, temp_k in (("10_mK", 0.01), ("0.2_mK", 0.2e-3)):
            fc_entry[temp_label] = {
                t_name: {
                    "target_asd_m_s2_rt_hz": t_val,
                    "min_mass_tuned_f0_kg": minimum_mass_for_target_asd(
                        t_val, fc, temp_k, 1e6, resonant_freq_hz=fc, include_sql=True
                    ),
                    "min_mass_fixed_1hz_kg": minimum_mass_for_target_asd(
                        t_val, fc, temp_k, 1e6, resonant_freq_hz=1.0, include_sql=True
                    ),
                }
                for t_name, t_val in targets.items()
            }
        mass_crossover[f"{fc:.1f}_hz"] = fc_entry

    # Array scaling check at 50 m, 3.0 Hz, tau=60 s, single_02mk
    array_scaling = {}
    for n_rx in (1, 10, 100):
        cl = evaluate_link_budget(
            tx_3hz, 50.0, 60.0, sensor_02mk, env_earth, stack, n_receivers=n_rx, array_mode="classical"
        )
        he = evaluate_link_budget(
            tx_3hz, 50.0, 60.0, sensor_02mk, env_earth, stack, n_receivers=n_rx, array_mode="heisenberg"
        )
        array_scaling[f"N_{n_rx}"] = {
            "classical_snr_db": cl.snr_db,
            "classical_capacity_bpm": cl.capacity_bits_per_min,
            "heisenberg_snr_db": he.snr_db,
            "heisenberg_capacity_bpm": he.capacity_bits_per_min,
        }

    # Stage 2: Sub-mK He-3 Time-Crystal Optomechanical Transduction Sweeps
    sensor_02mk_broad = sensor_02mk  # f0 = 1.0 Hz
    sensor_02mk_res = MechanicalSensor(
        test_mass_kg=1e-3,
        temperature_k=0.2e-3,
        resonant_freq_hz=3.0,
        quality_factor=1e6,
        include_sql=True,
    )
    dg_quad_50m_3hz = float(quadrupole_delta_g(tx_3hz.mass_kg, tx_3hz.half_span_m, 50.0))
    surface_wave_50m_check = surface_wave_gravity_response(He3SurfaceCell(), dg_quad_50m_3hz)

    coupling_sweep_3hz = []
    for g_hz_per_m in (1e5, 1e6, 1e7, 1e8, 1e9):
        cfg = He3TimeCrystalConfig(
            linewidth_hz=0.5,
            magnon_number=1e12,
            linear_coupling_rad_s_m=0.0,
            quadratic_coupling_rad_s_m2=2.0 * np.pi * (g_hz_per_m / 1e-3),
            bias_displacement_m=1e-3,
            readout_efficiency=1e-3,
        )
        ro = He3TimeCrystalReadout(cfg)
        row: dict = {"coupling_hz_per_m": g_hz_per_m}
        for mode_label, sens in (("broadband_f0_1hz", sensor_02mk_broad), ("resonant_f0_3hz", sensor_02mk_res)):
            comp = ro.acceleration_psd_components(3.0, sens)
            link_grad = evaluate_link_budget(
                tx_3hz, 50.0, 60.0, sens, env_earth, stack, grad=grad_100, readout_model=ro
            )
            tau_6db = required_integration_time_s(
                link_grad.delta_g_peak_to_peak_m_s2, link_grad.total_noise_asd_m_s2_rt_hz**2, 6.0
            )
            row[mode_label] = {
                "imprecision_asd": float(np.sqrt(comp["imprecision"])),
                "backaction_asd": float(np.sqrt(comp["backaction"])),
                "total_readout_asd": float(np.sqrt(comp["total"])),
                "sql_asd_ratio": float(comp["sql_asd_ratio"]),
                "grad100_total_asd": link_grad.total_noise_asd_m_s2_rt_hz,
                "grad100_snr_db_50m_60s": link_grad.snr_db,
                "grad100_capacity_bpm": link_grad.capacity_bits_per_min,
                "grad100_tau_6db_s": tau_6db,
            }
        coupling_sweep_3hz.append(row)

    optimal_coupling_benchmarks = {}
    for eta in (1e-3, 1e-1, 1.0):
        eta_entry = {}
        for mode_label, sens in (("broadband_f0_1hz", sensor_02mk_broad), ("resonant_f0_3hz", sensor_02mk_res)):
            ro_tmp = He3TimeCrystalReadout(He3TimeCrystalConfig(linewidth_hz=0.5, magnon_number=1e12, readout_efficiency=eta))
            g_opt_rad = ro_tmp.optimal_coupling_rad_s_m(3.0, sens)
            ro_opt = He3TimeCrystalReadout(
                He3TimeCrystalConfig(
                    linewidth_hz=0.5,
                    magnon_number=1e12,
                    linear_coupling_rad_s_m=g_opt_rad,
                    quadratic_coupling_rad_s_m2=0.0,
                    bias_displacement_m=0.0,
                    readout_efficiency=eta,
                )
            )
            comp_opt = ro_opt.acceleration_psd_components(3.0, sens)
            eta_entry[mode_label] = {
                "optimal_coupling_hz_per_m": float(g_opt_rad / (2.0 * np.pi)),
                "min_readout_asd": float(np.sqrt(comp_opt["total"])),
                "sql_asd_ratio": float(comp_opt["sql_asd_ratio"]),
            }
        optimal_coupling_benchmarks[f"eta_{eta:g}"] = eta_entry

    linewidth_sweep_3hz = []
    for lw_hz in (0.01, 0.1, 0.5, 2.0, 10.0):
        ro_lw = He3TimeCrystalReadout(He3TimeCrystalConfig(linewidth_hz=lw_hz, readout_efficiency=1e-3))
        row_lw: dict = {"linewidth_hz": lw_hz}
        for mode_label, sens in (("broadband_f0_1hz", sensor_02mk_broad), ("resonant_f0_3hz", sensor_02mk_res)):
            link_grad = evaluate_link_budget(
                tx_3hz, 50.0, 60.0, sens, env_earth, stack, grad=grad_100, readout_model=ro_lw
            )
            row_lw[mode_label] = {
                "readout_asd": float(np.sqrt(ro_lw.acceleration_psd(3.0, sens))),
                "grad100_total_asd": link_grad.total_noise_asd_m_s2_rt_hz,
                "grad100_snr_db_50m_60s": link_grad.snr_db,
                "grad100_capacity_bpm": link_grad.capacity_bits_per_min,
            }
        linewidth_sweep_3hz.append(row_lw)

    stage2_time_crystal = {
        "superfluid_he3_check": {
            "0.2_mK_is_superfluid_0bar": is_superfluid_he3_zero_bar(0.2e-3),
            "10_mK_is_superfluid_0bar": is_superfluid_he3_zero_bar(0.01),
        },
        "surface_wave_50m_check": surface_wave_50m_check,
        "coupling_sweep_3hz": coupling_sweep_3hz,
        "optimal_coupling_benchmarks": optimal_coupling_benchmarks,
        "linewidth_sweep_3hz": linewidth_sweep_3hz,
    }

    payload = {
        "metadata": {
            "project": "Time-Crystal Optomechanical Gravimetry (Stages 1 & 2)",
            "author": "Maarten Harms",
            "baseline_transmitter": asdict(Transmitter(mass_kg=1800.0, span_m=5.0, carrier_freq_hz=3.0)),
            "material_yield_limits_mpa": {
                "a36_steel": A36_STEEL_YIELD_PA / 1e6,
                "ti6al4v": TI6AL4V_YIELD_PA / 1e6,
                "cfrp": CFRP_TENSILE_PA / 1e6,
            },
        },
        "uq_2026_reference": uq_ref,
        "kill_test_50m": kill_test_50m,
        "distance_checkpoints_3hz_60s": distance_checkpoints,
        "rotor_mechanics_sweep": rotor_sweep,
        "mass_mismatch_crossover": mass_crossover,
        "array_scaling_50m_3hz_60s": array_scaling,
        "stage2_time_crystal": stage2_time_crystal,
    }

    out_path = ROOT / "outputs" / "metrics.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote verified metrics to {out_path}")


if __name__ == "__main__":
    import numpy as np  # local import for CLI script convenience

    main()
