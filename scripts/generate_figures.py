"""Generate publication-ready PNG and SVG figures from tcog_sim physics."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tcog_sim.benchmarks import COMMERCIAL_BASELINES, evaluate_baseline_link
from tcog_sim.constants import A36_STEEL_YIELD_PA, TI6AL4V_YIELD_PA
from tcog_sim.models import (
    Environment,
    GradiometerConfig,
    IsolationStack,
    MechanicalSensor,
    Transmitter,
)
from tcog_sim.physics import (
    evaluate_link_budget,
    ggn_psd,
    isolated_seismic_psd,
    raw_seismic_psd,
    receiver_noise_breakdown,
    required_integration_time_s,
    rotor_mechanics,
    sql_acceleration_psd,
    thermal_acceleration_psd,
)
from tcog_sim.time_crystal import He3TimeCrystalConfig, He3TimeCrystalReadout

# Colorblind-safe Okabe-Ito palette
PALETTE = {
    "black": "#111111",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "green": "#009E73",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",
    "gray": "#6E7681",
}


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.color": "#E2E6EA",
            "grid.linestyle": "-",
            "grid.linewidth": 0.6,
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "savefig.dpi": 300,
            "svg.fonttype": "none",
        }
    )


def _save_both(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)


def make_fig1_link_budget(out_dir: Path) -> None:
    """Fig 1: Distance vs SNR (dB) and Shannon Capacity (bits/min) at fc = 3 Hz, tau = 60 s."""
    tx = Transmitter(mass_kg=1800.0, span_m=5.0, carrier_freq_hz=3.0, mode="quadrupole")
    env_earth = Environment(terrestrial=True)
    env_orbit = Environment(terrestrial=False)
    stack = IsolationStack(stages=4, natural_freq_hz=0.5, damping_ratio=0.15)
    sensor_02mk = MechanicalSensor(
        test_mass_kg=1e-3, temperature_k=0.2e-3, resonant_freq_hz=1.0, quality_factor=1e6, include_sql=True
    )
    grad_100 = GradiometerConfig(enabled=True, baseline_m=2.0, cmrr=100.0)
    tau = 60.0

    distances = np.geomspace(5.0, 200.0, 120)
    curves = {
        "Exail AQG (Cold-Atom, above Nyquist)": ([], PALETTE["gray"], ":"),
        "GWR iOSG (Superconducting)": ([], PALETTE["orange"], "-."),
        "Single Cryo Pod (Terrestrial GGN-limited)": ([], PALETTE["vermillion"], "--"),
        "Dual Gradiometer (dx=2 m, CMRR=100)": ([], PALETTE["blue"], "-"),
        "Zero-G Drag-Free Cryo Pod (Orbital)": ([], PALETTE["green"], "-"),
    }
    caps = {k: [] for k in curves}

    for r in distances:
        r_f = float(r)
        bl_aqg = evaluate_baseline_link(tx, r_f, tau, COMMERCIAL_BASELINES["exail_aqg"].asd_m_s2_rt_hz, env_earth, True)
        bl_gwr = evaluate_baseline_link(tx, r_f, tau, COMMERCIAL_BASELINES["gwr_iosg"].asd_m_s2_rt_hz, env_earth, True)
        pod_single = evaluate_link_budget(tx, r_f, tau, sensor_02mk, env_earth, stack)
        pod_grad = evaluate_link_budget(tx, r_f, tau, sensor_02mk, env_earth, stack, grad=grad_100)
        pod_orbit = evaluate_link_budget(tx, r_f, tau, sensor_02mk, env_orbit, stack)

        results = [bl_aqg, bl_gwr, pod_single, pod_grad, pod_orbit]
        for (name, (vals, _, _)), res in zip(curves.items(), results):
            vals.append(res.snr_db)
            caps[name].append(max(res.capacity_bits_per_min, 1e-6))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9), constrained_layout=True)

    for label, (snrs, color, ls) in curves.items():
        ax1.plot(distances, snrs, label=label, color=color, linestyle=ls, linewidth=2.1)
        ax2.plot(distances, caps[label], label=label, color=color, linestyle=ls, linewidth=2.1)

    # Reference lines on Panel 1
    ax1.axvline(50.0, color=PALETTE["black"], linestyle="--", linewidth=1.1, alpha=0.8)
    ax1.axhline(6.0, color="#444444", linestyle=":", linewidth=1.2)
    ax1.text(53.0, -135.0, "50 m rock target", fontsize=8.5, fontweight="bold", color=PALETTE["black"])
    ax1.text(6.0, 9.5, "+6 dB decode threshold", fontsize=8.5, color="#333333")
    ax1.scatter([50.0], [evaluate_link_budget(tx, 50.0, tau, sensor_02mk, env_earth, stack, grad=grad_100).snr_db],
                color=PALETTE["blue"], zorder=5, s=38)
    ax1.annotate(
        "+18.3 dB\n(3.05 bits/min)",
        xy=(50.0, 18.27),
        xytext=(72.0, 58.0),
        fontsize=8.3,
        color=PALETTE["blue"],
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=PALETTE["blue"], lw=1.1),
    )

    ax1.set_xscale("log")
    ax1.set_xlim(5.0, 200.0)
    ax1.set_ylim(-150.0, 115.0)
    ax1.set_xticks([5, 10, 25, 50, 100, 200])
    ax1.get_xaxis().set_major_formatter(ticker.ScalarFormatter())
    ax1.set_xlabel("Range r (m)")
    ax1.set_ylabel("SNR (dB) in 60 s window")
    ax1.set_title("A. Link SNR vs. Range (1.8 t Quadrupole, 3 Hz)")

    # Panel 2: Shannon Capacity
    ax2.axvline(50.0, color=PALETTE["black"], linestyle="--", linewidth=1.1, alpha=0.8)
    ax2.text(53.0, 2e-5, "50 m rock target", fontsize=8.5, fontweight="bold", color=PALETTE["black"])
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlim(5.0, 200.0)
    ax2.set_ylim(1e-5, 25.0)
    ax2.set_xticks([5, 10, 25, 50, 100, 200])
    ax2.get_xaxis().set_major_formatter(ticker.ScalarFormatter())
    ax2.set_xlabel("Range r (m)")
    ax2.set_ylabel("Shannon Capacity (bits / min)")
    ax2.set_title("B. Channel Capacity vs. Range (τ = 60 s, B = 8.33 mHz)")

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=3,
        frameon=True,
        facecolor="#F8F9FA",
        edgecolor="#D0D7DE",
    )
    fig.suptitle(
        "The 50-Meter Solid-Rock Link Budget: Real Instruments vs. Cryogenic Receivers",
        fontsize=13,
        fontweight="bold",
    )
    _save_both(fig, out_dir, "fig1_link_budget")


def make_fig2_noise_spectrum(out_dir: Path) -> None:
    """Fig 2: Log-log ASD (0.1 Hz to 30 Hz) showing seismic isolation, GGN wall, and baselines."""
    freqs = np.geomspace(0.1, 30.0, 400)
    env = Environment(terrestrial=True)
    stack = IsolationStack(stages=4, natural_freq_hz=0.5, damping_ratio=0.15)
    sensor_02mk = MechanicalSensor(
        test_mass_kg=1e-3, temperature_k=0.2e-3, resonant_freq_hz=1.0, quality_factor=1e6, include_sql=True
    )
    grad_100 = GradiometerConfig(enabled=True, baseline_m=2.0, cmrr=100.0)

    raw_seis = np.sqrt(raw_seismic_psd(freqs, env))
    iso_seis = np.sqrt(isolated_seismic_psd(freqs, env, stack))
    ggn = np.sqrt(ggn_psd(freqs, env))
    th_sql = np.sqrt(thermal_acceleration_psd(sensor_02mk) + sql_acceleration_psd(freqs, sensor_02mk))
    bd_single = receiver_noise_breakdown(freqs, sensor_02mk, env, stack)
    bd_grad = receiver_noise_breakdown(freqs, sensor_02mk, env, stack, grad=grad_100)

    fig, ax = plt.subplots(figsize=(9.5, 5.6), constrained_layout=True)

    ax.loglog(freqs, raw_seis, color=PALETTE["gray"], linestyle=":", linewidth=1.8, label="Raw Underground Seismic")
    ax.loglog(freqs, iso_seis, color=PALETTE["sky"], linestyle="-.", linewidth=2.0, label="4-Stage Vacuum Pendulum Leak (f₀=0.5 Hz)")
    ax.loglog(freqs, ggn, color=PALETTE["vermillion"], linestyle="--", linewidth=2.3, label="Unshieldable Terrestrial GGN (3×10⁻¹¹ f⁻²)")
    ax.loglog(freqs, th_sql, color=PALETTE["green"], linestyle="-", linewidth=2.0, label="Cryo Mechanical Thermal + SQL (1 g, 0.2 mK, Q=10⁶)")
    ax.loglog(freqs, np.sqrt(bd_single["total"]), color=PALETTE["black"], linestyle="-", linewidth=2.3, label="Effective Single Pod Total (Earth)")
    ax.loglog(freqs, np.sqrt(bd_grad["total"]), color=PALETTE["blue"], linestyle="-", linewidth=2.3, label="Dual Gradiometer Total (CMRR=100)")

    # Hardware reference lines
    aqg_asd = COMMERCIAL_BASELINES["exail_aqg"].asd_m_s2_rt_hz
    aqg_nyq = COMMERCIAL_BASELINES["exail_aqg"].nyquist_freq_hz or 0.925
    ax.plot([0.1, aqg_nyq], [aqg_asd, aqg_asd], color=PALETTE["purple"], linewidth=2.2, label="Exail AQG Cold-Atom (5×10⁻⁷, Nyquist 0.925 Hz)")
    ax.plot([aqg_nyq, aqg_nyq], [aqg_asd * 0.4, aqg_asd * 2.2], color=PALETTE["purple"], linewidth=1.6)
    ax.plot([aqg_nyq, 30.0], [aqg_asd, aqg_asd], color=PALETTE["purple"], linestyle=":", linewidth=1.2, alpha=0.5)

    gwr_asd = COMMERCIAL_BASELINES["gwr_iosg"].asd_m_s2_rt_hz
    ax.axhline(gwr_asd, color=PALETTE["orange"], linestyle=(0, (5, 2)), linewidth=2.0, label="GWR iOSG Superconducting (5.5×10⁻¹⁰)")

    # Annotations
    ax.annotate(
        "Pendulum resonance\nhump (0.5 Hz)",
        xy=(0.5, float(np.sqrt(isolated_seismic_psd(0.5, env, stack)))),
        xytext=(0.14, 4e-6),
        fontsize=8.5,
        color="#1D5F8A",
        arrowprops=dict(arrowstyle="->", color="#1D5F8A", lw=1.0),
    )
    ax.annotate(
        "GGN wall dominates\nsingle pods >1.7 Hz",
        xy=(3.0, 3.33e-12),
        xytext=(4.6, 2.2e-11),
        fontsize=8.5,
        fontweight="bold",
        color=PALETTE["vermillion"],
        arrowprops=dict(arrowstyle="->", color=PALETTE["vermillion"], lw=1.0),
    )
    ax.text(0.98, aqg_asd * 1.35, "Nyquist limit (0.925 Hz)", fontsize=8.0, color=PALETTE["purple"])

    ax.set_xlim(0.1, 30.0)
    ax.set_ylim(5e-16, 5e-5)
    ax.set_xlabel("Frequency f (Hz)")
    ax.set_ylabel("Acceleration Spectral Density (m/s² / √Hz)")
    ax.set_title("Noise Floor Anatomy: Vacuum Isolation, the GGN Wall & Commercial Baselines")
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.13),
        ncol=2,
        frameon=True,
        facecolor="#F8F9FA",
        edgecolor="#D0D7DE",
    )
    _save_both(fig, out_dir, "fig2_noise_spectrum")


def make_fig3_feasibility_pincer(out_dir: Path) -> None:
    """Fig 3: Two real bottlenecks — (A) Mass-mismatch & GGN ceiling, (B) Frequency-stress pincer."""
    env = Environment(terrestrial=True)
    stack = IsolationStack(stages=4, natural_freq_hz=0.5, damping_ratio=0.15)
    grad_100 = GradiometerConfig(enabled=True, baseline_m=2.0, cmrr=100.0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.1), constrained_layout=True)

    # Panel A: Mass (1e-19 to 1e0 kg) vs Frequency (0.2 to 15 Hz) intrinsic ASD
    freqs_a = np.geomspace(0.2, 15.0, 120)
    masses = np.geomspace(1e-19, 1e0, 140)
    F_grid, M_grid = np.meshgrid(freqs_a, masses)

    # Vectorized intrinsic thermal + SQL ASD for f0 = 1.0 Hz, T = 0.2 mK, Q = 1e6
    sensor_ref = MechanicalSensor(test_mass_kg=1.0, temperature_k=0.2e-3, resonant_freq_hz=1.0, quality_factor=1e6)
    th_1kg = thermal_acceleration_psd(sensor_ref)
    sql_1kg = sql_acceleration_psd(F_grid, sensor_ref)
    intrinsic_asd = np.sqrt((th_1kg + sql_1kg) / M_grid)
    log_asd = np.log10(intrinsic_asd)

    cf = ax1.contourf(F_grid, M_grid, log_asd, levels=np.linspace(-16, -5, 23), cmap="cividis", extend="both")
    cbar = fig.colorbar(cf, ax=ax1, pad=0.02)
    cbar.set_label("log₁₀ Intrinsic ASD (m/s²/√Hz)")

    # Contours for real benchmarks & GGN floor
    ax1.contour(F_grid, M_grid, intrinsic_asd, levels=[5e-7], colors=[PALETTE["purple"]], linewidths=2.0)
    ax1.contour(F_grid, M_grid, intrinsic_asd, levels=[1e-8], colors=[PALETTE["sky"]], linewidths=2.0)
    ax1.contour(F_grid, M_grid, intrinsic_asd, levels=[5.5e-10], colors=[PALETTE["orange"]], linewidths=2.2)

    # GGN boundary: intrinsic_asd == ggn_asd(f)
    ggn_grid = np.sqrt(ggn_psd(F_grid, env))
    ax1.contour(F_grid, M_grid, intrinsic_asd - ggn_grid, levels=[0.0], colors=[PALETTE["vermillion"]], linewidths=2.3, linestyles="--")

    label_box = dict(boxstyle="round,pad=0.18", facecolor="white", alpha=0.82, edgecolor="none")
    ax1.text(2.2, 5.5e-19, "Exail AQG (5e-7)", fontsize=7.6, color="#7A285B", fontweight="bold", bbox=label_box)
    ax1.text(2.2, 4.5e-15, "Lab Cold-Atom (1e-8)", fontsize=7.6, color="#0B537A", fontweight="bold", bbox=label_box)
    ax1.text(2.2, 1.5e-12, "GWR iOSG (5.5e-10)", fontsize=7.6, color="#9A5B00", fontweight="bold", bbox=label_box)

    ax1.axvline(0.925, color=PALETTE["purple"], linestyle=":", linewidth=1.4)
    ax1.text(1.03, 2.5e-2, "AQG Nyquist\n(0.925 Hz)", fontsize=7.8, color="white", fontweight="bold")
    ax1.text(0.24, 3.5e-6, "GGN-limited above curve\n(Earth single pod)", fontsize=8.0, color="#FFDDD2", fontweight="bold")
    ax1.text(0.24, 2.0e-12, "Thermal + SQL limited\nbelow dashed curve", fontsize=7.8, color="#111111", fontweight="bold", bbox=label_box)
    ax1.scatter([1.0, 3.0], [1e-3, 1e-3], color=PALETTE["green"], edgecolor="white", s=45, zorder=5)
    ax1.text(1.15, 2.4e-3, "1 g test mass", fontsize=8.2, color="white", fontweight="bold")

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlim(0.2, 15.0)
    ax1.set_ylim(1e-19, 1e0)
    ax1.set_xlabel("Carrier Frequency f_c (Hz)")
    ax1.set_ylabel("Test Mass m (kg)")
    ax1.set_title("A. Mass-Mismatch & GGN Ceiling (0.2 mK, Q=10⁶)")

    # Panel B: Frequency-Stress Pincer at 50 m
    freqs_b = np.linspace(0.5, 15.0, 120)
    tau_single = []
    tau_grad = []
    stress_mpa = []
    for fc in freqs_b:
        tx_f = Transmitter(mass_kg=1800.0, span_m=5.0, carrier_freq_hz=float(fc), mode="quadrupole")
        res_s = evaluate_link_budget(tx_f, 50.0, 60.0, MechanicalSensor(test_mass_kg=1e-3, temperature_k=0.2e-3), env, stack)
        res_g = evaluate_link_budget(tx_f, 50.0, 60.0, MechanicalSensor(test_mass_kg=1e-3, temperature_k=0.2e-3), env, stack, grad=grad_100)
        tau_single.append(required_integration_time_s(res_s.delta_g_peak_to_peak_m_s2, res_s.total_noise_asd_m_s2_rt_hz**2, 6.0))
        tau_grad.append(required_integration_time_s(res_g.delta_g_peak_to_peak_m_s2, res_g.total_noise_asd_m_s2_rt_hz**2, 6.0))
        stress_mpa.append(rotor_mechanics(tx_f).tensile_stress_pa / 1e6)

    l1, = ax2.semilogy(freqs_b, tau_single, color=PALETTE["vermillion"], linewidth=2.2, label="Single Pod τ (+6 dB at 50 m)")
    l2, = ax2.semilogy(freqs_b, tau_grad, color=PALETTE["blue"], linewidth=2.2, label="Gradiometer τ (CMRR=100)")
    ax2.axhline(60.0, color="#666666", linestyle=":", linewidth=1.1)
    ax2.text(12.2, 85.0, "τ = 60 s", fontsize=8.0, color="#555555")
    ax2.set_xlabel("Carrier Frequency f_c (Hz)")
    ax2.set_ylabel("Integration Time τ for +6 dB SNR (s)")
    ax2.set_xlim(0.5, 15.0)
    ax2.set_ylim(0.1, 1e10)

    ax2_r = ax2.twinx()
    ax2_r.grid(False)
    l3, = ax2_r.semilogy(freqs_b, stress_mpa, color=PALETTE["black"], linestyle="--", linewidth=2.0, label="Rotor Hub Tensile Stress (MPa)")
    ax2_r.axhline(A36_STEEL_YIELD_PA / 1e6, color=PALETTE["orange"], linestyle="-.", linewidth=1.3)
    ax2_r.axhline(TI6AL4V_YIELD_PA / 1e6, color=PALETTE["purple"], linestyle="-.", linewidth=1.3)
    ax2_r.text(1.0, 290.0, "A36 Steel Yield (250 MPa)", fontsize=8.0, color="#B26B00", fontweight="bold")
    ax2_r.text(1.0, 1020.0, "Ti-6Al-4V Yield (880 MPa)", fontsize=8.0, color=PALETTE["purple"], fontweight="bold")
    ax2_r.set_ylabel("Rotor Bar Tensile Stress (MPa, 0.01 m² bar)")
    ax2_r.set_ylim(0.3, 3e3)

    lines = [l1, l2, l3]
    labels_b = [ln.get_label() for ln in lines]
    ax2.legend(
        lines,
        labels_b,
        loc="center right",
        bbox_to_anchor=(0.98, 0.45),
        frameon=True,
        facecolor="#F8F9FA",
        edgecolor="#D0D7DE",
        fontsize=8.1,
    )
    ax2.set_title("B. The Frequency–Stress Pincer at 50 m")

    fig.suptitle(
        "Physical Bottlenecks: Test-Mass Scaling, GGN Ceilings, and Centrifugal Rotor Limits",
        fontsize=13,
        fontweight="bold",
    )
    _save_both(fig, out_dir, "fig3_feasibility_pincer")


def make_fig4_time_crystal_readout(out_dir: Path) -> None:
    """Fig 4: He-3 time-crystal optomechanical coupling trade-off and linewidth response."""
    env = Environment(terrestrial=True)
    stack = IsolationStack(stages=4, natural_freq_hz=0.5, damping_ratio=0.15)
    grad_100 = GradiometerConfig(enabled=True, baseline_m=2.0, cmrr=100.0)
    tx_3hz = Transmitter(mass_kg=1800.0, span_m=5.0, carrier_freq_hz=3.0, mode="quadrupole")
    s_broad = MechanicalSensor(test_mass_kg=1e-3, temperature_k=0.2e-3, resonant_freq_hz=1.0, quality_factor=1e6)
    s_res = MechanicalSensor(test_mass_kg=1e-3, temperature_k=0.2e-3, resonant_freq_hz=3.0, quality_factor=1e6)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.1), constrained_layout=True)

    # Panel A: Coupling G_eff/(2*pi) vs Readout ASD at fc = 3 Hz
    couplings = np.geomspace(1e4, 1e13, 180)
    asd_broad_1e3 = []
    asd_res_1e3 = []
    asd_broad_eta1 = []
    asd_res_eta1 = []
    for g_hz in couplings:
        ro_1e3 = He3TimeCrystalReadout(
            He3TimeCrystalConfig(
                linewidth_hz=0.5,
                magnon_number=1e12,
                linear_coupling_rad_s_m=2.0 * np.pi * float(g_hz),
                quadratic_coupling_rad_s_m2=0.0,
                bias_displacement_m=0.0,
                readout_efficiency=1e-3,
            )
        )
        ro_1 = He3TimeCrystalReadout(
            He3TimeCrystalConfig(
                linewidth_hz=0.5,
                magnon_number=1e12,
                linear_coupling_rad_s_m=2.0 * np.pi * float(g_hz),
                quadratic_coupling_rad_s_m2=0.0,
                bias_displacement_m=0.0,
                readout_efficiency=1.0,
            )
        )
        asd_broad_1e3.append(np.sqrt(ro_1e3.acceleration_psd(3.0, s_broad)))
        asd_res_1e3.append(np.sqrt(ro_1e3.acceleration_psd(3.0, s_res)))
        asd_broad_eta1.append(np.sqrt(ro_1.acceleration_psd(3.0, s_broad)))
        asd_res_eta1.append(np.sqrt(ro_1.acceleration_psd(3.0, s_res)))

    ax1.axvspan(1e5, 1e8, color="#E8F4F8", alpha=0.85, label="Plausible ³He NMR coupling (10⁵–10⁸ Hz/m)")
    ax1.loglog(couplings, asd_broad_1e3, color=PALETTE["vermillion"], linewidth=2.2, label="Broadband (f₀=1 Hz, η=10⁻³)")
    ax1.loglog(couplings, asd_res_1e3, color=PALETTE["blue"], linewidth=2.2, label="Resonant (f₀=3 Hz, Q=10⁶, η=10⁻³)")
    ax1.loglog(couplings, asd_broad_eta1, color=PALETTE["vermillion"], linestyle=":", linewidth=1.3, alpha=0.75, label="Broadband SQL envelope (η=1)")
    ax1.loglog(couplings, asd_res_eta1, color=PALETTE["blue"], linestyle=":", linewidth=1.3, alpha=0.75, label="Resonant SQL envelope (η=1)")

    ax1.axhline(5.5e-10, color=PALETTE["orange"], linestyle="-.", linewidth=1.6)
    ax1.text(1.5e4, 8.0e-10, "GWR iOSG (5.5×10⁻¹⁰)", fontsize=7.8, color="#9A5B00", fontweight="bold")
    ax1.axhline(3.333e-12, color=PALETTE["purple"], linestyle="--", linewidth=1.4)
    ax1.text(1.5e4, 4.8e-12, "Earth GGN 3 Hz (3.33×10⁻¹²)", fontsize=7.8, color=PALETTE["purple"], fontweight="bold")
    ax1.axhline(3.333e-14, color=PALETTE["gray"], linestyle="--", linewidth=1.4)
    ax1.text(8e6, 5.2e-14, "Grad. GGN CMRR=100 (3.33×10⁻¹⁴)", fontsize=7.6, color="#444444", fontweight="bold", ha="left")
    th_3hz_asd = float(np.sqrt(thermal_acceleration_psd(s_res)))
    ax1.axhline(th_3hz_asd, color=PALETTE["green"], linestyle="-", linewidth=1.5)
    ax1.text(8e6, 4.8e-15, "0.2 mK Thermal (f₀=3 Hz: 1.44×10⁻¹⁴)", fontsize=7.6, color=PALETTE["green"], fontweight="bold", ha="left")

    ax1.set_xlim(1e4, 1e13)
    ax1.set_ylim(1e-18, 1e-6)
    ax1.set_xlabel("Effective Coupling G_eff / 2π (Hz / m)")
    ax1.set_ylabel("Readout Acceleration ASD (m/s² / √Hz)")
    ax1.set_title("A. Imprecision–Backaction Trade-Off (f_c = 3 Hz, 1 g)")
    ax1.legend(loc="upper right", fontsize=7.5, frameon=True, facecolor="white", edgecolor="#D0D7DE")

    # Panel B: CTC Linewidth vs 50 m Gradiometer SNR
    lws = np.geomspace(0.01, 30.0, 120)
    snr_res_1e3, snr_res_1e1 = [], []
    snr_broad_1e3, snr_broad_1e1 = [], []
    for lw in lws:
        for eta, arr_res, arr_br in (
            (1e-3, snr_res_1e3, snr_broad_1e3),
            (1e-1, snr_res_1e1, snr_broad_1e1),
        ):
            ro_lw = He3TimeCrystalReadout(He3TimeCrystalConfig(linewidth_hz=float(lw), readout_efficiency=eta))
            arr_res.append(evaluate_link_budget(tx_3hz, 50.0, 60.0, s_res, env, stack, grad=grad_100, readout_model=ro_lw).snr_db)
            arr_br.append(evaluate_link_budget(tx_3hz, 50.0, 60.0, s_broad, env, stack, grad=grad_100, readout_model=ro_lw).snr_db)

    ax2.semilogx(lws, snr_res_1e3, color=PALETTE["blue"], linewidth=2.2, label="Resonant (f₀=3 Hz, η=10⁻³)")
    ax2.semilogx(lws, snr_res_1e1, color=PALETTE["sky"], linestyle="--", linewidth=2.0, label="Resonant (f₀=3 Hz, η=10⁻¹)")
    ax2.semilogx(lws, snr_broad_1e3, color=PALETTE["vermillion"], linewidth=2.2, label="Broadband (f₀=1 Hz, η=10⁻³)")
    ax2.semilogx(lws, snr_broad_1e1, color=PALETTE["orange"], linestyle="--", linewidth=2.0, label="Broadband (f₀=1 Hz, η=10⁻¹)")

    ax2.axhline(6.0, color="#444444", linestyle=":", linewidth=1.3)
    ax2.text(0.013, 8.8, "+6 dB decode threshold", fontsize=8.2, color="#333333")
    ax2.axvline(0.5, color=PALETTE["gray"], linestyle="-.", linewidth=1.1)
    ax2.text(0.56, -42.0, "Default Δf_TC = 0.5 Hz", fontsize=8.0, color="#444444", fontweight="bold")
    ax2.text(0.18, 22.0, "GGN+thermal ceiling (+17.8 dB)", fontsize=8.0, color=PALETTE["blue"], fontweight="bold")

    ax2.set_xlim(0.01, 30.0)
    ax2.set_ylim(-100.0, 32.0)
    ax2.set_xlabel("Time-Crystal Linewidth Δf_TC = κ / 2π (Hz)")
    ax2.set_ylabel("50 m Gradiometer SNR (dB, τ = 60 s)")
    ax2.set_title("B. CTC Linewidth Roll-Off (G_eff/2π = 10⁷ Hz/m)")
    ax2.legend(loc="lower right", fontsize=8.0, frameon=True, facecolor="#F8F9FA", edgecolor="#D0D7DE")

    fig.suptitle(
        "Superfluid ³He Time-Crystal Optomechanical Readout: Coupling & Bandwidth Limits",
        fontsize=13,
        fontweight="bold",
    )
    _save_both(fig, out_dir, "fig4_time_crystal_readout")


def main() -> None:
    _configure_style()
    out_dir = ROOT / "outputs" / "figures"
    make_fig1_link_budget(out_dir)
    make_fig2_noise_spectrum(out_dir)
    make_fig3_feasibility_pincer(out_dir)
    make_fig4_time_crystal_readout(out_dir)
    print(f"Generated 4 figures (PNG + SVG) in {out_dir}")


if __name__ == "__main__":
    main()
