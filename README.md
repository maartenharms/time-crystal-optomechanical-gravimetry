# Time-Crystal Optomechanical Gravimetry ("Chronograv" / `tcog-sim`)

**An open-source Python link-budget, structural-limits, and noise-floor simulator exploring near-field gravitational telemetry (`v0.2.0`)**

*Author: Maarten Harms · License: [MIT](LICENSE)*

> **Disclaimer:** I'm a software and simulation builder, not a physicist. After seeing the University of Queensland's Nov 2026 elevator gravity-communication paper (`10.1126/sciadv.aee0802`) and Aalto University's superfluid $^{3}\text{He}$ time-crystal optomechanics paper (`10.1038/s41467-025-64673-8`), I wondered whether pairing those two ideas could survive a 50-meter solid-rock barrier. I used AI-assisted physics modeling to build this reproducible Python simulator so the numbers could be checked openly instead of hand-waved. Corrections, critiques, and PRs from physicists are very welcome.

For lack of a shorter name for pairing time-crystal readouts with near-field gravity sensing, I've been calling this **Chronograv**.

---

## Plain-English Summary (What the Math Found)

1. **You can't shake an elevator without cheating.** Moving a 1.8-tonne weight up and down bangs on the floor and sends vibrations through the rock. To send a *pure* gravity signal, you have to spin a balanced 5-meter barbell instead—which makes the signal $18\times$ weaker at 50 m.
2. **You can block floor shaking, not Earth's own gravity noise.** Hanging a sensor on springs in a vacuum blocks vibrations, but micro-tremors in the surrounding rock shift rock density and tug on your sensor straight through the vacuum walls (terrestrial gravity-gradient noise, or GGN).
3. **One sensor gets drowned out; two sensors subtract the background.** Earth's background gravity rumble tugs on two nearby sensors almost identically. Subtracting Sensor A minus Sensor B cancels most of the rumble while keeping the nearby barbell's signal.
4. **Spinning faster to escape noise tries to rip the steel bar apart.** Earth's gravity rumble gets quieter at higher frequencies, so you spin the 1.8-tonne barbell faster—until at 300 RPM centrifugal force pulls on the crossbar with 226 tonnes of tension (222.1 MPa, nearly snapping structural steel).
5. **The superfluid helium time-crystal readout only works if you tune it like a playground swing.** Reading out a 1-gram weight with Aalto's helium-3 time crystal fails at random frequencies, and only works if the weight's natural bounce frequency matches the barbell's spin frequency (resonance).

---

## Visual Overview

![The 50-Meter Solid-Rock Link Budget](outputs/figures/fig1_link_budget.png)

![Physical Bottlenecks: Mass-Mismatch and Rotor Stress](outputs/figures/fig3_feasibility_pincer.png)

---

## Open Questions & Known Idealizations

Three places where this simplified link-budget model makes optimistic assumptions that a real experimental build would have to solve:

1. **High-$Q$ ringdown vs. modulation bandwidth:** At $f_0 = 3.0\text{ Hz}$, a bare quality factor of $Q = 10^6$ gives a mechanical linewidth of $f_0/Q = 3\ \mu\text{Hz}$ (energy/amplitude ringdown time $Q / (\pi f_0) \approx 29.5\text{ hours}$). Actually modulating symbols across an $8.33\text{ mHz}$ telemetry bandwidth ($\tau = 60\text{ s}$) requires active feedback broadening (cold damping) or integrating off-peak readout imprecision across the signal band rather than evaluating strictly on the undamped peak.
2. **Macroscopic coupling to sub-mK $^{3}\text{He}$ magnons:** Bridging from Aalto's millimeter-scale surface waves to a macroscopic $1\text{ g}$ proof mass at $G_{\text{eff}}/(2\pi) \sim 10^6\text{–}10^7\text{ Hz/m}$ inside a $0.2\text{ mK}$ $^{3}\text{He-B}$ cell—without spoiling coherence or injecting mechanical heat—is a major open experimental leap.
3. **Subsurface GGN heterogeneity:** Modeling $\text{CMRR} = 100\text{–}1000$ across a $\Delta x = 2\text{ m}$ gradiometer assumes roughly uniform background density waves. Real underground strata, voids, and local seismic scatterers degrade common-mode rejection faster than homogeneous models predict.

---

## Repository Layout

```text
time-crystal-optomechanical-gravimetry/
├── LICENSE                     # MIT License
├── .gitignore
├── README.md
├── pyproject.toml
├── src/
│   └── tcog_sim/
│       ├── __init__.py
│       ├── constants.py        # CODATA, structural yield, and liquid He-3 constants
│       ├── models.py           # Frozen dataclasses & ReadoutModel protocol
│       ├── physics.py          # Pure headless physics (PSD, SNR, capacity, rotor stress)
│       ├── benchmarks.py       # Real gravimeter baselines & mass-crossover solver
│       └── time_crystal.py     # Sub-mK He-3 CTC readout & surface-wave cell models
├── tests/
│   ├── test_physics.py         # Scaling, quantum/thermal, isolation & link tests
│   └── test_time_crystal.py    # SQL bound, bias, resonance & surface-wave tests
├── scripts/
│   ├── run_analysis.py         # Full sweeps -> outputs/metrics.json
│   └── generate_figures.py     # PNG + SVG charts -> outputs/figures/
├── outputs/
│   ├── metrics.json
│   └── figures/
│       ├── fig1_link_budget.{png,svg}
│       ├── fig2_noise_spectrum.{png,svg}
│       ├── fig3_feasibility_pincer.{png,svg}
│       └── fig4_time_crystal_readout.{png,svg}
└── blog/
    └── near_field_gravitational_telemetry.md
```

---

## Reproduction

Requires Python $\ge 3.10$ with `numpy`, `scipy`, `matplotlib`, and `pytest`.

```bash
# 1. Run all unit tests
python -m pytest -v

# 2. Generate verified metrics JSON
python scripts/run_analysis.py

# 3. Generate PNG + SVG charts
python scripts/generate_figures.py
```

---

## Key Verified Results (50 m Solid-Rock Link, 1.8 t Balanced Quadrupole, $f_c = 3.0\text{ Hz}$, $\tau = 60\text{ s}$)

All numbers below are computed directly by `scripts/run_analysis.py` and recorded in [`outputs/metrics.json`](outputs/metrics.json):

### Hardware Baselines & Environmental Walls

| Receiver Configuration | Noise ASD at $3.0\text{ Hz}$ ($\text{m/s}^2/\sqrt{\text{Hz}}$) | SNR at 50 m ($\tau = 60\text{ s}$) | Capacity (bits/min) | Time $\tau$ for +6 dB SNR |
| :--- | :---: | :---: | :---: | :---: |
| **Exail AQG** (Cold-Atom, above $0.925\text{ Hz}$ Nyquist) | $5.00 \times 10^{-7}$ | $-107.55\text{ dB}$ | $1.27 \times 10^{-11}$ | $1.36 \times 10^{13}\text{ s}$ |
| **Lab Cold-Atom** (above $1.0\text{ Hz}$ Nyquist) | $1.00 \times 10^{-8}$ | $-73.57\text{ dB}$ | $3.17 \times 10^{-8}$ | $5.43 \times 10^{9}\text{ s}$ |
| **GWR iOSG** (Superconducting) | $5.50 \times 10^{-10}$ | $-48.37\text{ dB}$ | $1.05 \times 10^{-5}$ | $1.64 \times 10^{7}\text{ s}$ (190.1 days) |
| **Single Cryo Pod** ($1\text{ g}$, $0.2\text{ mK}$, GGN-limited) | $3.33 \times 10^{-12}$ | $-4.02\text{ dB}$ | $0.241$ | $603.3\text{ s}$ ($10.06\text{ min}$) |
| **Dual Gradiometer** ($\Delta x = 2\text{ m}$, $\text{CMRR} = 100$) | $3.72 \times 10^{-14}$ | $+18.27\text{ dB}$ | $3.05$ | $3.56\text{ s}$ |
| **Dual Gradiometer** ($\Delta x = 2\text{ m}$, $\text{CMRR} = 1000$) | $1.68 \times 10^{-14}$ | $+25.16\text{ dB}$ | $4.18$ | $0.73\text{ s}$ |
| **Zero-G Orbital Pod** ($1\text{ g}$, $0.2\text{ mK}$, no GGN) | $1.17 \times 10^{-14}$ | $+45.10\text{ dB}$ | $7.49$ | $7.38\text{ ms}$ |
| **LISA Pathfinder** (Orbital Drag-Free Ref.) | $1.00 \times 10^{-14}$ | $+46.43\text{ dB}$ | $7.71$ | $5.43\text{ ms}$ |

### Sub-mK $^{3}\text{He}$ Time-Crystal Optomechanical Readout ($\Delta f_{\text{TC}} = 0.5\text{ Hz}$, $N_m = 10^{12}$, $\eta = 10^{-3}$, Gradiometer $\text{CMRR}=100$)

| Mode & Coupling $G_{\text{eff}} / (2\pi)$ | Readout ASD ($\text{m/s}^2/\sqrt{\text{Hz}}$) | Grad. Total ASD ($\text{m/s}^2/\sqrt{\text{Hz}}$) | 50 m SNR ($\tau=60\text{ s}$) | Capacity (bits/min) |
| :--- | :---: | :---: | :---: | :---: |
| **Broadband ($f_0 = 1.0\text{ Hz}$)**, $10^{7}\text{ Hz/m}$ | $1.20 \times 10^{-9}$ | $1.70 \times 10^{-9}$ | $-74.91\text{ dB}$ | $2.33 \times 10^{-8}$ |
| **Broadband ($f_0 = 1.0\text{ Hz}$)**, $10^{9}\text{ Hz/m}$ | $1.20 \times 10^{-11}$ | $1.70 \times 10^{-11}$ | $-34.91\text{ dB}$ | $2.33 \times 10^{-4}$ |
| **Resonant ($f_0 = 3.0\text{ Hz}, Q=10^6$)**, $10^{5}\text{ Hz/m}$ | $1.35 \times 10^{-13}$ | $1.95 \times 10^{-13}$ | $+3.89\text{ dB}$ | $0.89$ |
| **Resonant ($f_0 = 3.0\text{ Hz}, Q=10^6$)**, $10^{6}\text{ Hz/m}$ | $1.35 \times 10^{-14}$ | $4.35 \times 10^{-14}$ | $+16.91\text{ dB}$ | $2.82$ |
| **Resonant ($f_0 = 3.0\text{ Hz}, Q=10^6$)**, $10^{7}\text{ Hz/m}$ | $1.35 \times 10^{-15}$ | $3.91 \times 10^{-14}$ | $+17.83\text{ dB}$ | $2.97$ |

---

## Walkthrough

See [`blog/near_field_gravitational_telemetry.md`](blog/near_field_gravitational_telemetry.md) for the plain-English engineering walkthrough and figures.
