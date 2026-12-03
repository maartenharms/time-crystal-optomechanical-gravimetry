# I Built a Python Simulator to Stress-Test Through-Rock Gravitational Telemetry

*By Maarten Harms*

> *Note:* I'm a software/simulation builder, not a physicist. I got curious about whether the University of Queensland's elevator gravity-comms paper and Aalto University's helium-3 time-crystal optomechanics could actually work together across 50 meters of rock, so I used AI-assisted physics modeling to build an open-source Python link-budget calculator to test the limits. (For lack of a shorter name for pairing time-crystal readouts with near-field gravity sensing, I've been calling this **Chronograv**.) Corrections from actual physicists are very welcome.

In November 2026, physicists at the University of Queensland (Woffinden et al., *Science Advances*) pulled off a charming piece of experimental physics: they moved a 1.8-tonne counterweight in a 1950s elevator shaft to send the binary word `"GRAVITY"` through a 70 cm brick wall to a gravimeter in an adjacent room at roughly 1 bit per minute.

Gravity cannot be blocked by brick, steel, seawater, or Faraday cages. Naturally, every time a result like this hits the news, the next leap is immediate: *can we scale this up to communicate through 50 meters of solid rock, or pair it with frontier quantum sensors like Aalto University's superfluid helium-3 time crystals?*

Before writing any grand proposals, I built a headless Python link-budget, noise-floor, and structural-limits simulator ([`tcog-sim`](../README.md)) to find out where the physics actually holds up—and where it breaks. Every number in this post comes straight from [`outputs/metrics.json`](../outputs/metrics.json), verified against unit tests.

Here is what the math actually says.

---

## 1. Why You Can't Just Use an Elevator ("Seismic Cheating")

At first glance, scaling up the UQ elevator counterweight looks straightforward. Oscillating an $M = 1800\text{ kg}$ mass over a 5 m stroke ($h = 2.5\text{ m}$) produces an exact on-axis Newtonian dipole shift:

$$\Delta g_{\text{dipole}} = \frac{GM}{(r - h)^2} - \frac{GM}{(r + h)^2} \approx \frac{4GMh}{r^3}$$

At $r = 50\text{ m}$, that gives $9.66 \times 10^{-12}\text{ m/s}^2$.

There is a catch. Accelerating a 1.8-tonne mass back and forth in a straight line imparts periodic reaction forces directly into the building foundation or tunnel bedrock. At 50 meters, acoustic and seismic vibrations travel through solid rock orders of magnitude louder than $10^{-11}\text{ m/s}^2$. If your transmitter shakes the floor, you haven't built a gravitational link—you've built a very expensive seismic thumper.

To eliminate net linear momentum transfer into the floor, a clean gravitational transmitter must be dynamically balanced: a spinning dumbbell **quadrupole** (two $M/2 = 900\text{ kg}$ masses on a rigid $2R = 5.0\text{ m}$ crossbar, spinning at mechanical frequency $f_{\text{mech}} = f_c / 2$ to radiate a gravitational carrier at $f_c$). Its exact on-axis peak-to-peak shift is:

$$\Delta g_{\text{quad}} = \left(\frac{G(M/2)}{(r - R)^2} + \frac{G(M/2)}{(r + R)^2}\right) - \frac{GMr}{(r^2 + R^2)^{3/2}} \approx \frac{9 GMR^2}{2 r^4}$$

Canceling the dipole moment comes with a brutal geometric tax. At 50 m, $\Delta g_{\text{quad}} = 5.42 \times 10^{-13}\text{ m/s}^2$—just **5.6%** of the dipole amplitude ($18\times$ weaker), and falling off as $1/r^4$ instead of $1/r^3$.

---

## 2. The 50-Meter Solid-Rock Test: Real Hardware vs. Cryo Receivers

With $\Delta g_{\text{quad}} = 5.42 \times 10^{-13}\text{ m/s}^2$ ($g_{\text{rms}} = 1.91 \times 10^{-13}\text{ m/s}^2$) at 50 m, what happens if we listen coherently for $\tau = 60\text{ s}$ (narrowband filter $B = 1/(2\tau) = 8.33\text{ mHz}$)?

First, let's check real commercial and laboratory hardware instead of toy baselines:

- **Exail AQG (Commercial Cold-Atom Gravimeter):** Specified short-term sensitivity is $500\text{ nm/s}^2/\sqrt{\text{Hz}}$ ($5.0 \times 10^{-7}\text{ m/s}^2/\sqrt{\text{Hz}}$) with a discrete cycling rate around $1.85\text{ Hz}$ (Nyquist limit $0.925\text{ Hz}$). Even ignoring its Nyquist ceiling, at 50 m and 60 s integration its SNR is **$-107.55\text{ dB}$**. Reaching a minimal $+6\text{ dB}$ decode threshold would take **$1.36 \times 10^{13}\text{ s}$ (~430,000 years)**.
- **Lab Cold-Atom Fountain ($10^{-8}\text{ m/s}^2/\sqrt{\text{Hz}}$):** SNR at 60 s is **$-73.57\text{ dB}$** ($5.43 \times 10^9\text{ s}$, ~172 years for $+6\text{ dB}$).
- **GWR iOSG Superconducting Gravimeter ($5.5 \times 10^{-10}\text{ m/s}^2/\sqrt{\text{Hz}}$):** Continuous readout with no cycling dead-time, and orders of magnitude quieter than cold-atom field units—yet at 50 m it still lands at **$-48.37\text{ dB}$** in 60 s (**190 days** for $+6\text{ dB}$).

To close a 50 m link in minutes instead of centuries, you need a cryogenic mechanical resonator with low thermal dissipation and a multi-stage vacuum suspension. Let's model a **1 g macroscopic test mass** ($m = 10^{-3}\text{ kg}$, $Q = 10^6$, $f_0 = 1.0\text{ Hz}$) inside a 4-stage vacuum pendulum stack ($f_{\text{pend}} = 0.5\text{ Hz}$, $\zeta = 0.15$) with ideal Standard Quantum Limit (SQL) linear readout.

![The 50-Meter Solid-Rock Link Budget](../outputs/figures/fig1_link_budget.png)

At **$1.0\text{ Hz}$**, even a four-stage pendulum only suppresses quiet underground seismic noise ($10^{-8}\text{ m/s}^2/\sqrt{\text{Hz}}$) down to $2.11 \times 10^{-10}\text{ m/s}^2/\sqrt{\text{Hz}}$. The single cryo pod hits **$-40.14\text{ dB}$** at 50 m (**686 hours** for $+6\text{ dB}$).

Push the rotor carrier up to **$3.0\text{ Hz}$** ($90\text{ rpm}$). Above the pendulum resonance, mechanical seismic leak plunges to $3.19 \times 10^{-14}\text{ m/s}^2/\sqrt{\text{Hz}}$—**and immediately hits an unshieldable wall.**

![Noise Floor Anatomy: Vacuum Isolation, GGN Wall & Commercial Baselines](../outputs/figures/fig2_noise_spectrum.png)

### The Unshieldable Wall: Terrestrial Gravity-Gradient Noise (GGN)

Ambient density fluctuations in surrounding rock and air (microseisms, pressure waves, traffic) create fluctuating Newtonian forces that pass straight through your vacuum chamber walls. At $3.0\text{ Hz}$, this terrestrial GGN floor sits around $3.33 \times 10^{-12}\text{ m/s}^2/\sqrt{\text{Hz}}$ ($\propto f^{-2}$).

Because GGN sits orders of magnitude above the sensor's intrinsic noise, **cooling the test mass colder buys zero SNR on a single terrestrial pod:**
- At **$10\text{ mK}$** (standard dilution fridge), thermal noise is $5.89 \times 10^{-14}\text{ m/s}^2/\sqrt{\text{Hz}}$, and total pod noise is $3.334 \times 10^{-12}$ (**$-4.03\text{ dB}$**, $10.06\text{ min}$ for $+6\text{ dB}$).
- At **$0.2\text{ mK}$** (sub-millikelvin $^3\text{He}$ regime), thermal noise drops $7\times$ to $8.33 \times 10^{-15}$, and total pod noise is $3.334 \times 10^{-12}$ (**$-4.02\text{ dB}$**, $10.06\text{ min}$ for $+6\text{ dB}$).

To break past GGN on Earth, you must subtract it using a **dual-sensor differential gradiometer** separated by baseline $\Delta x = 2.0\text{ m}$. You sacrifice $6.9\times$ of signal (differential $\Delta g = 7.87 \times 10^{-14}\text{ m/s}^2$ at 50 m), while uncorrelated local thermal/SQL noise doubles in variance. In exchange, a modest common-mode rejection ratio ($\text{CMRR} = 100$) knocks GGN down $100\times$, dropping total noise to $3.72 \times 10^{-14}\text{ m/s}^2/\sqrt{\text{Hz}}$:
- **Dual Gradiometer ($\text{CMRR} = 100$ at 50 m, 3 Hz):** **$+18.27\text{ dB}$ SNR** and **$3.05\text{ bits/min}$** ($+6\text{ dB}$ in **$3.56\text{ s}$**).
- **Dual Gradiometer ($\text{CMRR} = 1000$):** **$+25.16\text{ dB}$ SNR** and **$4.18\text{ bits/min}$** ($+6\text{ dB}$ in **$0.73\text{ s}$**).
- **Zero-G Orbital Drag-Free Pod** (no bedrock, no GGN): **$+45.10\text{ dB}$ SNR** and **$7.49\text{ bits/min}$**, closely matching a $10^{-14}\text{ m/s}^2/\sqrt{\text{Hz}}$ **LISA Pathfinder** drag-free benchmark (**$+46.43\text{ dB}$**, $7.71\text{ bits/min}$).

---

## 3. Two Real Bottlenecks: Mass-Mismatch and the Rotor-Stress Pincer

If GGN falls as $f^{-2}$, why not just spin the 1.8-tonne rotor at $10\text{ Hz}$ or $30\text{ Hz}$ and outrun GGN completely? And why not use a microscopic nanogram oscillator instead of a 1 g mass?

![Physical Bottlenecks: Test-Mass Scaling, GGN Ceilings, and Centrifugal Rotor Limits](../outputs/figures/fig3_feasibility_pincer.png)

**Bottleneck A: The Mass-Mismatch & GGN Ceiling.** Gravity exerts force $F = m\Delta g$. Both thermal Brownian acceleration noise ($\propto 1/\sqrt{m}$) and the linear SQL ($\propto 1/\sqrt{m}$) penalize tiny test masses. At $3.0\text{ Hz}$, $0.2\text{ mK}$, and $Q = 10^6$ (with $f_0 = 1.0\text{ Hz}$), a receiver needs at least **$4.50 \times 10^{-13}\text{ kg}$** ($0.45\text{ ng}$) just to match a commercial GWR superconducting gravimeter, and **$1.22 \times 10^{-8}\text{ kg}$** ($12.2\ \mu\text{g}$) to sit below terrestrial GGN (rising to $0.32\text{ mg}$ at $10\text{ mK}$). Any microscopic quantum system—whether a nanomechanical membrane or a superfluid quasiparticle cloud—must couple to a milligram-to-gram macroscopic proof mass to read weak gravity shifts cleanly.

**Bottleneck B: The Frequency–Stress Pincer.** Pushing the quadrupole carrier frequency $f_c$ higher crushes GGN, but centrifugal tension on the spinning 5 m rotor scales as $f_c^2$:
- At **$1.0\text{ Hz}$** ($30\text{ rpm}$): $22.2\text{ kN}$ hub tension ($2.22\text{ MPa}$ on a $0.01\text{ m}^2$ bar), $0.056\text{ MJ}$ stored energy.
- At **$3.0\text{ Hz}$** ($90\text{ rpm}$): $199.9\text{ kN}$ ($19.99\text{ MPa}$), $0.50\text{ MJ}$.
- At **$5.0\text{ Hz}$** ($150\text{ rpm}$): $555.2\text{ kN}$ ($55.52\text{ MPa}$), $1.39\text{ MJ}$.
- At **$10.0\text{ Hz}$** ($300\text{ rpm}$): **$2,220.7\text{ kN}$** (~226 tonnes-force, **$222.1\text{ MPa}$**), **$5.55\text{ MJ}$** of stored kinetic energy—already eating up 89% of A36 structural steel's $250\text{ MPa}$ yield strength before any safety factor!

Even worse, Panel B shows what happens above $10\text{ Hz}$ for a fixed $1\text{ Hz}$ resonator: off-resonance SQL noise rises as $f_c$, so the gradiometer curve actually turns back upward once SQL overtakes suppressed GGN. You are pinned between low-frequency GGN on the left and structural yield + SQL on the right.

---

## 4. Honest Engineering Concessions (Where This Breaks)

Before anyone pitches this as "next-gen underground Wi-Fi," here are four sober concessions:

1. **This is low-rate telemetry, never broadband comms.** At $1/r^4$ with multi-tonne rotors, you get bits per minute at tens of meters—not kilobits per second across kilometers.
2. **A \$50 software lock-in amplifier already does the FFT.** Narrowband filtering ($B = 1/(2\tau)$) is standard signal processing, not quantum magic. Any novel hardware readout only earns its keep if it lowers physical measurement noise, removes cycling dead-time, or enables coherent multi-sensor correlation.
3. **Cryo-pump rumble is a real nuisance.** Dilution refrigerators and pulse-tube cryocoolers vibrate near $1\text{–}3\text{ Hz}$. Real pods require decoupled cryo-busses, dead-quiet thermal buffers, and high-CMRR differential cancellation.
4. **Faraday bunkers still need internal power.** Eliminating RF feedthroughs removes external antenna vulnerabilities for ultra-low-rate status/reset triggers or sub-kelvin cryostat sync pulses without wiring penetrations—it does not magically power a facility without batteries or hardened utilities.
5. **High-$Q$ ringdown vs. modulation bandwidth.** A $3.0\text{ Hz}$ oscillator with $Q = 10^6$ has a bare linewidth of $3\ \mu\text{Hz}$ (a ringdown time $Q / (\pi f_0) \approx 29.5\text{ hours}$). Sending symbols across $B = 8.33\text{ mHz}$ requires active feedback broadening (cold damping) or paying off-peak readout noise across the modulation band, not just evaluating at the bare resonance peak.
6. **Uniform rock is an idealization.** Achieving $\text{CMRR} = 100\text{–}1000$ over a $2\text{ m}$ baseline is much harder in real fractured rock, cavities, and local density scatterers than in a homogeneous model.
7. **Coupling a 1 g mass to $^{3}\text{He}$ magnons is an open hardware leap.** In Section 5, getting $G_{\text{eff}}/(2\pi) \sim 10^6\text{–}10^7\text{ Hz/m}$ between a macroscopic $1\text{ g}$ test mass and a $0.2\text{ mK}$ superfluid $^{3}\text{He-B}$ magnon trap without heating or decohering the crystal is assumed as a target, not a solved mechanism.

Within those bounds, passive gravitational monitoring of heavy industrial/geophysical mass shifts (rotors, magma chambers, fluid loading) and sealed-vault emergency/control triggers at a few bits per minute remain physically valid, if intensely niche.

---

## 5. Stage 2 Update: Sub-mK $^3\text{He}$ Time-Crystal Optomechanics

So far, Sections 1–4 treated the receiver's readout as an idealized linear SQL transducer (`QuantumLimitedReadout`). That leaves the most interesting physical question wide open:

In their *Nature Communications* experiment (DOI `10.1038/s41467-025-64673-8`), Mäkinen et al. at **Aalto University** cooled superfluid $^{3}\text{He-B}$ into the **sub-millikelvin** superfluid regime ($T_c \approx 0.93\text{ mK}$ at zero pressure—note why the $10\text{ mK}$ dilution baseline above cannot host superfluid $^{3}\text{He}$!) and coupled a continuous **magnon time crystal** quadratically to surface gravity-capillary waves on the liquid helium surface ($\omega^2 = (gk + \frac{\sigma}{\rho}k^3)\tanh(kd)$).

Stage 2 of `tcog-sim` (`v0.2.0`) implements [`He3TimeCrystalReadout`](../src/tcog_sim/time_crystal.py) behind the `ReadoutModel` interface. The sweep exposes a sharp architectural split at $f_c = 3.0\text{ Hz}$:
- **Off-resonance fails:** With a realistic linearized NMR pull ($G_{\text{eff}}/2\pi = 10^7\text{ Hz/m}$, $\eta = 10^{-3}$), an untuned $1\text{ Hz}$ proof mass suffers $1.20 \times 10^{-9}\text{ m/s}^2/\sqrt{\text{Hz}}$ readout noise—twice as noisy as a commercial GWR iOSG ($-74.91\text{ dB}$ on the 50 m gradiometer).
- **Mechanically resonant coupling succeeds:** Tuning the $1\text{ g}$ oscillator to $f_0 = 3.0\text{ Hz}$ ($Q = 10^6$) drops readout noise to $1.35 \times 10^{-15}\text{ m/s}^2/\sqrt{\text{Hz}}$, recovering **$+17.83\text{ dB}$ SNR** and **$2.97\text{ bits/min}$** ($+6\text{ dB}$ in $3.94\text{ s}$) without introducing optical laser heat into the sub-mK cell.

![Superfluid He-3 Time-Crystal Optomechanical Readout](../outputs/figures/fig4_time_crystal_readout.png)

The full `tcog-sim` codebase, 14 unit tests, and [`outputs/metrics.json`](../outputs/metrics.json) are open-source (MIT) and ready to fork. If you spot an assumption worth breaking, open an issue or run your own parameter sweeps.
