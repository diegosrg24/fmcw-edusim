"""Generator for notebooks/NB-C1_mixer.ipynb (Stage 5, Mixer). Edit THIS file, never the notebook.

Part 1 = increment 5.1 (ideal real mixer: RF x LO product, conversion gain, beat sign, transitions, coherent targets).
Part 2 = increment 5.2 (ideal quadrature mixing, I/Q gain and phase imbalance, image components, DC offsets;
fmcwsim/iq.py).
Part 3 = increment 5.3 (exact receiver-path and LO-path delays; fmcwsim/mixer_delay.py).
Part 4 = increment 5.4 (TX-RX coupling, LO self-mixing and post-mixer feedthrough; fmcwsim/mixer_leakage.py).
Part 5 = increment 5.5 (mixer noise: converted RF noise, additive noise, I/Q noise statistics; fmcwsim/mixer_noise.py).
Part 6 = increment 5.6 (the integrated Stage 5 chain stage5.simulate: reference planes, one EXAMPLE scene end to end,
composition check; fmcwsim/stage5.py).

Run:  .venv\\Scripts\\python.exe notebooks/build/build_nb_c1.py
"""
import sys
from pathlib import Path
import nbformat as nbf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _first_cell import import_cell      # shared first cell: project import + provenance check (no computation)

OUT = Path(__file__).resolve().parents[1] / "NB-C1_mixer.ipynb"
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# NB-C1 — Mixer (Stage 5), Part 1: the ideal real mixer

**Chain so far:**
* generator (Stage 1), transmitter and antenna (Stage 2), propagation and targets (Stage 3);
* receiver (Stage 4, accepted): the voltage phasor $\tilde v$ across the receiver output impedance $R_{RF}=R_M$;
* **this part (increment 5.1):** one **ideal real mixer** multiplies the received RF voltage by a coherent local
  oscillator (LO) derived from the transmitter.

**Questions of Part 1:**
1. What does multiplying RF by LO produce? Two components: a **difference** and a **sum** component. (section 2)
2. How are the multiplier constant, the LO amplitude, the conversion gain and the two impedances related? (section 3)
3. Stationary CW: the difference component is DC. What is its power, and why is it not the tone power? (section 4)
4. Near-zero beat: when does the time-averaged power equal the tone-equivalent power? (section 5)
5. FMCW: the beat magnitude and its sign. What can a single real channel see? (section 6)
6. Transitions: the sawtooth reset, the triangle turnaround, SFCW steps. (sections 7–9)
7. Several targets mix coherently. (section 10)
8. Numerical validity: which instants can carry the sum term, and where is its phase defined? (section 11)

**Model (record `docs/reviews/5.1_ideal_real_mixer_validation.md`, sections 2–6):**

$$v_{RF}(t)=\mathrm{Re}\{\tilde v\,e^{j\varphi_{TX}(t)}\},\qquad v_{LO}(t)=A_{LO}\cos(\varphi_{TX}(t)+\theta_{LO}),\qquad
v_{IF}=k_m\,v_{RF}\,v_{LO}=v_{diff}+v_{sum}$$

$$v_{diff}=g\,\mathrm{Re}\{\tilde v\,e^{-j\theta_{LO}}\},\qquad v_{sum}=g\,\mathrm{Re}\{\tilde v\,e^{j(2\varphi_{TX}+\theta_{LO})}\},
\qquad g=k_mA_{LO}/2,\qquad G_c=g^2R_{RF}/R_{IF}.$$

**Conventions:** $\Delta f=f_{TX}-f_{echo}$ (signed, Stage 3); the beat frequency in the complex convention is
$f_b=-\Delta f$; a single real channel observes $|\Delta f|$ only. $f_D>0$ for an approaching target.

**What this notebook does NOT show.** The output is **not filtered**: the sum component is present in every total
output, and every figure that shows only the difference component says so. There is no low-pass filter, no IF
gain, no sampling or ADC, no FFT, no range or Doppler estimation, no detection, no noise and no SNR, no I/Q, no
leakage and no receiver or LO delay. The mixer parameters are **EXAMPLE values (ASSUMED)**, not laboratory hardware;
the laboratory mixer architecture is UNKNOWN. Every number is **SYNTHETIC**.

**Execution status.** This notebook was executed **locally** (automation/run_all.py). Execution in Colab has
**not** been confirmed by the researcher.
""")

code(import_cell())

code(r"""
import math
import numpy as np
import matplotlib.pyplot as plt
from fmcwsim import waveform as wf, transmitter as tx, antenna as an
from fmcwsim import stage3 as s3, stage4 as s4, receiver as rx, rx_chain as rc, mixer as mx
EPS = float(np.finfo(float).eps)
C0 = 299_792_458.0
TWO_PI = 2.0 * math.pi
# EXAMPLE transmit chain of NB-B1/NB-B3 (not laboratory hardware): A_in 0.3, R_load 50 ohm, G_PA 13 dB, D 20 dBi, eta 0.8
TXC = tx.TxConfig(gain_db=13.0, phase_rad=0.7, R_load=50.0)
ANT = an.AntennaConfig(20.0, 0.8)
A_IN = 0.3
# EXAMPLE receive chain of NB-B3 Part 3: LNA 20 dB, cable -3 dB, 1:4 transformer (R_M = 200 ohm), phase stage pi/3
CHAIN = rc.ReceiverChainConfig(50.0, (rc.RxStage.from_db('LNA', 20.0), rc.RxStage.from_db('cable', -3.0),
                                      rc.RxStage('1:4 transformer', 1.0, r_out_ohm=200.0),
                                      rc.RxStage('phase stage', 1.0, insertion_phase_rad=math.pi / 3)))
ANT_F = rx.ReceiveAntennaConfig(10.0, 2.4e9, 'constant_gain')     # full-scale EXAMPLE receive antenna (10 dBi)
ANT_S = rx.ReceiveAntennaConfig(10.0, 1.0e3, 'constant_gain')     # same law, reference frequency of the scaled carrier
TS = s3.TargetSpec
# full-scale waveforms (EXAMPLE, lab-like band 2.1475-2.6525 GHz)
SAW = wf.make_waveform(wf.example_lab_like())                     # sawtooth 505 MHz in 20 ms
CW = wf.example_cw_lab_like()                                     # 2.1475 GHz
# EDUCATIONALLY SCALED waveforms (audio-range carrier, propagation speed C_S = 1000 m/s): NOT a physical radar
C_S = 1000.0
SAW_S = wf.make_waveform(wf.example_scaled('sawtooth'))           # 1 kHz + 4 kHz in 10 ms, idle 2.25 ms
SAW_R = wf.SawtoothFMCW(1.0e3, 4.0e3, 10e-3, K_v=1.0e3)          # same chirp without idle (reset demonstration)
TRI_S = wf.make_waveform(wf.example_scaled('triangle'))           # 1 kHz <-> 5 kHz, 10 ms per ramp
CW_S = wf.example_cw_scaled()                                     # 1 kHz
SFCW_S = wf.example_sfcw_scaled()                                 # 1 kHz + 8 x 500 Hz, 2.5 ms steps
# EXAMPLE mixers (ASSUMED values; the laboratory mixer is UNKNOWN)
MULT = mx.MixerConfig('multiplier', k_m_per_v=2.0, lo_amplitude_v=0.5)   # g = k_m A_LO / 2 = 0.5
CONV = mx.example_conversion_gain_mixer()                                # G_c = -6 dB, R_IF = 50 ohm

def stage4(w, targets, t, ant=ANT_F, **kw3):
    cfg = s4.Stage4Config(stage3=s3.Stage3Config(w, TXC, ANT, A_IN, tuple(targets), **kw3), antenna=ant, chain=CHAIN,
                          noise=None)
    return s4.simulate(cfg, np.asarray(t, dtype=float))

def zero_crossings(x):
    x = np.asarray(x)
    return int(np.sum(np.signbit(x[1:]) != np.signbit(x[:-1])))

checks = []
def chk(name, ok, ref):
    checks.append((name, 'PASS' if bool(ok) else 'FAIL', ref))
print('EXAMPLE mixers:', MULT.model_kind, '| g =', MULT.k_m_per_v * MULT.lo_amplitude_v / 2, ';', CONV.model_kind,
      '| G_c =', CONV.conversion_gain_db, 'dB')
""")

md(r"""
## 1. How to read the figures

Every figure below states, before it is drawn:

* **Question** it answers; **Prediction** made from the equations before the computation;
* **Axes and units**; **Traces**; **Assumptions**;
* **Interpretation** (checked against the prediction in the check block of the same section);
* **Invalid inferences**: what the figure does **not** show.

Figures with an audio-range carrier are **EDUCATIONALLY SCALED** (carrier 1–5 kHz, propagation speed 1000 m/s) so
that the RF carrier, the LO and the sum component can be drawn sample by sample. They show the same equations, not
a physical radar. Full-scale numbers (2.1475–2.6525 GHz) are evaluated only at isolated instants or for the
difference component, because an RF-scale output cannot be drawn on a beat-rate grid (section 11).
""")

md(r"""
## 2. RF × LO: one product, two components

* **Question.** What does the ideal multiplier output look like, and which parts does it contain?
* **Prediction.** $k_m v_{RF}v_{LO}$ equals $v_{diff}+v_{sum}$ at every instant (product-to-sum identity). For the
  scaled sawtooth with one target at 1 m ($\tau=2$ ms, $S=4\times10^5$ Hz/s), the difference component oscillates at
  $|\Delta f|=S\tau=800$ Hz and the sum component at $f_{TX}+f_{echo}=2f_{TX}-800$ Hz (3.6–8.4 kHz in the
  window). Both have the same peak amplitude $g|\tilde v|$ (ideal multiplier, $\rho=1$).
* **Axes and units.** Time [ms]; voltages [V] across $R_{IF}$ (scaled geometry: the levels are not physical).
* **Traces.** (a) $v_{RF}$ and $v_{LO}$ (LO divided by its amplitude and multiplied by $|\tilde v|$ for display);
  (b) the complete unfiltered output $v_{IF}$ and, independently, the direct product $k_m v_{RF}v_{LO}$;
  (c) the difference and sum components; (d) zoom.
* **Assumptions.** EDUCATIONALLY SCALED carrier; ideal multiplier $k_m=2$ V⁻¹, $A_{LO}=0.5$ V (EXAMPLE); coherent
  LO derived from the transmitter; zero LO and receiver delay; Stage 4 EXAMPLE chain ($R_M=200$ Ω, $\Theta=\pi/3$).
* **Invalid inferences.** The sum component is not "removed" by anything here: no filter exists in 5.1. The scaled
  frequency ratio (sum/difference ≈ 4.5–10.5) is far smaller than at full scale (≈ $5\times10^6$); the picture does
  not show how hard or easy it is to separate the components in hardware.
""")

code(r"""
t2 = 3.0003e-3 + np.arange(2400) * 2.5e-6                         # 6 ms at 400 kS/s: resolves the 10 kHz sum bound
r4_2 = stage4(SAW_S, [TS(1.0)], t2, ant=ANT_S, c=C_S)
m2 = mx.mix_real(r4_2, MULT)
chain2 = r4_2.config.stage3.build_chain()
phi2 = chain2.transmitter.phase(t2, **r4_2.config.stage3.generator_kwargs())
vt2 = np.asarray(r4_2.chain_result.output_voltage_phasor_v)       # Stage 4 RF phasor (accepted, unchanged)
v_rf = (vt2 * np.exp(1j * phi2)).real                             # independent re-composition of v_RF
v_lo = MULT.lo_amplitude_v * np.cos(phi2 + MULT.lo_phase_rad)
prod = MULT.k_m_per_v * v_rf * v_lo                               # direct product, computed here (not by the module)
print('total output evaluated:', m2.total_output_evaluated, '|', m2.total_output_note[:60], '...')
print('Delta f [Hz] (Stage 3):', np.unique(np.round(m2.frequency_difference_hz[0], 6)))
print('sum-term frequency f_TX + f_echo [Hz]: %.1f ... %.1f' % (m2.target_sum_frequency_hz[0].min(),
                                                                 m2.target_sum_frequency_hz[0].max()))

u = 1.0                                                           # volts (scaled levels, not physical)
ms = t2 * 1e3
fig, ax = plt.subplots(4, 1, figsize=(10, 11))
A = np.abs(vt2)
ax[0].plot(ms, u * v_rf, label='$v_{RF}$ (Stage 4 output, across $R_{RF}$)')
ax[0].plot(ms, u * A * v_lo / MULT.lo_amplitude_v, '--', lw=0.8, label='$v_{LO}$ (scaled to $|\\tilde v|$ for display)')
ax[0].set_xlim(3.0, 4.0); ax[0].set_ylabel('V'); ax[0].legend(loc='upper right', fontsize=8)
ax[0].set_title('(a) RF and LO, first ms of the window (SCALED carrier)')
ax[1].plot(ms, u * m2.total_v, label='$v_{IF}$ = module total output (unfiltered)')
ax[1].plot(ms[::7], u * prod[::7], '.', ms=3, label='direct product $k_m v_{RF} v_{LO}$ (every 7th instant)')
ax[1].set_ylabel('V'); ax[1].legend(loc='upper right', fontsize=8); ax[1].set_title('(b) the complete output')
ax[2].plot(ms, u * m2.difference_v, label='difference component (800 Hz)')
ax[2].plot(ms, u * m2.sum_v, lw=0.6, label='sum component ($f_{TX}+f_{echo}$)')
ax[2].set_ylabel('V'); ax[2].legend(loc='upper right', fontsize=8); ax[2].set_title('(c) the two components')
ax[3].plot(ms, u * m2.difference_v, label='difference'); ax[3].plot(ms, u * m2.sum_v, label='sum')
ax[3].plot(ms, u * m2.total_v, 'k', lw=0.8, label='total'); ax[3].set_xlim(6.0, 6.8)
ax[3].set_ylabel('V'); ax[3].set_xlabel('t [ms]'); ax[3].legend(loc='upper right', fontsize=8)
ax[3].set_title('(d) zoom: total = difference + sum')
plt.tight_layout(); plt.show()
""")

md(r"""
**Interpretation.** The module output and the direct product computed in this cell coincide within the numerical
bound. The difference component is a slow 800 Hz oscillation; the sum component is a fast chirp at
$f_{TX}+f_{echo}$; both have the same envelope $g|\tilde v|$. The total output is their sum, **unfiltered**.
""")

code(r"""
e_prod = m2.total_error_bound_v + 32 * EPS * (MULT.k_m_per_v * np.abs(v_rf) * MULT.lo_amplitude_v + 0.5 * np.abs(vt2))
chk('direct product k_m v_RF v_LO = total output (within bound)', np.all(np.abs(prod - m2.total_v) <= e_prod), 'P5 / O1')
chk('total = difference + sum', np.all(np.abs(m2.total_v - m2.difference_v - m2.sum_v) <= 4 * EPS * np.abs(vt2)), 'P1')
chk('equal envelopes (rho = 1): sum amplitude = g |v~|', np.allclose(m2.sum_amplitude_v, 0.5 * np.abs(vt2), rtol=8 * EPS, atol=0), 'P2')
# zero crossings: independent of the module's frequency descriptors
t1_, t2_ = t2[0], t2[-1]
S_ = 4.0e3 / 10e-3
cyc_sum = 2 * (1.0e3 * (t2_ - t1_) + S_ / 2 * (t2_**2 - t1_**2)) - 800.0 * (t2_ - t1_)
chk('sum-component zero crossings = 2 x cycles of (f_TX + f_echo) (+-2)', abs(zero_crossings(m2.sum_v) - 2 * cyc_sum) <= 2, 'P6')
chk('difference zero crossings = 2 x 800 Hz x window (+-2)', abs(zero_crossings(m2.difference_v) - 2 * 800.0 * (t2_ - t1_)) <= 2, 'P6')
chk('Delta f = S tau = 800 Hz', np.allclose(m2.frequency_difference_hz[0], 800.0, rtol=1e-9, atol=0), 'P10')
for c_ in checks: print(f'[{c_[1]}] {c_[0]}  ({c_[2]})')
""")

md(r"""
## 3. Conversion gain, impedances and voltage amplitude

Two EXAMPLE descriptions of the same ideal mixer (researcher decision Q2):

| Model | Inputs | Voltage conversion $g$ | Conversion gain $G_c$ |
|---|---|---|---|
| multiplier | $k_m$ [1/V], $A_{LO}$ [V] | $k_mA_{LO}/2$ | $g^2R_{RF}/R_{IF}$ (derived) |
| conversion gain | $G_c$ [dB] | $\sqrt{G_cR_{IF}/R_{RF}}$ (derived) | input (EXAMPLE −6 dB, ASSUMED) |

$G_c$ is the **tone-equivalent** power ratio of the difference term: $P_{IF,tone}=(gV)^2/(2R_{IF})=G_c\,P_{RF}$ with
$P_{RF}=V^2/(2R_{RF})$. A mixer datasheet's conversion loss is usually specified for matched 50 Ω ports; here the
RF side is the Stage 4 output impedance $R_M=200$ Ω, so voltage and power ratios differ.

* **Question.** How do $g$ and $G_c$ change with the IF load $R_{IF}$ in each model?
* **Prediction.** Multiplier: $g$ fixed (0.5), $G_c\propto 1/R_{IF}$ (0 dB at 50 Ω). Conversion gain: $G_c$ fixed
  (−6 dB), $g\propto\sqrt{R_{IF}}$ ($g=0.2506$ at 50 Ω).
* **Axes and units.** $R_{IF}$ [Ω, log]; $g$ [1]; $G_c$ [dB].
* **Traces.** Both models, $R_{IF}$ from 10 Ω to 10 kΩ, one full-scale target (5 m) at one instant.
* **Assumptions.** EXAMPLE values; the mixer input does not load the receiver ($R_{RF}=R_M$); no LO-power
  dependence of $G_c$ is modelled.
* **Invalid inferences.** Neither curve describes a real mixer's dependence on its load or LO drive. "−6 dB" is not
  a laboratory specification.
""")

code(r"""
r4_3 = stage4(SAW, [TS(5.0)], np.array([0.0103]))
R_if = np.unique(np.concatenate((np.logspace(1, 4, 31), [50.0, 200.0])))
rows = {'multiplier': [], 'conversion_gain': []}
for R in R_if:
    rows['multiplier'].append(mx.mix_real(r4_3, mx.MixerConfig('multiplier', k_m_per_v=2.0, lo_amplitude_v=0.5,
                                                                if_impedance_ohm=float(R))))
    rows['conversion_gain'].append(mx.mix_real(r4_3, mx.MixerConfig('conversion_gain', conversion_gain_db=-6.0,
                                                                     if_impedance_ohm=float(R))))
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
for k_, st in (('multiplier', '-'), ('conversion_gain', '--')):
    ax[0].semilogx(R_if, [r.voltage_conversion for r in rows[k_]], st, label=k_)
    ax[1].semilogx(R_if, [r.conversion_gain_db for r in rows[k_]], st, label=k_)
ax[0].set_xlabel('$R_{IF}$ [ohm]'); ax[0].set_ylabel('g [1]'); ax[0].set_title('voltage conversion g'); ax[0].legend()
ax[1].set_xlabel('$R_{IF}$ [ohm]'); ax[1].set_ylabel('$G_c$ [dB]'); ax[1].set_title('conversion gain $G_c$ (tone-equivalent)')
ax[1].legend(); plt.tight_layout(); plt.show()

print(f"{'model':28s} {'R_IF':>7s} {'g':>8s} {'G_c dB':>8s} {'V_RF pk [V]':>12s} {'g V [V]':>11s} {'P_RF [W]':>11s} {'P_IF tone [W]':>13s}")
for k_ in rows:
    for j in (int(np.flatnonzero(R_if == 50.0)[0]), int(np.flatnonzero(R_if == 200.0)[0])):
        r = rows[k_][j]
        V_ = float(r4_3.chain_result.target_output_voltage_peak_v[0, 0])
        print(f"{k_:28s} {r.if_impedance_ohm:7.1f} {r.voltage_conversion:8.4f} {r.conversion_gain_db:8.3f} {V_:12.4e} "
              f"{r.voltage_conversion*V_:11.4e} {float(r.rf_power_w[0,0]):11.4e} {float(r.target_difference_tone_power_w[0,0]):13.4e}")
""")

md(r"""
**Interpretation.** In the multiplier model the IF *voltage* is fixed by $k_mA_{LO}/2$ and the power depends on the
load; in the conversion-gain model the *power ratio* is fixed and the voltage follows the load. Both satisfy
$P_{IF,tone}=G_cP_{RF}$.
""")

code(r"""
n0 = len(checks)
mu = rows['multiplier']; cg = rows['conversion_gain']
chk('multiplier: g = k_m A_LO / 2 = 0.5 for every R_IF', all(r.voltage_conversion == 0.5 for r in mu), 'P3')
chk('multiplier: G_c = g^2 R_RF / R_IF', all(abs(r.conversion_gain / (0.25 * 200.0 / r.if_impedance_ohm) - 1) <= 8 * EPS for r in mu), 'P3')
chk('conversion model: G_c = -6 dB for every R_IF', all(abs(r.conversion_gain_db + 6.0) <= 1e-12 for r in cg), 'P4')
chk('conversion model: g = sqrt(G_c R_IF / R_RF)', all(abs(r.voltage_conversion / math.sqrt(10**-0.6 * r.if_impedance_ohm / 200.0) - 1) <= 8 * EPS for r in cg), 'P4')
chk('P_IF,tone = G_c P_RF (both models)', all(abs(float(r.target_difference_tone_power_w[0, 0]) / (r.conversion_gain * float(r.rf_power_w[0, 0])) - 1) <= 16 * EPS for r in mu + cg), 'P7')
chk('R_RF taken from Stage 4 (R_M = 200 ohm)', all(r.rf_impedance_ohm == 200.0 for r in mu + cg), 'P3')
for c_ in checks[n0:]: print(f'[{c_[1]}] {c_[0]}  ({c_[2]})')
""")

md(r"""
## 4. Stationary CW: the difference component is DC

For a stationary target and a CW carrier, $\Delta f=0$: the difference component is a constant
$v_{diff}=gV\cos\beta$ with $\beta=L+\Theta+\theta_{LO}$ (record (2.7)). Its power is the **DC power**

$$P_{DC}=\frac{(gV\cos\beta)^2}{R_{IF}}\quad(\text{not } /2R_{IF}),\qquad \frac{P_{DC}}{P_{tone}}=2\cos^2\beta\in[0,2].$$

* **Question.** How does the DC level and its power depend on the (unknown) phase $\beta$?
* **Prediction.** $P_{DC}/P_{tone}=2\cos^2\beta$: 2 at $\beta=0,\pi$; 0 at $\beta=\pm\pi/2$ (the "null" of a single
  real channel); the mean over a uniform phase grid is exactly 1.
* **Axes and units.** LO phase $\theta_{LO}$ [rad]; DC voltage [mV]; power ratio [1].
* **Traces.** Module DC voltage and DC power ratio for 72 LO phases; the prediction $2\cos^2\beta$.
* **Assumptions.** Full-scale CW 2.1475 GHz, target 3 m stationary, one instant; ideal multiplier EXAMPLE.
* **Invalid inferences.** The null at $\beta=\pm\pi/2$ is not a missing target: the RF power is unchanged. The ratio
  2 is not a "gain": it is the DC power of a constant compared with the average power of a sinusoid of the same
  peak. The sum component (at ≈ 4.3 GHz) is present and is not shown (one instant).
""")

code(r"""
r4_4 = stage4(CW, [TS(3.0)], np.array([0.0031]))
thetas = np.linspace(-math.pi, math.pi, 72, endpoint=False)
res4 = [mx.mix_real(r4_4, mx.MixerConfig('multiplier', k_m_per_v=2.0, lo_amplitude_v=0.5, lo_phase_rad=float(th)))
        for th in thetas]
V4 = float(r4_4.chain_result.target_output_voltage_peak_v[0, 0])
L4 = float(r4_4.stage3.phase_lags_rad[0, 0]); Th4 = float(r4_4.chain_result.total_insertion_phase_rad)
beta4 = L4 + Th4 + thetas
vdc = np.array([float(r.difference_v[0]) for r in res4])
ratio = np.array([float(r.target_difference_dc_power_w[0, 0] / r.target_difference_tone_power_w[0, 0]) for r in res4])
print('Delta f [Hz] =', float(res4[0].frequency_difference_hz[0, 0]), '| difference_is_dc =', bool(res4[0].difference_is_dc[0, 0]))
print('sum term at this instant: amplitude %.4e V at %.6g Hz (present, not shown)' % (float(res4[0].sum_amplitude_v[0]),
      float(res4[0].target_sum_frequency_hz[0, 0])))
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ax[0].plot(thetas, 1e3 * vdc, 'o', ms=3, label='module $v_{diff}$ (DC)')
ax[0].plot(thetas, 1e3 * 0.5 * V4 * np.cos(beta4), 'k-', lw=0.8, label='$gV\\cos\\beta$')
ax[0].set_xlabel('$\\theta_{LO}$ [rad]'); ax[0].set_ylabel('mV'); ax[0].set_title('DC difference component'); ax[0].legend()
ax[1].plot(thetas, ratio, 'o', ms=3, label='module $P_{DC}/P_{tone}$')
ax[1].plot(thetas, 2 * np.cos(beta4)**2, 'k-', lw=0.8, label='$2\\cos^2\\beta$')
ax[1].axhline(1.0, color='gray', ls=':', label='tone-equivalent (1)')
ax[1].set_xlabel('$\\theta_{LO}$ [rad]'); ax[1].set_ylabel('ratio [1]'); ax[1].set_title('DC power / tone-equivalent power')
ax[1].legend(fontsize=8); plt.tight_layout(); plt.show()
""")

md(r"""
**Interpretation.** The DC level follows $gV\cos\beta$ and its power follows $2\cos^2\beta$ times the tone value:
between 0 and twice the tone-equivalent power, depending on a phase the receiver does not control. Only its
average over uniformly distributed phases equals the tone value.
""")

code(r"""
n0 = len(checks)
chk('stationary CW: Delta f = 0, flagged DC', all(bool(r.difference_is_dc[0, 0]) and float(r.observed_frequency_hz[0, 0]) == 0.0 for r in res4), 'P8')
chk('DC voltage = g V cos(beta)', np.all(np.abs(vdc - 0.5 * V4 * np.cos(beta4)) <= np.array([float(r.difference_error_bound_v[0]) for r in res4]) + 64 * EPS * V4), 'P8')
def _pdc_ok(r):   # |P_DC - v_diff^2/R| <= (2|v| e + e^2)/R + rounding, e = voltage bound (absolute: valid near the null)
    v_, e_ = float(r.difference_v[0]), float(r.difference_error_bound_v[0]) + 64 * EPS * 0.5 * V4
    return abs(float(r.target_difference_dc_power_w[0, 0]) - v_**2 / 50.0) <= (2 * abs(v_) * e_ + e_**2) / 50.0 + 8 * EPS * v_**2 / 50.0
chk('P_DC = v_diff^2 / R_IF (not / 2 R_IF)', all(_pdc_ok(r) for r in res4)
    and all(float(r.target_difference_dc_power_w[0, 0]) == float(r.target_difference_v[0, 0])**2 / 50.0 for r in res4), 'C1 / P9')
chk('P_DC / P_tone = 2 cos^2 beta within [0, 2]', np.all(np.abs(ratio - 2 * np.cos(beta4)**2) <= 1e-12) and ratio.max() <= 2 + 1e-12 and ratio.min() >= 0, 'P9')
chk('mean over a uniform phase grid = 1', abs(ratio.mean() - 1) <= 1e-12, 'P9')
chk('time-average power = DC power where Delta f = 0', all(r.target_difference_average_power_w[0, 0] == r.target_difference_dc_power_w[0, 0] for r in res4), 'C1')
for c_ in checks[n0:]: print(f'[{c_[1]}] {c_[0]}  ({c_[2]})')
""")

md(r"""
## 5. Near-zero beat: finite windows

For a tone $v=gV\cos\Psi(t)$ with linear phase $\Psi$, the average power over a window $[t_1,t_2]$ is
(record (3.1))

$$\frac{\overline{P}}{P_{tone}}=1+\frac{\sin2\Psi_2-\sin2\Psi_1}{2(\Psi_2-\Psi_1)} .$$

It equals the tone-equivalent value only when $\Psi_2-\Psi_1$ is a multiple of $\pi$ (whole half beat periods) or
asymptotically for long windows. For $|\Delta f|\to0$ it tends to the DC result of section 4.

* **Question.** How long must a window be before the tone-equivalent power describes a slow beat?
* **Prediction.** Ratio starts at $2\cos^2\Psi_1$, oscillates around 1 with decaying amplitude, and equals 1 at
  $W=k/(2|\Delta f|)$ (here $|\Delta f|\approx0.05$ Hz, every ≈ 10 s).
* **Axes and units.** Window length $W$ [s]; ratio [1].
* **Traces.** Window-averaged power of the module difference component (amplitude-normalized, trapezoidal rule)
  for two LO phases, and the closed form (3.1).
* **Assumptions.** EDUCATIONALLY SCALED CW 1 kHz, $c=1000$ m/s, target receding at 0.025 m/s from 1 m. The
  amplitude changes with range over 40 s, so each instant is divided by its own $gV$ (the record's normalization).
* **Invalid inferences.** This is not a statement about filtering, detection or noise; and "DC" in a real receiver
  would additionally be affected by offsets and leakage, which are not modelled.
""")

code(r"""
t5 = 0.0137 + np.arange(4001) * 0.01
r4_5 = stage4(CW_S, [TS(1.0, 0.025)], t5, ant=ANT_S, c=C_S)
V5 = np.asarray(r4_5.chain_result.target_output_voltage_peak_v)[0]
fig, ax = plt.subplots(figsize=(10, 3.8))
res5 = {}
for th, col in ((0.0, 'C0'), (math.pi / 2, 'C1')):
    r = mx.mix_real(r4_5, mx.MixerConfig('multiplier', k_m_per_v=2.0, lo_amplitude_v=0.5, lo_phase_rad=th))
    y = np.asarray(r.target_difference_v)[0] / (0.5 * V5)          # cos Psi(t)
    Psi = np.unwrap(-np.angle(np.asarray(r.target_difference_envelope_v)[0]))
    cum = np.concatenate(([0.0], np.cumsum(0.5 * (y[1:]**2 + y[:-1]**2) * np.diff(t5))))
    W = t5 - t5[0]
    num = 2 * cum[1:] / W[1:]
    d = Psi[1:] - Psi[0]
    cf = 1 + (np.sin(2 * Psi[1:]) - np.sin(2 * Psi[0])) / (2 * d)
    res5[th] = (num, cf, r)
    ax.plot(W[1:], num, color=col, label=f'module, $\\theta_{{LO}}$ = {th:.2f} rad')
    ax.plot(W[1::80], cf[::80], 'k.', ms=3)
df5 = float(np.median(res5[0.0][2].frequency_difference_hz[0]))
for k in range(1, 5):
    ax.axvline(k / (2 * abs(df5)), color='gray', ls=':')
ax.axhline(1.0, color='gray')
ax.set_xlabel('window length W [s]'); ax.set_ylabel('$\\overline{P}/P_{tone}$ [1]')
ax.set_title(f'difference component only (sum term present, not shown); |Delta f| = {abs(df5):.4f} Hz; dots: (3.1)')
ax.legend(); plt.tight_layout(); plt.show()
""")

code(r"""
n0 = len(checks)
for th in res5:
    num, cf, r = res5[th]
    chk(f'window average = closed form (3.1), theta_LO = {th:.2f}', np.max(np.abs(num[9:] - cf[9:])) <= 1e-5, 'C1 / P11')
chk('slow beat: Delta f constant (receding: Delta f > 0, f_D < 0)', df5 > 0 and np.all(res5[0.0][2].doppler_frequency_hz[0] < 0), 'P12')
k2 = int(np.argmin(np.abs((t5[1:] - t5[0]) - 2 / (2 * abs(df5)))))
chk('ratio ~ 1 after one full beat period', abs(res5[0.0][0][k2] - 1) <= 0.02, 'P11')
for c_ in checks[n0:]: print(f'[{c_[1]}] {c_[0]}  ({c_[2]})')
""")

md(r"""
## 6. FMCW beat: magnitude and sign

In the stationary state of a linear chirp (same segment for $t$ and $t-\tau$):
$\Delta f=S\tau-f_D$ (record section 5). The signed beat of the complex representation is $f_b=-\Delta f$. A
single real channel carries $\cos(2\pi\Delta f\,t+\beta)=\cos(-2\pi\Delta f\,t-\beta)$: it sees $|\Delta f|$ only.

**Full scale (table, one instant).** Sawtooth 2.1475 GHz + 505 MHz in 20 ms; targets at 5 m: stationary,
approaching at 1 m/s and receding at 1 m/s.
""")

code(r"""
r4_6 = stage4(SAW, [TS(5.0), TS(5.0, -1.0), TS(5.0, 1.0)], np.array([0.0103]))
m6 = mx.mix_real(r4_6, MULT)
S6 = SAW.bandwidth / 20e-3
tau6 = np.asarray(r4_6.stage3.delays_s)[:, 0]
print(f"{'target':12s} {'tau [ns]':>10s} {'S tau [Hz]':>12s} {'f_D [Hz]':>10s} {'Delta f [Hz]':>13s} {'f_b [Hz]':>11s} {'|Delta f| [Hz]':>15s}")
for i, nm in enumerate(('stationary', 'approaching', 'receding')):
    print(f'{nm:12s} {1e9*tau6[i]:10.4f} {S6*tau6[i]:12.4f} {float(m6.doppler_frequency_hz[i,0]):10.4f} '
          f'{float(m6.frequency_difference_hz[i,0]):13.4f} {float(m6.beat_frequency_hz[i,0]):11.4f} {float(m6.observed_frequency_hz[i,0]):15.4f}')
print('beat_sign_observable =', m6.beat_sign_observable)
""")

md(r"""
**Scaled figure: the sign is invisible to one real channel.**

* **Question.** Can one real difference waveform tell an approaching from a receding target?
* **Prediction.** CW 1 kHz scaled, targets at 2 m moving at ∓0.5 m/s: $\Delta f\approx\mp1$ Hz. Both real traces are
  ≈ 1 Hz sinusoids; only the **complex representation** $\tilde d=g\,e^{-j\theta_{LO}}\tilde v$ (not an output of
  a single real channel) rotates in opposite directions.
* **Axes and units.** Time [s]; normalized voltage [1]; unwrapped envelope phase [rad].
* **Traces.** (a) normalized difference component for each target (separate scenes); (b) phase of the representation.
* **Assumptions.** EDUCATIONALLY SCALED; one target per scene; amplitude normalized per instant.
* **Invalid inferences.** Panel (b) is not measurable with one real channel (it needs a quadrature channel, not
  modelled in 5.1). The traces' different starting phases do not reveal the direction of motion.
""")

code(r"""
t6 = 0.0137 + np.arange(601) * 0.005
fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
res6 = {}
for v_, nm in ((-0.5, 'approaching'), (0.5, 'receding')):
    r4_ = stage4(CW_S, [TS(2.0, v_)], t6, ant=ANT_S, c=C_S)
    r = mx.mix_real(r4_, MULT)
    Vn = 0.5 * np.asarray(r4_.chain_result.target_output_voltage_peak_v)[0]
    res6[nm] = r
    ax[0].plot(t6, r.difference_v / Vn, label=f'{nm}: $|\\Delta f|$ = {float(np.median(r.observed_frequency_hz[0])):.4f} Hz')
    ax[1].plot(t6, np.unwrap(np.angle(r.difference_envelope_v)), label=f'{nm}: $f_b$ = {float(np.median(r.beat_frequency_hz[0])):+.4f} Hz')
ax[0].set_ylabel('$v_{diff}/(gV)$ [1]'); ax[0].legend(fontsize=8)
ax[0].set_title('(a) real difference component (single real channel; sum term present, not shown)')
ax[1].set_ylabel('rad'); ax[1].set_xlabel('t [s]'); ax[1].legend(fontsize=8)
ax[1].set_title('(b) phase of the complex representation (NOT observable with one real channel)')
plt.tight_layout(); plt.show()
""")

code(r"""
n0 = len(checks)
st, ap, rc_ = 0, 1, 2
fD6 = np.asarray(m6.doppler_frequency_hz)[:, 0]; df6 = np.asarray(m6.frequency_difference_hz)[:, 0]
chk('f_D > 0 approaching, < 0 receding, 0 stationary', fD6[ap] > 0 and fD6[rc_] < 0 and fD6[st] == 0, 'C3 / P13')
chk('Delta f = S tau - f_D (stationary state, full scale)', np.all(np.abs(df6 - (S6 * tau6 - fD6)) <= 1e-4), 'C3 / P14')
chk('f_b = -Delta f; observed = |Delta f|', np.array_equal(m6.beat_frequency_hz, -m6.frequency_difference_hz) and np.array_equal(m6.observed_frequency_hz, np.abs(m6.frequency_difference_hz)), 'C3')
chk('order: Delta f(approaching) < Delta f(stationary) < Delta f(receding)', df6[ap] < df6[st] < df6[rc_], 'P14')
a_, r_ = res6['approaching'], res6['receding']
chk('scaled CW: opposite signed beats', np.all(a_.beat_frequency_hz[0] > 0) and np.all(r_.beat_frequency_hz[0] < 0), 'C3 / P15')
chk('scaled CW: |Delta f| equal within 0.2 %', abs(np.median(a_.observed_frequency_hz[0]) / np.median(r_.observed_frequency_hz[0]) - 1) < 2e-3, 'P15')
chk('beat sign declared not observable', a_.beat_sign_observable is False and 'single real channel' in a_.scope, 'C3')
for c_ in checks[n0:]: print(f'[{c_[1]}] {c_[0]}  ({c_[2]})')
""")

md(r"""
## 7. Sawtooth reset

During $[nT_c, nT_c+\tau)$ the transmitter has restarted the chirp while the echo still carries the end of the
previous one: $\Delta f=S\tau-B$, i.e. $f_b=B-S\tau$ (record section 5). The module flags these instants
(`in_transition`): $t$ and $t-\tau$ lie in different segments.

* **Question.** What happens to the difference frequency at the reset?
* **Prediction.** Scaled sawtooth without idle, $B=4$ kHz, $T_c=10$ ms, target 1 m ($\tau=2$ ms):
  $\Delta f=+800$ Hz outside, $-3200$ Hz inside the 2 ms after each reset (2 ms of every 10 ms; in the 25 ms
  window, which starts at a reset, 6 ms = 24 %).
* **Axes and units.** Time [ms]; frequency [Hz]; normalized voltage [1].
* **Traces.** (a) $f_{TX}$, $f_{echo}$; (b) signed $\Delta f$ and observed $|\Delta f|$, transition intervals shaded;
  (c) difference component (sum term present, not shown).
* **Assumptions.** EDUCATIONALLY SCALED; VCO phase model; stationary target.
* **Invalid inferences.** The transition interval is not "noise" or an artefact: it is part of the ideal signal.
  How later processing treats it (gating, windows) is Stage 8, not shown.
""")

code(r"""
t7 = 0.0000137 + np.arange(2500) * 1.0e-5                       # 0-25 ms, 100 kS/s (resolves the 10 kHz sum bound)
r4_7 = stage4(SAW_R, [TS(1.0)], t7, ant=ANT_S, c=C_S)
m7 = mx.mix_real(r4_7, MULT)
tr7 = np.asarray(m7.in_transition)[0]; df7 = np.asarray(m7.frequency_difference_hz)[0]
def shade(a, t, mask):
    edges = np.flatnonzero(np.diff(np.concatenate(([0], mask.astype(int), [0]))))
    for s_, e_ in zip(edges[::2], edges[1::2]):
        a.axvspan(1e3 * t[s_], 1e3 * t[e_ - 1], color='orange', alpha=0.25, lw=0)
fig, ax = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
ax[0].plot(1e3 * t7, r4_7.stage3.tx_frequency_hz, label='$f_{TX}$')
ax[0].plot(1e3 * t7, np.asarray(r4_7.echo_frequency_hz)[0], '--', label='$f_{echo}$'); ax[0].set_ylabel('Hz'); ax[0].legend()
ax[1].plot(1e3 * t7, df7, label='$\\Delta f$ (signed)'); ax[1].plot(1e3 * t7, m7.observed_frequency_hz[0], ':', label='$|\\Delta f|$ (real channel)')
ax[1].set_ylabel('Hz'); ax[1].legend()
ax[2].plot(1e3 * t7, m7.difference_v / (0.5 * np.asarray(r4_7.chain_result.target_output_voltage_peak_v)[0]), lw=0.7)
ax[2].set_ylabel('$v_{diff}/(gV)$'); ax[2].set_xlabel('t [ms]')
ax[2].set_title('difference component only (sum term present and unfiltered, not shown)')
for a in ax: shade(a, t7, tr7)
ax[0].set_title('sawtooth reset (SCALED); shaded: in_transition')
plt.tight_layout(); plt.show()
print('fraction of instants in transition: %.4f (window 0-25 ms starting at a reset)' % tr7.mean())
""")

code(r"""
n0 = len(checks)
S7, B7, tau7 = 4.0e5, 4.0e3, 2.0e-3
x7 = np.mod(t7, 10e-3)
pred_tr = x7 < tau7
chk('transition mask = [n T_c, n T_c + tau)', np.array_equal(tr7, pred_tr), 'P17')
chk('outside: Delta f = S tau = +800 Hz', np.allclose(df7[~tr7], S7 * tau7, rtol=1e-9, atol=0), 'P10')
chk('reset: Delta f = S tau - B = -3200 Hz (f_b = B - S tau)', np.allclose(df7[tr7], S7 * tau7 - B7, rtol=1e-9, atol=0), 'C3 / P17')
chk('sum and total evaluated on this grid', m7.total_output_evaluated and np.all(np.isfinite(m7.total_v)), 'G')
for c_ in checks[n0:]: print(f'[{c_[1]}] {c_[0]}  ({c_[2]})')
""")

md(r"""
## 8. Triangle turnaround

Up-ramp: $\Delta f=+S\tau$; down-ramp: $\Delta f=-S\tau$. In the $\tau$ after the apex ($x=t-T_c\in[0,\tau)$) the
transmitter already descends while the echo still ascends: $\Delta f=S(\tau-2x)$, which **passes through zero** at
$x=\tau/2$. That zero is the zero of the **difference frequency**, not of the carrier: $f_{TX}$ is near its maximum
(≈ 5 kHz scaled, ≈ 2.65 GHz full scale) at that instant. After the bottom turnaround the sign is reversed.

* **Question.** What does the difference component do around the turnarounds?
* **Prediction.** $S=4\times10^5$ Hz/s, $\tau=2$ ms: ±800 Hz on the ramps; linear sweep through 0 at $t=11$ ms and
  at $t=21$ ms; the observed $|\Delta f|$ has a V-shaped dip to 0 there.
* **Axes and units.** Time [ms]; frequency [Hz]; normalized voltage [1].
* **Traces.** (a) $f_{TX}$, $f_{echo}$; (b) $\Delta f$ and $|\Delta f|$, transitions shaded; (c) difference
  component (sum term present, not shown).
* **Assumptions.** EDUCATIONALLY SCALED triangle (10 ms per ramp), stationary target.
* **Invalid inferences.** The near-DC stretch at the apex is not a stationary target, and the carrier does not
  vanish there.
""")

code(r"""
t8 = 0.0000137 + np.arange(4000) * 1.0e-5                       # 0-40 ms, two repetitions
r4_8 = stage4(TRI_S, [TS(1.0)], t8, ant=ANT_S, c=C_S)
m8 = mx.mix_real(r4_8, MULT)
tr8 = np.asarray(m8.in_transition)[0]; df8 = np.asarray(m8.frequency_difference_hz)[0]
fig, ax = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
ax[0].plot(1e3 * t8, r4_8.stage3.tx_frequency_hz, label='$f_{TX}$')
ax[0].plot(1e3 * t8, np.asarray(r4_8.echo_frequency_hz)[0], '--', label='$f_{echo}$'); ax[0].set_ylabel('Hz'); ax[0].legend()
ax[1].plot(1e3 * t8, df8, label='$\\Delta f$ (signed)'); ax[1].plot(1e3 * t8, m8.observed_frequency_hz[0], ':', label='$|\\Delta f|$')
ax[1].axhline(0, color='gray', lw=0.6); ax[1].set_ylabel('Hz'); ax[1].legend()
ax[2].plot(1e3 * t8, m8.difference_v / (0.5 * np.asarray(r4_8.chain_result.target_output_voltage_peak_v)[0]), lw=0.7)
ax[2].set_ylabel('$v_{diff}/(gV)$'); ax[2].set_xlabel('t [ms]')
ax[2].set_title('difference component only (sum term present and unfiltered, not shown)')
for a in ax: shade(a, t8, tr8)
ax[0].set_title('triangle turnarounds (SCALED); shaded: in_transition')
plt.tight_layout(); plt.show()
""")

code(r"""
n0 = len(checks)
S8, Tc8, tau8 = 4.0e5, 10e-3, 2.0e-3
xr = np.mod(t8, 2 * Tc8)
up = (xr >= tau8) & (xr < Tc8); dn = (xr >= Tc8 + tau8)
apex = (xr >= Tc8) & (xr < Tc8 + tau8); bottom = xr < tau8
chk('transition mask = tau after each turnaround', np.array_equal(tr8, apex | bottom), 'P18')
chk('up-ramp +S tau, down-ramp -S tau', np.allclose(df8[up], S8 * tau8, rtol=1e-9, atol=0) and np.allclose(df8[dn], -S8 * tau8, rtol=1e-9, atol=0), 'P18')
xa = xr[apex] - Tc8; xb = xr[bottom]
chk('apex: Delta f = S (tau - 2x)', np.all(np.abs(df8[apex] - S8 * (tau8 - 2 * xa)) <= 1e-6 * 4e3), 'C3 / P18')
chk('bottom: Delta f = -S (tau - 2x)', np.all(np.abs(df8[bottom] + S8 * (tau8 - 2 * xb)) <= 1e-6 * 4e3), 'C3 / P18')
iz = np.flatnonzero(apex)[np.argmin(np.abs(df8[apex]))]
chk('beat zero at the apex: t = T_c + tau/2 (+- one step), carrier not zero', abs(xr[iz] - (Tc8 + tau8 / 2)) <= 1e-5 and r4_8.stage3.tx_frequency_hz[iz] > 4.5e3, 'F')
for c_ in checks[n0:]: print(f'[{c_[1]}] {c_[0]}  ({c_[2]})')
""")

md(r"""
## 9. SFCW steps

Within a step, after $\tau$, transmitter and echo have the same frequency: $\Delta f=0$, the difference component
is **DC** (one DC level per step, $gV\cos\beta_k$). In the $\tau$ after a step up: $\Delta f=+\delta f$
($f_b=-\delta f$); after the reset from the last to the first step: $\Delta f=-(K-1)\delta f$ ($f_b=+(K-1)\delta f$).

* **Question.** What does a stepped-frequency waveform give at the mixer output?
* **Prediction.** Scaled SFCW ($\delta f=500$ Hz, $K=8$, $T_{step}=2.5$ ms), target 0.5 m ($\tau=1$ ms): DC levels
  in 60 % of each step; +500 Hz after steps 1–7; −3500 Hz after the reset.
* **Axes and units.** Time [ms]; frequency [Hz]; normalized voltage [1].
* **Traces.** (a) $\Delta f$ with transitions shaded; (b) difference component (sum present, not shown).
* **Assumptions.** EDUCATIONALLY SCALED; generator default phase model; stationary target. The coherent phase is
  discontinuous at step boundaries (record 10.3, PRC-7): the DC level jumps there.
* **Invalid inferences.** The sequence of DC levels is not yet a range profile: forming it needs sampling and an
  inverse transform (Stages 7–8, not implemented).
""")

code(r"""
t9 = 0.0000037 + np.arange(4000) * 1.0e-5                       # 0-40 ms, two repetitions
r4_9 = stage4(SFCW_S, [TS(0.5)], t9, ant=ANT_S, c=C_S)
m9 = mx.mix_real(r4_9, MULT)
tr9 = np.asarray(m9.in_transition)[0]; df9 = np.asarray(m9.frequency_difference_hz)[0]
fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
ax[0].plot(1e3 * t9, df9, label='$\\Delta f$ (signed)'); ax[0].set_ylabel('Hz'); ax[0].legend()
ax[1].plot(1e3 * t9, m9.difference_v / (0.5 * np.asarray(r4_9.chain_result.target_output_voltage_peak_v)[0]), lw=0.8)
ax[1].set_ylabel('$v_{diff}/(gV)$'); ax[1].set_xlabel('t [ms]')
ax[1].set_title('difference component only (sum term present and unfiltered, not shown)')
for a in ax: shade(a, t9, tr9)
ax[0].set_title('SFCW steps (SCALED); shaded: in_transition')
plt.tight_layout(); plt.show()
""")

code(r"""
n0 = len(checks)
Ts9, tau9 = 2.5e-3, 1.0e-3
xs = np.mod(t9, Ts9); k9 = np.floor(np.mod(t9, 20e-3) / Ts9).astype(int)
in_t = xs < tau9
chk('transition mask = tau after each step', np.array_equal(tr9, in_t), 'P19')
chk('steady: Delta f = 0, flagged DC', np.all(df9[~in_t] == 0.0) and np.all(np.asarray(m9.difference_is_dc)[0][~in_t]), 'P19')
chk('step up: Delta f = +delta f (f_b = -delta f)', np.allclose(df9[in_t & (k9 > 0)], 500.0, rtol=1e-9, atol=0), 'C3 / P19')
chk('reset: Delta f = -(K-1) delta f (f_b = +3500 Hz)', np.allclose(df9[in_t & (k9 == 0)], -3500.0, rtol=1e-9, atol=0), 'C3 / P19')
for c_ in checks[n0:]: print(f'[{c_[1]}] {c_[0]}  ({c_[2]})')
""")

md(r"""
## 10. Coherent multi-target mixing

The mixer is linear in the RF voltage: the difference component of a scene is the sum of the per-target
difference components $gV_i\cos(2\pi\Delta f_it+\beta_i)$, with the per-target phasors reconstructed from Stage 4
public fields, $\tilde v_i=V_ie^{-j(L_i+\Theta)}$ (record section 4; ambiguity A1 resolved without changing Stage 4).
Powers are **not** additive over a short window: the instantaneous power contains cross terms.

* **Question.** Is the scene output the coherent sum of the targets, and are the powers additive?
* **Prediction.** Three targets (1.0, 1.5, 1.7 m; reflections $1$, $0.6e^{j1.1}$, $0.8e^{-j0.4}$): $\Delta f=$ 800,
  1200, 1360 Hz; $\sum_i v_{diff,i}=v_{diff}$ within the bound; the window-average instantaneous power differs from
  the sum of the tone powers (cross terms over 5 ms do not average out).
* **Axes and units.** Time [ms]; voltage [V] (scaled geometry: not physical levels).
* **Traces.** Per-target difference components; their sum; the module scene difference component.
* **Assumptions.** EDUCATIONALLY SCALED sawtooth with idle; stationary targets; window inside the chirp after the
  largest delay.
* **Invalid inferences.** The superposition does not mean the targets can be separated here (no FFT, no
  resolution analysis in 5.1).
""")

code(r"""
t10 = 4.5003e-3 + np.arange(2000) * 2.5e-6
specs10 = [TS(1.0), TS(1.5, 0.0, 0.6 * np.exp(1.1j)), TS(1.7, 0.0, 0.8 * np.exp(-0.4j))]
r4_10 = stage4(SAW_S, specs10, t10, ant=ANT_S, c=C_S)
m10 = mx.mix_real(r4_10, MULT)
td10 = np.asarray(m10.target_difference_v)
fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
for i in range(3):
    ax[0].plot(1e3 * t10, td10[i], lw=0.8, label=f'target {i+1}: $\\Delta f$ = {float(np.median(m10.frequency_difference_hz[i])):.0f} Hz')
ax[0].set_ylabel('V'); ax[0].legend(fontsize=8); ax[0].set_title('per-target difference components')
ax[1].plot(1e3 * t10, m10.difference_v, label='scene difference component (module)')
ax[1].plot(1e3 * t10[::9], td10.sum(axis=0)[::9], '.', ms=3, label='sum of the per-target components')
ax[1].set_ylabel('V'); ax[1].set_xlabel('t [ms]'); ax[1].legend(fontsize=8)
ax[1].set_title('coherent superposition (difference only; sum term present and unfiltered, not shown)')
plt.tight_layout(); plt.show()
p_inst = float(np.mean(m10.difference_instantaneous_power_w))
p_tone = float(np.sum(np.median(m10.target_difference_tone_power_w, axis=1)))
print('mean instantaneous difference power over the window: %.4e W' % p_inst)
print('sum of per-target tone-equivalent powers:          %.4e W  (ratio %.4f)' % (p_tone, p_inst / p_tone))
print('reconstruction ok:', m10.reconstruction_ok, '| max residual / tolerance: %.3g' %
      float(np.max(m10.reconstruction_residual_v / m10.reconstruction_tolerance_v)))
""")

code(r"""
n0 = len(checks)
chk('reconstruction of per-target phasors within tolerance (A1)', m10.reconstruction_ok and np.all(m10.reconstruction_residual_v <= m10.reconstruction_tolerance_v), 'C4 / P20')
chk('scene difference = sum of per-target difference components', np.all(np.abs(m10.difference_v - td10.sum(axis=0)) <= m10.difference_error_bound_v + 32 * EPS * np.abs(td10).sum(axis=0)), 'P21')
chk('Delta f = S tau_i (800, 1200, 1360 Hz)', np.allclose(np.median(m10.frequency_difference_hz, axis=1), [800.0, 1200.0, 1360.0], rtol=1e-9, atol=0), 'P10')
chk('sum term evaluated and present in the total output', m10.total_output_evaluated and np.all(np.isfinite(m10.sum_v)) and np.max(np.abs(m10.sum_v)) > 0, 'E')
for c_ in checks[n0:]: print(f'[{c_[1]}] {c_[0]}  ({c_[2]})')
""")

md(r"""
## 11. Numerical validity: grids and the sum-term phase

1. **No RF-scale output on a beat-rate grid.** The sum component of a full-scale radar oscillates at ≈ 4.3–5.3 GHz.
   On a grid that only resolves the beat (here 50 kS/s) its samples would be aliased numbers. The module **refuses**
   the sum and the total output there (NaN, `total_output_evaluated = False`); the difference component, the sum
   amplitude and the sum frequency remain available.
2. **Sum-term phase domain.** The sum phase $2\varphi_{TX}+\theta_{LO}-L_i-\Theta$ is computed in float64; its
   rounding error estimate $3e_\varphi$ grows with $|t|$ and the carrier frequency (record (6.2)). Beyond the
   declared tolerance (default $10^{-3}$ rad) the phase is reported as NaN with `sum_phase_defined = False`.
""")

code(r"""
t11 = 0.0103 + np.arange(200) / 50e3
m11 = mx.mix_real(stage4(SAW, [TS(5.0)], t11), MULT)
print('beat-rate grid (50 kS/s): total_output_evaluated =', m11.total_output_evaluated)
print('  note:', m11.total_output_note[:150], '...')
print('  finite difference samples:', int(np.isfinite(m11.difference_v).sum()), '/ 200; finite sum samples:', int(np.isfinite(m11.sum_v).sum()))
t11b = np.array([1.0e-3, 1.0, 1.0e2, 1.0e4])
m11b = mx.mix_real(stage4(CW, [TS(3.0)], t11b), MULT)
print(f"{'t [s]':>10s} {'3 e_phi [rad]':>14s} {'defined':>8s} {'sum phase [rad]':>16s} {'sum amplitude [V]':>18s}")
for j, tj in enumerate(t11b):
    print(f'{tj:10.3g} {float(m11b.sum_phase_error_estimate_rad[j]):14.3e} {str(bool(m11b.sum_phase_defined[j])):>8s} '
          f'{float(m11b.target_sum_phase_rad[0, j]):16.6f} {float(m11b.sum_amplitude_v[j]):18.4e}')
""")

code(r"""
n0 = len(checks)
chk('beat-rate grid: sum and total refused (NaN), difference available', (not m11.total_output_evaluated) and np.all(np.isnan(m11.sum_v)) and np.all(np.isnan(m11.total_v)) and np.all(np.isfinite(m11.difference_v)) and 'refused' in m11.total_output_note, 'G / P23')
chk('sum amplitude and frequency still available on that grid', np.all(np.isfinite(m11.sum_amplitude_v)) and np.all(np.isfinite(m11.target_sum_frequency_hz)), 'Q4')
d_ = np.asarray(m11b.sum_phase_defined)
chk('sum phase defined at small t, NaN beyond the tolerance', d_[0] and not d_[-1] and np.all(np.isnan(np.asarray(m11b.target_sum_phase_rad)[0][~d_])) and np.all(np.isfinite(m11b.sum_amplitude_v)), 'G / P24')
chk('labels: SYNTHETIC; unfiltered; envelope is a representation', m11.label == 'SYNTHETIC' and 'NOT filtered' in m11.scope and m11.kinds['difference_envelope_v'] == 'representation', 'P25')
for c_ in checks[n0:]: print(f'[{c_[1]}] {c_[0]}  ({c_[2]})')
""")

md(r"""
## 12. Check block (all sections)
""")

code(r"""
for c_ in checks: print(f'[{c_[1]}] {c_[0]}  ({c_[2]})')
print(len(checks), 'checks')
print('ALL PASS' if all(c_[1] == 'PASS' for c_ in checks) else 'SOME CHECKS FAILED')
""")

md(r"""
## 13. Part 1 summary: what the ideal real mixer establishes, and what it does not

| Topic | Status (SYNTHETIC) |
|---|---|
| Product RF × LO = difference + sum, equal amplitudes for the ideal multiplier | implemented (5.1); checked against a direct product |
| Multiplier vs conversion-gain description; $G_c=g^2R_{RF}/R_{IF}$ | implemented; EXAMPLE values ASSUMED |
| $\rho\ne1$ (sum/difference level) | only as a labelled phenomenological representation |
| DC power $v^2/R$ vs tone-equivalent $V^2/2R$; finite windows | implemented and checked |
| Signed $\Delta f$, $f_b=-\Delta f$, $f_D$; real channel sees $|\Delta f|$ | implemented; sign not observable with one real channel |
| Sawtooth reset, triangle turnaround, SFCW steps and reset | flagged (`in_transition`), frequencies checked |
| Several targets | coherent superposition; per-target phasors reconstructed from Stage 4 (A1) |
| Sum term on beat-rate grids; sum phase at large $t$ | refused / NaN with indicators |
| **Not in 5.1** | filtering, IF gain, sampling/ADC, FFT, estimation, detection, noise and SNR, I/Q, leakage, delays |

**Invalid inferences from this notebook.** No figure shows a filtered IF signal; the sum component exists in every
total output. Nothing here establishes detectability, range or velocity accuracy, or properties of the laboratory
mixer (UNKNOWN). Historical note: when Part 1 was written (increment 5.1), increments 5.2–5.4 were not authorized;
5.2, 5.3 and 5.4 were later authorized and are Parts 2, 3 and 4 below; 5.5 onward remain not authorized. Executed locally; Colab execution is
pending researcher confirmation.
""")

# ##################################################################################################### PART 2 (5.2)
md(r"""
---

# NB-C1 Part 2: quadrature (I/Q) mixing, imbalance, image components and DC offsets (increment 5.2)

**What changes from Part 1.** Part 1 had **one** real mixer. A quadrature receiver has **two physical real mixer
branches** fed by the same RF voltage and by two LO waveforms 90° apart:

$$LO_I(t)=A_{LO}\cos(\varphi_{TX}+\theta_{LO}),\qquad LO_Q(t)=-A_{LO}\sin(\varphi_{TX}+\theta_{LO}+\phi_e)$$

Each branch is exactly the Part 1 mixer (same $g$, $G_c$, $R_{IF}$); the Q branch has a gain $(1+\varepsilon)$ and
an LO phase error $\phi_e$; each branch output has a configured DC offset ($\gamma$ on I, $\kappa$ on Q).
**Both branch outputs are real voltages and both still contain their sum components: nothing is filtered.**

**Questions of Part 2:**
1. Why does quadrature need two physical LO branches? (section 15)
2. Why does one real mixer lose the sign of the beat, and how does $I+jQ$ keep it? (section 16)
3. How do gain and phase errors create an image at the opposite frequency, and how large is it? (sections 17–18)
4. What do DC offsets do to the outputs? (section 19)
5. Why are the sum terms still there before IF filtering? (section 20)
6. Triangle up/down ramps with I/Q: signed beats (section 21); numerical validity (section 22).

**Model (record `docs/reviews/5.2_iq_mixer_validation.md`, sections 2–4), DERIVED:**

$$I_{diff}+jQ_{diff}\big|_{ideal}=z_0=g\,e^{-j\theta_{LO}}\tilde v,\qquad
z=(I_{diff}+\gamma)+j(Q_{diff}+\kappa)=a\,z_0+b\,z_0^*+c$$

$$a=\tfrac12\left[1+(1+\varepsilon)e^{-j\phi_e}\right],\quad b=\tfrac12\left[1-(1+\varepsilon)e^{+j\phi_e}\right],
\quad c=\gamma+j\kappa,\qquad \mathrm{ISR}=\frac{P_{image}}{P_{desired}}=\frac{|b|^2}{|a|^2},\quad
\mathrm{IRR}=1/\mathrm{ISR}.$$

These are Richards (3.34)–(3.37) (SOURCE VERIFIED, PDF p. 209–210) mapped onto the project convention (record §2.3).
Richards' $P_r$ is the **image-to-signal** ratio; "44.7 dB below" means ISR = −44.7 dB, i.e. IRR = +44.7 dB.

**Representations, not measurements.** $z$, $z_0$, the desired, image and DC components and every spectrum below
are **mathematical or numerically evaluated representations** of the difference components of two real branch
voltages at chosen instants. They are **not** ADC outputs, not filtered signals and not measurements. The spectra are
projections $P(f)=\frac1N\sum_n x(t_n)e^{-j2\pi f t_n}$ over an integer number of beat periods, evaluated in this
notebook; they are not FFTs of sampled data. The imbalance and offset values are **EXAMPLE (ASSUMED)**; the
laboratory mixer (one channel or I/Q) is UNKNOWN. Every number is **SYNTHETIC**. Executed **locally**; Colab
execution is **not** confirmed by the researcher.
""")

code(r"""
from fmcwsim import iq
checks2 = []
def chk2(name, ok, ref):
    checks2.append((name, 'PASS' if bool(ok) else 'FAIL', ref))

def line_spectrum(x, t, freqs):
    # numerically evaluated two-sided line spectrum (projection), NOT an FFT of ADC samples
    x = np.asarray(x, dtype=complex)
    return np.array([np.mean(x * np.exp(-1j * TWO_PI * f * (t - t[0]))) for f in freqs])

IDEAL = iq.IQConfig()
IMB = iq.IQConfig(gain_error=0.10, phase_error_rad=math.radians(5.0), dc_offset_i_v=0.6, dc_offset_q_v=-0.4)  # EXAMPLE (scaled levels)
print('EXAMPLE imbalance: 20 log10(1+eps) = %.3f dB, phi_e = %.1f deg, gamma = %.3f V, kappa = %.3f V'
      % (IMB.gain_mismatch_db, math.degrees(IMB.phase_error_rad), IMB.dc_offset_i_v, IMB.dc_offset_q_v))
r_ = iq.image_ratio(IMB.gain_error, IMB.phase_error_rad)
print('a =', np.round(r_.a, 6), '| b =', np.round(r_.b, 6), '| ISR = %.3f dB | IRR = %.3f dB' %
      (r_.image_to_signal_ratio_db, r_.image_rejection_ratio_db))
""")

md(r"""
## 15. Two physical branches, two LO waveforms

* **Question.** What do the two branches of an ideal quadrature mixer output, and how do they relate to Part 1?
* **Prediction.** The I branch is the Part 1 output exactly. The Q branch is the same multiplier with an LO shifted by
  +90°: its difference component is $g\,\mathrm{Im}\{\tilde v e^{-j\theta_{LO}}\}$ and its sum component is
  $-g\,\mathrm{Im}\{\tilde v e^{j(2\varphi_{TX}+\theta_{LO})}\}$. For the scaled up-ramp (one target at 1 m,
  $\Delta f=+800$ Hz) $z_0=I_{diff}+jQ_{diff}$ rotates at $f_b=-800$ Hz: $Q_{diff}$ lags $I_{diff}$ by 90°.
* **Axes and units.** Time [ms]; voltages [V] across each branch load $R_{IF}$ (scaled geometry: levels not physical).
* **Traces.** (a) $LO_I$, $LO_Q$; (b) I-branch complete output (module) and the direct product $k_m v_{RF}LO_I$
  computed here; (c) the same for Q; (d) the two difference components (the sum components are present in (b), (c)
  and are not drawn in (d)).
* **Assumptions.** EDUCATIONALLY SCALED carrier; ideal multiplier $k_m=2$ V⁻¹, $A_{LO}=0.5$ V (EXAMPLE); ideal
  quadrature ($\varepsilon=\phi_e=0$, no offsets); coherent TX-derived LO pair; zero delays.
* **Numerical limitations.** The total outputs are evaluated only because the 400 kS/s grid resolves the sum term.
* **Valid conclusions.** Two real voltages exist; $I+jQ$ of their difference components equals the Part 1 complex
  difference envelope. **Invalid.** That a quadrature receiver "outputs a complex signal": no conductor carries $z$.
""")

code(r"""
t15 = 3.0003e-3 + np.arange(2400) * 2.5e-6
r4_15 = stage4(SAW_S, [TS(1.0)], t15, ant=ANT_S, c=C_S)
q15 = iq.mix_iq(r4_15, MULT, IDEAL)
ph15 = r4_15.config.stage3.build_chain().transmitter.phase(t15, **r4_15.config.stage3.generator_kwargs())
vt15 = np.asarray(r4_15.chain_result.output_voltage_phasor_v)
vrf15 = (vt15 * np.exp(1j * ph15)).real                            # independent re-composition of v_RF
lo_i = MULT.lo_amplitude_v * np.cos(ph15 + MULT.lo_phase_rad)
lo_q = -MULT.lo_amplitude_v * np.sin(ph15 + MULT.lo_phase_rad)
prod_i, prod_q = MULT.k_m_per_v * vrf15 * lo_i, MULT.k_m_per_v * vrf15 * lo_q   # direct products, computed here
ms = 1e3 * t15
fig, ax = plt.subplots(4, 1, figsize=(10, 11))
ax[0].plot(ms, lo_i, label='$LO_I=A_{LO}\\cos(\\varphi_{TX}+\\theta_{LO})$')
ax[0].plot(ms, lo_q, '--', label='$LO_Q=-A_{LO}\\sin(\\varphi_{TX}+\\theta_{LO})$ (leads by 90°)')
ax[0].set_xlim(3.0, 4.0); ax[0].set_ylabel('V'); ax[0].legend(fontsize=8, loc='upper right'); ax[0].set_title('(a) the two LO waveforms (SCALED carrier)')
for k_, (tot, pr, nm) in enumerate(((q15.i_total_v, prod_i, 'I'), (q15.q_total_v, prod_q, 'Q'))):
    ax[1 + k_].plot(ms, tot, label=f'{nm}-branch output (module, unfiltered: difference + sum)')
    ax[1 + k_].plot(ms[::7], pr[::7], '.', ms=3, label=f'direct product $k_m v_{{RF}} LO_{nm}$ (every 7th instant)')
    ax[1 + k_].set_ylabel('V'); ax[1 + k_].legend(fontsize=8, loc='upper right'); ax[1 + k_].set_title(f'({"bc"[k_]}) {nm} branch, complete output')
ax[3].plot(ms, q15.i_difference_v, label='$I_{diff}$'); ax[3].plot(ms, q15.q_difference_v, label='$Q_{diff}$')
ax[3].set_xlim(6.0, 7.5); ax[3].set_xlabel('t [ms]'); ax[3].set_ylabel('V'); ax[3].legend(fontsize=8, loc='upper right')
ax[3].set_title('(d) difference components only (sum components present and unfiltered in (b), (c), not shown here)')
plt.tight_layout(); plt.show()
""")

code(r"""
n0 = len(checks2)
e_i = q15.i_total_error_bound_v + 32 * EPS * (MULT.k_m_per_v * np.abs(vrf15) * MULT.lo_amplitude_v + 0.5 * np.abs(vt15))
e_q = q15.q_total_error_bound_v + 32 * EPS * (MULT.k_m_per_v * np.abs(vrf15) * MULT.lo_amplitude_v + 0.5 * np.abs(vt15))
chk2('I branch = direct product k_m v_RF LO_I (within bound)', np.all(np.abs(prod_i - q15.i_total_v) <= e_i), 'O1 / P8')
chk2('Q branch = direct product k_m v_RF LO_Q (within bound)', np.all(np.abs(prod_q - q15.q_total_v) <= e_q), 'O1 / P8')
m15 = mx.mix_real(r4_15, MULT)
chk2('I branch identical to the Part 1 real mixer', np.array_equal(q15.i_total_v, m15.total_v, equal_nan=True), 'O5 / P7')
chk2('I_diff + j Q_diff = g e^{-j theta_LO} v~ (5.1 envelope, within bound)', np.all(np.abs(q15.complex_difference_v - m15.difference_envelope_v) <= q15.complex_difference_error_bound_v), 'C1 / P7')
lag = np.mean(q15.q_difference_v * np.gradient(q15.i_difference_v, t15))
chk2('f_b = -800 Hz: Q_diff lags I_diff by 90 deg (mean Q dI/dt > 0)', lag > 0 and np.allclose(q15.target_desired_frequency_hz[0], -800.0, rtol=1e-9, atol=0), 'C2 / P13')
chk2('sum components present in both branch outputs', q15.total_output_evaluated and np.max(np.abs(q15.i_sum_v)) > 0 and np.max(np.abs(q15.q_sum_v)) > 0, 'C4 / P17')
for c_ in checks2[n0:]: print(f'[{c_[1]}] {c_[0]}  ({c_[2]})')
""")

md(r"""
## 16. One real channel cannot see the beat sign; I + jQ can

* **Question.** An up-ramp ($\Delta f=+800$ Hz) and a down-ramp ($\Delta f=-800$ Hz) give the same $|\Delta f|$.
  Which outputs distinguish them?
* **Prediction.** The real I branch alone has a **Hermitian** two-sided line spectrum: equal lines at ±800 Hz of
  height $gV/2$, identical for up and down ramps. The complex representation $z_0=I+jQ$ (ideal quadrature) has a
  **single** line of height $gV$ at $f_b=-\Delta f$: −800 Hz for the up-ramp, +800 Hz for the down-ramp.
* **Axes and units.** Frequency [Hz] (signed; negative = clockwise rotation of $z$); line magnitude
  $|P(f)|$ [V].
* **Traces.** Left: I branch difference component only. Right: $z_0=I_{diff}+jQ_{diff}$. Rows: scaled sawtooth
  up-ramp; scaled triangle down-ramp; stationary target at 1 m in both.
* **Assumptions.** Ideal quadrature; difference components only (the sum components are present and unfiltered in
  the branch outputs; they lie at 2–10 kHz, outside the plotted ±2 kHz); window of exactly 4 beat periods inside one
  ramp (no transition), so the projections are exact lines.
* **Numerical limitations.** Projection grid of 200 Hz = $1/W$; not a resolution claim; not an FFT of ADC samples.
* **Valid conclusions.** The relative phase of two real branches carries the sign of the beat. **Invalid.** That
  the laboratory radar has an I/Q mixer (UNKNOWN), or that this is a measured spectrum.
""")

code(r"""
freqs = np.arange(-2000.0, 2001.0, 200.0)
t_up = 2 * SAW_S.T_rep + 2.5e-3 + np.arange(2000) * 2.5e-6            # 5 ms = 4 periods of 800 Hz, inside the ramp
t_dn = 2 * TRI_S.T_rep + TRI_S.cfg.Tc + 2.5e-3 + np.arange(2000) * 2.5e-6
ANT_SA = rx.ReceiveAntennaConfig(10.0, 1.0e3, 'constant_aperture')   # constant amplitude over the window
q_up = iq.mix_iq(stage4(SAW_S, [TS(1.0)], t_up, ant=ANT_SA, c=C_S), MULT, IDEAL)
q_dn = iq.mix_iq(stage4(TRI_S, [TS(1.0)], t_dn, ant=ANT_SA, c=C_S), MULT, IDEAL)
spec = {}
fig, ax = plt.subplots(2, 2, figsize=(11, 6), sharex=True)
for row, (q_, t_, nm) in enumerate(((q_up, t_up, 'sawtooth up-ramp ($\\Delta f$ = +800 Hz)'),
                                     (q_dn, t_dn, 'triangle down-ramp ($\\Delta f$ = -800 Hz)'))):
    pI = np.abs(line_spectrum(q_.i_difference_v, t_, freqs)); pZ = np.abs(line_spectrum(q_.complex_difference_v, t_, freqs))
    spec[row] = (pI, pZ, q_)
    ax[row, 0].stem(freqs, pI, basefmt=' '); ax[row, 0].set_title('real I branch: ' + nm, fontsize=9)
    ax[row, 1].stem(freqs, pZ, basefmt=' '); ax[row, 1].set_title('$z_0=I+jQ$ (representation): ' + nm, fontsize=9)
    for c in (0, 1): ax[row, c].set_ylabel('|P(f)| [V]')
for c in (0, 1): ax[1, c].set_xlabel('signed frequency f [Hz]')
plt.suptitle('difference components only (sum components present and unfiltered, outside this axis); SCALED', fontsize=9)
plt.tight_layout(); plt.show()
print('desired-line frequency field f_b = -Delta f [Hz]: up %.3f, down %.3f' %
      (q_up.target_desired_frequency_hz[0, 0], q_dn.target_desired_frequency_hz[0, 0]))
""")

code(r"""
n0 = len(checks2)
k800 = lambda f0: int(np.argmin(np.abs(freqs - f0)))
gV = q_up.voltage_conversion * float(np.abs(q_up.stage4.chain_result.output_voltage_phasor_v[0]))
gVd = q_dn.voltage_conversion * float(np.abs(q_dn.stage4.chain_result.output_voltage_phasor_v[0]))
pIu, pZu, _ = spec[0]; pId, pZd, _ = spec[1]
herm = lambda p_, g_: np.allclose(p_, p_[::-1], rtol=0, atol=1e-12 * g_) and abs(p_[k800(800)] - g_ / 2) <= 1e-9 * g_ and abs(p_[k800(-800)] - g_ / 2) <= 1e-9 * g_
chk2('real channel: equal lines gV/2 at +-800 Hz (Hermitian) for both the up- and the down-ramp', herm(pIu, gV) and herm(pId, gVd), 'C2 / P12')
chk2('I+jQ up-ramp: single line at -800 Hz of height gV', abs(pZu[k800(-800)] - gV) <= 1e-9 * gV and np.max(np.delete(pZu, k800(-800))) <= 1e-9 * gV, 'C2 / P11')
chk2('I+jQ down-ramp: single line at +800 Hz of height gV', abs(pZd[k800(800)] - gVd) <= 1e-9 * gVd and np.max(np.delete(pZd, k800(800))) <= 1e-9 * gVd, 'C2 / P11')
chk2('desired-frequency field: up -800 Hz, down +800 Hz', np.allclose(q_up.target_desired_frequency_hz, -800.0, rtol=1e-9, atol=0) and np.allclose(q_dn.target_desired_frequency_hz, 800.0, rtol=1e-9, atol=0), 'P13')
r4c = [stage4(CW, [TS(10.0, v)], [0.0031]) for v in (-1.5, 1.5)]                   # full scale, difference only
qc = [iq.mix_iq(r_, MULT, IDEAL) for r_ in r4c]
fD = [float(-2 * v / (C0 + v) * CW.f0) for v in (-1.5, 1.5)]
print('full-scale CW, v = -1.5 / +1.5 m/s: f_b = %.4f / %.4f Hz; observed by one real branch: %.4f / %.4f Hz' %
      (qc[0].target_desired_frequency_hz[0, 0], qc[1].target_desired_frequency_hz[0, 0],
       qc[0].observed_real_frequency_hz[0, 0], qc[1].observed_real_frequency_hz[0, 0]))
chk2('full-scale CW: approaching f_b = +f_D > 0, receding f_b = f_D < 0; a real branch shows only |f_b|', qc[0].target_desired_frequency_hz[0, 0] > 0 > qc[1].target_desired_frequency_hz[0, 0] and all(abs(q_.target_desired_frequency_hz[0, 0] - f_) <= 1e-6 and q_.observed_real_frequency_hz[0, 0] == abs(q_.target_desired_frequency_hz[0, 0]) for q_, f_ in zip(qc, fD)), 'P9 / P12')
for c_ in checks2[n0:]: print(f'[{c_[1]}] {c_[0]}  ({c_[2]})')
""")

md(r"""
## 17. Gain and phase errors: how large is the image?

* **Question.** How does the image-to-signal ratio depend on the Q-branch amplitude mismatch
  $k=20\log_{10}(1+\varepsilon)$ [dB] and phase mismatch $\phi_e$ [deg]?
* **Prediction.** ISR $=|b|^2/|a|^2$ (exact (3.9) = Richards (3.37)). Small errors: ISR ≈ $\varepsilon^2/4$
  (gain only) and ≈ $\phi_e^2/4$ (phase only), i.e. Richards (3.39) and (3.41) with the −6.02 dB term
  ($20\log_{10}2$). Richards' examples: 0.1 dB → image 44.7 dB below; 1° → 41.2 dB below. Contours as in Richards'
  Fig. 3.19 (−30 dB near 0.55 dB or 3.6°).
* **Axes and units.** (a) phase mismatch [deg] vs amplitude mismatch [dB], contours of ISR [dB]; (b) ISR [dB] vs
  mismatch, exact and small-error approximations.
* **Traces.** (a) computed contours; Richards' two examples as markers. (b) gain only (exact, (3.39)); phase only
  (exact, (3.41)).
* **Assumptions.** Constant, frequency-independent imbalance; single constant-frequency tone with $f_b\ne0$;
  linear (widely-linear) model.
* **Numerical limitations.** None material (closed forms; b evaluated without cancellation, record (3.8)).
* **Valid conclusions.** 0.1 dB or 1° already gives an image ≈ 41–45 dB below the desired line. **Invalid.**
  These numbers describe the laboratory mixer (its imbalance is UNKNOWN); ISR and IRR are not interchangeable
  (IRR = −ISR in dB).
""")

code(r"""
kdb = np.linspace(0.0, 0.6, 121); deg = np.linspace(0.0, 4.0, 161)
ISR = np.array([[iq.image_ratio(iq.gain_error_from_db(k_), math.radians(d_)).image_to_signal_ratio_db
                 if (k_ > 0 or d_ > 0) else -120.0 for d_ in deg] for k_ in kdb])
fig, ax = plt.subplots(1, 3, figsize=(14, 4.4))
cs = ax[0].contour(deg, kdb, ISR, levels=[-50, -45, -40, -35, -30], colors='k', linewidths=0.9, linestyles='solid')
ax[0].clabel(cs, fmt='%d dB', fontsize=8)
ax[0].plot([0.0], [0.1], 'rs', label='Richards: 0.1 dB -> 44.7 dB below'); ax[0].plot([1.0], [0.0], 'bo', label='Richards: 1 deg -> 41.2 dB below')
ax[0].set_xlabel('phase mismatch $\\phi_e$ [deg]'); ax[0].set_ylabel('amplitude mismatch $20\\log_{10}(1+\\varepsilon)$ [dB]')
ax[0].legend(fontsize=8, loc='upper right'); ax[0].set_title('(a) image-to-signal ratio contours (compare Richards Fig. 3.19)', fontsize=9)
x = np.linspace(0.01, 1.0, 100)
ax[1].plot(x, [iq.image_ratio(iq.gain_error_from_db(k_), 0.0).image_to_signal_ratio_db for k_ in x], label='exact (3.9) = (3.38)')
ax[1].plot(x, 20 * np.log10(10 ** (x / 20) - 1) - 6.02, '--', label='Richards (3.39), small-error')
ax[1].set_xlabel('amplitude mismatch k [dB] ($\\phi_e$ = 0)'); ax[1].set_ylabel('ISR [dB]'); ax[1].legend(fontsize=8)
ax[1].set_title('(b) gain error only', fontsize=9)
xd = np.linspace(0.04, 4.0, 100)
ax[2].plot(xd, [iq.image_ratio(0.0, math.radians(d_)).image_to_signal_ratio_db for d_ in xd], label='exact (3.9) = (3.40)')
ax[2].plot(xd, 20 * np.log10(np.radians(xd)) - 6.02, ':', lw=2, label='Richards (3.41), small-error')
ax[2].set_xlabel('phase mismatch $\\phi_e$ [deg] ($\\varepsilon$ = 0)'); ax[2].set_ylabel('ISR [dB]'); ax[2].legend(fontsize=8)
ax[2].set_title('(c) phase error only', fontsize=9)
plt.tight_layout(); plt.show()
for nm, e_, p_ in (('0.1 dB', iq.gain_error_from_db(0.1), 0.0), ('1 deg', 0.0, math.radians(1.0)), ('both', iq.gain_error_from_db(0.1), math.radians(1.0))):
    r_ = iq.image_ratio(e_, p_)
    print(f'{nm:>7s}: ISR = {r_.image_to_signal_ratio_db:8.3f} dB   IRR = {r_.image_rejection_ratio_db:7.3f} dB')
""")

code(r"""
n0 = len(checks2)
r01 = iq.image_ratio(iq.gain_error_from_db(0.1), 0.0); r1d = iq.image_ratio(0.0, math.radians(1.0))
chk2('0.1 dB: exact ISR -44.80 dB, within 0.1 dB of Richards 44.7 dB below', abs(r01.image_to_signal_ratio_db + 44.797) <= 0.001 and abs(r01.image_to_signal_ratio_db + 44.7) <= 0.1, 'C3 / P4')
chk2('1 deg: exact ISR -41.18 dB, within 0.05 dB of Richards 41.2 dB below', abs(r1d.image_to_signal_ratio_db + 41.183) <= 0.001 and abs(r1d.image_to_signal_ratio_db + 41.2) <= 0.05, 'C3 / P4')
eps_ = 0.0116
a_, b_ = (1 + (1 + eps_)) / 2, (1 - (1 + eps_)) / 2                      # (3.6) at phi_e = 0, written here
chk2('gain only: ISR = eps^2/(2+eps)^2 (Richards 3.38)', abs(iq.image_ratio(eps_, 0.0).image_to_signal_ratio / (eps_**2 / (2 + eps_)**2) - 1) <= 1e-12 and abs(abs(b_)**2 / abs(a_)**2 / (eps_**2 / (2 + eps_)**2) - 1) <= 1e-12, 'C3 / P3')
p_ = 0.02
chk2('phase only: ISR = (1 - cos)/(1 + cos) (Richards 3.40)', abs(iq.image_ratio(0.0, p_).image_to_signal_ratio / (2 * math.sin(p_ / 2)**2 / (1 + math.cos(p_))) - 1) <= 1e-9, 'C3 / P3')
chk2('IRR_dB = -ISR_dB; ideal: ISR = 0 (-inf dB), IRR = +inf, image_free', r01.image_rejection_ratio_db == -r01.image_to_signal_ratio_db and iq.image_ratio(0.0, 0.0).image_free and iq.image_ratio(0.0, 0.0).image_to_signal_ratio_db == -math.inf, 'C3 / P3')
chk2('Q discarded (eps = -1): ISR = 0 dB (real channel, Hermitian)', abs(iq.image_ratio(-1.0, 0.0).image_to_signal_ratio_db) <= 1e-12, 'C2 / P3')
chk2('Fig. 3.19 readings: -30 dB at 0.55 dB (phi=0) and 3.6 deg (eps=0)', abs(20 * math.log10(1 + 2 * 10**(-1.5) / (1 - 10**(-1.5))) - 0.55) <= 0.03 and abs(math.degrees(2 * math.atan(10**(-1.5))) - 3.6) <= 0.1, 'P5')
for c_ in checks2[n0:]: print(f'[{c_[1]}] {c_[0]}  ({c_[2]})')
""")

md(r"""
## 18. The image component in the signal

* **Question.** With imbalance, where does the image appear, and does it have the predicted level?
* **Prediction.** For the scaled up-ramp ($f_b=-800$ Hz) and the EXAMPLE imbalance ($k=0.83$ dB, $\phi_e=5°$),
  $z=a z_0+b z_0^*+c$: desired line $|a|gV$ at −800 Hz, image line $|b|gV$ at **+800 Hz** (= $+\Delta f$),
  DC line $|c|$ at 0 Hz; measured image/desired ratio = ISR (≈ −23.8 dB). In the I–Q plane the ideal $z_0$ traces a
  circle; with imbalance $z$ traces an ellipse centred at $c=(\gamma,\kappa)$.
* **Axes and units.** (a) signed frequency [Hz], $|P(f)|$ [V]; (b) $I_{diff}+\gamma$ [V] vs $Q_{diff}+\kappa$ [V].
* **Traces.** (a) line spectrum of $z$ (imbalanced, with offsets) and of $z_0$ (ideal); (b) ideal circle, imbalanced
  ellipse, offset-shifted ellipse.
* **Assumptions.** As section 16; EXAMPLE imbalance and offsets (ASSUMED); difference components only (the sum
  components are present and unfiltered).
* **Numerical limitations.** Lines are exact projections on this window (4 beat periods, 7+ samples per period).
* **Valid conclusions.** The image is a conjugate (mirror-frequency) copy, at the opposite signed frequency, at the
  predicted level. **Invalid.** That the image is "noise", or that it can be removed here (correction is Stage 8).
""")

code(r"""
r4_18 = stage4(SAW_S, [TS(1.0)], t_up, ant=ANT_SA, c=C_S)
q18 = iq.mix_iq(r4_18, MULT, IMB)
q18i = iq.mix_iq(r4_18, MULT, IDEAL)
q18n = iq.mix_iq(r4_18, MULT, iq.IQConfig(gain_error=IMB.gain_error, phase_error_rad=IMB.phase_error_rad))
pZ18 = np.abs(line_spectrum(q18.complex_difference_v, t_up, freqs))
pZ18i = np.abs(line_spectrum(q18i.complex_difference_v, t_up, freqs))
fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
fl_ = 1e-6                                                         # display floor of the log axis (values below: drawn at the floor)
ax[0].stem(freqs - 15, np.maximum(pZ18i, fl_), linefmt='C0-', markerfmt='C0o', basefmt=' ', label='$z_0$ ideal (shifted -15 Hz for display)')
ax[0].stem(freqs + 15, np.maximum(pZ18, fl_), linefmt='C3-', markerfmt='C3s', basefmt=' ', label='$z$ imbalanced, with offsets (+15 Hz)')
ax[0].set_yscale('log'); ax[0].set_ylim(fl_ / 2, 30.0); ax[0].set_xlabel('signed frequency f [Hz]'); ax[0].set_ylabel('|P(f)| [V]')
ax[0].annotate('desired, $f_b$ = -800 Hz', (-800, pZ18[k800(-800)]), fontsize=8); ax[0].annotate('image, +800 Hz', (800, pZ18[k800(800)]), fontsize=8)
ax[0].annotate('DC (offsets)', (0, pZ18[k800(0)]), fontsize=8)
ax[0].legend(fontsize=8); ax[0].set_title('(a) line spectrum of the difference representation (not ADC data)', fontsize=9)
ax[1].plot(q18i.i_difference_v, q18i.q_difference_v, label='ideal $z_0$: circle')
ax[1].plot(q18n.complex_difference_v.real, q18n.complex_difference_v.imag, '--', label='imbalanced, no offsets: ellipse')
ax[1].plot(q18.complex_difference_v.real, q18.complex_difference_v.imag, ':', label='imbalanced + offsets: centre (gamma, kappa)')
ax[1].plot([IMB.dc_offset_i_v], [IMB.dc_offset_q_v], 'k+', ms=12)
ax[1].set_aspect('equal'); ax[1].set_xlabel('$I_{diff}+\\gamma$ [V]'); ax[1].set_ylabel('$Q_{diff}+\\kappa$ [V]'); ax[1].legend(fontsize=7)
ax[1].set_title('(b) I-Q plane (difference components; sum components not shown)', fontsize=9)
plt.tight_layout(); plt.show()
meas = 20 * math.log10(pZ18[k800(800)] / pZ18[k800(-800)])
print('measured image/desired = %.6f dB | module ISR = %.6f dB | |c| = %.4f V, DC line = %.4f V' %
      (meas, q18.image_to_signal_ratio_db, abs(q18.coefficient_c_v), pZ18[k800(0)]))
""")

code(r"""
n0 = len(checks2)
gV18 = q18.voltage_conversion * float(np.abs(r4_18.chain_result.output_voltage_phasor_v[0]))
chk2('desired line |a| gV at f_b = -800 Hz', abs(pZ18[k800(-800)] - abs(q18.coefficient_a) * gV18) <= 1e-9 * gV18, 'C3 / P11')
chk2('image line |b| gV at +800 Hz (opposite signed frequency)', abs(pZ18[k800(800)] - abs(q18.coefficient_b) * gV18) <= 1e-9 * gV18 and np.allclose(q18.target_image_frequency_hz, 800.0, rtol=1e-9, atol=0), 'C3 / P11')
chk2('measured image/desired = ISR (1e-6 dB)', abs(meas - q18.image_to_signal_ratio_db) <= 1e-6, 'C3 / P11')
chk2('DC line = |gamma + j kappa|', abs(pZ18[k800(0)] - abs(complex(IMB.dc_offset_i_v, IMB.dc_offset_q_v))) <= 1e-9 * gV18, 'C5 / P15')
a_t = complex(1 + (1 + IMB.gain_error) * math.cos(IMB.phase_error_rad), -(1 + IMB.gain_error) * math.sin(IMB.phase_error_rad)) / 2
b_t = complex(1 - (1 + IMB.gain_error) * math.cos(IMB.phase_error_rad), -(1 + IMB.gain_error) * math.sin(IMB.phase_error_rad)) / 2
z0_ = q18.ideal_complex_difference_v
chk2('z = a z0 + b conj(z0) + c with a, b written here (Richards 3.34-3.36)', np.all(np.abs(q18.complex_difference_v - (a_t * z0_ + b_t * np.conj(z0_) + complex(IMB.dc_offset_i_v, IMB.dc_offset_q_v))) <= q18.complex_difference_error_bound_v + 2 * q18.i_branch.difference_error_bound_v + 16 * EPS * (np.abs(z0_) + 0.05)), 'C3 / P10')
chk2('ideal: no image line (<= 1e-9 gV)', pZ18i[k800(800)] <= 1e-9 * gV18 and q18i.image_free, 'C1 / P11')
for c_ in checks2[n0:]: print(f'[{c_[1]}] {c_[0]}  ({c_[2]})')
""")

md(r"""
## 19. DC offsets, and why a zero beat cannot be separated from them

* **Question.** What do configured offsets $\gamma,\kappa$ do, and what happens when the target's own difference
  component is also DC (stationary CW)?
* **Prediction.** Offsets add $c=\gamma+j\kappa$: a line at 0 Hz, independent of the target, and they do not change
  $a$, $b$ or the ISR. For a stationary CW target ($\Delta f=0$), $z_0$ is a constant point of radius $gV$ whose angle
  depends on $\theta_{LO}$; with imbalance the points for equally spaced $\theta_{LO}$ lie on an ellipse whose centre
  is exactly $c$. At $\Delta f=0$ the desired, image and DC lines coincide: `target_image_separable` = False.
* **Axes and units.** I [V] vs Q [V] (difference components plus offsets).
* **Traces.** 12 equally spaced $\theta_{LO}$: ideal (circle), imbalanced (ellipse), imbalanced + offsets (shifted).
* **Assumptions.** Stationary scaled CW target at 1 m; EXAMPLE imbalance and offsets (ASSUMED); offsets are
  configured constants at the IF output plane, **not** LO leakage or self-mixing (increment 5.4, not modelled).
* **Numerical limitations.** One instant per $\theta_{LO}$ (the values are constant in time).
* **Valid conclusions.** With one stationary target, an offset and the target's DC term add and cannot be told
  apart from one record. **Invalid.** That the offsets represent the physical leakage of the lab radar; that they can
  be removed here (offset removal is Stage 8).
""")

code(r"""
r4_19 = stage4(CW_S, [TS(1.0)], [0.0203], ant=ANT_S, c=C_S)
ths = np.linspace(-math.pi, math.pi, 12, endpoint=False)
pts = {'ideal': [], 'imb': [], 'imb+off': []}
for th in ths:
    m_ = mx.MixerConfig('multiplier', k_m_per_v=2.0, lo_amplitude_v=0.5, lo_phase_rad=float(th))
    pts['ideal'].append(complex(iq.mix_iq(r4_19, m_, IDEAL).complex_difference_v[0]))
    pts['imb'].append(complex(iq.mix_iq(r4_19, m_, iq.IQConfig(gain_error=IMB.gain_error, phase_error_rad=IMB.phase_error_rad)).complex_difference_v[0]))
    q19 = iq.mix_iq(r4_19, m_, IMB)
    pts['imb+off'].append(complex(q19.complex_difference_v[0]))
pts = {k_: np.array(v_) for k_, v_ in pts.items()}
fig, ax = plt.subplots(figsize=(5.6, 5.6))
for k_, mk in (('ideal', 'o'), ('imb', 's'), ('imb+off', '^')):
    ax.plot(pts[k_].real, pts[k_].imag, mk, label=k_)
ax.plot([0], [0], 'k+', ms=10); ax.plot([IMB.dc_offset_i_v], [IMB.dc_offset_q_v], 'r+', ms=12, label='c = (gamma, kappa)')
ax.set_aspect('equal'); ax.set_xlabel('I [V]'); ax.set_ylabel('Q [V]'); ax.legend(fontsize=8)
ax.set_title('stationary CW: z for 12 LO phases (DC difference + offsets; SCALED)', fontsize=9)
plt.tight_layout(); plt.show()
print('mean of the 12 points: ideal %s, imbalanced %s, with offsets %s' % (np.round(pts['ideal'].mean(), 12),
      np.round(pts['imb'].mean(), 12), np.round(pts['imb+off'].mean(), 12)))
print('target_image_separable:', bool(q19.target_image_separable[0, 0]), '| difference_is_dc:', bool(q19.difference_is_dc[0, 0]))
""")

code(r"""
n0 = len(checks2)
gV19 = q19.voltage_conversion * float(np.abs(r4_19.chain_result.output_voltage_phasor_v[0]))
chk2('ideal points on a circle of radius gV', np.allclose(np.abs(pts['ideal']), gV19, rtol=1e-12, atol=0), 'C1 / P7')
chk2('ellipse centre (mean over equally spaced theta_LO) = 0 without offsets, = c with offsets', abs(pts['imb'].mean()) <= 1e-12 * gV19 and abs(pts['imb+off'].mean() - complex(IMB.dc_offset_i_v, IMB.dc_offset_q_v)) <= 1e-12 * gV19 + 1e-15, 'C5 / P15')
chk2('offsets do not change the ISR', q19.image_to_signal_ratio == iq.image_ratio(IMB.gain_error, IMB.phase_error_rad).image_to_signal_ratio, 'C5 / P15')
chk2('zero beat: image not separable; difference is DC', (not q19.target_image_separable[0, 0]) and bool(q19.difference_is_dc[0, 0]), 'C3 / P13')
chk2('offsets are labelled configured constants, not leakage', 'not lo leakage' in q19.conventions['offsets'].lower(), 'C5')
for c_ in checks2[n0:]: print(f'[{c_[1]}] {c_[0]}  ({c_[2]})')
""")

md(r"""
## 20. Both branches still contain their sum components

* **Question.** Does quadrature remove the sum terms?
* **Prediction.** No. Each branch output = difference + sum + offset. The two sum components have the same
  frequency $f_{TX}+f_{echo}$, amplitudes $\rho g|\tilde v|$ and $(1+\varepsilon)\rho g|\tilde v|$, and the Q sum
  phase leads the I sum phase by $\pi/2+\phi_e$ (the phase error sits in the Q LO; record §3.2). A lowpass filter
  (Stage 6, not modelled) would be needed to remove them.
* **Axes and units.** Time [ms]; voltages [V].
* **Traces.** (a) I-branch total, difference and sum; (b) Q-branch total, difference and sum (EXAMPLE imbalance and
  offsets).
* **Assumptions.** Scaled CW with an approaching target (v = −0.2 m/s at c = 1000 m/s); EXAMPLE imbalance.
* **Numerical limitations.** Sum values only where the grid resolves the sum term and the sum phase is within its
  declared estimate tolerance (both hold here).
* **Valid conclusions.** I/Q is about the difference components' relative phase; the sum terms remain until IF
  filtering. **Invalid.** "The I/Q outputs are baseband signals": they are not, before filtering.
""")

code(r"""
t20 = np.linspace(0.02, 0.026, 2401)
r4_20 = stage4(CW_S, [TS(1.0, -0.2)], t20, ant=ANT_S, c=C_S)
q20 = iq.mix_iq(r4_20, MULT, IMB)
ms = 1e3 * t20
fig, ax = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True)
for k_, (tot, d_, s_, nm) in enumerate(((q20.i_total_v, q20.i_difference_v, q20.i_sum_v, 'I'),
                                        (q20.q_total_v, q20.q_difference_v, q20.q_sum_v, 'Q'))):
    ax[k_].plot(ms, tot, 'k', lw=0.8, label=f'{nm} total (unfiltered, incl. offset)')
    ax[k_].plot(ms, d_, label=f'{nm} difference'); ax[k_].plot(ms, s_, lw=0.6, label=f'{nm} sum (~2 kHz)')
    ax[k_].set_ylabel('V'); ax[k_].legend(fontsize=8, loc='upper right'); ax[k_].set_title(f'{nm} branch (SCALED carrier)', fontsize=9)
ax[1].set_xlabel('t [ms]'); plt.tight_layout(); plt.show()
both = q20.i_sum_phase_defined & q20.q_sum_phase_defined
dph = np.remainder(q20.q_target_sum_phase_rad[0] - q20.i_target_sum_phase_rad[0] - (math.pi / 2 + IMB.phase_error_rad) + math.pi, TWO_PI) - math.pi
print('max |Q sum phase - I sum phase - (pi/2 + phi_e)| over defined instants: %.3e rad' % float(np.max(np.abs(dph[both]))))
""")

code(r"""
n0 = len(checks2)
fin = np.isfinite(q20.i_total_v) & np.isfinite(q20.q_total_v)
sc_ = 16 * EPS * (np.abs(q20.i_difference_v) + np.abs(q20.i_sum_v) + np.abs(q20.q_difference_v) + np.abs(q20.q_sum_v) + 1.0)
chk2('I total = I diff + I sum + gamma; Q total = Q diff + Q sum + kappa', fin.mean() > 0.99 and np.all(np.abs(q20.i_total_v - q20.i_difference_v - q20.i_sum_v - IMB.dc_offset_i_v)[fin] <= sc_[fin]) and np.all(np.abs(q20.q_total_v - q20.q_difference_v - q20.q_sum_v - IMB.dc_offset_q_v)[fin] <= sc_[fin]), 'C4 / P15')
av20 = np.abs(np.asarray(r4_20.chain_result.output_voltage_phasor_v))
chk2('sum amplitudes rho g|v~| and (1+eps) rho g|v~|', np.allclose(q20.i_sum_amplitude_v, 0.5 * av20, rtol=8 * EPS, atol=0) and np.allclose(q20.q_sum_amplitude_v, (1 + IMB.gain_error) * 0.5 * av20, rtol=16 * EPS, atol=0), 'C4 / P17')
tol20 = q20.i_sum_phase_error_estimate_rad + q20.q_sum_phase_error_estimate_rad + 16 * EPS * TWO_PI
chk2('Q sum phase - I sum phase = pi/2 + phi_e (phase error in the Q LO)', np.any(both) and np.all(np.abs(dph[both]) <= tol20[both]), 'C3 / P17')
chk2('both sum components non-zero (no filter)', np.nanmax(np.abs(q20.i_sum_v)) > 0.5 * np.nanmax(q20.i_sum_amplitude_v) and np.nanmax(np.abs(q20.q_sum_v)) > 0.5 * np.nanmax(q20.q_sum_amplitude_v), 'C4')
chk2('scope: not filtered, no noise, no correction', all(s_ in q20.scope.lower() for s_ in ('not filtered', 'no noise', 'no correction')), 'P24')
for c_ in checks2[n0:]: print(f'[{c_[1]}] {c_[0]}  ({c_[2]})')
""")

md(r"""
## 21. Triangle up/down ramps with I/Q: signed beats with motion

* **Question.** For a moving target, what signed beats do the up and down ramps of a triangle give, and what does
  one real branch show?
* **Prediction.** $f_b=-\Delta f$: up-ramp $-|S|\tau+f_D$, down-ramp $+|S|\tau+f_D$ (approaching: $f_D>0$). One real
  branch shows only $|\Delta f|$ on each ramp, so $|S|\tau\pm f_D$ cannot be assigned to a ramp sign without I/Q
  (or without knowing which ramp is which). With imbalance each line has an image at the opposite signed frequency.
* **Axes and units.** Table: ramp, $f_b$ [Hz], image frequency [Hz], $|\Delta f|$ [Hz].
* **Assumptions.** Scaled triangle, target at 1 m approaching at 2 m/s (c = 1000 m/s); difference components only
  (sum components present and unfiltered).
* **Valid conclusions.** Signed beats per ramp are available in the complex representation of two branches.
  **Invalid.** Range or velocity estimation (Stage 8).
""")

code(r"""
Tc = TRI_S.cfg.Tc
t21 = np.array([2 * TRI_S.T_rep + 5.0e-3, 2 * TRI_S.T_rep + Tc + 5.0e-3])
r4_21 = stage4(TRI_S, [TS(1.0, -2.0)], t21, ant=ANT_S, c=C_S)
q21 = iq.mix_iq(r4_21, MULT, IMB)
tau21 = np.asarray(r4_21.stage3.delays_s)[0]; S21 = abs(TRI_S.cfg.slope); fD21 = q21.i_branch.doppler_frequency_hz[0]
print(f"{'ramp':>6s} {'f_b [Hz]':>12s} {'-|S|tau+f_D / +|S|tau+f_D':>26s} {'image [Hz]':>12s} {'|Delta f| [Hz]':>15s}")
for j, nm in enumerate(('up', 'down')):
    pred = (-1 if j == 0 else 1) * S21 * tau21[j] + fD21[j]
    print(f'{nm:>6s} {q21.target_desired_frequency_hz[0, j]:12.4f} {pred:26.4f} {q21.target_image_frequency_hz[0, j]:12.4f} {q21.observed_real_frequency_hz[0, j]:15.4f}')
""")

code(r"""
n0 = len(checks2)
pred_up = -S21 * tau21[0] + fD21[0]; pred_dn = S21 * tau21[1] + fD21[1]
chk2('triangle up: f_b = -|S| tau + f_D; down: +|S| tau + f_D (signs differ)', abs(q21.target_desired_frequency_hz[0, 0] - pred_up) <= 1e-6 * S21 * tau21[0] and abs(q21.target_desired_frequency_hz[0, 1] - pred_dn) <= 1e-6 * S21 * tau21[1] and q21.target_desired_frequency_hz[0, 0] < 0 < q21.target_desired_frequency_hz[0, 1], 'C2 / P13')
chk2('approaching: f_D > 0', np.all(fD21 > 0), 'P9')
chk2('image frequency = -f_b on both ramps', np.array_equal(q21.target_image_frequency_hz, -q21.target_desired_frequency_hz), 'P13')
for c_ in checks2[n0:]: print(f'[{c_[1]}] {c_[0]}  ({c_[2]})')
""")

md(r"""
## 22. Numerical validity of the I/Q outputs

1. **RF-scale outputs on a beat-rate grid.** As in Part 1, both branch sum and total outputs are refused (NaN) when
   the instants do not resolve the ≈ 4.3–5.3 GHz sum terms; the difference components, $z$, the desired/image/DC
   components and the descriptors remain available.
2. **Sum phase of each branch.** Defined only where its rounding **estimate** (5.1 $3e_\varphi$, plus the formation
   of $\theta_Q$ for Q) is below the declared tolerance; NaN beyond. This is an empirically conservative estimate,
   **not** a proof of phase accuracy.
3. **Full-scale line projections.** At 2.1475 GHz the accepted Stage 3 phase-lag rounding (≈ 1e-8 rad here) leaks
   ≈ 1e-9 of the desired line into other frequency bins; the module's own bound there is ≈ 2e-6 $gV$ (record
   §10.3, PRC-3). This floor is numerical, not an image: it is present with ideal quadrature too.
""")

code(r"""
t22 = 0.0103 + np.arange(200) / 50e3
q22 = iq.mix_iq(stage4(SAW, [TS(5.0)], t22), MULT, IMB)
print('beat-rate grid (50 kS/s): total_output_evaluated =', q22.total_output_evaluated)
print('  finite I/Q totals:', int(np.isfinite(q22.i_total_v).sum()), int(np.isfinite(q22.q_total_v).sum()),
      '| finite I/Q differences:', int(np.isfinite(q22.i_difference_v).sum()), int(np.isfinite(q22.q_difference_v).sum()))
t22b = np.array([1.0e-3, 1.0, 1.0e2, 1.0e4])
q22b = iq.mix_iq(stage4(CW, [TS(3.0)], t22b), MULT, IMB)
print(f"{'t [s]':>10s} {'I estimate':>12s} {'Q estimate':>12s} {'I def':>6s} {'Q def':>6s}")
for j, tj in enumerate(t22b):
    print(f'{tj:10.3g} {float(q22b.i_sum_phase_error_estimate_rad[j]):12.3e} {float(q22b.q_sum_phase_error_estimate_rad[j]):12.3e} '
          f'{str(bool(q22b.i_sum_phase_defined[j])):>6s} {str(bool(q22b.q_sum_phase_defined[j])):>6s}')
R_ = 10.0; S_f = SAW.cfg.B / SAW.cfg.Tc; fbf = -S_f * 2 * R_ / C0
t22c = 2 * SAW.T_rep + 1e-3 + np.arange(56) / (7 * abs(fbf))
ANT_FA = rx.ReceiveAntennaConfig(10.0, 2.4e9, 'constant_aperture')
q22c = iq.mix_iq(stage4(SAW, [TS(R_)], t22c, ant=ANT_FA), MULT, IDEAL)
gVf = q22c.voltage_conversion * float(np.abs(q22c.stage4.chain_result.output_voltage_phasor_v[0]))
leak = abs(line_spectrum(q22c.complex_difference_v, t22c, [-fbf])[0]) / gVf
print('full scale, ideal I/Q: |P(-f_b)| / gV = %.2e (numerical floor), module bound max e_z / gV = %.2e' %
      (leak, float(np.max(q22c.complex_difference_error_bound_v)) / gVf))
""")

code(r"""
n0 = len(checks2)
chk2('beat-rate grid: I/Q sums and totals refused (NaN), differences and z available', (not q22.total_output_evaluated) and np.all(np.isnan(q22.i_total_v)) and np.all(np.isnan(q22.q_total_v)) and np.all(np.isnan(q22.q_sum_v)) and np.all(np.isfinite(q22.complex_difference_v)), 'C4 / P18')
chk2('sum phase defined at small t, NaN at 1e4 s, both branches', bool(q22b.i_sum_phase_defined[0]) and bool(q22b.q_sum_phase_defined[0]) and not q22b.i_sum_phase_defined[-1] and not q22b.q_sum_phase_defined[-1] and np.isnan(q22b.q_target_sum_phase_rad[0, -1]), 'P19')
chk2('sum-phase values labelled estimate, difference bounds labelled bound', q22b.kinds['q_sum_phase_error_estimate_rad'] == 'estimate' and q22b.kinds['q_total_error_bound_v'] == 'estimate' and q22b.kinds['q_difference_error_bound_v'] == 'bound', 'B4')
chk2('full-scale numerical leakage below the module bound (PRC-3)', leak * gVf <= float(np.max(q22c.complex_difference_error_bound_v)) and leak < 1e-7, 'P11 / PRC-3')
for c_ in checks2[n0:]: print(f'[{c_[1]}] {c_[0]}  ({c_[2]})')
""")

md(r"""
## 23. Check block (Part 2)
""")

code(r"""
for c_ in checks2: print(f'[{c_[1]}] {c_[0]}  ({c_[2]})')
print(len(checks2), 'checks (Part 2)')
print('ALL PASS' if all(c_[1] == 'PASS' for c_ in checks2) else 'SOME CHECKS FAILED')
""")

md(r"""
## 24. Part 2 summary: what quadrature mixing establishes here, and what it does not

| Topic | Status (SYNTHETIC) |
|---|---|
| Two physical real branches; $LO_Q$ leads $LO_I$ by 90° (+ $\phi_e$) | implemented (5.2); both checked against direct products |
| $I_{diff}+jQ_{diff}=g e^{-j\theta_{LO}}\tilde v$; signed beat $f_b=-\Delta f$ | DERIVED and checked; one real branch shows $\lvert\Delta f\rvert$ only |
| Imbalance: $z=a z_0+b z_0^*+c$; ISR $=\lvert b\rvert^2/\lvert a\rvert^2$ = Richards $P_r$; IRR $=1/$ISR | implemented; Richards' 0.1 dB and 1° examples reproduced |
| DC offsets $\gamma,\kappa$ (configured, at the IF output plane) | implemented; not leakage (5.4); not removed |
| Sum terms of both branches | kept, unfiltered; Q sum phase = I sum phase + $\pi/2+\phi_e$ |
| **Not in 5.2** | filtering, IF gain, sampling/ADC, FFT, estimation, detection, noise/SNR, RX/LO delays (5.3), leakage (5.4), imbalance/offset correction (Stage 8) |

**Invalid inferences from Part 2.** No spectrum here is an ADC or measured spectrum. The imbalance and offsets are
EXAMPLE values; the laboratory mixer (one channel or I/Q) is UNKNOWN. Nothing here establishes detectability,
range or velocity accuracy. Each branch uses the full 5.1 conversion $g$ (PROJECT ASSUMPTION): the I/Q pair then
delivers $[1+(1+\varepsilon)^2]G_c$, i.e. 3.01 dB more difference power than one 5.1 mixer with the same
configuration when $\varepsilon=0$; splitting the RF input passively between two such mixers would correspond to
$g/\sqrt2$ per branch, so no single-channel vs
I/Q SNR comparison follows from this notebook. `target_image_separable` is a necessary condition ($\Delta f\neq0$),
not a guarantee that the two lines can be resolved in a finite observation. For a phase-modulated near-zero beat
(CW respiration) the image of $+kf_r$ falls on $-kf_r$, so ISR is not an observable two-line ratio there; the
imbalance appears as the ellipse of section 18. Historical note: when Part 2 was written, increments 5.3–5.6 were
not authorized; 5.3 and 5.4 were later authorized and are Parts 3 and 4 below. Executed locally; Colab execution is pending
researcher confirmation.
""")

# ##################################################################################################### PART 3 (5.3)
md(r"""
---

# NB-C1 Part 3: exact receiver-path and LO-path delays (increment 5.3)

**What changes from Parts 1–2.** Parts 1–2 assumed that the received wave reaches the mixer RF port, and the
TX-derived LO reaches the mixer LO port, **without delay**. Real hardware has cables, filters and couplers on both
paths. Part 3 adds two **constant, non-dispersive, lossless** delays and states the reference planes:

| Delay | From | To | Applied to |
|---|---|---|---|
| propagation $\tau_i(t)$ | antenna port (TX phase reference) | target and back to the antenna port | Stage 3 (unchanged) |
| receiver path $\tau_{rx}$ | antenna-port plane (Stage 4 output) | mixer RF input | **5.3** |
| LO path $\tau_{lo}$ | TX phase reference (Stage 2) | mixer LO input | **5.3** |

Both delays shift **time arguments**, not only a phasor (record `docs/reviews/5.3_delay_validation.md`, §2):

$$v_{RF,mix}(t)=v_{out,4}(t-\tau_{rx}),\qquad v_{LO}(t)=A_{LO}\cos(\varphi_{TX}(t-\tau_{lo})+\theta_{LO})$$

$$z_{del}(t)=z_0(t-\tau_{rx})\,e^{-j\Delta(t)},\qquad \Delta(t)=\varphi_{TX}(t-\tau_{lo})-\varphi_{TX}(t-\tau_{rx})$$

where $z_0$ is the accepted Part 1 difference envelope (evaluated by Stage 4 at the retarded instant: retarded
range, amplitude and masks). For a stationary target inside one linear segment of slope $S$ (record (2.9)–(2.10)):

$$f_{b,i}=-S\,D_i,\qquad D_i=\tau_i+\tau_{rx}-\tau_{lo}\quad\text{(differential delay)}.$$

**Questions of Part 3:**
1. Where do the delays act, and what is the beat with them? (section 26)
2. Beat versus differential delay at full scale; $\tau_{rx}$ and $\tau_{lo}$ have opposite signs. (section 27)
3. Equal delays: the record is translated, the beat is unchanged. (section 28)
4. RX versus LO delay and the beat sign: what one real channel and $I+jQ$ see. (section 29)
5. Resets and turnarounds move with the delays. (section 30)
6. SFCW step boundaries. (section 31)
7. Why "rotate by $2\pi f\tau_{rx}$" is wrong. (section 32)
8. Several targets: every line moves by the same hardware amount. (section 33)
9. Full-scale numerical validity. (section 34)

**Observability (record §3.2).** Only $D_i$ is visible in the beat. A delay common to both paths only translates the
record in time. Target delay and hardware delay **cannot be separated** without calibration: the beat measures
$\tau_i+\tau_{rx}-\tau_{lo}$, not the range. **Every delay below is an EXAMPLE value**; the laboratory delays are
UNKNOWN.

**What Part 3 does NOT show.** No filter (the sum component is still present in every total output), no IF gain, no
sampling or ADC, no FFT, no range estimation or delay calibration, no noise, no leakage or feedthrough (5.4), no I/Q
differential delay, no dispersive line. **The difference component is never the complete unfiltered IF output.**
Every number is **SYNTHETIC**. Executed **locally**; Colab execution is **not** confirmed by the researcher.
""")

code(r"""
from fmcwsim import mixer_delay as mdl
checks3 = []
def chk3(name, ok, ref):
    checks3.append((name, 'PASS' if bool(ok) else 'FAIL', ref))

def cfg4(w, targets, ant=ANT_S, **kw3):
    return s4.Stage4Config(stage3=s3.Stage3Config(w, TXC, ANT, A_IN, tuple(targets), **kw3), antenna=ant, chain=CHAIN,
                           noise=None)

S_S = 4.0e5                                                       # scaled slope 4 kHz / 10 ms [Hz/s]
def f_saw(t, f0=1.0e3, S=S_S, Tc=10e-3):                          # closed-form sawtooth frequency (oracle, not the module)
    return f0 + S * np.mod(t, Tc)
def f_step(t, f0=1.0e3, df=500.0, Ts=2.5e-3, Trep=20e-3):        # closed-form SFCW step frequency (oracle)
    return f0 + df * np.floor(np.mod(t, Trep) / Ts)
def wrap(x):
    return np.remainder(x + math.pi, TWO_PI) - math.pi
CFG1 = cfg4(SAW_R, [TS(1.0)], c=C_S)                              # scaled sawtooth, one stationary target, tau = 2 ms
print('EXAMPLE delays only; laboratory delays UNKNOWN. Module scope:', mdl.SCOPE[:80], '...')
""")

md(r"""
## 26. Where the delays act: three frequencies at the mixer

* **Question.** With $\tau_{rx}=1$ ms and $\tau_{lo}=0.5$ ms, which frequencies meet at the mixer, and what beat
  results?
* **Prediction.** The LO port sees $f(t-\tau_{lo})$ and the RF port sees $f_{echo}(t-\tau_{rx})=f(t-\tau_{rx}-\tau)$
  with $\tau=2$ ms. Then $\Delta f=f(t-\tau_{lo})-f(t-\tau_{rx}-\tau)=S D$ with $D=2.5$ ms, i.e. **1000 Hz** in
  steady state (800 Hz without delays). Transition intervals last $D$ after each LO reset.
* **Axes and units.** Time [ms]; frequency [Hz] (EDUCATIONALLY SCALED carrier 1–5 kHz, $c=1000$ m/s).
* **Traces.** (a) $f_{TX}(t)$, $f_{LO}(t)$, $f_{RF}(t)$ from the closed form; (b) the module's signed $\Delta f$ and
  the closed form, transition intervals shaded.
* **Assumptions.** Stationary target, sawtooth without idle, ideal multiplier (EXAMPLE), constant delays.
* **Numerical limitations.** Instants within a rounding margin of a boundary are NaN (none on this offset grid).
* **Valid conclusions.** The delays move the LO and RF frequency laws in time; the beat follows $D$, not $\tau$.
  **Invalid.** Reading 1000 Hz as a range of 1.25 m: the beat measures $D$, which includes hardware delay.
""")

code(r"""
t26 = 4.0001e-3 + np.arange(12000) * 2.5e-6
D26 = mdl.DelayConfig(rx_delay_s=1.0e-3, lo_delay_s=0.5e-3)
r26 = mdl.mix_real_delayed(CFG1, t26, MULT, D26)
fTX, fLO, fRF = f_saw(t26), f_saw(t26 - 0.5e-3), f_saw(t26 - 1.0e-3 - 2.0e-3)
df26 = np.asarray(r26.frequency_difference_hz)[0]; tr26 = np.asarray(r26.in_transition)[0]
fig, ax = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True)
ax[0].plot(1e3 * t26, fTX, lw=1, label='$f_{TX}(t)$ (TX phase reference)')
ax[0].plot(1e3 * t26, fLO, '--', label='$f_{LO}(t)=f(t-\\tau_{lo})$ at the LO port')
ax[0].plot(1e3 * t26, fRF, ':', lw=2, label='$f_{RF}(t)=f(t-\\tau_{rx}-\\tau)$ at the RF port')
ax[0].set_ylabel('Hz'); ax[0].legend(fontsize=8, loc='upper right'); ax[0].set_title('(a) frequencies at the mixer ports (SCALED)')
ax[1].plot(1e3 * t26, df26, label='module $\\Delta f$ (signed)'); ax[1].plot(1e3 * t26[::40], (fLO - fRF)[::40], '.', ms=3, label='closed form $f_{LO}-f_{RF}$')
shade(ax[1], t26, tr26); ax[1].set_xlabel('t [ms]'); ax[1].set_ylabel('Hz'); ax[1].legend(fontsize=8, loc='lower right')
ax[1].set_title('(b) frequency difference; shaded: transition (LO and RF in different chirps)')
plt.tight_layout(); plt.show()
""")

code(r"""
n0 = len(checks3)
ok = np.isfinite(df26)
chk3('Delta f = f(t - tau_lo) - f(t - tau_rx - tau) (closed form, all finite instants)', ok.mean() > 0.99 and np.all(np.abs(df26[ok] - (fLO - fRF)[ok]) <= 1e-6 * 5e3), 'P5 / (2.15)')
chk3('steady state Delta f = S D = 1000 Hz, D = 2.5 ms', np.allclose(df26[ok & ~tr26], 1000.0, rtol=1e-9, atol=0) and abs(float(np.asarray(r26.differential_delay_s)[0, 0]) - 2.5e-3) < 1e-15, 'P5 / (2.10)')
chk3('transition fraction = D / T_rep = 0.25 (+- 2 grid steps per chirp)', abs(tr26.mean() - 0.25) <= 2 * 2.5e-6 / 10e-3, 'P14 / 3.3')
for c_ in checks3[n0:]: print(f'[{c_[1]}] {c_[0]}  ({c_[2]})')
""")

md(r"""
## 27. Beat versus differential delay at full scale

* **Question.** For the full-scale lab-like sawtooth ($S=505$ MHz / 20 ms $=2.525\times10^{10}$ Hz/s) and a target
  at 1.5 m ($\tau\approx10.007$ ns), how does the beat change with $\tau_{rx}$ and with $\tau_{lo}$ (0–20 ns)?
* **Prediction.** $f_b=-S(\tau+\tau_{rx}-\tau_{lo})$: both sweeps fall on **one** line in $D$. $\tau_{rx}$ moves
  $D$ up (5 ns of receive cable adds 126 Hz to $|f_b|$); $\tau_{lo}$ moves it down, and for $\tau_{lo}>\tau$ the
  beat **changes sign**.
* **Axes and units.** Differential delay $D$ [ns]; signed beat $f_b$ [Hz] (complex convention).
* **Assumptions.** Stationary target; mid-chirp instant ($t=5$ ms) far from the reset; EXAMPLE delays.
* **Numerical limitations.** Full-scale carrier: only the beat descriptor at one instant is used; no RF waveform is
  drawn.
* **Valid conclusions.** One equation covers range and hardware delay; a 1 ns cable change shifts the beat by 25 Hz.
  **Invalid.** That the target range can be read from the beat without knowing $\tau_{rx}-\tau_{lo}$.
""")

code(r"""
S_F = SAW.cfg.B / SAW.cfg.Tc
CFG27 = cfg4(SAW, [TS(1.5)], ant=ANT_F)
tau27 = 2 * 1.5 / C0
t27 = np.array([5.0001e-3])
Ds = np.linspace(0.0, 20e-9, 21)
fb_rx = np.array([np.asarray(mdl.mix_real_delayed(CFG27, t27, MULT, mdl.DelayConfig(rx_delay_s=d)).beat_frequency_hz)[0, 0] for d in Ds])
fb_lo = np.array([np.asarray(mdl.mix_real_delayed(CFG27, t27, MULT, mdl.DelayConfig(lo_delay_s=d)).beat_frequency_hz)[0, 0] for d in Ds])
D_rx, D_lo = tau27 + Ds, tau27 - Ds
DD = np.linspace(-12e-9, 32e-9, 2)
plt.figure(figsize=(8, 4.5))
plt.plot(1e9 * DD, -S_F * DD, 'k-', lw=0.8, label='$f_b=-S D$ (record (2.10))')
plt.plot(1e9 * D_rx, fb_rx, 'o', label='$\\tau_{rx}$ = 0…20 ns, $\\tau_{lo}$ = 0')
plt.plot(1e9 * D_lo, fb_lo, 's', mfc='none', label='$\\tau_{lo}$ = 0…20 ns, $\\tau_{rx}$ = 0')
plt.axhline(0, color='gray', lw=0.5); plt.axvline(1e9 * tau27, color='gray', ls=':', lw=0.8)
plt.xlabel('differential delay D = tau + tau_rx - tau_lo [ns]'); plt.ylabel('signed beat f_b [Hz]')
plt.title('Full-scale sawtooth, target 1.5 m (dotted: no hardware delay)'); plt.legend(fontsize=8); plt.show()
print('5 ns receive cable: f_b changes by %.1f Hz' % (fb_rx[5] - fb_rx[0]))
""")

code(r"""
n0 = len(checks3)
chk3('full scale: f_b = -S (tau + tau_rx) for the tau_rx sweep', np.all(np.abs(fb_rx + S_F * D_rx) <= 1e-6 * np.abs(S_F * D_rx) + 1e-3), 'P5 / P9 / (2.10)')
chk3('full scale: f_b = -S (tau - tau_lo) for the tau_lo sweep', np.all(np.abs(fb_lo + S_F * D_lo) <= 1e-6 * np.abs(S_F * D_lo) + 1e-3), 'P5 / P10 / (2.10)')
chk3('beat sign flips for tau_lo > tau (D < 0)', np.all(np.sign(fb_lo[D_lo < -1e-12]) > 0) and np.all(np.sign(fb_lo[D_lo > 1e-12]) < 0), 'P10')
for c_ in checks3[n0:]: print(f'[{c_[1]}] {c_[0]}  ({c_[2]})')
""")

md(r"""
## 28. Equal delays: a translated record, an unchanged beat

* **Question.** If both paths have the same delay $\delta=1.3$ ms, what changes at the mixer output?
* **Prediction.** $\Delta(t)=0$ and $D=\tau$: the complete output at $t$ equals the zero-delay output at
  $t-\delta$ (record (3.1)). The beat is unchanged (800 Hz); the record only starts later. The delayed module may mark
  **more** instants uncertain than the zero-delay one (the masks satisfy an inclusion, not an equality).
* **Axes and units.** Time [ms]; voltage [V] across $R_{IF}$ (scaled levels, not physical).
* **Traces.** (a) difference component: zero delay at $t$, delayed at $t$ (shifted by 1.3 ms); (b) complete
  unfiltered total output (difference + sum) with $\delta$ and the zero-delay total evaluated at $t-\delta$.
* **Assumptions.** EDUCATIONALLY SCALED; stationary target; EXAMPLE delays.
* **Numerical limitations.** Comparison only where neither result is masked.
* **Valid conclusions.** A common delay is a time translation, invisible in the beat. **Invalid.** That an equal
  delay on both paths can be detected or calibrated from the beat.
""")

code(r"""
t28 = 4.0001e-3 + np.arange(4000) * 2.5e-6
dl = 1.3e-3
r28 = mdl.mix_real_delayed(CFG1, t28, MULT, mdl.DelayConfig(dl, dl))
r28_sh = mx.mix_real(s4.simulate(CFG1, t28 - dl), MULT)      # zero-delay output at t - delta (accepted 5.1)
r28_0 = mx.mix_real(s4.simulate(CFG1, t28), MULT)            # zero-delay output at t
ms = 1e3 * t28
fig, ax = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True)
ax[0].plot(ms, r28_0.difference_v, '--', lw=1, label='zero delay, at t')
ax[0].plot(ms, r28.difference_v, label='$\\tau_{rx}=\\tau_{lo}=1.3$ ms, at t')
ax[0].set_ylabel('V'); ax[0].legend(fontsize=8, loc='upper right'); ax[0].set_title('(a) difference component only (sum component present, not drawn here)')
ax[1].plot(ms, r28.total_v, lw=0.8, label='complete output with delays (unfiltered: difference + sum)')
ax[1].plot(ms[::5], np.asarray(r28_sh.total_v)[::5], '.', ms=2.5, label='zero-delay complete output at $t-\\delta$')
ax[1].set_xlim(6.0, 8.0); ax[1].set_xlabel('t [ms]'); ax[1].set_ylabel('V'); ax[1].legend(fontsize=8, loc='upper right')
ax[1].set_title('(b) complete output: a time translation by delta')
plt.tight_layout(); plt.show()
""")

code(r"""
n0 = len(checks3)
ok = ~np.asarray(r28.uncertain) & np.isfinite(r28.total_v) & np.isfinite(r28_sh.total_v)
chk3('equal delays: complete output(t) = zero-delay output(t - delta) within bounds', ok.mean() > 0.99 and np.all(np.abs(np.asarray(r28.total_v)[ok] - np.asarray(r28_sh.total_v)[ok]) <= (np.asarray(r28.total_error_bound_v) + np.asarray(r28_sh.total_error_bound_v))[ok]), 'P8 / (3.1)')
chk3('equal delays: Delta = 0 exactly and beat unchanged (800 Hz)', np.all(np.asarray(r28.hardware_phase_rad)[ok] == 0.0) and np.allclose(np.asarray(r28.frequency_difference_hz)[0][ok], np.asarray(r28_sh.frequency_difference_hz)[0][ok], rtol=0, atol=0), 'P8 / 3.2')
chk3('mask inclusion: delayed uncertain contains zero-delay uncertain at t - delta', np.all(np.asarray(r28.uncertain) >= np.asarray(r28_sh.uncertain)) and r28.record_time_shift_s == dl, '3.1 / A7')
for c_ in checks3[n0:]: print(f'[{c_[1]}] {c_[0]}  ({c_[2]})')
""")

md(r"""
## 29. RX delay versus LO delay, and the beat sign

* **Question.** Three EXAMPLE settings: $\tau_{lo}=1$ ms ($D=+1$ ms), $\tau_{lo}=3$ ms ($D=-1$ ms) and
  $\tau_{rx}=1$ ms ($D=+3$ ms). What do a single real channel and an ideal quadrature pair (Part 2) observe?
* **Prediction.** $f_b=-SD$: −400 Hz, **+400 Hz**, −1200 Hz. One real channel sees $|f_b|$ only, so the first two
  cases are indistinguishable there. $z=I_{diff}+jQ_{diff}$ shows a single line at the signed $f_b$.
* **Axes and units.** (a) time [ms], I-branch difference component [V]; (b) frequency [Hz], magnitude of the
  numerically evaluated projection $P(f)$ of $z$ over 5 ms (an integer number of periods) — not an FFT of ADC data.
* **Assumptions.** Ideal quadrature, both LO branches delayed by the same $\tau_{lo}$ (no I/Q differential delay).
* **Numerical limitations.** Window inside one chirp for all three cases ($x\in[4,9)$ ms). The echo amplitude
  varies along the chirp (EXAMPLE constant-gain receive antenna: voltage $\propto 1/f_{echo}$), so each line is
  slightly spread; the small values at $-f_b$ (a few %) are that spread, not an image (the quadrature is ideal).
* **Valid conclusions.** An LO delay larger than $\tau_{rx}+\tau$ reverses the beat sign; only I/Q shows it.
  **Invalid.** That a negative $D$ means a "negative range".
""")

code(r"""
t29 = 4.0001e-3 + np.arange(2000) * 2.5e-6
cases29 = [('$\\tau_{lo}$ = 1 ms (D = +1 ms)', mdl.DelayConfig(0.0, 1e-3), -400.0),
           ('$\\tau_{lo}$ = 3 ms (D = -1 ms)', mdl.DelayConfig(0.0, 3e-3), 400.0),
           ('$\\tau_{rx}$ = 1 ms (D = +3 ms)', mdl.DelayConfig(1e-3, 0.0), -1200.0)]
q29 = [mdl.mix_iq_delayed(CFG1, t29, MULT, IDEAL, d_) for _, d_, _ in cases29]
fgrid = np.arange(-1600.0, 1601.0, 25.0)
fig, ax = plt.subplots(2, 1, figsize=(10, 7))
for (lab, _, fp), q in zip(cases29, q29):
    ax[0].plot(1e3 * t29, q.i_difference_v, lw=1, label=lab)
    ax[1].plot(fgrid, np.abs(line_spectrum(q.complex_difference_v, t29, fgrid)), label=lab + ', predicted $f_b$ = %+.0f Hz' % fp)
ax[0].set_xlim(4.0, 6.5); ax[0].set_xlabel('t [ms]'); ax[0].set_ylabel('V'); ax[0].legend(fontsize=8, loc='upper right')
ax[0].set_title('(a) one real channel (I-branch difference component): the first two cases have the same frequency')
ax[1].set_xlabel('f [Hz]'); ax[1].set_ylabel('|P(f)| [V]'); ax[1].legend(fontsize=8)
ax[1].set_title('(b) projection of z = I_diff + j Q_diff (numerical representation, not an ADC spectrum)')
plt.tight_layout(); plt.show()
""")

code(r"""
n0 = len(checks3)
fd = [float(np.nanmedian(np.asarray(q.target_desired_frequency_hz)[0])) for q in q29]
chk3('signed beats -400, +400, -1200 Hz (f_b = -S D)', all(abs(a_ - p_) <= 1e-6 * abs(p_) for a_, (_, _, p_) in zip(fd, cases29)), 'P9 / P10')
o29 = [float(np.nanmedian(np.asarray(q.observed_real_frequency_hz)[0])) for q in q29]
chk3('one real channel: tau_lo = 1 ms and 3 ms both give |f| = 400 Hz', abs(o29[0] - 400.0) < 1e-6 and abs(o29[1] - 400.0) < 1e-6, 'C2 (5.2) / P10')
pk = [(abs(line_spectrum(q.complex_difference_v, t29, [p_])[0]), abs(line_spectrum(q.complex_difference_v, t29, [-p_])[0])) for q, (_, _, p_) in zip(q29, cases29)]
print('|P(-f_b)| / |P(f_b)| =', [round(b_ / a_, 4) for a_, b_ in pk], '(spread of the amplitude-modulated line, not an image)')
chk3('z: dominant line at the signed f_b; |P(-f_b)| < 5 % of |P(f_b)|', all(b_ < 0.05 * a_ for a_, b_ in pk), 'P10 / C2')
chk3('RX delay increases |f_b|, LO delay decreases it', abs(fd[2]) > 800.0 > abs(fd[0]), 'P9')
for c_ in checks3[n0:]: print(f'[{c_[1]}] {c_[0]}  ({c_[2]})')
""")

md(r"""
## 30. Resets and turnarounds move with the delays

* **Question.** Where are the transition intervals with $\tau_{rx}=1.5$ ms and $\tau_{lo}=0.5$ ms ($D=3$ ms instead
  of $\tau=2$ ms), for the sawtooth and for the triangle?
* **Prediction.** A transition starts when the **LO** crosses a boundary ($t-\tau_{lo}$ = reset or turnaround) and
  ends when the **RF** crosses it ($t-\tau_{rx}-\tau$); it lasts $D$ (for $D>0$ the LO crosses first). Fraction of
  time in transition: $D/10$ ms, i.e. 0.2 → 0.3 for both waveforms. Steady state: sawtooth $\Delta f=+SD$; triangle
  $\pm SD$ on the up/down ramps.
* **Axes and units.** Time [ms]; signed $\Delta f$ [Hz]; shaded = `in_transition` (orange).
* **Assumptions.** Stationary target; EXAMPLE delays; EDUCATIONALLY SCALED.
* **Numerical limitations.** Interval edges known to ± 1 grid step (2.5 µs).
* **Valid conclusions.** Delays shift and widen the intervals in which LO and RF belong to different chirps or ramps.
  **Invalid.** That a transition interval is a hardware fault; it is part of the ideal model.
""")

code(r"""
t30 = 10.0001e-3 + np.arange(16000) * 2.5e-6                       # 40 ms: 4 sawtooth periods, 2 triangle periods
D30 = mdl.DelayConfig(1.5e-3, 0.5e-3)
res30 = {}
for nm, w_ in (('sawtooth', SAW_R), ('triangle', TRI_S)):
    c_ = cfg4(w_, [TS(1.0)], c=C_S)
    res30[nm] = (mdl.mix_real_delayed(c_, t30, MULT, mdl.DelayConfig()), mdl.mix_real_delayed(c_, t30, MULT, D30))
fig, ax = plt.subplots(4, 1, figsize=(10, 10), sharex=True)
k_ = 0
for nm in ('sawtooth', 'triangle'):
    for lab, r_ in zip(('no hardware delay (D = 2 ms)', 'tau_rx = 1.5 ms, tau_lo = 0.5 ms (D = 3 ms)'), res30[nm]):
        ax[k_].plot(1e3 * t30, np.asarray(r_.frequency_difference_hz)[0], lw=1)
        shade(ax[k_], t30, np.asarray(r_.in_transition)[0])
        ax[k_].set_ylabel('Δf [Hz]'); ax[k_].set_title(f'{nm}: {lab}', fontsize=9); k_ += 1
ax[-1].set_xlabel('t [ms]'); plt.tight_layout(); plt.show()
""")

code(r"""
n0 = len(checks3)
for nm in ('sawtooth', 'triangle'):
    r0_, r1_ = res30[nm]
    f0_, f1_ = (np.asarray(r_.in_transition)[0].mean() for r_ in (r0_, r1_))
    tol = 2 * 2 * 2.5e-6 / 10e-3
    chk3(f'{nm}: transition fraction 0.2 -> 0.3 (= D / 10 ms)', abs(f0_ - 0.2) <= tol and abs(f1_ - 0.3) <= tol, 'P7 / P14')
    df_ = np.asarray(r1_.frequency_difference_hz)[0]; ok = np.isfinite(df_) & ~np.asarray(r1_.in_transition)[0]
    chk3(f'{nm}: steady |Delta f| = S D = 1200 Hz', ok.mean() > 0.6 and np.allclose(np.abs(df_[ok]), 1200.0, rtol=1e-9, atol=0), 'P5 / P7')
dft = np.asarray(res30['triangle'][1].frequency_difference_hz)[0]
chk3('triangle: +S D on up-ramps and -S D on down-ramps both occur', np.nanmax(dft) > 1199.0 and np.nanmin(dft) < -1199.0, 'P7')
for c_ in checks3[n0:]: print(f'[{c_[1]}] {c_[0]}  ({c_[2]})')
""")

md(r"""
## 31. SFCW step boundaries

* **Question.** SFCW, 8 steps of 500 Hz lasting 2.5 ms, target at 0.25 m ($\tau=0.5$ ms). With $\tau_{rx}=0.4$ ms
  and $\tau_{lo}=0.2$ ms, when is the difference component not DC?
* **Prediction.** $\Delta f=f(t-\tau_{lo})-f(t-\tau_{rx}-\tau)$ is 0 when both ports are on the same step and
  +500 Hz (−3500 Hz at the reset) during the $D=0.7$ ms after each LO step (0.5 ms without delays). Fraction of time
  with $\Delta f\neq0$: $8D/20$ ms = 0.28 (0.20 without delays).
* **Axes and units.** Time [ms]; signed $\Delta f$ [Hz]; vertical lines: TX step boundaries.
* **Assumptions.** Default SFCW phase model; stationary target; EXAMPLE delays.
* **Numerical limitations.** Instants within a rounding margin of a step boundary would be NaN (none on this grid).
* **Valid conclusions.** The step boundary seen at the mixer is the LO boundary, displaced by $\tau_{lo}$.
  **Invalid.** That the non-DC intervals are a signal of the target: they are switching transients of the ideal model.
""")

code(r"""
t31 = 20.0001e-3 + np.arange(16000) * 2.5e-6
CFG31 = cfg4(SFCW_S, [TS(0.25)], c=C_S)
r31_0 = mdl.mix_real_delayed(CFG31, t31, MULT, mdl.DelayConfig())
r31 = mdl.mix_real_delayed(CFG31, t31, MULT, mdl.DelayConfig(0.4e-3, 0.2e-3))
or31 = f_step(t31 - 0.2e-3) - f_step(t31 - 0.4e-3 - 0.5e-3)
fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
for a_, r_, lab in ((ax[0], r31_0, 'no hardware delay (D = 0.5 ms)'), (ax[1], r31, 'tau_rx = 0.4 ms, tau_lo = 0.2 ms (D = 0.7 ms)')):
    a_.plot(1e3 * t31, np.asarray(r_.frequency_difference_hz)[0], lw=1)
    for b_ in np.arange(20e-3, 60.1e-3, 2.5e-3): a_.axvline(1e3 * b_, color='gray', lw=0.4)
    a_.set_ylabel('Δf [Hz]'); a_.set_title(lab, fontsize=9)
ax[1].plot(1e3 * t31[::20], or31[::20], '.', ms=2, label='closed form'); ax[1].legend(fontsize=8)
ax[1].set_xlim(20, 45); ax[1].set_xlabel('t [ms]'); plt.tight_layout(); plt.show()
""")

code(r"""
n0 = len(checks3)
d31 = np.asarray(r31.frequency_difference_hz)[0]; ok = np.isfinite(d31)
chk3('SFCW: Delta f = closed-form step difference', ok.mean() > 0.99 and np.all(np.abs(d31[ok] - or31[ok]) <= 1e-9), 'P8 / (2.15)')
nz0 = np.mean(np.asarray(r31_0.frequency_difference_hz)[0] != 0.0); nz1 = np.mean(d31[ok] != 0.0)
chk3('SFCW: non-DC fraction 0.20 -> 0.28 (= 8 D / T_rep)', abs(nz0 - 0.20) <= 0.002 and abs(nz1 - 0.28) <= 0.002, 'P8')
chk3('SFCW: values only 0, +500 Hz and -3500 Hz (reset)', set(np.unique(d31[ok]).tolist()) <= {0.0, 500.0, -3500.0}, 'P8')
for c_ in checks3[n0:]: print(f'[{c_[1]}] {c_[0]}  ({c_[2]})')
""")

md(r"""
## 32. Why "rotate by $2\pi f\tau_{rx}$" is not the delay model

* **Question.** A tempting shortcut treats a receiver delay as a phasor: $z_{sc}(t)=z_0(t)\,e^{-j2\pi f_{echo}(t)\tau_{rx}}$.
  How far is it from the exact model for $\tau_{rx}=0.5$ ms, $\tau_{lo}=0$ (scaled sawtooth, $\tau=2$ ms)?
* **Prediction.** Exact (record (2.9)): $\arg(z_{del}\,z_0^*)=-2\pi[f(t)\tau_{rx}-\tfrac S2((\tau+\tau_{rx})^2-\tau^2)]$.
  The shortcut differs by a constant $+\pi S\tau_{rx}^2=0.31416$ rad in steady state (record (2.11)); inside a
  transition it has no valid form.
* **Axes and units.** Time [ms]; phase [rad] relative to the zero-delay envelope.
* **Traces.** (a) exact module phase, closed form (2.9), shortcut; (b) module minus shortcut.
* **Assumptions.** Stationary target; window $x\in[3,10)$ ms in one ramp; EXAMPLE delay.
* **Amplitude.** The amplitude is the **retarded** one, $|z_{del}(t)|=|z_0(t-\tau_{rx})|$. With the EXAMPLE
  constant-gain receive antenna the received voltage scales as $1/f_{echo}$, so here it differs from $|z_0(t)|$ by
  up to ~17 %: a second error of the shortcut, which keeps $|z_0(t)|$.
* **Numerical limitations.** None significant at scaled frequencies (agreement ~1e-12 rad).
* **Valid conclusions.** A delay shifts the time argument of a chirp; its phase is quadratic in the delay.
  **Invalid.** That the shortcut is acceptable "for small delays" in general: the error scales as $S\tau_{rx}^2$.
""")

code(r"""
t32 = 3.0001e-3 + np.arange(2800) * 2.5e-6
tr_ = 0.5e-3; tau_ = 2.0e-3
r32 = mdl.mix_real_delayed(CFG1, t32, MULT, mdl.DelayConfig(tr_, 0.0))
r4_32 = s4.simulate(CFG1, t32)
z0_32 = np.asarray(mx.mix_real(r4_32, MULT).target_difference_envelope_v)[0]
zd_32 = np.asarray(r32.target_difference_envelope_v)[0]
fe32 = np.asarray(r4_32.echo_frequency_hz)[0]
ph_mod = np.angle(zd_32 * np.conj(z0_32))
ph_ex = wrap(-TWO_PI * (f_saw(t32) * tr_ - 0.5 * S_S * ((tau_ + tr_) ** 2 - tau_ ** 2)))
ph_sc = wrap(-TWO_PI * fe32 * tr_)
fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
ax[0].plot(1e3 * t32, ph_mod, label='module (exact delay model)'); ax[0].plot(1e3 * t32[::50], ph_ex[::50], 'o', ms=3, mfc='none', label='closed form (2.9)')
ax[0].plot(1e3 * t32, ph_sc, '--', label='shortcut $-2\\pi f_{echo}(t)\\tau_{rx}$')
ax[0].set_ylabel('rad'); ax[0].legend(fontsize=8); ax[0].set_title('(a) phase of $z_{del}z_0^*$ (difference envelope relative to zero delay)')
ax[1].plot(1e3 * t32, wrap(ph_mod - ph_sc)); ax[1].axhline(math.pi * S_S * tr_ ** 2, color='k', ls=':', label='$\\pi S\\tau_{rx}^2$ = %.5f rad' % (math.pi * S_S * tr_ ** 2))
ax[1].set_xlabel('t [ms]'); ax[1].set_ylabel('rad'); ax[1].legend(fontsize=8); ax[1].set_title('(b) exact minus shortcut')
plt.tight_layout(); plt.show()
""")

code(r"""
n0 = len(checks3)
chk3('module phase = closed form (2.9) relative to zero delay (1e-9 rad)', np.all(np.abs(wrap(ph_mod - ph_ex)) <= 1e-9), 'P11 / O1')
chk3('shortcut deviates by pi S tau_rx^2 = 0.31416 rad (1e-6 relative)', np.all(np.abs(wrap(ph_mod - ph_sc) - math.pi * S_S * tr_ ** 2) <= 1e-6 * math.pi * S_S * tr_ ** 2), 'T-SC / (2.11)')
z0u_32 = np.asarray(mx.mix_real(s4.simulate(CFG1, t32 - tr_), MULT).target_difference_envelope_v)[0]
chk3('amplitude is the retarded one: |z_del(t)| = |z_0(t - tau_rx)|, not |z_0(t)|', np.allclose(np.abs(zd_32), np.abs(z0u_32), rtol=1e-12, atol=0) and np.max(np.abs(np.abs(zd_32) / np.abs(z0_32) - 1)) > 0.01, 'P13 / C1')
print('amplitude ratio |z_del(t)| / |z_0(t)|: %.3f ... %.3f (receive aperture at the retarded echo frequency)' % (np.min(np.abs(zd_32) / np.abs(z0_32)), np.max(np.abs(zd_32) / np.abs(z0_32))))
for c_ in checks3[n0:]: print(f'[{c_[1]}] {c_[0]}  ({c_[2]})')
""")

md(r"""
## 33. Several targets: every line moves by the same hardware amount

* **Question.** Two targets at 1 m and 1.5 m ($\tau$ = 2 and 3 ms) with $\tau_{rx}=0.5$ ms, $\tau_{lo}=1$ ms.
* **Prediction.** $D_i=\tau_i-0.5$ ms: beats 600 Hz and 1000 Hz instead of 800 and 1200 Hz. The **spacing**
  (400 Hz) is unchanged; both lines shift by $-S(\tau_{rx}-\tau_{lo})=-200$ Hz in magnitude. The targets still add
  coherently (difference = sum of per-target terms).
* **Axes and units.** Frequency [Hz]; magnitude of the projection $P(f)$ of the **real difference component**
  (positive-frequency half; the real signal has mirror lines at $-f$). Not an ADC spectrum.
* **Assumptions.** Stationary targets; 5 ms window inside one chirp; EXAMPLE delays.
* **Numerical limitations.** The window holds an integer number of periods of each line, but the echo amplitudes
  vary along the chirp (constant-gain receive antenna, EXAMPLE), so the lines are spread and leak into the other
  bins: the check compares peak heights (factor 2), not an exact zero.
* **Valid conclusions.** A hardware delay offsets all beats by the same amount; differences between targets are
  preserved. **Invalid.** Absolute ranges from these lines without calibration.
""")

code(r"""
t33 = 4.0001e-3 + np.arange(2000) * 2.5e-6
CFG33 = cfg4(SAW_R, [TS(1.0), TS(1.5)], c=C_S)
r33_0 = mdl.mix_real_delayed(CFG33, t33, MULT, mdl.DelayConfig())
r33 = mdl.mix_real_delayed(CFG33, t33, MULT, mdl.DelayConfig(0.5e-3, 1.0e-3))
fg = np.arange(0.0, 1601.0, 10.0)
plt.figure(figsize=(9, 4))
for r_, lab in ((r33_0, 'no hardware delay'), (r33, 'tau_rx = 0.5 ms, tau_lo = 1 ms')):
    plt.plot(fg, np.abs(line_spectrum(r_.difference_v, t33, fg)), label=lab)
for f_ in (600, 800, 1000, 1200): plt.axvline(f_, color='gray', lw=0.4, ls=':')
plt.xlabel('f [Hz]'); plt.ylabel('|P(f)| [V]'); plt.legend(fontsize=8)
plt.title('Real difference component only (sum present, unfiltered, not shown); numerical projection'); plt.show()
""")

code(r"""
n0 = len(checks3)
fb33 = np.nanmedian(np.asarray(r33.observed_frequency_hz), axis=1)
chk3('two targets: |f_b| = 600 and 1000 Hz with delays', np.allclose(fb33, [600.0, 1000.0], rtol=1e-9, atol=0), 'P12 / (2.10)')
P_ = lambda r_, f_: abs(line_spectrum(r_.difference_v, t33, [f_])[0])
print('|P| delayed at 600/800/1000/1200 Hz:', [round(P_(r33, f_), 4) for f_ in (600, 800, 1000, 1200)])
print('|P| zero delay at 600/800/1000/1200 Hz:', [round(P_(r33_0, f_), 4) for f_ in (600, 800, 1000, 1200)])
chk3('projection: delayed peaks at 600/1000 Hz above 800/1200 Hz (x2), zero-delay peaks the reverse',
     min(P_(r33, 600), P_(r33, 1000)) > 2 * max(P_(r33, 800), P_(r33, 1200))
     and min(P_(r33_0, 800), P_(r33_0, 1200)) > 2 * max(P_(r33_0, 600), P_(r33_0, 1000)), 'P12')
s33 = np.nansum(np.asarray(r33.target_difference_v), axis=0)
chk3('coherent sum: difference = sum of per-target terms (within bound)', np.all(np.abs(s33 - np.asarray(r33.difference_v)) <= np.asarray(r33.difference_error_bound_v)), 'P12 / P13')
for c_ in checks3[n0:]: print(f'[{c_[1]}] {c_[0]}  ({c_[2]})')
""")

md(r"""
## 34. Full-scale numerical validity

* **Question.** At full scale (2.1475–2.6525 GHz), what can be evaluated on a beat-rate grid (40 kS/s) with
  $\tau_{rx}=5$ ns, $\tau_{lo}=2$ ns, target at 1.5 m?
* **Prediction.** The difference component (a few hundred hertz: $S D=2.525\times10^{10}\times13.007$ ns ≈ 328 Hz)
  is available with its bound; the **sum component and the complete output are refused** (NaN, `total_output_evaluated`
  = False) because a GHz-scale term cannot be represented on a beat-rate grid. Instants near the chirp reset are
  masked (NaN).
* **Axes and units.** Time [ms]; difference component [V] (full-scale EXAMPLE chain).
* **Assumptions.** Stationary target; EXAMPLE delays.
* **Numerical limitations.** The hardware-phase bound grows with $|t|$ (record (4.4)); shown below.
* **Valid conclusions.** The difference component is a well-defined representation at full scale. **Invalid.**
  Treating the plotted curve as the IF output: it is **only the difference component**; the unfiltered IF output also
  contains the sum term, which is not drawn and is not available on this grid.
""")

code(r"""
t34 = 1.0e-3 + np.arange(800) * 25e-6
r34 = mdl.mix_real_delayed(CFG27, t34, MULT, mdl.DelayConfig(5e-9, 2e-9))
plt.figure(figsize=(9, 3.5))
plt.plot(1e3 * t34, r34.difference_v, lw=1, label='difference component only (sum term exists, not representable here)')
plt.xlabel('t [ms]'); plt.ylabel('V'); plt.legend(fontsize=8); plt.title('Full scale, beat-rate grid (40 kS/s)'); plt.show()
print('total_output_evaluated =', r34.total_output_evaluated, '| note:', r34.total_output_note[:90])
print('max hardware-phase bound on this grid: %.2e rad' % np.nanmax(r34.hardware_phase_error_bound_rad))
""")

code(r"""
n0 = len(checks3)
fin = np.isfinite(r34.difference_v)
chk3('full scale beat-rate grid: sum and total refused (NaN), difference available', (not r34.total_output_evaluated) and np.all(np.isnan(r34.total_v)) and np.all(np.isnan(r34.sum_v)) and fin.mean() > 0.95, 'P18 / P20')
fb34 = np.asarray(r34.beat_frequency_hz)[0][fin & ~np.asarray(r34.in_transition)[0]]
chk3('full scale: f_b = -S (tau + 3 ns)', np.allclose(fb34, -S_F * (tau27 + 3e-9), rtol=1e-6, atol=1e-3), 'P5')
chk3('labels: SYNTHETIC, bound kinds, scope says NOT filtered', r34.label == 'SYNTHETIC' and r34.kinds['hardware_phase_error_bound_rad'] == 'bound' and 'NOT filtered' in r34.scope, 'T22')
for c_ in checks3[n0:]: print(f'[{c_[1]}] {c_[0]}  ({c_[2]})')
""")

md(r"""
## 35. Check block (Part 3)
""")

code(r"""
for c_ in checks3: print(f'[{c_[1]}] {c_[0]}  ({c_[2]})')
print(len(checks3), 'checks (Part 3)')
print('ALL PASS' if all(c_[1] == 'PASS' for c_ in checks3) else 'SOME CHECKS FAILED')
""")

md(r"""
## 36. Part 3 summary: what the delays establish here, and what they do not

| Topic | Status (SYNTHETIC) |
|---|---|
| $\tau_{rx}$: Stage 4 evaluated at $t-\tau_{rx}$ (retarded range, amplitude, masks); $\tau_{lo}$: LO at $t-\tau_{lo}$ | implemented (5.3, `fmcwsim/mixer_delay.py`); Stages 1–4, 5.1, 5.2 unchanged |
| Stationary linear chirp: $f_b=-SD_i$, $D_i=\tau_i+\tau_{rx}-\tau_{lo}$; phase (2.9) with the quadratic term | DERIVED and checked against closed forms |
| $\tau_{rx}=\tau_{lo}$: output translated in time, beat unchanged | checked (mask inclusion only) |
| $\tau_{lo}>\tau_{rx}+\tau_i$: beat sign flips; visible only with I/Q | checked |
| Transitions start at the LO boundary and last $D$; SFCW boundaries likewise | checked |
| Shortcut $z_0(t)e^{-j2\pi f\tau_{rx}}$ | rejected: off by $\pi S\tau_{rx}^2$ in steady state, undefined in transitions, and it keeps the non-retarded amplitude |
| **Not in 5.3** | delay calibration or estimation, dispersive or lossy lines, I/Q differential delay, leakage/feedthrough (5.4), noise (5.5), filtering, IF gain, ADC, DSP |

**Invalid inferences from Part 3.** The beat measures $D_i$, not range: target and hardware delays cannot be
separated without calibration. A common delay is invisible. All delays are EXAMPLE values (laboratory delays
UNKNOWN). Every spectrum is a numerical projection, not an ADC spectrum. No figure shows a filtered IF signal, and
no difference-component trace is the complete unfiltered output. Increment 5.4 was later authorized and is
Part 4 below; 5.5 onward are not authorized.
Executed locally; Colab execution of Parts 1–3 is pending researcher confirmation.
""")

md(r"""
---

# NB-C1 Part 4: TX–RX coupling, LO self-mixing and feedthrough (increment 5.4)

**What changes from Parts 1–3.** So far, every voltage at the mixer RF input came from a **target** echo. Real
front-ends also leak a copy of the transmitted signal into the receiver. Part 4 adds three explicitly modelled
mechanisms (record `docs/reviews/5.4_leakage_validation.md`, §2 and §10):

| ID | Mechanism | Source plane | Enters at | Passes the multiplier? |
|---|---|---|---|---|
| C1 | direct TX–RX coupling (antenna-to-antenna, circulator, PCB) | TX phase reference $P_{TX}$ | mixer RF input $P_{RF}$ | yes |
| C2 | LO leakage into the RF input → **self-mixing** | LO port wave $P_{LO}$ (named port I or Q) | $P_{RF}$ | yes |
| C3a / C3b | LO → IF and RF → IF **feedthrough** | $P_{LO}$ / $P_{RF}$ | mixer IF output $P_{IF}$ | **no** |

A C1/C2 path is specified **at the mixer RF input**: peak voltage $V_L$, phase, and an effective delay.
* C1: $\tau_L$ is the **total** delay from the TX phase reference, so the receiver delay $\tau_{rx}$ is **not** added
  again.
* C2: $\tau_L=\tau_{lo}+d$ and the phase $\chi$ are referred to the named LO port wave.

A coupling path has **no range, no radar equation and no RCS**; it is never a fictitious zero-range target.

Exact mixing (record (2.4)–(2.9)): $k_m v_L v_{LO}$ gives a difference term and a sum term,

$$v_{L,diff}=g V_L\cos\Phi_L,\qquad \Phi_L=\varphi(t-\tau_{lo})+\theta_{LO}-\varphi(t-\tau_L)-\alpha
=\big(\psi_{\tau_L}(t)-\psi_{\tau_{lo}}(t)\big)+\theta_{LO}-\alpha,$$

$$v_{L,sum}=\rho g V_L\cos\big(2\varphi(t)-\psi_{\tau_L}-\psi_{\tau_{lo}}+\alpha+\theta_{LO}\big),\qquad
z_L=gV_Le^{-j\Phi_L},\qquad f_{b,L}=-S(\tau_L-\tau_{lo})\ \text{(one linear segment)}.$$

The lag $\psi_D(t)=\varphi(t)-\varphi(t-D)$ is formed in local time (5.3); no absolute RF phase is subtracted.
Target echoes and leakage are **added as voltages**, never as powers.

**Questions of Part 4:**
1. Target versus coupling: same beat, different physics. (section 37)
2. Reference planes: C1 versus C2 delays, coherent self-mixing. (section 38)
3. DC without a target, and its dependence on phase (CW). (section 39)
4. Beat versus differential delay at full scale. (section 40)
5. Amplitude and phase: coherent interference of leakage paths. (section 41)
6. Real channel versus I/Q. (section 42)
7. Configured DC offsets versus self-mixing DC. (section 43)
8. Difference component versus the complete unfiltered output (sum and feedthrough). (section 44)

**Status.**
* Every leakage amplitude, phase, delay and feedthrough ratio below is an **ASSUMED educational value**; the
  laboratory coupling, isolation and leakage mechanisms are **UNKNOWN**.
* The placement of feedthrough downstream of the I/Q imbalance is a **project assumption** (record §10.2).

**What Part 4 does NOT show.** No detection, FFT processing or range estimation, no IF filtering or DC blocking, no
ADC, no calibration or leakage cancellation, no noise. Every number is **SYNTHETIC**. Executed **locally**; Colab
execution is **not** confirmed by the researcher.
""")

code(r"""
from fmcwsim import mixer_leakage as mlk
LP, FP, LC = mlk.LeakagePath, mlk.FeedthroughPath, mlk.LeakageConfig
checks4 = []
def chk4(name, ok, ref):
    checks4.append((name, 'PASS' if bool(ok) else 'FAIL', ref))
G4 = 0.5                                                          # g = k_m A_LO / 2 of MULT
R_IF4 = MULT.if_impedance_ohm
CFG_E = cfg4(SAW_R, [], c=C_S)                                     # scaled sawtooth (no idle), EMPTY scene
CFG_CW = cfg4(CW_S, [], c=C_S)                                     # scaled CW, EMPTY scene
print('ASSUMED leakage parameters; laboratory values UNKNOWN. Module scope:', mlk.SCOPE[:90], '...')
""")

md(r"""
## 37. Target versus coupling: same beat, different physics

* **Question.**
  * A stationary target at 1 m (τ = 2 ms with c = 1000 m/s) and a C1 coupling path with τ_L = 2 ms (ASSUMED, 50 mV at
    $P_{RF}$): what does the mixer show?
  * What changes when the target moves?
* **Prediction.**
  * Both give the same beat, $f_b=-S\cdot 2$ ms = −800 Hz, inside a chirp.
  * The target amplitude follows the radar equation and the range law, so it falls with R.
  * The coupling amplitude is the **specified** voltage: it does not change when the target moves.
* **Axes and units.**
  * (a) Time [ms] vs difference component [V].
  * (b) Target range [m] vs median $|z|$ [V], logarithmic.
* **Traces.** (a) Target alone and coupling alone, with transition intervals shaded. (b) Target $|z|$ for R = 0.5–2 m,
  and the coupling $|z_L|$ in the same scenes.
* **Assumptions.** Ideal multiplier (EXAMPLE), sawtooth without idle, $\tau_{rx}=\tau_{lo}=0$, constant-gain antenna.
* **Numerical limitations.** Instants within a rounding margin of a reset are NaN.
* **Valid conclusions.** A short coupling path produces a beat line that is **mathematically identical** to that of a
  stationary reflector with the same differential delay.
* **Invalid.**
  * Reading the coupling line as a reflector at $c\,\tau_L/2$: it has no RCS and no range law.
  * Concluding that any line is "a target" from its frequency alone.
""")

code(r"""
t37 = 4.0001e-3 + np.arange(4000) * 2.5e-6                        # 4 .. 14 ms (reset at 10 ms)
P37 = LP('tx_rx_coupling', 0.05, 0.3, 2.0e-3, 'C1 coupling')
r37t = mlk.mix_real_leakage(cfg4(SAW_R, [TS(1.0)], c=C_S), t37, MULT)
r37l = mlk.mix_real_leakage(CFG_E, t37, MULT, leakage=LC((P37,)))
R37 = np.array([0.5, 0.75, 1.0, 1.5, 2.0])
zt37, zl37 = [], []
for R_ in R37:
    r_ = mlk.mix_real_leakage(cfg4(SAW_R, [TS(R_)], c=C_S), t37, MULT, leakage=LC((P37,)))
    zt37.append(np.nanmedian(np.abs(np.asarray(r_.targets.target_difference_envelope_v)[0])))
    zl37.append(np.abs(np.asarray(r_.leakage_difference_envelope_v)[0]))
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ax[0].plot(1e3 * t37, r37t.difference_v, lw=0.8, label='target at 1 m (alone)')
ax[0].plot(1e3 * t37, r37l.difference_v, lw=0.8, label='C1 coupling, tau_L = 2 ms (alone)')
shade(ax[0], t37, np.asarray(r37l.leakage_in_transition)[0])
ax[0].set_xlabel('t [ms]'); ax[0].set_ylabel('difference component [V]'); ax[0].legend(fontsize=7)
ax[1].semilogy(R37, zt37, 'o-', label='target |z| (radar equation, range law)')
ax[1].semilogy(R37, [np.nanmedian(z_) for z_ in zl37], 's--', label='coupling |z_L| = g V_L (specified)')
ax[1].set_xlabel('target range R [m]'); ax[1].set_ylabel('median |z| [V]'); ax[1].legend(fontsize=7)
fig.suptitle('Same beat, different physics (difference components only; sum term present, not shown)'); plt.show()
""")

code(r"""
n0 = len(checks4)
st = ~np.asarray(r37t.targets.in_transition)[0] & ~np.asarray(r37l.leakage_in_transition)[0] \
    & np.isfinite(r37t.difference_v) & np.isfinite(r37l.difference_v)
fbt = np.asarray(r37t.targets.beat_frequency_hz)[0][st]
fbl = np.asarray(r37l.leakage_beat_frequency_hz)[0][st]
chk4('target and coupling: same steady beat -800 Hz', st.mean() > 0.6 and np.allclose(fbt, -800.0, rtol=1e-9, atol=0) and np.allclose(fbl, -800.0, rtol=1e-9, atol=0), 'P5 / D1')
chk4('coupling |z_L| = g V_L in every scene, independent of the target (no RCS, no range law)', all(np.allclose(z_[np.isfinite(z_)], G4 * 0.05, rtol=4 * EPS, atol=0) for z_ in zl37) and all(np.array_equal(z_, zl37[0], equal_nan=True) for z_ in zl37), 'P11')
chk4('target |z| falls with range (radar equation): R = 0.5 m vs 2 m ratio > 8', zt37[0] / zt37[-1] > 8, 'P11 (contrast)')
for c_ in checks4[n0:]: print(f'[{c_[1]}] {c_[0]}  ({c_[2]})')
""")

md(r"""
## 38. Reference planes: C1 versus C2, coherent self-mixing

* **Question.**
  * With $\tau_{lo}$ = 0.5 ms, compare three paths (ASSUMED, 50 mV each):
    * C2 with $d$ = 0;
    * C2 with $d$ = 0.25 ms;
    * C1 with $\tau_L$ = 0.25 ms.
  * What does each one produce?
* **Prediction.**
  * C2, $d$ = 0: $\tau_L=\tau_{lo}$, so $\Phi_L=-\chi$ exactly. This is a **constant DC** term
    $gV\cos\chi$ for every waveform.
  * C2, $d$ = 0.25 ms: $\tau_L$ = 0.75 ms, so $f_b=-S\cdot 0.25$ ms = **−100 Hz**.
  * C1, $\tau_L$ = 0.25 ms: measured from the TX reference, $\tau_L-\tau_{lo}$ = −0.25 ms, so **+100 Hz**.
* **Axes and units.** Time [ms]; leakage difference component [V].
* **Traces.** The three per-path difference terms. Transitions follow the LO and leakage boundaries.
* **Assumptions.** Empty scene, so no target; ideal multiplier; $\chi$ = 0.4 rad.
* **Numerical limitations.** NaN near resets.
* **Valid conclusions.** The **same physical delay number** means different things in C1 (from $P_{TX}$) and C2 (from
  $P_{LO}$). A C2 path at the LO delay is exact DC.
* **Invalid.** Applying the receiver delay to a coupling path a second time, or reading a self-mixing DC as a fixed
  positive offset (its sign depends on phase, section 39).
""")

code(r"""
lo38 = 0.5e-3
P38 = (LP('lo_self_mixing', 0.05, 0.4, 0.0, 'C2 d = 0'), LP('lo_self_mixing', 0.05, 0.4, 0.25e-3, 'C2 d = 0.25 ms'),
       LP('tx_rx_coupling', 0.05, 0.4, 0.25e-3, 'C1 tau_L = 0.25 ms'))
r38 = mlk.mix_real_leakage(CFG_E, t37, MULT, mdl.DelayConfig(0.0, lo38), LC(P38))
fig, ax = plt.subplots(figsize=(10, 3.8))
for j_, p_ in enumerate(P38):
    ax.plot(1e3 * t37, np.asarray(r38.leakage_difference_v)[j_], lw=0.9, label=f'{p_.name}: tau_L = {1e3 * float(np.asarray(r38.leakage_delay_s)[j_]):.2f} ms')
ax.set_xlabel('t [ms]'); ax.set_ylabel('leakage difference [V]'); ax.legend(fontsize=7)
ax.set_title('No target present: the mixer output is not silent (difference terms only)'); plt.show()
""")

code(r"""
n0 = len(checks4)
d38 = np.asarray(r38.leakage_difference_v)
ok0 = np.isfinite(d38[0])
chk4('effective delays: C2 = tau_lo + d, C1 = configured total', np.array_equal(np.asarray(r38.leakage_delay_s), [0.5e-3, 0.75e-3, 0.25e-3]), 'A7 / (2.1)')
chk4('C2 d = 0: constant DC g V cos(chi) for all finite instants', ok0.mean() > 0.99 and np.allclose(d38[0][ok0], G4 * 0.05 * math.cos(0.4), rtol=4 * EPS, atol=0) and not np.any(np.asarray(r38.leakage_in_transition)[0]), 'P6')
fb38 = np.asarray(r38.leakage_beat_frequency_hz)
s1 = ~np.asarray(r38.leakage_in_transition)[1] & np.isfinite(fb38[1])
s2 = ~np.asarray(r38.leakage_in_transition)[2] & np.isfinite(fb38[2])
chk4('C2 d = 0.25 ms: f_b = -100 Hz; C1 tau_L = 0.25 ms: f_b = +100 Hz (steady)', np.allclose(fb38[1][s1], -100.0, rtol=1e-9) and np.allclose(fb38[2][s2], 100.0, rtol=1e-9), 'P5 / 10.1')
chk4('empty scene but non-zero output: max |difference| >= 0.5 g V', np.nanmax(np.abs(r38.difference_v)) >= 0.5 * G4 * 0.05, 'P2')
for c_ in checks4[n0:]: print(f'[{c_[1]}] {c_[0]}  ({c_[2]})')
""")

md(r"""
## 39. DC without a target (CW): the value depends on phase

* **Question.** CW (1 kHz scaled), empty scene, C1 path with $\tau_L$ = 0.3 ms, $\tau_{lo}$ = 0.1 ms, $V_L$ = 50 mV.
  How does the DC level depend on the leakage phase α?
* **Prediction.**
  * $\Phi_L=2\pi f_0(\tau_L-\tau_{lo})+\theta_{LO}-\alpha=0.4\pi-\alpha$, so $v_{DC}=gV_L\cos(0.4\pi-\alpha)$.
  * The DC can take any value in $[-gV_L, gV_L]$: zero at $\Phi_L=\pm\pi/2$ and negative for $|\Phi_L|>\pi/2$.
  * The physical DC power $(gV_L\cos\Phi_L)^2/R_{IF}$ varies with α; the tone-equivalent $(gV_L)^2/(2R_{IF})$ does
    not.
* **Axes and units.** α [rad]; DC value [mV] and DC power [µW].
* **Traces.** Module values and the closed form; $\pm gV_L$.
* **Assumptions.** CW, constant delays, ideal multiplier.
* **Numerical limitations.** None material (bound ≲ 1e-15 V here).
* **Valid conclusions.** Self-mixing or coupling DC is **phase-dependent**; a change of a few degrees in a cable can
  change its sign.
* **Invalid.** Treating it as a fixed positive offset, or inferring "no leakage" from a zero real-channel DC (see
  section 42).
""")

code(r"""
t39 = np.array([0.0123])
al39 = np.linspace(-math.pi, math.pi, 25)   # 15-degree grid: contains the extrema and zeros that are checked; each point is one module call
dc39, pdc39, ptone39 = [], [], []
for a_ in al39:
    r_ = mlk.mix_real_leakage(CFG_CW, t39, MULT, mdl.DelayConfig(0.0, 0.1e-3), LC((LP('tx_rx_coupling', 0.05, a_, 0.3e-3),)))
    dc39.append(float(np.asarray(r_.leakage_difference_v)[0, 0]))
    pdc39.append(float(np.asarray(r_.leakage_difference_dc_power_w)[0, 0]))
    ptone39.append(float(np.asarray(r_.leakage_difference_tone_power_w)[0, 0]))
dc39 = np.array(dc39); ex39 = G4 * 0.05 * np.cos(0.4 * math.pi - al39)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
ax[0].plot(al39, 1e3 * dc39, label='module'); ax[0].plot(al39, 1e3 * ex39, '--', label='closed form')
for s_ in (1, -1): ax[0].axhline(s_ * 1e3 * G4 * 0.05, color='gray', lw=0.5, ls=':')
ax[0].axhline(0, color='k', lw=0.5); ax[0].set_xlabel('alpha [rad]'); ax[0].set_ylabel('DC value [mV]'); ax[0].legend(fontsize=7)
ax[1].plot(al39, 1e6 * np.array(pdc39), label='physical DC power'); ax[1].plot(al39, 1e6 * np.array(ptone39), '--', label='tone-equivalent (g V)^2 / 2R')
ax[1].set_xlabel('alpha [rad]'); ax[1].set_ylabel('power [uW]'); ax[1].legend(fontsize=7)
fig.suptitle('CW, no target: phase-dependent DC from a coupling path (ASSUMED parameters)'); plt.show()
""")

code(r"""
n0 = len(checks4)
chk4('CW leakage DC = g V cos(0.4 pi - alpha) (closed form, 1e-12 g V)', np.all(np.abs(dc39 - ex39) <= 1e-12 * G4 * 0.05), 'P4 / L3')
chk4('DC takes both signs and crosses zero', dc39.max() > 0.9 * G4 * 0.05 and dc39.min() < -0.9 * G4 * 0.05, 'P4 / D2')
chk4('physical DC power = v^2 / R_IF; tone-equivalent constant', np.allclose(pdc39, dc39 ** 2 / R_IF4, rtol=4 * EPS, atol=0) and np.allclose(ptone39, (G4 * 0.05) ** 2 / (2 * R_IF4), rtol=4 * EPS, atol=0), 'P10')
for c_ in checks4[n0:]: print(f'[{c_[1]}] {c_[0]}  ({c_[2]})')
""")

md(r"""
## 40. Beat versus differential delay at full scale

* **Question.** At full scale (sawtooth, 505 MHz in 20 ms), $\tau_{lo}$ = 2 ns: how does the coupling beat depend on
  $\tau_L$ from 0 to 20 ns?
* **Prediction.**
  * $f_{b,L}=-S(\tau_L-\tau_{lo})$, with $S=2.525\times10^{10}$ Hz/s: a few hundred hertz at most.
  * The sign flips for $\tau_L<\tau_{lo}$.
  * A **near-DC** line sits at the low edge of the beat band, where close reflectors also appear.
* **Axes and units.** $\tau_L$ [ns] (top axis: the "equivalent range" $c(\tau_L-\tau_{lo})/2$ [m], **not a range**);
  beat [Hz].
* **Traces.** Module beat at one instant inside the chirp and the closed form.
* **Assumptions.** Constant delays, one linear segment, empty scene.
* **Numerical limitations.** Phase bound per record (4.2); the frequency is formed from local-time frequencies.
* **Valid conclusions.** Coupling paths of a few ns produce lines at a few tens to hundreds of hertz, i.e. in the
  same band as close targets.
* **Invalid.** "The line at 60 Hz is an object at 0.36 m": the line may be coupling, a target, or both, coherently
  added.
""")

code(r"""
CFG40 = cfg4(SAW, [], ant=ANT_F)
t40 = np.array([5.0001e-3]); lo40 = 2e-9
DL40 = np.linspace(0.0, 20e-9, 21)
fb40 = np.array([float(np.asarray(mlk.mix_real_leakage(CFG40, t40, MULT, mdl.DelayConfig(0.0, lo40), LC((LP('tx_rx_coupling', 0.01, 0.0, d_),))).leakage_beat_frequency_hz)[0, 0]) for d_ in DL40])
fig, ax = plt.subplots(figsize=(8, 3.6))
ax.plot(1e9 * DL40, fb40, 'o', label='module'); ax.plot(1e9 * DL40, -S_F * (DL40 - lo40), '-', lw=0.8, label='-S (tau_L - tau_lo)')
ax.axhline(0, color='k', lw=0.5); ax.set_xlabel('tau_L [ns]'); ax.set_ylabel('coupling beat f_b,L [Hz]'); ax.legend(fontsize=7)
sec = ax.secondary_xaxis('top', functions=(lambda x: C0 * (x * 1e-9 - lo40) / 2, lambda r: (2 * r / C0 + lo40) * 1e9))
sec.set_xlabel('c (tau_L - tau_lo) / 2 [m]  (equivalent only, NOT a range)')
plt.title('Full scale: coupling beat vs differential delay'); plt.show()
""")

code(r"""
n0 = len(checks4)
chk4('full scale: f_b,L = -S (tau_L - tau_lo) for tau_L = 0..20 ns', np.all(np.abs(fb40 + S_F * (DL40 - lo40)) <= 1e-6 * np.abs(S_F * (DL40 - lo40)) + 1e-3), 'P5 / D1')
chk4('sign flips at tau_L = tau_lo; exact zero there', np.all(fb40[DL40 < lo40 - 1e-12] > 0) and np.all(fb40[DL40 > lo40 + 1e-12] < 0) and fb40[np.argmin(np.abs(DL40 - lo40))] == 0.0, 'P5 / P6')
for c_ in checks4[n0:]: print(f'[{c_[1]}] {c_[0]}  ({c_[2]})')
""")

md(r"""
## 41. Amplitude and phase: coherent interference of leakage paths

* **Question.**
  * (a) Two C2 paths at the same delay (40 mV and 28 mV, ASSUMED): what is the magnitude of their combined DC as their
    relative phase changes?
  * (b) How does the output scale with the leakage amplitude?
* **Prediction.**
  * (a) $|z|=g|V_1+V_2e^{-j\Delta\chi}|$, between $g(V_1-V_2)$ and $g(V_1+V_2)$. It is **not** the incoherent
    $g\sqrt{V_1^2+V_2^2}$.
  * (b) The voltage scales linearly with $V_L$ and the power quadratically (slope 2 on log–log axes).
* **Axes and units.** (a) Relative phase [rad] vs $|z|$ [mV]; (b) $V_L$ [V] vs DC power [W], log–log.
* **Traces.** (a) Module (ideal I/Q magnitude), closed form, incoherent level. (b) Module DC power at $\chi$ = 0.
* **Assumptions.** CW, ideal I/Q, $\tau_{lo}$ = 0, $d$ = 0.
* **Numerical limitations.** Near cancellation only the **absolute** bound is meaningful.
* **Valid conclusions.** Leakage paths interfere; a small change in one path can increase or cancel the total.
* **Invalid.** Adding leakage powers, or predicting the total from the strongest path alone.
""")

code(r"""
dA41 = np.linspace(-math.pi, math.pi, 25)   # 15-degree grid: contains the extrema and zeros that are checked; each point is one module call
mag41 = np.array([abs(complex(np.asarray(mlk.mix_iq_leakage(CFG_CW, t39, MULT, IDEAL, mdl.DelayConfig(), LC((LP('lo_self_mixing', 0.04, 0.0, 0.0, 'a'), LP('lo_self_mixing', 0.028, d_, 0.0, 'b')))).complex_difference_v)[0])) for d_ in dA41])
ex41 = G4 * np.abs(0.04 + 0.028 * np.exp(-1j * dA41))
V41 = np.logspace(-3, 0, 7)
p41 = np.array([float(np.asarray(mlk.mix_real_leakage(CFG_CW, t39, MULT, leakage=LC((LP('lo_self_mixing', v_, 0.0, 0.0),))).difference_instantaneous_power_w)[0]) for v_ in V41])
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
ax[0].plot(dA41, 1e3 * mag41, label='module |z|'); ax[0].plot(dA41, 1e3 * ex41, '--', label='g |V1 + V2 e^{-j dchi}|')
ax[0].axhline(1e3 * G4 * math.hypot(0.04, 0.028), color='r', lw=0.8, ls=':', label='incoherent (WRONG)')
ax[0].set_xlabel('relative phase dchi [rad]'); ax[0].set_ylabel('|z| [mV]'); ax[0].legend(fontsize=7)
ax[1].loglog(V41, p41, 'o-'); ax[1].set_xlabel('V_L [V]'); ax[1].set_ylabel('DC power [W]')
fig.suptitle('Coherent interference and amplitude scaling (ASSUMED values)'); plt.show()
""")

code(r"""
n0 = len(checks4)
chk4('two paths: |z| = g |V1 + V2 e^{-j dchi}| (1e-12)', np.allclose(mag41, ex41, rtol=1e-12, atol=1e-15), 'P9')
chk4('range [g(V1 - V2), g(V1 + V2)], differs from the incoherent level', abs(mag41.min() - G4 * 0.012) < 1e-12 and abs(mag41.max() - G4 * 0.068) < 1e-12, 'P9 / L-M5')
sl41 = np.polyfit(np.log10(V41), np.log10(p41), 1)[0]
chk4('power vs amplitude: log-log slope 2', abs(sl41 - 2.0) < 1e-9, 'P3')
for c_ in checks4[n0:]: print(f'[{c_[1]}] {c_[0]}  ({c_[2]})')
""")

md(r"""
## 42. Real channel versus I/Q

* **Question.**
  * (a) For the self-mixing DC of a C2 path ($d$ = 0, 50 mV), what do a real channel (I only) and an ideal I/Q pair
    show as $\chi$ varies?
  * (b) For two coupling lines at ±100 Hz (section 38), what does I/Q add?
* **Prediction.**
  * (a) $I=gV\cos\chi$ is zero at $\chi=\pm\pi/2$, while $|z|=gV$ for every $\chi$.
  * (b) The I/Q phase rotates in opposite directions, so the beat sign is visible. A single real channel sees $|f|$
    only.
* **Axes and units.** (a) $\chi$ [rad] vs voltage [mV]; (b) time [ms] vs unwrapped $\arg z_L$ [rad].
* **Traces.** (a) $I$, $Q$, $|z|$. (b) $\arg z_L$ for the C2 ($f_b$ = −100 Hz) and C1 ($f_b$ = +100 Hz) paths of
  section 38.
* **Assumptions.** Ideal I/Q (full $g$ per branch, 5.2 convention), CW for (a), scaled sawtooth for (b).
* **Numerical limitations.** (b) uses instants outside transitions only.
* **Valid conclusions.** A zero real-channel DC does **not** mean that there is no self-mixing; I/Q keeps the
  magnitude.
* **Invalid.** "Leakage removed" from a single real-channel reading.
""")

code(r"""
ch42 = np.linspace(-math.pi, math.pi, 25)   # 15-degree grid: contains the extrema and zeros that are checked; each point is one module call
iq42 = [mlk.mix_iq_leakage(CFG_CW, t39, MULT, IDEAL, mdl.DelayConfig(), LC((LP('lo_self_mixing', 0.05, c_, 0.0),))) for c_ in ch42]
I42 = np.array([float(np.asarray(q_.leakage_i_difference_v)[0, 0]) for q_ in iq42])
Q42 = np.array([float(np.asarray(q_.leakage_q_difference_v)[0, 0]) for q_ in iq42])
q42b = mlk.mix_iq_leakage(CFG_E, t37, MULT, IDEAL, mdl.DelayConfig(0.0, lo38), LC(P38[1:]))
zl42 = np.asarray(q42b.leakage_ideal_complex_difference_v)
win = (t37 > 5.2e-3) & (t37 < 9.4e-3)                              # inside one chirp, away from transitions
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
ax[0].plot(ch42, 1e3 * I42, label='I (real channel)'); ax[0].plot(ch42, 1e3 * Q42, label='Q'); ax[0].plot(ch42, 1e3 * np.hypot(I42, Q42), 'k--', label='|z|')
ax[0].set_xlabel('chi [rad]'); ax[0].set_ylabel('[mV]'); ax[0].legend(fontsize=7)
for j_, lab in ((0, 'C2 d = 0.25 ms (f_b = -100 Hz)'), (1, 'C1 tau_L = 0.25 ms (f_b = +100 Hz)')):
    ax[1].plot(1e3 * t37[win], np.unwrap(np.angle(zl42[j_][win])), label=lab)
ax[1].set_xlabel('t [ms]'); ax[1].set_ylabel('unwrapped arg z_L [rad]'); ax[1].legend(fontsize=7)
fig.suptitle('Real channel vs ideal I/Q (difference components)'); plt.show()
""")

code(r"""
n0 = len(checks4)
chk4('I/Q magnitude g V for every chi; I = g V cos(chi)', np.allclose(np.hypot(I42, Q42), G4 * 0.05, rtol=1e-12, atol=0) and np.allclose(I42, G4 * 0.05 * np.cos(ch42), rtol=0, atol=1e-15), 'P4 / D2')
k_ = np.argmin(np.abs(ch42 - math.pi / 2))
chk4('real channel zero at chi = pi/2 while |z| = g V', abs(I42[k_]) < 1e-3 * G4 * 0.05 * 10 and abs(abs(Q42[k_]) - G4 * 0.05) < 1e-3 * G4 * 0.05, 'P4')
fz = [np.polyfit(t37[win], np.unwrap(np.angle(zl42[j_][win])), 1)[0] / TWO_PI for j_ in (0, 1)]
chk4('I/Q phase slope = signed beat: -100 Hz and +100 Hz', abs(fz[0] + 100.0) < 1e-6 and abs(fz[1] - 100.0) < 1e-6, 'P5 / P12')
for c_ in checks4[n0:]: print(f'[{c_[1]}] {c_[0]}  ({c_[2]})')
""")

md(r"""
## 43. Configured DC offsets versus self-mixing DC

* **Question.** With the EXAMPLE imbalance of Part 2 (ε = 0.10, φ_e = 5°, γ = 0.6 V, κ = −0.4 V) and a C2
  self-mixing path ($d$ = 0, $V_L$ = 1 V, ASSUMED), where do the configured offset and the self-mixing DC appear in
  the I/Q plane?
* **Prediction.**
  * The configured $c=\gamma+j\kappa$ is **fixed**: it does not pass through the mixer and does not change with $\chi$.
  * The self-mixing DC is a **derived** pre-mixer term, $a z_0+b\,z_0^*$ with $z_0=gVe^{j\chi}$. As $\chi$ varies it
    traces an **ellipse** under imbalance and a circle when ideal.
  * The total is the vector sum. The module keeps the two in separate fields.
* **Axes and units.** I [V] vs Q [V], equal scales.
* **Traces.** The ideal circle, the imbalanced ellipse, $c$, and the total for a few $\chi$.
* **Assumptions.** Feedthrough absent here. The record's "do not double count" rule: a physical leak represented as a
  C2 path must **not** also be put in γ, κ.
* **Numerical limitations.** None material.
* **Valid conclusions.** A configured offset and a self-mixing DC behave differently under imbalance and phase
  changes; they are not interchangeable.
* **Invalid.**
  * Calibrating out "the DC" and claiming the leakage is gone: DC calibration is not modelled here.
  * Representing the same leak in both places.
""")

code(r"""
ch43 = np.linspace(-math.pi, math.pi, 25)   # 15-degree grid: contains the extrema and zeros that are checked; each point is one module call
q43 = [mlk.mix_iq_leakage(CFG_CW, t39, MULT, IMB, mdl.DelayConfig(), LC((LP('lo_self_mixing', 1.0, c_, 0.0),))) for c_ in ch43]
qi43 = [mlk.mix_iq_leakage(CFG_CW, t39, MULT, IDEAL, mdl.DelayConfig(), LC((LP('lo_self_mixing', 1.0, c_, 0.0),))) for c_ in ch43]
zL43 = np.array([complex(np.asarray(q_.leakage_complex_difference_v)[0, 0]) for q_ in q43])
zI43 = np.array([complex(np.asarray(q_.leakage_complex_difference_v)[0, 0]) for q_ in qi43])
zt43 = np.array([complex(np.asarray(q_.complex_difference_v)[0]) for q_ in q43])
c43 = complex(IMB.dc_offset_i_v, IMB.dc_offset_q_v)
fig, ax = plt.subplots(figsize=(5.2, 5.2))
ax.plot(zI43.real, zI43.imag, ':', label='self-mixing DC, ideal I/Q (circle)')
ax.plot(zL43.real, zL43.imag, '-', label='self-mixing DC, imbalanced (ellipse)')
ax.plot([c43.real], [c43.imag], 'ks', label='configured c = gamma + j kappa')
ax.plot(zt43[::4].real, zt43[::4].imag, 'o', ms=4, label='total = c + self-mixing')
ax.axhline(0, color='k', lw=0.4); ax.axvline(0, color='k', lw=0.4); ax.set_aspect('equal')
ax.set_xlabel('I [V]'); ax.set_ylabel('Q [V]'); ax.legend(fontsize=6); ax.set_title('Configured offset vs derived self-mixing DC'); plt.show()
""")

code(r"""
n0 = len(checks4)
a43, b43 = q43[0].targets.coefficient_a, q43[0].targets.coefficient_b
z0_43 = G4 * 1.0 * np.exp(1j * ch43)
chk4('configured c unchanged for every chi (separate field)', all(q_.dc_component_v == c43 for q_ in q43), 'P18')
chk4('self-mixing DC = a z0 + b conj(z0) (5.2 widely linear, 1e-12)', np.allclose(zL43, a43 * z0_43 + b43 * np.conj(z0_43), rtol=0, atol=1e-12), 'P12 / L6')
chk4('total = c + self-mixing DC', np.allclose(zt43, c43 + zL43, rtol=0, atol=1e-12), 'P18')
chk4('ideal: circle of radius g V; imbalanced: not a circle', np.allclose(np.abs(zI43), G4, rtol=1e-12) and np.ptp(np.abs(zL43)) > 0.01, 'P12')
for c_ in checks4[n0:]: print(f'[{c_[1]}] {c_[0]}  ({c_[2]})')
""")

md(r"""
## 44. Difference component versus the complete unfiltered output

* **Question.**
  * Scaled CW (1 kHz) with one target at 1 m, a C2 self-mixing path (50 mV), LO→IF feedthrough ($a_F$ = 0.05) and
    RF→IF feedthrough ($a_F$ = 0.1), all ASSUMED: what does the **complete unfiltered** IF output contain?
  * What can be evaluated at full scale on a beat-rate grid?
* **Prediction.**
  * Difference: DC (target and self-mixing, CW).
  * Sum: lines at $2f_0$ = 2 kHz.
  * Feedthrough: lines at $f_0$ = 1 kHz, **never DC**.
  * total = difference + sum + feedthrough.
  * The carrier-averaged power $[d^2+|S|^2/2+|F|^2/2]/R_{IF}$ equals the time average of $v^2/R_{IF}$ over whole
    periods.
  * At full scale on a 40 kS/s grid, the sum and feedthrough are **refused** (NaN); their amplitudes and frequencies
    remain available as descriptors.
* **Axes and units.** Time [ms] vs voltage [V].
* **Traces.** Complete output, difference, sum and feedthrough components.
* **Assumptions.** Feedthrough injected at $P_{IF}$ (project assumption, record §10.2). Real channel.
* **Numerical limitations.** The scaled carrier resolves every term (64 samples per period). At full scale the
  carrier terms cannot be represented on a beat-rate grid.
* **Valid conclusions.** The unfiltered IF output contains RF-scale terms, and the difference component alone is
  **not** the IF output.
* **Invalid.** Calling the difference trace "the IF signal", or treating feedthrough as a DC offset.
""")

code(r"""
f0_44 = 1.0e3
t44 = 0.02 + np.arange(64 * 5) / (64 * f0_44)                    # 5 whole carrier periods
CFG44 = cfg4(CW_S, [TS(1.0)], c=C_S)
LK44 = LC((LP('lo_self_mixing', 0.05, 0.7, 0.0),), (FP('lo', 0.05, 0.4), FP('rf', 0.1, -0.9)))
r44 = mlk.mix_real_leakage(CFG44, t44, MULT, mdl.DelayConfig(0.1e-3, 0.2e-3), LK44)
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(1e3 * t44, r44.total_v, 'k', lw=1.2, label='complete unfiltered output')
ax.plot(1e3 * t44, r44.difference_v, lw=0.9, label='difference component (DC here)')
ax.plot(1e3 * t44, r44.sum_v, lw=0.8, label='sum component (2 kHz)')
ax.plot(1e3 * t44, r44.feedthrough_total_v, lw=0.8, label='feedthrough (1 kHz, never DC)')
ax.set_xlabel('t [ms]'); ax.set_ylabel('V'); ax.legend(fontsize=7)
ax.set_title('Scaled CW: the difference component is only one part of the IF output'); plt.show()
t44f = 1.0e-3 + np.arange(400) * 25e-6
r44f = mlk.mix_real_leakage(CFG40, t44f, MULT, mdl.DelayConfig(5e-9, 2e-9), LC((LP('tx_rx_coupling', 0.01, 0.0, 6e-9),), (FP('lo', 0.05),)))
print('full scale: total_output_evaluated =', r44f.total_output_evaluated,
      '| feedthrough amplitude %.4f V at %.4f GHz (descriptor)' % (np.nanmax(np.asarray(r44f.feedthrough_amplitude_v)), 1e-9 * np.nanmax(np.asarray(r44f.feedthrough_frequency_hz))))
""")

code(r"""
n0 = len(checks4)
tot44 = np.asarray(r44.total_v)
parts44 = np.asarray(r44.difference_v) + np.asarray(r44.sum_v) + np.asarray(r44.feedthrough_total_v)
chk4('total = difference + sum + feedthrough (8 eps)', np.all(np.isfinite(tot44)) and np.allclose(tot44, parts44, rtol=0, atol=8 * EPS * np.max(np.abs(tot44))), 'P15 / (2.12)')
chk4('feedthrough has zero mean over whole periods (not DC)', abs(np.mean(r44.feedthrough_total_v)) <= 1e-9 * np.max(np.abs(r44.feedthrough_total_v)), 'P14')
chk4('difference is DC in CW (target and self-mixing)', np.ptp(np.asarray(r44.difference_v)) <= 1e-12 * np.max(np.abs(r44.difference_v)), 'P4')
chk4('carrier-averaged power = mean(v^2) / R_IF over whole periods (1e-9)', np.allclose(np.asarray(r44.carrier_averaged_power_w), np.mean(tot44 ** 2) / R_IF4, rtol=1e-9, atol=0), "(2.14') / P10")
chk4('full scale beat-rate grid: feedthrough and total refused, descriptors kept', (not r44f.total_output_evaluated) and np.all(np.isnan(r44f.feedthrough_v)) and np.all(np.isnan(r44f.total_v)) and np.all(np.isfinite(r44f.feedthrough_amplitude_v)), 'P14 / L-M14')
chk4('labels: SYNTHETIC, ASSUMED parameters, bound vs estimate kinds', r44.label == 'SYNTHETIC' and 'ASSUMED' in r44.provenance['leakage_parameters'] and r44.kinds['leakage_difference_error_bound_v'] == 'bound' and r44.kinds['feedthrough_error_estimate_v'] == 'estimate', 'P20')
for c_ in checks4[n0:]: print(f'[{c_[1]}] {c_[0]}  ({c_[2]})')
""")

md(r"""
## 45. Check block (Part 4)
""")

code(r"""
for c_ in checks4: print(f'[{c_[1]}] {c_[0]}  ({c_[2]})')
print(len(checks4), 'checks (Part 4)')
print('ALL PASS' if all(c_[1] == 'PASS' for c_ in checks4) else 'SOME CHECKS FAILED')
""")

md(r"""
## 46. Part 4 summary: what the leakage model establishes here, and what it does not

| Topic | Status (SYNTHETIC) |
|---|---|
| C1 coupling, C2 self-mixing at $P_{RF}$; C3 feedthrough at $P_{IF}$ | implemented (5.4, `fmcwsim/mixer_leakage.py`); Stages 1–4 and 5.1–5.3 unchanged |
| $v_{L,diff}=gV_L\cos\Phi_L$, $f_{b,L}=-S(\tau_L-\tau_{lo})$, sum term | DERIVED, checked against exact rationals and closed forms |
| Coupling beat = beat of a reflector with the same differential delay | mathematical equivalence of the difference term only; **not** evidence of a reflector |
| CW / equal delays: DC whose value and sign depend on phase | checked |
| Voltages add coherently (targets and leakage, several paths) | checked; no power addition |
| I/Q: pre-mixer leakage follows $z=az_0+bz_0^*+c$; feedthrough added at $P_{IF}$ | checked; feedthrough placement is a **project assumption** |
| Self-mixing DC vs configured $\gamma,\kappa$ | separate fields; not interchangeable |
| Feedthrough | RF-scale, never DC, refused on beat-rate grids |
| **Not in 5.4** | leakage estimation or cancellation, DC blocking, calibration, image correction, moving-clutter leakage, nonlinear or dispersive coupling, noise (5.5), integration (5.6), filtering, ADC, DSP |

**Invalid inferences from Part 4.**
* Any laboratory isolation, coupling level or leakage delay: all values are ASSUMED; the laboratory ones are UNKNOWN.
* Calling a low-frequency line a target without independent evidence.
* Treating the difference component as the IF output.
* Adding leakage powers.

Executed locally; Colab execution of Parts 1–4 is pending researcher confirmation. Increment 5.5 (noise) is Part 5 below.
""")

md(r"""
---

# NB-C1 Part 5: mixer noise (increment 5.5)

**What changes from Parts 1–4.** So far every voltage at the mixer was deterministic. Part 5 asks what the mixer does
to **noise**. The record is `docs/reviews/5.5_mixer_noise_validation.md`; §10 holds the amendments of the independent
derivation review. Two sources are modelled:

1. **RF noise at the mixer RF port.** A declared, band-limited white spectrum, or the equivalent rectangle of the
   accepted Stage 4 noise budget. It is **converted** by the same multiplication as the signal.
2. **Additive mixer noise.** Output-referred, white over a **declared** IF band.

**Model (CW LO).** With $g$ the 5.1 voltage conversion, $S_n(x)=s(|x|)/2$ the two-sided RF voltage PSD
($s_0=N_0R_{RF}$), $A(f)=S_n(f-f_0)$ and $B(f)=S_n(f+f_0)$:

$$S^+_{IF}(f)=g^2\big[s(f_0+f)+s(f_0-f)\,\mathbb 1\{f<f_0\}\big]+\rho^2g^2\,s(f-f_0)\,\mathbb 1\{f>f_0\}\qquad\text{(3.6)}$$

$$S_{II}=g^2(A+B),\quad S_{QQ}=(1+\epsilon)^2g^2(A+B),\quad S_{IQ}=(1+\epsilon)g^2\big[e^{-j\Delta}A+e^{j\Delta}B\big],
\quad \Delta=\tfrac{\pi}{2}+\phi_e\qquad\text{(7.2–7.4)}$$

$$S_z=4g^2\big(|a|^2B+|b|^2A\big),\qquad C_z=4g^2ab\,(A+B)\qquad\text{(7.7)}$$

**Every statistic is a TIME AVERAGE.** A mixer driven by stationary noise produces a **cyclostationary** output.
Instantaneous variances and covariances oscillate at $2f_0$, and only their average over the LO period is reported
(record §10.1).

**Questions of Part 5:**
1. Where does RF noise land, and why do both sidebands fold onto the same IF frequency? (section 47)
2. Is the closed form right? A multisine surrogate computed in the time domain. (section 48)
3. From the Stage 4 noise budget to the IF, without double counting. (section 49)
4. Additive mixer noise, DSB and SSB noise factors. (section 50)
5. I/Q: one RF noise, two branches. Correlation, the sum region and imbalance. (section 51)
6. $z=I+jQ$: sideband separation, image noise, improperness. (section 52)
7. Random noise: power addition and the oscillating instantaneous covariance (Monte Carlo). (section 53)
8. FMCW and SFCW: why converted noise is NOT EVALUATED, and why that is not zero. (section 54)

**Status.**
* Every noise density, temperature, bandwidth and correlation is an **ASSUMED educational value**. The laboratory
  noise figure, mixer noise and IF bandwidth are **UNKNOWN**.
* Statistics only: there is **no noise sample path** in the module. Section 53 uses a generator that is local to the
  notebook.
* No SNR anywhere: the Stage 4 RF SNR is not renamed and not converted to the IF.
* No IF filter, no ADC.
* Every number is **SYNTHETIC**. Executed **locally**; Colab execution is **not** confirmed by the researcher.
""")

code(r"""
import dataclasses
from fmcwsim import mixer_noise as mn, rx_noise as rn
checks5 = []
def chk5(name, ok, ref):
    checks5.append((name, 'PASS' if bool(ok) else 'FAIL', ref))
U5 = EPS / 2
R_RF5 = 200.0                                                      # mixer RF port = Stage 4 R_M of CHAIN (ohm)
def spec5(N0, fa, fb, R=R_RF5):                                    # ASSUMED declared RF noise (rectangle)
    return mn.RFNoiseSpectrum(density_w_hz=N0, f_low_hz=fa, f_high_hz=fb, impedance_ohm=R)
def ncfg5(sp=None, **kw):
    return mn.MixerNoiseConfig(rf_noise=sp, **kw)
print('ASSUMED noise values; laboratory values UNKNOWN. Module scope:', mn.SCOPE[:80], '...')
""")

md(r"""
## 47. Where RF noise lands: two sidebands fold onto one IF frequency

* **Question.** A white RF noise band of 400 Hz around the scaled CW LO ($f_0$ = 1 kHz) passes the ideal multiplier
  ($g$ = 0.5). Three cases (ASSUMED):
  * centred on $f_0$: 800–1200 Hz;
  * entirely above $f_0$: 1000–1400 Hz;
  * off-centre: 900–1300 Hz.

  What is the IF noise PSD?
* **Prediction (3.6).**
  * Difference region: each IF frequency $f$ collects RF noise from $f_0+f$ (upper sideband) **and** $f_0-f$
    (lower sideband).
  * Centred band: $2g^2s_0$ (DSB).
  * Band above $f_0$: $g^2s_0$ (SSB).
  * Sum region: $g^2s_0$ on $[f_a+f_0,f_b+f_0]$.
  * Total converted power $(1+\rho^2)G_cN_{RF}$, with $N_{RF}=N_0(f_b-f_a)$ (3.7).
* **Axes and units.** IF frequency [Hz] vs one-sided PSD $[\mathrm{V^2/Hz}]$ normalised by $g^2s_0$.
* **Traces.** One trace per RF band: the difference region and the sum region.
* **Assumptions.**
  * Rectangular white RF noise, zero outside the band (by declaration).
  * No IF filter: the sum region is part of the output.
* **Valid conclusions.**
  * A real mixer folds **both** RF sidebands onto the same IF frequency.
  * The difference-region density depends on how the RF band sits relative to $f_0$, not only on its width.
* **Invalid.**
  * Treating the IF noise as "the RF noise shifted down" (one sideband only).
  * Removing the sum region without an IF filter.
""")

code(r"""
N05 = 1e-18; s05 = N05 * R_RF5; g25 = 0.25
f47 = np.linspace(0.0, 2600.0, 2601)
bands47 = [(800.0, 1200.0, 'centred 800-1200 Hz'), (1000.0, 1400.0, 'above f0 1000-1400 Hz'), (900.0, 1300.0, 'off-centre 900-1300 Hz')]
r47 = [mn.mixer_noise_real(MULT, CW_S, R_RF5, ncfg5(spec5(N05, a_, b_)), frequencies_hz=f47, bands_hz=[(0.0, 900.0), (900.0, 3000.0)]) for a_, b_, _ in bands47]
fig, ax = plt.subplots(figsize=(10, 3.6))
for (a_, b_, lab_), r_ in zip(bands47, r47):
    ax.plot(f47, np.asarray(r_.psd_v2_hz) / (g25 * s05), lw=1.0, label=lab_)
ax.axvline(1000.0, color='k', lw=0.6, ls=':'); ax.text(1010, 2.05, 'f0', fontsize=8)
ax.set_xlabel('IF frequency f [Hz]'); ax.set_ylabel('S+_IF / (g^2 s0)'); ax.set_ylim(-0.1, 2.3); ax.legend(fontsize=7)
ax.set_title('Converted RF noise (time-averaged, one-sided): difference region < f0, sum region > f0'); plt.show()
""")

code(r"""
n0 = len(checks5)
p47 = [np.asarray(r_.psd_v2_hz) / (g25 * s05) for r_ in r47]
chk5('centred band: difference density 2 g^2 s0 for f < 200 Hz (DSB)', np.allclose(p47[0][(f47 > 1) & (f47 < 199)], 2.0, rtol=1e-12), 'T5 / (3.6)')
chk5('band above f0: difference density g^2 s0 on 0-400 Hz (SSB)', np.allclose(p47[1][(f47 > 1) & (f47 < 399)], 1.0, rtol=1e-12), 'T5')
chk5('sum region of every band: g^2 s0 on [fa + f0, fb + f0]', all(np.allclose(p_[(f47 > a_ + 1001) & (f47 < b_ + 999)], 1.0, rtol=1e-12) for p_, (a_, b_, _) in zip(p47, bands47)), 'T4')
NRF = N05 * 400.0
chk5('power bookkeeping: difference G_c N_RF, sum rho^2 G_c N_RF (3.7)', all(np.allclose(r_.band_power_w, [r_.conversion_gain * NRF] * 2, rtol=1e-12) for r_ in r47), 'T8')
for c_ in checks5[n0:]: print(f'[{c_[1]}] {c_[0]}  ({c_[2]})')
""")

md(r"""
## 48. A time-domain check: the multisine surrogate

* **Question.** Does (3.6) agree with an independent computation that never uses a PSD formula?
* **Method (record §9.1 O2 and §10.3).**
  * The RF band 800–1200 Hz is cut into 4 Hz cells, with one tone per cell at the cell edge + 1 Hz, of power
    $s_0\cdot 4$ Hz and a random fixed phase.
  * The LO is at $f_0$ = 1002 Hz, so the upper-sideband, lower-sideband and sum images fall on **disjoint** FFT bins.
  * The product $k_m v_{RF} v_{LO}$ is formed in the time domain over 1 s.
  * Band powers are sums of FFT bin powers, and the band edges are ≡ 2 mod 4 Hz.
* **Prediction.** The band variances of the I and Q branches and the I/Q covariance equal the module values to
  about $10^{-13}$.
* **Axes and units.** Band index vs band variance [V²]: module (bars) and surrogate (markers).
* **Assumptions.** Deterministic tones stand in for the noise; disjoint bins make the band sums exact.
* **Valid conclusions.** The closed-form band integrals, including the sum region and the imbalanced covariance,
  match a direct time-domain product.
* **Invalid.**
  * Reading this as a test of how random noise components add: by construction it cannot test that.
  * Section 53 tests it.
""")

code(r"""
fa48, fb48, f048 = 800.0, 1200.0, 1002.0
N048 = 1e-6; s048 = N048 * R_RF5
fs48, rng48 = 16384, np.random.default_rng(7)
t48 = np.arange(fs48) / fs48
fr48 = np.arange(fa48 + 1.0, fb48, 4.0)
x48 = sum(math.sqrt(2 * s048 * 4.0) * np.cos(TWO_PI * f_ * t48 + p_) for f_, p_ in zip(fr48, rng48.uniform(0, TWO_PI, fr48.size)))
IMB5 = iq.IQConfig(gain_error=0.04, phase_error_rad=0.07)       # ASSUMED imbalance
vi48 = MULT.k_m_per_v * x48 * MULT.lo_amplitude_v * np.cos(TWO_PI * f048 * t48 + 0.3)
vq48 = 1.04 * MULT.k_m_per_v * x48 * MULT.lo_amplitude_v * np.cos(TWO_PI * f048 * t48 + 0.3 + math.pi / 2 + 0.07)
XI48, XQ48 = np.fft.rfft(vi48) / fs48, np.fft.rfft(vq48) / fs48
fq48 = np.fft.rfftfreq(fs48, 1 / fs48)
B48 = [(0.0, 122.0), (122.0, 262.0), (1702.0, 2302.0), (0.0, 3002.0)]
q48 = mn.mixer_noise_iq(MULT, IMB5, wf.CWWaveform(f048), R_RF5, ncfg5(spec5(N048, fa48, fb48)), bands_hz=B48)
m48 = [(fq48 >= a_) & (fq48 <= b_) & (fq48 > 0) for a_, b_ in B48]
vI48 = np.array([np.sum(2 * np.abs(XI48[m_]) ** 2) for m_ in m48])
vQ48 = np.array([np.sum(2 * np.abs(XQ48[m_]) ** 2) for m_ in m48])
cv48 = np.array([np.sum(2 * np.real(XI48[m_] * np.conj(XQ48[m_]))) for m_ in m48])
fig, ax = plt.subplots(figsize=(9, 3.4)); k48 = np.arange(len(B48))
ax.bar(k48 - 0.2, q48.band_variance_i_v2, 0.4, label='module var_I'); ax.bar(k48 + 0.2, q48.band_variance_q_v2, 0.4, label='module var_Q')
ax.plot(k48 - 0.2, vI48, 'kx', label='surrogate var_I'); ax.plot(k48 + 0.2, vQ48, 'k+', label='surrogate var_Q')
ax.set_xticks(k48); ax.set_xticklabels([f'[{a_:g}, {b_:g}] Hz' for a_, b_ in B48], fontsize=8)
ax.set_ylabel('band variance [V^2]'); ax.legend(fontsize=7); ax.set_title('Closed form vs time-domain multisine product (SYNTHETIC)'); plt.show()
""")

code(r"""
n0 = len(checks5)
chk5('multisine I and Q band variances = module (1e-9)', np.allclose(vI48, q48.band_variance_i_v2, rtol=1e-9) and np.allclose(vQ48, q48.band_variance_q_v2, rtol=1e-9), 'T6 / O2')
chk5('multisine I/Q covariance = module (1e-9 x scale)', np.all(np.abs(cv48 - np.asarray(q48.band_covariance_iq_v2)) <= 1e-9 * np.sqrt(vI48 * vQ48)), 'T6 / O2')
chk5('covariance / var_I = -(1+eps) sin(phi_e) in every band', np.allclose(cv48 / vI48, -1.04 * math.sin(0.07), rtol=1e-9), 'record 7.4')
for c_ in checks5[n0:]: print(f'[{c_[1]}] {c_[0]}  ({c_[2]})')
""")

md(r"""
## 49. From the Stage 4 noise budget to the IF (full scale)

* **Question.**
  * The accepted Stage 4 receiver uses the EXAMPLE chain: LNA NF 2 dB, cable, transformer and phase stage, with
    $T_a$ = 290 K, $B_n$ = 600 MHz and passband centre 2.4 GHz.
  * Its output noise feeds the conversion-gain mixer ($G_c$ = −6 dB) with a full-scale CW LO at 2.1475 GHz.
  * What does the mixer deliver in the difference region?
* **Bridge (record §4.2, amended in §10.5).**
  * Stage 4 gives scalars, not a spectrum. The bridge builds the **equivalent rectangle**: density
    `output_noise_psd_w_hz` over $f_c\pm B_n/2$, at $R_M$.
  * It adds **nothing**: no $kT$ term and no mixer noise.
  * It refuses when noise is missing, the source is mismatched ($q_m\ne1$), the centre is missing, or $B_n$ = 0.
* **Prediction.**
  * The LO sits 252.5 MHz below the band centre, so near DC both sidebands are present: lower RF 2.1–2.1475 GHz, upper
    2.1475–2.7 GHz.
  * Density near DC: $2g^2s_0$.
  * Between 47.5 MHz and 552.5 MHz: $g^2s_0$ (upper sideband only).
  * Total converted power $2G_cN_{out}$.
* **Axes and units.** IF frequency [MHz] vs one-sided PSD [V²/Hz].
* **Assumptions.**
  * Rectangle shape (ASSUMED); it preserves the Stage 4 total power, not $|H(f)|^2$.
  * Matched source; CW LO.
* **Valid conclusions.** The Stage 4 noise enters the IF with its folding made explicit.
* **Invalid.**
  * Any SNR: none is formed.
  * Reading the rectangle edges as real filter edges.
  * Adding a mixer noise figure on top of a Stage 4 chain that already contains the mixer (refused).
""")

code(r"""
NOISE5 = rn.NoiseConfig(600e6, 290.0, (rn.StageNoise.active_nf('LNA', 2.0), rn.StageNoise.passive('cable', 290.0),
                        rn.StageNoise.passive('1:4 transformer', 290.0), rn.StageNoise.passive('phase stage', 290.0)),
                        passband_center_hz=2.4e9)
CFG49 = s4.Stage4Config(stage3=s3.Stage3Config(CW, TXC, ANT, A_IN, (TS(10.0),)), antenna=ANT_F, chain=CHAIN, noise=NOISE5)
r4_49 = s4.simulate(CFG49, np.array([1e-3]))
sp49 = mn.rf_noise_from_stage4(r4_49)
f49 = np.linspace(0.0, 700e6, 1401)
r49 = mn.mixer_noise_real(CONV, CW, r4_49.output_impedance_ohm, ncfg5(sp49), frequencies_hz=f49,
                          bands_hz=[(0.0, 1e6), (0.0, 1e9), (1e9, 6e9)])
fig, ax = plt.subplots(figsize=(9, 3.4))
ax.plot(1e-6 * f49, r49.psd_v2_hz, lw=1.0)
ax.set_xlabel('IF frequency [MHz]'); ax.set_ylabel('S+_IF [V^2/Hz]')
ax.set_title('Stage 4 equivalent rectangle after the mixer (difference region; sum region at 4.2-4.8 GHz not drawn)'); plt.show()
print(f'rectangle {sp49.f_low_hz/1e9:.3f}-{sp49.f_high_hz/1e9:.3f} GHz, N0 = {sp49.density_w_hz:.4e} W/Hz, R_M = {sp49.impedance_ohm:g} ohm, source = {sp49.source}')
refusals49 = []
for lab_, fn_ in [('mismatched source (q_m = 0.5)', lambda: mn.rf_noise_from_stage4(s4.simulate(dataclasses.replace(CFG49, antenna=rx.ReceiveAntennaConfig(10.0, 2.4e9, 'constant_gain', mismatch=0.5)), np.array([1e-3])))),
                  ('Stage 4 noise not configured', lambda: mn.rf_noise_from_stage4(s4.simulate(dataclasses.replace(CFG49, noise=None), np.array([1e-3])))),
                  ('mixer already inside the Stage 4 chain', lambda: mn.MixerNoiseConfig(rf_noise=sp49, stage4_includes_mixer_noise=True))]:
    try:
        fn_(); refusals49.append((lab_, 'ACCEPTED'))
    except ValueError as e_:
        refusals49.append((lab_, 'REFUSED')); print('refused:', lab_, '->', str(e_)[:90])
""")

code(r"""
n0 = len(checks5)
b49 = r4_49.matched_source_noise_budget
chk5('bridge density = Stage 4 output PSD exactly (nothing added)', sp49.density_w_hz == b49.output_noise_psd_w_hz and sp49.source == 'stage4_equivalent_rectangle', 'T10 / T11')
chk5('rectangle power at R_M = Stage 4 output_noise_power_w (1e-12)', math.isclose(sp49.density_w_hz * (sp49.f_high_hz - sp49.f_low_hz), r4_49.output_noise_power_w, rel_tol=1e-12), 'O4')
s049 = sp49.density_w_hz * sp49.impedance_ohm; g249 = r49.voltage_conversion ** 2
p49 = np.asarray(r49.psd_v2_hz)
chk5('near DC 2 g^2 s0 (both sidebands); 100-500 MHz g^2 s0 (upper only)', np.allclose(p49[(f49 > 1e6) & (f49 < 45e6)], 2 * g249 * s049, rtol=1e-12) and np.allclose(p49[(f49 > 50e6) & (f49 < 550e6)], g249 * s049, rtol=1e-12), '(3.6)')
chk5('difference + sum power = 2 G_c N_out (rho = 1)', math.isclose(r49.band_power_w[1] + r49.band_power_w[2], 2 * r49.conversion_gain * r4_49.output_noise_power_w, rel_tol=1e-12), 'T8 / (3.7)')
chk5('refusals: mismatch, no noise, double counting', [s_ for _, s_ in refusals49] == ['REFUSED'] * 3, 'T10 / T11 / R5.5D-08, -09')
for c_ in checks5[n0:]: print(f'[{c_[1]}] {c_[0]}  ({c_[2]})')
""")

md(r"""
## 50. Additive mixer noise, and DSB versus SSB noise factors

* **Question.** The mixer itself adds noise. How does an input-referred DSB temperature become an IF density, and
  what are the DSB and SSB noise factors?
* **Definitions (record §5.2 and §10.5), for ONE real branch.**
  * Equal sideband gains, input plane at the RF port, source at $T_0$ in both sidebands.
  * $e^2=2kT_{DSB}G_cR_{IF}$.
  * $F_{DSB}=1+T_{DSB}/T_0$.
  * $F_{SSB}=2F_{DSB}$: +3.01 dB, because the image band still delivers source noise.
* **Prediction.**
  * With $T_{DSB}$ = 290 K (ASSUMED): $F_{DSB}$ = 2 (3.01 dB) and $F_{SSB}$ = 4 (6.02 dB).
  * A noiseless mixer ($T_{DSB}$ = 0) has $F_{SSB}$ = 2.
  * The additive density is white up to the declared band edge and **undefined** (NaN) beyond it.
* **Axes and units.** IF frequency [Hz] vs one-sided PSD [V²/Hz]: converted noise, additive noise and their sum.
* **Assumptions.** Additive noise is independent of the RF noise and does not depend on the LO waveform.
* **Valid conclusions.** The SSB factor counts the image noise. The DSB/SSB distinction is a definition, not a device
  property.
* **Invalid.**
  * Applying these single-branch relations to the complex output of an image-separating I/Q receiver.
  * Importing a datasheet NF without stating its plane and sideband convention.
""")

code(r"""
T50 = 290.0                                                        # ASSUMED DSB temperature
Gc50 = 10 ** (CONV.conversion_gain_db / 10)
e250 = mn.additive_density_from_dsb_temperature(T50, Gc50, CONV.if_impedance_ohm)
F_dsb50 = mn.dsb_noise_factor(T50); F_ssb50 = mn.ssb_noise_factor_from_dsb(F_dsb50)
f50 = np.linspace(0.0, 2600.0, 1301)
r50 = mn.mixer_noise_real(CONV, CW_S, R_RF5, ncfg5(spec5(4e-21, 800.0, 1200.0), additive_density_v2_hz=e250, additive_band_hz=2000.0), frequencies_hz=f50)
fig, ax = plt.subplots(figsize=(10, 3.4))
ax.plot(f50, np.asarray(r50.converted_difference_psd_v2_hz) + np.asarray(r50.converted_sum_psd_v2_hz), lw=0.9, label='converted RF noise')
ax.plot(f50, r50.additive_psd_v2_hz, lw=0.9, label='additive mixer noise (declared band 0-2000 Hz)')
ax.plot(f50, r50.psd_v2_hz, 'k', lw=1.2, label='total (NaN beyond the declared band)')
ax.set_xlabel('IF frequency [Hz]'); ax.set_ylabel('S+_IF [V^2/Hz]'); ax.legend(fontsize=7)
ax.set_title(f'T_DSB = {T50:g} K: F_DSB = {10*math.log10(F_dsb50):.2f} dB, F_SSB = {10*math.log10(F_ssb50):.2f} dB (one real branch)'); plt.show()
""")

code(r"""
n0 = len(checks5)
chk5('e^2 = 2 k T_DSB G_c R_IF', math.isclose(e250, 2 * 1.380649e-23 * T50 * 10 ** (CONV.conversion_gain_db / 10) * CONV.if_impedance_ohm, rel_tol=4 * U5), 'T20')
chk5('F_SSB = 2 F_DSB (+3.0103 dB); noiseless mixer F_SSB = 2', math.isclose(F_ssb50, 2 * F_dsb50, rel_tol=4 * U5) and mn.ssb_noise_factor_from_dsb(mn.dsb_noise_factor(0.0)) == 2.0, 'T20 / R5.5D-07')
chk5('additive white inside the declared band, NaN beyond it', np.allclose(np.asarray(r50.additive_psd_v2_hz)[f50 <= 2000.0], e250, rtol=4 * U5) and np.all(np.isnan(np.asarray(r50.psd_v2_hz)[f50 > 2000.0])), 'T2')
for c_ in checks5[n0:]: print(f'[{c_[1]}] {c_[0]}  ({c_[2]})')
""")

md(r"""
## 51. I/Q: one RF noise, two branches

* **Question.**
  * Both branches multiply the **same** RF noise by LOs in quadrature.
  * Are I and Q independent?
  * What does a phase error $\phi_e$ do to their correlation?
* **Prediction (7.2–7.4, §10.1).** Ideal quadrature, RF band symmetric about $f_0$ (800–1200 Hz):
  * **difference region** ($|f|<f_0$): $A=B$, so $S_{IQ}=0$;
  * **sum region**: $S_{IQ}=-jg^2A\ne0$ and $|S_{IQ}|^2=S_{II}S_{QQ}$. The coherence is 1: I and Q are a **Hilbert
    pair** there.

  Unfiltered I and Q are therefore **never** independent.

  With $\phi_e\ne0$, for **any** RF spectrum and band: $\rho_{IQ}=-\sin\phi_e$ (time-averaged, zero lag).
* **Axes and units.**
  * (a) $f$ [Hz] vs Re and Im of $S_{IQ}/(g^2s_0)$, ideal case.
  * (b) $f$ [Hz] vs coherence $|S_{IQ}|^2/(S_{II}S_{QQ})$.
* **Assumptions.** No additive noise; MULT; $\epsilon$ = 0.04, $\phi_e$ = 0.21 rad (ASSUMED) for the correlation.
* **Valid conclusions.** I/Q noise correlation depends on frequency region and on spectral symmetry.
* **Invalid.**
  * "I and Q noises are independent" without a lowpass filter, a symmetric spectrum and a Gaussian process (the Richards
    baseband statement assumes all three).
  * Reading a time-averaged covariance as an instantaneous one (section 53).
""")

code(r"""
f51 = np.linspace(-2600.0, 2600.0, 2601)
q51 = mn.mixer_noise_iq(MULT, iq.IQConfig(), CW_S, R_RF5, ncfg5(spec5(N05, 800.0, 1200.0)), frequencies_hz=f51)
q51a = mn.mixer_noise_iq(MULT, iq.IQConfig(), CW_S, R_RF5, ncfg5(spec5(N05, 1010.0, 1300.0)), frequencies_hz=f51)
with np.errstate(invalid='ignore', divide='ignore'):
    coh51 = np.abs(np.asarray(q51.s_iq_v2_hz)) ** 2 / (np.asarray(q51.s_ii_v2_hz) * np.asarray(q51.s_qq_v2_hz))
    coh51a = np.abs(np.asarray(q51a.s_iq_v2_hz)) ** 2 / (np.asarray(q51a.s_ii_v2_hz) * np.asarray(q51a.s_qq_v2_hz))
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
ax[0].plot(f51, np.real(q51.s_iq_v2_hz) / (g25 * s05), lw=0.9, label='Re S_IQ, symmetric 800-1200 Hz')
ax[0].plot(f51, np.imag(q51.s_iq_v2_hz) / (g25 * s05), lw=0.9, label='Im S_IQ, symmetric')
ax[0].plot(f51, np.imag(q51a.s_iq_v2_hz) / (g25 * s05), '--', lw=0.9, label='Im S_IQ, asymmetric 1010-1300 Hz')
ax[0].set_xlabel('f [Hz] (two-sided)'); ax[0].set_ylabel('S_IQ / (g^2 s0)'); ax[0].legend(fontsize=7)
ax[1].plot(f51, coh51, '.', ms=2, label='symmetric'); ax[1].plot(f51, coh51a, '.', ms=2, label='asymmetric')
ax[1].set_xlabel('f [Hz]'); ax[1].set_ylabel('|S_IQ|^2 / (S_II S_QQ)'); ax[1].legend(fontsize=7)
fig.suptitle('Ideal quadrature: S_IQ = 0 only where A = B (difference region, symmetric band); coherence 1 in the sum region'); plt.show()
ph51 = iq.IQConfig(gain_error=0.04, phase_error_rad=0.21)
corr51 = [mn.mixer_noise_iq(m_, ph51, CW_S, R_RF5, ncfg5(spec5(N05, a_, b_)), bands_hz=bb_).band_correlation_iq
          for m_ in (MULT, dataclasses.replace(CONV, sum_to_difference_ratio=0.37))
          for a_, b_, bb_ in [(800.0, 1200.0, [(0.0, 150.0), (1700.0, 2300.0)]), (1010.0, 1300.0, [(0.0, 250.0), (1900.0, 2400.0)])]]
print('rho_IQ with phi_e = 0.21 rad:', np.round(np.concatenate(corr51), 15), ' -sin(phi_e) =', -math.sin(0.21))
""")

code(r"""
n0 = len(checks5)
dif51 = (np.abs(f51) > 5) & (np.abs(f51) < 195); sum51 = (np.abs(f51) > 1805) & (np.abs(f51) < 2195)
chk5('ideal, symmetric: S_IQ = 0 in the difference region', np.all(np.abs(np.asarray(q51.s_iq_v2_hz)[dif51]) <= 1e-12 * g25 * s05), 'T15 (i)')
chk5('ideal: coherence 1 in the sum region (Hilbert pair, not independent)', np.allclose(coh51[sum51], 1.0, rtol=1e-12), 'T15 (ii) / R5.5D-01')
chk5('ideal, asymmetric: S_IQ != 0 in the difference region', np.all(np.abs(np.asarray(q51a.s_iq_v2_hz)[(np.abs(f51) > 15) & (np.abs(f51) < 295)]) > 0.1 * g25 * s05), 'T15 (iii)')
chk5('rho_IQ = -sin(phi_e) for symmetric/asymmetric bands, difference/sum regions, rho = 1 and 0.37', np.allclose(np.concatenate(corr51), -math.sin(0.21), rtol=0, atol=1e-12), 'T15 (iv) / R5.5D-12')
for c_ in checks5[n0:]: print(f'[{c_[1]}] {c_[0]}  ({c_[2]})')
""")

md(r"""
## 52. $z=I+jQ$: sideband separation, image noise, improperness

* **Question.** What is the PSD of the complex output $z$, and what does imbalance add?
* **Prediction (7.7, §10.5).** RF noise only **above** $f_0$ (1010–1300 Hz):
  * **Ideal quadrature:** $b=0$, so $S_z=4g^2B$. In the **difference region** the positive $z$ frequencies carry the
    upper sideband, and the negative ones carry nothing. $C_z\equiv0$: the noise is **proper**.
  * **Imbalance** ($\epsilon$ = 0.04, $\phi_e$ = 0.07): the image term $|b|^2A$ appears at **negative** frequencies,
    with the image-to-direct ratio $|b|^2/|a|^2$ of 5.2. $C_z\ne0$: the noise is **improper**.
  * For $|f|>f_0$ every component is a **sum** product.
* **Axes and units.** $f$ [Hz] vs $S_z$ [V²/Hz] on a log scale, for the ideal and imbalanced cases.
* **Assumptions.** No additive noise; MULT; CW.
* **Valid conclusions.**
  * Quadrature separates the noise sidebands **in the difference region only**.
  * Imbalance leaks noise into the image band at the 5.2 image ratio.
* **Invalid.** Claiming sideband separation over the whole axis. The sum region is not separated.
""")

code(r"""
f52 = np.linspace(-2600.0, 2600.0, 2601)
sp52 = spec5(N05, 1010.0, 1300.0)
q52i = mn.mixer_noise_iq(MULT, iq.IQConfig(), CW_S, R_RF5, ncfg5(sp52), frequencies_hz=f52)
q52b = mn.mixer_noise_iq(MULT, IMB5, CW_S, R_RF5, ncfg5(sp52), frequencies_hz=f52)
fig, ax = plt.subplots(figsize=(10, 3.6))
ax.semilogy(f52, np.maximum(np.real(q52i.s_z_v2_hz), 1e-30), lw=0.9, label='ideal quadrature')
ax.semilogy(f52, np.maximum(np.real(q52b.s_z_v2_hz), 1e-30), '--', lw=0.9, label='eps = 0.04, phi_e = 0.07 rad (ASSUMED)')
for x_ in (-1000, 1000): ax.axvline(x_, color='k', lw=0.6, ls=':')
ax.set_ylim(1e-24, 1e-15); ax.set_xlabel('f [Hz] (two-sided)'); ax.set_ylabel('S_z [V^2/Hz]'); ax.legend(fontsize=7)
ax.set_title('Complex noise PSD: RF noise above f0 only; image at negative f with imbalance (|f| < f0 = difference region)'); plt.show()
""")

code(r"""
n0 = len(checks5)
szi, szb = np.real(q52i.s_z_v2_hz), np.real(q52b.s_z_v2_hz)
pos52, neg52 = (f52 > 15) & (f52 < 295), (f52 < -15) & (f52 > -295)
a52, b52 = complex(q52b.a), complex(q52b.b)
chk5('ideal: difference-region noise only at positive z frequencies; C_z = 0 (proper)', np.all(szi[neg52] == 0) and np.allclose(szi[pos52], 4 * g25 * s05 / 2, rtol=1e-12) and np.all(np.asarray(q52i.c_z_v2_hz) == 0) and q52i.proper, 'T14 / (7.7)')
chk5('imbalance: noise image at negative f with ratio |b|^2/|a|^2 (5.2 ISR)', np.allclose(szb[neg52] / szb[pos52][::-1], abs(b52) ** 2 / abs(a52) ** 2, rtol=1e-12), 'T16')
chk5('imbalance: improper (C_z != 0)', (not q52b.proper) and np.max(np.abs(q52b.c_z_v2_hz)) > 0, 'T14')
for c_ in checks5[n0:]: print(f'[{c_[1]}] {c_[0]}  ({c_[2]})')
""")

md(r"""
## 53. Random noise: power addition and the oscillating instantaneous covariance

* **Question.**
  * With real **Gaussian** noise, and with the LO on an integer FFT bin so that the upper and lower images share
    bins, do the two sidebands add in **power**?
  * What does the **instantaneous** I/Q covariance look like?
* **Method.** A generator local to this notebook (the module still has none):
  * band-limited Gaussian RF noise on 801–1299 Hz (rectangle 800.5–1299.5 Hz);
  * M = 200 independent 1 s records;
  * scaled CW LO at 1 kHz, ideal quadrature.
* **Prediction.**
  * Band means equal the module values within a few standard errors (record T26 tolerance: 5 SE).
  * The ensemble covariance $E[I(t)Q(t)]$ oscillates at $2f_0$ with amplitude $2g^2\sigma_n^2$, and its time average is
    zero (§10.1).
* **Axes and units.**
  * (a) Band index vs band variance [V²], with ±5 SE bars.
  * (b) $t$ [ms] vs ensemble covariance [V²] together with $-2g^2\sigma_n^2\sin2\psi(t)$.
* **Assumptions.** Gaussian noise (only here); circular FFT generation (periodic records).
* **Valid conclusions.** Upper and lower sideband noise add in power because the two components are uncorrelated.
  The zero I/Q covariance is a **time average**, not an instantaneous property.
* **Invalid.**
  * Treating the 200-run mean as an exact value: it is a statistical estimate.
  * Reading (b) as a property of filtered baseband I/Q.
""")

code(r"""
rng53, n53, M53, f053, th53 = np.random.default_rng(2026), 8192, 200, 1000.0, 0.3
t53 = np.arange(n53) / n53
k53 = np.arange(n53 // 2 + 1); bnd53 = (k53 >= 801) & (k53 <= 1299)
loI53 = MULT.k_m_per_v * MULT.lo_amplitude_v * np.cos(TWO_PI * f053 * t53 + th53)
loQ53 = MULT.k_m_per_v * MULT.lo_amplitude_v * np.cos(TWO_PI * f053 * t53 + th53 + math.pi / 2)
bins53 = [(1, 200), (200, 300), (1800, 2300)]
P53 = np.zeros((M53, 3)); IQ53 = np.zeros(n53)
for r_ in range(M53):
    Z_ = np.zeros(k53.size, complex)
    Z_[bnd53] = (rng53.standard_normal(bnd53.sum()) + 1j * rng53.standard_normal(bnd53.sum())) * 0.5   # s0 = 1 V^2/Hz
    x_ = np.fft.irfft(Z_ * n53, n53)
    vI_, vQ_ = x_ * loI53, x_ * loQ53
    XI_ = np.fft.rfft(vI_) / n53
    P53[r_] = [2 * np.sum(np.abs(XI_[(k53 >= a_) & (k53 < b_)]) ** 2) for a_, b_ in bins53]
    IQ53 += vI_ * vQ_ / M53
q53 = mn.mixer_noise_iq(MULT, iq.IQConfig(), CW_S, R_RF5, ncfg5(spec5(1.0 / R_RF5, 800.5, 1299.5)), bands_hz=[(a_ - 0.5, b_ - 0.5) for a_, b_ in bins53])
mean53, se53 = P53.mean(0), P53.std(0, ddof=1) / math.sqrt(M53)
sig2 = 1.0 * 499.0                                                # sigma_n^2 = s0 x bandwidth
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
ax[0].errorbar(np.arange(3), mean53, yerr=5 * se53, fmt='o', label='Monte Carlo mean +/- 5 SE'); ax[0].plot(np.arange(3), q53.band_variance_i_v2, 'kx', ms=9, label='module')
ax[0].set_xticks(range(3)); ax[0].set_xticklabels(['[0.5,199.5]', '[199.5,299.5]', '[1799.5,2299.5]'], fontsize=8); ax[0].set_ylabel('var_I [V^2]'); ax[0].legend(fontsize=7)
w53 = slice(0, 40)
ax[1].plot(1e3 * t53[w53], IQ53[w53], 'o', ms=3, label='ensemble E[I(t)Q(t)] (200 runs)')
ax[1].plot(1e3 * t53[w53], -2 * g25 * sig2 * np.sin(2 * (TWO_PI * f053 * t53[w53] + th53)), lw=0.9, label='-2 g^2 sigma^2 sin 2psi(t)')
ax[1].set_xlabel('t [ms]'); ax[1].set_ylabel('V^2'); ax[1].legend(fontsize=7)
fig.suptitle('Gaussian Monte Carlo (SYNTHETIC): powers add; the instantaneous I/Q covariance oscillates at 2 f0'); plt.show()
""")

code(r"""
n0 = len(checks5)
chk5('Monte Carlo band variances within 5 SE of the module (overlapping sidebands)', np.all(np.abs(mean53 - np.asarray(q53.band_variance_i_v2)) <= 5 * se53), 'T26')
chk5('time-averaged I/Q covariance ~ 0 while the instantaneous one oscillates at 2 f0', abs(IQ53.mean()) < 0.05 * 2 * g25 * sig2 and np.max(np.abs(IQ53)) > 0.5 * 2 * g25 * sig2, 'record 10.1')
for c_ in checks5[n0:]: print(f'[{c_[1]}] {c_[0]}  ({c_[2]})')
""")

md(r"""
## 54. FMCW and SFCW: converted noise is NOT EVALUATED, and that is not zero

* **Question.** What does 5.5 deliver for the sawtooth, triangle and SFCW waveforms, including the laboratory-like
  FMCW?
* **Prediction (record §6).**
  * With a swept LO, (3.4) needs the LO autocorrelation averaged over the sweep, an RF spectrum that is flat over the
    swept band, and the spectral tails of the resets. No validated approximation is implemented.
  * Converted noise is therefore **NaN** with `converted_evaluated = False` and a written reason.
  * Additive mixer noise is still evaluated.
* **Valid conclusions.** For the laboratory FMCW radar, 5.5 gives **no** converted-noise value. This is a declared
  scope limit (open question OQ-5.5-1), not a zero.
* **Invalid.**
  * Reading NaN as "no noise".
  * Substituting the CW result at the start frequency of the chirp. Mutation N-M11 checks that this substitution is
    rejected.
""")

code(r"""
cfg54 = ncfg5(spec5(N05, 800.0, 1200.0), additive_density_v2_hz=1e-17, additive_band_hz=5000.0)
for w_, lab_ in [(SAW_S, 'sawtooth (scaled)'), (TRI_S, 'triangle (scaled)'), (SFCW_S, 'SFCW (scaled)'), (SAW, 'sawtooth (lab-like, full scale)')]:
    r_ = mn.mixer_noise_real(MULT, w_, R_RF5, cfg54, bands_hz=[(0.0, 100.0)])
    print(f'{lab_:32s} converted_evaluated={r_.converted_evaluated!s:5s} band variance={float(r_.band_variance_v2[0])} '
          f'additive={r_.band_additive_variance_v2[0]:.3e} V^2 | {r_.converted_reason[:70]}')
""")

code(r"""
n0 = len(checks5)
r54 = [mn.mixer_noise_real(MULT, w_, R_RF5, cfg54, bands_hz=[(0.0, 100.0)]) for w_ in (SAW_S, TRI_S, SFCW_S, SAW)]
chk5('swept LO: converted NOT EVALUATED (NaN + reason), additive still evaluated', all((not r_.converted_evaluated) and r_.converted_reason and np.isnan(r_.band_variance_v2[0]) and r_.band_additive_variance_v2[0] == 1e-17 * 100.0 for r_ in r54), 'T17')
r54c = mn.mixer_noise_real(MULT, CW_S, R_RF5, cfg54, bands_hz=[(0.0, 100.0)])
chk5('CW with the same configuration is evaluated', r54c.converted_evaluated and np.isfinite(r54c.band_variance_v2[0]), 'T17 (contrast)')
chk5('labels: SYNTHETIC, time-averaged convention, no SNR/signal fields', r54c.label == 'SYNTHETIC' and 'TIME AVERAGE' in r54c.conventions['time_average'] and not any(('snr' in k_ or 'signal' in k_) for k_ in r54c.__dataclass_fields__), 'T12 / T23')
for c_ in checks5[n0:]: print(f'[{c_[1]}] {c_[0]}  ({c_[2]})')
""")

md(r"""
## 55. Check block (Part 5)
""")

code(r"""
for c_ in checks5: print(f'[{c_[1]}] {c_[0]}  ({c_[2]})')
print(len(checks5), 'checks (Part 5)')
print('ALL PASS' if all(c_[1] == 'PASS' for c_ in checks5) else 'SOME CHECKS FAILED')
""")

md(r"""
## 56. Part 5 summary: what the mixer-noise model establishes here, and what it does not

| Topic | Status (SYNTHETIC) |
|---|---|
| Converted RF noise, real mixer, CW LO: (3.6) with both sidebands and the sum region | DERIVED; independently reviewed; checked against a time-domain multisine and a Gaussian Monte Carlo |
| Stage 4 bridge: equivalent rectangle, nothing added, refusals | implemented (`fmcwsim/mixer_noise.py`); rectangle shape ASSUMED |
| Additive mixer noise, DSB/SSB factors (one real branch) | definitions; $F_{SSB}=2F_{DSB}$ counts the image noise |
| I/Q: $S_{IQ}\ne0$ in general; $\rho_{IQ}=-\sin\phi_e$; coherence 1 in the sum region | DERIVED and checked; **no independence assumed** |
| $z$: sideband separation in the difference region only; image noise $\lvert b\rvert^2/\lvert a\rvert^2$; improper with imbalance | checked against the 5.2 coefficients |
| Every statistic | **time-averaged**; instantaneous values oscillate at $2f_0$ |
| FMCW / SFCW converted noise | **NOT EVALUATED** (open question OQ-5.5-1); additive noise evaluated |
| **Not in 5.5** | sample paths, IF filtering, any SNR, LO phase noise, flicker, reciprocal mixing, harmonic folding, RF-noise feedthrough, device noise models, laboratory values |

**Invalid inferences from Part 5.**
* Any laboratory noise level, noise figure or detectability. All values are ASSUMED; the laboratory ones are UNKNOWN.
* Treating NaN (not evaluated) as zero noise.
* Assuming I and Q noises are independent without the filtered-baseband, symmetric-spectrum and Gaussian
  conditions.
* Forming an IF SNR from these statistics.

Executed locally; Colab execution of Parts 1–5 is pending researcher confirmation.
""")

# ==================================================================================== PART 6 (increment 5.6)
md(r"""
# Part 6 — The integrated Stage 5 chain: `stage5.simulate` (increment 5.6)

Record: `docs/reviews/5.6_stage5_integration_validation.md`. Module: `fmcwsim/stage5.py`.

**What 5.6 adds.** No new science. One entry point, `stage5.simulate(config, t)`, composes the accepted blocks unchanged:
* signal: Stage 4 receiver → mixer (5.1 real or 5.2 I/Q) with exact delays (5.3) and leakage / feedthrough (5.4);
* noise: the 5.5 time-averaged statistics, with the RF spectrum declared or bridged from the Stage 4 budget.

**Questions of Part 6:**
1. Which reference planes does the integrated chain connect, and in which units? (section 57)
2. One EXAMPLE scene end to end: what does each block add at the IF port? (section 58)
3. Is the integrated output exactly the separately composed blocks? (section 59)

**Status.** SYNTHETIC; every parameter ASSUMED / EXAMPLE; laboratory values UNKNOWN. Signal (instantaneous) and noise
(time-averaged) are shown side by side and **never combined**: no IF SNR exists in Stage 5. Executed locally; Colab
execution is **not** confirmed by the researcher.
""")

code(r"""
from fmcwsim import stage5 as s5
checks6 = []
def chk6(name, ok, ref):
    checks6.append((name, 'PASS' if bool(ok) else 'FAIL', ref))
print('Stage 5 scope:', s5.SCOPE)
""")

md(r"""
## 57. The integrated chain and its reference planes

* **Question.** Where is each Stage 5 quantity defined?
* **Chain.** antenna port (Stage 4, $P_{ANT}$) → [receiver path delay $\tau_{rx}$] → mixer RF port ($P_{RF}$, across
  $R_{RF}=R_M$) × LO ($P_{LO}$, a delayed copy of the TX phase) → **IF port** ($P_{IF}$, across $R_{IF}$, per branch for
  I/Q).
* **Two kinds of output at the IF port.**
  * Deterministic signal voltages [V] at the mixer instants $t$ (5.1–5.4).
  * Time-averaged noise statistics [V²/Hz, V²] (5.5): not functions of $t$; no sample path.
* **Stage 4 instants.** Stage 4 is evaluated at $\hat u=\mathrm{fl}(t-\tau_{rx})$, not at $t$ (5.3).
* **Valid conclusion.** Every number in Part 6 carries its plane and unit.
* **Invalid.** Adding a noise variance to an instantaneous signal sample, or calling their ratio an SNR.
""")

code(r"""
for k_, v_ in s5.REFERENCE_PLANES.items():
    print(f'{k_:>16}: {v_}')
""")

md(r"""
## 58. One EXAMPLE scene end to end (scaled CW, moving target)

* **Question.** A scaled CW radar ($f_0$ = 1 kHz, $c_S$ = 1000 m/s) sees one target at 1.0 m receding at 0.3 m/s. The
  mixer is the ideal multiplier ($g$ = 0.5). Add, one at a time:
  * (a) nothing: ideal real mixer (5.1);
  * (b) delays $\tau_{rx}$ = 0.25 ms, $\tau_{LO}$ = 0.1 ms (5.3);
  * (c) TX→RX coupling and LO self-mixing (5.4), coefficients ASSUMED;
  * (d) the same scene through the imbalanced I/Q mixer (5.2);
  * noise: a declared RF band 800–1200 Hz plus additive mixer noise in 0–3 kHz (5.5), ASSUMED.
* **Prediction.**
  * (a) a Doppler tone at $|f_D|=2vf_0/c_S$ = 0.6 Hz plus the sum term near 2 kHz.
  * (b) the same tone with a phase shift (fixed-delay phase) and a record-time shift. Over 2 s (1.2 Doppler cycles)
    the mean and peak-to-peak of the trace depend on that phase, so they change: that is not an amplitude change.
  * (c) leakage adds DC (stationary coupling, CW) and sum-term content; the difference output is (b) plus the sum of
    the leakage difference terms, and the Doppler tone is unchanged.
  * Noise: converted density $2g^2s_0$ near DC (both sidebands, centred band), additive flat to 3 kHz.
* **Axes.** Time [s] vs IF voltage [V] (signal); IF frequency [Hz] vs PSD [V²/Hz] (noise, separate panel).
* **Valid conclusions.** What each block adds to the IF port; that the noise is a separate, time-averaged statement.
* **Invalid.** Reading the noise panel as a noise waveform; any detectability or SNR statement.
""")

code(r"""
LP6, FP6, LC6, DC6 = mlk.LeakagePath, mlk.FeedthroughPath, mlk.LeakageConfig, mdl.DelayConfig
LEAK6 = LC6((LP6('tx_rx_coupling', 0.02, 0.4, 0.4e-3, 'coupling'), LP6('lo_self_mixing', 0.01, -1.1, 0.0, 'self')))
NOISE6 = mn.MixerNoiseConfig(rf_noise=spec5(1e-18, 800.0, 1200.0), additive_density_v2_hz=2e-17, additive_band_hz=3000.0)
CFG6 = cfg4(CW_S, [TS(1.0, 0.3)], c=C_S)
t6 = np.linspace(0.0, 2.0, 2001)
f6 = np.linspace(0.0, 2600.0, 1301)
runs6 = {
    '(a) ideal 5.1': s5.Stage5Config(CFG6, MULT),
    '(b) + delays 5.3': s5.Stage5Config(CFG6, MULT, delays=DC6(0.25e-3, 0.1e-3)),
    '(c) + leakage 5.4 + noise 5.5': s5.Stage5Config(CFG6, MULT, delays=DC6(0.25e-3, 0.1e-3), leakage=LEAK6,
                                                     noise=NOISE6, noise_frequencies_hz=f6,
                                                     noise_bands_hz=[(0.0, 100.0), (0.0, 3000.0)]),
}
res6 = {k_: s5.simulate(c_, t6) for k_, c_ in runs6.items()}
cq6 = dataclasses.replace(runs6['(c) + leakage 5.4 + noise 5.5'], iq=IMB5)
rq6 = s5.simulate(cq6, t6)
fig, axs = plt.subplots(1, 2, figsize=(12, 3.6))
for k_, r_ in res6.items():
    axs[0].plot(t6, r_.difference_v, lw=0.9, label=k_ + ' (difference term)')
axs[0].plot(t6, rq6.i_total_v - rq6.signal.i_sum_v, lw=0.7, ls='--', label='(d) I/Q: I difference')
axs[0].set_xlabel('t [s]'); axs[0].set_ylabel('IF voltage [V]'); axs[0].legend(fontsize=7)
axs[0].set_title('Signal (deterministic, instantaneous)')
n6 = res6['(c) + leakage 5.4 + noise 5.5'].noise
axs[1].plot(f6, n6.psd_v2_hz, lw=1.0, label='total (time-averaged)')
axs[1].plot(f6, n6.additive_psd_v2_hz, lw=0.8, ls=':', label='additive part')
axs[1].set_xlabel('IF frequency [Hz]'); axs[1].set_ylabel('S+_IF [V^2/Hz]'); axs[1].legend(fontsize=7)
axs[1].set_title('Noise (time-averaged statistics; NOT a waveform)'); plt.tight_layout(); plt.show()
for k_, r_ in res6.items():
    d_ = np.asarray(r_.difference_v)
    print(f'{k_:>32}: mean {np.nanmean(d_):+.3e} V, peak-to-peak {np.nanmax(d_) - np.nanmin(d_):.3e} V, '
          f'noise block: {"yes" if r_.noise is not None else "no"}')
print('band variances [0,100] Hz and [0,3] kHz:', n6.band_variance_v2, 'V^2 (time-averaged)')
""")

code(r"""
n0 = len(checks6)
ra6, rb6, rc6 = res6.values()
fD6 = 2 * 0.3 * 1000.0 / C_S
dA = np.asarray(ra6.difference_v); spec_ = np.abs(np.fft.rfft(dA - dA.mean())); fr_ = np.fft.rfftfreq(dA.size, t6[1] - t6[0])
chk6('(a) Doppler tone at 2 v f0 / c_S = 0.6 Hz (FFT peak within one bin)', abs(fr_[np.argmax(spec_)] - fD6) <= fr_[1], 'P6 / 5.1')
dL6 = np.asarray(rc6.signal.leakage_difference_v)
chk6('(c) = (b) + sum of the leakage difference terms (rel 1e-12 of the scale); leakage changes the output',
     np.allclose(rc6.difference_v, np.asarray(rb6.difference_v) + dL6.sum(axis=0), rtol=0.0, atol=1e-12 * np.nanmax(np.abs(rc6.difference_v)))
     and not np.allclose(rc6.difference_v, rb6.difference_v), 'P1 / 5.4')
s0_6 = 1e-18 * R_RF5
chk6('noise PSD at 2 Hz = 2 g^2 s0 (converted, both sidebands) + e^2 (additive, one-sided)',
     math.isclose(n6.psd_v2_hz[1], 2 * 0.25 * s0_6 + 2e-17, rel_tol=1e-12), 'P3 / 5.5 (3.6)')
chk6('signal and noise not combined: no SNR field; scope says so', not any('snr' in f_.lower() for f_ in s5.Stage5Result.__dataclass_fields__) and 'NOT combined' in s5.SCOPE, 'P22')
chk6('I/Q run uses the same mixer: noise a, b = signal coefficients', rq6.noise.a == rq6.signal.targets.coefficient_a and rq6.noise.b == rq6.signal.targets.coefficient_b, 'P20')
for c_ in checks6[n0:]: print(f'[{c_[1]}] {c_[0]}  ({c_[2]})')
""")

md(r"""
## 59. Composition check: the integrated output is the separately composed blocks

* **Question.** Does `stage5.simulate` change anything? It must not.
* **Prediction.** Every array of the signal equals `mixer_leakage.mix_*_leakage` called separately, and the noise equals
  `mixer_noise.mixer_noise_*` called with $R_{RF}=R_M$; bit for bit (NaN-aware).
* **Also.** A swept LO (scaled sawtooth): the signal is evaluated, the converted noise is NOT EVALUATED (NaN plus reason),
  the additive noise is evaluated.
* **Valid conclusion.** Stage 5 results are the reviewed block results; the integration adds no arithmetic.
""")

code(r"""
n0 = len(checks6)
c6 = runs6['(c) + leakage 5.4 + noise 5.5']
sig6 = mlk.mix_real_leakage(CFG6, t6, MULT, c6.delays, c6.leakage)
same6 = all(np.array_equal(getattr(rc6.signal, f_), getattr(sig6, f_), equal_nan=True)
            for f_ in ('total_v', 'difference_v', 'sum_v', 'leakage_difference_v', 'uncertain'))
nz6 = mn.mixer_noise_real(MULT, CW_S, sig6.targets.stage4.output_impedance_ohm, NOISE6, c6.noise_frequencies_hz, c6.noise_bands_hz)
chk6('real signal = mix_real_leakage (bitwise)', same6, 'P1')
chk6('noise = mixer_noise_real with R_RF = R_M (bitwise)', np.array_equal(n6.psd_v2_hz, nz6.psd_v2_hz, equal_nan=True) and np.array_equal(n6.band_variance_v2, nz6.band_variance_v2), 'P3 / P17')
qs6 = mlk.mix_iq_leakage(CFG6, t6, MULT, IMB5, c6.delays, c6.leakage)
chk6('I/Q signal = mix_iq_leakage (bitwise)', all(np.array_equal(getattr(rq6.signal, f_), getattr(qs6, f_), equal_nan=True) for f_ in ('i_total_v', 'q_total_v', 'complex_difference_v')), 'P2')
chk6('Stage 4 evaluated at u = fl(t - tau_rx)', np.array_equal(rc6.stage4.t_s, rc6.rf_instant_s) and not np.array_equal(rc6.rf_instant_s, t6), 'P8')
rs6 = s5.simulate(s5.Stage5Config(cfg4(SAW_S, [TS(0.8)], c=C_S, phase_model='vco'), MULT, noise=NOISE6, noise_bands_hz=[(0.0, 2000.0)]), np.linspace(0.025, 0.035, 11))
chk6('swept LO: converted noise NOT EVALUATED (NaN + reason), additive evaluated, signal evaluated',
     rs6.noise_converted_evaluated is False and np.isnan(rs6.noise.band_converted_variance_v2[0]) and np.isfinite(rs6.noise.band_additive_variance_v2[0]) and np.any(np.isfinite(rs6.difference_v)), 'P18')
try:
    s5.Stage5Config(CFG6, MULT, leakage=LC6((), (FP6('rf', 0.01, 0.3, 'ft_rf'),)), noise=NOISE6); ref6 = 'ACCEPTED'
except ValueError as e_:
    ref6 = 'REFUSED'; print('refused (rule C2):', str(e_)[:110])
chk6('rule C2: RF feedthrough with noise needs rf_feedthrough_present', ref6 == 'REFUSED', 'P14')
for c_ in checks6[n0:]: print(f'[{c_[1]}] {c_[0]}  ({c_[2]})')
""")

md(r"""
## 60. Check block (Part 6)
""")

code(r"""
for c_ in checks6: print(f'[{c_[1]}] {c_[0]}  ({c_[2]})')
print(len(checks6), 'checks (Part 6)')
print('ALL PASS' if all(c_[1] == 'PASS' for c_ in checks6) else 'SOME CHECKS FAILED')
""")

md(r"""
## 61. Stage 5 summary: what is and is not available at the IF port

| Topic | Status (SYNTHETIC) |
|---|---|
| Real mixing: difference and sum terms, beat sign, conversion gain (5.1) | implemented, reviewed |
| I/Q mixing, imbalance, image, DC offsets (5.2) | implemented, reviewed |
| Exact receiver-path and LO-path delays (5.3) | implemented, reviewed (resolution not re-reviewed) |
| TX→RX coupling, LO self-mixing, feedthrough (5.4) | implemented, reviewed; coefficients ASSUMED |
| Mixer noise: converted RF noise (CW LO), additive noise, I/Q statistics (5.5) | implemented, reviewed; time-averaged only; FMCW/SFCW converted noise NOT EVALUATED |
| Integration `stage5.simulate` (5.6) | composition only; rules C1–C7 |
| **Not in Stage 5** | IF filter, noise sample paths, IF SNR, sampling/ADC, detection, estimation, LO phase noise, mixer nonlinearity, laboratory values |

**What is estimable at the IF port at this point.** Deterministic beat / Doppler tones and their phases, the sum term,
leakage DC and tones, and second-order noise statistics, all as SYNTHETIC model quantities. **Not estimable yet:** any
quantity that needs an IF filter, a noise realization or a sampled record (Stage 6 onwards).

**Invalid inferences.** Detectability or accuracy claims; laboratory noise levels; treating NOT EVALUATED as zero; an SNR
formed from Part 6 numbers.

Executed locally; Colab execution of NB-C1 (Parts 1–6) is pending researcher confirmation.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
    "language_info": {"name": "python"},
    "colab": {"provenance": []}})
OUT.write_text(nbf.writes(nb), encoding="utf-8")
print("wrote", OUT)
