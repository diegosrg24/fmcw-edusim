"""Generator for notebooks/NB-B3_receiver.ipynb (Stage 4, Receiver). Edit THIS file, never the notebook.

Part 1 = increment 4.1 (receive antenna and power at the receiver port). Part 2 = increment 4.2 (receiver-port
voltage and ideal linear receive chain). Part 3 = increment 4.3 (receiver noise, noise figure, cascade, RF SNR).
Part 4 = increment 4.4 (integrated receiver interface stage4.simulate, reference planes, Stage 4 summary).

Run:  .venv\\Scripts\\python.exe notebooks/build/build_nb_b3.py
"""
import sys
from pathlib import Path
import nbformat as nbf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _first_cell import import_cell      # shared first cell: project import + provenance check (no computation)

OUT = Path(__file__).resolve().parents[1] / "NB-B3_receiver.ipynb"
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# NB-B3 — Receiver (Stage 4), Part 1: the receive antenna and the power at its port

**Chain so far:**
* generator (Stage 1, accepted);
* transmitter and antenna (Stage 2, accepted);
* propagation and targets (Stage 3, accepted): the wave arriving back at the radar's **aperture plane**;
* **this part:** a receive antenna, independent of the transmit antenna, and the **power at its port**.

**Questions of Part 1 (increment 4.1):**
1. How much of the incident power density does a receive antenna turn into port power, and how does that depend on
   frequency under two modelling laws? (section 3)
2. For which ranges is that formula valid at all? The far field. (section 4)
3. Across one chirp, how much does the port power change from the antenna's frequency dependence alone? (section 5)
4. Two targets: coherent against incoherent port power. (section 6)
5. Why must each echo be scaled at its own echo frequency before the echoes are added? (section 7)
6. How large is the numerical error, and what does the bound not cover? (section 8)

**Four different quantities, kept apart throughout:**

| Quantity | Symbol | Unit | Where it lives |
|---|---|---|---|
| incident power density of the arriving wave | $Q_i$ | W/m² | in space, at the aperture plane (Stage 3) |
| available power | $P_{av,i}$ | W | at the antenna port, for a matched load |
| delivered power | $P_{del,i}$ | W | into the load, with the mismatch factor $q_m$ |
| port power-wave phasor | $b$ | W$^{1/2}$ | complex bookkeeping amplitude relative to the transmitted phase |

**What this notebook does NOT show.** The phasor $b$ is **not** an IF or beat signal, **not** a mixer output and
**not** a voltage. It contains no noise, no filter and no sampling. Forming a product with the transmitted signal is
Stage 5. The port voltage is increment 4.2 and noise is 4.3. Every number is **SYNTHETIC** (EXAMPLE parameters, not
laboratory hardware).

Record (derivation, predictions, tests): `docs/reviews/4.1_receive_antenna_validation.md`.
""")

code(import_cell())

code(r"""
import math
import numpy as np
import matplotlib.pyplot as plt
from fractions import Fraction as F
from fmcwsim import waveform as wf, transmitter as tx, antenna as an, radar_equation as rq
from fmcwsim import stage3 as s3, receiver as rx
EPS = np.finfo(float).eps
C0 = 299_792_458.0
# EXAMPLE transmit chain of NB-B1/NB-B2 (not laboratory hardware): A_in 0.3, R_load 50 ohm, G_PA 13 dB, D 20 dBi, eta 0.8
cfg = tx.TxConfig(gain_db=13.0, phase_rad=0.7, R_load=50.0)
ant = an.AntennaConfig(20.0, 0.8)
A_in = 0.3
SAW = wf.make_waveform(wf.example_lab_like())          # sawtooth 2.1475 GHz + 505 MHz in 20 ms
TRI = wf.TriangleFMCW(2.1475e9, 505e6, 20e-3)
SFCW = wf.example_sfcw_band_matched()
CW24 = wf.CWWaveform(2.4e9)
TS = s3.TargetSpec
def stage3(w, targets, t, **kw):
    return s3.simulate(s3.Stage3Config(w, cfg, ant, A_in, tuple(targets), **kw), t)
# EXAMPLE receive antenna: 10 dBi (G_r = 10) stated at f_ref = 2.4 GHz; ASSUMED aperture sizes (largest dimension)
RX_A = rx.ReceiveAntennaConfig(10.0, 2.4e9, 'constant_gain', aperture_size_m=0.22, aperture_size_source='ASSUMED')
RX_B = rx.ReceiveAntennaConfig(10.0, 2.4e9, 'constant_aperture', aperture_size_m=0.22, aperture_size_source='ASSUMED')
D_TX = 0.60      # ASSUMED largest dimension of the 20 dBi transmit aperture [m] (not measured)
print('EIRP of the EXAMPLE chain:', stage3(CW24, [TS(10.0)], 0.0031).eirp_w, 'W;  G_t =', ant.gain)
""")

md(r"""
## 2. The model (increment 4.1)

* **Effective aperture** (Richards (1.11)–(1.12), PDF p. 49, visually verified). (1.11) defines $A_e = P/W$, the
  power delivered to the load over the incident power density. (1.12) relates $G = 4\pi A_e/\lambda^2$, which gives
  $$A_{e0}(f) = \frac{\lambda(f)^2\,G_r(f)}{4\pi},\qquad \lambda = c/f .$$
  * $A_{e0}$ is the **matched, co-polarized** aperture.
  * $G_r$ is the receive-antenna gain, efficiency included, at the frequency of the incident wave.
* **Mismatch and polarization: project convention.**
  * $q_p$ is the polarization loss factor and $q_m = 1-|\Gamma_a|^2$ the mismatch factor (load $= R_{ref}$ of 4.2).
    Both are inputs in $[0,1]$ with **zero phase**.
  * $P_{av,i} = Q_i\,q_p\,A_{e0}(f_{echo,i})$ and $P_{del,i} = q_m P_{av,i}$.
  * The textbook general form with these factors is attributed to Balanis, which is not in the library: **unverified
    source**, not used.
* **Frequency laws** (modelling choices; an antenna does not "have" one):
  * (a) constant gain: $A_{e0}\propto f^{-2}$;
  * (b) constant aperture: $G_r\propto f^2$.
  * They agree at $f_{ref}$.
* **Echo frequency.** Every target is evaluated at **its** echo frequency
  $f_{echo,i} = f_{tx} - \text{offset}_i = (1-\dot\tau_i)\,f(t-\tau_i)$, not at the transmitted frequency.
* **Port power-wave phasor:** $b = \sum_i k_i\,a_i\,e^{-jL_i}$, with $k_i=\sqrt{q_p A_{e0}(f_{echo,i})}$. It uses the
  Stage 3 amplitudes $a_i$ and stable lags $L_i$. With the peak convention $P = |b|^2/2$.
* **The receive antenna is independent of the transmit antenna.** "Same antenna" (reciprocity, law (a) with
  $G_r = G_t$) is used only where it is stated (section 3, Richards (2.8) identity).
""")

md(r"""
## 3. Q1: aperture against frequency under the two laws

* **Question.** For a 10 dBi receive antenna stated at 2.4 GHz, what is $A_{e0}$ across the EXAMPLE sweep
  (2.1475–2.6525 GHz)?
* **Prediction (record P1–P3, written before any run).**
  * Law (a): $A_{e0}(f_{min})/A_{e0}(f_{max}) = (2.6525/2.1475)^2 = 1.52561$ (1.834 dB).
  * Law (b): flat at $\lambda_{ref}^2 G_{ref}/(4\pi) = 0.0124168$ m².
  * The laws agree at 2.4 GHz.
  * For $G = 80$ at 2.4 GHz, $A_{e0} = 0.0993343$ m².
* **Variables and units.** $f$ [GHz]; $A_{e0}$ [m²] (log axis); $G_r$ [-].
* **Assumptions and validity domain.** Boresight, matched, co-polarized, passive linear antenna; plane wave from the
  far field (section 4).
* **Numerical limits.** Rounding only (a few ε).
""")

code(r"""
f = np.linspace(1.5e9, 3.0e9, 301)
fig, axs = plt.subplots(1, 2, figsize=(12, 3.8))
for A_, lab in ((RX_A, '(a) constant gain'), (RX_B, '(b) constant aperture')):
    axs[0].semilogy(f/1e9, A_.effective_aperture(f, C0), label=lab)
    axs[1].plot(f/1e9, 10*np.log10(A_.gain_at(f, C0)), label=lab)
for ax in axs:
    ax.axvspan(2.1475, 2.6525, color='0.9', label='EXAMPLE sweep'); ax.axvline(2.4, color='0.5', ls=':', lw=0.8)
axs[0].set(xlabel='frequency f [GHz]', ylabel=r'$A_{e0}$ [m$^2$]', title='Q1: matched co-polarized aperture, G_ref = 10 at 2.4 GHz')
axs[1].set(xlabel='frequency f [GHz]', ylabel=r'$G_r$ [dBi]', title='Q1b: gain implied by each law')
axs[0].legend(fontsize=8); axs[1].legend(fontsize=8); fig.tight_layout(); plt.show()
fa = np.array([2.1475e9, 2.6525e9])
ra = RX_A.effective_aperture(fa, C0)
print(f'law (a): A_e0 {ra[0]:.6g} -> {ra[1]:.6g} m^2, ratio {ra[0]/ra[1]:.6f} ({10*np.log10(ra[0]/ra[1]):.4f} dB)')
print(f'law (b): A_e0 = {float(RX_B.effective_aperture(2.4e9, C0)):.6g} m^2 at every f')
print(f'G = 80 at 2.4 GHz: A_e0 = {float(rx.ReceiveAntennaConfig(80.0, 2.4e9).effective_aperture(2.4e9, C0)):.7f} m^2')
""")

md(r"""
**Interpretation.**
* Law (a) collects 1.83 dB less power density across the sweep, because $\lambda^2$ shrinks.
* Law (b) keeps the collecting area fixed, so its gain must rise as $f^2$.
* Real antennas lie between these laws, or elsewhere: matching, pattern and efficiency all change with frequency.

**Valid inferences.** "Under law (a) the port power of a fixed incident density varies by 1.83 dB across this sweep."

**Invalid inferences.**
* That the laboratory antenna follows either law: no antenna data are used.
* That 1.83 dB is a measured effect.
""")

md(r"""
## 4. Q2: where is $A_{e0}$ valid? The far field (declared aperture sizes)

* **Question.** At which ranges is the plane-wave aperture formula applicable, for the EXAMPLE antennas?
* **Criterion.** $R \ge 2d^2/\lambda$ (`radar_equation.far_field_distance`), where $d$ is the **largest** dimension
  of the aperture.
  * It is checked for the receive **and** the transmit antenna: both are co-located with the target.
  * $d$ is **declared** (here ASSUMED: $d_t = 0.60$ m, $d_r = 0.22$ m). The far field is **never inferred from the
    gain**. Without a declared $d$ the check is reported as *not evaluated*.
* **Prediction (record §2.7, P13).**
  * For the transmit antenna, $G = 80$ (19.03 dBi), and an aperture efficiency $\rho$ = 0.7 referred to the
    **gain** (Mahafza (2.111)) gives a square diagonal of 0.595 m at 2.1475 GHz. Hence $d_t = 0.60$ m and a TX
    threshold of 5.16 m at $f_0$, 5.76 m at 2.4 GHz and 6.37 m at $f_{max}$.
  * Alternative convention: $\rho$ referred to the **directivity** ($D$ = 100, 20 dBi) gives $d$ = 0.666 m and a
    threshold of 7.84 m at $f_{max}$. The 8 m scene would then keep only 0.16 m of margin.
  * The declared size is itself derived from the gain through an ASSUMED $\rho$ and shape. The flag is not inferred
    from the gain, but the declared size is.
  * RX: 0.856 m at $f_{max}$.
  * The Stage 3 EXAMPLE ranges 1.5–2.31 m are therefore **inside** the TX near-field region at every sweep frequency.
  * (The 4.0 plan used the side of the square instead of its diagonal, which halves the threshold. The record
    corrects this.)
* **Variables.** $f$ [GHz]; threshold [m]; EXAMPLE ranges [m].
* **Assumptions.** The $2d^2/\lambda$ rule is a conventional, approximate boundary, not a sharp physical transition.
  The model uses the conservative $f_{hi} = f_{max}\cdot(c+|v|)/(c-|v|)$ for every instant.
  * It also requires $R \ge 10\lambda(f_{hi})$ (1.13 m here). This floor is a **project convention**, added after
    review R4.1-01, with source UNVERIFIED. It stops a small declared aperture from certifying "far field" a few
    wavelengths away. For $d \ge \lambda/2$, $2d^2/\lambda$ already implies $R \ge d$.
  * Meaning of the flag: "far field" here means only these two criteria. It is not a certificate of plane-wave
    incidence.
* **Numerical limits.** The comparison $R \ge$ threshold is resolved to the rounding of $R_{refl}$ (a few ε). Where
  Stage 3 refuses the range, or the instant is not finite, the flag is meaningless and `domain_defined` is False.
""")

code(r"""
fig, ax = plt.subplots(figsize=(8.5, 3.8))
for d_, lab in ((D_TX, 'TX, d = 0.60 m (ASSUMED)'), (0.22, 'RX, d = 0.22 m (ASSUMED)')):
    ax.plot(f/1e9, [rq.far_field_distance(d_, C0/fi) for fi in f], label='2 d$^2$/$\\lambda$ ' + lab)
for R_, c_ in ((1.5, 'C3'), (2.31, 'C3'), (8.0, 'C2'), (10.0, 'C2')):
    ax.axhline(R_, color=c_, ls='--', lw=0.8)
    ax.text(1.52, R_ + 0.1, f'{R_} m ' + ('(Stage 3 EXAMPLE)' if R_ < 3 else '(4.1 EXAMPLE)'), fontsize=8, color=c_)
ax.axvspan(2.1475, 2.6525, color='0.9')
ax.set(xlabel='frequency f [GHz]', ylabel='range [m]', title='Q2: far-field thresholds against the EXAMPLE ranges'); ax.legend(fontsize=8)
fig.tight_layout(); plt.show()
# the indicator in the model: the Stage 3 EXAMPLE scene (1.5, 1.62, 2.31 m) and the 4.1 scene (8, 10 m), sawtooth
for name_, specs_ in (('Stage 3 EXAMPLE scene', [TS(1.5, 0.5), TS(1.62, -0.3, 0.7*np.exp(1j), 2.0), TS(2.31, 0.0, 0.4*np.exp(-2j), 0.5)]),
                      ('4.1 EXAMPLE scene', [TS(8.0, 0.5), TS(10.0, -0.3, np.exp(0.3j))])):
    p_ = rx.port_quantities(stage3(SAW, specs_, np.array([0.0031, 0.0123])), RX_A, tx_aperture_size_m=D_TX)
    for i_, s_ in enumerate(specs_):
        print(f'{name_}: R = {s_.range_m:5.2f} m  TX threshold {p_.far_field_threshold_tx_m[i_]:.4f} m  '
              f'RX threshold {p_.far_field_threshold_rx_m[i_]:.4f} m  -> out of domain: {bool(p_.out_of_domain[i_, 0])}')
""")

md(r"""
**Interpretation.**
* With these declared sizes, every Stage 3 EXAMPLE geometry is **outside the model domain** of the aperture formula.
  The formula still returns a number there; the number is not trustworthy.
* That is why the rest of this notebook uses 8 m and 10 m.
* The receive antenna (small) is not the limit; the 20 dBi transmit aperture is.

**Valid inferences.** "For an aperture of largest dimension 0.60 m, the 1.5 m scene is not in the far field."

**Invalid inferences.**
* That the laboratory antenna has $d$ = 0.60 m: it is ASSUMED.
* That results beyond the threshold are accurate: far field is necessary, not sufficient. Pattern, clutter and
  multipath are still not modelled.
""")

md(r"""
## 5. Q3: port power over a chirp; the reset; antenna memory

* **Question.** One stationary target at 10 m. Across a sweep, how does $P_{av}$ change because of $A_{e0}(f_{echo})$
  alone?
* **Prediction (record P8, P9, P17).**
  * Sawtooth, law (a): over each ramp $P_{av}$ falls by 1.834 dB ($f_{echo}$ goes from $f_0$ to $f_0+B$). At the
    reset, seen at the radar at $nT_{rep}+\tau$, it jumps back up.
  * Law (b): flat.
  * Triangle, law (a): down and up, without a jump.
  * Antenna memory: the model switches $A_{e0}$ **instantly** at the jump. With an *illustrative* memory
    $\tau_a = 1$ µs, the instants up to 1 µs after the reset are flagged **out of domain**.
* **Variables.** reception instant $t$ [ms] and [µs]; $P_{av}$ [dBm].
* **Assumptions.** Quasi-stationary evaluation: the antenna response changes negligibly over $\sqrt S$ = 0.159 MHz.
  $\tau_a$ = 1 µs is **not** a property of any antenna; there is no universal value. No transient is simulated: the
  flag only marks where the instantaneous-switch idealization is not to be trusted.
* **Numerical limits.**
  * The Stage 3 mask removes about $10^{-16}$ s around the delayed reset.
  * The flag edges are resolved to about $16\varepsilon\max(|t|,T_{rep})$.
  * The window is converted to emission time with the conservative factor $(c+|v|)/(c-|v|)$.
""")

code(r"""
t5 = np.linspace(0.0, 0.045, 9001)
tgt = [TS(10.0)]
r5s, r5t = stage3(SAW, tgt, t5), stage3(TRI, tgt, t5)
dBm = lambda P_: 10*np.log10(P_/1e-3)
fig, axs = plt.subplots(1, 2, figsize=(13, 3.9))
axs[0].plot(t5*1e3, dBm(rx.port_quantities(r5s, RX_A).available_power_w[0]), label='sawtooth, law (a)')
axs[0].plot(t5*1e3, dBm(rx.port_quantities(r5s, RX_B).available_power_w[0]), label='sawtooth, law (b)')
axs[0].plot(t5*1e3, dBm(rx.port_quantities(r5t, RX_A).available_power_w[0]), label='triangle, law (a)', alpha=0.8)
tau10 = 20.0 / C0
for n_ in (1, 2):
    axs[0].axvline((n_*SAW.T_rep + tau10)*1e3, color='0.5', ls=':', lw=0.8)
axs[0].set(xlabel='reception instant t [ms]', ylabel=r'$P_{av}$ [dBm]', title='Q3: port power, one target at 10 m (G_r = 10)'); axs[0].legend(fontsize=8)
# zoom on the reset seen at the radar, with an ILLUSTRATIVE antenna memory of 1 us
tz = SAW.T_rep + tau10 + np.linspace(-2e-6, 4e-6, 1201)
RX_M = rx.ReceiveAntennaConfig(10.0, 2.4e9, 'constant_gain', memory_s=1e-6)
pz = rx.port_quantities(stage3(SAW, tgt, tz), RX_M)
xz = (tz - SAW.T_rep - tau10)*1e6
axs[1].plot(xz, dBm(pz.available_power_w[0]), 'C0.', ms=2)
fl = pz.antenna_memory_flag[0]
axs[1].fill_between(xz, 0, 1, where=fl, color='C3', alpha=0.25, transform=axs[1].get_xaxis_transform(), label=r'out of domain ($\tau_a$ = 1 µs, illustrative)')
axs[1].set(xlabel=r'$t - (T_{rep} + \tau)$ [µs]', ylabel=r'$P_{av}$ [dBm]', title='Q3b: the reset; instantaneous switch in the model'); axs[1].legend(fontsize=8)
fig.tight_layout(); plt.show()
Pa = rx.port_quantities(r5s, RX_A).available_power_w[0]
i0, i1 = np.searchsorted(t5, tau10 + 1e-4), np.searchsorted(t5, SAW.T_rep + tau10 - 1e-4)
print(f'sawtooth law (a): drop over the ramp {dBm(Pa[i0]) - dBm(Pa[i1]):.4f} dB (prediction 1.834 dB minus the 0.1 ms margins)')
print(f'flagged span {fl.sum()*(tz[1]-tz[0])*1e6:.3f} us for tau_a = 1 us; quasi-stationary diagnostic: {pz.quasi_stationary["relative_aperture_change_f_min"]:.3e} (relative A_e0 change over sqrt(S))')
""")

md(r"""
**Interpretation.**
* The antenna's frequency dependence alone imprints a slow 1.8 dB power ramp on the echo, synchronous with the
  sweep, with a step at each reset (law (a)).
* Under law (b) there is no ramp.
* At the step the model's answer is an idealization. A real antenna has a response time, and the flag marks the
  instants where the idealization is not trusted, for whatever $\tau_a$ the user declares.

**Valid inferences.** "Under law (a), the port power of a stationary target follows the sweep."

**Invalid inferences.**
* That this ramp is visible in a beat signal or in an ADC record: the mixer, filter and ADC are Stages 5–7.
* That 1 µs describes any antenna.
* That the flagged interval is where a transient *happens*: nothing is simulated there.
""")

md(r"""
## 6. Q4: two targets, coherent against incoherent port power

* **Question.** Targets at 8 m (receding 0.5 m/s) and 10 m (approaching 0.3 m/s), CW at 2.4 GHz, $G_r$ = 10. How
  does the coherent port power $|b|^2/2$ compare with the sum $\sum_i P_{av,i}$?
* **Prediction (record P10).**
  * $(\sqrt{P_1}-\sqrt{P_2})^2 \le |b|^2/2 \le (\sqrt{P_1}+\sqrt{P_2})^2$, that is from 3.574×10⁻⁹ W to
    7.417×10⁻⁸ W at the start.
  * It oscillates at the relative Doppler rate $2(v_1-v_2)/\lambda$ = 12.8 Hz.
  * The incoherent sum changes only slowly, as the ranges change.
* **Variables.** $t$ [s]; powers [W] (log axis).
* **Assumptions.** CW, constant velocities, far field (8 m and 10 m are beyond 5.76 m at 2.4 GHz for $d_t$ = 0.60 m),
  zeroth order in $v/c$ for the amplitudes.
* **Numerical limits.** The bound on $b$ is absolute. At the lower interference bound (near a null) $|b|^2/2$ has
  no relative accuracy.
""")

code(r"""
t6 = np.linspace(0.0, 0.5, 5001)
sc6 = [TS(8.0, 0.5), TS(10.0, -0.3, np.exp(0.3j))]
p6 = rx.port_quantities(stage3(CW24, sc6, t6), RX_A, tx_aperture_size_m=D_TX)
P1_, P2_ = p6.available_power_w
fig, ax = plt.subplots(figsize=(10, 3.8))
ax.semilogy(t6, p6.coherent_available_power_w, lw=0.8, label=r'coherent $|b_{av}|^2/2$')
ax.semilogy(t6, p6.incoherent_available_power_w, lw=1.5, label=r'incoherent $\sum_i P_{av,i}$')
ax.semilogy(t6, (np.sqrt(P1_) - np.sqrt(P2_))**2, 'k:', lw=0.8, label='bounds of the interference')
ax.semilogy(t6, (np.sqrt(P1_) + np.sqrt(P2_))**2, 'k:', lw=0.8)
ax.set(xlabel='reception instant t [s]', ylabel='port power [W]', title='Q4: coherent vs incoherent port power (TX-referenced bookkeeping)')
ax.legend(fontsize=8); fig.tight_layout(); plt.show()
print(f'start: P1 = {P1_[0]:.6e} W, P2 = {P2_[0]:.6e} W; out of domain anywhere: {bool(p6.out_of_domain.any())}')
lam24 = C0/2.4e9
print(f'relative Doppler rate 2 (v1 - v2) / lambda = {2*0.8/lam24:.3f} Hz')
""")

md(r"""
**Interpretation.**
* The two echoes add as fields. The port power swings between the two bounds as their relative phase turns, while
  the incoherent sum stays put.
* "Add the powers" is right only on average over the relative phase (Stage 3, Part 4).

**This time variation is TX-referenced bookkeeping. Its time variation is Stage 5 material** (record P-12). No
mixer, IF or beat signal exists in this notebook. The 12.8 Hz is a property of the relative phase of two waves, not
a measured spectrum.

**Valid inferences.** "Two coherent echoes give a port power anywhere between the bounds."

**Invalid inferences.** Detection, range or velocity estimation; that the oscillation is an IF signal.
""")

md(r"""
## 7. Q5: each echo at its own frequency, before the sum

* **Question.** Why can the port phasor not be computed as (one aperture) × (Stage 3 phasor $z$)?
* **Setting.** Sawtooth, stationary targets at 8 m and 10 m. Their delays differ by $\Delta\tau$ = 13.3 ns. For
  13.3 ns after each reset (seen at the radar), the 8 m echo already carries the **new** ramp ($f_{echo} \approx f_0$),
  while the 10 m echo still carries the **end** of the old one ($f_{echo}\approx f_0+B$).
* **Prediction (record P14, P15).**
  * In that window, $A_{e0}$ of the two echoes differs by 1.526×.
  * $|b - \bar k z|$ is many times the numerical bound.
  * Outside the window the two apertures differ by only $2S\Delta\tau/f \approx 3\times10^{-7}$ (relative).
* **Variables.** $t - T_{rep}$ [ns]; $A_{e0}$ [m²]; the ratio $|b-\bar k z|$ / bound [-] (log axis).
* **Assumptions and validity domain.**
  * Stationary targets, law (a).
  * The far field is not evaluated here: no sizes are declared, and 8 m and 10 m are inside the domain for the
    section 4 declarations.
  * The quasi-stationary evaluation is applied right up to the reset. The model switches $A_{e0}$ instantly
    (section 5).
* **Numerical limits.** The instants whose delayed time lies on a reset are masked by Stage 3 (NaN, gaps).
""")

code(r"""
sc7 = [TS(8.0), TS(10.0, 0.0, np.exp(1.1j))]
t1_, t2_ = 16.0/C0, 20.0/C0
t7 = SAW.T_rep + np.linspace(t1_ - 5e-9, t2_ + 5e-9, 801)
r7 = stage3(SAW, sc7, t7)
p7 = rx.port_quantities(r7, RX_A)
kbar = np.mean(np.sqrt(p7.available_aperture_m2), axis=0)
ratio = np.abs(p7.available_phasor - kbar*r7.phasor) / p7.available_phasor_error_bound
x7 = (t7 - SAW.T_rep)*1e9
fig, axs = plt.subplots(1, 2, figsize=(13, 3.8))
axs[0].plot(x7, p7.effective_aperture_m2[0], label='8 m echo'); axs[0].plot(x7, p7.effective_aperture_m2[1], label='10 m echo')
axs[0].set(xlabel=r'$t - T_{rep}$ [ns]', ylabel=r'$A_{e0}(f_{echo,i})$ [m$^2$]', title='Q5: aperture seen by each echo across a reset'); axs[0].legend(fontsize=8)
axs[1].semilogy(x7, ratio, 'C2'); axs[1].axhline(1.0, color='0.5', ls=':')
axs[1].set(xlabel=r'$t - T_{rep}$ [ns]', ylabel=r'$|b - \bar k\,z|$ / bound', title='Q5b: error of "one aperture times z"')
for ax in axs:
    ax.axvspan(t1_*1e9, t2_*1e9, color='0.9')
fig.tight_layout(); plt.show()
win7 = (t7 > SAW.T_rep + t1_ + 1e-10) & (t7 < SAW.T_rep + t2_ - 1e-10) & ~r7.uncertain
print(f'inside the window: A_e0 ratio {np.nanmedian(p7.effective_aperture_m2[0, win7]/p7.effective_aperture_m2[1, win7]):.5f}; '
      f'min |b - kbar z| / bound = {np.nanmin(ratio[win7]):.3g}')
""")

md(r"""
**Interpretation.**
* Each echo must be scaled at its own echo frequency **before** the echoes are added.
* Scaling the summed Stage 3 phasor by one aperture is wrong by far more than the numerical bound in the reset
  window. Outside it, the mistake is much smaller, but it is still not zero.
* The same reasoning forbids using the transmitted frequency $f_{tx}(t)$ instead of $f_{echo,i}$. At 10 m they
  differ by $S\tau$ = 1.68 kHz, a 1.4×10⁻⁶ relative change of $A_{e0}$.

**Valid inferences.** "Per-target scaling is required; a scene-wide aperture is an approximation."

**Invalid inferences.** That the 13 ns window is observable in this notebook's quantities as a measurement. It is a
property of the model's bookkeeping.
""")

md(r"""
## 8. Q6: the numerical error bound, and what it does not cover

* **Question.** How large is the bound of the port phasor, against $|t|$?
* **Prediction (record §3, P18).**
  * The port bound is (largest $k_i$) × (Stage 3 bound) plus small rounding and echo-frequency terms. The
    echo-frequency term is $\sum_i a_i|\delta k_i|$, with $\delta f$ of the order of
    $S\cdot64\,\varepsilon\max(|t|,T_{rep})$.
  * So the **relative** bound (bound / $\sum k_i a_i$) tracks the Stage 3 relative bound.
  * It is checked against exact rational arithmetic in the tests, with 0 violations.
* **Variables.** $|t|$ [s] (log); relative bound [-] (log); $\delta f_{echo}/f_{echo}$ [-].
* **Not covered (model error).** The far-field and frequency-law choices, zeroth order in $v/c$, the delay-model
  approximations, quasi-stationarity, and the antenna idealizations. The bound says how well the code evaluates
  the **selected** model, never how good the model is.
""")

code(r"""
T0 = np.logspace(-2, 5, 15)
sc8 = [TS(8.0, 0.5), TS(10.0, -0.3, np.exp(0.3j))]
fig, ax = plt.subplots(figsize=(9, 3.8))
for w_, lab, c_ in ((SAW, 'sawtooth', 'C0'), (SFCW, 'SFCW (continuous)', 'C1'), (CW24, 'CW 2.4 GHz', 'C2')):
    rel_b, rel_z, rel_f = [], [], []
    for t0_ in T0:
        n_ = 0 if w_ is CW24 else math.floor(t0_/w_.T_rep)
        tq = np.array([(t0_ if w_ is CW24 else n_*w_.T_rep) + 0.0031])
        specs_ = [TS(s_.range_m, s_.velocity_mps, s_.reflection, 1.0, float(tq[0])) for s_ in sc8]
        r_ = stage3(w_, specs_, tq); p_ = rx.port_quantities(r_, RX_A)
        rel_b.append(p_.available_phasor_error_bound[0] / np.sum(np.sqrt(p_.available_aperture_m2[:, 0])*r_.amplitudes[:, 0]))
        rel_z.append(r_.error_bound[0] / np.sum(r_.amplitudes[:, 0]))
        rel_f.append(np.max(p_.echo_frequency_error_hz[:, 0]/p_.echo_frequency_hz[:, 0]))
    ax.loglog(T0, rel_b, c_ + '-o', ms=3, label=f'{lab}: port bound / sum k a')
    ax.loglog(T0, rel_z, c_ + ':', label=f'{lab}: Stage 3 bound / sum a')
    ax.loglog(T0, rel_f, c_ + '--', lw=0.8, label=f'{lab}: delta f_echo / f_echo')
ax.set(xlabel='|t| [s]', ylabel='bound / sum k a  (not / |b|) [-]', title='Q6: numerical bounds (numerical error only, not model error)')
ax.legend(fontsize=7, ncol=1); fig.tight_layout(); plt.show()
""")

md(r"""
**Interpretation.**
* The port bound inherits the Stage 3 bound almost unchanged. The echo-frequency uncertainty is much smaller, and
  zero for SFCW and CW apart from rounding.
* Long absolute times cost accuracy exactly as in Stage 3, with no new loss.

**Valid inferences.** "At $|t| = 10^5$ s, the numerical error of the port phasor relative to $\sum_i k_i a_i$ (the
all-in-phase magnitude) is below the value shown." Relative to $|b|$ it is larger (about 2–3× in these scenes), and it
can be arbitrarily larger near a coherent null (review R4.1-04).

**Invalid inferences.** That the port power is *physically* accurate to that level (model error is not included);
that the bound is tight (it is sufficient, not tight).
""")

md(r"""
## 9. Checks of Part 1 (independent recomputations; SYNTHETIC)
""")

code(r"""
checks = []
def chk(name, ok, detail): checks.append((name, 'PASS' if ok else 'FAIL', detail))
lam24 = C0/2.4e9
chk('A_e0(2.4 GHz, G = 80) = 0.0993343 m^2', abs(float(rx.ReceiveAntennaConfig(80.0, 2.4e9).effective_aperture(2.4e9, C0)) - lam24**2*80/(4*math.pi)) <= 4*EPS*0.1
    and abs(lam24**2*80/(4*math.pi)/0.0993343 - 1) < 1e-6, 'P1')
chk('law (a) ratio = (f_max/f_min)^2 = 1.52561', abs(ra[0]/ra[1] - float((F(2.6525e9)/F(2.1475e9))**2)) <= 16*EPS*ra[0]/ra[1], 'P2')
same = rx.ReceiveAntennaConfig.same_as_tx(ant, 2.4e9)
r10 = stage3(CW24, [TS(10.0)], np.array([0.0031]))
P28 = r10.eirp_w*80.0*lam24**2/((4*math.pi)**3*10.0**4)
chk('same antenna at 10 m = Richards (2.8)', abs(rx.port_quantities(r10, same).available_power_w[0, 0]/P28 - 1) <= 64*EPS, 'P6')
chk('far-field thresholds 6.3704 m (TX) and 0.8564 m (RX) at f_max', abs(rq.far_field_distance(D_TX, C0/SAW.f_max) - 6.3704) < 1e-4
    and abs(rq.far_field_distance(0.22, C0/SAW.f_max) - 0.8564) < 1e-4, 'P13')
p15 = rx.port_quantities(stage3(SAW, [TS(1.5)], np.array([0.0031])), RX_A, tx_aperture_size_m=D_TX)
chk('Stage 3 EXAMPLE 1.5 m flagged out of domain', bool(p15.out_of_domain[0, 0]) and not bool(p15.far_field_tx[0, 0]), 'P7')
lo6, hi6 = (np.sqrt(P1_) - np.sqrt(P2_))**2, (np.sqrt(P1_) + np.sqrt(P2_))**2
chk('two targets: coherent power within the interference bounds', bool(np.all(p6.coherent_available_power_w >= lo6*(1 - 64*EPS))
    and np.all(p6.coherent_available_power_w <= hi6*(1 + 64*EPS))), 'P10')
chk('flagged span = tau_a within one grid step', abs(fl.sum()*(tz[1] - tz[0]) - 1e-6) <= (tz[1] - tz[0]), 'P17')
chk('law (b) flat over the chirp', float(np.nanmax(rx.port_quantities(r5s, RX_B).available_power_w[0]/r5s.power_densities[0])
    / np.nanmin(rx.port_quantities(r5s, RX_B).available_power_w[0]/r5s.power_densities[0]) - 1) <= 4*EPS, 'P9')
# CW, one stationary target: exact phasor from exact rationals (delay 2R/c, lag 2 pi frac(f0 tau) - arg Gamma)
g_ = 0.6*np.exp(0.4j); R_ = 9.3
tq = np.array([0.0031, 123.4567])
pq = rx.port_quantities(stage3(CW24, [TS(R_, 0.0, g_, 2.0)], tq), RX_A)
cyc = F(2.4e9)*2*F(R_)/F(C0)
L_ex = 2*math.pi*float(cyc - math.floor(cyc)) - np.angle(g_)
a_ex = math.sqrt(2*r10.eirp_w*abs(g_)**2*2.0/((4*math.pi)**2*float(F(C0)*(2*F(R_)/F(C0))/2)**4))
b_ex = lam24*math.sqrt(10.0/(4*math.pi))*a_ex*np.exp(-1j*L_ex)
chk('CW phasor against exact rationals within the bound', bool(np.all(np.abs(pq.available_phasor - b_ex) <= pq.available_phasor_error_bound)), 'T5 subset')
chk('per-target scaling observable in the reset window', bool(np.nanmin(ratio[win7]) > 100), 'P15')
chk('labels: SYNTHETIC, scope excludes IF / mixer', p6.label == 'SYNTHETIC' and 'NOT an IF' in p6.scope and 'mixer' in p6.scope, 'T19')
for c_ in checks: print(f'[{c_[1]}] {c_[0]}  ({c_[2]})')
print('ALL PASS' if all(c_[1] == 'PASS' for c_ in checks) else 'SOME CHECKS FAILED')
""")

md(r"""
## 10. Part 1 summary: validity and limits

| Topic | Status |
|---|---|
| Effective aperture, available and delivered power, port power-wave phasor | implemented (4.1), SYNTHETIC |
| Sources | Richards (1.11), (1.12), (2.7)–(2.8) visually verified; the general form with $q_m$, $q_p$ is UNVERIFIED (Balanis not available); $q_m$, $q_p$ are a project convention with zero phase |
| Frequency laws | constant gain or constant aperture: modelling choices, not antenna data |
| Far field | evaluated only from DECLARED sizes (ASSUMED here); the Stage 3 EXAMPLE scenes (1.5–2.31 m) are out of domain for $d_t$ = 0.60 m |
| Antenna memory | optional indicator; no transient simulated; no universal $\tau_a$ |
| Accuracy | absolute numerical bound with respect to the selected model, tested against exact rationals, not proved; no model error |
| Carried from Stage 3 | S-01 and S-02 (only stable lags used), echo-snap zone (masked), zeroth order in $v/c$, SFCW 'coherent' beyond ~$10^5$ s |
| Not in Part 1 | voltage, reference impedance, receive-chain gain and insertion phase (4.2); noise and SNR (4.3); mixer, IF, filter, ADC, DSP (Stages 5–8) |

Stage 4 is **not** complete. Part 2 (increment 4.2) follows.
""")

# =====================================================================================================================
# PART 2 — increment 4.2
# =====================================================================================================================
md(r"""
# Part 2 — increment 4.2: the voltage at the receiver port and an ideal linear receive chain

**Questions of Part 2:**
7. How do available power, delivered power and port voltage depend on the mismatch factor $q_m$? (section 11)
8. For a given delivered power, what are the peak and RMS voltages, and how do they depend on $R_{ref}$? (section 12)
9. Along an ideal chain, how do power gain in dB and voltage amplitude scale, and when do they differ? (section 13)
10. What does a constant insertion phase do to the phasor and to the power? (section 14)

**Six different quantities, kept apart:**

| Quantity | Symbol | Unit |
|---|---|---|
| available antenna power | $P_{av}$ | W |
| delivered port power | $P_{del}=\lvert b_{del}\rvert^2/2$ | W |
| complex TX-referenced voltage amplitude (peak) | $\tilde v$ | V |
| peak voltage | $V_{peak}=\lvert\tilde v\rvert$ | V |
| RMS voltage | $V_{rms}=V_{peak}/\sqrt2$ | V |
| instantaneous real RF waveform | $v(t)=\mathrm{Re}\{\tilde v\,e^{j\varphi_{TX}(t)}\}$ | V, **not computed** |

**The model (record `docs/reviews/4.2_rx_chain_validation.md`, section 3):**
* Port: $\tilde v_{port}=\sqrt{R_{ref}}\;b_{del}$, from the peak convention $P=V_{peak}^2/(2R)$ of Stage 2. The
  **delivered** phasor is used because the load $R_{ref}$ dissipates $P_{del}=q_m P_{av}$, not $P_{av}$.
* $q_m$, $q_p$ keep the 4.1 **zero-phase** convention; the phase of a physical mismatch is not inferred from $q_m$.
* Stage $k$ (matched, real reference impedances $R_{k-1}\to R_k$, power gain $G_k>0$, phase lag $\theta_k$):
  $$\tilde v_k=\sqrt{G_k R_k/R_{k-1}}\;e^{-j\theta_k}\,\tilde v_{k-1}.$$
  Hence $G_{total}=\prod G_k$, $G_{total,dB}=\sum G_{k,dB}$, and a **power** factor is never a **voltage** factor.
* $\theta_k$ is a phase **lag** (arg decreases by $\theta_k$), constant over the band (an idealization, not a delay),
  and it is not added to the target lags $L_i$.

**What Part 2 does NOT show.** $\tilde v$ is a bookkeeping amplitude relative to the transmitted phase. It is
**not** an IF or beat signal and **not** a mixer output (Stage 5). No noise (4.3), no filter (Stage 6), no sampling
(Stage 7), no compression. **No receiver delay** (section 15). Every number is **SYNTHETIC**: EXAMPLE parameters,
not laboratory hardware.
""")

code(r"""
from fmcwsim import rx_chain as rc
# EXAMPLE scene of 4.1 (sawtooth, targets at 8 m and 10 m) at one instant; RX antenna RX_A with ASSUMED sizes
SC2 = [TS(8.0, 0.5), TS(10.0, -0.3, np.exp(0.3j))]
t2 = np.array([0.0031])
r2 = stage3(SAW, SC2, t2)
def port2(qm=1.0, qp=1.0):
    a_ = rx.ReceiveAntennaConfig(10.0, 2.4e9, 'constant_gain', mismatch=qm, polarization=qp,
                                 aperture_size_m=0.22, aperture_size_source='ASSUMED')
    return rx.port_quantities(r2, a_, tx_aperture_size_m=D_TX)
EX_CHAIN = rc.ReceiverChainConfig(50.0, (rc.RxStage.from_db('LNA', 20.0),
                                         rc.RxStage.from_db('cable', -3.0),
                                         rc.RxStage('1:4 transformer', 1.0, r_out_ohm=200.0),
                                         rc.RxStage('phase stage', 1.0, insertion_phase_rad=math.pi/3)))
dBm2 = lambda P: 10*np.log10(np.asarray(P)/1e-3)
dBV2 = lambda V: 20*np.log10(np.asarray(V))
p2 = port2()
rc0 = rc.receive_chain(p2, rc.ReceiverChainConfig(50.0))
# review 4.2 R4.2-04: "no evaluated indicator fails" is NOT "valid"; say what was evaluated
print('instant defined:', bool(rc0.domain_defined_all[0]), '| no EVALUATED domain indicator fails:',
      bool(rc0.domain_defined_all[0] and not rc0.out_of_domain_any[0]), '| evaluated:', rc0.domain_evaluated,
      '(antenna memory NOT evaluated)')
print('delivered power', f'{float(p2.coherent_delivered_power_w[0]):.7e} W')
""")

md(r"""
## 11. Q7: available power, delivered power and the port voltage against $q_m$

* **Question.** For the EXAMPLE scene, how do $P_{av}$, $P_{del}$ and $V_{peak}$ change when the mismatch factor
  $q_m$ goes from 0 to 1?
* **Prediction (derived).** $P_{av}$ does not depend on $q_m$; $P_{del}=q_m P_{av}$ (a straight line through 0);
  $V_{peak}=\sqrt{2R_{ref}P_{del}}\propto\sqrt{q_m}$. At $q_m=0.5$: power $-3.01$ dB, voltage $\times0.7071$.
* **Variables and units.** $q_m$ [1]; power [nW]; $V_{peak}$ [mV] at $R_{ref}=50\ \Omega$.
* **Assumptions and validity domain.** Zero-phase $q_m$ (project convention); load $=R_{ref}$; EXAMPLE scene at 8 m
  and 10 m inside the far-field domain of the ASSUMED apertures; one instant.
* **Numerical limits.** Each value is within its absolute numerical bound (section 16): about $3\times10^{-6}$
  relative here, inherited from the accepted Stage 3 bound; far below the plotted resolution.
""")

code(r"""
qm_ = np.linspace(0.0, 1.0, 101)
Pav_ = np.array([float(port2(q).coherent_available_power_w[0]) for q in qm_])
res_ = [rc.receive_chain(port2(q), rc.ReceiverChainConfig(50.0)) for q in qm_]
Pdel_ = np.array([float(r_.port_power_w[0]) for r_ in res_])
Vpk_ = np.array([float(r_.port_voltage_peak_v[0]) for r_ in res_])
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
axs[0].plot(qm_, Pav_*1e9, label='available $P_{av}$'); axs[0].plot(qm_, Pdel_*1e9, label='delivered $P_{del}$')
axs[0].plot(qm_, qm_*Pav_[-1]*1e9, 'k:', lw=1, label='prediction $q_m P_{av}$')
axs[0].set(xlabel='$q_m$ [1]', ylabel='power [nW]', title='Q7: available against delivered power'); axs[0].legend(fontsize=8)
axs[1].plot(qm_, Vpk_*1e3, label='$V_{peak}$ from $b_{del}$')
axs[1].plot(qm_, np.sqrt(qm_)*Vpk_[-1]*1e3, 'k:', lw=1, label=r'prediction $\sqrt{q_m}\,V_{peak}(1)$')
axs[1].set(xlabel='$q_m$ [1]', ylabel='$V_{peak}$ [mV] at 50 $\\Omega$', title='Q7: port voltage'); axs[1].legend(fontsize=8)
plt.tight_layout(); plt.show()
print(f'q_m = 0.5: P_del/P_av = {Pdel_[50]/Pav_[50]:.15f};  V(0.5)/V(1) = {Vpk_[50]/Vpk_[-1]:.15f} (1/sqrt 2 = {1/math.sqrt(2):.15f})')
print('q_m = 0: P_del =', Pdel_[0], 'W, V =', Vpk_[0], 'V;  P_av =', f'{Pav_[0]:.4e} W (not zero)')
""")

md(r"""
* **Interpretation.** The available power is a property of the antenna and the incident wave; the delivered power
  and the voltage across the load fall with the mismatch. At $q_m=0$ the load receives nothing although power is
  available. A voltage computed from $P_{av}$ would be too large by $1/\sqrt{q_m}$.
* **Valid inferences.** For a zero-phase mismatch factor $q_m$, $P_{del}\propto q_m$ and $V\propto\sqrt{q_m}$ at a
  fixed $R_{ref}$.
* **Invalid inferences.** That $q_m$ determines the phase of the port voltage (a physical mismatch adds a phase
  that depends on $\arg\Gamma_a$, not modelled); that this is a measured antenna; that the voltage is an IF signal.
""")

md(r"""
## 12. Q8: peak and RMS voltage for a given delivered power; the role of $R_{ref}$

* **Question.** For delivered powers from 1 pW to 1 mW, what are $V_{peak}$ and $V_{rms}$ across 50 Ω and 75 Ω?
* **Prediction (derived).** $V_{peak}=\sqrt{2PR}$: a straight line of slope ½ in log–log; $V_{rms}=V_{peak}/\sqrt2$
  is 3.01 dB lower in $20\log_{10}$; at fixed $P$, 75 Ω gives $\sqrt{1.5}=1.2247$ times the 50 Ω voltage. The
  EXAMPLE port power 1.4051469×10⁻⁸ W gives 1.1853889 mV peak and 0.8381965 mV RMS at 50 Ω.
* **Variables and units.** $P$ [W] (log); $V$ [V] (log).
* **Assumptions and validity domain.** Sinusoid of mean power $P$ in a real resistance (peak convention of Stage 2);
  any positive $R$.
* **Numerical limits.** The curves are closed forms with relative rounding below $10^{-15}$. The EXAMPLE point
  carries the inherited bound of the port phasor, about $3\times10^{-6}$ relative (section 16). Neither is visible.
""")

code(r"""
P_ = np.logspace(-12, -3, 50)
fig, ax = plt.subplots(figsize=(7.5, 4.2))
for R_, ls_ in ((50.0, '-'), (75.0, '--')):
    ax.loglog(P_, rc.power_to_peak_voltage(P_, R_), ls_, color='C0', label=f'$V_{{peak}}$, {R_:.0f} $\\Omega$')
    ax.loglog(P_, rc.peak_to_rms(rc.power_to_peak_voltage(P_, R_)), ls_, color='C1', label=f'$V_{{rms}}$, {R_:.0f} $\\Omega$')
r50_ = rc.receive_chain(p2, rc.ReceiverChainConfig(50.0))
ax.plot([float(r50_.port_power_w[0])]*2, [float(r50_.port_voltage_peak_v[0]), float(r50_.port_voltage_rms_v[0])], 'ko',
        label='EXAMPLE scene (50 $\\Omega$)')
ax.set(xlabel='delivered power $P$ [W]', ylabel='voltage [V]', title='Q8: peak and RMS voltage against power')
ax.legend(fontsize=8); ax.grid(True, which='both', alpha=0.3); plt.show()
r75_ = rc.receive_chain(p2, rc.ReceiverChainConfig(75.0))
print(f'EXAMPLE: V_peak = {float(r50_.port_voltage_peak_v[0]):.7e} V, V_rms = {float(r50_.port_voltage_rms_v[0]):.7e} V (50 ohm)')
print(f'75/50 ohm voltage ratio = {float(r75_.port_voltage_peak_v[0]/r50_.port_voltage_peak_v[0]):.15f} (sqrt 1.5 = {math.sqrt(1.5):.15f})')
print(f'peak/RMS in dB: {20*math.log10(math.sqrt(2)):.4f} dB')
""")

md(r"""
* **Interpretation.** Voltage grows as the square root of power, and the same power gives a larger voltage across a
  larger resistance. "Peak" and "RMS" describe the same sinusoid; confusing them is a 3.01 dB error.
* **Valid inferences.** The conversion between a stated power and a stated voltage needs the resistance and the
  amplitude convention.
* **Invalid inferences.** That a higher $R_{ref}$ gives more power (it does not: same $P$); that a voltage number
  without $R$ and the peak/RMS convention is comparable with another.
""")

md(r"""
## 13. Q9: an EXAMPLE gain budget — power dB against voltage dB

* **Question.** Along the EXAMPLE chain (LNA 20 dB, cable −3 dB, ideal 1:4 impedance transformer 50 → 200 Ω, phase
  stage 0 dB with $\theta=\pi/3$), how do the delivered power and the peak voltage change after each stage?
* **Prediction (derived).** Power: −48.52 dBm at the port, then −28.52, −31.52, −31.52, −31.52 dBm (dB add, a
  transformer and a phase stage do not change power). Peak voltage in dBV: −58.52, −38.52, −41.52, **−35.50**,
  −35.50: power and voltage dB move together while the impedance is constant; the transformer adds
  $10\log_{10}(200/50)=+6.02$ dB to the voltage only. $G_{total}$ = 17 dB = 50.1187.
* **Variables and units.** Chain position; power [dBm]; peak voltage [dBV] ($20\log_{10}(V/1\,\mathrm{V})$).
* **Assumptions and validity domain.** Matched interfaces, linear, flat in the band, no compression, no noise; the
  stages are EXAMPLE values, not laboratory hardware.
* **Numerical limits.** The power ratios between stages are exact to a few rounding units; the absolute levels carry
  the inherited bound of about $3\times10^{-6}$ relative (section 16), i.e. about $10^{-5}$ dB.
""")

code(r"""
rb = rc.receive_chain(p2, EX_CHAIN)
names_ = ['port'] + [s_.name for s_ in EX_CHAIN.stages]
Pk_ = np.concatenate([rb.port_power_w, rb.stage_power_w[:, 0]])
Vk_ = np.concatenate([rb.port_voltage_peak_v, np.abs(rb.stage_voltage_phasor_v[:, 0])])
Rk_ = EX_CHAIN.impedances_ohm
x_ = np.arange(len(names_))
fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(x_, dBm2(Pk_), 'o-', label='power [dBm]')
ax.plot(x_, dBV2(Vk_), 's--', label='peak voltage [dBV]')
for i_, (P__, V__, R__) in enumerate(zip(Pk_, Vk_, Rk_)):
    ax.annotate(f'{R__:.0f} $\\Omega$', (i_, dBV2(V__)), textcoords='offset points', xytext=(4, -14), fontsize=8)
ax.set_xticks(x_); ax.set_xticklabels(names_, fontsize=8)
ax.set(ylabel='level [dB]', title='Q9: EXAMPLE gain budget (each point: after that stage)'); ax.legend(fontsize=8); ax.grid(alpha=0.3)
plt.show()
for n_, P__, V__, R__ in zip(names_, Pk_, Vk_, Rk_):
    print(f'{n_:16s} R = {R__:6.1f} ohm   P = {dBm2(P__):8.3f} dBm   V_peak = {dBV2(V__):8.3f} dBV')
print(f'G_total = {EX_CHAIN.total_gain:.6f} ({EX_CHAIN.total_gain_db:.6f} dB);  cable: power x {EX_CHAIN.stages[1].gain:.8f}, '
      f'voltage x {math.sqrt(EX_CHAIN.stages[1].gain):.8f}')
""")

md(r"""
* **Interpretation.** Gains in dB add along the chain. The power dB and the voltage dB coincide only while the
  reference impedance is unchanged; an impedance transformer raises the voltage without adding power. A 3 dB loss
  multiplies power by 0.501 but voltage by 0.708.
* **Valid inferences.** With equal impedances, a power gain $G$ scales the voltage by $\sqrt G$ (20 dB → ×10).
* **Invalid inferences.** That a voltage increase means a power gain; that the EXAMPLE chain is the laboratory
  receiver; that the output is an IF level (no mixer exists yet); anything about noise or SNR (4.3).
""")

md(r"""
## 14. Q10: the phasor through the chain; insertion phase and power

* **Question.** At one instant, how does the complex amplitude $\tilde v$ change from stage to stage?
* **Prediction (derived).** The magnitude scales by $\sqrt{G_kR_k/R_{k-1}}$; the angle changes only at the phase
  stage, by $-\pi/3$ (a lag); the power after the phase stage equals the power before it.
* **Variables and units.** Normalized phasor $\tilde v_k/\lvert\tilde v_k\rvert$ in the complex plane [1]; the
  magnitudes are printed. The plotted angle is relative to the transmitted phase at that instant: it is
  bookkeeping, not a measurable absolute phase.
* **Assumptions and validity domain.** As section 13; one instant; the insertion phase is constant over the band
  (an idealization; a delay would not be constant over a chirp, section 15).
* **Numerical limits.** The angle **change** at the phase stage is exact to about $10^{-15}$ rad; the absolute
  angle of $\tilde v$ carries the inherited bound (about $3\times10^{-6}$ rad here, section 16).
""")

code(r"""
vk_ = np.concatenate([rb.port_voltage_phasor_v, rb.stage_voltage_phasor_v[:, 0]])
fig, ax = plt.subplots(figsize=(5.2, 5.2))
th_ = np.linspace(0, 2*np.pi, 200); ax.plot(np.cos(th_), np.sin(th_), color='0.85')
for i_, (n_, z_) in enumerate(zip(names_, vk_)):
    u_ = z_/abs(z_)
    ax.annotate('', xy=(u_.real, u_.imag), xytext=(0, 0), arrowprops=dict(arrowstyle='->', color=f'C{i_}', lw=1.5))
    ax.text(1.08*u_.real, 1.08*u_.imag, n_, fontsize=8, color=f'C{i_}')
ax.set(xlim=(-1.4, 1.4), ylim=(-1.4, 1.4), aspect='equal', xlabel='Re', ylabel='Im',
       title='Q10: normalized phasor after each stage (one instant)')
plt.show()
for n_, z_, P__ in zip(names_, vk_, Pk_):
    print(f'{n_:16s} |v| = {abs(z_):.6e} V   arg v = {np.angle(z_):+.12f} rad   P = {P__:.6e} W')
print(f'angle change at the phase stage: {np.angle(vk_[4]/vk_[3]):+.15f} rad (prediction {-math.pi/3:+.15f});'
      f' power ratio {Pk_[4]/Pk_[3]:.15f}')
""")

md(r"""
* **Interpretation.** Gain stages and the transformer only lengthen or shorten the phasor; the phase stage only
  rotates it, clockwise for a positive lag. The rotation changes no power.
* **Valid inferences.** In this ideal chain the receiver's phase contribution is the declared total
  $\sum\theta_k$, kept separate from the propagation lags $L_i$.
* **Invalid inferences.** That a constant insertion phase models a cable or filter delay over a chirp; that the
  plotted angle is an IF phase or a range measurement; that the arrows show signals over time.
""")

md(r"""
## 15. Receiver delay: why it is not in 4.2

A pure delay $\tau_{rx}$ means evaluating the physical signal at the earlier time: $v_d(t)=v(t-\tau_{rx})$. In the
TX-referenced form, $\tilde v_d(t)=\tilde v(t-\tau_{rx})\,e^{-j[\varphi_{TX}(t)-\varphi_{TX}(t-\tau_{rx})]}$: every
Stage 3 quantity is needed at $t-\tau_{rx}$.

* Inside one linear ramp (stationary target), the shortcut $L_i(t)+2\pi f_{echo,i}(t)\tau_{rx}$ misses exactly
  $-\pi S\tau_{rx}^2$: for the EXAMPLE sawtooth ($S=2.525\times10^{10}$ Hz/s) that is $7.9\times10^{-8}$ rad at
  1 ns and $7.9\times10^{-4}$ rad at 100 ns.
* Inside the $\tau_{rx}$-wide window after each frequency jump the delayed signal still belongs to the previous
  ramp or step: a shortcut is wrong by up to $\approx2\pi\,|\Delta f_{jump}|\,\tau_{rx}$. For the sawtooth reset
  ($B$ = 505 MHz) that is 3.17 rad per ns. For SFCW the small steps give $2\pi\Delta f\tau_{rx}$ = 0.032 rad per ns,
  but the **wrap** back to $f_0$ after the last step is a jump of $(N-1)\Delta f$ = 499.95 MHz: 3.14 rad per ns.
  Once this phase exceeds about $\pi$ (from $\tau_{rx}\approx$ 1 ns here) the shortcut phase is **arbitrary modulo
  $2\pi$** in those windows. *(Corrected after review 4.2 R4.2-03: an earlier version gave only the SFCW step value.)*
* Generator models with a **phase** jump at the boundaries (sawtooth 'reset', SFCW 'reset' and 'coherent') add the
  full TX phase jump to $\varphi_{TX}(t)-\varphi_{TX}(t-\tau_{rx})$ inside the window, whatever $\tau_{rx}$ is.
* Triangle (no frequency jump, slope reversal): the shortcut error is at most $\pi S\tau_{rx}^2$.
* A correct implementation needs the Stage 3 result at $t-\tau_{rx}$, a stable TX-phase difference, a new mask and
  a new error bound. That is a separate, not yet authorized design ("4.2b", record section 3.4.5). No shortcut is
  used here, and the chain has no delay parameter.
""")

code(r"""
S_ = SAW.cfg.slope
for tau_ in (1e-9, 10e-9, 100e-9):
    print(f'tau_rx = {tau_*1e9:5.0f} ns: pi S tau^2 = {math.pi*S_*tau_**2:.3e} rad;  2 pi B tau = {2*math.pi*505e6*tau_:.3e} rad;'
          f'  SFCW wrap 2 pi (N-1) df tau = {2*math.pi*(SFCW.N-1)*SFCW.df*tau_:.3e} rad;  window fraction tau/T_rep = {tau_/SAW.T_rep:.1e}')
try:
    rc.ReceiverChainConfig(50.0, (), 1e-9)
except TypeError as e_:
    print('delay refused:', type(e_).__name__)
""")

md(r"""
## 16. The numerical error bound of the voltages, and what it does not cover

* **Question.** How large is the numerical error of $\tilde v$ at the port and at the chain output?
* **Prediction (derived).** The bound is the 4.1 bound of $b_{del}$ scaled by the voltage factors, plus a few
  rounding units per operation: at the output it is $\sqrt{G_{total}R_M/R_0}$ times the port bound to within
  $O(\varepsilon)$. Its **size** is set by the inherited Stage 3 bound $\sum_i a_i(b_i+\rho_i)$, not by 4.2.
  (A draft of this section predicted "about $10^{-15}$ relative"; the executed value, about $3\times10^{-6}$
  relative at $t$ = 3.1 ms, showed that statement was wrong: it ignored the inherited bound. Record 4.2 §11.)
* **Variables and units.** Bound [V]; bound relative to $\lvert\tilde v\rvert$ [1].
* **Assumptions and validity domain.** Numerical error with respect to the selected model only. Normal floats
  throughout: stages beyond ±300 dB, partial cascades beyond ±600 dB and impedances outside $[10^{-9},10^{12}]\ \Omega$
  are refused, and the bound is NaN where a value is subnormal-small or non-finite (review 4.2 R4.2-01). Platform
  assumption: library cos/sin absolute error $\le\varepsilon$ for $\lvert\theta\rvert\le2\pi$ (measured $\le0.35\varepsilon$
  on the Windows build by the reviewer; not verified on Colab).
* **Numerical limits.** The bound is tested against Decimal oracles on adversarial chains (test T17), not proved
  for every input.
""")

code(r"""
print(f'port:   |v| = {float(rb.port_voltage_peak_v[0]):.6e} V, bound = {float(rb.port_voltage_error_bound_v[0]):.3e} V,'
      f' relative {float(rb.port_voltage_error_bound_v[0]/rb.port_voltage_peak_v[0]):.2e}')
print(f'output: |v| = {float(rb.output_voltage_peak_v[0]):.6e} V, bound = {float(rb.output_voltage_error_bound_v[0]):.3e} V,'
      f' relative {float(rb.output_voltage_error_bound_v[0]/rb.output_voltage_peak_v[0]):.2e}')
scale_ = math.sqrt(EX_CHAIN.total_gain*EX_CHAIN.output_impedance_ohm/50.0)
print(f'output bound / (voltage factor x port bound) = {float(rb.output_voltage_error_bound_v[0])/(scale_*float(rb.port_voltage_error_bound_v[0])):.6f}')
""")

md(r"""
* **Interpretation.** The voltage-domain error is the antenna-port error carried through exact scalings; the
  chain adds only a few rounding units (the printed ratio is 1 to six digits). The relative size, about
  $3\times10^{-6}$ here, is the conservative Stage 3 bound of the aperture-plane phasor, unchanged by 4.1 and 4.2.
* **Valid inferences.** The computed voltages represent the selected ideal model to within the printed absolute
  bound; relative to $\lvert\tilde v\rvert$ it can be arbitrarily larger near a coherent null.
* **Invalid inferences.** That the voltages are accurate physical predictions: the model error (ideal antenna,
  zero-phase $q_m$, flat lossless-or-lossy linear stages, no noise, no compression) is not bounded at all.
""")

md(r"""
## 17. Checks of Part 2 (independent recomputations; SYNTHETIC)
""")

code(r"""
checks2 = []
def chk2(name, ok, ref):
    checks2.append((name, 'PASS' if ok else 'FAIL', ref))
P0_ = float(p2.coherent_delivered_power_w[0])
chk2('P_del = V_peak^2 / (2 R_ref)', abs(float(r50_.port_voltage_peak_v[0])**2/(2*50.0)/P0_ - 1) <= 16*EPS, 'P1')
chk2('V_rms = V_peak / sqrt 2', abs(float(r50_.port_voltage_rms_v[0])*math.sqrt(2)/float(r50_.port_voltage_peak_v[0]) - 1) <= 4*EPS, 'P2')
chk2('EXAMPLE V_peak 1.1853889e-03 V', f'{float(r50_.port_voltage_peak_v[0]):.7e}' == '1.1853889e-03', 'P4')
g20_ = rc.receive_chain(p2, rc.ReceiverChainConfig(50.0, (rc.RxStage.from_db('g', 20.0),)))
chk2('20 dB: voltage x 10', abs(float(g20_.output_voltage_peak_v[0])/float(r50_.port_voltage_peak_v[0])/10 - 1) <= 16*EPS, 'P5')
l3_ = rc.receive_chain(p2, rc.ReceiverChainConfig(50.0, (rc.RxStage.from_db('l', -3.0),)))
chk2('3 dB loss: power x 10^-0.3', abs(float(l3_.output_power_w[0])/P0_/10**-0.3 - 1) <= 16*EPS, 'P6')
chk2('75 ohm: voltage x sqrt 1.5', abs(float(r75_.port_voltage_peak_v[0]/r50_.port_voltage_peak_v[0])/math.sqrt(1.5) - 1) <= 16*EPS, 'P8')
u1_ = rc.receive_chain(p2, rc.ReceiverChainConfig(50.0, (rc.RxStage('unity', 1.0),)))
chk2('unity stage: identity (bitwise)', bool(np.array_equal(u1_.output_voltage_phasor_v, r50_.port_voltage_phasor_v)), 'P9')
chk2('phase stage: power unchanged, angle -pi/3', abs(Pk_[4]/Pk_[3] - 1) <= 16*EPS and abs(np.angle(vk_[4]/vk_[3]) + math.pi/3) <= 1e-14, 'P10')
z_ = rc.receive_chain(port2(qm=0.0), EX_CHAIN)
chk2('q_m = 0: zero voltage although P_av > 0', bool(np.all(z_.output_voltage_phasor_v == 0)) and Pav_[0] > 0, 'P12')
ood_ = rc.receive_chain(rx.port_quantities(stage3(CW24, [TS(1.5)], t2), RX_A, tx_aperture_size_m=D_TX),
                        rc.ReceiverChainConfig(50.0, (rc.RxStage.from_db('g', 40.0),)))
chk2('out-of-domain scene (1.5 m) stays out of domain after 40 dB', bool(ood_.out_of_domain_any[0]), 'P13')
chk2('1:4 transformer: voltage x 2, power unchanged', abs(Vk_[3]/Vk_[2] - 2) <= 8*EPS and abs(Pk_[3]/Pk_[2] - 1) <= 16*EPS, 'P16')
chk2('labels: SYNTHETIC, not IF / mixer, no delay', rb.label == 'SYNTHETIC' and 'NOT an IF' in rb.scope
     and 'NOT MODELLED' in rb.receiver_delay, 'T21')
for c_ in checks2: print(f'[{c_[1]}] {c_[0]}  ({c_[2]})')
print('ALL PASS' if all(c_[1] == 'PASS' for c_ in checks2) else 'SOME CHECKS FAILED')
""")

md(r"""
## 18. Part 2 summary: validity and limits

| Topic | Status |
|---|---|
| Port voltage $\sqrt{R_{ref}}\,b_{del}$, peak and RMS | implemented (4.2), SYNTHETIC; from the Stage 2 peak convention |
| Ideal linear chain: power gains and losses, impedance ratios, insertion phase | implemented (4.2), SYNTHETIC; matched interfaces, flat, linear, memoryless |
| Mismatch phase | not inferred; $q_m$, $q_p$ keep the zero-phase convention |
| Receiver delay | **not implemented**; analysed (section 15); proposed separately |
| Validity flags | copied from 4.1, never cleared by a gain |
| Accuracy | numerical bound only, tested against Decimal oracles; no model error |
| Not in Part 2 | real RF waveform $v(t)$ (needs the absolute phase, S-02), noise, NF, SNR (4.3), mixer, IF, filter, ADC, DSP (Stages 5–8) |

Stage 4 is **not** complete. Part 3 (increment 4.3, receiver noise) follows.
""")

# =====================================================================================================================
# PART 3 — increment 4.3
# =====================================================================================================================
md(r"""
# Part 3 — increment 4.3: receiver noise, noise figure, cascades and the RF SNR

**Questions of Part 3:**
11. Where does the thermal noise floor come from, how does it scale with the noise bandwidth, and when does the
    classical $kT$ fail? (section 20)
12. What are noise temperature and noise figure, and what does a passive loss contribute? (section 21)
13. Which stage dominates the receiver noise, and why does the order of the stages matter? (section 22)
14. How does the RF signal-to-noise ratio change with range and with the noise bandwidth? (section 23)

**Quantities kept apart:**

| Quantity | Symbol | Unit |
|---|---|---|
| one-sided thermal noise density | $S^+ = kT$ | W/Hz |
| equivalent noise bandwidth of the RF front end (an input, **not** the IF filter) | $B_n$ | Hz |
| antenna-port noise temperature (antenna losses included; the code default 290 K is an EXAMPLE assumption, state it explicitly) | $T_a$ | K |
| receiver equivalent input noise temperature | $T_e$ | K |
| physical temperature of a passive part | $T_p$ | K |
| system noise temperature at the antenna port | $T_{sys}=T_a+T_e$ | K |
| noise factor / noise figure | $F$ / $NF=10\log_{10}F$ | 1 / dB |
| input / output noise power in $B_n$ | $N_{in}=kT_{sys}B_n$, $N_{out}=N_{in}G_{total}$ | W |
| RF SNR at the antenna port | $\mathrm{SNR}_{RF}=P_{av}/(kT_{sys}B_n)$ | 1 (dB) |

**The model (record `docs/reviews/4.3_rx_noise_validation.md`, section 3).**
* $S^+=kT$ (Richards (2.77)); Planck (2.76) is only a diagnostic.
* $T_e=(F-1)T_0$, with $T_0=290$ K. A passive loss $L$ at $T_p$ has $T_e=(L-1)T_p$.
* Cascade: $T_e=T_{e1}+T_{e2}/G_1+T_{e3}/(G_1G_2)+\dots$, which is equivalent to Friis.
* Signal and noise use **one** envelope convention: $P=E|\tilde x|^2/2$, so $E|\tilde n|^2=2kT_{sys}B_nG$.

**What Part 3 does NOT show.**
* $\mathrm{SNR}_{RF}$ is the SNR **before** any mixer, IF filter or processing. Receiver noise power before mixing
  does **not** establish detection performance: that needs Stages 5–8, an IF bandwidth, processing gain and a
  detector.
* No figure is a measured noise spectrum. **No noise waveform or noise sample is generated**: sample paths are
  deferred to Stage 6.
* Only a matched source is modelled. For $q_m\ne1$ the SNR is undefined (section 25).
* Every number is **SYNTHETIC**: EXAMPLE parameters, not laboratory hardware.
""")

code(r"""
from fmcwsim import rx_noise as rn
# EXAMPLE noise configuration (SYNTHETIC): T_a = 290 K; the 4.2 EXAMPLE chain with an LNA of NF 2 dB, the cable passive at
# 290 K, the ideal transformer and phase stage lossless passive (G = 1 -> T_e = 0); B_n = 600 MHz centred at 2.4 GHz
EX_ITEMS = (rn.StageNoise.active_nf('LNA', 2.0), rn.StageNoise.passive('cable', 290.0),
            rn.StageNoise.passive('1:4 transformer', 290.0), rn.StageNoise.passive('phase stage', 290.0))
EX_NOISE = rn.NoiseConfig(600e6, 290.0, EX_ITEMS, passband_center_hz=2.4e9)
cr3 = rc.receive_chain(p2, EX_CHAIN)
nr3 = rn.rf_snr(cr3, EX_NOISE)
bud3 = nr3.budget
dBm3 = lambda P: 10*np.log10(np.asarray(P)/1e-3)
print(f'T_e = {bud3.receiver_noise_temperature_k:.6f} K, NF = {bud3.noise_figure_db:.7f} dB, T_sys = {bud3.system_noise_temperature_k:.6f} K')
print(f'N_in = {bud3.input_noise_power_w:.7e} W ({dBm3(bud3.input_noise_power_w):.5f} dBm), '
      f'N_out = {bud3.output_noise_power_w:.7e} W ({dBm3(bud3.output_noise_power_w):.5f} dBm)')
print('matched source:', nr3.matched_source, '| SNR defined:', nr3.snr_defined, '| band evaluated:', nr3.band_evaluated,
      '| snr_out_of_domain:', bool(nr3.snr_out_of_domain[0]), '| evaluated indicators:', nr3.domain_evaluated)
""")

md(r"""
## 20. Q11: the thermal noise floor, the noise bandwidth, and the limit of $kT$

* **Question.** What noise power does a matched source at temperature $T$ deliver in a bandwidth $B_n$? Over which
  frequencies and temperatures is the classical density $kT$ adequate?
* **Prediction (derived; record P1, P17).**
  * $N=kTB_n$: straight lines of slope 1 in log–log, shifted by $T$.
  * $kT_0=4.00388\times10^{-21}$ W/Hz $=-173.975$ dBm/Hz. At 600 MHz: $2.402\times10^{-12}$ W ($-86.19$ dBm).
  * Planck/classical ratio $x/(e^x-1)$ with $x=hf/kT$: 0.99978 at 2.65–2.7 GHz for 290 K (classical 0.022 % high).
    It falls to 0.95 at 100 GHz for 50 K, and to 0.979 at 2.4 GHz for the 2.725 K cosmic background. $x=1$ at
    $f=kT/h$: 6.04 THz for 290 K, 20.8 GHz for 1 K.
* **Variables and units.** Left: $B_n$ [Hz] against $N$ [W], both log. Right: $f$ [Hz] (log) against the ratio [1].
* **Physical meaning.** Every resistive (lossy) part at a temperature above 0 K delivers this available noise power
  to a matched load. A wider band admits proportionally more noise.
* **Assumptions and validity domain.**
  * One-sided density on $f>0$. Equivalently, two-sided $kT/2$ on all $f$: the same power.
  * $B_n$ is the passband equivalent width $\int_0^\infty|H|^2df/G$.
  * Richards' form (2.76), without a zero-point term. Whether a zero-point term belongs here is an **unverified
    physical assumption**: with it the classical value would be closer still.
* **Numerical limits.** Closed forms, rounding only.
""")

code(r"""
B_ = np.logspace(3, 10, 200)
fig, axs = plt.subplots(1, 2, figsize=(12, 3.9))
for T_ in (50.0, 290.0, 1000.0):
    axs[0].loglog(B_, rn.thermal_psd_classical(T_)*B_, label=f'$T$ = {T_:g} K')
axs[0].plot([600e6], [rn.thermal_psd_classical(290.0)*600e6], 'ko', label='290 K in 600 MHz')
axs[0].set(xlabel='$B_n$ [Hz]', ylabel='$N = kTB_n$ [W]', title='Q11: available thermal noise power')
axs[0].legend(fontsize=8); axs[0].grid(True, which='both', alpha=0.3)
f_ = np.logspace(8, 13.5, 400)
for T_ in (1.0, 2.725, 50.0, 290.0):
    axs[1].semilogx(f_, [rn.planck_ratio(x_, T_) for x_ in f_], label=f'$T$ = {T_:g} K')
axs[1].axvspan(2.1475e9, 2.6525e9, color='0.85', label='EXAMPLE sweep')
axs[1].set(xlabel='frequency $f$ [Hz]', ylabel='Planck / classical [1]', title='Q11b: when does $kT$ fail?', ylim=(0, 1.05))
axs[1].legend(fontsize=8); axs[1].grid(True, which='both', alpha=0.3)
plt.tight_layout(); plt.show()
kT0_ = rn.thermal_psd_classical(rn.T0_K)
print(f'kT0 = {kT0_:.8e} W/Hz = {10*math.log10(kT0_/1e-3):.5f} dBm/Hz;  kT0 x 600 MHz = {kT0_*600e6:.4e} W ({dBm3(kT0_*600e6):.3f} dBm)')
for f__, T__ in ((2.6525e9, 290.0), (2.7e9, 290.0), (1e11, 50.0), (2.4e9, 2.725)):
    print(f'f = {f__:.6g} Hz, T = {T__:g} K: Planck/classical = {rn.planck_ratio(f__, T__):.8f}')
print('Planck check of the EXAMPLE result:', {k_: (round(v_, 10) if isinstance(v_, float) else v_) for k_, v_ in nr3.planck_check.items()})
""")

md(r"""
* **Interpretation.** In the EXAMPLE the classical density is accurate to 2×10⁻⁴: the Planck correction is
  irrelevant for a room-temperature S-band receiver. It matters at low temperatures or at frequencies approaching
  $kT/h$. That is why the model uses $kT$ and reports the Planck ratio only as a check.
* **Valid inferences.** Noise power is proportional to bandwidth and to temperature. $-174$ dBm/Hz is $kT_0$.
* **Invalid inferences.**
  * That these lines are measured spectra. They are definitions.
  * That a narrower $B_n$ always helps: the signal must stay inside the band (section 23).
  * That $B_n$ is the IF filter of Stage 6.
""")

md(r"""
## 21. Q12: noise temperature, noise figure, and a passive loss

* **Question.** How are noise figure and equivalent noise temperature related? What noise figure does a passive
  attenuator have, and how does that depend on its physical temperature?
* **Prediction (derived; record P7, P10).**
  * $T_e=(10^{NF/10}-1)\,290$ K: 0 K at 0 dB, 169.6 K at 2 dB, 288.6 K at 3 dB, 2610 K at 10 dB. These reproduce
    Richards' "about 170 K to over 2600 K".
  * Passive loss $L$ at $T_p$: $F=1+(L-1)T_p/T_0$. At $T_p=T_0$, $NF=L$ in dB (Jankiraman). For a 10 dB pad:
    10 dB at 290 K, 5.30 dB at 77 K, 11.28 dB at 400 K.
* **Variables and units.** Left: NF [dB] against $T_e$ [K]. Right: loss $L$ [dB] against NF [dB].
* **Physical meaning.** $T_e$ is the temperature of a matched source that would add the same noise as the stage. A
  lossy part at a physical temperature both attenuates the signal and adds its own thermal noise.
* **Assumptions and validity domain.**
  * $F$ is defined with a **matched source at $T_0=290$ K**; $T_0$ is a reference, not a physical temperature.
  * A passive part is matched, linear and at a uniform $T_p$.
* **Numerical limits.** $F-1$ is computed with expm1, so it does not cancel for small NF; rounding only.
""")

code(r"""
nf_ = np.linspace(0.0, 15.0, 301)
fig, axs = plt.subplots(1, 2, figsize=(12, 3.9))
axs[0].plot(nf_, [rn.noise_temperature_from_db(x_) for x_ in nf_], label=r'$T_e=(F-1)\,T_0$')
anch_ = [(2.0, 'Richards: "about 170 K"'), (10.0, 'Richards: "over 2600 K"')]
for x_, lab_ in anch_:
    axs[0].plot(x_, rn.noise_temperature_from_db(x_), 'o', label=f'NF {x_:g} dB: {rn.noise_temperature_from_db(x_):.1f} K ({lab_})')
axs[0].set(xlabel='NF [dB]', ylabel='$T_e$ [K]', title='Q12: noise figure against noise temperature'); axs[0].legend(fontsize=8); axs[0].grid(alpha=0.3)
L_ = np.linspace(0.0, 20.0, 201)
for Tp_ in (77.0, 290.0, 400.0):
    nfp_ = [rn.noise_figure_db_from_temperature(rn.passive_noise_temperature(10**(-x_/10), Tp_)) for x_ in L_]
    axs[1].plot(L_, nfp_, label=f'$T_p$ = {Tp_:g} K')
axs[1].plot(L_, L_, 'k:', lw=1, label='NF = L (the $T_p = T_0$ case)')
axs[1].set(xlabel='loss $L$ [dB]', ylabel='NF [dB]', title='Q12b: passive loss at a physical temperature'); axs[1].legend(fontsize=8); axs[1].grid(alpha=0.3)
plt.tight_layout(); plt.show()
for x_ in (0.0, 2.0, 3.0, 10.0):
    print(f'NF {x_:4.1f} dB -> F = {rn.noise_factor_from_db(x_):.7f}, T_e = {rn.noise_temperature_from_db(x_):.4f} K')
for Tp_ in (290.0, 77.0, 400.0):
    te_ = rn.passive_noise_temperature(0.1, Tp_)
    print(f'10 dB pad at {Tp_:5.1f} K: T_e = {te_:8.3f} K, NF = {rn.noise_figure_db_from_temperature(te_):.5f} dB')
""")

md(r"""
* **Interpretation.** A noise figure of a few dB already means an equivalent temperature of the order of room
  temperature. With the source at $T_0$, a pad at room temperature degrades the SNR by its loss; a colder source
  ($T_a<T_0$) is degraded by more and a hotter one by less, because the SNR ratio is $(T_a+(L-1)T_p)/T_a$ (a 10 dB
  pad at 290 K: 17.3 dB for $T_a=50$ K, 5.6 dB for $T_a=1000$ K). A cooled pad degrades it less, because it adds
  less noise of its own.
* **Valid inferences.** NF and $T_e$ carry the same information; passive losses add noise in proportion to
  $(L-1)T_p$.
* **Invalid inferences.**
  * That NF describes the stage for any source impedance: it is defined for a matched source at $T_0$.
  * That $T_0$ is the temperature of the receiver.
  * That a pad has "no noise" because it has no active parts.
""")

md(r"""
## 22. Q13: the cascade — which stage dominates, and why order matters

* **Question.** For the EXAMPLE chain, how much does each stage contribute to $T_e$ (referred to the antenna port)?
  What changes if the cable is placed **before** the LNA?
* **Prediction (derived; record P6, P8, P9).**
  * LNA first: 169.62 K (LNA) + 2.89 K (cable) + 0 + 0 = 172.51 K, NF 2.027 dB.
  * Cable first: 288.63 K (cable) + 338.43 K (LNA divided by the cable gain 0.501) = 627.06 K, NF exactly 5.000 dB
    ($=L\cdot F_{LNA}$).
  * Textbook checks:
    * Jankiraman's two amplifiers (10 dB, NF 3 dB): the second adds 0.211 dB (printed: 0.21 dB).
    * Mahafza's four stages: exact $F=5.3620$, 7.2932 dB. The printed 5.3629 / 7.294 dB follows from $G_3$ rounded
      to 0.158 in the printed arithmetic (5.36286; with the table's 0.1585 it is 5.36211). The printed value is kept
      as printed, with this cause.
* **Variables and units.** Stage against its input-referred contribution $c_k=T_{e,k}/\prod_{j<k}G_j$ [K].
* **Physical meaning.** The noise a stage adds is divided by the gain in front of it. A high-gain, low-noise first
  stage hides the noise of everything after it, while a loss in front of the LNA is paid twice: it attenuates the
  signal and adds its own noise, which the LNA then amplifies.
* **Assumptions and validity domain.**
  * Matched interfaces; uncorrelated stage noise.
  * One common $B_n$ for all stages (the stages are flat over the band).
  * The EXAMPLE stages are not laboratory hardware.
* **Numerical limits.** Rounding only (relative bound printed in section 26).
""")

code(r"""
rev_chain = rc.ReceiverChainConfig(50.0, (EX_CHAIN.stages[1], EX_CHAIN.stages[0]) + EX_CHAIN.stages[2:])
rev_items = (EX_ITEMS[1], EX_ITEMS[0]) + EX_ITEMS[2:]
bud_rev = rn.noise_budget(rev_chain, rn.NoiseConfig(600e6, 290.0, rev_items))
fig, ax = plt.subplots(figsize=(9, 3.9))
w_ = 0.38
x_ = np.arange(4)
ax.bar(x_ - w_/2, bud3.stage_contribution_k, w_, label=f'LNA first: $T_e$ = {bud3.receiver_noise_temperature_k:.1f} K, NF {bud3.noise_figure_db:.3f} dB')
ax.bar(x_ + w_/2, bud_rev.stage_contribution_k, w_, label=f'cable first: $T_e$ = {bud_rev.receiver_noise_temperature_k:.1f} K, NF {bud_rev.noise_figure_db:.3f} dB')
ax.set_xticks(x_); ax.set_xticklabels([f'position {i_+1}' for i_ in range(4)])
for i_ in range(4):
    ax.annotate(bud3.stage_names[i_], (i_ - w_/2, bud3.stage_contribution_k[i_]), textcoords='offset points', xytext=(-14, 3), fontsize=7)
    ax.annotate(bud_rev.stage_names[i_], (i_ + w_/2, bud_rev.stage_contribution_k[i_]), textcoords='offset points', xytext=(-14, 3), fontsize=7)
ax.set(ylabel='contribution to $T_e$ at the antenna port [K]', title='Q13: EXAMPLE noise budget, two orders of the same stages')
ax.legend(fontsize=8); ax.grid(axis='y', alpha=0.3); plt.show()
for nm_, b_ in (('LNA first', bud3), ('cable first', bud_rev)):
    print(nm_, ' '.join(f'{n_}: {c_:.4f} K' for n_, c_ in zip(b_.stage_names, b_.stage_contribution_k)),
          f'| T_e = {b_.receiver_noise_temperature_k:.6f} K, NF = {b_.noise_figure_db:.7f} dB')
jk_ = rn.noise_budget(rc.ReceiverChainConfig(50.0, (rc.RxStage.from_db('amp1', 10.0), rc.RxStage.from_db('amp2', 10.0))),
                      rn.NoiseConfig(1e3, 290.0, (rn.StageNoise.active_nf('amp1', 3.0), rn.StageNoise.active_nf('amp2', 3.0))))
print(f'Jankiraman (2018, p. 98): second amplifier adds {jk_.noise_figure_db - 3.0:.4f} dB (printed "0.21 dB"); '
      'printed slips kept: "-141 dBm/Hz" (arithmetic -131), "20/21" (should be 21/20), "-144 dBm/Hz" (that is kT0 per kHz)')
mz_ = rn.noise_budget(rc.ReceiverChainConfig(50.0, tuple(rc.RxStage.from_db(n_, g_) for n_, g_ in
                      (('cable', -1.0), ('RF amp', 20.0), ('mixer (as a linear stage)', -8.0), ('IF amp', 60.0)))),
                      rn.NoiseConfig(1e6, 290.0, (rn.StageNoise.passive('cable', 290.0), rn.StageNoise.active_nf('RF amp', 6.0),
                                                  rn.StageNoise.active_nf('mixer (as a linear stage)', 10.0), rn.StageNoise.active_nf('IF amp', 6.0))))
print(f'Mahafza (2022, p. 240): F = {mz_.noise_factor:.7f} ({mz_.noise_figure_db:.4f} dB); printed 5.3629 (and 5.3628), 7.294 dB: '
      'follows from G3 rounded to 0.158 in the printed arithmetic (5.36286), kept as printed')
""")

md(r"""
* **Interpretation.**
  * With the LNA first, the cable after 20 dB of gain adds only 2.9 K.
  * Placed in front, the same cable adds 289 K itself and also divides the LNA's 170 K by its gain 0.501: the noise
    figure rises by almost 3 dB.
  * Mahafza's "mixer" is used here only as a numerical textbook check, as a linear lossy stage. No mixer exists in
    the simulator yet (Stage 5).
* **Valid inferences.** The first stages set the noise figure. Put the low-noise gain before the losses when the
  design allows it.
* **Invalid inferences.**
  * That the order is irrelevant because "dB add": gains add in dB, noise temperatures do not.
  * That the textbook numbers prove the simulator correct: they check the algebra only.
""")

md(r"""
## 23. Q14: the RF SNR against range and against the noise bandwidth

* **Question.** For one EXAMPLE target (CW at 2.4 GHz, $\sigma=1$ m², $G_r=10$) and the EXAMPLE receiver, how does
  $\mathrm{SNR}_{RF}$ fall with range? For the two-target scene, how does it depend on $B_n$, and how do the
  coherent, per-target and incoherent values differ?
* **Prediction (derived; record P11–P13, P18).**
  * $\mathrm{SNR}_{RF}\propto R^{-4}$, i.e. exactly −40 dB per decade: 40.89 dB at 7 m, 34.70 dB at 10 m, 0.89 dB
    at 70 m, −5.30 dB at 100 m.
  * $\propto 1/B_n$: −10 dB per decade.
  * At 600 MHz: coherent 35.64 dB, targets 39.22 dB and 35.35 dB, incoherent sum 40.72 dB. Coherent − incoherent
    = −5.07 dB at this instant, independent of $B_n$. This is one sample of a deterministic beat: the two echoes
    differ in instantaneous frequency by 324.6 Hz, so $|b_{av}|^2/2$ oscillates with a period of about 3.08 ms.
    For constant amplitudes and a constant frequency difference, the cross term averages to zero over an
    **integer** number of beat periods, and the time average then equals the incoherent sum. Here the targets
    move and the amplitudes follow $A_{e0}(f)$, so over one nominal period the equality is only approximate
    (6.7×10⁻³ relative, dominated by the $A_{e0}(f)$ amplitude drift; record 4.4 §2.2 and resolution 4.4, Part 4 Q18).
  * For $B_n<348$ MHz the echo (174 MHz below the 2.4 GHz centre) lies outside the band at this instant, and those
    points are flagged. The check is instant-wise: containing the whole 2.1475–2.6525 GHz sweep needs
    $B_n\ge505$ MHz around 2.4 GHz.
* **Variables and units.** Left: range $R$ [m] (log) against SNR [dB]. Right: $B_n$ [Hz] (log) against SNR [dB];
  crosses mark out-of-band (out-of-domain) points.
* **Physical meaning.** The echo power falls as $R^{-4}$ (radar equation) while the noise is fixed by $T_{sys}$
  and $B_n$. A wider noise band admits more noise for the same signal.
* **Assumptions and validity domain.**
  * Matched source ($q_m=1$); the RF SNR is referred to the antenna port.
  * All ranges are $\ge7$ m, inside the declared TX far field (5.76 m at 2.4 GHz) and RX far field.
  * The signal must lie inside the band.
  * One instant for the two-target scene.
* **Numerical limits.** The two-target values carry the inherited Stage 3 bound, about $6\times10^{-6}$ relative
  (section 26). The range curve is a closed form with rounding only.
""")

code(r"""
R_ = np.geomspace(7.0, 100.0, 40)
snrR_ = []
for R__ in R_:
    pr_ = rx.port_quantities(stage3(CW24, [TS(float(R__))], t2), RX_A, tx_aperture_size_m=D_TX)
    nr_ = rn.rf_snr(rc.receive_chain(pr_, EX_CHAIN), EX_NOISE)
    assert not nr_.snr_out_of_domain[0]
    snrR_.append(float(nr_.snr_rf_target_db[0, 0]))
snrR_ = np.array(snrR_)
Bs_ = np.geomspace(10e6, 4.8e9, 60)
coh_, inc_, tg_, ood3_ = [], [], [], []
for B__ in Bs_:
    n_ = rn.rf_snr(cr3, rn.NoiseConfig(float(B__), 290.0, EX_ITEMS, passband_center_hz=2.4e9))
    coh_.append(float(n_.snr_rf_coherent_db[0])); inc_.append(10*math.log10(float(n_.snr_rf_incoherent_sum[0])))
    tg_.append(n_.snr_rf_target_db[:, 0].copy()); ood3_.append(bool(n_.snr_out_of_domain[0]))
coh_, inc_, tg_, ood3_ = np.array(coh_), np.array(inc_), np.array(tg_), np.array(ood3_)
fig, axs = plt.subplots(1, 2, figsize=(12, 3.9))
axs[0].semilogx(R_, snrR_, label='SNR$_{RF}$, one target (CW 2.4 GHz)')
axs[0].semilogx(R_, snrR_[0] - 40*np.log10(R_/R_[0]), 'k:', lw=1, label='prediction: -40 dB/decade')
axs[0].set(xlabel='range $R$ [m]', ylabel='SNR$_{RF}$ [dB]', title='Q14: RF SNR against range (EXAMPLE receiver, 600 MHz)')
axs[0].legend(fontsize=8); axs[0].grid(True, which='both', alpha=0.3)
for y_, lab_ in ((coh_, 'coherent $|b_{av}|^2/2$'), (inc_, 'incoherent sum'), (tg_[:, 0], 'target 8 m'), (tg_[:, 1], 'target 10 m')):
    axs[1].semilogx(Bs_[~ood3_], y_[~ood3_], label=lab_)
    axs[1].semilogx(Bs_[ood3_], y_[ood3_], 'x', ms=3, color='0.5')
axs[1].axvline(2*174.2e6, color='0.5', ls=':', lw=0.8)
axs[1].set(xlabel='$B_n$ [Hz]', ylabel='SNR$_{RF}$ [dB]', title='Q14b: RF SNR against $B_n$ (x: echo outside the band)')
axs[1].legend(fontsize=8); axs[1].grid(True, which='both', alpha=0.3)
plt.tight_layout(); plt.show()
for R__ in (7.0, 10.0, 70.0, 100.0):
    pr_ = rx.port_quantities(stage3(CW24, [TS(R__)], t2), RX_A, tx_aperture_size_m=D_TX)
    print(f'R = {R__:5.1f} m: SNR_RF = {float(rn.rf_snr(rc.receive_chain(pr_, EX_CHAIN), EX_NOISE).snr_rf_target_db[0, 0]):9.6f} dB')
print(f'two-target scene, 600 MHz: coherent {float(nr3.snr_rf_coherent_db[0]):.6f} dB; targets '
      f'{", ".join(f"{float(x__):.6f}" for x__ in nr3.snr_rf_target_db[:, 0])} dB; incoherent {10*math.log10(float(nr3.snr_rf_incoherent_sum[0])):.6f} dB')
print(f'coherent - incoherent: {float(nr3.snr_rf_coherent_db[0]) - 10*math.log10(float(nr3.snr_rf_incoherent_sum[0])):.6f} dB;'
      f' slope against B_n: {np.polyfit(np.log10(Bs_), coh_, 1)[0]:.9f} dB/decade')
""")

md(r"""
* **Interpretation.**
  * The SNR falls 40 dB per decade of range.
  * A wider noise band costs 10 dB per decade.
  * The coherent value (the instantaneous power of the summed echoes) can be several dB above or below the
    incoherent sum, depending on the relative phases at that instant.
  * A narrow $B_n$ "improves" the SNR only as long as the echo stays inside the band. Outside it the formula does not
    apply (crosses).
* **Valid inferences.** With matched, flat, linear stages, $\mathrm{SNR}_{RF}$ is independent of the gain (the
  output ratio equals the input ratio). The noise figure and $B_n$ set the RF noise floor.
* **Invalid inferences.**
  * That 0.9 dB at 70 m means "not detectable", or 35 dB at 10 m "detectable": detection needs the post-mixer,
    post-IF, processed SNR and a detector (Stages 5–8).
  * That the coherent and incoherent SNRs are interchangeable.
  * That the EXAMPLE numbers describe the laboratory radar.
""")

md(r"""
## 24. The factor of two: noise in the peak complex-envelope convention

* **Question.** In the project's convention ($P=E|\tilde x|^2/2$), what are $E|\tilde n|^2$ and the variance of
  each quadrature component of the noise envelope?
* **Prediction (derived; record section 3.3, P2, P11).**
  * $E|\tilde n|^2=2N$ and $\sigma_I^2=\sigma_Q^2=N$. The passband power $E[x^2]$ is $N$.
  * At the chain output (200 Ω): $E|\tilde n_b|^2=3.8404\times10^{-10}$ W, $E|\tilde n_v|^2=7.6809\times10^{-8}$ V²,
    and $V_{rms}=0.19597$ mV.
  * A power-normalized envelope ($E|\tilde n'|^2=N$, Richards' "kT/2 per channel") would be 3.01 dB lower: it is a
    **different convention**, not used here.
* **Physical meaning.** Signal and noise must be written in the same convention, or every SNR computed from envelopes
  is off by a factor of 2.
* **Numerical limits.** Exact multiplications by 2; no samples are drawn.
""")

code(r"""
N_ = bud3.output_noise_power_w; R_M = bud3.output_impedance_ohm
print(f'N_out = {N_:.7e} W at R_M = {R_M:.0f} ohm')
print(f'E|n_b|^2 = {bud3.output_envelope_mean_square_w:.7e} W   (= 2 N_out: {bud3.output_envelope_mean_square_w/N_:.15f})')
print(f'sigma_I^2 = sigma_Q^2 = {bud3.output_quadrature_variance_w:.7e} W  (= N_out)')
print(f'E|n_v|^2 = {bud3.output_envelope_mean_square_v2:.7e} V^2,  sigma^2 per quadrature = {bud3.output_quadrature_variance_v2:.7e} V^2,'
      f'  V_rms = {bud3.output_noise_voltage_rms_v*1e3:.8f} mV')
phi_ = 2*np.pi*np.arange(64)/64
print('passband power E[x^2] = mean over phi of (s_I^2 cos^2 + s_Q^2 sin^2) =',
      f'{np.mean(bud3.output_quadrature_variance_w*(np.cos(phi_)**2 + np.sin(phi_)**2)):.7e} W (= N_out)')
print(f'power-normalized envelope would give E|n\'|^2 = N: {10*math.log10(2):.4f} dB lower (not this convention)')
""")

md(r"""
## 25. Mismatch refusal and limiting cases

* **Question.** What does the model do for a mismatched antenna, a cross-polarized antenna, a noiseless receiver at
  0 K, and a zero bandwidth?
* **Prediction (derived; record section 3.8, P14–P16, P25).**
  * $q_m=0.5$: the SNR is **undefined** (NaN, with a reason). Multiplying only the signal by $q_m$ would be wrong:
    a matched-source NF does not describe a mismatched source.
  * $q_p=0$: SNR = 0 exactly.
  * $T_{sys}=0$: SNR = $+\infty$ (a noiseless idealization).
  * $B_n=0$: noise 0 but SNR undefined.
  * Antenna efficiency: $T_a=e_rT_{ext}+(1-e_r)T_p$ with $G_r=e_rD$ gives the same SNR as $G_r=D$ with the ohmic
    loss as a first passive stage. Two bookkeepings, never both.
* **Physical meaning.** The model refuses what it cannot represent rather than returning a plausible-looking number.
""")

code(r"""
def nr_(qm=1.0, qp=1.0, noise=EX_NOISE, G=10.0, chain=EX_CHAIN):
    a_ = rx.ReceiveAntennaConfig(G, 2.4e9, 'constant_gain', mismatch=qm, polarization=qp, aperture_size_m=0.22, aperture_size_source='ASSUMED')
    return rn.rf_snr(rc.receive_chain(rx.port_quantities(r2, a_, tx_aperture_size_m=D_TX), chain), noise)
m_ = nr_(qm=0.5)
print('q_m = 0.5:', m_.snr_rf_coherent, '| defined:', m_.snr_defined, '|', m_.snr_undefined_reason)
print('          receiver-only NF still defined:', f'{m_.budget.noise_figure_db:.7f} dB', '| N_out reported:', m_.output_noise_power_w)
print('q_p = 0:  ', nr_(qp=0.0).snr_rf_coherent)
quiet_ = rn.NoiseConfig(600e6, 0.0, (rn.StageNoise.active_te('LNA', 0.0), rn.StageNoise.passive('cable', 0.0),
                                     rn.StageNoise.passive('1:4 transformer', 0.0), rn.StageNoise.passive('phase stage', 0.0)))
print('T_sys = 0:', nr_(noise=quiet_).snr_rf_coherent, '(noiseless idealization)')
z_ = nr_(noise=rn.NoiseConfig(0.0, 290.0, EX_ITEMS))
print('B_n = 0:  ', z_.snr_rf_coherent, '| N_in =', z_.budget.input_noise_power_w, '|', z_.snr_undefined_reason)
Ta_ = rn.antenna_port_temperature(50.0, 0.8, 290.0)
a__ = nr_(G=10.0, noise=rn.NoiseConfig(600e6, Ta_, EX_ITEMS, passband_center_hz=2.4e9))
chain_b_ = rc.ReceiverChainConfig(50.0, (rc.RxStage('antenna loss', 0.8),) + EX_CHAIN.stages)
b__ = nr_(G=12.5, chain=chain_b_, noise=rn.NoiseConfig(600e6, 50.0, (rn.StageNoise.passive('antenna loss', 290.0),) + EX_ITEMS, passband_center_hz=2.4e9))
print(f'antenna efficiency 0.8, T_ext = 50 K: T_a = {Ta_:.12f} K; SNR (a) {float(a__.snr_rf_coherent_db[0]):.12f} dB, (b) {float(b__.snr_rf_coherent_db[0]):.12f} dB')
""")

md(r"""
## 26. The numerical error bounds of the noise quantities, and what they do not cover

* **Question.** How large is the numerical error of $T_e$, $T_{sys}$, $N$ and $\mathrm{SNR}_{RF}$?
* **Prediction (derived; record section 3.9).**
  * Noise quantities: a few tens of rounding units, about $10^{-14}$ relative or less.
  * The coherent SNR inherits the Stage 3/4.1 phasor bound: about $6\times10^{-6}$ relative here (twice the 4.2
    voltage bound, because power is quadratic).
* **Assumptions.** Inputs inside the numerical domain (temperatures 0 or $10^{-6}$–$10^{9}$ K, NF 0 or
  $10^{-9}$–100 dB, $B_n$ 0 or $10^{-3}$–$10^{13}$ Hz). Platform assumption: log, expm1 and log1p are within 1 ulp
  (tested against Decimal on Windows, not verified on Colab).
* **Numerical limits.** The bounds cover numerical error with respect to the model only. The per-target SNR has
  **no** bound, because 4.1 exports no per-target power bound.
""")

code(r"""
print(f'relative bounds: T_e {bud3.receiver_noise_temperature_rel_bound:.2e}, T_sys {bud3.system_noise_temperature_rel_bound:.2e},'
      f' N_in {bud3.input_noise_rel_bound:.2e}, N_out {bud3.output_noise_rel_bound:.2e}')
print(f'coherent SNR: {float(nr3.snr_rf_coherent[0]):.6f}, bound {float(nr3.snr_rf_coherent_error_bound[0]):.3e}'
      f' ({float(nr3.snr_rf_coherent_error_bound[0]/nr3.snr_rf_coherent[0]):.2e} relative)')
""")

md(r"""
* **Interpretation.** The noise algebra is exact to rounding. The relative uncertainty of the SNR is that of the echo
  power, inherited from the conservative Stage 3 bound.
* **Valid inferences.** The noise quantities represent the selected model to the printed precision. The coherent
  SNR is certified only to about $3\times10^{-5}$ dB (its bound); the per-target SNRs are not certified (no 4.1
  per-target bound). Digits printed beyond these limits are regression values, not certified ones.
* **Invalid inferences.** That the model is accurate. Model error is not bounded: thermal noise only, matched source,
  flat stages, one $B_n$, $T_a$ an input.
""")

md(r"""
## 27. Checks of Part 3 (SYNTHETIC)

Kinds of check: independent recomputations (P1, P6, P12, P9, the Decimal ones); metamorphic or self-consistency
checks (P2, P4, P13, P15, P16); regression literals (P11, P17 digits, labels).
""")

code(r"""
checks3 = []
def chk3(name, ok, ref):
    checks3.append((name, 'PASS' if ok else 'FAIL', ref))
from decimal import Decimal as Dd, getcontext as gc_
gc_().prec = 50
dk_, dT0_ = Dd('1.380649e-23'), Dd(290)
chk3('kT0 = 4.00388210e-21 W/Hz, -173.97519 dBm/Hz', abs(Dd(kT0_)/(dk_*dT0_) - 1) <= 2*Dd(EPS) and f'{10*math.log10(kT0_/1e-3):.5f}' == '-173.97519', 'P1')
F_lna_ = Dd(10)**(Dd(2)/Dd(10)); G_ = [Dd(s_.gain) for s_ in EX_CHAIN.stages]
Te_ = (F_lna_ - 1)*dT0_ + (1/G_[1] - 1)*dT0_/G_[0]
chk3('EXAMPLE T_e (Decimal cascade)', abs(Dd(bud3.receiver_noise_temperature_k)/Te_ - 1) <= 64*Dd(EPS), 'P6')
chk3('EXAMPLE NF 2.0271870 dB; cable first 5.0000000 dB', f'{bud3.noise_figure_db:.7f}' == '2.0271870' and f'{bud_rev.noise_figure_db:.7f}' == '5.0000000', 'P6')
chk3('E|n|^2 = 2 N_out, quadrature variance = N_out', bud3.output_envelope_mean_square_w == 2*N_ and bud3.output_quadrature_variance_w == N_, 'P2')
chk3('N_out / N_in = G_total', abs(bud3.output_noise_power_w/bud3.input_noise_power_w/EX_CHAIN.total_gain - 1) <= 8*EPS, 'P4')
chk3('EXAMPLE SNR coherent 35.643705 dB', f'{float(nr3.snr_rf_coherent_db[0]):.6f}' == '35.643705', 'P11')
chk3('-40 dB per decade of range', abs(snrR_[0] - snrR_[-1] - 40*math.log10(R_[-1]/R_[0])) <= 1e-9, 'P12')
chk3('-10 dB per decade of B_n', abs(np.polyfit(np.log10(Bs_), coh_, 1)[0] + 10) <= 1e-9, 'P13')
chk3('q_m = 0.5 refused (NaN, reason)', (not m_.snr_defined) and bool(np.all(np.isnan(m_.snr_rf_coherent))) and 'mismatch' in m_.snr_undefined_reason, 'P14')
chk3('q_p = 0 -> SNR 0', bool(np.all(nr_(qp=0.0).snr_rf_coherent == 0.0)), 'P15')
chk3('B_n = 0 -> N = 0, SNR undefined', z_.budget.input_noise_power_w == 0.0 and not z_.snr_defined, 'P16')
chk3('Planck ratio 2.7 GHz / 290 K = 0.99977660', f"{nr3.planck_check['ratio']:.8f}" == '0.99977660', 'P17')
chk3('antenna-efficiency bookkeepings agree', abs(float(a__.snr_rf_coherent[0])/float(b__.snr_rf_coherent[0]) - 1) <= 1e-13, 'P25')
chk3('Mahafza F = 5.3619706 (printed 5.3629 from G3 rounded to 0.158)',f'{mz_.noise_factor:.7f}' == '5.3619706', 'P9')
chk3('labels: SYNTHETIC, not post-mixer / detection, no samples', nr3.label == 'SYNTHETIC' and 'NOT the SNR after a mixer' in nr3.scope
     and not [n__ for n__ in dir(rn) if 'sample' in n__.lower()], 'T24/T26')
for c_ in checks3: print(f'[{c_[1]}] {c_[0]}  ({c_[2]})')
print('ALL PASS' if all(c_[1] == 'PASS' for c_ in checks3) else 'SOME CHECKS FAILED')
""")

md(r"""
## 28. Part 3 summary: validity and limits

| Topic | Status |
|---|---|
| Thermal noise density $kT$, Planck ratio | implemented (4.3), SYNTHETIC; classical for powers, Planck as a diagnostic |
| NF, $T_e$, passive loss at $T_p$ | implemented; NF defined for a matched source at $T_0$ |
| Cascade (Friis by temperatures) | implemented; order checked against the 4.2 stages by name |
| $T_{sys}$, $N_{in}$, $N_{out}$, PSD, envelope statistics (peak convention, factor of two) | implemented; defined quantities, **no samples** |
| RF SNR at the antenna port (coherent, per target, incoherent) | implemented; matched source only; $q_m\ne1$ undefined |
| Band containment, copied validity flags | indicators, not a validity certificate |
| Not in Part 3 | noise waveforms (Stage 6), mixer and LO (Stage 5), IF filter (Stage 6), ADC (Stage 7), processing and detection (Stage 8), shot/flicker/phase noise, non-matched noise parameters |

**Receiver noise before mixing does not establish detection performance.** Part 4 (increment 4.4) integrates the
blocks of Parts 1–3 into one interface; Stage 4 is complete only after the researcher's formal acceptance.
""")

md(r"""
# Part 4: the integrated receiver (increment 4.4)

## 29. The integrated chain and its reference planes

**One entry point.** `stage4.simulate(Stage4Config, t)` composes the reviewed blocks, unchanged:

```
r3 = stage3.simulate(...)            aperture plane: Q_i [W/m^2], wave phasor z [W^0.5/m]   (Stage 3)
p  = receiver.port_quantities(...)   antenna port: A_e0, P_av, P_del [W], b [W^0.5]           (4.1)
c  = rx_chain.receive_chain(...)     port voltage across R_ref, ideal linear chain, v_out [V] (4.2)
n  = rx_noise.rf_snr(...)            T_sys, N_in, N_out [W], E|n_v|^2 [V^2], SNR_RF [1]        (4.3)
```

* The result keeps the four block results and copies their principal fields **without recomputing** them. The only
  new arithmetic is the dB interval of the coherent SNR from its absolute numerical bound.
* **Three reference planes.** The *aperture plane* (a power density in space), the *antenna port* (powers and the
  port voltage; $T_a$, $T_{sys}$, $N_{in}$ and $\mathrm{SNR}_{RF}$ are referred here) and the *receiver output*
  (voltage across $R_M$, $P_{out}$, $N_{out}$, $E|n_v|^2$). A quantity is only comparable with another on the same
  plane.
* **What it is not.** Every phasor is a TX-referenced complex amplitude: not an IF or beat signal, not a mixer output
  (Stage 5), not filtered (Stage 6) or sampled (Stage 7). $\mathrm{SNR}_{RF}$ is the RF SNR at the antenna port in
  $B_n$, **not** a post-mixer, post-filter or post-processing SNR and **not** detection performance. Noise quantities
  are expected values; **no noise sample is generated**. **No receiver delay** (deferred, record 4.2 section 3.4.5).
* **Mismatch (record 4.4 section 2.1).** For $q_m\ne1$ every SNR, $T_{sys}$ and every top-level noise power are NaN.
  The matched-source budget stays available as `matched_source_noise_budget`, labelled, and (the same object) as
  `noise_result.budget` inside the 4.3 block result (labelled there by `matched_source_assumed`): dividing a signal
  power by it is **not** a valid SNR (resolution 4.4, R4.4-02).
* Every number is **SYNTHETIC**: EXAMPLE parameters, not laboratory hardware.

Record (contracts, predictions, tests, mutants): `docs/reviews/4.4_stage4_integration_validation.md`.
""")

code(r"""
from fmcwsim import stage4 as s4
def s3cfg(w, targets, **kw):
    return s3.Stage3Config(w, cfg, ant, A_in, tuple(targets), **kw)
def run4(w=CW24, targets=(TS(10.0),), t=(0.0031,), antenna=RX_A, chain=EX_CHAIN, noise=EX_NOISE, dtx=D_TX, **kw):
    c4 = s4.Stage4Config(s3cfg(w, targets, **kw), antenna, chain, noise, tx_aperture_size_m=dtx)
    return s4.simulate(c4, np.asarray(t, dtype=float))
# EXAMPLE E1 (record 4.4 section 5): CW 2.4 GHz, one stationary target at 10 m (sigma 1 m^2, Gamma 1), RX_A, EX_CHAIN, EX_NOISE
E1 = run4()
for k_, v_ in E1.reference_planes.items():
    print(f'{k_:16s}: {v_}')
print('composition, same objects as the blocks:', E1.output_voltage_phasor_v is E1.chain_result.output_voltage_phasor_v,
      E1.available_power_w is E1.port.available_power_w, E1.snr_rf_coherent is E1.noise_result.snr_rf_coherent)
print('label:', E1.label, '| receiver delay:', E1.receiver_delay[:40], '...')
""")

md(r"""
## 30. Q15: one EXAMPLE target followed plane by plane

* **Question.** What does each block change, and what does it leave unchanged?
* **Prediction (Decimal; record P3, script `scripts_4.4/predictions.py`).**
  * Aperture plane: $Q=9.097305\times10^{-7}$ W/m².
  * Antenna port: $A_{e0}=0.0124168$ m², $P_{av}=P_{del}=1.129593\times10^{-8}$ W ($-49.471$ dBm),
    $|v_{port}|=1.062823$ mV.
  * Receiver output: $G_{total}=50.1187$ (17 dB), $|v_{out}|=15.04842$ mV, $P_{out}=5.661374\times10^{-7}$ W, phase
    $-\pi/3$ relative to the port voltage.
  * Noise: $T_{sys}=462.505$ K, $N_{in}=3.831345\times10^{-12}$ W, $N_{out}=1.920221\times10^{-10}$ W,
    $E|n_v|^2=7.680884\times10^{-8}$ V².
  * $\mathrm{SNR}_{RF}=2948.29$ ($34.695706$ dB), the **same** at the port and at the output: the chain multiplies
    signal and noise by the same $G_{total}$.
* **Variables and units.** Left: powers [dBm] by plane. Right: voltage magnitudes [dBV] (peak).
* **Physical meaning.** The antenna converts a power density into a power; the chain scales power by $G_{total}$ and
  voltage by $\sqrt{G R_M/R_{ref}}$ (here the 1:4 transformer raises the voltage without adding power). The chain adds
  noise, so the SNR cannot improve through it; with $T_{sys}$ referred to the port the RF SNR is the same at both
  planes.
* **Assumptions and validity domain.** Far field (checked with the declared, ASSUMED sizes); matched source and load
  ($q_m=1$); flat, memoryless stages; thermal noise only; one $B_n$ containing the echo.
* **Numerical limits.** Relative error bound of the SNR about $3\times10^{-12}$ here (one CW target).
""")

code(r"""
dBm4 = lambda P: 10*np.log10(np.asarray(P, dtype=float)/1e-3)
dBV4 = lambda V: 20*np.log10(np.asarray(V, dtype=float))
rows4 = [('aperture plane', 'Q_i', float(E1.incident_power_density_w_m2[0, 0]), 'W/m^2'),
         ('antenna port', 'A_e0', float(E1.effective_aperture_m2[0, 0]), 'm^2'),
         ('antenna port', 'P_av', float(E1.available_power_w[0, 0]), 'W'),
         ('antenna port', 'P_del', float(E1.delivered_power_w[0, 0]), 'W'),
         ('antenna port', '|v_port|', float(abs(E1.port_voltage_phasor_v[0])), 'V (peak)'),
         ('antenna port', 'T_sys', E1.system_noise_temperature_k, 'K'),
         ('antenna port', 'N_in', E1.input_noise_power_w, 'W'),
         ('receiver output', '|v_out|', float(abs(E1.output_voltage_phasor_v[0])), 'V (peak)'),
         ('receiver output', 'P_out', float(E1.output_power_w[0]), 'W'),
         ('receiver output', 'N_out', E1.output_noise_power_w, 'W'),
         ('receiver output', 'E|n_v|^2', E1.output_noise_envelope_mean_square_v2, 'V^2 (expected)'),
         ('both', 'SNR_RF', float(E1.snr_rf_coherent[0]), '1')]
for pl_, q_, v_, u_ in rows4:
    print(f'{pl_:16s} {q_:9s} {v_:.9e} {u_}')
dphi_ = float(np.angle(E1.output_voltage_phasor_v[0] / E1.port_voltage_phasor_v[0]))
print(f'SNR_RF = {float(E1.snr_rf_coherent_db[0]):.6f} dB; P_out/N_out = {10*math.log10(float(E1.output_power_w[0])/E1.output_noise_power_w):.6f} dB;'
      f' arg(v_out/v_port) = {dphi_:.12f} rad (-pi/3 = {-math.pi/3:.12f})')
fig, axs = plt.subplots(1, 2, figsize=(12, 3.9))
lab_ = ['$P_{av}$ port', '$P_{del}$ port', '$N_{in}$ port', '$P_{out}$ output', '$N_{out}$ output']
val_ = dBm4([E1.available_power_w[0, 0], E1.delivered_power_w[0, 0], E1.input_noise_power_w, E1.output_power_w[0], E1.output_noise_power_w])
axs[0].bar(lab_, val_, color=['C0', 'C0', 'C3', 'C1', 'C3'])
for i_, v_ in enumerate(val_):
    axs[0].text(i_, v_ + 1, f'{v_:.2f}', ha='center', fontsize=8)
axs[0].set(ylabel='power [dBm]', title='Q15: powers by plane (E1, SYNTHETIC)', ylim=(-100, -20))
axs[0].tick_params(axis='x', labelsize=8); axs[0].grid(True, axis='y', alpha=0.3)
labv_ = ['$|v_{port}|$', '$|v_{out}|$', r'$\sqrt{E|n_v|^2}$ output']
valv_ = dBV4([abs(E1.port_voltage_phasor_v[0]), abs(E1.output_voltage_phasor_v[0]), math.sqrt(E1.output_noise_envelope_mean_square_v2)])
axs[1].bar(labv_, valv_, color=['C0', 'C1', 'C3'])
for i_, v_ in enumerate(valv_):
    axs[1].text(i_, v_ + 1, f'{v_:.2f}', ha='center', fontsize=8)
axs[1].set(ylabel='voltage magnitude [dBV, peak]', title='Q15: voltages (port across R_ref, output across R_M)', ylim=(-90, -20))
axs[1].grid(True, axis='y', alpha=0.3)
plt.tight_layout(); plt.show()
""")

md(r"""
* **Interpretation.**
  * The antenna sets the signal power; the chain adds 17 dB to signal and noise alike. $P_{out}/N_{out}$ equals
    $P_{av}/N_{in}$: the RF SNR is a property of the antenna-port plane, not improved by gain.
  * The voltage gain (23.02 dB) differs from the power gain (17 dB) by $10\log_{10}(R_M/R_{ref})=6.02$ dB: the
    transformer changes the impedance, not the power.
  * The phase stage rotates the output phasor by $-\pi/3$: a constant phase lag, not a delay.
* **Valid inferences.** Within the stated model, the EXAMPLE echo at 10 m is 34.7 dB above the RF thermal noise in
  600 MHz.
* **Invalid inferences.**
  * That the radar "detects" this target or measures anything with this SNR: detection needs mixing, IF filtering,
    sampling and processing (Stages 5–8).
  * That $\sqrt{E|n_v|^2}$ is a noise waveform amplitude that was simulated: it is an expected value.
  * That these numbers describe the laboratory radar: every parameter is EXAMPLE.
""")

md(r"""
## 31. Q16: RF SNR against range for the four waveform families

* **Question.** Does the waveform (CW, sawtooth FMCW, triangle FMCW, SFCW) enter $\mathrm{SNR}_{RF}$?
* **Prediction (derived; record P28).**
  * $\mathrm{SNR}_{RF}\propto R^{-4}$: $-40$ dB per decade of range for every family. E1 values: 40.891784 dB at
    7 m, 34.695706 dB at 10 m, 22.654506 dB at 20 m.
  * The waveform enters only through the echo frequency $f_{echo}$ at the evaluated instant. With the constant-gain law
    ($A_{e0}\propto f^{-2}$) each family is offset from CW by $20\log_{10}(2.4\,\mathrm{GHz}/f_{echo})$; with the
    constant-aperture law all families coincide (to rounding).
* **Variables and units.** Left: range $R$ [m] (log) against $\mathrm{SNR}_{RF}$ [dB], one instant $t=3.1$ ms per
  family. Right: offset from CW [dB] against $R$, for both laws. The 25 ranges are evaluated as separate targets of
  one scene and the **per-target** SNR $P_{av,i}/N_{in}$ is plotted: the SNR each target would have alone (checked
  against a single-target run at 7 m).
* **Physical meaning.** $\mathrm{SNR}_{RF}$ compares the *instantaneous* available echo power with the noise in
  $B_n$. The transmitted power is constant in all four families (constant envelope), so the modulation only shifts
  the frequency at which the antenna is evaluated. Range resolution, processing gain and the IF bandwidth, where the
  waveform does matter, are Stages 5–8.
* **Assumptions and validity domain.** Stationary targets; far field from 7 m with the declared ASSUMED sizes
  ($2D_{TX}^2/\lambda\approx5.8$ m at 2.4 GHz); instant-wise band containment in $B_n=600$ MHz around 2.4 GHz.
* **Numerical limits.** Bounds about $10^{-11}$ relative or less; masked instants (if any) are NaN and not plotted.
""")

code(r"""
R16 = np.geomspace(7.0, 100.0, 25)
FAM = (('CW 2.4 GHz', CW24), ('sawtooth FMCW', SAW), ('triangle FMCW', TRI), ('SFCW', SFCW))
# one scene per family and law with the 25 ranges as separate targets: the PER-TARGET SNR P_av,i / N_in of each target
# is the SNR that target would have alone (one call per scene keeps the notebook fast; each call costs ~1 s, mostly
# provenance hashing)
snr16, off16 = {}, {}
for lab_, w_ in FAM:
    rA_ = run4(w_, [TS(R__) for R__ in R16])
    rB_ = run4(w_, [TS(R__) for R__ in R16], antenna=RX_B)
    snr16[lab_] = np.asarray(rA_.snr_rf_target_db[:, 0], dtype=float)
    snrB_ = np.asarray(rB_.snr_rf_target_db[:, 0], dtype=float)
    fe_ = np.asarray(rA_.echo_frequency_hz[:, 0], dtype=float)
    off16[lab_] = (fe_, snrB_)
    print(f'{lab_:14s}: f_echo {fe_.min():.6e}..{fe_.max():.6e} Hz | outside band: {bool(np.any(rA_.signal_outside_band[:, 0]))}'
          f' | NaN: {int(np.isnan(snr16[lab_]).sum())} | no evaluated indicator fails: {not bool(rA_.snr_out_of_domain[0])}')
r7_ = run4(CW24, (TS(7.0),))
print(f'single-target check at 7 m: coherent {float(r7_.snr_rf_coherent_db[0]):.9f} dB, per-target in the scene {snr16["CW 2.4 GHz"][0]:.9f} dB')
cwA_, cwB_ = snr16['CW 2.4 GHz'], off16['CW 2.4 GHz'][1]
fig, axs = plt.subplots(1, 2, figsize=(12, 3.9))
for lab_, _ in FAM:
    axs[0].semilogx(R16, snr16[lab_], 'o-' if lab_ == 'CW 2.4 GHz' else '.-', ms=3, label=lab_)
axs[0].set(xlabel='range $R$ [m]', ylabel=r'SNR$_{RF}$ [dB]', title='Q16: RF SNR at the antenna port (RX_A, constant gain)')
axs[0].legend(fontsize=8); axs[0].grid(True, which='both', alpha=0.3)
for i_, (lab_, _) in enumerate(FAM[1:]):
    fe_, snrB_ = off16[lab_]
    axs[1].semilogx(R16, snr16[lab_] - cwA_, '.-', color=f'C{i_+1}', label=f'{lab_}: constant gain')
    axs[1].semilogx(R16, 20*np.log10(2.4e9/fe_), 'k:', lw=0.8)
    axs[1].semilogx(R16, snrB_ - cwB_, 'x', color=f'C{i_+1}', ms=4, label=f'{lab_}: constant aperture')
axs[1].set(xlabel='range $R$ [m]', ylabel='SNR offset from CW [dB]', title='Q16b: offset = $20\\log_{10}(2.4$ GHz$/f_{echo})$ (dotted)')
axs[1].legend(fontsize=7); axs[1].grid(True, which='both', alpha=0.3)
plt.tight_layout(); plt.show()
print(f'CW slope: {(cwA_[-1]-cwA_[0])/math.log10(R16[-1]/R16[0]):.9f} dB/decade; CW at 7 m {cwA_[0]:.6f} dB')
print('max |offset - 20 log10(2.4 GHz / f_echo)| (constant gain):',
      max(float(np.max(np.abs(snr16[l_] - cwA_ - 20*np.log10(2.4e9/off16[l_][0])))) for l_, _ in FAM), 'dB')
print('max |offset| (constant aperture):', max(float(np.max(np.abs(off16[l_][1] - cwB_))) for l_, _ in FAM), 'dB')
""")

md(r"""
* **Interpretation.** All four families follow the same $R^{-4}$ line. Under the constant-gain law they differ by a
  fraction of a dB, entirely explained by the antenna aperture at the instantaneous echo frequency; under the
  constant-aperture law they coincide. At this plane the waveform family is not an SNR parameter. (At $t=3.1$ ms the
  triangle is on its up-slope, so its $f_{echo}$ and its curve coincide with the sawtooth; the SFCW curve lies only
  0.01 dB from them, so at this scale the left panel shows two visually distinct curves, not four.)
* **Valid inferences.** The RF SNR at one instant depends on range, RCS, the antenna at $f_{echo}$, $T_{sys}$ and
  $B_n$, not on how the frequency is swept.
* **Invalid inferences.**
  * That FMCW and CW have the same detection performance or range accuracy: integration time, IF bandwidth and
    processing gain (Stages 5–8) are absent here.
  * That the offsets describe a real antenna: both laws are modelling choices.
  * That a 600 MHz noise band is the operating bandwidth of a receiver: it is an EXAMPLE RF band chosen to contain
    the sweep.
""")

md(r"""
## 32. Q17: numerical uncertainty near a coherent null

* **Question.** When two echoes almost cancel, how much of the computed output voltage and SNR is numerical?
* **Prediction (derived; record P7).** Two targets at the same range with $\Gamma_1=+1$ and $\Gamma_2=-(1-\epsilon)$:
  $|v_{out}|\approx\epsilon\,|v_{out,single}|$ while the absolute bound $e_{out}$ stays about constant
  ($\approx$ the single-target bound times 2). Below $\epsilon\approx e_{out}/|v_{out,single}|$ the computed value is
  no longer certified by the bound; at $\epsilon=0$ the dB interval has a lower end of $-\infty$.
* **Variables and units.** Left: $\epsilon$ [1] (log) against $|v_{out}|$ and $e_{out}$ [V]. Right: $\epsilon$ against
  $\mathrm{SNR}_{RF}$ [dB] with its interval $[10\log_{10}(\mathrm{SNR}-e),\,10\log_{10}(\mathrm{SNR}+e)]$.
* **Physical meaning.** Near a null the *relative* precision is lost; only an absolute statement ("smaller than the
  bound") remains. This is numerical error with respect to the model, not model error.
* **Assumptions and validity domain.** E1 geometry, CW, both targets at 10 m.
* **Numerical limits.** The bound is the propagated Stage 3 / 4.1 / 4.2 bound (conservative).
""")

code(r"""
eps17 = np.concatenate([[0.0], np.logspace(-16, 0, 17)])
v17, e17, s17, lo17, hi17 = [], [], [], [], []
for e__ in eps17:
    r_ = run4(CW24, (TS(10.0, 0.0, 1.0), TS(10.0, 0.0, -(1.0 - e__))))
    v17.append(abs(r_.output_voltage_phasor_v[0])); e17.append(float(r_.output_voltage_error_bound_v[0]))
    s17.append(float(r_.snr_rf_coherent_db[0])); lo17.append(float(r_.snr_rf_coherent_db_interval[0, 0])); hi17.append(float(r_.snr_rf_coherent_db_interval[1, 0]))
v17, e17, s17, lo17, hi17 = map(np.array, (v17, e17, s17, lo17, hi17))
fig, axs = plt.subplots(1, 2, figsize=(12, 3.9))
axs[0].loglog(eps17[1:], v17[1:], 'o-', ms=3, label='$|v_{out}|$ computed')
axs[0].loglog(eps17[1:], e17[1:], 'r--', label='absolute bound $e_{out}$')
axs[0].loglog(eps17[1:], eps17[1:]*abs(E1.output_voltage_phasor_v[0]), 'k:', lw=0.8, label=r'$\epsilon\,|v_{out,single}|$')
axs[0].set(xlabel=r'$\epsilon$ ($\Gamma_2 = -(1-\epsilon)$) [1]', ylabel='[V]', title='Q17: output voltage near a coherent null')
axs[0].legend(fontsize=8); axs[0].grid(True, which='both', alpha=0.3)
ok_ = np.isfinite(lo17[1:])
axs[1].semilogx(eps17[1:], s17[1:], 'o-', ms=3, label=r'SNR$_{RF}$')
axs[1].fill_between(eps17[1:], np.where(ok_, lo17[1:], -400), hi17[1:], color='C1', alpha=0.3, label='dB interval (lower $-\\infty$ shaded to the axis)')
axs[1].set(xlabel=r'$\epsilon$ [1]', ylabel=r'SNR$_{RF}$ [dB]', title='Q17b: SNR and its numerical interval', ylim=(-300, 50))
axs[1].legend(fontsize=8); axs[1].grid(True, which='both', alpha=0.3)
plt.tight_layout(); plt.show()
print(f'single target (E1): |v_out| = {abs(E1.output_voltage_phasor_v[0]):.4e} V, bound {float(E1.output_voltage_error_bound_v[0]):.3e} V')
print(f'epsilon = 0: |v_out| = {v17[0]:.3e} V, bound {e17[0]:.3e} V; SNR interval [{lo17[0]}, {hi17[0]:.2f}] dB')
i_ = int(np.argmax(ok_)) + 1
print(f'smallest epsilon with a finite lower end: {eps17[i_]:.1e} (|v_out| {v17[i_]:.3e} V, bound {e17[i_]:.3e} V)')
""")

md(r"""
* **Interpretation.** Down to $\epsilon\approx10^{-11}$ the computed voltage follows $\epsilon|v_{single}|$ and
  is above the bound. Below that the value is no longer certified by the (conservative) bound: only "smaller than
  the bound" can be stated, and the dB interval opens to $-\infty$. (The computed value still tracks the exact float
  value of $1+\Gamma_2$ for about two more decades, because the bound is conservative; true rounding residue appears
  near $\epsilon\lesssim10^{-14}$. The x-axis is the nominal $\epsilon$: $10^{-16}$ is stored as $1.11\times10^{-16}$.)
  A printed SNR such as $-200$ dB at a null has no meaning beyond "below the bound".
* **Valid inferences.** The interface tells when a result has no useful relative precision: compare the value with its
  absolute bound, or read the lower end of the dB interval.
* **Invalid inferences.**
  * That a real receiver would see a null this deep: no real scene has two identical point targets with exactly
    opposite reflection coefficients, and noise, multipath and the antenna pattern are not modelled.
  * That the bound measures model error: it only covers floating-point error with respect to the selected models.
""")

md(r"""
## 33. Q18: coherent against incoherent power — the C2 limiting case

* **Question.** When does the time average of the coherent power equal the incoherent sum $P_1+P_2$?
* **Prediction (derived; record 4.4 section 2.2, P23).** For $b=b_1+b_2$ with **constant** amplitudes and a **constant**
  frequency difference $\Delta f$, the cross term $X=P_{coh}-P_1-P_2=A_1A_2\cos(\psi_0+2\pi\Delta f\,u)$ has the window
  mean
  $$\bar X=A_1A_2\,\frac{\sin(\psi_0+W)-\sin\psi_0}{W},\qquad W=2\pi\Delta f\,T,$$
  zero for every $\psi_0$ iff $\Delta f\,T$ is an integer, otherwise bounded by $A_1A_2/(\pi|\Delta f|T)$. Limiting
  case: sawtooth, stationary targets at 8 m and 10 m, law constant aperture, $\Delta f=S(\tau_2-\tau_1)=336.8997$ Hz
  (period 2.96824 ms).
* **Variables and units.** Window length $\Delta f\,T$ [beat periods] against $\bar X/(A_1A_2)$ [1].
* **Physical meaning.** Two echoes at different delays have different instantaneous frequencies; their powers beat.
  Averaging over whole beat periods is guaranteed to remove the beat (for every phase) when nothing else changes;
  otherwise it is not guaranteed.
* **Assumptions and validity domain.** Both delayed instants on the same ramp (window from 1 ms to below 19 ms);
  constant aperture (so $A_i$ constant); stationary targets (so $\Delta f$ constant).
* **Numerical limits.** Midpoint rule with 512 points per period (error well below $10^{-5}A_1A_2$).
""")

code(r"""
RXc = RX_B                                           # law 'constant_aperture': A_e0 independent of f -> A_i constant
S18 = 505e6 / 0.02
df18 = S18 * (2*10.0/C0 - 2*8.0/C0)
Pd18, M18, t018 = 1.0/df18, 512, 1e-3
t18 = t018 + (np.arange(6*M18) + 0.5) * Pd18 / M18
r18 = run4(SAW, (TS(8.0), TS(10.0)), t18, antenna=RXc, noise=None)
P1_, P2_ = r18.available_power_w
AA18 = 2*math.sqrt(P1_[0]*P2_[0])                    # A1 A2 in P = |b|^2/2 units
X18 = r18.coherent_available_power_w - P1_ - P2_
b1_, b2_ = (run4(SAW, (s_,), (t018, t018 + Pd18/8), antenna=RXc, noise=None).port.available_phasor for s_ in (TS(8.0), TS(10.0)))
psi0_ = float(np.angle(b1_[0]*np.conj(b2_[0])))
sg_ = 1.0 if float(np.angle(b1_[1]*np.conj(b2_[1])/(b1_[0]*np.conj(b2_[0])))) > 0 else -1.0
n18 = np.arange(1, 6*M18 + 1) / M18                  # window length in beat periods
Xbar18 = np.cumsum(X18) / np.arange(1, X18.size + 1) / AA18
nn_ = np.linspace(n18[0], n18[-1], 2000)
closed18 = (np.sin(psi0_ + 2*np.pi*sg_*nn_) - np.sin(psi0_)) / (2*np.pi*sg_*nn_)
fig, ax = plt.subplots(figsize=(9, 3.9))
ax.plot(n18, Xbar18, lw=1.5, label=r'$\bar X/(A_1A_2)$ from Stage4Result')
ax.plot(nn_, closed18, 'k:', lw=1, label='closed form')
ax.plot(nn_, 1/(np.pi*nn_), color='0.6', lw=0.8, label=r'$\pm 1/(\pi\,\Delta f\,T)$')
ax.plot(nn_, -1/(np.pi*nn_), color='0.6', lw=0.8)
ax.plot(np.arange(1, 7), Xbar18[np.arange(1, 7)*M18 - 1], 'ro', ms=4, label='integer number of beat periods')
ax.set(xlabel=r'window length $\Delta f\,T$ [beat periods]', ylabel=r'$\bar X/(A_1A_2)$ [1]', title='Q18: cross-term mean (C2 limiting case, SYNTHETIC)', ylim=(-0.4, 0.4))
ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
plt.tight_layout(); plt.show()
print(f'delta f = {df18:.7f} Hz (module: {abs(float(r18.echo_frequency_hz[0, 0] - r18.echo_frequency_hz[1, 0])):.4f} Hz); P1, P2 constant to'
      f' {max(np.max(np.abs(P1_/P1_[0]-1)), np.max(np.abs(P2_/P2_[0]-1))):.1e}')
print('cross-term mean at integer windows / (A1 A2):', [f'{x_:.1e}' for x_ in Xbar18[np.arange(1, 7)*M18 - 1]])
eb18_ = r18.port.available_phasor_error_bound
tol18 = float(np.max(np.abs(r18.port.available_phasor)*eb18_ + 0.5*eb18_**2)) / AA18 + 1e-12   # propagated 4.1 bound on X (record P23)
print(f'propagated numerical bound on the cross term / (A1 A2): {tol18:.1e}')
w45_ = int(4.5*M18) - 1
c45_ = (math.sin(psi0_ + 2*math.pi*sg_*4.5) - math.sin(psi0_)) / (2*math.pi*sg_*4.5)
print(f'4.5 periods: simulated {Xbar18[w45_]:.8f}, closed form {c45_:.8f}')
""")

md(r"""
* **Interpretation.** At whole numbers of beat periods the cross-term mean is zero within the propagated numerical
  bound (printed residuals of order $10^{-10}A_1A_2$: finite-precision phases and the float grid); in between it follows
  the closed form inside the $1/(\pi\Delta f T)$ envelope. Constant amplitudes, constant $\Delta f$ and an integer
  number of beat periods form a **sufficient** condition (exact for every initial phase), not a necessary one: special
  amplitude modulations or particular phases can also give zero. Outside it the equality is **not guaranteed** and must
  be assessed: with the constant-gain law (amplitudes change along the chirp), with FMCW moving targets (the delays,
  hence $\Delta f$, change) or with a non-integer window it is in general approximate. The 4.3 example (moving
  targets, constant gain) gave $6.7\times10^{-3}$, kept as recorded; that deviation is dominated by the $A_{e0}(f)$
  amplitude drift (stationary targets with constant gain give $7.4\times10^{-3}$, moving targets with constant
  aperture $7\times10^{-4}$; review 4.4 R4.4-07).
* **Valid inferences.** Under the stated (sufficient) conditions the incoherent sum equals the average coherent power;
  otherwise the equality is not guaranteed and its error must be assessed.
* **Invalid inferences.**
  * That this beat is the IF signal: it is a property of the power of a sum of two RF phasors at the antenna port;
    the IF signal is formed by the mixer (Stage 5).
  * That the per-target SNRs add to the coherent SNR at every instant.
""")

md(r"""
## 34. Final table: signal and noise quantities, reference planes and units

| Quantity | Symbol | Plane | Unit | Field of `Stage4Result` | Defined in |
|---|---|---|---|---|---|
| incident power density (per target) | $Q_i$ | aperture plane | W/m² | `incident_power_density_w_m2` | Stage 3 |
| echo frequency (per target) | $f_{echo,i}$ | aperture plane | Hz | `echo_frequency_hz` | Stage 3 |
| matched co-polarized effective aperture | $A_{e0}(f_{echo,i})$ | antenna port | m² | `effective_aperture_m2` | 4.1 |
| available / delivered power (per target) | $P_{av,i}$, $P_{del,i}$ | antenna port | W | `available_power_w`, `delivered_power_w` | 4.1 |
| coherent available / delivered power | $\lvert b\rvert^2/2$ | antenna port | W | `coherent_available_power_w`, `coherent_delivered_power_w` | 4.1 |
| port voltage (complex peak, across $R_{ref}$) | $v_{port}$ | antenna port | V | `port_voltage_phasor_v` | 4.2 |
| output voltage (complex peak, across $R_M$) | $v_{out}$ | receiver output | V | `output_voltage_phasor_v` | 4.2 |
| output signal power | $P_{out}=G_{total}P_{del}$ | receiver output | W | `output_power_w` | 4.2 |
| total power gain, insertion phase | $G_{total}$, $\sum\theta_k$ | chain | 1 (dB), rad | `total_gain`, `total_gain_db`, `total_insertion_phase_rad` | 4.2 |
| receiver noise temperature, noise figure | $T_e$, NF | receiver (matched source at $T_0$) | K, dB | `receiver_noise_temperature_k`, `noise_figure_db` | 4.3 |
| system noise temperature | $T_{sys}=T_a+T_e$ | antenna port | K | `system_noise_temperature_k` (NaN if $q_m\ne1$) | 4.3 |
| input-referred noise power in $B_n$ | $N_{in}=kT_{sys}B_n$ | antenna port | W | `input_noise_power_w` (NaN if $q_m\ne1$) | 4.3 |
| output noise power in $B_n$ | $N_{out}=N_{in}G_{total}$ | receiver output | W | `output_noise_power_w` (NaN if $q_m\ne1$) | 4.3 |
| output noise envelope mean square (expected) | $E\lvert n_v\rvert^2=2R_MN_{out}$ | receiver output | V² | `output_noise_envelope_mean_square_v2` (NaN if $q_m\ne1$) | 4.3 |
| output noise quadrature variance (expected) | $R_MN_{out}$ | receiver output | V² | `output_noise_quadrature_variance_v2` (NaN if $q_m\ne1$) | 4.3 |
| RF SNR (coherent, per target, incoherent sum) | $\mathrm{SNR}_{RF}=P_{av}/N_{in}$ | antenna port ($=P_{out}/N_{out}$ for $q_m=1$) | 1, dB | `snr_rf_coherent(_db)`, `snr_rf_target_db`, `snr_rf_incoherent_sum` | 4.3 |
| numerical bounds | $e_{out}$, $e_{SNR}$, dB interval | as the quantity | V, 1, dB | `output_voltage_error_bound_v`, `snr_rf_coherent_error_bound`, `snr_rf_coherent_db_interval` | 4.2, 4.3, 4.4 |
| domain indicators | — | — | bool | `uncertain`, `domain_defined_all`, `out_of_domain_any`, `signal_outside_band`, `snr_out_of_domain`, `domain_evaluated` | 4.1–4.3 |

Signal and noise powers are additive in expectation on the same plane:
$(\lvert v_{out}\rvert^2+E\lvert n_v\rvert^2)/(2R_M)=P_{out}+N_{out}$. The peak convention $P=\lvert x\rvert^2/(2R)$ holds
for every phasor; the noise envelope mean square is $2R_MN_{out}$ (3.01 dB above $R_MN_{out}$ per quadrature).
""")

code(r"""
print('units declared by Stage4Result (selection):')
for k_ in ('incident_power_density_w_m2', 'available_power_w', 'port_voltage_phasor_v', 'output_voltage_phasor_v',
           'output_power_w', 'system_noise_temperature_k', 'input_noise_power_w', 'output_noise_power_w',
           'output_noise_envelope_mean_square_v2', 'snr_rf_coherent_db_interval'):
    print(f'  {k_:38s} {E1.units[k_]}')
lhs_ = (abs(E1.output_voltage_phasor_v[0])**2 + E1.output_noise_envelope_mean_square_v2) / (2*E1.output_impedance_ohm)
print(f'(|v_out|^2 + E|n_v|^2)/(2 R_M) = {lhs_:.12e} W;  P_out + N_out = {float(E1.output_power_w[0]) + E1.output_noise_power_w:.12e} W')
m4 = run4(antenna=rx.ReceiveAntennaConfig(10.0, 2.4e9, 'constant_gain', mismatch=0.5, aperture_size_m=0.22, aperture_size_source='ASSUMED'))
print('q_m = 0.5: SNR', float(m4.snr_rf_coherent[0]), '| N_in', m4.input_noise_power_w, '| T_sys', m4.system_noise_temperature_k,
      '| reason:', m4.snr_undefined_reason)
print('           matched-source budget kept, labelled:', m4.matched_source_noise_budget_note[:60], '...')
""")

md(r"""
## 35. Checks of Part 4 (SYNTHETIC)

Kinds of check: Decimal or closed-form recomputations (P3, P23, P28); composition identities (P1); rules (P7, P9, P14,
P15, P24–P26); regression literals (SNR digits).
""")

code(r"""
checks4 = []
def chk4(name, ok, ref):
    checks4.append((name, 'PASS' if ok else 'FAIL', ref))
chk4('E1 SNR_RF 34.695706 dB', f'{float(E1.snr_rf_coherent_db[0]):.6f}' == '34.695706', 'P3')
chk4('E1 |v_out| = 1.504842018e-2 V (rel 1e-9)', abs(abs(E1.output_voltage_phasor_v[0])/1.504842018e-2 - 1) <= 1e-9, 'P3')
chk4('composition: block fields are the block objects', E1.output_power_w is E1.chain_result.output_power_w
     and E1.effective_aperture_m2 is E1.port.effective_aperture_m2 and E1.snr_rf_coherent is E1.noise_result.snr_rf_coherent, 'P1')
chk4('arg(v_out / v_port) = -pi/3', abs(dphi_ + math.pi/3) <= 1e-12, 'P3')
gv_ = 20*math.log10(abs(E1.output_voltage_phasor_v[0])/abs(E1.port_voltage_phasor_v[0]))
chk4('voltage gain 23.02 dB = G_total dB + 10 log10(R_M/R_ref)', abs(gv_ - E1.total_gain_db - 10*math.log10(E1.output_impedance_ohm/E1.reference_impedance_ohm)) <= 1e-9
     and f'{gv_:.2f}' == '23.02', 'R4.4-01')
chk4('SNR = P_av/N_in = P_out/N_out', abs(float(E1.available_power_w[0, 0])/E1.input_noise_power_w/float(E1.snr_rf_coherent[0]) - 1) <= 1e-12
     and abs(float(E1.output_power_w[0])/E1.output_noise_power_w/float(E1.snr_rf_coherent[0]) - 1) <= 1e-12, 'P15')
chk4('signal + noise power identity', abs(lhs_/(float(E1.output_power_w[0]) + E1.output_noise_power_w) - 1) <= 16*EPS, 'P14')
chk4('E|n_v|^2 = 2 R_M N_out (3.01 dB)', E1.output_noise_envelope_mean_square_v2 == 2*E1.output_impedance_ohm*E1.output_noise_power_w, 'P13')
chk4('-40 dB/decade, 7 m 40.891784 dB', abs((cwA_[-1]-cwA_[0])/math.log10(R16[-1]/R16[0]) + 40) <= 1e-9 and f'{cwA_[0]:.6f}' == '40.891784', 'P28')
chk4('per-target SNR in the scene = single-target coherent SNR (7 m)', abs(snr16['CW 2.4 GHz'][0] - float(r7_.snr_rf_coherent_db[0])) <= 1e-9, 'Q16')
chk4('waveform enters only through f_echo (constant gain)', max(float(np.max(np.abs(snr16[l_] - cwA_ - 20*np.log10(2.4e9/off16[l_][0])))) for l_, _ in FAM) <= 1e-9, 'Q16')
chk4('constant aperture: families coincide', max(float(np.max(np.abs(off16[l_][1] - cwB_))) for l_, _ in FAM) <= 1e-9, 'Q16')
chk4('null: |v_out| <= bound, dB lower end -inf', v17[0] <= e17[0] and lo17[0] == -math.inf, 'P7')
chk4('C2: integer windows zero within the propagated bound', bool(np.all(np.abs(Xbar18[np.arange(1, 7)*M18 - 1]) <= tol18)), 'P23')
chk4('C2: 4.5 periods = closed form (1e-5 A1A2), not zero', abs(Xbar18[w45_] - c45_) <= 1e-5 and abs(c45_) > 1e-3, 'P23')
chk4('q_m = 0.5: SNR, N_in, T_sys NaN; budget labelled', math.isnan(float(m4.snr_rf_coherent[0])) and math.isnan(m4.input_noise_power_w)
     and math.isnan(m4.system_noise_temperature_k) and 'NOT a valid SNR' in m4.matched_source_noise_budget_note, 'P9/P24')
chk4('labels: SYNTHETIC; no receiver delay; no noise samples', E1.label == 'SYNTHETIC' and 'deferred' in E1.receiver_delay
     and not [n__ for n__ in dir(s4) if 'sample' in n__.lower()], 'P25/P26')
for c_ in checks4: print(f'[{c_[1]}] {c_[0]}  ({c_[2]})')
print('ALL PASS' if all(c_[1] == 'PASS' for c_ in checks4) else 'SOME CHECKS FAILED')
""")

md(r"""
## 36. Part 4 summary: validity and limits of Stage 4

| Topic | Status |
|---|---|
| Integrated interface `stage4.simulate` (Stage 3 → 4.1 → 4.2 → 4.3) | implemented (4.4), composition only, SYNTHETIC |
| Reference planes: aperture plane, antenna port, receiver output | explicit in the result (`reference_planes`, `units`) |
| RF SNR at the antenna port | matched source only; for $q_m\ne1$ undefined (NaN), budget labelled |
| Coherent vs incoherent power | equal on average for every phase if amplitudes and $\Delta f$ are constant over whole beat periods (sufficient condition); otherwise not guaranteed |
| Numerical uncertainty | absolute bounds; dB interval with $-\infty$ lower end near nulls |
| Validity indicators | not a validity certificate: see `domain_evaluated`; antenna characteristics are modelling choices |
| Not in Stage 4 | receiver delay (deferred), mixer and LO (Stage 5), IF filter and noise waveforms (Stage 6), ADC (Stage 7), processing and detection (Stage 8), non-matched noise parameters, measured hardware |

**The RF SNR before mixing does not establish detection performance.** Stage 4 becomes complete only after the
researcher's formal acceptance; Colab execution of NB-B3 Parts 1–4 is pending researcher confirmation.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
    "language_info": {"name": "python"},
    "colab": {"provenance": []}})
OUT.write_text(nbf.writes(nb), encoding="utf-8")
print("wrote", OUT)
