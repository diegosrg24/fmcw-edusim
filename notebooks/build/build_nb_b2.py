"""Generator for notebooks/NB-B2_propagation_target.ipynb. Edit THIS file, never the notebook.

Run:  .venv\\Scripts\\python.exe notebooks/build/build_nb_b2.py
"""
import sys
from pathlib import Path
import nbformat as nbf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _first_cell import import_cell      # shared first cell: project import + provenance check (no computation)

OUT = Path(__file__).resolve().parents[1] / "NB-B2_propagation_target.ipynb"
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# NB-B2 — Propagation and target (Stage 3)

**Chain so far:** generator (Stage 1, accepted) → transmitter and antenna (Stage 2, accepted) → **one point
target, stationary (Parts 1 and 2) or moving at constant radial velocity (Part 3); several stationary point targets
(Part 4); several moving point targets (Part 5); the integrated interface (Part 6)** → the echo arriving back at
the radar.

**Part 1 (increment 3.1, sections 1–9): the delay only.** The echo is treated as a *lossless delayed replica* of
the transmitted waveform. **Part 2 (increment 3.2, sections 10–16): how strong the echo is** (radar range equation
up to the radar's aperture plane). Questions of Part 1:
1. What is the echo of a stationary point target, and how long does it take to come back? (section 3)
2. For a CW transmitter, what does the range do to the echo? (section 4)
3. For FMCW and SFCW, how do the transmitted and the returning waveform differ at the same instant? (section 5)
4. Which different ranges give the same echo? (section 6)

Questions of Part 2:
5. How much power density reaches the target, and how much comes back to the radar? (section 11)
6. What does "the field falls as 1/R each way" mean for the echo wave? (section 12)
7. What do the radar cross section σ and the reflection factor Γ each do? (section 13)
8. What would an aperture collect, and where does the formula stop being valid? (section 14)

Questions of Part 3 (increment 3.3, sections 17–24: a target moving at constant radial velocity):
9. Where was the target when it reflected the wave, and how good are the simpler delay models? (section 18)
10. For a CW transmitter, what does the motion do to the echo? (section 19)
11. For FMCW and SFCW, how do delay and Doppler combine? (section 20)
12. Can the model follow a millimetre? (numerical precision; section 21)
13. How does the echo strength change while the target moves? (section 22)

Questions of Part 4 (increment 3.4, sections 25–31: several stationary targets):
14. How do the echoes of two stationary targets combine at the radar? (section 26)
15. What does the sum look like as phasors, and how does it relate to Richards' composite RCS? (section 27)
16. With a chirp, how does the combination change in time, and when is "add the powers" right? (section 28)
17. Is the superposition numerically safe at large times and near cancellation? (section 29)

Questions of Part 5 (increment 3.5, sections 32–38: several targets moving at constant radial velocities):
18. CW: what does motion do to the combination of two echoes? (section 33)
19. What do the phasors do: rotation (Doppler) versus length (range)? (section 34)
20. With a chirp, which part of the interference rate is delay and which is Doppler? (section 35)
21. Is the superposition of moving echoes numerically safe? (section 36)

Question of Part 6 (increment 3.6, sections 39–40: the integrated chain):
22. With the same targets, what does each waveform family change, and what does it not change? (section 39)

**Not in this notebook:** acceleration, vibration or breathing-like motion (constant velocities only).
**Not in Stage 3 at all:** the receive antenna as a block, the receiver, a
received voltage, noise, the mixer, the beat signal, sampling and processing (Stages 4–7). Here two waveforms are
only *compared*; nothing is multiplied or filtered.

> Every number in this notebook is **SYNTHETIC**. Ranges and reflection factors are **EXAMPLE** values. The
> kHz-scaled waveforms need very large EXAMPLE ranges to make the delay visible; they are not radar scenarios.

**Colab:** open this notebook from the repository (badge in the README). The first code cell clones the repository
once per Colab session.

**Which `fmcwsim` is used?** The first code cell always imports the package from the project copy that contains
this notebook, prints its path, version, source fingerprint and git revision where there is one, and stops if the
sources differ from those this notebook was built with. A run on this computer is a *local* run; only a run inside
Google Colab is a Colab run.
""")

code(import_cell() + r"""
import math
import numpy as np
import matplotlib.pyplot as plt
from fmcwsim import waveform as wf, transmitter as tx, target as tg
plt.rcParams.update({'figure.dpi': 100, 'axes.grid': True, 'grid.alpha': 0.3})
EPS = np.finfo(float).eps
print('fmcwsim', fmcwsim.__version__)
""")

md(r"""
## 1. Model, units and assumptions

The transmitted signal at the antenna is $s_{TX}(t)=A_{out}\cos\varphi_{TX}(t)$ with instantaneous frequency
$f(t)$ (Stages 1–2). A point target stands at a constant range $R$ from the radar. The wave travels to the target
and back at speed $c$:

$$\tau=\frac{2R}{c},\qquad f_{echo}(t)=f(t-\tau),\qquad \varphi_{echo}(t)=\varphi_{TX}(t-\tau)+\arg\Gamma,$$
$$s_{rep}(t)=|\Gamma|\,A_{out}\cos\varphi_{echo}(t)\quad\text{(lossless delayed replica)} .$$

| Symbol | Unit | Meaning | Status |
|---|---|---|---|
| $R$ | m | range of the point target, constant | input, ≥ 0 (EXAMPLE values) |
| $c$ | m/s | propagation speed, 299 792 458 m/s (vacuum) by default | constant |
| $\tau$ | s | round-trip delay | DERIVED |
| $\Gamma$ | – | complex reflection factor, $|\Gamma|\le1$: amplitude factor and constant phase at reflection | input (educational) |
| $s_{rep}$ | V | the transmitted voltage delayed and multiplied by $|\Gamma|$ | **not** the received voltage |
| $\Delta\varphi=\varphi_{TX}(t)-\varphi_{echo}(t)$ | rad | phase lag of the echo at the same instant | comparison |
| $\Delta f=f(t)-f_{echo}(t)$ | Hz | frequency offset at the same instant | comparison |

**Source (Richards, 2nd ed., equation images read visually on 2026-11-11).** Eq. (2.2), PDF p. 90: the echo of a
scatterer at range $R_0=ct_0/2$ is $k\,a(t-t_0)\,e^{j[2\pi F_t(t-t_0)+\theta(t-t_0)+\phi(t)]}+n(t)$: the transmitted signal
delayed by $t_0$, scaled by $k$, with an extra phase and noise. Eq. (2.98), PDF p. 152: for a range $R$ the carrier
phase of the echo is $-\tfrac{4\pi}{\lambda}R$. Richards writes these for a pulse. Using the same "delayed replica"
for continuous FMCW and SFCW waveforms, and every consequence below, is derived in this project.

| Assumption | Type |
|---|---|
| point target, constant range | educational idealization (motion: increment 3.3) |
| one propagation path, constant $c$ | idealization (no multipath, no dispersion) |
| monostatic: transmit and receive at the same place | model definition |
| transmitter on for all $t$ (no turn-on transient) | model definition (the Stage 1 waveform is defined for every $t$) |
| $\Gamma$ independent of frequency | educational idealization |
| **no spreading loss**: $s_{rep}$ has the transmitted amplitude times $|\Gamma|$ | deliberate omission; the amplitude law is increment 3.2 |
| no noise | deliberate omission |

## 2. Parameter scale

The waveforms are the kHz-scaled Stage 1 examples, so that they can be plotted. To see their delay we use the
EXAMPLE delay $\tau$ = 1 ms, i.e. $R=c\tau/2$ = 149 896 m. This is a plotting scale, not a radar scenario. Numbers
at a realistic scale (2.1475 GHz EXAMPLE carrier, ranges of metres) are computed analytically, without sampling the
carrier.
""")

code(r"""
gens = [('sawtooth', wf.make_waveform(wf.example_scaled('sawtooth')), 'vco'),
        ('triangle', wf.make_waveform(wf.example_scaled('triangle')), 'vco'),
        ('CW', wf.example_cw_scaled(), 'vco'),
        ('SFCW', wf.example_sfcw_scaled(), 'continuous')]
cfg = tx.TxConfig(gain_db=13.0, phase_rad=0.7, R_load=50.0)        # EXAMPLE transmitter of NB-B1
A_in = 0.3
tau_ex = 1e-3                                                       # EXAMPLE delay for the scaled waveforms
R_ex = tg.range_from_delay(tau_ex)
print(f'c = {tg.C0:.0f} m/s')
print(f'EXAMPLE (scaled): tau = {tau_ex*1e3:.3f} ms  <->  R = {R_ex:.3f} m')
for R_ in (1.5, 15.0, 150.0):
    print(f'R = {R_:6.1f} m  ->  tau = 2R/c = {tg.round_trip_delay(R_)*1e9:10.4f} ns')
""")

md(r"""
## 3. Q1 — What is the echo of a stationary point target, and when does it arrive?

**Prediction (validation record T1–T4, written before the computation).**
* $\tau=2R/c$: 10.007 ns for 1.5 m, 1.0007 µs for 150 m; 1 ms corresponds to 149 896 m.
* The echo's frequency law is the transmitted one shifted to the right by $\tau$: $f_{echo}(t)=f(t-\tau)$, for the
  four waveforms. A CW echo has the same constant frequency.
* With $R=0$ and $\Gamma=1$ the replica is the transmitted signal itself; with $\Gamma=-1$ it is inverted.
""")

code(r"""
fs = 40e3; t = (np.arange(0, int(30e-3*fs)) + 0.5) / fs
fig, axs = plt.subplots(1, 4, figsize=(16, 3.6))
for ax, (name, g, m) in zip(axs, gens):
    T = tx.Transmitter(g, cfg, A_in); e = tg.Echo(T, tg.PointTarget(R_ex))
    ax.plot(t*1e3, T.inst_frequency(t)/1e3, label='transmitted f(t)')
    ax.plot(t*1e3, e.inst_frequency(t)/1e3, '--', label=r'echo f(t-$\tau$)')
    ax.set(xlabel='t [ms]', ylabel='frequency [kHz]' if name == 'sawtooth' else '', title=f'Q1 {name}: echo delayed by 1 ms'); ax.legend(fontsize=7, loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=2)
    same = np.array_equal(e.inst_frequency(t), g.inst_frequency(t - e.tau))
    print(f'{name:9s} f_echo(t) == f(t - tau) bitwise: {same};  tau = {e.tau*1e3:.6f} ms')
fig.tight_layout(); plt.show()
g = gens[0][1]; T = tx.Transmitter(g, cfg, A_in)
e0 = tg.Echo(T, tg.PointTarget(0.0)); em = tg.Echo(T, tg.PointTarget(0.0, -1.0))
print('R = 0, Gamma = 1: replica == transmitted signal (bitwise):', np.array_equal(e0.signal(t, fs=fs), T.signal(t, fs=fs)))
print('R = 0, Gamma = -1: max |replica + transmitted| / A_out =', f'{np.max(np.abs(em.signal(t, fs=fs) + T.signal(t, fs=fs)))/T.A_out:.1e}')
""")

md(r"""
**Reading.** In each panel the dashed curve is the solid one moved 1 ms to the right. For the sawtooth and the
triangle the two curves are parallel lines on the ramps; for the SFCW the echo changes step 1 ms later; for CW the
two lines coincide. The check prints `True`: the echo frequency is exactly the transmitted law at $t-\tau$. A
target at zero range returns the signal unchanged, and $\Gamma=-1$ inverts it.

**Interpretation.** In this lossless model a stationary point target does one thing to the waveform: it delays
it, so here the range appears only through $\tau$ (the amplitude of a real echo also depends on the range:
increment 3.2). The rest of this notebook looks at how $\tau$ shows up for each kind of waveform.

**Limits.** The replica has the *transmitted* amplitude (times $|\Gamma|$). A real echo is weaker by many orders of
magnitude (increment 3.2). The delay is formed as $t-\tau$ in floating point: its precision is about
$\varepsilon|t|$, so a 10 ns delay evaluated at $t$ = 1 s is known to about $10^{-8}$ of its value (section 7).

## 4. Q2 — For a CW transmitter, what does the range do to the echo?

**Prediction (validation record T5, written before the computation).**
* The echo is the same tone: $\Delta f=0$.
* It lags by a constant phase $\Delta\varphi=2\pi f_0\tau-\arg\Gamma=4\pi R/\lambda-\arg\Gamma$, with $\lambda=c/f_0$.
* Moving the target by $\lambda/2$ changes the lag by $2\pi$ and leaves the echo unchanged; by $\lambda/4$ it inverts
  it. So the phase of a CW echo fixes the range only modulo $\lambda/2$.
* EXAMPLE, 2.1475 GHz: $\lambda$ = 13.960 cm, $\lambda/2$ = 6.980 cm; $R$ = 1.5 m gives 135.02 rad = 21.49 cycles.
""")

code(r"""
lab = wf.example_cw_lab_like(); lam = tg.C0 / lab.f0
TL = tx.Transmitter(lab, cfg, A_in)
Rs = np.linspace(1.40, 1.70, 601)
lag = np.array([float(tg.Echo(TL, tg.PointTarget(R_)).phase_lag(1e-3)) for R_ in Rs])       # analytic: no carrier sampling
fig, axs = plt.subplots(1, 3, figsize=(16, 3.7))
axs[0].plot(Rs*100, lag, label=r'$\Delta\varphi$ (model)'); axs[0].plot(Rs*100, 4*np.pi*Rs/lam, 'k:', label=r'$4\pi R/\lambda$')
axs[0].set(xlabel='range R [cm]', ylabel='phase lag [rad]', title='Q2a: CW phase lag vs range (2.1475 GHz EXAMPLE)'); axs[0].legend(fontsize=8)
axs[1].plot(Rs*100, np.mod(lag, 2*np.pi))
for k_ in range(int(np.ceil(1.40/(lam/2))), int(1.70/(lam/2)) + 1): axs[1].axvline(k_*lam/2*100, color='0.7', lw=0.8)
axs[1].set(xlabel='range R [cm]', ylabel=r'phase lag modulo $2\pi$ [rad]', title=r'Q2b: the lag repeats every $\lambda/2$ = 6.98 cm')
gcw = gens[2][1]; Tc_ = tx.Transmitter(gcw, cfg, A_in); lam_s = tg.C0 / gcw.f0
tt = np.arange(0, int(3e-3*400e3)) / 400e3
for R_, lab_ in ((R_ex/2, f'R = {R_ex/2e3:.1f} km'), (R_ex/2 + lam_s/4, r'R + $\lambda_s/4$'), (R_ex/2 + lam_s/2, r'R + $\lambda_s/2$')):
    axs[2].plot(tt*1e3, tg.Echo(Tc_, tg.PointTarget(R_)).signal(tt, fs=400e3), label=lab_, ls='-' if 'R =' in lab_ else '--')
axs[2].set(xlabel='t [ms]', ylabel='replica [V]', title=f'Q2c: scaled CW (1 kHz, $\\lambda_s$ = {lam_s/1e3:.1f} km, EXAMPLE)')
axs[2].legend(fontsize=7, loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=3)
fig.tight_layout(); plt.show()
print(f'lambda = c/f0 = {lam*100:.3f} cm; lambda/2 = {lam*50:.3f} cm   (scaled 1 kHz CW of Q2c: lambda_s = {lam_s/1e3:.3f} km)')
for R_ in (1.5, 1.5 + lam/4, 1.5 + lam/2):
    e = tg.Echo(TL, tg.PointTarget(R_)); l_ = float(e.phase_lag(1e-3))
    print(f'R = {R_*100:9.4f} cm: phase lag = {l_:9.4f} rad = {l_/(2*np.pi):8.4f} cycles;  frequency offset = {float(e.frequency_offset(1e-3)):.1f} Hz')
tgrid = np.linspace(0, 0.02, 2001)
print('lag constant in time (max - min over 20 ms, R = 1.5 m):', f'{np.ptp(tg.Echo(TL, tg.PointTarget(1.5)).phase_lag(tgrid)):.1e} rad')
""")

md(r"""
**Reading.**
* Q2a: the lag grows linearly with the range and lies on $4\pi R/\lambda$: 135.02 rad at 1.5 m.
* Q2b: taken modulo $2\pi$ it is a sawtooth in $R$ with period $\lambda/2$ = 6.98 cm (grey lines).
* Q2c (scaled 1 kHz CW, whose wavelength is $\lambda_s$ = 299.8 km, an EXAMPLE plotting scale): the replica for
  $R+\lambda_s/2$ lies on the one for $R$ = 74.9 km; the one for $R+\lambda_s/4$ is inverted. (74.9 km happens to be
  $\lambda_s/4$, so the base replica is itself inverted with respect to the transmitted signal.)
* Table: adding $\lambda/4$ adds π (0.5 cycle) to the lag, adding $\lambda/2$ adds $2\pi$; the frequency offset is 0.
  The lag is constant in time to about $10^{-7}$ rad over 20 ms (rounding).

**Interpretation.** In this model a CW echo carries the range only in its phase, and a phase is known modulo
$2\pi$. Even for a known reflection phase $\arg\Gamma$, the phase lag alone cannot tell 1.50 m from 1.50 m + 6.98 cm
(with an unknown $\arg\Gamma$ it fixes no absolute range at all). The lag is, however, very sensitive to *changes*
of range: 1 mm changes the lag by $4\pi\cdot10^{-3}/\lambda$ = 0.090 rad = 5.2°. This is the kinematic basis of
displacement sensing with CW; whether a given radar can measure that phase is a question for the receiver stages.

**Limits.** No amplitude, no noise, no receiver: the lag is a property of the two waveforms, not a measurement.
The statement "no absolute range from CW" concerns the phase of a single tone; it says nothing about other ways of
getting range.

## 5. Q3 — For FMCW and SFCW, how do the transmitted and the returning waveform differ at the same instant?

**Prediction (validation record T6–T8, written before the computation).** With $S=B/T_c$ and $\tau$ = 1 ms:
* **Sawtooth**, while $t$ and $t-\tau$ are on the same ramp: $\Delta f=S\tau=2SR/c$ = 400 Hz, constant. At the start
  of a ramp (first 1 ms) the echo is still the idle tone, so $\Delta f$ rises from 0 to 400 Hz; when the transmitter
  goes idle the echo is still finishing its ramp, so $\Delta f$ runs from −3600 Hz to −4000 Hz; then 0.
* **Triangle:** +400 Hz on the up ramp, −400 Hz on the down ramp, with a linear passage of 1 ms at each vertex.
* **SFCW** (here $\tau$ = 1 ms is shorter than the dwell $T_{step}$ = 2.5 ms): 0 Hz once the echo is on the same
  step; +500 Hz during the first 1 ms of each dwell (−3500 Hz at the wrap). While the echo is on the transmitter's
  step the phase lag is $2\pi f_k\tau$: it grows by $2\pi\,\Delta f_{step}\,\tau$ per step. For $\tau\ge T_{step}$
  the echo is never on the transmitter's step, the offset is not 0 and the lag is no longer $2\pi f_k\tau$ (what
  remains true then depends on the phase convention: section 6).
* At a realistic scale (lab-like EXAMPLE chirp, $S$ = 25.25 GHz/s): $\Delta f=2SR/c$ = 168.45 Hz per metre; 252.67 Hz
  at 1.5 m.
""")

code(r"""
fig, axs = plt.subplots(1, 4, figsize=(17, 3.7))
for ax, (name, g, m) in zip(axs[:3], [gens[0], gens[1], gens[3]]):
    e = tg.Echo(tx.Transmitter(g, cfg, A_in), tg.PointTarget(R_ex))
    nrep = 4 if name == 'sawtooth' else 2                              # a whole number of repetitions, so that shares are exact
    t = (np.arange(0, int(round(nrep*g.T_rep*fs))) + 0.5) / fs + 2*g.T_rep
    df = e.frequency_offset(t)
    ax.plot((t - 2*g.T_rep)*1e3, df, '.', ms=2)
    ax.set(xlabel='t [ms]', ylabel=r'$\Delta f=f(t)-f(t-\tau)$ [Hz]' if name == 'sawtooth' else '', title=f'Q3 {name}: TX - echo frequency offset')
    vals, counts = np.unique(np.round(df, 3), return_counts=True)
    top = [x for x in sorted(zip(counts, vals), reverse=True)[:3] if x[0] >= 0.01*df.size]
    print(f'{name:9s} most frequent offsets [Hz] (share of instants): ' + ', '.join(f'{v:+.1f} ({c_/df.size:.0%})' for c_, v in top))
labc = wf.example_lab_like(); glab = wf.make_waveform(labc); Tl = tx.Transmitter(glab, cfg, A_in)
Rr = np.linspace(0.5, 10.0, 39)
dfl = np.array([float(tg.Echo(Tl, tg.PointTarget(R_)).frequency_offset(0.01)) for R_ in Rr])    # mid-ramp, analytic
axs[3].plot(Rr, dfl, 'o', ms=3, label='model (mid-ramp)'); axs[3].plot(Rr, 2*labc.slope*Rr/tg.C0, 'k:', label='2 S R / c')
axs[3].set(xlabel='range R [m]', ylabel=r'$\Delta f$ [Hz]', title='Q3d: lab-like EXAMPLE chirp, offset vs range'); axs[3].legend(fontsize=8)
fig.tight_layout(); plt.show()
print(f'lab-like EXAMPLE: S = {labc.slope/1e9:.2f} GHz/s; 2S/c = {2*labc.slope/tg.C0:.3f} Hz per metre; R = 1.5 m -> {float(tg.Echo(Tl, tg.PointTarget(1.5)).frequency_offset(0.01)):.3f} Hz')
sf = gens[3][1]; es = tg.Echo(tx.Transmitter(sf, cfg, A_in), tg.PointTarget(R_ex))
tc = (np.arange(8) + 0.9) * 2.5e-3 + 0.04                           # late in each dwell
lagk = es.phase_lag(tc)
print('SFCW phase lag per step / (2 pi) [cycles]:', np.round(lagk/(2*np.pi), 6))
print('   predicted f_k tau:                     ', np.round((1e3 + 500*np.arange(8))*tau_ex, 6), ' (increment per step: 0.5 cycle)')
""")

md(r"""
**Reading.**
* Sawtooth (four repetitions shown): a plateau at +400 Hz for most of each ramp (73 % of the instants, as printed:
  9 ms of every 12.25 ms), a short rise from 0 at the start of the ramp, a negative excursion to −4000 Hz when the
  transmitter goes idle, and 0 for the rest of the idle time (10 %).
* Triangle (two repetitions): plateaus at +400 Hz and −400 Hz (45 % each) joined by 1 ms ramps.
* SFCW (two repetitions): 0 Hz for 60 % of the time, +500 Hz for the first 1 ms of each dwell (35 %), and −3500 Hz
  for 1 ms at the wrap (5 %).
* Q3d: at the realistic scale the offset is proportional to the range, 168.45 Hz per metre; 252.67 Hz at 1.5 m.
* SFCW phase lag: 1.0, 1.5, 2.0, … cycles on steps 0, 1, 2, …: exactly $f_k\tau$, growing by half a cycle per step.

**Interpretation.** A linear sweep turns a *time* delay into a *frequency* offset: because the transmitted
frequency keeps rising at $S$ Hz/s, the echo that left $\tau$ earlier is $S\tau$ lower. That offset is proportional
to the range. For the triangle its sign follows the direction of the sweep. A stepped waveform has no such offset
(while the echo is on the transmitter's step both are the same tone, which needs $\tau<T_{step}$); the delay then
appears in the *phase lag of each step*, which advances linearly with the step frequency.

These are properties of the two waveforms. Turning them into a measurable signal (multiplying the echo with the
transmitted signal and filtering) is the job of the mixer, Stage 5; nothing of that is done here.

**Limits.**
* The plateau exists only while $t$ and $t-\tau$ are on the same ramp: for a fraction $\tau/T_c$ of each ramp the
  offset is something else. With $\tau$ = 1 ms and $T_c$ = 10 ms that is 10 %; at 1.5 m and 20 ms it is $5\times10^{-7}$.
* Only the offset of the *instantaneous frequencies* is shown. The echo and the transmitted signal are not
  band-limited (NB-A §9e, NB-B1 §8), and no spectrum is computed here.
* The scaled example needs a 150 km EXAMPLE range to produce a visible 1 ms delay.

## 6. Q4 — Which different ranges give the same echo?

**Prediction (validation record T5, T8, T9, written before the computation).**
* **Periodic waveform:** the echo frequency law depends on $\tau$ only modulo $T_{rep}$. Ranges $R$ and
  $R+cT_{rep}/2$ give the same $f_{echo}(t)$. The replica *signals* are also equal under the 'reset' phase model,
  and under 'vco' only if the phase per repetition is a whole number of cycles; otherwise the two echo phases
  differ by a constant (the scaled sawtooth: 32.25 cycles per repetition → a quarter cycle).
  For the SFCW 'coherent' convention the phase difference between the two echoes depends on the step unless
  $N\,T_{step}\,f_k$ is a whole number for every step (true for the scaled example).
* **SFCW:** while the echo is on the transmitter's step ($\tau<T_{step}$, instants later than $\tau$ in the dwell)
  the step-to-step increment of the phase lag is $2\pi\,\Delta f_{step}\,\tau$ in the three phase conventions. Two
  ranges that differ by $c/(2\Delta f_{step})$ and both satisfy this give the same increments modulo $2\pi$. This
  condition is **sufficient, not necessary**. In general the increments of two ranges agree modulo one cycle when
  both echoes are the same number of steps behind the transmitter, or when (difference in steps behind) ×
  $\Delta f\,T_{step}$ is a whole number. Scaled example ($\Delta f\,T_{step}$ = 1.25; $c/(2\Delta f)$ = 299.8 km;
  $cT_{step}/2$ = 374.7 km), base range 20 km, a third range two periods away ($\tau$ = 4.13 ms > $T_{step}$, one
  step behind):
  * 'coherent': increments differ by 3.25 cycles → **no** coincidence; 'reset': 0.75 cycle → no coincidence;
  * 'continuous' (the default; the lag is the integral of $f$ over the last τ seconds): they differ by exactly
    2 cycles → coincidence **for any delay**, on steps not reached by the sweep wrap.

  (History: the first version stated the rule without any condition, review S-01; the corrected version then
  presented $\tau<T_{step}$ as necessary, which the focused verification V-01 showed to be false for 'continuous'.)
* **CW:** $\lambda/2$ (section 4).
""")

code(r"""
g = gens[0][1]; T = tx.Transmitter(g, cfg, A_in)
Rp = tg.repetition_range_period(g)
a, b = tg.Echo(T, tg.PointTarget(R_ex)), tg.Echo(T, tg.PointTarget(R_ex + Rp))
t = (np.arange(0, int(30e-3*fs)) + 0.5) / fs + 0.02
fig, axs = plt.subplots(1, 3, figsize=(16, 3.7))
axs[0].plot((t-0.02)*1e3, a.inst_frequency(t)/1e3, lw=3, alpha=0.4, label=f'R = {R_ex/1e3:.1f} km')
axs[0].plot((t-0.02)*1e3, b.inst_frequency(t)/1e3, 'k--', lw=1, label=f'R + c T_rep/2 = {(R_ex+Rp)/1e3:.1f} km')
axs[0].set(xlabel='t [ms]', ylabel='echo frequency [kHz]', title='Q4a: sawtooth, two ranges, same echo frequency law'); axs[0].legend(fontsize=7)
for m_, col in (('reset', 'C0'), ('vco', 'C1')):
    d_ = a.phase(t, model=m_) - b.phase(t, model=m_)
    axs[1].plot((t-0.02)*1e3, d_/(2*np.pi), '.', ms=2, color=col, label=f"phase model '{m_}'")
axs[1].set(xlabel='t [ms]', ylabel='echo phase difference [cycles]', title='Q4b: phase difference between the two echoes'); axs[1].legend(fontsize=8)
sf = gens[3][1]; Ts_ = tx.Transmitter(sf, cfg, A_in); R1 = 20e3; Rper = tg.C0/(2*500.0)
tc = (np.arange(8) + 0.9) * 2.5e-3 + 0.04
inc = {}
for R_, mk, nm in ((R1, 'o', 'tau < T_step'), (R1 + Rper, 'x', 'tau < T_step'), (R1 + 2*Rper, '^', 'tau > T_step')):
    l_ = tg.Echo(Ts_, tg.PointTarget(R_)).phase_lag(tc, model='coherent')
    inc[R_] = np.diff(l_)[1:] / (2*np.pi)                      # increments between steps 1..7 [cycles]
    inc[(R_, 'continuous')] = np.diff(tg.Echo(Ts_, tg.PointTarget(R_)).phase_lag(tc, model='continuous'))[1:] / (2*np.pi)
    axs[2].plot(np.arange(1, 8), np.mod(l_[1:] - l_[1], 2*np.pi), mk, ms=7, label=f'R = {R_/1e3:.1f} km ({nm})')
axs[2].set(xlabel='step index k', ylabel=r'phase lag relative to step 1, modulo $2\pi$ [rad]', title=r"Q4c: SFCW ('coherent'), ranges c/(2 $\Delta f$) apart")
axs[2].legend(fontsize=7, loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=1)
axs[0].legend(fontsize=7, loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=2)
fig.tight_layout(); plt.show()
print(f'sawtooth: T_rep = {g.T_rep*1e3:.2f} ms -> c T_rep / 2 = {Rp/1e3:.3f} km; max |f_echo(R) - f_echo(R + c T_rep/2)| = {np.max(np.abs(a.inst_frequency(t) - b.inst_frequency(t))):.1e} Hz')
for m_ in ('reset', 'vco'):
    d_ = (a.phase(t, model=m_) - b.phase(t, model=m_)) / (2*np.pi)
    print(f"   echo phase difference, model '{m_}': {np.min(d_):.6f} ... {np.max(d_):.6f} cycles")
print(f'SFCW: c T_step/2 = {tg.C0*2.5e-3/2/1e3:.3f} km (delay shorter than the dwell only below this range)')
for j_ in (1, 2):
    d_ = inc[R1 + j_*Rper] - inc[R1]
    dc_ = inc[(R1 + j_*Rper, 'continuous')] - inc[(R1, 'continuous')]
    print(f"   R + {j_} c/(2 df): tau = {tg.round_trip_delay(R1 + j_*Rper)*1e3:.3f} ms; increment difference to R = 20 km: 'coherent' {d_.min():.4f} ... {d_.max():.4f} cycles; 'continuous' {dc_.min():.4f} ... {dc_.max():.4f} cycles")
print(f'SFCW: c/(2 df) = {Rper/1e3:.3f} km; lab-like EXAMPLE values: c T_rep/2 = {tg.C0*20e-3/2/1e3:.1f} km for T_rep = 20 ms; c/(2 df) = {tg.C0/(2*5.05e6):.2f} m for df = 5.05 MHz')
""")

md(r"""
**Reading.**
* Q4a: the echo frequency of the target at 149.9 km and of the one 1836 km farther lie on top of each other; the
  printed difference is at rounding level.
* Q4b: under 'reset' the two echo phases are equal (0 cycles); under 'vco' they differ by a constant 32.25 cycles,
  i.e. a quarter cycle modulo one: the signals are not identical.
* Q4c ('coherent' convention, steps 1 to 7): the phase lags of 20.0 km and 319.8 km (one period apart, both with
  $\tau<T_{step}$), taken relative to step 1 and modulo $2\pi$, coincide step by step: their increments differ by
  exactly 1 cycle. The range two periods away (619.6 km, $\tau$ = 4.13 ms > $T_{step}$) does **not** coincide: its
  increments differ by 3.25 cycles, a quarter cycle off per step (its marker falls on the others again at step 5,
  where four increments add up to 13 whole cycles). Under the 'continuous' convention the printed difference for
  the same range is exactly 2 cycles: there the three ranges would coincide.
* For the lab-like EXAMPLE values: $cT_{rep}/2$ = 2998 km for a 20 ms repetition, and $c/(2\Delta f)$ = 29.68 m for
  5.05 MHz steps.

**Interpretation.** A waveform that repeats cannot distinguish a delay from that delay plus one repetition by its
frequency law: this is the origin of the range ambiguity of periodic waveforms. Whether the *phase* also repeats
depends on the phase convention of the transmitter (Stage 1): a continuous-phase VCO carries an extra constant
unless each repetition holds a whole number of cycles. For the SFCW, in this model the step-to-step lag
increments repeat with the much shorter period $c/(2\Delta f)$. That is guaranteed for the three phase conventions
among ranges whose delay is shorter than the dwell ($R<cT_{step}/2$). For longer delays the echo belongs to an
earlier step and the answer depends on the transmitter's phase convention: it still holds for a continuous-phase
synthesizer, and in general not for the 'coherent' and 'reset' conventions.

**Limits.** These are equalities between ideal lossless replicas. In practice a target 1836 km farther returns a
far weaker echo (3.2) and other effects intervene; nothing is said here about detecting or resolving targets. The
$c/(2\Delta f)$ periodicity is derived for the phase lags of the model; $\tau<T_{step}$ with instants later than
$\tau$ in each dwell is a sufficient condition, and steps reached by the sweep wrap are excluded; no range profile
is formed and no measurement ambiguity is demonstrated.

## 7. Valid domain of this block (documented)

| Quantity | Domain | Basis |
|---|---|---|
| range $R$ | finite real scalar ≥ 0 m | point target, constant range |
| speed $c$ | finite, > 0 m/s (default: vacuum) | non-dispersive medium |
| $\Gamma$ | finite real or complex scalar, $|\Gamma|\le1$ | passive reflection; frequency independent |
| range and speed together | the delay $2R/c$ must be a finite float64 (otherwise refused) | float64 |
| time instants, echo | as the generator, applied to the **delayed** instants $t-\tau$ (real; $|t-\tau|<t_{lim}$, i.e. $-t_{lim}+\tau<t<t_{lim}+\tau$; non-finite → NaN) | inherited (Stage 1) |
| time instants, phase lag and frequency offset | additionally $|t|<t_{lim}$ (the transmitted waveform is evaluated at $t$) | inherited |
| sampling of the replica | as the generator (same $f_{max}$; a threshold on the instantaneous frequency) | inherited |
| delay precision | rounding of $t-\tau$ at most $\varepsilon\max(|t|,|t-\tau|)/2$: relative error of the delay about $\varepsilon|t|/(2\tau)$ for $|t|\gg\tau$ | float64 |
| **loss of a small delay at large $|t|$** | no warning is given. For the delay of 1.5 m ($\tau$ = 10.0069 ns; the actual error depends on the particular delay and lies between 0 and the bound): the bound $\varepsilon|t|/(2\tau)$ is about $10^{-8}$ at 1 s (actual error about $10^{-9}$); the actual relative error is about $5\times10^{-4}$ at $10^5$ s and 7 % at $10^7$ s; at $10^8$ s the delay is wrong by about 50 %; above $2^{27}$ s ≈ $1.3\times10^8$ s, $t-\tau=t$ and the offset and the lag are exactly 0. Use instants of the order of the observation time | float64; tested |
| phase lag precision | absolute error about twice the Stage 1 phase budget $\varepsilon(|\varphi|+P+2\pi f_{max}|t|)$, although the lag is small | difference of two large phases |
""")

code(r"""
checks = []
def chk(name, ok, detail): checks.append((name, 'PASS' if ok else 'FAIL', detail))
tgrid = (np.arange(-2000, 2000) + 0.37) / fs
chk('tau(1.5 m) = 10.0069 ns; R(1 ms) = 149896.229 m', abs(tg.round_trip_delay(1.5)*1e9 - 10.0069) <= 5e-5 and abs(R_ex - 149896.229) <= 5e-4, 'T1')
for name, g_, m_ in gens:
    T_ = tx.Transmitter(g_, cfg, A_in); e_ = tg.Echo(T_, tg.PointTarget(R_ex, 0.5j))
    chk(f'{name}: f_echo(t) == f(t - tau) (bitwise)', np.array_equal(e_.inst_frequency(tgrid), g_.inst_frequency(tgrid - e_.tau)), 'T2')
    ref = T_.phase(tgrid - e_.tau, model=m_) + np.pi/2
    chk(f'{name}: phi_echo = phi_TX(t - tau) + arg(Gamma)', bool(np.all(np.abs(e_.phase(tgrid, model=m_) - ref) <= 2*EPS*(np.abs(ref) + 4))), 'T3')
    e0_ = tg.Echo(T_, tg.PointTarget(0.0))
    chk(f'{name}: R = 0, Gamma = 1 -> replica == transmitted signal', np.array_equal(e0_.signal(tgrid, fs=fs, model=m_), T_.signal(tgrid, fs=fs, model=m_)), 'T4')
l15 = float(tg.Echo(TL, tg.PointTarget(1.5)).phase_lag(1e-3))
chk('CW 2.1475 GHz, R = 1.5 m: lag = 4 pi R / lambda = 135.02 rad', abs(l15 - 4*np.pi*1.5/lam) <= 1e-6 and abs(l15 - 135.02) <= 5e-3, f'{l15:.4f} rad')
chk('CW: R + lambda/2 adds 2 pi to the lag', abs(float(tg.Echo(TL, tg.PointTarget(1.5 + lam/2)).phase_lag(1e-3)) - l15 - 2*np.pi) <= 1e-6, 'T5')
es_ = tg.Echo(tx.Transmitter(gens[0][1], cfg, A_in), tg.PointTarget(R_ex))
chk('scaled sawtooth, mid-ramp: offset = S tau = 400 Hz', abs(float(es_.frequency_offset(0.005)) - 400.0) <= 1e-6, 'T6')
chk('lab-like chirp, R = 1.5 m: offset = 2 S R / c = 252.67 Hz', abs(float(tg.Echo(Tl, tg.PointTarget(1.5)).frequency_offset(0.01)) - 252.67) <= 5e-3, 'T6')
et_ = tg.Echo(tx.Transmitter(gens[1][1], cfg, A_in), tg.PointTarget(R_ex))
chk('triangle: +400 Hz on the up ramp, -400 Hz on the down ramp', abs(float(et_.frequency_offset(0.005)) - 400.0) <= 1e-6 and abs(float(et_.frequency_offset(0.015)) + 400.0) <= 1e-6, 'T7')
chk('SFCW: phase lag on step k = 2 pi f_k tau', bool(np.all(np.abs(lagk - 2*np.pi*(1e3 + 500*np.arange(8))*tau_ex) <= 1e-9)), 'T8')
chk('sawtooth: R and R + c T_rep/2 give the same echo frequency law', float(np.max(np.abs(a.inst_frequency(t) - b.inst_frequency(t)))) <= 1e-6, 'T9')
chk('SFCW: R and R + c/(2 df), both with tau < T_step: increments differ by whole cycles', bool(np.all(np.abs(inc[R1 + Rper] - inc[R1] - 1.0) <= 1e-9)), 'T8 with its condition')
chk("SFCW 'coherent': R + 2 c/(2 df) (tau > T_step) does NOT coincide: 3.25 cycles", bool(np.all(np.abs(inc[R1 + 2*Rper] - inc[R1] - 3.25) <= 1e-9)), 'review S-01')
chk("SFCW 'continuous': R + 2 c/(2 df) (tau > T_step) DOES coincide: 2 whole cycles", bool(np.all(np.abs(inc[(R1 + 2*Rper, 'continuous')] - inc[(R1, 'continuous')] - 2.0) <= 1e-9)), 'verification V-01')
ref = False
try:
    tg.Echo(Tl, tg.PointTarget(1.5)).signal(np.arange(1000)/1e6)
except ValueError:
    ref = True
chk('GHz replica not sampled at 1 MHz (inherited guard)', ref, 'ValueError raised')
for c_ in checks: print(f'[{c_[1]}] {c_[0]}  ({c_[2]})')
print('ALL PASS' if all(c_[1] == 'PASS' for c_ in checks) else 'SOME CHECKS FAILED')
""")

md(r"""
## 8. Verification summary (SYNTHETIC)

The checks above repeat, inside the notebook, the main claims tested in `tests/test_nb_b2_target.py` (oracles:
closed forms, exact rational arithmetic for the delay, the Stage 1 generator at shifted instants). Validation
record: `docs/reviews/3.1_stationary_target_validation.md`. This is numerical consistency of a model, not a
measurement of a target.

## 9. Limitations of Part 1

* **Lossless.** The replica has the transmitted amplitude times $|\Gamma|$. The strength of a real echo (radar
  range equation, radar cross section) is Part 2 below. $s_{rep}$ must not be read as a received voltage.
* **One stationary point target, one path, constant $c$, no noise.** Motion, several targets, clutter and multipath
  come later or are outside the model.
* **No receiver.** The phase lag and the frequency offset are comparisons of two waveforms at the same instant. No
  beat signal exists in this notebook; the mixer is Stage 5.
* **Numerical.** The delayed instant is formed in float64 from absolute instants; the precision of a small delay
  degrades with the absolute time at which it is evaluated (about $\varepsilon|t|/(2\tau)$) and the delay is lost
  altogether at very large $|t|$, without a warning (section 7); a phase lag is a difference of two large phases;
  a delayed instant that falls within the Stage 1 boundary tolerance is moved onto the boundary.
* **SFCW rule.** The $c/(2\Delta f)$ periodicity of section 6 is guaranteed for delays shorter than the dwell
  *at instants later than both delays in the dwell*; between the two delays, and for longer delays, it depends on
  the phase convention (it always holds for 'continuous').
* **Scale.** The plotted examples are kHz-scaled with a 150 km EXAMPLE range. The realistic-scale numbers are
  analytic and use EXAMPLE parameters, not the laboratory radar's.
* Nothing here says whether a radar can *detect* or *resolve* anything.

**Study (Richards, 2nd ed.):** §2.1 (PDF p. 89–90), eq. (2.2), the echo model; §2.2.1 (PDF p. 90–94), the range
equation, for the next increment; §2.6.2 (PDF p. 152–153), eq. (2.98), delay and phase of the echo.
""")

md(r"""
---
# Part 2 — How strong is the echo? (increment 3.2)

## 10. Model, reference planes and units

Part 1 treated the echo as a lossless copy. Part 2 follows the **power** from the transmit chain of Stage 2 to
the target and back to the radar, with the radar range equation (Richards, 2nd ed., eq. (2.3)–(2.7), PDF p. 91–92;
equation images read visually on 2026-11-11):

$$Q_t=\frac{G_tP_t}{4\pi R^2},\qquad P_b=\sigma\,Q_t,\qquad Q_b=\frac{P_b}{4\pi R^2}=\frac{G_tP_t\,\sigma}{(4\pi)^2R^4},\qquad P_r=Q_b\,A_e .$$

```
 Stage 2 (accepted)                      Part 2 of this notebook                          Stage 4 (not defined yet)
 generator -> amplifier -> antenna  ==>  target plane (range R)  ==>  radar aperture plane  ...  receive antenna, load, voltage
   P_in        P_t = G_PA P_in             Q_t [W/m^2]                  Q_b [W/m^2]               P_r = Q_b A_e only if A_e is GIVEN
               EIRP = G_t P_t              P_b = sigma Q_t [W]
```

| Symbol | Unit | Meaning | Status |
|---|---|---|---|
| $P_t$ | W | carrier power at the transmit-antenna terminals (cycle average; contains $G_{PA}$) | Stage 2 |
| $G_t$ | – | transmit-antenna gain $\eta D$ on boresight; EIRP $=G_tP_t$ | Stage 2 |
| $R$ | m | range of the point target, $R>0$ | input (EXAMPLE) |
| $Q_t$ | W/m² | power density incident on the target | eq. (2.4) |
| $\sigma$ | m² | radar cross section: the area that, intercepting $Q_t$ and re-radiating **isotropically**, would give the observed backscatter. *Not* the physical area | eq. (2.5), (2.33)–(2.36) |
| $P_b$ | W | $\sigma Q_t$: power of that fictional isotropic radiator (not a power that flows) | eq. (2.5) |
| $Q_b$ | W/m² | backscattered power density at the radar | eq. (2.6) |
| $a_t,\ a_b$ | W^½/m | wave amplitudes $\sqrt{2Q_t}$, $\sqrt{2Q_b}$ (peak amplitude of a sinusoidal wave quantity whose mean square is $Q$) | defined in this project |
| $A_e$ | m² | effective aperture of *a* receiving antenna: power delivered to its load per incident power density | eq. (1.11); **must be given** |
| $P_r$ | W | $Q_bA_e$ | eq. (2.7) |

**Γ and σ are different quantities.** Γ (Part 1) is a dimensionless complex factor; σ is an area. They are linked
here by a *definition of this project* (educational, not from Richards): the target is a body of fixed shape whose
backscattered field is Γ times what the same shape would backscatter with a unit reflection factor. Because σ is
quadratic in the backscattered field amplitude (eq. (2.36)),
$$\sigma=|\Gamma|^2\,\sigma_{ref},$$
with $\sigma_{ref}$ [m²] the radar cross section of that shape for $\Gamma=1$ (an input; no RCS formula of any shape
is used). $|\Gamma|$ acts **only** through σ; $\arg\Gamma$ acts **only** on the echo phase (Part 1). The replica
amplitude $|\Gamma|A_{out}$ of Part 1 is not used in Part 2.

**Each factor is counted once.** $G_{PA}$ is inside $P_t$; $G_t$ is inside the EIRP; the target's own directivity
is inside σ (isotropic re-radiation is assumed in its definition); the receive aperture appears only in $P_r$.
Like the EIRP, $P_b$ is the power of an *equivalent isotropic* radiator, so it can be larger than $P_t$ (it is in
the EXAMPLE below); no power is created.

**What is deliberately missing (identified, not invented).**
* *A receive antenna.* Stage 3 ends at the radar's aperture plane ($Q_b$). Richards' ideal free-space formula (2.8),
  $P_r=P_tG^2\lambda^2\sigma/((4\pi)^3R^4)$, assumes that the transmit antenna also receives. This project has not
  yet defined its receive side (Stage 4), so $P_r$ is given only for an aperture supplied explicitly.
* *A received voltage.* It needs the load impedance of the receive antenna; not defined.
* *Losses* $L_s$, $L_a$ of eq. (2.9)–(2.11): taken as 1. *Noise:* none.
* *The electric field in V/m:* needs the wave impedance of the medium; not introduced. Amplitudes are given as
  $\sqrt{2Q}$.

| Assumption | Type |
|---|---|
| free space, lossless medium | idealization (Richards' derivation) |
| target on boresight; in the far field of the antenna; radar in the far field of the target (beyond $d^2/\lambda$ or $2d^2/\lambda$, with $d$ the largest dimension of the antenna or target; Richards PDF p. 45) | **required by the model and not checkable by the code** (the model has no sizes) |
| point target, stationary, monostatic geometry, one polarization | idealization |
| $\Gamma$, $\sigma_{ref}$, $G_t$ independent of frequency | idealization |
| $P_t$ is the cycle-averaged power of a constant-envelope carrier | Stage 2 convention; constant in time for CW/FMCW/SFCW |

> EXAMPLE values in Part 2: the NB-B1 amplifier (0.3 V, 50 Ω, 13 dB), an EXAMPLE antenna (20 dBi, η = 0.8), σ = 1 m²,
> ranges of metres. They are not parameters of the laboratory radar.
""")

code(r"""
from fmcwsim import antenna as an, tx_chain as ch, radar_equation as rq
ant = an.AntennaConfig(directivity_dbi=20.0, efficiency=0.8)             # EXAMPLE antenna
chain = ch.TransmitChain(wf.make_waveform(wf.example_lab_like()), cfg, ant, A_in=A_in)
b = chain.budget()
print(f'EXAMPLE chain: P_in = {b.P_in*1e3:.4f} mW, G_PA = {b.gain_pa_db:.1f} dB -> P_t = {b.P_t*1e3:.3f} mW; G_t = {b.gain_t_dbi:.2f} dBi -> EIRP = {b.eirp:.4f} W')
req = rq.RadarEquation(chain, tg.PointTarget(1.5), 1.0)                  # EXAMPLE: R = 1.5 m, sigma = 1 m^2
print(f'R = {req.range_m} m, sigma = {req.rcs} m^2:')
print(f'   Q_t = EIRP/(4 pi R^2)  = {req.power_density_at_target:.4e} W/m^2')
print(f'   P_b = sigma Q_t        = {req.backscattered_power:.4e} W   (fictional isotropic radiator)')
print(f'   Q_b = P_b/(4 pi R^2)   = {req.power_density_at_radar:.4e} W/m^2   (Q_b/Q_t = sigma/(4 pi R^2) = {req.power_density_at_radar/req.power_density_at_target:.4e})')
""")

md(r"""
## 11. Q5 — How much power density reaches the target, and how much comes back to the radar?

**Prediction (validation record A1–A3, A10, written before the computation).**
* The transmitted power spreads over a sphere on the way out: $Q_t\propto1/R^2$. The backscatter spreads over a
  sphere again on the way back: $Q_b\propto1/R^4$. Doubling the range costs 6.02 dB one way and 12.04 dB two ways.
* EXAMPLE chain (EIRP = 1.4366 W), σ = 1 m²: at 1.5 m, $Q_t$ = 5.081×10⁻² W/m² and $Q_b$ = 1.797×10⁻³ W/m²; at 3 m,
  1.270×10⁻² and 1.123×10⁻⁴ W/m².
* Richards' printed example (eq. (2.12): 1 kW, $G$ = 26 000, λ = 3 cm, σ = 100 m², 10 km): $Q_t$ = 2.069×10⁻² W/m²,
  $P_b$ = 2.069 W, $Q_b$ = 1.6465×10⁻⁹ W/m²; with the same antenna receiving ($A_e$ = 1.862 m²) $P_r$ = 3.07×10⁻⁹ W.
""")

code(r"""
Rs = np.logspace(np.log10(0.5), 2, 60)
objs = [rq.RadarEquation(chain, tg.PointTarget(float(R_)), 1.0) for R_ in Rs]
Qt = np.array([o.power_density_at_target for o in objs]); Qb = np.array([o.power_density_at_radar for o in objs])
fig, axs = plt.subplots(1, 2, figsize=(13, 4))
axs[0].loglog(Rs, Qt, label=r'$Q_t$ at the target (model)'); axs[0].loglog(Rs, Qb, label=r'$Q_b$ back at the radar (model)')
axs[0].loglog(Rs, b.eirp/(4*np.pi*Rs**2), 'k:', lw=1, label=r'EIRP/(4$\pi R^2$) and EIRP $\sigma$/((4$\pi)^2R^4$)'); axs[0].loglog(Rs, b.eirp*1.0/((4*np.pi)**2*Rs**4), 'k:', lw=1)
for R_ in (1.5, 3.0): axs[0].axvline(R_, color='0.8', lw=0.8)
axs[0].set(xlabel='range R [m]', ylabel='power density [W/m$^2$]', title=r'Q5a: power density vs range (EXAMPLE chain, $\sigma$ = 1 m$^2$)'); axs[0].legend(fontsize=8)
axs[1].semilogx(Rs, 10*np.log10(Qt/Qt[0]), label=r'$Q_t$: one way'); axs[1].semilogx(Rs, 10*np.log10(Qb/Qb[0]), label=r'$Q_b$: two ways')
axs[1].semilogx(Rs, -20*np.log10(Rs/Rs[0]), 'k:', lw=1, label='-20 and -40 dB per decade'); axs[1].semilogx(Rs, -40*np.log10(Rs/Rs[0]), 'k:', lw=1)
axs[1].set(xlabel='range R [m]', ylabel='change relative to R = 0.5 m [dB]', title='Q5b: 20 dB per decade out, 40 dB per decade out and back'); axs[1].legend(fontsize=8)
fig.tight_layout(); plt.show()
sl_t = np.polyfit(np.log10(Rs), np.log10(Qt), 1)[0]; sl_b = np.polyfit(np.log10(Rs), np.log10(Qb), 1)[0]
print(f'log-log slopes: Q_t {sl_t:.6f}, Q_b {sl_b:.6f}')
r15, r30 = rq.RadarEquation(chain, tg.PointTarget(1.5), 1.0), rq.RadarEquation(chain, tg.PointTarget(3.0), 1.0)
for o in (r15, r30): print(f'R = {o.range_m:.1f} m: Q_t = {o.power_density_at_target:.4e} W/m^2, Q_b = {o.power_density_at_radar:.4e} W/m^2')
print(f'doubling the range: Q_t {10*np.log10(r30.power_density_at_target/r15.power_density_at_target):.2f} dB, Q_b {10*np.log10(r30.power_density_at_radar/r15.power_density_at_radar):.2f} dB')
# Richards' example (2.12), through a chain with 1 kW at the antenna terminals and G = 26 000
ric = ch.TransmitChain(wf.example_cw_scaled(), tx.TxConfig(0.0, 0.0, 50.0), an.AntennaConfig(10*np.log10(26000.0), 1.0), A_in=float(np.sqrt(2*50.0*1000.0)))
rr = rq.RadarEquation(ric, tg.PointTarget(10e3), 100.0); Ae_r = rq.effective_aperture(26000.0, 0.03)
print(f'Richards example: Q_t = {rr.power_density_at_target:.4e} W/m^2, P_b = {rr.backscattered_power:.4f} W, Q_b = {rr.power_density_at_radar:.4e} W/m^2, A_e = {Ae_r:.4f} m^2, P_r = Q_b A_e = {rr.received_power(Ae_r):.3e} W (printed in the book: 3.07e-9 W)')
""")

md(r"""
**Reading.**
* Q5a: on logarithmic axes both curves are straight lines and lie on the dotted formulas; $Q_b$ is steeper. The
  fitted slopes are −2 and −4.
* Q5b: relative to 0.5 m the incident density falls 20 dB per decade of range, the returned density 40 dB.
* At 1.5 m: $Q_t$ = 5.08×10⁻² W/m², $Q_b$ = 1.80×10⁻³ W/m². At 3 m: 1.27×10⁻² and 1.12×10⁻⁴ W/m²: −6.02 dB and −12.04 dB.
* Richards' example is reproduced: 3.07×10⁻⁹ W.

**Interpretation.** Nothing is absorbed in this model; the power simply spreads over a growing sphere, once on
the way out and once on the way back. That is why the echo is so much weaker than the transmitted signal and why
its strength changes so quickly with range. In Richards' example the echo is nearly twelve orders of magnitude
below the transmitted power.

**Limits.** Free space, no losses, far field, boresight. $Q_b$ is a power *density* in front of the radar: it is
not yet a received power and certainly not a voltage. The EXAMPLE values are not those of the laboratory radar.
The model does not know the size of the antenna or of the target, so it cannot tell whether 1.5 m is in the far
field of a given antenna (section 14).

## 12. Q6 — What does "the field falls as 1/R each way" mean for the echo wave?

**Prediction (A3, A7, A8).**
* Wave amplitude $a=\sqrt{2Q}$: $a_t\propto1/R$ at the target, $a_b\propto1/R^2$ back at the radar; doubling the range
  halves $a_t$ and divides $a_b$ by 4.
* The echo wave at the radar is $w_b(t)=a_b\cos\varphi_{echo}(t)$, with the delay and the phase of Part 1. Its mean
  square is $Q_b$.
* For a target twice as far, the echo wave is four times smaller **and** arrives later (Part 1): scaled 1 kHz CW,
  $R$ = 74.9 km ($\tau$ = 0.5 ms) against $R$ = 149.9 km ($\tau$ = 1 ms, half a period later, so also inverted).
""")

code(r"""
at = np.array([o.wave_amplitude_at_target for o in objs]); ab = np.array([o.wave_amplitude_at_radar for o in objs])
fig, axs = plt.subplots(1, 2, figsize=(13, 4))
axs[0].loglog(Rs, at, label=r'$a_t=\sqrt{2Q_t}$ at the target'); axs[0].loglog(Rs, ab, label=r'$a_b=\sqrt{2Q_b}$ back at the radar')
axs[0].loglog(Rs, at[0]*Rs[0]/Rs, 'k:', lw=1, label=r'$\propto 1/R$ and $\propto 1/R^2$'); axs[0].loglog(Rs, ab[0]*(Rs[0]/Rs)**2, 'k:', lw=1)
axs[0].set(xlabel='range R [m]', ylabel=r'wave amplitude [W$^{1/2}$/m]', title='Q6a: wave amplitudes vs range (EXAMPLE chain)'); axs[0].legend(fontsize=8)
cwchain = ch.TransmitChain(gens[2][1], cfg, ant, A_in=A_in)             # scaled 1 kHz CW with the same amplifier and antenna
near, far = rq.RadarEquation(cwchain, tg.PointTarget(R_ex/2), 1.0), rq.RadarEquation(cwchain, tg.PointTarget(R_ex), 1.0)
tt = np.arange(0, int(3e-3*400e3)) / 400e3
wn, wfar = near.echo_wave(tt, fs=400e3), far.echo_wave(tt, fs=400e3)
axs[1].plot(tt*1e3, wn/near.wave_amplitude_at_radar, label=f'R = {R_ex/2e3:.1f} km (tau = 0.5 ms)')
axs[1].plot(tt*1e3, wfar/near.wave_amplitude_at_radar, '--', label=f'R = {R_ex/1e3:.1f} km (tau = 1 ms)')
axs[1].set(xlabel='t [ms]', ylabel=r'echo wave / $a_b$(74.9 km)  [-]', title='Q6b: scaled CW (EXAMPLE plotting scale): twice as far')
axs[1].legend(fontsize=8, loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=2)
fig.tight_layout(); plt.show()
print(f'a_t(3 m)/a_t(1.5 m) = {r30.wave_amplitude_at_target/r15.wave_amplitude_at_target:.6f};  a_b(3 m)/a_b(1.5 m) = {r30.wave_amplitude_at_radar/r15.wave_amplitude_at_radar:.6f}')
print(f'scaled CW: a_b(149.9 km)/a_b(74.9 km) = {far.wave_amplitude_at_radar/near.wave_amplitude_at_radar:.6f}; peak of the plotted far wave / near amplitude = {np.max(np.abs(wfar))/near.wave_amplitude_at_radar:.6f}')
t100 = np.arange(0, 4000) / 40e3                                          # 100 periods of 1 kHz
w100 = far.echo_wave(t100, fs=40e3)
print(f'mean square of the echo wave over 100 periods / Q_b = {np.mean(w100**2)/far.power_density_at_radar:.12f}')
print(f'sigma recovered from the amplitudes, 4 pi R^2 a_b^2/a_t^2 = {4*np.pi*1.5**2*(r15.wave_amplitude_at_radar/r15.wave_amplitude_at_target)**2:.6f} m^2')
""")

md(r"""
**Reading.**
* Q6a: $a_t$ follows the $1/R$ line and $a_b$ the $1/R^2$ line. From 1.5 m to 3 m: ×0.5 and ×0.25.
* Q6b: the echo of the target twice as far has a quarter of the amplitude and is delayed by a further half
  millisecond, which at 1 kHz is half a period: it appears small and inverted.
* The mean square of the echo wave equals $Q_b$; the ratio $4\pi R^2a_b^2/a_t^2$ returns σ = 1 m².

**Interpretation.** "Amplitude ∝ 1/R²" is the two-way statement: the wave amplitude falls as $1/R$ on the way to
the target and as $1/R$ again on the way back. Power densities are the squares: $1/R^2$ and $1/R^4$. The delay
(Part 1) and the attenuation (Part 2) are two separate effects of the same range, and both are present in the
echo wave.

**Limits.** $w_b$ is a wave quantity in W^½/m at the radar's aperture plane, not a voltage: turning it into a
voltage needs a receive antenna and a load (Stage 4). The 75 km and 150 km ranges are the EXAMPLE plotting scale of
Part 1 for kHz waveforms. The delay is formed as in Part 1, with the same numerical limits (section 7).

## 13. Q7 — What do the radar cross section σ and the reflection factor Γ each do?

**Prediction (A4, A5).**
* $Q_b$ is proportional to σ: ten times the cross section, ten times the returned power density (+10 dB), and
  $\sqrt{10}$ times the wave amplitude. The incident density $Q_t$ does not depend on the target.
* $\sigma=|\Gamma|^2\sigma_{ref}$: with $\sigma_{ref}$ = 1 m², Γ = 0.5 and Γ = 0.5j both give σ = 0.25 m² (−6.02 dB) and
  the same powers; they differ only in the phase of the echo wave (a quarter cycle). Γ = −1 gives the full σ and an
  inverted wave. Γ = 0 gives no echo.
""")

code(r"""
sig = np.logspace(-2, 2, 41)
Qb_s = np.array([rq.RadarEquation(chain, tg.PointTarget(1.5), float(s_)).power_density_at_radar for s_ in sig])
fig, axs = plt.subplots(1, 2, figsize=(13, 4))
axs[0].loglog(sig, Qb_s, label=r'$Q_b$ (model)'); axs[0].loglog(sig, r15.power_density_at_radar*sig, 'k:', label=r'$\propto\sigma$')
axs[0].set(xlabel=r'radar cross section $\sigma$ [m$^2$]', ylabel=r'$Q_b$ at the radar [W/m$^2$]', title=r'Q7a: returned power density vs $\sigma$ (R = 1.5 m, EXAMPLE)'); axs[0].legend(fontsize=8)
ref_w = rq.RadarEquation(cwchain, tg.PointTarget(R_ex), 1.0)
for gam, ls in ((1.0, '-'), (0.5, '--'), (0.5j, ':'), (-1.0, '-.')):
    o = rq.RadarEquation(cwchain, tg.PointTarget(R_ex, gam), 1.0)
    axs[1].plot(tt*1e3, o.echo_wave(tt, fs=400e3)/ref_w.wave_amplitude_at_radar, ls, label=fr'$\Gamma$ = {gam}: $\sigma$ = {o.rcs:.2f} m$^2$')
    print(f'Gamma = {str(gam):>5s}: sigma = {o.rcs:.4f} m^2, Q_b/Q_b(Gamma=1) = {o.power_density_at_radar/ref_w.power_density_at_radar:.4f} ({10*np.log10(o.power_density_at_radar/ref_w.power_density_at_radar):+.2f} dB), a_b ratio = {o.wave_amplitude_at_radar/ref_w.wave_amplitude_at_radar:.4f}, arg Gamma = {o.target.reflection_phase:+.4f} rad')
axs[1].set(xlabel='t [ms]', ylabel=r'echo wave / $a_b(\Gamma=1)$  [-]', title=r'Q7b: scaled CW, same shape ($\sigma_{ref}$ = 1 m$^2$), four reflection factors')
axs[1].legend(fontsize=8, loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=2)
fig.tight_layout(); plt.show()
z = rq.RadarEquation(chain, tg.PointTarget(1.5, 0.0), 1.0)
print(f'Gamma = 0: sigma = {z.rcs} m^2, Q_b = {z.power_density_at_radar} W/m^2, Q_t = {z.power_density_at_target:.4e} W/m^2 (unchanged)')
print(f'sigma x10: Q_b x{Qb_s[30]/Qb_s[20]:.6f}')
""")

md(r"""
**Reading.**
* Q7a: a straight line of slope 1 on logarithmic axes: $Q_b\propto\sigma$.
* Q7b and the table: Γ = 0.5 and Γ = 0.5j both give σ = 0.25 m², a quarter of the power density (−6.02 dB) and half
  the amplitude; the Γ = 0.5j wave is shifted by a quarter of a period with respect to the Γ = 0.5 wave. Γ = −1 has
  the full amplitude and is inverted. Γ = 0 gives no echo while the incident density is unchanged.

**Interpretation.** In this model σ says *how much* comes back and $\arg\Gamma$ says *with which phase*. σ is an
equivalent area defined through isotropic re-radiation; it is not the physical size of the target. The factor
$|\Gamma|^2$ scales the cross section of a given shape; it is not itself a cross section.

**Limits.** $\sigma=|\Gamma|^2\sigma_{ref}$ is this project's educational convention. Real radar cross sections
depend on frequency, aspect angle and polarization, and fluctuate (Richards §2.2.5, PDF p. 106 onwards, as located by the final verification of 3.2); none of that is
modelled. $\sigma_{ref}$ is an input: nothing here predicts the cross section of an object.

## 14. Q8 — What would an aperture collect, and where does the formula stop being valid?

**Prediction (A9, A12).**
* An antenna with effective aperture $A_e$ (definition: power delivered to its load per incident power density)
  collects $P_r=Q_bA_e$: linear in $A_e$. EXAMPLE: at 1.5 m, σ = 1 m², an aperture of 100 cm² would collect
  1.797×10⁻⁵ W.
* If the *same* antenna received (Richards' assumption, not yet this project's), $A_e=\lambda^2G_t/(4\pi)$ and
  $P_r$ is eq. (2.8). With a fixed gain the aperture then depends on the wavelength: across the EXAMPLE sweep
  2.1475–2.6525 GHz, $A_e$ and $P_r$ change by the factor $(2.6525/2.1475)^2$ = 1.526 (1.83 dB). With a *separate*
  receive antenna of fixed aperture (and the Stage 2 transmit gain unchanged) they do not change. Which holds is
  a property of the receive antenna, which Stage 3 does not define.
* The formula has no lower limit of range built in. For Richards' example it returns $P_r>P_t$ below
  $R_x=[G^2\lambda^2\sigma/(4\pi)^3]^{1/4}$ = 13.23 m, which is impossible; the far field of an antenna of, say,
  $d$ = 1.5 m at λ = 3 cm (EXAMPLE size) starts only at $2d^2/\lambda$ = 150 m.
""")

code(r"""
Ae_ex = 100e-4                                                            # EXAMPLE aperture: 100 cm^2
print(f'EXAMPLE aperture {Ae_ex*1e4:.0f} cm^2 at 1.5 m, sigma = 1 m^2: P_r = Q_b A_e = {r15.received_power(Ae_ex):.4e} W; twice the aperture: {r15.received_power(2*Ae_ex):.4e} W')
f_sw = np.linspace(2.1475e9, 2.6525e9, 101); lam_sw = tg.C0 / f_sw; Gt = ant.gain
Ae_fixG = np.array([rq.effective_aperture(Gt, float(l_)) for l_ in lam_sw])
Pr_fixG = np.array([r15.received_power(float(a_)) for a_ in Ae_fixG]); Pr_fixA = np.full_like(f_sw, r15.received_power(float(Ae_fixG[0])))
P_t_r, G_r, lam_r, s_r = 1000.0, 26000.0, 0.03, 100.0
Rr2 = np.logspace(0, 4.3, 200)
ratio = np.array([rq.received_power_same_antenna(P_t_r, G_r, lam_r, s_r, float(R_)) for R_ in Rr2]) / P_t_r
R_x = (G_r**2 * lam_r**2 * s_r / (4*np.pi)**3) ** 0.25; R_ff = rq.far_field_distance(1.5, lam_r)
fig, axs = plt.subplots(1, 2, figsize=(13, 4))
axs[0].plot(f_sw/1e9, Pr_fixG*1e3, label=r'same gain at every frequency ($A_e=\lambda^2G_t/4\pi$)')
axs[0].plot(f_sw/1e9, Pr_fixA*1e3, '--', label=r'separate receive antenna, same aperture at every frequency')
axs[0].set(xlabel='frequency [GHz]', ylabel=r'$P_r=Q_bA_e$ [mW]', title='Q8a: two UNDECIDED receive-antenna assumptions (EXAMPLE, 1.5 m)'); axs[0].legend(fontsize=8)
axs[1].loglog(Rr2, ratio, label=r'eq. (2.8): $P_r/P_t$'); axs[1].axhline(1.0, color='r', lw=0.8, label=r'$P_r=P_t$ (impossible above)')
axs[1].axvline(R_x, color='r', ls=':', label=f'R_x = {R_x:.2f} m'); axs[1].axvspan(Rr2[0], R_ff, color='0.9', label=f'closer than 2d$^2$/$\\lambda$ = {R_ff:.0f} m (EXAMPLE size d = 1.5 m)')
axs[1].set(xlabel='range R [m]', ylabel=r'$P_r/P_t$ [-]', title="Q8b: Richards' example extended to short range"); axs[1].legend(fontsize=7)
fig.tight_layout(); plt.show()
print(f'fixed gain: A_e from {Ae_fixG[0]*1e4:.2f} cm^2 (2.1475 GHz) to {Ae_fixG[-1]*1e4:.2f} cm^2 (2.6525 GHz); P_r ratio = {Pr_fixG[0]/Pr_fixG[-1]:.4f} ({10*np.log10(Pr_fixG[0]/Pr_fixG[-1]):.2f} dB)')
print(f'same antenna at 2.1475 GHz (eq. (2.8)): P_r = {rq.received_power_same_antenna(b.P_t, Gt, float(lam_sw[0]), 1.0, 1.5):.4e} W = Q_b A_e = {Pr_fixG[0]:.4e} W')
Ae_dir = rq.effective_aperture(10**(ant.directivity_dbi/10), float(lam_sw[0])); d_est = float(np.sqrt(Ae_dir))   # from the DIRECTIVITY 100 (size follows directivity)
R_ff_ex = rq.far_field_distance(d_est, float(lam_sw[0])); R_ff_ex1 = rq.far_field_distance(d_est, float(lam_sw[0]), factor=1.0)
print(f'EXAMPLE antenna of sections 10-13: directivity {10**(ant.directivity_dbi/10):.0f} at lambda = {lam_sw[0]*100:.2f} cm: lambda^2 x directivity/(4 pi) = {Ae_dir:.4f} m^2; side of a square of that area: d = {d_est:.2f} m; 2 d^2/lambda = {R_ff_ex:.2f} m, d^2/lambda = {R_ff_ex1:.2f} m')
print(f'Richards example: P_r/P_t = 1 at R_x = {R_x:.2f} m; at 10 km: {rq.received_power_same_antenna(P_t_r, G_r, lam_r, s_r, 1e4)/P_t_r:.3e}; far field of a 1.5 m aperture at 3 cm: {R_ff:.0f} m')
""")

md(r"""
**Reading.**
* The EXAMPLE 100 cm² aperture would collect 1.80×10⁻⁵ W; twice the aperture, twice the power.
* Q8a: with the same gain at every frequency the collected power falls by 1.83 dB across the sweep (the aperture
  shrinks with λ²); with a separate receive antenna of constant aperture it is constant. At 2.1475 GHz the two
  coincide by construction and equal eq. (2.8).
* Q8b: the curve of eq. (2.8) is a straight line of slope −4 with no lower limit; it crosses $P_r=P_t$ at 13.23 m.
  The whole shaded region is closer than the far-field distance of the EXAMPLE antenna.

**Interpretation.** The step from a power density to a received power is a property of the *receiving antenna*:
its effective aperture. Richards' closed formula (2.8) contains the assumption that the transmit antenna is also
the receive antenna, and with a swept frequency one must further decide how gain and aperture vary. Both curves
of Q8a keep the Stage 2 assumption of a frequency-independent transmit gain $G_t$. The solid curve is one antenna
of constant gain used both ways (−1.83 dB across the sweep). The dashed curve needs a *second*, receive-only
antenna of constant aperture (0 dB). A third case is not plotted: a *single* antenna of constant aperture has a
gain that rises as $f^2$ (eq. (1.12)), so $Q_b$ and $P_r$ would rise by 1.83 dB, and the Stage 2 assumption of a
constant $G_t$ would no longer hold. These are decisions about the receiver side of this simulator (Stage 4) and
they are left open here; the choice matters at the level of a couple of decibels over the EXAMPLE sweep.

`received_power` refuses a result larger than the radiated power $\eta P_t$ (no aperture can collect more than
was radiated). The stand-alone formula (2.8) plotted in Q8b is deliberately left unchecked so that its failure at
short range can be shown.

The range equation is a far-field law. Close to the antenna it predicts more received power than was
transmitted. The code computes whatever range is given (except zero): keeping the target in the far field is the
user's responsibility, because the model contains neither the antenna size nor the target size.

**Limits.** $P_r>P_t$ is only the most obvious symptom; the formula is already wrong well before that. The
far-field distance shown uses an EXAMPLE antenna size. The laboratory-like EXAMPLE of sections 10–13 is itself a
warning. A rough estimate, with its assumptions stated: *if* the antenna is of the aperture type (physical area
at least equal to the effective area; not true of every antenna), its size follows from its **directivity** 100
(not from the gain 80, which includes the losses): $\lambda^2\times$directivity$/(4\pi)$ = 0.155 m² at λ = 14 cm,
i.e. a square of side $d$ of about 0.39 m (a larger dimension for other shapes). Then $2d^2/\lambda$ is at least
about 2.2 m and $d^2/\lambda$ at least about 1.1 m. **The 1.5 m EXAMPLE range is inside the $2d^2/\lambda$ distance
and only marginally beyond the $d^2/\lambda$ one: it is not safely in the far field of such an antenna.** (The
refusal of $P_r>\eta P_t$ is no far-field guard: for this chain and σ = 1 m² it acts only for apertures above
8 m² at 1.5 m, or below 0.53 m with the same antenna receiving.) The second
condition, that the radar is in the far field of the *target*, is equally unchecked (the target has no size in
the model). Those numbers illustrate the scaling laws only; they are not an expected signal level of any real
radar, and the model cannot warn about this because it contains no sizes.

## 15. Valid domain of Part 2 (documented)

| Quantity | Domain | Basis |
|---|---|---|
| source | a `TransmitChain` (generator, amplifier and antenna) | the power density needs $G_t$ |
| range $R$ | finite, $>0$ m; **far field of antenna and target (not checked)** | singular at 0; far-field model |
| $\sigma_{ref}$ | finite real scalar ≥ 0 m² | an area |
| Γ | as Part 1 ($|\Gamma|\le1$) | |
| $A_e$ | finite real scalar ≥ 0 m², supplied explicitly; refused if $Q_bA_e$ exceeds the radiated power $\eta P_t$ (a necessary check only: passing it does **not** mean the far-field condition holds) | no receive antenna in the model; energy conservation |
| results | must be finite and, unless a factor is zero, not below the float64 normal range (otherwise refused) | float64 |
| echo wave | time rules, sampling guard and delayed-time precision of Part 1 (section 7), unchanged | inherited |
| precision | powers and amplitudes: a few ε relative | short products |
""")

code(r"""
checks2 = []
def chk2(name, ok, detail): checks2.append((name, 'PASS' if ok else 'FAIL', detail))
rel = lambda a_, b_: abs(a_ - b_) <= 64*EPS*abs(b_)
eirp_raw = 0.8 * 10**2.0 * 10**1.3 * 0.3**2 / (2*50.0)
chk2('EIRP of the chain = eta D G_PA A_in^2/(2 R_load) = 1.4366 W', rel(b.eirp, eirp_raw) and abs(b.eirp - 1.4366) < 5e-5, 'A10')
chk2('Q_t(1.5 m) = EIRP/(4 pi R^2) = 5.081e-2 W/m^2', rel(r15.power_density_at_target, eirp_raw/(4*np.pi*2.25)) and abs(r15.power_density_at_target - 5.081e-2) < 5e-6, 'A2, A10')
chk2('Q_b(1.5 m) = EIRP sigma/((4 pi)^2 R^4) = 1.797e-3 W/m^2', rel(r15.power_density_at_radar, eirp_raw/((4*np.pi)**2*1.5**4)) and abs(r15.power_density_at_radar - 1.797e-3) < 5e-7, 'A2, A10')
chk2('doubling R: Q_t / 4, Q_b / 16, a_t / 2, a_b / 4', rel(r15.power_density_at_target/r30.power_density_at_target, 4.0) and rel(r15.power_density_at_radar/r30.power_density_at_radar, 16.0)
     and rel(r15.wave_amplitude_at_target/r30.wave_amplitude_at_target, 2.0) and rel(r15.wave_amplitude_at_radar/r30.wave_amplitude_at_radar, 4.0), 'A3')
chk2('log-log slopes -2 and -4', abs(sl_t + 2) < 1e-9 and abs(sl_b + 4) < 1e-9, 'A3')
chk2("Richards' example (2.12): 3.07e-9 W", abs(rr.received_power(Ae_r) - 3.07e-9) < 0.005e-9 and rel(rr.received_power(Ae_r), rq.received_power_same_antenna(1000.0, 26000.0, 0.03, 100.0, 1e4)), 'A1')
g05, g05j = rq.RadarEquation(chain, tg.PointTarget(1.5, 0.5), 1.0), rq.RadarEquation(chain, tg.PointTarget(1.5, 0.5j), 1.0)
chk2('sigma = |Gamma|^2 sigma_ref: Gamma = 0.5 and 0.5j give 0.25 m^2 and the same Q_b', rel(g05.rcs, 0.25) and g05.power_density_at_radar == g05j.power_density_at_radar and rel(g05.power_density_at_radar, r15.power_density_at_radar/4), 'A5')
chk2('Gamma = 0: no echo, Q_t unchanged', z.power_density_at_radar == 0.0 and z.power_density_at_target == r15.power_density_at_target, 'A5, A11')
chk2('same powers for CW, sawtooth, triangle, SFCW chains', all(rq.RadarEquation(ch.TransmitChain(g_, cfg, ant, A_in=A_in), tg.PointTarget(1.5), 1.0).power_density_at_radar == r15.power_density_at_radar for _, g_, _ in gens), 'A6')
chk2('sigma recovered: 4 pi R^2 Q_b/Q_t = 1 m^2', rel(4*np.pi*2.25*r15.power_density_at_radar/r15.power_density_at_target, 1.0), 'A7')
chk2('mean square of the echo wave = Q_b', abs(np.mean(w100**2)/far.power_density_at_radar - 1) < 1e-12, 'A8')
chk2('echo wave = a_b cos(phase of the Part 1 echo)', np.array_equal(far.echo_wave(tt, fs=400e3), far.wave_amplitude_at_radar*np.cos(far.echo.phase(tt))), 'A8')
chk2('P_r = Q_b A_e linear in A_e; with A_e = lambda^2 G_t/(4 pi) equals eq. (2.8)', rel(r15.received_power(2*Ae_ex), 2*r15.received_power(Ae_ex)) and rel(Pr_fixG[0], rq.received_power_same_antenna(b.P_t, Gt, float(lam_sw[0]), 1.0, 1.5)), 'A9')
chk2('fixed gain across the EXAMPLE sweep: P_r changes by (2.6525/2.1475)^2', rel(Pr_fixG[0]/Pr_fixG[-1], (2.6525/2.1475)**2), 'A9')
chk2('eq. (2.8) exceeds P_t below R_x = 13.23 m', abs(R_x - 13.23) < 0.005 and rq.received_power_same_antenna(P_t_r, G_r, lam_r, s_r, 0.99*R_x) > P_t_r, 'A12')
refused = 0
for bad in (lambda: rq.RadarEquation(chain, tg.PointTarget(0.0), 1.0), lambda: rq.RadarEquation(chain, tg.PointTarget(1.5), -1.0), lambda: r15.received_power(-1.0), lambda: r15.received_power(10.0)):
    try: bad()
    except ValueError: refused += 1
try: rq.RadarEquation(chain.transmitter, tg.PointTarget(1.5), 1.0)
except TypeError: refused += 1
chk2('R = 0, negative sigma, negative aperture, an aperture collecting more than was radiated, and a source without antenna are refused', refused == 5, 'A11, review R-04')
for c_ in checks2: print(f'[{c_[1]}] {c_[0]}  ({c_[2]})')
print('ALL PASS' if all(c_[1] == 'PASS' for c_ in checks2) else 'SOME CHECKS FAILED')
""")

md(r"""
## 16. Verification summary and limitations of Part 2 (SYNTHETIC)

The checks above repeat, inside the notebook, the main claims tested in `tests/test_nb_b2_radar_equation.py`
(oracles: the formulas of Richards written from the raw inputs, his printed example, exact scaling laws).
Validation record: `docs/reviews/3.2_echo_power_validation.md`. This is numerical consistency of a model, not a
measurement.

* **Ends at the radar's aperture plane.** $Q_b$ and $a_b$ are a power density and a wave amplitude in front of the
  radar. There is no receive antenna, no received voltage, no noise, no receiver in this notebook. $P_r=Q_bA_e$
  is given only for an aperture supplied by the user.
* **Open decisions for the receive side (Stage 4):** one antenna or two; its gain or aperture and their frequency
  dependence; load impedance and matching; losses.
* **Far field, free space, boresight, no losses.** Not checked by the code; the formulas are computed for any
  $R>0$ and are wrong at short range.
* **σ is an input.** $\sigma=|\Gamma|^2\sigma_{ref}$ is a convention of this project; no cross section is predicted;
  no frequency, aspect or polarization dependence; no fluctuation.
* **One stationary point target.** Motion is Part 3; several targets (3.4, 3.5) are not included.
* **Numerical limits of Part 1 are unchanged**, in particular the loss of a small delay at very large absolute
  times (section 7). Part 2 adds no time arithmetic. Part 3 (section 21) gives a formulation without that loss.
* **EXAMPLE values.** Nothing here is a parameter or an expected signal level of the laboratory radar.
* Nothing here says whether a radar can *detect* anything: that needs the receiver and its noise.

**Study (Richards, 2nd ed.):** §2.2.1 (PDF p. 90–94), eq. (2.3)–(2.12), the point-target range equation; Chapter 1
(PDF p. 49), eq. (1.11), (1.12), effective aperture; §2.2.3 (PDF p. 101–103), eq. (2.33)–(2.36), radar cross
section.
""")

md(r"""
---
# Part 3 — What changes when the target moves? (increment 3.3)

## 17. Model, sign convention and the three delay models

One point target moves along the line of sight at a **constant** range rate:

$$R(t)=R_{ref}+v\,(t-t_{ref})\qquad [\mathrm{m}],\qquad v=\frac{dR}{dt}\ [\mathrm{m/s}]:\quad v>0\ \text{receding},\quad v<0\ \text{approaching}.$$

All instants are those of the radar, which is at rest. A wave **received** at $t$ was **reflected** at $s$ and
**transmitted** at $t_{tx}$; both legs of the round trip end at the place where the target was at $s$:

$$c\,(t-s)=R(s),\qquad c\,(s-t_{tx})=R(s)\quad\Longrightarrow\quad \tau(t)\equiv t-t_{tx}=\frac{2R(s)}{c}=\frac{2R(t)}{c+v},\qquad \frac{dt_{tx}}{dt}=\kappa=\frac{c-v}{c+v}.$$

So the delay is set by the range **at the instant of reflection**, $R(s)=c\tau/2=R(t)\,c/(c+v)$, not by the range at
reception or at transmission. Putting $R(t)$ into the stationary formula, $\tau_1=2R(t)/c$, is an approximation.

| Delay model | $\tau(t)$ | $1-d\tau/dt$ | What it assumes |
|---|---|---|---|
| `exact` | $2R(t)/(c+v)$ | $\kappa=(c-v)/(c+v)$ | the two round-trip equations |
| `first_order` | $2R(t)/c$ | $1-2v/c$ | "quasi-stationary": the target does not move during the flight of one wavefront (Richards eq. (2.88)) |
| `stop_and_hop` | $2R(nT_{rep})/c$ | 1 | the target is frozen during repetition $n$ of the modulation and hops at its end. **This project's variant, not the textbook's:** Richards eq. (2.98) freezes the range only in the *envelope* of each pulse and lets the carrier phase follow $R(t)$ |

**Echo.** $\varphi_{echo}(t)=\varphi_{TX}(t-\tau(t))+\arg\Gamma$. Its instantaneous frequency is
$f_{echo}(t)=(1-d\tau/dt)\,f(t-\tau(t))$, and the **Doppler shift** is

$$f_D(t)\equiv f_{echo}(t)-f(t_{tx})=-\frac{2v}{c+v}\,f(t_{tx})\approx-\frac{2v}{\lambda}:\qquad f_D<0\ \text{receding},\quad f_D>0\ \text{approaching}.$$

We also use the **delay phase** $\psi(t)=\varphi_{TX}(t)-\varphi_{TX}(t-\tau(t))$ [rad] (how far the transmitter's
phase has advanced during the round trip; `phase_lag` $=\psi-\arg\Gamma$ as in Part 1) and the **frequency offset**
$f(t)-f_{echo}(t)$. As before, these *compare* two waveforms at the same instant; nothing is mixed or filtered.

**Sources.** Richards, 2nd ed., eq. (2.86)–(2.99) and Table 2.8 (PDF p. 148–153; the equations are images and were
read visually). Richards writes $R(t)=R_0-vt$, so his $v>0$ is an *approaching* target and his Doppler shift
$+2v/\lambda$ is the same physics as ours. He derives the relations for a pulse; their use with CW, sawtooth,
triangle and SFCW, the stop-and-hop model *per repetition of a continuous modulation*, and the numerical
formulation of section 21 are **derived in this project**.

> EXAMPLE values in Part 3: $R_{ref}$ = 1.5 m, $v$ = ±0.5 m/s (a walking pace) and ±1 mm/s, the 2.1475–2.6525 GHz
> EXAMPLE chirp of 20 ms. Figures that must show a wave use the kHz-scaled waveforms with **unphysical** EXAMPLE
> speeds (a few per cent of $c$): a plotting scale, not a radar scenario. Everything is SYNTHETIC.
""")

code(r"""
from fractions import Fraction as Fr
from fmcwsim import moving_target as mv
R_ref, v_walk, v_mm = 1.5, 0.5, 1e-3                                       # EXAMPLE values
f0_lab = wf.example_lab_like().f0; lam0 = tg.C0 / f0_lab
T_saw = chain.transmitter                                                   # EXAMPLE lab-like sawtooth of Part 2
T_cwl = tx.Transmitter(wf.example_cw_lab_like(), cfg, A_in=A_in)            # EXAMPLE CW at 2.1475 GHz
e_rec = mv.MovingEcho(T_cwl, mv.MovingPointTarget(R_ref, +v_walk))          # receding
e_app = mv.MovingEcho(T_cwl, mv.MovingPointTarget(R_ref, -v_walk))          # approaching
print(f'lambda = {lam0*100:.4f} cm at {f0_lab/1e9:.4f} GHz;  v/c = {v_walk/tg.C0:.3e} for {v_walk} m/s')
for name_, e_ in (('receding  +0.5 m/s', e_rec), ('approaching -0.5 m/s', e_app)):
    print(f'{name_}: tau(0) = {float(e_.delay(0.0))*1e9:.6f} ns, kappa - 1 = {e_.time_scale - 1:+.3e}, f_D = {float(e_.doppler_shift(0.0)):+.5f} Hz')
""")

md(r"""
## 18. Q9 — Where was the target when it reflected the wave, and how good are the simpler delay models?

**Prediction (M1, M2, M10).**
* The exact delay is $2R(s)/c$ with $s$ the instant of reflection; in terms of the reception instant,
  $\tau=2R(t)/(c+v)$. The first-order delay $2R(t)/c$ is too long for a receding target by the fraction
  $v/(c+v)$ of itself. For the EXAMPLE (1.5 m, 0.5 m/s, 2.1475 GHz) that is 1.7×10⁻¹⁷ s, a phase of 2.25×10⁻⁷ rad:
  negligible.
* Stop-and-hop ignores the motion *during a repetition*. Its delay phase is wrong by
  $2\pi f\cdot2v\,(t-nT_{rep})/c$, which grows linearly inside each 20 ms sweep and reaches
  $4\pi vT_{rep}/\lambda$ = 0.90 rad (at $f_0$) to 1.11 rad (at $f_{max}$) just before the hop: **not** negligible,
  although $v/c$ is the same tiny number. What matters is the distance moved in one repetition, $vT_{rep}$ = 1 cm,
  against the wavelength, 14 cm. This is the error of freezing the **carrier phase** as well, which is what
  `stop_and_hop` does here; the textbook's stop approximation keeps the phase term $-4\pi R(t)/\lambda$ and does
  not have this error (review S-13).
* Left figure: geometry with an **unphysical** speed $v=0.3c$ (EXAMPLE plotting scale; $c$ = 343 m/s is used only
  to have readable numbers), so that the three ranges $R(t_{tx})<R(s)<R(t)$ can be told apart.
""")

code(r"""
c_s, v_s, R_s0, t_rx = 343.0, 0.3*343.0, 100.0, 1.5                         # EXAMPLE plotting scale (unphysical v/c = 0.3)
tg_s = mv.MovingPointTarget(R_s0, v_s)
e_s = {m_: mv.MovingEcho(tx.Transmitter(gens[2][1], cfg, A_in=A_in), tg_s, c=c_s, delay_model=m_) for m_ in ('exact', 'first_order')}
tau_s = float(e_s['exact'].delay(t_rx)); t_tx_s, s_s = t_rx - tau_s, t_rx - tau_s/2; R_at_s = float(e_s['exact'].range_at_reflection(t_rx))
tau1_s = float(e_s['first_order'].delay(t_rx))
fig, axs = plt.subplots(1, 2, figsize=(13, 4.2))
tl = np.linspace(0, 1.6, 50)
axs[0].plot(tl, tg_s.range_at(tl), 'k', label='target R(t), receding at 0.3 c')
axs[0].plot([t_tx_s, s_s, t_rx], [0, R_at_s, 0], 'C0', label='the wave received at t = 1.5 s (exact)')
axs[0].plot([t_rx - tau1_s, t_rx - tau1_s/2, t_rx], [0, c_s*tau1_s/2, 0], 'C3--', lw=1, label=r'first order: $\tau_1=2R(t)/c$ (does not meet the target)')
for t_, lab_ in ((t_tx_s, r'$R(t_{tx})$'), (s_s, r'$R(s)$'), (t_rx, r'$R(t)$')):
    axs[0].plot(t_, float(tg_s.range_at(t_)), 'ko'); axs[0].annotate(f'{lab_} = {float(tg_s.range_at(t_)):.0f} m', (t_, float(tg_s.range_at(t_))), textcoords='offset points', xytext=(6, -12), fontsize=8)
axs[0].set(xlabel='time [s]', ylabel='range [m]', title='Q9a: round trip to a moving target (EXAMPLE plotting scale)'); axs[0].legend(fontsize=7, loc='upper left')
ex, fo, sh = (mv.MovingEcho(T_saw, mv.MovingPointTarget(R_ref, v_walk), delay_model=m_) for m_ in mv.DELAY_MODELS)
ts9 = np.linspace(0, 0.06, 601)[1:-1] + 1e-6                                # three sweeps, clear of the boundaries
d_sh = sh.delay_phase(ts9) - ex.delay_phase(ts9); d_fo = fo.delay_phase(ts9) - ex.delay_phase(ts9)
axs[1].plot(ts9*1e3, d_sh, '.', ms=2, label='stop-and-hop minus exact')
axs[1].plot(ts9*1e3, -4*np.pi*v_walk*np.mod(ts9, 0.02)/tg.C0*T_saw.inst_frequency(ts9), 'k:', lw=1, label=r'$-2\pi f(t)\,2v\,(t-nT_{rep})/c$')
axs[1].set(xlabel='t [ms]', ylabel='error of the delay phase [rad]', title='Q9b: stop-and-hop, EXAMPLE sawtooth, 1.5 m, +0.5 m/s'); axs[1].legend(fontsize=8)
fig.tight_layout(); plt.show()
print(f'plotting scale: tau = {tau_s:.4f} s = 2 R(s)/c with R(s) = {R_at_s:.2f} m; R(t_tx) = {float(tg_s.range_at(t_tx_s)):.2f} m, R(t) = {float(tg_s.range_at(t_rx)):.2f} m; 2R(t)/c = {tau1_s:.4f} s')
print(f'EXAMPLE: first-order minus exact delay = {float(fo.delay(0.0)) - float(ex.delay(0.0)):.3e} s -> {2*np.pi*f0_lab*(float(fo.delay(0.0)) - float(ex.delay(0.0))):.3e} rad at f0; largest |first-order - exact| phase in the figure span: {np.max(np.abs(d_fo)):.2e} rad')
print(f'EXAMPLE: largest |stop-and-hop - exact| phase = {np.max(np.abs(d_sh)):.4f} rad (4 pi v T_rep/lambda = {4*np.pi*v_walk*0.02/lam0:.4f} rad at f0, {4*np.pi*v_walk*0.02*2.6525e9/tg.C0:.4f} rad at f_max)')
""")

md(r"""
**Reading.**
* Left: the wave received at 1.5 s left the radar at $t_{tx}$, met the target at $s$ (midway in time) and came back.
  The first-order construction (dashed) uses the range at reception; its "wave" turns round where the target is
  not. With realistic speeds the two lines differ by a few parts in 10⁹.
* Right: the stop-and-hop error is a sawtooth of its own: zero at the start of each sweep, about −1 rad at its end
  (negative for a receding target: the frozen target is too close, so its delay phase is too small).
* **Interpretation.** "The target hardly moves during one round trip" ($v/c\ll1$) and "the target hardly moves
  during one sweep" ($vT_{rep}\ll\lambda$) are different conditions. The first is almost always true; the second
  is false already at walking speed for a 20 ms sweep at 14 cm.
* **Limits.** Constant velocity only. A target that accelerates or vibrates needs the round-trip equations solved
  numerically; that is not implemented. Stop-and-hop is given here for *comparison*; what a processing chain may
  assume is a question for Stages 5–7.
""")

md(r"""
## 19. Q10 — For a CW transmitter, what does the motion do to the echo?

**Prediction (M4, M5, M6).**
* $\psi(t)=2\pi f_0\tau(t)$ grows linearly for a receding target and falls for an approaching one, at the rate
  $d\psi/dt=-2\pi f_D$. The echo is a sinusoid of frequency $\kappa f_0$: lower when receding, higher when
  approaching.
* EXAMPLE, 2.1475 GHz: $f_D$ = −7.16329 Hz at +0.5 m/s and +7.16329 Hz at −0.5 m/s; ∓0.0143 Hz at ±1 mm/s (one
  cycle of phase every 69.8 s).
* **Displacement.** A displacement $d$ changes the delay phase by $4\pi d/(\lambda(1+v/c))$: **0.0900 rad per
  millimetre**, 9.0×10⁻⁵ rad per micrometre. The phase measures *changes* of range in units of the wavelength; it
  does not give the range itself (λ/2 ambiguity, Part 1).
* Richards' Table 2.8 (1 m/s): 6.67, 40.0, 66.7, 233, 633 Hz at 1, 6, 10, 35, 95 GHz.
* Left figure, **unphysical** plotting scale: 1 kHz CW, $v=\pm0.05c$: echo at 904.8 Hz (receding) and 1105.3 Hz
  (approaching).
""")

code(r"""
T_cws = tx.Transmitter(gens[2][1], cfg, A_in=A_in)                          # scaled 1 kHz CW
vb = 0.05 * tg.C0                                                           # EXAMPLE plotting scale: unphysical speed
es_rec, es_app = mv.MovingEcho(T_cws, mv.MovingPointTarget(R_ex/2, +vb)), mv.MovingEcho(T_cws, mv.MovingPointTarget(R_ex/2, -vb))
fig, axs = plt.subplots(1, 2, figsize=(13, 4))
axs[0].plot(tt*1e3, T_cws.signal(tt, fs=400e3)/T_cws.A_out, 'k', lw=0.8, label='transmitted, 1000 Hz')
axs[0].plot(tt*1e3, es_rec.signal(tt, fs=400e3)/T_cws.A_out, label=f'echo, receding: {float(es_rec.inst_frequency(0.0)):.1f} Hz')
axs[0].plot(tt*1e3, es_app.signal(tt, fs=400e3)/T_cws.A_out, '--', label=f'echo, approaching: {float(es_app.inst_frequency(0.0)):.1f} Hz')
axs[0].set(xlabel='t [ms]', ylabel='signal / A_out [-]', title='Q10a: scaled CW, v = ±0.05 c (EXAMPLE plotting scale, lossless replica)')
axs[0].legend(fontsize=8, loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=3)
t10 = np.linspace(0, 2.0, 201)
for v_, st_ in ((+v_mm, 'C0'), (-v_mm, 'C1--')):
    e_ = mv.MovingEcho(T_cwl, mv.MovingPointTarget(R_ref, v_))
    axs[1].plot(t10, e_.delay_phase(t10) - float(e_.delay_phase(0.0)), st_, label=f'v = {v_*1e3:+.0f} mm/s')
axs[1].axhline(4*np.pi*1e-3/lam0, color='0.5', lw=0.8, ls=':'); axs[1].axhline(-4*np.pi*1e-3/lam0, color='0.5', lw=0.8, ls=':')
axs[1].annotate('1 mm of range = 0.0900 rad', (0.05, 4*np.pi*1e-3/lam0), textcoords='offset points', xytext=(0, 4), fontsize=8)
axs[1].set(xlabel='t [s]', ylabel=r'$\psi(t)-\psi(0)$ [rad]', title='Q10b: EXAMPLE CW 2.1475 GHz, 1.5 m, millimetres per second'); axs[1].legend(fontsize=8)
fig.tight_layout(); plt.show()
print(f'EXAMPLE CW: f_D = {float(e_rec.doppler_shift(0.3)):+.5f} Hz (receding 0.5 m/s), {float(e_app.doppler_shift(0.3)):+.5f} Hz (approaching); first order -2v/lambda = {mv.doppler_first_order(v_walk, f0_lab):+.5f} Hz')
e_mm = mv.MovingEcho(T_cwl, mv.MovingPointTarget(R_ref, v_mm))
d_mm = float(e_mm.delay_phase(1.0)) - float(e_mm.delay_phase(0.0))
print(f'1 mm farther (1 mm/s for 1 s): psi changes by {d_mm:.7f} rad (4 pi d/lambda = {4*np.pi*1e-3/lam0:.7f} rad); f_D = {float(e_mm.doppler_shift(0.0)):+.5f} Hz, one cycle every {1/abs(float(e_mm.doppler_shift(0.0))):.1f} s')
print('Richards Table 2.8, 1 m/s approaching: ' + ', '.join(f'{f_/1e9:.0f} GHz: {mv.doppler_first_order(-1.0, f_):.2f} Hz' for f_ in (1e9, 6e9, 10e9, 35e9, 95e9)))
""")

md(r"""
**Reading.**
* Left: against the transmitted 1 kHz, the echo of the receding target is stretched (904.8 Hz) and that of the
  approaching target compressed (1105.3 Hz). The ratio is $\kappa=(c-v)/(c+v)$, not $1\mp2v/c$ (0.900 and 1.100):
  at 5 % of $c$ the first-order formula is visibly off; at real speeds the two agree to parts in 10⁹.
* Right: at 1 mm/s the delay phase moves by 0.0900 rad every second, up for the receding and down for the
  approaching target. One full cycle of phase would take 69.8 s.
* The printed table agrees with Richards' Table 2.8 to its printed digits when $c$ = 3×10⁸ m/s is used (6.667,
  40.00, 66.67, 233.3, 633.3 Hz); with the exact $c$ used here the values are 6.671 … 633.8 Hz. Which $c$ the
  book used is not stated there. (An earlier version of this line said the 633 was "truncated": unsupported,
  review S-09.)
* **Interpretation.** A CW radar senses motion through the phase of the echo: velocity as a frequency shift,
  small displacements as a phase change. It cannot tell the range.
* **Limits.** Whether a shift of 7 Hz or of 0.014 Hz can be *measured* depends on how long the echo is observed
  (an observation of length $T_{obs}$ cannot resolve frequencies closer than about $1/T_{obs}$) and on noise:
  later stages. Here the phase is a property of the model's echo, known exactly.
""")

md(r"""
## 20. Q11 — For FMCW and SFCW, how do delay and Doppler combine?

**Prediction (M7, M8, M9).**
* **Sawtooth, inside the ramp:** offset $=S\tau(t)+\frac{2v}{c+v}f(t_{tx})$ = delay term + Doppler term. EXAMPLE:
  $S\tau$ = 252.67 Hz at 1.5 m; the Doppler term is ±7.16 Hz at the start of the ramp and ±8.85 Hz at its end. A
  **receding** target raises the offset of an up-ramp, an **approaching** one lowers it. **At a given instant**
  of one up-ramp, "receding at 0.5 m/s" and "a few centimetres farther and at rest" give the same offset (4.2 cm
  at the start of the ramp, 4.64 cm at the printed instant, 5.3 cm at its end): range and velocity are
  **coupled**. Along the ramp the two differ: the offset of the moving target drifts by 3.4 Hz in 20 ms, that of
  a target at rest does not. Whether such a drift can be measured is a question for later stages (review S-11).
* **Triangle:** up-ramp offset $=+S\tau+D$, down-ramp offset $=-S\tau+D$ (with $D$ the Doppler term). Half the
  difference is close to the delay term and half the sum close to the Doppler term; not exactly, because $\tau$ and
  $D$ are not the same at the two instants that are combined.
* **SFCW:** inside a dwell, $\psi=2\pi f_k\tau(t)$; the same step one sweep later has advanced by
  $2\pi f_k\,2vT_{rep}/(c+v)$ = ±0.900 rad at step 0 (0.5 m/s, 20 ms).
""")

code(r"""
T_tri = tx.Transmitter(wf.TriangleFMCW(2.1475e9, 505e6, 20e-3), cfg, A_in=A_in)   # EXAMPLE triangle, same band
ts11 = np.linspace(0, 0.08, 801)[1:-1] + 1e-6
fig, axs = plt.subplots(1, 2, figsize=(13, 4))
off_saw, off_tri = {}, {}
for v_, st_ in ((+v_walk, 'C0'), (0.0, 'k'), (-v_walk, 'C1')):
    off_saw[v_] = mv.MovingEcho(T_saw, mv.MovingPointTarget(R_ref, v_)).frequency_offset(ts11)
    off_tri[v_] = mv.MovingEcho(T_tri, mv.MovingPointTarget(R_ref, v_)).frequency_offset(ts11)
    lab_ = {+v_walk: 'receding +0.5 m/s', 0.0: 'stationary', -v_walk: 'approaching -0.5 m/s'}[v_]
    axs[0].plot(ts11*1e3, off_saw[v_], st_, marker='.', ms=2, ls='', label=lab_); axs[1].plot(ts11*1e3, np.abs(off_tri[v_]), st_, marker='.', ms=2, ls='', label=lab_)
axs[0].set(xlabel='t [ms]', ylabel=r'$f(t)-f_{echo}(t)$ [Hz]', title='Q11a: sawtooth, 1.5 m at t = 0 (EXAMPLE)'); axs[0].legend(fontsize=8)
for k_ in range(4): axs[1].annotate('up (offset > 0)' if k_ % 2 == 0 else 'down (offset < 0)', (k_*20 + 10, 236.5), ha='center', fontsize=8)
axs[1].set(xlabel='t [ms]', ylabel=r'$|f(t)-f_{echo}(t)|$ [Hz]', ylim=(235, 272), title='Q11b: triangle: MAGNITUDE of the offset on up- and down-ramps'); axs[1].legend(fontsize=8, loc='upper left')
fig.tight_layout(); plt.show()
S_lab = 505e6 / 20e-3
e7 = {v_: mv.MovingEcho(T_saw, mv.MovingPointTarget(R_ref, v_)) for v_ in (+v_walk, 0.0, -v_walk)}
print('sawtooth at x = 7.7 ms: offset = ' + ', '.join(f'{float(e7[v_].frequency_offset(0.0077)):.3f} Hz (v = {v_:+.1f})' for v_ in e7) + f';  S tau(1.5 m) = {S_lab*2*1.5/tg.C0:.3f} Hz')
R_now = R_ref + v_walk*0.0077                                               # where the receding target is at that instant
print(f'   the receding target is at {R_now:.5f} m then; a STATIONARY target with the same offset would stand at {float(e7[v_walk].frequency_offset(0.0077))/S_lab*tg.C0/2:.5f} m: {(float(e7[v_walk].frequency_offset(0.0077))/S_lab*tg.C0/2 - R_now)*100:.2f} cm farther')
et = mv.MovingEcho(T_tri, mv.MovingPointTarget(R_ref, v_walk)); up_, dn_ = float(et.frequency_offset(0.0123)), float(et.frequency_offset(0.0323))
tau_u, tau_d = float(et.delay(0.0123)), float(et.delay(0.0323)); D_u, D_d = -float(et.doppler_shift(0.0123)), -float(et.doppler_shift(0.0323))
print(f'triangle, receding: up-ramp (x = 12.3 ms) {up_:.3f} Hz = S tau + D = {S_lab*tau_u:.3f} + {D_u:.3f};  down-ramp (x = 32.3 ms) {dn_:.3f} Hz = -S tau + D = -{S_lab*tau_d:.3f} + {D_d:.3f}')
print(f'   half difference {0.5*(up_ - dn_):.3f} Hz (mean delay term {0.5*S_lab*(tau_u + tau_d):.3f} Hz); half sum {0.5*(up_ + dn_):+.3f} Hz (mean Doppler term {0.5*(D_u + D_d):.3f} Hz minus {0.5*S_lab*(tau_d - tau_u):.3f} Hz because the range grew 1 cm between the two instants)')
g_sf = wf.example_sfcw_band_matched(); e_sf = mv.MovingEcho(tx.Transmitter(g_sf, cfg, A_in=A_in), mv.MovingPointTarget(R_ref, v_walk))
adv = [float(e_sf.delay_phase(k_*g_sf.T_step + 1.1e-4 + g_sf.T_rep)) - float(e_sf.delay_phase(k_*g_sf.T_step + 1.1e-4)) for k_ in (0, 99)]
print(f'SFCW (EXAMPLE, 100 steps of 5.05 MHz, 0.2 ms), receding: sweep-to-sweep advance of psi = {adv[0]:.5f} rad at step 0, {adv[1]:.5f} rad at step 99')
""")

md(r"""
**Reading.**
* Left: the three sawtooth curves sit about 8 Hz apart on top of 253 Hz. For the moving targets the offset also
  drifts by 1.7 Hz per sweep, because the range itself changes by 1 cm per sweep ($S\,2vT_{rep}/c$), and inside a
  sweep the Doppler term grows with the instantaneous frequency (7.2 → 8.9 Hz).
* Right (magnitudes): the receding target has the **larger** offset magnitude on the up-ramps and the **smaller**
  one on the down-ramps; the approaching target the other way round. The motion shifts both signed offsets the
  same way (+8 Hz when receding), while the delay shifts them in opposite ways (±253 Hz). That is why two ramps of
  opposite slope can separate the two effects and one ramp cannot.
* The separation is approximate. In the printed EXAMPLE the half-sum is 7.16 Hz although the Doppler terms at the
  two instants are 8.20 Hz and 7.81 Hz: the range grew by 1 cm in the 20 ms between them, which removes 0.84 Hz.
  (First local run of this notebook: a check that expected the half-difference to be the delay term *of 1.5 m*,
  252.7 Hz, failed; the target is at 1.506 m and 1.516 m at those instants and the value is 254.7 Hz.)
* **Interpretation.** In FMCW the offset between the transmitted and the returning frequency is not "the range":
  it is the delay term plus the Doppler term.
* **Limits.** These are instantaneous-frequency differences of the model. No beat signal exists here; how well the
  two terms can be measured (and separated) is Stage 5–7 material. For a sawtooth, during the first $\tau$ after
  each restart the echo still belongs to the previous sweep (offset ≈ −B, Part 1); those 10 ns are not sampled in
  the figure.
""")

md(r"""
## 21. Q12 — Can the model follow a millimetre? (numerical precision)

Part 1 warned (section 7) that it forms $t-\tau$ from **absolute** instants: a 10 ns delay is rounded away when
$t$ is large, and the two phases that are subtracted are each about $2\pi ft$ ≈ 10¹⁰ rad per second of absolute
time. A millimetre is 0.09 rad, a micrometre 9×10⁻⁵ rad.

**What Part 3 does instead.** It writes the reception instant as $t=nT_{rep}+x$ (repetition index and
repetition-local time, from the Stage 1 generator) and evaluates the generator's phase at the *small* instants $x$
and $x-\tau(t)$:

$$\psi(t)=P(x)-P(x-\tau(t)),$$

an identity for every phase convention that advances by a constant per repetition (for the SFCW 'coherent'
convention one extra term, built from integer step indices, is added). The echo phase is then
$\varphi_{TX}(t)-\psi(t)+\arg\Gamma$. **Only $\psi$ itself (`delay_phase`, `phase_lag`) keeps its accuracy.** The
number returned by `phase` is rounded again to the spacing of $\varphi_{TX}(t)$, so subtracting two returned
phases, or comparing `signal` with the transmitted signal, loses the delay at large $|t|$ as in Part 1 (0.15 rad
at 10⁵ s; review S-02).

**Prediction (M11; derived bound).** $|\delta\psi|\le16\,\varepsilon\,2\pi f_{max}(T_{rep}+\tau)$ = 1.2×10⁻⁶ rad
(13 nm of range) for the EXAMPLE chirp, **independent of the absolute time**, plus an unavoidable term
$2\pi|f-f_{echo}|\,2\varepsilon|t|$ (float64 instants near $|t|$ are $\varepsilon|t|$ apart).
*Correction (increment 3.6, review 3.5 Q-01):* the rounding of the local time multiplies the **delay part**
$2\pi|f(x)-f(x-\tau)|\,2\varepsilon|t|$; the term as first written also contains the Doppler part and vanishes
when the two cancel ($|v|\approx SR/f$, 15.8 m/s at 1.5 m), where it is not an upper bound. For $v=0$, as in
this figure, both are the same. Record: `docs/reviews/3.6_stage3_integration_validation.md`.
*Second correction (increment 3.6c, review 3.6 R-01):* where $x$ and $x-\tau$ lie on segments of different slope
(just after a triangle apex or valley, or a sawtooth ramp/idle change), the rounding $\delta x$ adds the exact
second-order term $\pi(s_1-s_2)\,\delta x^2$ and the code frequencies used by the scene bounds are off by
$|s_1-s_2|\,\delta x$; the bounds of Parts 4–6 gain $2\pi\,\Delta s\,(D\,2\varepsilon|t|+D^2/2)$ with
$D=\varepsilon\max(|t|,T_{rep})$, a sufficient term with margin (about 6.7× the rigorous need at large $|t|$;
review 3.6c V-05). It matters only at km ranges and $|t|\gtrsim10^8$ s. Record:
`docs/reviews/3.6c_r01_bound_correction.md`. The absolute-instant
formulation is expected to be wrong by about 10⁻⁴ rad at 100 s, 10⁻² rad at 10⁴ s and more than 0.1 rad at 10⁵ s.
The reference is computed here with exact rational arithmetic.
""")

code(r"""
cfg_l = wf.example_lab_like(); f0q, Bq, Tcq = Fr(cfg_l.f0), Fr(cfg_l.B), Fr(cfg_l.Tc)
def cyc_exact(tq):                                # exact cumulative cycles of the EXAMPLE sawtooth (continuous phase)
    n_ = math.floor(tq / Tcq); x_ = tq - n_*Tcq
    return n_*(f0q*Tcq + Bq*Tcq/2) + f0q*x_ + (Bq/Tcq)*x_*x_/2
def psi_exact(t_, R_, v_, t_ref_=0.0):            # exact delay phase [rad] from the two round-trip equations
    s_ = (Fr(tg.C0)*Fr(t_) - Fr(R_) + Fr(v_)*Fr(t_ref_)) / (Fr(tg.C0) + Fr(v_))
    return 2*math.pi*float(cyc_exact(Fr(t_)) - cyc_exact(2*s_ - Fr(t_)))
old = tg.Echo(T_saw, tg.PointTarget(R_ref)); new = mv.MovingEcho(T_saw, mv.MovingPointTarget(R_ref, 0.0))
t0s = 10.0 ** np.arange(0, 6.5, 0.5); xs12 = (0.0031, 0.0077, 0.0123, 0.0189)
err_old, err_new = [], []
for t0_ in t0s:
    t0_ = round(t0_ / 0.02) * 0.02                                            # a whole number of sweeps
    eo = en = 0.0
    for x_ in xs12:
        t_ = t0_ + x_; ref_ = psi_exact(t_, R_ref, 0.0)
        eo = max(eo, abs(float(old.phase_lag(t_)) - ref_)); en = max(en, abs(float(new.delay_phase(t_)) - ref_))
    err_old.append(eo); err_new.append(en)
bound = 16*EPS*2*np.pi*cfg_l.f_max*(cfg_l.T_rep + old.tau)
fig, axs = plt.subplots(1, 2, figsize=(13, 4))
axs[0].loglog(t0s, err_old, 'C3o-', label='Part 1: absolute instants')
axs[0].loglog(t0s, err_new, 'C0s-', label='Part 3: repetition-local instants')
axs[0].axhline(bound, color='C0', ls=':', label=f'derived bound {bound:.1e} rad')
axs[0].axhline(4*np.pi*1e-3/lam0, color='0.4', ls='--', lw=0.8); axs[0].axhline(4*np.pi*1e-6/lam0, color='0.4', ls='--', lw=0.8)
axs[0].annotate('1 mm of range', (1.2, 4*np.pi*1e-3/lam0), textcoords='offset points', xytext=(0, 3), fontsize=8); axs[0].annotate('1 µm of range', (1.2, 4*np.pi*1e-6/lam0), textcoords='offset points', xytext=(0, 3), fontsize=8)
axs[0].set(xlabel='absolute time offset [s]', ylabel='error of the delay phase [rad]', title='Q12a: stationary target at 1.5 m, EXAMPLE sawtooth'); axs[0].legend(fontsize=8)
m_ = np.arange(0, 51)                                                        # the same local instant in 51 successive sweeps (1 s)
for t0_, col_ in ((0.0, 'C0'), (1.0e5, 'C2')):
    tt12 = t0_ + 0.0077 + m_*0.02
    tgt_ = mv.MovingPointTarget(R_ref, v_mm, t_ref_s=t0_); e_ = mv.MovingEcho(T_saw, tgt_)
    ref12 = np.array([psi_exact(float(t_), R_ref, v_mm, t0_) for t_ in tt12])
    psi_new = e_.delay_phase(tt12); psi_old = T_saw.phase(tt12) - T_saw.phase(tt12 - e_.delay(tt12))
    axs[1].plot(m_*0.02, psi_new - ref12[0], col_ + '-', label=f'Part 3, start at {t0_:g} s')
    if t0_ > 0: axs[1].plot(m_*0.02, psi_old - ref12[0], 'C3.', ms=4, label=f'absolute instants, start at {t0_:g} s')
    print(f'start at {t0_:g} s, 1 mm in 1 s: largest error of psi: repetition-local {np.max(np.abs(psi_new - ref12)):.2e} rad, absolute instants {np.max(np.abs(psi_old - ref12)):.2e} rad')
axs[1].set(xlabel='time since the start [s]', ylabel=r'$\psi-\psi_{exact}$(start) [rad]', title='Q12b: target receding 1 mm in 1 s (same instant of 51 sweeps)'); axs[1].legend(fontsize=8)
fig.tight_layout(); plt.show()
print('absolute offset [s]      : ' + '  '.join(f'{t_:8.0e}' for t_ in t0s[::2]))
print('error, absolute instants : ' + '  '.join(f'{e_:8.1e}' for e_ in err_old[::2]) + '  rad')
print('error, repetition-local  : ' + '  '.join(f'{e_:8.1e}' for e_ in err_new[::2]) + '  rad')
""")

md(r"""
**Reading.**
* Left: the error of the absolute-instant formulation grows in proportion to the absolute time; it passes the
  size of a micrometre before 100 s and a third of a millimetre at 10⁴ s. The repetition-local formulation stays
  near 5×10⁻⁸ rad (about half a nanometre) at every offset, below its derived bound.
* Right: the same 1 mm of motion, observed from $t$ = 0 and from $t$ = 10⁵ s. The two Part 3 lines coincide (a
  straight rise of 0.09 rad); the absolute-instant values at 10⁵ s scatter by tenths of a radian, more than the
  whole effect.
* **Interpretation.** The loss was never in the physics: it came from asking float64 to hold a nanosecond next to
  a day. Splitting the instant into "which sweep" and "where in the sweep" removes it.
* **Limits.** (1) Only $\psi$ as returned by `delay_phase` / `phase_lag` is stable; each absolute phase,
  including the echo phase returned by `phase` and the samples of `signal` and `echo_wave`, still carries about
  $\varepsilon\,2\pi f|t|$, and so does a lag formed from two of them. (2) An instant within the generator's coincidence tolerance
  $16\varepsilon\max(|t|,T)$ of a segment boundary is moved onto it (Stage 1 behaviour, unchanged). (3) During the
  first $\tau$ after a frequency jump the delay phase changes at the rate $2\pi B$, so the granularity of float64
  instants ($\varepsilon|t|$) alone means about 7×10⁻³ rad at 10⁵ s there; instants that the generator moves onto
  the boundary (limit 2; 3 % of the first-$\tau$ instants at 10⁵ s, 40 % at 10⁶ s) are wrong by up to
  $2\pi B\,16\varepsilon|t|$ = 1.1 rad at 10⁵ s and 11 rad at 10⁶ s (review S-03; an earlier version said
  "0.14 rad, for any formulation"). (3b) For the first instants after the echo itself crosses a boundary (exact
  local time within about $\varepsilon|t|$ of boundary + $\tau$) the result may be the delay phase of either
  side: at most $2\pi B\,2\varepsilon|t|$ wrong for the continuous conventions, the value of the other side for
  'reset' and 'coherent'. The bound of the prediction does **not** hold there (review S-01: 96 of 600 such
  instants at 10⁴ s). (4) For the SFCW
  'coherent' convention, while echo and transmission are in different steps, the convention itself is tied to
  absolute time (error up to $8\varepsilon\,2\pi B|t|$). (5) `Echo` of Part 1 is **unchanged** and keeps its
  limitation; for a stationary target, `MovingEcho` with $v$ = 0 gives the stable result.
""")

md(r"""
## 22. Q13 — How does the echo strength change while the target moves?

**Prediction (M13).** Both legs of the round trip end where the target was at the instant of reflection, so the
Part 2 quantities are evaluated at $R(s)=c\tau(t)/2$: $Q_b(t)=\mathrm{EIRP}\,\sigma/((4\pi)^2R(s)^4)$,
$a_b(t)=\sqrt{2Q_b(t)}\propto R(s)^{-2}$. Receding from 1.5 m to 2.5 m (0.5 m/s for 2 s): −8.87 dB; approaching to
0.5 m: +19.08 dB. A displacement of **1 mm** at 1.5 m changes $Q_b$ by −0.266 % (−0.0116 dB; the linear estimate $-4d/R$ is −0.267 %) and the amplitude by
−0.133 %, while the phase changes by 0.09 rad: a small motion shows in the phase, hardly in the strength.
""")

code(r"""
t13 = np.linspace(0, 2.0, 201)
fig, axs = plt.subplots(1, 2, figsize=(13, 4))
for v_, st_ in ((+v_walk, 'C0'), (-v_walk, 'C1')):
    m13 = mv.MovingRadarEquation(chain, mv.MovingPointTarget(R_ref, v_), 1.0)
    qb_ = m13.power_density_at_radar(t13)
    axs[0].plot(t13, 10*np.log10(qb_/qb_[0]), st_, label=f'v = {v_:+.1f} m/s')
    axs[0].plot(t13[::20], -40*np.log10((R_ref + v_*t13[::20])/R_ref), 'k.', ms=4)
    print(f'v = {v_:+.1f} m/s: Q_b(2 s)/Q_b(0) = {10*np.log10(qb_[-1]/qb_[0]):+.3f} dB; range of reflection at 2 s = {float(m13.echo.range_at_reflection(2.0)):.6f} m')
axs[0].plot([], [], 'k.', label=r'$-40\log_{10}(R(t)/R_{ref})$')
axs[0].set(xlabel='t [s]', ylabel=r'$Q_b(t)/Q_b(0)$ [dB]', title='Q13a: echo power density, EXAMPLE chain, 1.5 m at t = 0, σ = 1 m²'); axs[0].legend(fontsize=8)
for v_, st_, lab_ in ((+vb, 'C0', 'receding'), (-vb, 'C1--', 'approaching')):
    ms_ = mv.MovingRadarEquation(cwchain, mv.MovingPointTarget(R_ex/2, v_), 1.0)
    axs[1].plot(tt*1e3, ms_.echo_wave(tt, fs=400e3)/float(ms_.wave_amplitude_at_radar(0.0)), st_, label=lab_)
axs[1].set(xlabel='t [ms]', ylabel=r'echo wave / $a_b(0)$ [-]', title='Q13b: scaled CW, v = ±0.05 c (EXAMPLE plotting scale)'); axs[1].legend(fontsize=8)
fig.tight_layout(); plt.show()
m_mm = mv.MovingRadarEquation(chain, mv.MovingPointTarget(R_ref, v_mm), 1.0); q_mm = m_mm.power_density_at_radar(np.array([0.0, 1.0]))
print(f'1 mm farther at 1.5 m: Q_b changes by {(q_mm[1]/q_mm[0]-1)*100:+.4f} % ({10*np.log10(q_mm[1]/q_mm[0]):+.5f} dB), a_b by {(np.sqrt(q_mm[1]/q_mm[0])-1)*100:+.4f} %; the delay phase by {d_mm:+.5f} rad')
st13 = rq.RadarEquation(chain, tg.PointTarget(R_ref), 1.0); m0 = mv.MovingRadarEquation(chain, mv.MovingPointTarget(R_ref, 0.0), 1.0)
print(f'v = 0: Q_b = {float(m0.power_density_at_radar(0.3)):.6e} W/m^2; Part 2: {st13.power_density_at_radar:.6e} W/m^2')
""")

md(r"""
**Reading.**
* Left: the power density follows $R^{-4}$ along the motion (the dots are $-40\log_{10}(R(t)/R_{ref})$). The
  approaching target gains 19 dB in two seconds, the receding one loses 9 dB.
* Right (plotting scale): the receding echo fades and is stretched; the approaching echo grows and is compressed.
* **Interpretation.** Motion changes three things at once: the delay (range), the phase/frequency (Doppler) and,
  slowly, the strength.
* **Limits.** (1) All the limits of Part 2 apply at every instant: far field (**not checked**; the approaching
  EXAMPLE target ends at 0.5 m, far inside the 1.1–2.2 m of section 14, so the last part of the orange curve is
  outside the model's validity), free space, σ an input, no receive antenna, no voltage, no noise. (2) Richards'
  exact echo also has its **amplitude** multiplied by the Doppler factor (his $\alpha_v$): a relative change of
  $2|v|/c$, below 10⁻⁷ for the speeds used here. It is **not applied**. (3) σ is constant: a real target's cross
  section changes with aspect and range.
""")

md(r"""
## 23. Valid domain of Part 3 (documented)

| Quantity | Accepted | Why |
|---|---|---|
| velocity $v$ | finite real, $|v|<c$ | the round-trip equations have no solution otherwise |
| range | $R(t)\ge0$ at every instant used ($>0$ for the power) | the constant-velocity target must not have reached the radar; **far field not checked** |
| instants | real; finite ones inside the generator's time limit; non-finite → NaN | Stage 1 rules |
| waveform | CW, sawtooth, triangle, SFCW (Stage 1) | the repetition-local identity is established for these only |
| `stop_and_hop` | not for CW | CW has no repetition |
| accuracy of $\psi$ | bound of section 21, for instants clear of segment boundaries **and** whose echo is clear of them by more than $\varepsilon|t|$ | derived; measured values up to 11 % of the bound (author 2–8 % on fixed instants, reviewer 10.8 % on random ones) |
| echo phase, `signal`, `echo_wave` | rounded to the spacing of $\varphi_{TX}(t)$ | their lag against the transmitted signal is not accurate at large $|t|$ |
| power | zeroth order in $v/c$ | the range-of-reflection term (+4β) and the omitted amplitude factor (−4β) cancel to first order |
""")

code(r"""
checks3 = []
def chk3(name, ok, detail): checks3.append((name, 'PASS' if ok else 'FAIL', detail))
tq_ = Fr(0.3331); s_q = (Fr(tg.C0)*tq_ - Fr(R_ref)) / (Fr(tg.C0) + Fr(v_walk)); ex0 = mv.MovingEcho(T_saw, mv.MovingPointTarget(R_ref, v_walk))
chk3('exact delay solves c (t - s) = R(s), tau = 2 (t - s)', Fr(tg.C0)*(tq_ - s_q) == Fr(R_ref) + Fr(v_walk)*s_q and abs(float(ex0.delay(0.3331)) - float(2*(tq_ - s_q))) <= 8*EPS*float(2*(tq_ - s_q)), 'M1')
chk3('first-order delay too long by tau_1 v/(c+v): 2.25e-7 rad at f0', abs(2*np.pi*f0_lab*(float(fo.delay(0.0)) - float(ex.delay(0.0))) - 2.2520e-7) < 1e-10, 'M2')
chk3('stop-and-hop error reaches 0.90 ... 1.112 rad at the end of a sweep', 0.90 < np.max(np.abs(d_sh)) < 1.112 and np.max(np.abs(d_fo)) < 1e-6, 'M10')
chk3('CW: f_D = -7.16329 Hz receding, +7.16329 Hz approaching (0.5 m/s, 2.1475 GHz)', abs(float(e_rec.doppler_shift(0.3)) + 7.16329) < 1e-5 and abs(float(e_app.doppler_shift(0.3)) - 7.16329) < 1e-5, 'M4')
chk3('CW echo frequency = kappa f0 (904.76 Hz and 1105.26 Hz on the plotting scale)', abs(float(es_rec.inst_frequency(0.0)) - 1000*0.95/1.05) < 1e-9 and abs(float(es_app.inst_frequency(0.0)) - 1000*1.05/0.95) < 1e-9, 'M4, M15')
chk3('Richards Table 2.8 (1 m/s): 6.67, 40.0, 66.7, 233, 633 Hz', all(abs(mv.doppler_first_order(-1.0, f_) - p_) < tol_ for f_, p_, tol_ in ((1e9, 6.67, 0.05), (6e9, 40.0, 0.05), (10e9, 66.7, 0.05), (35e9, 233.0, 1.0), (95e9, 633.0, 1.0))), 'M5')
chk3('1 mm of range changes the CW delay phase by 0.0900165 rad', abs(d_mm - 0.0900165) < 1e-7 and abs(d_mm - 4*np.pi*1e-3/(lam0*(1 + v_mm/tg.C0))) < 1e-12, 'M6')
o7 = {v_: float(e7[v_].frequency_offset(0.0077)) for v_ in e7}
chk3('sawtooth offset: 252.675 Hz at rest, +8.460 Hz receding, -8.460 Hz approaching (x = 7.7 ms)', abs(o7[0.0] - 252.675) < 0.01 and abs(o7[v_walk] - o7[0.0] - 8.460) < 0.01 and abs(o7[0.0] - o7[-v_walk] - 8.460) < 0.01, 'M7')
chk3('triangle: up = S tau + D, down = -S tau + D; half difference = mean delay term (within 0.5 Hz), half sum > 0 receding', abs(up_ - (S_lab*tau_u + D_u)) < 1e-5 and abs(dn_ - (-S_lab*tau_d + D_d)) < 1e-5
     and abs(0.5*(up_ - dn_) - 0.5*S_lab*(tau_u + tau_d)) < 0.5 and abs(0.5*(up_ + dn_) - (0.5*(D_u + D_d) - 0.5*S_lab*(tau_d - tau_u))) < 1e-5, 'M8')
chk3('SFCW: sweep-to-sweep advance 0.90017 rad at step 0', abs(adv[0] - 0.90017) < 1e-4 and adv[1] > adv[0], 'M9')
chk3('repetition-local delay phase within the derived bound at every offset up to 1e6 s', max(err_new) < bound, 'M11')
chk3('absolute-instant formulation wrong by > 1e-2 rad at 1e5 s', err_old[10] > 1e-2 and err_old[4] > 1e-5, 'M11 (limitation of Part 1, unchanged)')
st_e = tg.Echo(T_saw, tg.PointTarget(R_ref, 0.5j)); mv_e = mv.MovingEcho(T_saw, mv.MovingPointTarget(R_ref, 0.0, 0.5j)); tq3 = np.array([0.0031, 0.0123])
chk3('v = 0 reproduces Part 1 (phase lag incl. arg Gamma) and Part 2 (Q_b)', np.max(np.abs(mv_e.phase_lag(tq3) - st_e.phase_lag(tq3))) < 2e-6 and abs(float(m0.power_density_at_radar(0.3))/st13.power_density_at_radar - 1) < 16*EPS, 'M3, M13')
m_rec = mv.MovingRadarEquation(chain, mv.MovingPointTarget(R_ref, v_walk), 1.0)
chk3('Q_b follows R(s)^-4: -8.87 dB receding to 2.5 m; 1 mm -> -0.267 %', abs(10*np.log10(float(m_rec.power_density_at_radar(2.0))/float(m_rec.power_density_at_radar(0.0))) + 8.874) < 0.01 and abs((q_mm[1]/q_mm[0] - 1) + 4e-3/1.5) < 2e-5, 'M13')
refused3 = 0
for bad in (lambda: mv.MovingEcho(T_saw, mv.MovingPointTarget(R_ref, tg.C0)), lambda: mv.MovingEcho(T_cwl, mv.MovingPointTarget(R_ref, 0.1), delay_model='stop_and_hop'),
            lambda: ex0.delay_phase(-3.5), lambda: mv.MovingEcho(T_saw, mv.MovingPointTarget(R_ref, -v_walk)).delay(3.1),
            lambda: mv.MovingRadarEquation(chain, mv.MovingPointTarget(1.0, -1.0), 1.0).power_density_at_radar(1.0), lambda: mv.MovingEcho(T_saw, mv.MovingPointTarget(R_ref, 0.1), delay_model='hop')):
    try: bad()
    except ValueError: refused3 += 1
chk3('|v| = c, stop-and-hop for CW, a target behind the radar (both directions), R = 0 for the power, an unknown delay model are refused', refused3 == 6, 'M14')
for c_ in checks3: print(f'[{c_[1]}] {c_[0]}  ({c_[2]})')
print('ALL PASS' if all(c_[1] == 'PASS' for c_ in checks3) else 'SOME CHECKS FAILED')
""")

md(r"""
## 24. Verification summary and limitations of Part 3 (SYNTHETIC)

The checks above repeat, inside the notebook, the main claims tested in `tests/test_nb_b2_moving_target.py`, whose
oracles are exact rational solutions of the round-trip equations and exact cumulative phases written from the
definitions. Record, including the predictions that failed at the first run:
`docs/reviews/3.3_moving_target_validation.md`. This is numerical consistency of a model, not a measurement.

* **Constant radial velocity only.** No acceleration, no vibration, no breathing-like motion: for those the
  round-trip equations must be solved numerically (not implemented). No cross-range motion (only the radial
  component changes the range; Richards PDF p. 151).
* **Three delay models, one exact.** `first_order` and `stop_and_hop` are provided for comparison only.
* **Comparison, not reception.** Delay phase, phase lag and frequency offset compare the transmitted and the
  returning waveform. There is no receiver, mixer, beat signal, filter, spectrum or noise; nothing here says
  whether a velocity or a displacement can be *measured* or *detected*.
* **Power:** Part 2 formulas at the range of reflection; Doppler amplitude factor not applied; far field not
  checked along the trajectory; σ constant.
* **Numerics:** the delay phase is stable at any absolute time inside the generator's domain (section 21, with
  the stated exceptions); absolute phases are not; Part 1's `Echo` is unchanged.
* **One target.** Several stationary targets: Part 4 (3.4); several moving targets: Part 5 (3.5).
* **EXAMPLE values.** No velocity, range or waveform here is a parameter of the laboratory radar or of a person.

**Study (Richards, 2nd ed.):** §2.6.1 (PDF p. 147–152), eq. (2.86)–(2.97) and Table 2.8: exact and approximate
Doppler shift; §2.6.2 (PDF p. 152–153), eq. (2.98), (2.99): the stop-and-hop approximation and the phase history.
""")

md(r"""
---
# Part 4 — Several stationary targets: coherent superposition (increment 3.4)

## 25. Model, units and what the combined quantity is (and is not)

Each target alone gives, at the radar's aperture plane (Parts 1–3),
$w_i(t)=a_i\cos(\varphi_{TX}(t)-L_i(t))$ with the amplitude $a_i=\sqrt{2Q_{b,i}}$ [W$^{1/2}$/m] of Part 2 and the
phase lag $L_i=\psi_i-\arg\Gamma_i$ of Part 3 (computed in repetition-local time, velocity 0). Fields add
(Richards §2.7.6, PDF p. 166: "the superposition of electric fields is a valid assumption"), every target being
illuminated as if it were alone:

$$w(t)=\sum_i w_i(t)=\mathrm{Re}\{z(t)\,e^{j\varphi_{TX}(t)}\},\qquad z(t)=\sum_i a_i\,e^{-jL_i(t)}\ \ [\mathrm{W^{1/2}/m}].$$

* $z$ is the wave at the aperture plane **relative to the phase being transmitted at that instant**. For CW and
  $\Gamma_i=1$ it is Richards' eq. (2.49) (PDF p. 110), $\sum\sqrt{\sigma_i}\,e^{-j4\pi R_i/\lambda}$, without the
  carrier and with each amplitude carrying its own $1/R_i^2$.
* $|\Gamma_i|$ enters **only** $a_i$ (through $\sigma_i=|\Gamma_i|^2\sigma_{ref}$, Part 2) and $\arg\Gamma_i$ **only**
  $L_i$. $\Gamma$ is never multiplied in a second time.
* **Combined power density:** $Q_{coh}(t)=|z|^2/2=\sum_iQ_{b,i}+\sum_{i<k}a_ia_k\cos(L_i-L_k)$, the mean square of
  $w$ over a window long compared with a carrier period and short compared with the changes of $|z|$. $|z|$
  changes at the pairwise rates $2\pi|f_{echo,i}-f_{echo,k}|$: $S\Delta\tau$ inside a ramp, but about the size of
  the frequency jump ($B$ at a chirp reset, $\delta f$ or $(N-1)\delta f$ for SFCW) while a jump at $b$ separates
  the echoes, i.e. for $b+\tau_{min}\le t<b+\tau_{max}$; there $Q_{coh}$ is not a mean square. (One target: $|z|$
  is constant.)
* **Incoherent sum** $\sum_iQ_{b,i}$ (Richards PDF p. 95): right only on average over the relative phases.
* **What $z$ is NOT:** a received voltage, an IF or beat signal, a mixer output, a target profile. No antenna,
  load, gain, filter, noise or sampling is modelled. What a receiver would make of $z$ is a question for
  later stages and is not assumed here.
* **Numerics:** $z$ is built only from the stable lags; absolute phases (`phase`, `signal`, `echo_wave`; review 3.3
  S-02) are not used. Instants whose phase classification near a segment boundary is uncertain (review 3.3
  S-01, S-03, S-05 and one more case found here) are **masked** (NaN). An absolute error bound is returned with
  the result.

Source note: Richards' two-scatterer "dumbbell" (eq. (2.46)–(2.48), PDF p. 107–108) has a factor-2 inconsistency
between (2.46) and (2.47)–(2.48)/Fig. 2.6 as printed; it is recorded in `docs/reviews/3.4_multi_target_validation.md`
and not used. The two-target result below is derived from the range difference.
""")

code(r"""
from fmcwsim import multi_target as mt
P_ = tg.PointTarget
lam_ = tg.C0 / f0_lab
cw_chain = ch.TransmitChain(wf.example_cw_lab_like(), cfg, ant, A_in=A_in)   # EXAMPLE CW 2.1475 GHz, NB-B1 amplifier and antenna
one = mt.StationaryScene(cw_chain, [(P_(R_ref), 1.0)])
Q1, a1 = one.power_densities[0], one.amplitudes[0]
print(f'lambda = {lam_*100:.4f} cm; one target at {R_ref} m, sigma = 1 m^2: Q_b = {Q1:.6e} W/m^2, a_b = {a1:.6e} W^0.5/m')
empty = mt.StationaryScene(cw_chain, [])
print(f'empty scene: z = {complex(empty.phasor(0.0031))}, Q_coh = {float(empty.coherent_power_density(0.0031))}')
""")

md(r"""
## 26. Q14 — How do the echoes of two stationary targets combine at the radar?

**Prediction (K6, K7).** CW at 2.1475 GHz, $\lambda$ = 13.960 cm. With equal echo amplitudes ($\sigma_2$ scaled by
$(R_2/R_1)^4$ so that $a_2=a_1$): $Q_{coh}=2Q_1(1+\cos(4\pi\Delta R/\lambda))$, between 0 and $4Q_1=2\sum Q_{b,i}$;
the pattern repeats every $\lambda/2$ = 6.980 cm of range difference; total cancellation at
$\Delta R=\lambda/4$ = 3.490 cm. With $a_2=a_1/2$: between $0.25Q_1$ and $2.25Q_1$, i.e. 0.2 and 1.8 times the
incoherent sum $1.25Q_1$. Averaged over a uniformly spread reflection phase of the second target, $Q_{coh}$
equals the incoherent sum (for any number $N\ge2$ of equally spaced phases).
""")

code(r"""
dR = np.linspace(0.0, 1.5*lam_, 601)                                         # step lambda/400
ratio_eq, ratio_un = [], []
for d_ in dR:
    R2_ = R_ref + d_
    s_eq = mt.StationaryScene(cw_chain, [(P_(R_ref), 1.0), (P_(R2_), (R2_/R_ref)**4)])
    s_un = mt.StationaryScene(cw_chain, [(P_(R_ref), 1.0), (P_(R2_), 0.25*(R2_/R_ref)**4)])
    ratio_eq.append(float(s_eq.coherent_power_density(0.0031))/s_eq.incoherent_power_density)
    ratio_un.append(float(s_un.coherent_power_density(0.0031))/s_un.incoherent_power_density)
ratio_eq, ratio_un = np.array(ratio_eq), np.array(ratio_un)
ph_ = 2*np.pi*np.arange(64)/64
s_list = [mt.StationaryScene(cw_chain, [(P_(R_ref), 1.0), (P_(R_ref + lam_/8, np.exp(1j*p_)), (1 + lam_/8/R_ref)**4)]) for p_ in ph_]
q_ens = np.array([float(s_.coherent_power_density(0.0031)) for s_ in s_list]); Qinc_ens = s_list[0].incoherent_power_density
fig, axs = plt.subplots(1, 2, figsize=(13, 4))
axs[0].plot(dR/lam_, ratio_eq, 'C0', label='equal amplitudes ($a_2=a_1$)')
axs[0].plot(dR/lam_, ratio_un, 'C1', label='$a_2=a_1/2$')
axs[0].axhline(1.0, color='k', lw=0.8, ls='--', label=r'incoherent sum $\sum Q_{b,i}$')
axs[0].set(xlabel=r'range difference $\Delta R/\lambda$ [-]', ylabel=r'$Q_{coh}/\sum Q_{b,i}$ [-]', title='Q14a: two stationary targets, CW 2.1475 GHz (EXAMPLE)'); axs[0].legend(fontsize=8)
axs[1].plot(ph_, q_ens/Qinc_ens, 'C2.', label=r'$Q_{coh}$ for each $\arg\Gamma_2$ ($\Delta R=\lambda/8$)')
axs[1].axhline(np.mean(q_ens)/Qinc_ens, color='k', ls='--', label='mean over the 64 phases')
axs[1].set(xlabel=r'$\arg\Gamma_2$ [rad]', ylabel=r'$Q_{coh}/\sum Q_{b,i}$ [-]', title='Q14b: average over the relative phase'); axs[1].legend(fontsize=8)
fig.tight_layout(); plt.show()
print(f'equal amplitudes: max {ratio_eq.max():.9f}, min {ratio_eq.min():.2e} (a null: zero within the error bound, no relative accuracy) at dR = {dR[int(np.argmin(ratio_eq[:300]))]*100:.3f} cm (lambda/4 = {lam_/4*100:.3f} cm)')
print(f'a2 = a1/2: max {ratio_un.max():.9f}, min {ratio_un.min():.9f};  period: ratio(0) = {ratio_eq[0]:.12f}, ratio(lambda/2) = {ratio_eq[200]:.12f}')
print(f'mean over 64 reflection phases / incoherent sum = {np.mean(q_ens)/Qinc_ens:.15f}')
""")

md(r"""
**Reading.**
* Left: the combined power density swings between full cancellation and twice the incoherent sum (equal
  amplitudes), or between 0.2 and 1.8 of it ($a_2=a_1/2$), three times over 1.5 wavelengths of range difference:
  period $\lambda/2$ because the path difference is travelled twice.
* Right: for a fixed geometry the value depends on the reflection phase of the second target; the mean over all
  phases is the incoherent sum to 15 digits.
* **Interpretation.** Coherent superposition does not conserve power *at one point*: two echoes of equal strength
  can give nothing or four times one of them. Where the remainder goes is a question about directions, which
  this point model at one aperture plane cannot answer. (Richards Fig. 2.6 shows something else: how the
  monostatic RCS of two scatterers varies with the aspect angle.) "Add the powers" is an ensemble statement,
  true on average over random relative phases.
* **Limits.** The $\sigma_2$ scaling is a construction that isolates the phase effect. Point targets in the same
  direction, no shadowing, multiple bounce or multipath, far field not checked, $\sigma$ constant. CW: the pattern
  does not change in time for stationary targets.
""")

md(r"""
## 27. Q15 — What does the sum look like as phasors, and how does it relate to Richards' composite RCS?

**Prediction (K7).** The phasors $a_ie^{-jL_i}$ add tip to tail; $|z|\le\sum a_i$. Normalising each amplitude by
$R_i^2$ removes the $1/R^4$ law and gives Richards' eq. (2.50)–(2.51) (PDF p. 111): the apparent cross section
$\zeta^2=|\sum_i\sqrt{\sigma_i}\,e^{j\arg\Gamma_i}e^{-j4\pi R_i/\lambda}|^2$ [m²] (with the reflection phases this
project adds).
""")

code(r"""
three = [(P_(1.5), 1.0), (P_(1.52, 0.8*np.exp(0.5j)), 1.0), (P_(1.57, 0.6*np.exp(-1.0j)), 2.0)]   # EXAMPLE scene
s3 = mt.StationaryScene(cw_chain, three)
L3, a3, z3 = s3.phase_lags(0.0031), s3.amplitudes, complex(s3.phasor(0.0031))
fig, ax = plt.subplots(figsize=(5.8, 5.8))
tip = 0j
for i_, (a_, L_) in enumerate(zip(a3, L3)):
    zz = a_*np.exp(-1j*L_)
    ax.annotate('', xy=((tip + zz).real, (tip + zz).imag), xytext=(tip.real, tip.imag), arrowprops=dict(arrowstyle='->', color=f'C{i_}', lw=2))
    ax.plot([], [], color=f'C{i_}', lw=2, label=f'target {i_+1}: R = {s3.targets[i_][0].range_m} m, a = {a_:.4f}')
    tip += zz
ax.annotate('', xy=(z3.real, z3.imag), xytext=(0, 0), arrowprops=dict(arrowstyle='->', color='k', lw=2.5))
ax.plot([], [], 'k', lw=2.5, label=f'sum z: |z| = {abs(z3):.4f}')
lim = 1.05*np.sum(a3); ax.set(xlim=(-lim, lim), ylim=(-lim, lim), aspect='equal', xlabel=r'Re z [W$^{1/2}$/m]', ylabel=r'Im z [W$^{1/2}$/m]', title='Q15: phasors at the aperture plane (CW, EXAMPLE)')
ax.legend(fontsize=7, loc='lower left'); plt.show()
kq = np.sqrt(2*cw_chain.budget().eirp/(4*np.pi)**2)
Rs3 = np.array([p_.range_m for p_, _ in s3.targets]); sig3 = np.array([abs(p_.reflection)**2*s_ for p_, s_ in s3.targets])
argG3 = np.array([np.angle(p_.reflection) for p_, _ in s3.targets])
zeta2 = abs(np.sum(a3*Rs3**2/kq*np.exp(-1j*L3)))**2
zeta2_R = abs(np.sum(np.sqrt(sig3)*np.exp(1j*argG3)*np.exp(-1j*4*np.pi*Rs3/lam_)))**2
print(f'|z| = {abs(z3):.6f} <= sum a_i = {np.sum(a3):.6f} W^0.5/m;  Q_coh = {abs(z3)**2/2:.6e}, incoherent sum = {s3.incoherent_power_density:.6e} W/m^2')
print(f'apparent cross section (Richards (2.51), with reflection phases): from z {zeta2:.10f} m^2, direct formula {zeta2_R:.10f} m^2;  sum of sigma_i = {sig3.sum():.4f} m^2')
""")

md(r"""
**Reading.**
* The three coloured arrows are the individual echoes; the black arrow is their sum. A range change of a few
  millimetres turns an arrow by a large angle ($4\pi\,\Delta R/\lambda$: 0.09 rad per millimetre), so the sum is
  very sensitive to the geometry.
* The apparent cross section of the scene computed from $z$ equals Richards' formula, and differs from the sum
  of the individual cross sections.
* **Interpretation.** A target made of several scattering points has a cross section that depends on how their
  echoes happen to add (Richards §2.2.5 and Fig. 2.9 go from here to the statistical description of RCS).
* **Limits.** Same as section 26; the snapshot is at one instant (CW, stationary: the same at every instant).
""")

md(r"""
## 28. Q16 — With a chirp, how does the combination change in time, and when is "add the powers" right?

**Prediction (K8).** Sawtooth (EXAMPLE, 505 MHz in 20 ms, $S$ = 2.525×10¹⁰ Hz/s), two targets of equal echo
amplitude at $R_1$ = 1.5 m and $R_1+\Delta R$. Inside a ramp $L_i(x)=2\pi[(f_0+Sx)\tau_i-S\tau_i^2/2]$, so the
interference term $a_1a_2\cos(L_1-L_2)$ turns at $S\Delta\tau=2B\Delta R/(cT_c)$: 16.845 Hz, 50.535 Hz and
168.450 Hz for $\Delta R$ = 0.1, 0.3 and 1.0 m, i.e. $\Delta R/(c/2B)$ = 0.337, 1.011 and 3.369 turns per ramp, with
$c/(2B)$ = 29.682 cm. Its mean over one ramp is $a_1a_2\cos(\overline{\Delta L})\,\mathrm{sinc}$-like, bounded by
$a_1a_2/(\pi\Delta R/(c/2B))$, and zero when $\Delta R$ is a multiple of $c/(2B)$ (to first order).
""")

code(r"""
t16 = np.linspace(1e-4, 0.04 - 1e-4, 4001)                                  # two ramps (instants at the reset are masked)
fig, axs = plt.subplots(1, 2, figsize=(13, 4))
for d_, st_ in ((0.1, 'C0'), (0.3, 'C1'), (1.0, 'C2')):
    R2_ = R_ref + d_
    s_ = mt.StationaryScene(chain, [(P_(R_ref), 1.0), (P_(R2_), (R2_/R_ref)**4)])
    axs[0].plot(t16*1e3, s_.coherent_power_density(t16)/s_.incoherent_power_density, st_, lw=1, label=f'dR = {d_} m: S dtau = {S_lab*2*d_/tg.C0:.3f} Hz')
axs[0].axhline(1.0, color='k', lw=0.8, ls='--')
axs[0].set(xlabel='t [ms]', ylabel=r'$Q_{coh}(t)/\sum Q_{b,i}$ [-]', title='Q16a: two targets, sawtooth (EXAMPLE), equal amplitudes'); axs[0].legend(fontsize=8)
dRs = np.linspace(0.02, 3.0, 150); xs16 = np.linspace(1e-6, 0.02 - 1e-6, 20001); h16 = xs16[1] - xs16[0]; Tm = xs16[-1] - xs16[0]
mean_mod, mean_ana = [], []
for d_ in dRs:
    R2_ = R_ref + d_
    s_ = mt.StationaryScene(chain, [(P_(R_ref), 1.0), (P_(R2_), (R2_/R_ref)**4)]); a_1, a_2 = s_.amplitudes
    it_ = s_.interference_term(xs16)
    mean_mod.append((np.sum(it_) - 0.5*(it_[0] + it_[-1]))*h16/Tm/(a_1*a_2))
    t1_, t2_ = 2*R_ref/tg.C0, 2*R2_/tg.C0
    dL = lambda x_: 2*np.pi*((f0_lab + S_lab*x_)*(t1_ - t2_) - 0.5*S_lab*(t1_**2 - t2_**2))
    beta_ = 2*np.pi*S_lab*(t1_ - t2_)
    mean_ana.append((np.sin(dL(xs16[-1])) - np.sin(dL(xs16[0])))/(beta_*Tm))
mean_mod, mean_ana = np.array(mean_mod), np.array(mean_ana)
dr_res = tg.C0/(2*505e6)
axs[1].plot(dRs/dr_res, mean_mod, 'C3', lw=1.2, label='ramp mean of the interference term (model)')
axs[1].plot(dRs/dr_res, mean_ana, 'k:', lw=1, label='closed form (linear phase)')
axs[1].plot(dRs/dr_res, 1/(np.pi*dRs/dr_res), 'C7--', lw=0.8, label=r'envelope $1/(\pi\,\Delta R/(c/2B))$'); axs[1].plot(dRs/dr_res, -1/(np.pi*dRs/dr_res), 'C7--', lw=0.8)
axs[1].set(xlabel=r'$\Delta R/(c/2B)$ [-]', ylabel=r'ramp mean / $(a_1a_2)$ [-]', ylim=(-1.05, 1.05), title='Q16b: when does the cross term average out?'); axs[1].legend(fontsize=8)
fig.tight_layout(); plt.show()
print(f'c/(2B) = {dr_res*100:.3f} cm; turns per ramp for dR = 0.1, 0.3, 1.0 m: ' + ', '.join(f'{2*505e6*d_/tg.C0:.3f}' for d_ in (0.1, 0.3, 1.0)))
print(f'largest |model - closed form| of the ramp mean: {np.max(np.abs(mean_mod - mean_ana)):.2e} (a1 a2 units)')
""")

md(r"""
**Reading.**
* Left: with a chirp the combined power density is no longer constant: it oscillates at $S\Delta\tau$ (once per
  ramp for $\Delta R$ ≈ 0.3 m, three times for 1 m) and restarts at each ramp. The first $\tau$ after the reset
  is too short to be seen.
* Right: averaged over one ramp, the cross term follows the closed form and dies away like
  $1/(\pi\Delta R/(c/2B))$: for targets several $c/(2B)$ apart, the ramp-average of $Q_{coh}$ is close to the
  incoherent sum; for closer targets it is not, and its value depends on the exact ranges.
* **Interpretation.** The number $c/(2B)$ (29.7 cm here) appears in the chain for the first time, *before* any
  receiver: it is the range difference for which the two echoes' relative phase turns once during a sweep.
  Whether a radar can **separate** the two targets is a question for the mixer and the processing (Stages 5–7)
  and is not answered here.
* **Limits.** Mean over one ramp of the analytic model, sampled from $x$ = 1 µs (5×10⁻⁵ of the ramp) to
  $T_c$ − 1 µs, so the first $\tau_i$ after a reset (at most 3×10⁻⁸ s here) is excluded from both curves; a few
  instants exactly at the reset are masked (NaN, gap).
  Equal amplitudes are a construction. Not a range profile, not a resolution claim.
""")

md(r"""
## 29. Q17 — Is the superposition numerically safe at large times and near cancellation?

**Prediction (K9–K11).** The scene uses only the stable lags of Part 3, so for three targets on the EXAMPLE chirp
$|z-z_{exact}|$ stays within the returned bound (about $10^{-6}\sum a_i$, almost independent of the absolute time;
the record notes that this part of the prediction was too strong: the bound grows by 64 % from 0 to $10^6$ s)
up to $10^6$ s, while the same sum built with Part 1's absolute-instant lag is wrong by about 1 rad of phase at
$10^6$ s. Two opposite reflections at the same range cancel down to rounding ($|z|\sim10^{-16}$ W$^{1/2}$/m) and
the bound says that nothing about the *relative* accuracy of such a small $|z|$ can be claimed. The 600 instants
of review 3.3 S-01 at $10^4$ s (first float after each crossing $b+\tau$) are all flagged; random instants almost
never are. The reference is exact rational arithmetic.
""")

code(r"""
w_s = T_saw.waveform
def psi_exact(t_, R_):
    # exact delay phase of the sawtooth inside a ramp (both instants in the same ramp), reduced modulo 2 pi
    tq = Fr(t_); Tr = Fr(w_s.T_rep); n_ = math.floor(tq/Tr); x_ = tq - n_*Tr
    tau_ = 2*Fr(R_)/Fr(tg.C0); S_ = Fr(w_s.cfg.B)/Fr(w_s.cfg.Tc)
    assert x_ > tau_
    cyc = Fr(w_s.cfg.f0)*tau_ + S_*x_*tau_ - S_*tau_**2/2
    return 2*np.pi*float(cyc - math.floor(cyc))
three_s = [(P_(1.5), 1.0), (P_(1.62, 0.7*np.exp(1j)), 2.0), (P_(2.31, 0.4*np.exp(-2j)), 0.5)]
s17 = mt.StationaryScene(chain, three_s); A17 = np.sum(s17.amplitudes)
e31 = [tg.Echo(T_saw, p_) for p_, _ in s17.targets]
offs = (0.0, 1.0, 1e2, 1e4, 1e5, 1e6); rows17 = []
for t0_ in offs:
    t0_ = math.floor(t0_/w_s.T_rep)*w_s.T_rep
    en = eo = bb = 0.0
    for x_ in (0.0031, 0.0123):
        t_ = t0_ + x_
        z_ex = sum(a_*np.exp(-1j*(psi_exact(t_, p_.range_m) - np.angle(p_.reflection))) for a_, (p_, _) in zip(s17.amplitudes, s17.targets))
        z_old = sum(a_*np.exp(-1j*float(e_.phase_lag(t_))) for a_, e_ in zip(s17.amplitudes, e31))
        en, eo, bb = max(en, abs(complex(s17.phasor(t_)) - z_ex)), max(eo, abs(z_old - z_ex)), max(bb, float(s17.error_bound(t_)))
    rows17.append((t0_, en/A17, bb/A17, eo/A17))
fig, ax = plt.subplots(figsize=(7, 4))
tt17 = np.array([max(r_[0], 1e-3) for r_ in rows17])
ax.loglog(tt17, [max(r_[1], 1e-18) for r_ in rows17], 'C0o-', label='scene (stable lags): error')
ax.loglog(tt17, [r_[2] for r_ in rows17], 'C0--', label='scene: returned error bound')
ax.loglog(tt17, [max(r_[3], 1e-18) for r_ in rows17], 'C3s-', label="sum built with Part 1's absolute-instant lag")
ax.set(xlabel='absolute time t [s] (t = 0 drawn at 1 ms)', ylabel=r'$|z - z_{exact}|/\sum a_i$ [-]', title='Q17: three targets, EXAMPLE sawtooth'); ax.legend(fontsize=8); plt.show()
for r_ in rows17: print(f't0 = {r_[0]:<10.6g} s: scene error {r_[1]:.2e}, bound {r_[2]:.2e}; absolute-instant route {r_[3]:.2e}  (relative to sum a_i)')
canc = mt.StationaryScene(chain, [(P_(R_ref, 0.6j), 1.0), (P_(R_ref, -0.6j), 1.0)])
for t0_ in (0.0, 1e4, 1e6):
    t_ = math.floor(t0_/w_s.T_rep)*w_s.T_rep + 0.0123
    print(f'opposite reflections, t = {t_:<12.6g} s: |z| = {abs(complex(canc.phasor(t_))):.2e}, bound = {float(canc.error_bound(t_)):.2e}, a_i = {canc.amplitudes[0]:.2e} W^0.5/m')
one_s = mt.StationaryScene(chain, [(P_(R_ref), 1.0)]); tau_q = 2*Fr(R_ref)/Fr(tg.C0); n0_ = math.floor(Fr(1e4)/Fr(w_s.T_rep))
def first_after(q_):
    t_ = float(q_)
    while Fr(t_) <= q_: t_ = float(np.nextafter(t_, np.inf))
    return t_
ts01 = np.array([first_after((n0_ + m_)*Fr(w_s.T_rep) + tau_q) for m_ in range(600)])
flag01 = one_s.uncertain(ts01)
rng17 = np.random.default_rng(17); tr17 = 1e4 + 0.0004 + 0.0192*rng17.random(100000)
flag_r = s17.uncertain(tr17)
print(f'review 3.3 S-01 instants at 1e4 s: {int(flag01.sum())} of 600 flagged; 100000 random instants in a ramp at 1e4 s: {int(flag_r.sum())} flagged')
""")

md(r"""
**Reading.**
* The scene's error stays near $10^{-8}$ of $\sum a_i$ and inside its bound (dashed) at every offset; the sum
  built from absolute instants grows with $|t|$ and reaches an error of 0.77 $\sum a_i$ at $10^6$ s: the
  superposition does **not** reintroduce the loss of review 3.3 S-02, because no absolute phase is used.
* Opposite reflections leave $|z|$ at the level of rounding, nine orders of magnitude below the bound: the value
  is "zero within $10^{-7}$ of $a_i$", not "exactly $4\times10^{-16}$".
* All 600 S-01 instants are flagged; random instants inside a ramp are not.
* **Interpretation.** Interference is computed from phase *differences* that are accurate; deep nulls are
  accurate in absolute terms only.
* **Limits.** (1) S-01 and S-02 of increment 3.3 are **not fixed**: they are avoided (S-02) or masked (S-01).
  (2) Masked instants are excluded, not repaired. (3) The bound holds outside the mask; it was tested against
  exact rationals, not proved for every float. (4) While building the tests one more uncertain case was found:
  with the sawtooth 'reset' convention, instants about 5×10⁻¹⁷ s before $b+\tau$ give the lag of the wrong side
  even at small $t$ (the generator moves the delayed instant onto the boundary); the mask covers it.
""")

md(r"""
## 30. Valid domain of Part 4 (documented)

| Quantity | Accepted | Why |
|---|---|---|
| targets | $N\ge0$ stationary `PointTarget`s with $\sigma_{ref}\ge0$, $R>0$; duplicates allowed | moving targets: Part 5 (`MovingScene`); refused here |
| propagation | one $c$ for the whole scene; free space; same direction for all targets | the model has no angles, media or multipath |
| instants | as Part 3; **NaN where `uncertain`** (local time or delayed local time within $2(16\varepsilon\max(|t|,T_{rep}+\tau_{max})+\varepsilon|t|)$ of a boundary) | review 3.3 S-01, S-03, S-05 and section 29 (4) |
| $z$, $Q_{coh}$, interference | absolute error $\le$ `error_bound` | relative accuracy NOT guaranteed near a null |
| $Q_{coh}$ as a mean square | not for $b+\tau_{min}\le t<b+\tau_{max}$ after a frequency jump at $b$ | $|z|$ changes at about the jump there |
| range | a live target so far that $x-\tau$ exceeds the Stage 1 time limit makes every chirp/SFCW call raise `ValueError` (loud, not silent; CW unaffected) | Stage 1 domain |
| phase offsets | any finite `phi0` and TX insertion phase; they cancel in $z$ and are included in the bound ($4\varepsilon(|\phi_0|+|\theta|)$) | review 3.4 T-01 |
| physical validity | far field, no shadowing, multiple bounce, multipath: **not checked** | the model cannot check them |
""")

code(r"""
checks4 = []
def chk4(name, ok, detail): checks4.append((name, 'PASS' if ok else 'FAIL', detail))
chk4('empty scene: z = 0, Q = 0', complex(empty.phasor(0.0031)) == 0 and float(empty.coherent_power_density(0.0031)) == 0, 'K1')
re1 = rq.RadarEquation(chain, P_(R_ref, 0.5j), 1.0); sc1 = mt.StationaryScene(chain, [(P_(R_ref, 0.5j), 1.0)]); tq4 = np.array([0.0031, 0.0123])
chk4('one target: |z|^2/2 = Part 2 Q_b; lag = Part 3 phase_lag at v = 0', np.max(np.abs(sc1.coherent_power_density(tq4)/re1.power_density_at_radar - 1)) < 64*EPS
     and np.array_equal(sc1.phase_lags(tq4)[0], mv.MovingEcho(chain, mv.MovingPointTarget(R_ref, 0.0, 0.5j)).phase_lag(tq4)), 'K2')
chk4('equal amplitudes: max 2, period lambda/2, null at lambda/4', abs(ratio_eq.max() - 2) < 1e-9 and abs(ratio_eq[0] - ratio_eq[200]) < 1e-9 and ratio_eq[100] < 1e-12, 'K7')
chk4('a2 = a1/2: between 0.2 and 1.8 of the incoherent sum', abs(ratio_un.max() - 1.8) < 1e-9 and abs(ratio_un.min() - 0.2) < 1e-9, 'K6')
chk4('mean over equally spaced reflection phases = incoherent sum', abs(np.mean(q_ens)/Qinc_ens - 1) < 1e-12, 'K6')
chk4('apparent cross section from z = Richards (2.51)', abs(zeta2/zeta2_R - 1) < 1e-9 and abs(z3) <= np.sum(a3), 'K7')
chk4('chirp: interference turns at S dtau (16.845, 50.535, 168.450 Hz); ramp mean = closed form', all(abs(S_lab*2*d_/tg.C0 - f_) < 1e-3 for d_, f_ in ((0.1, 16.845), (0.3, 50.535), (1.0, 168.450)))
     and np.max(np.abs(mean_mod - mean_ana)) < 1e-3, 'K8')
chk4('scene within its bound up to 1e6 s; bound < 3e-6 sum a; absolute-instant route > 1e-2 at 1e6 s', all(r_[1] <= r_[2] < 3e-6 for r_ in rows17) and rows17[-1][3] > 1e-2, 'K9')
chk4('opposite reflections: |z| within the bound', all(abs(complex(canc.phasor(math.floor(t0_/w_s.T_rep)*w_s.T_rep + 0.0123))) <= float(canc.error_bound(math.floor(t0_/w_s.T_rep)*w_s.T_rep + 0.0123)) for t0_ in (0.0, 1e4, 1e6)), 'K5')
chk4('review 3.3 S-01 instants all flagged; random instants not', bool(np.all(flag01)) and int(flag_r.sum()) == 0, 'K10')
refused4 = 0
for bad in (lambda: mt.StationaryScene(chain, [(mv.MovingPointTarget(R_ref, 0.5), 1.0)]), lambda: mt.StationaryScene(chain, [P_(R_ref)]), lambda: mt.StationaryScene(T_saw, [])):
    try: bad()
    except TypeError: refused4 += 1
chk4('moving target, non-pair entry, non-chain source refused (TypeError)', refused4 == 3, 'K13')
for c_ in checks4: print(f'[{c_[1]}] {c_[0]}  ({c_[2]})')
print('ALL PASS' if all(c_[1] == 'PASS' for c_ in checks4) else 'SOME CHECKS FAILED')
""")

md(r"""
## 31. Verification summary and limitations of Part 4 (SYNTHETIC)

The checks above repeat, inside the notebook, the main claims tested in `tests/test_nb_b2_multi_target.py` (exact
rational oracles, closed forms, Richards (2.51)). Record, including the prediction that failed at the first run
and the mutation results: `docs/reviews/3.4_multi_target_validation.md`. Numerical consistency of a model, not a
measurement.

* **Stationary targets only.** Several moving targets: Part 5 (increment 3.5).
* **Superposition of fields, single scattering.** Every target is illuminated as if alone: no shadowing, no
  multiple bounce between targets, no multipath (Richards §2.7.6, PDF p. 166–167, lists these as the ways the
  simple picture fails).
* **One direction.** No angles: where the power of a destructive combination goes, and the aspect dependence of
  the RCS of several scatterers (Richards Fig. 2.6), are outside the model.
* **A comparison quantity, not reception.** $z$ and $Q_{coh}$ describe the wave arriving at the aperture plane.
  No receive antenna, voltage, noise, mixer, IF, spectrum or detection. $c/(2B)$ appears, but no statement about
  separating targets is made.
* **Numerics.** Built from stable lags only (S-02 avoided); uncertain instants masked (S-01 not fixed); absolute
  error bound, no relative accuracy near nulls.
* **EXAMPLE values.** No range, cross section or reflection here describes the laboratory, a person or a
  breathing chest wall.

**Study (Richards, 2nd ed.):** PDF p. 95 (coherent vs noncoherent addition); §2.2.5, eq. (2.49)–(2.51) and
Fig. 2.6–2.9 (PDF p. 107–111): echoes of several scatterers and the composite RCS; §2.7.6 (PDF p. 166–167):
superposition of fields, multipath and multiple bounce.
""")


md(r"""
---
# Part 5 — Several moving targets: coherent superposition (increment 3.5)

## 32. Model, units and what changes when the targets move

Every target $i$ moves at its own constant radial velocity $v_i$ ($v>0$ receding, Part 3):
$R_i(t)=R_{ref,i}+v_i(t-t_{ref,i})$. At one **reception instant** $t$, each echo is the one of Part 3 for that
target alone, and the echoes add as in Part 4, **every term at the same reception instant**:

$$z(t)=\sum_i a_i(t)\,e^{-jL_i(t)}\ \ [\mathrm{W^{1/2}/m}],\qquad Q_{coh}(t)=|z(t)|^2/2,\qquad Q_{inc}(t)=\sum_iQ_{b,i}(t).$$

* $\tau_i(t)$ is the retarded (round-trip) delay of the wave received at $t$; for the exact model
  $\tau_i=2R_i(t)/(c+v_i)$ (Part 3, section 18). One delay model is used for the whole scene.
* $a_i(t)=\sqrt{2Q_{b,i}}$ uses the Part 2 formula at the **range of reflection** $R_{refl}=c\tau_i/2$ (= $R(t)c/(c+v)$
  for the `exact` model; the other models use their own $c\tau/2$), so it changes
  slowly in time. The Doppler amplitude factor is not applied (zeroth order in $v/c$, as in Part 3).
* $L_i(t)=\psi_i(t)-\arg\Gamma_i$ is the Part 3 phase lag (repetition-local, stable at large times).
  $|\Gamma_i|$ enters only $a_i$ and $\arg\Gamma_i$ only $L_i$: no double counting.
* **How fast the pattern changes.** The pair $(i,k)$ turns at $2\pi(\mathrm{off}_i-\mathrm{off}_k)$, where
  $\mathrm{off}$ is the Part 3 frequency offset (TX frequency minus echo frequency at the same instant). For a chirp
  it has a **delay part** (sweep rate × delay difference, $S\Delta\tau$, already present for stationary targets,
  Part 4) and a **Doppler part** (true frequency shift by the motion). For CW only the Doppler part exists.
* **Numerics.** As in Part 4, but the mask must follow delays that change with time: an instant is flagged when the
  local time or a delayed local time $x-\tau_i(t)$ is within $m(t)+2\delta\tau_i(t)$ of a segment boundary, where
  $\delta\tau_i$ bounds the rounding of $\tau_i(t)$ itself. The bound adds the rounding of $R_i(t)$.
* **What $z$ is NOT** (as in Part 4): not a voltage, not an IF or beat signal, not a range-Doppler map, not a
  detection. Nothing here says whether two targets can be **separated** or a velocity **measured**.
""")

code(r"""
from fmcwsim import moving_scene as ms
MP_ = mv.MovingPointTarget
lam5 = tg.C0 / cw_chain.waveform.f0
fD5 = lambda v_, f_: -2*v_/(tg.C0 + v_)*f_                                     # Part 3 exact Doppler shift [Hz]
print(f'lambda = {lam5*100:.5f} cm; Doppler shift at 2.1475 GHz: v = +0.5 m/s -> {fD5(0.5, cw_chain.waveform.f0):.6f} Hz, '
      f'v = -0.5 m/s -> {fD5(-0.5, cw_chain.waveform.f0):+.6f} Hz')
""")

md(r"""
## 33. Q18 — CW: what does motion do to the combination of two echoes?

**Prediction (J6, J7).** CW 2.1475 GHz, two targets of equal $\sigma$, 1.5 m and $1.5\ \mathrm{m}+\lambda/12$
(relative phase $\pi/3$ at the start, so the cross term is not zero; review 3.5 Q-04: $\lambda/8$ would put the echoes in
quadrature and hide the relative phase):
* (a) both stationary: $Q_{coh}$ is constant (Part 4);
* (b) both at +0.5 m/s: $L_1-L_2=4\pi f_0(R_1-R_2)/(c+v)-\Delta\arg\Gamma$ is **constant**: no beat, although each
  echo is Doppler shifted by −7.163289 Hz. $Q_{coh}/Q_{inc}$ changes only through the slow change of $a_2/a_1$;
* (c) +0.5 and −0.5 m/s: the two Doppler shifts differ, so the cross term beats at
  $|f_{D,1}-f_{D,2}|$ = 14.326578 Hz (period 69.80 ms): $Q_{coh}$ swings between $(a_1-a_2)^2/2$ and
  $(a_1+a_2)^2/2$ of the instantaneous amplitudes.
""")

code(r"""
t18 = np.linspace(0.0, 0.5, 20001)
pair = {'(a) both stationary': (0.0, 0.0), '(b) both +0.5 m/s': (0.5, 0.5), '(c) +0.5 and -0.5 m/s': (0.5, -0.5)}
sc18 = {k_: ms.MovingScene(cw_chain, [(MP_(1.5, v1_), 1.0), (MP_(1.5 + lam5/12, v2_), 1.0)]) for k_, (v1_, v2_) in pair.items()}
r18 = {k_: s_.coherent_power_density(t18)/s_.incoherent_power_density(t18) for k_, s_ in sc18.items()}
fig, axs = plt.subplots(1, 2, figsize=(13, 4))
for (k_, r_), c_ in zip(r18.items(), ('C0', 'C1', 'C2')):
    axs[0].plot(t18*1e3, r_, c_, lw=1, label=k_)
axs[0].axhline(1.0, color='k', lw=0.8, ls='--')
axs[0].set(xlabel='reception instant t [ms]', ylabel=r'$Q_{coh}(t)/Q_{inc}(t)$ [-]', title='Q18: two targets, CW 2.1475 GHz (EXAMPLE)'); axs[0].legend(fontsize=8)
sc_c = sc18['(c) +0.5 and -0.5 m/s']; A18 = sc_c.amplitudes(t18)
axs[1].plot(t18*1e3, sc_c.coherent_power_density(t18), 'C2', lw=0.8, label=r'$Q_{coh}(t)$, case (c)')
axs[1].plot(t18*1e3, (A18[0] + A18[1])**2/2, 'k--', lw=0.8, label=r'$(a_1+a_2)^2/2$')
axs[1].plot(t18*1e3, (A18[0] - A18[1])**2/2, 'k:', lw=0.8, label=r'$(a_1-a_2)^2/2$')
axs[1].set(xlabel='reception instant t [ms]', ylabel=r'power density [W/m$^2$]', title='Q18c: beat inside the changing envelopes'); axs[1].legend(fontsize=8)
fig.tight_layout(); plt.show()
it18 = sc_c.interference_term(t18)
zc18 = t18[:-1][np.sign(it18[:-1]) != np.sign(it18[1:])]                      # sign changes of the cross term
beat18 = 1/(2*np.mean(np.diff(zc18)))
Lb = sc18['(b) both +0.5 m/s'].phase_lags(t18)
print(f'(c) beat from the zero crossings of the cross term: {beat18:.6f} Hz (prediction 14.326578 Hz; {len(zc18)} crossings in 0.5 s)')
print(f'(b) L1 - L2 over 0.5 s: peak-to-peak {np.ptp(Lb[0] - Lb[1]):.2e} rad (no beat); L1 itself turns by {(Lb[0][-1] - Lb[0][0])/(2*np.pi):.6f} cycles')
print(f'(a) and (b): Q_coh/Q_inc spans {np.ptp(r18["(a) both stationary"]):.2e} and {np.ptp(r18["(b) both +0.5 m/s"]):.2e}')
""")

md(r"""
**Reading.**
* Left: stationary or co-moving targets give a constant ratio (blue, orange): the relative phase does not change,
  so nothing beats. Opposite velocities (green) make the combination swing between near cancellation and nearly
  twice the incoherent sum, 7.16 times in 0.5 s.
* Right: the swing follows the instantaneous envelopes $(a_1\pm a_2)^2/2$, which drift slowly because the ranges
  change (one target recedes and its echo weakens; the other approaches).
* **Interpretation.** A beat in the combination needs a **difference** of Doppler shifts; a common Doppler shift
  turns both phasors together and is invisible in $|z|$. The beat here is the difference of two true Doppler
  shifts (CW has no delay part).
* **Limits.** EXAMPLE velocities and ranges. The zero crossings are counted on a 25 µs grid. This is the wave at the
  aperture plane, not a received or demodulated signal: whether a receiver can extract this beat is a later-stage
  question.
""")

md(r"""
## 34. Q19 — What do the phasors do: rotation (Doppler) versus length (range)?

**Prediction (J7, J18).** Case (c) of section 33. Each phasor $a_ie^{-jL_i}$ **rotates** at its Doppler shift:
$L_1$ grows by $2\pi\cdot$7.163289 rad/s (receding), $L_2$ falls at the same rate (approaching). Its **length**
$a_i\propto R_{refl,i}^{-2}$ changes slowly: over 0.5 s $a_1$ falls to $(1.5/1.75)^2$ ≈ 0.735 of its start and
$a_2$ grows by about 1.43. A 1 µm range change turns $L$ by $4\pi f_0\cdot10^{-6}/(c+v)$ = 9.0017×10⁻⁵ rad.
""")

code(r"""
t19 = np.linspace(0.0, 0.5, 2001)
L19, A19 = sc_c.phase_lags(t19), sc_c.amplitudes(t19)
fig, axs = plt.subplots(1, 2, figsize=(13, 4.6))
k19 = t19 <= 0.07
for i_ in range(2):
    zz = A19[i_]*np.exp(-1j*L19[i_])
    axs[0].plot(zz[k19].real, zz[k19].imag, f'C{i_}', lw=1.5, label=f'target {i_+1} ({"+" if i_ == 0 else "-"}0.5 m/s), 0-70 ms')
    axs[0].plot(zz[0].real, zz[0].imag, f'C{i_}o')
z19 = np.sum(A19*np.exp(-1j*L19), axis=0)
axs[0].plot(z19[k19].real, z19[k19].imag, 'k', lw=0.8, label='sum z')
lim = 1.05*np.max(np.sum(A19, axis=0)); axs[0].set(xlim=(-lim, lim), ylim=(-lim, lim), aspect='equal', xlabel=r'Re [W$^{1/2}$/m]', ylabel=r'Im [W$^{1/2}$/m]', title='Q19a: phasors over one beat period (dots: t = 0)')
axs[0].legend(fontsize=7, loc='lower left')
axs[1].plot(t19*1e3, A19[0]/A19[0][0], 'C0', label=r'$a_1(t)/a_1(0)$ (receding)')
axs[1].plot(t19*1e3, A19[1]/A19[1][0], 'C1', label=r'$a_2(t)/a_2(0)$ (approaching)')
axs[1].set(xlabel='reception instant t [ms]', ylabel='relative amplitude [-]', title='Q19b: lengths change slowly'); axs[1].legend(fontsize=8)
fig.tight_layout(); plt.show()
rate19 = [(np.unwrap(L19[i_])[-1] - np.unwrap(L19[i_])[0])/(t19[-1] - t19[0])/(2*np.pi) for i_ in range(2)]
print(f'rotation rates dL/dt / 2 pi: {rate19[0]:+.6f} Hz and {rate19[1]:+.6f} Hz (prediction +-7.163289 Hz)')
print(f'amplitude after 0.5 s: a1 x {A19[0][-1]/A19[0][0]:.4f}, a2 x {A19[1][-1]/A19[1][0]:.4f}')
um = ms.MovingScene(cw_chain, [(MP_(1.5 + 1e-6, 0.5), 1.0), (MP_(1.5 + lam5/12, -0.5), 1.0)])
dL19 = float(um.phase_lags(0.0031)[0] - sc_c.phase_lags(0.0031)[0])
print(f'1 um farther: L1 changes by {dL19:.4e} rad (prediction 9.0017e-05 rad); L2 unchanged: {um.phase_lags(0.0031)[1] == sc_c.phase_lags(0.0031)[1]}')
""")

md(r"""
**Reading.**
* Left: the two phasors turn in opposite directions; their sum (black) traces the beat. In 70 ms each turns about
  half a cycle, so they meet once head-on (maximum) and once opposite (near cancellation).
* Right: the lengths change by tens of percent in 0.5 s while the phases turn 3.6 cycles: the beat is a phase
  effect; the amplitude change is the slow $1/R^2$ law of Part 2.
* **Interpretation.** Doppler is a rotation rate of the phasor ($4\pi/\lambda$ rad per metre of range: 0.09 rad per
  millimetre); a micrometre still turns it by about 10⁻⁴ rad, and the stable lag resolves that.
* **Limits.** Constant velocities; no acceleration or vibration. The "phasor" is the comparison quantity of this
  notebook, not a measured I/Q signal (no receiver; Stage 4 onward).
""")

md(r"""
## 35. Q20 — With a chirp, which part of the interference rate is delay and which is Doppler?

**Prediction (J8).** EXAMPLE sawtooth ($S$ = 2.525×10¹⁰ Hz/s), targets at 1.5 m (+0.5 m/s) and 1.8 m (−0.5 m/s),
$t_{ref}=0$. At $x$ = 10 ms of the first ramp the offsets are $\mathrm{off}_1$ = 261.5226 Hz and
$\mathrm{off}_2$ = 294.3620 Hz; the cross term turns at their difference, **32.8394 Hz**, inside the ramp.
* Delay part: $S\Delta\tau$ with the ranges **at that instant** (0.29 m apart): about 48.85 Hz.
* Doppler part: the difference of the two Doppler shifts at the frequency of the delayed instant: about −16.01 Hz.
* **From ramp to ramp** at the same local time $x$ (slow time), the delay part does not accumulate. The relative phase
  advances at about the Doppler difference, $f(x-\tau)\,|d(\tau_1-\tau_2)/dt|$ ≈ 16.01 Hz, sampled once per ramp
  (50 Hz).
* The delay part itself drifts slowly, by $S\cdot2\Delta v/c$ = 168.45 Hz/s, because the range difference changes.
""")

code(r"""
two_st = ms.MovingScene(chain, [(MP_(1.5, 0.0), 1.0), (MP_(1.8, 0.0), 1.0)])
two_mv = ms.MovingScene(chain, [(MP_(1.5, 0.5), 1.0), (MP_(1.8, -0.5), 1.0)])
x20 = np.linspace(1e-4, 0.02 - 1e-4, 4001)
off20 = [float(e_.frequency_offset(0.01)) for e_ in two_mv.echoes]
tau20 = two_mv.delays(0.01); Sx = S_lab
delay_part = Sx*(tau20[1] - tau20[0])
f_then = [w_s.cfg.f0 + Sx*(0.01 - t_) for t_ in tau20]
dopp_part = (fD5(0.5, f_then[0]) - fD5(-0.5, f_then[1]))
n20 = np.arange(100); xs_ = 0.01
L_slow = two_mv.phase_lags(n20*w_s.T_rep + xs_)
dL_slow = np.unwrap(L_slow[0] - L_slow[1])
rate_slow = (dL_slow[-1] - dL_slow[0])/((n20[-1] - n20[0])*w_s.T_rep)/(2*np.pi)
dtau_dt = 2*0.5/(tg.C0 + 0.5) + 2*0.5/(tg.C0 - 0.5)
rate_slow_pred = (w_s.cfg.f0 + Sx*(xs_ - np.mean(tau20)))*dtau_dt
fig, axs = plt.subplots(1, 2, figsize=(13, 4))
for s_, c_, lab_ in ((two_st, 'C0', 'stationary 1.5 m, 1.8 m'), (two_mv, 'C3', '1.5 m +0.5 m/s, 1.8 m -0.5 m/s')):
    a_ = s_.amplitudes(x20)
    axs[0].plot(x20*1e3, s_.interference_term(x20)/(a_[0]*a_[1]), c_, lw=1, label=lab_)
axs[0].set(xlabel='t = x (first ramp) [ms]', ylabel=r'$\cos(L_1-L_2)$ [-]', title='Q20a: inside one ramp (fast time)'); axs[0].legend(fontsize=8)
L_slow0 = two_st.phase_lags(n20*w_s.T_rep + xs_)
axs[1].plot(n20, np.cos(L_slow0[0] - L_slow0[1]), 'C0o-', ms=3, lw=0.8, label='stationary')
axs[1].plot(n20, np.cos(L_slow[0] - L_slow[1]), 'C3o-', ms=3, lw=0.8, label='moving')
axs[1].set(xlabel='ramp number n (x = 10 ms in each ramp)', ylabel=r'$\cos(L_1-L_2)$ [-]', title='Q20b: same local time, ramp after ramp (slow time)'); axs[1].legend(fontsize=8)
fig.tight_layout(); plt.show()
print(f'offsets at x = 10 ms: off1 = {off20[0]:.6f} Hz, off2 = {off20[1]:.6f} Hz; difference {off20[0] - off20[1]:+.6f} Hz')
print(f'  off2 - off1 = delay part S (tau2 - tau1) {delay_part:+.6f} Hz + Doppler part {dopp_part:+.6f} Hz = {delay_part + dopp_part:+.6f} Hz')
print(f'slow time (once per ramp at x = 10 ms): relative phase advances at {rate_slow:+.6f} Hz (closed form {rate_slow_pred:.6f} Hz in magnitude)')
print(f'drift of the delay part: S * 2 dv / c = {Sx*2*1.0/tg.C0:.4f} Hz/s')
""")

md(r"""
**Reading.**
* Left: inside one ramp the stationary pair turns at $S\Delta\tau$ = 50.5 Hz (Part 4). The moving pair turns at
  32.8 Hz: the delay part (48.85 Hz, slightly less because the targets are 0.29 m apart at 10 ms) minus a Doppler
  part of 16.0 Hz.
* Right: sampled at the same local time in every ramp, the stationary pair does not change. The moving pair turns at
  about 16 Hz, i.e. 0.32 cycle per ramp: from ramp to ramp only the change of the delays shows, which is the
  Doppler part.
* **Interpretation.** With a chirp, "the pattern changes" has two causes: the range difference (through the sweep
  rate) and the velocity difference (Doppler). Slow time (ramp to ramp) isolates the Doppler part; fast time
  (inside a ramp) shows their sum.
  * This is the root of what range-Doppler processing will later exploit. **No range-Doppler map, mixer or detection
    is built here**: this is the wave at the aperture plane, compared with the transmitted phase.
* **Limits.** EXAMPLE values, constant velocities. The split into "delay" and "Doppler" parts is exact only as a sum
  (the shift is evaluated at the frequency of the delayed instant). Over 2 s the targets move ±1 m; the amplitudes
  change accordingly. Slow-time sampling at 50 Hz aliases Doppler differences above 25 Hz (not the case here).
""")

md(r"""
## 36. Q21 — Is the superposition of moving echoes numerically safe?

**Prediction (J9, J10, J11).** Three EXAMPLE moving targets on the sawtooth, $t_{ref}=t_0$:
* $|z-z_{exact}|$ stays within the returned bound up to $10^6$ s. Here $z_{exact}$ uses the exact rational phase
  and the module's amplitudes, so it tests the phase.
* The bound is about $10^{-6}\sum a_i$ or less.
* A lag built from two absolute phases (TX phase minus echo phase) is wrong by more than $10^{-3}$ rad at $10^5$ s.
* The first float after each exact moving-echo crossing
  $t^*=[nT+b+2(R_{ref}-vt_{ref})/(c+v)]\,(c+v)/(c-v)$ at $10^4$ s is flagged (300 of 300).
* Random instants are almost never flagged: the expected count is about 10⁵ × (mask width / ramp) ≪ 1.
""")

code(r"""
def L_exact5(p_, t_):
    # exact repetition-local delay phase of the sawtooth for a moving target ('exact' delay), both instants in one ramp
    tq = Fr(t_); Tr = Fr(w_s.T_rep); n_ = math.floor(tq/Tr); x_ = tq - n_*Tr
    v_ = Fr(p_.velocity_mps); tau_ = 2*(Fr(p_.range_ref_m) + v_*(tq - Fr(p_.t_ref_s)))/(Fr(tg.C0) + v_)
    S_ = Fr(w_s.cfg.B)/Fr(w_s.cfg.Tc)
    assert x_ > tau_
    cyc = Fr(w_s.cfg.f0)*tau_ + S_*x_*tau_ - S_*tau_**2/2
    return 2*np.pi*float(cyc - math.floor(cyc)) - np.angle(p_.reflection)
rows21 = []
for t0_ in (0.0, 1.0, 1e2, 1e4, 1e5, 1e6):
    t0_ = math.floor(t0_/w_s.T_rep)*w_s.T_rep
    tg21 = [(MP_(1.5, 0.5, 1.0, t0_), 1.0), (MP_(1.62, -0.3, 0.7*np.exp(1j), t0_), 2.0), (MP_(2.31, 0.0, 0.4*np.exp(-2j), t0_), 0.5)]
    s21 = ms.MovingScene(chain, tg21); e21 = [mv.MovingEcho(chain, p_) for p_, _ in s21.targets]
    en = eo = bb = 0.0
    for x_ in (0.0031, 0.0123):
        t_ = t0_ + x_; a_ = s21.amplitudes(t_)
        z_ex = sum(a_[i_]*np.exp(-1j*L_exact5(p_, t_)) for i_, (p_, _) in enumerate(s21.targets))
        lag_abs = [float(chain.transmitter.phase(t_) - e_.phase(t_)) for e_ in e21]          # = psi - arg Gamma (Part 3)
        z_abs = sum(a_[i_]*np.exp(-1j*lag_abs[i_]) for i_ in range(3))
        en, eo, bb = max(en, abs(complex(s21.phasor(t_)) - z_ex)), max(eo, abs(z_abs - z_ex)), max(bb, float(s21.error_bound(t_)))
    rows21.append((t0_, en/np.sum(a_), bb/np.sum(a_), eo/np.sum(a_)))
fig, ax = plt.subplots(figsize=(7, 4))
tt21 = np.array([max(r_[0], 1e-3) for r_ in rows21])
ax.loglog(tt21, [max(r_[1], 1e-18) for r_ in rows21], 'C0o-', label='scene (stable lags): error')
ax.loglog(tt21, [r_[2] for r_ in rows21], 'C0--', label='scene: returned error bound')
ax.loglog(tt21, [max(r_[3], 1e-18) for r_ in rows21], 'C3s-', label='lags from two absolute phases')
ax.set(xlabel='absolute time t [s] (t = 0 drawn at 1 ms)', ylabel=r'$|z - z_{exact}|/\sum a_i$ [-]', title='Q21: three moving targets, EXAMPLE sawtooth'); ax.legend(fontsize=8); plt.show()
for r_ in rows21: print(f't0 = {r_[0]:<10.6g} s: scene error {r_[1]:.2e}, bound {r_[2]:.2e}; absolute-phase route {r_[3]:.2e}  (relative to sum a_i)')
p21 = MP_(1.5, 0.5, 1.0, 1e4); s21m = ms.MovingScene(chain, [(p21, 1.0)])
Tq, cq = Fr(w_s.T_rep), Fr(tg.C0); vq, Rq, trq = Fr(0.5), Fr(1.5), Fr(1e4); n0_ = math.floor(Fr(1e4)/Tq)
tstar = [((n0_ + m_)*Tq + 2*(Rq - vq*trq)/(cq + vq))*(cq + vq)/(cq - vq) for m_ in range(300)]
ts21 = np.array([first_after(q_) for q_ in tstar])
flag21 = s21m.uncertain(ts21)
rng21 = np.random.default_rng(21); tr21 = 1e4 + 0.0004 + 0.0192*rng21.random(100000)
flag21r = s21m.uncertain(tr21)
print(f'moving-echo crossings at 1e4 s: {int(flag21.sum())} of 300 flagged; 100000 random instants: {int(flag21r.sum())} flagged')
""")

md(r"""
**Reading.**
* The scene's error stays far below its bound at every offset. The route through two absolute phases (red) grows
  with $|t|$. Motion does not reintroduce the precision loss of review 3.3 S-02, because only the stable lags are
  used.
* Every exact moving-echo crossing is flagged; random instants are not.
* **Interpretation.** Masking **refuses** a value near a boundary; it does not repair it.
  * The record (`docs/reviews/3.5_multi_moving_target_validation.md` §6.3) shows that, at such masked instants, the
    unmasked value is wrong by more than the bound: 487 instants in the study, on the EXAMPLE waveforms too.
  * The mask is therefore needed, not decorative.
* **Limits.**
  * S-01 (local-time rounding near boundaries) and the echo snap zone are open and masked; S-02 is avoided.
  * The bound is absolute and tested, not proved; near a null there is no relative accuracy.
  * The exact reference here tests the phase only (amplitudes from the module); the test suite also checks the
    amplitudes exactly.
""")

md(r"""
## 37. Valid domain of Part 5 (documented)

| Quantity | Accepted | Why |
|---|---|---|
| targets | $N\ge0$ pairs (`MovingPointTarget` or `PointTarget`, $\sigma_{ref}\ge0$); a `PointTarget` is read as $v=0$, $t_{ref}=0$ | Parts 1–4 |
| motion | constant radial velocity per target, $\lvert v\rvert<c$; $R_i(t)>0$ at every instant used (else `ValueError`: the target has reached the radar) | Part 3 |
| delay model | one of `exact`, `first_order`, `stop_and_hop` for the whole scene; `stop_and_hop` not for CW | Part 3 |
| instants | NaN where `uncertain`: local time within $m(t)$, or delayed local time within $m(t)+2\delta\tau_i(t)$, of a boundary | record §4.2 |
| $z$, $Q_{coh}$, interference | absolute error $\le$ `error_bound` (includes the rounding of $R_i(t)$ and of the phase offsets) | relative accuracy NOT guaranteed near a null |
| SFCW `coherent`, echo still in the previous step (a fraction $\tau/T_{step}$ of each dwell) | the bound grows as $8\varepsilon\,2\pi B|t|$: no useful accuracy beyond about $10^5$ s (bound > 2 $\sum a$ from about $3\times10^5$ s) | review 3.5 Q-02 |
| amplitudes | Part 2 at the range of reflection; zeroth order in $v/c$ | Part 3 (S-10) |
| keyword use | `exclude_uncertain` must be given by name; `phi0` follows the Stage 1 rules | review 3.4 V-02, V-03 |
| physical validity | far field, shadowing, multiple bounce, multipath: **not checked** | the model cannot check them |
""")

code(r"""
checks5 = []
def chk5(name, ok, detail): checks5.append((name, 'PASS' if ok else 'FAIL', detail))
st34 = mt.StationaryScene(chain, three_s); st35 = ms.MovingScene(chain, three_s); tq5 = np.array([0.0031, 0.0123])
chk5('v = 0 limit: lags equal Part 4 bitwise; z within 16 eps sum a', np.array_equal(st35.phase_lags(tq5), st34.phase_lags(tq5))
     and np.max(np.abs(st35.phasor(tq5) - st34.phasor(tq5))) <= 16*EPS*np.sum(st34.amplitudes), 'J3')
chk5('empty scene: z = 0, nothing masked', complex(ms.MovingScene(chain, []).phasor(0.0031)) == 0, 'J1')
chk5('CW opposite velocities: beat 14.326578 Hz (zero crossings, 1e-3)', abs(beat18/14.326578 - 1) < 1e-3, 'J6')
chk5('CW equal velocities: no beat (L1 - L2 constant to 1e-9 rad)', np.ptp(Lb[0] - Lb[1]) < 1e-9, 'J7')
chk5('phasors rotate at +-7.163289 Hz (1e-6 relative)', abs(rate19[0]/7.163289 - 1) < 1e-6 and abs(rate19[1]/-7.163289 - 1) < 1e-6, 'J7')
chk5('1 um moves L by 9.0017e-5 rad, other target unchanged', abs(dL19 - 9.0017e-5) < 1e-8 and um.phase_lags(0.0031)[1] == sc_c.phase_lags(0.0031)[1], 'J18')
chk5('sawtooth offsets 261.522588 / 294.361976 Hz; delay + Doppler parts = difference', abs(off20[0] - 261.52258845591655) < 1e-6 and abs(off20[1] - 294.3619764095216) < 1e-6
     and abs((delay_part + dopp_part) - (off20[1] - off20[0])) < 1e-6, 'J8')
chk5('slow-time rate = Doppler difference (closed form, 1e-3)', abs(abs(rate_slow)/rate_slow_pred - 1) < 1e-3, 'Q20')
chk5('three moving targets within the bound up to 1e6 s; bound < 4e-6 sum a; absolute-phase route > 1e-3 at 1e5 s', all(r_[1] <= r_[2] < 4e-6 for r_ in rows21) and rows21[4][3] > 1e-3, 'J9, J10')
chk5('moving-echo crossings all flagged; random instants not', bool(np.all(flag21)) and int(flag21r.sum()) == 0, 'J11')
refused5 = 0
for bad, exc in ((lambda: ms.MovingScene(chain, [(MP_(1.5, -1.0), 1.0)]).phasor(2.0), ValueError),
                 (lambda: ms.MovingScene(chain, [(MP_(1.5, tg.C0), 1.0)]), ValueError),
                 (lambda: ms.MovingScene(cw_chain, [(MP_(1.5, 0.1), 1.0)], delay_model='stop_and_hop'), ValueError),
                 (lambda: two_mv.phasor(0.0031, 'reset'), TypeError)):
    try: bad()
    except exc: refused5 += 1
chk5('target past the radar, |v| >= c, stop-and-hop CW, positional exclude_uncertain refused', refused5 == 4, 'J16, J23')
for c_ in checks5: print(f'[{c_[1]}] {c_[0]}  ({c_[2]})')
print('ALL PASS' if all(c_[1] == 'PASS' for c_ in checks5) else 'SOME CHECKS FAILED')
""")

md(r"""
## 38. Verification summary and limitations of Part 5 (SYNTHETIC)

The checks above repeat, inside the notebook, the main claims tested in `tests/test_nb_b2_moving_scene.py` (exact
rational oracles, closed forms). Record, including the prediction that failed at the first run (J13), the mutation
results and the classification of the one surviving mutant:
`docs/reviews/3.5_multi_moving_target_validation.md`. Numerical consistency of a model, not a measurement.

* **Constant radial velocities.** No acceleration, vibration or breathing-like motion; no cross-range motion.
* **Superposition of fields, single scattering**, every target illuminated as if alone (as in Part 4). No
  shadowing, multiple bounce or multipath.
* **Coherent interference is not detection or resolution.** $z$, $Q_{coh}$ and the beat rates describe the wave
  at the aperture plane. There is no receive antenna, voltage, noise, mixer, IF, spectrum, range-Doppler map or
  detection.
* **Zeroth order in $v/c$** for amplitudes and power (Part 3).
* **Numerics.** Stable lags only (S-02 avoided). Uncertain instants are masked (S-01 and the echo snap zone not
  fixed; masking refuses, it does not repair). The error bound is absolute, with no relative accuracy near nulls.
* **EXAMPLE values.** No range, velocity or reflection here describes the laboratory, a person or a breathing chest
  wall.

**Study (Richards, 2nd ed.):** §2.6.1–2.6.2 (PDF p. 147–153): Doppler shift and the phase history of a moving
target; §2.2.5 and PDF p. 95: coherent addition of several echoes; §2.7.6 (PDF p. 166–167): superposition of fields.
""")


md(r"""
---
# Part 6 — The integrated Stage 3 chain (increment 3.6)

## 39. One interface: Generator → Transmitter → target scene

`fmcwsim.stage3.simulate(config, t)` runs the whole chain built so far and returns every Stage 3 quantity at the
reception instants $t$:
* the configuration `Stage3Config` holds the Stage 1 waveform, the Stage 2 amplifier and antenna, the targets
  (`TargetSpec`: range, velocity, Γ, σ_ref, t_ref), the delay model, the phase model, φ₀ and $c$;
* the result `Stage3Result` holds read-only arrays with units, the uncertainty mask, the absolute error bound, the
  provenance of the code and the label SYNTHETIC.

It only **composes** the blocks of Parts 1–5 (no new formula). Stationary targets are velocity 0 (Part 5 reproduces
Part 4 there). The output is still the wave at the aperture plane relative to the transmitted phase, **not** a
received voltage, IF signal, spectrum or detection. A later graphical interface would call this function; none is
built here.

**Prediction (I1–I6).** For the four waveform families and the same three EXAMPLE moving targets:
* the EIRP is the Stage 2 value, 1.4366 W;
* $Q_{inc}$ is the same for all four waveforms (power does not depend on the waveform, Part 2);
* $Q_{coh}/Q_{inc}$ differs: CW changes only through Doppler differences (slowly), the chirps through $S\Delta\tau$
  as well (tens of Hz), and SFCW is constant inside a step;
* masked instants are a negligible fraction of a dense grid.
""")

code(r"""
from fmcwsim import stage3 as s3
TS_ = s3.TargetSpec
scene3 = [TS_(1.5, 0.5, 1.0, 1.0), TS_(1.62, -0.3, 0.7*np.exp(1j), 2.0), TS_(2.31, 0.0, 0.4*np.exp(-2j), 0.5)]   # EXAMPLE
fam = {'CW (vco)': (wf.example_cw_lab_like(), None), 'sawtooth (vco)': (wf.make_waveform(wf.example_lab_like()), 'vco'),
       'triangle (vco)': (wf.TriangleFMCW(2.1475e9, 505e6, 20e-3), 'vco'),
       'SFCW (continuous)': (wf.example_sfcw_band_matched(), 'continuous')}
t39 = np.linspace(1e-4, 0.08, 8001)
res39 = {k_: s3.simulate(s3.Stage3Config(w_, cfg, ant, A_in, tuple(scene3), phase_model=m_), t39) for k_, (w_, m_) in fam.items()}
fig, axs = plt.subplots(1, 2, figsize=(13, 4))
for (k_, r_), c_ in zip(res39.items(), ('k', 'C0', 'C1', 'C2')):
    axs[0].plot(t39*1e3, r_.coherent_power_density/r_.incoherent_power_density, c_, lw=0.8, label=k_)
axs[0].axhline(1.0, color='0.5', lw=0.8, ls='--')
axs[0].set(xlabel='reception instant t [ms]', ylabel=r'$Q_{coh}/Q_{inc}$ [-]', title='Q22: same three moving targets, four waveforms'); axs[0].legend(fontsize=8)
r_saw = res39['sawtooth (vco)']
for i_ in range(3):
    axs[1].plot(t39*1e3, r_saw.frequency_offsets_hz[i_], f'C{i_}', lw=1, label=f'target {i_+1}: R = {scene3[i_].range_m} m, v = {scene3[i_].velocity_mps:+} m/s')
axs[1].set(xlabel='reception instant t [ms]', ylabel='TX - echo frequency offset [Hz]', title='Q22b: per-target offsets, sawtooth'); axs[1].legend(fontsize=7)
fig.tight_layout(); plt.show()
for k_, r_ in res39.items():
    print(f'{k_:18s}: EIRP {r_.eirp_w:.4f} W; Q_inc(t = 1 ms) = {r_.incoherent_power_density[100]:.6e} W/m^2; '
          f'Q_coh/Q_inc in [{np.nanmin(r_.coherent_power_density/r_.incoherent_power_density):.3f}, {np.nanmax(r_.coherent_power_density/r_.incoherent_power_density):.3f}]; '
          f'masked {int(r_.uncertain.sum())} of {t39.size}; largest bound / sum a = {np.nanmax(r_.error_bound/np.sum(r_.amplitudes, axis=0)):.1e}')
print('units:', {k_: r_saw.units[k_] for k_ in ('phasor', 'coherent_power_density', 'frequency_offsets_hz', 'error_bound')})
print('provenance fingerprint:', r_saw.provenance['fingerprint'][:16], '...; label:', r_saw.label)
""")

md(r"""
**Reading.**
* Left: with the same targets the combined power density depends on the waveform.
  * CW: only the Doppler differences make it change, slowly (a few Hz).
  * Chirps: the delay part $S\Delta\tau$ adds tens of Hz inside each ramp; the ramp restarts every 20 ms (the
    triangle reverses the sweep in its second half).
  * SFCW: constant inside each 0.2 ms step, changing from step to step.
* Right: the per-target offsets of the sawtooth are the delay part (about 168 Hz per metre) plus the Doppler part;
  the jumps are the resets.
* The incoherent sum and the EIRP are the same for every waveform: power does not depend on the modulation.
* **Interpretation.** The waveform decides how the *relative phases* of several echoes evolve, not how much power
  arrives. That evolution is what later stages (mixer, DSP) will turn into range and velocity information. Here
  nothing is measured, separated or detected.
* **Limits.** EXAMPLE scene, constant velocities, free space, single scattering, zeroth order in $v/c$ for the
  amplitudes. The masked instants are NaN (gaps too short to see).
""")

md(r"""
## 40. Stage 3 summary: validity, open items and what Stage 3 does not do

| Topic | Status |
|---|---|
| Delay, Doppler, power at the aperture plane, coherent superposition | implemented (3.1–3.5), integrated (3.6), SYNTHETIC |
| Accuracy | absolute bound on the **numerical** error against the exact value of the *selected* model (not model error), tested against exact rationals, **not proved**; no relative accuracy near nulls |
| 3.3 bound | corrected in 3.6: the local-time term multiplies the **delay part** $2\pi|f(x)-f(x-\tau)|\,2\varepsilon|t|$ (review 3.5 Q-01) |
| Review 3.6 R-01 (local time on segments of different slope) | **corrected in 3.6c**: just after a triangle apex or valley (or a sawtooth ramp/idle change) the rounding of the local time no longer cancels; the bound gains $2\pi\,\Delta s\,(D\,2\varepsilon|t| + D^2/2)$, $D=\varepsilon\max(|t|,T_{rep})$ (it mattered only at km ranges and $|t|\gtrsim10^8$ s) |
| Review 3.3 S-01 (lag near boundary crossings) | open; masked (NaN), not fixed |
| Review 3.3 S-02 (absolute phases lose the lag at large $|t|$) | open; avoided (only stable lags used) |
| Echo snap zone (3.4) | open; masked |
| SFCW 'coherent', cross-step instants | no useful accuracy beyond about $10^5$ s |
| Moving-target amplitude | 3.2 formula at the range of reflection; Doppler amplitude factor not applied (zeroth order in $v/c$) |
| 3.2 final verification F-06 | 4 of 29 verifier mutants survive (not closed) |
| Not in Stage 3 | receive antenna, voltage, noise, mixer, IF/beat signal, sampling, spectra, range-Doppler maps, detection, clutter, multipath, acceleration |

Gate evaluation and residual risks: `docs/reviews/3.6_stage3_gate_evaluation.md`. Acceptance of Stage 3 is the
researcher's decision.
""")

code(r"""
checks6 = []
def chk6(name, ok, detail): checks6.append((name, 'PASS' if ok else 'FAIL', detail))
chk6('EIRP = Stage 2 value 1.4366 W for every waveform', all(abs(r_.eirp_w - 1.4366) < 5e-5 for r_ in res39.values()), 'I1')
chk6('Q_inc identical for the four waveforms', all(np.array_equal(r_.incoherent_power_density, r_saw.incoherent_power_density) for r_ in res39.values()), 'I6')
chk6('Q_coh - Q_inc = interference term (8 eps (sum a)^2)', all(np.nanmax(np.abs(r_.coherent_power_density - r_.incoherent_power_density - r_.interference_term)
     - 8*EPS*np.sum(r_.amplitudes, axis=0)**2) <= 0 for r_ in res39.values()), 'I6')
sc_eq = s3.build_scene(s3.Stage3Config(fam['sawtooth (vco)'][0], cfg, ant, A_in, tuple(scene3)))
chk6('interface = 3.5 scene bitwise (sawtooth)', np.array_equal(r_saw.phasor, sc_eq.phasor(t39, model='vco'), equal_nan=True), 'I2')
st_specs = [TS_(1.5), TS_(1.62, 0.0, 0.7*np.exp(1j), 2.0)]
r_st = s3.simulate(s3.Stage3Config(fam['sawtooth (vco)'][0], cfg, ant, A_in, tuple(st_specs)), np.array([0.0031, 0.0123]))
st34 = mt.StationaryScene(chain, [(P_(1.5), 1.0), (P_(1.62, 0.7*np.exp(1j)), 2.0)])
chk6('velocity 0 = Part 4 stationary scene (lags bitwise)', np.array_equal(r_st.phase_lags_rad, st34.phase_lags(np.array([0.0031, 0.0123]))), 'I4')
chk6('masked fraction of the dense grid < 1e-3', all(r_.uncertain.mean() < 1e-3 for r_ in res39.values()), 'I8')
chk6('result arrays read-only, label SYNTHETIC', (not r_saw.phasor.flags.writeable) and r_saw.label == 'SYNTHETIC', 'I10')
for c_ in checks6: print(f'[{c_[1]}] {c_[0]}  ({c_[2]})')
print('ALL PASS' if all(c_[1] == 'PASS' for c_ in checks6) else 'SOME CHECKS FAILED')
""")


nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
    "language_info": {"name": "python"},
    "colab": {"provenance": []}})
OUT.write_text(nbf.writes(nb), encoding="utf-8")
print("wrote", OUT)
