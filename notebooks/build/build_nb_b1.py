"""Generator for notebooks/NB-B1_transmitter.ipynb. Edit THIS file, never the notebook.

Run:  .venv\\Scripts\\python.exe notebooks/build/build_nb_b1.py
"""
import sys
from pathlib import Path
import nbformat as nbf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _first_cell import import_cell      # shared first cell: project import + provenance check (no computation)

OUT = Path(__file__).resolve().parents[1] / "NB-B1_transmitter.ipynb"
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# NB-B1 — Transmitter (Stage 2)

**Block:** Stage 1 generator ($s_{gen}(t)=A_{in}\cos\varphi_{gen}(t)$, VALIDATED, tag `stage-1-complete`) →
**ideal TX amplifier** (power gain $G_{PA}$, insertion phase $\theta$, reference impedance $R_{load}$) → $s_{TX}(t)$,
$P_t$ at the antenna terminals → **ideal gain-only antenna** (directivity $D$, efficiency $\eta$, gain $G_t=\eta D$) → EIRP

**Increment 2.1 answers**
1. Does the transmitter preserve the instantaneous frequency $f(t)$ and the phase $\varphi(t)$? (section 3)
2. What does the convention $P_t=A^2/(2R_{load})$ mean, and how far is the time-averaged power of a finite record
   from it? (section 4)
3. How do powers and gains add along a chain, in W and in dB? (section 5)

**Increment 2.2 adds**
4. What is the complex envelope about a reference carrier $f_c$, and does it carry the same signal? (section 6)
5. How precise is the envelope phase, given that it is a difference of two large numbers? (section 7)
6. Instantaneous-frequency span, spectral bandwidth and sampling rate of the envelope: what is the difference?
   (section 8)

**Increment 2.3 adds**
7. What does an ideal transmit antenna do to the power: radiated power, gain $G_t$ and EIRP? (section 9)
8. How large is the gain of a directive antenna, estimated from its beamwidths? (section 10)

**Increment 2.4 adds**
9. The whole transmit chain for the four waveforms: what changes along it and what does not? (section 11)

Stage 2 is complete only when the researcher accepts it (gate evaluation:
`docs/reviews/2.4_stage2_gate_evaluation.md`). Nothing here propagates, reflects,
receives, mixes or samples an IF signal (Stages 3–7).

> Every number in this notebook is **SYNTHETIC**. Gains, impedances and amplitudes are **EXAMPLE** values, not
> specifications of the laboratory transmitter.

**Colab:** open this notebook from the repository (badge in the README). The first code cell clones the repository
once per Colab session to import the `fmcwsim` package.

**Which `fmcwsim` is used?** The first code cell always imports the package from the project copy that contains
this notebook (never an installed or previously loaded one), prints its path, version, source fingerprint and git
revision where there is one, and stops if the sources differ from those this notebook was built with. A run on
this computer is a *local* run; only a run inside Google Colab is a Colab run.
""")

code(import_cell() + r"""
import math
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import quad
from fmcwsim import waveform as wf, transmitter as tx, antenna as an, tx_chain as ch
plt.rcParams.update({'figure.dpi': 100, 'axes.grid': True, 'grid.alpha': 0.3})
EPS = np.finfo(float).eps
print('fmcwsim', fmcwsim.__version__)
""")

md(r"""
## 1. Model, units and assumptions

$$s_{TX}(t)=g\,A_{in}\cos\big(\varphi_{gen}(t)+\theta\big),\qquad g=10^{G_{PA,\mathrm{dB}}/20},\qquad G_{PA}=g^2,$$
$$f_{TX}(t)=f_{gen}(t),\qquad \varphi_{TX}(t)=\varphi_{gen}(t)+\theta .$$

**Power convention** (ROADMAP Stage 2): with one real reference impedance $R_{load}$ at the TX input and output,
$$P_{in}=\frac{A_{in}^2}{2R_{load}},\qquad P_t=\frac{A_{out}^2}{2R_{load}}=G_{PA}\,P_{in},\qquad A_{out}=gA_{in},\qquad
p(t)=\frac{s_{TX}(t)^2}{R_{load}} .$$
$P_t$ is the carrier power averaged over carrier cycles. Richards (2nd ed., §1.4.1, PDF p. 59) uses the same fact:
the average power of a real cosine of amplitude $A$ is $A^2/2$ (unit resistance). The instantaneous power $p(t)$ is
a different quantity.

| Symbol | Unit | Meaning | Status |
|---|---|---|---|
| $A_{in}$ | V | generator amplitude at the TX input | input (EXAMPLE 0.3 V) |
| $G_{PA}$ | dB | TX power gain (negative = loss) | ideal constant; EXAMPLE values |
| $\theta$ | rad | insertion phase | ideal constant |
| $R_{load}$ | Ω | reference impedance, input = output | assumption: matched system; 50 Ω EXAMPLE |
| $P_t$ | W, dBm | transmitted carrier power | convention |
| $p(t)$ | W | instantaneous power | exact definition |

| Assumption | Type |
|---|---|
| gain and phase independent of frequency and amplitude (linear, memoryless) | educational idealization |
| no noise, no compression, no phase noise | educational idealization (not in the Stage 2 scope) |
| no time delay through the TX | idealization; a delay would change $f(t)$ and $\varphi(t)$ by more than a constant |
| matched: same $R_{load}$ at input and output | assumption; in general $G=g^2R_{in}/R_{load}$ (stated, not modelled) |

**Two different gains.** $G_{PA}$ is the gain of the TX electronics (this notebook). $G_t$ is this project's symbol
for the *transmit-antenna* gain (increment 2.3). Richards writes $G$ for the antenna gain of a monostatic radar, which
uses one antenna for transmit and receive, so eq. (2.11) has $G^2$ (§2.2.1, PDF p. 90–93; form read visually by the
2.1 reviewer, S3). **Nomenclature (adopted by the researcher, 2026-11-11):** $G_{PA}$ is the electronic transmitter
power gain; $G_t$ is the transmit-antenna gain.

**Amplitudes** $A_{in}$, $A_{out}$ are *peak* voltage amplitudes (not RMS). **"Peak power" in radar usage** (Richards
PDF p. 44, 93, as we read them) means the carrier-cycle-averaged power while a pulse is on, i.e. $P_t$ here. It is
not the maximum of the instantaneous power $p(t)$, which is $2P_t$ (review S7). Caution: Richards p. 93 calls the
received power "instantaneous, not average", meaning pulse-on rather than duty-cycle averaged. That is not the
$p(t)$ of this notebook (re-verification W7).
""")

code(r"""
gens = [('sawtooth', wf.make_waveform(wf.example_scaled('sawtooth')), 'vco'),
        ('triangle', wf.make_waveform(wf.example_scaled('triangle')), 'vco'),
        ('CW', wf.example_cw_scaled(), 'vco'),
        ('SFCW', wf.example_sfcw_scaled(), 'continuous')]
cfg = tx.TxConfig(gain_db=13.0, phase_rad=0.7, R_load=50.0)     # EXAMPLE values
A_in = 0.3                                                      # V, EXAMPLE
for name, g, _ in gens:
    print(f'{name:9s} f_min = {g.f_min/1e3:4.1f} kHz, f_max = {g.f_max/1e3:4.1f} kHz, T_rep = {g.T_rep*1e3 if np.isfinite(g.T_rep) else float("inf"):6.2f} ms')
T0 = tx.Transmitter(gens[0][1], cfg, A_in)
print(f'g = {cfg.amplitude_gain:.4f} (amplitude), G_PA = {cfg.power_gain:.3f} = {cfg.gain_db} dB, theta = {cfg.phase_rad} rad')
print(f'A_out = {T0.A_out:.4f} V,  P_in = {T0.P_in*1e3:.4f} mW = {tx.watts_to_dbm(T0.P_in):.3f} dBm,  '
      f'P_t = {T0.P_t*1e3:.4f} mW = {tx.watts_to_dbm(T0.P_t):.3f} dBm')
""")

md(r"""
## 2. Parameter scale

The four generators are the **educationally scaled** Stage 1 examples (carriers of 1–5 kHz), so that the carrier can
be sampled and plotted. A real S-band carrier (GHz) cannot be sampled here (NB-A §8); its powers are computed
analytically. The TX equations do not depend on the scale. One result of section 4 does depend on it: the
difference between a finite-record average and $P_t$.

## 3. Q1 — Does the transmitter preserve $f(t)$ and $\varphi(t)$?

**Prediction (written before the computation, validation record P1–P4):**
* $f_{TX}=f_{gen}$ bit for bit: the ideal TX does not touch the frequency;
* $\varphi_{TX}-\varphi_{gen}=\theta$ up to rounding, $|\delta|\le\varepsilon(|\varphi|+|\theta|)$;
* $s_{TX}$ is the generator signal scaled by $g$ and advanced in phase by $\theta$;
* with 0 dB and $\theta=0$ the output equals the generator output bit for bit.
""")

code(r"""
fs = 40e3                                   # > 2 f_max = 10 kHz for every scaled example
t = np.arange(-int(0.05*fs), int(0.05*fs)) / fs
fig, axs = plt.subplots(1, 3, figsize=(15, 3.8))
for name, g, m in gens:
    T = tx.Transmitter(g, cfg, A_in)
    same_f = np.array_equal(T.inst_frequency(t), g.inst_frequency(t))
    pg = g.phase(t, model=m)
    r = (T.phase(t, model=m) - pg - cfg.phase_rad) / (EPS * (np.abs(pg) + cfg.phase_rad))
    axs[1].plot(t*1e3, r, '.', ms=2, label=name)
    print(f'{name:9s} f_TX == f_gen bitwise: {same_f};  max |phase residual| / [eps(|phi|+|theta|)] = {np.max(np.abs(r)):.2f}')
g = gens[0][1]; T = tx.Transmitter(g, cfg, A_in)
axs[0].plot(t*1e3, g.inst_frequency(t)/1e3, lw=3, alpha=0.4, label='generator')
axs[0].plot(t*1e3, T.inst_frequency(t)/1e3, 'k--', lw=1, label='TX')
axs[0].set(xlabel='t [ms]', ylabel='f [kHz]', title='Q1a: f(t) through the TX (sawtooth)', xlim=(-12.25, 24.5)); axs[0].legend()
axs[1].axhline(1, color='k', lw=0.8, ls=':'); axs[1].axhline(-1, color='k', lw=0.8, ls=':')
axs[1].set(xlabel='t [ms]', ylabel=r'$(\varphi_{TX}-\varphi_{gen}-\theta)\,/\,\varepsilon(|\varphi|+|\theta|)$',
           title='Q1b: phase offset residual (dotted = predicted bound)'); axs[1].legend(fontsize=8)
tz = np.arange(0, int(3e-3*fs*10)) / (fs*10)
axs[2].plot(tz*1e3, g.signal(tz, A=A_in), label=r'$s_{gen}$, $A_{in}$ = 0.3 V')
axs[2].plot(tz*1e3, T.signal(tz), label=r'$s_{TX}$ (13 dB, $\theta$ = 0.7 rad)')
axs[2].set(xlabel='t [ms]', ylabel='voltage [V]', title='Q1c: gain and phase advance (first 3 ms)'); axs[2].legend(fontsize=8)
fig.tight_layout(); plt.show()
unit = tx.Transmitter(g, tx.TxConfig(), A_in)
print('0 dB, theta = 0: output bit-identical to the generator:', np.array_equal(unit.signal(t, fs=fs), g.signal(t, A=A_in, fs=fs)))
""")

md(r"""
**Reading.**
* Q1a: the two frequency curves are identical; the check prints `True` for all four waveforms.
* Q1b: the phase difference minus $\theta$ is a rounding residual inside the predicted band (dotted lines at ±1 in
  units of $\varepsilon(|\varphi|+|\theta|)$).
* Q1c: the TX output is larger by $g=10^{13/20}=4.47$ and leads by $\theta$ = 0.7 rad = 0.11 cycles. In time this is
  $\theta/(2\pi f(t))$: 0.11 ms at $t=0$ (1 kHz), shrinking to about 0.05 ms at 3 ms (2.2 kHz) as the chirp sweeps up.

**Interpretation.** An ideal TX amplifier changes only two constants, the amplitude ($\times g$) and a phase offset
($+\theta$). Everything the generator encodes in time (sweep law, repetition, steps, phase continuity) passes
unchanged. This is why later stages can treat "the transmitted waveform" as the Stage 1 waveform with two known
constants. A constant phase $\theta$ is not a delay: a delay $\tau$ would shift $f(t)$ to $f(t-\tau)$, and for a
chirp it adds a phase that depends on time.

**Limits.** Real amplifiers have frequency-dependent gain and phase (over a 505 MHz EXAMPLE sweep the phase is not
constant), compression, noise and phase noise. None of these is modelled, and they are not in the Stage 2 scope.

## 4. Q2 — What does $P_t=A^2/(2R_{load})$ mean, and what is the average power of a finite record?

**Prediction (written before the computation, validation record P7–P9; derivation there).**
* $p(t)=s_{TX}^2/R_{load}$ oscillates between 0 and $2P_t$ at twice the carrier frequency (peak/average = 3.01 dB).
* Its average over a window $W$ is $\bar p_W=P_t(1+\epsilon_W)$, with $\epsilon_W=\frac1W\int_W\cos(2\varphi_{TX})\,dt$ and
  $$|\epsilon_W|\le\frac1W\sum_k\frac{1}{2\pi f_{lo,k}},$$
  where the sum runs over the intervals on which $f$ is continuous and monotone.
* For CW: $\epsilon_W=[\sin(2\varphi(W))-\sin(2\varphi(0))]/(4\pi f_0W)$, zero when $2f_0W$ is an integer.
* Prediction (for the four scaled waveforms): $|\epsilon_W|\sim10^{-3}$–$10^{-2}$ over one repetition, visibly
  nonzero; for the GHz EXAMPLE it is below $4\times10^{-9}$.
""")

code(r"""
def intervals(name):                       # edges of the monotone-frequency intervals of repetition 0, f_lo per interval
    return {'sawtooth': ([0, 10e-3, 12.25e-3], [1e3, 1e3]), 'triangle': ([0, 10e-3, 20e-3], [1e3, 1e3]),
            'CW': ([0, 12.25e-3], [1e3]),
            'SFCW': ([k*2.5e-3 for k in range(9)], [1e3 + 500*k for k in range(8)])}[name]

def qavg(fun, edges):
    return sum(quad(fun, a, b, limit=2000, epsabs=1e-14, epsrel=1e-12)[0] for a, b in zip(edges[:-1], edges[1:]))

rows = []
for name, g, m in gens:
    T = tx.Transmitter(g, cfg, A_in)
    edges, flo = intervals(name); W = edges[-1] - edges[0]
    eps_W = qavg(lambda x: float(T.instantaneous_power(x, model=m)), edges) / W / T.P_t - 1
    bound = sum(1/(2*np.pi*f) for f in flo) / W
    rows.append((name, W, eps_W, bound))
    print(f'{name:9s} W = {W*1e3:5.2f} ms: average / P_t - 1 = {eps_W:+.3e}   derived bound {bound:.3e}   ratio {abs(eps_W)/bound:.3f}')
lab = wf.example_cw_lab_like()
print(f'lab-like EXAMPLE CW {lab.f0/1e9:.4f} GHz, W = 20 ms: bound = {1/(2*np.pi*lab.f0*20e-3):.1e} (analytic only)')
def tri_amp(f0):                           # max over theta of |eps| for a triangle (B = 4 kHz, Tc = 10 ms), one repetition
    w = wf.make_waveform(wf.ChirpConfig(f0=f0, B=4e3, Tc=10e-3, T_idle=0.0, waveform='triangle', K_v=1e3))
    e = [qavg(lambda x: float(tx.Transmitter(w, tx.TxConfig(phase_rad=q)).instantaneous_power(x)), [0, 10e-3, 20e-3])/20e-3
         / tx.Transmitter(w, tx.TxConfig(phase_rad=q)).P_t - 1 for q in (0.0, np.pi/4)]
    return np.hypot(*e)
for f0_ in (1000.0, 1012.5):
    print(f'triangle f0 = {f0_} Hz (Phi_up = {f0_*10e-3 + 4e3*10e-3/2:.3f} cycles): max over theta |eps| = {tri_amp(f0_):.3e}'
          f'   (2nd-order formula for 30 cycles: {4e5*(1e3**-3 - 5e3**-3)/(8*np.pi**2*20e-3):.3e}; bound {2/(2*np.pi*f0_)/20e-3:.3e})')

fig, axs = plt.subplots(1, 3, figsize=(15, 3.8))
Tc = tx.Transmitter(gens[2][1], cfg, A_in)
tt = np.linspace(0, 3e-3, 3001)
axs[0].plot(tt*1e3, Tc.instantaneous_power(tt, strict=False)*1e3, label='p(t)')
axs[0].axhline(Tc.P_t*1e3, color='C1', label=r'$P_t=A_{out}^2/2R$'); axs[0].axhline(Tc.p_inst_max*1e3, color='C3', ls='--', label=r'$2P_t$')
axs[0].set(xlabel='t [ms]', ylabel='power [mW]', title='Q2a: instantaneous power, CW 1 kHz'); axs[0].legend(fontsize=8)
Ws = np.geomspace(0.6e-3, 120e-3, 120)
th = cfg.phase_rad
cw_eps = (np.sin(2*2*np.pi*1e3*Ws + 2*th) - np.sin(2*th)) / (4*np.pi*1e3*Ws)
axs[1].plot(Ws*1e3, np.abs(cw_eps), label=r'CW $|\epsilon_W|$ (closed form)')
Ts = tx.Transmitter(gens[0][1], cfg, A_in)
def saw_edges(W):                          # monotone-frequency intervals of the sawtooth inside [0, W]
    return sorted(set([0.0, W] + [e for k in range(9) for e in (k*12.25e-3, k*12.25e-3 + 10e-3) if e < W]))
Wp = np.array([1e-3, 2e-3, 5e-3])                                       # partial first ramp
Wr = np.array([12.25e-3, 24.5e-3, 36.75e-3, 49e-3, 98e-3])              # 1, 2, 3, 4, 8 whole repetitions
saw_p = [qavg(lambda x: float(Ts.instantaneous_power(x)), saw_edges(W))/W/Ts.P_t - 1 for W in Wp]
saw_r = [qavg(lambda x: float(Ts.instantaneous_power(x)), saw_edges(W))/W/Ts.P_t - 1 for W in Wr]
saw_b = lambda W: (len(saw_edges(W)) - 1) / (2*np.pi*1e3*W)            # every interval has f_lo = f0 = 1 kHz
for W, e in zip(np.r_[Wp, Wr], saw_p + saw_r):
    print(f'sawtooth W = {W*1e3:6.2f} ms: eps_W = {e:+.3e}   bound {saw_b(W):.3e}')
axs[1].plot(Wp*1e3, np.maximum(np.abs(saw_p), 1e-17), 'o', mfc='none', color='C2', label=r'sawtooth, partial ramp')
axs[1].plot(Wr*1e3, np.maximum(np.abs(saw_r), 1e-17), 'o', color='C2', label=r'sawtooth, whole repetitions')
axs[1].plot(np.r_[Wp, Wr]*1e3, [saw_b(W) for W in np.r_[Wp, Wr]], 's', mfc='none', color='C3', label='sawtooth bound')
axs[1].plot(Ws*1e3, 1/(2*np.pi*1e3*Ws), 'k:', label=r'CW bound $1/(2\pi f_0W)$')
axs[1].set(xscale='log', yscale='log', xlabel='window W [ms]', ylabel=r'$|\bar p_W/P_t-1|$',
           title='Q2b: finite-record average vs the convention'); axs[1].legend(fontsize=8)
names = [r[0] for r in rows]
axs[2].bar(np.arange(4) - 0.2, [abs(r[2]) for r in rows], 0.4, label=r'$|\epsilon_W|$ measured')
axs[2].bar(np.arange(4) + 0.2, [r[3] for r in rows], 0.4, label='derived bound')
axs[2].set(xticks=range(4), xticklabels=names, yscale='log', ylabel=r'$|\epsilon_W|$ over one repetition',
           title='Q2c: deviation vs derived bound (one repetition)'); axs[2].legend(fontsize=8)
fig.tight_layout(); plt.show()
""")

md(r"""
**Reading.**
* Q2a: $p(t)$ swings between 0 and $2P_t$ at 2 kHz, twice the carrier frequency. $P_t$ is its average over whole
  carrier cycles.
* Q2b, CW: the deviation oscillates under the $1/(2\pi f_0W)$ envelope. At $\theta$ = 0.7 rad it reaches (1 + sin 1.4)/2 = 0.993 of
  it. The bound is attained when $2f_0W$ is a half-odd integer (as for $W$ = 12.25 ms) and $\theta$ is the worst
  case, so it cannot be improved in general; for other windows the worst $\theta$ reaches $|\sin(2\pi f_0W)|$ of it
  (re-verification W6). A ramp never attains it.
* Q2b, sawtooth: every point is below its own bound (open squares; the sawtooth bound counts 2 intervals per
  repetition, so it lies above the CW curve). Whole repetitions, as printed: −1.8 % for one, about 0 (rounding values of a few 1e-16)
  for 2, 4 and 8, −0.60 % for 3 (one third of −1.8 %).
  * In repetition $n$ the term $\cos2\varphi$ is shifted by $2n\Phi_{rep}$. Here $\Phi_{rep}$ = 32.25 cycles, so
    $2\Phi_{rep}$ = 64.5 cycles: consecutive repetitions contribute $+\epsilon$ and $-\epsilon$, and an even number
    of them cancels exactly.
  * For the continuous-phase models ('vco', SFCW 'continuous'), the per-repetition contributions add as a geometric
    series with ratio $e^{i2\Phi_{rep}}$. They do not decay with the number of repetitions when $\Phi_{rep}$ is a
    whole number of half cycles, e.g. the triangle example ($\Phi_{rep}$ = 60 cycles). Then only more carrier cycles
    per repetition reduce the deviation.
  * Under 'reset' every repetition restarts the phase, so every repetition contributes the same $\epsilon$: no decay
    at all (sawtooth 'reset': −1.79e-2 for 1, 2, 3 repetitions; tested, not printed here). Under SFCW 'coherent'
    each step has its own ratio, so there is no single geometric ratio (review S2; measured by the reviewers, not
    in the test suite).
  * *Corrected after the run:* the first version of this reading claimed "no decay" for the sawtooth example, which
    is the opposite of the measurement.
* Q2c: all four deviations are below the derived bound.
  * Sawtooth: −1.8 %, 69 % of the bound.
  * CW: −1.3 %, close to the bound.
  * SFCW: −0.26 %.
  * Triangle: only $4\times10^{-5}$, far below the bound. **The a-priori prediction "order $10^{-3}$–$10^{-2}$"
    failed for the triangle** (recorded in the validation record).
    * The reason is the combination of the symmetric shape with the chosen numbers (review S1, MAJOR; reviewers'
      derivations). To leading order a triangle gives $|\sin(4\pi\Phi_{up})|/(2\pi f_0W)$, at most half the bound. The down
      ramp is the time reverse of the up ramp, which cancels the leading term only if the up-ramp phase
      $\Phi_{up}=f_0T_c+BT_c/2$ is a multiple of 1/4 cycle. The example has exactly 30 cycles.
    * Then the next order remains: $\max_\theta|\epsilon|\approx S\,|\cos(4\pi\Phi_{up})f_0^{-3}-f_1^{-3}|/(8\pi^2W)$. For a
      multiple of 1/2 cycle (the example) this is $S(f_0^{-3}-f_1^{-3})/(8\pi^2W)=2.5\times10^{-4}$; at odd multiples of
      1/4 cycle the $f_1$ term adds (re-verification W1).
    * With $f_0$ = 1012.5 Hz ($\Phi_{up}$ = 30.125 cycles) the deviation is $7.8\times10^{-3}$, half the bound.
    * Both statements are tested.

**Interpretation.** $P_t=A^2/(2R)$ is exact as a definition (carrier-cycle average). The average of a finite
record differs from it by $O(1/(f\,W))$. At the kHz educational scale that is a percent-level effect; at an S-band
carrier over a 20 ms chirp it is below $4\times10^{-9}$. The ratio of 2 (3.01 dB) between the maximum instantaneous
power and the carrier-cycle average of a constant-envelope real carrier is exact.

**Limits.** The bound needs $f>0$ and, per interval, a continuous monotone $f$. The windows above start at a
repetition boundary. Unaligned windows and the 'reset'/SFCW 'coherent' models obey the same bound. That is tested on
fixed cases, and the reviewer checked 150 random windows per model.

## 5. Q3 — How do powers and gains add along a chain?

**Prediction (validation record P5, P6):** in dB, gains add; in watts, they multiply. Two ideal stages in series act
as one stage with the summed dB gain and the summed phase. Anchor: 1 V into 50 Ω gives 10 mW = 10 dBm.
""")

code(r"""
st1 = tx.TxConfig(gain_db=20.0, phase_rad=0.4)    # EXAMPLE driver stage
st2 = tx.TxConfig(gain_db=-6.5, phase_rad=-1.1)   # EXAMPLE lossy stage (cable/attenuator)
eq = tx.cascade(st1, st2)
g = gens[1][1]
P0 = tx.Transmitter(g, tx.TxConfig(), A_in).P_t
P1 = tx.Transmitter(g, st1, A_in).P_t
P2 = tx.Transmitter(g, eq, A_in).P_t
levels = [tx.watts_to_dbm(P) for P in (P0, P1, P2)]
for lab_, P, L in zip(('generator output', 'after stage 1 (+20 dB)', 'after stage 2 (-6.5 dB)'), (P0, P1, P2), levels):
    print(f'{lab_:24s} {P*1e3:10.4f} mW  {L:8.3f} dBm')
print('dB check: P2[dBm] - P0[dBm] =', round(levels[2] - levels[0], 12), 'dB; 20 - 6.5 =', 13.5)
print('anchor: 1 V into 50 ohm =', tx.watts_to_dbm(tx.sine_power(1.0, 50.0)), 'dBm')
t = np.arange(0, 800) / 40e3
s_ref = st1.amplitude_gain * st2.amplitude_gain * A_in * np.cos(g.phase(t) + 0.4 - 1.1)
s_eq = tx.Transmitter(g, eq, A_in).signal(t)
print('cascade vs product of the two stages, max |difference| =', f'{np.max(np.abs(s_eq - s_ref)):.1e} V')
fig, ax = plt.subplots(figsize=(6, 3.4))
ax.step([0, 1, 2], levels, where='mid', marker='o')
for x, L in enumerate(levels): ax.annotate(f'{L:.2f} dBm', (x, L), textcoords='offset points', xytext=(5, 6))
ax.set(xticks=[0, 1, 2], xticklabels=['generator', 'stage 1\n+20 dB', 'stage 2\n-6.5 dB'], ylabel='carrier power [dBm]',
       title='Q3: level diagram (EXAMPLE chain)', ylim=(min(levels) - 5, max(levels) + 6))
fig.tight_layout(); plt.show()
""")

md(r"""
**Reading.** The levels are −0.458 dBm (0.3 V into 50 Ω), +19.542 dBm and +13.042 dBm. The last minus the first is
13.5 dB to rounding. The cascade signal equals the product of the two stages to rounding.

**Interpretation.** Decibels turn products of power ratios into sums, which is why radar budgets are written in dB.
The matched-impedance assumption is what makes the voltage gain the square root of the power gain.

**Limits.** Power ratios measured in place always add in dB. What fails with different port impedances or mismatch is
(i) inferring a power gain from a voltage gain ($G\ne g^2$) and (ii) reusing gains measured into a matched 50 Ω load.
Not modelled.

""")

md(r"""
## 6. Q4 — What is the complex envelope, and does it carry the same signal?

**Definition (this project's cosine convention).** Choose a **reference carrier frequency** $f_c\ge0$ (a constant;
it is a convention of the representation, not a property of the signal). Then
$$\psi(t)=\varphi_{TX}(t)-2\pi f_ct,\qquad \hat s(t)=A_{out}e^{j\psi(t)},\qquad f_{env}(t)=\frac{1}{2\pi}\frac{d\psi}{dt}=f(t)-f_c,$$
$$s_{TX}(t)=\mathrm{Re}\{\hat s(t)\,e^{j2\pi f_ct}\}.$$
The last line is an identity: $\mathrm{Re}\{A e^{j(\psi+2\pi f_ct)}\}=A\cos\varphi_{TX}$. It needs no narrowband
assumption, because $\hat s$ is *defined* from the phase, not obtained by filtering.

**Source (Richards, 2nd ed., equation images read visually on 2026-11-11).**
* §4.1, PDF p. 226–227, defines the term. Eq. (4.1): the transmitted waveform $\bar x(t)=a(t)\sin[\Omega t+\theta(t)]$.
  Eq. (4.2): its complex equivalent $\bar x(t)=a(t)e^{j[\Omega t+\theta(t)]}$. Eq. (4.3): **the complex envelope**
  $x(t)=a(t)e^{j\theta(t)}$, the part other than the carrier term.
* §1.3.3, PDF p. 53–55, eqs. (1.17) and (1.21), gives the same pair for the received signal, as an analysis
  technique.
* Our $\hat s=A_{out}e^{j\psi}$ has the form of Richards' (4.3) with $a\to A_{out}$, $\theta\to\psi$,
  $\Omega\to2\pi f_c$. It is a change of convention, not the same number: for the *same* real signal, Richards' sine
  form gives the envelope $j\hat s$ (since $\cos x=\sin(x+\pi/2)$). A freely chosen reference $f_c$ is this
  project's generalization (re-verification U7).
* Richards writes the real signal with a **sine**; this project uses the cosine (Stage 1: $s=A\cos\varphi$), a form
  Richards mentions as an alternative on p. 54. The relation $s=\mathrm{Re}\{\hat s\,e^{j2\pi f_ct}\}$ is this project's
  algebra for the cosine form (DERIVED); with the sine form the real signal is the imaginary part.
* *Corrected after review 2.2 T1:* the first version of this section said that Richards does not name a complex
  envelope. He does, in §4.1; only §1.3.3 had been consulted.

**Named choices of $f_c$:** `'start'` $=f_{min}$ and `'centre'` $=(f_{min}+f_{max})/2$.

**Prediction (validation record E1–E3, E6, written before the computation).**
* $\mathrm{Re}\{\hat s e^{j2\pi f_ct}\}=s_{TX}$ to rounding, for every waveform, phase model and $f_c$; $|\hat s|=A_{out}$.
* With $f_c$ = start the envelope frequency runs over $[0,B]$; with $f_c$ = centre over $[-B/2,B/2]$: the I/Q
  components oscillate more slowly, and the rotation reverses when $f_{env}$ changes sign.
* Two references differ by a known rotation: $\hat s_{c_2}=\hat s_{c_1}e^{-j2\pi(c_2-c_1)t}$.
""")

code(r"""
g = gens[0][1]; T = tx.Transmitter(g, cfg, A_in)                 # scaled sawtooth, f 1 -> 5 kHz
fs = 40e3; t = np.arange(0, int(12.25e-3*fs)) / fs
fc_s, fc_c = tx.reference_frequency(g, 'start'), tx.reference_frequency(g, 'centre')
fig, axs = plt.subplots(1, 3, figsize=(15, 3.8))
for ax, fc, lab in ((axs[0], fc_s, 'start'), (axs[1], fc_c, 'centre')):
    env = T.complex_envelope(t, fc, strict=False)
    ax.plot(t*1e3, env.real, label='I = Re'); ax.plot(t*1e3, env.imag, label='Q = Im')
    ax.plot(t*1e3, np.abs(env), 'k:', label=r'$|\hat s|=A_{out}$')
    ax.set(xlabel='t [ms]', ylabel='envelope [V]', title=f"Q4: envelope about f_c = {fc/1e3:.0f} kHz ('{lab}')"); ax.legend(fontsize=8)
axs[2].plot(t*1e3, T.envelope_frequency(t, fc_s)/1e3, label="f_env, f_c = start")
axs[2].plot(t*1e3, T.envelope_frequency(t, fc_c)/1e3, label="f_env, f_c = centre")
axs[2].plot(t*1e3, T.inst_frequency(t)/1e3, 'k--', lw=1, label='f (RF)')
axs[2].set(xlabel='t [ms]', ylabel='frequency [kHz]', title='Q4: envelope frequency = f - f_c'); axs[2].legend(fontsize=8)
fig.tight_layout(); plt.show()
tg = np.arange(-2000, 2000) / fs
print('max |Re{s_hat e^{j 2 pi f_c t}} - s_TX| / A_out   and   max ||s_hat| - A_out| / A_out:')
for name, gg, m in gens:
    TT = tx.Transmitter(gg, cfg, A_in); sref = TT.signal(tg, fs=fs, model=m)
    for kind in ('start', 'centre'):
        fc = tx.reference_frequency(gg, kind)
        e = TT.complex_envelope(tg, fc, strict=False, model=m)
        print(f'  {name:9s} f_c = {kind:6s} ({fc:6.0f} Hz): {np.max(np.abs(tx.real_from_envelope(e, tg, fc) - sref))/TT.A_out:.1e}   {np.max(np.abs(np.abs(e) - TT.A_out))/TT.A_out:.1e}')
e1 = T.complex_envelope(tg, fc_s, strict=False); e2 = T.complex_envelope(tg, fc_c, strict=False)
print('change of reference start -> centre: max |s_hat_c - s_hat_s e^{-j 2 pi (f_c2 - f_c1) t}| / A_out =',
      f'{np.max(np.abs(e2 - e1*np.exp(-2j*np.pi*((fc_c - fc_s)*tg))))/T.A_out:.1e}')
""")

md(r"""
**Reading.**
* About the start frequency (left) the I and Q components start slowly and speed up to 4 kHz at the ramp end. About
  the centre (middle) they are fastest at the two ends (±2 kHz) and stop turning in the middle of the ramp
  ($t$ = 5 ms, where $f=f_c$).
* $|\hat s|$ is constant: the transmitter has a constant envelope. All the information is in the phase $\psi$.
* The table: the real signal is recovered to $6\times10^{-14}$ of the amplitude or better, and $|\hat s|=A_{out}$ to
  $3\times10^{-16}$, for the four waveforms and both references. The two references differ by the predicted rotation
  (to $2\times10^{-13}$).

**Interpretation.** The complex envelope removes the carrier $e^{j2\pi f_ct}$ and keeps what the generator and the TX
actually control: amplitude and phase relative to a reference. Changing $f_c$ changes the envelope but not the
signal. This is the representation in which later stages can describe a GHz chirp without sampling the carrier
(section 8).

**Limits.**
* $A e^{j\varphi}$ is only approximately the analytic signal of $A\cos\varphi$ (Stage 1, Hilbert item); nothing here
  relies on that.
* The envelope is a representation of the *transmitted* signal. No receiver, mixer or I/Q demodulator is modelled
  (Stages 4–5); the I and Q of this section are components of $\hat s$, not receiver channels.

## 7. Q5 — How precise is the envelope phase?

$\psi=\varphi-2\pi f_ct$ is a difference of two large, nearly equal numbers (cancellation).

**Prediction (validation record E8, E4, written before the computation).**
* The absolute error of $\psi$ is bounded by $4\varepsilon(|\varphi|+P+2\pi(f_{max}+f_c)|t|)$: the error of the RF phase
  (Stage 1 budget, $P$ = phase per repetition) plus the rounding of the carrier term. It is **not** reduced to
  $\varepsilon|\psi|$ by the subtraction.
* For CW about its own frequency the exact envelope phase is the constant $\varphi_0+\theta$. Numerically it is reached
  only to about $\varepsilon\cdot2\pi f_0|t|$: for the 2.1475 GHz EXAMPLE, of the order of $3\times10^{-6}$ rad at 1 s and
  $3\times10^{-3}$ rad at $10^3$ s.
""")

code(r"""
fig, ax = plt.subplots(figsize=(7, 3.8))
tt = np.geomspace(1e-6, 1e3, 400)
for gg, lab_, col in ((wf.example_cw_lab_like(), 'CW 2.1475 GHz (lab-like EXAMPLE)', 'C0'), (wf.example_cw_scaled(), 'CW 1 kHz (scaled)', 'C1')):
    TT = tx.Transmitter(gg, tx.TxConfig(phase_rad=0.7))
    err = np.abs(TT.envelope_phase(tt, gg.f0) - 0.7)             # exact value: theta = 0.7 rad
    ax.loglog(tt, np.maximum(err, 1e-18), '.', ms=3, color=col, label=lab_ + r': $|\psi-\theta|$')
    ax.loglog(tt, EPS*2*np.pi*gg.f0*tt, '-', color=col, lw=1, label=r'$\varepsilon\cdot2\pi f_0t$')
    for tq in (1.0, 1e3):
        e = np.abs(TT.envelope_phase(np.linspace(0.5*tq, tq, 2000), gg.f0) - 0.7)
        print(f'{lab_:34s} t in [{0.5*tq:g}, {tq:g}] s: max |psi - theta| = {e.max():.2e} rad  (eps 2 pi f0 t = {EPS*2*np.pi*gg.f0*tq:.2e})')
ax.axhline(EPS*0.7, color='k', ls=':', label=r'$\varepsilon|\psi|$ (what a carrier-free formula could reach)')
ax.set(xlabel='t [s]', ylabel='envelope phase error [rad]', title='Q5: cancellation in psi = phi - 2 pi f_c t (CW about f_0)')
ax.legend(fontsize=7); fig.tight_layout(); plt.show()
z = tx.Transmitter(wf.example_cw_lab_like(), tx.TxConfig()).envelope_phase(tt, 2.1475e9)
print('theta = phi0 = 0: psi is exactly 0.0 at every instant:', bool(np.all(z == 0.0)), '(phase and carrier are the same float expression)')
""")

md(r"""
**Reading.** The error grows in proportion to $t$ and follows $\varepsilon\cdot2\pi f_0t$ (points scattered below the line; zeros
are drawn at the floor $10^{-18}$). For the GHz EXAMPLE the largest error is $8\times10^{-7}$ rad near 1 s and
$8\times10^{-4}$ rad near $10^3$ s, as printed (about a quarter of $\varepsilon\cdot2\pi f_0t$). The dotted line is
$\varepsilon|\psi|\approx1.6\times10^{-16}$ rad: at 1 s the subtraction is about nine orders of magnitude above it.

**Interpretation.** Subtracting the carrier does not make the phase more precise: the digits lost in forming the
large RF phase are already lost. In absolute terms the envelope phase is as good as the RF phase (Stage 1 budget),
which is ample for one sweep (measured $3\times10^{-8}$ to $9\times10^{-8}$ rad at 10 ms for the GHz EXAMPLE, review T10). In relative terms it is worse by
the factor $(f+f_c)/|f-f_c|$.

**Two honest footnotes.**
* *Exact cancellation, recorded slip:* with $\theta=\varphi_0=0$ the CW phase and the carrier are the same float
  expression, so $\psi$ is exactly 0. The first version of the test asserted a nonzero error for that case and
  failed; the model was right.
* *Not implemented:* a closed-form envelope phase that never forms the carrier term would reach about $\varepsilon|\psi|$,
  better by roughly $f_0/B$ for a chirp. It would duplicate the Stage 1 phase law in Stage 2, so it is recorded as
  a limitation, to be revisited if a later stage needs it. The limit that later stages inherit is the Stage 1
  one: a time rounding of about $\varepsilon t$, i.e. about $\varepsilon ct/2\approx33$ nm of range per second of absolute
  time (reviewer's estimate, T10).

**Limits.** The bound is tested against exact rational arithmetic for the continuous-phase models (CW, sawtooth
ramp and idle, triangle, SFCW 'continuous'), scaled and lab-like, $|t|\le10^3$ s; the 'reset' and 'coherent' models
were checked only by the two reviewers' own references (bound held, worst 0.23). Instants are kept away from
segment boundaries (the Stage 1 boundary-snapping is a separate, documented
effect).

## 8. Q6 — Span, spectral bandwidth and sampling rate of the envelope

Three different quantities:
1. **Instantaneous-frequency span** of the envelope: $f_{env}\in[f_{min}-f_c,\,f_{max}-f_c]$, width
   $B_{span}=f_{max}-f_{min}$ for any $f_c$.
2. **Guard threshold** of `complex_envelope` for complex samples: $f_s>2\max|f-f_c|$, so that every instantaneous
   envelope frequency lies inside $(-f_s/2,f_s/2)$: $f_s>B_{span}$ about the centre, $f_s>2B_{span}$ about the start.
3. **Spectral bandwidth**, which sets the actual sampling requirement: the swept envelopes are not band-limited to
   the span, so some power always aliases.

**Prediction (validation record E5, E7, E9, written before the computation).**
* The GHz EXAMPLE chirp (505 MHz at 2.1475 GHz) is refused as real RF samples below 5.305 GS/s, but its envelope
  about the centre passes the guard above 505 MS/s (complex samples).
* On a uniform grid the reference is defined only modulo $f_s$: $\hat s_{f_c+mf_s}(k/f_s)=\hat s_{f_c}(k/f_s)$.
* Matched set of NB-A §9e ($f_{min}$ = 1 kHz, span 3.5 kHz, 20 ms), $f_c$ = centre: the share of envelope power
  outside the span is nonzero and **equal to the RF one-sided share outside $[f_{min},f_{max}]$ to about 2 digits**
  (1.6e-2, 1.1e-2, 7.7e-2 from increment 1.6b). The share aliased at $f_s=\rho B_{span}$ decreases with $\rho$ and
  never reaches zero. CW about $f_0$: a single line.
""")

code(r"""
span = 3.5e3; Tm = 20e-3; fsf = 1.024e6; nf = int(round(Tm*fsf)); tf = np.arange(nf) / fsf
def mset(f0):
    return [('sawtooth', wf.SawtoothFMCW(f0, 3.5e3, 20e-3, T_idle=0.0), 'vco', 'C0'),
            ('triangle', wf.TriangleFMCW(f0, 3.5e3, 10e-3), 'vco', 'C1'),
            ('SFCW', wf.SteppedFrequencyWaveform(f0, 500.0, 8, 2.5e-3), 'continuous', 'C2')]
def env_lines(gg, m):
    fc = tx.reference_frequency(gg, 'centre')
    E = np.fft.fft(tx.Transmitter(gg, tx.TxConfig()).complex_envelope(tf, fc, fs=fsf, model=m)) / nf
    return np.fft.fftfreq(nf, 1/fsf), E
def rf_out(gg, m):
    X = np.fft.rfft(gg.signal(tf, fs=fsf, model=m)) / nf; fr = np.fft.rfftfreq(nf, 1/fsf)
    pr = np.abs(X)**2; pr[1:] *= 2
    return pr[(fr > gg.f_max) | (fr < gg.f_min)].sum() / pr.sum(), X
rhos = np.array([1.0, 1.1, 1.25, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0])
fig, axs = plt.subplots(1, 2, figsize=(13, 3.9))
print(f"{'':9s} {'outside span':>13s} {'RF one-sided':>13s} {'ratio':>7s}   aliased share at fs = 1.1, 1.5, 2, 4 x span")
for name, gg, m, col in mset(1e3):
    f, E = env_lines(gg, m); pw = np.abs(E)**2
    o = np.argsort(f); sel = np.abs(f[o]) <= 12e3
    axs[0].plot(f[o][sel]/1e3, 10*np.log10(np.maximum(pw[o][sel], 1e-30)), '.', ms=3, color=col, label=name)
    al = [pw[np.abs(f) > r*span/2].sum() for r in rhos]
    axs[1].semilogy(rhos, al, 'o-', color=col, label=name)
    rfo, X = rf_out(gg, m)
    k = np.arange(1, 3000); idx = lambda ff: np.round(ff*Tm).astype(int) % nf
    ident = np.max(np.abs(X[1:3000] - 0.5*(E[idx(k/Tm - 2750.0)] + np.conj(E[idx(-k/Tm - 2750.0)]))))
    print(f'{name:9s} {al[0]:13.4e} {rfo:13.4e} {al[0]/rfo:7.4f}   ' + '  '.join(f'{pw[np.abs(f) > r*span/2].sum():.3e}' for r in (1.1, 1.5, 2.0, 4.0))
          + f'   | line identity error {ident:.1e}')
axs[0].axvspan(-span/2e3, span/2e3, color='0.9', label='instantaneous span')
axs[0].set(xlabel='envelope frequency [kHz]', ylabel='line power [dB re total]', ylim=(-90, 0),
           title='Q6a: envelope line spectrum about the centre (matched set)'); axs[0].legend(fontsize=8)
axs[1].set(xlabel=r'$\rho=f_s/B_{span}$ (complex samples)', ylabel='aliased share of envelope power',
           title='Q6b: power outside (-fs/2, fs/2) vs sampling rate'); axs[1].legend(fontsize=8)
fig.tight_layout(); plt.show()
for f0 in (20e3, 100e3):
    print(f'f_min = {f0/1e3:5.0f} kHz: envelope / RF share ratio  ' + '  '.join(
        f"{name} {np.abs(env_lines(gg, m)[1])[np.abs(env_lines(gg, m)[0]) > span/2].__pow__(2).sum()/rf_out(gg, m)[0]:.5f}" for name, gg, m, _ in mset(f0)))
saw = mset(1e3)[0][1]; fS, ES = env_lines(saw, 'vco'); envS = (np.abs(ES)**2)[np.abs(fS) > span/2].sum()
def rf_share_phi0(gg, a):
    X = np.fft.rfft(gg.signal(tf, fs=fsf, phi0=a)) / nf; fr = np.fft.rfftfreq(nf, 1/fsf); pr = np.abs(X)**2; pr[1:] *= 2
    return pr[(fr > gg.f_max) | (fr < gg.f_min)].sum() / pr.sum()
print('sawtooth, f_min = 1 kHz: envelope / RF share ratio vs carrier phase phi0:  ' + '  '.join(
    f'{lab_} {envS/rf_share_phi0(saw, a):.3f}' for lab_, a in (('0', 0.0), ('pi/4', np.pi/4), ('pi/2', np.pi/2), ('pi', np.pi))))
for kk in (1, 10, 100):                      # same T = 20 ms, frequencies x kk: time-bandwidth product B T = 70 kk
    gb = wf.SawtoothFMCW(1e3*kk, 3.5e3*kk, 20e-3, T_idle=0.0); nb_ = nf*kk; tb = np.arange(nb_) / (fsf*kk)
    Eb = np.fft.fft(tx.Transmitter(gb, tx.TxConfig()).complex_envelope(tb, 2750.0*kk, fs=fsf*kk)) / nb_
    fb = np.fft.fftfreq(nb_, 1/(fsf*kk)); pb = np.abs(Eb)**2
    print(f'sawtooth B T = {70*kk:5d}: outside span {pb[np.abs(fb) > span*kk/2].sum():.3e};  aliased at fs = 1.19 span '
          f'{pb[np.abs(fb) > 1.19*span*kk/2].sum():.3e};  at 2 span {pb[np.abs(fb) > 2*span*kk/2].sum():.3e}')
labw = wf.make_waveform(wf.example_lab_like()); TL = tx.Transmitter(labw, cfg, A_in); fcl = tx.reference_frequency(labw, 'centre')
def accepted(fun):
    try: fun(); return 'accepted'
    except ValueError: return 'refused'
tl = np.arange(2000) / 600e6
print(f'lab-like EXAMPLE chirp: real RF samples at 600 MS/s: {accepted(lambda: TL.signal(tl))}  (guard: > {2*labw.f_max/1e9:.3f} GS/s)')
print(f'   envelope about the centre ({fcl/1e9:.4f} GHz) at 600 MS/s: {accepted(lambda: TL.complex_envelope(tl, fcl))};  at 500 MS/s: {accepted(lambda: TL.complex_envelope(np.arange(2000)/500e6, fcl))}')
print(f'   envelope about the start at 600 MS/s: {accepted(lambda: TL.complex_envelope(tl, labw.f_min))} (guard: > {2*(labw.f_max-labw.f_min)/1e6:.0f} MS/s)')
k = np.arange(-4000, 4000); g = gens[0][1]; T = tx.Transmitter(g, cfg, A_in)
d = T.complex_envelope(k/7.9e3, 3e3 + 7.9e3, strict=False) - T.complex_envelope(k/7.9e3, 3e3, strict=False)
print(f'reference modulo fs (sawtooth, fs = 7.9 kHz): max |s_hat(f_c + fs) - s_hat(f_c)| / A_out = {np.max(np.abs(d))/T.A_out:.1e}')
""")

md(r"""
**Reading.**
* Q6a: the lines do not stop at the edges of the grey span. Outside it lie 1.9 % (sawtooth), 1.1 % (triangle) and
  8.2 % (SFCW) of the envelope power, half on each side for these three examples (their $f_{env}(t)$ is
  antisymmetric about the middle of the sweep, which gives $|c_k|=|c_{-k}|$; it is not general: the reviewer measured
  7.2 : 1 for a sawtooth with idle, T9).
* Q6b: the aliased share falls as the rate grows but is never zero. At $f_s=1.1B_{span}$: 8.6e-3, 2.4e-3, 2.1e-2; at
  $2B_{span}$: 3.3e-4, 3.6e-7, 4.1e-4. The triangle falls fastest (its frequency has no jump).
* **The prediction "equal to the RF share to 2 digits" failed.** With $\varphi_0=0$ the ratios are 1.17 (sawtooth),
  0.99 (triangle), 1.06 (SFCW). The identity behind it was derived after the run and verified line by line (error
  $10^{-15}$): the real signal's lines (at every frequency, DC included) are
  $$X_{RF}(f)=\tfrac12\big[\hat E(f-f_c)+\hat E^*(-f-f_c)\big],$$
  where $\hat E$ are the envelope lines. The second term is the low-side tail of the envelope folded through 0 Hz
  (the negative-frequency image).
  * **The RF share depends on the carrier phase** (review T2, MAJOR). A phase $\alpha=\varphi_0+\theta$ rotates the two
    terms in opposite directions, so their cross term rotates by $2\alpha$. Printed for the sawtooth: ratio 1.172 at
    $\varphi_0=0$, 1.045 at $\pi/4$, 0.881 at $\pi/2$, and again 1.172 at $\pi$. The envelope share does not change.
    The TX phase $\theta$ acts exactly like $\varphi_0$ (tested). The printed phases are not the extremes: over all
    phases the ratio runs from 0.878 to 1.179 (re-verification U6).
  * The 17 % is this **interference** between direct and image lines. The power of the image term alone is only
    $3\times10^{-4}$ of the total (reviewer's decomposition).
  * So the prediction failed at $\varphi_0=0$ and would have passed at $\pi/4$: the first explanation ("the image
    tail is not negligible") was incomplete.
  * With $f_{min}$ = 20 kHz and 100 kHz the ratio is 1.002 and 1.0001 (sawtooth, $\varphi_0=0$, printed): the effect
    disappears when the signal is narrowband.
* **The shares depend on the time–bandwidth product $BT$** (review T7). Printed for the sawtooth at the same
  $T$ = 20 ms: outside the span 1.9e-2 ($BT$ = 70), 7.5e-3 (700), 2.6e-3 (7000); aliased at $f_s=1.19B_{span}$
  4.6e-3, 4.7e-4, 4.7e-5. The percentages above belong to $BT$ = 70 and **do not transfer to the GHz EXAMPLE**
  ($BT\approx10^7$), for which the reviewer's power-law extrapolation (not a computation, and the law is not yet
  asymptotic at $BT$ = 7000) gives roughly 7e-5 outside the span and 3e-8 aliased near 600 MS/s.
* The GHz EXAMPLE chirp: refused as real samples at 600 MS/s; its envelope about the centre passes the guard at
  600 MS/s and is refused at 500 MS/s; about the start it needs more than 1010 MS/s.
* Shifting the reference by exactly $f_s$ leaves the samples unchanged (to $10^{-11}$ of the amplitude).

**Interpretation.**
* The envelope shares do not change with $f_0$ or with the carrier phase: they depend on the sweep law and its
  time–bandwidth product. The RF "out-of-band" shares of NB-A §9e also contain the interference with the image
  term, which depends on how close the band is to 0 Hz **and on the carrier phase** (those values hold for
  $\varphi_0=0$, which is at or near their minimum: with other phases the share below $f_{min}$ reaches 1.65× and
  the aliased share 1.34× the NB-A values for the sawtooth; re-verification U3). An RF out-of-band share is therefore not a property of the waveform alone unless the signal is
  narrowband.
* The guard threshold is about the **instantaneous** frequency. It tells where the samples stop folding the sweep
  itself. It is a sufficient condition only for a band-limited envelope (CW). How much aliasing is acceptable is
  not defined in Stage 2 (carried from 1.6b S1).
* Complex samples at $f_s$ represent a band of width $f_s$, not $f_s/2$: that, and the removal of the carrier, is
  why 505 MS/s (complex) replaces 5.3 GS/s (real) as the **guard threshold** for the EXAMPLE chirp. That is
  1010 million real numbers per second (two per sample); band-pass sampling of the real signal could reach a
  similar rate. The samples here are computed analytically from the model, not acquired (review T12).

**Limits.** One exact period on a 1.024 MHz grid (discretization error of the shares below $10^{-5}$ relative,
increment 1.7). The $BT$ scaling is measured for the sawtooth without idle only; the GHz figures are an
extrapolation. A guard-accepted rate is not alias-free. No filter is applied anywhere: a real system band-limits before sampling (Stage 6).

""")

md(r"""
## 9. Q7 — What does an ideal transmit antenna do to the power?

**Model (ideal, gain only).** The input is the carrier power **at the antenna terminals**, $P_t=G_{PA}P_{in}$: the TX
output of section 5 (matched; the amplifier gain is already inside $P_t$ and is not applied again).

| Symbol | Unit | Definition |
|---|---|---|
| $\eta$ | – | radiation efficiency $=P_{rad}/P_t$, $0<\eta\le1$ |
| $P_{rad}$ | W | total radiated power $=\eta P_t$ (the rest, $(1-\eta)P_t$, is dissipated in the antenna) |
| $U_{max}$ | W/sr | peak radiation intensity (far field; an angular quantity, independent of range) |
| $D$ | –, dBi | directivity $=U_{max}/(P_{rad}/4\pi)\ge1$; $D=1$ (0 dBi) is the isotropic radiator |
| $G_t$ | –, dBi | transmit-antenna power gain $=U_{max}/(P_t/4\pi)=\eta D$ |
| EIRP | W, dBm | $4\pi U_{max}=G_tP_t$: the input power a lossless isotropic antenna would need for the same peak intensity |

**Sources.** The definition of the power gain is Richards §1.3.2 (PDF p. 48, text): the ratio of the peak radiation
intensity to that of a lossless isotropic antenna with the same input power, set by the pattern and by the losses.
Richards writes $G$ (one antenna for transmit and receive) and quotes gains in dB; $G_t$ and the unit dBi
(decibels relative to the isotropic radiator) are this project's notation. $D\ge1$ is a consequence of the
definition (a maximum is at least the mean over the sphere). Directivity, radiation
efficiency and EIRP are **not** defined in that section: they are the standard antenna-theory definitions (source
not consulted, so no equation is cited). $G_t=\eta D$ follows from the two definitions (DERIVED).

**Two gains of different nature.** $G_{PA}$ multiplies a real power. $G_t$ creates none: it says how the radiated
power is concentrated in the best direction.

**Prediction (validation record A1–A6, written before the computation).**
* Isotropic lossless antenna: $G_t=1$, $P_{rad}=P_t$, EIRP $=P_t$.
* $P_{rad}=\eta P_t\le P_t$ whatever the directivity; EIRP $=\eta D\,P_t$ exceeds $P_t$ as soon as $G_t>1$.
* In decibels each gain is counted once: EIRP[dBm] $=P_{in}$[dBm] $+G_{PA}$[dB] $+G_t$[dBi].
  EXAMPLE (0.3 V into 50 Ω, 13 dB, $D$ = 20 dBi, $\eta$ = 0.8): $P_t$ = 12.542 dBm, $G_t$ = 19.031 dBi,
  EIRP = 31.573 dBm = 1.437 W, while $P_{rad}$ = 14.37 mW.
* A lossy directive antenna with $\eta<1/D$ has $G_t<1$.
* The waveform is untouched: $f(t)$ and $\varphi_{TX}(t)$ are those at the antenna terminals.
""")

code(r"""
Tq = tx.Transmitter(gens[0][1], cfg, A_in)                              # P_in = 0.9 mW, G_PA = 13 dB (EXAMPLE)
iso = an.TransmitAntenna(Tq)                                            # lossless isotropic
dire = an.TransmitAntenna(Tq, an.AntennaConfig(directivity_dbi=20.0, efficiency=0.8))   # EXAMPLE directive antenna
dbm = tx.watts_to_dbm
print(f"{'':26s} {'isotropic, lossless':>22s} {'D = 20 dBi, eta = 0.8':>24s}")
for lab_, f_ in (('P_in  [dBm]', lambda a: dbm(a.transmitter.P_in)), ('P_t   [dBm] (terminals)', lambda a: dbm(a.P_t)),
                 ('G_t   [dBi]', lambda a: a.cfg.gain_dbi), ('P_rad [dBm]', lambda a: dbm(a.P_rad)),
                 ('EIRP  [dBm]', lambda a: a.eirp_dbm), ('EIRP  [W]', lambda a: a.eirp), ('P_rad [mW]', lambda a: a.P_rad*1e3),
                 ('U_max [mW/sr]', lambda a: a.U_max*1e3)):
    print(f'{lab_:26s} {f_(iso):22.4f} {f_(dire):24.4f}')
print('dB check (each gain once): P_in + G_PA + G_t =', round(dbm(Tq.P_in) + cfg.gain_db + dire.cfg.gain_dbi, 6), 'dBm; EIRP =', round(dire.eirp_dbm, 6), 'dBm')
fig, axs = plt.subplots(1, 2, figsize=(13, 3.9))
x = [0, 1, 2, 3]; labs = ['generator\n$P_{in}$', 'antenna terminals\n$P_t=G_{PA}P_{in}$', 'radiated\n$P_{rad}=\\eta P_t$', 'EIRP $=G_tP_t$\n(equivalent, not a flow)']
for a, col, lab_, dy in ((iso, 'C0', 'isotropic, lossless', 8), (dire, 'C1', 'D = 20 dBi, $\\eta$ = 0.8', -14)):
    y = [dbm(a.transmitter.P_in), dbm(a.P_t), dbm(a.P_rad), a.eirp_dbm]
    axs[0].plot(x[:3], y[:3], 'o-', color=col, label=lab_ + ': power flow')          # real powers, connected
    axs[0].plot(x[3:], y[3:], 's', color=col, mfc='none', ms=9, label=lab_ + ': EIRP')   # equivalent power, not connected
    for xi, yi in zip(x[2:], y[2:]): axs[0].annotate(f'{yi:.2f} dBm', (xi, yi), textcoords='offset points', xytext=(-18, dy), fontsize=8, color=col)
axs[0].axvline(2.5, color='0.6', lw=0.8, ls=':')
axs[0].set(xticks=x, xticklabels=labs, ylabel='power level [dBm]', xlim=(-0.3, 3.5), ylim=(-5, 38),
           title='Q7a: power flow (left) and EIRP (right) (EXAMPLE)'); axs[0].legend(fontsize=7, loc='upper left')
Dd = np.linspace(0, 40, 81)
for eta, col in ((1.0, 'C0'), (0.8, 'C1'), (0.5, 'C2')):
    ants = [an.TransmitAntenna(Tq, an.AntennaConfig(d_, eta)) for d_ in Dd]
    axs[1].plot(Dd, [a.eirp_dbm for a in ants], color=col, label=f'EIRP, $\\eta$ = {eta}')
    axs[1].plot(Dd, [dbm(a.P_rad) for a in ants], '--', color=col, label=f'$P_{{rad}}$, $\\eta$ = {eta}')
axs[1].axhline(dbm(Tq.P_t), color='k', lw=0.8, ls=':', label='$P_t$ at the terminals')
axs[1].set(xlabel='directivity D [dBi]', ylabel='power level [dBm]', title='Q7b: EIRP and radiated power vs directivity'); axs[1].legend(fontsize=7, ncol=2)
fig.tight_layout(); plt.show()
lossy = an.AntennaConfig(10.0, 0.05)
print(f'lossy directive EXAMPLE: D = 10 dBi, eta = 0.05 -> G_t = {lossy.gain:.2f} = {lossy.gain_dbi:.2f} dBi (below the isotropic reference)')
tg = np.arange(-2000, 2000) / 40e3
print('waveform through the antenna, bit-identical to the TX output (f, phase):',
      all(np.array_equal(an.TransmitAntenna(tx.Transmitter(g_, cfg, A_in), dire.cfg).inst_frequency(tg), g_.inst_frequency(tg)) and
          np.array_equal(an.TransmitAntenna(tx.Transmitter(g_, cfg, A_in), dire.cfg).phase(tg, model=m_), tx.Transmitter(g_, cfg, A_in).phase(tg, model=m_))
          for _, g_, m_ in gens))
""")

md(r"""
**Reading.**
* Table and Q7a: the connected points are real powers (generator, antenna terminals, radiated). The open squares
  to the right of the dotted line are the EIRP, which is not a further stage of the power flow. With the isotropic
  lossless antenna the three levels after the amplifier coincide (12.54 dBm). With
  the directive EXAMPLE, the radiated power drops to 11.57 dBm (14.37 mW, the 0.97 dB of loss) while the EIRP rises
  to 31.57 dBm (1.437 W). The decibel sum $P_{in}+G_{PA}+G_t$ reproduces the EIRP.
* Q7b: the dashed lines (radiated power) are flat: the directivity does not change how much power leaves the
  antenna. The solid lines (EIRP) rise by 1 dB per dB of directivity. Lower efficiency shifts both down by the same
  amount.
* The lossy EXAMPLE ($D$ = 10 dBi, $\eta$ = 0.05) has $G_t$ = 0.5 (−3.01 dBi): worse than the isotropic reference in
  its best direction.
* $f(t)$ and the phase are bit-identical to the TX output for the four waveforms.

**Interpretation.** An antenna is passive. It cannot radiate more than it receives at its terminals; it can only
send that power preferentially in some directions. The EIRP of 1.437 W is not a power present anywhere: it is the
power an *isotropic* radiator would need to look equally strong from the best direction. This is why the amplifier
gain and the antenna gain appear side by side in a link budget although they are physically different.

**Limits.**
* Ideal, gain only: $\eta$ and $D$ constant over the sweep, no pattern, no sidelobes, no polarization, boresight
  only, matched terminals. A real antenna's gain and match vary over a 505 MHz EXAMPLE sweep.
* Nothing is said about what arrives anywhere: range, power density at a target and propagation belong to Stage 3.
* $U_{max}$ is an angular (far-field) quantity in W/sr. Turning it into W/m² needs a range, which this stage does
  not have.

## 10. Q8 — How large is the gain of a directive antenna, estimated from its beamwidths?

A pattern is not modelled. The educational step from isotropic to directive uses two numbers only, the beamwidths.

* **Rule of thumb, Richards eq. (1.10)** (PDF p. 48, image read visually): $G\approx26{,}000/(\theta_3\phi_3)$ with the
  3-dB beamwidths in degrees, equivalently $7.9/(\theta_3\phi_3)$ with radians; "a rule of thumb for a typical
  antenna".
* **Uniform-beam idealization (DERIVED here).** A "top-hat" beam, used only for its peak value: all the radiated
  power spread evenly inside an angular rectangle of azimuth extent $\theta$ and elevation extent $\phi$, centred on
  the horizon, and nothing outside. Its solid angle is $\Omega_A=\theta\cdot2\sin(\phi/2)$ [sr] exactly, so
  $U_{max}=P_{rad}/\Omega_A$ and $D=4\pi/\Omega_A$. For narrow beams $\Omega_A\approx\theta\phi\,(1-\phi^2/24)$, and
  $D\approx4\pi/(\theta\phi)$, i.e. $41{,}253/(\theta\phi)$ with degrees. $\theta=2\pi$, $\phi=\pi$ is the whole sphere
  ($D=1$).
  * *Corrected after review 2.3 A-1 (MAJOR):* the first version used $\theta\phi$ as the solid angle for every angle.
    That is right only for narrow beams (0.14 dB low at 51°) and wrong for wide ones: its "whole sphere" test case
    actually covered 84 % of the sphere.

**Prediction (validation record A7–A9, written before the computation).**
* The two forms of (1.10) agree to the digits printed: 26,000 deg² = 7.92 rad².
* For narrow beams the rule of thumb is 26,000/41,253 = 0.630 (−2.0 dB) times the uniform-beam directivity.
  *Corrected after review 2.3 A-2:* the first prediction said "a constant factor for any beamwidths". With the
  small-angle formula that was true by construction (a ratio of two constants), so it tested nothing. With the exact
  solid angle the ratio is $0.630\cdot2\sin(\phi/2)/\phi$, which decreases for wide elevation extents.
* With (1.10): 1° × 1° gives 44.1 dBi; 40 dBi needs $\theta_3\phi_3$ = 2.6 deg² (1.6° × 1.6°); 10 dBi corresponds to
  2600 deg² (51° × 51°). Richards quotes typical gains from about 10 dB (fan beam) to about 40 dB (pencil beam).
""")

code(r"""
bw = np.geomspace(0.5, 60.0, 200)                                      # equal beamwidths theta_3 = phi_3 [deg]
g_rot = np.array([an.gain_rule_of_thumb(b, b) for b in bw])
d_uni = np.array([an.directivity_uniform_beam(np.radians(b), np.radians(b)) for b in bw])
fig, ax = plt.subplots(figsize=(7.5, 4))
ax.semilogx(bw, 10*np.log10(g_rot), label='rule of thumb, Richards eq. (1.10)')
ax.semilogx(bw, 10*np.log10(d_uni), '--', label=r'uniform (top-hat) beam, $4\pi/(\theta\cdot2\sin(\phi/2))$')
ax.axhspan(10, 40, color='0.92', label='typical radar antennas (Richards p. 49)')
ax.plot([1.0], [10*np.log10(an.gain_rule_of_thumb(1, 1))], 'ko'); ax.annotate('1° × 1°: 44.1 dBi', (1.0, 44.15), textcoords='offset points', xytext=(8, 2), fontsize=8)
ax.set(xlabel='beam angle [degrees]: 3-dB beamwidths for the rule of thumb; full extents for the top-hat beam', ylabel='gain or directivity [dBi]', title='Q8: gain estimated from the beamwidths')
ax.legend(fontsize=8); fig.tight_layout(); plt.show()
print('26,000 deg^2 in rad^2 =', round(26000*(np.pi/180)**2, 4), ' (Richards prints 7.9)')
print('narrow-beam limit of rule of thumb / uniform beam = 26,000/41,253 =', round(26000/(4*np.pi*(180/np.pi)**2), 4), '=', round(10*np.log10(26000/(4*np.pi*(180/np.pi)**2)), 3), 'dB')
for b_ in (1.0, 10.0, 30.0, 51.0, 60.0):
    r_ = an.gain_rule_of_thumb(b_, b_) / an.directivity_uniform_beam(np.radians(b_), np.radians(b_))
    print(f'  beam {b_:4.0f} deg x {b_:4.0f} deg: ratio = {r_:.4f} = {10*np.log10(r_):6.3f} dB;  small-angle solid angle theta*phi is {100*(np.radians(b_)/(2*np.sin(np.radians(b_)/2)) - 1):.2f} % too large')
print('circular top-hat beam of full angle theta (narrow): D = 16/theta^2, rule of thumb / D =', round(26000*(np.pi/180)**2/16, 4), '=', round(10*np.log10(26000*(np.pi/180)**2/16), 2), 'dB')
for th_, ph_ in ((1.0, 1.0), (1.6, 1.6), (51.0, 51.0), (2.0, 30.0)):
    g_ = an.gain_rule_of_thumb(th_, ph_)
    print(f'beam {th_:5.1f} deg x {ph_:5.1f} deg: rule of thumb G = {g_:9.1f} = {10*np.log10(g_):6.2f} dBi;  uniform beam D = {10*np.log10(an.directivity_uniform_beam(np.radians(th_), np.radians(ph_))):6.2f} dBi')
""")

md(r"""
**Reading.** Both curves fall by 20 dB per decade of beamwidth (the gain goes as one over the beam solid angle). They
are 2.0 dB apart for narrow beams; the gap grows slowly for wide ones (2.15 dB at 51°, 2.21 dB at 60°, printed),
because the exact solid angle of the rectangle is smaller than $\theta\phi$ (by 3.4 % at 51°). A 1° pencil beam is at
44.1 dBi by the rule of thumb; beams of 1.6° give 40 dBi; the 10 dBi end of Richards' typical range corresponds to
beams of about 51°. A 2° × 30° fan beam is at 26.4 dBi.

**Interpretation.** Gain is concentration: halving both beamwidths gives four times the gain (+6 dB). The rule of
thumb sits below the ideal uniform beam. A plausible reading, **not derived here and not stated by Richards**, is that
real patterns put part of the power in sidelobes and in the skirts of the mainlobe and have some loss. The size of
the gap is not a physical constant: it depends on the shape assumed for the ideal beam (2.0 dB for the rectangle,
3.05 dB for a circular top-hat beam of the same full angle, printed).

**Using a rule-of-thumb gain in the model.** `AntennaConfig` takes $D$ and $\eta$ separately; the rule of thumb gives
only their product $G_t$. `AntennaConfig.from_gain(G_dBi, eta)` sets $D=G_t/\eta$ for an efficiency that the user must
assume.

**Limits.**
* (1.10) is an approximation for "a typical antenna" and for narrow beams; at 51° it is far outside that intent, and
  the numbers there only show where the typical range ends. The function refuses beams for which it would give
  $G<1$ ($\theta_3\phi_3>26{,}000$ deg²).
* The top-hat beam is an idealized pattern used only for its peak value; no pattern is evaluated at any angle.
* **The two curves do not share an abscissa by physics, only by convention** (re-verification X4). The rule of
  thumb takes 3-dB beamwidths; the top-hat beam has no 3-dB width, only a full extent. The figure sets the two equal.
  With another convention the gap between the curves would be different.
* "Exact solid angle" refers to this region only: an azimuth–elevation rectangle centred on the horizon. Its two
  arguments are not interchangeable (2° × 30° and 30° × 2° differ by 0.05 dB), and a beam centred at elevation
  $\epsilon_0$ would have $\Omega\cos\epsilon_0$, which is not modelled (X3).
* Units are not checked: the rule of thumb takes degrees, the top-hat beam radians, `from_gain` dBi.
* The rule of thumb gives a *gain* (losses included, by Richards' definition), the uniform beam a *directivity*;
  comparing them mixes the two, which is acceptable only at this educational level.
* Beamwidth–aperture relations (Richards eq. (1.9)), sidelobes and patterns are not modelled.

""")

md(r"""
## 11. Q9 — The whole transmit chain: what changes along it, and what does not?

The blocks of sections 3–10 are now used together, through `TransmitChain` (a composition of the validated blocks;
it adds no physics):

$$\underbrace{A_{in}\cos\varphi_{gen}(t)}_{\text{generator (Stage 1)}}\ \xrightarrow{\ G_{PA},\ \theta\ }\
\underbrace{s_{TX}(t)=gA_{in}\cos(\varphi_{gen}(t)+\theta)}_{\text{antenna terminals},\ P_t=G_{PA}P_{in}}\ \xrightarrow{\ \eta,\ D\ }\
P_{rad}=\eta P_t,\quad \mathrm{EIRP}=\eta D\,P_t .$$

The complex envelope $\hat s=A_{out}e^{j(\varphi_{gen}+\theta-2\pi f_ct)}$ is a second representation of the same
terminal voltage, not a further block.

**Assumptions:** one matched reference impedance $R_{load}$ at the TX input, the TX output and the antenna terminals;
gain, insertion phase, efficiency and directivity independent of frequency; no delay; boresight only.

**Prediction (validation record C1–C11, written before the computation).**
* $f(t)$ is the generator's, bit for bit, for the four waveforms; the phase differs from the generator's by the
  constant $\theta$ only.
* The power budget is the same for the four waveforms (they all have a constant envelope). EXAMPLE: $P_{in}$ = 0.9 mW,
  $P_t$ = 17.957 mW, $P_{rad}$ = 14.366 mW, $P_{loss}$ = 3.591 mW, EIRP = 1.4366 W.
* RF and envelope agree in signal, $\mathrm{Re}\{\hat s e^{j2\pi f_ct}\}=s_{TX}$, and in power:
  $$p(t)=\frac{s_{TX}^2}{R_{load}}=\frac{|\hat s|^2}{2R_{load}}+\frac{\mathrm{Re}\{\hat s^2e^{j4\pi f_ct}\}}{2R_{load}} .$$
  The first term is $P_t$ at every instant; the second is a ripple at twice the instantaneous frequency.
* Unity chain (0 dB, $\theta$ = 0, isotropic lossless antenna): the output is the generator signal bit for bit and
  EIRP = $P_{in}$.
""")

code(r"""
ant_cfg = an.AntennaConfig(directivity_dbi=20.0, efficiency=0.8)        # EXAMPLE antenna
chains = [(name, g_, m_, ch.TransmitChain(g_, cfg, ant_cfg, A_in)) for name, g_, m_ in gens]
fs = 40e3; t = np.arange(0, int(20e-3*fs)) / fs
fig, axs = plt.subplots(3, 4, figsize=(16, 8.6))
print(f"{'':9s} {'f == f_gen':>11s} {'max|phi-phi_gen-theta|':>24s} {'max|Re{env e^(j2pi fc t)}-s|/A_out':>36s} {'max|p - (P_t + ripple)|/P_t':>30s}")
for j, (name, g_, m_, c) in enumerate(chains):
    b = c.budget(); fc = tx.reference_frequency(g_, 'centre')
    s_tx = c.signal(t, fs=fs, model=m_); env = c.complex_envelope(t, fc, strict=False, model=m_)
    axs[0, j].plot(t*1e3, g_.inst_frequency(t)/1e3, lw=3, alpha=0.4, label='generator'); axs[0, j].plot(t*1e3, c.inst_frequency(t)/1e3, 'k--', lw=1, label='chain')
    axs[0, j].set(title=f'Q9a {name}: f(t), 20 ms', xlabel='t [ms]', ylabel='f [kHz]' if j == 0 else ''); axs[0, j].legend(fontsize=7)
    axs[1, j].plot(t*1e3, g_.signal(t, A=A_in, fs=fs, model=m_), lw=0.8, label=r'$s_{gen}$'); axs[1, j].plot(t*1e3, s_tx, lw=0.8, label=r'$s_{TX}$')
    axs[1, j].set(title=f'{name}: RF voltage, first 3 ms', xlabel='t [ms]', ylabel='voltage [V]' if j == 0 else '', xlim=(0, 3)); axs[1, j].legend(fontsize=7, loc='upper right')
    axs[2, j].plot(t*1e3, env.real, label='I'); axs[2, j].plot(t*1e3, env.imag, label='Q'); axs[2, j].plot(t*1e3, np.abs(env), 'k:', label=r'$|\hat s|$')
    axs[2, j].set(title=f'{name}: envelope about {fc/1e3:.2f} kHz, 20 ms', xlabel='t [ms]', ylabel='envelope [V]' if j == 0 else ''); axs[2, j].legend(fontsize=7, loc='lower right')
    pg = g_.phase(t, model=m_)
    rec = (env*np.exp(2j*np.pi*(fc*t))).real
    ripple = (env*env*np.exp(4j*np.pi*(fc*t))).real / (2*b.R_load)
    print(f'{name:9s} {str(np.array_equal(c.inst_frequency(t), g_.inst_frequency(t))):>11s} {np.max(np.abs(c.phase(t, model=m_) - pg - cfg.phase_rad)):24.1e} '
          f'{np.max(np.abs(rec - s_tx))/b.A_out:36.1e} {np.max(np.abs(s_tx**2/b.R_load - (np.abs(env)**2/(2*b.R_load) + ripple)))/b.P_t:30.1e}')
fig.tight_layout(); plt.show()
buds = [c.budget() for *_, c in chains]
print('budget identical for the four waveforms:', all(b_ == buds[0] for b_ in buds))
b = buds[0]
for lab_, nm in (('P_in  (generator)', 'P_in'), ('P_t   (antenna terminals)', 'P_t'), ('P_rad (radiated)', 'P_rad'), ('P_loss (antenna)', 'P_loss'), ('EIRP  (equivalent)', 'eirp')):
    print(f'  {lab_:28s} {getattr(b, nm)*1e3:12.4f} mW  {b.dbm(nm):8.3f} dBm')
print(f'  G_PA = {b.gain_pa_db} dB, D = {b.directivity_dbi} dBi, eta = {b.efficiency}, G_t = {b.gain_t_dbi:.3f} dBi, R_load = {b.R_load} ohm; P_rad + P_loss - P_t = {b.P_rad + b.P_loss - b.P_t:.1e} W')
fig, axs = plt.subplots(1, 2, figsize=(13, 3.8))
c = chains[0][3]; g_ = chains[0][1]; fc = tx.reference_frequency(g_, 'centre'); tt = np.arange(0, int(3e-3*400e3)) / 400e3
env = c.complex_envelope(tt, fc, strict=False); s_tx = c.signal(tt, strict=False)
axs[0].plot(tt*1e3, s_tx**2/b.R_load*1e3, label=r'$p(t)=s_{TX}^2/R_{load}$')
axs[0].plot(tt*1e3, np.abs(env)**2/(2*b.R_load)*1e3, 'k', lw=1.5, label=r'$|\hat s|^2/(2R_{load})=P_t$')
axs[0].plot(tt*1e3, (env*env*np.exp(4j*np.pi*(fc*tt))).real/(2*b.R_load)*1e3, 'C3', lw=0.8, label=r'ripple $\mathrm{Re}\{\hat s^2e^{j4\pi f_ct}\}/(2R_{load})$')
axs[0].set(xlabel='t [ms]', ylabel='power [mW]', ylim=(-22, 58), title='Q9b: instantaneous RF power = envelope power + ripple (sawtooth)'); axs[0].legend(fontsize=7, loc='upper right', ncol=3)
x = [0, 1, 2]; y = [b.dbm('P_in'), b.dbm('P_t'), b.dbm('P_rad')]
axs[1].plot(x, y, 'o-', label='power flow (all four waveforms)'); axs[1].plot([3], [b.dbm('eirp')], 's', mfc='none', ms=9, label='EIRP (equivalent, not a flow)')
for xi, yi in zip(x + [3], y + [b.dbm('eirp')]): axs[1].annotate(f'{yi:.2f} dBm', (xi, yi), textcoords='offset points', xytext=(-20, 8), fontsize=8)
axs[1].axvline(2.5, color='0.6', lw=0.8, ls=':')
axs[1].set(xticks=[0, 1, 2, 3], xticklabels=['generator\n$P_{in}$', 'antenna terminals\n$P_t$', 'radiated\n$P_{rad}$', 'EIRP'], ylabel='power level [dBm]',
           xlim=(-0.4, 3.5), ylim=(-5, 38), title='Q9c: power budget of the chain (EXAMPLE)'); axs[1].legend(fontsize=8, loc='upper left')
fig.tight_layout(); plt.show()
u = ch.TransmitChain(gens[0][1], None, None, A_in)
print('unity chain: signal bit-identical to the generator:', np.array_equal(u.signal(t, fs=fs), gens[0][1].signal(t, A=A_in, fs=fs)),
      '; EIRP == P_rad == P_t == P_in:', u.budget().eirp == u.budget().P_rad == u.budget().P_t == u.budget().P_in)
""")

md(r"""
**Reading.**
* Q9a (3 × 4 panels). Top row (20 ms): the chain's $f(t)$ lies exactly on the generator's for the sawtooth,
  triangle, CW and SFCW (the table prints `True`). Middle row (first 3 ms): the TX voltage is the generator voltage
  scaled by 4.47 and advanced by 0.7 rad. Bottom row (20 ms): the envelope about the band centre has constant
  magnitude $A_{out}$ = 1.34 V. For the sawtooth and the triangle the I and Q slow down and reverse where $f$ crosses
  the centre. The SFCW frequency never equals its centre (2.75 kHz lies between two steps): its envelope turns one
  way on the steps below the centre and the other way above it. For CW (whose centre is its own frequency) I and Q
  are constants.
* Table: the phase differs from the generator's by $\theta$ to rounding (at most $2\times10^{-14}$ rad); the RF signal
  is recovered from the envelope to $4\times10^{-15}$ of the amplitude and the power identity holds to
  $7\times10^{-15}$ of $P_t$.
* The budget is identical for the four waveforms, as printed: −0.458, 12.542, 11.573 and 31.573 dBm for $P_{in}$,
  $P_t$, $P_{rad}$ and the EIRP, with 3.59 mW lost in the antenna; $P_{rad}+P_{loss}=P_t$ exactly here.
* Q9b: the instantaneous RF power swings between 0 and $2P_t$; the envelope power is the flat line at $P_t$; their
  difference is the ripple, whose frequency rises with the chirp.
* Q9c: the three connected points are powers that flow; the EIRP is the equivalent level.
* The unity chain reproduces the generator bit for bit.

**Interpretation.** Along the ideal transmit chain the *waveform* (frequency law, repetition, steps, phase
continuity) is untouched; only three constants act on it: the amplitude gain $g$, the insertion phase $\theta$, and,
for the directional strength, $\eta D$. Conversely the *powers* do not depend on which of the four waveforms is
transmitted. This separation is what lets later stages treat "what is transmitted" as the Stage 1 waveform plus a
short list of constants. The envelope gives $P_t$ at every instant, without the finite-record deviation of
section 4, because the double-frequency ripple is exactly the part the envelope leaves out. This is true by
definition of the model's envelope ($|\hat s|=A_{out}$); it says nothing about an envelope *estimated* from a finite
record of a real signal (review 2.4 G-8).

**Limits.**
* Every block is ideal (sections 3, 9). In a real chain the gain, the insertion phase, the match and the antenna
  gain vary over the sweep, so the waveform is not passed unchanged and the powers depend on the frequency.
* The chain ends at the antenna. Nothing is computed at a range, at a target or at a receiver (Stage 3 onwards).
* The examples are educationally scaled (kHz carriers). The budget numbers are EXAMPLES, not a link budget of the
  laboratory radar.

## 12. Valid domain of this block (documented)

| Quantity | Domain | Basis |
|---|---|---|
| `gain_db` | finite real scalar (negative = loss); in a `TransmitChain`, also such that every gain and power stays finite, nonzero and not subnormal in float64 (about ±3000 dB, depending on the amplitude, the load and the antenna; refused otherwise, review 2.4 G-4 and final verification Y3, Y4) | `TxConfig` validation; ideal, frequency independent |
| `phase_rad` | finite real scalar [rad] | same rules as `phi0` (Stage 1, P1/P2) |
| `R_load` | finite, > 0 Ω | matched-system assumption |
| `A_in` | finite real scalar ≥ 0 V | linear, no compression |
| time instants | as the Stage 1 generator: real, $|t|<t_{lim}$ for chirp/SFCW, non-finite → NaN | inherited (increment 1.7) |
| sampling | as the generator: same $f_{max}$, same `sampling_guard` (a threshold on the instantaneous frequency, not a sufficient condition for swept carriers) | inherited (1.6b S1) |
| reference $f_c$ (2.2) | finite real scalar ≥ 0 Hz, chosen by the user | convention of the representation; the envelope is exact for any $f_c$ |
| complex-envelope samples (2.2) | $f_s>2\max|f-f_c|$ and largest gap $<1/(2\max|f-f_c|)$ (no rule for CW about $f_0$) | threshold on the instantaneous envelope frequency; not a sufficient condition for the swept envelopes (section 8) |
| antenna directivity (2.3) | finite real scalar ≥ 0 dBi ($D\ge1$) | a maximum is at least the mean over the sphere; ideal, frequency independent |
| antenna radiation efficiency (2.3) | $0<\eta\le1$ | passive antenna |
| beamwidths for the gain estimates (2.3) | rule of thumb: refused if not > 0 or if $\theta_3\phi_3>26{,}000$ deg² (a refusal bound, **not** a validity range: the rule is for narrow beams, which is this project's reading of "a typical antenna"); top-hat beam: $0<\theta\le2\pi$, $0<\phi\le\pi$ rad | rule of thumb meant for narrow beams; exact solid angle for the top-hat beam |
| envelope phase precision (2.2) | absolute error ≲ $4\varepsilon(|\varphi|+P+2\pi(f_{max}+f_c)|t|)$ | subtraction (section 7); tested against exact rationals for the continuous-phase models; 'reset'/'coherent' by the reviewers' references |
""")

code(r"""
checks = []
def chk(name, ok, detail): checks.append((name, 'PASS' if ok else 'FAIL', detail))
fs = 40e3; t = np.arange(-2000, 2000) / fs
for name, g, m in gens:
    T = tx.Transmitter(g, cfg, A_in)
    chk(f'{name}: f_TX == f_gen (bitwise)', np.array_equal(T.inst_frequency(t), g.inst_frequency(t)), 'P1')
    pg = g.phase(t, model=m)
    chk(f'{name}: phi_TX - phi_gen = theta to eps(|phi|+|theta|)',
        bool(np.all(np.abs(T.phase(t, model=m) - pg - cfg.phase_rad) <= EPS*(np.abs(pg) + cfg.phase_rad))), 'P2')
    U = tx.Transmitter(g, tx.TxConfig(), A_in)
    chk(f'{name}: 0 dB, theta = 0 bit-identical to the generator', np.array_equal(U.signal(t, fs=fs, model=m), g.signal(t, A=A_in, fs=fs, model=m)), 'P4')
for name, W, e, b in rows:
    chk(f'{name}: |eps_W| <= derived bound (one repetition)', abs(e) <= b, f'{e:+.2e} vs {b:.2e}')
chk('1 V into 50 ohm = 10 dBm', abs(tx.watts_to_dbm(tx.sine_power(1.0, 50.0)) - 10.0) <= 1e-12, 'anchor')
chk('max instantaneous power = 2 P_t', T.p_inst_max == 2*T.P_t, 'P9')
chk('cascade: dB sum', abs(levels[2] - levels[0] - 13.5) <= 1e-12, f'{levels[2] - levels[0]:.12f} dB')
ref = False
try:
    tx.Transmitter(wf.example_cw_lab_like(), cfg).signal(np.arange(100) / 1e6)
except ValueError:
    ref = True
chk('GHz CW through the TX not sampled at 1 MHz (inherited guard)', ref, 'ValueError raised')
tg = np.arange(-2000, 2000) / fs
for name, g, m in gens:
    T = tx.Transmitter(g, cfg, A_in); fc = tx.reference_frequency(g, 'centre')
    e = T.complex_envelope(tg, fc, strict=False, model=m); ph = np.abs(T.phase(tg, model=m))
    tol = T.A_out*(4*EPS*(ph + 2*np.pi*fc*np.abs(tg)) + 8*EPS)
    chk(f'{name}: Re{{s_hat exp(j 2 pi f_c t)}} = s_TX (f_c = centre)', bool(np.all(np.abs(tx.real_from_envelope(e, tg, fc) - T.signal(tg, fs=fs, model=m)) <= tol)), 'E1')
    chk(f'{name}: f_env = f - f_c (bitwise)', np.array_equal(T.envelope_frequency(tg, fc), g.inst_frequency(tg) - fc), 'E3')
chk('GHz chirp: RF refused, envelope about the centre accepted at 600 MS/s, refused at 500 MS/s',
    [accepted(lambda: TL.signal(tl)), accepted(lambda: TL.complex_envelope(tl, fcl)), accepted(lambda: TL.complex_envelope(np.arange(2000)/500e6, fcl))] == ['refused', 'accepted', 'refused'], 'E7')
chk('reference defined modulo fs on a uniform grid', float(np.max(np.abs(d))) <= 1e-10, 'E5')
chk('isotropic lossless antenna: EIRP = P_rad = P_t (exact)', iso.eirp == Tq.P_t and iso.P_rad == Tq.P_t, 'A1')
chk('P_rad = eta P_t <= P_t, independent of D', all(abs(an.TransmitAntenna(Tq, an.AntennaConfig(d_, 0.8)).P_rad - 0.8*Tq.P_t) <= 4*EPS*Tq.P_t for d_ in (0.0, 20.0, 40.0)), 'A3')
chk('EIRP[dBm] = P_in[dBm] + G_PA[dB] + G_t[dBi] (each gain once)', abs(dire.eirp_dbm - (dbm(Tq.P_in) + cfg.gain_db + dire.cfg.gain_dbi)) <= 1e-12, f'{dire.eirp_dbm:.3f} dBm')
chk('EXAMPLE EIRP = 31.573 dBm, P_rad = 14.37 mW', abs(dire.eirp_dbm - 31.573) <= 5e-4 and abs(dire.P_rad*1e3 - 14.37) <= 5e-3, 'A4')
chk('rule of thumb / uniform beam -> 0.630 for narrow beams (1 deg), smaller at 51 deg', abs(an.gain_rule_of_thumb(1, 1)/an.directivity_uniform_beam(np.radians(1), np.radians(1)) - 0.6303) <= 1e-4
    and an.gain_rule_of_thumb(51, 51)/an.directivity_uniform_beam(np.radians(51), np.radians(51)) < 0.615, 'A8 (corrected)')
chk('uniform beam over the whole sphere (2 pi x pi) is isotropic', abs(an.directivity_uniform_beam(2*np.pi, np.pi) - 1.0) <= 4*EPS, 'A-1')
tgc = np.arange(-2000, 2000) / 40e3
for name, g_, m_, c_ in chains:
    chk(f'{name}: chain f == generator f, phase - generator phase = theta', np.array_equal(c_.inst_frequency(tgc), g_.inst_frequency(tgc)) and
        bool(np.all(np.abs(c_.phase(tgc, model=m_) - g_.phase(tgc, model=m_) - cfg.phase_rad) <= EPS*(np.abs(g_.phase(tgc, model=m_)) + cfg.phase_rad))), 'C1, C2')
chk('chain budget identical for the four waveforms', all(b_ == buds[0] for b_ in buds), 'C6')
chk('chain EXAMPLE budget: P_t 17.957 mW, P_rad 14.366 mW, EIRP 1.4366 W', abs(buds[0].P_t*1e3 - 17.957) <= 5e-4 and abs(buds[0].P_rad*1e3 - 14.366) <= 5e-4 and abs(buds[0].eirp - 1.4366) <= 5e-5, 'C5')
chk('unity chain = generator (bitwise), EIRP = P_in', np.array_equal(u.signal(t, fs=fs), gens[0][1].signal(t, A=A_in, fs=fs)) and u.budget().eirp == u.budget().P_in, 'C10')
for c in checks: print(f'[{c[1]}] {c[0]}  ({c[2]})')
print('ALL PASS' if all(c[1] == 'PASS' for c in checks) else 'SOME CHECKS FAILED')
""")

md(r"""
## 13. Verification summary (SYNTHETIC)

The checks above repeat, inside the notebook, the main claims tested in `tests/test_nb_b1_tx.py` (17 tests; oracles:
closed forms, independently written phases, scipy quadrature) and `tests/test_nb_b1_envelope.py` (9 tests; oracles:
the real signal, central differences, exact rational arithmetic, DFT line spectra) and
`tests/test_nb_b1_antenna.py` (oracles: the definitions evaluated by hand, decibel identities, a numerical
solid-angle integral) and `tests/test_stage2_chain.py` (the Stage 2 integration tests: generator → amplifier →
envelope → antenna for the four waveforms and every phase model). Validation
records: `docs/reviews/2.1_tx_amplifier_validation.md`, `docs/reviews/2.2_complex_envelope_validation.md`,
`docs/reviews/2.3_antenna_validation.md`, `docs/reviews/2.4_chain_validation.md`. This is numerical consistency of a model, not a measurement of a
transmitter.

## 14. Limitations and what to study next

* The TX is ideal: frequency-independent gain and phase, linear, noiseless, no delay, matched. A real power amplifier
  has gain and phase that vary over the sweep, compression, noise and phase noise. None is modelled, and they are not
  part of the documented Stage 2 scope.
* $P_t$ is the carrier-cycle average (a convention). A finite record's average differs by $O(1/(fW))$: percent level
  at the kHz educational scale, below $4\times10^{-9}$ at the GHz EXAMPLE.
* $G_{PA}$ (electronics) and $G_t$ (antenna) are different gains: the first multiplies a real power, the second
  only concentrates the radiated power.
* Antenna (2.3): ideal and gain only. No pattern, sidelobes, polarization, frequency dependence or mismatch; the
  gain estimate from beamwidths is a rule of thumb. EIRP and $U_{max}$ describe the transmitter side only: nothing
  is computed at a range or at a target (Stage 3).
* No value here is a laboratory specification; 50 Ω, 13 dB and 0.3 V are EXAMPLES.
* Integrated chain (2.4): a composition of the ideal blocks, with their limitations and no others. It ends at the
  antenna (terminal voltage, radiated power, EIRP).
  * The chain's two blocks cannot be replaced, and a chain whose antenna has been re-bound to another transmitter
    refuses to work. The attributes *inside* the blocks (input amplitude, configurations, waveform) can still be
    reassigned after construction: the chain then follows the new values, but they bypass the checks made at
    construction. Build a new chain instead.
  * A `PowerBudget` is an immutable snapshot of one state; an earlier budget does not follow later changes.
  * The chain refuses gains or powers that float64 cannot represent accurately (overflow, zero, subnormal), which
    is conservative. The accepted range of $G_{PA}$ depends on $A_{in}$, $R_{load}$, $D$ and $\eta$ and is not
    symmetric (−3045.5 … +3082.5 dB for 1 V, 50 Ω and an isotropic lossless antenna, a reviewer's measurement). A
    power of 0 W has no dBm value.
* Complex envelope (2.2): $f_c$ is a convention; the envelope phase is formed by subtraction, so its absolute
  precision is that of the RF phase (not better); the swept envelopes are not band-limited to their span, and no
  acceptable aliasing level is defined; a guard-accepted rate is not alias-free. No receiver or I/Q demodulator is
  modelled.

**Study (Richards, 2nd ed.):**
* §4.1 (PDF p. 226–227): eqs. (4.1)–(4.3), the waveform, its complex equivalent and the complex envelope (read
  visually for 2.2);
* §1.3.3 (PDF p. 53–55): eqs. (1.17)–(1.21), the real band-pass signal, the I and Q channels and the complex
  exponential representation (read visually for 2.2);
* §1.4.1 (PDF p. 58–59): average power of a real sinusoid;
* §2.2.1 (PDF p. 90–93): the radar range equation, where $P_t$ and the antenna gain $G$ (written $G^2$) appear;
  eqs. (2.8) and (2.11) were read visually by both 2.1 reviewers (the rest of the equation images:
  NEEDS_VISUAL_VERIFICATION);
* §1.3.2 (PDF p. 45–49): antennas; the definition of power gain (p. 48, text) and eqs. (1.9)–(1.12) (read visually
  for 2.3; (1.11) and (1.12), the effective aperture, belong to reception).
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
    "language_info": {"name": "python"},
    "colab": {"provenance": []}})
OUT.write_text(nbf.writes(nb), encoding="utf-8")
print("wrote", OUT)
