"""Generator for notebooks/NB-A_waveform_vco.ipynb. Edit THIS file, never the notebook.

Run:  .venv\\Scripts\\python.exe notebooks/build/build_nb_a.py
"""
import sys
from pathlib import Path
import nbformat as nbf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _first_cell import import_cell      # shared first cell: project import + provenance check (no computation)

OUT = Path(__file__).resolve().parents[1] / "NB-A_waveform_vco.ipynb"
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# NB-A — Waveform generator and VCO

**Block:** control voltage $v(t)$ → VCO → instantaneous frequency $f(t)$ → phase $\varphi(t)$ → TX signal $s(t)$

**Questions this notebook answers**
1. What does the VCO control voltage physically represent?
2. How are instantaneous frequency and phase related, and how do we *verify* it numerically?
3. What does the transmitted chirp look like, and how does its spectrum evolve in time?
4. Why is the phase of a real oscillator continuous even when the frequency jumps?
5. What changes when the bandwidth $B$ or the chirp duration $T_c$ changes?
6. Why can we not simply sample a 2.15–2.65 GHz (EXAMPLE) chirp in a simulation, and what do we do instead?
7. What happens when the TX signal is sampled too slowly (aliasing)?
8. What does a sampled grid see exactly at a chirp boundary? (section 9b)
9. What is the constant-frequency CW reference, and in what sense is it the $B\to0$ limit of the chirp? (section 9c)
10. What is a stepped-frequency CW waveform, and why must its phase convention be stated? (section 9d)
11. Sawtooth, triangle, SFCW and CW with matched span: what becomes equal and what still differs? (section 9e)

> Every number in this notebook is **SYNTHETIC** (numerical model output). Agreement between the
> closed-form model and numerical integration is *numerical consistency*, not experimental validation.

**Colab:** open this notebook from the repository (badge in the README). The first code cell clones
https://github.com/diegosrg24/fmcw-edusim once per Colab session to import the `fmcwsim` package.

**Which `fmcwsim` is used?** The first code cell always imports the package from the project copy that contains
this notebook (never an installed or previously loaded one), prints its path, version, source fingerprint and git
revision where there is one, and stops if the sources differ from those this notebook was built with. A run on
this computer is a *local* run; only a run inside Google Colab is a Colab run.
""")

code(import_cell() + r"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import spectrogram
from fmcwsim import waveform as wf
plt.rcParams.update({'figure.dpi': 100, 'axes.grid': True, 'grid.alpha': 0.3})
print('fmcwsim', fmcwsim.__version__)
""")

md(r"""
## 1. Model, equations and assumptions

**VCO tuning law (model).** A voltage-controlled oscillator converts a control voltage into a frequency.
In the *linear* model
$$f(t) = f_0 + K_v\,\big(v(t) - V_0\big) \qquad [\mathrm{Hz}],$$
where $K_v$ [Hz/V] is the tuning sensitivity. A sweep of bandwidth $B$ therefore needs a voltage swing
$V_{pp} = B/K_v$.

**Phase and frequency (exact definition).** Instantaneous frequency is the time derivative of phase
divided by $2\pi$ (Richards, *Fundamentals of Radar Signal Processing*, 2nd ed., §4.6.1, PDF p. 265;
equation images visually verified in review 1.3: (4.83) $x(t)=\cos(\pi\frac{\beta}{\tau}t^2)$, $0\le t\le\tau$;
(4.84) $x(t)=e^{j\pi\beta t^2/\tau}=e^{j\theta(t)}$; (4.85) $F_i(t)=\frac{1}{2\pi}\frac{d\theta}{dt}=\frac{\beta}{\tau}t$ Hz.
Richards describes a single *baseband* LFM pulse of swept bandwidth $\beta$ (signed) and duration $\tau$;
here $B>0$ and $T_c$ play those roles ($S=B/T_c \leftrightarrow \beta/\tau$), and the start frequency $f_0$, the
repetition, the idle time and the triangle are this simulator's extensions, not Richards' equations.
$V_{pp}=B/K_v$ and the $\varphi_0$-invariance below are derived from this model, not quoted from Richards.):
$$f(t) = \frac{1}{2\pi}\frac{d\varphi}{dt} \quad\Longleftrightarrow\quad \varphi(t) = \varphi(0) + 2\pi\!\int_0^t f(u)\,du .$$

**Sawtooth** (local time $\tau\in[0,T_{rep})$, $T_{rep}=T_c+T_{idle}$, slope $S=B/T_c$):
$$f(\tau)=\begin{cases} f_0 + S\tau, & \tau<T_c\\ f_0, & \tau\ge T_c\end{cases}\qquad
\varphi(\tau)=\varphi_n + 2\pi\Big(f_0\tau + \tfrac{1}{2}S\tau^2\Big)\ \text{on the ramp.}$$

**Triangle** (period $2T_c$): up-ramp $f_0+S\tau$, down-ramp $f_0+B-S(\tau-T_c)$.

**Transmitted signal:** $s(t)=A\cos\varphi(t)$.

| Assumption | Type |
|---|---|
| $K_v$ constant (linear VCO) | educational simplification (real VCOs are nonlinear) |
| instantaneous voltage reset at ramp end | educational simplification |
| no phase noise, constant amplitude | educational simplification |
| $f = \frac{1}{2\pi}\dot\varphi$ | exact definition |
| phase continuity of a physical oscillator ("vco" model) | physical property of an integrator |
| phase reset each repetition ("reset" model) | textbook idealization, shown for comparison only |
""")

md(r"""
## 2. Two parameter sets, and why we need both

* **Lab-like example** (values reused from the earlier research simulator, *not* verified hardware
  specifications; $K_v$ assumed): $f_0=2.1475$ GHz, $B=505$ MHz, $T_c=20$ ms.
* **Educationally scaled** set: the same structure moved to audio frequencies ($f_0=1$ kHz, $B=4$ kHz,
  $T_c=10$ ms) so that the real carrier can be sampled and plotted.

Scaling is a *simulation device*, not physics: it preserves the shape of $f(t)$ and $\varphi(t)$ but
not the absolute frequencies.
""")

code(r"""
lab = wf.example_lab_like()
sc = wf.example_scaled('sawtooth')
tri = wf.example_scaled('triangle')
for name, c in [('lab-like (EXAMPLE)', lab), ('scaled sawtooth', sc), ('scaled triangle', tri)]:
    s = c.summary()
    print(f"{name:20s} S = {s['slope_Hz_per_s']:.4g} Hz/s | V_pp = {s['V_pp_V']:.3g} V | "
          f"T_rep = {s['T_rep_s']*1e3:.3g} ms | B*Tc = {s['time_bandwidth_product']:.3g}")
n_needed = 2 * lab.f_max * lab.Tc
print(f"\nSampling the real lab-like carrier for ONE chirp at the low-pass Nyquist rate needs > {n_needed:.2e} "
      f"samples (fs > 2 f_max = {2*lab.f_max/1e9:.2f} GHz: the guard threshold on the instantaneous frequency; a swept "
      f"carrier is not band-limited, so even this rate leaves some aliased power, section 9e; band-pass sampling not modelled). "
      "We therefore never sample the carrier at radar scale.")
""")

md(r"""
## 3. Q1 — What does the control voltage represent?

**Prediction:** $f(t)$ is an affine copy of $v(t)$: same shape, scaled by $K_v$ and offset by $f_0$.
So the control voltage *is* the frequency command; its slope in V/s sets the chirp slope $S = K_v\,\dot v$.
""")

code(r"""
fs = 1e6
fig, axs = plt.subplots(1, 2, figsize=(12, 3.6))
for ax, c, title in [(axs[0], sc, 'sawtooth (with idle)'), (axs[1], tri, 'triangle')]:
    t = wf.time_axis(3 * c.T_rep, fs)
    v, f = wf.control_voltage(t, c), wf.inst_frequency(t, c)
    ax.plot(t * 1e3, v, 'C0'); ax.set_ylabel('control voltage v(t) [V]', color='C0')
    ax2 = ax.twinx(); ax2.plot(t * 1e3, f / 1e3, 'C3--'); ax2.set_ylabel('f(t) [kHz]', color='C3')
    ax.set_xlabel('t [ms]'); ax.set_title(title)
    resid = np.max(np.abs(f - (c.f0 + c.K_v * (v - c.V0))))
    print(f"{title}: max |f - (f0 + K_v (v - V0))| = {resid:.2e} Hz  (prediction: 0)")
fig.suptitle('Q1: the VCO turns a voltage ramp into a frequency ramp (SYNTHETIC)'); fig.tight_layout()
""")

md(r"""
## 4. Q2 — Phase is the integral of frequency: verify it two independent ways

1. **Closed form** $\varphi(t)$ (section 1) vs. **numerical integral** of $f(t)$ (cumulative trapezoid).
   The trapezoid rule is *exact* for a linear integrand, so the only error comes from steps that
   straddle a frequency jump: predicted bound $|\Delta\varphi| \le \pi B\,\Delta t$ per jump.
2. **Differentiate** the closed-form phase and recover $f(t)$.

The raw phase grows almost linearly and hides the chirp, so we plot the **excess phase**
$\varphi(t) - 2\pi f_0 t$, which isolates the quadratic (chirp) term $\pi S\tau^2$.
""")

code(r"""
fs = 1e6; dt = 1 / fs
t = wf.time_axis(3 * sc.T_rep, fs)
phi_a = wf.phase_analytic(t, sc)
phi_n = wf.phase_numeric(t, wf.inst_frequency(t, sc))
n_jumps = 3
bound = n_jumps * np.pi * sc.B * dt
err = np.max(np.abs(phi_a - phi_n))
f_back = wf.frequency_from_phase(t, phi_a)

fig, axs = plt.subplots(1, 3, figsize=(15, 3.6))
axs[0].plot(t * 1e3, (phi_a - 2 * np.pi * sc.f0 * t) / (2 * np.pi), label='closed form')
axs[0].plot(t * 1e3, (phi_n - 2 * np.pi * sc.f0 * t) / (2 * np.pi), '--', label='numerical integral')
axs[0].set(xlabel='t [ms]', ylabel='excess phase [cycles]', title='excess phase: parabola per ramp'); axs[0].legend()
axs[1].plot(t * 1e3, phi_a - phi_n); axs[1].axhline(bound, color='k', ls=':', label='analytic bound')
axs[1].set(xlabel='t [ms]', ylabel='rad', title='closed form - numerical'); axs[1].legend()
axs[2].plot(t * 1e3, wf.inst_frequency(t, sc) / 1e3, label='f(t) model')
axs[2].plot(t * 1e3, f_back / 1e3, '--', label='(1/2π) dφ/dt')
axs[2].set(xlabel='t [ms]', ylabel='kHz', title='frequency recovered from phase'); axs[2].legend()
fig.tight_layout()
print(f"max |closed form - numerical| = {err:.3e} rad ; predicted bound = {bound:.3e} rad -> "
      f"{'PASS' if err <= bound + 1e-9 else 'FAIL'}")
""")

md(r"""
### Why frequency is the *derivative* of phase, not the phase itself
Phase is an **accumulated** quantity: $\varphi(t)$ depends on the whole history since $t=0$ and on an
arbitrary starting value $\varphi(0)$. Frequency is a **local rate**: how many radians per second are
being added *now*. Two signals with the same frequency history but different starting phases have
different $\varphi(t)$ at every instant yet identical $f(t)$. The cell below checks this, and also checks
that the sampled implementation converges to the continuous-time integral as $\Delta t\to 0$
(first order, because of the frequency jumps).
""")

code(r"""
t = wf.time_axis(tri.T_rep, 1e6)
f_a = wf.frequency_from_phase(t, wf.phase_analytic(t, tri, phi0=0.0))
f_b = wf.frequency_from_phase(t, wf.phase_analytic(t, tri, phi0=1.234))
print(f"phase offset 1.234 rad -> max |f_a - f_b| = {np.max(np.abs(f_a - f_b)):.1e} Hz (prediction: 0)")
T = sc.T_rep + 1e-3; rows = []
for fs_k in (1e5, 2e5, 4e5, 8e5):
    tt = wf.time_axis(T, fs_k)
    rows.append((fs_k, np.max(np.abs(wf.phase_analytic(tt, sc) - wf.phase_numeric(tt, wf.inst_frequency(tt, sc))))))
for (f1, e1), (f2, e2) in zip(rows[:-1], rows[1:]):
    print(f"fs {f1/1e3:5.0f} -> {f2/1e3:5.0f} kHz : error {e1:.3e} -> {e2:.3e} rad, ratio {e1/e2:.2f} (prediction 2)")
""")

md(r"""
**Reading the figure.** The excess phase is a parabola during each ramp (because $f$ grows linearly,
its integral grows quadratically) and a straight line during the idle time. The middle panel shows the
error appears only at the jumps, exactly as predicted. Spikes in the right panel occur only where the
centred difference straddles a jump.
""")

md(r"""
## 5. Q3 — What does the transmitted chirp look like?

**Prediction:** the oscillation period shrinks from $1/f_0 = 1$ ms to $1/(f_0+B) = 0.2$ ms during the
ramp; a spectrogram should follow the line $f(t)$. The spectrogram is an *independent* estimate
(short-time Fourier transform of the samples), limited by its own time–frequency resolution
($\Delta f \approx 1/T_{win}$).
""")

code(r"""
fs = 200e3
t = wf.time_axis(3 * sc.T_rep, fs)
x = wf.tx_signal(t, sc, fs=fs)
fig, axs = plt.subplots(1, 3, figsize=(15, 3.6))
m = t < 3e-3
axs[0].plot(t[m] * 1e3, x[m]); axs[0].set(xlabel='t [ms]', ylabel='s(t) [V]', title='start of ramp (~1 kHz)')
m = (t > sc.Tc - 3e-3) & (t < sc.Tc)
axs[1].plot(t[m] * 1e3, x[m]); axs[1].set(xlabel='t [ms]', title='end of ramp (~5 kHz)')
nper = 256
fS, tS, P = spectrogram(x, fs=fs, nperseg=nper, noverlap=nper - 16, nfft=4096)
PdB = 10 * np.log10(P / P.max() + 1e-15)
axs[2].pcolormesh(tS * 1e3, fS / 1e3, PdB, shading='auto', vmin=-40, vmax=0)
axs[2].plot(t * 1e3, wf.inst_frequency(t, sc) / 1e3, 'w--', lw=1, label='model f(t)')
axs[2].set(ylim=(0, 8), xlabel='t [ms]', ylabel='kHz', title=f'spectrogram (window {nper/fs*1e3:.2f} ms)')
axs[2].legend(loc='upper right'); fig.tight_layout()
print(f"spectrogram frequency resolution ~ fs/nperseg = {fs/nper:.0f} Hz "
      "(nfft=4096 zero-padding only smooths the display; it does NOT improve resolution)")
""")

md(r"""
## 6. Q4 — Phase continuity: why a physical VCO never jumps in phase

A VCO *integrates* its frequency, so $\varphi(t)$ is continuous even when $f(t)$ jumps at the ramp reset.
The common textbook expression restarts the phase at every repetition ("reset" model). Both give identical
signals **only if** the phase accumulated per repetition, $\Phi_{rep}$, is an integer number of cycles.
For the scaled sawtooth $\Phi_{rep}/2\pi = 32.25$ cycles, so the reset model jumps by $0.25$ cycle $= 90°$.

Why it matters later (PREDICTION, to be tested in the mixer and Doppler stages; assumptions: echo delay
$\tau_d < T_{rep}$, the same delay model applied to both phase models): in a *homodyne* FMCW receiver the local
oscillator is the same oscillator as the transmitter, so the beat phase is $\varphi(t)-\varphi(t-\tau_d)$.
* **Same-repetition case** ($t$ and $t-\tau_d$ in the same repetition): any constant phase added per
  repetition cancels — for range **and** for repetition-to-repetition (slow-time) phase. The two models
  give the same beat.
* **Cross-boundary case** (the first $\tau_d$ seconds of each **repetition**, where the echo still belongs to
  the previous repetition): the two models' beat phases differ by $\Phi_{rep} \bmod 2\pi$ (here $0.25$ cycle
  $=90°$), and even in the VCO model this is not the steady-state beat, because the echo comes from the
  previous ramp or idle. For the triangle the up→down apex is *not* a reset; only repetition boundaries are.
* The models also differ when the reference is *not* the same oscillator.
(Review 1.2 F2 corrected an earlier claim that the reset matters for Doppler; review 1.3 R9 refined the wording.)
""")

code(r"""
fs = 1e6
t = wf.time_axis(2 * sc.T_rep, fs)
cyc = wf.phase_per_repetition(sc) / (2 * np.pi)
m = (t > sc.T_rep - 1.5e-3) & (t < sc.T_rep + 1.5e-3)
fig, ax = plt.subplots(figsize=(10, 3.4))
ax.plot(t[m] * 1e3, wf.tx_signal(t, sc, model='vco', fs=fs)[m], label='vco (continuous phase)')
ax.plot(t[m] * 1e3, wf.tx_signal(t, sc, model='reset', fs=fs)[m], '--', label='reset each repetition')
ax.axvline(sc.T_rep * 1e3, color='k', ls=':'); ax.set(xlabel='t [ms]', ylabel='s(t) [V]',
          title='Q4: around the start of the 2nd repetition'); ax.legend()
e = 1e-9 * sc.T_rep
d_meas = wf.phase_analytic(sc.T_rep + e, sc, 'reset') - wf.phase_analytic(sc.T_rep - e, sc, 'reset')
print(f"predicted: phase per repetition = {cyc:.4f} cycles -> wrapped jump {(cyc % 1) * 360:.1f} deg")
print(f"measured (one-sided limits of the reset model at t = T_rep): {np.mod(-d_meas/(2*np.pi), 1)*360:.1f} deg")
""")

md(r"""
## 7. Q5 — Effect of bandwidth $B$ and chirp duration $T_c$

**Predictions:** $S = B/T_c$. Doubling $B$ at fixed $T_c$ doubles the slope and the voltage swing
$V_{pp}=B/K_v$; doubling $T_c$ at fixed $B$ halves the slope but keeps $V_{pp}$.

*Forward reference (not yet simulated, see NB-B/NB-C):* range resolution depends on $B$ only,
$\Delta R = c/(2B)$, while the beat frequency of a target at range $R$ is $f_b = S\,2R/c$, so it depends on
the slope. These are stated here as predictions to be verified in later notebooks.
""")

code(r"""
fs = 1e6
fig, axs = plt.subplots(1, 2, figsize=(12, 3.6))
rows = []
for B in [2e3, 4e3, 8e3]:
    c = wf.ChirpConfig(f0=1e3, B=B, Tc=10e-3, K_v=1e3)
    t = wf.time_axis(c.T_rep, fs); axs[0].plot(t * 1e3, wf.inst_frequency(t, c) / 1e3, label=f'B = {B/1e3:g} kHz')
    rows.append((B, c.Tc, c.slope, c.V_pp))
for Tc in [5e-3, 10e-3, 20e-3]:
    c = wf.ChirpConfig(f0=1e3, B=4e3, Tc=Tc, K_v=1e3)
    t = wf.time_axis(c.T_rep, fs); axs[1].plot(t * 1e3, wf.inst_frequency(t, c) / 1e3, label=f'Tc = {Tc*1e3:g} ms')
    rows.append((c.B, Tc, c.slope, c.V_pp))
axs[0].set(title='fixed Tc = 10 ms', xlabel='t [ms]', ylabel='f [kHz]'); axs[0].legend()
axs[1].set(title='fixed B = 4 kHz', xlabel='t [ms]'); axs[1].legend(); fig.tight_layout()
print(f"{'B [Hz]':>8} {'Tc [ms]':>8} {'S [Hz/s]':>10} {'V_pp [V]':>8}")
for B, Tc, S, V in rows: print(f"{B:8.0f} {Tc*1e3:8.1f} {S:10.3g} {V:8.2f}")
""")

md(r"""
## 8. Q6 — Radar scale without sampling the carrier

At $f_0 = 2.1475$ GHz we compute $f(t)$ and $\varphi(t)$ directly (they are smooth and need only modest
time resolution) and never form $\cos\varphi$. One 20 ms chirp accumulates about $4.8\times10^7$ cycles,
so float64 precision must be checked.
""")

code(r"""
t = wf.time_axis(lab.Tc, 2e6)
phi_a = wf.phase_analytic(t, lab)
err = np.max(np.abs(phi_a - wf.phase_numeric(t, wf.inst_frequency(t, lab))))
print(f"cycles per chirp = {phi_a[-1] / (2*np.pi):.4e}")
print(f"max |closed form - numerical| = {err:.2e} rad (acceptance < 1e-3 rad) -> {'PASS' if err < 1e-3 else 'FAIL'}")
print(f"slope S = {lab.slope/1e9:.2f} GHz/s ; control-voltage ramp rate = {lab.V_pp/lab.Tc:.0f} V/s (assumed K_v)")
""")

md(r"""
## 9. Q7 — Sampling the TX signal too slowly (aliasing)

**Prediction:** a real signal at frequency $f$ sampled at $f_s$ appears at the folded frequency
$f_a = |f - k f_s|$ with $k$ the nearest integer to $f/f_s$, inside $[0, f_s/2]$. For a tone this is exact. For a
chirp it is applied to the *instantaneous* frequency, so it is a prediction for the spectrogram ridge (quasi-stationary
reading, at the window's resolution), not a statement about the full spectrum. The exact sample-level statement is
tested in section 9f: lowering $f_0$ by $mf_s$ leaves every sample unchanged. Sampling a 1–5 kHz chirp
at $f_s = 8$ kHz must fold the part above 4 kHz back down. A slow chirp ($T_c = 200$ ms) is used here so
that the spectrogram (window 16 ms) can resolve the frequency at each instant.
""")

code(r"""
fs_lo = 8e3
c1 = wf.ChirpConfig(f0=1e3, B=4e3, Tc=200e-3, K_v=1e3)
t = wf.time_axis(2 * c1.T_rep, fs_lo)
x = wf.tx_signal(t, c1, fs=fs_lo, strict=False)
f_true = wf.inst_frequency(t, c1)
f_alias = np.abs(f_true - np.round(f_true / fs_lo) * fs_lo)
fS, tS, P = spectrogram(x, fs=fs_lo, nperseg=128, noverlap=120, nfft=1024)
fig, ax = plt.subplots(figsize=(10, 3.6))
ax.pcolormesh(tS * 1e3, fS / 1e3, 10 * np.log10(P / P.max() + 1e-15), shading='auto', vmin=-40, vmax=0)
ax.plot(t * 1e3, f_true / 1e3, 'k--', lw=1.5, label='true f(t)')
ax.plot(t * 1e3, f_alias / 1e3, 'r:', lw=2, label='predicted alias')
ax.axhline(fs_lo / 2e3, color='y', lw=1, label='fs/2')
ax.set(ylim=(0, 6), xlabel='t [ms]', ylabel='kHz', title='Q7: fs = 8 kHz < 2 f_max = 10 kHz'); ax.legend(loc='upper left')
fig.tight_layout()
""")

md(r"""
**Reading the figure.** Above $f_s/2 = 4$ kHz the energy appears on the red line (folded), not on the true
line: once sampled, a 4.5 kHz and a 3.5 kHz component are indistinguishable. This is information lost
by sampling, and no later processing can recover it. In FMCW this matters for the *beat* (IF) signal
sampled by the ADC (NB-C), not for the RF carrier, which is never digitized.
""")

md(r"""
## 9b. Q8 — What does a *sampled* grid see at a chirp boundary?

**Convention (continuous time).** Every segment is half-open, $[\text{start}, \text{end})$: ramp
$\tau\in[0,T_c)$, idle $[T_c,T_{rep})$; triangle up $[0,T_c)$, down $[T_c,2T_c)$. A sample exactly on a boundary
belongs to the segment that **starts** there ($f$ is right-continuous). Only the value of $f$ at a
measure-zero instant depends on this choice; the phase of the VCO model is continuous, so it does not.

**Floating point.** $t_k = k/f_s$ and $nT_{rep}$ can be equal in exact arithmetic but differ by a few ulp
in float64. Instants within $16\,\varepsilon\max(|t|,T_{rep})$ of a boundary are treated as *on* it, so the
classification no longer depends on round-off (before increment 1.3, 16 936 of 85 715 samples near
boundaries were misclassified for $f_sT_{rep}=12250$).

**The physical repetition period is never changed.** Let $M = f_sT_{rep}$.
* $M$ integer: every repetition holds exactly $M$ samples and the grid is locked to the chirp.
* $M$ non-integer: repetition $n$ holds $\lceil (n+1)M\rceil - \lceil nM\rceil \in \{\lfloor M\rfloor,\lceil M\rceil\}$
  samples and its first sample sits $\delta_n = (\lceil nM\rceil - nM)/f_s \in [0, 1/f_s)$ after the boundary:
  the grid **slides** relative to the chirp.

Why it matters later: any processing that assumes "one chirp = a fixed block of samples" (slow-time
processing, Stage 7) must either use an integer $M$ or account for $\delta_n$. This is a property of
sampling, not of the radar physics.
""")

code(r"""
fs = 1e6
cases = [('M = 12250 (integer)', wf.ChirpConfig(f0=1e3, B=4e3, Tc=10e-3, T_idle=2.25e-3, K_v=1e3)),
         ('M = 12250.3 (non-integer)', wf.ChirpConfig(f0=1e3, B=4e3, Tc=10e-3, T_idle=2.2503e-3, K_v=1e3))]
fig, axs = plt.subplots(1, 3, figsize=(15, 3.6))
for i, (name, c) in enumerate(cases):
    n_b = 3                                   # look at the start of repetition 3
    k0 = int(np.ceil(n_b * c.T_rep * fs - 1e-6))
    k = np.arange(k0 - 4, k0 + 5); t = k / fs
    n, tau, seg = wf.segment_of(t, c)
    f = wf.inst_frequency(t, c)
    ax = axs[i]
    for s_, col, seg_label in [(0, 'C0', 'ramp (seg 0)'), (1, 'C3', 'idle (seg 1)')]:
        m = seg == s_
        ax.plot((t[m] - n_b * c.T_rep) * 1e6, f[m] / 1e3, 'o', color=col, label=seg_label)
    ax.axvline(0, color='k', ls=':', label='boundary 3·T_rep')
    ax.set(xlabel='t - 3 T_rep [µs]', ylabel='f(t_k) [kHz]', title=name); ax.legend(fontsize=8)
    print(f"{name}: first sample of rep 3 is {tau[seg == 0][0]*1e6:.3f} µs after the boundary")
for name, c in cases:
    cnt = wf.repetition_sample_counts(fs, c, 20)
    axs[2].plot(range(20), cnt, 'o-', label=name)
axs[2].set(xlabel='repetition n', ylabel='samples in repetition', title='samples per repetition',
           yticks=[12249, 12250, 12251, 12252]); axs[2].ticklabel_format(axis='y', useOffset=False, style='plain')
axs[2].legend(fontsize=8); fig.tight_layout()
""")

md(r"""
**Reading the figure.** Left: with integer $M$ a sample falls exactly on the reset and takes the
new-ramp value $f_0 = 1$ kHz (blue); the sample before it is idle ($f_0$, red). Middle: with $M = 12250.3$ the
first ramp sample of repetition 3 lies 0.1 µs after the reset (analytic $\delta_3 = (\lceil 36750.9\rceil - 36750.9)\,\mu s$).
Right: the integer case has constant 12250 samples per repetition; the non-integer case alternates 12250/12251,
with 12251 occurring 3 times in every 10 repetitions ($\mathrm{frac}(M) = 0.3$).
**Limits:** the values shown are frequencies of the *model* at the sample instants, not measurements.
""")

md(r"""
## 9c. Q9 — The CW reference waveform, and how it relates to the chirp when $B \to 0$ (increment 1.4)

**Model (DERIVED, its own class `wf.CWWaveform`, not a chirp with $B=0$).**
$$f(t) = f_0,\qquad \varphi(t) = \varphi_0 + 2\pi f_0 t,\qquad s(t) = A\cos\varphi(t),\qquad t\in\mathbb{R}.$$
*Conventions:*
* $t$ [s] is measured from the waveform's time origin, and negative $t$ is allowed (an ideal CW has no start).
* $\varphi_0$ [rad] is the phase at $t=0$, and $\varphi$ is unwrapped.
* $A$ [V] is the amplitude, with the same cosine convention as the chirp.
* There are no repetitions or segments: $T_{rep}=\infty$ and the swept bandwidth is 0.
* Only the continuous phase exists, because "reset" has nothing to reset at.

*Source status:*
* The relation $f=\frac{1}{2\pi}\dot\varphi$ is the one Richards states for the LFM pulse in eq. (4.85) (§4.6.1, PDF p. 265,
  visually verified). For constant $f$ it integrates to a linear phase.
* Richards **§4.12 *Continuous Wave Radar*** (PDF p. 319, read for this increment) is **descriptive and has no
  equations**. It says a CW radar transmits and receives continuously, that its average power equals its peak power, and
  it lists constant-frequency CW among the CW waveforms, the most common CW waveform being linear FM (FMCW).
* No CW equation is therefore attributed to Richards.

**Why a CW reference?** It is the simplest possible transmitted waveform: the "zero-bandwidth" baseline against which
the chirp, triangle and (later) SFCW waveforms are compared. Here it is compared **only at waveform level**.
Propagation, targets, mixing and what a CW radar can or cannot measure belong to later stages. They are not modelled or
claimed here.

**Analytical predictions for the comparison with the existing VCO chirp ($f_0$, $T_c$, $T_{idle}$ held constant):**
* $0 \le f_{chirp}-f_0 \le B$.
* $\varphi_{chirp}-\varphi_{CW} = 2\pi\frac{BT_c}{2}\,[\,n + g(\tau)\,]$ for the sawtooth, with
  $g=(\tau/T_c)^2$ on the ramp and $1$ in the idle.
* Hence the difference is linear in $B$: the chirp converges to CW as $B\to0$ **pointwise** (at fixed $t$).
* The convergence is **not uniform** in time, because the difference also grows like $n$.
* The textbook "reset" convention converges only conditionally. At $B\to0$ it still restarts the phase every
  repetition, so at repetition $n$ it is offset from CW by $\theta_n=-2\pi nf_0T_{rep}$ (mod $2\pi$), and
  $\max|s_{reset}-s_{CW}|\to2|\sin(\pi\,\mathrm{frac}(nf_0T_{rep}))|$. It converges in repetition $n$ **iff
  $nf_0T_{rep}$ is an integer**.
  * Scaled sawtooth ($f_0T_{rep}=12.25$ cycles): the limits are $0,\sqrt2,2,\sqrt2,0$ for $n=0..4$, so it does not
    converge as a whole signal.
  * Scaled triangle ($f_0T_{rep}=20$): it converges in every repetition.
  * These statements are about the **signal** (phase mod $2\pi$). The *unwrapped* reset phase differs from CW by
    $-2\pi nf_0T_{rep}$ and never converges for $n\ge1$.
  * The **whole** reset signal converges iff $f_0T_{rep}$ is an integer. It then converges **uniformly** in $t$,
    with $|\Delta s|\le\pi BT_c$ (sawtooth) or $2\pi BT_c$ (triangle) for every $n$. By contrast, the VCO model
    converges only pointwise.
  * The metric $\max_t|s_{reset}-s_{CW}|$ equals the phasor chord distance $|e^{ja}-e^{j(a+\theta)}|=2|\sin(\theta/2)|$,
    attained because the CW phase spans more than half a cycle per repetition (12.25 and 20 cycles here).

  (Review 1.4 S1 corrected an earlier, too general "does not converge"; the post-resolution verification P2, P3 and
  P5 added the last three points.)
""")

code(r"""
cw = wf.example_cw_scaled()                          # 1 kHz, EDUCATIONALLY SCALED (audible-range carrier)
fs_d = 200e3                                         # display rate for 'continuous' curves (>> 2 f0)
t = wf.time_axis(2 * sc.T_rep, fs_d)
fig, axs = plt.subplots(1, 3, figsize=(15, 3.6))
axs[0].plot(t*1e3, wf.inst_frequency(t, sc)/1e3, 'C0', label='sawtooth chirp (VCO)')
axs[0].plot(t*1e3, cw.inst_frequency(t)/1e3, 'C3', lw=2, label='CW')
axs[0].set(xlabel='t [ms]', ylabel='f(t) [kHz]', title='Q9a: instantaneous frequency'); axs[0].legend(fontsize=8)
axs[1].plot(t*1e3, wf.phase_analytic(t, sc)/(2*np.pi), 'C0', label='chirp')
axs[1].plot(t*1e3, cw.phase(t)/(2*np.pi), 'C3', label='CW: straight line, slope f0')
axs[1].set(xlabel='t [ms]', ylabel='φ(t) / 2π [cycles]', title='accumulated (unwrapped) phase'); axs[1].legend(fontsize=8)
fs_s = 8e3                                           # sampling the SCALED CW: fs > 2 f0 = 2 kHz
ts = wf.time_axis(3e-3, fs_s); tc = wf.time_axis(3e-3, fs_d)
axs[2].plot(tc*1e3, cw.signal(tc, fs=fs_d), 'C3', lw=1, label='s(t), φ0 = 0')
axs[2].plot(ts*1e3, cw.signal(ts, fs=fs_s), 'ko', ms=4, label='samples, fs = 8 kHz')
axs[2].plot(tc*1e3, cw.signal(tc, fs=fs_d, phi0=np.pi/3), 'C2--', lw=1, label='φ0 = π/3')
axs[2].set(xlabel='t [ms]', ylabel='s(t) [V]', title='CW signal (scaled carrier)'); axs[2].legend(fontsize=8)
fig.tight_layout()
print(f"chirp cycles in 2 repetitions = {wf.phase_analytic(2*sc.T_rep, sc)/2/np.pi:.2f};"
      f" CW cycles = {cw.phase(2*sc.T_rep)/2/np.pi:.2f}; difference = B*Tc = {sc.B*sc.Tc:.2f} cycles (2 x B Tc/2)")
""")

md(r"""
**Reading the figure (Q9a).** *Question:* what distinguishes CW from FMCW at waveform level?
*Axes:* time [ms]; frequency [kHz]; phase in cycles; signal [V].
*Expected:* a flat $f(t)$ for CW, against ramps for the chirp; a straight phase line for CW (slope $f_0$ = 1 cycle/ms),
against a line that bends upward on each ramp for the chirp. After two repetitions the chirp leads by exactly
$2\cdot BT_c/2 = B T_c = 40$ cycles. The samples (black) lie on the continuous CW, and $\varphi_0$ only shifts the cosine.
*Limits:* the 1 kHz carrier is an educational scaling. A 2.1475 GHz CW (EXAMPLE) is computed analytically but never
sampled at an IF-like rate: the shared sampling guard refuses any `fs` $\le 2f_0$ and any instant set with a gap
$\ge 1/(2f_0)$, whether or not `fs` is passed (cell below). Everything shown is SYNTHETIC model output.
""")

code(r"""
Bs = np.logspace(-6, 3, 19)
t3 = wf.time_axis(3 * sc.T_rep, 1e6)
t_r1 = sc.T_rep + wf.time_axis(sc.T_rep, 1e6)              # repetition n = 1
dphi, ds_vco, ds_reset = [], [], []
for B in Bs:
    c = wf.ChirpConfig(f0=sc.f0, B=B, Tc=sc.Tc, T_idle=sc.T_idle, K_v=sc.K_v)
    dphi.append(np.max(np.abs(wf.phase_analytic(t3, c) - cw.phase(t3))))
    ds_vco.append(np.max(np.abs(wf.tx_signal(t_r1, c, model='vco') - cw.signal(t_r1))))
    ds_reset.append(np.max(np.abs(wf.tx_signal(t_r1, c, model='reset') - cw.signal(t_r1))))
fig, axs = plt.subplots(1, 2, figsize=(12, 3.8))
axs[0].loglog(Bs, dphi, 'C0o', label='numerical (VCO chirp − CW)')
axs[0].loglog(Bs, 3*np.pi*Bs*sc.Tc, 'k-', lw=1, label='analytic 2π(BTc/2)·3 = 3πBTc')
axs[0].set(xlabel='B [Hz]', ylabel='max |Δφ| over 3 reps [rad]', title='Q9b: phase difference ∝ B'); axs[0].legend(fontsize=8)
axs[1].loglog(Bs, ds_vco, 'C0o', label='VCO (continuous) model')
axs[1].loglog(Bs, ds_reset, 'C3s', label="'reset' model")
axs[1].axhline(np.sqrt(2), color='C3', ls=':', label='√2 (90° offset, analytic)')
axs[1].set(xlabel='B [Hz]', ylabel='max |s_chirp − s_CW| in repetition 1 [V]', title='signal difference as B → 0')
axs[1].legend(fontsize=8); fig.tight_layout()
""")

md(r"""
**Reading the figure (Q9b).** *Question:* is CW the $B\to0$ limit of the chirp, and does the answer depend on the
phase convention? $f_0$, $T_c$ and $T_{idle}$ are held constant; only $B$ varies.
*Axes:* swept bandwidth $B$ [Hz], log scale; maximum phase difference [rad] (left) and maximum signal difference [V]
(right).
*Expected and observed:*
* **Left:** the VCO-model difference lies on the analytic line $3\pi BT_c$, a slope of 1 on log-log axes, because it is
  linear in $B$. This is checked over 3 repetitions; over $N$ repetitions the bound grows like $N$, so the convergence is
  **pointwise, not uniform**.
* **Right:** the VCO signal converges to CW (slope 1, until $B$ is large enough for the cosine to saturate). The
  "reset" signal does not decrease as $B\to0$. In repetition 1 of this sawtooth it stays at $\sqrt2$ for every
  small $B$ (here $B\lesssim100$ Hz, measured 1.414214 at 100 Hz; at 316 Hz the chirp term also contributes and the
  difference approaches 2).
  * This value belongs to $n=1$ and $f_0T_{rep}=12.25$. The general limit is $2|\sin(\pi\,\mathrm{frac}(nf_0T_{rep}))|$,
    which is 0 for $n=4$ here and 0 for every $n$ in the triangle (20 cycles per repetition).
  * Non-convergence is therefore a property of the reset *convention* combined with a non-integer number of cycles
    per repetition, not of a physical oscillator.
* *Differences caused by chirp conventions:*
  * The chirp keeps repetition and segment labels even as $B\to0$; CW has none.
  * `ChirpConfig` forbids $B=0$ exactly.
  * The sampling guard uses $f_0+B$, which tends to $f_0$.

*Limits:* this is a mathematical comparison of model waveforms (SYNTHETIC), not a statement about radar measurement.
""")

code(r"""
fs_u = 1.6e3                                            # deliberately < 2 f0 = 2 kHz (strict=False to SHOW aliasing)
m = round(cw.f0 / fs_u); d = cw.f0 - m * fs_u          # folded frequency |d| = 600 Hz
tc = wf.time_axis(10e-3, 200e3); tu = wf.time_axis(10e-3, fs_u)
fig, ax = plt.subplots(figsize=(10, 3.2))
ax.plot(tc*1e3, cw.signal(tc), 'C3', lw=1, label=f'CW f0 = {cw.f0:.0f} Hz')
ax.plot(tc*1e3, np.cos(2*np.pi*d*tc), 'C0--', lw=1, label=f'alias |f0 − m fs| = {abs(d):.0f} Hz (predicted)')
ax.plot(tu*1e3, cw.signal(tu, fs=fs_u, strict=False), 'ko', ms=5, label='samples at fs = 1.6 kHz')
ax.set(xlabel='t [ms]', ylabel='s [V]', title='Q9c: undersampled CW'); ax.legend(fontsize=8, loc='upper right')
fig.tight_layout()
try:
    wf.example_cw_lab_like().signal(np.arange(4) / 1e6, fs=1e6)
except ValueError as err:
    print('2.1475 GHz CW (EXAMPLE) at fs = 1 MHz -> refused:', err)
""")

md(r"""
**Reading the figure (Q9c).** *Question:* what do samples of a CW signal show when $f_s < 2f_0$?
*Axes:* time [ms]; signal [V].
*Expected (exact identity):* $\cos(2\pi f_0 k/f_s+\varphi_0)=\cos(2\pi d\,k/f_s+\varphi_0)$, with $d=f_0-mf_s$ and
$m=\mathrm{round}(f_0/f_s)$. Here $d=-600$ Hz, so the alias is $\cos(2\pi\cdot600\,k/f_s-\varphi_0)$, a 600 Hz tone
with the **sign of the initial phase reversed**. The figure uses $\varphi_0=0$, where the sign does not matter. For
$\varphi_0\neq0$, writing $+\varphi_0$ in the 600 Hz tone would be wrong by up to 1.73 V (post-resolution
verification P4; the general identity is unit-tested with $\varphi_0=0.3$). The black samples lie on **both** the
1 kHz curve and the 600 Hz curve; from the samples alone the two are indistinguishable.
The printed line shows that the simulator refuses to sample a GHz carrier at an IF-like rate.
*Limits:*
* Only the low-pass Nyquist condition is enforced; band-pass sampling is not modelled.
* No ADC, quantization or DSP is involved: these are ideal samples of the model.
""")

md(r"""
## 9d. Q10 — Stepped-frequency continuous wave (SFCW) and its phase conventions (increment 1.5)

**Model (DERIVED; its own class `wf.SteppedFrequencyWaveform`, neither a chirp nor a CW signal).** The waveform holds
$N$ constant frequencies $f_k=f_0+k\,\Delta f$, $k=0..N-1$, each for a dwell $T_{step}$, without gaps, and then
repeats ($T_{rep}=NT_{step}$).

*Indexing:* global step $j=\lfloor t/T_{step}\rfloor$, repetition $n=\lfloor j/N\rfloor$, step $k=j \bmod N$, and dwell
time $u=t-jT_{step}\in[0,T_{step})$.

*Boundary membership:* dwells are left-closed, so $f$ is right-continuous: at a boundary the new step applies. The
1.3 coincidence tolerance is reused at the scale $T_{step}$.

*End of sequence:* after step $N-1$ the frequency returns to $f_0$ (a jump of $-(N-1)\Delta f$), for all real $t$.
A single sweep followed by silence is not modelled.

**Three phase conventions.** None is "the" SFCW phase; which one a real instrument has depends on its synthesizer
and is a property to be checked, not assumed.

| convention | phase $\varphi(t)$ | at a step boundary $t_b$ |
|---|---|---|
| `continuous` (phase-continuous synthesis, e.g. a VCO that integrates $f$) | $\varphi_0+2\pi[\,nC_{rep}+C_k+f_ku\,]$, $C_k=kf_0T_{step}+\Delta fT_{step}\frac{k(k-1)}{2}$, $C_{rep}=Nf_0T_{step}+\Delta fT_{step}\frac{N(N-1)}{2}$ | continuous (kink only) |
| `coherent` (every tone phase-locked to one time origin) | $\varphi_0+2\pi f_k t$ | jumps by $2\pi(f_k-f_{prev})\,t_b$ |
| `reset` (every dwell restarts at $\varphi_0$) | $\varphi_0+2\pi f_k u$ | jumps by $-2\pi f_{prev}T_{step}$ |

**Analytical predictions (derived, tested in `tests/test_nb_a_sfcw.py`):**
* `continuous` − `coherent` $=2\pi\,\Delta fT_{step}\,[\,n(\tfrac{N(N-1)}{2}-kN)-\tfrac{k(k+1)}{2}\,]$. This does not depend
  on $f_0$, so for $N\ge2$ the two give **the same signal iff $\Delta f\,T_{step}$ is an integer**.
* `coherent` − `reset` $=2\pi f_k\,jT_{step}$. For $N\ge2$, all three give the same signal **iff**
  both $f_0T_{step}$ and $\Delta fT_{step}$ are integers.
* Signal periodicity with $T_{rep}$: `reset` always; `continuous` iff $C_{rep}\in\mathbb{Z}$; `coherent` iff
  $f_kT_{rep}\in\mathbb{Z}$ for every $k$.
* $N=1$ reduces `continuous` and `coherent` to the CW model of section 9c.

**Source status (Richards §4.8 *The Stepped Frequency Waveform*, PDF pp. 294–300, read for this increment):**
* There, the stepped frequency waveform is a **pulse burst**: $M$ constant-frequency pulses of length $\tau$ shorter
  than the PRI $T$, with the RF raised by $\Delta F$ from pulse to pulse.
* Eq. (4.125), visually verified, is $x(t)=\sum_m x_p(t-mT)\,e^{j2\pi m\Delta F(t-mT)}$. Its starting RF is factored
  out and its step term is referenced to each pulse start.
* The total bandwidth is $M\Delta F$ (text, p. 295), and eq. (4.131) gives $\Delta R=c/(2M\Delta F)$ (visually
  verified, for later stages only).
* This model differs from Richards in three ways: there is **no off-time** (continuous wave), the signal is a real
  cosine at RF, and the phase conventions are explicit.
* The table's equations are therefore **derived here, not quoted**.
* With the carrier restored, eq. (4.125) gives a **hybrid** referencing (carrier phase coherent with $t$, step term
  restarted at each pulse), defined for one burst ($n=0$). In cycles (DERIVED, exact-arithmetic checked):
  `coherent` $-R=k^2\Delta F\,T$, $R-$`reset` $=f_0kT$, `continuous` $-R=\Delta F\,T\,k(k-1)/2$.
  * As signals (mod $2\pi$, $N\ge2$): $R$ = `coherent` iff $\Delta F\,T\in\mathbb{Z}$; $R$ = `reset` iff
    $f_0T\in\mathbb{Z}$; $R$ = `continuous` always for $N=2$, and iff $\Delta F\,T\in\mathbb{Z}$ for $N\ge3$.
  * As unwrapped phases: $R$ equals `continuous` identically only for $N\le2$, and never equals `coherent` or
    `reset` for $N\ge2$.
  * It is not implemented as a separate convention.

*Bandwidth naming:* `bandwidth` = $f_{max}-f_{min}=(N-1)\Delta f$, the span of $f(t)$, while
`synthetic_bandwidth` = $N\Delta f$ is Richards' $\beta$. For $N=1$, `synthetic_bandwidth` $=\Delta f$ although
$\Delta f$ then has no effect on the signal.

**Scope:** waveform level only. No target, delay, mixing, range profile or DSP. What an SFCW *radar* resolves is a
question for later stages, and is not claimed here.
""")

code(r"""
sf = wf.example_sfcw_scaled()                     # f0 = 1 kHz, df = 500 Hz, N = 8, T_step = 2.5 ms (SCALED)
fs_d = 200e3
t = wf.time_axis(2 * sf.T_rep, fs_d)
fig, axs = plt.subplots(1, 2, figsize=(14, 3.8))
saw = wf.SawtoothFMCW(sf.f0, sf.synthetic_bandwidth, sf.T_rep)   # same f0, slope df/T_step, period T_rep
axs[0].plot(t*1e3, saw.inst_frequency(t)/1e3, '0.6', lw=1, ls='--', label=f'sawtooth, B = N·Δf = {saw.bandwidth:.0f} Hz')
axs[0].plot(t*1e3, sf.inst_frequency(t)/1e3, 'C0', drawstyle='steps-post', label='SFCW f(t)')
d_saw = saw.inst_frequency(t) - sf.inst_frequency(t)
print(f"sawtooth - SFCW frequency: min {d_saw.min():.3g} Hz, max {d_saw.max():.3g} Hz (expected 0 .. df), "
      f"mean {d_saw.mean():.4g} Hz (expected df (M-1)/(2M) = {sf.df*(fs_d*sf.T_step-1)/(2*fs_d*sf.T_step):.4g} Hz on this grid, "
      f"M = fs T_step = {fs_d*sf.T_step:.0f}; df/2 = {sf.df/2:.0f} Hz in continuous time)")
for jj in range(1, 16):
    axs[0].axvline(jj*sf.T_step*1e3, color='0.85', lw=0.6, zorder=0)
axs[0].set(xlabel='t [ms]', ylabel='f(t) [kHz]', title=f'Q10a: N = {sf.N} steps of Δf = {sf.df:.0f} Hz, T_step = {sf.T_step*1e3:.1f} ms')
axs[0].legend(fontsize=8)
for m, c in zip(('continuous', 'coherent', 'reset'), ('C0', 'C1', 'C2')):
    axs[1].plot(t*1e3, (sf.phase(t, m) - 2*np.pi*sf.f0*t)/(2*np.pi), c, lw=1.2, label=m)
axs[1].set(xlabel='t [ms]', ylabel='(φ(t) − 2π f0 t) / 2π [cycles]', title='excess phase, three conventions')
axs[1].legend(fontsize=8); fig.tight_layout()
print(f"f_max = {sf.f_max:.0f} Hz | span (N-1)df = {sf.bandwidth:.0f} Hz | synthetic N df = {sf.synthetic_bandwidth:.0f} Hz"
      f" | T_rep = {sf.T_rep*1e3:.0f} ms | df*T_step = {sf.df*sf.T_step:.2f} | f0*T_step = {sf.f0*sf.T_step:.2f}")
""")

md(r"""
**Reading the figure (Q10a).** *Question:* what does an SFCW sweep look like in frequency and in phase, and does the
phase convention matter?
*Axes:* time [ms]; frequency [kHz] (left); excess phase $\varphi-2\pi f_0t$ in cycles (right), i.e. the phase the
steps add on top of a CW at $f_0$.
*Expected:*
* **Left:** a staircase of 8 flat dwells (grey lines mark the boundaries) and a drop back to $f_0$ every 20 ms.
  The dashed sawtooth has the same $f_0$, period $T_{rep}$ and slope $\Delta f/T_{step}$, so its sweep is
  $B=N\Delta f$: "equal $B$" here means equal **synthetic** bandwidth and slope, not equal span. The staircase
  touches the ramp at the start of each dwell and lies below it by $0\ldots\Delta f$ inside the dwell (mean
  $\Delta f/2$ in continuous time; $\Delta f(M-1)/(2M)$ on a grid of $M$ samples per dwell, printed). Its own
  span is only $(N-1)\Delta f$.
  This is a comparison of transmitted frequency laws only; what either resolves after a receiver is not claimed.
* **Right:**
  * `continuous` is a connected, piecewise-linear curve: each dwell adds $k\Delta f\,T_{step}$ cycles.
  * `coherent` is a line $k\Delta f\,t$ through the origin for each dwell, so it jumps at every boundary.
  * `reset` restarts each dwell at $-f_0 t_b$ cycles relative to the CW line, which gives the falling sawtooth envelope.

*Limits:*
* $\Delta f\,T_{step}=1.25$ was chosen non-integer so that the conventions differ (Q10c).
* The 1–4.5 kHz carrier is an educational scaling.
* Everything is SYNTHETIC model output.
""")

code(r"""
e = 1e-9
rows = []
for jj in range(1, 17):
    b = jj * sf.T_step
    fk, fp = sf.f0 + (jj % sf.N)*sf.df, sf.f0 + ((jj-1) % sf.N)*sf.df
    pred = {'continuous': 0.0, 'coherent': (fk - fp)*b, 'reset': -fp*sf.T_step}
    for m in pred:
        meas = (sf.phase(b + e, m) - sf.phase(b - e, m))/(2*np.pi) - (fk + fp)*e   # remove the 2e drift
        rows.append((m, jj, pred[m], meas))
fig, ax = plt.subplots(figsize=(6.5, 4.2))
for m, mk in zip(('continuous', 'coherent', 'reset'), ('o', 's', '^')):
    p = np.array([r[2] for r in rows if r[0] == m]); q = np.array([r[3] for r in rows if r[0] == m])
    ax.plot(p, q, mk, ms=6, mfc='none', label=f'{m}: max |meas − pred| = {np.max(np.abs(q - p)):.1e} cycles')
lim = [min(r[2] for r in rows) - 1, max(r[2] for r in rows) + 1]
ax.plot(lim, lim, 'k-', lw=0.8, label='measured = predicted')
ax.set(xlabel='predicted phase jump [cycles]', ylabel='measured one-sided jump [cycles]',
       title='Q10b: phase transitions at the 16 boundaries of two sweeps'); ax.legend(fontsize=7)
fig.tight_layout()
""")

md(r"""
**Reading the figure (Q10b).** *Question:* is the phase behaviour at each step boundary exactly the one the
convention prescribes, including at the end-of-sequence wrap ($j=8, 16$)?
*Axes:* predicted versus measured unwrapped phase jump, in cycles. The measured jump is $[\varphi(t_b+e)-\varphi(t_b-e)]/2\pi$
with $e=1$ ns, minus the smooth drift $(f_k+f_{prev})e$.
*Expected:* every point on the diagonal.
* `continuous` sits at 0.
* `coherent` jumps by $(f_k-f_{prev})t_b$, which is large and negative at the wraps.
* `reset` jumps by $-f_{prev}T_{step}$.

The legend reports the largest deviation, which is at the level of float64 rounding.
*Limits:* the jumps are properties of idealized conventions. Real synthesizers also have settling transients and
phase noise at a switch, which are not modelled.
""")

code(r"""
fig, axs = plt.subplots(1, 2, figsize=(14, 3.8))
b = 2 * sf.T_step                                     # boundary k = 1 -> 2 at 5 ms
tc = b + wf.time_axis(2e-3, fs_d) - 1e-3
ts = b + wf.time_axis(2e-3, 20e3) - 1e-3              # 20 kHz > 2 f_max = 9 kHz: guard-accepted (SFCW is not band-limited, 9e)
for m, c in zip(('continuous', 'coherent', 'reset'), ('C0', 'C1', 'C2')):
    axs[0].plot(tc*1e3, sf.signal(tc, model=m) + {'continuous': 0, 'coherent': -2.5, 'reset': -5}[m], c, lw=1, label=m)
    axs[0].plot(ts*1e3, sf.signal(ts, model=m, fs=20e3) + {'continuous': 0, 'coherent': -2.5, 'reset': -5}[m], c+'.', ms=4)
axs[0].axvline(b*1e3, color='k', ls=':', lw=0.8)
axs[0].set(xlabel='t [ms]', ylabel='s(t) [V], offset per convention', title='Q10c: signal around the k = 1 → 2 boundary')
axs[0].legend(fontsize=8, loc='upper right')
dfT = np.linspace(0.4, 2.6, 221)
num, pred = [], []
for x in dfT:
    w2 = wf.SteppedFrequencyWaveform(sf.f0, sf.df, sf.N, x / sf.df)
    tt = wf.time_axis(3 * w2.T_rep, 50e3) + 0.37e-5
    num.append(np.max(np.abs(w2.signal(tt) - w2.signal(tt, model='coherent'))))
    nn, kk = np.meshgrid(np.arange(3), np.arange(sf.N))
    off = x * (nn*(sf.N*(sf.N-1)/2 - kk*sf.N) - kk*(kk+1)/2)
    pred.append(np.max(2*np.abs(np.sin(np.pi*off))))
axs[1].plot(dfT, pred, 'k-', lw=1, label='analytic max 2|sin(π offset)|')
axs[1].plot(dfT, num, 'C1.', ms=3, label='numerical max |s_cont − s_coh|')
axs[1].set(xlabel='Δf · T_step [cycles]', ylabel='max |s_continuous − s_coherent| [V]', title='conventions coincide iff Δf T_step ∈ ℤ')
axs[1].legend(fontsize=8); fig.tight_layout()
try:
    wf.example_sfcw_band_matched().signal(np.arange(64) / 1e6)
except ValueError as err:
    print('2.1475-2.6475 GHz SFCW (EXAMPLE) on a 1 MHz grid -> refused:', err)
""")

md(r"""
**Reading the figure (Q10c).** *Questions:* what does a sampled SFCW look like at a step, and when do the conventions
agree?
*Axes:*
* **Left:** time [ms]; signal [V], with the three conventions offset vertically for visibility. Lines are a dense
  display grid and dots are samples at 20 kHz, above the guard threshold $2f_{max}=9$ kHz. That makes them
  guard-accepted, not alias-free: the SFCW is not band-limited (section 9e), so a small share of its power still
  aliases.
* **Right:** $\Delta f\,T_{step}$ in cycles (varied through $T_{step}$, with $f_0$, $\Delta f$, $N$ fixed); maximum signal
  difference over 3 sweeps [V].

*Expected:*
* **Left:** at the dotted boundary the frequency changes in every convention. Only `continuous` joins smoothly;
  `coherent` and `reset` jump in value, which are discontinuities of the waveform itself, not of the sampling.
* **Right:** the difference is 0 exactly at integer $\Delta f\,T_{step}$ and otherwise follows the analytic envelope
  $\max 2|\sin(\pi\cdot\text{offset})|$. The numerical points sample $t$ on a 50 kHz grid, so they can lie slightly
  below the envelope.

The printed line shows that the GHz EXAMPLE is refused on a 1 MHz grid even without `fs` (the gap rule).
*Limits:*
* The right panel compares conventions within the model only.
* It says nothing about which convention the laboratory hardware has; that is UNKNOWN (the architecture of the
  laboratory radar's frequency source is not documented here; whether it can step its frequency is UNKNOWN).
""")

md(r"""
## 9e. Q11 — Four transmitted waveform laws side by side (increment 1.6b)

**Question.** If a sawtooth chirp, a triangle chirp, a stepped-frequency sweep and a CW tone are given the same
lowest frequency and (for the swept three) the same span and repetition time, which properties become equal, and
which still differ?

**Matched set (EDUCATIONALLY SCALED, not a radar configuration).** Every waveform is built through the unified
`Waveform` API of increment 1.6a (`SawtoothFMCW`, `TriangleFMCW`, `SteppedFrequencyWaveform`, `CWWaveform`: the same
`inst_frequency`, `phase`, `signal`, `f_min`, `f_max`, `bandwidth`, `T_rep`).

| | sawtooth | triangle | SFCW | CW |
|---|---|---|---|---|
| parameters | $f_0$ = 1 kHz, $B$ = 3.5 kHz, $T_c$ = 20 ms, no idle | $f_0$ = 1 kHz, $B$ = 3.5 kHz, $T_c$ = 10 ms per ramp | $f_0$ = 1 kHz, $\Delta f$ = 500 Hz, $N$ = 8, $T_{step}$ = 2.5 ms | $f_0$ = 1 kHz |
| $T_{rep}$ | 20 ms | 20 ms ($2T_c$) | 20 ms ($NT_{step}$) | — |
| span $f_{max}-f_{min}$ | 3.5 kHz | 3.5 kHz | 3.5 kHz $=(N-1)\Delta f$ | 0 |

**Predictions (DERIVED from each definition before running the code, `docs/reviews/1.6b_comparison_validation.md`;
one entry was corrected afterwards, see the footnote).** Cycles per repetition are $\int_0^{T_{rep}}f\,dt$.

| quantity | sawtooth | triangle | SFCW | CW |
|---|---|---|---|---|
| $f_{min}$ / $f_{max}$ | 1 / 4.5 kHz (sup., not attained) | 1 / 4.5 kHz | 1 / 4.5 kHz | 1 / 1 kHz |
| cycles per $T_{rep}$ | $f_0T+BT/2$ = 55 | $2f_0T_c+BT_c$ = 55 | $T_{step}\sum_k f_k$ = 55 | $f_0T$ = 20 |
| mean frequency | 2.75 kHz | 2.75 kHz | 2.75 kHz | 1 kHz |
| frequency jumps per $T_{rep}$ | 1 ($-B$) | 0 (2 slope kinks) | 8 (7 × $+\Delta f$, 1 × $-(N-1)\Delta f$) | 0 |
| $\lvert df/dt\rvert$ between jumps | $B/T_c$ = 175 kHz/s | $B/T_c$ = 350 kHz/s | 0 | 0 |
| phase (continuous convention) | continuous | continuous | continuous | continuous |
| min. excess phase vs 2.75 kHz CW | $-BT/8$ = −8.75 cycles at $T/2$ | $-BT/16$ = −4.375 at $T/4$, max +4.375 at $3T/4$ (†) | $\Delta fT_{step}k(k-N)/2$ at dwell starts: −10.0 at $T/2$ ($N$ even) | drifts −35 / $T_{rep}$ |
| guard threshold $2f_{max}$ (instantaneous-frequency rule) | 9 kHz | 9 kHz | 9 kHz | 2 kHz |
| power outside $[f_{min},f_{max}]$ | > 0 (not predicted in size) | > 0 | > 0 | 0 (one line) |

(†) The first draft predicted a second minimum at $3T/4$. The exact reference refuted it; the antisymmetry
$x(T-t)=-x(t)$ was derived afterwards (validation record §3).

**Sampling.** $2f_{max}$ is the guard's threshold on the *instantaneous-frequency* extremes, and it is equal across
the set. It is **not** a sufficient sampling condition for the three swept carriers. They are not band-limited to
$[f_{min},f_{max}]$. Power just outside the band is generic to FM: even a smooth sinusoidal FM with the same
$f_{min}$, $f_{max}$ and $T_{rep}$ leaks 1.7 % above $f_{max}$ (re-verification 1.6b R2). Jumps and slope kinks set how
fast the far tail decays, and the far tail is what aliases. So some power still aliases at a guard-accepted rate. That share depends on the sweep shape: it is measured below (SYNTHETIC)
and not predicted. Only CW is band-limited, so for CW the threshold is also sufficient (skeptic review 1.6b S1).

Two further DERIVED relations:
* **Ramp vs staircase of equal span** (requires equal $f_{min}$ and $T_c=NT_{step}$). At dwell starts
  $t=(nN+k)T_{step}$ the sawtooth leads the SFCW by $\Delta f\,T_{step}\,k(N-k)/(2N)$ cycles: 0 at $k=0$ and $k=N$,
  largest $\Delta f\,T_{step}N/8$ = 1.25 cycles at $k=4$.
* **Why the means agree** (sawtooth without idle time; with $T_{idle}>0$ the sawtooth mean is lower, e.g. 2632.65 Hz
  for `example_scaled()` against $f_{min}+\text{span}/2$ = 3000 Hz). Each swept law then spends equal time at
  frequencies placed symmetrically about mid-span, so its mean is $f_{min}+\text{span}/2$. Equal span therefore gives
  equal mean and equal cycles per repetition, but not equal shape: the excess-phase curves differ.

*Assumptions:*
* Ideal laws with continuous phase ('vco' for the chirps, 'continuous' for SFCW). There is no reset convention
  here; that is section 9b/9d.
* Everything is SYNTHETIC; tests: `tests/test_nb_a_comparison.py`.
""")

code(r"""
cmp_saw = wf.SawtoothFMCW(1e3, 3.5e3, 20e-3, T_idle=0.0)
cmp_tri = wf.TriangleFMCW(1e3, 3.5e3, 10e-3)
cmp_sf = wf.SteppedFrequencyWaveform(1e3, 500.0, 8, 2.5e-3)
cmp_cw = wf.CWWaveform(1e3)
cmp_set = [('sawtooth', cmp_saw, 'C0'), ('triangle', cmp_tri, 'C1'), ('SFCW', cmp_sf, 'C2'), ('CW', cmp_cw, 'C3')]
fs_c = 1e6
tq = wf.time_axis(2 * 0.02, fs_c)
th = 0.01 + (np.arange(int(round(0.04 * fs_c))) + 0.5) / fs_c        # half-sample offset: no boundary on a sample
f_m = 2750.0
print(f"{'':9s} {'f_min':>7s} {'f_max':>9s} {'span':>7s} {'cycles/T':>9s} {'mean f':>8s} {'jumps/2T':>9s} "
      f"{'|df/dt| kHz/s':>14s} {'min x':>8s} {'max x':>7s} {'2 f_max':>8s}")
for name, w, _ in cmp_set:
    f = w.inst_frequency(tq)
    cyc = (w.phase(np.array([0.02])) - w.phase(np.array([0.0])))[0] / (2*np.pi)
    d = np.diff(w.inst_frequency(th)); jmp = np.abs(d) > 35.0
    sl = np.median(np.abs(d[~jmp])) * fs_c / 1e3
    x = w.phase(tq) / (2*np.pi) - f_m * tq
    print(f"{name:9s} {f.min():7.1f} {f.max():9.3f} {w.bandwidth:7.1f} {cyc:9.4f} {cyc/0.02:8.1f} {int(jmp.sum()):9d} "
          f"{sl:14.3f} {x[tq <= 0.02].min():8.4f} {x[tq <= 0.02].max():7.4f} {2*w.f_max:8.0f}")
print("jumps/2T counts interior boundaries in (10 ms, 50 ms): sawtooth 2 resets; SFCW 2 resets + 13 steps; "
      "triangle kinks are not jumps.")
print("CW min/max x is its drift over one repetition (f0 - f_m) T_rep = -35 cycles, not a periodic excess.")
""")

code(r"""
fig, axs = plt.subplots(1, 3, figsize=(16, 4))
for name, w, c in cmp_set:
    fq = w.inst_frequency(tq).copy()
    fq[1:][np.abs(np.diff(fq)) > 35.0] = np.nan             # gap at each frequency jump (no physical vertical sweep)
    axs[0].plot(tq*1e3, fq/1e3, c, lw=1.2, label=name)
axs[0].axhline(f_m/1e3, color='k', ls=':', lw=0.8, label='common mean 2.75 kHz')
axs[0].set(xlabel='t [ms]', ylabel='f(t) [kHz]', title='Q11a: instantaneous frequency (gaps = jumps)')
axs[0].legend(fontsize=7)
for name, w, c in cmp_set[:3]:
    axs[1].plot(tq*1e3, w.phase(tq)/(2*np.pi) - f_m*tq, c, lw=1.2, label=name)
for xv, lab_ in ((-8.75, 'saw min −BT/8'), (-4.375, 'tri min −BT/16'), (4.375, 'tri max +BT/16'), (-10.0, 'SFCW min −10')):
    axs[1].axhline(xv, color='0.6', ls='--', lw=0.7)
    axs[1].text(41, xv, lab_, fontsize=7, va='center')
axs[1].set(xlabel='t [ms]', ylabel='φ/2π − f_m t [cycles]', title='Q11b: excess phase vs a CW at f_m = 2.75 kHz',
           xlim=(0, 52)); axs[1].legend(fontsize=7, loc='lower left')
jj = np.arange(0, 17); tj = jj * cmp_sf.T_step
k = jj % cmp_sf.N
pred = cmp_sf.df * cmp_sf.T_step * k * (cmp_sf.N - k) / (2 * cmp_sf.N)
meas = (cmp_saw.phase(tj) - cmp_sf.phase(tj)) / (2*np.pi)
axs[2].plot(tq*1e3, (cmp_saw.phase(tq) - cmp_sf.phase(tq))/(2*np.pi), '0.6', lw=1, label='sawtooth − SFCW (dense)')
axs[2].plot(tj*1e3, pred, 'k_', ms=14, mew=2, label='predicted Δf T_step k(N−k)/(2N)')
axs[2].plot(tj*1e3, meas, 'C2o', mfc='none', label=f'measured at dwell starts (max |err| {np.max(np.abs(meas-pred)):.1e})')
axs[2].set(xlabel='t [ms]', ylabel='phase lead [cycles]', title='Q11c: ramp leads staircase of equal span')
axs[2].legend(fontsize=7); fig.tight_layout()
for name, w, _ in cmp_set:
    need = 2 * w.f_max
    res = []
    for fs_try in (0.9 * need, 1.1 * need):
        try:
            w.signal(np.arange(64) / fs_try, fs=fs_try); res.append('accepted')
        except ValueError:
            res.append('refused')
    print(f"{name:9s} 2 f_max = {need:6.0f} Hz: guard at fs = 0.9 x -> {res[0]}, fs = 1.1 x -> {res[1]}")
""")

code(r"""
# Q11d: line spectrum of one exactly periodic repetition (55 or 20 whole cycles per 20 ms), SYNTHETIC
fs_sp = 1.024e6
tp = np.arange(int(round(0.02 * fs_sp))) / fs_sp
fig, ax = plt.subplots(figsize=(10, 3.8))
print(f"{'':9s} {'power < f_min':>14s} {'power > f_max':>14s} {'aliases at fs = 1.1 x 2 f_max':>30s}")
for name, w, c in cmp_set:
    X = np.fft.rfft(np.cos(w.phase(tp))) / tp.size
    P = np.abs(X)**2; P[1:] *= 2; fl = np.fft.rfftfreq(tp.size, 1/fs_sp)
    ax.plot(fl/1e3, 10*np.log10(P/P.max() + 1e-30), 'o' if name == 'CW' else '-', color=c, ms=4, lw=1,
            label=name + (' (one line at f0)' if name == 'CW' else ''))
    lo, hi, al = P[fl < w.f_min].sum()/P.sum(), P[fl > w.f_max].sum()/P.sum(), P[fl > 1.1*w.f_max].sum()/P.sum()
    print(f"{name:9s} {lo:14.2e} {hi:14.2e} {al:30.2e}")
for xv, lab_ in ((1.0, 'f_min'), (4.5, 'f_max'), (4.95, 'fs/2 at 1.1 x 2 f_max')):
    ax.axvline(xv, color='k', ls=':', lw=0.8); ax.text(xv + 0.05, -5, lab_, fontsize=7, rotation=90, va='top')
ax.set(xlim=(0, 8), ylim=(-80, 3), xlabel='frequency [kHz]', ylabel='line power [dB re strongest line]',
       title='Q11d: the swept carriers are not band-limited to [f_min, f_max]'); ax.legend(fontsize=7)
fig.tight_layout()
""")

md(r"""
**Reading the figures (Q11).** *Question:* what does matching $f_{min}$, span and $T_{rep}$ make equal, and what
remains different?
*Axes:*
* **Q11a:** time [ms] against instantaneous frequency [kHz] over two repetitions.
* **Q11b:** time [ms] against excess phase $\varphi/2\pi-f_mt$ [cycles] relative to a CW at the common mean
  $f_m$ = 2.75 kHz. Dashed lines mark the predicted extrema.
* **Q11c:** time [ms] against the sawtooth − SFCW phase difference [cycles]. Bars are the prediction and circles
  are measured at the dwell starts.
* **Q11d:** frequency [kHz] against line power [dB relative to the strongest line] of one 20 ms repetition, with
  lines every 50 Hz. Dotted lines mark $f_{min}$, $f_{max}$ and $f_s/2$ for $f_s=1.1\cdot2f_{max}$.

*Expected (the table above gives the measured values):*
* **Equal:** $f_{min}$, $f_{max}$, span, mean frequency and cycles per repetition (55). Because $55=f_mT_{rep}$, the
  three curves in Q11b return to 0 every 20 ms. Equal $f_{max}$ also makes the guard threshold equal
  ($f_s>2f_{max}$ = 9 kHz).
* **Different:**
  * Q11a: the number of frequency jumps (sawtooth 1, triangle 0, SFCW 8 per repetition) and the slope (the triangle
    sweeps twice as fast, but twice per repetition). The gaps mark the jumps: the frequency changes instantly and
    is never swept in between.
  * Q11b: the shape of the excess phase. The sawtooth and SFCW stay at or below 0; the triangle is antisymmetric,
    reaching −4.375 cycles at 5 ms and +4.375 at 15 ms.
  * Q11c: the staircase lags the ramp by up to 1.25 cycles mid-sweep and catches up exactly at each repetition
    start ($k=N$). Between dwell starts the dense curve dips (DERIVED). With equal span the ramp slope is
    $(N-1)\Delta f/(NT_{step})$, so dwell $k$ starts $k\Delta f/N$ (= $62.5k$ Hz) *above* the ramp and ends
    $\Delta f(N-1-k)/N$ below it. Within dwells $k=1\ldots N-2$ the lead first falls and then rises. Dwell 0
    only rises and dwell $N-1$ only falls (skeptic review 1.6b S2). (In section 9d the sawtooth was matched in
    synthetic bandwidth instead, and the staircase stayed below it.)
  * Q11d (SYNTHETIC, measured): the power outside $[f_{min},f_{max}]$. Above $f_{max}$ it is about 0.9 % (sawtooth),
    0.55 % (triangle) and 4 % (SFCW). The share above $f_s/2$ at the guard-accepted $f_s=1.1\cdot2f_{max}$, which
    aliases, is about $1.2\times10^{-3}$, $8\times10^{-5}$ and $1.9\times10^{-3}$. The triangle has no frequency
    jump, only kinks, and its tail falls fastest here. The tail ordering belongs to these parameters: the sawtooth's
    reset lands on a whole cycle, which steepens its tail. $f_s/2$ = 4950 Hz falls exactly on a spectral line, which
    is counted as not aliasing; counting it raises the triangle's share by about 50 % (R3). These values are measured,
    not derived; their dependence on the shape is the point.
* **CW** is the zero-span reference: one frequency, no jumps, a single spectral line (so $f_s>2f_0$ = 2 kHz is
  sufficient for it), and a phase that drifts away from $f_m t$ by −35 cycles per repetition.
* **Phase:** continuous for all four in these conventions, even where the frequency jumps (`tests/test_nb_a_comparison.py`).

*Interpretation:* with equal $f_{min}$, span sets the frequency extremes and hence the guard threshold. Span and
$T_{rep}$ together set the accumulated phase per repetition. How the band is traversed sets the jumps, the slope, the
phase trajectory in between, and how much power leaks outside the band, so it also sets how much a guard-accepted
sampling rate still aliases.

*Limits (what this section does NOT show):*
* These are transmitter laws only. Equal span is not equal **synthetic** bandwidth: SFCW has $N\Delta f$ = 4 kHz
  here (section 9d matched that one instead).
* No range resolution, beat frequency or receiver property follows from these figures; those belong to Stages 5–7.
* $f_s>2f_{max}$ is a threshold on the instantaneous frequency, not a sufficient sampling condition for swept
  carriers (Q11d). The out-of-band shares are measured for this matched set only. They are not derived, and no
  acceptable level is implied. Band-pass sampling and post-mixer rates are not addressed here.
* The figures use an educational audio-range scaling. The relations D1–D6 hold under the stated matching
  conditions (equal $f_{min}$; no idle; $T_c=NT_{step}$; even $N$ for the quoted SFCW minimum), also at GHz scale,
  which is not sampled here. The out-of-band shares are not transferred to other parameters.
""")

md(r"""
## 9f. Q12 — Where is the model defined, and how far can the numbers be trusted? (increment 1.7)

Three questions, each with a prediction written before the computation:
1. **Input domain.** For which instants $t$ and phase offsets $\varphi_0$ does the API return a defined result, and
   what happens outside? (1.6a final verification W7, W10; specification `docs/reviews/1.7_input_domain_spec.md`.)
2. **Exact aliasing of a swept carrier.** Is the folding of section 9 exact for a chirp, and not only for a tone?
3. **Convergence of the spectral measurement of section 9e.** Are the out-of-band shares converged in $f_s$, and at
   what rate?

**Predictions (DERIVED before the computation, except where marked).**
* *Time limit.* Boundary snapping uses the tolerance $16\varepsilon\max(|t|,T)$. The labels are unambiguous (no instant
  within tolerance of two boundaries) only while this is below half the shortest segment $L_{min}$. So
  $|t|<t_{lim}=L_{min}/(32\varepsilon)=2^{47}L_{min}$, and a configuration needs $L_{min}>32\varepsilon T$ at all
  (otherwise $t_{lim}=0$). For the scaled sawtooth ($L_{min}=T_{idle}$ = 2.25 ms), $t_{lim}\approx3.2\times10^{11}$ s.
  Inside the domain the repetition index is exact, because $|t/T|<2^{47}\ll2^{63}$.
* *Precision inside the domain, away from boundaries.* The local time carries an error of about $\varepsilon|t|$, so the
  frequency error is about $S\varepsilon|t|$ ($S$ = slope): about 28 Hz just below $t_{lim}$ for $S$ = 400 kHz/s.
* *Precision near boundaries* (added after the independent verification, V1). An instant within tolerance of a
  boundary is moved onto it, a time shift of up to $16\varepsilon|t|$. At the sawtooth ramp end, where $f$ jumps by $B$,
  a fraction of about $16\varepsilon|t|/T_{rep}$ of uniformly spread instants is therefore off by the **full jump**
  $B$ = 4 kHz. This fraction is 2.9e-4 at $|t|$ = 1e9 s, and of order 0.1 near $t_{lim}$. The domain is a limit of
  *definedness*, not of accuracy.
* *Missing instants.* NaN or $\pm\infty$ instants give NaN, with labels $n=0$ and segment 0, and no warning.
* *Phase offset.* $\varphi_0$ must be a finite real scalar. Arrays, complex numbers, booleans and strings are refused.
  $\varphi(0)=\varphi_0$ holds as an equality (for $\varphi_0=-0.0$ the result is $+0.0$).
* *Alias identity (translation part of folding).* In the continuous-phase conventions $f_0$ enters the phase only as
  $2\pi f_0t$. So $s_{f_0}(k/f_s)=s_{f_0+mf_s}(k/f_s)$ for every sample and every sweep, to rounding. The 'reset'
  conventions use local time, so they need $mf_sT_{reset}\in\mathbb{Z}$. *(Added in the review resolution, after the computation:)* at $f_s$ = 7.9 kHz this fails for the sawtooth ($f_sT_{rep}$ = 96.775) and the SFCW ($f_sT_{step}$ = 19.75) and holds for the triangle ($f_sT_{rep}$ = 158, re-verification N2).
* *Convergence (a-priori prediction, written before the first run).* The DFT of one exact repetition holds the
  Fourier lines plus aliased images. I predicted that the error of a share falls as $f_s^{-p}$ with $|c(f)|\sim f^{-p}$:
  $p=2$ for the SFCW and the sawtooth ($s'$ jumps at frequency jumps) and $p=3$ for the triangle ($s''$ jumps at the
  kinks). That gives successive-difference ratios under doubling of **4 (SFCW), 4 (sawtooth), 8 (triangle)**. As
  the figure shows, this prediction **failed for the sawtooth and the triangle**; the explanation is given below,
  labelled post hoc.
""")

code(r"""
from fractions import Fraction
EPSF = np.finfo(float).eps
t_lim = wf.time_limit(sc)
print(f"t_lim (scaled sawtooth) = {t_lim:.4g} s = 2**47 * L_min, L_min = {wf.shortest_segment(sc)*1e3:.2f} ms;"
      f" lab-like {wf.time_limit(lab):.3g} s; SFCW (scaled) {wf.example_sfcw_scaled().t_lim:.3g} s; CW {wf.example_cw_scaled().t_lim}")
Tr_, Tc_ = Fraction(sc.T_rep), Fraction(sc.Tc)
def f_exact(tv):                                  # exact model frequency of the float instant tv (rational arithmetic)
    q = Fraction(float(tv)); tau = q - (q // Tr_) * Tr_
    return sc.f0 + sc.slope * float(tau) if tau < Tc_ else sc.f0
# Q12a (i): mid-ramp instants (0.4 Tc into a repetition): never within tolerance of a boundary
reps = np.unique(np.round(np.logspace(0, np.log10(0.9 * t_lim / sc.T_rep), 40)))
tq = reps * sc.T_rep + 0.4 * sc.Tc
ferr = np.maximum(np.abs(wf.inst_frequency(tq, sc) - np.array([f_exact(v) for v in tq])), 1e-13)
# Q12a (ii): 2000 instants drawn uniformly over 50 repetitions at each |t| (review V1): includes snapped instants
rng = np.random.default_rng(7)
tu_pts = np.r_[10.0 ** np.arange(0, 12), 0.9 * t_lim]
umax, ufrac = [], []
for base in tu_pts:
    tu = base + rng.uniform(0, 50 * sc.T_rep, 2000)
    eu = np.abs(wf.inst_frequency(tu, sc) - np.array([f_exact(v) for v in tu]))
    umax.append(max(eu.max(), 1e-13)); ufrac.append(np.mean(eu > 0.5 * sc.B))
fig, axs = plt.subplots(1, 2, figsize=(14, 4))
axs[0].loglog(tq, ferr, 'C0o', ms=4, label='(i) mid-ramp instants: |f - f_exact|')
axs[0].loglog(tu_pts, umax, 'C3x', ms=7, mew=2, label='(ii) uniform instants: max |f - f_exact| of 2000')
axs[0].loglog(tq, sc.slope * EPSF * tq, 'k--', lw=1, label='predicted scale S ε |t| (away from boundaries)')
axs[0].axhline(sc.B, color='C3', ls=':', lw=1, label='full frequency jump B (snapped at the ramp end)')
axs[0].axvline(t_lim, color='C3', lw=1.5, label='t_lim = 2^47 L_min (refused at and beyond)')
axs[0].axvline(1.225e3, color='0.5', ls=':', lw=1, label='largest |t| used elsewhere in NB-A')
axs[0].set(xlabel='|t| [s]', ylabel='frequency error [Hz]', title='Q12a: precision inside the domain; the domain ends at t_lim')
axs[0].legend(fontsize=6.5, loc='upper left')
print("fraction of uniform instants off by > B/2 (measured | predicted 16 eps |t| / T_rep):")
for b_, fr in zip(tu_pts, ufrac):
    print(f"   |t| = {b_:9.3g} s: {fr:.4f} | {16 * EPSF * b_ / sc.T_rep:.4f}")
for bad in (np.array([t_lim]), np.array([2.0**63 * sc.T_rep])):
    try:
        wf.inst_frequency(bad, sc); print('accepted', bad)
    except ValueError as err:
        print(f"|t| = {bad[0]:.3g} s refused: {str(err)[:70]}...")
print("non-finite instants:", wf.segment_of(np.array([np.nan, np.inf]), sc), "->", wf.tx_signal(np.array([np.nan, -np.inf]), sc))
for p_bad in (np.array([0.1, 0.2]), 1 + 2j, True, np.nan):
    try:
        wf.tx_signal(np.array([0.0]), sc, phi0=p_bad); print('accepted phi0', p_bad)
    except (TypeError, ValueError) as err:
        print(f"phi0 = {p_bad!r:>14}: {type(err).__name__}")
# Q12b: convergence of the 1.6b out-of-band shares (above 1.1 f_max = fs/2 at 1.1 x 2 f_max)
rates = np.array([0.256e6, 0.512e6, 1.024e6, 2.048e6, 4.096e6])
def share_alias(w, fs):
    t_ = np.arange(int(round(0.02 * fs))) / fs
    X = np.fft.rfft(np.cos(w.phase(t_))) / t_.size; P = np.abs(X)**2; P[1:] *= 2
    f_ = np.fft.rfftfreq(t_.size, 1/fs)
    return P[f_ > 1.1 * w.f_max].sum() / P.sum()
for (name, w, c), apri, post in zip(cmp_set[:3], (4, 8, 4), (16, 16, 4)):
    S_ = np.array([share_alias(w, fs) for fs in rates]); d_ = np.abs(np.diff(S_)) / S_[-1]
    axs[1].loglog(rates[:-1] / 1e6, d_, 'o-', color=c, ms=4, label=f'{name}: measured ratios {np.round(d_[:-1]/d_[1:], 2)} (a priori {apri})')
    axs[1].loglog(rates[:-1] / 1e6, d_[0] * (rates[0] / rates[:-1])**np.log2(apri), ':', color=c, lw=1)
    print(f"{name:9s} aliased share at 1.024 MHz = {S_[2]:.7e}; relative change to 4.096 MHz = {abs(S_[4]/S_[2]-1):.1e}")
axs[1].set(xlabel='fs [MHz] (pair fs → 2 fs)', ylabel='|S(2fs) − S(fs)| / S',
           title='Q12b: convergence; dotted = A-PRIORI prediction (failed for saw, tri)')
axs[1].legend(fontsize=7); fig.tight_layout()
# Q12c: exact alias identity for swept carriers, sampled at 7.9 kHz (incommensurate with T_idle, T_step and the sawtooth T_rep; the triangle has fs T_rep = 158; V5, N2)
fs_c = 7.9e3; tk8 = np.arange(-8000, 8000) / fs_c
for nm, a_, b_ in (('sawtooth', wf.ChirpConfig(f0=1e3 + fs_c, B=4e3, Tc=10e-3, T_idle=2.25e-3, K_v=1e3), sc),
                   ('triangle', wf.ChirpConfig(f0=1e3 + fs_c, B=4e3, Tc=10e-3, waveform='triangle', K_v=1e3), tri)):
    e_v = np.max(np.abs(wf.tx_signal(tk8, a_, strict=False) - wf.tx_signal(tk8, b_, strict=False)))
    e_r = np.max(np.abs(wf.tx_signal(tk8, a_, model='reset', strict=False) - wf.tx_signal(tk8, b_, model='reset', strict=False)))
    MT = fs_c * b_.T_rep
    print(f"Q12c {nm}: max |s_8.9kHz(k/fs) - s_1kHz(k/fs)|: vco {e_v:.1e} V (rounding) | reset {e_r:.2e} V "
          f"(fs T_rep = {MT:.3f}: {'integer, identity must hold' if abs(MT - round(MT)) < 1e-9 else 'not an integer, must fail'})")
sfa, sfb = wf.SteppedFrequencyWaveform(1e3 + fs_c, 500.0, 8, 2.5e-3), wf.SteppedFrequencyWaveform(1e3, 500.0, 8, 2.5e-3)
print(f"Q12c SFCW: continuous {np.max(np.abs(sfa.signal(tk8, strict=False) - sfb.signal(tk8, strict=False))):.1e} V | "
      f"reset {np.max(np.abs(sfa.signal(tk8, model='reset', strict=False) - sfb.signal(tk8, model='reset', strict=False))):.2f} V")
""")

md(r"""
**Reading the figures (Q12).**
*Axes:*
* **Q12a:** $|t|$ [s] against the frequency error [Hz]. Circles are instants 40 % into the ramp, and crosses the
  largest error among 2000 instants drawn uniformly over 50 repetitions. The red solid line is $t_{lim}$, the red
  dotted line the full jump $B$, and the dotted grey line the largest $|t|$ used anywhere else in NB-A.
* **Q12b:** sampling rate of the pair $f_s\to2f_s$ [MHz] against the relative change of the aliased share. Dotted
  lines show the **a-priori** slopes.

*Expected and seen:*
* **Q12a, away from boundaries (circles).** The error stays at or below the $S\varepsilon|t|$ scale and follows its slope
  over about 13 decades of $|t|$, reaching about 8 Hz just below $t_{lim}$. At the two smallest $|t|$ it is exactly 0,
  shown clipped to 1e-13 Hz for the log axis.
* **Q12a, uniform instants (crosses).** Once the snapping window is likely to hold one of the 2000 instants, from about
  $|t|\sim10^{10}$ s here, the maximum error jumps to the full $B$ = 4 kHz.
  * The printed fractions follow the prediction $16\varepsilon|t|/T_{rep}$: 0.0025 vs 0.0029 at 1e10 s, 0.033 vs 0.029
    at 1e11 s, and 0.078 vs 0.083 at $0.9t_{lim}$.
  * At 1e9 s the expected count is 0.6 instants, and none was drawn. Below that no instant is snapped at the ramp
    end. The maximum stays within $16S\varepsilon|t|$; at 1e8 and 1e9 s it sits up to about 10× above $S\varepsilon|t|$,
    from instants snapped at the ramp start, where $f$ is continuous.
  * Near the largest $|t|$ used elsewhere in NB-A (1.2e3 s) the snapping shift is at most
    $16\varepsilon|t|\approx4\times10^{-12}$ s.
* **Refusals.** At $t_{lim}$ and beyond the call is refused, as the printed lines show. This includes $2^{63}T_{rep}$,
  where the index used to overflow with the wrong sign. NaN and $\pm\infty$ give NaN with labels 0. Non-scalar,
  complex, boolean or non-finite $\varphi_0$ is refused.
* **Q12b.** The measured ratios are 16, 16 and 4. The a-priori prediction (4, 8, 4) held only for the SFCW.
* **Q12c.** At $f_s$ = 7.9 kHz the 8.9 kHz and 1 kHz carriers give the same samples to rounding in the continuous-phase
  conventions (sawtooth, triangle, SFCW).
  The 'reset' conventions behave as the condition $mf_sT_{reset}\in\mathbb{Z}$ predicts:
  * they differ at O(1 V) for the sawtooth ($f_sT_{rep}$ = 96.775) and the SFCW ($f_sT_{step}$ = 19.75);
  * they agree for the triangle, because $f_sT_{rep}$ = 7.9 kHz × 20 ms = 158 is an integer.

  My first label for the triangle case ("fails") was wrong; it has been corrected.

*Interpretation:*
* The domain $|t|<t_{lim}$ guarantees **unambiguous labels and an exact index**. It does not guarantee accuracy.
  Away from boundaries the error grows as $S\varepsilon|t|$. Near a boundary an instant can be shifted by up to
  $16\varepsilon|t|$, which costs the full frequency jump where $f$ jumps. The user chooses the time origin: reference
  long records to the chirp start.
* **Convergence, post-hoc explanation** (derived after the measurement; checked out of sample by the independent
  verification, V7):
  * The phase per repetition of the matched set is a whole number of cycles. So $\sin\varphi=0$ at the sawtooth reset
    and at the triangle vertices, and the lower-order jumps vanish there. The first jump is in $s''$ for the
    sawtooth ($p=3$) and in $s^{(3)}$ for the triangle ($p=4$).
  * For discontinuities at a grid offset $\alpha\in\{0,\tfrac12\}$ sample, the $m=\pm1$ images cancel at leading order
    when $p$ is odd. The rule is then "error $\sim f_s^{-p}$ for even $p$, $f_s^{-(p+1)}$ for odd $p$", giving 16, 16, 4.
  * Out of sample it held in 5 of 6 cases (e.g. sawtooth with $\alpha$ = 0.25: 8; a sawtooth reset not on a whole cycle:
    4). It failed for a triangle with its apex at 27.25 cycles and $\alpha$ = 0.25: 16 measured, 8 predicted. So read it
    as "at least this order".
* Converged values: at the 1.024 MHz rate used in section 9e the shares are within 1e-5 relative of their limit (7.3e-6
  for the SFCW aliased share). The 1.6b cross-rate tolerance of 1e-4 therefore holds with a 14.6× margin for SFCW. The
  1e-3 pins are dominated by the 4-digit rounding of the pinned values, not by discretization.
* Folding has two parts. **Translation** by $mf_s$ is an exact sample identity in the continuous-phase conventions
  (Q12c). **Reflection** $f\to mf_s-f$ (the absolute value in section 9's $f_a=|f-kf_s|$) maps a chirp to a down-sweep
  with negated phase; it is not tested by this identity. Above the guard threshold only the out-of-band tail folds,
  and that tail is measured and converged (Q12b).

*Limits:*
* $t_{lim}$ is a float64 property of this implementation, not a physical limit. Physical records end long before it.
  It is set by the shortest segment, so it is conservative for the longer one.
* The convergence orders are verified for this matched set. Other parameters (off-grid jumps, phase per repetition
  not a whole number of cycles) change $p$, and one tested case is not explained.
* $\varphi_0$ has no magnitude limit: $|\varphi_0|\gtrsim10^{15}$ rad leaves no phase resolution. $|\varphi_0|\le2\pi$
  is recommended.
* All of this is SYNTHETIC numerical analysis of the model. No hardware or physical validation is implied.
""")

md(r"""
## 10. Interactive block explorer (Colab): input → transformation → output
Each row of the figure is one step of the block: **control voltage** (input) → VCO law → **f(t)** →
integration → **excess phase** → $A\cos\varphi$ → **s(t)** (output, first 2 ms of the 2nd repetition).
Change one slider at a time and predict the result *before* looking:

| slider | what you should see | held constant |
|---|---|---|
| $B$ | steeper $f(t)$, larger $V_{pp}=B/K_v$, deeper phase parabola ($B T_c/2$ cycles $=\pi B T_c$ rad) | $T_c$, $K_v$ |
| $T_c$ | gentler slope $S=B/T_c$, same $V_{pp}$ | $B$, $K_v$ |
| $K_v$ | smaller voltage swing for the same $f(t)$ | $B$, $T_c$ |
| $T_{idle}$ | flat segments; changes cycles/repetition (reset-model phase jump) | ramp |
| $A$ | only the amplitude of $s(t)$; $f(t)$ and $\varphi(t)$ unchanged | everything else |

The cell applies the guard threshold $f_s>2f_{max}$ (the display rate is $20f_{max}$) and refuses to draw $s(t)$
below it. Above it the swept carrier is not alias-free, only much less aliased (section 9e). Requires `ipywidgets`
(preinstalled in Colab); elsewhere the cell draws the default configuration once.
""")

code(r"""
def explore(f0_kHz=20.0, B_kHz=4.0, Tc_ms=10.0, Tidle_ms=2.25, Kv_kHz_per_V=1.0, A=1.0, shape='sawtooth'):
    c = wf.ChirpConfig(f0=f0_kHz*1e3, B=B_kHz*1e3, Tc=Tc_ms*1e-3,
                       T_idle=Tidle_ms*1e-3 if shape == 'sawtooth' else 0.0, waveform=shape,
                       K_v=Kv_kHz_per_V*1e3)
    fs_e = 20 * c.f_max                     # 10x the guard threshold 2 f_max (display density, not a band limit)
    t = wf.time_axis(2 * c.T_rep, fs_e)
    fig, axs = plt.subplots(4, 1, figsize=(10, 8), sharex=False)
    axs[0].plot(t*1e3, wf.control_voltage(t, c)); axs[0].set(ylabel='v(t) [V]', title='input: control voltage')
    axs[1].plot(t*1e3, wf.inst_frequency(t, c)/1e3, 'C3'); axs[1].set(ylabel='f(t) [kHz]', title='VCO law f = f0 + K_v (v - V0)')
    axs[2].plot(t*1e3, (wf.phase_analytic(t, c) - 2*np.pi*c.f0*t)/(2*np.pi), 'C2')
    axs[2].set(ylabel='cycles', title='integration: excess phase φ(t) - 2π f0 t')
    m = (t >= c.T_rep) & (t < c.T_rep + 2e-3)
    axs[3].plot(t[m]*1e3, wf.tx_signal(t, c, A=A, fs=fs_e)[m], 'C1'); axs[3].set(ylabel='s(t) [V]', xlabel='t [ms]',
                title='output: s(t) = A cos φ(t), start of 2nd repetition')
    fig.tight_layout(); plt.show()
    print(f"S = {c.slope:.3g} Hz/s | V_pp = {c.V_pp:.3g} V | B*Tc = {c.B*c.Tc:.3g} | "
          f"cycles/repetition = {wf.phase_per_repetition(c)/2/np.pi:.3f} | display fs = {fs_e/1e3:.0f} kHz")

try:
    import ipywidgets as W
    W.interact(explore, f0_kHz=(1.0, 40.0, 1.0), B_kHz=(0.5, 10.0, 0.5), Tc_ms=(1.0, 40.0, 1.0),
               Tidle_ms=(0.0, 10.0, 0.25), Kv_kHz_per_V=(0.25, 4.0, 0.25), A=(0.1, 3.0, 0.1),
               shape=['sawtooth', 'triangle'])
except ImportError:
    print('ipywidgets not available: drawing the default configuration once.')
    explore()
""")

md(r"""
### Valid parameter domain of this block (documented)

| Quantity | Domain where the model is valid / trustworthy | Reason |
|---|---|---|
| $B, T_c, K_v$ | $>0$ (enforced) | definitions |
| $T_{idle}$ | $\ge 0$, sawtooth only (enforced) | model definition |
| $f_0$ | $>0$ (enforced) | negative "frequencies" are not physical for a real VCO |
| time instants $t$ (since 1.7) | real int/float values (TypeError otherwise); NaN/$\pm\infty$ are missing instants → NaN, labels 0; chirp and SFCW: finite $|t|<t_{lim}=2^{47}L_{min}$, else the call is refused ($t_{lim}=0$ if $L_{min}\le32\varepsilon T$); CW: no limit | labels unambiguous and index exact inside the domain (section 9f); accuracy is NOT guaranteed: $\approx S\varepsilon|t|$ away from boundaries, but an instant within $16\varepsilon|t|$ of a boundary is snapped onto it, costing up to the full jump ($B$; $\Delta f$ to $(N-1)\Delta f$ for SFCW) where $f$ jumps, for a fraction $\approx16\varepsilon|t|/T_{rep}$ of instants per jump for the chirp and $\approx16\varepsilon|t|/T_{step}$ for the SFCW, $N$ times more (independent verification V1, re-verification N1); `tests/test_nb_a_domain.py`; bit-identical to the pre-1.7 code inside the domain (204 000/204 000 comparisons) |
| phase offset $\varphi_0$ (since 1.7) | finite real scalar (TypeError for arrays/complex/bool/str/None, ValueError for NaN/$\pm\infty$); no magnitude limit, $|\varphi_0|\le2\pi$ recommended | $\varphi(0)=\varphi_0$ as an equality (`==`; $-0.0$ gives $+0.0$, review V12) for every waveform and model (section 9f, `tests/test_nb_a_domain.py`) |
| closed-form phase | float64 error $\lesssim\varepsilon(|\varphi|+P+2\pi f_{max}|t|)$ ($P$ = phase per repetition; not $\approx\varepsilon|\varphi|$: just before $t=0$, in repetition $n=-1$, $\varphi=-P+\text{local}$ cancels, so the absolute error is $\sim\varepsilon P$ while $|\varphi|\to0$; measured $\le1.21\,\varepsilon(\dots)$ on the grids of review 1.6a W3, not a universal constant; exception: instants within the boundary-snapping tolerance $16\varepsilon\max(|t|,T_{rep})$ are moved onto the boundary (section 9b convention), adding up to $2\pi f\cdot$tol, i.e. up to 17$\times$ this scale measured, with $|\delta t|\le7\times10^{-17}$ s on the review grids, physically negligible there; in general $|\delta t|\le16\varepsilon\max(|t|,T_{rep})$, which is 4e-12 s at $|t|$ = 1.2e3 s but reaches 1.1 ms near $t_{lim}$, where it costs the full frequency jump; closure re-verification Y1, 1.7 verification V1); it grows with record length (vco phase is unbounded): keep $|\varphi|\lesssim10^{10}$ rad for $\lesssim10^{-6}$ rad, or reference phase to the chirp start | verified $<10^{-6}$ rad at $4.8\times10^{7}$ cycles (section 8) |
| sampled $s(t)$ | $f_s > 2(f_0+B)$; since 1.6a the shared `sampling_guard` (largest-gap rule, whether or not `fs` is passed, unless `strict=False`) | low-pass Nyquist threshold on the instantaneous frequency of a real signal: sufficient only for a band-limited signal (CW); swept carriers have power beyond $f_{max}$, so aliasing is reduced, not excluded (section 9e, skeptic review 1.6b S1; band-pass sampling not modelled) |
| sampled phase (trapezoid) | error $\le \pi B\,\Delta t$ per frequency jump, first order in $\Delta t$ | verified (section 4) |
| Hilbert frequency estimate (tests only) | observed accurate at $f_0=20$ kHz, $B=4$ kHz, $T_c=10$ ms; no general criterion | EMPIRICAL: accurate there because frac$(\Phi_{rep}/2\pi)$ = 0 (265 cycles) and the 3-repetition record then holds whole cycles; +5 µs in $T_{idle}$ (frac 0.1): 0.006677 → 3.149 Hz, which combines ideal-waveform leakage and a finite-record (FFT wrap) term. frac = ½ is also small with a periodic record. bias$/f_0$ scale-invariant (ANALYTIC); cancellation mechanism not derived |
| linear-VCO idealization | educational; real tuning curves are nonlinear | not a hardware model |
| CW reference (`CWWaveform`) | $f_0>0$ finite (enforced); any real $t$, non-finite $t$ → NaN; sampled only if $f_s>2f_0$ (enforced unless `strict=False`); phase error ≈ few $\varepsilon|\varphi|$ | verified against exact rational cycles (`tests/test_nb_a_cw.py`); ideal: no phase noise, drift, AM or finite duration |
| SFCW (`SteppedFrequencyWaveform`) | $f_0,\Delta f,T_{step}>0$ finite, integer $N\ge1$ (enforced); periodic for all real $t$; boundaries snapped within $16\varepsilon\max(|t|,T_{step})$ (1.3 analysis at scale $T_{step}$); $f$ exact (index-based), phase error ≈ few $\varepsilon\times$(sum of the summed cycle terms) | step membership checked against exact integer arithmetic (600 dwells, integer and non-integer $f_sT_{step}$, $|t|f_s$ up to $2.5\times10^9$); continuous/coherent/reset phases against exact summation (`tests/test_nb_a_sfcw.py`) |
| sampling guard (`sampling_guard`, shared by chirp, CW and SFCW since 1.6a) | refuses `fs` $\le 2f_{max}$, invalid `fs`, and (whether or not `fs` is passed) any set of ≥2 instants whose largest gap is $\ge 1/(2f_{max})$ | residuals: separate one-instant calls are not linked; `phase()`, `strict=False`; instants that collapse to one float64 value (e.g. a µs grid offset by $|t|\gtrsim10^{15}$ s) are treated as a single instant |
| waveform comparison (section 9e) | matched set only: equal $f_{min}$, span and $T_{rep}$, continuous-phase conventions | equalities (extremes, mean frequency, 55 cycles per repetition, $2f_{max}$) and differences (jumps, slopes, excess phase, ramp–staircase lead $\Delta fT_{step}k(N-k)/(2N)$) are DERIVED and checked against exact rationals (`tests/test_nb_a_comparison.py`); transmitter laws only, no receiver or range claim |
| chirp → CW as $B\to0$ | VCO model: pointwise, $|\Delta\varphi|\le2\pi(BT_c/2)(n+1)$ rad (sawtooth) or $2\pi BT_c(n+1)$ rad (triangle) in repetition $n\ge0$ (for $n<0$ use $|n|$ in place of $n+1$); not uniform in $t$. 'Reset' model, signal (mod $2\pi$): converges in repetition $n$ iff $nf_0T_{rep}\in\mathbb{Z}$; the whole signal converges iff $f_0T_{rep}\in\mathbb{Z}$, then uniformly ($|\Delta s|\le\pi BT_c$ sawtooth, $2\pi BT_c$ triangle); unwrapped reset phase never converges for $n\ge1$ | ANALYTIC + SYNTHETIC check (section 9c, `tests/test_nb_a_cw.py`) |
""")

md(r"""
## 11. Verification summary (SYNTHETIC)
Spot checks of the chirp (unit tests in `tests/test_nb_a_waveform.py`, `tests/test_nb_a_chirp_api.py`), CW
(`tests/test_nb_a_cw.py`), SFCW (`tests/test_nb_a_sfcw.py`) models and of the waveform comparison
(`tests/test_nb_a_comparison.py`); the full verification is the test suite, not this cell.
""")

code(r"""
checks = []
def chk(name, ok, detail): checks.append((name, 'PASS' if ok else 'FAIL', detail))
fs = 1e6; t = wf.time_axis(3 * sc.T_rep, fs)
e = np.max(np.abs(wf.phase_analytic(t, sc) - wf.phase_numeric(t, wf.inst_frequency(t, sc))))
chk('phase closed form vs trapezoid (sawtooth)', e <= 3*np.pi*sc.B/fs + 1e-9, f'{e:.2e} rad <= {3*np.pi*sc.B/fs:.2e}')
t2 = wf.time_axis(3 * tri.T_rep, fs)
e = np.max(np.abs(wf.phase_analytic(t2, tri) - wf.phase_numeric(t2, wf.inst_frequency(t2, tri))))
chk('phase closed form vs trapezoid (triangle)', e < 1e-6, f'{e:.2e} rad')
d = np.diff(wf.phase_analytic(t, sc)); to = (np.arange(int(round(3 * sc.T_rep * fs))) + 0.5) / fs
pa = wf.phase_analytic(to, sc); eo = np.max(np.abs(pa - (wf.phase_numeric(to, wf.inst_frequency(to, sc)) + pa[0])))
bo = 3 * 2 * 2 * np.pi * sc.slope / fs**2 / 8
chk('phase on dt/2-offset grid (sawtooth, 2nd order)', eo <= bo + 1e-9, f'{eo:.2e} rad <= {bo:.2e}')
chk('vco phase monotone & continuous', bool(np.all(d > 0) and d.max() <= 2*np.pi*sc.f_max/fs*(1+1e-9)), f'max step {d.max():.4f} rad')
chk('S = B/Tc (lab-like)', np.isclose(lab.slope, 25.25e9), f'{lab.slope:.4g} Hz/s')
chk('V_pp = B/K_v (lab-like, assumed K_v)', np.isclose(lab.V_pp, 5.0), f'{lab.V_pp:.3f} V')
cw = wf.example_cw_scaled(); tk = np.arange(8000) / 7e3
rec = np.cumprod(np.r_[1.0, np.full(tk.size - 1, np.exp(2j*np.pi*cw.f0/7e3))]).real
ec = np.max(np.abs(cw.signal(tk, fs=7e3) - rec))
bc = 4 * np.finfo(float).eps * (tk.size + np.max(cw.phase(tk)))   # recursion ~k eps + phase rounding ~eps|phi|
chk('CW samples vs complex-rotation recursion', ec <= bc, f'{ec:.2e} V <= {bc:.2e}')
chk('CW frequency constant', bool(np.all(cw.inst_frequency(tk) == cw.f0)), f'{cw.f0:.0f} Hz')
cb = wf.ChirpConfig(f0=sc.f0, B=1e-3, Tc=sc.Tc, T_idle=sc.T_idle, K_v=sc.K_v); t3 = wf.time_axis(3*sc.T_rep, 1e5)
eb = np.max(np.abs(wf.phase_analytic(t3, cb) - cw.phase(t3)))
chk('chirp(B=1 mHz) - CW phase = 3 pi B Tc (analytic)', np.isclose(eb, 3*np.pi*cb.B*cb.Tc, rtol=1e-6), f'{eb:.3e} rad')
try:
    wf.example_cw_lab_like().signal(tk[:4], fs=1e6); refused = False
except ValueError:
    refused = True
chk('GHz CW not sampled at 1 MHz (guard)', refused, 'ValueError raised')
sf = wf.example_sfcw_scaled(); ts_ = wf.time_axis(3 * sf.T_rep, 1e5) + 0.37e-5
nn, _, kk = sf.segment(ts_)
off = sf.df*sf.T_step*(nn*(sf.N*(sf.N-1)/2 - kk*sf.N) - kk*(kk+1)/2)
eo = np.max(np.abs((sf.phase(ts_) - sf.phase(ts_, 'coherent'))/(2*np.pi) - off))
chk('SFCW continuous - coherent = analytic offset', eo < 64*np.finfo(float).eps*np.max(np.abs(sf.phase(ts_)))/(2*np.pi),
    f'{eo:.1e} cycles')
ii = np.arange(int(600 * 250.0075)); jx = (ii * 400000) // 100003000          # exact floor(i / (fs T)), fs = 100003 Hz
n1, _, k1 = sf.segment(ii / 100003.0)
chk('SFCW step membership = exact integer oracle (600 dwells, M = 250.0075)', bool(np.array_equal(n1*sf.N + k1, jx)),
    f'{ii.size} samples')
try:
    wf.example_sfcw_band_matched().signal(np.arange(64) / 1e6); refused = False
except ValueError:
    refused = True
chk('GHz SFCW not sampled on a 1 MHz grid (gap guard)', refused, 'ValueError raised')
# chirp API (1.6a final verification W8): guard and phi(0) = phi0 through tx_signal
ref = []
for fs_arg in (None, 1e6):
    try:
        wf.tx_signal(np.arange(64) / 1e6, lab, fs=fs_arg); ref.append(False)
    except ValueError:
        ref.append(True)
chk('GHz lab-like chirp not sampled on a 1 MHz grid (tx_signal guard, fs=None and fs=1e6)', all(ref), 'ValueError raised')
p0 = [(c, A_, ph) for c in (sc, tri, lab) for A_ in (1.0, 2.5) for ph in (0.0, 0.7, -2.0, 3.0)]
q0 = [(c, ph) for c in (sc, tri, lab) for ph in (0.0, 0.7, -2.0, 3.0)]
chk('phi(0) = phi0 in phase_analytic (vco and reset; sc, tri, lab), bitwise -- this check pins the sign of phi0',
    all(wf.phase_analytic(np.array([0.0]), c, model=m, phi0=ph)[0] == ph
        for c, ph in q0 for m in ('vco', 'reset')), f'{2*len(q0)} cases')
chk('s(0) = A cos(phi0) through tx_signal (vco and reset), bitwise',
    all(wf.tx_signal(np.array([0.0]), c, A=A_, model=m, phi0=ph)[0] == (A_ * np.cos(np.array([ph])))[0]
        for c, A_, ph in p0 for m in ('vco', 'reset')), f'{2*len(p0)} cases')
chk('quadrature: tx_signal(0, phi0 - pi/2) = A sin(phi0) (amplitude/offset mapping; cos is even, so no sign pin)',
    all(abs(wf.tx_signal(np.array([0.0]), c, A=A_, model=m, phi0=ph - np.pi/2)[0] - A_ * np.sin(ph)) <= 8 * np.finfo(float).eps * A_ * (1 + abs(ph))
        for c, A_, ph in p0 for m in ('vco', 'reset')), f'{2*len(p0)} cases, <= 8 eps A (1 + |phi0|)')
# waveform comparison (section 9e)
cyc = [(w.phase(np.array([0.02])) - w.phase(np.array([0.0])))[0] / (2*np.pi) for w in (cmp_saw, cmp_tri, cmp_sf)]
chk('matched set: 55 cycles per repetition (saw, tri, SFCW)', bool(np.allclose(cyc, 55.0, rtol=0, atol=1e-12)),
    ', '.join(f'{c:.12f}' for c in cyc))
jj = np.arange(-8, 25); kq = jj % 8
le = (cmp_saw.phase(jj * 2.5e-3) - cmp_sf.phase(jj * 2.5e-3)) / (2*np.pi) - 1.25 * kq * (8 - kq) / 16
chk('ramp - staircase lead = df T_step k(N-k)/(2N)', float(np.max(np.abs(le))) < 1e-12, f'{np.max(np.abs(le)):.1e} cycles')
tq2 = wf.time_axis(0.02, 1e6); xs = [w.phase(tq2)/(2*np.pi) - 2750.0*tq2 for w in (cmp_saw, cmp_tri, cmp_sf)]
chk('excess-phase minima -8.75 / -4.375 / -10.0 cycles', bool(np.allclose([x.min() for x in xs], [-8.75, -4.375, -10.0],
    rtol=0, atol=1e-11)), ', '.join(f'{x.min():.6f}' for x in xs))
chk('guard threshold 2 f_max = 9 / 9 / 9 / 2 kHz', [2*w.f_max for _, w, _ in cmp_set] == [9e3, 9e3, 9e3, 2e3], 'f_max only')
# input domain and aliasing (section 9f, increment 1.7)
nf = wf.segment_of(np.array([np.nan, np.inf, -np.inf]), sc)
chk('non-finite t -> NaN local time, labels 0 (chirp)', bool(np.all(nf[0] == 0) and np.all(nf[2] == 0) and np.all(np.isnan(nf[1]))),
    'n, seg = 0; tau = NaN')
rf = []
for c_ in (sc, tri, lab):
    for tb in (wf.time_limit(c_), 2.0**63 * c_.T_rep):
        try:
            wf.phase_analytic(np.array([tb]), c_); rf.append(False)
        except ValueError:
            rf.append(True)
chk('|t| >= t_lim refused (sc, tri, lab; t_lim and 2**63 T_rep)', all(rf), f'{len(rf)} cases')
rp = []
for pb in (np.array([0.1]), 1j, True, np.nan, np.inf):
    try:
        wf.tx_signal(np.array([0.0]), sc, phi0=pb); rp.append(False)
    except (TypeError, ValueError):
        rp.append(True)
chk('invalid phi0 refused (array, complex, bool, NaN, inf)', all(rp), f'{len(rp)} cases')
c89 = wf.ChirpConfig(f0=8.9e3, B=4e3, Tc=10e-3, T_idle=2.25e-3, K_v=1e3)       # f0 + 7.9 kHz (review V5)
ea = np.max(np.abs(wf.tx_signal(tk8, c89, strict=False) - wf.tx_signal(tk8, sc, strict=False)))
er = np.max(np.abs(wf.tx_signal(tk8, c89, model='reset', strict=False) - wf.tx_signal(tk8, sc, model='reset', strict=False)))
chk('alias identity s_8.9kHz(k/7.9kHz) = s_1kHz(k/7.9kHz) (sawtooth vco); reset fails (7.9 kHz x T_rep not an integer)',
    ea < 1e-9 and er > 0.5, f'vco {ea:.1e} V, reset {er:.2f} V')
nfin = []
for k_ in ('f0', 'B', 'Tc', 'T_idle', 'K_v', 'V0'):
    try:
        wf.ChirpConfig(**{**dict(f0=1e3, B=4e3, Tc=1e-2, T_idle=0.0, K_v=1e3, V0=0.0), k_: np.nan}); nfin.append(False)
    except ValueError:
        nfin.append(True)
chk('ChirpConfig refuses a NaN in each parameter (review V10)', all(nfin), f'{len(nfin)} cases')
for n, s, dtl in checks: print(f"[{s}] {n}: {dtl}")
assert all(s == 'PASS' for _, s, _ in checks)
""")

md(r"""
## 12. Limitations and what to study next

**Limitations (documented):**
* Linear VCO with constant $K_v$. Real VCO tuning curves are nonlinear; a nonlinear sweep smears the
  beat frequency (planned roadmap item).
* Ideal instantaneous reset; no settling, phase noise or amplitude ripple.
* Audio-range scaling is used to *show* the carrier; conclusions about absolute frequencies come only
  from the unscaled $f(t)$, $\varphi(t)$ computations (section 8).
* The Hilbert-transform frequency estimator (used in tests only) can be strongly biased. ANALYTIC: bias$/f_0$ is
  invariant under joint time–frequency scaling (a function of dimensionless groups only). EMPIRICAL counterexamples
  (same $f_0$, or same $f_0/B$, with very different bias) show it is neither a function of $f_0$ alone nor of $f_0/B$
  alone. The estimate $f_H = \frac{1}{2\pi}\frac{d}{dt}\arg z$ of the analytic signal $z$ is **not** the model's
  $f(t)=\frac{1}{2\pi}\dot\varphi$; they differ whenever the real signal has negative-frequency content, so the
  bias is an estimator property. Two contributions were separated (review 1.3c, corrected in 1.3d; SYNTHETIC,
  sawtooth family $B$ = 4 kHz, $T_c$ = 10 ms only):
  (1) leakage of the ideal repeating waveform (infinite-record line-spectrum oracle): small only for
  $\nu=\mathrm{frac}(\Phi_{rep}/2\pi)\in\{0,\tfrac12\}$, ≈ 1 Hz for other $\nu$ at $f_0$ = 20 kHz. Motivation, not proof:
  $\nu=0$ makes $x$ periodic and $\nu=\tfrac12$ antiperiodic ($x(t+T_{rep})=-x(t)$) over one repetition; the exact
  cancellation is not derived. Leading-order leakage amplitude (DERIVED) $|P|\approx B/(2\pi f_0(f_0+B)T_{rep})$ near 0 Hz,
  which is why $f_0$ = 1 kHz stays biased even with integer $\Phi_{rep}$ (1.422 Hz).
  (2) a finite-record term of the FFT-based Hilbert transform when the record does not contain whole cycles
  ($\nu$ = 0.1 in 3 repetitions: 3.149 Hz vs ≈ 1.2 Hz with a periodic record). "Integer → small" alone is
  therefore incomplete, and a record-wrap contribution is not refuted. Trends in $f_0$, $B$, $T_c$ seen on the test
  grids do not hold off those grids. Triangle behaviour not tested (reviews 1.2 F1, 1.3 R1, 1.3b V1/V2, 1.3c C1;
  tests in `tests/test_nb_a_waveform.py`).
* Sample classification at boundaries is deterministic since increment 1.3 (section 9b). Remaining limits:
  instants closer than $16\varepsilon\max(|t|,T_{rep})$ to a boundary are treated as on it (for generic
  $f_sT_{rep}$ such near-coincidences appear from $|t|f_s\approx 2\times10^{9}$; time shift $\le$ tol); float64 local
  time loses precision $\propto |t|$ (frequency error $\approx S\,\varepsilon|t|$, 4e-8 Hz at $|t|=1225$ s here;
  section 9f). Since 1.7, instants where the tolerance reaches half the shortest segment ($|t|\ge t_{lim}$) are
  refused instead of being merged into a neighbouring segment.
* Input domain (increment 1.7, resolves final verification 1.6a W7 and W10; section 9f): $t$ must be real; NaN and
  $\pm\infty$ are missing instants (NaN result, labels 0); chirp and SFCW refuse $|t|\ge t_{lim}=2^{47}L_{min}$;
  `phi0` must be a finite real scalar; `ChirpConfig` parameters must be finite.
  Remaining limitations:
  * Inside the domain there is no accuracy guarantee. Away from boundaries the error is $\approx S\varepsilon|t|$. An
    instant within $16\varepsilon|t|$ of a boundary is snapped onto it and can be off by the full frequency jump; this
    affects a fraction $\approx16\varepsilon|t|/T_{rep}$ of instants per jump for the chirp and $\approx16\varepsilon|t|/T_{step}$ for the SFCW (N times more; independent verification V1, re-verification N1; section 9f Q12a).
  * $t_{lim}$ is set by the shortest segment, so it is conservative for the longer one.
  * $|\varphi_0|$ has no magnitude limit, and $\varphi_0=-0.0$ gives $+0.0$.
  * The CW `segment` keeps $\tau=t$ for non-finite $t$ (so $\pm\infty$, not NaN), its documented 1.4 convention.
  * The CW phase overflows to $\pm\infty$ at $|f_0t|\gtrsim2.9\times10^{307}$.
  * The mask of a masked array is ignored.
* Waveform comparison (section 9e, increment 1.6b): one matched set (equal $f_{min}$, span, $T_{rep}$; educationally
  scaled), continuous-phase conventions only, transmitter laws only. Equal span is not equal synthetic bandwidth
  ($N\Delta f$ for SFCW), and nothing here compares range resolution, beat frequency, dynamic range or any receiver
  property (Stages 5–7). The 0.9×/1.1× sampling demonstration shows the guard's rule. That rule is not a
  sufficient sampling condition for the swept carriers, which are not band-limited: residual aliased power is
  shape dependent (Q11d, skeptic review 1.6b S1). The same applies to the guard in every section.
* CW reference (section 9c, increment 1.4):
  * It is an ideal, infinitely long, constant-amplitude tone, with no phase noise, frequency drift, warm-up or AM.
  * Its equations are DERIVED from $f=\frac{1}{2\pi}\dot\varphi$. Richards §4.12 (PDF p. 319) is descriptive and gives
    no CW equation.
  * The model says nothing about what a CW *radar* can measure. Statements such as "CW alone gives no range
    information" are UNVERIFIED physical claims here, to be examined at the mixer/IF stages.
  * The $B\to0$ convergence of the continuous (VCO) phase is pointwise. The 'reset' convention converges as a
    signal (mod $2\pi$) only in repetitions where $nf_0T_{rep}$ is an integer, and over the whole signal (uniformly)
    iff $f_0T_{rep}$ is an integer. Its unwrapped phase never converges for $n\ge1$.
  * The sampling guard of `CWWaveform.signal` (shared with SFCW and, since 1.6a, the chirp API) refuses any set of $\ge2$ instants whose largest gap
    is $\ge 1/(2f_0)$, whether or not `fs` is passed. A single instant, `phase()` and `strict=False` are not guarded;
    nor are instant sets that collapse to one float64 value (the base-class call `Waveform.signal(w, t)` uses the same
    guard since 1.6a).
    Near $f_s=2f_0$ the decision is undefined within a relative band of order $\varepsilon|t_0|f_s$.
* SFCW (section 9d, increment 1.5):
  * Idealized dwells: instantaneous frequency switching, with no settling, phase noise, spurs or amplitude change.
  * Continuous transmission: Richards' pulsed SF burst (off-time between pulses) is NOT modelled.
  * Linear stepping upward only ($\Delta f>0$); the sweep repeats periodically.
  * Float64 limits (1.3 analysis at scale $T_{step}$): a sample within the snapping tolerance of a boundary may be
    assigned to the neighbouring dwell (then $f$ changes by $\Delta f$, and `coherent`/`reset` phases by the full
    boundary jump); since 1.7, $|t|\ge t_{lim}=2^{47}T_{step}$ is refused (before: dwells shorter than the tolerance
    merged and $|t|/T_{step}>2^{63}$ overflowed the index).
  * The three phase conventions are idealizations. Which one, if any, a real synthesizer follows is an instrument
    property, UNKNOWN for the laboratory radar.
  * Range quantities belong to receiver processing; **none is demonstrated by this transmitter model** (Stages 5–7):
    * range resolution $c/(2N\Delta f)$: Richards eq. (4.131), for the pulsed burst;
    * range-profile periodicity $c/(2\Delta f)$: Richards p. 297 (text) — the synthesized profile repeats with this
      period, and profile ambiguity is avoided if it exceeds the target extent $L_t$;
    * nominal maximum unambiguous range of a coherent SF measurement (one complex sample per step, profile by an
      $N$-point inverse DFT): $c/(2\Delta f)$, DERIVED from the DFT periodicity, not read in a source here
      (UNVERIFIED);
    * operational unambiguous range: further limited by receiver and processing constraints not modelled here
      (e.g. pulse repetition in a pulsed burst, IF filtering or time gating, settling within the dwell)
      (UNVERIFIED).

**Study before the next notebook (Richards, 2nd ed.):** §4.6.1 *Linear Frequency Modulation* (PDF p. 265,
eqs. 4.83–4.85) for the LFM phase/frequency definitions; preview §4.6.5 *Stretch Processing* (PDF pp. 277–283; located by text search, content NOT yet verified), which
mentions FMCW and the beat frequency and is expected to relate to the mixer stage. (PDF page numbers refer to the local calibre
e-book, which has no printed page numbers.)
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
    "language_info": {"name": "python"},
    "colab": {"provenance": []}})
OUT.write_text(nbf.writes(nb), encoding="utf-8")
print("wrote", OUT)
